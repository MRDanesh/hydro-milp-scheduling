"""Four-week back-test of the cascade with daily re-planning.

Every day at midnight, for each week of November 3-30, 2026:

1. forecast the river flow at Galt (inflow of plant A) to the end of the week;
   the side streams of plant B are 25% of the same forecast;
2. plan both plants from now to the end of the week (separately or together);
3. apply only the first 24 hours of the plan to the REAL river flow: if the
   real flow would empty a reservoir, turbine flow is cut; if it would overfill
   it, the extra water is spilled;
4. carry the real state into the next day: both storages, the status of every
   unit (and how long it has had it, for the minimum up/down times) and the
   water still travelling from A to B.

Forecasts: persistence (every future hour equals the last observed hour) and
the real flow itself ("perfect": the same daily loop without forecast error).

    python run_cascade_backtest.py          # about 8 min with 8 processes

Results: results/cascade/backtest.json and results/cascade/backtest_hourly.csv
"""

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import cascade_model
import data_inputs
from cascade_plants import (
    FLOW_TO_STORAGE,
    LOCAL_INFLOW_FRACTION,
    PLANTS,
    TRAVEL_TIME_HOURS,
    energy_per_hm3,
    value_of_leftover_water,
)

RESULTS_FOLDER = Path(__file__).resolve().parent / "results" / "cascade"
WEEKS = ["2026-11-03", "2026-11-10", "2026-11-17", "2026-11-24"]
FORECASTS = ("persistence", "perfect")
STRATEGIES = ("separate", "together")
END_PENALTY = 1e5      # $/hm3 for missing the end-of-week targets in a plan
HOURS_PER_DAY = 24
TAU = TRAVEL_TIME_HOURS
UNITS = [(p, u) for p in ("A", "B") for u in PLANTS[p]["turbines"]]


def load_week(first_day):
    days = pd.date_range(first_day, periods=7).strftime("%Y%m%d")
    prices = data_inputs.load_hourly_prices(tuple(days))
    inflow = data_inputs.load_four_week_inflow().loc[prices.index]
    return prices.values, inflow.values, prices.index


def persistence(observed_flow, hours):
    """Every future hour equals the last observed hour."""
    return np.full(hours, float(observed_flow[-1]))


def initial_state(inflow_a):
    """Week start: same conditions as the perfect-foresight study."""
    return {
        "storage": {p: PLANTS[p]["reservoir"]["initial_storage"] for p in PLANTS},
        "is_on": {k: PLANTS[k[0]]["turbines"][k[1]]["initially_on"] for k in UNITS},
        "hours_in_status": {k: 99 for k in UNITS},  # long enough: no rule binds
        "in_river": np.full(TAU, float(inflow_a[0])),
    }


def plant_data_for(state):
    """Plant data whose starting storage and unit status are today's."""
    data = copy.deepcopy(PLANTS)
    for p in data:
        data[p]["reservoir"]["initial_storage"] = state["storage"][p]
        for u, turbine in data[p]["turbines"].items():
            turbine["initially_on"] = int(state["is_on"][p, u])
    return data


def status_to_keep(state):
    """Hours each unit must keep its status because of the minimum up/down time."""
    keep = {}
    for p, u in UNITS:
        turbine = PLANTS[p]["turbines"][u]
        on = state["is_on"][p, u]
        rule = turbine["minimum_up_hours"] if on else turbine["minimum_down_hours"]
        hours = rule - state["hours_in_status"][p, u]
        if hours > 0:
            keep[p, u] = (on, hours)
    return keep


def plan(strategy, prices, forecast_a, state, week_prices, river_target):
    """Plan from now to the end of the week with the forecast inflow."""
    plant_data = plant_data_for(state)
    options = dict(
        travel_time=TAU,
        release_before_start=state["in_river"],
        river_target=river_target,
        fixed_status=status_to_keep(state),
        end_penalty=END_PENALTY,
        leftover_value=value_of_leftover_water(week_prices, plant_data),
        plant_data=plant_data,
    )
    forecast_b = LOCAL_INFLOW_FRACTION * forecast_a
    plan_a, _ = cascade_model.solve_with_head_iteration(
        prices, {"A": forecast_a}, plants=("A",), **options
    )
    arriving = cascade_model.delay_release(plan_a["A"]["release"], TAU, state["in_river"])
    plan_b, _ = cascade_model.solve_with_head_iteration(
        prices, {"B": forecast_b + arriving}, plants=("B",), **options
    )
    separate = {**plan_a, **plan_b}
    if strategy == "separate":
        return separate
    together, _ = cascade_model.solve_with_head_iteration(
        prices,
        {"A": forecast_a, "B": forecast_b},
        plants=("A", "B"),
        start_from=separate,
        **options,
    )
    return together


def apply_hour(plant, planned_flow, planned_spill, storage, inflow):
    """Real operation of one plant for one hour."""
    reservoir = PLANTS[plant]["reservoir"]
    flow = planned_flow.copy()
    spill = float(planned_spill)
    new = storage + FLOW_TO_STORAGE * (inflow - flow.sum() - spill)
    cut = 0.0
    if new < reservoir["minimum_storage"]:
        # Not enough water: first stop spilling, then reduce the turbines.
        spill = 0.0
        available = max(0.0, (storage - reservoir["minimum_storage"]) / FLOW_TO_STORAGE + inflow)
        if flow.sum() > available:
            cut = flow.sum() - available
            flow *= available / flow.sum()
        new = storage + FLOW_TO_STORAGE * (inflow - flow.sum() - spill)
    if new > reservoir["maximum_storage"]:
        extra = (new - reservoir["maximum_storage"]) / FLOW_TO_STORAGE
        spill += extra
        new = reservoir["maximum_storage"]
    return flow, spill, new, cut


def run_week(job):
    """One week, one forecast, one strategy: seven daily plans."""
    first_day, forecast_name, strategy = job
    start = time.perf_counter()
    prices, inflow_a, index = load_week(first_day)
    all_flow = data_inputs.load_four_week_inflow()
    week_start = all_flow.index.get_loc(index[0])
    state = initial_state(inflow_a)
    river_target = TAU * float(inflow_a[0])
    hours = len(prices)
    real = {
        p: {
            "flow": np.zeros((2, hours)),
            "is_on": np.zeros((2, hours)),
            "started": np.zeros((2, hours)),
            "stopped": np.zeros((2, hours)),
            "storage": np.zeros(hours),
            "spill": np.zeros(hours),
            "release": np.zeros(hours),
        }
        for p in ("A", "B")
    }
    cut_hm3 = {"A": 0.0, "B": 0.0}
    below_minimum_hours = 0
    daily = []

    for day in range(7):
        now = day * HOURS_PER_DAY
        remaining = hours - now
        if forecast_name == "perfect":
            forecast_a = inflow_a[now:]
        else:  # only flows observed before this midnight
            observed = all_flow.values[: week_start + now]
            if len(observed) == 0:
                # Nov 3, 00:00: as for R0, the flow before the data starts is
                # taken equal to the first hour.
                observed = all_flow.values[:1]
            forecast_a = persistence(observed, remaining)
        assert len(forecast_a) == remaining
        day_plan = plan(strategy, prices[now:], forecast_a, state, prices, river_target)
        daily.append({"day": day, "planned_storage_end": {p: float(day_plan[p]["storage"][-1]) for p in day_plan}})

        for h in range(HOURS_PER_DAY):
            t = now + h
            arriving = state["in_river"][0]
            inflow = {"A": inflow_a[t], "B": LOCAL_INFLOW_FRACTION * inflow_a[t] + arriving}
            for p in ("A", "B"):
                flow, spill, storage, cut = apply_hour(
                    p, day_plan[p]["flow"][:, h], day_plan[p]["spill"][h], state["storage"][p], inflow[p]
                )
                cut_hm3[p] += FLOW_TO_STORAGE * cut
                state["storage"][p] = storage
                for i, u in enumerate(PLANTS[p]["turbines"]):
                    turbine = PLANTS[p]["turbines"][u]
                    on = int(flow[i] > 1e-6)
                    if on and flow[i] < turbine["minimum_flow"] - 1e-6:
                        below_minimum_hours += 1
                    was_on = state["is_on"][p, u]
                    real[p]["started"][i, t] = int(on and not was_on)
                    real[p]["stopped"][i, t] = int(was_on and not on)
                    state["hours_in_status"][p, u] = 1 if on != was_on else state["hours_in_status"][p, u] + 1
                    state["is_on"][p, u] = on
                    real[p]["is_on"][i, t] = on
                real[p]["flow"][:, t] = flow
                real[p]["spill"][t] = spill
                real[p]["storage"][t] = storage
                real[p]["release"][t] = flow.sum() + spill
            state["in_river"] = np.append(state["in_river"][1:], real["A"]["release"][t])

    result = {
        "week": first_day,
        "forecast": forecast_name,
        "strategy": strategy,
        **score_week(real, prices, river_target),
        "flow_cut_hm3": cut_hm3,
        "hours_below_minimum_flow": below_minimum_hours,
        "daily_plans": daily,
        "seconds": time.perf_counter() - start,
    }
    return result, real, index


def end_water_values(prices):
    """$/hm3 of water left at the end of the week, at a careful (low) price."""
    low_price = float(np.percentile(prices, 25))
    return {
        "A": low_price * (energy_per_hm3("A") + energy_per_hm3("B")),
        "B": low_price * energy_per_hm3("B"),
        "river": low_price * energy_per_hm3("B"),
    }


def score_week(schedules, prices, river_target, travel_time=TAU):
    """Real revenue plus the value of the water left (or minus the water missing).

    Water left in reservoir A can still make power at A and B, water in B and
    in the river only at B. Every plan is scored the same way, the
    perfect-foresight plan included.
    """
    revenue = {
        p: cascade_model.evaluate_true_revenue(p, schedules[p], prices)["revenue"]
        for p in ("A", "B")
    }
    value = end_water_values(prices)
    change = {
        p: float(schedules[p]["storage"][-1] - PLANTS[p]["reservoir"]["target_final_storage"])
        for p in ("A", "B")
    }
    change["river"] = float(
        FLOW_TO_STORAGE * (schedules["A"]["release"][-travel_time:].sum() - river_target)
    )
    end_value = sum(value[k] * change[k] for k in change)
    return {
        "revenue": {**revenue, "total": revenue["A"] + revenue["B"]},
        "end_water_change_hm3": change,
        "end_water_value": end_value,
        "score": revenue["A"] + revenue["B"] + end_value,
        "spill_hm3": {p: float(FLOW_TO_STORAGE * schedules[p]["spill"].sum()) for p in ("A", "B")},
        "starts": int(sum(schedules[p]["started"].sum() for p in ("A", "B"))),
    }


def perfect_foresight_benchmark():
    """One plan per week with the whole week known, as in run_cascade.py."""
    saved = json.loads((RESULTS_FOLDER / "cascade.json").read_text())
    out = {}
    for case in saved["other_cases"]:
        if not case["name"].startswith("week "):
            continue
        week = case["first_day"]
        prices, inflow_a, _ = load_week(week)
        value = end_water_values(prices)
        out[week] = {}
        for name in ("run_of_river", "separate", "together"):
            s = case[name]
            change = {
                p: s[p]["final_storage"] - PLANTS[p]["reservoir"]["target_final_storage"]
                for p in ("A", "B")
            }
            change["river"] = s["water_in_river_at_end_hm3"] - FLOW_TO_STORAGE * TAU * inflow_a[0]
            if name == "run_of_river":
                change = {k: 0.0 for k in change}
            out[week][name] = (
                s["A"]["revenue"] + s["B"]["revenue"] + sum(value[k] * change[k] for k in change)
            )
    return out


def main(workers):
    start = time.perf_counter()
    jobs = [(w, f, s) for f in FORECASTS for s in STRATEGIES for w in WEEKS]
    # The slow joint plans first, so the processes finish together.
    jobs.sort(key=lambda j: j[2] != "together")
    results, hourly = [], {}
    with ProcessPoolExecutor(workers) as pool:
        for result, real, index in pool.map(run_week, jobs):
            results.append(result)
            print(
                f"{result['week']} {result['forecast']:11s} {result['strategy']:9s} "
                f"score ${result['score']:,.0f}  cut A {result['flow_cut_hm3']['A']:.3f} "
                f"B {result['flow_cut_hm3']['B']:.3f} hm3  ({result['seconds']:.0f} s)",
                flush=True,
            )
            for p in ("A", "B"):
                key = f"{result['forecast']}_{result['strategy']}_{p}"
                hourly.setdefault(key + "_storage", []).append(pd.Series(real[p]["storage"], index=index))
                hourly.setdefault(key + "_release", []).append(pd.Series(real[p]["release"], index=index))

    benchmark = perfect_foresight_benchmark()
    totals = {"perfect_foresight": {}, "run_of_river": 0.0}
    for week in WEEKS:
        totals["run_of_river"] += benchmark[week]["run_of_river"]
    for s in STRATEGIES:
        totals["perfect_foresight"][s] = sum(benchmark[w][s] for w in WEEKS)
    totals["daily_loop"] = {
        f: {s: sum(r["score"] for r in results if r["forecast"] == f and r["strategy"] == s) for s in STRATEGIES}
        for f in FORECASTS
    }
    output = {
        "weeks": WEEKS,
        "end_penalty_per_hm3": END_PENALTY,
        "perfect_foresight_by_week": benchmark,
        "totals": totals,
        "runs": sorted(results, key=lambda r: (r["forecast"], r["strategy"], r["week"])),
        "wall_seconds": time.perf_counter() - start,
    }
    (RESULTS_FOLDER / "backtest.json").write_text(json.dumps(output, indent=1))
    table = pd.DataFrame({k: pd.concat(v).sort_index() for k, v in hourly.items()})
    table.round(5).to_csv(RESULTS_FOLDER / "backtest_hourly.csv")
    print(json.dumps(totals, indent=1))
    print(f"Saved in {output['wall_seconds']:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args().workers)
