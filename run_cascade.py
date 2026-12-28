"""Compare three ways of running two hydro plants on the same river.

    run-of-river   no storage is used; every plant passes the water on
    separate       plant A plans for itself; plant B then adapts to A's water
    together       one model plans both plants at the same time

Run the full study (about 5 minutes, 6 cases at a time):

    python run_cascade.py

Solve only the main week and print the result (nothing is saved):

    python run_cascade.py --quick
"""

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import cascade_charts
import cascade_model
import data_inputs
from cascade_plants import (
    LOCAL_INFLOW_FRACTION,
    PLANTS,
    TRAVEL_TIME_HOURS,
    energy_per_hm3,
    value_of_leftover_water,
)
from cascade_plants import FLOW_TO_STORAGE


RESULTS_FOLDER = Path(__file__).resolve().parent / "results" / "cascade"
STUDY_WEEKS = ["2026-11-03", "2026-11-10", "2026-11-17", "2026-11-24"]
TRAVEL_TIMES = [1, 3, 6, 12]
USABLE_STORAGES = [0.1, 0.25, 0.5, 1.0]  # hm3 between minimum and maximum


def load_week(first_day):
    """Prices and Grand River flow for 168 hours from the given day."""

    days = pd.date_range(first_day, periods=7).strftime("%Y%m%d")
    prices = data_inputs.load_hourly_prices(tuple(days))
    inflow = data_inputs.load_four_week_inflow().loc[prices.index]
    checks = data_inputs.check_input_data(prices, inflow)
    if not checks["index_match"] or checks["inflow_missing"]:
        raise ValueError(f"input data problem: {checks}")
    return prices, inflow


def resize_reservoir_b(usable_storage):
    """Copy of the plant data with another usable storage at plant B.

    The lake keeps the same surface area (0.5 km2), so a smaller reservoir
    also has a smaller change of head.
    """

    data = copy.deepcopy(PLANTS)
    reservoir = data["B"]["reservoir"]
    middle = 0.5 + usable_storage / 2
    reservoir.update(
        minimum_storage=0.5,
        maximum_storage=0.5 + usable_storage,
        initial_storage=middle,
        target_final_storage=middle,
        minimum_head=16.0 - usable_storage,
        maximum_head=16.0 + usable_storage,
    )
    return data


def plan_run_of_river(prices, inflow_a, inflow_b, travel_time, plant_data):
    """Storage is fixed, so each plant passes its water straight through."""

    options = {
        "run_of_river": True,
        "travel_time": travel_time,
        "plant_data": plant_data,
        "maximum_iterations": 1,
        "relative_gap": 1e-3,
    }
    plan_a, _ = cascade_model.solve_with_head_iteration(
        prices, {"A": inflow_a}, plants=("A",), **options
    )
    arriving = cascade_model.delay_release(
        plan_a["A"]["release"], travel_time, inflow_a[0]
    )
    plan_b, _ = cascade_model.solve_with_head_iteration(
        prices, {"B": inflow_b + arriving}, plants=("B",), **options
    )
    return {**plan_a, **plan_b}


def plan_separately(prices, inflow_a, inflow_b, travel_time, plant_data):
    """A plans first and ignores B. B then plans with the water it receives."""

    options = {
        "release_before_start": inflow_a[0],
        "travel_time": travel_time,
        "plant_data": plant_data,
        "leftover_value": value_of_leftover_water(prices, plant_data),
    }
    plan_a, _ = cascade_model.solve_with_head_iteration(
        prices, {"A": inflow_a}, plants=("A",), **options
    )
    arriving = cascade_model.delay_release(
        plan_a["A"]["release"], travel_time, inflow_a[0]
    )
    plan_b, _ = cascade_model.solve_with_head_iteration(
        prices, {"B": inflow_b + arriving}, plants=("B",), **options
    )
    return {**plan_a, **plan_b}


def plan_together(
    prices, inflow_a, inflow_b, travel_time, plant_data, start_from
):
    """One model decides both plants. It starts from the separate plan."""

    return cascade_model.solve_with_head_iteration(
        prices,
        {"A": inflow_a, "B": inflow_b},
        plants=("A", "B"),
        start_from=start_from,
        leftover_value=value_of_leftover_water(prices, plant_data),
        release_before_start=inflow_a[0],
        travel_time=travel_time,
        plant_data=plant_data,
    )


def summarize(plan, prices, travel_time, plant_data):
    """Main numbers of one plan, using the exact nonlinear power.

    score = revenue + value of the extra water left in reservoir B. Plans are
    compared by score, so a plan cannot win only by leaving less water.
    """

    value = value_of_leftover_water(prices, plant_data)
    summary = {"revenue": 0.0, "leftover_credit": 0.0}
    for plant, schedule in plan.items():
        true = cascade_model.evaluate_true_revenue(
            plant, schedule, prices, plant_data
        )
        energy = true["power"].sum()
        summary[plant] = {
            "revenue": true["revenue"],
            "energy_MWh": float(energy),
            "average_price": float(
                (true["power"].sum(axis=0) * prices).sum() / energy
            ),
            "starts": int(schedule["started"].sum()),
            "spill_hm3": float(schedule["spill"].sum() * FLOW_TO_STORAGE),
            "final_storage": float(schedule["storage"][-1]),
        }
        summary["revenue"] += true["revenue"]
        summary["leftover_credit"] += cascade_model.leftover_credit(
            plant, schedule, value, plant_data
        )
    summary["score"] = summary["revenue"] + summary["leftover_credit"]
    summary["water_in_river_at_end_hm3"] = float(
        plan["A"]["release"][len(prices) - travel_time :].sum()
        * FLOW_TO_STORAGE
    )
    return summary


def run_case(case):
    """Solve the three plans for one week, travel time and reservoir size."""

    start = time.perf_counter()
    price_series, inflow_series = load_week(case["first_day"])
    prices = price_series.values
    inflow_a = inflow_series.values
    inflow_b = LOCAL_INFLOW_FRACTION * inflow_a
    travel_time = case.get("travel_time", TRAVEL_TIME_HOURS)
    plant_data = (
        resize_reservoir_b(case["usable_storage"])
        if "usable_storage" in case
        else PLANTS
    )
    inputs = (prices, inflow_a, inflow_b, travel_time, plant_data)

    plans = {"separate": plan_separately(*inputs)}
    if case["with_run_of_river"]:
        plans["run_of_river"] = plan_run_of_river(*inputs)
    plans["together"], history = plan_together(
        *inputs, start_from=plans["separate"]
    )

    result = {
        **case,
        **{
            name: summarize(plan, prices, travel_time, plant_data)
            for name, plan in plans.items()
        },
        "together_solves": history,
    }
    separate = result["separate"]["score"]
    together = result["together"]["score"]
    if case["with_run_of_river"]:
        run_of_river = result["run_of_river"]["score"]
        result["gain_over_run_of_river_percent"] = 100 * (
            together / run_of_river - 1
        )
    result["gain_of_planning_together_percent"] = 100 * (together / separate - 1)
    result["seconds"] = time.perf_counter() - start
    return result, plans, price_series, inflow_series


def compare_head_methods():
    """Plant A alone: old head iteration against the new one."""

    price_series, inflow_series = load_week("2026-11-04")
    prices, inflow = price_series.values, inflow_series.values
    plans, revenue = {}, {}
    for name, use_head_benefit in [("old", False), ("new", True)]:
        plans[name], _ = cascade_model.solve_with_head_iteration(
            prices,
            {"A": inflow},
            plants=("A",),
            use_head_benefit=use_head_benefit,
            same_water_in_river=False,
            relative_gap=1e-4,
        )
        revenue[name] = cascade_model.total_score(plans[name], prices)
    return revenue, plans


def save_schedule(plans, head_plans, prices, inflow, travel_time):
    """Write the hourly plans of the main week to one CSV file."""

    table = {"price": prices.values, "river_inflow_A": inflow.values}
    for name in ("separate", "together"):
        for plant, schedule in plans[name].items():
            for unit, flow in enumerate(schedule["flow"], start=1):
                table[f"{name}_{plant}_flow_unit_{unit}"] = flow
            table[f"{name}_{plant}_storage"] = schedule["storage"]
            table[f"{name}_{plant}_spill"] = schedule["spill"]
        table[f"{name}_water_arriving_at_B"] = cascade_model.delay_release(
            plans[name]["A"]["release"], travel_time, inflow.values[0]
        )
    for name, plan in head_plans.items():
        table[f"A_alone_{name}_method_storage"] = plan["A"]["storage"]
    pd.DataFrame(table, index=prices.index).round(6).to_csv(
        RESULTS_FOLDER / "schedule_cascade.csv"
    )


def main(quick, workers):
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    cases = [{"name": "main week", "first_day": "2026-11-04"}]
    if not quick:
        cases += [
            {"name": f"week {day}", "first_day": day} for day in STUDY_WEEKS
        ]
        cases += [
            {
                "name": f"travel time {hours} h",
                "first_day": "2026-11-04",
                "travel_time": hours,
            }
            for hours in TRAVEL_TIMES
            if hours != TRAVEL_TIME_HOURS
        ]
        cases += [
            {
                "name": f"reservoir B {size} hm3",
                "first_day": "2026-11-04",
                "usable_storage": size,
            }
            for size in USABLE_STORAGES
            if size != 0.5
        ]

    for case in cases:  # the sweeps only compare "separate" and "together"
        case["with_run_of_river"] = "week" in case["name"]

    start = time.perf_counter()
    solved = []
    with ProcessPoolExecutor(workers) as pool:
        head_job = pool.submit(compare_head_methods)
        for result, *details in pool.map(run_case, cases):
            solved.append((result, details))
            print(
                f"{result['name']:22s} "
                + (
                    f"run-of-river ${result['run_of_river']['score']:,.0f}  "
                    if "run_of_river" in result
                    else ""
                )
                + "separate "
                f"${result['separate']['score']:,.0f}  together "
                f"${result['together']['score']:,.0f}  "
                f"({result['gain_of_planning_together_percent']:+.2f}%, "
                f"{result['seconds']:.0f} s)",
                flush=True,
            )
        head_revenue, head_plans = head_job.result()
    print("Plant A alone, true revenue:", head_revenue)

    main_result, (plans, prices, inflow) = solved[0]
    results = {
        "local_inflow_fraction": LOCAL_INFLOW_FRACTION,
        "travel_time_hours": TRAVEL_TIME_HOURS,
        "plant_A_alone_true_revenue": head_revenue,
        "energy_per_hm3_MWh": {p: energy_per_hm3(p) for p in PLANTS},
        "main_week": main_result,
        "other_cases": [result for result, _ in solved[1:]],
        "wall_seconds": time.perf_counter() - start,
    }
    if quick:
        return  # only print; keep the files of the full study
    (RESULTS_FOLDER / "cascade.json").write_text(json.dumps(results, indent=2))
    save_schedule(plans, head_plans, prices, inflow, TRAVEL_TIME_HOURS)
    cascade_charts.make_all()
    print(f"Saved results to {RESULTS_FOLDER} in {results['wall_seconds']:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="main week only")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    main(arguments.quick, arguments.workers)
