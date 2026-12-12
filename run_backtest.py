"""Run a four-week historical rolling-horizon backtest.

Every simulated day follows four simple steps:

1. forecast inflow from today until the end of the week;
2. optimize that remaining horizon;
3. implement only the first 24 hours;
4. update storage and optimize again the next day.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import charts
import data_inputs
import optimization
from plant import FLOW_TO_STORAGE, RESERVOIR, TURBINES, calculate_head


RESULTS_FOLDER = Path(__file__).resolve().parent / "results"
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
UNITS = list(TURBINES)


def simulate_one_day(planned_flow, actual_inflow, initial_storage):
    """Apply 24 planned flows to actual inflow and update reservoir storage.

    If there is not enough water, turbine flows are reduced. If there is too
    much water, the excess is spilled.
    """

    realized_flow = planned_flow.copy()
    number_of_hours = len(actual_inflow)
    storage = np.zeros(number_of_hours)
    spill = np.zeros(number_of_hours)
    total_flow_cut = 0.0
    previous_storage = initial_storage

    for hour in range(number_of_hours):
        planned_total_flow = realized_flow[:, hour].sum()
        new_storage = previous_storage + FLOW_TO_STORAGE * (
            actual_inflow[hour] - planned_total_flow
        )

        # Reduce generation when the plan would empty the reservoir too far.
        if new_storage < RESERVOIR["minimum_storage"]:
            water_available_for_generation = max(
                (previous_storage - RESERVOIR["minimum_storage"])
                / FLOW_TO_STORAGE
                + actual_inflow[hour],
                0.0,
            )
            scale = (
                water_available_for_generation / planned_total_flow
                if planned_total_flow > 0
                else 0.0
            )

            for unit_index, unit in enumerate(UNITS):
                realized_flow[unit_index, hour] *= scale

                # A turbine cannot run below its stable minimum flow.
                if (
                    realized_flow[unit_index, hour]
                    < TURBINES[unit]["minimum_flow"]
                ):
                    realized_flow[unit_index, hour] = 0.0

            total_flow_cut += (
                planned_total_flow - realized_flow[:, hour].sum()
            )
            new_storage = previous_storage + FLOW_TO_STORAGE * (
                actual_inflow[hour] - realized_flow[:, hour].sum()
            )

        # Spill water when the reservoir would exceed maximum storage.
        if new_storage > RESERVOIR["maximum_storage"]:
            spill[hour] = (
                new_storage - RESERVOIR["maximum_storage"]
            ) / FLOW_TO_STORAGE
            new_storage = RESERVOIR["maximum_storage"]

        storage[hour] = new_storage
        previous_storage = new_storage

    return {
        "flow": realized_flow,
        "storage": storage,
        "spill": spill,
        "total_flow_cut": total_flow_cut,
    }


def solve_rolling_horizon(
    prices,
    actual_inflow,
    forecast_method="persistence",
    inflow_before_week=None,
):
    """Re-optimize each day and simulate the committed 24-hour decisions."""

    number_of_hours = len(prices)
    number_of_units = len(UNITS)

    state = optimization.make_initial_state()
    realized_flow = np.zeros((number_of_units, number_of_hours))
    realized_storage = np.zeros(number_of_hours)
    realized_spill = np.zeros(number_of_hours)
    planned_starts = np.zeros((number_of_units, number_of_hours))
    total_flow_cut = 0.0
    total_solver_time = 0.0

    for day in range(7):
        first_hour = 24 * day
        remaining_hours = number_of_hours - first_hour

        if forecast_method == "persistence":
            if day == 0:
                most_recent_inflow = inflow_before_week
            else:
                most_recent_inflow = actual_inflow[first_hour - 1]
            forecast_inflow = np.full(remaining_hours, most_recent_inflow)
        elif forecast_method == "perfect":
            forecast_inflow = actual_inflow[first_hour:]
        else:
            raise ValueError(
                "forecast_method must be 'persistence' or 'perfect'"
            )

        # Use the current reservoir head as a constant approximation during
        # this daily re-optimization.
        current_head_factor = (
            calculate_head(state["initial_storage"])
            / RESERVOIR["reference_head"]
        )
        head_factors = np.full(remaining_hours, current_head_factor)

        model = optimization.build_model(
            prices[first_hour:],
            forecast_inflow,
            head_factors=head_factors,
            initial_state=state,
            final_storage_penalty=1e5,
        )
        solve_result = optimization.solve_model(
            model,
            relative_gap=1e-3,
            time_limit_seconds=120,
        )
        total_solver_time += solve_result["wall_seconds"]
        plan = optimization.extract_schedule(model)

        day_result = simulate_one_day(
            plan["flow"][:, :24],
            actual_inflow[first_hour : first_hour + 24],
            state["initial_storage"],
        )

        day_slice = slice(first_hour, first_hour + 24)
        realized_flow[:, day_slice] = day_result["flow"]
        realized_storage[day_slice] = day_result["storage"]
        realized_spill[day_slice] = day_result["spill"]
        planned_starts[:, day_slice] = plan["started"][:, :24]
        total_flow_cut += day_result["total_flow_cut"]

        # Carry the reservoir level and recent turbine history into tomorrow's
        # optimization. The final hour of today becomes tomorrow's initial state.
        state = {
            "initial_storage": float(day_result["storage"][-1]),
            "target_final_storage": RESERVOIR["target_final_storage"],
            "initial_on": {
                unit: int(round(plan["is_on"][unit_index, 23]))
                for unit_index, unit in enumerate(UNITS)
            },
            "previous_starts": {
                unit: list(plan["started"][unit_index, :24])
                for unit_index, unit in enumerate(UNITS)
            },
            "previous_stops": {
                unit: list(plan["stopped"][unit_index, :24])
                for unit_index, unit in enumerate(UNITS)
            },
        }

    realized_schedule = {
        "flow": realized_flow,
        "storage": realized_storage,
        "spill": realized_spill,
        "started": planned_starts,
    }
    true_result = optimization.evaluate_true_revenue(realized_schedule, prices)

    performance = {
        "revenue": true_result["revenue"],
        "energy_MWh": float(true_result["power"].sum()),
        "final_storage": float(realized_storage[-1]),
        "spill_hm3": float(realized_spill.sum() * FLOW_TO_STORAGE),
        "flow_cut_m3s_hours": float(total_flow_cut),
        "starts": planned_starts.sum(axis=1).tolist(),
        "solve_time_seconds": total_solver_time,
    }
    return performance, realized_schedule


def get_revenue(result):
    """Read revenue from either a number or a case-result dictionary."""

    return result["revenue"] if isinstance(result, dict) else result


def run_backtest():
    """Run the four historical weeks and save JSON results and a figure."""

    price_days = [f"202611{day:02d}" for day in range(3, 31)]
    all_prices = data_inputs.load_hourly_prices(price_days)
    all_inflows = data_inputs.load_four_week_inflow()

    if not (all_prices.index == all_inflows.index).all():
        raise ValueError("Price and inflow timestamps do not match")

    data_checks = data_inputs.check_input_data(all_prices, all_inflows)
    print("Data checks:", data_checks)

    weekly_results = []
    final_week_schedules = None
    backtest_start = time.perf_counter()

    for week in range(4):
        first_hour = 168 * week
        last_hour = first_hour + 168
        prices = all_prices.values[first_hour:last_hour]
        actual_inflow = all_inflows.values[first_hour:last_hour]
        inflow_before_week = (
            all_inflows.values[first_hour - 1]
            if week > 0
            else all_inflows.values[0]
        )

        # Benchmark 1: know the entire week's inflow before making decisions.
        _, perfect_schedule, head_history = (
            optimization.solve_with_head_iteration(prices, actual_inflow)
        )
        perfect_result = optimization.evaluate_true_revenue(
            perfect_schedule,
            prices,
        )

        # Benchmark 2: operate without shifting water between hours.
        run_of_river_model = optimization.build_model(
            prices,
            actual_inflow,
            run_of_river=True,
        )
        optimization.solve_model(run_of_river_model)
        run_of_river_schedule = optimization.extract_schedule(
            run_of_river_model
        )
        run_of_river_revenue = optimization.evaluate_true_revenue(
            run_of_river_schedule,
            prices,
        )["revenue"]

        # Realistic case: tomorrow's forecast equals the latest observed inflow.
        rolling_persistence, rolling_schedule = solve_rolling_horizon(
            prices,
            actual_inflow,
            forecast_method="persistence",
            inflow_before_week=inflow_before_week,
        )

        # Diagnostic case: re-plan daily, but give each solve perfect inflow.
        rolling_perfect, _ = solve_rolling_horizon(
            prices,
            actual_inflow,
            forecast_method="perfect",
            inflow_before_week=inflow_before_week,
        )

        week_result = {
            "week": week + 1,
            "start": str(all_prices.index[first_hour].date()),
            "mean_price": float(prices.mean()),
            "mean_inflow": float(actual_inflow.mean()),
            "inflow_range": [
                float(actual_inflow.min()),
                float(actual_inflow.max()),
            ],
            "perfect_foresight": perfect_result["revenue"],
            "perfect_foresight_final_storage": float(
                perfect_schedule["storage"][-1]
            ),
            "head_iterations": head_history,
            "rolling_persistence": rolling_persistence,
            "rolling_perfect_forecast": rolling_perfect,
            "run_of_river": run_of_river_revenue,
        }
        week_result["capture_persistence_percent"] = (
            100
            * rolling_persistence["revenue"]
            / perfect_result["revenue"]
        )
        week_result["capture_perfect_forecast_percent"] = (
            100 * rolling_perfect["revenue"] / perfect_result["revenue"]
        )
        week_result["persistence_gain_vs_run_of_river_percent"] = (
            100
            * (rolling_persistence["revenue"] - run_of_river_revenue)
            / run_of_river_revenue
        )
        weekly_results.append(week_result)

        print(
            f"Week {week + 1}: perfect foresight "
            f"${perfect_result['revenue']:.0f}, rolling persistence "
            f"${rolling_persistence['revenue']:.0f}"
        )

        if week == 3:
            final_week_schedules = {
                "perfect_foresight": perfect_schedule,
                "rolling": rolling_schedule,
            }

    def total_revenue(case_name):
        return sum(get_revenue(result[case_name]) for result in weekly_results)

    summary = {
        "weeks": 4,
        "wall_seconds": time.perf_counter() - backtest_start,
        "data_checks": data_checks,
        "total_perfect_foresight": total_revenue("perfect_foresight"),
        "total_rolling_persistence": total_revenue("rolling_persistence"),
        "total_rolling_perfect_forecast": total_revenue(
            "rolling_perfect_forecast"
        ),
        "total_run_of_river": total_revenue("run_of_river"),
    }
    summary["capture_persistence_percent"] = (
        100
        * summary["total_rolling_persistence"]
        / summary["total_perfect_foresight"]
    )
    summary["capture_perfect_forecast_percent"] = (
        100
        * summary["total_rolling_perfect_forecast"]
        / summary["total_perfect_foresight"]
    )
    summary["rolling_gain_vs_run_of_river_percent"] = (
        100
        * (
            summary["total_rolling_persistence"]
            - summary["total_run_of_river"]
        )
        / summary["total_run_of_river"]
    )

    output = {"summary": summary, "weeks": weekly_results}
    result_file = RESULTS_FOLDER / "backtest.json"
    result_file.write_text(json.dumps(output, indent=2, default=float))
    charts.make_backtest_chart(
        RESULTS_FOLDER,
        weekly_results,
        final_week_schedules,
    )
    pd.DataFrame(
        {
            "hour_start_EST": all_prices.index[-168:],
            "storage_perfect_foresight": final_week_schedules[
                "perfect_foresight"
            ]["storage"],
            "storage_rolling_persistence": final_week_schedules["rolling"][
                "storage"
            ],
        }
    ).to_csv(RESULTS_FOLDER / "backtest_final_week.csv", index=False)

    print(json.dumps(summary, indent=2, default=float))
    print(f"Saved backtest to {result_file}")
    return output


if __name__ == "__main__":
    run_backtest()
