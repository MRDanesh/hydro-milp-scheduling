"""Run the complete weekly hydropower scheduling study.

For a quick test:

    python run_project.py --scenarios 3

For the full study:

    python run_project.py
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

import charts
import data_inputs
import optimization
from plant import FLOW_TO_STORAGE, RESERVOIR, TURBINES


RESULTS_FOLDER = Path(__file__).resolve().parent / "results"
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)


def summarize_schedule(schedule, model_objective, prices, extra=None):
    """Return the main performance numbers for one solved schedule."""

    true_result = optimization.evaluate_true_revenue(schedule, prices)
    true_power = true_result["power"]
    head = true_result["head"]

    summary = {
        "model_objective": model_objective,
        "true_revenue": true_result["revenue"],
        "energy_MWh": float(true_power.sum()),
        "starts": schedule["started"].sum(axis=1).tolist(),
        "hours_on": schedule["is_on"].sum(axis=1).tolist(),
        "spill_hm3": float(schedule["spill"].sum() * FLOW_TO_STORAGE),
        "final_storage": float(schedule["storage"][-1]),
        "minimum_storage_reached": float(schedule["storage"].min()),
        "head_range": [float(head.min()), float(head.max())],
        "average_price_when_generating": float(
            (true_power.sum(axis=0) * prices).sum()
            / max(true_power.sum(), 1e-9)
        ),
    }

    if extra:
        summary.update(extra)
    return summary


def run_main_study(number_of_scenarios):
    """Run every case and return all results."""

    price_series = data_inputs.load_hourly_prices()
    inflow_series = data_inputs.load_weekly_inflow()
    prices = price_series.values
    inflows = inflow_series.values

    results = {
        "data_checks": data_inputs.check_input_data(
            price_series,
            inflow_series,
        )
    }
    print("Data checks:", results["data_checks"])

    # Case 1: run-of-river benchmark. Storage cannot move between hours.
    model = optimization.build_model(prices, inflows, run_of_river=True)
    solve_result = optimization.solve_model(model)
    run_of_river_schedule = optimization.extract_schedule(model)
    results["run_of_river"] = summarize_schedule(
        run_of_river_schedule,
        solve_result["objective"],
        prices,
        extra={
            "status": solve_result["status"],
            "wall_seconds": solve_result["wall_seconds"],
        },
    )
    print("Finished case 1: run-of-river")

    # Case 2: LP relaxation. Binary variables may take fractional values.
    model = optimization.build_model(prices, inflows)
    solve_result = optimization.solve_model(
        model,
        relax_binary_variables=True,
    )
    relaxed_schedule = optimization.extract_schedule(model)
    fractional_statuses = (
        (relaxed_schedule["is_on"] > 1e-4)
        & (relaxed_schedule["is_on"] < 1 - 1e-4)
    )
    results["lp_relaxation"] = {
        "status": solve_result["status"],
        "objective": solve_result["objective"],
        "wall_seconds": solve_result["wall_seconds"],
        "fractional_on_variables": int(fractional_statuses.sum()),
    }
    print("Finished case 2: LP relaxation")

    # Case 3: regular MILP using a constant 25 m head.
    model = optimization.build_model(prices, inflows)
    solve_result = optimization.solve_model(model)
    fixed_head_schedule = optimization.extract_schedule(model)
    number_of_binary_variables = sum(
        variable.is_binary()
        for variable in model.component_data_objects(ctype=pyo.Var)
    )
    results["milp_fixed_head"] = summarize_schedule(
        fixed_head_schedule,
        solve_result["objective"],
        prices,
        extra={
            "status": solve_result["status"],
            "best_bound": solve_result["best_bound"],
            "wall_seconds": solve_result["wall_seconds"],
            "number_of_variables": model.nvariables(),
            "number_of_constraints": model.nconstraints(),
            "number_of_binary_variables": number_of_binary_variables,
        },
    )
    print("Finished case 3: fixed-head MILP")

    # Case 4: update head from storage until the result stabilizes.
    model, head_iterated_schedule, head_history = (
        optimization.solve_with_head_iteration(prices, inflows)
    )
    results["milp_head_iterated"] = summarize_schedule(
        head_iterated_schedule,
        head_history[-1]["objective"],
        prices,
        extra={"iterations": head_history},
    )
    true_head_result = optimization.evaluate_true_revenue(
        head_iterated_schedule,
        prices,
    )
    base_head_factors = (
        true_head_result["head"] / RESERVOIR["reference_head"]
    )
    print(
        "Finished case 4: head iteration in",
        len(head_history),
        "MILP solves",
    )

    # Case 5: repeat the solve with different start-up costs.
    original_startup_costs = {
        unit: TURBINES[unit]["startup_cost"] for unit in TURBINES
    }
    startup_sensitivity = []
    try:
        for multiplier in [0, 1, 5, 20]:
            for unit in TURBINES:
                TURBINES[unit]["startup_cost"] = (
                    original_startup_costs[unit] * multiplier
                )

            model = optimization.build_model(
                prices,
                inflows,
                head_factors=base_head_factors,
            )
            solve_result = optimization.solve_model(model)
            schedule = optimization.extract_schedule(model)
            true_revenue = optimization.evaluate_true_revenue(
                schedule,
                prices,
            )["revenue"]
            startup_sensitivity.append(
                {
                    "startup_cost_multiplier": multiplier,
                    "starts": schedule["started"].sum(axis=1).tolist(),
                    "objective": solve_result["objective"],
                    "true_revenue": true_revenue,
                    "wall_seconds": solve_result["wall_seconds"],
                }
            )
    finally:
        for unit in TURBINES:
            TURBINES[unit]["startup_cost"] = original_startup_costs[unit]

    results["sensitivity_startup_cost"] = startup_sensitivity
    print("Finished case 5: start-up-cost sensitivity")

    # Case 6: repeat with different required final storage levels.
    original_target = RESERVOIR["target_final_storage"]
    final_storage_sensitivity = []
    try:
        for target in [1.5, 2.5, 3.5]:
            RESERVOIR["target_final_storage"] = target
            model = optimization.build_model(
                prices,
                inflows,
                head_factors=base_head_factors,
            )
            solve_result = optimization.solve_model(model)
            schedule = optimization.extract_schedule(model)
            true_result = optimization.evaluate_true_revenue(schedule, prices)
            final_storage_sensitivity.append(
                {
                    "target_final_storage": target,
                    "true_revenue": true_result["revenue"],
                    "energy_MWh": float(true_result["power"].sum()),
                }
            )
    finally:
        RESERVOIR["target_final_storage"] = original_target

    results["sensitivity_end_storage"] = final_storage_sensitivity
    print("Finished case 6: end-storage sensitivity")

    # Case 7: compare HiGHS and Gurobi on shorter windows.
    solver_comparison = []
    for solver_name in ["highs", "gurobi"]:
        for hours in [24, 48]:
            try:
                model = optimization.build_model(
                    prices[:hours],
                    inflows[:hours],
                )
                solve_result = optimization.solve_model(
                    model,
                    solver_name=solver_name,
                )
                solver_comparison.append(
                    {
                        "solver": solver_name,
                        "hours": hours,
                        **solve_result,
                        "number_of_variables": model.nvariables(),
                    }
                )
            except Exception as error:
                solver_comparison.append(
                    {
                        "solver": solver_name,
                        "hours": hours,
                        "status": "error",
                        "error": str(error)[:200],
                    }
                )

    model = optimization.build_model(prices, inflows)
    solve_result = optimization.solve_model(model, solver_name="highs")
    solver_comparison.append(
        {
            "solver": "highs",
            "hours": 168,
            **solve_result,
            "number_of_variables": model.nvariables(),
        }
    )
    results["solver_comparison"] = solver_comparison
    print("Finished case 7: solver comparison")

    # Case 8: solve uncertain inflow scenarios with perfect foresight.
    ar1_model = data_inputs.fit_hourly_ar1(
        data_inputs.load_daily_flow_history()
    )
    results["inflow_noise_model"] = ar1_model
    inflow_scenarios = data_inputs.make_inflow_scenarios(
        inflow_series,
        number_of_scenarios,
        ar1_model,
        seed=42,
    )

    scenario_results = []
    monte_carlo_start = time.perf_counter()
    for scenario_number, scenario_inflow in enumerate(inflow_scenarios):
        model = optimization.build_model(
            prices,
            scenario_inflow,
            head_factors=base_head_factors,
        )
        solve_result = optimization.solve_model(model, relative_gap=1e-3)
        schedule = optimization.extract_schedule(model)

        run_of_river_model = optimization.build_model(
            prices,
            scenario_inflow,
            run_of_river=True,
        )
        optimization.solve_model(run_of_river_model, relative_gap=1e-3)
        scenario_run_of_river = optimization.extract_schedule(run_of_river_model)

        result = {
            "scenario": scenario_number,
            "mean_inflow": float(scenario_inflow.mean()),
            "status": solve_result["status"],
            "revenue": optimization.evaluate_true_revenue(
                schedule,
                prices,
            )["revenue"],
            "run_of_river_revenue": optimization.evaluate_true_revenue(
                scenario_run_of_river,
                prices,
            )["revenue"],
            "spill_hm3": float(schedule["spill"].sum() * FLOW_TO_STORAGE),
            "starts": int(round(schedule["started"].sum())),
        }
        scenario_results.append(result)
        print(
            f"Scenario {scenario_number + 1}/{number_of_scenarios}: "
            f"optimized ${result['revenue']:.0f}, "
            f"run-of-river ${result['run_of_river_revenue']:.0f}"
        )

    optimized_revenues = np.array(
        [result["revenue"] for result in scenario_results]
    )
    run_of_river_revenues = np.array(
        [result["run_of_river_revenue"] for result in scenario_results]
    )
    percentage_gain = (
        (optimized_revenues - run_of_river_revenues)
        / run_of_river_revenues
        * 100
    )
    results["monte_carlo"] = {
        "number_of_scenarios": number_of_scenarios,
        "wall_seconds": time.perf_counter() - monte_carlo_start,
        "runs": scenario_results,
        "summary": {
            "mean_revenue": float(optimized_revenues.mean()),
            "revenue_p5": float(np.percentile(optimized_revenues, 5)),
            "revenue_p95": float(np.percentile(optimized_revenues, 95)),
            "run_of_river_mean": float(run_of_river_revenues.mean()),
            "mean_gain_percent": float(percentage_gain.mean()),
            "gain_p5_percent": float(np.percentile(percentage_gain, 5)),
            "gain_p95_percent": float(np.percentile(percentage_gain, 95)),
            "scenarios_with_spill": int(
                sum(result["spill_hm3"] > 1e-6 for result in scenario_results)
            ),
        },
    }
    print("Finished case 8: Monte Carlo study")

    charts.make_main_study_charts(
        RESULTS_FOLDER,
        prices,
        inflows,
        run_of_river_schedule,
        head_iterated_schedule,
        inflow_scenarios,
        scenario_results,
        results,
    )

    # Hourly schedules, for plotting or further analysis.
    head_iterated_true = optimization.evaluate_true_revenue(
        head_iterated_schedule, prices
    )
    pd.DataFrame(
        {
            "hour_start_EST": price_series.index,
            "price": prices,
            "inflow": inflows,
            "flow_unit_1": head_iterated_schedule["flow"][0],
            "flow_unit_2": head_iterated_schedule["flow"][1],
            "power_unit_1": head_iterated_true["power"][0],
            "power_unit_2": head_iterated_true["power"][1],
            "storage": head_iterated_schedule["storage"],
            "spill": head_iterated_schedule["spill"],
            "head": head_iterated_true["head"],
            "run_of_river_flow_unit_1": run_of_river_schedule["flow"][0],
            "run_of_river_flow_unit_2": run_of_river_schedule["flow"][1],
            "run_of_river_storage": run_of_river_schedule["storage"],
        }
    ).to_csv(RESULTS_FOLDER / "schedule_head_iterated.csv", index=False)

    result_file = RESULTS_FOLDER / "results.json"
    result_file.write_text(json.dumps(results, indent=2, default=float))
    print(f"Saved results to {result_file}")
    return results


def read_command_line():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios",
        type=int,
        default=50,
        help="number of Monte Carlo scenarios (default: 50)",
    )
    arguments = parser.parse_args()
    if arguments.scenarios < 1:
        parser.error("--scenarios must be at least 1")
    return arguments


if __name__ == "__main__":
    command_line = read_command_line()
    run_main_study(command_line.scenarios)
