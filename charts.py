"""Plotting functions for the main study and historical backtest."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plant import RESERVOIR, TURBINES, calculate_true_power, make_power_breakpoints


def make_main_study_charts(
    output_folder,
    prices,
    inflows,
    run_of_river_schedule,
    head_iterated_schedule,
    inflow_scenarios,
    monte_carlo_runs,
    results,
):
    """Create the three figures used in the main project report."""

    figure_folder = Path(output_folder) / "figures"
    figure_folder.mkdir(parents=True, exist_ok=True)
    hours = np.arange(len(prices))

    # Figure 1: optimized operating schedule.
    figure, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(hours, prices, "k", linewidth=1.2)
    axes[0].set_ylabel("Price ($/MWh)")
    axes[0].set_title("Optimal schedule with head iteration")

    unit_1_flow = head_iterated_schedule["flow"][0]
    unit_2_flow = head_iterated_schedule["flow"][1]
    axes[1].bar(hours, unit_1_flow, width=1, label="Unit 1")
    axes[1].bar(
        hours,
        unit_2_flow,
        width=1,
        bottom=unit_1_flow,
        label="Unit 2",
    )
    axes[1].plot(hours, inflows, "g", linewidth=1.5, label="River inflow")
    axes[1].set_ylabel("Flow (m³/s)")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(
        hours,
        head_iterated_schedule["storage"],
        color="tab:purple",
        label="Optimized storage",
    )
    axes[2].plot(
        hours,
        run_of_river_schedule["storage"],
        color="tab:gray",
        linestyle="--",
        label="Run-of-river storage",
    )
    axes[2].axhline(RESERVOIR["minimum_storage"], color="r", linestyle=":")
    axes[2].axhline(RESERVOIR["maximum_storage"], color="r", linestyle=":")
    axes[2].set_ylabel("Storage (hm³)")
    axes[2].set_xlabel("Hour of week")
    axes[2].legend(loc="upper right", fontsize=8)

    for axis in axes:
        for day in range(1, 7):
            axis.axvline(24 * day, color="0.85", linewidth=0.6, zorder=0)

    figure.tight_layout()
    figure.savefig(figure_folder / "schedule.png", dpi=150)
    plt.close(figure)

    # Figure 2: power curves and weekly revenue comparison.
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = ["tab:blue", "tab:orange"]

    for unit, color in zip(TURBINES, colors):
        turbine = TURBINES[unit]
        flows = np.linspace(
            turbine["minimum_flow"], turbine["maximum_flow"], 100
        )
        true_power = calculate_true_power(
            unit, flows, RESERVOIR["reference_head"]
        )
        axes[0].plot(
            flows,
            true_power,
            color=color,
            label=f"Unit {unit}: true curve",
        )
        flow_points, power_points = make_power_breakpoints(unit)
        axes[0].plot(
            flow_points[1:],
            power_points[1:],
            "o--",
            color=color,
            markersize=4,
            label=f"Unit {unit}: piecewise linear",
        )

    axes[0].set_xlabel("Flow (m³/s)")
    axes[0].set_ylabel("Power at 25 m head (MW)")
    axes[0].set_title("Power curves and linearization")
    axes[0].legend(fontsize=8)

    names = [
        "Run-of-river",
        "MILP fixed head",
        "MILP head iterated",
        "LP relaxation",
    ]
    true_values = [
        results["run_of_river"]["true_revenue"],
        results["milp_fixed_head"]["true_revenue"],
        results["milp_head_iterated"]["true_revenue"],
        results["lp_relaxation"]["objective"],
    ]
    modeled_values = [
        results["run_of_river"]["model_objective"],
        results["milp_fixed_head"]["model_objective"],
        results["milp_head_iterated"]["model_objective"],
        np.nan,
    ]
    positions = np.arange(len(names))
    axes[1].bar(
        positions - 0.2,
        np.array(modeled_values) / 1000,
        0.4,
        label="Model objective",
        color="0.7",
    )
    axes[1].bar(
        positions + 0.2,
        np.array(true_values) / 1000,
        0.4,
        label="Nonlinear revenue check",
        color="tab:green",
    )
    axes[1].set_xticks(positions, names, rotation=15, fontsize=8)
    axes[1].set_ylabel("Weekly revenue (thousand $)")
    axes[1].set_title("Revenue by model")
    axes[1].legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(figure_folder / "curves_and_revenue.png", dpi=150)
    plt.close(figure)

    # Figure 3: uncertain inflows and their revenue distribution.
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for scenario in inflow_scenarios[:30]:
        axes[0].plot(hours, scenario, color="tab:green", alpha=0.25, linewidth=0.8)
    axes[0].plot(hours, inflows, "k", linewidth=1.5, label="Observed week")
    axes[0].set_xlabel("Hour of week")
    axes[0].set_ylabel("Inflow (m³/s)")
    axes[0].set_title("Monte Carlo inflow scenarios")
    axes[0].legend(fontsize=8)

    optimized_revenue = np.array(
        [run["revenue"] for run in monte_carlo_runs]
    )
    run_of_river_revenue = np.array(
        [run["run_of_river_revenue"] for run in monte_carlo_runs]
    )
    axes[1].hist(
        optimized_revenue / 1000,
        bins=15,
        alpha=0.7,
        label="Optimized MILP",
    )
    axes[1].hist(
        run_of_river_revenue / 1000,
        bins=15,
        alpha=0.7,
        label="Run-of-river",
    )
    axes[1].set_xlabel("Weekly revenue (thousand $)")
    axes[1].set_ylabel("Number of scenarios")
    axes[1].set_title("Revenue under uncertain inflow")
    axes[1].legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(figure_folder / "monte_carlo.png", dpi=150)
    plt.close(figure)


def make_backtest_chart(output_folder, weekly_results, final_week):
    """Plot weekly revenues and final-week reservoir storage."""

    figure_folder = Path(output_folder) / "figures"
    figure_folder.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    week_positions = np.arange(1, 5)
    cases = [
        ("Run-of-river", "run_of_river", "0.6"),
        ("Rolling, persistence", "rolling_persistence", "tab:orange"),
        ("Rolling, perfect forecast", "rolling_perfect_forecast", "tab:blue"),
        ("Perfect foresight", "perfect_foresight", "tab:green"),
    ]

    for case_number, (label, key, color) in enumerate(cases):
        revenues = []
        for result in weekly_results:
            value = result[key]
            revenues.append(value["revenue"] if isinstance(value, dict) else value)
        axes[0].bar(
            week_positions + (case_number - 1.5) * 0.2,
            np.array(revenues) / 1000,
            0.2,
            label=label,
            color=color,
        )

    axes[0].set_xticks(
        week_positions,
        [result["start"] for result in weekly_results],
    )
    axes[0].set_ylabel("Weekly revenue (thousand $)")
    axes[0].set_title("Four-week historical backtest")
    axes[0].legend(fontsize=7)

    hours = np.arange(168)
    axes[1].plot(
        hours,
        final_week["perfect_foresight"]["storage"],
        color="tab:green",
        label="Perfect foresight",
    )
    axes[1].plot(
        hours,
        final_week["rolling"]["storage"],
        color="tab:orange",
        label="Rolling, persistence",
    )
    axes[1].axhline(RESERVOIR["minimum_storage"], color="r", linestyle=":")
    axes[1].axhline(RESERVOIR["maximum_storage"], color="r", linestyle=":")
    axes[1].set_xlabel("Hour of week")
    axes[1].set_ylabel("Storage (hm³)")
    axes[1].set_title("Storage trajectory in the final week")
    axes[1].legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(figure_folder / "backtest.png", dpi=150)
    plt.close(figure)
