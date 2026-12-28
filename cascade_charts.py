"""Draw the cascade figures from the saved results.

No optimization happens here, so the figures can be redrawn in seconds:

    python cascade_charts.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cascade_plants import (
    LOCAL_INFLOW_FRACTION,
    PLANTS,
    TRAVEL_TIME_HOURS,
    calculate_head,
    calculate_true_power,
    make_power_breakpoints,
)
from cascade_plants import POWER_CONVERSION


RESULTS_FOLDER = Path(__file__).resolve().parent / "results" / "cascade"
FIGURES = RESULTS_FOLDER / "figures"

# One color per thing, the same in every figure.
PLANT_A, PLANT_B = "#257de0", "#f47230"
SEPARATE, TOGETHER = "#00b894", "#6a4ce2"
GRAY, INK, LIGHT = "#8a8a8a", "#191919", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": LIGHT,
        "legend.frameon": False,
    }
)


def save(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def mark_days(axis):
    for hour in range(0, 169, 24):
        axis.axvline(hour, color=LIGHT, linewidth=0.8, zorder=0)
    axis.set_xticks(
        np.arange(12, 168, 24), [f"Nov {day}" for day in range(4, 11)]
    )
    axis.tick_params(axis="x", length=0)
    axis.set_xlim(0, 168)


def draw_system():
    """Side view of the river with both plants."""

    figure, axis = plt.subplots(figsize=(10, 3.6))
    water, ground = "#bcd8f5", "#d9d2c5"
    axis.fill(
        [0, 3.0, 3.4, 6.6, 6.6, 7.0, 10, 10, 0],
        [2.2, 2.2, 1.55, 1.35, 0.85, 0.4, 0.3, 0, 0],
        color=ground,
        zorder=1,
    )
    axis.fill([0, 3.0, 3.0, 0], [2.2, 2.2, 3.4, 3.4], color=water, zorder=2)
    axis.fill(
        [3.4, 4.7, 5.2, 6.6, 6.6, 4.7, 3.4],
        [1.55, 1.47, 0.95, 0.85, 1.95, 1.62, 1.75],
        color=water,
        zorder=2,
    )
    axis.fill([7.0, 10, 10, 7.0], [0.4, 0.3, 0.5, 0.6], color=water, zorder=2)
    axis.fill([3.0, 3.18, 3.4, 3.0], [3.6, 3.6, 1.55, 1.55], color=GRAY, zorder=3)
    axis.fill([6.6, 6.78, 7.0, 6.6], [2.1, 2.1, 0.4, 0.4], color=GRAY, zorder=3)
    axis.scatter([3.3], [1.72], s=190, color=PLANT_A, edgecolor="white", linewidth=2, zorder=4)
    axis.scatter([6.9], [0.6], s=190, color=PLANT_B, edgecolor="white", linewidth=2, zorder=4)

    axis.text(1.5, 2.95, "Reservoir A", ha="center", weight="bold")
    axis.text(1.5, 2.6, "1 to 4 hm³", ha="center")
    axis.text(3.45, 2.75, "Plant A: 2 turbines, up to 25 m³/s\nhead 22 to 28 m", va="center")
    axis.text(5.9, 1.42, "Reservoir B", ha="center", weight="bold")
    axis.text(5.9, 1.12, "0.5 to 1 hm³", ha="center")
    axis.text(7.15, 1.55, "Plant B: 2 turbines, up to 23 m³/s\nhead 15.5 to 16.5 m", va="center")
    axis.annotate("", (4.6, 1.16), (3.5, 1.26), arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.6}, zorder=5)
    axis.text(4.05, 0.86, f"travel time {TRAVEL_TIME_HOURS} h", ha="center", zorder=5)
    axis.annotate("River inflow", (0.1, 3.45), (0.1, 4.05), ha="left", arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.6})
    axis.annotate("Side streams", (4.7, 1.72), (4.7, 2.15), ha="center", arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.6})
    axis.set(xlim=(0, 10), ylim=(0, 4.3))
    axis.axis("off")
    save(figure, "system")


def draw_schedule(table):
    """The joint plan for the main week."""

    hours = np.arange(168)
    flow_a = table["together_A_flow_unit_1"] + table["together_A_flow_unit_2"]
    flow_b = table["together_B_flow_unit_1"] + table["together_B_flow_unit_2"]
    into_b = (
        table["together_water_arriving_at_B"]
        + LOCAL_INFLOW_FRACTION * table["river_inflow_A"]
    )
    figure, axes = plt.subplots(
        4, 1, figsize=(10, 9), sharex=True, height_ratios=[1, 1.2, 1.2, 1.2]
    )
    axes[0].step(hours, table["price"], where="post", color=INK, linewidth=1.4)
    axes[0].set(title="Electricity price", ylabel="$/MWh", ylim=(0, None))

    for axis, flow, water, color, name, label in [
        (axes[1], flow_a, table["river_inflow_A"], PLANT_A, "A", "Water coming in (river)"),
        (axes[2], flow_b, into_b, PLANT_B, "B", "Water coming in (from A + side streams)"),
    ]:
        axis.fill_between(hours, flow, step="post", color=color, alpha=0.75, linewidth=0, label=f"Turbine flow at plant {name}")
        axis.step(hours, water, where="post", color=INK, linewidth=1.3, label=label)
        axis.set(title=f"Plant {name}", ylabel="m³/s", ylim=(0, 36))
        axis.legend(loc="upper right", ncols=2, fontsize=9)

    for plant, color in [("A", PLANT_A), ("B", PLANT_B)]:
        reservoir = PLANTS[plant]["reservoir"]
        low, high = reservoir["minimum_storage"], reservoir["maximum_storage"]
        percent = 100 * (table[f"together_{plant}_storage"] - low) / (high - low)
        axes[3].plot(hours + 1, percent, color=color, linewidth=2, label=f"Reservoir {plant}")
    axes[3].set(title="How full each reservoir is (0% = lowest allowed level)", ylabel="%", ylim=(-3, 125), yticks=[0, 25, 50, 75, 100])
    axes[3].legend(loc="upper right", ncols=2, fontsize=9)
    for axis in axes:
        mark_days(axis)
    figure.tight_layout()
    save(figure, "schedule")


def draw_travel_time(table):
    """The same water, leaving A and arriving at B."""

    first, last = 36, 60
    hours = np.arange(first, last + 1)
    leaving = (
        table["together_A_flow_unit_1"]
        + table["together_A_flow_unit_2"]
        + table["together_A_spill"]
    )[first : last + 1]
    arriving = table["together_water_arriving_at_B"][first : last + 1]
    figure, axis = plt.subplots(figsize=(10, 3.4))
    axis.step(hours, leaving, where="post", color=PLANT_A, linewidth=2, label="Leaving plant A")
    axis.step(hours, arriving, where="post", color=PLANT_B, linewidth=2, label="Arriving at reservoir B")
    jump = first + int(np.argmax(np.diff(leaving.values))) + 1
    height = 0.5 * (leaving[jump] + leaving[jump - 1])
    axis.annotate("", (jump + TRAVEL_TIME_HOURS, height), (jump, height), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.4})
    axis.text(jump + TRAVEL_TIME_HOURS + 0.4, height, f"{TRAVEL_TIME_HOURS} hours later", va="center")
    ticks = np.arange(first, last + 1, 3)
    axis.set_xticks(ticks, [f"{t % 24:02d}:00" for t in ticks])
    axis.set(title="The same water passes both plants, Nov 5 to 6", ylabel="Flow (m³/s)", ylim=(0, 32), xlim=(first, last))
    axis.legend(loc="upper right", ncols=2)
    save(figure, "travel_time")


def draw_revenue(main_week):
    """Result of the three ways, and who wins when planning together."""

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1.2, 1])
    names = ["run_of_river", "separate", "together"]
    parts = [
        ("Plant A", PLANT_A, [main_week[n]["A"]["revenue"] for n in names]),
        ("Plant B", PLANT_B, [main_week[n]["B"]["revenue"] for n in names]),
        ("Leftover water", "#c4c4c4", [main_week[n]["leftover_credit"] for n in names]),
    ]
    bottom = np.zeros(3)
    for label, color, values in parts:
        values = np.array(values) / 1000
        axes[0].bar(range(3), values, 0.55, bottom=bottom, color=color, label=label)
        for x, value in enumerate(values):
            if value > 2:
                axes[0].text(x, bottom[x] + value / 2, f"{value:.1f}", ha="center", va="center", color="white" if label == "Plant A" else INK)
        bottom += values
    for x, value in enumerate(bottom):
        axes[0].text(x, value + 0.8, f"{value:.1f}", ha="center", weight="bold")
    axes[0].set_xticks(range(3), ["Run-of-river", "Separate plans", "Planned together"])
    axes[0].set(title="Revenue, Nov 4 to 10", ylabel="Thousand $", ylim=(0, 75))
    axes[0].legend(loc="upper left", ncols=3, fontsize=9, columnspacing=1.2)

    change = [np.subtract(values[2], values[1]) for _, _, values in parts]
    change.append(sum(change))
    colors = [color for _, color, _ in parts] + [TOGETHER]
    axes[1].bar(range(4), change, 0.55, color=colors)
    span = max(np.abs(change))
    for x, value in enumerate(change):
        sign = "" if abs(value) < 0.5 else "+" if value > 0 else "-"
        axes[1].text(x, value + (0.04 if value >= 0 else -0.04) * span, f"{sign}${abs(value):,.0f}", ha="center", va="bottom" if value >= 0 else "top", weight="bold")
    axes[1].axhline(0, color=GRAY, linewidth=1)
    axes[1].set_xticks(range(4), ["Plant A", "Plant B", "Leftover\nwater", "Total"])
    axes[1].set(title="Change when planned together", ylabel="$ in the week", ylim=(-1.3 * span, 1.3 * span))
    figure.tight_layout(w_pad=3)
    save(figure, "revenue")


def draw_reservoir_b(table, main_week):
    """Reservoir B under the two plans."""

    hours = np.arange(1, 169)
    figure, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, height_ratios=[1.7, 1])
    for name, color, label in [
        ("separate", SEPARATE, "Separate plans"),
        ("together", TOGETHER, "Planned together"),
    ]:
        axes[0].plot(hours, table[f"{name}_B_storage"], color=color, linewidth=2, label=label)
        spill = main_week[name]["B"]["spill_hm3"]
        axes[1].step(hours - 1, table[f"{name}_B_spill"], where="post", color=color, linewidth=2, label=f"{label}: {spill:.2f} hm³ lost")
    reservoir = PLANTS["B"]["reservoir"]
    for key, text in [("maximum_storage", "full"), ("minimum_storage", "lowest level")]:
        axes[0].axhline(reservoir[key], color=GRAY, linestyle="--", linewidth=1)
        axes[0].text(169, reservoir[key], text, va="center", color="#666666")
    axes[0].set(title="Water stored in reservoir B", ylabel="hm³", ylim=(0.45, 1.14))
    axes[1].set(title="Water spilled at plant B (passes without making power)", ylabel="m³/s", ylim=(0, None))
    for axis in axes:
        axis.legend(loc="upper right", ncols=2)
        mark_days(axis)
    axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.35)
    figure.tight_layout()
    save(figure, "reservoir_b")


def draw_when_it_matters(results):
    """Gain of planning together for all cases, on one common scale."""

    cases = {case["name"]: case for case in results["other_cases"]}
    main = results["main_week"]["gain_of_planning_together_percent"]

    def gain(name):
        return cases[name]["gain_of_planning_together_percent"] if name in cases else main

    groups = [
        ("Four different weeks", "Week starting", [(f"Nov {int(n[-2:])}", gain(n)) for n in cases if n.startswith("week")]),
        ("Travel time from A to B", "Hours", [(str(h), gain(f"travel time {h} h")) for h in (1, 3, 6, 12)]),
        ("Usable storage at plant B", "hm³", [(str(s), gain(f"reservoir B {s} hm3")) for s in (0.1, 0.25, 0.5, 1.0)]),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for axis, (title, label, points) in zip(axes, groups):
        names, values = zip(*points)
        axis.bar(names, values, 0.55, color=TOGETHER)
        for x, value in enumerate(values):
            axis.text(x, value + 0.02, f"{value:.2f}", ha="center")
        axis.set(title=title, xlabel=label, ylim=(0, 1.05))
        axis.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Extra revenue from\nplanning together (%)")
    figure.tight_layout()
    save(figure, "when_it_matters")


def draw_head_method(table, revenue):
    """Plant A alone: what changes when the model sees the value of head."""

    hours = np.arange(1, 169)
    figure, axis = plt.subplots(figsize=(10, 3.6))
    for name, color, label in [("old", GRAY, "Old method"), ("new", PLANT_A, "New method")]:
        axis.plot(hours, table[f"A_alone_{name}_method_storage"], color=color, linewidth=2, label=f"{label}: ${revenue[name]:,.0f}")
    axis.axhline(4, color=GRAY, linestyle="--", linewidth=1)
    axis.text(169, 4, "full", va="center", color="#666666")
    axis.set(title="Plant A alone: water stored in reservoir A", ylabel="hm³", ylim=(0.9, 4.9))
    axis.legend(loc="upper right", ncols=2)
    mark_days(axis)
    save(figure, "head_method")


def draw_formulas():
    """The physics of the model: head, efficiency and the power curve."""

    turbine = PLANTS["A"]["turbines"][1]
    head_a = PLANTS["A"]["reservoir"]["reference_head"]
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(12, 3.7))

    for plant, color in [("A", PLANT_A), ("B", PLANT_B)]:
        reservoir = PLANTS[plant]["reservoir"]
        storage = np.array(
            [reservoir["minimum_storage"], reservoir["maximum_storage"]]
        )
        head = calculate_head(reservoir, storage)
        left.plot(storage, head, color=color, linewidth=2, marker="o")
        left.text(storage[1] + 0.12, head[1], f"Plant {plant}", va="center")
    left.set(title="Head", xlabel="Storage (hm³)", ylabel="m", xlim=(0, 5), ylim=(0, 32))

    flow = np.linspace(turbine["minimum_flow"], turbine["maximum_flow"], 200)
    power = calculate_true_power(turbine, flow, head_a)
    efficiency = 100 * power / (POWER_CONVERSION * flow * head_a)
    best = turbine["best_flow_ratio"] * turbine["maximum_flow"]
    middle.plot(flow, efficiency, color=PLANT_A, linewidth=2)
    middle.plot(best, 100 * turbine["maximum_efficiency"], "o", color=PLANT_A)
    middle.annotate(
        f"best: {100 * turbine['maximum_efficiency']:.0f}% at {best:.0f} m³/s",
        (best, 100 * turbine["maximum_efficiency"]),
        xytext=(0, 9), textcoords="offset points", ha="center",
    )
    middle.set(title="Efficiency, turbine 1 of plant A", xlabel="Flow (m³/s)", ylabel="%", xlim=(0, 16), ylim=(70, 97))

    points, powers = make_power_breakpoints(turbine, head_a)
    right.axvspan(0.15, turbine["minimum_flow"], color=LIGHT, alpha=0.6, linewidth=0)
    right.text(2.5, 1.9, "not\nallowed", ha="center", va="center", color="#666666")
    right.plot(flow, power, color=INK, linewidth=1, label="Exact curve")
    right.plot(points, powers, color=PLANT_A, linewidth=2, marker="o", linestyle="--", label="4 straight pieces")
    right.plot(0, 0, "o", color=PLANT_A, clip_on=False)
    right.set(title=f"Power at {head_a:.0f} m head", xlabel="Flow (m³/s)", ylabel="MW", xlim=(0, 16), ylim=(0, 4.2))
    right.legend(loc="upper left")
    figure.tight_layout(w_pad=2.5)
    save(figure, "formulas")


def make_all():
    results = json.loads((RESULTS_FOLDER / "cascade.json").read_text())
    table = pd.read_csv(RESULTS_FOLDER / "schedule_cascade.csv")
    draw_system()
    draw_formulas()
    draw_schedule(table)
    draw_travel_time(table)
    draw_revenue(results["main_week"])
    draw_reservoir_b(table, results["main_week"])
    draw_when_it_matters(results)
    draw_head_method(table, results["plant_A_alone_true_revenue"])


if __name__ == "__main__":
    make_all()
