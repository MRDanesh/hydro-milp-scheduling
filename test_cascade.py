"""Checks for the cascade model. Run: python test_cascade.py

The plan is checked with a plain hour-by-hour loop that does not use Pyomo, so
a mistake in the model cannot hide itself.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import cascade_model
import data_inputs
from cascade_plants import LOCAL_INFLOW_FRACTION, PLANTS, TRAVEL_TIME_HOURS
from cascade_plants import FLOW_TO_STORAGE

RESULTS = Path(__file__).resolve().parent / "results" / "cascade"


def test_delay():
    """Water released now arrives two hours later."""
    arriving = cascade_model.delay_release([10, 20, 30, 40], 2, 7)
    assert arriving.tolist() == [7, 7, 10, 20]


def test_plant_a_alone_equals_single_plant_model():
    """Without plant B, the code must give the single-plant optimum.

    33,832.34 is the fixed-head optimum of the single-plant model for
    Nov 4-10 (branch single-plant, results/results.json).
    """
    prices = data_inputs.load_hourly_prices().values
    inflow = data_inputs.load_weekly_inflow().values
    new = cascade_model.solve(
        cascade_model.build_cascade_model(
            prices, {"A": inflow}, plants=("A",), same_water_in_river=False
        )
    )
    assert abs(new["objective"] - 33832.34) < 2e-4 * 33832.34


def test_saved_plans_obey_every_rule():
    """Replay both plans of the main week hour by hour."""
    table = pd.read_csv(RESULTS / "schedule_cascade.csv")
    river = table["river_inflow_A"].values
    hours = len(table)

    for name in ("separate", "together"):
        release_a = np.zeros(hours)
        for plant in ("A", "B"):
            reservoir = PLANTS[plant]["reservoir"]
            turbines = PLANTS[plant]["turbines"]
            flow = np.array(
                [table[f"{name}_{plant}_flow_unit_{u}"] for u in turbines]
            )
            spill = table[f"{name}_{plant}_spill"].values
            storage = reservoir["initial_storage"]
            for t in range(hours):
                if plant == "A":
                    water_in = river[t]
                else:
                    sent = t - TRAVEL_TIME_HOURS
                    from_a = release_a[sent] if sent >= 0 else river[0]
                    water_in = LOCAL_INFLOW_FRACTION * river[t] + from_a
                water_out = flow[:, t].sum() + spill[t]
                storage += FLOW_TO_STORAGE * (water_in - water_out)
                if plant == "A":
                    release_a[t] = water_out
                assert reservoir["minimum_storage"] - 1e-3 <= storage
                assert storage <= reservoir["maximum_storage"] + 1e-3
                assert abs(storage - table[f"{name}_{plant}_storage"][t]) < 1e-3
            assert storage >= reservoir["target_final_storage"] - 1e-3

            for number, (unit, data) in enumerate(turbines.items()):
                on = flow[number] > 1e-3
                assert (flow[number][on] >= data["minimum_flow"] - 1e-3).all()
                assert (flow[number] <= data["maximum_flow"] + 1e-3).all()
                changes = np.flatnonzero(np.diff(on.astype(int))) + 1
                for begin, end in zip(changes[:-1], changes[1:]):
                    needed = "minimum_up_hours" if on[begin] else "minimum_down_hours"
                    assert end - begin >= data[needed]


def test_plans_leave_the_same_water_behind():
    """Otherwise the comparison of the plans would not be fair."""
    results = json.loads((RESULTS / "cascade.json").read_text())
    for case in [results["main_week"], *results["other_cases"]]:
        separate, together = case["separate"], case["together"]
        for plan in (separate, together):
            target = PLANTS["A"]["reservoir"]["target_final_storage"]
            assert abs(plan["A"]["final_storage"] - target) < 1e-3, case["name"]
        in_river = "water_in_river_at_end_hm3"
        assert abs(separate[in_river] - together[in_river]) < 1e-3, case["name"]


def test_planning_together_is_never_worse():
    """The separate plan is always allowed in the joint model."""
    results = json.loads((RESULTS / "cascade.json").read_text())
    for case in [results["main_week"], *results["other_cases"]]:
        assert case["gain_of_planning_together_percent"] >= -1e-6, case["name"]
        assert all(s["status"] == "optimal" for s in case["together_solves"])


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("PASS", name)
