"""Checks for the back-test. Run: python test_backtest.py"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import cascade_model
import data_inputs
import run_cascade_backtest as backtest
from cascade_plants import FLOW_TO_STORAGE, LOCAL_INFLOW_FRACTION, PLANTS, TRAVEL_TIME_HOURS

RESULTS = Path(__file__).resolve().parent / "results" / "cascade"


def test_persistence_uses_the_last_observed_hour():
    forecast = backtest.persistence(np.array([12.0, 13.0, 14.5]), 5)
    assert forecast.tolist() == [14.5] * 5


def test_real_operation_obeys_the_water_balance():
    """Replay the saved hourly operation without Pyomo: delayed water balance
    of both reservoirs, with the REAL inflow, and the storage limits."""
    table = pd.read_csv(RESULTS / "backtest_hourly.csv", index_col=0, parse_dates=True)
    inflow = data_inputs.load_four_week_inflow()
    tau = TRAVEL_TIME_HOURS
    for forecast in backtest.FORECASTS:
        for strategy in backtest.STRATEGIES:
            name = f"{forecast}_{strategy}"
            for week in backtest.WEEKS:
                hours = pd.date_range(week, periods=168, freq="h")
                real_a = inflow.loc[hours].values
                s_a = table.loc[hours, f"{name}_A_storage"].values
                s_b = table.loc[hours, f"{name}_B_storage"].values
                r_a = table.loc[hours, f"{name}_A_release"].values
                r_b = table.loc[hours, f"{name}_B_release"].values
                arriving = cascade_model.delay_release(r_a, tau, real_a[0])
                before_a = np.concatenate([[PLANTS["A"]["reservoir"]["initial_storage"]], s_a[:-1]])
                before_b = np.concatenate([[PLANTS["B"]["reservoir"]["initial_storage"]], s_b[:-1]])
                assert np.allclose(s_a, before_a + FLOW_TO_STORAGE * (real_a - r_a), atol=1e-4)
                side = LOCAL_INFLOW_FRACTION * real_a
                assert np.allclose(s_b, before_b + FLOW_TO_STORAGE * (side + arriving - r_b), atol=1e-4)
                for p, s in (("A", s_a), ("B", s_b)):
                    r = PLANTS[p]["reservoir"]
                    assert s.min() >= r["minimum_storage"] - 1e-6
                    assert s.max() <= r["maximum_storage"] + 1e-6


def test_every_run_is_complete():
    saved = json.loads((RESULTS / "backtest.json").read_text())
    assert len(saved["runs"]) == len(backtest.FORECASTS) * len(backtest.STRATEGIES) * len(backtest.WEEKS)
    for run in saved["runs"]:
        assert run["hours_below_minimum_flow"] == 0, run


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("PASS", name)
