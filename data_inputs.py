"""Load and prepare the price and river-flow data used by the project.

This file contains no optimization model.
"""

import json
import re
from pathlib import Path

import pandas as pd


# Raw input files: IESO day-ahead price reports (XML) and Water Survey of
# Canada discharge records for station 02GA003, Grand River at Galt (JSON).
RAW_DATA_FOLDER = Path(__file__).resolve().parent / "data" / "raw"

DEFAULT_PRICE_DAYS = (
    "20261104",
    "20261105",
    "20261106",
    "20261107",
    "20261108",
    "20261109",
    "20261110",
)


def load_hourly_prices(days=DEFAULT_PRICE_DAYS):
    """Return Ontario day-ahead prices as a pandas Series.

    Each XML file contains 24 pricing hours. PricingHour 1 begins at midnight,
    so one is subtracted when converting it to a timestamp.
    """

    timestamp_and_price = []

    for day in days:
        file_path = RAW_DATA_FOLDER / f"DA_{day}.xml"
        xml_text = file_path.read_text()

        hourly_values = re.findall(
            r"<PricingHour>(\d+)</PricingHour>\s*"
            r"<ZonalPrice>([-\d.]+)</ZonalPrice>",
            xml_text,
        )
        if len(hourly_values) != 24:
            raise ValueError(
                f"Expected 24 prices in {file_path.name}, "
                f"but found {len(hourly_values)}."
            )

        day_start = pd.Timestamp(day)
        for pricing_hour, price in hourly_values:
            timestamp = day_start + pd.Timedelta(hours=int(pricing_hour) - 1)
            timestamp_and_price.append((timestamp, float(price)))

    prices = pd.Series(dict(timestamp_and_price)).sort_index()
    prices.index.name = "hour_start_EST"
    return prices.rename("price")


def _read_realtime_flow_files(file_names):
    """Read one or more Water Survey of Canada real-time JSON files."""

    rows = []
    for file_name in file_names:
        file_path = RAW_DATA_FOLDER / file_name
        contents = json.loads(file_path.read_text())

        for feature in contents["features"]:
            timestamp = feature["properties"]["DATETIME"]
            discharge = feature["properties"]["DISCHARGE"]
            rows.append((timestamp, discharge))

    flow_data = pd.DataFrame(rows, columns=["timestamp", "inflow"]).dropna()

    # Source timestamps are UTC. Ontario was on EST (UTC-5) during the study.
    flow_data["timestamp"] = (
        pd.to_datetime(flow_data["timestamp"])
        .dt.tz_convert("Etc/GMT+5")
        .dt.tz_localize(None)
    )

    return (
        flow_data.drop_duplicates("timestamp")
        .set_index("timestamp")
        .sort_index()["inflow"]
    )


def load_weekly_inflow():
    """Return 168 hourly inflows for November 4–10, 2026."""

    five_minute_flow = _read_realtime_flow_files(
        ["realtime_02GA003_2026-11-03_23.json"]
    )
    hourly_flow = five_minute_flow.resample("1h").mean()

    required_hours = pd.date_range("2026-11-04", periods=168, freq="1h")
    hourly_flow = hourly_flow.reindex(required_hours).interpolate(
        limit_direction="both"
    )
    hourly_flow.index.name = "hour_start_EST"
    return hourly_flow.rename("inflow")


def load_four_week_inflow():
    """Return 672 hourly inflows for November 3–30, 2026."""

    five_minute_flow = _read_realtime_flow_files(
        [
            "realtime_02GA003_2026-11-03_23.json",
            "realtime_02GA003_2026-11-24_30.json",
        ]
    )
    hourly_flow = five_minute_flow.resample("1h").mean()

    required_hours = pd.date_range("2026-11-03", periods=28 * 24, freq="1h")
    return hourly_flow.reindex(required_hours).interpolate(limit_direction="both")


def check_input_data(prices, inflows):
    """Return simple checks that are useful before optimization."""

    return {
        "hours": len(prices),
        "price_missing": int(prices.isna().sum()),
        "price_min": float(prices.min()),
        "price_max": float(prices.max()),
        "price_mean": float(prices.mean()),
        "negative_price_hours": int((prices < 0).sum()),
        "inflow_missing": int(inflows.isna().sum()),
        "inflow_min": float(inflows.min()),
        "inflow_max": float(inflows.max()),
        "inflow_mean": float(inflows.mean()),
        "index_match": bool((prices.index == inflows.index).all()),
    }
