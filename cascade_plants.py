"""Data and physics for two hydro plants on the same river.

    river -> [Reservoir A + 2 turbines] -> travel time -> [Reservoir B + 2 turbines] -> river
                                                ^
                                         local inflow (side streams)

Plant A sits upstream. Plant B sits downstream, has a smaller reservoir and a
lower head.
Both plants are hypothetical.
"""

import numpy as np

# 0.00981 converts efficiency * flow(m3/s) * head(m) into MW.
POWER_CONVERSION = 9.81e-3

# A flow of 1 m3/s for one hour equals 0.0036 hm3 of water.
FLOW_TO_STORAGE = 0.0036


# Plant A, upstream.
RESERVOIR = {
    "minimum_storage": 1.0,       # hm3
    "maximum_storage": 4.0,       # hm3
    "initial_storage": 2.5,       # hm3
    "target_final_storage": 2.5,  # hm3
    "minimum_head": 22.0,         # m at minimum storage
    "maximum_head": 28.0,         # m at maximum storage
    "reference_head": 25.0,       # m used to build the base power curve
    "maximum_spill": 500.0,       # m3/s
}


TURBINES = {
    1: {
        "minimum_flow": 5.0,
        "maximum_flow": 15.0,
        "maximum_efficiency": 0.92,
        "best_flow_ratio": 0.80,
        "efficiency_curvature": 0.80,
        "startup_cost": 150.0,
        "minimum_up_hours": 3,
        "minimum_down_hours": 2,
        "initially_on": 0,
    },
    2: {
        "minimum_flow": 3.0,
        "maximum_flow": 10.0,
        "maximum_efficiency": 0.91,
        "best_flow_ratio": 0.80,
        "efficiency_curvature": 0.80,
        "startup_cost": 100.0,
        "minimum_up_hours": 3,
        "minimum_down_hours": 2,
        "initially_on": 0,
    },
}


# Hours needed by the water to flow from plant A to plant B.
TRAVEL_TIME_HOURS = 3

# Side streams join the river between A and B. ASSUMPTION: they add 25% of the
# flow measured at A. A second river gauge could replace this number.
LOCAL_INFLOW_FRACTION = 0.25


PLANTS = {
    "A": {"reservoir": RESERVOIR, "turbines": TURBINES},
    "B": {
        "reservoir": {
            "minimum_storage": 0.50,      # hm3
            "maximum_storage": 1.00,      # hm3
            "initial_storage": 0.75,      # hm3
            "target_final_storage": 0.75, # hm3
            "minimum_head": 15.5,         # m at minimum storage
            "maximum_head": 16.5,         # m at maximum storage
            "reference_head": 16.0,       # m used to build the power curve
            "maximum_spill": 500.0,       # m3/s
        },
        "turbines": {
            1: {
                "minimum_flow": 5.0,
                "maximum_flow": 14.0,
                "maximum_efficiency": 0.92,
                "best_flow_ratio": 0.80,
                "efficiency_curvature": 0.80,
                "startup_cost": 120.0,
                "minimum_up_hours": 3,
                "minimum_down_hours": 2,
                "initially_on": 0,
            },
            2: {
                "minimum_flow": 3.0,
                "maximum_flow": 9.0,
                "maximum_efficiency": 0.91,
                "best_flow_ratio": 0.80,
                "efficiency_curvature": 0.80,
                "startup_cost": 80.0,
                "minimum_up_hours": 3,
                "minimum_down_hours": 2,
                "initially_on": 0,
            },
        },
    },
}


def calculate_head(reservoir, storage):
    """Net head (m) grows on a straight line with storage (hm3)."""

    fraction = (np.asarray(storage) - reservoir["minimum_storage"]) / (
        reservoir["maximum_storage"] - reservoir["minimum_storage"]
    )
    head_range = reservoir["maximum_head"] - reservoir["minimum_head"]
    return reservoir["minimum_head"] + head_range * fraction


def calculate_true_power(turbine, flow, head):
    """Nonlinear power (MW) = constant * efficiency(flow) * flow * head."""

    flow = np.asarray(flow, dtype=float)
    efficiency = turbine["maximum_efficiency"] - turbine[
        "efficiency_curvature"
    ] * (flow / turbine["maximum_flow"] - turbine["best_flow_ratio"]) ** 2
    power = POWER_CONVERSION * np.clip(efficiency, 0, 1) * flow * head
    return np.where(flow > 1e-9, power, 0.0)


def energy_per_hm3(plant, plant_data=PLANTS):
    """MWh that 1 hm3 of water makes at one plant (best unit, mean head)."""

    data = plant_data[plant]
    best = max(t["maximum_efficiency"] for t in data["turbines"].values())
    head = data["reservoir"]["reference_head"]
    return POWER_CONVERSION * best * head / FLOW_TO_STORAGE


def value_of_leftover_water(prices, plant_data=PLANTS):
    """$/hm3 for water left above the final target at the end of the week.

    Reservoir A is large, so its plan can always return exactly to the target.
    It gets no credit. Reservoir B is small and cannot always do this when a
    lot of water arrives late. Its extra water can still be sold next week. We
    use a careful (low) price: 75% of the hours of this week had a higher one.
    """

    low_price = float(np.percentile(prices, 25))
    return {"A": 0.0, "B": low_price * energy_per_hm3("B", plant_data)}


def make_power_breakpoints(turbine, reference_head, number_of_segments=4):
    """Points of the straight-line power curve, minimum to maximum flow."""

    flows = [
        float(flow)
        for flow in np.linspace(
            turbine["minimum_flow"],
            turbine["maximum_flow"],
            number_of_segments + 1,
        )
    ]
    powers = [
        float(calculate_true_power(turbine, flow, reference_head))
        for flow in flows
    ]
    return flows, powers
