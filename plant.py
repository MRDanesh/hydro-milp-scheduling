"""Physical data and equations for the reservoir and turbine units."""

import numpy as np


# 0.00981 converts efficiency * flow(m3/s) * head(m) into MW.
POWER_CONVERSION = 9.81e-3

# A flow of 1 m3/s for one hour equals 0.0036 hm3 of water.
FLOW_TO_STORAGE = 0.0036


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


def calculate_head(storage):
    """Calculate net head in metres from reservoir storage in hm3.

    A straight line connects these two known points:

        minimum storage -> minimum head
        maximum storage -> maximum head
    """

    reservoir = RESERVOIR
    storage_fraction = (
        np.asarray(storage) - reservoir["minimum_storage"]
    ) / (
        reservoir["maximum_storage"] - reservoir["minimum_storage"]
    )

    head_range = reservoir["maximum_head"] - reservoir["minimum_head"]
    return reservoir["minimum_head"] + head_range * storage_fraction


def calculate_efficiency(unit, flow):
    """Return the turbine's hill-shaped efficiency curve."""

    turbine = TURBINES[unit]
    flow_ratio = np.asarray(flow) / turbine["maximum_flow"]

    efficiency = turbine["maximum_efficiency"] - turbine[
        "efficiency_curvature"
    ] * (flow_ratio - turbine["best_flow_ratio"]) ** 2

    return np.clip(efficiency, 0.0, 1.0)


def calculate_true_power(unit, flow, head):
    """Calculate nonlinear turbine power in MW."""

    flow = np.asarray(flow, dtype=float)
    power = (
        POWER_CONVERSION
        * calculate_efficiency(unit, flow)
        * flow
        * head
    )
    return np.where(flow > 1e-9, power, 0.0)


def make_power_breakpoints(unit, number_of_segments=4):
    """Build the piecewise-linear power curve at the reference head.

    The first line from zero to minimum flow only connects the off and on
    regions. Separate on/off constraints prevent operation between them.
    """

    turbine = TURBINES[unit]
    positive_flows = np.linspace(
        turbine["minimum_flow"],
        turbine["maximum_flow"],
        number_of_segments + 1,
    )
    flow_points = [0.0] + list(positive_flows)

    power_points = [
        float(
            calculate_true_power(
                unit,
                flow,
                RESERVOIR["reference_head"],
            )
        )
        for flow in flow_points
    ]

    return flow_points, power_points
