"""Build and solve the scheduling MILP for one plant or a two-plant cascade.

Each plant has the same unit constraints. The plants are connected only in the
water balance of plant B:

    water released by A at hour t reaches B at hour t + travel_time

The same function builds three different models:

    plants=("A",)       plan plant A alone
    plants=("B",)       plan plant B alone (A's releases are given as inflow)
    plants=("A", "B")   plan both plants together
"""

import time

import numpy as np
import pyomo.environ as pyo

from cascade_plants import (
    PLANTS,
    TRAVEL_TIME_HOURS,
    calculate_head,
    calculate_true_power,
    make_power_breakpoints,
)
from cascade_plants import FLOW_TO_STORAGE


NUMBER_OF_PIECES = 4  # straight pieces of each power curve


def water_already_in_river(release_before_start, travel_time):
    """Releases of A in the last `travel_time` hours before hour 1, oldest first.

    A single number means the same release in every one of those hours.
    """

    if np.ndim(release_before_start) == 0:
        return np.full(travel_time, float(release_before_start))
    in_river = np.asarray(release_before_start, dtype=float)
    if len(in_river) != travel_time:
        raise ValueError("release_before_start needs one value per travel hour")
    return in_river


def delay_release(release, travel_time, release_before_start):
    """Shift a release series by the travel time.

    The first hours are filled with water that was already in the river.
    """

    release = np.asarray(release, dtype=float)
    already_in_river = water_already_in_river(release_before_start, travel_time)
    return np.concatenate([already_in_river, release])[: len(release)]


def calculate_head_expression(reservoir, storage):
    """Same straight line as calculate_head, usable inside a Pyomo model."""

    slope = (reservoir["maximum_head"] - reservoir["minimum_head"]) / (
        reservoir["maximum_storage"] - reservoir["minimum_storage"]
    )
    return reservoir["minimum_head"] + slope * (
        storage - reservoir["minimum_storage"]
    )


def build_cascade_model(
    prices,
    inflows,
    plants=("A", "B"),
    travel_time=TRAVEL_TIME_HOURS,
    release_before_start=0.0,
    head_factors=None,
    last_power=None,
    leftover_value=None,
    run_of_river=False,
    same_water_in_river=True,
    plant_data=PLANTS,
    river_target=None,
    fixed_status=None,
    end_penalty=None,
):
    """Create the Pyomo model without solving it.

    prices: one price ($/MWh) per hour.
    inflows: {"A": hourly array, "B": hourly array} in m3/s. When A and B are
        planned together, inflows["B"] contains the local inflow only. The
        water coming from A is added by the model itself.
    release_before_start: flow (m3/s) leaving A before hour 1. It is still
        travelling and reaches B during the first hours. One number, or one
        value for each of the last `travel_time` hours (oldest first).
    head_factors: {"A": hourly array, "B": hourly array}; 1 = reference head.
    last_power: {"A": hourly array, "B": hourly array}, the plant power (MW) of
        the previous solve. It lets the model see that a fuller reservoir gives
        a higher head and therefore more power.
    leftover_value: {"A": $/hm3, "B": $/hm3}, credit for water that is left in
        a reservoir above its final target. None means no credit.
    same_water_in_river: if True, the water travelling between A and B at the
        end equals the water travelling at the start. Without this rule, one
        plan could look better only because it leaves less water in the river.
    river_target: sum (m3/s times hours) of A's releases in the last
        `travel_time` hours of the plan. None: the water in the river at the
        start. The back-test plans the rest of a week and keeps the target of
        the week start.
    fixed_status: {(plant, unit): (is_on, hours)}: the unit must keep this
        status for the first `hours` hours (minimum up/down time that started
        before the plan).
    end_penalty: None for hard end-of-week rules. A number ($/hm3) makes them
        soft: missing water is allowed but costs this much. The back-test needs
        this, because a wrong forecast can make the hard rules impossible.
    """

    prices = np.asarray(prices, dtype=float)
    number_of_hours = len(prices)
    for plant in plants:
        if len(inflows[plant]) != number_of_hours:
            raise ValueError(f"inflow of plant {plant} has the wrong length")
    if head_factors is None:
        head_factors = {plant: np.ones(number_of_hours) for plant in plants}

    reservoir = {plant: plant_data[plant]["reservoir"] for plant in plants}
    turbine = {
        (plant, unit): data
        for plant in plants
        for unit, data in plant_data[plant]["turbines"].items()
    }

    if "A" in plants and travel_time > 0:
        in_river = water_already_in_river(release_before_start, travel_time)
        if river_target is None:
            river_target = float(in_river.sum())

    model = pyo.ConcreteModel()
    model.HOURS = pyo.RangeSet(1, number_of_hours)
    model.PLANTS = pyo.Set(initialize=list(plants))
    # One element per machine: ("A", 1), ("A", 2), ("B", 1), ("B", 2).
    model.UNITS = pyo.Set(initialize=list(turbine), dimen=2)

    # ------------------------- 1. decision variables -------------------------

    model.flow = pyo.Var(
        model.UNITS,
        model.HOURS,
        bounds=lambda m, p, u, t: (0, turbine[p, u]["maximum_flow"]),
    )
    model.power_mw = pyo.Var(
        model.UNITS, model.HOURS, within=pyo.NonNegativeReals
    )
    model.spill = pyo.Var(
        model.PLANTS,
        model.HOURS,
        bounds=lambda m, p, t: (0, reservoir[p]["maximum_spill"]),
    )

    def storage_bounds(m, p, t):
        if run_of_river:
            fixed = reservoir[p]["initial_storage"]
            return (fixed, fixed)
        return (
            reservoir[p]["minimum_storage"],
            reservoir[p]["maximum_storage"],
        )

    model.storage = pyo.Var(model.PLANTS, model.HOURS, bounds=storage_bounds)
    model.is_on = pyo.Var(model.UNITS, model.HOURS, within=pyo.Binary)
    # Between 0 and 1. They become exactly 0 or 1 by themselves because is_on is
    # binary and a start costs money. Fewer binaries make the solve faster.
    model.started = pyo.Var(model.UNITS, model.HOURS, bounds=(0, 1))
    model.stopped = pyo.Var(model.UNITS, model.HOURS, bounds=(0, 1))

    # ---------------------- 2. water balance (NEW PART) ----------------------

    def release(m, p, t):
        """All water leaving plant p in hour t: turbines plus spill."""
        return (
            sum(m.flow[q, u, t] for q, u in m.UNITS if q == p) + m.spill[p, t]
        )

    def water_from_upstream(m, p, t):
        """Water arriving at B that was released by A some hours ago."""
        if p != "B" or "A" not in plants:
            return 0.0
        release_hour = t - travel_time
        if release_hour < 1:  # already in the river at the start
            return float(in_river[release_hour + travel_time - 1])
        return release(m, "A", release_hour)

    def water_balance_rule(m, p, t):
        before = (
            reservoir[p]["initial_storage"] if t == 1 else m.storage[p, t - 1]
        )
        water_in = float(inflows[p][t - 1]) + water_from_upstream(m, p, t)
        return m.storage[p, t] == before + FLOW_TO_STORAGE * (
            water_in - release(m, p, t)
        )

    model.water_balance = pyo.Constraint(
        model.PLANTS, model.HOURS, rule=water_balance_rule
    )

    # --------------------- 3. final storage of each plant --------------------

    penalty_cost = 0
    if not run_of_river:
        soft = end_penalty is not None
        model.storage_missing = pyo.Var(
            model.PLANTS, within=pyo.NonNegativeReals, bounds=(0, None if soft else 0)
        )
        model.final_storage = pyo.Constraint(
            model.PLANTS,
            rule=lambda m, p: m.storage[p, number_of_hours] + m.storage_missing[p]
            >= reservoir[p]["target_final_storage"],
        )
        penalty_cost = sum(model.storage_missing[p] for p in model.PLANTS)

        if "A" in plants and same_water_in_river and travel_time > 0:
            model.river_above = pyo.Var(bounds=(0, None if soft else 0))
            model.river_below = pyo.Var(bounds=(0, None if soft else 0))
            model.water_in_river = pyo.Constraint(
                expr=sum(
                    release(model, "A", t)
                    for t in range(
                        number_of_hours - travel_time + 1, number_of_hours + 1
                    )
                )
                == river_target + model.river_above - model.river_below
            )
            penalty_cost += FLOW_TO_STORAGE * (model.river_above + model.river_below)
        penalty_cost = (end_penalty or 0.0) * penalty_cost

    # Status that must be kept from before the plan started.
    for (p, u), (status, hours) in (fixed_status or {}).items():
        if p in plants:
            for t in range(1, min(int(hours), number_of_hours) + 1):
                model.is_on[p, u, t].fix(int(status))

    # ------------- 4-6. start/stop and minimum up/down time rules -------------

    def status_change_rule(m, p, u, t):
        before = (
            turbine[p, u]["initially_on"] if t == 1 else m.is_on[p, u, t - 1]
        )
        return m.started[p, u, t] - m.stopped[p, u, t] == (
            m.is_on[p, u, t] - before
        )

    model.status_change = pyo.Constraint(
        model.UNITS, model.HOURS, rule=status_change_rule
    )
    model.cannot_start_and_stop = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        rule=lambda m, p, u, t: m.started[p, u, t] + m.stopped[p, u, t] <= 1,
    )

    def minimum_up_rule(m, p, u, t):
        first = max(1, t - turbine[p, u]["minimum_up_hours"] + 1)
        return (
            sum(m.started[p, u, k] for k in range(first, t + 1))
            <= m.is_on[p, u, t]
        )

    def minimum_down_rule(m, p, u, t):
        first = max(1, t - turbine[p, u]["minimum_down_hours"] + 1)
        return (
            sum(m.stopped[p, u, k] for k in range(first, t + 1))
            <= 1 - m.is_on[p, u, t]
        )

    model.minimum_up_time = pyo.Constraint(
        model.UNITS, model.HOURS, rule=minimum_up_rule
    )
    model.minimum_down_time = pyo.Constraint(
        model.UNITS, model.HOURS, rule=minimum_down_rule
    )

    # ------------------- 7. piecewise-linear power curves --------------------
    # The curve between minimum and maximum flow is cut into 4 straight pieces.
    # fill[i] says how much of piece i is used (0 = empty, 1 = full).
    # full[i] = 1 forces piece i to be full before piece i + 1 may be used.

    model.PIECES = pyo.RangeSet(1, NUMBER_OF_PIECES)
    model.ORDER = pyo.RangeSet(1, NUMBER_OF_PIECES - 1)
    model.fill = pyo.Var(
        model.UNITS, model.HOURS, model.PIECES, bounds=(0, 1)
    )
    model.full = pyo.Var(
        model.UNITS, model.HOURS, model.ORDER, within=pyo.Binary
    )
    curve = {
        (p, u): make_power_breakpoints(
            data, reservoir[p]["reference_head"], NUMBER_OF_PIECES
        )
        for (p, u), data in turbine.items()
    }

    def along_curve(m, p, u, t, points):
        """Value at minimum flow (if on) plus the used part of each piece."""
        return points[0] * m.is_on[p, u, t] + sum(
            (points[i] - points[i - 1]) * m.fill[p, u, t, i] for i in m.PIECES
        )

    model.flow_on_curve = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        rule=lambda m, p, u, t: m.flow[p, u, t]
        == along_curve(m, p, u, t, curve[p, u][0]),
    )
    model.power_on_curve = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        rule=lambda m, p, u, t: m.power_mw[p, u, t]
        == float(head_factors[p][t - 1])
        * along_curve(m, p, u, t, curve[p, u][1]),
    )
    model.first_piece_needs_on = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        rule=lambda m, p, u, t: m.fill[p, u, t, 1] <= m.is_on[p, u, t],
    )
    model.piece_is_full = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        model.ORDER,
        rule=lambda m, p, u, t, i: m.fill[p, u, t, i] >= m.full[p, u, t, i],
    )
    model.next_piece = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        model.ORDER,
        rule=lambda m, p, u, t, i: m.fill[p, u, t, i + 1]
        <= m.full[p, u, t, i],
    )

    # ------------- 8. profit of all plants in the model together -------------

    sales_minus_starts = sum(
        prices[t - 1] * model.power_mw[p, u, t]
        - turbine[p, u]["startup_cost"] * model.started[p, u, t]
        for p, u in model.UNITS
        for t in model.HOURS
    )

    def head_benefit(p, t):
        """Extra power (MW) if the head is higher than in the last solve."""
        r = reservoir[p]
        before = r["initial_storage"] if t == 1 else model.storage[p, t - 1]
        mean_storage = 0.5 * (before + model.storage[p, t])
        head = calculate_head_expression(r, mean_storage)
        old_factor = float(head_factors[p][t - 1])
        relative_change = (
            head / r["reference_head"] - old_factor
        ) / old_factor
        return float(last_power[p][t - 1]) * relative_change

    value_of_head = 0
    if last_power is not None and not run_of_river:
        value_of_head = sum(
            prices[t - 1] * head_benefit(p, t)
            for p in model.PLANTS
            for t in model.HOURS
        )

    leftover_credit = 0
    if leftover_value is not None and not run_of_river:
        leftover_credit = sum(
            leftover_value[p]
            * (
                model.storage[p, number_of_hours]
                - reservoir[p]["target_final_storage"]
            )
            for p in model.PLANTS
        )

    model.end_penalty_cost = pyo.Expression(expr=penalty_cost)
    model.profit = pyo.Objective(
        expr=sales_minus_starts + value_of_head + leftover_credit - penalty_cost,
        sense=pyo.maximize,
    )
    return model


def solve(model, relative_gap=1e-4, time_limit_seconds=600):
    """Solve with HiGHS and report how good the solution is."""

    solver = pyo.SolverFactory("appsi_highs")
    solver.config.mip_gap = relative_gap
    solver.config.time_limit = time_limit_seconds
    start = time.perf_counter()
    result = solver.solve(model)
    return {
        "status": str(result.solver.termination_condition),
        "objective": float(pyo.value(model.profit)),
        "best_bound": float(result.problem.upper_bound),
        "seconds": time.perf_counter() - start,
    }


def extract_schedules(model):
    """Return {"A": {...}, "B": {...}} with ordinary NumPy arrays."""

    hours = list(model.HOURS)
    schedules = {}
    for plant in model.PLANTS:
        units = [u for p, u in model.UNITS if p == plant]

        def table(variable):
            return np.array(
                [
                    [pyo.value(variable[plant, u, t]) for t in hours]
                    for u in units
                ]
            )

        spill = np.array([pyo.value(model.spill[plant, t]) for t in hours])
        flow = table(model.flow)
        schedules[plant] = {
            "flow": flow,
            "modeled_power": table(model.power_mw),
            "is_on": table(model.is_on).round(),
            "started": table(model.started).round(),
            "stopped": table(model.stopped).round(),
            "storage": np.array(
                [pyo.value(model.storage[plant, t]) for t in hours]
            ),
            "spill": spill,
            "release": flow.sum(axis=0) + spill,
        }
    return schedules


def average_storage(plant, schedule, plant_data=PLANTS):
    """Mean of the storage at the beginning and at the end of every hour."""

    initial = plant_data[plant]["reservoir"]["initial_storage"]
    before = np.concatenate([[initial], schedule["storage"][:-1]])
    return 0.5 * (before + schedule["storage"])


def evaluate_true_revenue(plant, schedule, prices, plant_data=PLANTS):
    """Re-score one plant with the exact nonlinear power and the real head."""

    data = plant_data[plant]
    head = calculate_head(
        data["reservoir"], average_storage(plant, schedule, plant_data)
    )
    power = np.array(
        [
            calculate_true_power(turbine, schedule["flow"][i], head)
            for i, turbine in enumerate(data["turbines"].values())
        ]
    )
    startup_cost = sum(
        turbine["startup_cost"] * schedule["started"][i].sum()
        for i, turbine in enumerate(data["turbines"].values())
    )
    return {
        "revenue": float((power * prices).sum() - startup_cost),
        "power": power,
        "head": head,
    }


def update_head(schedules, prices, plant_data=PLANTS):
    """Head factors and plant power that belong to a given schedule."""

    factors, power = {}, {}
    for plant, schedule in schedules.items():
        true = evaluate_true_revenue(plant, schedule, prices, plant_data)
        reference = plant_data[plant]["reservoir"]["reference_head"]
        factors[plant] = true["head"] / reference
        power[plant] = true["power"].sum(axis=0)
    return factors, power


def leftover_credit(plant, schedule, leftover_value, plant_data=PLANTS):
    """Value ($) of the water above the final target of one reservoir."""

    if leftover_value is None:
        return 0.0
    target = plant_data[plant]["reservoir"]["target_final_storage"]
    return float(leftover_value[plant] * (schedule["storage"][-1] - target))


def total_score(schedules, prices, leftover_value=None, plant_data=PLANTS):
    """True revenue plus leftover water, for all plants in the schedule."""

    return sum(
        evaluate_true_revenue(plant, schedule, prices, plant_data)["revenue"]
        + leftover_credit(plant, schedule, leftover_value, plant_data)
        for plant, schedule in schedules.items()
    )


def end_penalty_of(
    schedules,
    plant_data=PLANTS,
    end_penalty=None,
    travel_time=TRAVEL_TIME_HOURS,
    release_before_start=0.0,
    river_target=None,
    same_water_in_river=True,
    **_,
):
    """Cost of the soft end-of-week rules for a given schedule (0 if hard)."""

    if end_penalty is None:
        return 0.0
    missing = sum(
        max(0.0, plant_data[p]["reservoir"]["target_final_storage"] - s["storage"][-1])
        for p, s in schedules.items()
    )
    if "A" in schedules and same_water_in_river and travel_time > 0:
        if river_target is None:
            river_target = water_already_in_river(release_before_start, travel_time).sum()
        in_river = schedules["A"]["release"][-travel_time:].sum()
        missing += FLOW_TO_STORAGE * abs(in_river - river_target)
    return end_penalty * missing


def solve_with_head_iteration(
    prices,
    inflows,
    plants=("A", "B"),
    start_from=None,
    use_head_benefit=True,
    leftover_value=None,
    maximum_iterations=6,
    relative_tolerance=2e-4,
    relative_gap=5e-4,
    time_limit_seconds=60,
    plant_data=PLANTS,
    **model_options,
):
    """Solve, update the heads from the storage, solve again.

    start_from: schedules of an earlier plan. Its heads are used in the first
        solve. Without it, the first solve uses the reference heads.
    use_head_benefit: False only updates the head between solves.

    Every schedule is re-scored with the exact physics, and the one with the
    highest score (true revenue plus leftover water) is returned.
    """

    factors, power = None, None
    best_schedules, best_score = None, -np.inf
    if start_from is not None:
        factors, power = update_head(start_from, prices, plant_data)
        best_schedules = start_from
        best_score = total_score(
            start_from, prices, leftover_value, plant_data
        ) - end_penalty_of(start_from, plant_data, **model_options)

    history = []
    previous = None
    for _ in range(maximum_iterations):
        model = build_cascade_model(
            prices,
            inflows,
            plants=plants,
            head_factors=factors,
            last_power=power if use_head_benefit else None,
            leftover_value=leftover_value,
            plant_data=plant_data,
            **model_options,
        )
        result = solve(model, relative_gap, time_limit_seconds)
        schedules = extract_schedules(model)
        score = total_score(schedules, prices, leftover_value, plant_data)
        score -= float(pyo.value(model.end_penalty_cost))
        history.append({**result, "score": score})

        if score > best_score:
            best_schedules, best_score = schedules, score
        if previous is not None and abs(score - previous) <= (
            relative_tolerance * abs(previous)
        ):
            break
        previous = score
        factors, power = update_head(schedules, prices, plant_data)

    return best_schedules, history
