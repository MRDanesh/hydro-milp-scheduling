"""Build, solve, and interpret the hydropower scheduling MILP.

The file follows the mathematical model in this order:

1. decision variables
2. reservoir water balance
3. final-storage requirement
4. turbine operating limits
5. start-up and shut-down logic
6. minimum up/down times
7. piecewise-linear power curves
8. profit objective
"""

import time

import numpy as np
import pyomo.environ as pyo

from plant import (
    FLOW_TO_STORAGE,
    RESERVOIR,
    TURBINES,
    calculate_head,
    calculate_true_power,
    make_power_breakpoints,
)


def make_initial_state():
    """Return the plant state immediately before the first modeled hour."""

    return {
        "initial_storage": RESERVOIR["initial_storage"],
        "target_final_storage": RESERVOIR["target_final_storage"],
        "initial_on": {
            unit: TURBINES[unit]["initially_on"] for unit in TURBINES
        },
        "previous_starts": {unit: [] for unit in TURBINES},
        "previous_stops": {unit: [] for unit in TURBINES},
    }


def build_model(
    prices,
    inflows,
    head_factors=None,
    run_of_river=False,
    number_of_power_segments=4,
    initial_state=None,
    final_storage_penalty=None,
):
    """Create the Pyomo scheduling model without solving it.

    Parameters
    ----------
    prices:
        One electricity price ($/MWh) for each hour.
    inflows:
        One reservoir inflow (m3/s) for each hour.
    head_factors:
        One fixed multiplier for the power curve in each hour. A factor of 1
        means the reference head. If omitted, every factor is 1.
    run_of_river:
        If True, storage is fixed and the reservoir cannot shift water between
        hours.
    initial_state:
        Storage and turbine status carried into a rolling-horizon solve.
    final_storage_penalty:
        If omitted, the final-storage target is a hard constraint. If supplied,
        shortfall is allowed but receives this $/hm3 penalty.
    """

    prices = np.asarray(prices, dtype=float)
    inflows = np.asarray(inflows, dtype=float)

    if len(prices) != len(inflows):
        raise ValueError("prices and inflows must have the same length")

    number_of_hours = len(prices)
    factors = (
        np.ones(number_of_hours)
        if head_factors is None
        else np.asarray(head_factors, dtype=float)
    )
    if len(factors) != number_of_hours:
        raise ValueError("head_factors must contain one value per hour")

    state = make_initial_state()
    if initial_state is not None:
        state.update(initial_state)

    model = pyo.ConcreteModel()
    model.HOURS = pyo.RangeSet(1, number_of_hours)
    model.UNITS = pyo.Set(initialize=list(TURBINES))

    # ------------------------- 1. decision variables -------------------------

    model.flow = pyo.Var(
        model.UNITS,
        model.HOURS,
        bounds=lambda model, unit, hour: (
            0,
            TURBINES[unit]["maximum_flow"],
        ),
    )
    model.power_mw = pyo.Var(
        model.UNITS,
        model.HOURS,
        within=pyo.NonNegativeReals,
    )
    model.spill = pyo.Var(
        model.HOURS,
        bounds=(0, RESERVOIR["maximum_spill"]),
    )

    if run_of_river:
        fixed_storage = state["initial_storage"]
        model.storage = pyo.Var(
            model.HOURS,
            bounds=(fixed_storage, fixed_storage),
        )
    else:
        model.storage = pyo.Var(
            model.HOURS,
            bounds=(
                RESERVOIR["minimum_storage"],
                RESERVOIR["maximum_storage"],
            ),
        )

    model.is_on = pyo.Var(
        model.UNITS,
        model.HOURS,
        within=pyo.Binary,
    )
    model.started = pyo.Var(
        model.UNITS,
        model.HOURS,
        within=pyo.Binary,
    )
    model.stopped = pyo.Var(
        model.UNITS,
        model.HOURS,
        within=pyo.Binary,
    )

    # ---------------------- 2. reservoir water balance ----------------------

    def water_balance_rule(model, hour):
        if hour == 1:
            beginning_storage = state["initial_storage"]
        else:
            beginning_storage = model.storage[hour - 1]

        total_turbine_flow = sum(
            model.flow[unit, hour] for unit in model.UNITS
        )

        return model.storage[hour] == beginning_storage + FLOW_TO_STORAGE * (
            inflows[hour - 1]
            - total_turbine_flow
            - model.spill[hour]
        )

    model.water_balance = pyo.Constraint(
        model.HOURS,
        rule=water_balance_rule,
    )

    # --------------------- 3. final-storage requirement ---------------------

    if not run_of_river:
        target = state["target_final_storage"]

        if final_storage_penalty is None:
            model.final_storage = pyo.Constraint(
                expr=model.storage[number_of_hours] >= target
            )
        else:
            model.final_storage_shortfall = pyo.Var(
                within=pyo.NonNegativeReals
            )
            model.final_storage = pyo.Constraint(
                expr=(
                    model.storage[number_of_hours]
                    + model.final_storage_shortfall
                    >= target
                )
            )

    # --------------------- 4. turbine operating limits ---------------------

    def minimum_flow_rule(model, unit, hour):
        return model.flow[unit, hour] >= (
            TURBINES[unit]["minimum_flow"] * model.is_on[unit, hour]
        )

    def maximum_flow_rule(model, unit, hour):
        return model.flow[unit, hour] <= (
            TURBINES[unit]["maximum_flow"] * model.is_on[unit, hour]
        )

    model.minimum_flow = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        rule=minimum_flow_rule,
    )
    model.maximum_flow = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        rule=maximum_flow_rule,
    )

    # ------------------- 5. start-up / shut-down logic ---------------------

    def status_change_rule(model, unit, hour):
        previous_on = (
            state["initial_on"][unit]
            if hour == 1
            else model.is_on[unit, hour - 1]
        )
        return (
            model.started[unit, hour] - model.stopped[unit, hour]
            == model.is_on[unit, hour] - previous_on
        )

    model.status_change = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        rule=status_change_rule,
    )

    model.cannot_start_and_stop = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        rule=lambda model, unit, hour: (
            model.started[unit, hour] + model.stopped[unit, hour] <= 1
        ),
    )

    # ------------------------ 6. minimum up/down time -----------------------

    def events_before_horizon(history, hours_needed):
        """Count recent events that occurred before this solve began."""

        if hours_needed <= 0:
            return 0
        return sum(history[-hours_needed:])

    def minimum_up_time_rule(model, unit, hour):
        minimum_up = TURBINES[unit]["minimum_up_hours"]
        past_hours_needed = max(0, minimum_up - hour)
        starts_before = events_before_horizon(
            state["previous_starts"][unit],
            past_hours_needed,
        )
        first_hour_in_window = max(1, hour - minimum_up + 1)
        recent_starts = sum(
            model.started[unit, earlier_hour]
            for earlier_hour in range(first_hour_in_window, hour + 1)
        )
        return starts_before + recent_starts <= model.is_on[unit, hour]

    def minimum_down_time_rule(model, unit, hour):
        minimum_down = TURBINES[unit]["minimum_down_hours"]
        past_hours_needed = max(0, minimum_down - hour)
        stops_before = events_before_horizon(
            state["previous_stops"][unit],
            past_hours_needed,
        )
        first_hour_in_window = max(1, hour - minimum_down + 1)
        recent_stops = sum(
            model.stopped[unit, earlier_hour]
            for earlier_hour in range(first_hour_in_window, hour + 1)
        )
        return stops_before + recent_stops <= 1 - model.is_on[unit, hour]

    model.minimum_up_time = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        rule=minimum_up_time_rule,
    )
    model.minimum_down_time = pyo.Constraint(
        model.UNITS,
        model.HOURS,
        rule=minimum_down_time_rule,
    )

    # ------------------ 7. piecewise-linear power curves -------------------

    breakpoints = {
        unit: make_power_breakpoints(unit, number_of_power_segments)
        for unit in TURBINES
    }

    model.power_curve = pyo.Piecewise(
        model.UNITS,
        model.HOURS,
        model.power_mw,
        model.flow,
        pw_pts={
            (unit, hour): breakpoints[unit][0]
            for unit in TURBINES
            for hour in range(1, number_of_hours + 1)
        },
        f_rule=lambda model, unit, hour, flow: (
            float(factors[hour - 1])
            * float(
                np.interp(
                    flow,
                    breakpoints[unit][0],
                    breakpoints[unit][1],
                )
            )
        ),
        pw_constr_type="EQ",
        pw_repn="INC",
    )

    # -------------------------- 8. profit objective -------------------------

    energy_revenue = sum(
        prices[hour - 1] * model.power_mw[unit, hour]
        for unit in model.UNITS
        for hour in model.HOURS
    )
    startup_cost = sum(
        TURBINES[unit]["startup_cost"] * model.started[unit, hour]
        for unit in model.UNITS
        for hour in model.HOURS
    )

    end_penalty_cost = 0
    if final_storage_penalty is not None and not run_of_river:
        end_penalty_cost = (
            final_storage_penalty * model.final_storage_shortfall
        )

    model.profit = pyo.Objective(
        expr=energy_revenue - startup_cost - end_penalty_cost,
        sense=pyo.maximize,
    )

    return model


def solve_model(
    model,
    solver_name="highs",
    relative_gap=1e-4,
    time_limit_seconds=300,
    relax_binary_variables=False,
):
    """Solve a model and return a readable result dictionary."""

    if relax_binary_variables:
        pyo.TransformationFactory("core.relax_integer_vars").apply_to(model)

    start_time = time.perf_counter()

    if solver_name == "highs":
        solver = pyo.SolverFactory("appsi_highs")
        solver.config.mip_gap = relative_gap
        solver.config.time_limit = time_limit_seconds
        solver.config.load_solution = True
        solver_results = solver.solve(model)
    elif solver_name == "gurobi":
        solver = pyo.SolverFactory("gurobi_direct")
        solver_results = solver.solve(
            model,
            options={
                "MIPGap": relative_gap,
                "TimeLimit": time_limit_seconds,
            },
        )
    else:
        raise ValueError(
            f"Unknown solver '{solver_name}'. Use 'highs' or 'gurobi'."
        )

    return {
        "status": str(solver_results.solver.termination_condition),
        "objective": float(pyo.value(model.profit)),
        "best_bound": solver_results.problem.upper_bound,
        "wall_seconds": time.perf_counter() - start_time,
    }


def extract_schedule(model):
    """Copy the Pyomo solution into ordinary NumPy arrays."""

    units = list(model.UNITS)

    flow = np.array(
        [
            [pyo.value(model.flow[unit, hour]) for hour in model.HOURS]
            for unit in units
        ]
    )
    modeled_power = np.array(
        [
            [pyo.value(model.power_mw[unit, hour]) for hour in model.HOURS]
            for unit in units
        ]
    )
    is_on = np.array(
        [
            [pyo.value(model.is_on[unit, hour]) for hour in model.HOURS]
            for unit in units
        ]
    )
    started = np.array(
        [
            [pyo.value(model.started[unit, hour]) for hour in model.HOURS]
            for unit in units
        ]
    )
    stopped = np.array(
        [
            [pyo.value(model.stopped[unit, hour]) for hour in model.HOURS]
            for unit in units
        ]
    )

    return {
        "flow": flow,
        "modeled_power": modeled_power,
        "is_on": is_on,
        "started": started,
        "stopped": stopped,
        "storage": np.array(
            [pyo.value(model.storage[hour]) for hour in model.HOURS]
        ),
        "spill": np.array(
            [pyo.value(model.spill[hour]) for hour in model.HOURS]
        ),
        "number_of_hours": len(model.HOURS),
    }


def evaluate_true_revenue(schedule, prices, initial_storage=None):
    """Recalculate revenue with nonlinear power and storage-dependent head."""

    prices = np.asarray(prices, dtype=float)
    storage = schedule["storage"]
    starting_storage = (
        RESERVOIR["initial_storage"]
        if initial_storage is None
        else initial_storage
    )
    previous_storage = np.concatenate([[starting_storage], storage[:-1]])
    interval_head = calculate_head(0.5 * (storage + previous_storage))

    true_power = np.array(
        [
            calculate_true_power(unit, schedule["flow"][index], interval_head)
            for index, unit in enumerate(TURBINES)
        ]
    )
    startup_cost = sum(
        TURBINES[unit]["startup_cost"]
        * schedule["started"][index].sum()
        for index, unit in enumerate(TURBINES)
    )
    revenue = float((true_power * prices).sum() - startup_cost)

    return {
        "revenue": revenue,
        "power": true_power,
        "head": interval_head,
    }


def solve_with_head_iteration(
    prices,
    inflows,
    solver_name="highs",
    maximum_iterations=10,
    relative_tolerance=1e-4,
    **model_options,
):
    """Repeat MILP solves until the assumed head is self-consistent.

    One iteration performs this mapping:

        head factors -> solve -> storage -> calculated head -> new factors

    A fixed point is reached when repeating the mapping no longer changes the
    objective by a meaningful amount.
    """

    head_factors = np.ones(len(prices))
    previous_objective = None
    history = []

    for iteration in range(1, maximum_iterations + 1):
        model = build_model(
            prices,
            inflows,
            head_factors=head_factors,
            **model_options,
        )
        solve_result = solve_model(model, solver_name=solver_name)
        schedule = extract_schedule(model)

        previous_storage = np.concatenate(
            [[RESERVOIR["initial_storage"]], schedule["storage"][:-1]]
        )
        interval_storage = 0.5 * (
            schedule["storage"] + previous_storage
        )
        new_head_factors = (
            calculate_head(interval_storage) / RESERVOIR["reference_head"]
        )
        maximum_factor_change = float(
            np.max(np.abs(new_head_factors - head_factors))
        )

        objective = solve_result["objective"]
        objective_change = (
            None
            if previous_objective is None
            else abs(objective - previous_objective)
        )
        history.append(
            {
                "iteration": iteration,
                "objective": objective,
                "objective_change": objective_change,
                "maximum_head_factor_change": maximum_factor_change,
                "wall_seconds": solve_result["wall_seconds"],
                "status": solve_result["status"],
            }
        )

        head_factors = new_head_factors

        if (
            previous_objective is not None
            and objective_change
            <= relative_tolerance * max(abs(previous_objective), 1.0)
        ):
            break

        previous_objective = objective

    return model, schedule, history
