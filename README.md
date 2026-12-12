# Hydropower scheduling with mixed-integer linear programming

A small hydro plant with a reservoir and two turbines sells electricity into the Ontario
day-ahead market. Every hour it decides which turbines run and how much water goes
through each one. Holding water back when prices are low and releasing it when prices are
high earns more than passing the river straight through (run-of-river). This repository
writes that decision as a mixed-integer linear program (MILP) in Pyomo, solves it with
HiGHS (and Gurobi for comparison), and tests it on real prices and river flows from
November 2026.

**Main results (week of Nov 4–10, 2026)**

| | Weekly revenue |
|---|---|
| Run-of-river | $27,629 |
| Optimized MILP (head iterated, re-scored with the nonlinear model) | **$34,723 (+25.7%)** |
| 50 Monte Carlo inflow scenarios, mean gain over run-of-river | +25.9% (5th–95th percentile 15.2–34.7%) |
| Four-week back-test, daily re-planning with a persistence forecast | 99.4% of perfect-foresight revenue |

The full-week MILP has 5,040 variables (2,352 binary) and solves in about 5 s with HiGHS.

![Optimized schedule](results/figures/schedule.png)

## Data

| Input | Source | File(s) |
|---|---|---|
| Hourly electricity price ($/MWh) | IESO, *Day-Ahead Hourly Ontario Zonal Energy Price* report | `data/raw/DA_YYYYMMDD.xml` |
| River inflow (m³/s), 5-minute | Water Survey of Canada real-time data, station 02GA003, Grand River at Galt | `data/raw/realtime_02GA003_*.json` |
| Daily river flow, Oct–Dec 2025 | Water Survey of Canada HYDAT daily means, same station | `data/raw/hydat_02GA003_2025Q4.json` |

Real-time flow timestamps are in UTC and are converted to EST (UTC−5), averaged to hourly
values and gap-filled by linear interpolation. Prices are treated as known.

The plant itself is **hypothetical**, sized so that the Grand River flow fits its turbines.

## The plant

**Reservoir:** storage $S$ between 1 and 4 hm³ (1 hm³ = 10⁶ m³), starting and ending the week
at 2.5 hm³. The net head grows linearly with storage, from 22 m when empty to 28 m when full:

$$h(S) = h_{\min} + (h_{\max}-h_{\min})\,\frac{S-S_{\min}}{S_{\max}-S_{\min}} = 22 + 2\,(S-1)\ \text{m}.$$

**Turbines:**

| | Unit 1 | Unit 2 |
|---|---|---|
| Flow range when on, $[\underline q_u,\ \overline q_u]$ | 5–15 m³/s | 3–10 m³/s |
| Peak efficiency $\eta^{\max}_u$, at $q = 0.8\,\overline q_u$ | 0.92 | 0.91 |
| Start-up cost $C^{su}_u$ | $150 | $100 |
| Minimum up / down time | 3 h / 2 h | 3 h / 2 h |

Efficiency is a parabola that peaks at 80% of the maximum flow, and power follows from
$\rho g q h$ (with $q$ in m³/s and $h$ in m, $G = 9.81\times10^{-3}$ converts to MW):

$$\eta_u(q) = \eta^{\max}_u - 0.8\left(\frac{q}{\overline q_u} - 0.8\right)^2, \qquad
p_u(q,h) = G\,\eta_u(q)\,q\,h\ \ \text{[MW]}.$$

At 25 m head the plant is about 5.4 MW (3.27 + 2.15 MW).

## The optimization model

**Indices:** hours $t = 1,\dots,T$ ($T = 168$), units $u \in \{1,2\}$.

**Inputs:** price $\lambda_t$ ($/MWh), inflow $I_t$ (m³/s), and $C = 0.0036$ hm³, the volume
of 1 m³/s flowing for one hour.

**Decision variables**

| Symbol | Meaning | Type | Name in code |
|---|---|---|---|
| $q_{u,t}$ | turbine flow (m³/s) | continuous | `flow` |
| $p_{u,t}$ | power (MW) | continuous | `power_mw` |
| $S_t$ | storage at the end of hour $t$ (hm³) | continuous | `storage` |
| $s_t$ | spill (m³/s) | continuous | `spill` |
| $x_{u,t}$ | 1 if the unit is on | binary | `is_on` |
| $y_{u,t}$ | 1 if the unit starts | binary | `started` |
| $z_{u,t}$ | 1 if the unit stops | binary | `stopped` |

**Objective: maximize revenue minus start-up costs**

$$\max \sum_{t}\sum_{u}\lambda_t\,p_{u,t} \;-\; \sum_{t}\sum_{u} C^{su}_u\,y_{u,t}$$

**Constraints**

| | Equation | Meaning |
|---|---|---|
| Water balance | $S_t = S_{t-1} + C\,\big(I_t - \sum_u q_{u,t} - s_t\big)$ | storage changes by inflow minus outflow |
| Storage limits | $1 \le S_t \le 4$ | |
| End of week | $S_T \ge 2.5$ | do not empty the reservoir at the end |
| On/off flow limits | $\underline q_u\,x_{u,t} \le q_{u,t} \le \overline q_u\,x_{u,t}$ | flow is 0, or between min and max |
| Start/stop logic | $y_{u,t} - z_{u,t} = x_{u,t} - x_{u,t-1},\quad y_{u,t}+z_{u,t}\le 1$ | a start is an off→on change |
| Minimum up time | $\sum_{k=t-2}^{t} y_{u,k} \le x_{u,t}$ | on for at least 3 h after a start |
| Minimum down time | $\sum_{k=t-1}^{t} z_{u,k} \le 1 - x_{u,t}$ | off for at least 2 h after a stop |
| Power curve | $p_{u,t} = f_t\,\hat p_u(q_{u,t})$ | piecewise-linear curve times a head factor |

### Linearizing the power curve

$\hat p_u$ is the power curve at the reference head of 25 m, replaced by straight segments
between six breakpoints: 0, $\underline q_u$, and four equal steps up to $\overline q_u$.
Because efficiency rises and then falls, the curve is not concave, so the segments must be
filled in order. Pyomo's incremental (`INC`) formulation does this with fill fractions
$\delta_i \in [0,1]$ and ordering binaries $w_i$:

$$q = \sum_i \big(q^{(i)}-q^{(i-1)}\big)\,\delta_i,\qquad
\hat p = \sum_i \big(P^{(i)}-P^{(i-1)}\big)\,\delta_i,\qquad
\delta_{i+1} \le w_i \le \delta_i .$$

### Head: fixed-point iteration

True power is $G\,\eta(q)\,q\,h(S)$, a product of two decisions, which an MILP cannot hold.
The head in each hour is therefore fixed as a factor $f_t = h(\bar S_t)/25$, where
$\bar S_t = \tfrac12(S_{t-1}+S_t)$, and updated by iteration:

1. start with $f_t = 1$ (25 m everywhere) and solve;
2. compute the head from the storage path of the solution and update $f_t$;
3. solve again; stop when the objective changes by less than $10^{-4}$ (relative).

It converges in four solves. Every schedule is then re-scored with the true nonlinear power
and the true head (`evaluate_true_revenue`). The fixed-head model underestimates its revenue
by 2.8% (its schedule keeps the reservoir mostly above the starting level, at up to 27 m of
head, while the model assumes 25 m); after iteration the model and the true revenue agree
within $12. The iteration is a heuristic: it makes the revenue estimate consistent, but it
does not guarantee a better schedule (here the fixed-head schedule re-scores 0.3% higher).

## Studies

`run_project.py` (one week, Nov 4–10):

1. **Run-of-river:** storage fixed, so outflow equals inflow every hour.
2. **LP relaxation:** binaries allowed in [0, 1], an upper bound on the fixed-head MILP ($34,152, 1% above it).
3. **MILP with fixed head** (25 m).
4. **MILP with head iteration.**
5. **Start-up cost** × 0, 1, 5 and 20: from 19 starts down to 2.
6. **End-of-week storage** 1.5, 2.5 and 3.5 hm³: keeping 1 hm³ more costs about $1,430; keeping 1 hm³ less earns nothing extra.
7. **HiGHS vs Gurobi** on 24 h and 48 h windows (same optimum; similar time on 24 h, Gurobi about 7× faster on 48 h) and HiGHS
   on the full week. The pip licence of `gurobipy` is limited to 2,000 variables, so Gurobi is
   not run on the full week.
8. **Monte Carlo:** 50 inflow scenarios from a log-AR(1) model fitted to daily flows of
   Oct–Dec 2025. With $a_d$ the log-flow anomaly about a 7-day moving average,
   $a_d = \phi_d a_{d-1} + \varepsilon_d$ gives $\phi_d = 0.354$, $\sigma_d = 0.159$; the hourly
   model keeps the same daily correlation and stationary variance,
   $\phi_h = \phi_d^{1/24}$, $\sigma_h = \sigma_d\sqrt{(1-\phi_h^2)/(1-\phi_d^2)}$, and
   scenarios are $I^{(k)}_t = I_t\exp(e_t - \tfrac12 s_0^2)$ with $e_t = \phi_h e_{t-1} + \sigma_h\xi_t$.

`run_backtest.py` (four weeks, Nov 3–30): every day at midnight, forecast the inflow as the
last observed value (persistence), optimize to the end of the week with a soft end-storage
target, apply only the first 24 hours to the **actual** inflow (cutting flow or spilling if
needed), and carry the real storage and unit status into the next day. This is compared with
perfect foresight, the same loop with a perfect forecast, and run-of-river.

| Week starting | Nov 3 | Nov 10 | Nov 17 | Nov 24 | Total |
|---|---|---|---|---|---|
| Run-of-river | $26,919 | $33,612 | $22,475 | $31,709 | $114,715 |
| Rolling horizon, persistence | $32,231 | $38,954 | $25,067 | $34,293 | $130,544 |
| Perfect foresight | $32,133 | $38,962 | $25,207 | $35,015 | $131,316 |

The rolling horizon captures 99.4% of perfect foresight. The only week with a visible loss is
the last one, when a rain event raised the inflow and the persistence forecast kept more water
than needed (the week ends at 2.97 hm³ instead of 2.5).

## Files

| File | Content |
|---|---|
| `data_inputs.py` | load prices and inflows, data checks, AR(1) fit, inflow scenarios |
| `plant.py` | plant data, head, efficiency and power equations, power-curve breakpoints |
| `optimization.py` | Pyomo model, solver call, schedule extraction, true-revenue check, head iteration |
| `charts.py` | figures |
| `run_project.py` | the eight cases of the weekly study |
| `run_backtest.py` | the four-week rolling-horizon back-test |
| `results/` | `results.json`, `backtest.json`, hourly schedules (CSV) and figures |

## Running

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python run_project.py               # full study, about 1.5-2 h (50 scenarios)
python run_project.py --scenarios 3 # quick test
python run_backtest.py              # four-week back-test, about 7 min
```

HiGHS (installed with `highspy`) is enough for every case. Gurobi is optional and only used
in the solver comparison; if it is missing, that comparison records an error and the study
continues.

## Limitations

- The plant is hypothetical; the river flows and prices are real.
- Prices are assumed known for the whole week.
- The end-of-week storage is a fixed target, not a value for leftover water.
- Head iteration is a heuristic and does not guarantee the global optimum of the nonlinear
  problem.
- No ramping limits or environmental minimum flows.

Data: IESO public market reports; Environment and Climate Change Canada hydrometric data,
used under the Open Government Licence – Canada.
