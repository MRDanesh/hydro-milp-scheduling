# Scheduling a hydropower cascade with mixed-integer linear programming

Two hydro plants sit on the same river and sell electricity into the Ontario day-ahead
market. The water that leaves the upper plant (A) reaches the reservoir of the lower plant
(B) three hours later, so the same water makes electricity twice. Every hour the plants
decide which of their four turbines run and how much water goes through each one. This
repository writes that decision as a mixed-integer linear program (MILP) in Pyomo, solves it
with HiGHS, and tests it on real prices and river flows from November 2026. It compares three
ways to run the river: without using the reservoirs (run-of-river), with each plant planning
for itself, and with one joint plan for both plants.

**Main results (week of Nov 4–10, 2026)**

| | Plant A | Plant B | Water left in B | Total |
|---|---|---|---|---|
| Run-of-river | $27,629 | $22,385 | $0 | $50,014 |
| Separate plans | $35,706 | $23,286 | $325 | $59,317 |
| One joint plan | $35,526 | $23,570 | $325 | **$59,421** |

Using the reservoirs raises the weekly revenue by 18.8%. Planning both plants together adds
0.18% this week, 0.17–0.43% in the four weeks of November, and up to 0.86% when reservoir B is
small. The joint model has 8,736 variables (2,688 binary); one solve takes about 40–50 s with
HiGHS.

**Planning with a forecast.** Re-planned every day with a persistence inflow forecast instead of
perfect knowledge of the river, the joint plan earns **99.71%** of the perfect-foresight value
over the four weeks of November ([back-test](#back-test-daily-re-planning-with-a-forecast)).

![The cascade](results/cascade/figures/system.png)

## Data

| Input | Source | File(s) |
|---|---|---|
| Hourly electricity price ($/MWh) | IESO, *Day-Ahead Hourly Ontario Zonal Energy Price* report | `data/raw/DA_YYYYMMDD.xml` |
| River inflow to plant A (m³/s), 5-minute | Water Survey of Canada real-time data, station 02GA003, Grand River at Galt | `data/raw/realtime_02GA003_*.json` |

Real-time flow timestamps are in UTC and are converted to EST (UTC−5), averaged to hourly
values and gap-filled by linear interpolation. Prices are treated as known for the whole week;
inflows are known in the weekly study and forecast in the back-test. In the main week the price is $15–148/MWh (mean $50.6) and the inflow 13.0–18.6
m³/s.

Two inputs are **assumed**: side streams between the plants add a quarter of the flow at Galt,
$I^B_t = 0.25\,I^A_t$, and the water needs $\tau = 3$ hours to travel from A to B.

## The plants

Both plants are **hypothetical**, sized so that the river fits their turbines.

| | Plant A (upstream) | Plant B (downstream) |
|---|---|---|
| Storage limits $[S^{\min}, S^{\max}]$ | 1.0–4.0 hm³ | 0.5–1.0 hm³ |
| Storage at start and end of the week | 2.5 hm³ | 0.75 hm³ |
| Head $[h^{\min}, h^{\max}]$, reference head $h^{\text{ref}}$ | 22–28 m, 25 m | 15.5–16.5 m, 16 m |
| Unit 1: flow when on, start-up cost | 5–15 m³/s, $150 | 5–14 m³/s, $120 |
| Unit 2: flow when on, start-up cost | 3–10 m³/s, $100 | 3–9 m³/s, $80 |
| Power at full flow and reference head | 5.4 MW | 3.2 MW |

Every unit stays on for at least 3 h after a start and off for at least 2 h after a stop. The
head grows linearly with storage, and power follows from the efficiency curve:

$$h_p(S) = h^{\min}_p + (h^{\max}_p - h^{\min}_p)\,\frac{S - S^{\min}_p}{S^{\max}_p - S^{\min}_p},\qquad
\eta(q) = \eta^{\max} - 0.8\left(\frac{q}{q^{\max}} - 0.8\right)^2,\qquad
P = G\,\eta(q)\,q\,h,$$

with $\eta^{\max} = 0.92$ (unit 1) and 0.91 (unit 2), and $G = 9.81\times10^{-3}$ MW per (m³/s·m).

## The optimization model

**Indices:** plants $p \in \{A, B\}$, units $u \in \{1, 2\}$, hours $t = 1,\dots,T$ ($T = 168$).

**Decision variables**

| Symbol | Meaning | Type | Name in code |
|---|---|---|---|
| $q_{p,u,t}$ | turbine flow (m³/s) | continuous | `flow` |
| $P_{p,u,t}$ | power (MW) | continuous | `power_mw` |
| $x_{p,u,t}$ | 1 if the unit is on | binary | `is_on` |
| $y_{p,u,t}$, $z_{p,u,t}$ | the unit starts / stops (become 0 or 1 by themselves) | continuous in [0, 1] | `started`, `stopped` |
| $\delta_{p,u,t,i}$ | used part of piece $i$ of the power curve | continuous in [0, 1] | `fill` |
| $w_{p,u,t,i}$ | 1 if piece $i$ is full | binary | `full` |
| $S_{p,t}$ | storage at the end of hour $t$ (hm³) | continuous | `storage` |
| $s_{p,t}$ | spill (m³/s) | continuous | `spill` |

**Objective:** energy revenue minus start-up costs, plus a value for water left in B, plus the
head benefit $H$ (below):

$$\max \sum_{t}\sum_{p,u}\Big(\lambda_t P_{p,u,t} - K_{p,u}\,y_{p,u,t}\Big) + \sum_p V_p\big(S_{p,T} - S^{\text{end}}_p\big) + H .$$

$V_A = 0$. $V_B$ is the 25th-percentile price of the week times the 40 MWh that 1 hm³ makes at
plant B (about $1,300/hm³), because the small reservoir B cannot always return exactly to its
target when a lot of water arrives late.

**Constraints**

| | Equation | Meaning |
|---|---|---|
| Release of A | $R^A_t = \sum_u q_{A,u,t} + s_{A,t}$ | turbines plus spill |
| Water balance A | $S_{A,t} = S_{A,t-1} + C\big(I^A_t - R^A_t\big)$ | $C = 0.0036$ hm³ per (m³/s·h) |
| Water balance B | $S_{B,t} = S_{B,t-1} + C\big(I^B_t + R^A_{t-\tau} - \sum_u q_{B,u,t} - s_{B,t}\big)$ | the cascade: B receives A's release $\tau$ hours later; $R^A_{t-\tau} = R^0$ for $t \le \tau$ |
| Storage limits | $S^{\min}_p \le S_{p,t} \le S^{\max}_p$ | |
| End of week | $S_{p,T} \ge S^{\text{end}}_p$ | |
| Water in the river | $\sum_{t=T-\tau+1}^{T} R^A_t = \tau R^0$ | the same water travels between the plants at the end as at the start |
| Start/stop logic | $y - z = x_{t} - x_{t-1},\quad y + z \le 1$ | a start is an off→on change |
| Minimum up / down time | $\sum_{k=t-2}^{t} y_k \le x_t,\quad \sum_{k=t-1}^{t} z_k \le 1 - x_t$ | on ≥ 3 h, off ≥ 2 h |
| Flow on the curve | $q = q^{(0)}x + \sum_{i=1}^{4}\big(q^{(i)} - q^{(i-1)}\big)\delta_i$ | 0 when off, $q^{\min}$ to $q^{\max}$ when on |
| Power on the curve | $P = f_{p,t}\big[P^{(0)}x + \sum_{i=1}^{4}\big(P^{(i)} - P^{(i-1)}\big)\delta_i\big]$ | piecewise-linear curve times a head factor |
| Pieces in order | $\delta_1 \le x,\quad \delta_{i+1} \le w_i \le \delta_i$ | piece $i+1$ only after piece $i$ is full |

$R^0$, the flow that left A before the week, is the river flow of the first hour.

### Linearizing the power curve

At the reference head, the curve between $q^{\min}$ and $q^{\max}$ is replaced by four straight
pieces with equally spaced breakpoints $q^{(i)}$ and powers $P^{(i)} = G\,\eta(q^{(i)})\,q^{(i)}\,h^{\text{ref}}$.
Because efficiency rises and then falls, the second piece is steeper than the first (the curve
is not concave). The binaries $w$ stop the solver from filling a steeper piece first.

### Head: successive linearization with a head benefit

True power is proportional to $h(S)$, so it is a product of flow and storage, which an MILP
cannot hold. The model is solved a few times. In each solve the head factor
$f_{p,t} = h_p(\bar S_{p,t})/h^{\text{ref}}_p$, with $\bar S_{p,t} = \tfrac12(S_{p,t-1} + S_{p,t})$, is fixed
at the value of the previous solution (1 in the first solve). The objective also contains a
linear estimate of the extra revenue a fuller reservoir would give:

$$H = \sum_p\sum_t \lambda_t\,\hat P_{p,t}\,\frac{h_p(\bar S_{p,t})/h^{\text{ref}}_p - \hat f_{p,t}}{\hat f_{p,t}},$$

where $\hat P$ and $\hat f$ are the plant power and head factor of the previous solution. $H$ is
linear in storage because $h$ is. After every solve the schedule is re-scored with the exact
nonlinear power and head (`evaluate_true_revenue`), the factors are updated, and the loop stops
when the re-scored revenue changes by less than 0.02% (at most 6 solves). The best re-scored
schedule is kept. For plant A alone, $H$ raises the re-scored revenue by 3.3% compared with
updating the head only between solves. This is a heuristic: it does not guarantee the global
optimum of the nonlinear problem.

## Strategies and results

`run_cascade.py` compares:

1. **Run-of-river:** both storages fixed, every plant passes its inflow straight through.
2. **Separate plans:** A plans for itself; B then plans with A's releases, delayed by $\tau$, known for the whole week.
3. **One joint plan:** one model for all four units, started from the separate plans, so it is never worse.

All plans return reservoir A to its target and leave the same water in the river.

![Joint plan for Nov 4-10](results/cascade/figures/schedule.png)

| Week starting | Nov 3 | Nov 10 | Nov 17 | Nov 24 | Total |
|---|---|---|---|---|---|
| Run-of-river | $48,672 | $60,588 | $40,197 | $55,853 | $205,309 |
| Separate plans | $56,682 | $69,181 | $45,333 | $62,259 | $233,455 |
| One joint plan | $56,842 | $69,482 | $45,408 | $62,518 | $234,249 |
| Gain of the joint plan | 0.28% | 0.43% | 0.17% | 0.42% | 0.34% |

In the main week, plant A gives up $179 in the joint plan by timing some releases for B, and B
gains $283 because it no longer spills the 0.12 hm³ it spills under the separate plans. The
gain is small because the separate plans already give B a perfect view of A's releases. It
grows when B has little storage to absorb A's large releases: 0.13% with 1 hm³ of usable
storage, 0.86% with 0.1 hm³ (where the separate plans spill 1.0 hm³ at B and the joint plan
halves this). A travel time of 1 to 12 h gives 0.18–0.37%. The solver tolerance is 0.05%, so
differences below about 0.1% are not meaningful.

![When planning together helps](results/cascade/figures/when_it_matters.png)

## Back-test: daily re-planning with a forecast

The study above is **perfect foresight**: each week is planned once with the whole week's river
flow known. `run_cascade_backtest.py` replays the four weeks of November with a rolling
horizon. Every day at midnight:

1. forecast the flow at Galt to the end of the week (side streams: 25% of the forecast);
2. plan both plants from now to the end of the week (separately, or one joint plan started from the separate plans), from the real state of this moment;
3. apply only the first 24 hours to the **real** flow: cut turbine flow if a reservoir would go below its minimum, spill if it would go above its maximum;
4. carry the real state into the next day: storages, unit status and the hours it has been kept (minimum up/down times across midnight), and the water still travelling from A to B.

The end-of-week rules are soft in these plans ($100,000 per hm³ missing). Each week is scored as
real revenue plus the value of the water left, or minus the water missing, at the 25th-percentile
price of the week: water in A counts at A and B, water in B and in the river at B only. The
perfect-foresight plans are scored the same way.

**Forecasts:**

- **Persistence:** every future hour equals the last observed hour. For the first forecast (Nov 3, 00:00) the flow before the data starts is taken equal to the first hour, as for $R^0$.
- **Real flow:** the measured flow itself, to separate the effect of re-planning from the effect of forecast errors.

**Results** (one joint plan, % of perfect foresight):

| Week starting | Nov 3 | Nov 10 | Nov 17 | Nov 24 | Four weeks |
|---|---|---|---|---|---|
| Daily re-planning, persistence | 99.0% | 99.9% | 99.9% | 100.0% | 99.71% ($233,574) |
| Daily re-planning, real flow | 100.0% | 100.0% | 100.0% | 100.0% | 100.00% ($234,259) |
| Perfect foresight, one plan a week | | | | | $234,249 |
| Run-of-river | | | | | 87.6% ($205,309) |

| Gain of one joint plan over separate plans | Daily, persistence | Daily, real flow | Perfect foresight |
|---|---|---|---|
| Four weeks | 0.36% | 0.37% | 0.34% |

![Back-test](results/cascade/figures/backtest.png)

- Re-planning itself costs nothing: with the real flow as forecast it matches the one-shot plans.
- With persistence, the joint plan keeps 97.7% of the value of the reservoirs over run-of-river. The loss is in the two weeks with rain: on Nov 5 reservoir A was full when the unforecast rain arrived and spilled 0.15 hm³; in the last week A ended 0.47 hm³ above target. Without the value of the water left, the daily joint plan earns 98.9% of the perfect-foresight revenue.
- Planning together pays as much with a forecast as with perfect foresight (0.36% against 0.34%).
- Turbine flow was cut in one run only (separate plans, week of Nov 10, plant B, 0.002 hm³); no unit ran below its minimum flow.

## Checks

`test_cascade.py`:

1. the travel-time delay shifts water correctly;
2. with plant B removed, the model gives the optimum of the single-plant model (fixed head, Nov 4–10);
3. the saved plans are replayed hour by hour **without Pyomo**: delayed water balance, storage limits, end targets, flow limits and minimum up/down times;
4. the separate and joint plans leave the same water in reservoir A and in the river;
5. the joint plan is never worse than the separate plans, and every solve is optimal.

`test_backtest.py`:

1. persistence repeats the last observed hour;
2. the real hourly operation of every run, replayed with the measured flow, obeys the delayed water balance and the storage limits;
3. all 16 runs are complete, and no unit ran below its minimum flow.

## Files

| File | Content |
|---|---|
| `data_inputs.py` | load prices and inflows, data checks |
| `cascade_plants.py` | data of both plants, head, power and water-value formulas, power-curve breakpoints |
| `cascade_model.py` | Pyomo model for one or two plants, travel time, head benefit, true-revenue re-scoring, head iteration |
| `run_cascade.py` | the study: four weeks, travel time and reservoir size |
| `cascade_charts.py` | figures, redrawn from the saved results |
| `test_cascade.py` | the five checks of the weekly study |
| `run_cascade_backtest.py` | the back-test: daily re-planning with two forecasts, two strategies, four weeks |
| `backtest_charts.py` | back-test figure |
| `test_backtest.py` | the three checks of the back-test |
| `results/cascade/` | results (`cascade.json`, `backtest.json`), hourly schedules (CSV) and figures |

## Running

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python run_cascade.py          # full study, about 3-4 min with 6 processes
python run_cascade.py --quick  # main week only, prints the result (about 1 min)
python test_cascade.py         # the checks
python cascade_charts.py       # redraw the figures

python run_cascade_backtest.py # back-test, about 8 min with 8 processes
python test_backtest.py        # checks of the back-test
python backtest_charts.py      # redraw the back-test figure
```

The earlier single-plant version of this project (one reservoir, Monte Carlo inflow scenarios
and a rolling-horizon back-test) is kept on the
[`single-plant`](https://github.com/MRDanesh/hydro-milp-scheduling/tree/single-plant) branch.

## Limitations

- The plants are hypothetical; the river flows at Galt and the prices are real.
- The side-stream inflow is assumed, and the travel time is constant.
- Prices are assumed known for the whole week, also in the back-test.
- The back-test forecast is persistence; it cannot see rain coming.
- End-of-week storage is a fixed target for A; only extra water in B has a value.
- The level of reservoir B does not affect the head of plant A (no tailwater effect).
- Head iteration is a heuristic and does not guarantee the global optimum.
- No ramping limits or environmental minimum flows.

Data: IESO public market reports; Environment and Climate Change Canada hydrometric data,
used under the Open Government Licence – Canada.
