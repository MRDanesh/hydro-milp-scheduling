"""Draw the back-test figure from the saved results.

    python backtest_charts.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cascade_charts as cc

RESULTS = cc.RESULTS_FOLDER
PERSISTENCE, PERFECT = "#8a8a8a", "#191919"
FORECAST_COLOR = {"persistence": PERSISTENCE, "perfect": PERFECT}
FORECAST_LABEL = {"persistence": "Persistence forecast", "perfect": "Real flow as forecast"}


def draw_backtest():
    saved = json.loads((RESULTS / "backtest.json").read_text())
    weeks = saved["weeks"]
    pf = saved["perfect_foresight_by_week"]
    runs = saved["runs"]

    def score(forecast, strategy, week):
        return next(r["score"] for r in runs if r["forecast"] == forecast
                    and r["strategy"] == strategy and r["week"] == week)

    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    labels = [pd.Timestamp(w).strftime("Nov %-d") for w in weeks] + ["All four"]
    x = np.arange(len(labels))
    for j, name in enumerate(("persistence", "perfect")):
        values = [100 * score(name, "together", w) / pf[w]["together"] for w in weeks]
        total = sum(score(name, "together", w) for w in weeks)
        values.append(100 * total / sum(pf[w]["together"] for w in weeks))
        bars = left.bar(x + (j - 0.5) * 0.36, values, 0.34, color=FORECAST_COLOR[name],
                        label=FORECAST_LABEL[name])
        for bar, v in zip(bars, values):
            if v < 99.95:
                left.text(bar.get_x() + bar.get_width() / 2, v - 0.05, f"{v:.1f}",
                          ha="center", va="top", fontsize=8, color="white")
    left.axhline(100, color=cc.INK, linewidth=0.8)
    left.set_xticks(x, labels)
    left.set_xlabel("Week starting")
    left.tick_params(axis="x", length=0)
    left.set(title="Daily re-planning with one joint plan, % of perfect foresight",
             ylim=(98, 100.25), ylabel="%")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    gains = []
    for name in ("persistence", "perfect"):
        together = sum(score(name, "together", w) for w in weeks)
        separate = sum(score(name, "separate", w) for w in weeks)
        gains.append(100 * (together / separate - 1))
    gains.append(100 * (sum(pf[w]["together"] for w in weeks)
                        / sum(pf[w]["separate"] for w in weeks) - 1))
    names = ["Daily,\npersistence", "Daily,\nreal flow", "One plan,\nweek known"]
    colors = [PERSISTENCE, PERFECT, cc.PLANT_A]
    bars = right.bar(np.arange(3), gains, 0.55, color=colors)
    for bar, v in zip(bars, gains):
        right.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"+{v:.2f}%",
                   ha="center", va="bottom", fontsize=9)
    right.set_xticks(np.arange(3), names)
    right.tick_params(axis="x", length=0)
    right.set(title="Gain of one joint plan over separate plans", ylabel="%", ylim=(0, 0.45))
    figure.tight_layout(w_pad=3)
    cc.save(figure, "backtest")


if __name__ == "__main__":
    draw_backtest()
