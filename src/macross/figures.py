"""The seven figures. Static PNGs, one axis per panel, colours in the fixed order of vizstyle.SERIES."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, PercentFormatter  # noqa: E402

from . import vizstyle as vz  # noqa: E402

vz.apply()
matplotlib.rcParams["axes.axisbelow"] = True
PCT = PercentFormatter(1.0, decimals=0)
DOLLARS = FuncFormatter(lambda v, _: f"${v:,.0f}")


def _save(fig, out, dpi):
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_signal(win, ticker, day, out, dpi):
    """The brief's chart: both moving averages from 3 days before to 3 days after the chosen signal."""
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = win.relative_day.to_numpy()
    for col, c, mk, name in (("SMA_short", vz.SERIES[0], "o", "5-day SMA"), ("SMA_long", vz.SERIES[1], "s", "9-day SMA")):
        ax.plot(x, win[col], color=c, marker=mk, ms=7, lw=2, label=name, mec="white", mew=1.2)
    ax.axvline(0, color=vz.INK_2, lw=0.9, ls="--")
    ax.annotate("signal", (0, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points", fontsize=8.5, color=vz.INK_2)
    ax.set_xticks(x, [f"{d:+d}\n{i.strftime('%d %b')}" for d, i in zip(x, win.index)])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.2f}"))
    ax.set_xlabel("trading days from the signal")
    ax.set_ylabel("moving average of the close")
    ax.set_title(f"{ticker}: the 5-day and 9-day averages around the signal of {day:%d %B %Y}")
    ax.legend(loc="upper right")
    _save(fig, out, dpi)


def fig_value(v, tbills, qqq, initial, out, dpi):
    """The rule's daily value through 2025 against T-bills and QQQ held, all from $1,000."""
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for s, c, name in ((v, vz.SERIES[0], "the rule"), (tbills, vz.SERIES[2], "T-bills"), (qqq, vz.SERIES[1], "QQQ held")):
        ax.plot(s.index, s.values, color=c, lw=2)
        ax.annotate(f"{name}  ${s.iloc[-1]:,.0f}", (s.index[-1], s.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=8.5, color=vz.INK, va="center")
    ax.axhline(initial, color=vz.INK_2, lw=0.8)
    span = v.index[-1] - v.index[0]
    ax.set_xlim(v.index[0], v.index[-1] + span * 0.17)
    ticks = list(pd.date_range(v.index[0], v.index[-1], freq="QS")) + [v.index[-1]]
    ax.set_xticks(ticks, [d.strftime("%d %b") for d in ticks])
    ax.yaxis.set_major_formatter(DOLLARS)
    ax.set_ylabel("portfolio value")
    ax.set_title("2025, from $1,000")
    _save(fig, out, dpi)


def fig_trades(tr, out, dpi):
    """Every 2025 trade's return on its cost, in entry order, coloured by fund."""
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    colours = {"TQQQ": vz.SERIES[0], "SQQQ": vz.SERIES[1]}
    x = np.arange(len(tr))
    ax.bar(x, tr["return"], color=[colours[t] for t in tr.ticker], width=0.75)
    ax.axhline(0, color=vz.INK_2, lw=0.8)
    step = max(1, len(tr) // 8)
    ax.set_xticks(x[::step], [d.strftime("%d %b") for d in tr.entry_date.iloc[::step]])
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("entry date")
    ax.set_ylabel("return on the trade's cost")
    ax.set_title("Each 2025 trade")
    ax.legend(handles=[Patch(color=c, label=t) for t, c in colours.items()], loc="upper right")
    _save(fig, out, dpi)


def fig_random(rand, rule, tbills, initial, out, dpi):
    """Ending values of the random-entry paths, with the rule and T-bills marked."""
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.hist(rand, bins=60, color=vz.BLUE_RAMP[2], edgecolor="white", linewidth=0.4)
    top = ax.get_ylim()[1]
    for x, c, name, dx, ha in ((rule, vz.SERIES[1], "the rule", -6, "right"), (tbills, vz.SERIES[2], "T-bills", 6, "left")):
        ax.axvline(x, color=c, lw=2)
        ax.annotate(f"{name}\n${x:,.0f}", (x, top * 0.97), xytext=(dx, 0), textcoords="offset points", fontsize=8.5,
                    color=vz.INK, va="top", ha=ha, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.xaxis.set_major_formatter(DOLLARS)
    ax.set_xlabel("ending value on 31 December 2025")
    ax.set_ylabel("random-entry paths")
    ax.set_title("The same exits and number of trades, on random days")
    _save(fig, out, dpi)


def fig_tail(hist_months, months_2025, thr, out, dpi):
    """The rule's monthly returns over the history, the 2025 months below, and the brief's -10% line."""
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    hi = max(hist_months.max(), months_2025.max())
    bins = np.linspace(hist_months.min() - 0.001, hi + 0.001, 45)
    n, edges = np.histogram(hist_months, bins=bins)
    keep = n > 0
    ax.bar(edges[:-1][keep], n[keep], width=np.diff(edges)[keep], align="edge", color=vz.SERIES[0], edgecolor="white", linewidth=0.4)
    ax.set_xlim(thr - 0.015, hi + 0.01)
    for x in months_2025:
        ax.plot([x, x], [-ax.get_ylim()[1] * 0.06, -ax.get_ylim()[1] * 0.01], color=vz.SERIES[1], lw=1.6)
    ax.axvline(thr, color=vz.CRITICAL, lw=1.5, ls="--")
    ax.annotate("a 10% monthly loss", (thr, ax.get_ylim()[1] * 0.9), xytext=(5, 0), textcoords="offset points",
                fontsize=8.5, color=vz.INK)
    ax.xaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{round(v * 100)}%"))
    ax.set_xlabel("monthly return of the rule")
    ax.set_ylabel("months")
    ax.set_title("How bad does a month get?")
    ax.legend(handles=[Patch(color=vz.SERIES[0], label="months of 2011-2024"),
                       plt.Line2D([], [], color=vz.SERIES[1], lw=1.6, label="2025's months")], loc="upper right")
    _save(fig, out, dpi)


def fig_history(yrs, y25, rule25, qqq25, out, dpi):
    """The rule's calendar-year return against QQQ held, 2011-2024 and 2025."""
    d = pd.concat([yrs[["rule", "qqq"]], pd.DataFrame({"rule": [rule25], "qqq": [qqq25]}, index=[str(y25)])])
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    x = np.arange(len(d))
    ax.bar(x - 0.2, d.rule, width=0.38, color=vz.SERIES[0], label="the rule")
    ax.bar(x + 0.2, d.qqq, width=0.38, color=vz.SERIES[1], label="QQQ held")
    ax.axhline(0, color=vz.INK_2, lw=0.8)
    ax.set_xticks(x, d.index)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("calendar-year return")
    ax.set_title("The brief's rule, each year from $1,000")
    ax.legend(loc="upper left")
    _save(fig, out, dpi)


def fig_grid(gd, base, out, dpi):
    """Each exit setting's mean year on 2011-2024 against its 2025 return; the chosen and the brief's marked."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.scatter(gd.in_sample_mean, gd.y2025, s=34, color=vz.SERIES[0], edgecolor="white", linewidth=0.8, zorder=2,
               label="one exit setting")
    best = gd.iloc[0]
    b = gd[(gd.tp == base["tp"]) & (gd.sl == base["sl"]) & (gd.hold == base["hold"])].iloc[0]
    ax.scatter(best.in_sample_mean, best.y2025, s=110, color=vz.SERIES[1], edgecolor="white", linewidth=1.2, zorder=3,
               label="best on 2011-2024")
    ax.scatter(b.in_sample_mean, b.y2025, s=110, color=vz.SERIES[2], marker="D", edgecolor="white", linewidth=1.2, zorder=3,
               label="first version's exits")
    ax.axhline(0, color=vz.INK_2, lw=0.8)
    ax.axvline(0, color=vz.INK_2, lw=0.8)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("mean calendar-year return, 2011-2024 (choice)")
    ax.set_ylabel("2025 return (test)")
    ax.set_title("Choosing the exits on past years, testing on 2025")
    ax.legend(loc="upper left")
    _save(fig, out, dpi)
