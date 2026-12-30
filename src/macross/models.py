"""The crossover signal, the day-by-day backtest, the statistics the brief asks for, and the baselines.

The backtest follows my first version step for step, so that on its saved prices it gives the same numbers:

1. fill yesterday's signals at today's open, min($200, cash) each, TQQQ before SQQQ;
2. for every open lot (one per filled order), count today as a day held and close it at today's close if its return
   is at or above the take profit, at or below the stop loss, or it has been held for the maximum number of days;
3. value the portfolio at today's close: cash plus every open lot.

A signal on the last day of a year has no fill inside the year, and a signal on the last day of the year before is not
traded, as in the first version.
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------- signal

def sma_frame(close: pd.Series, short: int, long: int) -> pd.DataFrame:
    """SMA5, SMA9 of the close, and the buy signal: SMA5 - SMA9 goes from <= 0 yesterday to > 0 today."""
    out = pd.DataFrame({"Close": close, "SMA_short": close.rolling(short).mean(), "SMA_long": close.rolling(long).mean()})
    diff = out.SMA_short - out.SMA_long
    out["signal"] = (diff.shift(1) <= 0) & (diff > 0)
    return out


def signals(px: dict, tickers: list[str], short: int, long: int) -> pd.DataFrame:
    """dates x tickers, True on a buy-signal day."""
    return pd.DataFrame({t: sma_frame(px["Close"][t], short, long)["signal"] for t in tickers})


def year_arrays(px: dict, sig: pd.DataFrame, tickers: list[str], start, end) -> dict:
    """Prices as (days x tickers) arrays over [start, end], and the fills: a signal on day t-1 fills on day t."""
    idx = px["Close"].loc[start:end].index
    a = {f: px[f].loc[idx, tickers].to_numpy(float) for f in ("Open", "High", "Low", "Close")}
    if np.isnan(np.stack(list(a.values()))).any():
        raise ValueError("missing prices inside the window")
    s = sig.loc[idx, tickers].to_numpy(bool)
    fills = np.zeros_like(s)
    fills[1:] = s[:-1]
    return {"dates": idx, "fills": fills, **a}


# ---------------------------------------------------------------- backtest

def simulate(a: dict, tp: float, sl: float, hold: int, size: float, initial: float, fills=None, intraday: bool = False,
             cash_rate: float = 0.0, record: bool = True) -> dict:
    """Run the rule over one window. `fills` overrides the signal fills (used by the random-entry baseline).

    intraday=True checks the take profit and stop loss against the day's high and low: a lot held from an earlier day
    whose open is already past a level exits at the open, otherwise at the level; if both levels are touched on one
    day the stop is assumed first. cash_rate is a daily interest rate earned by idle cash at the start of each day.
    """
    O, H, L, C = a["Open"], a["High"], a["Low"], a["Close"]
    F = a["fills"] if fills is None else fills
    T, k = C.shape
    cash, lots, trades = float(initial), [], []
    values, cash_path, invested = np.empty(T), np.empty(T), np.empty(T)
    for t in range(T):
        cash *= 1.0 + cash_rate
        for j in range(k):
            if F[t, j]:
                amt = min(size, cash)
                if amt > 0 and O[t, j] > 0:
                    lots.append([j, t, O[t, j], amt / O[t, j], amt, 0])
                    cash -= amt
        keep = []
        for lot in lots:
            j, t0, e, sh, cost, d = lot
            d += 1
            lot[5] = d
            px_out, why = None, None
            if intraday:
                up, dn = e * (1 + tp), e * (1 + sl)
                if t > t0 and O[t, j] <= dn:
                    px_out, why = O[t, j], "Stop loss"
                elif t > t0 and O[t, j] >= up:
                    px_out, why = O[t, j], "Take profit"
                elif L[t, j] <= dn:
                    px_out, why = dn, "Stop loss"
                elif H[t, j] >= up:
                    px_out, why = up, "Take profit"
            if why is None:
                r = C[t, j] / e - 1.0
                if r >= tp:
                    px_out, why = C[t, j], "Take profit"
                elif r <= sl:
                    px_out, why = C[t, j], "Stop loss"
                elif d >= hold:
                    px_out, why = C[t, j], "Max holding period"
            if why is None:
                keep.append(lot)
            else:
                cash += sh * px_out
                if record:
                    trades.append({"ticker": j, "entry_t": t0, "exit_t": t, "entry": e, "exit": px_out, "shares": sh,
                                   "cost": cost, "days": d, "reason": why, "pnl": (px_out - e) * sh})
        lots = keep
        pos = sum(sh * C[t, j] for j, _, _, sh, _, _ in lots)
        values[t], cash_path[t], invested[t] = cash + pos, cash, pos
    if record:
        for j, t0, e, sh, cost, d in lots:
            trades.append({"ticker": j, "entry_t": t0, "exit_t": None, "entry": e, "exit": None, "shares": sh, "cost": cost,
                           "days": d, "reason": "Open at year end", "pnl": (C[T - 1, j] - e) * sh})
    return {"values": values, "cash": cash_path, "invested": invested, "trades": trades, "ending_value": float(values[-1])}


def trades_frame(run: dict, a: dict, tickers: list[str]) -> pd.DataFrame:
    """The run's trades in entry order, with dates, fund names and each trade's return on its cost."""
    d = pd.DataFrame(run["trades"])
    if d.empty:
        return d
    d = d.sort_values(["entry_t", "ticker"]).reset_index(drop=True)
    d["entry_date"] = [a["dates"][int(t)] for t in d.entry_t]
    d["exit_date"] = [a["dates"][int(t)] if pd.notna(t) else pd.NaT for t in d.exit_t]
    d["ticker"] = [tickers[int(j)] for j in d.ticker]
    d["return"] = d.pnl / d.cost
    return d


# ---------------------------------------------------------------- statistics the brief asks for

def daily_returns(values: pd.Series) -> pd.Series:
    """As the first version: day-over-day change of the closing value, starting from the second day."""
    return values.pct_change().dropna()


def monthly_returns(values: pd.Series, initial: float) -> pd.Series:
    """Month-end value over the previous month-end value; January over the starting value."""
    m = values.resample("ME").last()
    return pd.concat([pd.Series([initial], index=[values.index[0] - pd.Timedelta(days=1)]), m]).pct_change().dropna()


def sharpe_course(r: pd.Series) -> float:
    """The course's form (Sample Question 4): mean over population standard deviation, no risk-free rate."""
    return float(r.mean() / r.std(ddof=0))


def sharpe_sample(r: pd.Series, rf: float = 0.0) -> float:
    """Mean excess return over the sample standard deviation of the returns (the first version with rf = 0)."""
    return float((r - rf).mean() / r.std(ddof=1))


def sharpe_ci(sr: float, n: int, level: float) -> dict:
    """Lo (2002) i.i.d. standard error of a Sharpe ratio measured on n periods: sqrt((1 + SR^2 / 2) / n)."""
    se = math.sqrt((1 + sr ** 2 / 2) / n)
    z = stats.norm.ppf(0.5 + level / 2)
    return {"se": se, "low": sr - z * se, "high": sr + z * se}


def mean_ci(r: pd.Series, level: float) -> dict:
    n = len(r)
    se = float(r.std(ddof=1) / math.sqrt(n))
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return {"mean": float(r.mean()), "se": se, "low": float(r.mean() - q * se), "high": float(r.mean() + q * se),
            "t": float(r.mean() / se), "p": float(2 * stats.t.sf(abs(r.mean() / se), n - 1))}


def iid_bootstrap_months(daily: np.ndarray, days: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, len(daily), (draws, days))
    return np.prod(1 + daily[idx], axis=1) - 1


def block_bootstrap_months(daily: np.ndarray, days: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Circular blocks of `days` consecutive returns, one block per simulated month."""
    start = rng.integers(0, len(daily), draws)
    idx = (start[:, None] + np.arange(days)[None, :]) % len(daily)
    return np.prod(1 + daily[idx], axis=1) - 1


def first_version_tail(daily: np.ndarray, days: int, draws: int, seed: int) -> float:
    """The first version's bootstrap, call for call, so its random stream is the same."""
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for i in range(draws):
        out[i] = np.prod(1.0 + rng.choice(daily, size=days, replace=True)) - 1.0
    return out


def whipsaws(sma: pd.DataFrame, days, w: int) -> pd.Series:
    """For each signal day in `days`, True if SMA_short is back at or below SMA_long within w trading days."""
    diff = sma.SMA_short - sma.SMA_long
    pos = {d: i for i, d in enumerate(sma.index)}
    out = {}
    for d in days:
        i = pos[d]
        nxt = diff.iloc[i + 1:i + 1 + w]
        out[d] = bool(len(nxt) and (nxt <= 0).any())
    return pd.Series(out, dtype=bool)


def random_entries(a: dict, n_per_ticker: list[int], draws: int, rng: np.random.Generator, **params) -> np.ndarray:
    """Ending values when each fund gets the rule's number of entries on random days, with the same exits and sizing."""
    T, k = a["Close"].shape
    out = np.empty(draws)
    for i in range(draws):
        F = np.zeros((T, k), bool)
        for j, n in enumerate(n_per_ticker):
            F[rng.choice(T, size=min(n, T), replace=False), j] = True
        out[i] = simulate(a, fills=F, record=False, **params)["ending_value"]
    return out


def hold_value(a_open: float, a_close: float, initial: float) -> float:
    return float(initial / a_open * a_close)


def grid_settings(g: dict) -> list[dict]:
    return [{"tp": tp, "sl": sl, "hold": h} for tp, sl, h in product(g["take_profit"], g["stop_loss"], g["max_hold_days"])]
