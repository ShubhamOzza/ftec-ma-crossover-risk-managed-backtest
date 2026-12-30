"""Closed forms, backtests on made-up prices where the answer is known, the first-version cross-check and sync checks."""
import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from macross import data, models
from macross.config import ROOT, load_config
from macross.run_all import first_version_check

CFG = load_config()
BASE = {"tp": 0.15, "sl": -0.08, "hold": 10, "size": 200.0, "initial": 1000.0}


def _arrays(close, open_=None, high=None, low=None, fills=None):
    """One fund. Prices as (days x 1) arrays; fills defaults to a single entry on day 0."""
    c = np.asarray(close, float)[:, None]
    o = c.copy() if open_ is None else np.asarray(open_, float)[:, None]
    h = np.maximum(o, c) if high is None else np.asarray(high, float)[:, None]
    lo = np.minimum(o, c) if low is None else np.asarray(low, float)[:, None]
    F = np.zeros_like(c, bool)
    if fills is None:
        F[0, 0] = True
    else:
        F[list(fills), 0] = True
    return {"dates": pd.bdate_range("2025-01-01", periods=len(c)), "fills": F, "Open": o, "High": h, "Low": lo, "Close": c}


def test_crossover_signal_closed_form():
    close = pd.Series([10, 9, 8, 7, 6, 5, 4, 3, 2, 3, 6, 9, 12, 15], dtype=float)
    f = models.sma_frame(close, 5, 9)
    diff = f.SMA_short - f.SMA_long
    expect = (diff.shift(1) <= 0) & (diff > 0)
    assert (f.signal == expect).all() and f.signal.sum() == 1
    day = int(np.flatnonzero(f.signal)[0])
    assert diff.iloc[day - 1] <= 0 < diff.iloc[day]


def test_take_profit_stop_and_max_hold():
    tp = models.simulate(_arrays([100, 105, 116, 120]), **BASE)          # +16% on day 2 closes the lot
    assert tp["trades"][0]["reason"] == "Take profit" and tp["trades"][0]["exit_t"] == 2
    assert tp["ending_value"] == pytest.approx(1000 - 200 + 200 * 1.16)
    sl = models.simulate(_arrays([100, 95, 91, 80]), **BASE)              # -9% on day 2
    assert sl["trades"][0]["reason"] == "Stop loss" and sl["ending_value"] == pytest.approx(800 + 200 * 0.91)
    flat = models.simulate(_arrays([100] * 12), **BASE)                   # entry day counts as day 1
    assert flat["trades"][0]["reason"] == "Max holding period" and flat["trades"][0]["exit_t"] == 9


def test_cash_limit_invests_what_is_left():
    a = _arrays([100] * 20, fills=range(6))
    run = models.simulate(a, **{**BASE, "hold": 50})
    costs = [t["cost"] for t in run["trades"]]
    assert costs == [200.0] * 5 and run["cash"].min() == pytest.approx(0.0)


def test_intraday_stop_fills_at_the_level_or_the_gap():
    # day 1 trades down to 90 and closes at 99: the close check would not stop out, the intraday one does at 92
    a = _arrays([100, 99, 99], high=[100, 100, 100], low=[100, 90, 99])
    run = models.simulate(a, intraday=True, **BASE)
    assert run["trades"][0]["exit"] == pytest.approx(92.0)
    assert models.simulate(a, **BASE)["trades"][0]["reason"] != "Stop loss"
    gap = _arrays([100, 85, 85], open_=[100, 85, 85])                     # opens below the stop: fill at the open
    assert models.simulate(gap, intraday=True, **BASE)["trades"][0]["exit"] == pytest.approx(85.0)


def test_cash_rate_compounds_on_idle_cash():
    a = _arrays([100] * 10, fills=[])
    run = models.simulate(a, cash_rate=0.001, **BASE)
    assert run["ending_value"] == pytest.approx(1000 * 1.001 ** 10)


def test_monthly_returns_and_sharpe_forms():
    idx = pd.bdate_range("2025-01-01", "2025-03-31")
    v = pd.Series(np.linspace(1000, 1100, len(idx)), index=idx)
    m = models.monthly_returns(v, 1000)
    assert len(m) == 3 and m.iloc[0] == pytest.approx(v.loc["2025-01"].iloc[-1] / 1000 - 1)
    r = pd.Series([0.01, -0.02, 0.03, 0.0])
    assert models.sharpe_course(r) == pytest.approx(r.mean() / math.sqrt(np.mean((r - r.mean()) ** 2)))
    assert models.sharpe_sample(r) == pytest.approx(r.mean() / r.std(ddof=1))
    ci = models.sharpe_ci(0.5, 12, 0.95)
    assert ci["se"] == pytest.approx(math.sqrt((1 + 0.125) / 12))


def test_block_bootstrap_of_a_constant_month():
    d = np.full(60, 0.001)
    out = models.block_bootstrap_months(d, 21, 100, np.random.default_rng(0))
    assert np.allclose(out, 1.001 ** 21 - 1)


def test_random_entries_with_no_entries_keep_the_cash():
    a = _arrays([100, 120, 90, 110])
    assert np.allclose(models.random_entries(a, [0], 20, np.random.default_rng(1), **BASE), 1000.0)


def test_whipsaw_flags_a_quick_reversal():
    idx = pd.bdate_range("2025-01-01", periods=6)
    sma = pd.DataFrame({"SMA_short": [1, 2, 1, 1, 3, 3], "SMA_long": [2, 1, 2, 2, 2, 2]}, index=idx, dtype=float)
    w = models.whipsaws(sma, [idx[1], idx[4]], 3)
    assert w[idx[1]] and not w[idx[4]]


def test_first_version_check_reproduces_saved_outputs():
    px, _ = data.yahoo_daily(CFG)
    fv = first_version_check(CFG, BASE, px)
    assert fv["passes"], fv
    assert fv["mine"]["n_trades"] == fv["saved"]["n_trades"]


def test_results_shape_and_claims():
    r = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
    assert r["profile"]["n_missing"] == 0 and r["profile"]["n_days_2025"] > 240
    assert r["backtest"]["n_months"] == 12 and r["backtest"]["n_daily_returns"] == r["profile"]["n_days_2025"] - 1
    assert sum(r["backtest"]["exit_reasons"].values()) == r["backtest"]["n_trades"]
    assert r["grid"]["n"] == len(CFG["extension"]["parameter_grid"]["take_profit"]) * len(CFG["extension"]["parameter_grid"]["stop_loss"]) \
        * len(CFG["extension"]["parameter_grid"]["max_hold_days"])
    assert set(r["claims"]) == set(CFG["claims"])
    assert all(isinstance(c["holds"], bool) for c in r["claims"].values())
    assert r["n_claims_hold"] == sum(c["holds"] for c in r["claims"].values())


@pytest.mark.parametrize("tool", ["render.py", "make_notebook.py"])
def test_documents_in_sync(tool):
    out = subprocess.run([sys.executable, str(ROOT / "tools" / tool), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
