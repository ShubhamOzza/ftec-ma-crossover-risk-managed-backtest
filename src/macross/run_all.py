"""Run every step and write reports/results.json, the CSV tables and the figures.

    python -m macross.run_all            (from src/; downloads into data/ on the first run)
    python -m macross.run_all --refresh  re-download prices and the T-bill rate
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd
from scipy import stats

from . import data, figures, models
from .config import ROOT, load_config, path


def f(x, spec):
    return format(x, spec)


def money(x: float) -> str:
    """A signed dollar amount, sign before the dollar sign: -$63.40, +$20.06."""
    return f"{'-' if x < 0 else '+'}${abs(x):,.2f}"


def first_version_check(cfg: dict, base: dict, px_today: dict) -> dict:
    """My code on the first version's saved prices against the first version's saved outputs, and its prices against today's."""
    h, T = cfg["homework"], cfg["data"]["tickers"]
    out_dir = ROOT / "original_python" / "outputs"
    saved = json.loads((out_dir / "results_summary.json").read_text(encoding="utf-8"))
    saved_values = pd.read_csv(out_dir / "daily_portfolio_value.csv", index_col=0, parse_dates=True)["PortfolioValue"]
    saved_trades = pd.read_csv(out_dir / "trade_log.csv")
    fv_px = data.first_version_prices(ROOT)
    a = models.year_arrays(fv_px, models.signals(fv_px, T, h["sma_short"], h["sma_long"]), T, h["year"]["start"], h["year"]["end"])
    run = models.simulate(a, **base)
    v = pd.Series(run["values"], index=a["dates"])
    d = models.daily_returns(v)
    m = models.monthly_returns(v, h["initial_value"])
    fv = cfg["first_version"]
    tail = models.first_version_tail(d.to_numpy(), h["trading_days_per_month"], 20000, 42)
    mine = {"ending_value": float(v.iloc[-1]), "total_return_pct": float((v.iloc[-1] / h["initial_value"] - 1) * 100),
            "monthly_sharpe": models.sharpe_sample(m), "expected_monthly_pct": float(m.mean() * 100),
            "daily_sd_pct": float(d.std(ddof=1) * 100), "n_trades": len(run["trades"]),
            "tail_bootstrap": float(np.mean(tail < h["monthly_loss_threshold"])),
            "tail_normal": float(stats.norm.cdf(h["monthly_loss_threshold"], m.mean(), m.std(ddof=1)))}
    theirs = {"ending_value": saved["ending_portfolio_value_2025_12_31"], "total_return_pct": saved["q3_total_return_2025_pct"],
              "monthly_sharpe": saved["q4_monthly_sharpe_ratio"], "expected_monthly_pct": saved["q5_expected_monthly_return_pct"],
              "daily_sd_pct": saved["q6_daily_return_std_pct"], "n_trades": saved["n_trades_executed_2025"],
              "tail_bootstrap": saved["q7_prob_monthly_loss_gt_10pct_bootstrap"],
              "tail_normal": saved["q7_prob_monthly_loss_gt_10pct_normal_crosscheck"]}
    # the saved summary is rounded to 4 decimals (2 for the value), so compare to that rounding
    rounding = {"ending_value": 2, "total_return_pct": 4, "monthly_sharpe": 4, "expected_monthly_pct": 4, "daily_sd_pct": 4,
                "n_trades": 0, "tail_bootstrap": 4, "tail_normal": 4}
    max_value_gap = float((v - saved_values.reindex(v.index)).abs().max())
    pnl_gap = float(np.max(np.abs(np.sort(models.trades_frame(run, a, T).pnl.to_numpy()) - np.sort(saved_trades.PnL.to_numpy()))))
    idx = fv_px["Close"].loc[h["year"]["start"]:h["year"]["end"]].index
    gap_today = max(float((px_today[fld].loc[idx, T] / fv_px[fld].loc[idx, T] - 1).abs().max().max())
                    for fld in ("Open", "High", "Low", "Close"))
    tol = cfg["checks"]["first_version_tolerance"]
    passes = (max_value_gap < tol and pnl_gap < tol and all(round(mine[k], rounding[k]) == round(theirs[k], rounding[k]) for k in mine))
    return {"mine": mine, "saved": theirs, "max_value_gap": max_value_gap, "max_trade_pnl_gap": pnl_gap,
            "max_price_gap_today": gap_today, "n_days": int(len(v)), "tolerance": tol, "passes": bool(passes),
            "selected_signal": saved["selected_signal_for_q1_q2"],
            "tail_hits": int(round(mine["tail_bootstrap"] * 20000)), "tail_draws": 20000}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    if args.refresh:
        cfg["data"]["refresh"] = True
    h, ext, c = cfg["homework"], cfg["extension"], cfg["claims"]
    T, B = cfg["data"]["tickers"], cfg["data"]["benchmark"]
    I0, thr, M = h["initial_value"], h["monthly_loss_threshold"], h["trading_days_per_month"]
    base = {"tp": h["take_profit"], "sl": h["stop_loss"], "hold": h["max_hold_days"], "size": h["trade_size"], "initial": I0}

    px, meta = data.yahoo_daily(cfg)
    rf, rf_meta = data.fred_daily(cfg)
    res = {"snapshot": {**meta, "rf_source": rf_meta["source"], "rf_retrieved_utc": rf_meta["retrieved_utc"]},
           "profile": data.profile(px, T + [B]), "first_version_check": first_version_check(cfg, base, px)}
    pd.concat({k.lower(): v for k, v in px.items()}, axis=1).to_csv(path("reports/daily_panel.csv"))

    sig = models.signals(px, T, h["sma_short"], h["sma_long"])
    sma = {t: models.sma_frame(px["Close"][t], h["sma_short"], h["sma_long"]) for t in T}
    ys, ye = str(h["year"]["start"]), str(h["year"]["end"])
    a = models.year_arrays(px, sig, T, ys, ye)
    dates = a["dates"]
    res["profile"].update(n_days_2025=int(len(dates)), first_day_2025=str(dates[0].date()), last_day_2025=str(dates[-1].date()))

    # ---- the brief's backtest ----
    run = models.simulate(a, **base)
    v = pd.Series(run["values"], index=dates, name="value")
    tr = models.trades_frame(run, a, T)
    d = models.daily_returns(v)
    m = models.monthly_returns(v, I0)
    rf_annual = float(rf.loc[ys:ye].mean() / 100)
    rf_m, rf_d = rf_annual / 12, rf_annual / 252
    sr_course = models.sharpe_course(m)
    level = ext["sharpe_ci_level"]
    res["backtest"] = {
        "ending_value": run["ending_value"], "total_return": run["ending_value"] / I0 - 1,
        "n_signals": {t: int(sig.loc[ys:ye, t].sum()) for t in T}, "n_trades": int(len(tr)),
        "n_trades_by_ticker": {t: int((tr.ticker == t).sum()) for t in T},
        "n_open_at_end": int((tr.reason == "Open at year end").sum()),
        "exit_reasons": {k.lower().replace(" ", "_"): int(n) for k, n in tr.reason.value_counts().items()},
        "daily_sd": float(d.std(ddof=1)), "n_daily_returns": int(len(d)),
        "monthly": {str(k.date()): float(x) for k, x in m.items()},
        "sharpe_course": sr_course, "sharpe_course_ci": models.sharpe_ci(sr_course, len(m), level),
        "sharpe_first_version_form": models.sharpe_sample(m), "sharpe_excess": models.sharpe_sample(m, rf_m),
        "expected_monthly": models.mean_ci(m, level), "rf_annual": rf_annual,
        "best_month": float(m.max()), "worst_month": float(m.min()),
        "worst_month_name": m.idxmin().strftime("%B"), "best_month_name": m.idxmax().strftime("%B"),
        "n_months_up": int((m > 0).sum()), "n_months": int(len(m)),
        "max_drawdown": float((v / v.cummax() - 1).min()),
        "mean_invested_share": float(np.mean(run["invested"] / run["values"])),
        "max_invested_share": float(np.max(run["invested"] / run["values"])),
        "min_cash": float(np.min(run["cash"])),
    }
    # days with both funds held at once
    held = np.zeros((len(dates), len(T)), bool)
    for _, r in tr.iterrows():
        j = T.index(r.ticker)
        held[int(r.entry_t): (int(r.exit_t) if pd.notna(r.exit_t) else len(dates) - 1) + 1, j] = True
    res["backtest"]["share_days_both_held"] = float(held.all(axis=1).mean())
    res["backtest"]["share_days_any_held"] = float(held.any(axis=1).mean())
    res["backtest"]["by_ticker"] = {t: {"n": int((tr.ticker == t).sum()), "pnl": float(tr.loc[tr.ticker == t, "pnl"].sum()),
                                        "loss": float(-tr.loc[tr.ticker == t, "pnl"].sum()),
                                        "win_rate": float((tr.loc[tr.ticker == t, "pnl"] > 0).mean()),
                                        "mean_return": float(tr.loc[tr.ticker == t, "return"].mean())} for t in T}
    res["backtest"]["n_take_profit_by_ticker"] = {t: int(((tr.ticker == t) & (tr.reason == "Take profit")).sum()) for t in T}

    # ---- questions 1 and 2: the chosen signal, and how often signals reverse ----
    sel = cfg["first_version"]["selected_signal"]
    s_t, s_d = sel["ticker"], pd.Timestamp(sel["date"])
    first_full = [dd for dd in sma[s_t].index[sma[s_t].signal] if pd.Timestamp(ys) <= dd <= pd.Timestamp(ye)][0]
    pos = sma[s_t].index.get_loc(s_d)
    w = h["window_days"]
    win = sma[s_t].iloc[pos - w: pos + w + 1][["Close", "SMA_short", "SMA_long"]].copy()
    win.insert(0, "relative_day", range(-w, w + 1))
    win["gap"] = win.SMA_short - win.SMA_long
    whip = {t: models.whipsaws(sma[t], sig.loc[ys:ye].index[sig.loc[ys:ye, t]], ext["whipsaw_days"]) for t in T}
    allw = pd.concat(whip.values())
    nxt = {t: models.whipsaws(sma[t], sig.loc[ys:ye].index[sig.loc[ys:ye, t]], 1) for t in T}
    res["signal_window"] = {"ticker": s_t, "date": str(s_d.date()), "is_first_2025_signal": bool(first_full == s_d),
                            "rows": [{"date": str(i.date()), **{k: float(x) if k != "relative_day" else int(x) for k, x in r.items()}}
                                     for i, r in win.iterrows()],
                            "gap_day0": float(win.gap.iloc[w]), "gap_day1": float(win.gap.iloc[w + 1]),
                            "gap_day1_abs": float(abs(win.gap.iloc[w + 1])),
                            "reverses_next_day": bool(win.gap.iloc[w + 1] <= 0),
                            "n_days_above_after": int((win.gap.iloc[w + 1:] > 0).sum())}
    res["whipsaw"] = {"days": ext["whipsaw_days"], "n_signals": int(len(allw)), "n_reverse": int(allw.sum()),
                      "share_reverse": float(allw.mean()), "share_reverse_next_day": float(pd.concat(nxt.values()).mean()),
                      "by_ticker": {t: {"n": int(len(whip[t])), "share": float(whip[t].mean())} for t in T}}

    # ---- question 7: the chance of a month worse than -10% ----
    tl = ext["tail"]
    rng = np.random.default_rng(tl["seed"])
    dd_ = d.to_numpy()
    iid = models.iid_bootstrap_months(dd_, M, tl["draws"], rng)
    blk = models.block_bootstrap_months(dd_, M, tl["draws"], rng)
    rolling21 = (1 + d).rolling(M).apply(np.prod, raw=True).dropna() - 1
    res["tail"] = {"threshold": thr, "empirical_2025": float((m < thr).mean()), "n_months_2025_below": int((m < thr).sum()),
                   "normal_fit": float(stats.norm.cdf(thr, m.mean(), m.std(ddof=1))),
                   "iid_bootstrap": float((iid < thr).mean()), "block_bootstrap": float((blk < thr).mean()),
                   "iid_sd": float(iid.std()), "block_sd": float(blk.std()), "monthly_sd": float(m.std(ddof=1)),
                   "iid_implied_monthly_sd": float(d.std(ddof=1) * np.sqrt(M)),
                   "worst_21_day": float(rolling21.min()), "worst_21_day_end": str(rolling21.idxmin().date()),
                   "daily_autocorr_1": float(d.autocorr(1)),
                   "iid_p01": float(np.quantile(iid, 0.01)), "block_p01": float(np.quantile(blk, 0.01))}

    # ---- baselines ----
    first_open = {t: float(px["Open"].loc[dates[0], t]) for t in T + [B]}
    last_close = {t: float(px["Close"].loc[dates[-1], t]) for t in T + [B]}
    run_rf = models.simulate(a, cash_rate=rf_d, **base)
    run_intra = models.simulate(a, intraday=True, **base)
    tr_intra = models.trades_frame(run_intra, a, T)
    res["baselines"] = {"tbills": float(I0 * (1 + rf_d) ** len(dates)),
                        "rule_plus_tbill": run_rf["ending_value"],
                        "hold": {t: models.hold_value(first_open[t], last_close[t], I0) for t in [B] + T},
                        "intraday_exits": run_intra["ending_value"],
                        "intraday_exit_reasons": {k.lower().replace(" ", "_"): int(n) for k, n in tr_intra.reason.value_counts().items()},
                        "intraday_minus_close": (run_intra["ending_value"] - run["ending_value"]) / I0}
    res["baselines"]["tbills_gain"] = res["baselines"]["tbills"] - I0
    res["baselines"]["tbills_return"] = res["baselines"]["tbills"] / I0 - 1
    res["baselines"]["tbills_minus_rule"] = res["baselines"]["tbills"] - run["ending_value"]
    res["baselines"]["sqqq_lost_over_half"] = bool(res["baselines"]["hold"]["SQQQ"] < I0 / 2)
    re_ = ext["random_entries"]
    rand = models.random_entries(a, [res["backtest"]["n_trades_by_ticker"][t] for t in T], re_["draws"],
                                 np.random.default_rng(re_["seed"]), **base)
    res["random_entries"] = {"draws": re_["draws"], "p05": float(np.quantile(rand, 0.05)), "p50": float(np.median(rand)),
                             "p95": float(np.quantile(rand, 0.95)), "mean": float(rand.mean()),
                             "share_below_rule": float((rand < run["ending_value"]).mean()),
                             "share_below_initial": float((rand < I0).mean()),
                             "share_below_tbills": float((rand < res["baselines"]["tbills"]).mean())}

    # ---- the same rule on 2011-2024, and the exit grid ----
    hy = ext["history"]
    years = list(range(hy["first_year"], hy["last_year"] + 1))
    arrs = {y: models.year_arrays(px, sig, T, f"{y}-01-01", f"{y}-12-31") for y in years + [int(ys[:4])]}
    hist, hist_months = {}, []
    for y in years:
        ay = arrs[y]
        ry = models.simulate(ay, **base)
        vy = pd.Series(ry["values"], index=ay["dates"])
        my = models.monthly_returns(vy, I0)
        hist_months.append(my)
        rfy = float(rf.loc[f"{y}-01-01":f"{y}-12-31"].mean() / 100)
        hist[str(y)] = {"rule": ry["ending_value"] / I0 - 1,
                        "qqq": float(px["Close"].loc[ay["dates"][-1], B] / px["Open"].loc[ay["dates"][0], B] - 1),
                        "tbills": float((1 + rfy / 252) ** len(ay["dates"]) - 1),
                        "n_trades": len(ry["trades"]), "worst_month": float(my.min())}
    hm = pd.concat(hist_months)
    yrs = pd.DataFrame(hist).T
    res["history"] = {"by_year": hist, "n_years": len(years), "first_year": years[0], "last_year": years[-1],
                      "n_months": int(len(hm)), "n_months_below": int((hm < thr).sum()), "share_months_below": float((hm < thr).mean()),
                      "worst_month": float(hm.min()), "worst_month_date": hm.idxmin().strftime("%Y-%m"),
                      "n_years_below_qqq": int((yrs.rule < yrs.qqq).sum()), "n_years_below_tbills": int((yrs.rule < yrs.tbills).sum()),
                      "n_years_losing": int((yrs.rule < 0).sum()), "median_rule": float(yrs.rule.median()),
                      "median_qqq": float(yrs.qqq.median()), "mean_rule": float(yrs.rule.mean()),
                      "monthly_sd": float(hm.std(ddof=1)), "share_months_below_5": float((hm < -0.05).mean()),
                      "mean_tbills": float(yrs.tbills.mean()), "n_years_rule_above_qqq": int((yrs.rule > yrs.qqq).sum()),
                      "years_rule_above_qqq": [y for y in yrs.index if yrs.loc[y, "rule"] > yrs.loc[y, "qqq"]],
                      "upper95_zero_events": 3 / len(hm),   # rule of three: 95% upper bound when no event is seen
                      "stops_for_threshold": abs(thr) * I0 / (h["trade_size"] * abs(h["stop_loss"])),
                      "loss_per_stop": h["trade_size"] * abs(h["stop_loss"]), "threshold_dollars": abs(thr) * I0}
    grid = []
    y25 = int(ys[:4])
    for g in models.grid_settings(ext["parameter_grid"]):
        p = {**base, **g}
        ins = [models.simulate(arrs[y], record=False, **p)["ending_value"] / I0 - 1 for y in years]
        grid.append({**g, "in_sample_mean": float(np.mean(ins)), "in_sample_median": float(np.median(ins)),
                     "y2025": models.simulate(arrs[y25], record=False, **p)["ending_value"] / I0 - 1})
    gd = pd.DataFrame(grid).sort_values("in_sample_mean", ascending=False).reset_index(drop=True)
    best = gd.iloc[0]
    is_base = (gd.tp == base["tp"]) & (gd.sl == base["sl"]) & (gd.hold == base["hold"])
    res["grid"] = {"n": int(len(gd)), "chosen": {"tp": float(best.tp), "sl": float(best.sl), "hold": int(best.hold)},
                   "chosen_in_sample_mean": float(best.in_sample_mean), "chosen_2025": float(best.y2025),
                   "base_in_sample_mean": float(gd.loc[is_base, "in_sample_mean"].iloc[0]),
                   "base_in_sample_rank": int(gd.index[is_base][0] + 1), "base_2025": float(gd.loc[is_base, "y2025"].iloc[0]),
                   "n_positive_2025": int((gd.y2025 > 0).sum()), "n_above_tbills_2025": int((gd.y2025 > res["baselines"]["tbills"] / I0 - 1).sum()),
                   "best_2025": float(gd.y2025.max()), "worst_2025": float(gd.y2025.min()),
                   "spearman_in_vs_2025": float(stats.spearmanr(gd.in_sample_mean, gd.y2025).statistic),
                   "n_positive_in_sample": int((gd.in_sample_mean > 0).sum()),
                   "chosen_below_tbills_2025": bool(best.y2025 < res["baselines"]["tbills"] / I0 - 1),
                   "chosen_minus_base_2025": float(best.y2025 - gd.loc[is_base, "y2025"].iloc[0]),
                   "chosen_in_sample_minus_tbills": float(best.in_sample_mean - yrs.tbills.mean()),
                   "mean_by_sl": {f"sl_{round(abs(k) * 100)}": float(x) for k, x in gd.groupby("sl").in_sample_mean.mean().items()},
                   "mean_by_tp": {f"tp_{round(k * 100)}": float(x) for k, x in gd.groupby("tp").in_sample_mean.mean().items()},
                   "mean_by_hold": {f"hold_{int(k)}": float(x) for k, x in gd.groupby("hold").in_sample_mean.mean().items()},
                   "top10_hold_20": int((gd.head(10).hold == 20).sum()), "top10_sl_wide": int((gd.head(10).sl <= -0.12).sum())}

    # ---- claims ----
    tb = res["baselines"]["tbills"]
    rnd = res["random_entries"]
    bt = res["backtest"]
    claims = {
        "c1_selected_signal_reverses": {"holds": res["signal_window"]["reverses_next_day"],
                                        "value": f"gap {res['signal_window']['gap_day0']:+.3f} on the day, {res['signal_window']['gap_day1']:+.3f} the next"},
        "c2_sqqq_trades_lose": {"holds": bt["by_ticker"]["SQQQ"]["pnl"] < 0 < bt["by_ticker"]["TQQQ"]["pnl"],
                                "value": f"SQQQ {money(bt['by_ticker']['SQQQ']['pnl'])}, TQQQ {money(bt['by_ticker']['TQQQ']['pnl'])}"},
        "c3_below_tbills": {"holds": bt["ending_value"] < tb, "value": f"${bt['ending_value']:,.2f} against ${tb:,.2f}"},
        "c4_sharpe_ci_includes_zero": {"holds": bt["sharpe_course_ci"]["low"] < 0 < bt["sharpe_course_ci"]["high"],
                                       "value": f"Sharpe {sr_course:.2f}, 95% CI {bt['sharpe_course_ci']['low']:.2f} to {bt['sharpe_course_ci']['high']:.2f}"},
        "c5_inside_random_band": {"holds": rnd["p05"] <= bt["ending_value"] <= rnd["p95"],
                                  "value": f"${bt['ending_value']:,.2f} against a 5-95% band of ${rnd['p05']:,.2f} to ${rnd['p95']:,.2f}"},
        "c6_history_tail_rare": {"holds": res["history"]["share_months_below"] < c["c6_history_tail_rare"]["max_share"],
                                 "value": f"{res['history']['n_months_below']} of {res['history']['n_months']} months"},
        "c7_history_below_qqq": {"holds": res["history"]["n_years_below_qqq"] >= c["c7_history_below_qqq"]["min_years"],
                                 "value": f"{res['history']['n_years_below_qqq']} of {res['history']['n_years']} years"},
        "c8_tuned_does_not_win": {"holds": res["grid"]["chosen_2025"] <= res["grid"]["base_2025"],
                                  "value": f"tuned {res['grid']['chosen_2025']:+.1%} against {res['grid']['base_2025']:+.1%}"},
        "c9_intraday_exits_small": {"holds": abs(res["baselines"]["intraday_minus_close"]) < c["c9_intraday_exits_small"]["max_change"],
                                    "value": f"{res['baselines']['intraday_minus_close'] * 100:+.2f} percentage points"},
    }
    for k in claims:
        claims[k]["holds"] = bool(claims[k]["holds"])
        claims[k].update(text=c[k]["text"], blind=bool(c[k]["blind"]))
    res["claims"] = claims
    res["n_claims"], res["n_claims_hold"] = len(claims), sum(x["holds"] for x in claims.values())
    res["n_blind"] = sum(x["blind"] for x in claims.values())
    res["n_blind_hold"] = sum(x["holds"] for x in claims.values() if x["blind"])

    # ---- tables ----
    Tb = {}
    Tb["answers"] = {"columns": ["Question", "Answer"], "rows": [
        {"Question": "Take profit, stop loss, maximum holding period",
         "Answer": f"{h['take_profit']:+.0%}, {h['stop_loss']:+.0%}, {h['max_hold_days']} trading days (checked on each close)"},
        {"Question": "1-2. Chosen signal", "Answer": f"{s_t} on {s_d.date()} (table and figure below)"},
        {"Question": "3. Total return, 2025", "Answer": f"{bt['total_return']:.2%} (${bt['ending_value']:,.2f} from ${I0:,})"},
        {"Question": "4. Monthly Sharpe ratio", "Answer": f"{sr_course:.3f} (course form); {bt['sharpe_first_version_form']:.3f} with the sample sd; "
                                                         f"{bt['sharpe_excess']:.3f} over the T-bill"},
        {"Question": "5. Expected monthly return", "Answer": f"{bt['expected_monthly']['mean']:.2%} (standard error {bt['expected_monthly']['se']:.2%})"},
        {"Question": "6. Standard deviation of daily returns", "Answer": f"{bt['daily_sd']:.2%}"},
        {"Question": "7. P(monthly loss > 10%)", "Answer": f"{res['history']['n_months_below']} of {res['history']['n_months']} months in "
                                                         f"{years[0]}-{years[-1]}; {res['tail']['block_bootstrap']:.2%} by 21-day blocks of 2025"}]}
    Tb["signal_window"] = {"columns": ["Date", "Day", "Close", "SMA5", "SMA9", "SMA5 - SMA9"],
                           "rows": [{"Date": r["date"], "Day": f"{r['relative_day']:+d}", "Close": f(r["Close"], ".3f"),
                                     "SMA5": f(r["SMA_short"], ".3f"), "SMA9": f(r["SMA_long"], ".3f"), "SMA5 - SMA9": f(r["gap"], "+.3f")}
                                    for r in res["signal_window"]["rows"]]}
    Tb["by_ticker"] = {"columns": ["Fund", "Trades", "Total P&L", "Win rate", "Mean return per trade", "Take profits"],
                       "rows": [{"Fund": t, "Trades": bt["by_ticker"][t]["n"], "Total P&L": money(bt["by_ticker"][t]["pnl"]),
                                 "Win rate": f(bt["by_ticker"][t]["win_rate"], ".0%"), "Mean return per trade": f(bt["by_ticker"][t]["mean_return"], "+.1%"),
                                 "Take profits": bt["n_take_profit_by_ticker"][t]} for t in T]}
    Tb["tail"] = {"columns": ["Method", "P(month < -10%)", "Note"], "rows": [
        {"Method": "2025's 12 months", "P(month < -10%)": f"{res['tail']['n_months_2025_below']} of 12", "Note": f"worst month {bt['worst_month']:.1%}"},
        {"Method": "Normal fit to 2025's months", "P(month < -10%)": f"{res['tail']['normal_fit']:.1e}", "Note": f"monthly sd {res['tail']['monthly_sd']:.2%}"},
        {"Method": "i.i.d. bootstrap of 2025's days", "P(month < -10%)": f"{res['tail']['iid_bootstrap']:.4f}",
         "Note": f"implied monthly sd {res['tail']['iid_sd']:.2%}; {tl['draws']:,} draws"},
        {"Method": "21-day blocks of 2025's days", "P(month < -10%)": f"{res['tail']['block_bootstrap']:.4f}",
         "Note": f"monthly sd {res['tail']['block_sd']:.2%}; worst 21 days {res['tail']['worst_21_day']:.1%}"},
        {"Method": f"The rule's months, {years[0]}-{years[-1]}", "P(month < -10%)": f"{res['history']['n_months_below']} of {res['history']['n_months']}",
         "Note": f"worst month {res['history']['worst_month']:.1%} ({res['history']['worst_month_date']})"}]}
    bl = res["baselines"]
    Tb["baselines"] = {"columns": ["Strategy, 2025", "Ending value", "Return"], "rows": [
        {"Strategy, 2025": n, "Ending value": f"${x:,.2f}", "Return": f(x / I0 - 1, "+.1%")} for n, x in [
            ("The rule, exits on the close", bt["ending_value"]),
            ("The rule, exits on the day's high and low", bl["intraday_exits"]),
            ("The rule, idle cash in T-bills", bl["rule_plus_tbill"]),
            ("$1,000 in T-bills", bl["tbills"]),
            ("QQQ held", bl["hold"][B]), ("TQQQ held", bl["hold"]["TQQQ"]), ("SQQQ held", bl["hold"]["SQQQ"]),
            (f"Random entries, median of {re_['draws']:,}", rnd["p50"])]]}
    Tb["history"] = {"columns": ["Year", "The rule", "QQQ held", "T-bills", "Trades", "Worst month"],
                     "rows": [{"Year": y, "The rule": f(x["rule"], "+.1%"), "QQQ held": f(x["qqq"], "+.1%"), "T-bills": f(x["tbills"], "+.1%"),
                               "Trades": x["n_trades"], "Worst month": f(x["worst_month"], "+.1%")} for y, x in hist.items()]}
    Tb["grid_top"] = {"columns": ["Take profit", "Stop loss", "Max hold", f"Mean year {years[0]}-{years[-1]}", "2025"],
                      "rows": [{"Take profit": f(r.tp, "+.0%"), "Stop loss": f(r.sl, "+.0%"), "Max hold": int(r.hold),
                                f"Mean year {years[0]}-{years[-1]}": f(r.in_sample_mean, "+.1%"), "2025": f(r.y2025, "+.1%")}
                               for r in pd.concat([gd.head(5), gd[is_base]]).itertuples()]}
    Tb["claims"] = {"columns": ["Claim", "Blind?", "Result", "Holds?"],
                    "rows": [{"Claim": x["text"], "Blind?": "yes" if x["blind"] else "no (seen in the first version)",
                              "Result": x["value"], "Holds?": "yes" if x["holds"] else "no"} for x in claims.values()]}
    res["tables"] = Tb
    res["run_seconds"] = round(time.time() - t0, 1)
    path("reports/results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame({"value": v, "cash": run["cash"], "invested": run["invested"]}, index=dates).to_csv(path("reports/daily_value_2025.csv"))
    tr.drop(columns=["entry_t", "exit_t"]).to_csv(path("reports/trades_2025.csv"), index=False)
    win.to_csv(path("reports/signal_window.csv"))
    gd.to_csv(path("reports/exit_grid.csv"), index=False)
    yrs.to_csv(path("reports/history_by_year.csv"))

    # ---- figures ----
    fd = ROOT / "figures"
    fd.mkdir(exist_ok=True)
    dpi = cfg["figures"]["dpi"]
    figures.fig_signal(win, s_t, s_d, fd / "fig1_signal_window.png", dpi)
    tb_path = pd.Series(I0 * (1 + rf_d) ** np.arange(1, len(dates) + 1), index=dates)
    qqq_path = I0 / first_open[B] * px["Close"].loc[dates, B]
    figures.fig_value(v, tb_path, qqq_path, I0, fd / "fig2_portfolio_value.png", dpi)
    figures.fig_trades(tr, fd / "fig3_trades.png", dpi)
    figures.fig_random(rand, bt["ending_value"], tb, I0, fd / "fig4_random_entries.png", dpi)
    figures.fig_tail(hm, m, thr, fd / "fig5_monthly_returns.png", dpi)
    figures.fig_history(yrs, y25, bt["total_return"], bl["hold"][B] / I0 - 1, fd / "fig6_history.png", dpi)
    figures.fig_grid(gd, base, fd / "fig7_exit_grid.png", dpi)
    shutil.rmtree(ROOT / "docs" / "figures", ignore_errors=True)
    (ROOT / "docs" / "figures").mkdir(parents=True)
    for p_ in fd.glob("*.png"):
        shutil.copy(p_, ROOT / "docs" / "figures" / p_.name)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
