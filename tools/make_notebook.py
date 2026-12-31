"""Write notebooks/MA_Crossover_TQQQ_SQQQ.ipynb (executed afterwards with nbconvert).

Every backtest, statistic and baseline runs live from the cached data in data/. Numbers in the prose are {{tokens}}
filled from reports/results.json and config.yaml by tools/render.py, so no result is typed by hand; check cells confirm
the live numbers equal the stored ones.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "MA_Crossover_TQQQ_SQQQ.ipynb"

CELLS = [
("md", """# Does a 5/9-day moving-average crossover on TQQQ and SQQQ make money once each trade has an exit?

Assignment 2 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asks for a backtest of a 5-day and 9-day moving-average
crossover through 2025 on TQQQ (the Nasdaq-100 at three times leverage) and SQQQ (three times inverse). The portfolio
starts with $1,000 and puts $200 into a fund at the next open after each buy signal. Every trade needs a take profit,
a stop loss and a maximum holding period. The report answers seven questions, from a chart of one signal to the chance
of losing more than 10% in a month. This notebook rebuilds my first Python version with the data downloaded by code.
Then it asks whether the rule did anything that holding cash or picking days at random would not.

Short version. The rule loses money in 2025: $1,000 becomes ${{results.backtest.ending_value:,.2f}}, while the same
$1,000 in T-bills becomes ${{results.baselines.tbills:,.2f}}. Random entry days with the same exits do as well as the
signal. Run on every year from {{results.history.first_year}} to {{results.history.last_year}}, the rule loses money
in {{results.history.n_years_losing}} of {{results.history.n_years}} years and trails QQQ in
{{results.history.n_years_below_qqq}}. A month worse than -10% never happens in those years, because most of the
money sits in cash.

Main results.

* {{config.homework.take_profit:+.0%}} take profit, {{config.homework.stop_loss:+.0%}} stop loss,
  {{config.homework.max_hold_days}}-day maximum hold, checked on each close. {{results.backtest.n_trades}} trades in
  2025: TQQQ made ${{results.backtest.by_ticker.TQQQ.pnl:,.2f}} and SQQQ lost
  ${{results.backtest.by_ticker.SQQQ.loss:,.2f}}.
* Total return {{results.backtest.total_return:.2%}}. Monthly Sharpe ratio {{results.backtest.sharpe_course:.3f}}
  in the course's form, with a 95% interval from {{results.backtest.sharpe_course_ci.low:.2f}} to
  {{results.backtest.sharpe_course_ci.high:.2f}}. Expected monthly return {{results.backtest.expected_monthly.mean:.2%}}
  (standard error {{results.backtest.expected_monthly.se:.2%}}). Daily standard deviation {{results.backtest.daily_sd:.2%}}.
* P(monthly loss above 10%): {{results.history.n_months_below}} of {{results.history.n_months}} months in
  {{results.history.first_year}}-{{results.history.last_year}}, and {{results.tail.block_bootstrap:.2%}} from
  21-day blocks of 2025. The worst month in all those years is {{results.history.worst_month:.1%}}.
* Exits chosen on {{results.history.first_year}}-{{results.history.last_year}} earn
  {{results.grid.chosen_2025:+.1%}} in 2025, better than my first version's {{results.grid.base_2025:+.1%}} but
  still below T-bills.
* {{results.n_claims_hold}} of the {{results.n_claims}} claims I wrote down before running the extension hold, and
  {{results.n_blind_hold}} of the {{results.n_blind}} blind ones."""),

("md", """## 0. Setup

The code is in `src/macross/`. This cell loads `config.yaml`, the stored results in `reports/results.json` (written by
`python -m macross.run_all`) and three helpers: one shows a stored table, one a stored figure, and one checks that a
number computed here equals the stored one."""),

("code", """import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from macross import data, models
from macross.run_all import first_version_check
from macross.config import load_config

cfg = load_config()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 20)
H, EXT = cfg["homework"], cfg["extension"]
T, B = cfg["data"]["tickers"], cfg["data"]["benchmark"]
I0, M, THR = H["initial_value"], H["trading_days_per_month"], H["monthly_loss_threshold"]
base = {"tp": H["take_profit"], "sl": H["stop_loss"], "hold": H["max_hold_days"], "size": H["trade_size"], "initial": I0}
YS, YE = str(H["year"]["start"]), str(H["year"]["end"])

def tab(name):
    t = res["tables"][name]
    return pd.DataFrame(t["rows"], columns=t["columns"])

def fig(name):
    display(Image(str(ROOT / "figures" / name)))

def same(a, b, tol=1e-9):
    assert np.isclose(a, b, rtol=tol, atol=tol), (a, b)"""),

("md", """## 1. The assignment, and where I left off

The brief, in my words:

1. backtest a 5-day and 9-day moving-average crossover through 2025 on TQQQ and SQQQ, computed on closing prices;
2. start with $1,000; on a buy signal, invest $200 at the start of the next trading day, or all remaining cash if less
   than $200 is left;
3. give every trade a take profit, a stop loss and a maximum holding period, and state them;
4. plot both moving averages from 3 days before to 3 days after one buy signal, and give the data behind the plot;
5. report the total return in 2025, the monthly Sharpe ratio, the expected monthly return, the standard deviation of
   daily returns, and the probability of losing more than 10% in one month.

The hint says to track the portfolio's value every day, with positions valued at the close. The brief encourages
using an LLM to write and explain the code.

My first version (August 2026, unchanged in `original_python/` apart from a misspelled author line) used a
{{config.homework.take_profit:+.0%}} take profit, a {{config.homework.stop_loss:+.0%}} stop loss and a
{{config.homework.max_hold_days}}-day maximum hold, all checked on the close. TQQQ and SQQQ shared one cash pool and
each signal opened its own lot. It ended the year at ${{results.first_version_check.saved.ending_value:,.2f}}, a
total return of {{results.first_version_check.saved.total_return_pct:.2f}}%, and put the chance of a 10% monthly
loss at {{results.first_version_check.saved.tail_bootstrap:.4f}}. This is what I changed and why:"""),

("md", """| | First version | This version | Why |
|---|---|---|---|
| The chosen signal | described as a clean crossover | the same instance, read from its own numbers, and the share of 2025's signals that reverse within {{config.extension.whipsaw_days}} days | its table shows SMA5 back below SMA9 the next day |
| Sharpe ratio | mean over the sample sd, no interval | the course's form (population sd), the first version's form, the excess over T-bills, and Lo's interval | the course's Sample Question 4 uses the population sd, and 12 months need an interval |
| Expected monthly return | the mean | the mean with its standard error | 12 points |
| P(month < -10%) | i.i.d. bootstrap of 2025's days, normal check | five ways, including the same rule run on every year from {{config.extension.history.first_year}} to {{config.extension.history.last_year}} | one year of days says little about a rare month |
| Baselines | none | T-bills, the rule with interest on idle cash, QQQ, TQQQ and SQQQ held, and {{config.extension.random_entries.draws}} random-entry paths | a loss means little until I know what the alternatives earned |
| The exits | chosen by reasoning | a grid of {{results.grid.n}} settings chosen on {{config.extension.history.first_year}}-{{config.extension.history.last_year}} and tested once on 2025; exits on the day's high and low as a check | a choice that is never tested is a guess |
| Cross-check | none | my code on the first version's saved prices reproduces its daily values to {{results.first_version_check.max_value_gap:.0e}} dollars | the same answer from two pieces of code |"""),

("md", """## 2. The data

`data.yahoo_daily` downloads daily bars for TQQQ, SQQQ and QQQ from Yahoo Finance from {{config.data.download_start}}
to the end of 2025, with `auto_adjust=False` as my first version did. Yahoo adjusts these prices for any later split
but not for dividends; a split changes the share count of a lot, not its return.
`data.fred_daily` downloads the 3-month T-bill rate ({{config.data.fred_rate}}) from FRED. I profile the panel and
check that the profile matches the stored one."""),

("code", """px, meta = data.yahoo_daily(cfg)
rf, _ = data.fred_daily(cfg)
print("prices retrieved", meta["retrieved_utc"])
prof = data.profile(px, T + [B])
assert all(prof[k] == res["profile"][k] for k in prof)
pd.Series(prof)"""),

("md", """The panel has {{results.profile.n_days}} trading days, {{results.profile.first_day}} to
{{results.profile.last_day}}, with {{results.profile.n_missing}} missing values, no day whose high is below its low,
and no close outside the day's range. 2025 has {{results.profile.n_days_2025}} trading days, from
{{results.profile.first_day_2025}} to {{results.profile.last_day_2025}}. Five random days of 2025:"""),

("code", """d = cfg["display"]
pd.concat({f: px[f].loc[YS:YE, T] for f in ("Open", "Close")}, axis=1).sample(d["random_rows"], random_state=d["random_seed"]).sort_index().round(3)"""),

("md", """Before changing anything I run my code on the prices my first version saved and compare it with what that
version wrote out. If the two disagreed there, any later difference could be a code difference rather than a change
of method."""),

("code", """fc = first_version_check(cfg, base, px)
assert fc["passes"] and res["first_version_check"]["passes"]
pd.DataFrame({"mine": fc["mine"], "first version": fc["saved"]})"""),

("md", """On its own prices my code gives the first version's daily portfolio values to within
{{results.first_version_check.max_value_gap:.0e}} dollars on every one of the {{results.first_version_check.n_days}}
days, every trade's profit or loss to {{results.first_version_check.max_trade_pnl_gap:.0e}}, and each of its seven
answers to the rounding it printed. Its tail probability of {{results.first_version_check.saved.tail_bootstrap:.4f}}
is {{results.first_version_check.tail_hits}} simulated month in {{results.first_version_check.tail_draws:,}}, rounded.
Today's download matches the prices it saved: the largest relative gap in any open, high, low or close of 2025 is
{{results.first_version_check.max_price_gap_today:.1f}}. So everything below differs from the first version only in
method."""),

("md", """## 3. Design

Every setting below comes from `config.yaml`."""),

("md", """| Choice | Setting | Why |
|---|---|---|
| Signal | SMA{{config.homework.sma_short}} goes from at or below SMA{{config.homework.sma_long}} to above it, on closes | the brief's crossover |
| Entry | ${{config.homework.trade_size}} at the next open, or all remaining cash | the brief; the signal is only known after the close |
| Exits | {{config.homework.take_profit:+.0%}}, {{config.homework.stop_loss:+.0%}}, {{config.homework.max_hold_days}} trading days, checked on each close | the first version's; the brief says to value positions at the close |
| Cash | one pool for both funds, one lot per filled order | the brief's single $1,000 portfolio |
| Sharpe ratio | mean over the population sd of the 12 monthly returns | the course's form in Sample Question 4 |
| Risk-free rate | DTB3 averaged over 2025: {{results.backtest.rf_annual:.2%}} a year | a market rate instead of zero |
| Tail | empirical, normal, i.i.d. bootstrap, {{config.extension.tail.block_length}}-day blocks, {{config.extension.history.first_year}}-{{config.extension.history.last_year}} | each answers a slightly different question; the history is the only one with more than one year |
| Random entries | the rule's number of entries per fund on random days, same exits, {{config.extension.random_entries.draws}} paths | separates the signal from the exits and the sizing |
| Exit grid | {{results.grid.n}} settings, chosen by mean calendar-year return on {{config.extension.history.first_year}}-{{config.extension.history.last_year}}, tested on 2025 | a train and test split for the one thing that is fitted |"""),

("md", """## 4. The signal

`models.sma_frame` computes both moving averages of the close and flags a buy on the day the 5-day average moves
above the 9-day one. `models.year_arrays` turns a signal on day t into a fill at the open of day t+1, so the rule
never trades on a close it could not yet have seen."""),

("code", """sig = models.signals(px, T, H["sma_short"], H["sma_long"])
sma = {t: models.sma_frame(px["Close"][t], H["sma_short"], H["sma_long"]) for t in T}
n_sig = sig.loc[YS:YE].sum()
assert n_sig.to_dict() == res["backtest"]["n_signals"]
n_sig"""),

("md", """2025 has {{results.backtest.n_signals.TQQQ}} TQQQ signals and {{results.backtest.n_signals.SQQQ}} SQQQ signals.
The two funds move almost exactly against each other, so the rule buys the long fund and the short one equally often
over the year."""),

("md", """## 5. Questions 1 and 2: one signal, three days either side

My first version chose the first TQQQ signal of 2025 with three trading days on both sides, which is
{{results.signal_window.date}}. I keep the same instance and look at what its numbers say."""),

("code", """sel = cfg["first_version"]["selected_signal"]
w = H["window_days"]
pos = sma[sel["ticker"]].index.get_loc(pd.Timestamp(sel["date"]))
win = sma[sel["ticker"]].iloc[pos - w: pos + w + 1][["Close", "SMA_short", "SMA_long"]].copy()
win.insert(0, "relative_day", range(-w, w + 1))
win["gap"] = win.SMA_short - win.SMA_long
same(win.gap.iloc[w], res["signal_window"]["gap_day0"])
win.round(3)"""),

("code", """fig("fig1_signal_window.png")"""),

("md", """On {{results.signal_window.date}} the 5-day average is {{results.signal_window.gap_day0:.3f}} dollars above the
9-day one, so the rule buys TQQQ at the next open. One day later the 5-day average is
{{results.signal_window.gap_day1_abs:.3f}} dollars below, and it stays below for the rest of the window (claim c1
holds). My first version wrote that SMA5 "is above SMA9 immediately afterward"; its own table showed the opposite. The
crossover is real by the brief's definition, but on the signal day both averages fell, and the 5-day one crossed
because it fell less.

Is this instance typical? Over 2025, {{results.whipsaw.n_reverse}} of the {{results.whipsaw.n_signals}} signals
({{results.whipsaw.share_reverse:.0%}}) have SMA5 back at or below SMA9 within {{results.whipsaw.days}} trading days,
and {{results.whipsaw.share_reverse_next_day:.0%}} the very next day. So the first version's pick, made only by date,
is one of the rare quick reversals."""),

("code", """whip = pd.concat([models.whipsaws(sma[t], sig.loc[YS:YE].index[sig.loc[YS:YE, t]], EXT["whipsaw_days"]) for t in T])
same(whip.mean(), res["whipsaw"]["share_reverse"])
tab("signal_window")"""),

("md", """## 6. Question 3: the backtest

`models.simulate` walks through 2025 one day at a time: it fills yesterday's signals at today's open, closes any lot
that has reached its take profit, its stop loss or its maximum hold at today's close, and values the cash and the open
lots at the close."""),

("code", """a = models.year_arrays(px, sig, T, YS, YE)
run = models.simulate(a, **base)
v = pd.Series(run["values"], index=a["dates"])
tr = models.trades_frame(run, a, T)
same(run["ending_value"], res["backtest"]["ending_value"])
print("ending value", round(run["ending_value"], 2), " exits:", tr.reason.value_counts().to_dict())
tab("by_ticker")"""),

("md", """The year ends at ${{results.backtest.ending_value:,.2f}}, a total return of
{{results.backtest.total_return:.2%}}. There were {{results.backtest.n_trades}} trades:
{{results.backtest.exit_reasons.max_holding_period}} ended at the maximum hold,
{{results.backtest.exit_reasons.stop_loss}} at the stop loss, {{results.backtest.exit_reasons.take_profit}} at the
take profit, and {{results.backtest.n_open_at_end}} was still open on 31 December. The loss comes from SQQQ: its
{{results.backtest.by_ticker.SQQQ.n}} trades lost ${{results.backtest.by_ticker.SQQQ.loss:,.2f}} and won only
{{results.backtest.by_ticker.SQQQ.win_rate:.0%}} of the time, while TQQQ's made
${{results.backtest.by_ticker.TQQQ.pnl:,.2f}} (claim c2 holds). In a year when QQQ rose, a signal to buy the inverse
fund was usually a short rally against the trend.

Most of the money did nothing. On average {{results.backtest.mean_invested_share:.0%}} of the portfolio was invested,
never more than {{results.backtest.max_invested_share:.0%}}, and cash never fell below
${{results.backtest.min_cash:,.0f}}, so the "all remaining cash" rule never applied. On
{{results.backtest.share_days_both_held:.0%}} of days the portfolio held TQQQ and SQQQ at the same time, two positions
that largely cancel."""),

("code", """fig("fig2_portfolio_value.png")
fig("fig3_trades.png")"""),

("md", """## 7. Questions 4 to 6: Sharpe ratio, expected monthly return, daily volatility

Monthly returns compare each month-end value with the one before, and January with the starting $1,000. Daily
returns compare each close with the one before, from the second trading day on, as in the first version."""),

("code", """m = models.monthly_returns(v, I0)
dr = models.daily_returns(v)
rf_annual = rf.loc[YS:YE].mean() / 100
same(models.sharpe_course(m), res["backtest"]["sharpe_course"])
same(dr.std(ddof=1), res["backtest"]["daily_sd"])
pd.Series({"Sharpe, course form": models.sharpe_course(m), "Sharpe, sample sd (first version)": models.sharpe_sample(m),
           "Sharpe over the T-bill": models.sharpe_sample(m, rf_annual / 12), "expected monthly return": m.mean(),
           "its standard error": m.std(ddof=1) / np.sqrt(len(m)), "daily sd": dr.std(ddof=1)}).round(4)"""),

("md", """The monthly Sharpe ratio is {{results.backtest.sharpe_course:.3f}} in the course's form (mean over the
population standard deviation); my first version's sample standard deviation gives
{{results.backtest.sharpe_first_version_form:.3f}}, and over the T-bill's {{results.backtest.rf_annual:.2%}} it is
{{results.backtest.sharpe_excess:.3f}}. With {{results.backtest.n_months}} months, Lo's (2002) 95% interval runs from
{{results.backtest.sharpe_course_ci.low:.2f}} to {{results.backtest.sharpe_course_ci.high:.2f}}, so the data cannot
tell this rule from one with a Sharpe ratio of zero (claim c4 holds).

The expected monthly return, estimated by the mean, is {{results.backtest.expected_monthly.mean:.2%}}, with a
standard error of {{results.backtest.expected_monthly.se:.2%}} and a 95% interval from
{{results.backtest.expected_monthly.low:.2%}} to {{results.backtest.expected_monthly.high:.2%}}. {{results.backtest.n_months_up}}
of the {{results.backtest.n_months}} months were up; the best was {{results.backtest.best_month_name}}
({{results.backtest.best_month:+.1%}}) and the worst {{results.backtest.worst_month_name}}
({{results.backtest.worst_month:+.1%}}).

The standard deviation of daily returns is {{results.backtest.daily_sd:.2%}}. That is low for a portfolio of
three-times leveraged funds, and the reason is the cash: with about {{results.backtest.mean_invested_share:.0%}}
invested, the portfolio moves a fraction of what the funds move."""),

("md", """## 8. Question 7: the chance of losing more than 10% in a month

Twelve months contain no 10% loss, so the question is about something that did not happen in the sample. I answer it
five ways, from the narrowest evidence to the widest."""),

("code", """rng = np.random.default_rng(EXT["tail"]["seed"])
iid = models.iid_bootstrap_months(dr.to_numpy(), M, EXT["tail"]["draws"], rng)
blk = models.block_bootstrap_months(dr.to_numpy(), M, EXT["tail"]["draws"], rng)
same((iid < THR).mean(), res["tail"]["iid_bootstrap"])
same((blk < THR).mean(), res["tail"]["block_bootstrap"])
print("lag-1 autocorrelation of daily returns:", round(dr.autocorr(1), 3))
tab("tail")"""),

("md", """None of 2025's months comes close: the worst is {{results.backtest.worst_month:.1%}}. A normal fitted to the
twelve months puts the chance at {{results.tail.normal_fit:.0e}}. The i.i.d. bootstrap, my first version's method,
gives {{results.tail.iid_bootstrap:.4f}}. It treats days as independent, which makes a simulated month swing more than
real months did: its monthly standard deviation is {{results.tail.iid_sd:.2%}} against {{results.tail.monthly_sd:.2%}}
in the data. The rule's daily returns partly offset each other over a few weeks: the lag-one autocorrelation is
{{results.tail.daily_autocorr_1:+.3f}}, and 21-day blocks, which keep the days in order, give a monthly standard
deviation of {{results.tail.block_sd:.2%}}. The block bootstrap puts the chance at {{results.tail.block_bootstrap:.4f}};
the worst 21 days of 2025 returned {{results.tail.worst_21_day:.1%}}.

The widest evidence is the rule's own history. Run with the brief's settings on each year from
{{results.history.first_year}} to {{results.history.last_year}}, it has {{results.history.n_months}} months, and
{{results.history.n_months_below}} of them lose more than 10% (claim c6 holds). The worst, in
{{results.history.worst_month_date}}, returned {{results.history.worst_month:.1%}}, and only
{{results.history.share_months_below_5:.1%}} of months lost more than 5%. With no 10% month in
{{results.history.n_months}} months, the rule of three puts a 95% upper bound of {{results.history.upper95_zero_events:.1%}}
on the monthly chance, and the block bootstrap puts it near zero. That is my answer to question 7. The sizing explains
it: a full stop costs a ${{config.homework.trade_size}} lot ${{results.history.loss_per_stop:.0f}}, so losing
${{results.history.threshold_dollars:.0f}} of $1,000 takes about {{results.history.stops_for_threshold:.0f}} full stops,
or a large overnight gap, within one month."""),

("code", """fig("fig5_monthly_returns.png")"""),

("md", """## 9. Against what?

The brief asks about the rule alone. Here is what else the same $1,000 could have done in 2025."""),

("code", """rf_d = rf_annual / 252
run_rf = models.simulate(a, cash_rate=rf_d, **base)
same(run_rf["ending_value"], res["baselines"]["rule_plus_tbill"])
same(I0 * (1 + rf_d) ** len(a["dates"]), res["baselines"]["tbills"])
assert res["baselines"]["sqqq_lost_over_half"]
tab("baselines")"""),

("md", """T-bills turn $1,000 into ${{results.baselines.tbills:,.2f}}, so the rule ends
${{results.baselines.tbills_minus_rule:,.2f}} behind cash (claim c3 holds). Even
with its idle cash earning the T-bill rate, the rule ends at ${{results.baselines.rule_plus_tbill:,.2f}}. QQQ held all
year ends at ${{results.baselines.hold.QQQ:,.2f}} and TQQQ at ${{results.baselines.hold.TQQQ:,.2f}}; SQQQ held loses
more than half, ending at ${{results.baselines.hold.SQQQ:,.2f}}.

A fairer test of the signal keeps everything else fixed. In each of {{results.random_entries.draws:,}} paths, each
fund gets the rule's number of entries ({{results.backtest.n_trades_by_ticker.TQQQ}} and
{{results.backtest.n_trades_by_ticker.SQQQ}}) on random days, with the same $200 lots and the same exits."""),

("code", """rand = models.random_entries(a, [res["backtest"]["n_trades_by_ticker"][t] for t in T], EXT["random_entries"]["draws"],
                             np.random.default_rng(EXT["random_entries"]["seed"]), **base)
same(np.median(rand), res["random_entries"]["p50"])
pd.Series({"5th percentile": np.quantile(rand, 0.05), "median": np.median(rand), "95th percentile": np.quantile(rand, 0.95),
           "share below the rule": (rand < run["ending_value"]).mean()}).round(3)"""),

("md", """The random paths end between ${{results.random_entries.p05:,.2f}} and ${{results.random_entries.p95:,.2f}}
(5th to 95th percentile), with a median of ${{results.random_entries.p50:,.2f}}. The rule's
${{results.backtest.ending_value:,.2f}} sits inside that band, above {{results.random_entries.share_below_rule:.0%}}
of the paths (claim c5 holds). In 2025 the crossover picked its days no better than chance."""),

("code", """fig("fig4_random_entries.png")"""),

("md", """## 10. The same rule, 2011 to 2024

One year is one draw. I run the brief's rule, with the first version's exits, on every calendar year from
{{results.history.first_year}} to {{results.history.last_year}}, each from $1,000, and compare it with QQQ held for
the same year and with T-bills."""),

("code", """hist = {}
for y in range(EXT["history"]["first_year"], EXT["history"]["last_year"] + 1):
    ay = models.year_arrays(px, sig, T, f"{y}-01-01", f"{y}-12-31")
    hist[y] = models.simulate(ay, record=False, **base)["ending_value"] / I0 - 1
    same(hist[y], res["history"]["by_year"][str(y)]["rule"])
tab("history")"""),

("md", """The rule loses money in {{results.history.n_years_losing}} of the {{results.history.n_years}} years, earns less
than T-bills in {{results.history.n_years_below_tbills}}, and trails QQQ in {{results.history.n_years_below_qqq}}
(claim c7 holds). The one year it beats QQQ is {{results.history.years_rule_above_qqq.0}}, when QQQ returned
{{results.history.by_year.2022.qqq:+.0%}}. Its median year is {{results.history.median_rule:+.1%}}, against
{{results.history.median_qqq:+.1%}} for QQQ, and 2025's {{results.backtest.total_return:+.1%}} is close to that
median."""),

("code", """fig("fig6_history.png")"""),

("md", """## 11. Choosing the exits, and testing the choice

The first version's exits were reasoned, not tested. Here I treat them as the one fitted part of the strategy. Each of
{{results.grid.n}} combinations of take profit, stop loss and maximum hold is run on every year from
{{results.history.first_year}} to {{results.history.last_year}}. The one with the best mean calendar-year return is the
choice, and 2025, which the choice never saw, is the test."""),

("code", """years = range(EXT["history"]["first_year"], EXT["history"]["last_year"] + 1)
arrs = {y: models.year_arrays(px, sig, T, f"{y}-01-01", f"{y}-12-31") for y in years}
ch = res["grid"]["chosen"]
p = {**base, "tp": ch["tp"], "sl": ch["sl"], "hold": ch["hold"]}
same(np.mean([models.simulate(arrs[y], record=False, **p)["ending_value"] / I0 - 1 for y in years]), res["grid"]["chosen_in_sample_mean"])
same(models.simulate(a, record=False, **p)["ending_value"] / I0 - 1, res["grid"]["chosen_2025"])
tab("grid_top")"""),

("md", """The best setting on {{results.history.first_year}}-{{results.history.last_year}} is a
{{results.grid.chosen.tp:+.0%}} take profit, a {{results.grid.chosen.sl:+.0%}} stop and a
{{results.grid.chosen.hold}}-day hold: the widest stop and the longest hold in the grid. Its mean year is
{{results.grid.chosen_in_sample_mean:+.1%}}, against {{results.grid.base_in_sample_mean:+.1%}} for the first
version's exits, which rank {{results.grid.base_in_sample_rank}} of {{results.grid.n}}. In 2025 the chosen setting
earns {{results.grid.chosen_2025:+.1%}} against the first version's {{results.grid.base_2025:+.1%}}, so claim c8,
that tuning would not help, fails. The ranking carries over: across the {{results.grid.n}}
settings the Spearman correlation between the training mean and the 2025 return is
{{results.grid.spearman_in_vs_2025:.2f}}.

The clearest pattern is the stop. Averaged over the other two settings, the mean year rises from
{{results.grid.mean_by_sl.sl_4:+.1%}} with a 4% stop to {{results.grid.mean_by_sl.sl_20:+.1%}} with a 20% stop, and
{{results.grid.top10_sl_wide}} of the 10 best settings use a stop of 12% or wider. A wide stop exits less often, so
the money stays in each trade longer. It is still a weak strategy: its best training mean is only {{results.grid.chosen_in_sample_minus_tbills:.1%}}
a year above the average T-bill return of those years, and in 2025 it earns less than T-bills."""),

("code", """fig("fig7_exit_grid.png")"""),

("md", """## 12. Exits on the day's high and low

My first version checked the take profit and stop loss once a day, on the close, as the brief's hint suggests. A real
stop order fills during the day. `simulate(..., intraday=True)` checks each lot against the day's high and low, fills
at the open when the price gaps past a level overnight, and assumes the stop came first when both were touched."""),

("code", """run_i = models.simulate(a, intraday=True, **base)
same(run_i["ending_value"], res["baselines"]["intraday_exits"])
pd.Series({"exits on the close": run["ending_value"], "exits on the high and low": run_i["ending_value"]}).round(2)"""),

("md", """Intraday exits end the year at ${{results.baselines.intraday_exits:,.2f}}, a change of
{{results.claims.c9_intraday_exits_small.value}} (claim c9 holds). More lots hit the stop
({{results.baselines.intraday_exit_reasons.stop_loss}} against {{results.backtest.exit_reasons.stop_loss}}) and a few
more the take profit ({{results.baselines.intraday_exit_reasons.take_profit}} against
{{results.backtest.exit_reasons.take_profit}}), but the two effects nearly cancel."""),

("md", """## 13. The claims

I wrote these claims into `config.yaml` and committed them before running any of the extension. The blind column says
whether my first version had already shown me the answer."""),

("code", """tab("claims")"""),

("md", """{{results.n_claims_hold}} of {{results.n_claims}} claims hold, and {{results.n_blind_hold}} of the
{{results.n_blind}} blind ones. c1, c2 and c4 were not blind: the first version's own outputs showed the reversal, the
trade log and the Sharpe ratio. The one failure is c8, which is blind: I expected tuned exits to look good in training
and fail in 2025, and instead the ranking carried over."""),

("md", """## 14. Re-evaluation

This section reads the results against the brief, my first version and my proposal."""),

("md", """### What holds

My code reproduces the first version exactly on its own data, and the prices have not changed since. Its seven
answers stand: ${{results.backtest.ending_value:,.2f}}, a negative Sharpe ratio, a daily standard deviation of
{{results.backtest.daily_sd:.2%}}, and a very small chance of a 10% monthly loss. Its remark that SQQQ trades lost
more is right, and the total shows it.

### What does not

Its reading of the chosen signal: the 5-day average fell back below the 9-day one the next day. Its tail estimate's
method: an i.i.d. bootstrap overstates monthly swings for this rule, and one year cannot speak to a rare month. And the
implicit reading that 2025 was a bad year for the rule: it trails T-bills in most years and QQQ in all but one.

### Why, in order

1. Most of the portfolio sits in cash earning nothing, so the year's result is a small net loss on trades that use
   about {{results.backtest.mean_invested_share:.0%}} of the money.
2. Buying the inverse fund on a short-term crossover bets against a rising index for a few days at a time.
3. Without baselines, a small loss looked like a small cost, when T-bills paid ${{results.baselines.tbills_gain:,.2f}}
   for doing nothing.
4. The exits were never tested, and the tested ones that do best have wide stops.

### What I got wrong

In the first version: the description of the chosen signal, the reliance on one year for a tail probability, and the
missing baselines. In this rebuild, one blind prediction missed: tuned exits did better in 2025 than the first
version's, though not better than cash.

### Against my proposal"""),

("md", """| What I proposed or expected | What happened |
|---|---|
| The chosen signal reverses the next day (c1) | held: {{results.claims.c1_selected_signal_reverses.value}} |
| SQQQ trades lose, TQQQ trades win (c2) | held: {{results.claims.c2_sqqq_trades_lose.value}} |
| The rule ends below T-bills (c3) | held: {{results.claims.c3_below_tbills.value}} |
| The Sharpe ratio's interval includes zero (c4) | held: {{results.claims.c4_sharpe_ci_includes_zero.value}} |
| The rule inside the random-entry band (c5) | held: {{results.claims.c5_inside_random_band.value}} |
| A 10% month is rare over 2011-2024 (c6) | held: {{results.claims.c6_history_tail_rare.value}} |
| The rule trails QQQ in most years (c7) | held: {{results.claims.c7_history_below_qqq.value}} |
| Tuned exits do not beat the first version's in 2025 (c8) | failed: {{results.claims.c8_tuned_does_not_win.value}} |
| Intraday exits change little (c9) | held: {{results.claims.c9_intraday_exits_small.value}} |
| Twelve months make every monthly statistic noisy | yes: the Sharpe interval spans {{results.backtest.sharpe_course_ci.low:.2f}} to {{results.backtest.sharpe_course_ci.high:.2f}} |
| Holding both funds at once cancels exposure | yes: both were held on {{results.backtest.share_days_both_held:.0%}} of days |"""),

("md", """### Changes after pre-registration

* I stored a few extra numbers so the text can quote them: the T-bill average over the history years, the year the
  rule beat QQQ, the tuned exits' margin over T-bills in training, the grid's mean year by stop, take profit and hold,
  how many of the first version's simulated months crossed -10%, the rule-of-three bound and the stop arithmetic for
  question 7, and the exit counts under names without spaces. No method or pass mark changed.

### Limitations

* 2025 has twelve months, and the history restarts at $1,000 every January, so the history's months are not one
  continuous account.
* Fills at the exact open and exits at the exact close or level are optimistic; there are no costs or slippage.
* Yahoo's prices for these funds are split-adjusted after the fact, so share counts differ from those traded at the
  time. Returns do not.
* The exit grid searched {{results.grid.n}} settings on the same {{results.history.n_years}} years. The 2025 test is one
  year, so its verdict is weak in either direction.
* There is no model to train, so most of the machine learning life cycle does not apply. What does apply: no
  look-ahead (signals on the close, fills at the next open), baselines on the same days, and a train and test split
  for the exits.

### If I took this further

* Test the crossover on QQQ itself with a short side, instead of on two leveraged funds that cancel.
* Size each trade by volatility instead of a flat $200, so the portfolio is not mostly cash.
* Add costs and run the exit grid with a rolling choice, re-chosen each year on the years before it.
* Score the signal directly, as I did in Assignment 1: does a crossover predict the next ten days' return?"""),

("md", """## 15. Wrap up

Does a 5/9-day moving-average crossover on TQQQ and SQQQ make money once each trade has an exit? Not in 2025, and not
in most years before it. With a {{config.homework.take_profit:+.0%}} take profit, a {{config.homework.stop_loss:+.0%}}
stop and a {{config.homework.max_hold_days}}-day hold, $1,000 becomes ${{results.backtest.ending_value:,.2f}} in 2025,
less than T-bills, and the signal chooses its days no better than chance. The rule rarely loses much in a month
because most of its money is idle, which is also why it rarely makes much. Exits tested on past years help, mainly
through wider stops, and even the best of them earns less than cash in 2025."""),

("md", """## References

* Brock, W., Lakonishok, J. and LeBaron, B. (1992). Simple technical trading rules and the stochastic properties of stock returns. Journal of Finance 47(5), 1731-1764.
* Cheng, M. and Madhavan, A. (2009). The dynamics of leveraged and inverse exchange-traded funds. Journal of Investment Management 7(4), 43-62.
* Lo, A. W. (2002). The statistics of Sharpe ratios. Financial Analysts Journal 58(4), 36-52.
* Politis, D. N. and Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In LePage, R. and Billard, L. (eds.), Exploring the Limits of Bootstrap, 263-270. Wiley.
* Course material: FTEC 6V96 Sample Question 4 (open-to-close return, the Sharpe ratio and the chance of a loss; UT Dallas, Spring 2026).
* Data: Yahoo Finance daily bars; FRED series DTB3."""),
]


CURRENCY = re.compile(r"(?<![\\$])\$(?=\d[\d,]*(?:\.\d+)?(?![\d\\^_{}]))")


def escape_dollars(md: str) -> str:
    """Write "$5" as "\\$5" so Jupyter and GitHub do not read two amounts as one formula.

    Code and any paragraph with real math (a backslash, ^, _ or braces between dollar signs)
    are left as they are.
    """
    chunks = re.split(r"(```.*?```)", md, flags=re.S)
    for i, chunk in enumerate(chunks):
        if chunk.startswith("```"):
            continue
        paras = re.split(r"(\n\s*\n)", chunk)
        for j, para in enumerate(paras):
            if re.search(r"\$[^$\n]*[\\^_{}][^$\n]*\$", re.sub(r"`[^`\n]*`", "", para)):
                continue
            bits = re.split(r"(`[^`\n]*`)", para)
            paras[j] = "".join(b if b.startswith("`") else CURRENCY.sub(r"\\$", b) for b in bits)
        chunks[i] = "".join(paras)
    return "".join(chunks)


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(escape_dollars(render_text(text, ctx))))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
