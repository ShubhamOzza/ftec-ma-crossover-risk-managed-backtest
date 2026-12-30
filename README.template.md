# Does a 5/9-day moving-average crossover on TQQQ and SQQQ make money once each trade has an exit?

Assignment 2 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asks for a backtest of a 5-day and 9-day moving-average
crossover through 2025 on TQQQ and SQQQ. The portfolio starts with $1,000 and puts $200 into a fund at the next open
after each buy signal, and every trade needs a take profit, a stop loss and a maximum holding period. The report
answers seven questions: a chart of one signal and its data, the total return, the monthly Sharpe ratio, the expected
monthly return, the daily standard deviation, and the chance of a 10% monthly loss. I rebuilt my first Python version
with the data downloaded by code, then added baselines, random entries, a history from 2011 and a train and test split
for the exits.

Full write-up with every table and chart: [`notebooks/MA_Crossover_TQQQ_SQQQ.ipynb`](notebooks/MA_Crossover_TQQQ_SQQQ.ipynb)
(project page: [shubhamozza.github.io/ftec-ma-crossover-risk-managed-backtest](https://shubhamozza.github.io/ftec-ma-crossover-risk-managed-backtest/)).

## The story in one minute

1. With a {{config.homework.take_profit:+.0%}} take profit, a {{config.homework.stop_loss:+.0%}} stop and a
   {{config.homework.max_hold_days}}-day hold, checked on each close, $1,000 becomes
   ${{results.backtest.ending_value:,.2f}} in 2025 ({{results.backtest.total_return:.2%}}). The
   {{results.backtest.by_ticker.SQQQ.n}} SQQQ trades lost ${{results.backtest.by_ticker.SQQQ.loss:,.2f}}; the
   {{results.backtest.by_ticker.TQQQ.n}} TQQQ trades made ${{results.backtest.by_ticker.TQQQ.pnl:,.2f}}.
2. The monthly Sharpe ratio is {{results.backtest.sharpe_course:.3f}} in the course's form, with a 95% interval from
   {{results.backtest.sharpe_course_ci.low:.2f}} to {{results.backtest.sharpe_course_ci.high:.2f}}. The expected
   monthly return is {{results.backtest.expected_monthly.mean:.2%}} (standard error
   {{results.backtest.expected_monthly.se:.2%}}) and the daily standard deviation {{results.backtest.daily_sd:.2%}}.
3. T-bills turn the same $1,000 into ${{results.baselines.tbills:,.2f}}. Random entry days with the same exits end
   between ${{results.random_entries.p05:,.0f}} and ${{results.random_entries.p95:,.0f}} (5th to 95th percentile), and
   the rule sits inside that band.
4. A 10% monthly loss is rare: {{results.history.n_months_below}} of {{results.history.n_months}} months in
   {{results.history.first_year}}-{{results.history.last_year}}, because on average only
   {{results.backtest.mean_invested_share:.0%}} of the money is invested.
5. Over {{results.history.first_year}}-{{results.history.last_year}} the rule loses money in
   {{results.history.n_years_losing}} of {{results.history.n_years}} years and trails QQQ in
   {{results.history.n_years_below_qqq}}. Exits chosen on those years earn {{results.grid.chosen_2025:+.1%}} in 2025,
   better than the first version's but below T-bills.

In plain terms: the crossover picks its days no better than chance, and the portfolio is mostly cash.

## What I changed from my first version

| | First version (`original_python/`) | This version | Why |
|---|---|---|---|
| The chosen signal | described as a clean crossover | the same instance read from its own numbers; the share of 2025's signals that reverse within {{config.extension.whipsaw_days}} days | its table shows SMA5 back below SMA9 the next day |
| Sharpe ratio | mean over the sample sd, no interval | the course's form (population sd), the sample form, the excess over T-bills, Lo's interval | the course's Sample Question 4 uses the population sd, and 12 months need an interval |
| P(month < -10%) | i.i.d. bootstrap of 2025's days | also a normal fit, 21-day blocks, and the rule's months over {{config.extension.history.first_year}}-{{config.extension.history.last_year}} | one year of days says little about a rare month |
| Baselines | none | T-bills, the rule with interest on idle cash, QQQ, TQQQ and SQQQ held, {{config.extension.random_entries.draws}} random-entry paths | a loss means little until I know what the alternatives earned |
| The exits | chosen by reasoning | {{results.grid.n}} settings chosen on {{config.extension.history.first_year}}-{{config.extension.history.last_year}}, tested once on 2025; exits on the day's high and low as a check | a choice that is never tested is a guess |
| Cross-check | none | my code on the first version's saved prices reproduces its daily values to {{results.first_version_check.max_value_gap:.0e}} dollars; today's download matches its prices exactly | the same answer from two pieces of code |

## Results

The brief's questions:

{{table:answers}}

The chosen signal, three trading days either side:

{{table:signal_window}}

![The chosen signal](figures/fig1_signal_window.png)

The trades by fund:

{{table:by_ticker}}

![Portfolio value through 2025](figures/fig2_portfolio_value.png)

![Each trade](figures/fig3_trades.png)

The chance of a month below -10%:

{{table:tail}}

![Monthly returns](figures/fig5_monthly_returns.png)

Against the alternatives in 2025:

{{table:baselines}}

![Random entries](figures/fig4_random_entries.png)

Each year from {{results.history.first_year}}:

{{table:history}}

![The rule by year](figures/fig6_history.png)

The five best exit settings on {{results.history.first_year}}-{{results.history.last_year}}, and the first version's
in the last row:

{{table:grid_top}}

![Exit grid](figures/fig7_exit_grid.png)

## Claims written down before the extension ran

Each claim was committed in `config.yaml` before the extension ran. The "Blind?" column says whether my first version
had already shown me the answer. {{results.n_claims_hold}} of {{results.n_claims}} hold, {{results.n_blind_hold}} of
the {{results.n_blind}} blind ones.

{{table:claims}}

## Splits

The brief's backtest is 2025. The one fitted choice, the exits, is chosen on {{results.history.first_year}} to
{{results.history.last_year}} and tested once on 2025. Signals use a day's close and fill at the next open, so the
rule never trades on a price it could not have seen. Every baseline uses the same {{results.profile.n_days_2025}} days.

## What is in this repo

| Path | What it is |
|---|---|
| `notebooks/MA_Crossover_TQQQ_SQQQ.ipynb` | the write-up, executed, every backtest and baseline run live |
| `src/macross/` | data download, signal, day-by-day backtest, statistics, baselines, figures, `run_all` |
| `config.yaml` | funds, year, the brief's rule, the exits, the extension settings, the pre-registered claims |
| `reports/results.json` | every number in this README, the notebook and the project page |
| `reports/*.csv` | the 2025 trades and daily values, the chosen signal's window, the history by year, the exit grid (the daily price panel is written locally and not committed) |
| `figures/` | the seven figures (copied to `docs/figures/`) |
| `original_python/` | my first version, its outputs and its report (author line corrected, nothing else) |
| `docs/proposal.md`, `HISTORY.md` | the plan written before the extension, and the research log |
| `tools/` | renders this README and the docs page from results, writes the notebook and the portfolio card |
| `tests/` | closed forms, tests on made-up prices with a known answer, the first-version cross-check, results checks, document sync |

## Reproducing it

```bash
pip install -r requirements.txt
cd src && python -m macross.run_all     # downloads into data/ on the first run, seconds after that
cd .. && python tools/render.py && python tools/make_notebook.py
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/MA_Crossover_TQQQ_SQQQ.ipynb
python -m pytest -q
```

Prices come from Yahoo Finance and the T-bill rate from FRED. Both are downloaded by code into `data/`, which is not
committed. The run used prices retrieved {{results.snapshot.retrieved_utc}}. Yahoo adjusts these funds' history for
later splits, which changes share counts but not returns.

## Method and limits

* Signal: SMA{{config.homework.sma_short}} of the close moves from at or below SMA{{config.homework.sma_long}} to
  above it. Fill at the next open, ${{config.homework.trade_size}} or all remaining cash. One cash pool; one lot per
  fill; exits checked on each close.
* Monthly returns use month-end values; the course's Sharpe ratio is the mean over the population standard deviation.
  Lo's (2002) interval assumes independent months.
* The block bootstrap resamples circular blocks of {{config.extension.tail.block_length}} trading days. The history
  restarts at $1,000 each January.
* No costs or slippage. Twelve months make every monthly statistic noisy, and the exit test is a single year.

## References

* Brock, W., Lakonishok, J. and LeBaron, B. (1992). Simple technical trading rules and the stochastic properties of stock returns. Journal of Finance 47(5), 1731-1764.
* Cheng, M. and Madhavan, A. (2009). The dynamics of leveraged and inverse exchange-traded funds. Journal of Investment Management 7(4), 43-62.
* Lo, A. W. (2002). The statistics of Sharpe ratios. Financial Analysts Journal 58(4), 36-52.
* Politis, D. N. and Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In Exploring the Limits of Bootstrap, 263-270. Wiley.
* Course material: FTEC 6V96 Sample Question 4 (open-to-close return, the Sharpe ratio and the chance of a loss).
* Related work in this portfolio: Assignment 1 of the same course, a 10-day momentum rule on eight assets.
