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

1. With a +15% take profit, a -8% stop and a
   10-day hold, checked on each close, $1,000 becomes
   $956.65 in 2025 (-4.33%). The
   15 SQQQ trades lost $63.40; the
   15 TQQQ trades made $20.06.
2. The monthly Sharpe ratio is -0.240 in the course's form, with a 95% interval from
   -0.81 to 0.33. The expected
   monthly return is -0.36% (standard error
   0.45%) and the daily standard deviation 0.61%.
3. T-bills turn the same $1,000 into $1,041.15. Random entry days with the same exits end
   between $812 and $1,159 (5th to 95th percentile), and
   the rule sits inside that band.
4. A 10% monthly loss is rare: 0 of 168 months in
   2011-2024, because on average only
   17% of the money is invested.
5. Over 2011-2024 the rule loses money in
   9 of 14 years and trails QQQ in
   13. Exits chosen on those years earn +3.0% in 2025,
   better than the first version's but below T-bills.

In plain terms: the crossover picks its days no better than chance, and the portfolio is mostly cash.

## What I changed from my first version

| | First version (`original_python/`) | This version | Why |
|---|---|---|---|
| The chosen signal | described as a clean crossover | the same instance read from its own numbers; the share of 2025's signals that reverse within 3 days | its table shows SMA5 back below SMA9 the next day |
| Sharpe ratio | mean over the sample sd, no interval | the course's form (population sd), the sample form, the excess over T-bills, Lo's interval | the course's Sample Question 4 uses the population sd, and 12 months need an interval |
| P(month < -10%) | i.i.d. bootstrap of 2025's days | also a normal fit, 21-day blocks, and the rule's months over 2011-2024 | one year of days says little about a rare month |
| Baselines | none | T-bills, the rule with interest on idle cash, QQQ, TQQQ and SQQQ held, 5000 random-entry paths | a loss means little until I know what the alternatives earned |
| The exits | chosen by reasoning | 80 settings chosen on 2011-2024, tested once on 2025; exits on the day's high and low as a check | a choice that is never tested is a guess |
| Cross-check | none | my code on the first version's saved prices reproduces its daily values to 3e-13 dollars; today's download matches its prices exactly | the same answer from two pieces of code |

## Results

The brief's questions:

| Question | Answer |
|---|---|
| Take profit, stop loss, maximum holding period | +15%, -8%, 10 trading days (checked on each close) |
| 1-2. Chosen signal | TQQQ on 2025-01-10 (table and figure below) |
| 3. Total return, 2025 | -4.33% ($956.65 from $1,000) |
| 4. Monthly Sharpe ratio | -0.240 (course form); -0.230 with the sample sd; -0.447 over the T-bill |
| 5. Expected monthly return | -0.36% (standard error 0.45%) |
| 6. Standard deviation of daily returns | 0.61% |
| 7. P(monthly loss > 10%) | 0 of 168 months in 2011-2024; 0.00% by 21-day blocks of 2025 |

The chosen signal, three trading days either side:

| Date | Day | Close | SMA5 | SMA9 | SMA5 - SMA9 |
|---|---|---|---|---|---|
| 2025-01-06 | -3 | 42.605 | 40.663 | 41.836 | -1.173 |
| 2025-01-07 | -2 | 40.310 | 40.599 | 41.589 | -0.990 |
| 2025-01-08 | -1 | 40.340 | 40.754 | 41.158 | -0.404 |
| 2025-01-10 | +0 | 38.415 | 40.574 | 40.523 | +0.051 |
| 2025-01-13 | +1 | 38.015 | 39.937 | 40.044 | -0.107 |
| 2025-01-14 | +2 | 37.880 | 38.992 | 39.738 | -0.746 |
| 2025-01-15 | +3 | 40.440 | 39.018 | 39.836 | -0.818 |

![The chosen signal](figures/fig1_signal_window.png)

The trades by fund:

| Fund | Trades | Total P&L | Win rate | Mean return per trade | Take profits |
|---|---|---|---|---|---|
| TQQQ | 15 | +$20.06 | 53% | +0.7% | 1 |
| SQQQ | 15 | -$63.40 | 20% | -2.1% | 2 |

![Portfolio value through 2025](figures/fig2_portfolio_value.png)

![Each trade](figures/fig3_trades.png)

The chance of a month below -10%:

| Method | P(month < -10%) | Note |
|---|---|---|
| 2025's 12 months | 0 of 12 | worst month -3.5% |
| Normal fit to 2025's months | 2.9e-10 | monthly sd 1.56% |
| i.i.d. bootstrap of 2025's days | 0.0001 | implied monthly sd 2.76%; 20,000 draws |
| 21-day blocks of 2025's days | 0.0000 | monthly sd 2.03%; worst 21 days -3.7% |
| The rule's months, 2011-2024 | 0 of 168 | worst month -7.6% (2016-02) |

![Monthly returns](figures/fig5_monthly_returns.png)

Against the alternatives in 2025:

| Strategy, 2025 | Ending value | Return |
|---|---|---|
| The rule, exits on the close | $956.65 | -4.3% |
| The rule, exits on the day's high and low | $949.15 | -5.1% |
| The rule, idle cash in T-bills | $991.09 | -0.9% |
| $1,000 in T-bills | $1,041.15 | +4.1% |
| QQQ held | $1,194.46 | +19.4% |
| TQQQ held | $1,309.16 | +30.9% |
| SQQQ held | $448.01 | -55.2% |
| Random entries, median of 5,000 | $977.84 | -2.2% |

![Random entries](figures/fig4_random_entries.png)

Each year from 2011:

| Year | The rule | QQQ held | T-bills | Trades | Worst month |
|---|---|---|---|---|---|
| 2011 | -8.5% | +1.6% | +0.1% | 35 | -3.7% |
| 2012 | -13.3% | +14.4% | +0.1% | 29 | -7.1% |
| 2013 | -3.2% | +31.8% | +0.1% | 37 | -4.3% |
| 2014 | -2.6% | +17.9% | +0.0% | 28 | -4.0% |
| 2015 | -8.2% | +7.8% | +0.1% | 36 | -4.0% |
| 2016 | -2.1% | +8.3% | +0.3% | 28 | -7.6% |
| 2017 | -5.7% | +30.6% | +0.9% | 29 | -1.3% |
| 2018 | -6.1% | -1.5% | +1.9% | 30 | -4.8% |
| 2019 | +8.2% | +40.8% | +2.1% | 30 | -1.0% |
| 2020 | +11.2% | +46.3% | +0.4% | 33 | -3.2% |
| 2021 | -3.2% | +26.3% | +0.0% | 27 | -4.4% |
| 2022 | +9.8% | -33.3% | +2.0% | 31 | -3.9% |
| 2023 | +18.9% | +52.4% | +5.2% | 27 | -1.5% |
| 2024 | +0.5% | +26.0% | +5.1% | 33 | -3.8% |

![The rule by year](figures/fig6_history.png)

The five best exit settings on 2011-2024, and the first version's
in the last row:

| Take profit | Stop loss | Max hold | Mean year 2011-2024 | 2025 |
|---|---|---|---|---|
| +15% | -20% | 20 | +2.2% | +3.0% |
| +10% | -20% | 20 | +2.0% | +8.2% |
| +15% | -12% | 20 | +2.0% | +8.9% |
| +10% | -12% | 20 | +1.8% | +11.0% |
| +5% | -20% | 5 | +1.6% | +8.8% |
| +15% | -8% | 10 | -0.3% | -4.3% |

![Exit grid](figures/fig7_exit_grid.png)

## Claims written down before the extension ran

Each claim was committed in `config.yaml` before the extension ran. The "Blind?" column says whether my first version
had already shown me the answer. 8 of 9 hold, 5 of
the 6 blind ones.

| Claim | Blind? | Result | Holds? |
|---|---|---|---|
| in the first version's chosen instance (TQQQ, 2025-01-10), SMA5 is back below SMA9 on the next trading day | no (seen in the first version) | gap +0.051 on the day, -0.107 the next | yes |
| the SQQQ trades lose money in total in 2025 and the TQQQ trades make money | no (seen in the first version) | SQQQ -$63.40, TQQQ +$20.06 | yes |
| the rule ends 2025 below $1,000 held in T-bills | yes | $956.65 against $1,041.15 | yes |
| the 95% confidence interval of the monthly Sharpe ratio (course form) includes zero | no (seen in the first version) | Sharpe -0.24, 95% CI -0.81 to 0.33 | yes |
| the rule's 2025 ending value lies between the 5th and 95th percentiles of the random-entry baseline | yes | $956.65 against a 5-95% band of $811.60 to $1,159.43 | yes |
| over 2011-2024, fewer than 1% of the rule's months lose more than 10% | yes | 0 of 168 months | yes |
| the rule's calendar-year return is below buy-and-hold QQQ's in at least 10 of the 14 years 2011-2024 | yes | 13 of 14 years | yes |
| the exits chosen on 2011-2024 do not give a higher 2025 return than the first version's 15% / -8% / 10 days | yes | tuned +3.0% against -4.3% | no |
| checking the exits against the day's high and low changes the 2025 return by less than 2 percentage points | yes | -0.75 percentage points | yes |

## Splits

The brief's backtest is 2025. The one fitted choice, the exits, is chosen on 2011 to
2024 and tested once on 2025. Signals use a day's close and fill at the next open, so the
rule never trades on a price it could not have seen. Every baseline uses the same 250 days.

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
committed. The run used prices retrieved 2026-12-30T13:57:34+00:00. Yahoo adjusts these funds' history for
later splits, which changes share counts but not returns.

## Method and limits

* Signal: SMA5 of the close moves from at or below SMA9 to
  above it. Fill at the next open, $200 or all remaining cash. One cash pool; one lot per
  fill; exits checked on each close.
* Monthly returns use month-end values; the course's Sharpe ratio is the mean over the population standard deviation.
  Lo's (2002) interval assumes independent months.
* The block bootstrap resamples circular blocks of 21 trading days. The history
  restarts at $1,000 each January.
* No costs or slippage. Twelve months make every monthly statistic noisy, and the exit test is a single year.

## References

* Brock, W., Lakonishok, J. and LeBaron, B. (1992). Simple technical trading rules and the stochastic properties of stock returns. Journal of Finance 47(5), 1731-1764.
* Cheng, M. and Madhavan, A. (2009). The dynamics of leveraged and inverse exchange-traded funds. Journal of Investment Management 7(4), 43-62.
* Lo, A. W. (2002). The statistics of Sharpe ratios. Financial Analysts Journal 58(4), 36-52.
* Politis, D. N. and Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In Exploring the Limits of Bootstrap, 263-270. Wiley.
* Course material: FTEC 6V96 Sample Question 4 (open-to-close return, the Sharpe ratio and the chance of a loss).
* Related work in this portfolio: Assignment 1 of the same course, a 10-day momentum rule on eight assets.
