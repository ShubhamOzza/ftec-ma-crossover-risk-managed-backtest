# Proposal: does a 5/9-day moving-average crossover on TQQQ and SQQQ make money once each trade has an exit?

Written on 2026-12-30, before I ran any of the extension below. The homework was done and graded earlier in 2026, and
my first Python version of it (August 2026) is in `original_python/`.

## The assignment

Assignment 2 of FTEC 6V96 (UT Dallas MS FinTech, Spring 2026) asks for a backtest of a 5-day and 9-day moving-average
crossover over 2025 on TQQQ (the Nasdaq-100 at three times leverage) and SQQQ (three times inverse). The portfolio
starts at $1,000. When a buy signal occurs, $200 is invested at the start of the next trading day, or all remaining
cash if less than $200 is left. Signals use closing prices. Each trade must have a take profit, a stop loss and a
maximum holding period. The report must state those three, then

1. plot both moving averages from 3 days before to 3 days after one buy signal;
2. give the data behind that plot;
3. compute the strategy's total return in 2025;
4. the monthly Sharpe ratio;
5. the expected monthly return;
6. the standard deviation of daily returns;
7. the probability that the portfolio loses more than 10% in one month.

The hint says to track the daily portfolio value and to value positions at the close. The tags are prompt engineering
and strategy back-testing.

## What my first version did and what I will change

The first version took a +15% take profit, a -8% stop loss and a 10-day maximum holding period, checked on each
day's close. TQQQ and SQQQ shared one cash pool and each signal opened its own lot. The year ended at $956.65, a
total return of -4.33%, with a monthly Sharpe ratio of -0.23 (mean over the sample standard deviation, no risk-free
rate), an expected monthly return of -0.36%, a daily standard deviation of 0.61%, and a probability of a monthly loss
above 10% of 0.0001 from an i.i.d. bootstrap of 21 daily returns.

Problems I see now:

* The chosen instance for questions 1 and 2 (TQQQ, 10 January 2025) is not the clean crossover the text describes.
  The first version's own table shows SMA5 above SMA9 on the signal day and back below it the next day. The text
  says SMA5 "is above SMA9 immediately afterward".
* The loss has no baseline. Over 2025 the $1,000 could have sat in T-bills, and most of it did sit idle.
* The tail probability comes from one year of daily returns treated as independent. Twelve months give no direct
  evidence on a 10% monthly loss, and the same rule can be run on the years before 2025.
* The exits were chosen by reasoning about leverage, not tested. A take profit or stop loss checked only at the close
  can be passed during the day by a wide margin.
* "SQQQ trades tend to lose" was stated from the trade log without a total.

Changes on purpose:

* the first version reproduced exactly from its saved prices, then rebuilt on a fresh download;
* the brief's seven answers, with the Sharpe ratio in the course's form (Sample Question 4: mean over the population
  standard deviation) next to the first version's, an interval for it, and a standard error for the expected monthly
  return;
* baselines: T-bills, the rule with T-bill interest on idle cash, QQQ and TQQQ held, and random entries with the same
  exits;
* how often a signal reverses within three days;
* the tail probability five ways, including the same rule run on every year from 2011 to 2024;
* a grid of exits chosen on 2011-2024 and tested once on 2025, so the choice of exits gets an out-of-sample check;
* exits checked against the day's high and low as a sensitivity.

## The claims

They are in `config.yaml` under `claims`, each with a pass mark and a note on whether the first version had already
shown me the answer. Three had: c1 (the chosen signal reverses), c2 (SQQQ trades lose, TQQQ trades win), and c4 (the
Sharpe ratio's interval includes zero). My blind predictions: the rule ends below T-bills (c3) and inside the
random-entry band (c5); a 10% monthly loss is rare over 2011-2024 (c6); the rule trails QQQ in most years (c7);
exits tuned on 2011-2024 do not beat the first version's in 2025 (c8); and intraday exits change little (c9).

Pseudo code of the core steps:

```
download daily OHLC for TQQQ, SQQQ and QQQ, 2010-11 to 2025-12; the T-bill rate from FRED
SMA5, SMA9 of the close; signal on day t if SMA5 - SMA9 goes from <= 0 on t-1 to > 0 on t
for each day of the year:
    fill yesterday's signals at today's open: min($200, cash) each
    for each open lot: close it at today's close if return >= TP, <= SL, or days held >= max hold
    record cash + lots at today's close
answers: total return; monthly returns -> Sharpe (course, first version, excess), mean with its standard error;
         daily sd; P(month < -10%) by empirical, normal, i.i.d. bootstrap, 21-day block bootstrap, 2011-2024 history
baselines: T-bills; rule + T-bill on cash; QQQ and TQQQ held; 5,000 random-entry paths
history: the same rule each calendar year 2011-2024, from $1,000
grid: 80 exit settings, best mean annual return on 2011-2024 -> its 2025 return against the first version's
```

## Problems I expect

* Twelve monthly returns make every monthly statistic noisy, and a Sharpe interval from twelve points is wide.
* TQQQ and SQQQ move almost exactly opposite each other. Holding both at once cancels most of the exposure.
* Yahoo's history for leveraged ETFs is split-adjusted, so the share counts are not the ones traded at the time. The
  returns are unaffected.
* The parameter grid is a search. Its best in-sample setting will look good in sample by construction, which is why
  it gets exactly one test, on 2025.
* There is no model to train, so most of the machine learning life cycle does not apply. What does apply: no
  look-ahead (signals on the close, fills at the next open), baselines on the same days, and a train and test split
  for the one choice that is fitted, the exits.

## References

* Brock, W., Lakonishok, J. and LeBaron, B. (1992). Simple technical trading rules and the stochastic properties of stock returns. Journal of Finance 47(5), 1731-1764.
* Lo, A. W. (2002). The statistics of Sharpe ratios. Financial Analysts Journal 58(4), 36-52.
* Politis, D. N. and Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In LePage, R. and Billard, L. (eds.), Exploring the Limits of Bootstrap, 263-270. Wiley.
* Cheng, M. and Madhavan, A. (2009). The dynamics of leveraged and inverse exchange-traded funds. Journal of Investment Management 7(4), 43-62.
* Course material: FTEC 6V96 Sample Question 4 (open-to-close return, the Sharpe ratio and the chance of a loss).
