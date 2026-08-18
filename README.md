# Dual Moving Average Crossover Risk Managed Backtest: TQQQ / SQQQ

FTEC Assignment 2 (Prompt Engineering, Strategy Back-Testing). Backtests a 5-day / 9-day simple moving average crossover strategy on TQQQ and SQQQ across full-year 2025, using real daily market data and explicit per-trade risk management.

## Contents

```
Dual_Moving_Average_Crossover_Risk_Managed_Backtest_TQQQ_SQQQ/
├── Dual_Moving_Average_Crossover_Risk_Managed_Backtest_TQQQ_SQQQ.py   # main script, run this
├── Word_Document_Content.md                                          # full academic report content
├── LinkedIn_Project_Portfolio_Entry.md                                # LinkedIn portfolio entry
├── README.md                                                          # this file
└── outputs/
    ├── tqqq_sqqq_price_data.csv          # raw OHLC + SMA5/SMA9 data for both tickers
    ├── signals_log.csv                   # every detected buy signal (all history in the download window)
    ├── trade_log.csv                     # every executed trade with entry/exit/P&L/exit reason
    ├── daily_portfolio_value.csv         # daily cash, positions value, and total portfolio value
    ├── daily_returns.csv                 # daily simple returns of the portfolio
    ├── monthly_returns.csv               # monthly aggregated returns of the portfolio
    ├── selected_signal_ma_window.csv     # Q1/Q2 dataset: SMA5/SMA9 for -3..+3 days around the selected signal
    ├── selected_signal_ma_plot.png       # Q1 chart: SMA5 vs SMA9 line chart around the selected signal
    ├── portfolio_value_2025.png          # full-year daily portfolio value chart
    ├── bootstrap_monthly_returns.csv     # 20,000 simulated monthly returns used for the Q7 tail probability
    └── results_summary.json              # all seven headline report answers in one machine-readable file
```

## How to Run

Requirements: Python 3.9+, with `yfinance`, `pandas`, `numpy`, `matplotlib`, and `scipy` installed.

```bash
pip install yfinance pandas numpy matplotlib scipy
python Dual_Moving_Average_Crossover_Risk_Managed_Backtest_TQQQ_SQQQ.py
```

The script downloads real daily OHLC data for TQQQ and SQQQ directly from Yahoo Finance (no bundled data files are required), runs the full backtest, prints all seven report answers to the console, and regenerates every file in `outputs/`. Internet access is required to run the script, since it always pulls fresh live data rather than relying on a cached snapshot.

## Strategy Summary

- **Signal:** 5-day SMA crosses above the 9-day SMA of closing prices (computed independently for TQQQ and SQQQ).
- **Execution:** $200 invested at the next trading day's open after a signal (or all remaining cash if less than $200 is available). Both tickers share a single $1,000 cash pool.
- **Risk management (per trade):**
  - Take Profit: +15%
  - Stop Loss: -8%
  - Maximum Holding Period: 10 trading days
  - All three conditions are checked daily against the closing price; whichever triggers first closes that trade.

## Results Summary (2025)

| Metric | Value |
|---|---|
| Starting portfolio value | $1,000.00 |
| Ending portfolio value (2025-12-31) | $956.65 |
| Total return, 2025 | -4.33% |
| Monthly Sharpe ratio | -0.2296 |
| Expected monthly return | -0.36% |
| Standard deviation of daily returns | 0.61% |
| P(monthly loss > 10%), bootstrap estimate | 0.0001 |
| Buy signals detected in 2025 | 30 |
| Trades executed in 2025 | 30 |

The strategy realized a modest loss over 2025. Reviewing the trade log shows this is primarily driven by SQQQ trades, which is consistent with SQQQ's well documented structural decay as a 3x leveraged short ETF. Full methodology, per-question narrative, and the required dataset/chart for the selected buy signal are in `Word_Document_Content.md`.

## Data Source and Caveats

- All price data is real, sourced live from Yahoo Finance via the `yfinance` library at the time the script is run. No synthetic or simulated price data is used anywhere in this project.
- The download window (2024-11-15 through early January 2026) intentionally extends before and after the 2025 calendar year so that the 9-day SMA is fully defined on the first trading day of 2025 and the full year of 2025 is captured with no edge truncation.
- Because Yahoo Finance data can be subject to minor after-the-fact revisions (for example, dividend/split adjustments), re-running the script at a later date could in principle shift the reported numbers by a small amount. All numbers in this submission reflect the data as downloaded at the time this project was completed.
- 2025-01-09 was a market closure day (National Day of Mourning for President Carter) and does not appear in the trading calendar; this is expected and is handled automatically since the script only uses actual trading days returned by Yahoo Finance.
