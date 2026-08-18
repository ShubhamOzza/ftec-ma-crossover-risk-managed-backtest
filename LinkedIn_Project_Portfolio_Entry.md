# LinkedIn Project Portfolio Entry

## Title

Dual Moving Average Crossover Risk Managed Backtest: TQQQ / SQQQ

## Description

Built and back-tested a systematic 5-day and 9-day simple moving average crossover strategy on TQQQ and SQQQ, two 3x leveraged Nasdaq-100 ETFs, over full-year 2025 using real daily market data pulled programmatically from Yahoo Finance.

The project simulates realistic trade execution (next-day open fills to avoid look-ahead bias, $200 position sizing with a cash-availability fallback) and enforces explicit per-trade risk management, including a 15% take profit, an 8% stop loss, and a 10-trading-day maximum holding period, all tracked on a lot-by-lot basis inside the simulation loop rather than only described in prose.

The analysis computes total 2025 return, a monthly Sharpe ratio, expected monthly return, the standard deviation of daily returns, and a bootstrap-based estimate of the probability of a monthly loss exceeding 10%. It also isolates a single real crossover signal instance and visualizes both moving averages for the surrounding trading week, with the full underlying dataset provided alongside the chart.

The finished backtest showed a -4.33% total return for 2025, with SQQQ's structural long-run decay as a leveraged short product visibly dragging on strategy performance, a result that is reported honestly rather than adjusted to look better. The project emphasizes reproducibility: a single, heavily commented Python script regenerates every chart, dataset, and statistic directly from freshly downloaded market data.

## Skills

- Python (pandas, numpy, matplotlib, scipy)
- Quantitative strategy backtesting
- Time series analysis
- Financial risk management (take profit, stop loss, position sizing)
- Statistical estimation (bootstrap resampling, Sharpe ratio, tail probability estimation)
- Market data acquisition (yfinance / Yahoo Finance API)
- Leveraged ETF mechanics (TQQQ, SQQQ)
- Technical analysis (moving average crossover signals)
- Financial reporting and data visualization

## Media Recommendations

- `outputs/portfolio_value_2025.png`: full-year daily portfolio value chart, the strongest single visual summary of strategy performance across 2025.
- `outputs/selected_signal_ma_plot.png`: the SMA5 vs SMA9 crossover chart around the selected TQQQ buy signal, useful for explaining the mechanical trading rule at a glance.
- A short excerpt of `outputs/trade_log.csv` (for example, the first 10 to 15 rows) shown as a table image or screenshot, to demonstrate that take profit, stop loss, and maximum holding period exits were all actually triggered in the simulation.
- A one-slide summary graphic pulling the key numbers from `outputs/results_summary.json` (total return, Sharpe ratio, expected monthly return, daily return volatility, tail-loss probability) for a quick-scan portfolio card.
