"""
Dual Moving Average Crossover Risk Managed Backtest - TQQQ / SQQQ
====================================================================

FTEC Assignment 2 (Prompt Engineering, Strategy Back-Testing)
Author: Shubham Ozha
Course: UT Dallas Fintech

STRATEGY SUMMARY
-----------------
- Universe: TQQQ (3x leveraged long Nasdaq-100 ETF) and SQQQ (3x leveraged
  inverse / short Nasdaq-100 ETF).
- Signal: 5-day Simple Moving Average (SMA5) crossing ABOVE the 9-day Simple
  Moving Average (SMA9) of closing prices generates a BUY signal for that
  asset. Signals are computed independently for TQQQ and SQQQ.
- Trade execution rule (per assignment):
    * When a buy signal occurs on day t (detected using day t's close),
      invest $200 at the OPEN of day t+1 (the next trading day). This
      avoids look-ahead bias: the close of day t is only known after the
      market closes, so the earliest an order can be filled is the next
      day's open.
    * If available cash is less than $200, invest all remaining cash.
- Risk management (defined explicitly here, applied per trade / per lot):
    * TAKE_PROFIT   = +15% from the lot's entry price
    * STOP_LOSS     = -8%  from the lot's entry price
    * MAX_HOLD_DAYS = 10 trading days
  These three exit conditions are monitored every trading day using that
  day's CLOSING price (per the assignment hint: "use closing prices to
  compute the value of all invested positions"). Whichever condition is
  triggered first closes the lot at that day's closing price. If none of
  the three conditions trigger, the lot is simply marked to market daily
  at the closing price and stays open.
- Portfolio: a single shared cash pool starts at $1,000. Buy signals from
  either TQQQ or SQQQ draw from the same cash pool. Multiple lots (from
  repeated signals) can be open simultaneously per asset; each lot is
  tracked and risk-managed independently.
- Daily portfolio value = cash on hand + market value (at that day's close)
  of every currently open lot.

DATA
-----
Real daily OHLC data pulled from Yahoo Finance via yfinance for TQQQ and
SQQQ. The download window starts well before 2025-01-01 (roughly 30
calendar days, i.e. comfortably more than 9 trading days) so that the
9-day SMA is fully defined for the first trading day of 2025, and runs
through the end of 2025 (with a short buffer into January 2026 to safely
capture 2025-12-31 under yfinance's end-exclusive slicing).

OUTPUTS (written to ./outputs/)
--------------------------------
- tqqq_sqqq_price_data.csv        : raw + SMA-augmented price data
- signals_log.csv                 : every buy signal detected (asset, date, SMA values)
- trade_log.csv                   : every executed trade (entry + exit, P&L, exit reason)
- daily_portfolio_value.csv       : date-indexed portfolio value, cash, positions value
- daily_returns.csv                : daily simple returns of the portfolio
- monthly_returns.csv              : monthly aggregated returns of the portfolio
- selected_signal_ma_window.csv    : the 7-day (t-3 .. t+3) MA dataset for the selected signal (Q1/Q2)
- selected_signal_ma_plot.png      : line chart of SMA5 vs SMA9 for that window (Q1)
- portfolio_value_2025.png         : chart of daily portfolio value across 2025
- results_summary.json             : all seven headline report answers in one place
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless plotting backend, no GUI needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 0. CONFIGURATION
# ---------------------------------------------------------------------------

PROJECT_NAME = "Dual_Moving_Average_Crossover_Risk_Managed_Backtest_TQQQ_SQQQ"
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

TICKERS = ["TQQQ", "SQQQ"]

# Download window: extra buffer before Jan 1 2025 so the 9-day SMA is valid
# from the very first trading day of 2025, and a small buffer after year end.
DOWNLOAD_START = "2024-11-15"
DOWNLOAD_END = "2026-01-05"

YEAR_START = pd.Timestamp("2025-01-01")
YEAR_END = pd.Timestamp("2025-12-31")

SMA_SHORT = 5
SMA_LONG = 9

INITIAL_CASH = 1000.0
TRADE_SIZE = 200.0

# --- Risk management parameters (explicitly chosen and documented) ---
TAKE_PROFIT_PCT = 0.15    # +15% from entry price closes the lot for a gain
STOP_LOSS_PCT = -0.08     # -8% from entry price closes the lot for a loss
MAX_HOLD_DAYS = 10        # lot is force-closed after 10 trading days regardless of price

RANDOM_SEED = 42
N_BOOTSTRAP = 20000        # number of simulated months for the tail-probability estimate
TRADING_DAYS_PER_MONTH = 21

rng = np.random.default_rng(RANDOM_SEED)


# ---------------------------------------------------------------------------
# 1. DATA DOWNLOAD
# ---------------------------------------------------------------------------

def download_price_data(ticker: str) -> pd.DataFrame:
    """Download real daily OHLC data for a ticker from Yahoo Finance."""
    df = yf.download(
        ticker,
        start=DOWNLOAD_START,
        end=DOWNLOAD_END,
        auto_adjust=False,
        progress=False,
    )
    if df.empty:
        raise RuntimeError(f"No data downloaded for {ticker}. Check internet connection / ticker symbol.")

    # yfinance can return a MultiIndex column structure; flatten if needed.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"
    df.index = pd.to_datetime(df.index)
    return df


print(f"Downloading real daily OHLC data for {TICKERS} from Yahoo Finance...")
price_data = {t: download_price_data(t) for t in TICKERS}
for t in TICKERS:
    n = len(price_data[t])
    first = price_data[t].index.min().date()
    last = price_data[t].index.max().date()
    print(f"  {t}: {n} trading days downloaded, {first} to {last}")


# ---------------------------------------------------------------------------
# 2. SIGNAL CALCULATION (5-day / 9-day SMA crossover on closing prices)
# ---------------------------------------------------------------------------

def add_smas_and_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SMA5"] = df["Close"].rolling(window=SMA_SHORT).mean()
    df["SMA9"] = df["Close"].rolling(window=SMA_LONG).mean()

    # Buy signal: SMA5 crosses from at/below SMA9 to strictly above SMA9.
    prev_diff = (df["SMA5"] - df["SMA9"]).shift(1)
    curr_diff = df["SMA5"] - df["SMA9"]
    df["BuySignal"] = (prev_diff <= 0) & (curr_diff > 0)
    return df


for t in TICKERS:
    price_data[t] = add_smas_and_signals(price_data[t])

# Combined price/SMA dataset for record-keeping (Deliverable: outputs CSV)
combined_frames = []
for t in TICKERS:
    tmp = price_data[t].copy()
    tmp["Ticker"] = t
    combined_frames.append(tmp)
combined_df = pd.concat(combined_frames).reset_index()
combined_df.to_csv(OUT_DIR / "tqqq_sqqq_price_data.csv", index=False)

# Log of every buy signal (for both tickers), restricted to full backtest window
signal_rows = []
for t in TICKERS:
    df = price_data[t]
    sig_dates = df.index[df["BuySignal"]]
    for d in sig_dates:
        signal_rows.append({
            "Ticker": t,
            "SignalDate": d,
            "Close": df.loc[d, "Close"],
            "SMA5": df.loc[d, "SMA5"],
            "SMA9": df.loc[d, "SMA9"],
        })
signals_log = pd.DataFrame(signal_rows).sort_values(["SignalDate", "Ticker"]).reset_index(drop=True)
signals_log.to_csv(OUT_DIR / "signals_log.csv", index=False)
print(f"\nTotal buy signals detected (all history in download window): {len(signals_log)}")


# ---------------------------------------------------------------------------
# 3. TRADE SIMULATION
#    - $200 invested at NEXT day's OPEN after a signal (cash-limited)
#    - Risk management (TP / SL / Max Hold) checked daily on CLOSE
#    - Only signals occurring on/after the first trading day of 2025 are
#      tradable (2025 is the back-test year), matching the assignment scope.
# ---------------------------------------------------------------------------

class Lot:
    """A single open position resulting from one executed buy order."""
    __slots__ = ["ticker", "entry_date", "entry_price", "shares", "cost",
                 "exit_date", "exit_price", "exit_reason", "days_held"]

    def __init__(self, ticker, entry_date, entry_price, shares, cost):
        self.ticker = ticker
        self.entry_date = entry_date
        self.entry_price = entry_price
        self.shares = shares
        self.cost = cost
        self.exit_date = None
        self.exit_price = None
        self.exit_reason = None
        self.days_held = 0


# Build a unified, sorted trading calendar (union of both tickers' dates)
all_dates = sorted(set(price_data["TQQQ"].index) | set(price_data["SQQQ"].index))
all_dates = [d for d in all_dates if d >= YEAR_START and d <= YEAR_END]

# We also need the trading day immediately following the last 2025 date for
# "next day open" execution of a signal on the last day, plus the day before
# 2025-01-01 handled implicitly since SMAs are already warmed up.
full_calendar = sorted(set(price_data["TQQQ"].index) | set(price_data["SQQQ"].index))

def next_trading_day(d, calendar):
    idx = calendar.index(d)
    if idx + 1 < len(calendar):
        return calendar[idx + 1]
    return None

cash = INITIAL_CASH
open_lots = []
closed_lots = []

# Pending buy orders: list of (execution_date, ticker) generated the day a
# signal fires, to be filled at that execution_date's open.
pending_orders = []

daily_records = []

for d in all_dates:
    # --- (a) Fill any pending orders scheduled for today, at today's OPEN ---
    still_pending = []
    for exec_date, ticker in pending_orders:
        if exec_date == d:
            if d in price_data[ticker].index:
                open_price = price_data[ticker].loc[d, "Open"]
                invest_amount = min(TRADE_SIZE, cash)
                if invest_amount > 0 and open_price > 0:
                    shares = invest_amount / open_price
                    cash -= invest_amount
                    open_lots.append(Lot(ticker, d, open_price, shares, invest_amount))
            # if exec_date not in that ticker's calendar (holiday mismatch), drop it
        else:
            still_pending.append((exec_date, ticker))
    pending_orders = still_pending

    # --- (b) Risk management: check every OPEN lot against today's CLOSE ---
    still_open = []
    for lot in open_lots:
        if d not in price_data[lot.ticker].index:
            still_open.append(lot)
            continue
        close_px = price_data[lot.ticker].loc[d, "Close"]
        ret = (close_px / lot.entry_price) - 1.0
        lot.days_held += 1

        exit_reason = None
        if ret >= TAKE_PROFIT_PCT:
            exit_reason = "Take Profit"
        elif ret <= STOP_LOSS_PCT:
            exit_reason = "Stop Loss"
        elif lot.days_held >= MAX_HOLD_DAYS:
            exit_reason = "Max Holding Period"

        if exit_reason is not None:
            proceeds = lot.shares * close_px
            cash += proceeds
            lot.exit_date = d
            lot.exit_price = close_px
            lot.exit_reason = exit_reason
            closed_lots.append(lot)
        else:
            still_open.append(lot)
    open_lots = still_open

    # --- (c) Detect new signals on today's close; schedule next-day-open buy ---
    for t in TICKERS:
        if d in price_data[t].index and bool(price_data[t].loc[d, "BuySignal"]):
            nd = next_trading_day(d, full_calendar)
            if nd is not None:
                pending_orders.append((nd, t))

    # --- (d) Mark portfolio to market at today's close ---
    positions_value = 0.0
    for lot in open_lots:
        if d in price_data[lot.ticker].index:
            positions_value += lot.shares * price_data[lot.ticker].loc[d, "Close"]
        else:
            positions_value += lot.shares * lot.entry_price  # fallback, should not occur

    total_value = cash + positions_value
    daily_records.append({
        "Date": d,
        "Cash": cash,
        "PositionsValue": positions_value,
        "PortfolioValue": total_value,
        "OpenLots": len(open_lots),
    })

# Force-close any lots still open at the end of 2025 at the last available close,
# purely for reporting completeness (they remain "open" in the return series
# already, since daily portfolio value already marks them to market).
trade_log_rows = []
for lot in closed_lots + open_lots:
    trade_log_rows.append({
        "Ticker": lot.ticker,
        "EntryDate": lot.entry_date,
        "EntryPrice": lot.entry_price,
        "Shares": lot.shares,
        "Cost": lot.cost,
        "ExitDate": lot.exit_date,
        "ExitPrice": lot.exit_price,
        "ExitReason": lot.exit_reason if lot.exit_reason else "Open at 2025 year-end",
        "DaysHeld": lot.days_held,
        "PnL": (lot.exit_price - lot.entry_price) * lot.shares if lot.exit_price is not None
               else (price_data[lot.ticker]["Close"].loc[:YEAR_END].iloc[-1] - lot.entry_price) * lot.shares,
    })
trade_log = pd.DataFrame(trade_log_rows).sort_values("EntryDate").reset_index(drop=True)
trade_log.to_csv(OUT_DIR / "trade_log.csv", index=False)

daily_portfolio = pd.DataFrame(daily_records).set_index("Date")
daily_portfolio.to_csv(OUT_DIR / "daily_portfolio_value.csv")

print(f"\nTrades executed in 2025: {len(trade_log)}")
print(f"Portfolio value on {daily_portfolio.index.min().date()}: ${daily_portfolio['PortfolioValue'].iloc[0]:,.2f}")
print(f"Portfolio value on {daily_portfolio.index.max().date()}: ${daily_portfolio['PortfolioValue'].iloc[-1]:,.2f}")

assert (daily_portfolio["PortfolioValue"] >= 0).all(), "Sanity check failed: portfolio value went negative."
assert (daily_portfolio["Cash"] >= -1e-6).all(), "Sanity check failed: cash went negative."


# ---------------------------------------------------------------------------
# 4. QUESTIONS 1 and 2: Selected buy-signal MA window (chart + dataset)
# ---------------------------------------------------------------------------

# Choose a representative, clean signal instance: prefer a signal that (a)
# occurs well inside 2025 (not at the very start/end, so a full 3-before/
# 3-after window of real trading data exists) and (b) actually resulted in
# a trade being filled. We pick the first such TQQQ signal for clarity, since
# TQQQ is the primary long instrument in this pair.
candidate_signals = signals_log[
    (signals_log["SignalDate"] >= YEAR_START) &
    (signals_log["SignalDate"] <= YEAR_END) &
    (signals_log["Ticker"] == "TQQQ")
].reset_index(drop=True)

# Ensure a full +/-3 trading day window exists within the downloaded data
chosen_row = None
for _, row in candidate_signals.iterrows():
    tkr = row["Ticker"]
    idx_list = list(price_data[tkr].index)
    if row["SignalDate"] in idx_list:
        pos = idx_list.index(row["SignalDate"])
        if pos - 3 >= 0 and pos + 3 < len(idx_list):
            chosen_row = row
            chosen_pos = pos
            chosen_ticker = tkr
            break

if chosen_row is None:
    raise RuntimeError("No valid buy signal instance found with a full +/-3 day window.")

window_idx = list(price_data[chosen_ticker].index)[chosen_pos - 3: chosen_pos + 4]
selected_window = price_data[chosen_ticker].loc[window_idx, ["Close", "SMA5", "SMA9"]].copy()
selected_window["RelativeDay"] = range(-3, 4)
selected_window["SignalDate"] = chosen_row["SignalDate"].date()
selected_window["Ticker"] = chosen_ticker
selected_window.index.name = "Date"
selected_window.to_csv(OUT_DIR / "selected_signal_ma_window.csv")

print(f"\nSelected buy signal for Q1/Q2: {chosen_ticker} on {chosen_row['SignalDate'].date()}")
print(selected_window[["RelativeDay", "Close", "SMA5", "SMA9"]].to_string())

# --- Plot: SMA5 vs SMA9 across the 7-day window ---
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(selected_window["RelativeDay"], selected_window["SMA5"], marker="o",
        linewidth=2, label="5-day SMA", color="#1f77b4")
ax.plot(selected_window["RelativeDay"], selected_window["SMA9"], marker="s",
        linewidth=2, label="9-day SMA", color="#d62728")
ax.axvline(0, color="gray", linestyle="--", linewidth=1, label="Signal Day (t=0)")
ax.set_xlabel("Trading Days Relative to Signal (t=0)")
ax.set_ylabel("Moving Average Value ($)")
ax.set_title(f"{chosen_ticker}: SMA5 vs SMA9 Around Buy Signal on {chosen_row['SignalDate'].date()}")
ax.set_xticks(range(-3, 4))
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "selected_signal_ma_plot.png", dpi=150)
plt.close(fig)


# ---------------------------------------------------------------------------
# 5. QUESTION 3: Total return of the strategy during 2025
# ---------------------------------------------------------------------------

start_value = INITIAL_CASH  # portfolio starts at $1,000 on the first trading day of 2025
end_value = daily_portfolio["PortfolioValue"].iloc[-1]
total_return_2025 = (end_value / start_value) - 1.0


# ---------------------------------------------------------------------------
# 6. Daily and monthly returns of the portfolio
# ---------------------------------------------------------------------------

daily_returns = daily_portfolio["PortfolioValue"].pct_change().dropna()
daily_returns.name = "DailyReturn"
daily_returns.to_frame().to_csv(OUT_DIR / "daily_returns.csv")

# Monthly returns: compound daily returns within each calendar month using
# the last portfolio value of each month vs. the last value of the prior
# month (equivalently, the compounded product of daily returns in-month).
monthly_value = daily_portfolio["PortfolioValue"].resample("ME").last()
# Prepend the true starting value so the January return is computed correctly
monthly_value_full = pd.concat([
    pd.Series([INITIAL_CASH], index=[daily_portfolio.index[0] - pd.Timedelta(days=1)]),
    monthly_value
])
monthly_returns = monthly_value_full.pct_change().dropna()
monthly_returns.name = "MonthlyReturn"
monthly_returns.to_frame().to_csv(OUT_DIR / "monthly_returns.csv")


# ---------------------------------------------------------------------------
# 7. QUESTION 4: Monthly Sharpe ratio
#    Sharpe = (mean monthly return - monthly risk-free rate) / std(monthly returns)
#    Risk-free rate assumed 0% for simplicity (short-horizon, cash-drag-heavy
#    strategy; assignment does not specify a benchmark rate).
# ---------------------------------------------------------------------------

MONTHLY_RISK_FREE_RATE = 0.0
monthly_sharpe_ratio = (monthly_returns.mean() - MONTHLY_RISK_FREE_RATE) / monthly_returns.std(ddof=1)


# ---------------------------------------------------------------------------
# 8. QUESTION 5: Expected monthly return of the strategy
#    Estimated as the sample mean of the realized monthly returns in 2025.
# ---------------------------------------------------------------------------

expected_monthly_return = monthly_returns.mean()


# ---------------------------------------------------------------------------
# 9. QUESTION 6: Standard deviation of daily returns
# ---------------------------------------------------------------------------

daily_return_std = daily_returns.std(ddof=1)


# ---------------------------------------------------------------------------
# 10. QUESTION 7: Probability that the portfolio loses more than 10% in one month
#
# Method: Bootstrap resampling of the realized DAILY returns (block-free,
# i.i.d. resampling with replacement), compounded into simulated 21-trading
# -day months. This directly uses the empirical daily-return distribution
# generated by the strategy (fat tails, skew, and volatility clustering
# effects are partially preserved via the empirical resampling), rather than
# assuming daily returns are normally distributed. With only 12 realized
# monthly observations in 2025, fitting a distribution directly to monthly
# returns would be far too noisy; resampling the much larger daily-return
# sample (about 250 observations) into synthetic months gives a much more
# stable tail-probability estimate. We report this bootstrap estimate as the
# primary answer, and also report a parametric (normal) estimate fitted to
# the realized monthly returns as a cross-check.
# ---------------------------------------------------------------------------

daily_ret_array = daily_returns.values
bootstrap_monthly_returns = np.empty(N_BOOTSTRAP)
for i in range(N_BOOTSTRAP):
    sample = rng.choice(daily_ret_array, size=TRADING_DAYS_PER_MONTH, replace=True)
    bootstrap_monthly_returns[i] = np.prod(1.0 + sample) - 1.0

prob_loss_gt_10pct_bootstrap = float(np.mean(bootstrap_monthly_returns < -0.10))

# Cross-check: parametric normal fit to the realized monthly returns
mu_m, sigma_m = monthly_returns.mean(), monthly_returns.std(ddof=1)
prob_loss_gt_10pct_normal = float(stats.norm.cdf(-0.10, loc=mu_m, scale=sigma_m))

pd.Series(bootstrap_monthly_returns, name="SimulatedMonthlyReturn").to_csv(
    OUT_DIR / "bootstrap_monthly_returns.csv", index=False
)


# ---------------------------------------------------------------------------
# 11. Chart: full 2025 daily portfolio value
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(daily_portfolio.index, daily_portfolio["PortfolioValue"], color="#1f77b4", linewidth=1.5)
ax.axhline(INITIAL_CASH, color="gray", linestyle="--", linewidth=1, label="Initial Value ($1,000)")
ax.set_xlabel("Date")
ax.set_ylabel("Portfolio Value ($)")
ax.set_title("Daily Portfolio Value: TQQQ/SQQQ SMA(5,9) Crossover Strategy, 2025")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "portfolio_value_2025.png", dpi=150)
plt.close(fig)


# ---------------------------------------------------------------------------
# 12. SUMMARY OUTPUT
# ---------------------------------------------------------------------------

results_summary = {
    "project_name": PROJECT_NAME,
    "risk_management_parameters": {
        "take_profit_pct": TAKE_PROFIT_PCT,
        "stop_loss_pct": STOP_LOSS_PCT,
        "max_holding_period_trading_days": MAX_HOLD_DAYS,
    },
    "selected_signal_for_q1_q2": {
        "ticker": chosen_ticker,
        "signal_date": str(chosen_row["SignalDate"].date()),
    },
    "q3_total_return_2025_pct": round(total_return_2025 * 100, 4),
    "q4_monthly_sharpe_ratio": round(float(monthly_sharpe_ratio), 4),
    "q5_expected_monthly_return_pct": round(float(expected_monthly_return) * 100, 4),
    "q6_daily_return_std_pct": round(float(daily_return_std) * 100, 4),
    "q7_prob_monthly_loss_gt_10pct_bootstrap": round(prob_loss_gt_10pct_bootstrap, 4),
    "q7_prob_monthly_loss_gt_10pct_normal_crosscheck": round(prob_loss_gt_10pct_normal, 4),
    "n_buy_signals_2025": int(len(signals_log[(signals_log["SignalDate"] >= YEAR_START) & (signals_log["SignalDate"] <= YEAR_END)])),
    "n_trades_executed_2025": int(len(trade_log)),
    "starting_portfolio_value": start_value,
    "ending_portfolio_value_2025_12_31": round(float(end_value), 2),
    "monthly_returns_2025": {str(k.date()): round(float(v), 6) for k, v in monthly_returns.items()},
}

with open(OUT_DIR / "results_summary.json", "w") as f:
    json.dump(results_summary, f, indent=2)

print("\n" + "=" * 70)
print("FINAL REPORT ANSWERS")
print("=" * 70)
print(f"Take Profit:            +{TAKE_PROFIT_PCT * 100:.1f}%")
print(f"Stop Loss:               {STOP_LOSS_PCT * 100:.1f}%")
print(f"Max Holding Period:      {MAX_HOLD_DAYS} trading days")
print(f"Q3  Total return 2025:               {total_return_2025 * 100:.2f}%")
print(f"Q4  Monthly Sharpe ratio:             {monthly_sharpe_ratio:.4f}")
print(f"Q5  Expected monthly return:          {expected_monthly_return * 100:.2f}%")
print(f"Q6  Std dev of daily returns:         {daily_return_std * 100:.2f}%")
print(f"Q7  P(monthly loss > 10%) [bootstrap]: {prob_loss_gt_10pct_bootstrap:.4f}")
print(f"Q7  P(monthly loss > 10%) [normal xcheck]: {prob_loss_gt_10pct_normal:.4f}")
print("=" * 70)
print(f"\nAll outputs written to: {OUT_DIR}")
