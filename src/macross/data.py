"""Downloads, caching and the daily panels.

Daily bars for TQQQ, SQQQ and QQQ come from Yahoo Finance with auto_adjust=False, as in the first version: the open,
high, low and close are adjusted for splits but not for dividends. The 3-month T-bill rate comes from FRED. Both are
cached in data/ (not in git) with the retrieval time, so a rerun uses the same numbers.
"""
from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from .config import ROOT

DATA = ROOT / "data"
FIELDS = ("Open", "High", "Low", "Close")


def _stamp(meta_path, source: str) -> None:
    meta_path.write_text(json.dumps({"source": source, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                    indent=1), encoding="utf-8")


def yahoo_daily(cfg: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    """{"Open": dates x tickers, "High": ..., "Low": ..., "Close": ...} over the download window, cached in data/."""
    d = cfg["data"]
    path, meta_path = DATA / "yahoo_ohlc.csv", DATA / "yahoo_ohlc.json"
    tickers = list(d["tickers"]) + [d["benchmark"]]
    if d.get("refresh") or not path.exists():
        import yfinance as yf
        raw = yf.download(tickers, start=d["download_start"], end=d["download_end"], interval="1d", auto_adjust=False,
                          progress=False)
        long = pd.concat({f: raw[f][tickers] for f in FIELDS}, axis=1)
        DATA.mkdir(parents=True, exist_ok=True)
        long.to_csv(path)
        _stamp(meta_path, d["source_prices"])
    long = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
    return {f: long[f][tickers] for f in FIELDS}, json.loads(meta_path.read_text(encoding="utf-8"))


def fred_daily(cfg: dict) -> tuple[pd.Series, dict]:
    """FRED's daily 3-month T-bill rate in percent a year, cached in data/."""
    d = cfg["data"]
    path, meta_path = DATA / f"fred_{d['fred_rate']}.csv", DATA / f"fred_{d['fred_rate']}.json"
    if d.get("refresh") or not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(d["fred_url"] + d["fred_rate"], headers={"User-Agent": "python-urllib (course project)"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
        _stamp(meta_path, f"FRED series {d['fred_rate']}")
    s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce"), json.loads(meta_path.read_text(encoding="utf-8"))


def first_version_prices(root) -> dict[str, pd.DataFrame]:
    """The prices my first version downloaded and saved, in the same {field: dates x tickers} shape."""
    raw = pd.read_csv(root / "original_python" / "outputs" / "tqqq_sqqq_price_data.csv", parse_dates=["Date"])
    return {f: raw.pivot(index="Date", columns="Ticker", values=f)[["TQQQ", "SQQQ"]] for f in FIELDS}


def profile(px: dict[str, pd.DataFrame], tickers: list[str]) -> dict:
    c = px["Close"][tickers]
    first_valid = {t: str(c[t].first_valid_index().date()) for t in tickers}
    c = c.loc[max(first_valid.values()):]
    return {"n_days": int(len(c)), "first_day": str(c.index[0].date()), "last_day": str(c.index[-1].date()),
            "n_missing": int(c.isna().sum().sum()), "first_valid": first_valid,
            "n_high_below_low": int(sum((px["High"][t] < px["Low"][t]).sum() for t in tickers)),
            "n_close_outside_range": int(sum(((px["Close"][t] > px["High"][t] + 1e-9) | (px["Close"][t] < px["Low"][t] - 1e-9)).sum()
                                             for t in tickers))}
