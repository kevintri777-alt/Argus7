"""Daily Yahoo snapshot -> one feature row per ticker, in the ARGUS schema.

Yahoo only exposes the CURRENT option chain, so this appends one row per run
and accumulates a live dataset forward from today. Writes to data/live/.

IMPORTANT: Yahoo's own `impliedVolatility` field is unreliable (it returns
placeholder ~0.00001 when the US market is closed). So we IGNORE it and compute
implied vol ourselves from `lastPrice` with a Black-Scholes solver. That yields
real IVs at any time of day, any IP -- verified ~42% TSLA overnight vs Yahoo's
fake 3%. Works whenever you open your laptop.

Run: ./.venv/Scripts/python scripts/scrape_daily.py
"""
from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "live"
TICKERS = ["TSLA", "AAPL", "NVDA", "QQQ"]
H = 21
TRADING_DAYS = 252
MAX_DTE = 200            # only pull expiries we need for the 90-180d long-vol point
RFR = 0.04              # flat risk-free rate for the IV solve (features are relative)


def _bs_price(spot, strike, t, sigma, kind):
    if t <= 0 or sigma <= 0:
        return max(spot - strike, 0.0) if kind == "C" else max(strike - spot, 0.0)
    d1 = (np.log(spot / strike) + (RFR + 0.5 * sigma * sigma) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    if kind == "C":
        return spot * norm.cdf(d1) - strike * np.exp(-RFR * t) * norm.cdf(d2)
    return strike * np.exp(-RFR * t) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def implied_vol(price, spot, strike, t, kind):
    """Black-Scholes IV from a traded price. NaN if no arbitrage-free solution."""
    if price <= 0 or t <= 0:
        return np.nan
    intrinsic = max(spot - strike, 0.0) if kind == "C" else max(strike - spot, 0.0)
    if price <= intrinsic + 1e-6:          # price at/below intrinsic -> no IV
        return np.nan
    try:
        return float(brentq(lambda s: _bs_price(spot, strike, t, s, kind) - price,
                            1e-3, 5.0, xtol=1e-4))
    except Exception:
        return np.nan


def stock_features(hist: pd.DataFrame) -> dict:
    """Trailing realized vol + technicals from ~1y of daily bars."""
    s = hist.rename(columns=str.lower).copy()
    s["ret"] = np.log(s["close"] / s["close"].shift(1))
    for w in (5, 10, 21, 63):
        s[f"rv_{w}"] = s["ret"].rolling(w).std() * np.sqrt(TRADING_DAYS)
    s["mom_21"] = s["close"] / s["close"].shift(21) - 1
    delta = s["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    s["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    prev = s["close"].shift(1)
    tr = pd.concat([s["high"] - s["low"], (s["high"] - prev).abs(),
                    (s["low"] - prev).abs()], axis=1).max(axis=1)
    s["atr_14"] = tr.rolling(14).mean() / s["close"]
    last = s.iloc[-1]
    return {k: float(last[k]) for k in
            ["ret", "rv_5", "rv_10", "rv_21", "rv_63", "mom_21", "rsi_14", "atr_14"]} \
        | {"c": float(last["close"])}


def surface_features(tk: yf.Ticker, spot: float, today: date) -> dict:
    """Per-day vol-surface features. IV computed by us, not from Yahoo's field.

    Hardened for reliability: uses lastPrice, falling back to the bid/ask midpoint
    when there was no last trade; widens the moneyness (and, for ATM, the DTE) band
    until a valid IV is found, so an occasional thin overnight chain still yields a
    usable row instead of a NaN that gets dropped.
    """
    rows = []
    for exp in tk.options:
        dte = (pd.Timestamp(exp).date() - today).days
        if not (15 <= dte <= 55 or 80 <= dte <= 200):   # slightly wider than the bands
            continue
        try:
            ch = tk.option_chain(exp)
        except Exception:
            continue
        for side, frame in (("C", ch.calls), ("P", ch.puts)):
            f = frame[["strike", "lastPrice", "bid", "ask", "volume"]].copy()
            f["right"] = side
            f["dte"] = dte
            rows.append(f)
        time.sleep(0.3)
    if not rows:
        return {}
    df = pd.concat(rows, ignore_index=True)
    # robust price: last trade, else bid/ask midpoint when both sides quote
    mid = (df["bid"] + df["ask"]) / 2
    df["price"] = np.where(df["lastPrice"] > 0, df["lastPrice"],
                           np.where((df["bid"] > 0) & (df["ask"] > 0), mid, np.nan))
    df = df[df["price"] > 0].copy()
    if df.empty:
        return {}
    df["logm"] = np.log(df["strike"] / spot)

    def ivs_in(mask) -> list:
        sub = df[mask]
        out = [implied_vol(r.price, spot, r.strike, r.dte / 365, r.right)
               for r in sub.itertuples()]
        return [v for v in out if np.isfinite(v)]

    def atm(dte_lo, dte_hi) -> float:
        """ATM IV with progressive moneyness widening, then a DTE widening."""
        for lo, hi in ((dte_lo, dte_hi), (dte_lo - 5, dte_hi + 10)):
            near = df["dte"].between(lo, hi)
            for m in (0.05, 0.10, 0.15):
                v = ivs_in(near & (df["logm"].abs() < m))
                if v:
                    return float(np.median(v))
        return np.nan

    near = df["dte"].between(20, 45)
    atm_iv = atm(20, 45)
    atm_long = atm(90, 180)
    p = ivs_in(near & (df["right"] == "P") & df["logm"].between(-0.15, -0.05))
    c = ivs_in(near & (df["right"] == "C") & df["logm"].between(0.05, 0.15))
    otm_put = float(np.median(p)) if p else np.nan
    otm_call = float(np.median(c)) if c else np.nan
    put_vol = float(df.loc[df["right"] == "P", "volume"].fillna(0).sum())
    call_vol = float(df.loc[df["right"] == "C", "volume"].fillna(0).sum())
    return {
        "atm_iv": atm_iv,
        "iv_skew": otm_put - otm_call,
        "iv_term_slope": atm_long - atm_iv,
        "put_call_ratio": put_vol / call_vol if call_vol else np.nan,
    }


def recompute_derived(df: pd.DataFrame) -> pd.DataFrame:
    """iv_rank, vrp, and future labels over the whole accumulated series."""
    df = df.sort_values("date").reset_index(drop=True)
    df["iv_rank_252"] = (df["atm_iv"].rolling(252, min_periods=20)
                         .apply(lambda x: (x.iloc[-1] >= x).mean(), raw=False))
    df["vrp_now"] = df["atm_iv"] - df["rv_21"]
    ret = df["ret"].to_numpy()
    n = len(df)
    df["fwd_rv_21"] = [np.std(ret[i + 1:i + 1 + H]) * np.sqrt(TRADING_DAYS)
                       if i + 1 + H <= n else np.nan for i in range(n)]
    if df["fwd_rv_21"].notna().sum() >= 3:
        lo, hi = df["rv_21"].quantile([1 / 3, 2 / 3])
        df["fwd_regime"] = pd.cut(df["fwd_rv_21"], [-np.inf, lo, hi, np.inf],
                                  labels=["calm", "normal", "stressed"])
    else:
        df["fwd_regime"] = np.nan
    df["fwd_iv_21"] = df["atm_iv"].shift(-H)
    df["has_label"] = df["fwd_rv_21"].notna()
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()
    for sym in TICKERS:
        try:
            tk = yf.Ticker(sym)
            hist = tk.history(period="1y", auto_adjust=True)
            if len(hist) < 70:
                print(f"{sym}: not enough history, skipped")
                continue
            spot = float(hist["Close"].iloc[-1])
            row = {"date": pd.Timestamp(today)} | surface_features(tk, spot, today) \
                | stock_features(hist)
            # validation guard: reject implausibly low ATM IV (broken chain)
            if row.get("atm_iv") is None or not np.isfinite(row.get("atm_iv", np.nan)) \
                    or row["atm_iv"] < 0.05:
                print(f"{sym}: bad/low atm_iv ({row.get('atm_iv')}), skipped")
                continue

            path = OUT_DIR / f"{sym.lower()}_features.parquet"
            prev = pd.read_parquet(path) if path.exists() else pd.DataFrame()
            if len(prev) and (prev["date"].dt.date == today).any():
                print(f"{sym}: already have {today}, skipped")
                continue
            df = pd.concat([prev, pd.DataFrame([row])], ignore_index=True)
            df = recompute_derived(df)
            cols = ["date", "atm_iv", "iv_skew", "iv_term_slope", "put_call_ratio",
                    "iv_rank_252", "vrp_now", "ret", "rv_5", "rv_10", "rv_21", "rv_63",
                    "mom_21", "rsi_14", "atr_14", "fwd_rv_21", "fwd_regime", "fwd_iv_21",
                    "has_label", "c"]
            df.reindex(columns=cols).to_parquet(path, index=False)
            print(f"{sym}: +1 row ({today}) -> {len(df)} total | "
                  f"atm_iv={row['atm_iv']:.1%} skew={row['iv_skew']:+.3f} "
                  f"term={row['iv_term_slope']:+.3f}")
        except Exception as e:
            print(f"{sym}: FAILED - {e}")


if __name__ == "__main__":
    main()
