import json
import math
import random
import time
from datetime import datetime, time as dt_time
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

SIGNAL_TICKER = "SPY"
RISK_ON_ETF = "SPY"
RISK_OFF_ETF = "BOXX"
START_DATE = "2021-01-01"  # Guarantees >1 year of SPY warmup prior to BOXX inception (Dec 2022)

BUY_THRESHOLD = 0.04    # +4% above 200 DMA -> switch to Risk-On (SPY)
SELL_THRESHOLD = -0.03  # -3% below 200 DMA -> switch to Risk-Off (BOXX)

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")


def normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize DatetimeIndex to timezone-naive midnight dates in US/Eastern trading calendar.
    Guards against UTC-midnight daily bars shifting backward by 1 day on tz conversion.
    """
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        tz_name = str(idx.tz)
        if tz_name in ("UTC", "Etc/UTC", "UTC+00:00") and (idx.hour == 0).all():
            idx = idx.tz_localize(None)
        else:
            idx = idx.tz_convert(NY_TZ).tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def _extract_raw_adj(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = normalize_index(df)

    if "Close" not in df.columns:
        raise ValueError(f"Missing 'Close' column for {ticker}")

    out = pd.DataFrame(index=df.index)
    out["raw"] = pd.to_numeric(df["Close"], errors="coerce")
    if "Adj Close" in df.columns:
        out["adj"] = pd.to_numeric(df["Adj Close"], errors="coerce")
    else:
        out["adj"] = out["raw"]

    out = out.dropna(subset=["raw"])
    out["adj"] = out["adj"].fillna(out["raw"])
    return out


def _fetch_live_intraday_price(ticker: str, now_ny: datetime) -> Optional[float]:
    """
    During US regular trading hours (Mon-Fri 09:31-16:15 ET), fetch the latest 1-minute bar
    only if Yahoo actually has bars dated today (prevents fabricating bars on market holidays).
    """
    if not (now_ny.weekday() < 5 and dt_time(9, 31) <= now_ny.time() <= dt_time(16, 15)):
        return None
    try:
        intraday = yf.Ticker(ticker).history(period="1d", interval="1m", prepost=False)
        if intraday is None or intraday.empty or "Close" not in intraday.columns:
            return None
        closes = pd.to_numeric(intraday["Close"], errors="coerce").dropna()
        if closes.empty:
            return None
        last_ts = pd.Timestamp(closes.index[-1])
        if last_ts.tzinfo is not None:
            last_ts = last_ts.tz_convert(NY_TZ)
        if last_ts.date() != now_ny.date():
            return None
        val = float(closes.iloc[-1])
        return val if math.isfinite(val) and val > 0 else None
    except Exception as exc:
        print(f"Info: 1m intraday check skipped for {ticker} ({exc})")
        return None


def download_ticker(ticker: str, retries: int = 4, patch_intraday: bool = True) -> pd.DataFrame:
    """
    Download daily Close (unadjusted for dividends) and Adj Close (total return),
    overlaying both a 5-day tail and a 1-day tail (working around the yfinance 1.9.0
    period>1d NaN latest-bar bug), plus an optional regular-session 1m live patch.
    """
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            # Layer 1: Full daily history (repair=False avoids repair side-effects on US ETFs)
            df = yf.download(
                ticker,
                start=START_DATE,
                interval="1d",
                auto_adjust=False,
                actions=False,
                multi_level_index=False,
                progress=False,
                threads=False,
                repair=False,
            )
            if df is None or df.empty:
                raise ValueError(f"Empty history returned for {ticker}")

            out = _extract_raw_adj(df, ticker)

            # Layer 2a: 5-day tail fetch
            tail5 = yf.download(
                ticker,
                period="5d",
                interval="1d",
                auto_adjust=False,
                actions=False,
                multi_level_index=False,
                progress=False,
                threads=False,
                repair=False,
            )
            if tail5 is not None and not tail5.empty:
                tail5_out = _extract_raw_adj(tail5, ticker)
                if not tail5_out.empty:
                    out = pd.concat([out, tail5_out])
                    out = out[~out.index.duplicated(keep="last")].sort_index()

            # Layer 2b: 1-day tail fetch (specifically works around yfinance 1.9.0 bug where
            # period > 1d returns NaN OHLC for the newest bar while period="1d" succeeds)
            try:
                tail1 = yf.Ticker(ticker).history(
                    period="1d",
                    interval="1d",
                    auto_adjust=False,
                    actions=False,
                    repair=False,
                )
                if tail1 is not None and not tail1.empty:
                    tail1_out = _extract_raw_adj(tail1, ticker)
                    if not tail1_out.empty:
                        out = pd.concat([out, tail1_out])
                        out = out[~out.index.duplicated(keep="last")].sort_index()
            except Exception as exc:
                print(f"Info: 1d tail check skipped for {ticker} ({exc})")

            # Layer 3: During regular US session, update/insert today's bar using live 1m close
            if patch_intraday:
                now_ny = datetime.now(NY_TZ)
                live_px = _fetch_live_intraday_price(ticker, now_ny)
                if live_px is not None:
                    today_ts = pd.Timestamp(now_ny.date())
                    out.loc[today_ts, "raw"] = live_px
                    out.loc[today_ts, "adj"] = live_px
                    out = out.sort_index()

            if not out.empty:
                return out
        except Exception as exc:
            last_err = exc

        if attempt < retries:
            sleep_s = (attempt * 3.0) + random.uniform(1.0, 2.5)
            time.sleep(sleep_s)

    raise RuntimeError(f"Failed to download data for {ticker}: {last_err}")


def safe_download_optional(ticker: str) -> Optional[pd.DataFrame]:
    try:
        return download_ticker(ticker, retries=3, patch_intraday=False)
    except Exception as exc:
        print(f"Warning: optional overlay {ticker} unavailable ({exc}); continuing without it.")
        return None


def safe_float(val: object, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def safe_round(val: object, decimals: int = 2) -> Optional[float]:
    try:
        f = float(val)
        return round(f, decimals) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def calc_max_drawdown_pct(equity: pd.Series) -> float:
    running_max = equity.cummax()
    dd = (equity / running_max) - 1.0
    return round(safe_float(dd.min() * 100.0), 2)


def calc_cagr_pct(equity: pd.Series) -> float:
    days = (equity.index[-1] - equity.index[0]).days
    start_val = safe_float(equity.iloc[0])
    end_val = safe_float(equity.iloc[-1])
    if days <= 0 or start_val <= 0 or end_val <= 0:
        return 0.0
    total_mult = end_val / start_val
    return round(((total_mult ** (365.25 / days)) - 1.0) * 100.0, 2)


def series_to_clean_list(series: pd.Series, decimals: int = 2) -> list:
    return [safe_round(v, decimals) for v in series]


def main() -> None:
    print(f"Running fetch_data.py with yfinance {yf.__version__}")

    # Required core tickers
    spy_df = download_ticker(SIGNAL_TICKER, patch_intraday=True)
    time.sleep(1.0)
    boxx_df = download_ticker(RISK_OFF_ETF, patch_intraday=True)
    time.sleep(1.0)

    # Optional overlay tickers (gracefully degrade if Yahoo hiccups)
    ndx_df = safe_download_optional("^NDX")
    time.sleep(1.0)
    tqqq_df = safe_download_optional("TQQQ")

    # Build master frame on SPY trading calendar
    df = pd.DataFrame(index=spy_df.index)
    df["spy_raw"] = spy_df["raw"]
    df["spy_adj"] = spy_df["adj"]
    df["dma200"] = df["spy_raw"].rolling(window=200, min_periods=200).mean()
    df["dma200_adj"] = df["spy_adj"].rolling(window=200, min_periods=200).mean()
    df["buy_band"] = df["dma200"] * (1.0 + BUY_THRESHOLD)
    df["sell_band"] = df["dma200"] * (1.0 + SELL_THRESHOLD)
    df["pct_vs_dma"] = (df["spy_raw"] / df["dma200"]) - 1.0

    # Align BOXX and forward-fill only after its first valid trading date
    first_boxx_date = boxx_df.index.min()
    last_boxx_date = boxx_df.index.max()
    df["boxx_raw"] = boxx_df["raw"].reindex(df.index)
    df["boxx_adj"] = boxx_df["adj"].reindex(df.index)
    after_boxx = df.index >= first_boxx_date
    df.loc[after_boxx, "boxx_raw"] = df.loc[after_boxx, "boxx_raw"].ffill()
    df.loc[after_boxx, "boxx_adj"] = df.loc[after_boxx, "boxx_adj"].ffill()

    if ndx_df is not None:
        df["ndx_raw"] = ndx_df["raw"].reindex(df.index).ffill()
        df["ndx_adj"] = ndx_df["adj"].reindex(df.index).ffill()
    if tqqq_df is not None:
        df["tqqq_raw"] = tqqq_df["raw"].reindex(df.index).ffill()
        df["tqqq_adj"] = tqqq_df["adj"].reindex(df.index).ffill()

    # Keep rows once 200 DMA is valid
    valid = df.dropna(subset=["dma200"]).copy()
    if len(valid) < 2:
        raise RuntimeError("Insufficient SPY history to compute 200-day moving average.")

    # Hysteresis state machine (evaluated at daily close, executed next trading day)
    regimes_at_close = []
    current_regime = (
        RISK_ON_ETF if valid["spy_raw"].iloc[0] >= valid["dma200"].iloc[0] else RISK_OFF_ETF
    )

    for pct in valid["pct_vs_dma"]:
        if current_regime == RISK_OFF_ETF and pct >= BUY_THRESHOLD:
            current_regime = RISK_ON_ETF
        elif current_regime == RISK_ON_ETF and pct <= SELL_THRESHOLD:
            current_regime = RISK_OFF_ETF
        regimes_at_close.append(current_regime)

    valid["regime_at_close"] = regimes_at_close
    valid["held_today"] = valid["regime_at_close"].shift(1).fillna(valid["regime_at_close"])

    # Market session status in New York time
    now_ny = datetime.now(NY_TZ)
    now_utc = datetime.now(UTC_TZ)
    latest_ts = valid.index[-1]
    latest_date_str = latest_ts.strftime("%Y-%m-%d")
    today_ny_str = now_ny.strftime("%Y-%m-%d")

    boxx_is_stale = bool(last_boxx_date < latest_ts)
    if boxx_is_stale:
        print(
            f"Warning: BOXX latest bar ({last_boxx_date.strftime('%Y-%m-%d')}) "
            f"lags SPY ({latest_date_str}); forward-filled latest BOXX value."
        )

    is_weekday = now_ny.weekday() < 5
    is_intraday = (
        latest_date_str == today_ny_str
        and is_weekday
        and (dt_time(9, 30) <= now_ny.time() < dt_time(16, 15))
    )
    market_status = (
        "Market Open (Intraday)" if is_intraday else "Market Closed (Confirmed Close)"
    )

    # Current snapshot metrics
    latest = valid.iloc[-1]
    prev = valid.iloc[-2]

    signal_price = safe_float(latest["spy_raw"])
    prev_signal_price = safe_float(prev["spy_raw"], signal_price)
    signal_chg_pct = ((signal_price / prev_signal_price) - 1.0) * 100.0 if prev_signal_price > 0 else 0.0
    dma200_val = safe_float(latest["dma200"])
    dma200_adj_val = safe_float(latest["dma200_adj"])
    pct_vs_dma_val = safe_float(latest["pct_vs_dma"]) * 100.0
    buy_lvl = safe_float(latest["buy_band"])
    sell_lvl = safe_float(latest["sell_band"])

    held_today = str(latest["held_today"])
    target_next_day = str(latest["regime_at_close"])
    switch_triggered = held_today != target_next_day

    # Distance expressed as $ and % move needed from current SPY price to reach the next flip trigger
    if target_next_day == RISK_ON_ETF:
        next_trigger_type = "Sell Trigger (-3%)"
        next_trigger_price = sell_lvl
        distance_pts = signal_price - sell_lvl
        distance_pct = ((signal_price - sell_lvl) / signal_price) * 100.0 if signal_price > 0 else 0.0
    else:
        next_trigger_type = "Buy Trigger (+4%)"
        next_trigger_price = buy_lvl
        distance_pts = buy_lvl - signal_price
        distance_pct = ((buy_lvl - signal_price) / signal_price) * 100.0 if signal_price > 0 else 0.0

    boxx_latest = safe_float(latest["boxx_raw"])
    boxx_prev = safe_float(prev["boxx_raw"], boxx_latest)
    boxx_chg_pct = ((boxx_latest / boxx_prev) - 1.0) * 100.0 if boxx_prev > 0 else 0.0

    # Backtest since BOXX inception (total return)
    bt = valid.dropna(subset=["boxx_adj"]).copy()
    if len(bt) < 2:
        raise RuntimeError("Insufficient aligned BOXX/SPY history to compute backtest performance.")

    bt["spy_ret"] = bt["spy_adj"].pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0)
    bt["boxx_ret"] = bt["boxx_adj"].pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0)
    bt["strat_ret"] = np.where(bt["held_today"] == RISK_ON_ETF, bt["spy_ret"], bt["boxx_ret"])

    bt["strat_equity"] = 10000.0 * (1.0 + bt["strat_ret"]).cumprod()
    bt["etf_equity"] = 10000.0 * (1.0 + bt["spy_ret"]).cumprod()
    bt["boxx_equity"] = 10000.0 * (1.0 + bt["boxx_ret"]).cumprod()

    has_ndx = "ndx_adj" in bt.columns and bt["ndx_adj"].notna().sum() >= 2
    if has_ndx:
        bt["ndx_ret"] = bt["ndx_adj"].pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0)
        bt["ndx_equity"] = 10000.0 * (1.0 + bt["ndx_ret"]).cumprod()

    has_tqqq = "tqqq_adj" in bt.columns and bt["tqqq_adj"].notna().sum() >= 2
    if has_tqqq:
        bt["tqqq_ret"] = bt["tqqq_adj"].pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0)
        bt["tqqq_equity"] = 10000.0 * (1.0 + bt["tqqq_ret"]).cumprod()
        bt["strat_tqqq_ret"] = np.where(
            bt["held_today"] == RISK_ON_ETF, bt["tqqq_ret"], bt["boxx_ret"]
        )
        bt["strat_tqqq_equity"] = 10000.0 * (1.0 + bt["strat_tqqq_ret"]).cumprod()

    # Historical regime transition log (newest first)
    transitions = []
    dates_list = [d.strftime("%Y-%m-%d") for d in valid.index]
    for i in range(1, len(valid)):
        prev_reg = valid["regime_at_close"].iloc[i - 1]
        curr_reg = valid["regime_at_close"].iloc[i]
        if curr_reg != prev_reg:
            exec_date = dates_list[i + 1] if i + 1 < len(dates_list) else "Next Trading Day"
            is_last_bar = i == (len(valid) - 1)
            action = (
                f"BUY {RISK_ON_ETF} (Sell {RISK_OFF_ETF})"
                if curr_reg == RISK_ON_ETF
                else f"SELL {RISK_ON_ETF} → BUY {RISK_OFF_ETF}"
            )
            transitions.append(
                {
                    "signal_date": dates_list[i],
                    "execution_date": exec_date,
                    "to_asset": curr_reg,
                    "action": action,
                    "signal_close": safe_round(valid["spy_raw"].iloc[i]),
                    "dma200": safe_round(valid["dma200"].iloc[i]),
                    "pct_vs_dma": safe_round(safe_float(valid["pct_vs_dma"].iloc[i]) * 100.0),
                    "status": "Pending Close" if (is_last_bar and is_intraday) else "Confirmed",
                }
            )
    transitions.reverse()

    performance = {
        "start_date": bt.index[0].strftime("%Y-%m-%d"),
        "end_date": bt.index[-1].strftime("%Y-%m-%d"),
        "dates": [d.strftime("%Y-%m-%d") for d in bt.index],
        "strat_equity": series_to_clean_list(bt["strat_equity"]),
        "etf_equity": series_to_clean_list(bt["etf_equity"]),
        "boxx_equity": series_to_clean_list(bt["boxx_equity"]),
        "ndx_equity": series_to_clean_list(bt["ndx_equity"]) if has_ndx else None,
        "tqqq_equity": series_to_clean_list(bt["tqqq_equity"]) if has_tqqq else None,
        "strat_tqqq_equity": series_to_clean_list(bt["strat_tqqq_equity"]) if has_tqqq else None,
        "strat_total_return_pct": round((safe_float(bt["strat_equity"].iloc[-1]) / 10000.0 - 1.0) * 100.0, 2),
        "etf_total_return_pct": round((safe_float(bt["etf_equity"].iloc[-1]) / 10000.0 - 1.0) * 100.0, 2),
        "strat_cagr_pct": calc_cagr_pct(bt["strat_equity"]),
        "etf_cagr_pct": calc_cagr_pct(bt["etf_equity"]),
        "strat_max_dd_pct": calc_max_drawdown_pct(bt["strat_equity"]),
        "etf_max_dd_pct": calc_max_drawdown_pct(bt["etf_equity"]),
        "ndx_total_return_pct": round((safe_float(bt["ndx_equity"].iloc[-1]) / 10000.0 - 1.0) * 100.0, 2) if has_ndx else None,
        "ndx_max_dd_pct": calc_max_drawdown_pct(bt["ndx_equity"]) if has_ndx else None,
        "tqqq_total_return_pct": round((safe_float(bt["tqqq_equity"].iloc[-1]) / 10000.0 - 1.0) * 100.0, 2) if has_tqqq else None,
        "tqqq_max_dd_pct": calc_max_drawdown_pct(bt["tqqq_equity"]) if has_tqqq else None,
        "strat_tqqq_total_return_pct": round((safe_float(bt["strat_tqqq_equity"].iloc[-1]) / 10000.0 - 1.0) * 100.0, 2) if has_tqqq else None,
        "strat_tqqq_max_dd_pct": calc_max_drawdown_pct(bt["strat_tqqq_equity"]) if has_tqqq else None,
    }

    payload = {
        "meta": {
            "signal_ticker": SIGNAL_TICKER,
            "risk_on_etf": RISK_ON_ETF,
            "risk_off_etf": RISK_OFF_ETF,
            "latest_bar_date": latest_date_str,
            "updated_ny": now_ny.strftime("%Y-%m-%d %I:%M %p ET"),
            "updated_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
            "updated_utc_iso": now_utc.isoformat(),
            "market_status": market_status,
            "is_intraday": is_intraday,
            "boxx_is_stale": boxx_is_stale,
        },
        "current": {
            "held_today": held_today,
            "target_next_day": target_next_day,
            "switch_triggered": switch_triggered,
            "signal_price": round(signal_price, 2),
            "signal_chg_pct": round(signal_chg_pct, 2),
            "dma200": round(dma200_val, 2),
            "dma200_adj": round(dma200_adj_val, 2),
            "pct_vs_dma": round(pct_vs_dma_val, 2),
            "buy_level": round(buy_lvl, 2),
            "sell_level": round(sell_lvl, 2),
            "next_trigger_type": next_trigger_type,
            "next_trigger_price": round(next_trigger_price, 2),
            "distance_pts": round(distance_pts, 2),
            "distance_pct": round(distance_pct, 2),
            "etf_price": round(signal_price, 2),
            "etf_chg_pct": round(signal_chg_pct, 2),
            "boxx_price": round(boxx_latest, 2),
            "boxx_chg_pct": round(boxx_chg_pct, 2),
        },
        "price_series": {
            "dates": dates_list,
            "spy": series_to_clean_list(valid["spy_raw"]),
            "dma200": series_to_clean_list(valid["dma200"]),
            "buy_band": series_to_clean_list(valid["buy_band"]),
            "sell_band": series_to_clean_list(valid["sell_band"]),
            "ndx": series_to_clean_list(valid["ndx_raw"]) if "ndx_raw" in valid.columns else None,
            "tqqq": series_to_clean_list(valid["tqqq_raw"]) if "tqqq_raw" in valid.columns else None,
        },
        "performance": performance,
        "transitions": transitions,
    }

    serialized = json.dumps(payload, indent=2, allow_nan=False)
    for out_dir in (Path("data"), Path("dist/data")):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "strat43.json").write_text(serialized, encoding="utf-8")

    # Verbose tail verification in Actions logs
    print("Last 5 SPY bars:")
    print(valid[["spy_raw", "spy_adj", "dma200", "dma200_adj", "pct_vs_dma"]].tail(5).to_string())
    print(
        f"Updated strat43.json ({latest_date_str}): SPY=${signal_price:.2f}, "
        f"200 DMA (unadj)=${dma200_val:.2f} / (adj)=${dma200_adj_val:.2f} "
        f"({pct_vs_dma_val:+.2f}%), Held={held_today}, Target={target_next_day}"
    )


if __name__ == "__main__":
    main()
