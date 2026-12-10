import json
import time
from datetime import datetime, time as dt_time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

SIGNAL_TICKER = "SPY"
RISK_ON_ETF = "SPY"
RISK_OFF_ETF = "BOXX"
LOOKBACK_PERIOD = "5y"  # Provides >1 year of SPY history prior to BOXX inception (Dec 2022) for 200 DMA warmup

BUY_THRESHOLD = 0.04    # +4% above 200 DMA -> switch to Risk-On (SPY)
SELL_THRESHOLD = -0.03  # -3% below 200 DMA -> switch to Risk-Off (BOXX)


def download_series(ticker: str, auto_adjust: bool, retries: int = 3) -> pd.DataFrame:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                ticker,
                period=LOOKBACK_PERIOD,
                interval="1d",
                auto_adjust=auto_adjust,
                multi_level_index=False,
                progress=False,
            )
            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df[~df.index.duplicated(keep="last")].sort_index()
                return df[["Close"]].dropna()
        except Exception as exc:
            last_err = exc
        if attempt < retries:
            time.sleep(attempt * 3)
    raise RuntimeError(f"Failed to download data for {ticker}: {last_err}")


def calc_max_drawdown_pct(equity: pd.Series) -> float:
    running_max = equity.cummax()
    dd = (equity / running_max) - 1.0
    return round(float(dd.min() * 100.0), 2)


def calc_cagr_pct(equity: pd.Series) -> float:
    days = (equity.index[-1] - equity.index[0]).days
    if days <= 0:
        return 0.0
    total_mult = float(equity.iloc[-1] / equity.iloc[0])
    return round(((total_mult ** (365.25 / days)) - 1.0) * 100.0, 2)


def series_to_clean_list(series: pd.Series, decimals: int = 2) -> list:
    return [None if pd.isna(v) else round(float(v), decimals) for v in series]


def main() -> None:
    # Unadjusted prices for real-world chart levels & 200 DMA signal triggers
    spy_raw = download_series(SIGNAL_TICKER, auto_adjust=False)["Close"].rename("spy_raw")
    boxx_raw = download_series(RISK_OFF_ETF, auto_adjust=False)["Close"].rename("boxx_raw")

    # Dividend/distribution-adjusted prices for accurate total-return backtesting
    spy_adj = download_series(RISK_ON_ETF, auto_adjust=True)["Close"].rename("spy_adj")
    boxx_adj = download_series(RISK_OFF_ETF, auto_adjust=True)["Close"].rename("boxx_adj")
    ndx_adj = download_series("^NDX", auto_adjust=True)["Close"].rename("ndx_adj")
    tqqq_adj = download_series("TQQQ", auto_adjust=True)["Close"].rename("tqqq_adj")

    # Build master frame on SPY trading calendar
    df = pd.DataFrame(index=spy_raw.index)
    df["spy_raw"] = spy_raw
    df["dma200"] = df["spy_raw"].rolling(window=200, min_periods=200).mean()
    df["buy_band"] = df["dma200"] * (1.0 + BUY_THRESHOLD)
    df["sell_band"] = df["dma200"] * (1.0 + SELL_THRESHOLD)
    df["pct_vs_dma"] = (df["spy_raw"] / df["dma200"]) - 1.0

    df["boxx_raw"] = boxx_raw.reindex(df.index).ffill()
    df["spy_adj"] = spy_adj.reindex(df.index).ffill()
    df["boxx_adj"] = boxx_adj.reindex(df.index)
    df["ndx_adj"] = ndx_adj.reindex(df.index).ffill()
    df["tqqq_adj"] = tqqq_adj.reindex(df.index).ffill()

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
    # Position held during day t is determined by day t-1's close signal
    valid["held_today"] = valid["regime_at_close"].shift(1).fillna(valid["regime_at_close"])

    # Market session status in New York time
    ny_tz = ZoneInfo("America/New_York")
    now_ny = datetime.now(ny_tz)
    latest_ts = valid.index[-1]
    latest_date_str = latest_ts.strftime("%Y-%m-%d")
    today_ny_str = now_ny.strftime("%Y-%m-%d")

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

    signal_price = float(latest["spy_raw"])
    signal_chg_pct = ((signal_price / float(prev["spy_raw"])) - 1.0) * 100.0
    dma200_val = float(latest["dma200"])
    pct_vs_dma_val = float(latest["pct_vs_dma"]) * 100.0
    buy_lvl = float(latest["buy_band"])
    sell_lvl = float(latest["sell_band"])

    held_today = str(latest["held_today"])
    target_next_day = str(latest["regime_at_close"])
    switch_triggered = held_today != target_next_day

    if target_next_day == RISK_ON_ETF:
        next_trigger_type = "Sell Trigger (-3%)"
        next_trigger_price = sell_lvl
        distance_pts = signal_price - sell_lvl
        distance_pct = ((signal_price / sell_lvl) - 1.0) * 100.0
    else:
        next_trigger_type = "Buy Trigger (+4%)"
        next_trigger_price = buy_lvl
        distance_pts = buy_lvl - signal_price
        distance_pct = ((buy_lvl / signal_price) - 1.0) * 100.0

    boxx_latest = float(latest["boxx_raw"])
    boxx_prev = float(prev["boxx_raw"])
    boxx_chg_pct = ((boxx_latest / boxx_prev) - 1.0) * 100.0 if pd.notna(boxx_prev) else 0.0

    # Backtest since BOXX inception (total return)
    bt = valid.dropna(subset=["boxx_adj"]).copy()
    bt["spy_ret"] = bt["spy_adj"].pct_change().fillna(0.0)
    bt["boxx_ret"] = bt["boxx_adj"].pct_change().fillna(0.0)
    bt["ndx_ret"] = bt["ndx_adj"].pct_change().fillna(0.0)
    bt["tqqq_ret"] = bt["tqqq_adj"].pct_change().fillna(0.0)

    bt["strat_ret"] = np.where(bt["held_today"] == RISK_ON_ETF, bt["spy_ret"], bt["boxx_ret"])
    bt["strat_tqqq_ret"] = np.where(
        bt["held_today"] == RISK_ON_ETF, bt["tqqq_ret"], bt["boxx_ret"]
    )

    bt["strat_equity"] = 10000.0 * (1.0 + bt["strat_ret"]).cumprod()
    bt["etf_equity"] = 10000.0 * (1.0 + bt["spy_ret"]).cumprod()
    bt["boxx_equity"] = 10000.0 * (1.0 + bt["boxx_ret"]).cumprod()
    bt["ndx_equity"] = 10000.0 * (1.0 + bt["ndx_ret"]).cumprod()
    bt["tqqq_equity"] = 10000.0 * (1.0 + bt["tqqq_ret"]).cumprod()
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
                    "signal_close": round(float(valid["spy_raw"].iloc[i]), 2),
                    "dma200": round(float(valid["dma200"].iloc[i]), 2),
                    "pct_vs_dma": round(float(valid["pct_vs_dma"].iloc[i]) * 100.0, 2),
                    "status": "Pending Close" if (is_last_bar and is_intraday) else "Confirmed",
                }
            )
    transitions.reverse()

    payload = {
        "meta": {
            "signal_ticker": SIGNAL_TICKER,
            "risk_on_etf": RISK_ON_ETF,
            "risk_off_etf": RISK_OFF_ETF,
            "latest_bar_date": latest_date_str,
            "updated_ny": now_ny.strftime("%Y-%m-%d %I:%M %p ET"),
            "market_status": market_status,
            "is_intraday": is_intraday,
        },
        "current": {
            "held_today": held_today,
            "target_next_day": target_next_day,
            "switch_triggered": switch_triggered,
            "signal_price": round(signal_price, 2),
            "signal_chg_pct": round(signal_chg_pct, 2),
            "dma200": round(dma200_val, 2),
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
            "ndx": series_to_clean_list(valid["ndx_adj"]),
            "tqqq": series_to_clean_list(valid["tqqq_adj"]),
        },
        "performance": {
            "start_date": bt.index[0].strftime("%Y-%m-%d"),
            "end_date": bt.index[-1].strftime("%Y-%m-%d"),
            "dates": [d.strftime("%Y-%m-%d") for d in bt.index],
            "strat_equity": series_to_clean_list(bt["strat_equity"]),
            "etf_equity": series_to_clean_list(bt["etf_equity"]),
            "boxx_equity": series_to_clean_list(bt["boxx_equity"]),
            "ndx_equity": series_to_clean_list(bt["ndx_equity"]),
            "tqqq_equity": series_to_clean_list(bt["tqqq_equity"]),
            "strat_tqqq_equity": series_to_clean_list(bt["strat_tqqq_equity"]),
            "strat_total_return_pct": round((float(bt["strat_equity"].iloc[-1]) / 10000.0 - 1.0) * 100.0, 2),
            "etf_total_return_pct": round((float(bt["etf_equity"].iloc[-1]) / 10000.0 - 1.0) * 100.0, 2),
            "strat_cagr_pct": calc_cagr_pct(bt["strat_equity"]),
            "etf_cagr_pct": calc_cagr_pct(bt["etf_equity"]),
            "strat_max_dd_pct": calc_max_drawdown_pct(bt["strat_equity"]),
            "etf_max_dd_pct": calc_max_drawdown_pct(bt["etf_equity"]),
            "ndx_total_return_pct": round((float(bt["ndx_equity"].iloc[-1]) / 10000.0 - 1.0) * 100.0, 2),
            "ndx_max_dd_pct": calc_max_drawdown_pct(bt["ndx_equity"]),
            "tqqq_total_return_pct": round((float(bt["tqqq_equity"].iloc[-1]) / 10000.0 - 1.0) * 100.0, 2),
            "tqqq_max_dd_pct": calc_max_drawdown_pct(bt["tqqq_equity"]),
            "strat_tqqq_total_return_pct": round((float(bt["strat_tqqq_equity"].iloc[-1]) / 10000.0 - 1.0) * 100.0, 2),
            "strat_tqqq_max_dd_pct": calc_max_drawdown_pct(bt["strat_tqqq_equity"]),
        },
        "transitions": transitions,
    }

    for out_dir in (Path("data"), Path("dist/data")):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "strat43.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Updated strat43.json ({latest_date_str}): SPY=${signal_price:.2f}, "
        f"200 DMA=${dma200_val:.2f} ({pct_vs_dma_val:+.2f}%), Target={target_next_day}"
    )


if __name__ == "__main__":
    main()