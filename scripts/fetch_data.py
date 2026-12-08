import json
import math
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

# ==========================================
# STRATEGY CONFIGURATION (Strat43)
# ==========================================
RISK_OFF_ETF = "BOXX"       # Alpha Architect 1-3 Month Box ETF
DMA_WINDOW = 200
BUY_THRESHOLD_PCT = 4.0     # Close >= +4.0% above 200 DMA -> Buy ETF next trading day
SELL_THRESHOLD_PCT = -3.0   # Close <= -3.0% below 200 DMA -> Sell & hold BOXX next trading day
LOOKBACK_PERIOD = "6y"      # Enough history for 200 DMA warm-up prior to BOXX launch (Dec 2022)
OUTPUT_PATH = "dist/data/strat43.json"

STRATEGIES = {
    "spx": {
        "label": "S&P 500 / SPY",
        "index_name": "S&P 500",
        "index_ticker": "^GSPC",
        "risk_on_etf": "SPY",
    },
    "ndx": {
        "label": "NASDAQ 100 / TQQQ",
        "index_name": "NASDAQ 100",
        "index_ticker": "^NDX",
        "risk_on_etf": "TQQQ",
    },
}


def download_series(ticker: str, auto_adjust: bool) -> pd.DataFrame:
    df = yf.download(
        ticker,
        period=LOOKBACK_PERIOD,
        interval="1d",
        auto_adjust=auto_adjust,
        multi_level_index=False,
        progress=False,
    )
    if df.empty:
        raise RuntimeError(f"Failed to download data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[["Close"]].dropna()


def compute_max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = (equity / running_max - 1.0) * 100.0
    return float(drawdown.min())


def compute_cagr(equity: pd.Series) -> float:
    days = (equity.index[-1] - equity.index[0]).days
    if days <= 0 or equity.iloc[0] <= 0:
        return 0.0
    years = days / 365.25
    return float(((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0) * 100.0)


def sanitize_json(obj):
    """Convert any float NaN/Inf values to None so output is strictly valid JSON."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    return obj


def build_strategy_data(cfg: dict, boxx_df: pd.DataFrame, now_ny: datetime) -> dict:
    index_ticker = cfg["index_ticker"]
    index_name = cfg["index_name"]
    risk_on_etf = cfg["risk_on_etf"]

    # 1. Fetch index (unadjusted official close) and execution ETF (total return, split-adjusted)
    idx_df = download_series(index_ticker, auto_adjust=False).rename(columns={"Close": "idx_close"})
    etf_df = download_series(risk_on_etf, auto_adjust=True).rename(columns={"Close": "etf_close"})

    df = idx_df.join(etf_df, how="left").join(boxx_df, how="left")
    # Carry forward latest ETF close if index updates intraday slightly ahead of ETF bars
    df["etf_close"] = df["etf_close"].ffill()
    df["boxx_close"] = df["boxx_close"].ffill()

    df["dma200"] = df["idx_close"].rolling(window=DMA_WINDOW).mean()
    df["pct_vs_dma"] = (df["idx_close"] / df["dma200"] - 1.0) * 100.0
    df["buy_band"] = df["dma200"] * (1.0 + BUY_THRESHOLD_PCT / 100.0)
    df["sell_band"] = df["dma200"] * (1.0 + SELL_THRESHOLD_PCT / 100.0)

    valid = df.dropna(subset=["dma200"]).copy()
    if len(valid) < 2:
        raise RuntimeError(f"Insufficient historical data to compute 200 DMA for {index_ticker}.")

    # 2. Detect live intraday bar vs confirmed 4:00 PM ET daily close
    last_bar_date = valid.index[-1].date()
    is_weekday = now_ny.weekday() < 5
    market_open_time = now_ny.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close_time = now_ny.replace(hour=16, minute=5, second=0, microsecond=0)
    is_intraday = (
        is_weekday
        and last_bar_date == now_ny.date()
        and market_open_time <= now_ny < market_close_time
    )

    # 3. Run Strat43 state machine (Signal at close of day T -> Held starting day T+1)
    state = risk_on_etf if valid["idx_close"].iloc[0] >= valid["dma200"].iloc[0] else RISK_OFF_ETF

    held_today_list = []
    eod_signal_list = []
    transitions = []

    dates = valid.index
    pcts = valid["pct_vs_dma"].values
    closes = valid["idx_close"].values
    dmas = valid["dma200"].values

    for i in range(len(valid)):
        held_today_list.append(state)
        prev_state = state

        if pcts[i] >= BUY_THRESHOLD_PCT:
            state = risk_on_etf
        elif pcts[i] <= SELL_THRESHOLD_PCT:
            state = RISK_OFF_ETF

        eod_signal_list.append(state)

        if state != prev_state:
            is_projected = is_intraday and (i == len(valid) - 1)
            exec_date = (
                dates[i + 1].strftime("%Y-%m-%d")
                if i + 1 < len(valid)
                else "Next Trading Day"
            )
            transitions.append(
                {
                    "signal_date": dates[i].strftime("%Y-%m-%d"),
                    "execution_date": exec_date,
                    "from_asset": prev_state,
                    "to_asset": state,
                    "action": f"BUY {risk_on_etf} / SELL {RISK_OFF_ETF}"
                    if state == risk_on_etf
                    else f"SELL {risk_on_etf} / BUY {RISK_OFF_ETF}",
                    "index_close": round(float(closes[i]), 2),
                    "dma200": round(float(dmas[i]), 2),
                    "pct_vs_dma": round(float(pcts[i]), 2),
                    "status": "Projected (Intraday)" if is_projected else "Confirmed",
                }
            )

    valid["held_today"] = held_today_list
    valid["eod_signal"] = eod_signal_list

    # 4. Backtest equity curves since BOXX inception
    bt = valid.dropna(subset=["etf_close", "boxx_close"]).copy()
    bt["etf_ret"] = bt["etf_close"].pct_change().fillna(0.0)
    bt["boxx_ret"] = bt["boxx_close"].pct_change().fillna(0.0)
    bt["strat_ret"] = np.where(
        bt["held_today"] == risk_on_etf, bt["etf_ret"], bt["boxx_ret"]
    )
    bt.iloc[0, bt.columns.get_loc("strat_ret")] = 0.0
    bt["strat_equity"] = 10000.0 * (1.0 + bt["strat_ret"]).cumprod()
    bt["etf_equity"] = 10000.0 * (1.0 + bt["etf_ret"]).cumprod()
    bt["boxx_equity"] = 10000.0 * (1.0 + bt["boxx_ret"]).cumprod()

    # 5. Extract latest snapshot metrics
    latest = valid.iloc[-1]
    prev = valid.iloc[-2]

    idx_price = float(latest["idx_close"])
    idx_chg_pct = (idx_price / float(prev["idx_close"]) - 1.0) * 100.0

    etf_price = float(latest["etf_close"])
    etf_chg_pct = (etf_price / float(prev["etf_close"]) - 1.0) * 100.0

    boxx_price = float(latest["boxx_close"])
    boxx_chg_pct = (boxx_price / float(prev["boxx_close"]) - 1.0) * 100.0

    dma200 = float(latest["dma200"])
    pct_vs_dma = float(latest["pct_vs_dma"])
    buy_level = float(latest["buy_band"])
    sell_level = float(latest["sell_band"])

    held_today = str(latest["held_today"])
    target_next_day = str(latest["eod_signal"])
    switch_triggered = target_next_day != held_today

    if target_next_day == risk_on_etf:
        next_trigger_type = f"SELL to {RISK_OFF_ETF} (-{abs(SELL_THRESHOLD_PCT):.0f}%)"
        next_trigger_price = sell_level
        distance_pts = idx_price - sell_level
        distance_pct = (idx_price / sell_level - 1.0) * 100.0
    else:
        next_trigger_type = f"BUY {risk_on_etf} (+{BUY_THRESHOLD_PCT:.0f}%)"
        next_trigger_price = buy_level
        distance_pts = buy_level - idx_price
        distance_pct = (buy_level / idx_price - 1.0) * 100.0

    return {
        "meta": {
            "label": cfg["label"],
            "index_name": index_name,
            "index_ticker": index_ticker,
            "risk_on_etf": risk_on_etf,
            "risk_off_etf": RISK_OFF_ETF,
            "latest_bar_date": last_bar_date.strftime("%Y-%m-%d"),
            "is_intraday": is_intraday,
            "market_status": (
                "LIVE INTRADAY (Pending 4:00 PM ET Close)"
                if is_intraday
                else "CONFIRMED DAILY CLOSE"
            ),
        },
        "current": {
            "held_today": held_today,
            "target_next_day": target_next_day,
            "switch_triggered": switch_triggered,
            "index_price": round(idx_price, 2),
            "index_chg_pct": round(idx_chg_pct, 2),
            "dma200": round(dma200, 2),
            "pct_vs_dma": round(pct_vs_dma, 2),
            "buy_level": round(buy_level, 2),
            "sell_level": round(sell_level, 2),
            "etf_price": round(etf_price, 2),
            "etf_chg_pct": round(etf_chg_pct, 2),
            "boxx_price": round(boxx_price, 2),
            "boxx_chg_pct": round(boxx_chg_pct, 2),
            "next_trigger_type": next_trigger_type,
            "next_trigger_price": round(next_trigger_price, 2),
            "distance_pts": round(distance_pts, 2),
            "distance_pct": round(distance_pct, 2),
        },
        "performance": {
            "start_date": bt.index[0].strftime("%Y-%m-%d"),
            "end_date": bt.index[-1].strftime("%Y-%m-%d"),
            "strat_total_return_pct": round(float((bt["strat_equity"].iloc[-1] / 10000.0 - 1.0) * 100.0), 2),
            "etf_total_return_pct": round(float((bt["etf_equity"].iloc[-1] / 10000.0 - 1.0) * 100.0), 2),
            "boxx_total_return_pct": round(float((bt["boxx_equity"].iloc[-1] / 10000.0 - 1.0) * 100.0), 2),
            "strat_cagr_pct": round(compute_cagr(bt["strat_equity"]), 2),
            "etf_cagr_pct": round(compute_cagr(bt["etf_equity"]), 2),
            "strat_max_dd_pct": round(compute_max_drawdown(bt["strat_equity"]), 2),
            "etf_max_dd_pct": round(compute_max_drawdown(bt["etf_equity"]), 2),
            "dates": [d.strftime("%Y-%m-%d") for d in bt.index],
            "strat_equity": [round(float(x), 2) for x in bt["strat_equity"]],
            "etf_equity": [round(float(x), 2) for x in bt["etf_equity"]],
            "boxx_equity": [round(float(x), 2) for x in bt["boxx_equity"]],
        },
        "price_series": {
            "dates": [d.strftime("%Y-%m-%d") for d in valid.index],
            "index": [round(float(x), 2) for x in valid["idx_close"]],
            "dma200": [round(float(x), 2) for x in valid["dma200"]],
            "buy_band": [round(float(x), 2) for x in valid["buy_band"]],
            "sell_band": [round(float(x), 2) for x in valid["sell_band"]],
            "pct_vs_dma": [round(float(x), 2) for x in valid["pct_vs_dma"]],
            "held_today": [str(x) for x in valid["held_today"]],
        },
        "transitions": list(reversed(transitions)),
    }


def main():
    ny_tz = ZoneInfo("America/New_York")
    now_ny = datetime.now(ny_tz)

    boxx_df = download_series(RISK_OFF_ETF, auto_adjust=True).rename(columns={"Close": "boxx_close"})

    strategies_payload = {}
    for key, cfg in STRATEGIES.items():
        strategies_payload[key] = build_strategy_data(cfg, boxx_df, now_ny)

    payload = sanitize_json(
        {
            "meta": {
                "name": "Strat43 Dashboard",
                "dma_window": DMA_WINDOW,
                "buy_threshold_pct": BUY_THRESHOLD_PCT,
                "sell_threshold_pct": SELL_THRESHOLD_PCT,
                "risk_off_etf": RISK_OFF_ETF,
                "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "updated_ny": now_ny.strftime("%Y-%m-%d %I:%M %p %Z"),
            },
            "strategies": strategies_payload,
        }
    )

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

    for key, s in strategies_payload.items():
        print(
            f"[{key.upper()}] Latest Bar: {s['meta']['latest_bar_date']} | "
            f"Target Next Day: {s['current']['target_next_day']}"
        )


if __name__ == "__main__":
    main()