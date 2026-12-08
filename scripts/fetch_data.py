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
INDEX_TICKER = "^GSPC"      # S&P 500 Index (sole 200 DMA signal source)
RISK_ON_ETF = "SPY"         # Default S&P 500 ETF
RISK_OFF_ETF = "BOXX"       # Alpha Architect 1-3 Month Box ETF
NDX_TICKER = "^NDX"         # NASDAQ 100 Index (chart overlay)
TQQQ_TICKER = "TQQQ"        # ProShares UltraPro QQQ (chart overlay)

DMA_WINDOW = 200
BUY_THRESHOLD_PCT = 4.0     # Close >= +4.0% above 200 DMA -> Buy ETF next trading day
SELL_THRESHOLD_PCT = -3.0   # Close <= -3.0% below 200 DMA -> Sell & hold BOXX next trading day
LOOKBACK_PERIOD = "6y"      # Enough history for 200 DMA warm-up prior to BOXX launch (Dec 2022)
OUTPUT_PATH = "dist/data/strat43.json"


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


def main():
    # 1. Fetch market data
    spx = download_series(INDEX_TICKER, auto_adjust=False).rename(columns={"Close": "spx_close"})
    spy = download_series(RISK_ON_ETF, auto_adjust=True).rename(columns={"Close": "etf_close"})
    boxx = download_series(RISK_OFF_ETF, auto_adjust=True).rename(columns={"Close": "boxx_close"})
    ndx = download_series(NDX_TICKER, auto_adjust=False).rename(columns={"Close": "ndx_close"})
    tqqq = download_series(TQQQ_TICKER, auto_adjust=True).rename(columns={"Close": "tqqq_close"})

    df = (
        spx.join(spy, how="left")
        .join(boxx, how="left")
        .join(ndx, how="left")
        .join(tqqq, how="left")
    )

    # Forward-fill trailing quotes in case ^GSPC updates intraday ahead of other symbols
    for col in ["etf_close", "boxx_close", "ndx_close", "tqqq_close"]:
        df[col] = df[col].ffill()

    # S&P 500 200 DMA & Signal Bands ONLY
    df["dma200"] = df["spx_close"].rolling(window=DMA_WINDOW).mean()
    df["pct_vs_dma"] = (df["spx_close"] / df["dma200"] - 1.0) * 100.0
    df["buy_band"] = df["dma200"] * (1.0 + BUY_THRESHOLD_PCT / 100.0)
    df["sell_band"] = df["dma200"] * (1.0 + SELL_THRESHOLD_PCT / 100.0)

    valid = df.dropna(subset=["dma200"]).copy()
    if len(valid) < 2:
        raise RuntimeError("Insufficient historical data to compute 200 DMA.")

    # 2. Detect live intraday bar vs confirmed 4:00 PM ET daily close
    ny_tz = ZoneInfo("America/New_York")
    now_ny = datetime.now(ny_tz)
    last_bar_date = valid.index[-1].date()
    is_weekday = now_ny.weekday() < 5
    market_open_time = now_ny.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close_time = now_ny.replace(hour=16, minute=5, second=0, microsecond=0)
    is_intraday = (
        is_weekday
        and last_bar_date == now_ny.date()
        and market_open_time <= now_ny < market_close_time
    )

    # 3. Run Strat43 state machine (S&P 500 close day T -> Held starting day T+1)
    state = RISK_ON_ETF if valid["spx_close"].iloc[0] >= valid["dma200"].iloc[0] else RISK_OFF_ETF

    held_today_list = []
    eod_signal_list = []
    transitions = []

    dates = valid.index
    pcts = valid["pct_vs_dma"].values
    closes = valid["spx_close"].values
    dmas = valid["dma200"].values

    for i in range(len(valid)):
        held_today_list.append(state)
        prev_state = state

        if pcts[i] >= BUY_THRESHOLD_PCT:
            state = RISK_ON_ETF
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
                    "action": f"BUY {RISK_ON_ETF} / SELL {RISK_OFF_ETF}"
                    if state == RISK_ON_ETF
                    else f"SELL {RISK_ON_ETF} / BUY {RISK_OFF_ETF}",
                    "spx_close": round(float(closes[i]), 2),
                    "dma200": round(float(dmas[i]), 2),
                    "pct_vs_dma": round(float(pcts[i]), 2),
                    "status": "Projected (Intraday)" if is_projected else "Confirmed",
                }
            )

    valid["held_today"] = held_today_list
    valid["eod_signal"] = eod_signal_list

    # 4. Backtest equity curves since BOXX inception ($10,000 initial capital)
    bt = valid.dropna(subset=["etf_close", "boxx_close", "ndx_close", "tqqq_close"]).copy()
    bt["etf_ret"] = bt["etf_close"].pct_change().fillna(0.0)
    bt["boxx_ret"] = bt["boxx_close"].pct_change().fillna(0.0)
    bt["ndx_ret"] = bt["ndx_close"].pct_change().fillna(0.0)
    bt["tqqq_ret"] = bt["tqqq_close"].pct_change().fillna(0.0)

    # S&P 500 200 DMA signal applied to SPY/BOXX and to TQQQ/BOXX
    is_risk_on = bt["held_today"] == RISK_ON_ETF
    bt["strat_ret"] = np.where(is_risk_on, bt["etf_ret"], bt["boxx_ret"])
    bt["strat_tqqq_ret"] = np.where(is_risk_on, bt["tqqq_ret"], bt["boxx_ret"])

    # Zero out first-row returns so all curves start cleanly at $10,000
    for col in ["etf_ret", "boxx_ret", "ndx_ret", "tqqq_ret", "strat_ret", "strat_tqqq_ret"]:
        bt.iloc[0, bt.columns.get_loc(col)] = 0.0

    bt["strat_equity"] = 10000.0 * (1.0 + bt["strat_ret"]).cumprod()
    bt["etf_equity"] = 10000.0 * (1.0 + bt["etf_ret"]).cumprod()
    bt["boxx_equity"] = 10000.0 * (1.0 + bt["boxx_ret"]).cumprod()
    bt["ndx_equity"] = 10000.0 * (1.0 + bt["ndx_ret"]).cumprod()
    bt["tqqq_equity"] = 10000.0 * (1.0 + bt["tqqq_ret"]).cumprod()
    bt["strat_tqqq_equity"] = 10000.0 * (1.0 + bt["strat_tqqq_ret"]).cumprod()

    # 5. Extract latest snapshot metrics
    latest = valid.iloc[-1]
    prev = valid.iloc[-2]

    spx_price = float(latest["spx_close"])
    spx_chg_pct = (spx_price / float(prev["spx_close"]) - 1.0) * 100.0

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

    if target_next_day == RISK_ON_ETF:
        next_trigger_type = f"SELL to {RISK_OFF_ETF} (-{abs(SELL_THRESHOLD_PCT):.0f}%)"
        next_trigger_price = sell_level
        distance_pts = spx_price - sell_level
        distance_pct = (spx_price / sell_level - 1.0) * 100.0
    else:
        next_trigger_type = f"BUY {RISK_ON_ETF} (+{BUY_THRESHOLD_PCT:.0f}%)"
        next_trigger_price = buy_level
        distance_pts = buy_level - spx_price
        distance_pct = (buy_level / spx_price - 1.0) * 100.0

    # 6. Build JSON payload
    payload = sanitize_json(
        {
            "meta": {
                "name": "Strat43 Dashboard",
                "index_ticker": INDEX_TICKER,
                "risk_on_etf": RISK_ON_ETF,
                "risk_off_etf": RISK_OFF_ETF,
                "dma_window": DMA_WINDOW,
                "buy_threshold_pct": BUY_THRESHOLD_PCT,
                "sell_threshold_pct": SELL_THRESHOLD_PCT,
                "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "updated_ny": now_ny.strftime("%Y-%m-%d %I:%M %p %Z"),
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
                "spx_price": round(spx_price, 2),
                "spx_chg_pct": round(spx_chg_pct, 2),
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
                "ndx_total_return_pct": round(float((bt["ndx_equity"].iloc[-1] / 10000.0 - 1.0) * 100.0), 2),
                "tqqq_total_return_pct": round(float((bt["tqqq_equity"].iloc[-1] / 10000.0 - 1.0) * 100.0), 2),
                "strat_tqqq_total_return_pct": round(float((bt["strat_tqqq_equity"].iloc[-1] / 10000.0 - 1.0) * 100.0), 2),
                "strat_cagr_pct": round(compute_cagr(bt["strat_equity"]), 2),
                "etf_cagr_pct": round(compute_cagr(bt["etf_equity"]), 2),
                "strat_max_dd_pct": round(compute_max_drawdown(bt["strat_equity"]), 2),
                "etf_max_dd_pct": round(compute_max_drawdown(bt["etf_equity"]), 2),
                "ndx_max_dd_pct": round(compute_max_drawdown(bt["ndx_equity"]), 2),
                "tqqq_max_dd_pct": round(compute_max_drawdown(bt["tqqq_equity"]), 2),
                "strat_tqqq_max_dd_pct": round(compute_max_drawdown(bt["strat_tqqq_equity"]), 2),
                "dates": [d.strftime("%Y-%m-%d") for d in bt.index],
                "strat_equity": [round(float(x), 2) for x in bt["strat_equity"]],
                "etf_equity": [round(float(x), 2) for x in bt["etf_equity"]],
                "boxx_equity": [round(float(x), 2) for x in bt["boxx_equity"]],
                "ndx_equity": [round(float(x), 2) for x in bt["ndx_equity"]],
                "tqqq_equity": [round(float(x), 2) for x in bt["tqqq_equity"]],
                "strat_tqqq_equity": [round(float(x), 2) for x in bt["strat_tqqq_equity"]],
            },
            "price_series": {
                "dates": [d.strftime("%Y-%m-%d") for d in valid.index],
                "spx": [round(float(x), 2) for x in valid["spx_close"]],
                "dma200": [round(float(x), 2) for x in valid["dma200"]],
                "buy_band": [round(float(x), 2) for x in valid["buy_band"]],
                "sell_band": [round(float(x), 2) for x in valid["sell_band"]],
                "ndx": [round(float(x), 2) for x in valid["ndx_close"]],
                "tqqq": [round(float(x), 2) for x in valid["tqqq_close"]],
                "pct_vs_dma": [round(float(x), 2) for x in valid["pct_vs_dma"]],
                "held_today": [str(x) for x in valid["held_today"]],
            },
            "transitions": list(reversed(transitions)),
        }
    )

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

    print(f"Generated {OUTPUT_PATH} | Latest Bar: {last_bar_date} | Target Next Day: {target_next_day}")


if __name__ == "__main__":
    main()