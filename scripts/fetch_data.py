import time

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
