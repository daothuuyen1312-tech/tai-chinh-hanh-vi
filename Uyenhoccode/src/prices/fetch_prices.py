from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import pandas as pd

from src.common import DATA_DIR, OUTPUT_DIR, available_output_path, ensure_dirs


def add_price_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if "time" in frame.columns and "date" not in frame.columns:
        frame = frame.rename(columns={"time": "date"})
    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Price data is missing columns: {missing}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.date
    for column in required[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=required).sort_values("date").drop_duplicates("date", keep="last")
    frame["daily_return"] = frame["close"].pct_change()
    frame["log_return"] = np.log(frame["close"] / frame["close"].shift(1))
    frame["price_change_pct"] = frame["daily_return"] * 100
    frame["volume_change_pct"] = frame["volume"].pct_change() * 100
    frame["volatility_proxy"] = (frame["high"] - frame["low"]) / frame["open"].replace(0, np.nan)
    return frame[required + [
        "daily_return",
        "log_return",
        "price_change_pct",
        "volume_change_pct",
        "volatility_proxy",
    ]]


def fetch_prices(symbol: str, start: str, end: str, source: str) -> pd.DataFrame:
    from vnstock.api.quote import Quote

    quote = Quote(symbol=symbol, source=source, random_agent=False, show_log=False)
    return quote.history(start=start, end=end, interval="1D")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch HSG OHLCV data with vnstock.")
    parser.add_argument("--symbol", default="HSG")
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--source", default="VCI")
    args = parser.parse_args()
    ensure_dirs()
    csv_path = DATA_DIR / "processed" / "hsg_ohlcv_daily.csv"
    try:
        raw = fetch_prices(args.symbol, args.start, args.end, args.source)
        frame = add_price_features(raw)
        if frame.empty:
            raise ValueError("Price provider returned no rows.")
        frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
        xlsx_path = available_output_path(OUTPUT_DIR / "excel" / "hsg_ohlcv_daily.xlsx")
        frame.to_excel(xlsx_path, index=False)
        print(f"Wrote {len(frame)} price rows.")
    except Exception as exc:
        if not csv_path.exists():
            raise
        print(f"Price refresh failed; kept saved {csv_path.name}: {exc}")


if __name__ == "__main__":
    main()
