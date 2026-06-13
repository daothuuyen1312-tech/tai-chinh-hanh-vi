from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.analysis.forecast_sentiment import (
    align_sentiment_to_signal_session,
    build_forecast_frame,
)


class SentimentForecastTests(unittest.TestCase):
    def test_weekend_sentiment_is_attached_to_friday(self) -> None:
        trading_dates = pd.Series(pd.to_datetime(["2026-06-12", "2026-06-15"]))
        daily = pd.DataFrame({
            "date": ["2026-06-12", "2026-06-13", "2026-06-14", "2026-06-15"],
            "article_count": [1, 2, 1, 1],
            "sentiment_score": [1.0, -1.0, 0.5, 0.25],
        })

        aligned = align_sentiment_to_signal_session(daily, trading_dates)
        friday = aligned.loc[aligned["signal_date"] == pd.Timestamp("2026-06-12")].iloc[0]
        monday = aligned.loc[aligned["signal_date"] == pd.Timestamp("2026-06-15")].iloc[0]

        self.assertEqual(friday["article_count"], 4)
        self.assertAlmostEqual(friday["sentiment_score"], -0.125)
        self.assertEqual(monday["article_count"], 1)
        self.assertAlmostEqual(monday["sentiment_score"], 0.25)

    def test_target_is_strictly_the_next_trading_session(self) -> None:
        dates = pd.bdate_range("2026-01-01", periods=25)
        close = np.arange(10.0, 35.0)
        prices = pd.DataFrame({
            "date": dates,
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": np.arange(1000, 1025),
        })
        prices["daily_return"] = prices["close"].pct_change()
        prices["log_return"] = np.log(prices["close"] / prices["close"].shift(1))
        prices["volume_change"] = prices["volume"].pct_change()
        prices["volatility_proxy"] = (prices["high"] - prices["low"]) / prices["open"]
        daily = pd.DataFrame({
            "date": dates,
            "article_count": 1,
            "sentiment_score": 0.1,
        })

        frame = build_forecast_frame(prices, daily)
        expected = np.log(close[11] / close[10])

        self.assertEqual(frame.loc[10, "target_date"], dates[11])
        self.assertAlmostEqual(frame.loc[10, "target_log_return_t1"], expected)
        self.assertTrue(pd.isna(frame.iloc[-1]["target_log_return_t1"]))
        self.assertTrue(pd.isna(frame.iloc[-1]["target_up_t1"]))


if __name__ == "__main__":
    unittest.main()
