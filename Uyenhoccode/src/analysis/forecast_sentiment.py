from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common import DATA_DIR, OUTPUT_DIR, available_output_path, ensure_dirs


SENTIMENT_FEATURES = [
    "sentiment_score",
    "sentiment_score_lag_1",
    "sentiment_score_mean_3",
    "sentiment_score_mean_5",
    "sentiment_score_mean_20",
    "article_count_log",
    "article_count_sum_5_log",
    "positive_ratio",
    "negative_ratio",
]

MARKET_FEATURES = [
    "log_return",
    "return_lag_1",
    "return_lag_2",
    "return_lag_5",
    "return_mean_5",
    "return_std_5",
    "return_std_20",
    "volume_change",
    "volatility_proxy",
    "close_vs_ma20",
]

FEATURE_SETS = {
    "sentiment_only": SENTIMENT_FEATURES,
    "market_only": MARKET_FEATURES,
    "sentiment_and_market": SENTIMENT_FEATURES + MARKET_FEATURES,
}

DEFAULT_START_DATE = pd.Timestamp("2016-01-01")


def load_prices(path: Path, start_date: pd.Timestamp = DEFAULT_START_DATE) -> pd.DataFrame:
    prices = pd.read_csv(path)
    prices.columns = [str(column).strip().lower() for column in prices.columns]
    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in prices.columns]
    if missing:
        raise ValueError(f"Price data is missing columns: {missing}")

    prices["date"] = pd.to_datetime(prices["date"], errors="coerce").dt.normalize()
    prices[required[1:]] = prices[required[1:]].apply(pd.to_numeric, errors="coerce")
    prices = (
        prices.dropna(subset=required)
        .loc[lambda data: data["date"] >= start_date]
        .sort_values("date")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    prices["daily_return"] = prices["close"].pct_change()
    prices["log_return"] = np.log(prices["close"] / prices["close"].shift(1))
    prices["volume_change"] = prices["volume"].pct_change()
    prices["volatility_proxy"] = (
        (prices["high"] - prices["low"]) / prices["open"].replace(0, np.nan)
    )
    return prices


def align_sentiment_to_signal_session(
    daily: pd.DataFrame, trading_dates: pd.Series
) -> pd.DataFrame:
    """Attach calendar-day sentiment to the latest completed trading session.

    Friday, Saturday and Sunday sentiment is therefore available for the next
    trading session. The forecast target is always the session after the
    returned signal date.
    """
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce").dt.normalize()
    daily = daily.dropna(subset=["date"]).sort_values("date")
    trading_index = pd.DatetimeIndex(pd.to_datetime(trading_dates)).sort_values()
    if trading_index.empty:
        raise ValueError("No trading dates are available for sentiment alignment.")

    positions = trading_index.searchsorted(daily["date"], side="right") - 1
    daily = daily.loc[positions >= 0].copy()
    positions = positions[positions >= 0]
    daily["signal_date"] = trading_index.take(positions).to_numpy()

    numeric_columns = [
        "article_count",
        "sentiment_score",
        "positive_ratio",
        "negative_ratio",
        "neutral_ratio",
        "likes",
        "comments",
        "views",
        "shares",
    ]
    for column in numeric_columns:
        if column not in daily.columns:
            daily[column] = 0.0
        daily[column] = pd.to_numeric(daily[column], errors="coerce")

    daily["article_count"] = daily["article_count"].fillna(0).clip(lower=0)
    weighted_columns = [
        "sentiment_score",
        "positive_ratio",
        "negative_ratio",
        "neutral_ratio",
    ]
    for column in weighted_columns:
        daily[f"_{column}_numerator"] = (
            daily[column].fillna(0) * daily["article_count"]
        )
        daily[f"_{column}_denominator"] = (
            daily[column].notna().astype(float) * daily["article_count"]
        )

    aggregations: dict[str, tuple[str, str]] = {
        "article_count": ("article_count", "sum"),
        "likes": ("likes", "sum"),
        "comments": ("comments", "sum"),
        "views": ("views", "sum"),
        "shares": ("shares", "sum"),
        "sentiment_source_start": ("date", "min"),
        "sentiment_source_end": ("date", "max"),
    }
    for column in weighted_columns:
        aggregations[f"_{column}_numerator"] = (f"_{column}_numerator", "sum")
        aggregations[f"_{column}_denominator"] = (f"_{column}_denominator", "sum")

    aligned = daily.groupby("signal_date", as_index=False).agg(**aggregations)
    for column in weighted_columns:
        denominator = aligned.pop(f"_{column}_denominator").replace(0, np.nan)
        numerator = aligned.pop(f"_{column}_numerator")
        aligned[column] = (numerator / denominator).fillna(0)
    return aligned


def build_forecast_frame(prices: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    frame = prices.copy().sort_values("date").reset_index(drop=True)
    aligned = align_sentiment_to_signal_session(daily, frame["date"])
    frame = frame.merge(aligned, left_on="date", right_on="signal_date", how="left")
    frame = frame.drop(columns=["signal_date"], errors="ignore")

    sentiment_columns = [
        "article_count",
        "sentiment_score",
        "positive_ratio",
        "negative_ratio",
        "neutral_ratio",
        "likes",
        "comments",
        "views",
        "shares",
    ]
    for column in sentiment_columns:
        if column not in frame.columns:
            frame[column] = 0.0
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)

    frame["return_lag_1"] = frame["log_return"].shift(1)
    frame["return_lag_2"] = frame["log_return"].shift(2)
    frame["return_lag_5"] = frame["log_return"].shift(5)
    frame["return_mean_5"] = frame["log_return"].rolling(5).mean()
    frame["return_std_5"] = frame["log_return"].rolling(5).std()
    frame["return_std_20"] = frame["log_return"].rolling(20).std()
    frame["close_vs_ma20"] = frame["close"] / frame["close"].rolling(20).mean() - 1

    frame["sentiment_score_lag_1"] = frame["sentiment_score"].shift(1).fillna(0)
    frame["sentiment_score_mean_3"] = frame["sentiment_score"].rolling(3).mean()
    frame["sentiment_score_mean_5"] = frame["sentiment_score"].rolling(5).mean()
    frame["sentiment_score_mean_20"] = frame["sentiment_score"].rolling(20).mean()
    frame["article_count_log"] = np.log1p(frame["article_count"])
    frame["article_count_sum_5_log"] = np.log1p(frame["article_count"].rolling(5).sum())

    frame["target_date"] = frame["date"].shift(-1)
    frame["target_log_return_t1"] = np.log(frame["close"].shift(-1) / frame["close"])
    frame["target_return_t1"] = np.expm1(frame["target_log_return_t1"])
    frame["target_up_t1"] = np.where(
        frame["target_log_return_t1"].notna(),
        (frame["target_log_return_t1"] > 0).astype(float),
        np.nan,
    )
    return frame


def chronological_split(frame: pd.DataFrame, test_ratio: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_ratio < 0.5:
        raise ValueError("test_ratio must be between 0 and 0.5.")
    split_at = int(len(frame) * (1 - test_ratio))
    if split_at < 100 or len(frame) - split_at < 30:
        raise ValueError("Not enough observations for a chronological holdout split.")
    return frame.iloc[:split_at].copy(), frame.iloc[split_at:].copy()


def make_time_series_cv(rows: int) -> TimeSeriesSplit:
    splits = min(5, max(2, rows // 250))
    return TimeSeriesSplit(n_splits=splits)


def tune_regressor(x: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", Ridge()),
    ])
    search = GridSearchCV(
        pipeline,
        {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        scoring="neg_mean_absolute_error",
        cv=make_time_series_cv(len(x)),
        n_jobs=1,
    )
    return search.fit(x, y)


def tune_classifier(x: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])
    search = GridSearchCV(
        pipeline,
        {"model__C": [0.01, 0.1, 1.0, 10.0]},
        scoring="balanced_accuracy",
        cv=make_time_series_cv(len(x)),
        n_jobs=1,
    )
    return search.fit(x, y.astype(int))


def safe_roc_auc(y_true: pd.Series, probability: np.ndarray) -> float:
    if y_true.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, probability))


def create_backtest(
    model_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, GridSearchCV]], pd.DataFrame]:
    train, test = chronological_split(model_frame)
    predictions = test[[
        "date",
        "target_date",
        "close",
        "target_log_return_t1",
        "target_return_t1",
        "target_up_t1",
        "sentiment_score",
        "article_count",
    ]].copy()
    metrics: list[dict] = []
    searches: dict[str, dict[str, GridSearchCV]] = {}

    zero_prediction = np.zeros(len(test))
    metrics.append({
        "task": "return_regression",
        "model": "zero_return_baseline",
        "feature_count": 0,
        "train_rows": len(train),
        "test_rows": len(test),
        "mae": mean_absolute_error(test["target_log_return_t1"], zero_prediction),
        "rmse": np.sqrt(mean_squared_error(test["target_log_return_t1"], zero_prediction)),
        "r_squared": r2_score(test["target_log_return_t1"], zero_prediction),
        "directional_accuracy": accuracy_score(
            test["target_up_t1"].astype(int), zero_prediction > 0
        ),
        "best_params": "{}",
    })

    majority_class = int(train["target_up_t1"].mean() >= 0.5)
    majority_prediction = np.full(len(test), majority_class)
    majority_probability = np.full(len(test), train["target_up_t1"].mean())
    metrics.append({
        "task": "direction_classification",
        "model": "majority_baseline",
        "feature_count": 0,
        "train_rows": len(train),
        "test_rows": len(test),
        "accuracy": accuracy_score(test["target_up_t1"].astype(int), majority_prediction),
        "balanced_accuracy": balanced_accuracy_score(
            test["target_up_t1"].astype(int), majority_prediction
        ),
        "roc_auc": safe_roc_auc(test["target_up_t1"].astype(int), majority_probability),
        "best_params": "{}",
    })

    for model_name, features in FEATURE_SETS.items():
        reg_search = tune_regressor(train[features], train["target_log_return_t1"])
        predicted_log_return = reg_search.predict(test[features])
        predictions[f"{model_name}_predicted_log_return"] = predicted_log_return
        predictions[f"{model_name}_predicted_return"] = np.expm1(predicted_log_return)
        metrics.append({
            "task": "return_regression",
            "model": model_name,
            "feature_count": len(features),
            "train_rows": len(train),
            "test_rows": len(test),
            "mae": mean_absolute_error(test["target_log_return_t1"], predicted_log_return),
            "rmse": np.sqrt(mean_squared_error(test["target_log_return_t1"], predicted_log_return)),
            "r_squared": r2_score(test["target_log_return_t1"], predicted_log_return),
            "directional_accuracy": accuracy_score(
                test["target_up_t1"].astype(int), predicted_log_return > 0
            ),
            "best_params": json.dumps(reg_search.best_params_),
        })

        class_search = tune_classifier(train[features], train["target_up_t1"])
        probability_up = class_search.predict_proba(test[features])[:, 1]
        predicted_up = probability_up >= 0.5
        predictions[f"{model_name}_probability_up"] = probability_up
        metrics.append({
            "task": "direction_classification",
            "model": model_name,
            "feature_count": len(features),
            "train_rows": len(train),
            "test_rows": len(test),
            "accuracy": accuracy_score(test["target_up_t1"].astype(int), predicted_up),
            "balanced_accuracy": balanced_accuracy_score(
                test["target_up_t1"].astype(int), predicted_up
            ),
            "roc_auc": safe_roc_auc(test["target_up_t1"].astype(int), probability_up),
            "best_params": json.dumps(class_search.best_params_),
        })
        searches[model_name] = {"regression": reg_search, "classification": class_search}

    metrics_frame = pd.DataFrame(metrics)
    metrics_frame["train_start"] = train["date"].min()
    metrics_frame["train_end"] = train["date"].max()
    metrics_frame["test_start"] = test["date"].min()
    metrics_frame["test_end"] = test["target_date"].max()
    return metrics_frame, predictions, searches, test


def fit_final_models(
    model_frame: pd.DataFrame,
    searches: dict[str, dict[str, GridSearchCV]],
) -> dict[str, dict[str, Pipeline]]:
    fitted: dict[str, dict[str, Pipeline]] = {}
    for model_name, features in FEATURE_SETS.items():
        reg_alpha = searches[model_name]["regression"].best_params_["model__alpha"]
        classifier_c = searches[model_name]["classification"].best_params_["model__C"]
        regressor = Pipeline([
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=reg_alpha)),
        ]).fit(model_frame[features], model_frame["target_log_return_t1"])
        classifier = Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                C=classifier_c, class_weight="balanced", max_iter=2000
            )),
        ]).fit(model_frame[features], model_frame["target_up_t1"].astype(int))
        fitted[model_name] = {
            "regression": regressor,
            "classification": classifier,
        }
    return fitted


def forecast_latest(
    full_frame: pd.DataFrame,
    models: dict[str, dict[str, Pipeline]],
    metrics: pd.DataFrame,
    symbol: str,
    sentiment_data_through: pd.Timestamp | None,
) -> dict:
    latest = full_frame.dropna(subset=FEATURE_SETS["sentiment_and_market"]).iloc[-1]
    forecasts: dict[str, dict] = {}
    for model_name, features in FEATURE_SETS.items():
        latest_x = latest[features].to_frame().T
        predicted_log_return = float(models[model_name]["regression"].predict(latest_x)[0])
        probability_up = float(
            models[model_name]["classification"].predict_proba(latest_x)[0, 1]
        )
        predicted_return = float(np.expm1(predicted_log_return))
        forecasts[model_name] = {
            "predicted_log_return": predicted_log_return,
            "predicted_return_pct": predicted_return * 100,
            "predicted_close": float(latest["close"] * (1 + predicted_return)),
            "probability_up": probability_up,
        }

    combined = forecasts["sentiment_and_market"]
    if combined["probability_up"] >= 0.55 and combined["predicted_return_pct"] > 0:
        direction_forecast = "TANG"
    elif combined["probability_up"] <= 0.45 and combined["predicted_return_pct"] < 0:
        direction_forecast = "GIAM"
    else:
        direction_forecast = "TRUNG_LAP"

    regression_metrics = metrics[metrics["task"] == "return_regression"].set_index("model")
    classification_metrics = metrics[metrics["task"] == "direction_classification"].set_index("model")
    market_mae = float(regression_metrics.loc["market_only", "mae"])
    combined_mae = float(regression_metrics.loc["sentiment_and_market", "mae"])
    zero_mae = float(regression_metrics.loc["zero_return_baseline", "mae"])
    market_balanced = float(classification_metrics.loc["market_only", "balanced_accuracy"])
    combined_balanced = float(
        classification_metrics.loc["sentiment_and_market", "balanced_accuracy"]
    )
    combined_auc = float(classification_metrics.loc["sentiment_and_market", "roc_auc"])
    reliability = (
        "TRUNG_BINH"
        if combined_mae < zero_mae and combined_auc >= 0.55
        else "THAP"
    )

    as_of_date = pd.Timestamp(latest["date"])
    estimated_target_date = as_of_date + pd.offsets.BDay(1)
    return {
        "symbol": symbol.upper(),
        "as_of_trading_date": str(as_of_date.date()),
        "forecast_for_next_session_estimated": str(estimated_target_date.date()),
        "latest_close": float(latest["close"]),
        "latest_session_sentiment_score": float(latest["sentiment_score"]),
        "latest_session_article_count": int(latest["article_count"]),
        "latest_sentiment_mean_5_sessions": (
            0.0
            if abs(float(latest["sentiment_score_mean_5"])) < 1e-12
            else float(latest["sentiment_score_mean_5"])
        ),
        "latest_sentiment_mean_20_sessions": float(latest["sentiment_score_mean_20"]),
        "sentiment_data_through": (
            str(pd.Timestamp(sentiment_data_through).date())
            if sentiment_data_through is not None and pd.notna(sentiment_data_through)
            else None
        ),
        "sentiment_source_start": (
            str(pd.Timestamp(latest["sentiment_source_start"]).date())
            if pd.notna(latest.get("sentiment_source_start")) else None
        ),
        "sentiment_source_end": (
            str(pd.Timestamp(latest["sentiment_source_end"]).date())
            if pd.notna(latest.get("sentiment_source_end")) else None
        ),
        "primary_model": "sentiment_and_market",
        "direction_forecast": direction_forecast,
        "reliability": reliability,
        "signal": f"{direction_forecast}_DO_TIN_CAY_{reliability}",
        "forecasts": forecasts,
        "out_of_sample_comparison": {
            "combined_mae_improvement_vs_market_pct": (
                (market_mae - combined_mae) / market_mae * 100 if market_mae else None
            ),
            "combined_balanced_accuracy_change_vs_market_points": (
                combined_balanced - market_balanced
            ) * 100,
            "combined_mae": combined_mae,
            "market_only_mae": market_mae,
            "zero_return_baseline_mae": zero_mae,
            "combined_balanced_accuracy": combined_balanced,
            "market_only_balanced_accuracy": market_balanced,
            "combined_roc_auc": combined_auc,
        },
        "method": {
            "target": "next trading session log return and probability of positive return",
            "split": "chronological 80/20 holdout; no random shuffle",
            "regression": "standardized Ridge with TimeSeriesSplit tuning",
            "classification": "balanced LogisticRegression with TimeSeriesSplit tuning",
            "sentiment_alignment": (
                "calendar sentiment is attached to the latest completed trading session; "
                "Friday-weekend sentiment forecasts the following session"
            ),
        },
        "warning": (
            "Du bao xac suat, khong chung minh quan he nhan qua va khong phai "
            "khuyen nghi mua ban. Can uu tien ket qua backtest ngoai mau."
        ),
    }


def save_backtest_chart(predictions: pd.DataFrame, path: Path, symbol: str) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(13, 10))
    axes[0].plot(
        predictions["target_date"], predictions["target_return_t1"] * 100,
        label="Thuc te", color="#404040", linewidth=1,
    )
    axes[0].plot(
        predictions["target_date"],
        predictions["sentiment_and_market_predicted_return"] * 100,
        label="Du bao sentiment + thi truong", color="#4472C4", linewidth=1,
    )
    axes[0].axhline(0, color="black", linewidth=0.6)
    axes[0].set_ylabel("Loi suat (%)")
    axes[0].legend(loc="upper right")
    axes[0].set_title(f"Backtest du bao phien ke tiep - {symbol.upper()}")

    axes[1].plot(
        predictions["target_date"],
        predictions["sentiment_and_market_probability_up"],
        color="#70AD47", linewidth=1,
    )
    axes[1].axhline(0.5, color="black", linewidth=0.6, linestyle="--")
    axes[1].set_ylabel("Xac suat tang")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlim(predictions["target_date"].min(), predictions["target_date"].max())

    axes[2].scatter(
        predictions["sentiment_score"], predictions["target_return_t1"] * 100,
        s=13, alpha=0.45, color="#ED7D31",
    )
    axes[2].axhline(0, color="black", linewidth=0.6)
    axes[2].set_xlabel("Sentiment score cua ky thong tin")
    axes[2].set_ylabel("Loi suat phien ke (%)")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forecast the next stock session from sentiment and historical market data."
    )
    parser.add_argument("--symbol", default="HSG")
    parser.add_argument("--price-file", default="hsg_ohlcv_daily.csv")
    parser.add_argument("--sentiment-file", default="daily_sentiment.csv")
    parser.add_argument("--start-date", default="2016-01-01")
    args = parser.parse_args()

    ensure_dirs()
    model_dir = OUTPUT_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = DATA_DIR / "processed"

    start_date = pd.Timestamp(args.start_date)
    prices = load_prices(processed_dir / args.price_file, start_date=start_date)
    daily = pd.read_csv(processed_dir / args.sentiment_file)
    sentiment_data_through = pd.to_datetime(daily["date"], errors="coerce").max()
    full_frame = build_forecast_frame(prices, daily)
    required = FEATURE_SETS["sentiment_and_market"] + [
        "target_log_return_t1", "target_up_t1"
    ]
    model_frame = (
        full_frame.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=required)
        .reset_index(drop=True)
    )

    metrics, predictions, searches, _ = create_backtest(model_frame)
    final_models = fit_final_models(model_frame, searches)
    latest_forecast = forecast_latest(
        full_frame,
        final_models,
        metrics,
        args.symbol,
        sentiment_data_through,
    )

    prefix = args.symbol.lower()
    feature_path = processed_dir / f"{prefix}_forecast_features.csv"
    prediction_path = processed_dir / f"{prefix}_forecast_test_predictions.csv"
    metrics_path = processed_dir / f"{prefix}_forecast_metrics.csv"
    json_path = available_output_path(OUTPUT_DIR / "evidence" / f"{prefix}_latest_forecast.json")
    excel_path = available_output_path(OUTPUT_DIR / "excel" / f"{prefix}_sentiment_forecast.xlsx")
    chart_path = available_output_path(OUTPUT_DIR / "charts" / f"{prefix}_forecast_backtest.png")
    model_path = available_output_path(model_dir / f"{prefix}_sentiment_forecast.joblib")

    full_frame.to_csv(feature_path, index=False, encoding="utf-8-sig")
    predictions.to_csv(prediction_path, index=False, encoding="utf-8-sig")
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    json_path.write_text(
        json.dumps(latest_forecast, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        metrics.to_excel(writer, sheet_name="backtest_metrics", index=False)
        predictions.to_excel(writer, sheet_name="test_predictions", index=False)
        pd.json_normalize(latest_forecast, sep=".").T.reset_index().rename(
            columns={"index": "field", 0: "value"}
        ).to_excel(writer, sheet_name="latest_forecast", index=False)
    save_backtest_chart(predictions, chart_path, args.symbol)
    joblib.dump({
        "symbol": args.symbol.upper(),
        "feature_sets": FEATURE_SETS,
        "models": final_models,
        "trained_through": latest_forecast["as_of_trading_date"],
        "forecast_method": latest_forecast["method"],
    }, model_path)

    primary = latest_forecast["forecasts"]["sentiment_and_market"]
    print(
        f"{args.symbol.upper()} next-session forecast: "
        f"return={primary['predicted_return_pct']:.3f}%, "
        f"close={primary['predicted_close']:.3f}, "
        f"P(up)={primary['probability_up']:.3f}, "
        f"signal={latest_forecast['signal']}."
    )
    print(f"Wrote metrics to {metrics_path}, forecast to {json_path}, model to {model_path}.")


if __name__ == "__main__":
    main()
