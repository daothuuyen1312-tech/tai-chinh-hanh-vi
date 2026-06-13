from __future__ import annotations

import argparse

import pandas as pd

from src.common import DATA_DIR, OUTPUT_DIR, available_output_path, ensure_dirs
from src.preprocess.numbers import parse_interaction_count
from src.sentiment.auto_label import score_text


def predict_rule_based(df: pd.DataFrame) -> pd.DataFrame:
    scored = df["clean_text"].map(score_text)
    df["sentiment_label"] = scored.map(lambda x: x[0])
    df["sentiment_score"] = scored.map(lambda x: x[2])
    df["negative_prob"] = (df["sentiment_label"] == "negative").astype(float)
    df["neutral_prob"] = (df["sentiment_label"] == "neutral").astype(float)
    df["positive_prob"] = (df["sentiment_label"] == "positive").astype(float)
    return df


def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    df["published_date"] = pd.to_datetime(df["published_date"], errors="coerce")
    df = df.dropna(subset=["published_date"]).copy()
    for col in ["likes", "comments", "views", "shares"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].map(parse_interaction_count)
    grouped = df.groupby(df["published_date"].dt.date)
    daily = grouped.agg(
        article_count=("url", "count"),
        sentiment_score=("sentiment_score", "mean"),
        positive_ratio=("sentiment_label", lambda s: (s == "positive").mean()),
        negative_ratio=("sentiment_label", lambda s: (s == "negative").mean()),
        neutral_ratio=("sentiment_label", lambda s: (s == "neutral").mean()),
        likes=("likes", "sum"),
        comments=("comments", "sum"),
        views=("views", "sum"),
        shares=("shares", "sum"),
    ).reset_index()
    daily = daily.rename(columns={"published_date": "date"})
    for source_type in ["news", "social"]:
        sub = df[df["source_type"] == source_type]
        if not sub.empty:
            source_daily = (
                sub.groupby(sub["published_date"].dt.date)["sentiment_score"]
                .mean()
                .rename(f"{source_type}_sentiment")
                .reset_index()
            )
            source_daily = source_daily.rename(columns={"published_date": "date"})
            daily = daily.merge(source_daily, on="date", how="left")
    return daily


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    ensure_dirs()
    input_path = DATA_DIR / "processed" / "articles_clean.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing saved input: {input_path}")
    df = pd.read_csv(input_path, dtype=str).fillna("")
    df = predict_rule_based(df)
    article_csv = available_output_path(DATA_DIR / "processed" / "sentiment_articles.csv")
    article_xlsx = available_output_path(OUTPUT_DIR / "excel" / "sentiment_articles.xlsx")
    daily_csv = available_output_path(DATA_DIR / "processed" / "daily_sentiment.csv")
    daily_xlsx = available_output_path(OUTPUT_DIR / "excel" / "daily_sentiment.xlsx")
    df.to_csv(article_csv, index=False, encoding="utf-8-sig")
    df.to_excel(article_xlsx, index=False)
    daily = aggregate_daily(df)
    daily.to_csv(daily_csv, index=False, encoding="utf-8-sig")
    daily.to_excel(daily_xlsx, index=False)
    print(
        f"Wrote {len(df)} article predictions to {article_csv.name} "
        f"and {len(daily)} daily rows to {daily_csv.name}."
    )


if __name__ == "__main__":
    main()
