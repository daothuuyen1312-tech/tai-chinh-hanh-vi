from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.common import DATA_DIR, OUTPUT_DIR, ensure_dirs


def save_chart(filename: str) -> None:
    path = OUTPUT_DIR / "charts" / filename
    try:
        plt.savefig(path, dpi=180)
    except PermissionError:
        timestamped = path.with_name(f"{path.stem}_{pd.Timestamp.now():%Y%m%d_%H%M%S}{path.suffix}")
        try:
            plt.savefig(timestamped, dpi=180)
            print(f"Chart was locked; wrote {timestamped.name} instead.")
        except PermissionError:
            print(f"Skipped {filename}: chart folder or image is locked by another program.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    ensure_dirs()
    path = DATA_DIR / "processed" / "price_sentiment_comparison.csv"
    if not path.exists():
        raise FileNotFoundError("Run src.analysis.research_outputs first.")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 5))
    plt.plot(df["date"], df["close"], label="Close")
    plt.title("Gia dong cua HSG")
    plt.xlabel("Date")
    plt.ylabel("Close")
    plt.tight_layout()
    save_chart("hsg_close_price.png")
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.bar(df["date"], df["volume"], width=1.0)
    plt.title("Khoi luong giao dich HSG")
    plt.xlabel("Date")
    plt.ylabel("Volume")
    plt.tight_layout()
    save_chart("hsg_volume.png")
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.plot(df["date"], df["sentiment_score"], label="Sentiment", color="tab:green")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Diem cam xuc theo ngay")
    plt.xlabel("Date")
    plt.ylabel("Sentiment score")
    plt.tight_layout()
    save_chart("daily_sentiment.png")
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.plot(df["date"], df["log_return"], label="Log return", alpha=0.75)
    plt.plot(df["date"], df["sentiment_score"], label="Sentiment", alpha=0.75)
    plt.legend()
    plt.title("So sanh log return va sentiment")
    plt.tight_layout()
    save_chart("return_vs_sentiment.png")
    plt.close()

    corr_cols = [
        "log_return",
        "daily_return",
        "volume_change_pct",
        "volatility_proxy",
        "sentiment_score",
        "positive_ratio",
        "negative_ratio",
        "article_count",
    ]
    corr_cols = [c for c in corr_cols if c in df.columns]
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[corr_cols].corr(numeric_only=True), annot=True, cmap="RdBu_r", center=0)
    plt.title("Tuong quan giua gia, khoi luong va sentiment")
    plt.tight_layout()
    save_chart("correlation_heatmap.png")
    plt.close()
    print("Charts written to outputs/charts.")


if __name__ == "__main__":
    main()
