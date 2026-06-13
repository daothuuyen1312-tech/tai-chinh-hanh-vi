from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.common import ARTICLE_COLUMNS, DATA_DIR, OUTPUT_DIR, available_output_path, ensure_dirs


def read_article_csv(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, dtype=str).fillna("")
    except (pd.errors.EmptyDataError, UnicodeDecodeError):
        return pd.DataFrame(columns=ARTICLE_COLUMNS)
    for column in ARTICLE_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame[ARTICLE_COLUMNS]


def merge_articles() -> pd.DataFrame:
    ensure_dirs()
    paths = sorted((DATA_DIR / "raw").rglob("*.csv"))
    split_f319 = DATA_DIR / "raw" / "social" / "f319_posts.csv"
    if split_f319.exists():
        aggregate_f319 = (DATA_DIR / "raw" / "social" / "f319.csv").resolve()
        paths = [path for path in paths if path.resolve() != aggregate_f319]
    manual = DATA_DIR / "manual" / "manual_articles_template.csv"
    if manual.exists():
        paths.append(manual)
    frames = [read_article_csv(path) for path in paths]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise FileNotFoundError("No article CSV files found under data/raw or data/manual.")

    merged = pd.concat(frames, ignore_index=True).fillna("")
    merged["text"] = (
        merged["title"].astype(str).str.strip()
        + " "
        + merged["content"].astype(str).str.strip()
    ).str.strip()
    merged = merged[merged["text"].str.len() >= 20].copy()
    has_url = merged["url"].astype(str).str.strip().ne("")
    with_url = merged[has_url].drop_duplicates(subset=["url"], keep="last")
    without_url = merged[~has_url].drop_duplicates(subset=["source_name", "text"], keep="last")
    merged = pd.concat([with_url, without_url], ignore_index=True)
    merged = merged.sort_values(["published_at", "source_name"], kind="stable").reset_index(drop=True)

    csv_path = DATA_DIR / "processed" / "articles_merged.csv"
    xlsx_path = available_output_path(OUTPUT_DIR / "excel" / "articles_merged.xlsx")
    merged.to_csv(csv_path, index=False, encoding="utf-8-sig")
    merged.to_excel(xlsx_path, index=False)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge saved raw article CSV files.")
    parser.parse_args()
    merged = merge_articles()
    print(f"Merged {len(merged)} articles.")


if __name__ == "__main__":
    main()
