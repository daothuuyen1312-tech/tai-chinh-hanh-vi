from __future__ import annotations

import argparse

import pandas as pd

from src.common import DATA_DIR, OUTPUT_DIR, available_output_path, ensure_dirs
from src.preprocess.text_cleaning import is_relevant_hsg, normalize_vietnamese


def prepare_articles() -> pd.DataFrame:
    ensure_dirs()
    input_path = DATA_DIR / "processed" / "articles_merged.csv"
    if not input_path.exists():
        raise FileNotFoundError("Run src.collectors.merge_articles first.")

    frame = pd.read_csv(input_path, dtype=str).fillna("")
    if "text" not in frame.columns:
        frame["text"] = frame["title"].astype(str) + " " + frame["content"].astype(str)
    frame["clean_text"] = frame["text"].map(normalize_vietnamese)
    frame["is_relevant"] = frame["clean_text"].map(is_relevant_hsg)
    published = pd.to_datetime(frame["published_at"], errors="coerce", utc=True)
    frame["published_date"] = published.dt.tz_convert(None).dt.date.astype("string").fillna("")
    frame = frame[
        frame["is_relevant"]
        & frame["clean_text"].str.len().ge(40)
        & published.ge(pd.Timestamp("2016-01-01", tz="UTC"))
    ].copy()
    frame = frame.drop_duplicates(subset=["url", "clean_text"], keep="last")
    frame = frame.sort_values(["published_date", "source_name"], kind="stable").reset_index(drop=True)

    csv_path = DATA_DIR / "processed" / "articles_clean.csv"
    xlsx_path = available_output_path(OUTPUT_DIR / "excel" / "articles_clean.xlsx")
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    frame.to_excel(xlsx_path, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and filter merged HSG articles.")
    parser.parse_args()
    frame = prepare_articles()
    print(f"Prepared {len(frame)} clean articles.")


if __name__ == "__main__":
    main()
