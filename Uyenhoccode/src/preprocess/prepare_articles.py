from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from src.common import (
    DATA_DIR,
    DATA_END_DATE,
    DATA_START_DATE,
    OUTPUT_DIR,
    PROJECT_ROOT,
    available_output_path,
    ensure_dirs,
)
from src.preprocess.text_cleaning import is_relevant_hsg, normalize_vietnamese


def parse_published_at(values: pd.Series) -> pd.Series:
    try:
        parsed = pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
    except TypeError:
        parsed = pd.to_datetime(values, errors="coerce", utc=True)

    missing = parsed.isna()
    if missing.any():
        vietnamese_dates = values[missing].astype(str).str.extract(
            r"(?<!\d)(\d{1,2}/\d{1,2}/\d{4})(?!\d)", expand=False
        )
        fallback = pd.to_datetime(
            vietnamese_dates,
            format="%d/%m/%Y",
            errors="coerce",
            utc=True,
        )
        parsed.loc[missing] = fallback
    return parsed


def infer_cafef_date(url: str) -> str:
    modern = re.search(r"-188(\d{6})\d*\.chn", url, flags=re.IGNORECASE)
    if modern:
        return f"20{modern.group(1)}"
    legacy = re.search(r"-(20\d{6})\d*\.chn", url, flags=re.IGNORECASE)
    return legacy.group(1) if legacy else ""


def resolve_raw_html_path(raw_path: str, source_type: str, source_name: str) -> Path | None:
    if not raw_path:
        return None
    path = Path(raw_path)
    candidates = [path, PROJECT_ROOT / path]
    candidates.append(
        DATA_DIR / "raw_html" / source_type / source_name / path.name
    )
    return next((candidate for candidate in candidates if candidate.exists()), None)


def infer_html_date(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        markup = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    for match in re.finditer(r"datePublished", markup, flags=re.IGNORECASE):
        nearby = markup[max(0, match.start() - 250) : match.end() + 250]
        iso_date = re.search(r"20\d{2}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?", nearby)
        if iso_date:
            return iso_date.group(0)
    return ""


def fill_missing_published_at(frame: pd.DataFrame, published: pd.Series) -> pd.Series:
    for index in frame.index[published.isna()]:
        row = frame.loc[index]
        inferred = infer_cafef_date(str(row.get("url", "")))
        if inferred:
            inferred = f"{inferred[:4]}-{inferred[4:6]}-{inferred[6:8]}"
        if not inferred:
            path = resolve_raw_html_path(
                str(row.get("raw_html_path", "")),
                str(row.get("source_type", "")),
                str(row.get("source_name", "")),
            )
            inferred = infer_html_date(path)
        if inferred:
            published.loc[index] = pd.to_datetime(inferred, errors="coerce", utc=True)
    return published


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
    published = parse_published_at(frame["published_at"])
    published = fill_missing_published_at(frame, published)
    frame["published_date"] = published.dt.tz_convert(None).dt.date.astype("string").fillna("")
    start = pd.Timestamp(DATA_START_DATE, tz="UTC")
    end = pd.Timestamp(DATA_END_DATE, tz="UTC") + pd.Timedelta(days=1)
    frame = frame[
        frame["is_relevant"]
        & frame["clean_text"].str.len().ge(40)
        & published.ge(start)
        & published.lt(end)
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
