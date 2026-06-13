from __future__ import annotations

import argparse
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from src.common import ARTICLE_COLUMNS, DATA_DIR, DATA_END_DATE, DATA_START_DATE, ensure_dirs

VIETNAM_TZ = timezone(timedelta(hours=7))


def parse_f319_date(value: str) -> datetime | None:
    for pattern in ("%d/%m/%Y, %H:%M", "%d/%m/%Y"):
        try:
            return datetime.strptime(value.strip(), pattern).replace(tzinfo=VIETNAM_TZ)
        except ValueError:
            continue
    return None


def article_row(**values: str) -> dict[str, str]:
    row = dict.fromkeys(ARTICLE_COLUMNS, "")
    row.update(values)
    return row


def extract_file(path: Path, source_row: pd.Series) -> list[dict[str, str]]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    heading = soup.select_one("h1")
    title = heading.get_text(" ", strip=True) if heading else str(source_row.get("title", ""))
    thread_url = str(source_row.get("url", "")).rstrip("/#")
    collected_at = str(source_row.get("collected_at", ""))
    rows: list[dict[str, str]] = []
    for number, message in enumerate(soup.select("li.message"), start=1):
        post_match = re.search(r"post-(\d+)", str(message.get("id", "")))
        content_element = message.select_one(".messageText")
        date_element = message.select_one(".datePermalink")
        if not post_match or content_element is None or date_element is None:
            continue
        published = parse_f319_date(date_element.get_text(" ", strip=True))
        if published is None or not DATA_START_DATE <= published.date() <= DATA_END_DATE:
            continue
        content = content_element.get_text(" ", strip=True)
        if not content:
            continue
        author_element = message.select_one(".username")
        author = author_element.get_text(" ", strip=True) if author_element else ""
        rows.append(
            article_row(
                source_type="social",
                source_name="f319",
                url=f"{thread_url}#post-{post_match.group(1)}",
                title=f"{title} - post {number}",
                content=content,
                author=author,
                published_at=published.astimezone(timezone.utc).isoformat(),
                collected_at=collected_at,
                ticker="HSG",
                keywords="HSG; Hoa Sen",
                interaction_available="false",
                raw_html_path=str(path.relative_to(DATA_DIR.parent)),
            )
        )
    return rows


def extract_f319_posts() -> pd.DataFrame:
    ensure_dirs()
    source_path = DATA_DIR / "raw" / "social" / "f319.csv"
    raw_dir = DATA_DIR / "raw_html" / "social" / "f319"
    output_path = DATA_DIR / "raw" / "social" / "f319_posts.csv"
    if not source_path.exists() or not raw_dir.exists():
        if output_path.exists():
            return pd.read_csv(output_path, dtype=str).fillna("")
        return pd.DataFrame(columns=ARTICLE_COLUMNS)
    source = pd.read_csv(source_path, dtype=str).fillna("")
    by_filename = {
        Path(raw_path).name: row
        for _, row in source.iterrows()
        if (raw_path := str(row.get("raw_html_path", "")))
    }
    rows: list[dict[str, str]] = []
    for path in sorted(raw_dir.glob("*.html")):
        source_row = by_filename.get(path.name)
        if source_row is not None:
            rows.extend(extract_file(path, source_row))
    frame = pd.DataFrame(rows, columns=ARTICLE_COLUMNS).fillna("")
    if not frame.empty:
        frame = frame.drop_duplicates(subset=["url"], keep="last")
        frame = frame.sort_values("published_at", kind="stable").reset_index(drop=True)
    frame.to_csv(output_path, index=False, encoding="utf-8-sig")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Split saved F319 thread HTML into posts.")
    parser.parse_args()
    frame = extract_f319_posts()
    print(f"Extracted {len(frame)} F319 posts from saved HTML.")


if __name__ == "__main__":
    main()
