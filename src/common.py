from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DATA_START_DATE = date(2016, 1, 1)
DATA_END_DATE = date(2026, 12, 31)

ARTICLE_COLUMNS = [
    "source_type",
    "source_name",
    "url",
    "title",
    "content",
    "author",
    "published_at",
    "collected_at",
    "ticker",
    "keywords",
    "likes",
    "comments",
    "views",
    "shares",
    "interaction_available",
    "raw_html_path",
]


def ensure_dirs() -> None:
    for path in [
        DATA_DIR / "raw" / "news",
        DATA_DIR / "raw" / "social",
        DATA_DIR / "processed",
        DATA_DIR / "state",
        OUTPUT_DIR / "excel",
        OUTPUT_DIR / "charts",
        OUTPUT_DIR / "evidence",
        OUTPUT_DIR / "models",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def available_output_path(path: Path) -> Path:
    """Return the requested path unless it is locked, then use a timestamped sibling."""
    if not path.exists():
        return path
    try:
        with path.open("a+b"):
            return path
    except PermissionError:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return path.with_name(f"{path.stem}_{stamp}{path.suffix}")
