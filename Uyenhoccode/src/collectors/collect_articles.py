from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sqlite3
import time
import unicodedata
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote_plus, urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import pandas as pd

from src.common import (
    ARTICLE_COLUMNS,
    DATA_DIR,
    DATA_END_DATE,
    DATA_START_DATE,
    ensure_dirs,
)
from src.preprocess.text_cleaning import is_relevant_hsg, normalize_vietnamese

USER_AGENT = "Mozilla/5.0 (compatible; HSGResearchCollector/1.0)"
F247_SEARCH_TERMS = (
    "HSG",
    '"Hoa Sen"',
    "Hoa Sen",
    "ton Hoa Sen",
    "Le Phuoc Vu",
)
GOOGLE_NEWS_TERMS = (
    '"HSG" "Hoa Sen"',
    '"co phieu HSG"',
    '"Tap doan Hoa Sen"',
    '"Hoa Sen Group"',
    '"ton Hoa Sen"',
    '"Le Phuoc Vu" HSG',
    '"Hoa Sen Home"',
    '"loi nhuan" "Hoa Sen"',
    '"thep Hoa Sen"',
    '"co tuc HSG"',
    '"HSG" "loi nhuan"',
    '"HSG" "co phieu"',
    '"cổ phiếu HSG"',
    '"Tập đoàn Hoa Sen"',
    '"tôn Hoa Sen"',
    '"Lê Phước Vũ" HSG',
    '"lợi nhuận" "Hoa Sen"',
    '"thép Hoa Sen"',
    '"cổ tức HSG"',
    '"báo cáo tài chính HSG"',
    '"đại hội cổ đông HSG"',
    '"kết quả kinh doanh HSG"',
    "site:cafef.vn HSG",
    "site:vietstock.vn HSG",
    "site:nguoiquansat.vn HSG",
    "site:24hmoney.vn HSG",
    'site:baodautu.vn "Hoa Sen"',
    "site:vneconomy.vn HSG",
    "site:vietnamfinance.vn HSG",
    "site:tinnhanhchungkhoan.vn HSG",
    '"Hoa Sen Group" "cổ phiếu"',
    '"Tập đoàn Hoa Sen" "cổ phiếu"',
    '"Tập đoàn Hoa Sen" "lợi nhuận"',
    '"Tập đoàn Hoa Sen" "doanh thu"',
    '"Tập đoàn Hoa Sen" "cổ tức"',
    '"Hoa Sen Home" "Tập đoàn Hoa Sen"',
    '"Lê Phước Vũ" "Hoa Sen"',
    '"mã HSG"',
    '"HSG" "Lê Phước Vũ"',
    '"HSG" "Hoa Sen Home"',
    '"HSG" "tôn mạ"',
    '"HSG" "thép"',
    '"HSG" "xuất khẩu"',
    '"HSG" "biên lợi nhuận"',
    '"HSG" "niên độ tài chính"',
    '"HSG" "HOSE"',
)


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        value = data.strip()
        if value:
            self.parts.append(value)


def html_to_text(value: str) -> str:
    parser = TextExtractor()
    parser.feed(html.unescape(str(value or "")))
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def source_slug(value: str) -> str:
    normalized = unicodedata.normalize("NFD", value.lower())
    ascii_value = "".join(
        character for character in normalized if unicodedata.category(character) != "Mn"
    ).replace("đ", "d")
    return re.sub(r"[^a-z0-9]+", "", ascii_value) or "google_news"


def within_data_period(value: datetime) -> bool:
    return DATA_START_DATE <= value.date() <= DATA_END_DATE


def collection_end_date() -> date:
    return min(DATA_END_DATE, date.today())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fetch_bytes(url: str, timeout: int = 30, attempts: int = 3) -> bytes:
    error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # Network errors vary by platform and remote server.
            error = exc
            if attempt + 1 < attempts:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {error}") from error


def empty_article(**values: str) -> dict[str, str]:
    row = dict.fromkeys(ARTICLE_COLUMNS, "")
    row.update(values)
    return row


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=ARTICLE_COLUMNS)
    try:
        frame = pd.read_csv(path, dtype=str).fillna("")
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=ARTICLE_COLUMNS)
    for column in ARTICLE_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame[ARTICLE_COLUMNS]


def write_incremental(path: Path, rows: list[dict[str, str]]) -> int:
    if not rows:
        return 0
    existing = load_csv(path)
    incoming = pd.DataFrame(rows, columns=ARTICLE_COLUMNS).fillna("")
    combined = pd.concat([existing, incoming], ignore_index=True)
    before = len(existing)
    combined = combined.drop_duplicates(subset=["url"], keep="last")
    combined = combined.sort_values(["published_at", "source_name"], kind="stable")
    combined.to_csv(path, index=False, encoding="utf-8-sig")
    return max(0, len(combined) - before)


class QueryState:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS collection_queries (
                query_key TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                result_count INTEGER NOT NULL,
                run_at TEXT NOT NULL
            )
            """
        )
        self.connection.commit()

    def completed(self, key: str) -> bool:
        row = self.connection.execute(
            "SELECT status FROM collection_queries WHERE query_key = ?", (key,)
        ).fetchone()
        return bool(row and row[0] == "success")

    def save(self, key: str, status: str, result_count: int) -> None:
        self.connection.execute(
            """
            INSERT INTO collection_queries(query_key, status, result_count, run_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(query_key) DO UPDATE SET
                status = excluded.status,
                result_count = excluded.result_count,
                run_at = excluded.run_at
            """,
            (key, status, result_count, utc_now()),
        )
        self.connection.commit()

    def save_many(self, rows: list[tuple[str, int]]) -> None:
        self.connection.executemany(
            """
            INSERT INTO collection_queries(query_key, status, result_count, run_at)
            VALUES (?, 'success', ?, ?)
            ON CONFLICT(query_key) DO UPDATE SET
                status = excluded.status,
                result_count = excluded.result_count,
                run_at = excluded.run_at
            """,
            [(key, count, utc_now()) for key, count in rows],
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()


def year_windows(start: date, end: date) -> list[tuple[date, date]]:
    windows = []
    for year in range(start.year, end.year + 1):
        window_start = max(start, date(year, 1, 1))
        window_end = min(end, date(year, 12, 31))
        windows.append((window_start, window_end))
    return windows


def month_windows(start: date, end: date) -> list[tuple[date, date]]:
    windows = []
    current = start.replace(day=1)
    while current <= end:
        if current.month == 12:
            next_month = date(current.year + 1, 1, 1)
        else:
            next_month = date(current.year, current.month + 1, 1)
        windows.append((max(start, current), min(end, next_month - timedelta(days=1))))
        current = next_month
    return windows


def parse_google_news(data: bytes, query: str, collected_at: str) -> list[dict[str, str]]:
    root = ElementTree.fromstring(data)
    rows: list[dict[str, str]] = []
    for item in root.findall("./channel/item"):
        title = html_to_text(item.findtext("title", ""))
        description = html_to_text(item.findtext("description", ""))
        link = item.findtext("link", "").strip()
        source_element = item.find("source")
        publisher = html_to_text(source_element.text if source_element is not None else "")
        try:
            published = parsedate_to_datetime(item.findtext("pubDate", ""))
        except (TypeError, ValueError):
            continue
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        published = published.astimezone(timezone.utc)
        if not link or not within_data_period(published):
            continue
        suffix = f" - {publisher}"
        if publisher and title.endswith(suffix):
            title = title[: -len(suffix)].strip()
        rows.append(
            empty_article(
                source_type="news",
                source_name=source_slug(publisher),
                url=link,
                title=title,
                content=description or title,
                published_at=published.isoformat(),
                collected_at=collected_at,
                ticker="HSG",
                keywords=query,
                interaction_available="false",
            )
        )
    return rows


def collect_google_news(state: QueryState, refresh: bool = False) -> int:
    output_path = DATA_DIR / "raw" / "news" / "google_news.csv"
    rows: list[dict[str, str]] = []
    completed: list[tuple[str, int]] = []
    collected_at = utc_now()
    for start, end in year_windows(DATA_START_DATE, collection_end_date()):
        before = end + timedelta(days=1)
        for term in GOOGLE_NEWS_TERMS:
            query = f"{term} after:{start.isoformat()} before:{before.isoformat()}"
            key = f"google_news|{query}"
            if state.completed(key) and not refresh:
                continue
            url = (
                "https://news.google.com/rss/search?"
                + urlencode({"q": query, "hl": "vi", "gl": "VN", "ceid": "VN:vi"})
            )
            try:
                found = parse_google_news(fetch_bytes(url), term, collected_at)
            except Exception:
                state.save(key, "failed", 0)
                continue
            rows.extend(found)
            completed.append((key, len(found)))
            time.sleep(0.15)
    added = write_incremental(output_path, rows)
    state.save_many(completed)
    return added


def existing_f247_identities() -> tuple[set[int], set[tuple[int, int]]]:
    post_ids: set[int] = set()
    topic_posts: set[tuple[int, int]] = set()
    for path in (DATA_DIR / "raw" / "social").glob("f247*.csv"):
        frame = load_csv(path)
        for url in frame["url"].astype(str):
            post_match = re.search(r"#post_(\d+)", url)
            if post_match:
                post_ids.add(int(post_match.group(1)))
            topic_match = re.search(r"/t/(?:[^/]+/)?(\d+)(?:\.json)?(?:$|[?#])", url)
            if topic_match and url.endswith(".json"):
                topic_posts.add((int(topic_match.group(1)), 1))
    return post_ids, topic_posts


def cached_f247_searches(raw_dir: Path) -> dict[tuple[str, int], tuple[dict, Path]]:
    cached: dict[tuple[str, int], tuple[dict, Path]] = {}
    for path in raw_dir.glob("search-*.json"):
        page_match = re.match(r"search-\d{6}-(\d+)-[a-f0-9]+\.json$", path.name)
        if not page_match:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        query = str(payload.get("grouped_search_result", {}).get("term", ""))
        if query:
            cached[(query, int(page_match.group(1)))] = (payload, path)
    return cached


def discover_f247_candidates(
    state: QueryState,
    wanted: int,
    refresh: bool = False,
    max_pages: int = 20,
) -> tuple[dict[int, dict], list[tuple[str, int]]]:
    existing_ids, existing_topic_posts = existing_f247_identities()
    candidates: dict[int, dict] = {}
    completed: list[tuple[str, int]] = []
    windows = month_windows(max(DATA_START_DATE, date(2020, 1, 1)), collection_end_date())
    raw_dir = DATA_DIR / "raw_html" / "social" / "f247"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache = cached_f247_searches(raw_dir)
    has_more: dict[str, bool] = {}

    for page in range(1, max_pages + 1):
        for term in F247_SEARCH_TERMS:
            for start, end in windows:
                before = end + timedelta(days=1)
                query = f"{term} after:{start.isoformat()} before:{before.isoformat()}"
                key = f"f247_search|{query}|page={page}"
                if page > 1 and not has_more.get(query, False):
                    continue
                cached = cache.get((query, page)) if not refresh else None
                if state.completed(key) and not refresh:
                    if cached:
                        payload = cached[0]
                        posts = payload.get("posts", [])
                        has_more[query] = bool(
                            posts
                            and payload.get("grouped_search_result", {}).get(
                                "more_full_page_results"
                            )
                        )
                    else:
                        has_more[query] = False
                    continue
                if cached:
                    payload, raw_path = cached
                else:
                    url = f"https://f247.com/search.json?q={quote_plus(query)}&page={page}"
                    try:
                        raw = fetch_bytes(url)
                        payload = json.loads(raw)
                    except Exception:
                        state.save(key, "failed", 0)
                        has_more[query] = False
                        continue
                    digest = hashlib.sha256(raw).hexdigest()[:16]
                    raw_path = raw_dir / f"search-{start:%Y%m}-{page}-{digest}.json"
                    raw_path.write_bytes(raw)
                topics = {topic["id"]: topic for topic in payload.get("topics", [])}
                posts = payload.get("posts", [])
                for post in posts:
                    post_id = int(post["id"])
                    identity = (int(post["topic_id"]), int(post.get("post_number", 1)))
                    if post_id in existing_ids or identity in existing_topic_posts:
                        continue
                    topic = topics.get(post["topic_id"], {})
                    title = str(topic.get("title") or "HSG discussion").strip()
                    if int(post.get("post_number", 1) or 1) > 1:
                        title = f"{title} - post {post.get('post_number')}"
                    content = html_to_text(post.get("blurb", ""))
                    clean_text = normalize_vietnamese(f"{title} {content}")
                    if len(clean_text) < 40 or not is_relevant_hsg(clean_text):
                        continue
                    candidates[post_id] = {
                        **post,
                        "topic": topic,
                        "query": term,
                        "raw_path": str(raw_path.relative_to(DATA_DIR.parent)),
                    }
                completed.append((key, len(posts)))
                has_more[query] = bool(
                    posts
                    and payload.get("grouped_search_result", {}).get(
                        "more_full_page_results"
                    )
                )
                if not cached:
                    time.sleep(0.12)
                if len(candidates) >= wanted:
                    return candidates, completed
        if not any(has_more.values()):
            break
    return candidates, completed


def collect_f247(
    state: QueryState,
    wanted: int,
    refresh: bool = False,
    max_pages: int = 20,
) -> int:
    if wanted <= 0:
        return 0
    candidates, completed = discover_f247_candidates(state, wanted, refresh, max_pages)
    output_path = DATA_DIR / "raw" / "social" / "f247_search.csv"
    rows: list[dict[str, str]] = []
    collected_at = utc_now()
    for candidate in candidates.values():
        topic = candidate.get("topic", {})
        topic_id = int(candidate["topic_id"])
        post_id = int(candidate["id"])
        post_number = int(candidate.get("post_number", 1) or 1)
        title = str(topic.get("title") or "HSG discussion").strip()
        if post_number > 1:
            title = f"{title} - post {post_number}"
        try:
            published = datetime.fromisoformat(
                str(candidate.get("created_at", "")).replace("Z", "+00:00")
            )
        except ValueError:
            continue
        if not within_data_period(published):
            continue
        slug = str(topic.get("slug") or topic_id)
        rows.append(
            empty_article(
                source_type="social",
                source_name="f247",
                url=f"https://f247.com/t/{slug}/{topic_id}#post_{post_id}",
                title=title,
                content=html_to_text(candidate.get("blurb", "")),
                author=str(candidate.get("username", "")),
                published_at=published.astimezone(timezone.utc).isoformat(),
                collected_at=collected_at,
                ticker="HSG",
                keywords=str(candidate.get("query", "HSG")),
                likes=str(candidate.get("like_count", 0) or 0),
                interaction_available="true",
                raw_html_path=str(candidate.get("raw_path", "")),
            )
        )
    added = write_incremental(output_path, rows)
    state.save_many(completed)
    return added


def current_clean_count() -> int:
    path = DATA_DIR / "processed" / "articles_clean.csv"
    if not path.exists():
        return 0
    try:
        return len(pd.read_csv(path, usecols=["url"]))
    except (ValueError, pd.errors.EmptyDataError):
        return 0


def current_raw_count() -> int:
    urls: set[str] = set()
    text_identities: set[tuple[str, str]] = set()
    for path in (DATA_DIR / "raw").rglob("*.csv"):
        frame = load_csv(path)
        for row in frame.itertuples(index=False):
            url = str(row.url).strip()
            if url:
                urls.add(url)
            else:
                text_identities.add(
                    (str(row.source_name).strip(), f"{row.title} {row.content}".strip())
                )
    return len(urls) + len(text_identities)


def current_merged_count() -> int:
    path = DATA_DIR / "processed" / "articles_merged.csv"
    if not path.exists():
        return 0
    try:
        return len(pd.read_csv(path, usecols=["url"]))
    except (ValueError, pd.errors.EmptyDataError):
        return 0


def collect_articles(
    target: int = 6000,
    refresh: bool = False,
    max_f247_pages: int = 20,
) -> tuple[int, int]:
    ensure_dirs()
    state = QueryState(DATA_DIR / "state" / "article_collection.sqlite")
    try:
        news_added = collect_google_news(state, refresh=refresh)
        pending = max(0, current_raw_count() - current_merged_count())
        current = current_clean_count() + int(pending * 0.8)
        wanted = max(0, int((target - current) * 1.1) + 50)
        social_added = collect_f247(
            state,
            wanted=wanted,
            refresh=refresh,
            max_pages=max_f247_pages,
        )
    finally:
        state.close()
    return news_added, social_added


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect HSG news and social posts from 2016 through 2026."
    )
    parser.add_argument("--target", type=int, default=6000)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--max-f247-pages", type=int, default=20)
    args = parser.parse_args()
    news, social = collect_articles(args.target, args.refresh, args.max_f247_pages)
    print(
        f"Collected {news} new news rows and {social} new F247 rows "
        f"for {DATA_START_DATE.isoformat()} through {DATA_END_DATE.isoformat()}."
    )


if __name__ == "__main__":
    main()
