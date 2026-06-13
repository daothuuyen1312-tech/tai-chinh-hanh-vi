from __future__ import annotations

import html
import re
import unicodedata


HSG_TERMS = (
    "hsg",
    "hoa sen",
    "tap doan hoa sen",
    "ton hoa sen",
    "le phuoc vu",
)


def normalize_vietnamese(text: str) -> str:
    value = html.unescape(str(text or ""))
    value = unicodedata.normalize("NFC", value)
    value = re.sub(r"https?://\S+|www\.\S+", " ", value, flags=re.IGNORECASE)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _without_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text.lower())
    return "".join(char for char in normalized if unicodedata.category(char) != "Mn").replace("đ", "d")


def is_relevant_hsg(text: str) -> bool:
    normalized = _without_accents(normalize_vietnamese(text))
    return any(term in normalized for term in HSG_TERMS)
