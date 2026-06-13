from __future__ import annotations

import re


def parse_interaction_count(value) -> float:
    text = str(value or "").strip().lower()
    if not text:
        return 0.0
    multiplier = 1.0
    if "k" in text or "nghìn" in text or "ngan" in text:
        multiplier = 1_000.0
    elif "m" in text or "triệu" in text or "trieu" in text:
        multiplier = 1_000_000.0
    match = re.search(r"[-+]?\d+(?:[.,]\d+)?", text)
    if not match:
        return 0.0
    number = match.group(0)
    if "," in number and "." in number:
        number = number.replace(",", "")
    elif "," in number:
        number = number.replace(",", ".")
    try:
        return float(number) * multiplier
    except ValueError:
        return 0.0
