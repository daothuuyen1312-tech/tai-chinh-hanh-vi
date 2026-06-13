from __future__ import annotations

import argparse

import pandas as pd

from src.common import DATA_DIR, OUTPUT_DIR, available_output_path, ensure_dirs

POSITIVE_TERMS = {
    "tăng",
    "tăng mạnh",
    "lãi",
    "lợi nhuận tăng",
    "vượt kế hoạch",
    "khởi sắc",
    "tích cực",
    "mua",
    "gom",
    "trần",
    "bứt phá",
    "phục hồi",
    "tăng trưởng",
    "cổ tức",
}

NEGATIVE_TERMS = {
    "giảm",
    "lỗ",
    "sụt giảm",
    "tiêu cực",
    "bán tháo",
    "xả",
    "sàn",
    "nợ",
    "thua lỗ",
    "áp lực",
    "rủi ro",
    "điều tra",
    "khó khăn",
    "lao dốc",
}


def score_text(text: str) -> tuple[str, float, float]:
    lower = str(text or "").lower()
    pos = sum(1 for term in POSITIVE_TERMS if term in lower)
    neg = sum(1 for term in NEGATIVE_TERMS if term in lower)
    total = pos + neg
    raw_score = 0.0 if total == 0 else (pos - neg) / total
    if raw_score > 0.2:
        label = "positive"
    elif raw_score < -0.2:
        label = "negative"
    else:
        label = "neutral"
    confidence = min(0.95, 0.5 + abs(raw_score) * 0.45 + min(total, 5) * 0.04)
    if total == 0:
        confidence = 0.45
    return label, round(confidence, 4), round(raw_score, 4)


def create_labeling_file() -> pd.DataFrame:
    ensure_dirs()
    input_path = DATA_DIR / "processed" / "articles_clean.csv"
    if not input_path.exists():
        raise FileNotFoundError("Run src.preprocess.prepare_articles first.")
    frame = pd.read_csv(input_path, dtype=str).fillna("")
    labels = frame["clean_text"].map(score_text)
    frame["auto_label"] = labels.map(lambda value: value[0])
    frame["manual_label"] = frame["auto_label"]
    frame["label_confidence"] = labels.map(lambda value: value[1])
    frame["sentiment_score_rule"] = labels.map(lambda value: value[2])
    columns = [
        "source_type",
        "source_name",
        "published_date",
        "url",
        "title",
        "clean_text",
        "auto_label",
        "manual_label",
        "label_confidence",
        "sentiment_score_rule",
    ]
    output = frame[columns]
    csv_path = DATA_DIR / "processed" / "finetune_labeling.csv"
    xlsx_path = available_output_path(OUTPUT_DIR / "excel" / "finetune_labeling.xlsx")
    output.to_csv(csv_path, index=False, encoding="utf-8-sig")
    output.to_excel(xlsx_path, index=False)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Create rule-based sentiment labels.")
    parser.parse_args()
    frame = create_labeling_file()
    print(f"Created labeling file with {len(frame)} rows.")


if __name__ == "__main__":
    main()
