from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.common import DATA_DIR, OUTPUT_DIR, available_output_path, ensure_dirs


START_DATE = pd.Timestamp("2016-01-01")
LAGS = [-20, -15, -10, -5, 0, 5, 10, 15, 20]


def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    base_cols = [
        "sentiment_score",
        "positive_ratio",
        "negative_ratio",
        "neutral_ratio",
        "article_count",
        "news_sentiment",
        "social_sentiment",
        "likes",
        "comments",
        "views",
        "shares",
    ]
    for col in base_cols:
        if col not in df.columns:
            df[col] = 0
    lagged = {}
    for lag in LAGS:
        suffix = "t" if lag == 0 else f"t{'+' if lag > 0 else ''}{lag}"
        shift_periods = abs(lag) if lag < 0 else -lag
        for col in base_cols:
            lagged[f"{col}_{suffix}"] = df[col].shift(shift_periods)
    return pd.concat([df, pd.DataFrame(lagged, index=df.index)], axis=1)


def fit_model(df: pd.DataFrame, name: str, target: str, variables: list[str]) -> tuple[pd.DataFrame, dict]:
    cols = [c for c in variables if c in df.columns]
    model_df = df[[target, *cols]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    y = pd.to_numeric(model_df[target], errors="coerce")
    x = model_df[cols].apply(pd.to_numeric, errors="coerce")
    valid = pd.concat([y, x], axis=1).dropna()
    y = valid[target]
    x = sm.add_constant(valid[cols], has_constant="add")
    model = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    table = pd.DataFrame({
        "model": name,
        "variable": model.params.index,
        "coef": model.params.values,
        "std_err_hac": model.bse.values,
        "t_value": model.tvalues.values,
        "p_value": model.pvalues.values,
        "ci_low": model.conf_int()[0].values,
        "ci_high": model.conf_int()[1].values,
    })
    summary = {
        "model": name,
        "target": target,
        "nobs": int(model.nobs),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "f_pvalue": float(model.f_pvalue) if np.isfinite(model.f_pvalue) else None,
    }
    for key, value in summary.items():
        table[key] = value
    return table, summary


def main() -> None:
    ensure_dirs()
    articles = pd.read_csv(DATA_DIR / "processed" / "sentiment_articles.csv")
    prices = pd.read_csv(DATA_DIR / "processed" / "hsg_ohlcv_daily.csv")
    daily = pd.read_csv(DATA_DIR / "processed" / "daily_sentiment.csv")

    articles["published_date"] = pd.to_datetime(articles["published_date"], errors="coerce")
    articles = articles[articles["published_date"] >= START_DATE].copy()
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices = prices[prices["date"] >= START_DATE].copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce")

    merged = prices.merge(daily, on="date", how="left").sort_values("date")
    sentiment_cols = [c for c in daily.columns if c != "date"]
    merged[sentiment_cols] = merged[sentiment_cols].fillna(0)
    merged = create_lag_features(merged)

    source_counts = (
        articles.groupby(["source_type", "source_name"], dropna=False)
        .size().rename("article_count").reset_index()
        .sort_values("article_count", ascending=False)
    )
    year_counts = (
        articles.assign(year=articles["published_date"].dt.year)
        .groupby(["year", "source_type"]).size().rename("article_count").reset_index()
    )
    label_counts = (
        articles.groupby(["source_type", "sentiment_label"]).size()
        .rename("article_count").reset_index()
    )
    label_counts["ratio_within_type"] = label_counts["article_count"] / label_counts.groupby("source_type")["article_count"].transform("sum")

    interaction_cols = ["likes", "comments", "views", "shares"]
    for col in interaction_cols:
        articles[col] = pd.to_numeric(articles[col], errors="coerce").fillna(0)
    interaction_coverage = pd.DataFrame([
        {
            "metric": col,
            "records_positive": int((articles[col] > 0).sum()),
            "coverage_ratio": float((articles[col] > 0).mean()),
            "total": float(articles[col].sum()),
        }
        for col in interaction_cols
    ])

    descriptive_cols = [
        "close", "volume", "daily_return", "log_return", "volume_change_pct",
        "volatility_proxy", "sentiment_score", "article_count", "positive_ratio",
        "negative_ratio", "news_sentiment", "social_sentiment", "comments", "views",
    ]
    descriptive_cols = [c for c in descriptive_cols if c in merged]
    analysis_values = merged[descriptive_cols].replace([np.inf, -np.inf], np.nan)
    descriptive = analysis_values.describe(percentiles=[.25, .5, .75]).T.reset_index().rename(columns={"index": "variable"})
    correlation = analysis_values.corr(numeric_only=True)

    model_specs = [
        ("M1_Kiem_soat", ["volume_change_pct", "volatility_proxy"]),
        ("M2_Cam_xuc_cung_ngay", ["sentiment_score_t", "article_count_t", "volume_change_pct", "volatility_proxy"]),
        ("M3_Cam_xuc_qua_khu", ["sentiment_score_t-5", "sentiment_score_t-10", "sentiment_score_t-15", "sentiment_score_t-20", "article_count_t", "volume_change_pct", "volatility_proxy"]),
        ("M4_Tach_kenh", ["news_sentiment_t", "social_sentiment_t", "article_count_t", "comments_t", "views_t", "volume_change_pct", "volatility_proxy"]),
        ("M5_Chieu_nguoc", ["sentiment_score_t+5", "sentiment_score_t+10", "sentiment_score_t+15", "sentiment_score_t+20", "article_count_t", "volume_change_pct", "volatility_proxy"]),
    ]
    regression_tables = []
    model_summaries = []
    for name, variables in model_specs:
        table, summary = fit_model(merged, name, "log_return", variables)
        regression_tables.append(table)
        model_summaries.append(summary)
    regressions = pd.concat(regression_tables, ignore_index=True)
    model_summary = pd.DataFrame(model_summaries)

    article_daily = merged[merged["article_count"] > 0]
    no_article_daily = merged[merged["article_count"] == 0]
    event_comparison = pd.DataFrame([
        {"group": "Co_bai_viet", "n_days": len(article_daily), "mean_log_return": article_daily["log_return"].mean(), "mean_abs_return": article_daily["log_return"].abs().mean(), "mean_volume": article_daily["volume"].mean()},
        {"group": "Khong_co_bai_viet", "n_days": len(no_article_daily), "mean_log_return": no_article_daily["log_return"].mean(), "mean_abs_return": no_article_daily["log_return"].abs().mean(), "mean_volume": no_article_daily["volume"].mean()},
    ])

    processed = DATA_DIR / "processed"
    merged.to_csv(processed / "price_sentiment_comparison.csv", index=False, encoding="utf-8-sig")
    regressions.to_csv(processed / "regression_results_detailed.csv", index=False, encoding="utf-8-sig")
    model_summary.to_csv(processed / "regression_model_summary.csv", index=False, encoding="utf-8-sig")
    source_counts.to_csv(processed / "source_counts.csv", index=False, encoding="utf-8-sig")
    year_counts.to_csv(processed / "year_counts.csv", index=False, encoding="utf-8-sig")
    descriptive.to_csv(processed / "descriptive_statistics.csv", index=False, encoding="utf-8-sig")

    excel_path = available_output_path(OUTPUT_DIR / "excel" / "research_evidence.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        source_counts.to_excel(writer, sheet_name="nguon_du_lieu", index=False)
        year_counts.to_excel(writer, sheet_name="du_lieu_theo_nam", index=False)
        label_counts.to_excel(writer, sheet_name="phan_bo_nhan", index=False)
        interaction_coverage.to_excel(writer, sheet_name="do_phu_tuong_tac", index=False)
        descriptive.to_excel(writer, sheet_name="thong_ke_mo_ta", index=False)
        correlation.to_excel(writer, sheet_name="tuong_quan")
        model_summary.to_excel(writer, sheet_name="tong_hop_mo_hinh", index=False)
        regressions.to_excel(writer, sheet_name="he_so_hoi_quy", index=False)
        event_comparison.to_excel(writer, sheet_name="so_sanh_ngay", index=False)
        merged.to_excel(writer, sheet_name="du_lieu_ghep", index=False)

    evidence_dir = OUTPUT_DIR / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    significant = regressions[(regressions["variable"] != "const") & (regressions["p_value"] < .10)]
    metadata = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "research_period": [str(prices["date"].min().date()), str(prices["date"].max().date())],
        "article_period": [str(articles["published_date"].min().date()), str(articles["published_date"].max().date())],
        "article_rows": int(len(articles)),
        "news_rows": int((articles["source_type"] == "news").sum()),
        "social_rows": int((articles["source_type"] == "social").sum()),
        "price_rows": int(len(prices)),
        "daily_sentiment_rows": int(len(daily)),
        "python": sys.version,
        "platform": platform.platform(),
        "sentiment_method": "rule_based_financial_lexicon",
        "significant_coefficients_p_lt_0_10": significant[["model", "variable", "coef", "p_value"]].to_dict("records"),
        "excel_evidence": str(excel_path),
    }
    metadata_path = available_output_path(evidence_dir / "analysis_metadata.json")
    software_path = available_output_path(evidence_dir / "software_evidence.txt")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    software_path.write_text(
        "\n".join([
            "MINH CHUNG PHAN MEM VA DU LIEU",
            f"Thoi diem tao: {metadata['generated_at']}",
            f"Python: {sys.version}",
            f"Nen tang: {platform.platform()}",
            f"So bai: {len(articles)}; news={metadata['news_rows']}; social={metadata['social_rows']}",
            f"So phien giao dich: {len(prices)}",
            "Thu vien: pandas, numpy, statsmodels (OLS voi sai so chuan HAC/Newey-West), matplotlib, seaborn.",
            "Sentiment trong lan chay nay: cham diem bang tu dien va quy tac tai chinh.",
        ]), encoding="utf-8"
    )
    print(f"Wrote research evidence to {excel_path} and {evidence_dir}.")


if __name__ == "__main__":
    main()
