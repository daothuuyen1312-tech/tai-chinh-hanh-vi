from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
import traceback
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = Path(__file__).with_name("bao_cao_ket_qua_HSG.ipynb")


def markdown(source: str) -> dict:
    source = source.strip() + "\n"
    cell_id = hashlib.sha1(("markdown:" + source).encode("utf-8")).hexdigest()[:12]
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": source}


def code(source: str) -> dict:
    source = source.strip() + "\n"
    cell_id = hashlib.sha1(("code:" + source).encode("utf-8")).hexdigest()[:12]
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }


def build_notebook() -> dict:
    cells = [
        markdown(
            r"""
# BÁO CÁO KẾT QUẢ NGHIÊN CỨU HSG
## Ảnh hưởng của truyền thông và mạng xã hội đến biến động giá cổ phiếu

Notebook này tái lập phần bảng biểu và mô hình định lượng theo bố cục của báo cáo tham chiếu **“NHÓM 16 - GK TÀI CHÍNH HÀNH VI NÂNG CAO”**, nhưng toàn bộ số liệu được tính lại từ dữ liệu mới nhất đang lưu trong dự án.

**Đối tượng:** cổ phiếu HSG  
**Đơn vị hồi quy:** phiên giao dịch  
**Phương pháp chính:** OLS với sai số chuẩn HAC/Newey-West  
**Lưu ý:** kết quả cho biết **mối liên hệ thống kê**, không tự động chứng minh quan hệ nhân quả hay tạo thành khuyến nghị đầu tư.
"""
        ),
        markdown(
            r"""
### Cách chạy notebook

1. Mở file này trong VS Code hoặc Jupyter.
2. Chọn môi trường Python đã cài các thư viện trong `requirements.txt`.
3. Chọn **Run All**. Notebook tự tìm thư mục dự án khi được mở từ thư mục gốc hoặc từ `notebooks/`.

Các đầu vào chính:

- `data/processed/sentiment_articles.csv`: dữ liệu bài viết và nhãn cảm xúc.
- `data/processed/daily_sentiment.csv`: cảm xúc tổng hợp theo ngày.
- `data/processed/hsg_ohlcv_daily.csv`: giá và khối lượng HSG.
"""
        ),
        code(
            r"""
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda value: f"{value:,.4f}")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.figsize": (11, 5),
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "font.family": "DejaVu Sans",
})

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "data" / "processed").exists():
    if (PROJECT_ROOT.parent / "data" / "processed").exists():
        PROJECT_ROOT = PROJECT_ROOT.parent
    else:
        raise FileNotFoundError(
            "Không tìm thấy data/processed. Hãy mở notebook từ thư mục dự án hoặc notebooks/."
        )

DATA_DIR = PROJECT_ROOT / "data" / "processed"
print(f"Thư mục dự án: {PROJECT_ROOT}")
print(f"Phiên bản pandas: {pd.__version__}; statsmodels: {sm.__version__}")
"""
        ),
        markdown(
            r"""
## 1. Nạp dữ liệu và kiểm tra mẫu

Các biến lợi suất, thay đổi khối lượng và biên độ dao động được tính lại trực tiếp từ OHLCV để notebook không phụ thuộc vào các cột dẫn xuất cũ:

- $Return_t = Close_t / Close_{t-1} - 1$
- $LogReturn_t = \ln(Close_t / Close_{t-1})$
- $VolumeChange_t = Volume_t / Volume_{t-1} - 1$
- $VolatilityProxy_t = (High_t - Low_t) / Open_t$

`volume_change` được biểu diễn dưới dạng tỷ lệ thập phân: `0.10` nghĩa là khối lượng tăng 10%.
"""
        ),
        code(
            r"""
START_DATE = pd.Timestamp("2016-01-01")

articles = pd.read_csv(DATA_DIR / "sentiment_articles.csv", low_memory=False)
daily = pd.read_csv(DATA_DIR / "daily_sentiment.csv")
prices = pd.read_csv(DATA_DIR / "hsg_ohlcv_daily.csv")

articles["published_date"] = pd.to_datetime(articles["published_date"], errors="coerce")
articles = articles.loc[articles["published_date"] >= START_DATE].copy()

prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
price_cols = ["open", "high", "low", "close", "volume"]
prices[price_cols] = prices[price_cols].apply(pd.to_numeric, errors="coerce")
prices = (
    prices.dropna(subset=["date", *price_cols])
    .sort_values("date")
    .drop_duplicates("date", keep="last")
)
prices["daily_return"] = prices["close"].pct_change()
prices["log_return"] = np.log(prices["close"] / prices["close"].shift(1))
prices["volume_change"] = prices["volume"].pct_change()
prices["volatility_proxy"] = (
    (prices["high"] - prices["low"]) / prices["open"].replace(0, np.nan)
)
prices = prices.loc[prices["date"] >= START_DATE].copy()

daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
daily = daily.dropna(subset=["date"]).sort_values("date")
sentiment_cols = [column for column in daily.columns if column != "date"]
daily[sentiment_cols] = daily[sentiment_cols].apply(pd.to_numeric, errors="coerce")

merged = prices.merge(daily, on="date", how="left").sort_values("date").reset_index(drop=True)
merged[sentiment_cols] = merged[sentiment_cols].fillna(0)

audit = pd.DataFrame([
    {
        "Thành phần": "Bài viết sau lọc",
        "Số quan sát": len(articles),
        "Từ ngày": articles["published_date"].min().date(),
        "Đến ngày": articles["published_date"].max().date(),
    },
    {
        "Thành phần": "Ngày có dữ liệu cảm xúc",
        "Số quan sát": len(daily),
        "Từ ngày": daily["date"].min().date(),
        "Đến ngày": daily["date"].max().date(),
    },
    {
        "Thành phần": "Phiên giao dịch dùng phân tích",
        "Số quan sát": len(merged),
        "Từ ngày": merged["date"].min().date(),
        "Đến ngày": merged["date"].max().date(),
    },
])
display(audit)
"""
        ),
        code(
            r"""
news_rows = int((articles["source_type"] == "news").sum())
social_rows = int((articles["source_type"] == "social").sum())
days_with_articles = int((merged["article_count"] > 0).sum())

overview = pd.DataFrame({
    "Chỉ tiêu": [
        "Tổng số bài",
        "Bài báo chí",
        "Bài mạng xã hội/diễn đàn",
        "Số phiên giao dịch",
        "Phiên có ít nhất một bài",
        "Tỷ lệ phiên có bài",
    ],
    "Giá trị": [
        len(articles), news_rows, social_rows, len(merged), days_with_articles,
        days_with_articles / len(merged),
    ],
})
display(overview)
"""
        ),
        markdown(
            r"""
## 2. Cơ cấu nguồn dữ liệu

Bảng và biểu đồ sau cho biết nguồn nào chi phối mẫu. Nếu một diễn đàn chiếm tỷ trọng lớn, chỉ số cảm xúc tổng hợp sẽ phản ánh diễn đàn đó nhiều hơn tiếng nói chung của toàn thị trường.
"""
        ),
        code(
            r"""
source_counts = (
    articles.groupby(["source_type", "source_name"], dropna=False)
    .size().rename("Số bài").reset_index()
    .sort_values("Số bài", ascending=False)
)
source_counts["Tỷ trọng"] = source_counts["Số bài"] / source_counts["Số bài"].sum()
display(source_counts.head(15))

top_sources = source_counts.head(12).sort_values("Số bài")
colors = top_sources["source_type"].map({"news": "#4472C4", "social": "#ED7D31"})
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top_sources["source_name"], top_sources["Số bài"], color=colors)
ax.set_title("Hình 1. Mười hai nguồn có số bài lớn nhất")
ax.set_xlabel("Số bài")
ax.set_ylabel("Nguồn")
for container in ax.containers:
    ax.bar_label(container, fmt="%.0f", padding=3)
plt.tight_layout()
"""
        ),
        markdown(
            r"""
## 3. Độ phủ theo thời gian

Số bài tăng hoặc giảm qua năm có thể phản ánh đồng thời sự thay đổi chú ý của nhà đầu tư và khả năng truy cập kho lưu trữ của từng nguồn. Vì vậy, không nên xem toàn bộ biến động số bài là một hiện tượng kinh tế thuần túy.
"""
        ),
        code(
            r"""
year_counts = (
    articles.assign(Năm=articles["published_date"].dt.year)
    .groupby(["Năm", "source_type"]).size().rename("Số bài").reset_index()
)
year_pivot = (
    year_counts.pivot(index="Năm", columns="source_type", values="Số bài")
    .fillna(0).astype(int)
)
for column in ["news", "social"]:
    if column not in year_pivot:
        year_pivot[column] = 0
year_pivot["Tổng"] = year_pivot[["news", "social"]].sum(axis=1)
display(year_pivot.reset_index())

year_pivot[["news", "social"]].plot(
    kind="bar", stacked=True, figsize=(11, 5), color=["#4472C4", "#ED7D31"]
)
plt.title("Hình 2. Số bài theo năm và loại nguồn")
plt.xlabel("Năm")
plt.ylabel("Số bài")
plt.legend(["Báo chí", "Mạng xã hội/diễn đàn"])
plt.xticks(rotation=0)
plt.tight_layout()
"""
        ),
        markdown(
            r"""
## 4. Phân bố nhãn cảm xúc

Điểm cảm xúc được tạo bởi từ điển và quy tắc tài chính trong pipeline hiện tại. Ba nhãn gồm `positive`, `neutral`, `negative`; đây là nhãn tự động, chưa phải ground truth do con người xác nhận.
"""
        ),
        code(
            r"""
label_order = ["negative", "neutral", "positive"]
label_counts = (
    articles.groupby(["source_type", "sentiment_label"]).size()
    .rename("Số bài").reset_index()
)
label_counts["Tỷ lệ trong loại nguồn"] = (
    label_counts["Số bài"] / label_counts.groupby("source_type")["Số bài"].transform("sum")
)
display(label_counts.sort_values(["source_type", "sentiment_label"]))

overall_labels = articles["sentiment_label"].value_counts().reindex(label_order, fill_value=0)
overall_table = pd.DataFrame({
    "Nhãn": overall_labels.index,
    "Số bài": overall_labels.values,
    "Tỷ lệ": overall_labels.values / overall_labels.sum(),
})
display(overall_table)

palette = {"negative": "#C00000", "neutral": "#A5A5A5", "positive": "#70AD47"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.countplot(
    data=articles, x="sentiment_label", order=label_order,
    palette=palette, ax=axes[0], hue="sentiment_label", legend=False,
)
axes[0].set_title("Hình 3a. Phân bố nhãn toàn mẫu")
axes[0].set_xlabel("Nhãn cảm xúc")
axes[0].set_ylabel("Số bài")

cross = pd.crosstab(articles["source_type"], articles["sentiment_label"])
cross = cross.reindex(columns=label_order, fill_value=0)
cross.plot(kind="bar", stacked=True, color=[palette[x] for x in label_order], ax=axes[1])
axes[1].set_title("Hình 3b. Nhãn theo loại nguồn")
axes[1].set_xlabel("Loại nguồn")
axes[1].set_ylabel("Số bài")
axes[1].tick_params(axis="x", rotation=0)
axes[1].legend(title="Nhãn")
plt.tight_layout()
"""
        ),
        markdown(
            r"""
## 5. Diễn biến giá, khối lượng và cảm xúc

Đồ thị chuỗi thời gian giúp nhận diện xu hướng và các giai đoạn biến động mạnh. Đường cảm xúc được làm mượt 20 phiên để dễ đọc; hồi quy vẫn sử dụng dữ liệu ngày chưa làm mượt.
"""
        ),
        code(
            r"""
plot_df = merged.copy()
plot_df["sentiment_ma20"] = plot_df["sentiment_score"].rolling(20, min_periods=1).mean()
plot_df["article_ma20"] = plot_df["article_count"].rolling(20, min_periods=1).mean()

fig, axes = plt.subplots(4, 1, figsize=(13, 13), sharex=True)
axes[0].plot(plot_df["date"], plot_df["close"], color="#4472C4", linewidth=1.2)
axes[0].set_title("Hình 4. Giá đóng cửa HSG")
axes[0].set_ylabel("Giá đóng cửa")

axes[1].fill_between(plot_df["date"], plot_df["volume"], color="#A5A5A5", alpha=0.8)
axes[1].set_title("Khối lượng giao dịch")
axes[1].set_ylabel("Khối lượng")

axes[2].plot(plot_df["date"], plot_df["sentiment_ma20"], color="#70AD47")
axes[2].axhline(0, color="black", linewidth=0.8)
axes[2].set_title("Điểm cảm xúc bình quân trượt 20 phiên")
axes[2].set_ylabel("Sentiment")

axes[3].plot(plot_df["date"], plot_df["log_return"], color="#ED7D31", alpha=0.75)
axes[3].axhline(0, color="black", linewidth=0.8)
axes[3].set_title("Lợi suất logarit theo ngày")
axes[3].set_ylabel("Log return")
axes[3].set_xlabel("Ngày")
plt.tight_layout()
"""
        ),
        markdown(
            r"""
## 6. Thống kê mô tả

`sentiment_score = 0` ở phiên không có bài được hiểu là trạng thái không quan sát thấy tín hiệu cảm xúc. Quy ước này giữ đầy đủ chuỗi phiên nhưng có thể làm hệ số cảm xúc bị co về 0; đây là một hạn chế cần lưu ý.
"""
        ),
        code(
            r"""
descriptive_cols = [
    "close", "volume", "log_return", "volume_change", "volatility_proxy",
    "sentiment_score", "article_count", "positive_ratio", "negative_ratio",
    "news_sentiment", "social_sentiment", "comments", "views",
]
analysis_values = merged[descriptive_cols].replace([np.inf, -np.inf], np.nan)
descriptive = (
    analysis_values.describe(percentiles=[0.25, 0.50, 0.75]).T
    .reset_index().rename(columns={"index": "Biến"})
)
display(descriptive)
"""
        ),
        markdown(
            r"""
## 7. Ma trận tương quan

Tương quan chỉ mô tả mức đồng biến tuyến tính giữa từng cặp biến. Nó không kiểm soát biến khác, không xử lý trình tự thời gian và không chứng minh nguyên nhân - kết quả.
"""
        ),
        code(
            r"""
corr_cols = [
    "log_return", "volume_change", "volatility_proxy", "sentiment_score",
    "positive_ratio", "negative_ratio", "article_count",
    "news_sentiment", "social_sentiment",
]
corr = merged[corr_cols].replace([np.inf, -np.inf], np.nan).corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
    linewidths=0.5, square=True, ax=ax,
)
ax.set_title("Hình 5. Tương quan giữa lợi suất, giao dịch và cảm xúc")
plt.tight_layout()
"""
        ),
        markdown(
            r"""
## 8. Thiết kế mô hình OLS-HAC

Biến phụ thuộc của cả năm mô hình là $LogReturn_t$. Sai số chuẩn HAC/Newey-West với `maxlags=5` được dùng để suy luận thống kê bền vững hơn trước phương sai thay đổi và tự tương quan ngắn hạn.

### Năm đặc tả

- **M1 - Kiểm soát:** thay đổi khối lượng và biên độ dao động trong ngày.
- **M2 - Cảm xúc cùng ngày:** thêm điểm cảm xúc và số bài tại ngày $t$.
- **M3 - Cảm xúc quá khứ:** dùng sentiment tại $t-5$, $t-10$, $t-15$, $t-20$ để kiểm tra khả năng giải thích lợi suất hiện tại.
- **M4 - Tách kênh:** tách cảm xúc báo chí và mạng xã hội, đồng thời kiểm soát comments và views.
- **M5 - Chiều ngược:** dùng sentiment tương lai $t+5$ đến $t+20$ như một chẩn đoán xem lợi suất hiện tại có đi trước thảo luận sau đó hay không. **M5 không phải mô hình dự báo và không được dùng cho giao dịch.**

Hệ số $\beta$ của sentiment cho biết log return kỳ vọng thay đổi bao nhiêu khi điểm cảm xúc tăng 1 đơn vị, giữ các biến khác không đổi. Vì log return ở dạng thập phân, $100\beta$ xấp xỉ mức thay đổi theo **điểm phần trăm**.
"""
        ),
        code(
            r"""
LAGS = [-20, -15, -10, -5, 0, 5, 10, 15, 20]
BASE_LAG_COLS = [
    "sentiment_score", "positive_ratio", "negative_ratio", "neutral_ratio",
    "article_count", "news_sentiment", "social_sentiment",
    "likes", "comments", "views", "shares",
]

def create_lag_features(frame):
    frame = frame.sort_values("date").copy()
    for column in BASE_LAG_COLS:
        if column not in frame:
            frame[column] = 0.0
    lagged = {}
    for lag in LAGS:
        suffix = "t" if lag == 0 else f"t{'+' if lag > 0 else ''}{lag}"
        shift_periods = abs(lag) if lag < 0 else -lag
        for column in BASE_LAG_COLS:
            lagged[f"{column}_{suffix}"] = frame[column].shift(shift_periods)
    return pd.concat([frame, pd.DataFrame(lagged, index=frame.index)], axis=1)

def fit_model(frame, name, target, variables):
    model_data = (
        frame[[target, *variables]]
        .replace([np.inf, -np.inf], np.nan)
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
    )
    y = model_data[target]
    X = sm.add_constant(model_data[variables], has_constant="add")
    result = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    conf = result.conf_int()
    detail = pd.DataFrame({
        "model": name,
        "variable": result.params.index,
        "coef": result.params.values,
        "std_err_hac": result.bse.values,
        "t_value": result.tvalues.values,
        "p_value": result.pvalues.values,
        "ci_low": conf[0].values,
        "ci_high": conf[1].values,
    })
    summary = {
        "model": name,
        "nobs": int(result.nobs),
        "r_squared": result.rsquared,
        "adj_r_squared": result.rsquared_adj,
        "f_pvalue": result.f_pvalue,
        "aic": result.aic,
        "bic": result.bic,
    }
    return result, detail, summary

model_data = create_lag_features(merged)
MODEL_SPECS = {
    "M1_Kiem_soat": ["volume_change", "volatility_proxy"],
    "M2_Cam_xuc_cung_ngay": [
        "sentiment_score_t", "article_count_t", "volume_change", "volatility_proxy",
    ],
    "M3_Cam_xuc_qua_khu": [
        "sentiment_score_t-5", "sentiment_score_t-10", "sentiment_score_t-15",
        "sentiment_score_t-20", "article_count_t", "volume_change", "volatility_proxy",
    ],
    "M4_Tach_kenh": [
        "news_sentiment_t", "social_sentiment_t", "article_count_t",
        "comments_t", "views_t", "volume_change", "volatility_proxy",
    ],
    "M5_Chieu_nguoc": [
        "sentiment_score_t+5", "sentiment_score_t+10", "sentiment_score_t+15",
        "sentiment_score_t+20", "article_count_t", "volume_change", "volatility_proxy",
    ],
}

models = {}
detail_tables = []
summary_rows = []
for model_name, variables in MODEL_SPECS.items():
    result, detail, summary = fit_model(model_data, model_name, "log_return", variables)
    models[model_name] = result
    detail_tables.append(detail)
    summary_rows.append(summary)

regression_detail = pd.concat(detail_tables, ignore_index=True)
model_summary = pd.DataFrame(summary_rows)
display(model_summary)
"""
        ),
        markdown(
            r"""
### Cách đọc bảng tổng hợp

- `nobs`: số phiên thực sự được dùng sau khi loại giá trị thiếu/vô hạn.
- `r_squared`: tỷ lệ biến thiên của lợi suất được mô hình giải thích trong mẫu.
- `adj_r_squared`: $R^2$ đã điều chỉnh theo số biến.
- `f_pvalue`: kiểm định các hệ số dốc đồng thời bằng 0.
- `AIC/BIC`: tiêu chí so sánh tương đối; thấp hơn thường được ưu tiên khi các mô hình dùng cùng dữ liệu và biến phụ thuộc.

$R^2$ thấp là phổ biến với lợi suất ngày. Một mô hình có hệ số có ý nghĩa nhưng $R^2$ thấp chỉ nói rằng biến đó có liên hệ trung bình với lợi suất; phần lớn dao động từng ngày vẫn đến từ yếu tố khác.
"""
        ),
        code(
            r"""
def significance_star(p_value):
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""

regression_display = regression_detail.copy()
regression_display["sig"] = regression_display["p_value"].map(significance_star)
significant = regression_display.loc[
    (regression_display["variable"] != "const")
    & (regression_display["p_value"] < 0.10)
].copy()
significant["Tác động xấp xỉ (điểm %)"] = significant["coef"] * 100
display(significant[
    ["model", "variable", "coef", "std_err_hac", "p_value", "sig", "ci_low", "ci_high",
     "Tác động xấp xỉ (điểm %)"]
])
print("Quy ước: *** p<1%; ** p<5%; * p<10%.")
"""
        ),
        markdown(
            r"""
## 9. Kết quả trọng tâm: M2 và M4

M2 trả lời câu hỏi tổng quát: cảm xúc tích cực hơn trong cùng ngày có đi cùng lợi suất cao hơn không? M4 trả lời câu hỏi chi tiết hơn: tín hiệu đến từ báo chí hay từ mạng xã hội/diễn đàn?
"""
        ),
        code(
            r"""
for selected_model in ["M2_Cam_xuc_cung_ngay", "M4_Tach_kenh"]:
    table = regression_display.loc[
        regression_display["model"] == selected_model,
        ["variable", "coef", "std_err_hac", "t_value", "p_value", "sig", "ci_low", "ci_high"],
    ]
    print(f"\n{selected_model}")
    display(table)
"""
        ),
        code(
            r"""
sentiment_variables = [
    "sentiment_score_t", "sentiment_score_t-5", "sentiment_score_t-10",
    "sentiment_score_t-15", "sentiment_score_t-20", "news_sentiment_t",
    "social_sentiment_t", "sentiment_score_t+5", "sentiment_score_t+10",
    "sentiment_score_t+15", "sentiment_score_t+20",
]
coef_plot = regression_detail.loc[
    regression_detail["variable"].isin(sentiment_variables)
].copy()
coef_plot["label"] = coef_plot["model"] + " | " + coef_plot["variable"]
coef_plot = coef_plot.sort_values("coef")

fig, ax = plt.subplots(figsize=(11, 7))
xerr = np.vstack([
    coef_plot["coef"] - coef_plot["ci_low"],
    coef_plot["ci_high"] - coef_plot["coef"],
])
ax.errorbar(
    coef_plot["coef"], coef_plot["label"], xerr=xerr,
    fmt="o", color="#4472C4", ecolor="#7F7F7F", capsize=3,
)
ax.axvline(0, color="#C00000", linestyle="--", linewidth=1)
ax.set_title("Hình 6. Hệ số cảm xúc và khoảng tin cậy 95%")
ax.set_xlabel("Hệ số ước lượng")
ax.set_ylabel("")
plt.tight_layout()
"""
        ),
        markdown(
            r"""
## 10. Đánh giá giả thuyết

- **H1:** cảm xúc tích cực hơn đồng biến với lợi suất HSG cùng ngày.
- **H2:** mức chú ý/tương tác cao hơn có liên hệ với hoạt động hoặc biến động thị trường.
- **H3:** cảm xúc mạng xã hội phản ứng mạnh hơn cảm xúc báo chí.
- **H4:** cảm xúc quá khứ 5-20 phiên có khả năng giải thích lợi suất hiện tại.

Đánh giá bên dưới được tạo tự động từ p-value của lần chạy hiện tại.
"""
        ),
        code(
            r"""
def row_for(model, variable):
    return regression_detail.loc[
        (regression_detail["model"] == model)
        & (regression_detail["variable"] == variable)
    ].iloc[0]

m2_sent = row_for("M2_Cam_xuc_cung_ngay", "sentiment_score_t")
m2_count = row_for("M2_Cam_xuc_cung_ngay", "article_count_t")
m4_news = row_for("M4_Tach_kenh", "news_sentiment_t")
m4_social = row_for("M4_Tach_kenh", "social_sentiment_t")
lag_rows = regression_detail.loc[
    (regression_detail["model"] == "M3_Cam_xuc_qua_khu")
    & regression_detail["variable"].str.startswith("sentiment_score_t-")
]

h1 = "Ủng hộ" if (m2_sent["coef"] > 0 and m2_sent["p_value"] < 0.05) else "Chưa ủng hộ"
h2 = "Ủng hộ một phần" if m2_count["p_value"] < 0.10 else "Chưa ủng hộ"
if m4_social["p_value"] < 0.05 and abs(m4_social["coef"]) > abs(m4_news["coef"]):
    h3 = "Ủng hộ có điều kiện"
else:
    h3 = "Chưa ủng hộ rõ"
if (lag_rows["p_value"] < 0.05).any():
    h4 = "Có bằng chứng ở mức 5%"
elif (lag_rows["p_value"] < 0.10).any():
    h4 = "Chỉ có tín hiệu biên ở mức 10%"
else:
    h4 = "Không được ủng hộ"

hypotheses = pd.DataFrame([
    {"Giả thuyết": "H1", "Kết luận": h1,
     "Bằng chứng": f"M2 sentiment: beta={m2_sent['coef']:.6f}, p={m2_sent['p_value']:.4f}"},
    {"Giả thuyết": "H2", "Kết luận": h2,
     "Bằng chứng": f"M2 số bài: beta={m2_count['coef']:.6f}, p={m2_count['p_value']:.4f}"},
    {"Giả thuyết": "H3", "Kết luận": h3,
     "Bằng chứng": (
         f"News beta={m4_news['coef']:.6f}, p={m4_news['p_value']:.4f}; "
         f"Social beta={m4_social['coef']:.6f}, p={m4_social['p_value']:.4f}"
     )},
    {"Giả thuyết": "H4", "Kết luận": h4,
     "Bằng chứng": "p nhỏ nhất của sentiment trễ = " + f"{lag_rows['p_value'].min():.4f}"},
])
display(hypotheses)
"""
        ),
        markdown(
            r"""
## 11. Ý nghĩa đầy đủ của mô hình

### 11.1. Ý nghĩa kinh tế của hệ số

Nếu hệ số `sentiment_score_t` bằng 0,008, khi điểm cảm xúc tăng 1 đơn vị thì log return kỳ vọng tăng khoảng 0,8 điểm phần trăm, giữ số bài, thay đổi khối lượng và biên độ dao động không đổi. Đây là tác động trung bình trong mẫu, không có nghĩa mọi ngày sentiment tăng đều làm giá tăng đúng mức đó.

Hệ số `article_count_t` đo phần thay đổi lợi suất gắn với thêm một bài trong cùng ngày. Quan hệ được giả định tuyến tính; nếu số bài có phân phối rất lệch, nghiên cứu mở rộng nên kiểm tra `log(1 + article_count)` hoặc winsorization.

### 11.2. Ý nghĩa thống kê

- **p-value nhỏ** cho thấy dữ liệu ít phù hợp với giả thuyết hệ số bằng 0, với điều kiện mô hình được đặc tả đúng.
- **Khoảng tin cậy 95%** không chứa 0 thường tương ứng ý nghĩa ở mức 5%.
- **HAC/Newey-West** điều chỉnh sai số chuẩn, không làm hệ số OLS trở thành quan hệ nhân quả và không chữa được biến bỏ sót.

### 11.3. Ý nghĩa của M3 và M5

M3 kiểm tra tín hiệu quá khứ. Nếu các hệ số trễ không ổn định hoặc chỉ có ý nghĩa biên, chưa có bằng chứng về khả năng dự báo bền vững ở 5-20 phiên. M5 chỉ là phép chẩn đoán chiều thời gian: sentiment tương lai tuyệt đối không được đưa vào hệ thống dự báo thực tế.

### 11.4. Vì sao $R^2$ thấp vẫn có thể chấp nhận

Lợi suất ngày chứa nhiều nhiễu và chịu tác động của thị trường chung, ngành thép, giá nguyên liệu, tỷ giá, lãi suất, thông tin doanh nghiệp và dòng tiền. Sentiment chỉ là một mảnh thông tin. $R^2$ thấp cho thấy mô hình không dự báo tốt từng phiên, dù một số hệ số vẫn có thể mô tả mối liên hệ trung bình có ý nghĩa.
"""
        ),
        code(
            r"""
def effect_sentence(label, row):
    direction = "tăng" if row["coef"] > 0 else "giảm"
    return (
        f"{label}: beta={row['coef']:.6f}, p={row['p_value']:.4f}. "
        f"Khi biến tăng 1 đơn vị, log return kỳ vọng {direction} khoảng "
        f"{abs(row['coef']) * 100:.3f} điểm phần trăm, giữ các biến khác không đổi."
    )

print(effect_sentence("Cảm xúc tổng cùng ngày", m2_sent))
print(effect_sentence("Cảm xúc báo chí cùng ngày", m4_news))
print(effect_sentence("Cảm xúc xã hội cùng ngày", m4_social))
print(effect_sentence("Số bài cùng ngày", m2_count))
"""
        ),
        markdown(
            r"""
## 12. So sánh phiên có bài và không có bài

Đây là thống kê mô tả, không phải kiểm định nhân quả. Ngày có bài có thể xuất hiện vì giá đã biến động mạnh, thay vì bài viết tạo ra biến động.
"""
        ),
        code(
            r"""
event_comparison = (
    merged.assign(Nhóm=np.where(merged["article_count"] > 0, "Có bài", "Không có bài"))
    .groupby("Nhóm")
    .agg(
        Số_phiên=("date", "size"),
        Log_return_trung_bình=("log_return", "mean"),
        Độ_lớn_return_trung_bình=("log_return", lambda values: values.abs().mean()),
        Khối_lượng_trung_bình=("volume", "mean"),
        Biên_độ_trung_bình=("volatility_proxy", "mean"),
    )
    .reset_index()
)
display(event_comparison)
"""
        ),
        markdown(
            r"""
## 13. Hạn chế và hướng phát triển

1. **Nhãn cảm xúc tự động:** cần gán tay một mẫu phân tầng, đo Cohen's kappa và đánh giá precision/recall/F1 trước khi gọi kết quả là mô hình PhoBERT đã kiểm định.
2. **Mất cân đối nguồn:** một số diễn đàn có thể chi phối toàn bộ chỉ số tổng; cần chạy kiểm định loại từng nguồn.
3. **Sai lệch thời điểm:** ngày đăng chưa tách rõ trước, trong hay sau giờ giao dịch; quan hệ cùng ngày có thể chứa phản ứng ngược từ giá sang bình luận.
4. **Ngày cuối tuần:** pipeline hiện ghép đúng ngày lịch với phiên giao dịch, nên bài cuối tuần chưa được dồn sang phiên kế tiếp.
5. **Biến bỏ sót:** nên bổ sung VN-Index, chỉ số ngành thép, giá HRC/quặng sắt, tỷ giá, lãi suất và sự kiện doanh nghiệp.
6. **Tương tác lệch phải:** comments/views nên được kiểm tra với `log(1+x)`, winsorization hoặc hồi quy phân vị.
7. **Độ bền:** nên chia giai đoạn trước/sau 2021, kiểm tra lag 1-3 phiên, dùng event study, VAR/Granger hoặc GARCH-X tùy câu hỏi.

## 14. Kết luận

Notebook này cung cấp một quy trình có thể chạy lại từ dữ liệu đầu vào đến bảng biểu và năm mô hình OLS-HAC. Kết luận phù hợp nhất là mô tả **mức đồng biến và thời điểm xuất hiện của tín hiệu cảm xúc**. Chỉ khi bổ sung kiểm định nhãn, biến kiểm soát thị trường và thiết kế nhận dạng thời gian tốt hơn mới có thể tiến gần đến phát biểu về dự báo hay nhân quả.
"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3.11 (HSG Project)",
                "language": "python",
                "name": "hsg-analysis",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def output_for_object(obj: object) -> dict:
    data = {"text/plain": repr(obj)}
    html_method = getattr(obj, "_repr_html_", None)
    if callable(html_method):
        html = html_method()
        if html:
            data["text/html"] = html
    return {"output_type": "display_data", "metadata": {}, "data": data}


def execute_notebook(notebook: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    namespace: dict = {"__name__": "__main__"}
    current_outputs: list[dict] = []

    def display(*objects: object) -> None:
        for obj in objects:
            current_outputs.append(output_for_object(obj))

    namespace["display"] = display
    old_cwd = Path.cwd()
    os.chdir(PROJECT_ROOT)
    try:
        execution_count = 0
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            execution_count += 1
            current_outputs = []
            namespace["display"] = display
            cell["execution_count"] = execution_count
            plt.close("all")
            stdout = io.StringIO()
            stderr = io.StringIO()
            try:
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    exec(compile(cell["source"], f"cell-{execution_count}", "exec"), namespace)
            except Exception as exc:
                trace = traceback.format_exc().splitlines()
                current_outputs.append({
                    "output_type": "error",
                    "ename": type(exc).__name__,
                    "evalue": str(exc),
                    "traceback": trace,
                })
                cell["outputs"] = current_outputs
                raise RuntimeError(
                    f"Notebook lỗi tại code cell {execution_count}: {type(exc).__name__}: {exc}"
                ) from exc

            stdout_value = stdout.getvalue()
            stderr_value = stderr.getvalue()
            stream_outputs = []
            if stdout_value:
                stream_outputs.append({"output_type": "stream", "name": "stdout", "text": stdout_value})
            if stderr_value:
                stream_outputs.append({"output_type": "stream", "name": "stderr", "text": stderr_value})

            figure_outputs = []
            for figure_number in plt.get_fignums():
                figure = plt.figure(figure_number)
                buffer = io.BytesIO()
                figure.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
                figure_outputs.append({
                    "output_type": "display_data",
                    "metadata": {},
                    "data": {"image/png": base64.b64encode(buffer.getvalue()).decode("ascii")},
                })
            plt.close("all")
            cell["outputs"] = stream_outputs + current_outputs + figure_outputs
    finally:
        os.chdir(old_cwd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo notebook báo cáo kết quả HSG.")
    parser.add_argument("--no-execute", action="store_true", help="Chỉ tạo notebook, không chạy cell.")
    args = parser.parse_args()

    notebook = build_notebook()
    if not args.no_execute:
        execute_notebook(notebook)
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"Đã tạo: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
