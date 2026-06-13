from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from src.common import DATA_DIR, OUTPUT_DIR, available_output_path, ensure_dirs


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_PATH = OUTPUT_DIR / "report" / "tieu_luan_HSG_hoan_chinh_20260613.docx"
OUTPUT_PATH = OUTPUT_DIR / "report" / "tieu_luan_HSG_2016_2026_cap_nhat_du_bao.docx"
CHART_DIR = OUTPUT_DIR / "charts"


def set_paragraph_text(paragraph, text: str) -> None:
    paragraph.text = text
    for run in paragraph.runs:
        run.font.name = "Times New Roman"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        run.font.size = Pt(12)


def set_cell_text(cell, value: object, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run(str(value))
    run.bold = bold
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(10)


def fill_table(table, headers: list[str], rows: list[list[object]]) -> None:
    target_rows = len(rows) + 1
    while len(table.rows) > target_rows:
        table._tbl.remove(table.rows[-1]._tr)
    while len(table.rows) < target_rows:
        table.add_row()
    for column, header in enumerate(headers):
        set_cell_text(table.cell(0, column), header, bold=True)
    for row_index, values in enumerate(rows, start=1):
        for column, value in enumerate(values):
            set_cell_text(table.cell(row_index, column), value)


def clear_paragraph(paragraph) -> None:
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)


def replace_picture(paragraph, path: Path, width: float = 6.35) -> None:
    clear_paragraph(paragraph)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))


def insert_picture_before(anchor, path: Path, width: float = 6.35) -> None:
    paragraph = anchor.insert_paragraph_before()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))


def insert_table_before(document: Document, anchor, headers: list[str], rows: list[list[object]]):
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    anchor._p.addprevious(table._tbl)
    fill_table(table, headers, rows)
    return table


def add_field(paragraph, instruction: str) -> None:
    clear_paragraph(paragraph)
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction_text = OxmlElement("w:instrText")
    instruction_text.set(qn("xml:space"), "preserve")
    instruction_text.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "Nhấn Ctrl+A, F9 để cập nhật mục lục."
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instruction_text, separate, text, end])


def remove_paragraph(paragraph) -> None:
    paragraph._element.getparent().remove(paragraph._element)


def compact_document(document: Document) -> None:
    # Bản mẫu buộc mỗi tiểu mục sang trang mới và tạo 43 trang trong Word.
    # Bỏ năm ngắt trang đầu để các tiểu mục ngắn được nối tự nhiên.
    indices = [23, 28, 37, 41, 45, 136, 145, 155, 165]
    paragraphs = document.paragraphs
    for index in reversed(indices):
        remove_paragraph(paragraphs[index])


def style_document(document: Document) -> None:
    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    for style_name, size in [("Title", 16), ("Heading 1", 14), ("Heading 2", 13), ("Heading 3", 12)]:
        style = document.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(size)
    for paragraph in document.paragraphs:
        for run in paragraph.runs:
            run.font.name = "Times New Roman"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.name = "Times New Roman"
                        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for section in document.sections:
        section.top_margin = Inches(0.98)
        section.bottom_margin = Inches(0.98)
        section.left_margin = Inches(1.18)
        section.right_margin = Inches(0.79)
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_field(footer, "PAGE")


def load_tables() -> dict[str, pd.DataFrame]:
    articles = pd.read_csv(DATA_DIR / "processed" / "sentiment_articles.csv", low_memory=False)
    merged = pd.read_csv(DATA_DIR / "processed" / "price_sentiment_comparison.csv")
    regressions = pd.read_csv(DATA_DIR / "processed" / "regression_results_detailed.csv")
    model_summary = pd.read_csv(DATA_DIR / "processed" / "regression_model_summary.csv")
    descriptive = pd.read_csv(DATA_DIR / "processed" / "descriptive_statistics.csv")
    articles["published_date"] = pd.to_datetime(articles["published_date"], errors="coerce")

    source_counts = (
        articles.groupby(["source_type", "source_name"]).size().rename("article_count")
        .reset_index().sort_values("article_count", ascending=False).head(12)
    )
    label_counts = (
        articles.groupby(["source_type", "sentiment_label"]).size().rename("Số bài").reset_index()
        .sort_values(["source_type", "sentiment_label"])
    )
    year_counts = (
        articles.assign(year=articles["published_date"].dt.year)
        .groupby(["year", "source_type"]).size().unstack(fill_value=0).reset_index()
    )
    for column in ["news", "social"]:
        if column not in year_counts:
            year_counts[column] = 0
    overall_labels = articles["sentiment_label"].value_counts().rename_axis("Nhãn").reset_index(name="Số bài")
    overall_labels["Tỷ lệ"] = overall_labels["Số bài"] / overall_labels["Số bài"].sum()

    significant = regressions[(regressions["variable"] != "const") & (regressions["p_value"] < 0.10)]
    samples = articles[
        ["source_type", "source_name", "published_date", "title", "sentiment_label", "sentiment_score"]
    ].dropna(subset=["published_date"]).head(8).copy()
    samples["published_date"] = samples["published_date"].dt.strftime("%d/%m/%Y")
    forecast_metrics = pd.read_csv(DATA_DIR / "processed" / "hsg_forecast_metrics.csv")
    forecast = json.loads(
        (OUTPUT_DIR / "evidence" / "hsg_latest_forecast.json").read_text(encoding="utf-8")
    )
    return {
        "articles": articles,
        "merged": merged,
        "regressions": regressions,
        "model_summary": model_summary,
        "descriptive": descriptive,
        "source_counts": source_counts,
        "label_counts": label_counts,
        "year_counts": year_counts,
        "overall_labels": overall_labels,
        "significant": significant,
        "samples": samples,
        "forecast_metrics": forecast_metrics,
        "forecast": forecast,
    }


def fmt(value: object, digits: int = 4) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def fmt_vi(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def update_tables(document: Document, data: dict[str, pd.DataFrame]) -> None:
    source = data["source_counts"]
    fill_table(document.tables[0], list(source.columns), source.values.tolist())

    labels = data["label_counts"]
    fill_table(document.tables[1], list(labels.columns), labels.values.tolist())

    selected = data["descriptive"][data["descriptive"]["variable"].isin(
        ["close", "volume", "log_return", "volatility_proxy", "sentiment_score", "article_count"]
    )][["variable", "count", "mean", "std", "min", "max"]]
    rows = [[r[0], fmt(r[1], 0), fmt(r[2]), fmt(r[3]), fmt(r[4]), fmt(r[5])] for r in selected.itertuples(index=False, name=None)]
    fill_table(document.tables[2], list(selected.columns), rows)

    summary = data["model_summary"][["model", "nobs", "r_squared", "adj_r_squared", "f_pvalue"]]
    rows = [[r[0], int(r[1]), fmt(r[2]), fmt(r[3]), f"{r[4]:.6g}"] for r in summary.itertuples(index=False, name=None)]
    fill_table(document.tables[3], list(summary.columns), rows)

    sig = data["significant"][["model", "variable", "coef", "p_value"]]
    rows = [[r[0], r[1], f"{r[2]:.6f}", f"{r[3]:.6f}"] for r in sig.itertuples(index=False, name=None)]
    fill_table(document.tables[4], list(sig.columns), rows)

    years = data["year_counts"][["year", "news", "social"]]
    fill_table(document.tables[5], list(years.columns), years.values.tolist())

    overall = data["overall_labels"]
    rows = [[r[0], int(r[1]), f"{r[2]:.4f}"] for r in overall.itertuples(index=False, name=None)]
    fill_table(document.tables[6], list(overall.columns), rows)

    regressions = data["regressions"]
    specs = [
        (7, "M2_Cam_xuc_cung_ngay", None),
        (8, "M3_Cam_xuc_qua_khu", "sentiment_score_t-"),
        (9, "M4_Tach_kenh", None),
        (10, "M5_Chieu_nguoc", None),
    ]
    for table_index, model, prefix in specs:
        frame = regressions[regressions["model"] == model]
        if prefix:
            frame = frame[frame["variable"].str.startswith(prefix)]
        frame = frame[["variable", "coef", "std_err_hac", "p_value"]]
        rows = [[r[0], f"{r[1]:.6f}", f"{r[2]:.6f}", f"{r[3]:.6f}"] for r in frame.itertuples(index=False, name=None)]
        fill_table(document.tables[table_index], list(frame.columns), rows)

    fill_table(document.tables[11], list(summary.columns), [
        [r[0], int(r[1]), fmt(r[2]), fmt(r[3]), f"{r[4]:.6g}"] for r in summary.itertuples(index=False, name=None)
    ])

    evidence = [
        ["sentiment_articles.csv", "5.822 dòng", "Bài viết, nguồn và điểm cảm xúc"],
        ["daily_sentiment.csv", "1.580 dòng", "Cảm xúc tổng hợp theo ngày"],
        ["hsg_ohlcv_daily.csv", "2.727 dòng", "OHLCV và các biến giá lưu trữ"],
        ["price_sentiment_comparison.csv", "2.607 phiên", "Dữ liệu ghép và biến lead/lag"],
        ["regression_results_detailed.csv", "32 hệ số", "OLS với sai số chuẩn HAC"],
        ["research_evidence.xlsx", "10 sheet", "Bảng kiểm toán và dữ liệu phân tích"],
        ["bao_cao_ket_qua_HSG.ipynb", "32 cell", "Notebook tái lập bảng và biểu đồ"],
        ["hsg_forecast_metrics.csv", "8 dòng", "Chỉ số backtest ngoài mẫu của mô hình dự báo"],
        ["hsg_latest_forecast.json", "1 dự báo", "Dự báo HSG cho phiên giao dịch kế tiếp"],
        ["hsg_sentiment_forecast.joblib", "3 đặc tả", "Mô hình sentiment, thị trường và kết hợp đã huấn luyện"],
    ]
    fill_table(document.tables[12], ["Tệp", "Số dòng/sheet", "Nội dung"], evidence)

    samples = data["samples"]
    rows = []
    for row in samples.itertuples(index=False, name=None):
        rows.append([row[0], row[1], row[2], str(row[3])[:80], row[4], f"{float(row[5]):.4f}"])
    fill_table(document.tables[13], list(samples.columns), rows)


def add_forecast_section(document: Document, data: dict[str, object]) -> None:
    anchor = next(
        paragraph
        for paragraph in document.paragraphs
        if paragraph.text.strip().startswith("5. KẾT LUẬN")
    )
    metrics = data["forecast_metrics"]
    forecast = data["forecast"]
    regression = metrics[metrics["task"] == "return_regression"].set_index("model")
    classification = metrics[metrics["task"] == "direction_classification"].set_index("model")
    direction_label = {
        "TANG": "tăng",
        "GIAM": "giảm",
        "TRUNG_LAP": "trung lập",
    }.get(forecast["direction_forecast"], str(forecast["direction_forecast"]).lower())
    reliability_label = {
        "THAP": "thấp",
        "TRUNG_BINH": "trung bình",
        "CAO": "cao",
    }.get(forecast["reliability"], str(forecast["reliability"]).lower())
    as_of_date = pd.Timestamp(forecast["as_of_trading_date"]).strftime("%d/%m/%Y")
    target_date = pd.Timestamp(forecast["forecast_for_next_session_estimated"]).strftime("%d/%m/%Y")
    sentiment_date = pd.Timestamp(forecast["sentiment_data_through"]).strftime("%d/%m/%Y")

    heading = anchor.insert_paragraph_before(
        "4.13. Dự báo ngoài mẫu từ sentiment score", style="Heading 2"
    )
    heading.paragraph_format.keep_with_next = True
    anchor.insert_paragraph_before(
        "Khác với các mô hình OLS-HAC dùng để giải thích mối liên hệ trong mẫu, phần này "
        "dự báo log return và xác suất tăng của phiên giao dịch kế tiếp. Dữ liệu được chia "
        "80% huấn luyện và 20% kiểm định theo đúng thứ tự thời gian, không xáo trộn. Ridge "
        "Regression dự báo lợi suất; Logistic Regression dự báo chiều tăng/giảm. Tham số "
        "được lựa chọn bằng TimeSeriesSplit. Sentiment cuối tuần được gắn vào phiên giao "
        "dịch gần nhất và chỉ dùng để dự báo phiên sau, nhờ đó tránh sử dụng thông tin tương lai."
    )

    caption = anchor.insert_paragraph_before(
        "Bảng 11. Kết quả backtest dự báo phiên kế tiếp", style="Caption VN"
    )
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    model_labels = {
        "zero_return_baseline": "Lợi suất bằng 0",
        "sentiment_only": "Chỉ sentiment",
        "market_only": "Chỉ lịch sử thị trường",
        "sentiment_and_market": "Sentiment + thị trường",
    }
    rows = []
    for model in [
        "zero_return_baseline",
        "sentiment_only",
        "market_only",
        "sentiment_and_market",
    ]:
        reg_row = regression.loc[model]
        class_model = "majority_baseline" if model == "zero_return_baseline" else model
        class_row = classification.loc[class_model]
        rows.append([
            model_labels[model],
            fmt_vi(reg_row["mae"], 6),
            f"{fmt_vi(reg_row['directional_accuracy'] * 100)}%",
            f"{fmt_vi(class_row['balanced_accuracy'] * 100)}%",
            fmt_vi(class_row["roc_auc"], 4),
        ])
    insert_table_before(
        document,
        anchor,
        ["Đặc tả", "MAE", "Đúng chiều Ridge", "Balanced accuracy", "ROC-AUC"],
        rows,
    )

    comparison = forecast["out_of_sample_comparison"]
    anchor.insert_paragraph_before(
        "Trên 517 phiên kiểm định từ 16/05/2024 đến 12/06/2026, mô hình chỉ sentiment "
        "có ROC-AUC 0,4902, thấp hơn mức ngẫu nhiên 0,5. Mô hình kết hợp đạt ROC-AUC "
        + fmt_vi(comparison["combined_roc_auc"], 4)
        + ", balanced accuracy "
        + f"{fmt_vi(comparison['combined_balanced_accuracy'] * 100)}% và MAE "
        + fmt_vi(comparison["combined_mae"], 6)
        + ". Việc thêm sentiment làm MAE kém hơn mô hình "
        + "chỉ dùng lịch sử thị trường "
        + f"{fmt_vi(abs(comparison['combined_mae_improvement_vs_market_pct']))}% "
        + "và balanced accuracy giảm "
        + fmt_vi(abs(comparison["combined_balanced_accuracy_change_vs_market_points"]))
        + " điểm phần trăm. "
        + "Do đó, dữ liệu hiện tại chưa chứng minh sentiment score tạo ra năng lực dự báo "
        "ngoài mẫu bền vững cho HSG."
    )

    primary = forecast["forecasts"]["sentiment_and_market"]
    anchor.insert_paragraph_before(
        f"Tại ngày dữ liệu giá {as_of_date}, mô hình kết hợp dự báo "
        f"phiên kế tiếp, ước tính ngày {target_date}, "
        + "có lợi suất " + fmt_vi(primary["predicted_return_pct"], 3)
        + "%, giá đóng cửa " + fmt_vi(primary["predicted_close"], 3)
        + " và xác suất tăng "
        + f"{fmt_vi(primary['probability_up'] * 100)}%. Dữ liệu sentiment mới nhất đến ngày "
        + f"{sentiment_date}; sentiment trung bình 20 phiên là "
        + fmt_vi(forecast["latest_sentiment_mean_20_sessions"], 4)
        + ". Hệ thống phân loại hướng "
        + f"{direction_label} với độ tin cậy {reliability_label}. "
        + "Đây là kết quả xác suất, không phải khuyến nghị mua bán."
    )

    insert_picture_before(anchor, CHART_DIR / "hsg_forecast_backtest.png", width=6.15)
    picture_caption = anchor.insert_paragraph_before(
        "Hình 3. Backtest dự báo lợi suất và xác suất tăng của HSG", style="Caption VN"
    )
    picture_caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    anchor.insert_paragraph_before(
        "Đường dự báo co hẹp quanh 0 trong khi lợi suất thực tế dao động mạnh, cho thấy "
        "mô hình tuyến tính có xu hướng làm trơn và chưa bắt được các phiên cực đoan. "
        "Kết quả phù hợp với R² thấp của phần hồi quy giải thích: sentiment hữu ích hơn "
        "như biến mô tả trạng thái chú ý và tâm lý, chưa phải tín hiệu giao dịch độc lập."
    )


def update_text(document: Document) -> None:
    paragraphs = document.paragraphs
    cover = (
        "TRƯỜNG ĐẠI HỌC ........................................\n"
        "KHOA ........................................................\n\n"
        "TIỂU LUẬN TÀI CHÍNH HÀNH VI\n\n"
        "ẢNH HƯỞNG CỦA TRUYỀN THÔNG VÀ MẠNG XÃ HỘI ĐẾN BIẾN ĐỘNG GIÁ CỔ PHIẾU "
        "TẠI VIỆT NAM: NGHIÊN CỨU TRƯỜNG HỢP CỔ PHIẾU HSG GIAI ĐOẠN 2016 - 2026\n\n"
        "Sinh viên: ..................................................\n"
        "Mã sinh viên: .............................................\n"
        "Giảng viên hướng dẫn: ................................\n\n"
        "TP. Hồ Chí Minh, tháng 6 năm 2026"
    )
    set_paragraph_text(paragraphs[0], cover)
    paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    set_paragraph_text(paragraphs[3],
        "Tôi cam đoan bài tiểu luận này được xây dựng từ bộ dữ liệu do dự án thu thập và xử lý trong thư mục làm việc, với phạm vi nghiên cứu cổ phiếu HSG giai đoạn 2016–2026, đến phiên giao dịch ngày 12/06/2026. Các kết quả định lượng được tái tạo bằng mã Python kèm theo; nguồn lý thuyết và nghiên cứu trước được dẫn theo APA 7. Những giới hạn về độ phủ nguồn, dữ liệu tương tác và nhãn cảm xúc tự động được trình bày công khai.")
    set_paragraph_text(paragraphs[7],
        "Nghiên cứu đánh giá mối liên hệ giữa cảm xúc truyền thông, thảo luận mạng xã hội và biến động giá cổ phiếu HSG. Bộ dữ liệu sau làm sạch gồm 5.822 bài, trong đó có 1.508 bài báo chí và 4.314 bài từ diễn đàn/mạng xã hội; dữ liệu giá dùng trong phân tích gồm 2.607 phiên từ 04/01/2016 đến 12/06/2026. Văn bản được chuẩn hóa tiếng Việt, loại trùng, chấm điểm tích cực, tiêu cực hoặc trung tính và tổng hợp theo ngày giao dịch.")
    set_paragraph_text(paragraphs[8],
        "Mô hình OLS với sai số chuẩn HAC/Newey–West cho thấy cảm xúc cùng ngày có hệ số 0,007780, p=0,000024; số lượng bài có hệ số 0,000355, p=0,008043. Khi tách kênh, cảm xúc báo chí có hệ số 0,005511, p=0,017365 và cảm xúc xã hội có hệ số 0,009202, p=0,000008. Sentiment trễ 15 phiên chỉ đạt ý nghĩa biên ở mức 10%, còn các độ trễ khác không có ý nghĩa. Kết quả cho thấy sự đồng biến ngắn hạn, nhưng chưa đủ để khẳng định nhân quả hoặc khả năng dự báo bền vững.")
    add_field(paragraphs[12], 'TOC \\o "1-1" \\h \\z \\u')
    set_paragraph_text(paragraphs[13], "Mục lục được cập nhật tự động trong Microsoft Word. Số trang của bản cuối được kiểm tra sau khi toàn bộ trường dữ liệu và hình ảnh đã được cập nhật.")
    set_paragraph_text(paragraphs[17], "Các bảng trọng tâm gồm cơ cấu nguồn dữ liệu, phân bố nhãn cảm xúc, thống kê mô tả, đặc tả biến, kết quả năm mô hình hồi quy, danh sách hệ số có ý nghĩa và bảng minh chứng đầu ra. Hai đồ thị chính trình bày giá HSG và ma trận tương quan.")

    set_paragraph_text(paragraphs[64], "Diễn đàn chứa ngôn ngữ ngắn, trích dẫn, lời gọi mua bán, từ lóng và nội dung lặp. Đây vừa là nguồn tín hiệu hành vi vừa là nguồn sai số. Phân tích giữ riêng source_name để nhận diện sự thống trị của F247; không coi 4.314 bài xã hội là 4.314 quan điểm độc lập.")
    set_paragraph_text(paragraphs[67], "Sau hợp nhất và lọc, mẫu gồm 5.822 bài: 1.508 news và 4.314 social. Ba nhãn có 2.088 tích cực, 772 tiêu cực và 2.962 trung tính. Sự mất cân đối này phản ánh cả hành vi thảo luận, độ phủ nguồn và độ nhạy của bộ quy tắc.")
    set_paragraph_text(paragraphs[68], "Cỡ mẫu lớn ở cấp bài không tự động bảo đảm hiệu lực hồi quy, vì mô hình sử dụng 2.607 phiên và chỉ 1.216 phiên có ít nhất một bài. Nghiên cứu báo cáo đồng thời số bài, số ngày sentiment và số phiên để phân biệt quy mô kho văn bản với số quan sát độc lập trong hồi quy.")

    set_paragraph_text(paragraphs[108], "Mẫu thực nghiệm có 2.607 phiên và 5.822 bài. Social chiếm 74,1% mẫu, trong đó F247 chiếm 71,3% tổng số bài. Cơ cấu này làm chỉ số tổng chịu ảnh hưởng đáng kể từ tâm lý diễn đàn; vì vậy M4 tách riêng cảm xúc báo chí và cảm xúc xã hội là đặc tả trung tâm.")
    set_paragraph_text(paragraphs[117], "Nhãn trung tính chiếm 50,88%, tích cực 35,86% và tiêu cực 13,26%. Trong nhóm social, tích cực chiếm khoảng 40,01%, cao hơn tỷ lệ 24,01% của news. Chênh lệch có thể phản ánh đặc điểm cộng đồng nắm giữ cổ phiếu, nhưng cũng có thể đến từ từ lóng, phủ định phức tạp và sai số của từ điển.")
    set_paragraph_text(paragraphs[118], "Điểm sentiment ngày có trung bình 0,0952 trên toàn bộ 2.607 phiên, gồm nhiều ngày bằng 0 do không có bài. Khoảng giá trị −1 đến 1 cho thấy ngày ít bài có thể đạt cực trị. Article_count được đưa vào cùng điểm cảm xúc để tách tương đối cường độ thông tin khỏi sắc thái nội dung.")
    set_paragraph_text(paragraphs[122], "Giá đóng cửa trung bình trong mẫu khoảng 11,20, mức thấp 2,32 và cao 29,37 theo chuỗi nhà cung cấp. Log return trung bình ngày khoảng 0,00036, độ lệch chuẩn 0,02783; cực tiểu −0,07333 và cực đại 0,06996. Các giá trị phản ánh biên độ giao dịch lớn của cổ phiếu chu kỳ.")
    set_paragraph_text(paragraphs[128], "Tương tác quan sát được tập trung ở diễn đàn. Số bình luận trung bình là 142,57 mỗi phiên nhưng trung vị bằng 0 và cực đại đạt 22.961; lượt xem trung bình 22.789 nhưng cực đại vượt 2,85 triệu. Giá trị 0 có thể đồng thời mang nghĩa không có tương tác hoặc không thu thập được.")
    set_paragraph_text(paragraphs[138], "M1 chỉ có thay đổi khối lượng và volatility proxy, R²=0,0022. Khi thêm sentiment và số bài ở M2, R² tăng lên 0,0142, R² điều chỉnh đạt 0,0126; kiểm định F có p=7,37×10⁻⁸. Mức cải thiện nhỏ về tỷ lệ giải thích nhưng rõ về ý nghĩa thống kê toàn mô hình.")
    set_paragraph_text(paragraphs[139], "Hệ số sentiment cùng ngày là 0,007780, sai số chuẩn HAC 0,001843, p=0,000024. Khi điểm tăng một đơn vị trên thang −1 đến 1, log return kỳ vọng tăng khoảng 0,778 điểm phần trăm, giữ số bài, thay đổi khối lượng và biên độ dao động không đổi. Đây là liên hệ trung bình trong mẫu, không phải mức lợi nhuận chắc chắn cho từng phiên.")
    set_paragraph_text(paragraphs[143], "Trong M2, article_count có hệ số 0,000355 và đạt ý nghĩa ở mức 1% (p=0,008043). Diễn giải thận trọng là những ngày HSG được nhắc đến nhiều thường đồng thời có lợi suất cao hơn; tuy nhiên bài viết có thể xuất hiện sau khi giá đã biến động, nên số bài vừa đại diện sự chú ý vừa có thể là phản ứng với thị trường.")
    set_paragraph_text(paragraphs[144], "Article_count tiếp tục có ý nghĩa trong M3 và M5. Khi tách news/social ở M4, hệ số số bài mất ý nghĩa, trong khi hai điểm sentiment có ý nghĩa. Kết quả cho thấy sắc thái nội dung và cường độ thảo luận có quan hệ chồng lấn; timestamp trong phiên là dữ liệu cần thiết để xác định trình tự.")
    set_paragraph_text(paragraphs[147], "M3 có R²=0,0096 và kiểm định toàn mô hình có p=0,0094. Sentiment trễ 15 phiên có hệ số −0,002597, p=0,097172, chỉ đạt ý nghĩa biên ở mức 10%; các độ trễ 5, 10 và 20 phiên không có ý nghĩa. Dấu hệ số thay đổi và không tạo cấu trúc suy giảm đều.")
    set_paragraph_text(paragraphs[148], "Kết quả chưa cung cấp bằng chứng mạnh cho H4 về khả năng dự báo trung hạn. Tín hiệu âm ở t−15 cần được xem là gợi ý để kiểm định thêm, không phải kết luận ổn định, vì khoảng tin cậy 95% vẫn chứa 0. Tín hiệu có thể tập trung ở độ trễ 1–3 phiên, theo giờ hoặc trong các sự kiện cực đoan.")
    set_paragraph_text(paragraphs[152], "Trong M4, news sentiment có hệ số 0,005511, p=0,017365; social sentiment có hệ số 0,009202, p=0,000008. Cả hai kênh đồng biến có ý nghĩa với lợi suất cùng ngày, trong đó hệ số social lớn hơn. R² của M4 đạt 0,0178, cao nhất trong năm đặc tả nhưng vẫn chỉ giải thích dưới 2% biến thiên lợi suất.")
    set_paragraph_text(paragraphs[153], "Kết quả ủng hộ có điều kiện H3: cảm xúc xã hội có liên hệ mạnh hơn báo chí, nhưng báo chí cũng có ý nghĩa thống kê trong dữ liệu mới. Không nên kết luận mạng xã hội gây ra biến động vì F247 chiếm tỷ trọng lớn, timestamp chưa tách trước/sau đóng cửa và nhà đầu tư có thể bình luận theo diễn biến giá đang xảy ra.")
    set_paragraph_text(paragraphs[157], "M5 dùng sentiment tương lai như phép chẩn đoán liệu lợi suất hiện tại đi trước thảo luận sau đó. Không hệ số lead 5, 10, 15 hoặc 20 phiên nào đạt mức 10%; kiểm định toàn mô hình chỉ đạt mức biên với p=0,0775. Kết quả chưa cho thấy phản ứng kéo dài ổn định đến 5–20 phiên.")
    set_paragraph_text(paragraphs[162], "H1 được ủng hộ ở mức liên hệ cùng ngày; H2 được ủng hộ một phần qua article_count nhưng bằng chứng comments/views yếu; H3 được ủng hộ có điều kiện vì cả hai kênh có ý nghĩa và social có hệ số lớn hơn; H4 chỉ có tín hiệu biên tại t−15, chưa đủ bằng chứng ở mức 5%. Cấu trúc kết quả phù hợp với phản ứng nhanh hơn là dự báo dài hạn.")
    set_paragraph_text(paragraphs[163], "R² thấp nhắc rằng phần lớn biến động lợi suất HSG đến từ yếu tố không có trong mô hình. Hệ số sentiment 0,007780 không nên chuyển trực tiếp thành dự báo 0,778% cho từng phiên vì quan hệ tuyến tính là trung bình mẫu và sai số dự báo cá biệt lớn. Giá trị thực tiễn phù hợp nhất là chỉ báo cảnh báo về trạng thái chú ý và tâm lý.")
    set_paragraph_text(paragraphs[172], "Nghiên cứu xây dựng được chuỗi xử lý tái lập từ 5.822 bài và 2.607 phiên HSG giai đoạn 2016–2026. Bằng chứng chính là cảm xúc tổng, cảm xúc báo chí và cảm xúc xã hội đều đồng biến có ý nghĩa với log return cùng ngày; social sentiment có độ lớn hệ số cao nhất. Các độ trễ 5–20 phiên không cho thấy khả năng dự báo bền vững, ngoài một tín hiệu âm biên tại t−15.")
    set_paragraph_text(paragraphs[174], "Kết luận phải được cập nhật sau khi nhãn thủ công được hoàn thiện và mô hình ngôn ngữ được đánh giá ngoài mẫu. Khi đó, so sánh hệ số giữa sentiment quy tắc và sentiment mô hình sẽ là kiểm định độ bền cần thiết. Phạm vi hiện tại kết luận về mối liên hệ trong mẫu, không phải quan hệ nhân quả và không phải khuyến nghị mua bán HSG.")
    set_paragraph_text(
        paragraphs[8],
        paragraphs[8].text
        + " Backtest 517 phiên giai đoạn 16/05/2024–12/06/2026 cho thấy mô hình sentiment kết hợp thị trường có ROC-AUC 0,5057 và không cải thiện MAE so với mô hình chỉ dùng lịch sử thị trường. Vì vậy, năng lực dự báo ngoài mẫu hiện được đánh giá là thấp.",
    )
    set_paragraph_text(
        paragraphs[172],
        paragraphs[172].text
        + " Kiểm định dự báo ngoài mẫu củng cố cách diễn giải thận trọng: sentiment có liên hệ cùng ngày nhưng chưa tạo ra lợi thế dự báo ổn định cho phiên kế tiếp.",
    )
    set_paragraph_text(
        paragraphs[174],
        "Mô hình dự báo cho phiên kế tiếp ước tính ngày 15/06/2026 cho kết quả lợi suất −0,211%, giá đóng cửa 11,675 và xác suất tăng 44,57%, nhưng được gắn nhãn độ tin cậy thấp. Kết luận phải được cập nhật sau khi nhãn thủ công và mô hình ngôn ngữ được đánh giá ngoài mẫu. Phạm vi hiện tại không khẳng định quan hệ nhân quả và không tạo thành khuyến nghị mua bán HSG.",
    )
    set_paragraph_text(paragraphs[197], "Lệnh tái tạo toàn bộ pipeline: .\\.python311\\python.exe run_pipeline.py. Lệnh tạo lại notebook kết quả: .\\.python311\\python.exe notebooks\\build_hsg_results_notebook.py. Lệnh tạo lại báo cáo Word: .\\.python311\\python.exe -m src.analysis.generate_word_report.")


def main() -> None:
    ensure_dirs()
    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy bản mẫu: {TEMPLATE_PATH}")
    document = Document(TEMPLATE_PATH)
    data = load_tables()
    update_text(document)
    update_tables(document, data)
    replace_picture(document.paragraphs[124], CHART_DIR / "hsg_close_price.png")
    replace_picture(document.paragraphs[134], CHART_DIR / "correlation_heatmap.png", width=5.8)
    add_forecast_section(document, data)
    style_document(document)
    compact_document(document)
    document.core_properties.title = (
        "Ảnh hưởng của truyền thông và mạng xã hội đến biến động giá cổ phiếu tại Việt Nam: "
        "Nghiên cứu trường hợp cổ phiếu HSG giai đoạn 2016 - 2026"
    )
    document.core_properties.subject = "Tiểu luận tài chính hành vi"
    document.core_properties.keywords = "HSG, truyền thông, mạng xã hội, sentiment, OLS-HAC, dự báo ngoài mẫu"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_path = available_output_path(OUTPUT_PATH)
    document.save(output_path)
    print(f"Đã tạo báo cáo Word: {output_path}")


if __name__ == "__main__":
    main()
