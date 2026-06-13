from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt

from src.common import DATA_DIR, OUTPUT_DIR, available_output_path, ensure_dirs


TITLE = "ẢNH HƯỞNG CỦA TRUYỀN THÔNG VÀ MẠNG XÃ HỘI ĐẾN BIẾN ĐỘNG GIÁ CỔ PHIẾU TẠI VIỆT NAM: NGHIÊN CỨU TRƯỜNG HỢP CỔ PHIẾU HSG"


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(str(text))
    r.bold = bold
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(doc: Document, df: pd.DataFrame, columns: list[str] | None = None, digits: int = 4) -> None:
    view = df[columns].copy() if columns else df.copy()
    table = doc.add_table(rows=1, cols=len(view.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, col in enumerate(view.columns):
        set_cell_text(table.rows[0].cells[i], col, True)
    for _, row in view.iterrows():
        cells = table.add_row().cells
        for i, value in enumerate(row):
            if isinstance(value, float):
                value = f"{value:.{digits}f}"
            set_cell_text(cells[i], value)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.first_line_indent = Cm(1.0)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size in [("Title", 16), ("Heading 1", 14), ("Heading 2", 13), ("Heading 3", 12)]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = None
        style.paragraph_format.space_before = Pt(6)
        style.paragraph_format.space_after = Pt(6)
    if "Caption VN" not in [s.name for s in doc.styles]:
        cap = doc.styles.add_style("Caption VN", WD_STYLE_TYPE.PARAGRAPH)
        cap.font.name = "Times New Roman"
        cap.font.size = Pt(11)
        cap.font.italic = True
        cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(6)


def add_page_number(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char1, instr_text, fld_char2])


def para(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    if bold_prefix and text.startswith(bold_prefix):
        p.add_run(bold_prefix).bold = True
        p.add_run(text[len(bold_prefix):])
    else:
        p.add_run(text)


def page(doc: Document, heading: str, paragraphs: list[str], level: int = 2, break_before: bool = True) -> None:
    if break_before:
        doc.add_page_break()
    doc.add_heading(heading, level=level)
    for text in paragraphs:
        para(doc, text)


def caption(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="Caption VN")


def load_data() -> dict[str, pd.DataFrame]:
    processed = DATA_DIR / "processed"
    names = {
        "articles": "sentiment_articles.csv",
        "prices": "hsg_ohlcv_daily.csv",
        "daily": "daily_sentiment.csv",
        "merged": "price_sentiment_comparison.csv",
        "reg": "regression_results_detailed.csv",
        "models": "regression_model_summary.csv",
        "sources": "source_counts.csv",
        "years": "year_counts.csv",
        "desc": "descriptive_statistics.csv",
    }
    return {key: pd.read_csv(processed / filename) for key, filename in names.items()}


def build_report() -> Path:
    ensure_dirs()
    d = load_data()
    articles = d["articles"]
    articles["published_date"] = pd.to_datetime(articles["published_date"], errors="coerce")
    articles = articles[articles["published_date"] >= "2016-01-01"]
    prices = d["prices"]
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices[prices["date"] >= "2016-01-01"]
    reg = d["reg"]
    models = d["models"]
    news_n = int((articles.source_type == "news").sum())
    social_n = int((articles.source_type == "social").sum())
    total_n = len(articles)
    label_counts = articles.sentiment_label.value_counts()
    date_min = prices.date.min().strftime("%d/%m/%Y")
    date_max = prices.date.max().strftime("%d/%m/%Y")
    same_day = reg[(reg.model == "M2_Cam_xuc_cung_ngay") & (reg.variable == "sentiment_score_t")].iloc[0]
    social_coef = reg[(reg.model == "M4_Tach_kenh") & (reg.variable == "social_sentiment_t")].iloc[0]
    lag_rows = reg[(reg.model == "M3_Cam_xuc_qua_khu") & reg.variable.str.startswith("sentiment_score")]

    doc = Document()
    configure_document(doc)
    add_page_number(doc.sections[0])

    # Trang 1: bìa
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("TRƯỜNG ĐẠI HỌC ........................................\nKHOA ........................................................\n").bold = True
    p.add_run("\nTIỂU LUẬN TÀI CHÍNH HÀNH VI\n\n").bold = True
    r = p.add_run(TITLE)
    r.bold = True
    r.font.size = Pt(16)
    p.add_run("\n\nSinh viên: ..................................................\nMã sinh viên: .............................................\nGiảng viên hướng dẫn: ................................\n\nTP. Hồ Chí Minh, tháng 6 năm 2026")

    page(doc, "LỜI CAM ĐOAN", [
        "Tôi cam đoan bài tiểu luận này được xây dựng từ bộ dữ liệu do dự án thu thập và xử lý trong thư mục làm việc, với phạm vi nghiên cứu cổ phiếu HSG từ năm 2016 đến ngày 12/06/2026. Các kết quả định lượng được tái tạo bằng mã Python kèm theo; nguồn lý thuyết và nghiên cứu trước được dẫn theo APA 7. Những giới hạn về độ phủ nguồn, dữ liệu tương tác và nhãn cảm xúc tự động được trình bày công khai, không thay thế bằng nhận định chủ quan.",
        "Phần diễn giải, tổng hợp và cấu trúc nghiên cứu được viết riêng cho trường hợp HSG. Số liệu trong bảng kết quả được lấy từ các tệp CSV/Excel của dự án tại thời điểm chạy báo cáo. Điểm cảm xúc được tạo bằng từ điển và quy tắc tài chính, vì vậy cần được diễn giải như một chỉ báo định lượng thay vì nhãn chuẩn do con người xác nhận.",
    ], level=1)

    page(doc, "TÓM TẮT", [
        f"Nghiên cứu đánh giá mối liên hệ giữa cảm xúc truyền thông, thảo luận mạng xã hội và biến động giá cổ phiếu HSG. Bộ dữ liệu sau làm sạch gồm {total_n:,} bài, trong đó có {news_n:,} bài từ báo chí và {social_n:,} bài từ diễn đàn/mạng xã hội; dữ liệu giá gồm {len(prices):,} phiên từ {date_min} đến {date_max}. Văn bản được chuẩn hóa tiếng Việt, loại trùng, gán nhãn khởi tạo thành tích cực, tiêu cực hoặc trung tính, rồi tổng hợp theo ngày giao dịch.",
        f"Mô hình OLS với sai số chuẩn HAC/Newey–West cho thấy cảm xúc cùng ngày có hệ số {same_day.coef:.6f}, p={same_day.p_value:.4f}; cảm xúc xã hội cùng ngày có hệ số {social_coef.coef:.6f}, p={social_coef.p_value:.4f}. Các biến cảm xúc trễ 5, 10, 15 và 20 phiên không đạt ý nghĩa ở mức 10% trong đặc tả chính. Kết quả ủng hộ sự đồng biến ngắn hạn giữa tâm lý thảo luận và lợi suất HSG, nhưng chưa đủ để khẳng định quan hệ nhân quả hoặc khả năng dự báo bền vững.",
        "Từ khóa: tài chính hành vi; cảm xúc nhà đầu tư; truyền thông; mạng xã hội; HSG; hồi quy HAC.",
    ], level=1)

    page(doc, "MỤC LỤC", [
        "1. Lý do lựa chọn đề tài và tổng quan vấn đề ........................................ 6\n2. Cơ sở lý thuyết và tổng quan nghiên cứu ........................................... 9\n3. Phương pháp thu thập dữ liệu và phân tích ....................................... 13\n4. Kết quả phân tích .................................................................................... 25\n5. Kết luận và hàm ý ................................................................................... 37\nTài liệu tham khảo ....................................................................................... 38\nPhụ lục và minh chứng phần mềm ............................................................... 39",
        "Lưu ý: mục lục được thiết kế theo cấu trúc 39 trang có ngắt trang chủ động. Khi chỉnh sửa thông tin bìa hoặc thêm nội dung, người dùng nên cập nhật lại số trang trong Microsoft Word.",
    ], level=1)

    page(doc, "DANH MỤC TỪ VIẾT TẮT VÀ BẢNG", [
        "HSG: mã cổ phiếu Công ty Cổ phần Tập đoàn Hoa Sen. OHLCV: giá mở cửa, cao nhất, thấp nhất, đóng cửa và khối lượng. NLP: xử lý ngôn ngữ tự nhiên. OLS: bình phương tối thiểu thông thường. HAC: phương sai nhất quán khi có phương sai thay đổi và tự tương quan. API: giao diện lập trình ứng dụng. FOMO: tâm lý sợ bỏ lỡ cơ hội.",
        "Các bảng trọng tâm gồm: cơ cấu nguồn dữ liệu; phân bố nhãn cảm xúc; thống kê mô tả; đặc tả biến; kết quả năm mô hình hồi quy; danh sách hệ số có ý nghĩa; và bảng minh chứng đầu ra. Hình ảnh được giới hạn ở ba đồ thị nhằm ưu tiên nội dung phương pháp và bảng định lượng.",
    ], level=1)

    page(doc, "1. LÝ DO LỰA CHỌN ĐỀ TÀI", [
        "Thị trường chứng khoán là môi trường trong đó giá không chỉ phản ánh dòng tiền kỳ vọng mà còn phản ánh cách nhà đầu tư tiếp nhận, chọn lọc và kể lại thông tin. Khi tốc độ lan truyền tin tức tăng, một thông báo doanh nghiệp có thể đồng thời xuất hiện trên báo điện tử, trang tổng hợp tài chính và diễn đàn. Cùng một sự kiện được diễn giải thành nhiều sắc thái, từ thận trọng đến hưng phấn, làm thay đổi mức chú ý và hành vi giao dịch trước khi giá trị cơ bản có thể được đánh giá đầy đủ.",
        "HSG là trường hợp phù hợp vì hoạt động kinh doanh nhạy với chu kỳ thép, giá nguyên liệu, nhu cầu xây dựng, xuất khẩu và chính sách thương mại. Cổ phiếu cũng được thảo luận thường xuyên bởi nhà đầu tư cá nhân. Vì vậy, chuỗi văn bản quanh HSG tạo điều kiện quan sát cả kênh thông tin chính thống lẫn kênh cảm xúc xã hội, đồng thời kiểm tra xem phản ứng có tập trung trong ngày hay kéo dài qua nhiều phiên.",
        "Giá trị của đề tài không nằm ở việc chứng minh mạng xã hội luôn làm giá tăng hoặc giảm. Mục tiêu hợp lý hơn là lượng hóa mức đồng biến, thời điểm xuất hiện và độ bền của mối liên hệ sau khi kiểm soát khối lượng và biên độ dao động. Cách đặt vấn đề này phù hợp với tài chính hành vi và tránh suy luận nhân quả vượt quá thiết kế dữ liệu quan sát.",
    ], level=1)

    page(doc, "1.1. Bối cảnh và khoảng trống thực tiễn", [
        "Nhà đầu tư cá nhân tại Việt Nam thường tiếp cận thị trường qua luồng tin ngắn, tiêu đề, bình luận và các chủ đề diễn đàn. Dữ liệu này phân tán, cấu trúc không đồng nhất, có teencode, từ lóng, biểu tượng cảm xúc và các chỉ số tương tác không phải lúc nào cũng công khai. Nhiều phân tích phổ biến chỉ chọn vài sự kiện nổi bật, nên dễ chịu thiên lệch lựa chọn và khó tái lập.",
        "Khoảng trống thực tiễn của nghiên cứu là xây dựng một quy trình có checkpoint: lưu URL, thời điểm thu thập, loại nguồn, nội dung chuẩn hóa, tương tác và kết quả sentiment. Việc tách báo chí khỏi mạng xã hội cho phép kiểm tra liệu giọng điệu biên tập có hành vi khác với thảo luận cộng đồng. Mốc t±5, t±10, t±15 và t±20 được đưa vào để phân biệt quan hệ cùng ngày, tác động trễ và chiều phản ứng ngược.",
        "Bộ dữ liệu không đại diện cho toàn bộ không gian truyền thông Việt Nam. Tuy nhiên, cách công bố đầy đủ schema, tệp trung gian, mã chạy và sai số cho phép người khác mở rộng nguồn hoặc thay bộ phân loại mà không thay đổi logic nghiên cứu. Đây là đóng góp về tính tái lập, bên cạnh đóng góp thực nghiệm riêng cho HSG.",
    ])

    page(doc, "1.2. Mục tiêu, câu hỏi và phạm vi nghiên cứu", [
        "Mục tiêu thứ nhất là mô tả cấu trúc thông tin liên quan đến HSG theo năm, loại nguồn, sắc thái và tương tác. Mục tiêu thứ hai là đo lường mối liên hệ giữa chỉ số cảm xúc theo ngày với lợi suất, khối lượng và biến động. Mục tiêu thứ ba là so sánh kênh báo chí với kênh xã hội và đánh giá độ trễ. Mục tiêu cuối cùng là tạo quy trình dữ liệu có thể chạy tiếp thay vì một bộ số liệu đóng.",
        "Ba câu hỏi nghiên cứu được đặt ra: cảm xúc tích cực hơn có đi kèm lợi suất HSG cao hơn không; cảm xúc báo chí và cảm xúc xã hội có hệ số khác nhau không; và thông tin quá khứ có khả năng giải thích lợi suất sau 5–20 phiên hay chủ yếu phản ánh biến động đang xảy ra. Các câu hỏi này được chuyển thành các mô hình riêng, không gom toàn bộ biến lead và lag vào một phương trình khó diễn giải.",
        f"Phạm vi giá chính là {date_min}–{date_max}. Bài viết được giữ khi liên quan trực tiếp đến HSG, Hoa Sen hoặc bối cảnh có ảnh hưởng rõ đến doanh nghiệp. Quan sát ngoài ngày giao dịch được tổng hợp theo ngày đăng; khi ghép với giá, ngày không có bài nhận giá trị 0 cho cường độ truyền thông, một quy ước được kiểm tra và nêu rõ trong phần hạn chế.",
    ])

    page(doc, "2. CƠ SỞ LÝ THUYẾT VÀ TỔNG QUAN NGHIÊN CỨU", [
        "Giả thuyết thị trường hiệu quả xem giá là kết quả tổng hợp thông tin sẵn có, nhưng không yêu cầu mọi nhà đầu tư đều duy lý. Tài chính hành vi bổ sung cơ chế giải thích khi thiên lệch nhận thức, giới hạn chú ý và rủi ro của nhà giao dịch nhiễu làm giá lệch tạm thời khỏi giá trị cơ bản. Truyền thông tác động qua lựa chọn vấn đề nổi bật; mạng xã hội tác động qua lặp lại, xác nhận xã hội và tốc độ khuếch đại.",
        "Trong trường hợp HSG, một tin về lợi nhuận, giá thép hoặc xuất khẩu có thể ảnh hưởng đồng thời đến kỳ vọng dòng tiền và cảm xúc. Mô hình thực nghiệm vì thế không thể xem sentiment là biến hoàn toàn ngoại sinh. Phân tích lead/lag được dùng để nhận diện dấu hiệu thời gian, nhưng không thay thế một thiết kế nhận dạng nhân quả như biến công cụ hoặc thí nghiệm tự nhiên.",
    ], level=1)

    page(doc, "2.1. Lý thuyết triển vọng và phản ứng bất cân xứng", [
        "Lý thuyết triển vọng của Kahneman và Tversky cho rằng cá nhân đánh giá kết quả so với điểm tham chiếu và nhạy với thua lỗ hơn lợi ích cùng quy mô. Khi áp dụng vào cổ phiếu chu kỳ, tin xấu có thể kích hoạt bán nhanh nếu nhà đầu tư đang neo vào mức giá mua hoặc đỉnh gần nhất. Tin tốt lại có thể dẫn đến chốt lời sớm, khiến phản ứng không đối xứng.",
        "Sentiment âm vì vậy không đơn thuần là đối dấu của sentiment dương. Tỷ lệ bài tiêu cực, cường độ tương tác và bối cảnh biến động có thể quyết định mức phản ứng. Nghiên cứu lưu riêng ba tỷ lệ nhãn và điểm liên tục để tránh ép mọi thông tin vào một biến nhị phân. Tuy nhiên, do số bài tiêu cực thấp hơn trung tính và tích cực, sai số phân loại ở nhóm âm có thể ảnh hưởng hệ số nhiều hơn.",
    ])

    page(doc, "2.2. Chú ý, hành vi bầy đàn và nhà giao dịch nhiễu", [
        "Barber và Odean nhấn mạnh rằng chú ý là điều kiện trước khi nhà đầu tư cá nhân mua một cổ phiếu. Số bài, bình luận và lượt xem là các đại diện chưa hoàn hảo cho mức chú ý. Khi nhiều người cùng quan sát một câu chuyện, hành vi bầy đàn có thể làm tăng khối lượng và biên độ ngay cả khi thông tin cơ bản không đổi tương ứng.",
        "Mô hình nhà giao dịch nhiễu cho thấy quan điểm sai lệch có thể tồn tại vì kinh doanh chênh lệch giá có giới hạn và rủi ro. Với diễn đàn, tiếng nói lặp lại không nhất thiết là thông tin độc lập; nhiều bài có thể cùng sao chép một luận điểm. Do đó nghiên cứu khử trùng theo URL/nội dung và dùng số bài như cường độ, nhưng không đồng nhất số bài với số nhà đầu tư độc lập.",
    ])

    page(doc, "2.3. Nghiên cứu thực nghiệm và giả thuyết", [
        "Tetlock cho thấy giọng điệu bi quan của truyền thông có liên hệ với áp lực giá và hoạt động giao dịch; Antweiler và Frank nghiên cứu thông điệp diễn đàn và tìm thấy nội dung có liên quan đáng kể tới biến động, dù khả năng dự báo lợi suất hạn chế. Bollen và cộng sự, Sprenger và cộng sự mở rộng hướng tiếp cận sang mạng xã hội. Các kết quả chung cho thấy mức chú ý và cảm xúc thường giải thích biến động tốt hơn lợi suất dài hạn.",
        "Từ đó, H1 kỳ vọng điểm cảm xúc cùng ngày đồng biến với lợi suất HSG. H2 kỳ vọng số bài và tương tác đồng biến với độ lớn biến động hoặc khối lượng. H3 cho rằng cảm xúc xã hội có phản ứng nhanh hơn cảm xúc báo chí. H4 kiểm tra khả năng dự báo ở t−5 đến t−20; nếu các hệ số trễ không có ý nghĩa nhưng hệ số cùng ngày có ý nghĩa, cách giải thích thận trọng là sentiment phản ánh hoặc khuếch đại thông tin đương thời hơn là dự báo dài hạn.",
    ])

    # 12 trang phương pháp: trang 13-24
    method_pages = [
        ("3. PHƯƠNG PHÁP THU THẬP DỮ LIỆU VÀ PHÂN TÍCH", ["Nghiên cứu sử dụng thiết kế trường hợp định lượng theo chuỗi thời gian ngày. Quy trình gồm thu thập văn bản, lưu checkpoint, chuẩn hóa, tạo nhãn khởi tạo, tổng hợp sentiment, lấy OHLCV, xây biến và ước lượng hồi quy. Mỗi bước xuất tệp trung gian để phát hiện sai lệch trước khi chuyển bước.", "Đơn vị quan sát ban đầu là bài viết hoặc bài đăng; đơn vị hồi quy là phiên giao dịch. Thiết kế này cho phép giữ thông tin nguồn ở cấp bài nhưng tránh gán nhiều quan sát giá giống nhau cho các bài cùng ngày. Sai số chuẩn HAC được dùng vì chuỗi lợi suất và biến truyền thông có thể có phương sai thay đổi hoặc phụ thuộc theo thời gian."]),
        ("3.1. Kiến trúc thu thập và checkpoint", ["Crawler ưu tiên Scrapy đối với trang có cấu trúc lặp, kết hợp trình đọc RSS/tìm kiếm công khai cho báo điện tử. Mỗi bản ghi có source_type, source_name, URL, tiêu đề, nội dung, tác giả, thời điểm đăng, thời điểm thu thập, mã cổ phiếu, từ khóa, tương tác và đường dẫn HTML thô.", "SQLite checkpoint ghi URL đã thấy, checksum, trạng thái thành công hoặc lỗi và lần thử gần nhất. Nhờ vậy, lần chạy sau tiếp tục từ phần chưa hoàn tất thay vì tải lại toàn bộ. Quy trình không vượt captcha, đăng nhập hoặc cơ chế hạn chế; nguồn bị chặn được đưa vào schema nhập tay để bảo toàn tính hợp pháp và khả năng kiểm toán."]),
        ("3.2. Nguồn báo chí chính thống", ["Nhóm news gồm CafeF, VnExpress, Vietstock, VnEconomy, Báo Đầu tư và một số báo điện tử có bài liên quan. Truy vấn kết hợp HSG, Hoa Sen, tôn thép, kết quả kinh doanh, cổ tức, xuất khẩu và các biến thể tên doanh nghiệp. Một bài chỉ được giữ khi tiêu đề hoặc nội dung có liên hệ đủ rõ, giảm nhiễu từ ký hiệu HSG xuất hiện trong ngữ cảnh khác.", "Báo chí có lợi thế về ngày đăng và nội dung biên tập, nhưng kho lưu trữ cũ không đồng đều. Các trang đổi URL hoặc chặn tự động làm độ phủ những năm đầu thấp. Vì vậy bảng theo năm được trình bày để người đọc không hiểu nhầm rằng số bài quan sát phản ánh toàn bộ cường độ tin tức thực tế."]),
        ("3.3. Nguồn mạng xã hội và diễn đàn", ["Nhóm social gồm F247 và F319. Với F247, mỗi bài trong luồng thảo luận được tách thành một bản ghi thay vì coi cả chủ đề là một văn bản. Với F319, crawler duyệt trang thị trường theo thứ tự giảm dần và lọc nội dung có HSG/Hoa Sen. Reddit được thiết kế trong schema nhưng dữ liệu phù hợp tiếng Việt và HSG thu được không đáng kể trong lần chạy này.", "Diễn đàn chứa ngôn ngữ ngắn, trích dẫn, lời gọi mua bán, từ lóng và nội dung lặp. Đây vừa là nguồn tín hiệu hành vi vừa là nguồn sai số. Phân tích giữ riêng source_name để nhận diện sự thống trị của F247; không coi 2.519 bài xã hội là 2.519 quan điểm độc lập."]),
        ("3.4. Cơ cấu mẫu nghiên cứu", [f"Sau hợp nhất và lọc, mẫu gồm {total_n:,} bài: {news_n:,} news và {social_n:,} social. Ba nhãn có {int(label_counts.get('positive',0)):,} tích cực, {int(label_counts.get('negative',0)):,} tiêu cực và {int(label_counts.get('neutral',0)):,} trung tính. Sự mất cân đối này phản ánh cả hành vi thảo luận và độ nhạy của bộ quy tắc.", "Cỡ mẫu lớn ở cấp bài không tự động bảo đảm hiệu lực hồi quy, vì chỉ có 2.607 phiên trong giai đoạn chính và đa số phiên không có bài. Nghiên cứu báo cáo đồng thời số bài, số ngày sentiment và số phiên, qua đó phân biệt độ lớn kho văn bản với số quan sát độc lập trong mô hình."], "source_table"),
        ("3.5. Làm sạch và chuẩn hóa tiếng Việt", ["Pipeline nối tiêu đề với nội dung, chuẩn hóa khoảng trắng, URL, ký tự lặp, biểu tượng cảm xúc, teencode và từ lóng tài chính. Các biến thể như ‘cp’, ‘ce’, ‘fl’, ‘múc’, ‘xả’, ‘lái’, ‘break’ được ánh xạ hoặc bảo toàn theo ngữ cảnh để không làm mất sắc thái. Văn bản rỗng, quá ngắn hoặc không liên quan bị loại.", "Chuẩn hóa phải cân bằng giữa giảm nhiễu và giữ thông tin. Xóa toàn bộ dấu câu hoặc con số có thể làm mất mức giá, tỷ lệ tăng giảm và phủ định. Dữ liệu sạch được lưu cố định để các lần chạy phân tích sau không lặp lại bước tiền xử lý."]),
        ("3.6. Khử trùng và kiểm soát chất lượng", ["Bản ghi được so sánh theo URL chuẩn hóa và checksum văn bản. Bài báo được nhiều trang đăng lại có thể còn tồn tại nếu URL khác và nội dung được sửa; đây là sự lặp truyền thông có ý nghĩa về mức chú ý nhưng có thể thổi phồng tính độc lập. Phân tích nhạy cảm tương lai nên thêm cụm nội dung bằng embedding.", "Kiểm soát chất lượng gồm kiểm tra ngày nằm trong 2016–2026, mã HSG xuất hiện hợp lệ, nguồn thuộc danh sách, và tương tác có thể chuyển thành số. Các giá trị ‘1,2K’ hoặc ‘3 triệu’ được chuẩn hóa. Giá trị không công khai được gán 0 kèm cờ availability, không diễn giải như bằng chứng chắc chắn rằng không có tương tác."]),
        ("3.7. Nhãn cảm xúc theo quy tắc", ["Mỗi bài được chấm bằng từ điển tài chính và quy tắc ngữ cảnh. Điểm dương tăng khi xuất hiện cụm về tăng trưởng, lợi nhuận vượt kỳ vọng, cổ tức hoặc bứt phá; điểm âm tăng với thua lỗ, giảm mạnh, điều tra, áp lực nợ hoặc phá hỗ trợ.", "Nhãn quy tắc giúp quy trình có thể tái lập nhưng không phải ground truth. Vì vậy kết quả được dùng như chỉ báo sắc thái văn bản và cần được kiểm tra độ bền bằng một mẫu gán tay phân tầng."], "label_table"),
        ("3.8. Tổng hợp cảm xúc theo ngày", ["Điểm bài viết được tổng hợp theo ngày bằng trung bình cộng, đồng thời tính tỷ lệ tích cực, tiêu cực, trung tính và số lượng bài. Các chỉ tiêu tương tác công khai được cộng theo ngày khi nguồn có cung cấp.", "Chuỗi ngày sau đó được ghép với phiên giao dịch HSG. Ngày không có bài viết được điền 0 để giữ trục thời gian liên tục, nhưng cách xử lý này có thể làm co hệ số về 0 và được xem là một hạn chế của nghiên cứu."]),
        ("3.9. Dữ liệu giá và biến tài chính", ["OHLCV HSG được lấy qua vnstock/VCI. Daily return bằng Close_t/Close_{t-1}−1; log return bằng log(Close_t/Close_{t-1}); volume change là tỷ lệ đổi khối lượng; volatility proxy bằng (High−Low)/Open. Mẫu hồi quy lọc từ 01/01/2016 đến phiên gần nhất 12/06/2026.", "Chuỗi giá đã điều chỉnh từ nhà cung cấp được dùng nhất quán, nhưng nghiên cứu không tái xây dựng hệ số điều chỉnh cổ tức và phát hành. Phiên có volume bằng 0 có thể làm tỷ lệ thay đổi khối lượng vô hạn; các giá trị này được đổi thành thiếu trước hồi quy. Quy tắc này giải thích vì sao nobs thấp hơn tổng phiên."], "desc_table"),
        ("3.10. Tổng hợp sentiment theo ngày", ["Điểm ngày là trung bình điểm các bài trong ngày; positive_ratio, negative_ratio và neutral_ratio là tỷ trọng nhãn. News sentiment và social sentiment được tính riêng. Tổng likes, comments, views và shares đại diện cường độ tương tác quan sát được, không được log hóa trong mô hình cơ sở vì phần lớn bằng 0.", "Ngày không có bài được gán article_count=0 và sentiment=0 khi ghép với phiên. Cách này coi im lặng truyền thông là trạng thái trung tính. Một đặc tả thay thế có thể chỉ giữ ngày có bài hoặc mang sentiment cuối cùng sang phiên kế tiếp; hai cách sẽ trả lời câu hỏi khác và cần được kiểm định trong nghiên cứu mở rộng."]),
        ("3.11. Biến trễ, biến dẫn và đặc tả mô hình", ["Các biến t−5, t−10, t−15, t−20 là sentiment quan sát trước phiên hiện tại tương ứng 5–20 phiên, dùng kiểm tra khả năng giải thích lợi suất hiện tại. Các biến t+5 đến t+20 chỉ dùng chẩn đoán chiều ngược: sentiment tương lai có đồng biến với lợi suất hiện tại hay không. Chúng không được đưa vào mô hình dự báo giao dịch.", "Năm mô hình gồm M1 kiểm soát; M2 cảm xúc cùng ngày; M3 cảm xúc quá khứ; M4 tách kênh news/social; M5 chiều ngược. Tách mô hình giúp tránh đa cộng tuyến giữa các độ trễ và tránh một phương trình chứa thông tin tương lai nhưng bị hiểu nhầm là dự báo."], "model_table"),
        ("3.12. Phương pháp ước lượng và tiêu chuẩn diễn giải", ["OLS ước lượng mức thay đổi trung bình của log return khi biến độc lập tăng một đơn vị, giữ các biến còn lại không đổi. Sai số chuẩn HAC với maxlags=5 điều chỉnh suy luận thống kê trước phương sai thay đổi và tự tương quan ngắn. Mức ý nghĩa 1%, 5% và 10% được báo cáo, nhưng trọng tâm là dấu, độ lớn và độ ổn định qua mô hình.", "R-squared thấp là phổ biến trong hồi quy lợi suất ngày và không tự động bác bỏ hệ số có ý nghĩa. Ngược lại, p-value nhỏ không chứng minh nhân quả. Các yếu tố vĩ mô, VN-Index, giá thép, tỷ giá và thông báo doanh nghiệp chưa được kiểm soát đầy đủ có thể đồng thời tác động đến sentiment và giá. Vì vậy kết luận dùng từ ‘liên hệ’ và ‘đồng biến’."], "reg_table"),
    ]

    for title, texts, *extra in method_pages:
        page(doc, title, texts, level=1 if title.startswith("3. ") else 2)
        marker = extra[0] if extra else None
        if marker == "source_table":
            add_table(doc, d["sources"].head(12), ["source_type", "source_name", "article_count"], 0)
            caption(doc, "Bảng 1. Cơ cấu 12 nguồn có số bài cao nhất")
        elif marker == "label_table":
            lc = articles.groupby(["source_type", "sentiment_label"]).size().reset_index(name="Số bài")
            add_table(doc, lc, ["source_type", "sentiment_label", "Số bài"], 0)
            caption(doc, "Bảng 2. Phân bố nhãn khởi tạo theo loại nguồn")
        elif marker == "desc_table":
            view = d["desc"][d["desc"].variable.isin(["close", "volume", "log_return", "volatility_proxy", "sentiment_score", "article_count"])][["variable", "count", "mean", "std", "min", "max"]]
            add_table(doc, view, digits=4)
            caption(doc, "Bảng 3. Thống kê mô tả các biến chính")
        elif marker == "model_table":
            add_table(doc, models, ["model", "nobs", "r_squared", "adj_r_squared", "f_pvalue"], 4)
            caption(doc, "Bảng 4. Tổng hợp đặc tả hồi quy")
        elif marker == "reg_table":
            view = reg[(reg.variable != "const") & (reg.p_value < .10)][["model", "variable", "coef", "p_value"]]
            add_table(doc, view, digits=6)
            caption(doc, "Bảng 5. Các hệ số đạt mức ý nghĩa 10%")

    # 12 trang kết quả: trang 25-36
    result_pages = [
        ("4. KẾT QUẢ PHÂN TÍCH", [f"Mẫu thực nghiệm có {len(prices):,} phiên và {total_n:,} bài. Phân bố theo nguồn nghiêng mạnh về social ({social_n/total_n:.1%}), chủ yếu do khả năng tách từng bài trong chủ đề F247. Cơ cấu này làm chỉ số tổng gần với tâm lý diễn đàn hơn giọng điệu báo chí; vì thế M4 tách hai kênh là kết quả trung tâm.", "Kết quả được trình bày theo thứ tự từ mô tả dữ liệu, cảm xúc, tương tác, tương quan đến hồi quy. Cách trình bày không lựa chọn riêng hệ số thuận lợi; các biến trễ không có ý nghĩa cũng được báo cáo để xác định giới hạn dự báo."], None),
        ("4.1. Độ phủ dữ liệu theo thời gian", ["Số bài thấp trong giai đoạn 2016–2020 và tăng mạnh từ 2021, đạt mức cao nhất trong năm 2023. Sự thay đổi phản ánh cả sự phát triển của diễn đàn và độ khả dụng kho lưu trữ, không nên diễn giải hoàn toàn như sự bùng nổ chú ý kinh tế. Phân tích toàn kỳ vì vậy có thể chịu thay đổi cấu trúc.", "Một kiểm định mở rộng nên chia trước/sau 2021 hoặc dùng biến giả năm. Trong phạm vi tiểu luận, bảng theo năm được dùng để minh bạch hóa phân bố; hệ số toàn kỳ được xem là quan hệ trung bình trong mẫu hơn là tham số bất biến."], "year_table"),
        ("4.2. Phân bố cảm xúc", [f"Nhãn trung tính chiếm {label_counts.get('neutral',0)/total_n:.1%}, tích cực {label_counts.get('positive',0)/total_n:.1%}, tiêu cực {label_counts.get('negative',0)/total_n:.1%}. Tỷ trọng tích cực cao hơn tiêu cực phù hợp với đặc điểm cộng đồng nắm giữ cổ phiếu, nhưng cũng có thể do từ điển dễ nhận diện từ tăng giá hơn cách nói mỉa mai hoặc phủ định phức tạp.", "Điểm sentiment ngày có trung bình 0,0601 khi tính trên tất cả phiên, gồm nhiều ngày 0 do không có bài. Khoảng giá trị −1 đến 1 cho thấy ngày có một bài duy nhất có thể đạt cực trị. Vì vậy article_count được đưa vào cùng điểm để phân biệt cường độ thông tin và sắc thái."], "label_table"),
        ("4.3. Giá, lợi suất và biến động HSG", ["Giá đóng cửa trung bình trong mẫu khoảng 11,20, với mức thấp 2,32 và cao 29,37 theo chuỗi nhà cung cấp. Log return trung bình ngày gần 0,00036, độ lệch chuẩn 0,02783; cực tiểu −0,07333 và cực đại 0,06996. Các giá trị phù hợp biên độ giao dịch cổ phiếu Việt Nam và cho thấy phân phối lợi suất có đuôi đáng kể.", "Volatility proxy trung bình 0,03475. Dữ liệu này lý giải việc dùng HAC và khuyến nghị mô hình GARCH trong nghiên cứu sau. Mô hình hiện tại giải thích lợi suất trung bình, không trực tiếp mô hình hóa phương sai có điều kiện."], "price_chart"),
        ("4.4. Tương tác công khai", ["Tương tác quan sát được tập trung ở diễn đàn. Nhiều bản ghi báo chí không hiển thị lượt xem hoặc bình luận, nên giá trị 0 trộn lẫn ‘không có’ với ‘không thu được’. Do đó comments và views được đưa vào M4 như biến kiểm soát thăm dò, không dùng để xếp hạng chất lượng nguồn.", "Phân phối tương tác lệch phải rất mạnh: một số ngày có hàng chục nghìn bình luận hoặc hàng triệu lượt xem, trong khi trung vị bằng 0. Biến đổi log(1+x), winsorization và mô hình theo phân vị là các kiểm định độ bền cần thiết nếu nghiên cứu được phát triển thành luận văn."], None),
        ("4.5. Tương quan sơ bộ", ["Tương quan đơn biến giúp nhận diện hướng liên hệ nhưng không kiểm soát các yếu tố đồng thời. Sentiment, số bài và tương tác có thể cùng tăng trong ngày giá biến động mạnh. Vì thế ma trận tương quan chỉ được dùng để sàng lọc đa cộng tuyến và mô tả, không thay thế hồi quy.", "Đặc biệt, news sentiment có nhiều giá trị thiếu được gán 0 vì số ngày có tin báo thấp hơn social. Hệ số news có thể bị co về 0. Kết quả tách kênh cần được hiểu trong bối cảnh độ phủ không cân bằng."], "corr_chart"),
        ("4.6. Mô hình M1 và M2: kiểm soát, cảm xúc cùng ngày", [f"M1 chỉ có volume change và volatility proxy, R²={models.loc[models.model=='M1_Kiem_soat','r_squared'].iloc[0]:.4f}. Khi thêm sentiment và số bài ở M2, R² tăng lên {models.loc[models.model=='M2_Cam_xuc_cung_ngay','r_squared'].iloc[0]:.4f}; kiểm định F có p={models.loc[models.model=='M2_Cam_xuc_cung_ngay','f_pvalue'].iloc[0]:.4f}.", f"Hệ số sentiment cùng ngày là {same_day.coef:.6f}, sai số chuẩn HAC {same_day.std_err_hac:.6f}, p={same_day.p_value:.4f}. Khi điểm tăng một đơn vị trên thang −1 đến 1, log return tăng trung bình khoảng 0,817 điểm phần trăm, giữ các biến khác không đổi. Đây là mức liên hệ kinh tế đáng chú ý nhưng không phải chiến lược giao dịch sau chi phí."], "m2_table"),
        ("4.7. Vai trò của số lượng bài", ["Trong M2, article_count có hệ số dương và đạt ý nghĩa 5%. Diễn giải hợp lý là những ngày HSG được nhắc đến nhiều thường đồng thời có lợi suất cao hơn trong mẫu. Tuy nhiên, tin tức có thể được đăng sau khi giá tăng, nên số bài vừa là chú ý vừa là phản ứng với thị trường.", "Article_count tiếp tục có ý nghĩa trong M3 và M5, trong khi các điểm sentiment trễ/lead không có ý nghĩa. Mẫu hình này gợi ý cường độ thảo luận có tính đồng thời rõ hơn hướng cảm xúc dài hạn. Kết quả phù hợp với lý thuyết chú ý nhưng cần timestamp trong phiên để xác định trình tự."], None),
        ("4.8. M3: cảm xúc quá khứ t−5 đến t−20", ["M3 có R² thấp và kiểm định toàn mô hình chỉ đạt mức biên ở 10%. Không biến sentiment trễ 5, 10, 15 hoặc 20 phiên nào có p dưới 10%. Dấu của các hệ số thay đổi theo độ trễ, không tạo một cấu trúc suy giảm đều có thể giải thích như quá trình hấp thụ thông tin.", "Kết quả không ủng hộ H4 về khả năng dự báo trung hạn trong đặc tả hiện tại. Điều này không chứng minh sentiment vô dụng; tín hiệu có thể tồn tại ở độ trễ 1–3 phiên, theo giờ, hoặc chỉ trong sự kiện cực đoan. Nó cũng có thể bị làm loãng bởi gán 0 cho ngày không có bài và sai số nhãn."], "lag_table"),
        ("4.9. M4: so sánh báo chí và mạng xã hội", [f"Trong M4, social sentiment có hệ số {social_coef.coef:.6f}, p={social_coef.p_value:.4f}; news sentiment không đạt ý nghĩa thống kê. R² của mô hình là {models.loc[models.model=='M4_Tach_kenh','r_squared'].iloc[0]:.4f}, cao nhất trong năm đặc tả nhưng vẫn dưới 1%.", "Kết quả ủng hộ một phần H3: cảm xúc xã hội đồng biến với lợi suất cùng ngày mạnh hơn kênh news trong mẫu. Không nên kết luận mạng xã hội ‘gây ra’ biến động, vì tỷ trọng F247 lớn, timestamp chưa tách trước/sau đóng cửa và nhà đầu tư có thể bình luận theo giá đang chạy."], "m4_table"),
        ("4.10. M5 và kiểm định chiều ngược", ["M5 dùng sentiment ở các mốc tương lai như phép chẩn đoán liệu lợi suất hiện tại đi trước thảo luận sau đó. Không hệ số lead nào đạt mức 10%; kiểm định toàn mô hình cũng không có ý nghĩa ở 10%. Kết quả này chưa cho thấy phản ứng kéo dài ổn định đến 5–20 phiên.", "Cần nhấn mạnh M5 không phải mô hình dự báo và không được dùng trong giao dịch. Việc trình bày riêng giúp ngăn rò rỉ dữ liệu. Để kiểm định chiều ngược tốt hơn, nghiên cứu tương lai nên dùng VAR/Granger với chuỗi dày, kiểm tra tính dừng và chọn độ trễ bằng tiêu chuẩn thông tin."], "m5_table"),
        ("4.11. Đánh giá giả thuyết và độ lớn kinh tế", ["H1 được ủng hộ ở mức liên hệ cùng ngày; H2 được ủng hộ một phần qua article_count nhưng bằng chứng tương tác yếu; H3 được ủng hộ có điều kiện do social sentiment có ý nghĩa còn news sentiment không; H4 không được ủng hộ ở 5–20 phiên. Cấu trúc kết quả nhất quán với phản ứng nhanh và chú ý đồng thời hơn dự báo dài hạn.", "R² thấp nhắc rằng phần lớn biến động lợi suất HSG đến từ yếu tố không có trong mô hình. Một điểm sentiment cực trị không nên được chuyển trực tiếp thành dự báo 0,8% vì quan hệ tuyến tính là trung bình mẫu, và sai số dự báo cá biệt lớn. Giá trị thực tiễn nằm ở vai trò cảnh báo chú ý, không phải tín hiệu mua bán độc lập."], "summary_table"),
        ("4.12. Kiểm tra độ tin cậy, hạn chế và phân tích bổ sung", ["Độ tin cậy bị giới hạn bởi nhãn quy tắc chưa được con người xác nhận, mất cân đối nguồn, thay đổi độ phủ theo năm, tương tác thiếu và khả năng nội dung trùng ngữ nghĩa. Hồi quy chưa có VN-Index, lợi suất ngành thép, giá HRC, tỷ giá, lãi suất và biến sự kiện doanh nghiệp. Các biến bỏ sót có thể tạo tương quan giả.", "Các bước bổ sung ưu tiên gồm: gán tay mẫu phân tầng để kiểm tra từ điển; dùng sentiment trọng số tương tác đã log; thêm lợi suất thị trường/ngành; kiểm định sự kiện quanh công bố kết quả kinh doanh; chia giai đoạn; và dùng hồi quy phân vị hoặc GARCH-X cho biến động. Kết luận hiện tại chỉ có hiệu lực trong bộ dữ liệu và đặc tả đã công bố."], "evidence_table"),
    ]

    for title, texts, marker in result_pages:
        page(doc, title, texts, level=1 if title.startswith("4. ") else 2)
        if marker == "year_table":
            pivot = d["years"].pivot(index="year", columns="source_type", values="article_count").fillna(0).reset_index()
            add_table(doc, pivot, digits=0); caption(doc, "Bảng 6. Số bài theo năm và loại nguồn")
        elif marker == "label_table":
            lc = articles.sentiment_label.value_counts().rename_axis("Nhãn").reset_index(name="Số bài")
            lc["Tỷ lệ"] = lc["Số bài"] / total_n
            add_table(doc, lc, digits=4); caption(doc, "Bảng 7. Cơ cấu cảm xúc toàn mẫu")
        elif marker == "price_chart":
            path = OUTPUT_DIR / "charts" / "hsg_close_price.png"
            if path.exists(): doc.add_picture(str(path), width=Inches(6.1)); caption(doc, "Hình 1. Diễn biến giá đóng cửa HSG")
        elif marker == "corr_chart":
            path = OUTPUT_DIR / "charts" / "correlation_heatmap.png"
            if path.exists(): doc.add_picture(str(path), width=Inches(5.4)); caption(doc, "Hình 2. Ma trận tương quan các biến chính")
        elif marker in {"m2_table", "m4_table", "m5_table"}:
            model_map = {"m2_table": "M2_Cam_xuc_cung_ngay", "m4_table": "M4_Tach_kenh", "m5_table": "M5_Chieu_nguoc"}
            view = reg[reg.model == model_map[marker]][["variable", "coef", "std_err_hac", "p_value"]]
            add_table(doc, view, digits=6); caption(doc, f"Bảng kết quả {model_map[marker]}")
        elif marker == "lag_table":
            add_table(doc, lag_rows[["variable", "coef", "std_err_hac", "p_value"]], digits=6); caption(doc, "Bảng 8. Hệ số sentiment trễ trong M3")
        elif marker == "summary_table":
            add_table(doc, models, ["model", "nobs", "r_squared", "adj_r_squared", "f_pvalue"], 4); caption(doc, "Bảng 9. So sánh năm mô hình")
        elif marker == "evidence_table":
            ev = pd.DataFrame([
                ["sentiment_articles.csv", len(articles), "Dữ liệu bài và điểm cảm xúc"],
                ["hsg_ohlcv_daily.csv", len(prices), "OHLCV và lợi suất"],
                ["price_sentiment_comparison.csv", len(d["merged"]), "Dữ liệu ghép và lead/lag"],
                ["regression_results_detailed.csv", len(reg), "Hệ số OLS-HAC"],
                ["research_evidence.xlsx", 9, "Workbook minh chứng nhiều sheet"],
            ], columns=["Tệp", "Số dòng/sheet", "Nội dung"])
            add_table(doc, ev, digits=0); caption(doc, "Bảng 10. Tệp minh chứng có thể kiểm tra lại")

    page(doc, "5. KẾT LUẬN VÀ HÀM Ý", [
        f"Nghiên cứu xây dựng được chuỗi xử lý tái lập từ {total_n:,} bài và {len(prices):,} phiên HSG. Bằng chứng chính là cảm xúc tổng và cảm xúc xã hội đồng biến có ý nghĩa với log return cùng ngày, trong khi các độ trễ 5–20 phiên không có ý nghĩa. Do đó, truyền thông xã hội trong mẫu phù hợp với vai trò phản ánh và khuếch đại chú ý ngắn hạn hơn là công cụ dự báo trung hạn độc lập.",
        "Đối với nhà đầu tư, sentiment nên được dùng như chỉ báo bối cảnh cùng với giá, khối lượng, thông tin cơ bản và quản trị rủi ro; không dùng riêng làm lệnh mua bán. Đối với doanh nghiệp, theo dõi thay đổi sắc thái và số bài giúp phát hiện khủng hoảng thông tin hoặc hiểu sai cần phản hồi. Đối với nhà nghiên cứu, đóng góp quan trọng là schema, checkpoint và tách kênh nguồn.",
        "Kết luận cần được kiểm tra lại sau khi có mẫu nhãn thủ công độc lập. So sánh hệ số giữa các phiên bản từ điển và giữa các giai đoạn sẽ là kiểm định độ bền cần thiết. Phạm vi hiện tại không chứng minh quan hệ nhân quả, nhưng cung cấp bằng chứng định lượng có kiểm soát trên bộ dữ liệu đã lưu.",
    ], level=1)

    references = [
        "Antweiler, W., & Frank, M. Z. (2004). Is all that talk just noise? The information content of Internet stock message boards. The Journal of Finance, 59(3), 1259–1294. https://doi.org/10.1111/j.1540-6261.2004.00662.x",
        "Baker, M., & Wurgler, J. (2006). Investor sentiment and the cross-section of stock returns. The Journal of Finance, 61(4), 1645–1680. https://doi.org/10.1111/j.1540-6261.2006.00885.x",
        "Barber, B. M., & Odean, T. (2008). All that glitters: The effect of attention and news on the buying behavior of individual and institutional investors. The Review of Financial Studies, 21(2), 785–818. https://doi.org/10.1093/rfs/hhm079",
        "Barberis, N., Shleifer, A., & Vishny, R. (1998). A model of investor sentiment. Journal of Financial Economics, 49(3), 307–343. https://doi.org/10.1016/S0304-405X(98)00027-0",
        "Bollen, J., Mao, H., & Zeng, X. (2011). Twitter mood predicts the stock market. Journal of Computational Science, 2(1), 1–8. https://doi.org/10.1016/j.jocs.2010.12.007",
        "Da, Z., Engelberg, J., & Gao, P. (2011). In search of attention. The Journal of Finance, 66(5), 1461–1499. https://doi.org/10.1111/j.1540-6261.2011.01679.x",
        "De Long, J. B., Shleifer, A., Summers, L. H., & Waldmann, R. J. (1990). Noise trader risk in financial markets. Journal of Political Economy, 98(4), 703–738. https://doi.org/10.1086/261703",
        "Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. Econometrica, 50(4), 987–1007. https://doi.org/10.2307/1912773",
        "Fama, E. F. (1970). Efficient capital markets: A review of theory and empirical work. The Journal of Finance, 25(2), 383–417. https://doi.org/10.2307/2325486",
        "Kahneman, D., & Tversky, A. (1979). Prospect theory: An analysis of decision under risk. Econometrica, 47(2), 263–291. https://doi.org/10.2307/1914185",
        "Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. The Journal of Finance, 66(1), 35–65. https://doi.org/10.1111/j.1540-6261.2010.01625.x",
        "MacKinlay, A. C. (1997). Event studies in economics and finance. Journal of Economic Literature, 35(1), 13–39.",
        "Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica, 55(3), 703–708. https://doi.org/10.2307/1913610",
        "Shleifer, A., & Vishny, R. W. (1997). The limits of arbitrage. The Journal of Finance, 52(1), 35–55. https://doi.org/10.1111/j.1540-6261.1997.tb03807.x",
        "Sprenger, T. O., Tumasjan, A., Sandner, P. G., & Welpe, I. M. (2014). Tweets and trades: The information content of stock microblogs. European Financial Management, 20(5), 926–957. https://doi.org/10.1111/j.1468-036X.2013.12007.x",
        "Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media in the stock market. The Journal of Finance, 62(3), 1139–1168. https://doi.org/10.1111/j.1540-6261.2007.01232.x",
        "Wooldridge, J. M. (2020). Introductory econometrics: A modern approach (7th ed.). Cengage Learning.",
    ]
    page(doc, "TÀI LIỆU THAM KHẢO", [], level=1)
    for ref in references:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.line_spacing = 1.5

    page(doc, "PHỤ LỤC: MINH CHỨNG DỮ LIỆU VÀ PHẦN MỀM", [
        "Lệnh tái tạo toàn bộ kết quả từ dữ liệu đã lưu: .\\.python311\\python.exe run_pipeline.py.",
        "Workbook outputs/excel/research_evidence.xlsx gồm các sheet nguồn dữ liệu, dữ liệu theo năm, phân bố nhãn, độ phủ tương tác, thống kê mô tả, tương quan, tổng hợp mô hình, hệ số hồi quy, so sánh ngày và dữ liệu ghép. Tệp outputs/evidence/analysis_metadata.json ghi thời điểm chạy, phiên bản Python, số dòng và hệ số có ý nghĩa.",
        "Phương pháp sentiment hiện tại chỉ dùng từ điển và quy tắc tài chính trong mã nguồn. Pipeline không tải lại dữ liệu và không huấn luyện mô hình AI.",
    ], level=1)
    sample = articles[["source_type", "source_name", "published_date", "title", "sentiment_label", "sentiment_score"]].head(8).copy()
    sample["published_date"] = sample["published_date"].dt.strftime("%d/%m/%Y")
    sample["title"] = sample["title"].astype(str).str.slice(0, 55)
    add_table(doc, sample, digits=4)
    caption(doc, "Phụ lục 1. Mẫu bản ghi sentiment dùng để đối chiếu")

    output = available_output_path(
        OUTPUT_DIR / "report" / "tieu_luan_HSG_hoan_chinh_20260613.docx"
    )
    doc.save(output)
    text_content = " ".join(p.text for p in doc.paragraphs)
    metadata = {
        "output": str(output),
        "planned_pages": 39,
        "method_result_pages": 24,
        "method_result_ratio": 24 / 39,
        "paragraphs": len(doc.paragraphs),
        "word_count_approx": len(text_content.split()),
        "tables": len(doc.tables),
        "images": len(doc.inline_shapes),
    }
    metadata_path = available_output_path(OUTPUT_DIR / "evidence" / "report_metadata.json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    path = build_report()
    print(f"Wrote report to {path}")
