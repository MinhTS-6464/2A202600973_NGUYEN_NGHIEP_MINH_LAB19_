"""Generate the final Vietnamese LAB19 report as a polished DOCX."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "LAB19_GraphRAG_Report.docx"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
NAVY = "203748"
GRAY = "666666"
LIGHT_GRAY = "F2F4F7"
LIGHT_BLUE = "E8EEF5"
WHITE = "FFFFFF"
BLACK = "000000"


def set_run_font(
    run,
    *,
    name: str = "Calibri",
    size: float | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
    color: str | None = None,
) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (
        ("top", top),
        ("start", start),
        ("bottom", bottom),
        ("end", end),
    ):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_table_widths(table, widths: list[int]) -> None:
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_table_borders(table, color="C8CDD3", size="4") -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for name in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = borders.find(qn(f"w:{name}"))
        if border is None:
            border = OxmlElement(f"w:{name}")
            borders.append(border)
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), size)
        border.set(qn("w:color"), color)


def style_table(table, header_fill=LIGHT_GRAY) -> None:
    set_table_borders(table)
    set_repeat_table_header(table.rows[0])
    for index, row in enumerate(table.rows):
        for cell in row.cells:
            if index == 0:
                shade_cell(cell, header_fill)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(3)
                paragraph.paragraph_format.line_spacing = 1.0
                for run in paragraph.runs:
                    set_run_font(
                        run,
                        size=9,
                        bold=(index == 0),
                        color=BLACK,
                    )


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Trang ")
    set_run_font(run, size=9, color=GRAY)
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr_text)
    run._r.append(fld_char_end)


def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1

    for style_name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ):
        style = styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    header = section.header.paragraphs[0]
    header.text = "LAB DAY 19 | GRAPHRAG VỚI TECH/EV CORPUS"
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for run in header.runs:
        set_run_font(run, size=9, bold=True, color=GRAY)
    add_page_number(section.footer.paragraphs[0])


def add_title_page(document: Document) -> None:
    for _ in range(5):
        document.add_paragraph()
    kicker = document.add_paragraph()
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = kicker.add_run("BÁO CÁO THỰC HÀNH • DAY 19")
    set_run_font(run, size=11, bold=True, color=BLUE)
    kicker.paragraph_format.space_after = Pt(18)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(10)
    run = title.add_run("XÂY DỰNG HỆ THỐNG GRAPHRAG")
    set_run_font(run, size=28, bold=True, color=NAVY)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(26)
    run = subtitle.add_run(
        "LangExtract + OpenAI + NetworkX + Neo4j\n"
        "So sánh GraphRAG và Flat RAG trên Tech/EV Corpus"
    )
    set_run_font(run, size=14, color=DARK_BLUE)

    meta = document.add_table(rows=4, cols=2)
    values = [
        ("Học phần", "Laboratory Day 19"),
        ("Sinh viên", "........................................................"),
        ("Ngày hoàn thành", "23/06/2026"),
        ("Môi trường", "Python 3.12 • OpenAI • Docker • Windows"),
    ]
    for row, (label, value) in zip(meta.rows, values):
        row.cells[0].text = label
        row.cells[1].text = value
        shade_cell(row.cells[0], LIGHT_BLUE)
        for run in row.cells[0].paragraphs[0].runs:
            set_run_font(run, size=10, bold=True, color=NAVY)
        for run in row.cells[1].paragraphs[0].runs:
            set_run_font(run, size=10)
    set_table_widths(meta, [2100, 7260])
    set_table_borders(meta, color="D8DEE6")

    document.add_paragraph()
    note = document.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = note.add_run(
        "Notebook giáo viên được tái sử dụng làm khung trình diễn; "
        "pipeline chính được triển khai bằng các module Python có checkpoint."
    )
    set_run_font(run, size=9.5, italic=True, color=GRAY)
    document.add_page_break()


def add_bullets(document: Document, items: Iterable[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.left_indent = Inches(0.5)
        paragraph.paragraph_format.first_line_indent = Inches(-0.25)
        paragraph.paragraph_format.space_after = Pt(6)
        run = paragraph.add_run(item)
        set_run_font(run, size=11)


def add_numbered(document: Document, items: Iterable[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Number")
        paragraph.paragraph_format.left_indent = Inches(0.5)
        paragraph.paragraph_format.first_line_indent = Inches(-0.25)
        paragraph.paragraph_format.space_after = Pt(6)
        run = paragraph.add_run(item)
        set_run_font(run, size=11)


def add_caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(10)
    run = paragraph.add_run(text)
    set_run_font(run, size=9.5, italic=True, color=GRAY)


def set_last_image_alt(document: Document, title: str, description: str) -> None:
    shape = document.inline_shapes[-1]
    doc_pr = shape._inline.docPr
    doc_pr.set("title", title)
    doc_pr.set("descr", description)


def add_callout(document: Document, label: str, text: str) -> None:
    table = document.add_table(rows=1, cols=1)
    set_table_widths(table, [9360])
    set_table_borders(table, color="D8DEE6")
    shade_cell(table.cell(0, 0), "F4F6F9")
    paragraph = table.cell(0, 0).paragraphs[0]
    run = paragraph.add_run(f"{label}: ")
    set_run_font(run, size=10.5, bold=True, color=NAVY)
    run = paragraph.add_run(text)
    set_run_font(run, size=10.5)
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def add_key_value_table(document: Document, rows: list[tuple[str, str]]) -> None:
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Chỉ số"
    table.rows[0].cells[1].text = "Kết quả"
    for label, value in rows:
        cells = table.add_row().cells
        cells[0].text = label
        cells[1].text = value
    set_table_widths(table, [3600, 5760])
    style_table(table, header_fill=LIGHT_BLUE)


def build_report() -> Document:
    chunking = json.loads(
        (ROOT / "data" / "chunking_report.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (ROOT / "data" / "extraction_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    validation = json.loads(
        (ROOT / "data" / "extraction_validation_report.json").read_text(
            encoding="utf-8"
        )
    )
    normalization = json.loads(
        (ROOT / "data" / "normalization_report.json").read_text(
            encoding="utf-8"
        )
    )
    graph_stats = json.loads(
        (ROOT / "data" / "graph_stats.json").read_text(encoding="utf-8")
    )
    evaluation = json.loads(
        (ROOT / "outputs" / "evaluation.json").read_text(encoding="utf-8")
    )
    evaluation_summary = json.loads(
        (ROOT / "outputs" / "evaluation_summary.json").read_text(
            encoding="utf-8"
        )
    )
    cost = json.loads(
        (ROOT / "outputs" / "cost_report.json").read_text(encoding="utf-8")
    )

    document = Document()
    configure_document(document)
    add_title_page(document)

    document.add_heading("Tóm tắt điều hành", level=1)
    document.add_paragraph(
        "Bài lab triển khai một pipeline GraphRAG end-to-end cho corpus về "
        "công ty và thị trường xe điện. LangExtract sử dụng OpenAI để trích "
        "xuất entity/relationship có source grounding; các quan hệ được chuẩn "
        "hóa thành knowledge graph trong NetworkX và mirror sang Neo4j. Một "
        "Flat RAG baseline sử dụng OpenAI embeddings được xây dựng trên cùng "
        "589 chunks để so sánh công bằng."
    )
    add_key_value_table(
        document,
        [
            ("Tài liệu đầu vào", str(chunking["source_document_count"])),
            ("Tài liệu văn bản hợp lệ", str(chunking["processed_document_count"])),
            ("Chunks", str(chunking["chunk_count"])),
            ("Extraction hợp lệ", f"{validation['valid_extraction_count']:,}"),
            ("Entity canonical", f"{normalization['canonical_entity_count']:,}"),
            ("Knowledge-graph edges", f"{normalization['normalized_edge_count']:,}"),
            (
                "Benchmark",
                "20 câu; GraphRAG thắng 4, Flat RAG thắng 16",
            ),
            (
                "Chi phí pipeline chính",
                f"Ước tính ${cost['main_pipeline_estimated_total_usd']:.4f}",
            ),
        ],
    )
    add_callout(
        document,
        "Kết luận chính",
        "Flat RAG đạt chất lượng tổng thể cao hơn cho corpus này, trong khi "
        "GraphRAG nhanh hơn, tiết kiệm token hơn và thắng các câu cần nối "
        "nhiều thực thể như Tesla–BYD–China hoặc investor sentiment.",
    )

    document.add_heading("1. Mục tiêu và câu hỏi nghiên cứu", level=1)
    document.add_paragraph(
        "Mục tiêu của bài lab là xây dựng pipeline GraphRAG hoàn chỉnh từ dữ "
        "liệu thô đến truy vấn đa bước, sau đó đánh giá định lượng với Flat "
        "RAG. Ba câu hỏi nghiên cứu cốt lõi được trả lời như sau:"
    )
    document.add_heading("1.1 Entity và thuộc tính", level=2)
    document.add_paragraph(
        "Entity là đối tượng có danh tính và có thể tham gia nhiều quan hệ "
        "(Tesla, BYD, United States, Inflation Reduction Act). Thuộc tính mô "
        "tả entity hoặc một quan sát cụ thể. Schema và few-shot examples buộc "
        "LLM sử dụng vocabulary kiểm soát, đồng thời mỗi extraction phải ánh "
        "xạ về đúng đoạn nguồn."
    )
    document.add_heading("1.2 Vai trò của deduplication", level=2)
    document.add_paragraph(
        "Nếu Tesla, Tesla Inc. và Tesla Motors trở thành ba node khác nhau, "
        "các cạnh bị phân mảnh và traversal 2-hop bỏ sót thông tin. Pipeline "
        "sử dụng manual aliases, normalized key và fuzzy matching bảo thủ theo "
        "entity type. Tên chứa số không fuzzy-merge để tránh gộp sai các mục "
        "tiêu như $200/kWh và $250/kWh."
    )
    document.add_heading("1.3 BFS và vector search", level=2)
    document.add_paragraph(
        "Vector search tìm các passage gần câu hỏi về ngữ nghĩa; BFS/traversal "
        "đi theo quan hệ được biểu diễn rõ ràng giữa các node. Flat RAG phù "
        "hợp với câu factual nằm trong một passage, còn GraphRAG hữu ích hơn "
        "khi phải nối A–B–C qua nhiều tài liệu."
    )

    document.add_heading("2. Dữ liệu và tiền xử lý", level=1)
    add_numbered(
        document,
        [
            "Đọc 70 file TXT và tách Query, Title, Link, Snippet, Full Content.",
            "Chuẩn hóa UTF-8, khoảng trắng và loại boilerplate giao diện rõ ràng.",
            "Kiểm tra chất lượng văn bản bằng replacement/control-character ratio.",
            "Chia văn bản thành chunks tối đa 3.000 ký tự, overlap 300 ký tự.",
        ],
    )
    add_callout(
        document,
        "Ngoại lệ dữ liệu",
        "`doc_50` và `doc_60` là byte PDF bị đọc như văn bản, có tỷ lệ ký tự "
        "thay thế và control-character trên 40%. Hai tài liệu được ghi nhận "
        "trong chunking_report.json và không gửi vào LLM để tránh tiêu tốn "
        "token cho dữ liệu không có ý nghĩa.",
    )
    add_key_value_table(
        document,
        [
            ("Tài liệu nguồn", "70"),
            ("Tài liệu được xử lý", "68"),
            ("Tài liệu bị loại do binary/corrupt", "2"),
            ("Số chunks", "589"),
            ("Chunk size / overlap", "3.000 / 300 ký tự"),
        ],
    )

    document.add_heading("3. Entity–Relation Extraction với LangExtract", level=1)
    document.add_paragraph(
        "LangExtract được cài từ package `langextract[openai]` và sử dụng "
        "`gpt-4o-mini`. Schema gồm hai extraction class: `entity` và "
        "`relationship`. Relationship lưu subject, predicate, object, type "
        "và evidence nguyên văn. Toàn bộ corpus được xử lý bằng script có "
        "checkpoint/resume ở cấp chunk."
    )
    add_key_value_table(
        document,
        [
            ("Model", manifest["model"]),
            ("Chunks hoàn tất", f"{manifest['completed_chunk_count']}/589"),
            ("Request lỗi", str(manifest["error_chunk_count"])),
            ("Extraction thô", f"{manifest['extraction_count']:,}"),
            ("Grounded extraction", f"{manifest['grounded_count']:,}"),
            ("Grounding rate", "99,13%"),
            ("Extraction hợp lệ sau filter", f"{validation['valid_extraction_count']:,}"),
            ("Extraction bị loại", f"{validation['removed_extraction_count']:,}"),
        ],
    )
    document.add_paragraph(
        "Các extraction bị loại chủ yếu do predicate ngoài vocabulary "
        f"({validation['removal_reason_counts']['invalid_predicate']}) hoặc "
        f"không align được về source span "
        f"({validation['removal_reason_counts']['not_grounded']})."
    )

    document.add_heading("4. Xây dựng knowledge graph", level=1)
    document.add_paragraph(
        "Relationship hợp lệ được chuyển thành triples giàu provenance, gồm "
        "document_id, chunk_id, URL, evidence và character offsets. Sau "
        "deduplication, graph được xây bằng `nx.MultiDiGraph` để cho phép hai "
        "entity có nhiều loại quan hệ song song."
    )
    add_key_value_table(
        document,
        [
            ("Raw triples", f"{normalization['raw_triple_count']:,}"),
            ("Normalized edges", f"{normalization['normalized_edge_count']:,}"),
            ("Canonical entities", f"{normalization['canonical_entity_count']:,}"),
            ("Merged aliases", str(normalization["merged_alias_count"])),
            ("Weak components", f"{graph_stats['weak_component_count']:,}"),
            ("Largest weak component", f"{graph_stats['largest_weak_component_size']:,} nodes"),
            ("Isolated nodes", str(graph_stats["isolate_count"])),
        ],
    )
    document.add_picture(str(ROOT / "outputs" / "graph.png"), width=Inches(6.35))
    set_last_image_alt(
        document,
        "Knowledge graph overview",
        "Overview of important connected entities in the LAB19 EV knowledge graph, colored by entity type.",
    )
    add_caption(
        document,
        "Hình 1. Knowledge graph gồm các entity kết nối quan trọng "
        "(màu thể hiện entity type).",
    )
    document.add_picture(
        str(ROOT / "outputs" / "graph_tesla_2hop.png"),
        width=Inches(6.35),
    )
    set_last_image_alt(
        document,
        "Tesla two-hop knowledge graph",
        "Two-hop neighborhood around Tesla in the LAB19 knowledge graph, with Tesla highlighted at the center.",
    )
    add_caption(
        document,
        "Hình 2. Ego graph 2-hop quanh Tesla; node trung tâm được viền đậm.",
    )

    document.add_heading("5. NetworkX và Neo4j", level=1)
    document.add_paragraph(
        "NetworkX là nguồn graph chính cho thuật toán và truy vấn. Toàn bộ "
        "graph được lưu tại `data/graph.graphml`. Neo4j Community 5 chạy bằng "
        "Docker được dùng như bản mirror phục vụ trực quan hóa và Cypher."
    )
    add_bullets(
        document,
        [
            "Neo4j Browser: http://localhost:7474.",
            "Database đã import 4.926 Entity nodes và 3.713 RELATION edges.",
            "Constraint unique trên entity_id và index trên entity name.",
            "Cypher 2-hop mẫu được lưu trong neo4j_queries.cypher.",
        ],
    )
    paragraph = document.add_paragraph()
    run = paragraph.add_run(
        'MATCH path = (tesla:Entity {name: "Tesla"})-[*1..2]-(neighbor:Entity)\n'
        "RETURN path LIMIT 100;"
    )
    set_run_font(run, name="Consolas", size=9.5, color=NAVY)
    shade = OxmlElement("w:shd")
    shade.set(qn("w:fill"), "F4F6F9")
    paragraph._p.get_or_add_pPr().append(shade)

    document.add_heading("6. GraphRAG và Flat RAG", level=1)
    document.add_heading("6.1 GraphRAG", level=2)
    add_numbered(
        document,
        [
            "Chuẩn hóa câu hỏi và entity linking bằng exact alias/fuzzy fallback.",
            "Chọn tối đa 5 seed entities.",
            "Duyệt graph không hướng trong phạm vi 2-hop.",
            "Xếp hạng cạnh theo seed proximity, lexical overlap và support count.",
            "Textualize graph facts và evidence, sau đó gửi cho OpenAI để sinh câu trả lời có citation.",
        ],
    )
    document.add_heading("6.2 Flat RAG", level=2)
    add_numbered(
        document,
        [
            "Tạo embedding cho 589 chunks bằng text-embedding-3-small.",
            "Lưu ma trận 589 × 1.536 trong flat_index.npz.",
            "Embedding câu hỏi và cosine similarity với toàn bộ chunks.",
            "Lấy top-5 passages và gửi cho cùng answer model.",
        ],
    )
    document.add_heading("6.3 Thiết kế so sánh", level=2)
    document.add_paragraph(
        "Hai hệ thống dùng cùng corpus, cùng answer model và cùng quy tắc "
        "citation. Bộ benchmark gồm 20 câu, chia đều factual, comparison, "
        "multi-hop và sentiment. LLM judge chấm correctness, completeness, "
        "faithfulness và citation quality theo thang 0–2 mỗi tiêu chí."
    )

    document.add_heading("7. Kết quả benchmark", level=1)
    table = document.add_table(rows=1, cols=3)
    for cell, text in zip(
        table.rows[0].cells, ["Chỉ số", "GraphRAG", "Flat RAG"]
    ):
        cell.text = text
    benchmark_rows = [
        (
            "Điểm trung bình / 8",
            f"{evaluation_summary['graph_average_score_out_of_8']:.2f}",
            f"{evaluation_summary['flat_average_score_out_of_8']:.2f}",
        ),
        (
            "Latency trung bình",
            f"{evaluation_summary['graph_average_latency_seconds']:.3f}s",
            f"{evaluation_summary['flat_average_latency_seconds']:.3f}s",
        ),
        (
            "Generation tokens",
            f"{evaluation_summary['graph_total_generation_tokens']:,}",
            f"{evaluation_summary['flat_total_generation_tokens']:,}",
        ),
        (
            "Số câu thắng",
            str(evaluation_summary["winner_counts"]["graph"]),
            str(evaluation_summary["winner_counts"]["flat"]),
        ),
    ]
    for metric, graph_value, flat_value in benchmark_rows:
        cells = table.add_row().cells
        cells[0].text = metric
        cells[1].text = graph_value
        cells[2].text = flat_value
    set_table_widths(table, [4260, 2550, 2550])
    style_table(table, header_fill=LIGHT_BLUE)

    document.add_paragraph(
        "GraphRAG sử dụng ít hơn 63,3% generation token và nhanh hơn 27,8% "
        "trung bình. Tuy nhiên, Flat RAG đạt điểm chất lượng cao hơn vì nhiều "
        "câu factual trong corpus có đáp án nằm trực tiếp trong một hoặc hai "
        "passage tương đồng."
    )
    document.add_heading("7.1 Kết quả theo nhóm câu hỏi", level=2)
    category_table = document.add_table(rows=1, cols=4)
    for cell, text in zip(
        category_table.rows[0].cells,
        ["Nhóm", "Số câu", "GraphRAG", "Flat RAG"],
    ):
        cell.text = text
    for category, values in evaluation_summary["by_category"].items():
        cells = category_table.add_row().cells
        cells[0].text = category
        cells[1].text = str(values["count"])
        cells[2].text = f"{values['graph_average_score']:.2f}"
        cells[3].text = f"{values['flat_average_score']:.2f}"
    set_table_widths(category_table, [3300, 1560, 2250, 2250])
    style_table(category_table)

    document.add_heading("7.2 Trường hợp GraphRAG thắng", level=2)
    graph_wins = [row for row in evaluation if row["judge"]["winner"] == "graph"]
    for row in graph_wins:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(f"{row['id']} — {row['question']}")
        set_run_font(run, bold=True, size=10.5, color=NAVY)
        paragraph = document.add_paragraph(
            f"GraphRAG {row['judge']['graph']['total']}/8; "
            f"Flat RAG {row['judge']['flat']['total']}/8. "
            f"{row['judge']['rationale']}"
        )
        paragraph.paragraph_format.left_indent = Inches(0.25)

    document.add_heading("7.3 Hạn chế quan sát được", level=2)
    add_bullets(
        document,
        [
            "GraphRAG trả sai q02 về thị phần Tesla Q1 2024 do chọn graph fact không phù hợp.",
            "Entity linking có thể chọn nhiều node tên gần nhau nhưng khác entity type.",
            "Predicate AFFECTS quá tổng quát làm giảm tính phân biệt của graph.",
            "LLM judge giúp đánh giá lặp lại nhưng không thay thế hoàn toàn kiểm tra thủ công.",
            "GraphRAG không mặc nhiên tốt hơn Flat RAG; lợi ích phụ thuộc loại câu hỏi và chất lượng graph.",
        ],
    )

    document.add_heading("8. Chi phí và thời gian", level=1)
    extraction_cost = cost["extraction_estimate"]
    index_cost = cost["flat_index_estimate"]
    eval_cost = cost["evaluation_measured"]
    cost_table = document.add_table(rows=1, cols=4)
    for cell, text in zip(
        cost_table.rows[0].cells,
        ["Giai đoạn", "Token", "Thời gian", "Chi phí USD"],
    ):
        cell.text = text
    rows = [
        (
            "LangExtract toàn corpus",
            (
                f"{extraction_cost['input_tokens_estimated']:,} input + "
                f"{extraction_cost['output_tokens_estimated']:,} output"
            ),
            "3.184,3s",
            f"${extraction_cost['cost_usd_estimated']:.4f}",
        ),
        (
            "Flat embedding index",
            f"{index_cost['embedding_tokens_estimated']:,}",
            f"{index_cost['elapsed_seconds_measured']:.3f}s",
            f"${index_cost['cost_usd_estimated']:.4f}",
        ),
        (
            "Benchmark + judge",
            "114.073 generation + 344 embedding",
            "Đo theo từng query",
            (
                f"${eval_cost['generation_cost_usd_estimated_from_measured_tokens'] + eval_cost['query_embedding_cost_usd_estimated']:.4f}"
            ),
        ),
    ]
    for values in rows:
        cells = cost_table.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = value
    set_table_widths(cost_table, [2600, 3100, 1900, 1760])
    style_table(cost_table)
    add_callout(
        document,
        "Tổng ước tính",
        f"${cost['main_pipeline_estimated_total_usd']:.4f} cho pipeline chính. "
        "Con số không bao gồm pilot, smoke test và sample queries. LangExtract "
        "không lưu provider usage theo request nên token extraction được ước "
        "tính bằng tiktoken. OpenAI Usage Dashboard là nguồn billing chính thức.",
    )
    document.add_paragraph(
        "Giá tham chiếu tại thời điểm 23/06/2026: gpt-4o-mini "
        "$0,15/1M input tokens và $0,60/1M output tokens; "
        "text-embedding-3-small $0,02/1M tokens."
    )

    document.add_heading("9. Tái sử dụng tài liệu giáo viên cung cấp", level=1)
    document.add_heading("9.1 Repository google/langextract", level=2)
    add_bullets(
        document,
        [
            "Sử dụng LangExtract làm extraction backend chính.",
            "Áp dụng few-shot examples, controlled schema và source grounding.",
            "Sử dụng char_interval để lọc extraction không bám nguồn.",
            "Tạo HTML visualization cho ba tài liệu pilot.",
        ],
    )
    document.add_heading("9.2 Notebook graphrag_lab.ipynb", level=2)
    document.add_paragraph(
        "Notebook gốc được sử dụng như kiến trúc tham chiếu: MultiDiGraph, "
        "deduplication, vector index, entity linking, traversal 2-hop, Neo4j "
        "và benchmark. Không chạy notebook nguyên trạng vì cấu hình mặc định "
        "dùng Gemini/Colab, sai đường dẫn dataset và thiếu biến LX_PROMPT/"
        "LX_EXAMPLES. Một notebook mới `graphrag_lab_completed.ipynb` đã được "
        "tạo và execute thành công; notebook đọc artifact hiện có và không gọi "
        "API khi mở."
    )

    document.add_heading("10. Kết luận và hướng cải tiến", level=1)
    document.add_paragraph(
        "Bài lab đã hoàn thành pipeline GraphRAG end-to-end với source "
        "grounding, provenance, checkpoint, graph persistence, Neo4j mirror và "
        "benchmark 20 câu. Kết quả cho thấy Flat RAG là baseline mạnh cho câu "
        "factual, trong khi GraphRAG có lợi thế ở các câu tổng hợp thực thể và "
        "sử dụng context gọn hơn."
    )
    add_bullets(
        document,
        [
            "Bổ sung embedding-based entity linking thay vì chỉ exact/fuzzy text.",
            "Tách predicate AFFECTS thành các quan hệ cụ thể hơn.",
            "Rerank graph facts bằng cross-encoder hoặc LLM trước khi answer generation.",
            "Kết hợp GraphRAG và Flat RAG theo query routing hoặc hybrid retrieval.",
            "Chuyển doc_50/doc_60 về text bằng PDF parser trước khi indexing lại.",
        ],
    )

    document.add_heading("Phụ lục A — Bảng điểm 20 câu", level=1)
    appendix = document.add_table(rows=1, cols=5)
    for cell, text in zip(
        appendix.rows[0].cells,
        ["ID", "Nhóm", "Graph", "Flat", "Winner"],
    ):
        cell.text = text
    for row in evaluation:
        cells = appendix.add_row().cells
        values = [
            row["id"],
            row["category"],
            str(row["judge"]["graph"]["total"]),
            str(row["judge"]["flat"]["total"]),
            row["judge"]["winner"],
        ]
        for cell, value in zip(cells, values):
            cell.text = value
    set_table_widths(appendix, [900, 2700, 1500, 1500, 2760])
    style_table(appendix)

    document.add_heading("Phụ lục B — Deliverables", level=1)
    deliverables = [
        "Mã nguồn: thư mục src/.",
        "Notebook demo: graphrag_lab_completed.ipynb.",
        "Knowledge graph: data/graph.graphml.",
        "Ảnh graph: outputs/graph.png và outputs/graph_tesla_2hop.png.",
        "Benchmark: outputs/evaluation.csv và outputs/evaluation.json.",
        "Chi phí: outputs/cost_report.json và outputs/cost_report.md.",
        "Manual review checklist: outputs/manual_review.csv.",
        "Neo4j: docker-compose.neo4j.yml và neo4j_queries.cypher.",
    ]
    add_bullets(document, deliverables)

    document.add_heading("Tài liệu tham khảo", level=1)
    references = [
        "Google. LangExtract. https://github.com/google/langextract",
        "OpenAI. GPT-4o mini model pricing. https://developers.openai.com/api/docs/models/gpt-4o-mini",
        "OpenAI. text-embedding-3-small model pricing. https://developers.openai.com/api/docs/models/text-embedding-3-small",
        "NetworkX documentation. https://networkx.org/documentation/stable/",
        "Neo4j documentation. https://neo4j.com/docs/",
        "LAB DAY 19.md và graphrag_lab.ipynb do giảng viên cung cấp.",
    ]
    for reference in references:
        paragraph = document.add_paragraph(style="List Number")
        run = paragraph.add_run(reference)
        set_run_font(run, size=10)

    return document


def main() -> int:
    document = build_report()
    document.save(OUTPUT)
    print(f"Report: {OUTPUT.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
