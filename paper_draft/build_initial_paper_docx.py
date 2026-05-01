from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ACCENT = RGBColor(31, 78, 121)
MUTED = RGBColor(95, 95, 95)
LIGHT_FILL = "DCE6F1"
TABLE_HEADER_FILL = "D9E2F3"
CODE_FILL = "F3F6FA"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_run_font(run, font_name: str = "Times New Roman", size: float = 11, bold: bool = False,
                 italic: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:ascii"), font_name)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), font_name)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def add_footer(section) -> None:
    section.footer.is_linked_to_previous = False
    footer_para = section.footer.paragraphs[0]
    footer_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_para.text = ""
    footer_para.paragraph_format.space_after = Pt(0)


def configure_section(section, landscape: bool = False) -> None:
    if landscape:
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width = Cm(29.7)
        section.page_height = Cm(21.0)
        section.top_margin = Cm(1.5)
        section.bottom_margin = Cm(1.5)
        section.left_margin = Cm(1.5)
        section.right_margin = Cm(1.5)
    else:
        section.orientation = WD_ORIENT.PORTRAIT
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.35)
        section.right_margin = Cm(2.35)
    add_footer(section)


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    configure_section(section, landscape=False)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    for style_name, size, color in [
        ("Title", 18, ACCENT),
        ("Heading 1", 14, ACCENT),
        ("Heading 2", 12, ACCENT),
        ("Heading 3", 11, ACCENT),
    ]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color

    if "CodeBlock" not in doc.styles:
        code_style = doc.styles.add_style("CodeBlock", WD_STYLE_TYPE.PARAGRAPH)
        code_style.base_style = doc.styles["Normal"]
        code_style.font.name = "Consolas"
        code_style._element.rPr.rFonts.set(qn("w:ascii"), "Consolas")
        code_style._element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")
        code_style.font.size = Pt(10)

def clean_text(text: str) -> str:
    return text.replace("`", "")


def add_text_with_inline_code(paragraph, text: str, base_size: float = 11, color: RGBColor | None = None) -> None:
    parts = re.split(r"(`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, font_name="Consolas", size=base_size, color=color)
        else:
            run = paragraph.add_run(part)
            set_run_font(run, size=base_size, color=color)


def add_front_matter(doc: Document, lines: list[str]) -> None:
    title_text = re.sub(r"^#+\s*", "", lines[0]).strip()
    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_text_with_inline_code(title, title_text, base_size=18, color=ACCENT)
    title.paragraph_format.space_after = Pt(16)

    for idx, line in enumerate(lines[1:]):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_text_with_inline_code(p, line, base_size=11, color=MUTED if idx >= 2 else None)
        if idx == 1:
            p.paragraph_format.space_after = Pt(10)
        else:
            p.paragraph_format.space_after = Pt(3)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(6)


def add_heading(doc: Document, text: str, level: int) -> None:
    para = doc.add_paragraph(style=f"Heading {level}")
    para.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    para.paragraph_format.space_after = Pt(6)
    para.paragraph_format.keep_with_next = True
    add_text_with_inline_code(para, text, base_size=14 if level == 1 else 12, color=ACCENT)


def add_paragraph(doc: Document, text: str, hanging: bool = False) -> None:
    para = doc.add_paragraph()
    para.paragraph_format.line_spacing = 1.15
    para.paragraph_format.space_after = Pt(6)
    if hanging:
        para.paragraph_format.left_indent = Cm(0.63)
        para.paragraph_format.first_line_indent = Cm(-0.63)
    add_text_with_inline_code(para, text, base_size=11)


def add_bullet(doc: Document, text: str) -> None:
    para = doc.add_paragraph(style="List Bullet")
    para.paragraph_format.space_after = Pt(2)
    add_text_with_inline_code(para, text, base_size=11)


def add_numbered(doc: Document, text: str) -> None:
    para = doc.add_paragraph(style="List Number")
    para.paragraph_format.space_after = Pt(2)
    add_text_with_inline_code(para, text, base_size=11)


def add_code_block(doc: Document, lines: list[str], is_math: bool) -> None:
    for line in lines:
        para = doc.add_paragraph(style="CodeBlock")
        para.paragraph_format.space_before = Pt(1)
        para.paragraph_format.space_after = Pt(1)
        if is_math:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.line_spacing = 1.0
            run = para.add_run(line)
            set_run_font(run, font_name="Cambria", size=10.5, italic=True)
        else:
            run = para.add_run(line)
            set_run_font(run, font_name="Consolas", size=10)
        p_pr = para._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "FFFFFF" if is_math else CODE_FILL)
        p_pr.append(shd)


def add_image(doc: Document, image_path: Path, caption: str) -> None:
    if not image_path.exists():
        add_paragraph(doc, f"[Missing figure: {image_path}]")
        return

    doc.add_picture(str(image_path), width=Inches(6.0))
    fig = doc.paragraphs[-1]
    fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fig.paragraph_format.space_after = Pt(3)

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    run = cap.add_run(caption)
    set_run_font(run, size=10, italic=True, color=MUTED)


def split_table_row(line: str) -> list[str]:
    line = line.strip().strip("|")
    return [clean_text(cell.strip()) for cell in line.split("|")]


def add_caption_paragraph(doc: Document, caption: str) -> None:
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    para.paragraph_format.space_before = Pt(4)
    para.paragraph_format.space_after = Pt(4)
    para.paragraph_format.keep_with_next = True
    run = para.add_run(caption)
    set_run_font(run, size=10.5, italic=True, color=MUTED)


def add_subcaption_paragraph(doc: Document, text: str) -> None:
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    para.paragraph_format.space_before = Pt(2)
    para.paragraph_format.space_after = Pt(3)
    para.paragraph_format.keep_with_next = True
    run = para.add_run(text)
    set_run_font(run, size=10.2, italic=True, color=ACCENT)


def add_standard_table(
    doc: Document,
    rows: list[list[str]],
    caption: str | None = None,
    *,
    available_width_cm: float = 16.0,
    font_size: float = 10.0,
) -> None:
    if not rows:
        return
    n_cols = len(rows[0])

    if caption:
        add_caption_paragraph(doc, caption)

    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.allow_autofit = False

    if n_cols == 2:
        widths = [Cm(3.2), Cm(12.4)]
    else:
        text_weights = []
        for col_idx in range(n_cols):
            max_len = max(len(row[col_idx]) if col_idx < len(row) else 0 for row in rows)
            text_weights.append(max(max_len, 8))
        total_weight = sum(text_weights)
        widths = [Cm(available_width_cm * weight / total_weight) for weight in text_weights]
        widths = [Cm(max(width.cm, 1.8)) for width in widths]
        total_cm = sum(width.cm for width in widths)
        if total_cm > available_width_cm:
            scale = available_width_cm / total_cm
            widths = [Cm(width.cm * scale) for width in widths]

    for r_idx, row in enumerate(rows):
        for c_idx, value in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.width = widths[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cell_para = cell.paragraphs[0]
            cell_para.paragraph_format.space_before = Pt(2)
            cell_para.paragraph_format.space_after = Pt(2)
            cell_para.paragraph_format.line_spacing = 1.05
            if c_idx == 0 or len(value) > 18:
                cell_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
            else:
                cell_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cell_para.clear()
            add_text_with_inline_code(cell_para, value, base_size=font_size)
            if r_idx == 0:
                set_cell_shading(cell, TABLE_HEADER_FILL)
                for run in cell_para.runs:
                    run.bold = True
                    run.font.color.rgb = ACCENT
            elif r_idx % 2 == 1:
                set_cell_shading(cell, LIGHT_FILL)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_compact_metric_entry(doc: Document, label: str, details: str) -> None:
    label_para = doc.add_paragraph()
    label_para.paragraph_format.left_indent = Cm(0.45)
    label_para.paragraph_format.space_after = Pt(1)
    label_para.paragraph_format.keep_with_next = True
    label_run = label_para.add_run(label)
    set_run_font(label_run, font_name="Consolas", size=10.0, bold=True, color=ACCENT)

    detail_para = doc.add_paragraph()
    detail_para.paragraph_format.left_indent = Cm(1.1)
    detail_para.paragraph_format.space_after = Pt(4)
    detail_para.paragraph_format.line_spacing = 1.1
    add_text_with_inline_code(detail_para, details, base_size=9.8)


def add_compact_entry_list(
    doc: Document,
    rows: list[list[str]],
    caption: str,
    *,
    build_compact_entry,
    intro_note: str | None = None,
) -> None:
    caption_text = caption if not intro_note else f"{caption} {intro_note}"
    add_caption_paragraph(doc, caption_text)
    for row in rows[1:]:
        label, details = build_compact_entry(row)
        add_compact_metric_entry(doc, label, details)
    doc.add_paragraph().paragraph_format.space_after = Pt(3)


def add_grouped_compact_table(
    doc: Document,
    rows: list[list[str]],
    caption: str,
    *,
    group_idx: int,
    build_compact_entry,
    intro_note: str,
    subcaption_builder,
) -> None:
    add_caption_paragraph(doc, f"{caption} {intro_note}")
    body_rows = rows[1:]
    group_order: list[str] = []
    grouped_rows: dict[str, list[list[str]]] = {}
    for row in body_rows:
        key = row[group_idx]
        if key not in grouped_rows:
            grouped_rows[key] = []
            group_order.append(key)
        grouped_rows[key].append(row)

    for group_name in group_order:
        group_rows = grouped_rows[group_name]
        add_subcaption_paragraph(doc, subcaption_builder(group_name, group_rows))
        for row in group_rows:
            label, details = build_compact_entry(row)
            add_compact_metric_entry(doc, label, details)
        doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_table(doc: Document, rows: list[list[str]], caption: str | None = None) -> None:
    if not rows:
        return

    header = rows[0]
    if (
        caption
        and caption.startswith("Table A1.")
        and header[:4] == ["Item", "Beam setting", "Plate setting", "Implemented detail"]
    ):
        add_compact_entry_list(
            doc,
            rows,
            caption,
            build_compact_entry=lambda row: (
                row[0],
                f"Beam: {row[1]}; Plate: {row[2]}; Detail: {row[3]}",
            ),
            intro_note="For compact presentation, each implementation choice is summarized item by item.",
        )
        return

    if caption and caption.startswith("Table 1.") and header[:5] == ["Case", "Sensor", "Noise (%)", "Method", "Rank"]:
        add_grouped_compact_table(
            doc,
            rows,
            caption,
            group_idx=0,
            build_compact_entry=lambda row: (
                f"{row[3]} (r={row[4]})",
                f"DI error: {row[5]}; Soft loc. error: {row[6]}; Patch metric: {row[7]}; Recon. error: {row[8]}",
            ),
            intro_note="For compact presentation, entries are grouped by structural case.",
            subcaption_builder=lambda group_name, group_rows: (
                f"{group_name} results ({group_rows[0][1]}, {group_rows[0][2]}% noise)."
            ),
        )
        return

    if caption and caption.startswith("Table 3.") and header[:3] == ["Sensor", "Method", "Rank"]:
        add_grouped_compact_table(
            doc,
            rows,
            caption,
            group_idx=0,
            build_compact_entry=lambda row: (
                f"{row[1]} (r={row[2]})",
                f"Top-3 hit: {row[3]}; Center distance: {row[4]}; Neighborhood success: {row[5]}; Recon. error: {row[6]}",
            ),
            intro_note="For compact presentation, entries are grouped by sensor layout.",
            subcaption_builder=lambda group_name, group_rows: f"{group_name} layout at 3% noise.",
        )
        return

    if caption and caption.startswith("Table B3.") and header[:3] == ["Case", "Method", "Rank"]:
        add_grouped_compact_table(
            doc,
            rows,
            caption,
            group_idx=0,
            build_compact_entry=lambda row: (
                f"{row[1]} (r={row[2]})",
                f"Validation score: {row[3]}; DI error: {row[4]}; Soft loc. error: {row[5]}; Patch metric: {row[6]}",
            ),
            intro_note="For compact presentation, entries are grouped by structural case.",
            subcaption_builder=lambda group_name, group_rows: f"{group_name} ablation ({group_rows[0][7]}).",
        )
        return

    fallback_width = 15.8 if len(header) >= 6 else 16.0
    fallback_font = 9.2 if len(header) >= 6 else 10.0
    add_standard_table(doc, rows, caption=caption, available_width_cm=fallback_width, font_size=fallback_font)


def add_nomenclature_list(doc: Document, rows: list[list[str]]) -> None:
    for symbol, meaning in rows[1:]:
        para = doc.add_paragraph()
        para.paragraph_format.left_indent = Cm(0.5)
        para.paragraph_format.space_after = Pt(3)
        para.paragraph_format.line_spacing = 1.1
        sym_run = para.add_run(symbol + "  ")
        set_run_font(sym_run, font_name="Consolas", size=10.8, bold=True, color=ACCENT)
        add_text_with_inline_code(para, meaning, base_size=10.8)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def collect_paragraph(lines: list[str], start: int) -> tuple[str, int]:
    buf = []
    i = start
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            break
        if (
            stripped.startswith("#")
            or stripped.startswith("|")
            or stripped.startswith("```")
            or stripped.startswith("![")
            or re.match(r"^[-*] ", stripped)
            or re.match(r"^\d+\. ", stripped)
        ):
            break
        buf.append(stripped)
        i += 1
    return " ".join(buf), i


def build_doc_from_markdown(md_path: Path, out_path: Path) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    style_document(doc)

    front_lines = []
    idx = 0
    while idx < len(lines):
        if lines[idx].startswith("## "):
            break
        if lines[idx].strip():
            front_lines.append(lines[idx].strip())
        idx += 1
    add_front_matter(doc, front_lines)
    pending_table_caption: str | None = None

    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()

        if not stripped:
            idx += 1
            continue

        if stripped.startswith("# "):
            add_heading(doc, stripped[2:].strip(), 1)
            idx += 1
            continue
        if stripped.startswith("## "):
            heading_text = stripped[3:].strip()
            if heading_text == "References":
                doc.add_page_break()
            add_heading(doc, heading_text, 1)
            idx += 1
            continue
        if stripped.startswith("### "):
            add_heading(doc, stripped[4:].strip(), 2)
            idx += 1
            continue
        if stripped.startswith("```"):
            fence = stripped[3:].strip().lower()
            block = []
            idx += 1
            while idx < len(lines) and not lines[idx].strip().startswith("```"):
                if lines[idx].strip():
                    block.append(lines[idx].rstrip())
                idx += 1
            add_code_block(doc, block, is_math=(fence == "math"))
            idx += 1
            continue
        if stripped.startswith("!["):
            match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
            if match:
                caption = match.group(1).strip()
                rel_path = match.group(2).strip()
                image_path = (md_path.parent / rel_path).resolve()
                add_image(doc, image_path, caption)
            idx += 1
            continue
        if stripped.startswith("|") and idx + 1 < len(lines) and re.match(r"^\|\s*[-: ]+\|", lines[idx + 1].strip()):
            rows = [split_table_row(stripped)]
            idx += 2
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                rows.append(split_table_row(lines[idx]))
                idx += 1
            if len(rows[0]) == 2 and rows[0][0].lower() == "symbol" and rows[0][1].lower() == "meaning":
                add_nomenclature_list(doc, rows)
            else:
                add_table(doc, rows, caption=pending_table_caption)
            pending_table_caption = None
            continue
        if re.match(r"^-\s+", stripped):
            add_bullet(doc, stripped[2:].strip())
            idx += 1
            continue
        if re.match(r"^\d+\.\s+", stripped):
            add_numbered(doc, re.sub(r"^\d+\.\s+", "", stripped))
            idx += 1
            continue

        paragraph_text, new_idx = collect_paragraph(lines, idx)
        if paragraph_text:
            is_reference = bool(re.match(r"^\[\d+\]", paragraph_text))
            is_table_caption = paragraph_text.startswith("Table ")
            para = doc.add_paragraph()
            if is_table_caption:
                pending_table_caption = paragraph_text
                idx = new_idx
                continue
            if pending_table_caption:
                add_caption_paragraph(doc, pending_table_caption)
                pending_table_caption = None
            if is_reference:
                para.paragraph_format.line_spacing = 1.1
                para.paragraph_format.space_after = Pt(4)
                para.paragraph_format.left_indent = Cm(0.63)
                para.paragraph_format.first_line_indent = Cm(-0.63)
                add_text_with_inline_code(para, paragraph_text, base_size=10.5)
            else:
                para.paragraph_format.line_spacing = 1.15
                para.paragraph_format.space_after = Pt(6)
                add_text_with_inline_code(para, paragraph_text, base_size=11)
            idx = new_idx
            continue

        idx += 1

    doc.core_properties.title = clean_text(re.sub(r"^#+\s*", "", front_lines[0]).strip())
    doc.core_properties.author = "OpenAI Codex"
    doc.core_properties.subject = "Initial journal manuscript draft"
    doc.save(out_path)


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: build_initial_paper_docx.py <input_md> <output_docx>")
        return 1

    md_path = Path(sys.argv[1]).resolve()
    out_path = Path(sys.argv[2]).resolve()
    if not md_path.exists():
        print(f"Input markdown not found: {md_path}")
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    build_doc_from_markdown(md_path, out_path)
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
