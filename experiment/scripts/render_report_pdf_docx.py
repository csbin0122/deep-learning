"""
Zero-edit Markdown -> 11pt A4 PDF (Edge Headless) & 11pt A4 DOCX (python-docx) converter.
Preserves Solar Pro 4's exact text verbatim while enforcing the 11pt body font requirement
and reporting the exact rendered PDF page count.
"""
import argparse
import base64
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor


def inline_md_to_html(text: str) -> str:
    s = html.escape(text, quote=False)
    # Code spans first (protect from bold/italic)
    code_tokens = []

    def _stash_code(m):
        code_tokens.append(f"<code>{m.group(1)}</code>")
        return f"\x00CODE{len(code_tokens)-1}\x00"

    s = re.sub(r"`([^`]+)`", _stash_code, s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    for idx, tok in enumerate(code_tokens):
        s = s.replace(f"\x00CODE{idx}\x00", tok)
    # Allow clean line-wrapping after middle-dot / slash / arrow without shrinking page width
    s = s.replace("·", "·<wbr/>").replace("→", "→<wbr/>")
    return s


def parse_md_blocks(md_text: str):
    lines = md_text.splitlines()
    blocks = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue
        if s == "---":
            blocks.append(("hr", ""))
            i += 1
            continue
        m_img = re.match(r"^!\[([^\]]+)\]\(([^)]+)\)$", s)
        if m_img:
            blocks.append(("img", (m_img.group(1), m_img.group(2))))
            i += 1
            continue
        m_h = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m_h:
            blocks.append((f"h{len(m_h.group(1))}", m_h.group(2).strip()))
            i += 1
            continue
        if s.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append(("quote", " ".join(q_lines)))
            continue
        if s.startswith("|") and s.endswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            header = [c.strip() for c in s.split("|")[1:-1]]
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                rows.append([c.strip() for c in lines[i].strip().split("|")[1:-1]])
                i += 1
            blocks.append(("table", (header, rows)))
            continue
        # Paragraph (collect consecutive non-special lines)
        p_lines = [s]
        i += 1
        while i < n:
            ns = lines[i].strip()
            if (
                not ns
                or ns == "---"
                or ns.startswith("#")
                or ns.startswith(">")
                or ns.startswith("![")
                or (ns.startswith("|") and ns.endswith("|"))
            ):
                break
            p_lines.append(ns)
            i += 1
        blocks.append(("p", " ".join(p_lines)))
    return blocks


def build_html(blocks, md_dir: Path, title: str) -> str:
    parts = []
    for kind, val in blocks:
        if kind == "hr":
            parts.append("<hr/>")
        elif kind in ("h1", "h2", "h3", "h4"):
            parts.append(f"<{kind}>{inline_md_to_html(val)}</{kind}>")
        elif kind == "p":
            parts.append(f"<p>{inline_md_to_html(val)}</p>")
        elif kind == "quote":
            parts.append(f"<blockquote>{inline_md_to_html(val)}</blockquote>")
        elif kind == "img":
            alt, rel = val
            img_path = (md_dir / rel).resolve()
            if img_path.exists():
                b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                src = f"data:image/png;base64,{b64}"
            else:
                src = rel
            parts.append(
                f'<figure><img src="{src}" alt="{html.escape(alt)}"/><figcaption>{inline_md_to_html(alt)}</figcaption></figure>'
            )
        elif kind == "table":
            header, rows = val
            ncols = len(header)
            # Slightly tighter font for wide tables (9+ cols) while body prose stays strictly 11pt
            t_cls = "wide-table" if ncols >= 8 else "std-table"
            th_html = "".join(f"<th>{inline_md_to_html(c)}</th>" for c in header)
            tr_list = []
            for r in rows:
                padded = r + [""] * max(0, ncols - len(r))
                tds = "".join(f"<td>{inline_md_to_html(c)}</td>" for c in padded[:ncols])
                tr_list.append(f"<tr>{tds}</tr>")
            parts.append(
                f'<table class="{t_cls}"><thead><tr>{th_html}</tr></thead><tbody>{"".join(tr_list)}</tbody></table>'
            )

    css = """
@page {
    size: A4 portrait;
    margin: 14mm 14mm 15mm 14mm;
    @bottom-center { content: counter(page) " / " counter(pages); font-size: 9pt; color: #555; }
}
body {
    font-family: "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
    font-size: 11pt;
    line-height: 1.46;
    color: #1a1a1a;
    margin: 0;
    padding: 0;
    width: 100%;
    max-width: 100%;
    word-break: keep-all;
    overflow-wrap: anywhere;
}
h1 {
    font-size: 16pt;
    color: #0f2942;
    border-bottom: 2px solid #0f2942;
    padding-bottom: 5px;
    margin: 0 0 8px 0;
    line-height: 1.3;
}
h2 {
    font-size: 13pt;
    color: #0f2942;
    border-left: 4px solid #1e5aa8;
    padding-left: 8px;
    margin: 14px 0 6px 0;
    page-break-after: avoid;
    break-after: avoid;
}
h3 {
    font-size: 11.5pt;
    color: #1e3a5f;
    margin: 10px 0 4px 0;
    page-break-after: avoid;
    break-after: avoid;
}
p {
    font-size: 11pt;
    margin: 0 0 6px 0;
    text-align: justify;
    overflow-wrap: anywhere;
}
blockquote {
    font-size: 10pt;
    background: #f4f7fb;
    border-left: 3px solid #1e5aa8;
    padding: 5px 10px;
    margin: 4px 0 8px 0;
    color: #2c3e50;
}
code {
    font-family: "Consolas", "D2Coding", monospace;
    font-size: 9.2pt;
    background: #f0f3f7;
    padding: 0.5px 3px;
    border-radius: 2px;
    word-break: break-all;
}
hr {
    border: none;
    border-top: 1px solid #d0d7de;
    margin: 8px 0;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 4px 0 8px 0;
    table-layout: auto;
    font-size: 8.6pt;
    line-height: 1.3;
}
table.wide-table {
    font-size: 7.4pt;
    line-height: 1.24;
}
th, td {
    border: 0.6pt solid #bfc9d4;
    padding: 3px 4px;
    text-align: left;
    vertical-align: top;
    overflow-wrap: anywhere;
}
th {
    background: #eaf1f8;
    color: #0f2942;
    font-weight: 700;
}
tr:nth-child(even) td {
    background: #fafcfe;
}
tr {
    break-inside: avoid;
    page-break-inside: avoid;
}
figure {
    margin: 6px 0 9px 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
}
figure img {
    max-width: 96%;
    max-height: 82mm;
    width: auto;
    height: auto;
    object-fit: contain;
    border: 0.5pt solid #dce3ea;
    border-radius: 2px;
}
figcaption {
    font-size: 9pt;
    color: #3a4a5a;
    margin-top: 3px;
    text-align: center;
    line-height: 1.3;
}
"""
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>{css}</style>
</head>
<body>
{"".join(parts)}
</body>
</html>"""


def add_formatted_runs(paragraph, text: str, base_pt: float = 11.0, color_rgb=None):
    # Split into **bold**, `code`, *italic*, plain segments
    pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")
    for part in pattern.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = paragraph.add_run(part[2:-2])
            r.bold = True
            r.font.size = Pt(base_pt)
            r.font.name = "Malgun Gothic"
        elif part.startswith("`") and part.endswith("`"):
            r = paragraph.add_run(part[1:-1])
            r.font.size = Pt(max(base_pt - 1.5, 7.0))
            r.font.name = "Consolas"
        elif part.startswith("*") and part.endswith("*"):
            r = paragraph.add_run(part[1:-1])
            r.italic = True
            r.font.size = Pt(base_pt)
            r.font.name = "Malgun Gothic"
        else:
            r = paragraph.add_run(part)
            r.font.size = Pt(base_pt)
            r.font.name = "Malgun Gothic"
        if color_rgb is not None:
            r.font.color.rgb = RGBColor(*color_rgb)
        # Ensure East Asian font is set to Malgun Gothic
        rPr = r._r.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.append(rFonts)
        rFonts.set(qn("w:eastAsia"), "Malgun Gothic")


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="BFC9D4"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="BFC9D4"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="BFC9D4"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="BFC9D4"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def build_docx(blocks, md_dir: Path, out_docx: Path):
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(1.4)
        sec.bottom_margin = Cm(1.5)
        sec.left_margin = Cm(1.4)
        sec.right_margin = Cm(1.4)

    normal = doc.styles["Normal"]
    normal.font.name = "Malgun Gothic"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")

    for kind, val in blocks:
        if kind == "hr":
            continue
        elif kind == "h1":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, f"**{val}**", base_pt=15.5, color_rgb=(15, 41, 66))
        elif kind == "h2":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, f"**{val}**", base_pt=12.5, color_rgb=(15, 41, 66))
        elif kind == "h3":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, f"**{val}**", base_pt=11.0, color_rgb=(30, 58, 95))
        elif kind == "p":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.25
            add_formatted_runs(p, val, base_pt=11.0)
        elif kind == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(5)
            add_formatted_runs(p, val, base_pt=9.5, color_rgb=(44, 62, 80))
        elif kind == "img":
            alt, rel = val
            img_path = (md_dir / rel).resolve()
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(4)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.paragraph_format.keep_with_next = True
                run = p_img.add_run()
                run.add_picture(str(img_path), width=Cm(16.6))
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.space_before = Pt(0)
            p_cap.paragraph_format.space_after = Pt(6)
            add_formatted_runs(p_cap, alt, base_pt=8.8, color_rgb=(58, 74, 90))
        elif kind == "table":
            header, rows = val
            ncols = len(header)
            t = doc.add_table(rows=1 + len(rows), cols=ncols)
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_table_borders(t)
            cell_pt = 7.5 if ncols >= 8 else 8.5
            for j, h_txt in enumerate(header):
                cell = t.rows[0].cells[j]
                set_cell_shading(cell, "EAF1F8")
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)
                add_formatted_runs(p, f"**{h_txt}**", base_pt=cell_pt, color_rgb=(15, 41, 66))
            for r_i, row in enumerate(rows):
                tr_el = t.rows[r_i + 1]._tr
                trPr = tr_el.get_or_add_trPr()
                trPr.append(OxmlElement("w:cantSplit"))
                for j in range(ncols):
                    txt = row[j] if j < len(row) else ""
                    cell = t.rows[r_i + 1].cells[j]
                    if r_i % 2 == 1:
                        set_cell_shading(cell, "FAFCFE")
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)
                    add_formatted_runs(p, txt, base_pt=cell_pt)

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))


def count_pdf_pages(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    # Count leaf Page objects (/Type /Page not followed by s)
    matches = re.findall(rb"/Type\s*/Page(?![a-zA-Z])", data)
    return len(matches)


def render(md_path: Path, out_pdf: Path, out_docx: Path, keep_html: bool = False):
    md_text = md_path.read_text(encoding="utf-8")
    blocks = parse_md_blocks(md_text)
    title = md_path.stem
    for k, v in blocks:
        if k == "h1":
            title = v
            break

    html_str = build_html(blocks, md_path.parent, title)
    html_path = out_pdf.with_suffix(".html")
    html_path.write_text(html_str, encoding="utf-8")

    # Cross-platform Chromium/Edge detection (Windows, macOS, Linux)
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
    ]
    browser = next((str(p) for p in candidates if p.exists()), None)
    if browser is None:
        for cmd_name in ("msedge", "google-chrome", "chromium", "chromium-browser"):
            found = shutil.which(cmd_name)
            if found:
                browser = found
                break
    if browser is None:
        raise RuntimeError("No headless Edge/Chrome/Chromium browser found for PDF rendering.")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        browser,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={out_pdf.resolve()}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_pdf.exists():
        raise RuntimeError(f"Edge PDF render failed: {res.stderr}")

    pages = count_pdf_pages(out_pdf)
    build_docx(blocks, md_path.parent, out_docx)
    if not keep_html:
        html_path.unlink(missing_ok=True)
    print(f"Rendered PDF : {out_pdf} ({pages} pages, {out_pdf.stat().st_size/1024:.1f} KB)")
    print(f"Rendered DOCX: {out_docx} ({out_docx.stat().st_size/1024:.1f} KB)")
    return pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("md_path", type=Path)
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--docx", type=Path, required=True)
    ap.add_argument("--keep-html", action="store_true")
    args = ap.parse_args()
    pages = render(args.md_path, args.pdf, args.docx, keep_html=args.keep_html)
    if pages > 20:
        print(f"[WARNING] PDF has {pages} pages (> 20 page hard cap!)", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
