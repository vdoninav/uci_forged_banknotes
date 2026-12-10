#!/usr/bin/env python3
"""Build an A4 PDF from GitHub-flavoured Markdown with markdown-it-py and reportlab.

The machine has neither pandoc nor LaTeX, so the report PDF is laid out from the
pinned pip packages alone. Usage (from the repository root)::

    .venv/bin/python tools/build_pdf.py REPORT.md reports/report.pdf [--title "..."]

Supported Markdown: headings h1-h4; paragraphs with bold, italic, strike-through,
inline code and links; bullet and numbered lists (nested); pipe tables with
column alignment, wrapping cells, automatic column widths and a header row that
repeats on every page; fenced and indented code blocks (monospace, whitespace
kept, long lines hard-wrapped); images (paths relative to the Markdown file,
scaled to the text width, never taller than the page, alt text as caption);
block quotes; horizontal rules; page breaks via a line ``<!-- pagebreak -->``.
Other raw HTML is dropped with a warning; HTML comments are dropped silently.

Fonts: DejaVu Sans (body) and DejaVu Sans Mono (code) shipped with matplotlib
are embedded. Every character is checked against the cmap of the face it is set
in. A character missing there falls back to DejaVu Sans, then to STIXGeneral
(also shipped with matplotlib), then to the ASCII text in ``ASCII_FALLBACK``;
anything else becomes ``?`` with a warning. Substitutions are summarised on stderr.

Layout: A4, 2 cm margins, 10 pt body, document title in the header, page number
in the footer, PDF outline from the headings. Output is deterministic
(reportlab invariant mode): the same input gives a byte-identical file.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, Image, Indenter, KeepTogether, ListFlowable,
                                ListItem, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
                                XPreformatted)

rl_config.invariant = 1

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT_FILES = {
    "Body": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf", "DejaVuSans-BoldOblique.ttf"),
    "Mono": ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf", "DejaVuSansMono-Oblique.ttf",
             "DejaVuSansMono-BoldOblique.ttf"),
    "Fallback": ("STIXGeneral.ttf", "STIXGeneralBol.ttf", "STIXGeneralItalic.ttf", "STIXGeneralBolIta.ttf"),
}
FACE_SUFFIXES = ("", "-Bold", "-Italic", "-BoldItalic")

# Last-resort replacements for the report's symbols if no embedded font has the glyph.
ASCII_FALLBACK = {
    "×": "x", "∈": " in ", "≤": "<=", "≥": ">=", "−": "-", "→": "->", "±": "+/-", "δ": "delta",
    "⊓": " meet ", "⊑": " <= ", "∅": "{}", "∧": " and ",
    **{chr(0x2080 + d): f"_{d}" for d in range(10)},
}

PAGE_W, PAGE_H = A4
MARGIN = 2 * cm
TEXT_W = PAGE_W - 2 * MARGIN
TEXT_H = PAGE_H - 2 * MARGIN
LIST_INDENT = 16
QUOTE_INDENT = 14
CELL_PAD = 4
CODE_PAD = 5
GRID = colors.HexColor("#9a9a9a")
HEADER_BG = colors.HexColor("#e8edf3")
CODE_BG = colors.HexColor("#f2f2f2")
LINK = colors.HexColor("#1a4e8a")
BULLETS = ("•", "◦", "▪")
PAGEBREAK = re.compile(r"^<!--\s*pagebreak\s*-->$")
COMMENT = re.compile(r"^<!--.*-->$", re.S)


class BuildError(Exception):
    """Raised for input problems the user must fix (missing image, unsupported file)."""


def register_fonts() -> dict[str, set[int]]:
    """Register the three font families with reportlab and return each face's set of code points."""
    cmaps = {}
    for family, files in FONT_FILES.items():
        names = [family + suffix for suffix in FACE_SUFFIXES]
        for name, file in zip(names, files):
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
            cmaps[name] = set(pdfmetrics.getFont(name).face.charToGlyph)
        pdfmetrics.registerFontFamily(family, normal=names[0], bold=names[1], italic=names[2], boldItalic=names[3])
    return cmaps


def face_name(family: str, bold: bool, italic: bool) -> str:
    """Registered font name of one face, e.g. ``Body-BoldItalic``."""
    return family + FACE_SUFFIXES[bold + 2 * italic]


class GlyphMapper:
    """Turn plain text into escaped Paragraph markup in which every character has a glyph."""

    def __init__(self, cmaps: dict[str, set[int]]):
        self.cmaps = cmaps
        self.substitutions: Counter = Counter()

    def _source(self, char: str, family: str, bold: bool, italic: bool) -> str | None:
        """Family that has a glyph for ``char`` (the requested one first), or None."""
        if ord(char) < 32:
            return family
        for candidate in dict.fromkeys((family, "Body", "Fallback")):
            if ord(char) in self.cmaps[face_name(candidate, bold, italic)]:
                return candidate
        return None

    def markup(self, text: str, family: str = "Body", bold: bool = False, italic: bool = False) -> str:
        """Escaped markup for ``text`` set in ``family``; foreign glyphs wrapped in ``<font>`` tags."""
        runs: list[tuple[str, str]] = []  # (family or "" for plain ASCII replacement, text)
        for char in text:
            source = self._source(char, family, bold, italic)
            if source is None:
                replacement = ASCII_FALLBACK.get(char, "?")
                self.substitutions[f"U+{ord(char):04X} -> ascii {replacement!r}"] += 1
                source, char = family, replacement
            elif source != family:
                self.substitutions[f"U+{ord(char):04X} {char} -> {source}"] += 1
            if runs and runs[-1][0] == source:
                runs[-1] = (source, runs[-1][1] + char)
            else:
                runs.append((source, char))
        return "".join(escape(chunk) if source == family else f'<font name="{source}">{escape(chunk)}</font>'
                       for source, chunk in runs)


def make_styles() -> dict[str, ParagraphStyle]:
    """Paragraph styles of the document."""
    body = ParagraphStyle("body", fontName="Body", fontSize=10, leading=13.5, spaceAfter=5)
    styles = {
        "body": body,
        "list": ParagraphStyle("list", parent=body, spaceAfter=2),
        "quote": ParagraphStyle("quote", parent=body, textColor=colors.HexColor("#444444")),
        "code": ParagraphStyle("code", fontName="Mono", fontSize=8.5, leading=10.8, backColor=CODE_BG,
                               borderPadding=CODE_PAD, leftIndent=CODE_PAD, rightIndent=CODE_PAD,
                               spaceBefore=CODE_PAD + 2, spaceAfter=CODE_PAD + 6),
        "caption": ParagraphStyle("caption", parent=body, fontSize=9, leading=11.5, alignment=TA_CENTER,
                                  textColor=colors.HexColor("#444444"), spaceBefore=3, spaceAfter=8),
    }
    for level, (size, before) in enumerate([(18, 6), (14, 12), (12, 10), (10.5, 8)], start=1):
        styles[f"h{level}"] = ParagraphStyle(f"h{level}", parent=body, fontName="Body-Bold", fontSize=size,
                                             leading=size * 1.25, spaceBefore=before, spaceAfter=size * 0.45,
                                             keepWithNext=1, textColor=colors.HexColor("#1b2a3a"))
    for align, code in (("left", TA_LEFT), ("center", TA_CENTER), ("right", TA_RIGHT)):
        styles[f"cell-{align}"] = ParagraphStyle(f"cell-{align}", parent=body, fontSize=9, leading=11.5,
                                                 spaceAfter=0, alignment=code)
    return styles


def plain_text(node: SyntaxTreeNode) -> str:
    """Concatenated literal text below ``node`` (for widths, outlines and alt text)."""
    if node.type in ("text", "code_inline"):
        return node.content
    if node.type in ("softbreak", "hardbreak"):
        return " "
    return "".join(plain_text(child) for child in node.children)


def wrap_code(text: str, max_chars: int) -> str:
    """Hard-wrap every line of a code block at ``max_chars`` characters; tabs become 4 spaces."""
    lines = []
    for line in text.rstrip("\n").expandtabs(4).split("\n"):
        lines.extend([line[i:i + max_chars] for i in range(0, len(line), max_chars)] or [""])
    return "\n".join(lines)


def column_widths(natural: list[float], minimum: list[float], available: float) -> list[float]:
    """Natural widths if they fit; otherwise minimum widths plus extra space shared by need."""
    if sum(natural) <= available:
        return natural
    if sum(minimum) >= available:
        return [w * available / sum(minimum) for w in minimum]
    extra = available - sum(minimum)
    need = [n - m for n, m in zip(natural, minimum)]
    return [m + extra * d / sum(need) for m, d in zip(minimum, need)]


class Renderer:
    """Convert a markdown-it syntax tree into reportlab flowables."""

    def __init__(self, base_dir: Path, glyphs: GlyphMapper):
        self.base_dir = base_dir
        self.glyphs = glyphs
        self.styles = make_styles()

    # Inline content -----------------------------------------------------------------------------
    def inline(self, nodes, bold: bool = False, italic: bool = False) -> str:
        """Paragraph markup for a sequence of inline nodes."""
        return "".join(self.inline_node(node, bold, italic) for node in nodes)

    def inline_node(self, node: SyntaxTreeNode, bold: bool, italic: bool) -> str:
        """Paragraph markup for one inline node."""
        kind = node.type
        if kind == "inline":
            return self.inline(node.children, bold, italic)
        if kind == "text":
            return self.glyphs.markup(node.content, "Body", bold, italic)
        if kind == "code_inline":
            code = self.glyphs.markup(node.content, "Mono", bold, italic)
            return f'<font name="Mono" size="9" backColor="#ececec">{code}</font>'
        if kind == "strong":
            return f"<b>{self.inline(node.children, True, italic)}</b>"
        if kind == "em":
            return f"<i>{self.inline(node.children, bold, True)}</i>"
        if kind == "s":
            return f"<strike>{self.inline(node.children, bold, italic)}</strike>"
        if kind == "softbreak":
            return " "
        if kind == "hardbreak":
            return "<br/>"
        if kind == "link":
            text = self.inline(node.children, bold, italic)
            href = str(node.attrs.get("href", ""))
            if href.startswith("#"):  # in-document anchors have no destination in the PDF
                return text
            return f'<link href="{escape(href, {chr(34): "&quot;"})}" color="{LINK.hexval()}">{text}</link>'
        if kind == "html_inline":
            if re.fullmatch(r"<br\s*/?>", node.content.strip(), re.I):
                return "<br/>"
            if not COMMENT.match(node.content.strip()):
                print(f"warning: inline HTML dropped: {node.content!r}", file=sys.stderr)
            return ""
        if kind == "image":  # only reached for images nested in links; render the alt text
            return self.inline(node.children, bold, italic)
        raise BuildError(f"unsupported inline element: {kind}")

    # Blocks -------------------------------------------------------------------------------------
    def blocks(self, nodes, width: float, style: str = "body") -> list:
        """Flowables for a sequence of block nodes laid out in ``width`` points."""
        out = []
        for node in nodes:
            out.extend(self.block(node, width, style))
        return out

    def block(self, node: SyntaxTreeNode, width: float, style: str) -> list:
        """Flowables for one block node."""
        kind = node.type
        if kind == "heading":
            level = min(int(node.tag[1]), 4)
            para = Paragraph(self.inline(node.children, bold=True), self.styles[f"h{level}"])
            para.outline = (level, plain_text(node))
            return [para]
        if kind == "paragraph":
            return self.paragraph(node, width, style)
        if kind in ("bullet_list", "ordered_list"):
            return [self.list_flowable(node, width, depth=0)]
        if kind in ("fence", "code_block"):
            return [self.code(node.content, width)]
        if kind == "table":
            return [self.table(node, width)]
        if kind == "blockquote":
            inner = self.blocks(node.children, width - QUOTE_INDENT, "quote")
            return [Indenter(left=QUOTE_INDENT), *inner, Indenter(left=-QUOTE_INDENT)]
        if kind == "hr":
            return [HRFlowable(width="100%", thickness=0.6, color=GRID, spaceBefore=4, spaceAfter=8)]
        if kind == "html_block":
            content = node.content.strip()
            if PAGEBREAK.match(content):
                return [PageBreak()]
            if not COMMENT.match(content):
                print(f"warning: HTML block dropped: {content[:60]!r}", file=sys.stderr)
            return []
        raise BuildError(f"unsupported block element: {kind}")

    def paragraph(self, node: SyntaxTreeNode, width: float, style: str) -> list:
        """A paragraph; images inside it become separate image flowables in reading order."""
        out, pending = [], []
        for child in node.children[0].children:
            if child.type == "image":
                text = self.inline(pending).strip()
                if text:
                    out.append(Paragraph(text, self.styles[style]))
                pending = []
                out.append(self.image(child, width))
            else:
                pending.append(child)
        text = self.inline(pending).strip()
        if text:
            out.append(Paragraph(text, self.styles[style]))
        return out

    def image(self, node: SyntaxTreeNode, width: float):
        """Image scaled to the text width, at most 80 % of the page height, with its alt text as caption."""
        src = str(node.attrs.get("src", ""))
        if re.match(r"^[a-z]+://", src, re.I):
            raise BuildError(f"remote images are not supported: {src}")
        path = (self.base_dir / src).resolve()
        if not path.is_file():
            raise BuildError(f"image not found: {src} (resolved to {path})")
        try:
            pixel_w, pixel_h = ImageReader(str(path)).getSize()
        except Exception as exc:  # reportlab/PIL raise various types for unreadable files
            raise BuildError(f"cannot read image {src}: {exc}") from exc
        scale = min(width / pixel_w, 0.8 * TEXT_H / pixel_h)
        parts = [Image(str(path), width=pixel_w * scale, height=pixel_h * scale)]
        alt = plain_text(node).strip()
        if alt:
            parts.append(Paragraph(self.glyphs.markup(alt), self.styles["caption"]))
        return KeepTogether(parts)

    def list_flowable(self, node: SyntaxTreeNode, width: float, depth: int) -> ListFlowable:
        """Bullet or numbered list; nested lists are indented one more level."""
        inner = width - LIST_INDENT
        items = []
        for item in node.children:
            content = []
            for child in item.children:
                if child.type in ("bullet_list", "ordered_list"):
                    content.append(self.list_flowable(child, inner, depth + 1))
                else:
                    content.extend(self.block(child, inner, "list"))
            items.append(ListItem(content or [Spacer(0, 0)]))
        common = dict(leftIndent=LIST_INDENT, bulletFontName="Body", bulletFontSize=10, spaceAfter=5)
        if node.type == "ordered_list":
            start = int(node.attrs.get("start", 1))
            return ListFlowable(items, bulletType="1", start=start, bulletFormat="%s.", **common)
        return ListFlowable(items, bulletType="bullet", start=BULLETS[min(depth, len(BULLETS) - 1)], **common)

    def code(self, text: str, width: float) -> XPreformatted:
        """Monospace block on a grey background; whitespace kept, long lines hard-wrapped."""
        style = self.styles["code"]
        char_w = pdfmetrics.stringWidth("M", style.fontName, style.fontSize)
        max_chars = max(10, int((width - style.leftIndent - style.rightIndent - 2) / char_w))
        return XPreformatted(self.glyphs.markup(wrap_code(text, max_chars), "Mono"), style)

    def table(self, node: SyntaxTreeNode, width: float) -> Table:
        """Pipe table with wrapping cells, fitted column widths and a repeated header row."""
        rows = [tr for section in node.children for tr in section.children]
        header_rows = len(node.children[0].children) if node.children[0].type == "thead" else 0
        n_cols = max(len(tr.children) for tr in rows)
        data, natural, minimum = [], [0.0] * n_cols, [0.0] * n_cols
        for r, tr in enumerate(rows):
            is_header = r < header_rows
            font = "Body-Bold" if is_header else "Body"
            row = []
            for c, cell in enumerate(tr.children):
                match = re.search(r"text-align:(left|center|right)", str(cell.attrs.get("style", "")))
                align = match.group(1) if match else "left"
                row.append(Paragraph(self.inline(cell.children, bold=is_header), self.styles[f"cell-{align}"]))
                text = plain_text(cell)
                natural[c] = max(natural[c], pdfmetrics.stringWidth(text, font, 9) + 2 * CELL_PAD + 1)
                longest = max((pdfmetrics.stringWidth(w, font, 9) for w in text.split()), default=0)
                minimum[c] = max(minimum[c], longest + 2 * CELL_PAD + 1)
            data.append(row + [""] * (n_cols - len(row)))
        widths = column_widths(natural, minimum, width)
        table = Table(data, colWidths=widths, repeatRows=header_rows, hAlign="LEFT", spaceBefore=2, spaceAfter=8)
        commands = [("GRID", (0, 0), (-1, -1), 0.4, GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), CELL_PAD), ("RIGHTPADDING", (0, 0), (-1, -1), CELL_PAD),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        if header_rows:
            commands.append(("BACKGROUND", (0, 0), (-1, header_rows - 1), HEADER_BG))
        table.setStyle(TableStyle(commands))
        return table


class ReportDoc(BaseDocTemplate):
    """A4 document with header title, footer page number and a PDF outline built from the headings."""

    def __init__(self, output: Path, title: str):
        super().__init__(str(output), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN,
                         bottomMargin=MARGIN, title=title, author="", subject="", creator="tools/build_pdf.py",
                         invariant=1)
        self.doc_title = title
        self.outline_level = -1
        self.outline_count = 0
        frame = Frame(MARGIN, MARGIN, TEXT_W, TEXT_H, leftPadding=0, rightPadding=0, topPadding=0,
                      bottomPadding=0, id="body")
        self.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=self.decorate)])

    def decorate(self, canvas, doc) -> None:
        """Draw the running header (title, rule) and the footer (page number)."""
        canvas.saveState()
        canvas.setFont("Body", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        title = self.doc_title
        while title and pdfmetrics.stringWidth(title, "Body", 8) > TEXT_W:
            title = title[:-2] + "…"
        canvas.drawString(MARGIN, PAGE_H - MARGIN + 14, title)
        canvas.setStrokeColor(GRID)
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN, PAGE_H - MARGIN + 9, PAGE_W - MARGIN, PAGE_H - MARGIN + 9)
        canvas.drawCentredString(PAGE_W / 2, MARGIN - 22, str(doc.page))
        canvas.restoreState()

    def afterFlowable(self, flowable) -> None:
        """Add a bookmark and outline entry for every heading (levels never skip)."""
        outline = getattr(flowable, "outline", None)
        if outline is None:
            return
        level = min(outline[0] - 1, self.outline_level + 1)
        key = f"heading-{self.outline_count}"
        self.outline_count += 1
        self.outline_level = level
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(outline[1], key, level=level, closed=level > 0)


def parse(markdown_text: str) -> SyntaxTreeNode:
    """Parse CommonMark plus GFM tables and strike-through; raw HTML is kept so page breaks are seen."""
    md = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
    return SyntaxTreeNode(md.parse(markdown_text))


def default_title(tree: SyntaxTreeNode, fallback: str) -> str:
    """Text of the first h1 heading, or ``fallback``."""
    for node in tree.walk():
        if node.type == "heading" and node.tag == "h1":
            return plain_text(node).strip()
    return fallback


def build(source: Path, output: Path, title: str | None = None) -> Counter:
    """Convert ``source`` (Markdown) into ``output`` (PDF); return the glyph substitutions made."""
    source, output = Path(source), Path(output)
    if not source.is_file():
        raise BuildError(f"input not found: {source}")
    tree = parse(source.read_text(encoding="utf-8"))
    glyphs = GlyphMapper(register_fonts())
    story = Renderer(source.resolve().parent, glyphs).blocks(tree.children, TEXT_W)
    output.parent.mkdir(parents=True, exist_ok=True)
    ReportDoc(output, title or default_title(tree, source.stem)).build(story)
    return glyphs.substitutions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=Path, help="Markdown file")
    parser.add_argument("output", type=Path, help="PDF file to write")
    parser.add_argument("--title", help="title for the page header and PDF metadata (default: first h1)")
    args = parser.parse_args(argv)
    try:
        substitutions = build(args.input, args.output, args.title)
    except BuildError as exc:
        print(f"build_pdf: error: {exc}", file=sys.stderr)
        return 2
    for what, count in sorted(substitutions.items()):
        print(f"glyph substitution: {what} ({count}x)", file=sys.stderr)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
