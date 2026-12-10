#!/usr/bin/env python3
"""Render the visible parts of a slide brief (Markdown) as a 16:9 PDF deck with reportlab.

Usage (from the repository root)::

    .venv/bin/python tools/build_slides.py PRESENTATION.md reports/presentation.pdf [--title "..."]

Input rules (a file that breaks one of them is rejected with a clear message):

* Exactly one h1: the deck title (default of ``--title``; PDF metadata and footer).
* Every h2 of the form ``Slide <n>. <title>`` is one slide; slides are numbered
  1, 2, ... in order. A trailing time window in brackets, e.g. ``(0:30 to 1:15)``,
  is removed from the title; it is meant for the presenter and is not rendered.
  Any other h2 starts a section that is not a slide and is not rendered.
* Inside a slide only the h3 ``On the slide`` is rendered (required); other h3
  sections such as ``Speaker notes`` and ``For the builder`` are skipped, and
  content between the slide heading and its first h3 is an error.
* "On the slide" holds bullet lists (inline code, bold, italic, links; one
  nesting level), pipe tables and at most one image ``![caption](path)`` with
  the path relative to the Markdown file. Other blocks are errors, and so are a
  missing image, more than one table, or an image together with a table.

Layout (960 x 540 pt page, one slide per page): title top left with an accent
rule; footer with the deck title and ``n / total``. Image and
bullets: image on the left (58 % of the content width, aspect ratio kept, alt
text as a small caption below), bullets on the right. Table and bullets: table
on top, bullets below. Only bullets, only a table or only an image: full width.
The body font starts at ``MAX_BODY`` pt and shrinks in ``STEP`` pt steps until
everything fits; below ``MIN_BODY`` pt the build fails (tables use
``TABLE_RATIO`` times the body size, titles shrink from ``MAX_TITLE`` to
``MIN_TITLE`` pt and wrap to at most two lines). Nothing is ever split across
pages.

Fonts, glyph fallback and inline Markdown come from ``tools/build_pdf.py``;
the output is deterministic (reportlab invariant mode): the same input gives a
byte-identical file.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_pdf  # noqa: E402  (sibling module: fonts, glyph mapper, inline Markdown, BuildError)
from build_pdf import BuildError, GlyphMapper, plain_text  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfgen.canvas import Canvas  # noqa: E402
from reportlab.platypus import Image, Paragraph, Table, TableStyle  # noqa: E402

PAGE_W, PAGE_H = 960.0, 540.0
MARGIN_X, MARGIN_TOP, FOOTER_H = 54.0, 38.0, 40.0
CONTENT_W = PAGE_W - 2 * MARGIN_X
GAP = 30.0  # between image and bullets, and between table and bullets
IMAGE_SHARE = 0.58  # share of the content width given to the image
MAX_BODY, MIN_BODY, STEP = 22.0, 12.0, 0.5
TABLE_RATIO = 0.9
MAX_TITLE, MIN_TITLE = 30.0, 22.0
ONE_LINE_TITLE = 25.0  # a title shrinks to this size to stay on one line before it may wrap to two
CAPTION_SIZE = 11.0
FOOTER_SIZE = 10.0
ACCENT = colors.HexColor("#1f5f99")
TEXT = colors.HexColor("#1b1b1b")
MUTED = colors.HexColor("#666666")
SLIDE = re.compile(r"^Slide\s+(\d+)\.\s+(.+)$")
WINDOW = re.compile(r"\s*\(([^()]*\d+:\d+[^()]*)\)\s*$")
ON_SLIDE = "on the slide"


@dataclass
class Slide:
    """One slide: number, title, time window and the block nodes of its "On the slide" section."""

    number: int
    title: str
    window: str
    bullets: list = field(default_factory=list)  # bullet_list nodes
    tables: list = field(default_factory=list)  # table nodes
    images: list = field(default_factory=list)  # image nodes


# ---------------------------------------------------------------------------------------- parsing


def split_title(text: str) -> tuple[str, str]:
    """(title, time window) of a slide heading text after ``Slide <n>. ``."""
    match = WINDOW.search(text)
    if match:
        return text[: match.start()].strip(), match.group(1).strip()
    return text.strip(), ""


def parse_slides(markdown_text: str) -> tuple[str | None, list[Slide]]:
    """Deck title (the h1, or None) and the slides, checked against the rules of the module docstring."""
    tree = build_pdf.parse(markdown_text)
    title, slides = None, []
    slide: Slide | None = None
    section: str | None = None  # lower-cased h3 text inside a slide
    for node in tree.children:
        if node.type == "heading" and node.tag == "h1":
            if title is not None:
                raise BuildError("more than one h1 heading; the single h1 is the deck title")
            title = plain_text(node).strip()
            continue
        if node.type == "heading" and node.tag == "h2":
            if slide is not None and not slide.bullets + slide.tables + slide.images and section_seen(slide):
                pass
            check_finished(slide)
            match = SLIDE.match(plain_text(node).strip())
            slide, section = None, None
            if match:
                number = int(match.group(1))
                if number != len(slides) + 1:
                    raise BuildError(f"slide headings must be numbered 1, 2, ... in order; found 'Slide {number}.' "
                                     f"where 'Slide {len(slides) + 1}.' was expected")
                slide = Slide(number, *split_title(match.group(2)))
                slide.has_on_slide = False
                slides.append(slide)
            continue
        if slide is None:
            continue  # content outside slides (introduction, builder instructions) is not rendered
        if node.type == "heading":
            if node.tag != "h3":
                raise BuildError(f"slide {slide.number}: only h3 sub-headings are allowed, found {node.tag}")
            section = plain_text(node).strip().lower()
            if section == ON_SLIDE:
                if slide.has_on_slide:
                    raise BuildError(f"slide {slide.number}: more than one 'On the slide' section")
                slide.has_on_slide = True
            continue
        if section is None:
            raise BuildError(f"slide {slide.number}: content before the first h3; put it under '### On the slide'")
        if section == ON_SLIDE:
            add_block(slide, node)
    check_finished(slide)
    if not slides:
        raise BuildError("no slides found: slide headings must look like '## Slide 1. Title (0:00 to 0:30)'")
    return title, slides


def section_seen(slide: Slide) -> bool:
    return bool(getattr(slide, "has_on_slide", False))


def check_finished(slide: Slide | None) -> None:
    """Errors for a completed slide: no "On the slide" section, empty content, unsupported combinations."""
    if slide is None:
        return
    where = f"slide {slide.number} ('{slide.title}')"
    if not slide.has_on_slide:
        raise BuildError(f"{where} has no '### On the slide' section")
    if not slide.bullets + slide.tables + slide.images:
        raise BuildError(f"{where}: the 'On the slide' section is empty")
    if len(slide.images) > 1:
        raise BuildError(f"{where}: at most one image per slide, found {len(slide.images)}")
    if len(slide.tables) > 1:
        raise BuildError(f"{where}: at most one table per slide, found {len(slide.tables)}")
    if slide.images and slide.tables:
        raise BuildError(f"{where}: an image and a table on the same slide are not supported")


def add_block(slide: Slide, node) -> None:
    """File one block of an "On the slide" section under bullets, tables or images."""
    where = f"slide {slide.number}"
    if node.type == "bullet_list":
        slide.bullets.append(node)
    elif node.type == "table":
        slide.tables.append(node)
    elif node.type == "paragraph":
        inline = node.children[0].children
        images = [child for child in inline if child.type == "image"]
        rest = [child for child in inline if child.type != "image" and plain_text(child).strip()]
        if len(images) != 1 or rest:
            raise BuildError(f"{where}: 'On the slide' may contain bullets, tables and one image; found the "
                             f"paragraph {plain_text(node).strip()[:60]!r}")
        slide.images.append(images[0])
    elif node.type == "html_block" and build_pdf.COMMENT.match(node.content.strip()):
        return
    else:
        raise BuildError(f"{where}: unsupported element in 'On the slide': {node.type} "
                         "(allowed: bullet lists, pipe tables, one image)")


# ---------------------------------------------------------------------------------------- rendering


class SlideRenderer(build_pdf.Renderer):
    """Inline Markdown of build_pdf with inline code scaled to the current font size."""

    def __init__(self, base_dir: Path, glyphs: GlyphMapper):
        super().__init__(base_dir, glyphs)
        self.code_size = 9.0

    def inline_node(self, node, bold: bool, italic: bool) -> str:
        if node.type == "code_inline":
            code = self.glyphs.markup(node.content, "Mono", bold, italic)
            return f'<font name="Mono" size="{self.code_size:g}" backColor="#ececec">{code}</font>'
        return super().inline_node(node, bold, italic)


def body_style(size: float, indent: float) -> ParagraphStyle:
    return ParagraphStyle(f"bullet-{size}-{indent}", fontName="Body", fontSize=size, leading=size * 1.28,
                          textColor=TEXT, leftIndent=indent)


@dataclass
class Bullet:
    """One bullet item: its paragraph, the space above it and its nesting depth (0 or 1)."""

    para: Paragraph
    before: float
    depth: int


def bullet_paragraphs(renderer: SlideRenderer, lists: list, size: float) -> list[Bullet]:
    """Every bullet item as a paragraph; nested items are indented and smaller. Marks are drawn separately."""
    out = []

    def walk(node, depth: int) -> None:
        level_size = size if depth == 0 else size * 0.9
        renderer.code_size = level_size * 0.92
        style = body_style(level_size, size * 1.25 + depth * size * 1.3)
        for item in node.children:
            texts = []
            for child in item.children:
                if child.type in ("bullet_list", "ordered_list"):
                    continue
                if child.type != "paragraph":
                    raise BuildError(f"unsupported element inside a bullet: {child.type}")
                texts.append(renderer.inline(child.children).strip())
            out.append(Bullet(Paragraph(" ".join(texts), style), size * (0.6 if depth == 0 else 0.25), depth))
            for child in item.children:
                if child.type == "bullet_list":
                    if depth >= 1:
                        raise BuildError("bullets may be nested one level deep at most")
                    walk(child, depth + 1)
                elif child.type == "ordered_list":
                    raise BuildError("numbered lists are not supported on slides")

    for node in lists:
        walk(node, 0)
    if out:
        out[0].before = 0.0
    return out


def stack_height(items: list[Bullet], width: float) -> float | None:
    """Height of the stacked bullets at ``width``; None if a word is wider than the column."""
    total = 0.0
    for item in items:
        if item.para.minWidth() > width - item.para.style.leftIndent + 0.01:
            return None
        total += item.before + item.para.wrap(width, 10_000)[1]
    return total


def draw_stack(canvas, items: list[Bullet], x: float, top: float, width: float) -> None:
    """Draw the bullets from ``top`` down; the marks are accent squares (level 0) and dashes (level 1)."""
    y = top
    canvas.saveState()
    canvas.setFillColor(ACCENT)
    canvas.setStrokeColor(ACCENT)
    for item in items:
        y -= item.before
        _, h = item.para.wrap(width, 10_000)
        item.para.drawOn(canvas, x, y - h)
        size = item.para.style.fontSize
        centre_y = y - 0.95 * size + 0.36 * size  # first baseline plus half the x-height
        mark_x = x + item.para.style.leftIndent - 0.95 * size
        if item.depth == 0:
            side = 0.4 * size
            canvas.rect(mark_x, centre_y - side / 2, side, side, stroke=0, fill=1)
        else:
            canvas.setLineWidth(max(1.0, 0.08 * size))
            canvas.line(mark_x, centre_y, mark_x + 0.5 * size, centre_y)
        y -= h
    canvas.restoreState()


def build_table(renderer: SlideRenderer, node, size: float, width: float) -> Table | None:
    """Pipe table at font ``size`` within ``width``; None if a word does not fit its column."""
    renderer.code_size = size * 0.92
    rows = [tr for section in node.children for tr in section.children]
    header_rows = len(node.children[0].children) if node.children[0].type == "thead" else 0
    n_cols = max(len(tr.children) for tr in rows)
    pad = size * 0.45
    styles = {align: ParagraphStyle(f"cell-{align}-{size}", fontName="Body", fontSize=size, leading=size * 1.22,
                                    textColor=TEXT, alignment=code)
              for align, code in (("left", TA_LEFT), ("center", TA_CENTER), ("right", TA_RIGHT))}
    data, natural, minimum = [], [0.0] * n_cols, [0.0] * n_cols
    for r, tr in enumerate(rows):
        is_header = r < header_rows
        font = "Body-Bold" if is_header else "Body"
        row = []
        for c, cell in enumerate(tr.children):
            match = re.search(r"text-align:(left|center|right)", str(cell.attrs.get("style", "")))
            row.append(Paragraph(renderer.inline(cell.children, bold=is_header), styles[match.group(1) if match
                                                                                       else "left"]))
            text = plain_text(cell)
            natural[c] = max(natural[c], pdfmetrics.stringWidth(text, font, size) + 2 * pad + 2)
            longest = max((pdfmetrics.stringWidth(w, font, size) for w in text.split()), default=0)
            minimum[c] = max(minimum[c], longest + 2 * pad + 2)
        data.append(row + [""] * (n_cols - len(row)))
    if sum(minimum) > width:
        return None
    widths = fill_columns(natural, minimum, width)
    table = Table(data, colWidths=widths, hAlign="LEFT")
    commands = [("LINEBELOW", (0, 0), (-1, -1), 0.5, build_pdf.GRID), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), pad), ("RIGHTPADDING", (0, 0), (-1, -1), pad),
                ("TOPPADDING", (0, 0), (-1, -1), size * 0.3), ("BOTTOMPADDING", (0, 0), (-1, -1), size * 0.42)]
    if header_rows:
        commands += [("BACKGROUND", (0, 0), (-1, header_rows - 1), build_pdf.HEADER_BG),
                     ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 1.2, ACCENT)]
    table.setStyle(TableStyle(commands))
    return table


def fill_columns(natural: list[float], minimum: list[float], available: float) -> list[float]:
    """Column widths: natural widths if they fit; otherwise narrow columns keep their natural width and
    the widest ones share the rest equally (never below their longest word), so short header cells do
    not wrap. Falls back to ``build_pdf.column_widths`` when that is impossible."""
    if sum(natural) <= available:
        return list(natural)
    fixed: dict[int, float] = {}
    while True:
        free = [c for c in range(len(natural)) if c not in fixed]
        share = (available - sum(fixed.values())) / len(free) if free else 0.0
        narrow = [c for c in free if natural[c] <= share]
        if not narrow or len(narrow) == len(free):
            break
        fixed.update({c: natural[c] for c in narrow})
    widths = [fixed.get(c, share) for c in range(len(natural))]
    if any(w < m - 1e-6 for w, m in zip(widths, minimum)):
        return build_pdf.column_widths(natural, minimum, available)
    return widths


class SlideImage:
    """An image of the slide with its caption, scaled into a box with its aspect ratio kept."""

    def __init__(self, renderer: SlideRenderer, node, base_dir: Path):
        src = str(node.attrs.get("src", ""))
        if re.match(r"^[a-z]+://", src, re.I):
            raise BuildError(f"remote images are not supported: {src}")
        self.path = (base_dir / src).resolve()
        if not self.path.is_file():
            raise BuildError(f"image not found: {src} (resolved to {self.path})")
        try:
            self.pixel_w, self.pixel_h = ImageReader(str(self.path)).getSize()
        except Exception as exc:  # reportlab/PIL raise various types for unreadable files
            raise BuildError(f"cannot read image {src}: {exc}") from exc
        alt = plain_text(node).strip()
        style = ParagraphStyle("caption", fontName="Body", fontSize=CAPTION_SIZE, leading=CAPTION_SIZE * 1.25,
                               alignment=TA_CENTER, textColor=MUTED)
        self.caption = Paragraph(renderer.glyphs.markup(alt), style) if alt else None

    def draw(self, canvas, x: float, top: float, width: float, height: float) -> float:
        """Draw image and caption centred in the box (x, top, width, height); returns the used height."""
        caption_h = self.caption.wrap(width, height)[1] + 6 if self.caption else 0.0
        scale = min(width / self.pixel_w, (height - caption_h) / self.pixel_h)
        w, h = self.pixel_w * scale, self.pixel_h * scale
        y = top - (height - h - caption_h) / 2
        Image(str(self.path), width=w, height=h).drawOn(canvas, x + (width - w) / 2, y - h)
        if self.caption:
            self.caption.drawOn(canvas, x, y - h - caption_h)
        return h + caption_h


def title_paragraph(renderer: SlideRenderer, text: str) -> Paragraph:
    """Slide title, shrunk until it fits on at most two lines."""
    for max_lines, sizes in ((1, range(int(MAX_TITLE), int(ONE_LINE_TITLE) - 1, -1)),
                             (2, range(int(MAX_TITLE), int(MIN_TITLE) - 1, -1))):
        for size in sizes:
            style = ParagraphStyle("title", fontName="Body-Bold", fontSize=size, leading=size * 1.18,
                                   textColor=TEXT)
            para = Paragraph(renderer.glyphs.markup(text, bold=True), style)
            para.wrap(CONTENT_W, PAGE_H)
            if len(para.blPara.lines) <= max_lines:
                return para
    raise BuildError(f"slide title too long for two lines at {MIN_TITLE:g} pt: {text!r}")


@dataclass
class Plan:
    """A fitted layout: the body size, the bullet column, the table and the image."""

    size: float
    bullets: list
    bullet_x: float
    bullet_w: float
    table: Table | None = None
    table_h: float = 0.0
    bullets_h: float = 0.0


def fit(renderer: SlideRenderer, slide: Slide, image: SlideImage | None, height: float) -> Plan:
    """The largest body size (``MAX_BODY`` down to ``MIN_BODY`` in ``STEP``) at which the content fits."""
    size = MAX_BODY
    while size >= MIN_BODY - 1e-9:
        if image is not None and slide.bullets:
            x = MARGIN_X + CONTENT_W * IMAGE_SHARE + GAP
            width = PAGE_W - MARGIN_X - x
        else:
            x, width = MARGIN_X, CONTENT_W
        items = bullet_paragraphs(renderer, slide.bullets, size)
        bullets_h = stack_height(items, width) if items else 0.0
        table, table_h = None, 0.0
        if slide.tables:
            table = build_table(renderer, slide.tables[0], size * TABLE_RATIO, CONTENT_W)
            table_h = table.wrap(CONTENT_W, 10_000)[1] if table is not None else None
        if bullets_h is not None and table_h is not None:
            total = table_h + bullets_h + (GAP if table is not None and items else 0.0)
            if total <= height:
                return Plan(size, items, x, width, table, table_h, bullets_h)
        size -= STEP
    raise BuildError(f"slide {slide.number} ('{slide.title}') does not fit on one page even at the minimum body "
                     f"size of {MIN_BODY:g} pt; shorten it")


def draw_slide(canvas, renderer: SlideRenderer, slide: Slide, total: int, deck_title: str, base_dir: Path) -> float:
    """Draw one slide on the current page; returns the body font size used."""
    title = title_paragraph(renderer, slide.title)
    _, title_h = title.wrap(CONTENT_W, PAGE_H)
    top = PAGE_H - MARGIN_TOP
    title.drawOn(canvas, MARGIN_X, top - title_h)
    rule_y = top - title_h - 10
    canvas.setStrokeColor(ACCENT)
    canvas.setLineWidth(2.5)
    canvas.line(MARGIN_X, rule_y, MARGIN_X + 90, rule_y)
    content_top = rule_y - 20
    content_bottom = FOOTER_H + 16
    height = content_top - content_bottom

    image = SlideImage(renderer, slide.images[0], base_dir) if slide.images else None
    plan = fit(renderer, slide, image, height) if slide.bullets or slide.tables else None
    if image is not None:
        width = CONTENT_W * IMAGE_SHARE if slide.bullets else CONTENT_W
        image.draw(canvas, MARGIN_X, content_top, width, height)
    if plan is not None:
        y = content_top
        if plan.table is not None:
            plan.table.drawOn(canvas, MARGIN_X, y - plan.table_h)
            y -= plan.table_h + GAP
        if plan.bullets:
            if image is not None:  # centre the bullet column against the image
                y = content_top - (height - plan.bullets_h) / 2
            draw_stack(canvas, plan.bullets, plan.bullet_x, y, plan.bullet_w)

    canvas.setFont("Body", FOOTER_SIZE)
    canvas.setFillColor(MUTED)
    canvas.setStrokeColor(colors.HexColor("#d0d0d0"))
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_X, FOOTER_H, PAGE_W - MARGIN_X, FOOTER_H)
    footer_y = FOOTER_H - 16
    name = deck_title
    while name and pdfmetrics.stringWidth(name, "Body", FOOTER_SIZE) > CONTENT_W * 0.55:
        name = name[:-4] + "..."
    canvas.drawString(MARGIN_X, footer_y, name)
    canvas.drawRightString(PAGE_W - MARGIN_X, footer_y, f"{slide.number} / {total}")
    return plan.size if plan is not None else 0.0


def build(source: Path, output: Path, title: str | None = None) -> tuple[Counter, list[float]]:
    """Render ``source`` into ``output``; return the glyph substitutions and the body size of every slide."""
    source, output = Path(source), Path(output)
    if not source.is_file():
        raise BuildError(f"input not found: {source}")
    deck_title, slides = parse_slides(source.read_text(encoding="utf-8"))
    deck_title = title or deck_title
    if not deck_title:
        raise BuildError("no deck title: add a '# Title' h1 or pass --title")
    glyphs = GlyphMapper(build_pdf.register_fonts())
    renderer = SlideRenderer(source.resolve().parent, glyphs)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(output), pagesize=(PAGE_W, PAGE_H), invariant=1, pageCompression=1)
    canvas.setTitle(deck_title)
    canvas.setAuthor("")
    canvas.setSubject("")
    canvas.setCreator("tools/build_slides.py")
    sizes = []
    for slide in slides:
        sizes.append(draw_slide(canvas, renderer, slide, len(slides), deck_title, source.resolve().parent))
        canvas.showPage()
    canvas.save()
    return glyphs.substitutions, sizes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=Path, help="Markdown slide brief")
    parser.add_argument("output", type=Path, help="PDF file to write")
    parser.add_argument("--title", help="deck title for the footer and PDF metadata (default: the h1)")
    args = parser.parse_args(argv)
    try:
        substitutions, sizes = build(args.input, args.output, args.title)
    except BuildError as exc:
        print(f"build_slides: error: {exc}", file=sys.stderr)
        return 2
    for what, count in sorted(substitutions.items()):
        print(f"glyph substitution: {what} ({count}x)", file=sys.stderr)
    print(f"wrote {args.output} ({len(sizes)} slides; body sizes "
          f"{', '.join(f'{s:g}' if s else '-' for s in sizes)} pt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
