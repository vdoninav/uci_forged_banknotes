"""Tests for tools/build_slides.py: slide parsing, layout errors, one page per slide, determinism."""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from pypdf import PdfReader  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("build_slides", ROOT / "tools" / "build_slides.py")
build_slides = importlib.util.module_from_spec(SPEC)
sys.modules["build_slides"] = build_slides  # dataclasses look their module up there
SPEC.loader.exec_module(build_slides)
BuildError = build_slides.BuildError

DECK = """# Test Deck

Introduction that is not rendered.

## Instructions for the builder

- not a slide

## Slide 1. First idea (0:00 to 0:30)

### On the slide

- bullet with **bold** and `code`
- second bullet

### Speaker notes

SECRET-NOTES-TEXT

### For the builder

BUILDER-HINT-TEXT

## Slide 2. Picture and words (0:30 to 1:15)

### On the slide

- a point next to the picture

![Caption of the plot](plot.png)

## Slide 3. A table without a window

### On the slide

| Name | Value |
| --- | ---: |
| alpha | 1.0 |

- bullet below the table
"""


def write_deck(folder: Path, text: str = DECK) -> Path:
    fig, ax = plt.subplots(figsize=(4, 3), dpi=50)
    ax.plot([0, 1, 2], [0, 1, 0])
    fig.savefig(folder / "plot.png", metadata={"Software": None})
    plt.close(fig)
    path = folder / "deck.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_parse_titles_windows_and_sections():
    title, slides = build_slides.parse_slides(DECK)
    assert title == "Test Deck"
    assert [(s.number, s.title, s.window) for s in slides] == [
        (1, "First idea", "0:00 to 0:30"), (2, "Picture and words", "0:30 to 1:15"), (3, "A table without a window", "")]
    assert [(len(s.bullets), len(s.tables), len(s.images)) for s in slides] == [(1, 0, 0), (1, 0, 1), (1, 1, 0)]


def test_pdf_has_one_page_per_slide_and_only_visible_text(tmp_path):
    output = tmp_path / "deck.pdf"
    substitutions, sizes = build_slides.build(write_deck(tmp_path), output)
    assert not substitutions
    reader = PdfReader(output)
    assert len(reader.pages) == 3 == len(sizes)
    assert reader.metadata.title == "Test Deck"
    box = reader.pages[0].mediabox
    assert (float(box.width), float(box.height)) == (960.0, 540.0)
    texts = [page.extract_text() for page in reader.pages]
    assert "First idea" in texts[0] and "bullet with bold and code" in texts[0] and "1 / 3" in texts[0]
    assert "Test Deck" in texts[0] and "Caption of the plot" in texts[1] and "alpha" in texts[2]
    joined = "\n".join(texts)
    for hidden in ("SECRET-NOTES-TEXT", "BUILDER-HINT-TEXT", "not a slide", "Introduction", "Instructions",
                   "0:00 to 0:30", "0:30 to 1:15"):  # time windows are for the presenter only
        assert hidden not in joined
    assert all(size >= 14 for size in sizes)


def test_rebuild_is_byte_identical(tmp_path):
    source = write_deck(tmp_path)
    build_slides.build(source, tmp_path / "a.pdf", title="Fixed")
    build_slides.build(source, tmp_path / "b.pdf", title="Fixed")
    assert (tmp_path / "a.pdf").read_bytes() == (tmp_path / "b.pdf").read_bytes()


def test_missing_image_is_an_error(tmp_path):
    source = write_deck(tmp_path, DECK.replace("plot.png", "figures/missing.png"))
    with pytest.raises(BuildError, match=r"image not found: figures/missing\.png"):
        build_slides.build(source, tmp_path / "bad.pdf")
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "build_slides.py"), str(source),
                             str(tmp_path / "bad.pdf")], capture_output=True, text=True)
    assert result.returncode == 2 and "image not found: figures/missing.png" in result.stderr


def test_missing_on_the_slide_section_is_an_error():
    text = DECK.replace("## Slide 3. A table without a window\n\n### On the slide",
                        "## Slide 3. A table without a window\n\n### Speaker notes")
    with pytest.raises(BuildError, match=r"slide 3 .* has no '### On the slide' section"):
        build_slides.parse_slides(text)


def test_other_rule_violations_are_errors():
    with pytest.raises(BuildError, match="numbered 1, 2"):
        build_slides.parse_slides(DECK.replace("## Slide 2.", "## Slide 5."))
    with pytest.raises(BuildError, match="found the paragraph"):
        build_slides.parse_slides(DECK.replace("- second bullet", "\nPlain paragraph text."))
    with pytest.raises(BuildError, match="no slides found"):
        build_slides.parse_slides("# Only a title\n")


def test_overflowing_slide_is_an_error(tmp_path):
    bullets = "\n".join(f"- bullet number {i} with quite a lot of words to fill the slide" for i in range(60))
    source = tmp_path / "long.md"
    source.write_text(f"# Long\n\n## Slide 1. Too much (0:00 to 9:00)\n\n### On the slide\n\n{bullets}\n",
                      encoding="utf-8")
    with pytest.raises(BuildError, match=r"slide 1 .* does not fit .* minimum body size of 12 pt"):
        build_slides.build(source, tmp_path / "long.pdf")


def test_column_widths_keep_short_columns_natural():
    assert build_slides.fill_columns([50, 60], [10, 10], 200) == [50, 60]
    widths = build_slides.fill_columns([100, 600, 80], [40, 90, 40], 400)
    assert widths == [100, 220, 80]


def test_real_presentation_builds(tmp_path):
    """The deck of the repository. Its figures are written by the experiments, which run after the tests,
    so in a run that starts without ``reports/figures`` this test is skipped; the report stage builds the
    deck in every run and stops if an image is missing."""
    source = ROOT / "PRESENTATION.md"
    text = source.read_text(encoding="utf-8")
    missing = [path for path in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text) if not (ROOT / path).exists()]
    if missing:
        pytest.skip(f"figures not generated yet: {', '.join(missing)}")
    title, slides = build_slides.parse_slides(text)
    output = tmp_path / "presentation.pdf"
    _, sizes = build_slides.build(source, output)
    assert len(PdfReader(output).pages) == len(slides) == len(sizes) >= 1
    assert all(slide.window for slide in slides)
    assert all(size >= 14 for size in sizes if size)
    assert "presentation brief" not in (title or "").lower()
    texts = [page.extract_text() for page in PdfReader(output).pages]
    for number, (slide, text) in enumerate(zip(slides, texts), start=1):
        assert f"{number} / {len(slides)}" in text and slide.window not in text
