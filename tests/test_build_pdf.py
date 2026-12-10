"""Tests for tools/build_pdf.py: every supported Markdown element, Unicode symbols, errors, determinism."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from pypdf import PdfReader  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("build_pdf", ROOT / "tools" / "build_pdf.py")
build_pdf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_pdf)

SYMBOLS = "× ∈ ≤ ≥ − → ± δ ⊓ ⊑ ∅ ∧ x₁ x₂"
LONG_ROWS = "\n".join(f"| {i} | row text number {i} with several words to wrap | {i * 0.5:.2f} |" for i in range(90))
LONG_CODE = "value = compute(" + ", ".join(f"argument_{i}" for i in range(30)) + ")"
SAMPLE = f"""# Sample Report

Intro with **bold**, *italic*, `inline code`, ~~struck~~ and a [link](https://example.org).

Symbols: {SYMBOLS}.

## Lists

- first bullet
- second bullet
  - nested bullet
  - nested **bold** bullet

1. step one
2. step two
   1. sub step

### Table

| Left | Centre | Right |
| :--- | :---: | ---: |
| a [2,3] × [6,6] | b ∈ c | 1.00 |
| {"very " * 40}long cell | ∅ | 2.50 |

#### Code

```python
def meet(a, b):
    return [min(a, b), max(a, b)]   # whitespace   kept
{LONG_CODE}
```

> A block quote with δ ⊓ ⊑.

---

![Figure caption text](figure.png)

<!-- pagebreak -->

Text after the page break.

| ID | Description | Value |
| ---: | --- | ---: |
{LONG_ROWS}
"""


@pytest.fixture(scope="module")
def sample(tmp_path_factory) -> Path:
    """Markdown file with every supported element and a small figure next to it."""
    folder = tmp_path_factory.mktemp("md")
    fig, ax = plt.subplots(figsize=(4, 3), dpi=50)
    ax.plot([0, 1, 2], [0, 1, 0])
    fig.savefig(folder / "figure.png", metadata={"Software": None})
    plt.close(fig)
    path = folder / "sample.md"
    path.write_text(SAMPLE, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def built(sample) -> Path:
    """The sample built once into a PDF."""
    output = sample.with_suffix(".pdf")
    substitutions = build_pdf.build(sample, output)
    assert not substitutions, f"unexpected glyph substitutions: {dict(substitutions)}"
    return output


def page_texts(path: Path) -> list[str]:
    return [page.extract_text() for page in PdfReader(path).pages]


def test_pdf_has_pages_and_text(built):
    texts = page_texts(built)
    assert len(texts) >= 4  # page 1, forced break, long table over at least two pages
    text = "\n".join(texts)
    for expected in ["Sample Report", "bold", "italic", "inline code", "link", "nested bullet", "sub step",
                     "Centre", "def meet(a, b):", "argument_29", "block quote", "Figure caption text",
                     "Text after the page break", "row text number 89"]:
        assert expected in text, expected
    for symbol in SYMBOLS.split():
        assert symbol in text, symbol


def test_page_break_and_repeated_header(built):
    texts = page_texts(built)
    break_page = next(i for i, t in enumerate(texts) if "Text after the page break" in t)
    assert "Figure caption text" not in texts[break_page]
    table_pages = [t for t in texts if "row text number" in t]
    assert len(table_pages) >= 2
    assert all("Description" in t for t in table_pages)  # header row repeated on every page


def test_header_footer(built):
    texts = page_texts(built)
    assert all("Sample Report" in t for t in texts)
    assert texts[1].rstrip().endswith("2") or "\n2" in texts[1]


def test_rebuild_is_byte_identical(sample, built, tmp_path):
    again = tmp_path / "again.pdf"
    build_pdf.build(sample, again)
    assert again.read_bytes() == built.read_bytes()


def test_missing_image_gives_clear_error(tmp_path):
    source = tmp_path / "bad.md"
    source.write_text("# T\n\n![plot](figures/missing.png)\n", encoding="utf-8")
    with pytest.raises(build_pdf.BuildError, match=r"image not found: figures/missing\.png"):
        build_pdf.build(source, tmp_path / "bad.pdf")
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "build_pdf.py"), str(source),
                             str(tmp_path / "bad.pdf")], capture_output=True, text=True)
    assert result.returncode == 2
    assert "image not found: figures/missing.png" in result.stderr


def test_glyph_fallback_chain():
    mapper = build_pdf.GlyphMapper(build_pdf.register_fonts())
    assert mapper.markup("a ≤ b", "Body") == "a ≤ b"
    assert mapper.markup("<&>", "Body") == "&lt;&amp;&gt;"
    assert mapper.markup("∮", "Mono") == '<font name="Body">∮</font>'  # not in DejaVu Sans Mono
    assert mapper.markup("一", "Body") == "?"  # CJK: no embedded font has it
    assert len(mapper.substitutions) == 2


def test_column_widths_fit_page():
    assert build_pdf.column_widths([50, 60], [10, 10], 200) == [50, 60]
    widths = build_pdf.column_widths([300, 400], [50, 50], 200)
    assert sum(widths) == pytest.approx(200)
    assert build_pdf.wrap_code("abcdefgh\n", 3) == "abc\ndef\ngh"
