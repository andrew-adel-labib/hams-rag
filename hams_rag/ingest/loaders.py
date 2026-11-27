"""Document loaders: PDF, DOCX, HTML, Markdown, TXT -> ``ParsedDocument``.

Each loader keeps document structure (headings vs body) and page numbers where the format
has them, because citations must point to page/section.

* Markdown / TXT: optional YAML front matter (``doc_id``, ``title``, ``language``, ...),
  ``#`` headings, and page markers (``<!-- page: 3 -->`` or form-feed ``\\f``).
* PDF: pypdf (BSD) text extraction per page. NFKC normalization downstream fixes Arabic
  presentation-form glyphs. Logical order of Arabic text in PDFs depends on how the PDF was
  produced; see "Known limitations" in the README.
* DOCX: python-docx, iterating body elements in order so tables stay in place. Heading
  styles become headings. DOCX has no fixed pages, so ``page`` is None and citations use
  the section instead.
* HTML: BeautifulSoup. Boilerplate (script/style/nav/footer) is removed and only top-level
  block elements are kept, so nested ones are not duplicated.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

import yaml

from ..schema import Block, ParsedDocument
from ..text.lang import detect_language

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_PAGE_MARKER_RE = re.compile(r"<!--\s*page\s*:?\s*(\d+)\s*-->", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def make_doc_id(path: Path) -> str:
    slug = _SLUG_RE.sub("_", path.stem.lower()).strip("_")
    if not slug:  # e.g. an all-Arabic filename
        slug = "doc_" + hashlib.sha1(path.name.encode("utf-8")).hexdigest()[:10]
    return slug


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- text / md
def _split_paragraphs(text: str, page: int | None, blocks: list[Block], markdown: bool) -> None:
    para: list[str] = []

    def flush() -> None:
        if para:
            joined = " ".join(s.strip() for s in para if s.strip())
            if joined:
                blocks.append(Block(text=joined, page=page))
            para.clear()

    for line in text.splitlines():
        stripped = line.strip()
        heading = _MD_HEADING_RE.match(stripped) if markdown else None
        if heading:
            flush()
            blocks.append(
                Block(text=heading.group(2).strip(), page=page, heading_level=len(heading.group(1)))
            )
        elif not stripped:
            flush()
        elif markdown and re.match(r"^([-*+]|\d+[.)])\s+", stripped):
            flush()  # list items are their own paragraphs: they are often self-contained facts
            para.append(stripped)
            flush()
        else:
            para.append(stripped)
    flush()


def _load_text(path: Path, markdown: bool) -> tuple[list[Block], dict]:
    raw = path.read_text(encoding="utf-8-sig")
    meta: dict = {}
    fm = _FRONT_MATTER_RE.match(raw)
    if fm:
        meta = yaml.safe_load(fm.group(1)) or {}
        raw = raw[fm.end():]
    blocks: list[Block] = []
    # Pages: explicit markers win; otherwise form feeds; otherwise a single page 1.
    pieces = _PAGE_MARKER_RE.split(raw)
    if len(pieces) > 1:
        if pieces[0].strip():
            _split_paragraphs(pieces[0], 1, blocks, markdown)
        for i in range(1, len(pieces), 2):
            _split_paragraphs(pieces[i + 1], int(pieces[i]), blocks, markdown)
    else:
        for page_no, page_text in enumerate(raw.split("\f"), start=1):
            _split_paragraphs(page_text, page_no, blocks, markdown)
    return blocks, meta


# --------------------------------------------------------------------------- pdf
def _load_pdf(path: Path) -> tuple[list[Block], dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    blocks: list[Block] = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        _split_paragraphs(text, page_no, blocks, markdown=False)
    meta = {}
    if reader.metadata and reader.metadata.title:
        meta["title"] = str(reader.metadata.title)
    return blocks, meta


# --------------------------------------------------------------------------- docx
def _load_docx(path: Path) -> tuple[list[Block], dict]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    blocks: list[Block] = []
    for element in document.element.body.iterchildren():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(element, document)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower() if para.style is not None else ""
            level = 0
            if style.startswith("heading"):
                digits = re.findall(r"\d+", style)
                level = int(digits[0]) if digits else 1
            elif style == "title":
                level = 1
            blocks.append(Block(text=text, heading_level=level))
        elif tag == "tbl":
            table = Table(element, document)
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                cells = [c for i, c in enumerate(cells) if c and c not in cells[:i]]  # merged cells
                if cells:
                    blocks.append(Block(text=" | ".join(cells)))
    meta = {}
    if document.core_properties.title:
        meta["title"] = document.core_properties.title
    return blocks, meta


# --------------------------------------------------------------------------- html
_HTML_BLOCK_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "pre", "blockquote", "dt", "dd"}


def _load_html(path: Path) -> tuple[list[Block], dict]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "form"]):
        tag.decompose()
    blocks: list[Block] = []
    for el in soup.find_all(list(_HTML_BLOCK_TAGS)):
        if any(parent.name in _HTML_BLOCK_TAGS for parent in el.parents):
            continue
        if el.name == "tr":
            cells = [c.get_text(" ", strip=True) for c in el.find_all(["td", "th"])]
            text = " | ".join(c for c in cells if c)
        else:
            text = el.get_text(" ", strip=True)
        if text:
            level = int(el.name[1]) if el.name[0] == "h" and el.name[1:].isdigit() else 0
            blocks.append(Block(text=text, heading_level=level))
    meta = {}
    if soup.title and soup.title.string:
        meta["title"] = soup.title.string.strip()
    return blocks, meta


_LOADERS: dict[str, Callable[[Path], tuple[list[Block], dict]]] = {
    ".md": lambda p: _load_text(p, markdown=True),
    ".txt": lambda p: _load_text(p, markdown=False),
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".html": _load_html,
    ".htm": _load_html,
}

SUPPORTED_EXTENSIONS = tuple(_LOADERS)


def load_document(path: str | Path, mixed_threshold: float = 0.05) -> ParsedDocument:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in _LOADERS:
        raise ValueError(f"Unsupported file type: {ext}")
    blocks, meta = _LOADERS[ext](path)
    if not blocks:
        raise ValueError("No extractable text (scanned PDF? OCR is not enabled)")

    first_heading = next((b.text for b in blocks if b.heading_level), None)
    title = str(meta.get("title") or first_heading or path.stem)
    sample = " ".join(b.text for b in blocks[:200])
    if meta.get("language"):
        language = str(meta["language"])
    else:
        info = detect_language(sample, mixed_threshold=mixed_threshold)
        language = "mixed" if info.code_switched else info.primary
    return ParsedDocument(
        doc_id=str(meta.get("doc_id") or make_doc_id(path)),
        title=title,
        source=str(meta.get("source") or path.as_posix()),
        blocks=blocks,
        language=language,
        metadata={k: v for k, v in meta.items() if k not in {"doc_id", "title", "language", "source"}},
    )
