from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


SECTION_PATTERNS = [
    ("abstract", re.compile(r"^\s*abstract\b", re.I)),
    ("introduction", re.compile(r"^\s*(\d+\.?\s*)?introduction\b", re.I)),
    ("methods", re.compile(r"^\s*(\d+\.?\s*)?(method|methodology|model|framework|approach)\b", re.I)),
    ("results", re.compile(r"^\s*(\d+\.?\s*)?(result|experiment|evaluation|case study|analysis)\b", re.I)),
    ("discussion", re.compile(r"^\s*(\d+\.?\s*)?discussion\b", re.I)),
    ("conclusion", re.compile(r"^\s*(\d+\.?\s*)?(conclusion|conclusions)\b", re.I)),
    ("references", re.compile(r"^\s*(references|bibliography)\b", re.I)),
]


@dataclass
class Paragraph:
    paragraph_id: str
    paper_id: str
    page: int
    section: str
    text: str


@dataclass
class PaperText:
    paper_id: str
    title: str
    file_path: str
    paragraphs: list[Paragraph]
    pages_with_text: int
    total_pages: int


def list_pdfs(papers_dir: Path) -> list[Path]:
    return sorted(papers_dir.glob("*.pdf"))


def extract_pdf(pdf_path: Path, paper_id: str) -> PaperText:
    paragraphs: list[Paragraph] = []
    title = pdf_path.stem
    current_section = "unknown"
    pages_with_text = 0
    pages = extract_pages(pdf_path)

    for page_index, raw_text in enumerate(pages, start=1):
        if raw_text.strip():
            pages_with_text += 1
        page_paragraphs = split_paragraphs(raw_text)
        for paragraph in page_paragraphs:
            maybe_section = detect_section(paragraph)
            if maybe_section:
                current_section = maybe_section
                if maybe_section == "references":
                    break
            if current_section == "references":
                continue
            if not looks_like_body_text(paragraph):
                continue
            paragraph_id = f"{paper_id}_p{page_index}_{len(paragraphs) + 1:04d}"
            paragraphs.append(Paragraph(paragraph_id, paper_id, page_index, current_section, paragraph))

    if paragraphs:
        title = infer_title(paragraphs[0].text, title)
    return PaperText(paper_id, title, str(pdf_path), paragraphs, pages_with_text, len(pages))


def extract_pages(pdf_path: Path) -> list[str]:
    try:
        import fitz

        with fitz.open(str(pdf_path)) as doc:
            return [page.get_text("text") for page in doc]
    except Exception:
        reader = PdfReader(str(pdf_path))
        return [page.extract_text() or "" for page in reader.pages]


def split_paragraphs(text: str) -> list[str]:
    text = text.replace("\r", "\n")
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.sub(r"(?<![.!?:;])\n(?=[a-z])", " ", text)
    lines = [clean_line(line) for line in text.splitlines()]
    blocks: list[str] = []
    buf: list[str] = []
    for line in lines:
        if not line:
            if buf:
                blocks.append(" ".join(buf))
                buf = []
            continue
        if is_page_noise(line):
            continue
        buf.append(line)
        if len(" ".join(buf)) > 900:
            blocks.append(" ".join(buf))
            buf = []
    if buf:
        blocks.append(" ".join(buf))
    return [normalize_spaces(block) for block in blocks if len(block) >= 40]


def clean_line(line: str) -> str:
    line = re.sub(r"\s+", " ", line).strip()
    line = re.sub(r"^\d+\s*$", "", line)
    return line


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def is_page_noise(line: str) -> bool:
    lower = line.lower()
    return (
        len(line) < 3
        or lower.startswith("transportation research")
        or lower.startswith("available online")
        or "©" in line
        or lower.startswith("journal homepage")
        or re.match(r"^\d+\s*$", line) is not None
    )


def looks_like_body_text(text: str) -> bool:
    letters = sum(ch.isalpha() for ch in text)
    if letters < 30:
        return False
    lower = text.lower()
    if lower.startswith(("fig.", "figure ", "table ")):
        return False
    return True


def detect_section(text: str) -> str | None:
    if len(text) > 140:
        return None
    for name, pattern in SECTION_PATTERNS:
        if pattern.search(text):
            return name
    return None


def infer_title(first_text: str, fallback: str) -> str:
    first_sentence = re.split(r"(?<=[.!?])\s+", first_text.strip())[0]
    if 12 <= len(first_sentence) <= 180:
        return first_sentence
    return fallback
