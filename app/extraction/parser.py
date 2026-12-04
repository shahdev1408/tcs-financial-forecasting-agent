"""PDF and text parsing utilities for financial report documents."""

import re
from pathlib import Path

import pymupdf

from app.models.financial import ProcessedPage


class DocumentParseError(Exception):
    """Raised when a financial document cannot be parsed or contains no text."""


_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff\x00]")


def normalize_text(text: str) -> str:
    """Normalize PDF extraction noise while preserving line and row boundaries."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = cleaned.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    cleaned = (
        cleaned.replace("\ufb00", "ff")
        .replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
    )
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)

    normalized_lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = _HORIZONTAL_WS_RE.sub(" ", raw_line).strip()
        normalized_lines.append(line)

    joined = "\n".join(normalized_lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def _clean_table_cell(cell: object) -> str:
    if cell is None:
        return ""
    return normalize_text(str(cell)).replace("\n", " ").strip()


def _extract_page_tables(page: pymupdf.Page) -> list[list[list[str]]]:
    """Extract structured tables from a PyMuPDF page when available."""
    tables: list[list[list[str]]] = []
    find_tables = getattr(page, "find_tables", None)
    if not callable(find_tables):
        return tables

    try:
        table_finder = find_tables()
        for table in getattr(table_finder, "tables", []):
            raw_rows = table.extract() or []
            cleaned_rows: list[list[str]] = []
            for row in raw_rows:
                cleaned_row = [_clean_table_cell(cell) for cell in row]
                if any(cleaned_row):
                    cleaned_rows.append(cleaned_row)
            if len(cleaned_rows) >= 2:
                tables.append(cleaned_rows)
    except Exception:
        # Table detection is best-effort; text extraction still proceeds.
        return []

    return tables


def parse_pdf_document(file_path: Path) -> list[ProcessedPage]:
    """Extract normalized page-level text and tables from a PDF file."""
    if not file_path.exists() or not file_path.is_file():
        raise DocumentParseError(f"File not found: {file_path}")

    if file_path.stat().st_size == 0:
        raise DocumentParseError(f"Empty PDF file (0 bytes): {file_path.name}")

    try:
        doc = pymupdf.open(file_path)
    except Exception as exc:
        raise DocumentParseError(
            f"Unable to open PDF '{file_path.name}': {exc}"
        ) from exc

    try:
        if getattr(doc, "needs_pass", False):
            raise DocumentParseError(
                f"PDF '{file_path.name}' is password-protected and cannot be parsed."
            )

        if len(doc) == 0:
            raise DocumentParseError(f"PDF '{file_path.name}' contains zero pages.")

        pages: list[ProcessedPage] = []
        total_chars = 0

        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            normalized = normalize_text(raw_text)
            tables = _extract_page_tables(page)
            total_chars += len(normalized)
            pages.append(
                ProcessedPage(
                    page_number=idx,
                    text=normalized,
                    char_count=len(normalized),
                    tables=tables,
                )
            )

        if total_chars == 0:
            raise DocumentParseError(
                f"PDF '{file_path.name}' contains no extractable text (possibly scanned/image-only)."
            )

        return pages
    finally:
        doc.close()


def parse_text_document(file_path: Path) -> list[ProcessedPage]:
    """Parse a UTF-8 plain-text or markdown financial document as a single page."""
    if not file_path.exists() or not file_path.is_file():
        raise DocumentParseError(f"File not found: {file_path}")

    if file_path.stat().st_size == 0:
        raise DocumentParseError(f"Empty text file (0 bytes): {file_path.name}")

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentParseError(
            f"Text file '{file_path.name}' is not valid UTF-8: {exc}"
        ) from exc

    normalized = normalize_text(raw_text)
    if not normalized:
        raise DocumentParseError(f"Text file '{file_path.name}' contains no text.")

    return [
        ProcessedPage(
            page_number=1,
            text=normalized,
            char_count=len(normalized),
            tables=[],
        )
    ]


def parse_financial_document(file_path: Path) -> tuple[str, list[ProcessedPage]]:
    """Parse a supported financial document and return (document_type, pages)."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return "pdf", parse_pdf_document(file_path)
    if suffix in {".txt", ".md"}:
        return suffix.lstrip("."), parse_text_document(file_path)
    raise DocumentParseError(
        f"Unsupported document format '{suffix}' for '{file_path.name}'. Supported: .pdf, .txt, .md"
    )
