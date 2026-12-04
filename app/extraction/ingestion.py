"""Ingestion pipeline for raw financial reports -> processed JSON documents."""

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

from app.extraction.parser import DocumentParseError, parse_financial_document
from app.models.financial import (
    IngestionFileResult,
    IngestionSummary,
    ProcessedFinancialDocument,
    QuarterPeriod,
)
from app.utils.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt", ".md"})

_FISCAL_QUARTER_RE = re.compile(
    r"(?:\bQ([1-4])\s*[-/]?\s*FY\s*'?(\d{2,4})\b|\b([1-4])Q\s*[-/]?\s*FY\s*'?(\d{2,4})\b)",
    re.IGNORECASE,
)
_CALENDAR_QUARTER_RE = re.compile(
    r"\bQ([1-4])\s*[-/]?\s*(?:CY\s*'?(\d{2,4})|(20\d{2}))\b", re.IGNORECASE
)
_PERIOD_ENDED_MONTH_FIRST_RE = re.compile(
    r"\b(?:quarter(?:\s+and\s+full\s+year)?|three\s+months|period)\s+(?:ended|ending)\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),?\s+(20\d{2})\b",
    re.IGNORECASE,
)
_PERIOD_ENDED_DAY_FIRST_RE = re.compile(
    r"\b(?:quarter(?:\s+and\s+full\s+year)?|three\s+months|period)\s+(?:ended|ending)\s+"
    r"(\d{1,2})\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r",?\s+(20\d{2})\b",
    re.IGNORECASE,
)

_MONTH_NUM: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def _short_year(year_str: str) -> int:
    year = int(year_str)
    return year % 100 if year >= 100 else year


def _fiscal_to_calendar(quarter_num: int, fy_short: int) -> tuple[str, str]:
    """Map an Indian fiscal quarter (Apr-Mar) to calendar quarter and end date."""
    fy_full = 2000 + fy_short
    if quarter_num == 1:
        cy_year = fy_full - 1
        return f"Q2 CY{cy_year % 100:02d}", f"{cy_year}-06-30"
    if quarter_num == 2:
        cy_year = fy_full - 1
        return f"Q3 CY{cy_year % 100:02d}", f"{cy_year}-09-30"
    if quarter_num == 3:
        cy_year = fy_full - 1
        return f"Q4 CY{cy_year % 100:02d}", f"{cy_year}-12-31"
    return f"Q1 CY{fy_short:02d}", f"{fy_full}-03-31"


def _month_end_to_fiscal(month: int, day: int, year: int) -> QuarterPeriod:
    """Map a quarter-end date to Indian fiscal quarter and calendar quarter."""
    end_date = f"{year:04d}-{month:02d}-{day:02d}"
    if month in (4, 5, 6):
        fy_short = (year + 1) % 100
        q_num = 1
        cal_q = f"Q2 CY{year % 100:02d}"
    elif month in (7, 8, 9):
        fy_short = (year + 1) % 100
        q_num = 2
        cal_q = f"Q3 CY{year % 100:02d}"
    elif month in (10, 11, 12):
        fy_short = (year + 1) % 100
        q_num = 3
        cal_q = f"Q4 CY{year % 100:02d}"
    else:
        fy_short = year % 100
        q_num = 4
        cal_q = f"Q1 CY{year % 100:02d}"

    return QuarterPeriod(
        period_type="fiscal",
        fiscal_quarter=f"Q{q_num} FY{fy_short:02d}",
        fiscal_year=f"FY{fy_short:02d}",
        quarter_number=q_num,
        calendar_quarter=cal_q,
        period_end_date=end_date,
        raw_label=end_date,
        sort_key=(2000 + fy_short) * 10 + q_num,
    )


def identify_quarter_period(text: str, filename: str = "") -> QuarterPeriod | None:
    """Identify the reporting quarter cleanly without conflating FY and CY."""
    # Prefer header text (first ~3000 chars) over body mentions of historical periods.
    cleaned_filename = filename.replace("_", " ").replace("-", " ")
    search_sources = [text[:3000], text, cleaned_filename]

    for source in search_sources:
        if not source:
            continue

        fy_match = _FISCAL_QUARTER_RE.search(source)
        if fy_match:
            q_num = int(fy_match.group(1) or fy_match.group(3))
            fy_short = _short_year(fy_match.group(2) or fy_match.group(4))
            cal_q, default_end_date = _fiscal_to_calendar(q_num, fy_short)

            # Check if an explicit quarter-end date also appears in header
            end_date = default_end_date
            m1 = _PERIOD_ENDED_MONTH_FIRST_RE.search(source)
            m2 = _PERIOD_ENDED_DAY_FIRST_RE.search(source)
            if m1:
                month = _MONTH_NUM[m1.group(1).lower()]
                end_date = f"{int(m1.group(3)):04d}-{month:02d}-{int(m1.group(2)):02d}"
            elif m2:
                month = _MONTH_NUM[m2.group(2).lower()]
                end_date = f"{int(m2.group(3)):04d}-{month:02d}-{int(m2.group(1)):02d}"

            return QuarterPeriod(
                period_type="fiscal",
                fiscal_quarter=f"Q{q_num} FY{fy_short:02d}",
                fiscal_year=f"FY{fy_short:02d}",
                quarter_number=q_num,
                calendar_quarter=cal_q,
                period_end_date=end_date,
                raw_label=fy_match.group(0).strip(),
                sort_key=(2000 + fy_short) * 10 + q_num,
            )

        m1 = _PERIOD_ENDED_MONTH_FIRST_RE.search(source)
        if m1:
            month = _MONTH_NUM[m1.group(1).lower()]
            day = int(m1.group(2))
            year = int(m1.group(3))
            period = _month_end_to_fiscal(month, day, year)
            period.raw_label = m1.group(0).strip()
            return period

        m2 = _PERIOD_ENDED_DAY_FIRST_RE.search(source)
        if m2:
            day = int(m2.group(1))
            month = _MONTH_NUM[m2.group(2).lower()]
            year = int(m2.group(3))
            period = _month_end_to_fiscal(month, day, year)
            period.raw_label = m2.group(0).strip()
            return period

        cy_match = _CALENDAR_QUARTER_RE.search(source)
        if cy_match:
            q_num = int(cy_match.group(1))
            year_token = cy_match.group(2) or cy_match.group(3)
            cy_short = _short_year(year_token)
            return QuarterPeriod(
                period_type="calendar",
                fiscal_quarter=None,
                fiscal_year=None,
                quarter_number=q_num,
                calendar_quarter=f"Q{q_num} CY{cy_short:02d}",
                period_end_date=None,
                raw_label=cy_match.group(0).strip(),
                sort_key=(2000 + cy_short) * 10 + q_num,
            )

    return None


def detect_currency_and_unit(text: str) -> tuple[str | None, str | None]:
    """Detect dominant currency and scale unit from document headers/text."""
    sample = text[:5000]
    if re.search(r"(?:₹|INR|Rs\.?)\s*(?:in\s+)?crores?", sample, re.IGNORECASE):
        return "INR", "INR crore"
    if re.search(r"Rupees\s+in\s+crores?", sample, re.IGNORECASE):
        return "INR", "INR crore"
    if re.search(r"(?:₹|INR|Rs\.?)\s*(?:in\s+)?millions?", sample, re.IGNORECASE):
        return "INR", "INR million"
    if re.search(r"(?:US\$|USD|\$)\s*(?:in\s+)?millions?", sample, re.IGNORECASE):
        return "USD", "USD million"
    if re.search(r"(?:US\$|USD|\$)\s*(?:in\s+)?billions?", sample, re.IGNORECASE):
        return "USD", "USD billion"
    if re.search(r"(?:₹|INR|Rs\.?)", sample):
        return "INR", None
    if re.search(r"\bUSD\b|US\$", sample):
        return "USD", None
    return None, None


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a raw document."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_source_manifest(raw_dir: Path) -> dict[str, dict]:
    """Load optional data/sources_manifest.json for source_url/title enrichment."""
    import json

    candidates = [
        raw_dir.parent.parent / "sources_manifest.json",
        Path("data/sources_manifest.json"),
    ]
    for path in candidates:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return {}
    return {}


def ingest_financial_reports(
    raw_dir: Path,
    processed_dir: Path,
    force: bool = False,
) -> IngestionSummary:
    """Ingest raw financial reports into normalized processed JSON files.

    Raw files are read-only and never modified. Re-running ingestion skips
    documents whose SHA-256 hash matches an existing processed artifact unless
    ``force=True``.
    """
    summary = IngestionSummary()

    if not raw_dir.exists():
        logger.warning(
            "Raw financial reports directory does not exist",
            extra={"raw_dir": str(raw_dir)},
        )
        return summary

    processed_dir.mkdir(parents=True, exist_ok=True)

    candidate_files = sorted(
        path
        for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    summary.discovered = len(candidate_files)
    manifest = _load_source_manifest(raw_dir)

    for raw_file in candidate_files:
        output_path = processed_dir / f"{raw_file.stem}.json"
        try:
            file_hash = compute_file_sha256(raw_file)

            if output_path.exists() and not force:
                try:
                    existing = ProcessedFinancialDocument.model_validate_json(
                        output_path.read_text(encoding="utf-8")
                    )
                    if existing.file_hash == file_hash:
                        summary.skipped += 1
                        quarter_label = (
                            existing.detected_period.fiscal_quarter
                            or existing.detected_period.calendar_quarter
                            if existing.detected_period
                            else None
                        )
                        summary.results.append(
                            IngestionFileResult(
                                filename=raw_file.name,
                                status="skipped",
                                output_path=str(output_path),
                                detected_quarter=quarter_label,
                                page_count=existing.page_count,
                            )
                        )
                        continue
                except Exception:
                    # Existing processed artifact is invalid; re-process cleanly.
                    pass

            doc_type, pages = parse_financial_document(raw_file)
            full_text = "\n\n".join(
                f"[Page {page.page_number}]\n{page.text}"
                for page in pages
                if page.text
            )
            detected_period = identify_quarter_period(full_text, raw_file.name)
            detected_currency, detected_unit = detect_currency_and_unit(full_text)

            manifest_entry = manifest.get(raw_file.name, {})
            retrieved_at_val = None
            if manifest_entry.get("retrieved_at"):
                try:
                    retrieved_at_val = datetime.fromisoformat(
                        str(manifest_entry["retrieved_at"]).replace("Z", "+00:00")
                    )
                except ValueError:
                    retrieved_at_val = None

            processed_doc = ProcessedFinancialDocument(
                document_id=raw_file.stem,
                source_filename=raw_file.name,
                source_path=str(raw_file),
                file_hash=file_hash,
                document_type=doc_type,
                title=manifest_entry.get("title"),
                source_url=manifest_entry.get("source_url"),
                retrieved_at=retrieved_at_val,
                ingested_at=datetime.now(timezone.utc),
                page_count=len(pages),
                detected_period=detected_period,
                detected_currency=detected_currency,
                detected_unit=detected_unit,
                pages=pages,
                full_text=full_text,
            )

            output_path.write_text(
                processed_doc.model_dump_json(indent=2),
                encoding="utf-8",
            )

            quarter_label = (
                detected_period.fiscal_quarter or detected_period.calendar_quarter
                if detected_period
                else None
            )
            summary.processed += 1
            summary.results.append(
                IngestionFileResult(
                    filename=raw_file.name,
                    status="processed",
                    output_path=str(output_path),
                    detected_quarter=quarter_label,
                    page_count=len(pages),
                )
            )
            logger.info(
                "Ingested financial document",
                extra={
                    "source_filename": raw_file.name,
                    "quarter": quarter_label,
                    "pages": len(pages),
                },
            )
        except DocumentParseError as exc:
            summary.failed += 1
            summary.results.append(
                IngestionFileResult(
                    filename=raw_file.name,
                    status="failed",
                    error=str(exc),
                )
            )
            logger.error(
                "Failed to parse financial document",
                extra={"source_filename": raw_file.name, "error": str(exc)},
            )
        except Exception as exc:
            summary.failed += 1
            summary.results.append(
                IngestionFileResult(
                    filename=raw_file.name,
                    status="failed",
                    error=f"Unexpected ingestion error: {exc}",
                )
            )
            logger.exception(
                "Unexpected error ingesting financial document",
                extra={"source_filename": raw_file.name},
            )

    return summary


def load_processed_documents(processed_dir: Path) -> list[ProcessedFinancialDocument]:
    """Load all valid processed financial documents sorted newest-first."""
    if not processed_dir.exists():
        return []

    documents: list[ProcessedFinancialDocument] = []
    for json_file in sorted(processed_dir.glob("*.json")):
        try:
            doc = ProcessedFinancialDocument.model_validate_json(
                json_file.read_text(encoding="utf-8")
            )
            documents.append(doc)
        except Exception as exc:
            logger.warning(
                "Skipping invalid processed financial document",
                extra={"file": str(json_file), "error": str(exc)},
            )

    documents.sort(
        key=lambda d: (
            d.detected_period.sort_key if d.detected_period else 0,
            d.source_filename,
        ),
        reverse=True,
    )
    return documents
