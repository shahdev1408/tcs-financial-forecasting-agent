"""Unit and pipeline tests for Phase 2 financial ingestion and extraction."""

from pathlib import Path

import pymupdf
import pytest

from app.extraction.ingestion import identify_quarter_period, ingest_financial_reports
from app.extraction.metrics_extractor import (
    extract_metrics_from_document,
    normalize_unit,
)
from app.extraction.parser import DocumentParseError, normalize_text, parse_financial_document
from app.models.financial import (
    ExtractedMetric,
    FinancialExtractionOutput,
    ProcessedFinancialDocument,
)
from app.tools.financial_extractor import FinancialDataExtractorTool
from scripts.ingest_documents import main as ingest_cli_main


def _create_pdf(path: Path, pages: list[str]) -> Path:
    """Create a deterministic multi-page PDF fixture using PyMuPDF."""
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_text((50, 72), page_text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def _create_blank_pdf(path: Path) -> Path:
    """Create a valid PDF with a page containing zero text."""
    doc = pymupdf.open()
    doc.new_page()
    doc.save(path)
    doc.close()
    return path


def test_pdf_text_extraction_preserves_pages_and_normalizes_noise(tmp_path: Path) -> None:
    pdf_path = _create_pdf(
        tmp_path / "sample_q3.pdf",
        pages=[
            "TCS   Q3 FY25   Financial   Report\nRevenue from Operations:  INR  63,973  crore",
            "Page 2 Details\nOperating Margin:   24.5%   -   strong execution",
        ],
    )

    doc_type, pages = parse_financial_document(pdf_path)

    assert doc_type == "pdf"
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "TCS Q3 FY25 Financial Report" in pages[0].text
    assert pages[1].page_number == 2
    assert "24.5% - strong execution" in pages[1].text
    assert normalize_text("24.5%\u2013strong\u00a0execution") == "24.5%-strong execution"


def test_empty_and_invalid_pdf_handling(tmp_path: Path) -> None:
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(DocumentParseError, match="Empty PDF"):
        parse_financial_document(empty_pdf)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not-a-valid-pdf-stream")
    with pytest.raises(DocumentParseError, match="Unable to open PDF"):
        parse_financial_document(corrupt_pdf)

    blank_pdf = _create_blank_pdf(tmp_path / "blank.pdf")
    with pytest.raises(DocumentParseError, match="no extractable text"):
        parse_financial_document(blank_pdf)


def test_quarter_identification_distinguishes_fiscal_and_calendar_periods() -> None:
    fy_period = identify_quarter_period(
        "Consolidated Financial Results for Q3 FY25 (Quarter ended December 31, 2024)"
    )
    assert fy_period is not None
    assert fy_period.period_type == "fiscal"
    assert fy_period.fiscal_quarter == "Q3 FY25"
    assert fy_period.calendar_quarter == "Q4 CY24"
    assert fy_period.period_end_date == "2024-12-31"

    date_only_period = identify_quarter_period(
        "Unaudited results for the quarter ended March 31, 2025"
    )
    assert date_only_period is not None
    assert date_only_period.fiscal_quarter == "Q4 FY25"
    assert date_only_period.calendar_quarter == "Q1 CY25"

    cy_period = identify_quarter_period("Industry benchmark summary for Q4 CY24")
    assert cy_period is not None
    assert cy_period.period_type == "calendar"
    assert cy_period.fiscal_quarter is None
    assert cy_period.calendar_quarter == "Q4 CY24"


def test_unit_normalization() -> None:
    assert normalize_unit("Rs. crores", currency_hint="INR") == "INR crore"
    assert normalize_unit("INR Cr") == "INR crore"
    assert normalize_unit("US$ millions", currency_hint="USD") == "USD million"
    assert normalize_unit("percent", metric_kind="growth") == "%"
    assert normalize_unit("basis points", metric_kind="margin_change") == "bps"
    assert normalize_unit("percentage points", metric_kind="margin_change") == "percentage points"


def test_metric_label_variants_numbers_percentages_and_evidence(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()

    _create_pdf(
        raw_dir / "tcs_q3_fy25.pdf",
        pages=[
            (
                "Tata Consultancy Services - Q3 FY25 Results\n"
                "(Amounts in Rs. crores unless stated otherwise)\n"
                "Other Income: INR 1,240 crore\n"
                "Revenue from Operations: INR 63,973 crore (up 5.6% YoY)\n"
                "Profit Before Tax: INR 16,660 crore\n"
                "Profit for the Period: INR 12,380 crore (+11.9% YoY)\n"
            ),
            (
                "Profitability Highlights\n"
                "EBIT Margin: 24.5%\n"
                "Operating Margin Change: contraction of 50 bps YoY\n"
            ),
        ],
    )

    summary = ingest_financial_reports(raw_dir=raw_dir, processed_dir=processed_dir)
    assert summary.processed == 1
    assert summary.failed == 0

    processed_doc = ProcessedFinancialDocument.model_validate_json(
        (processed_dir / "tcs_q3_fy25.json").read_text(encoding="utf-8")
    )
    report = extract_metrics_from_document(processed_doc)

    rev = report.metrics["total_revenue"]
    assert rev.status == "extracted"
    assert rev.value == 63973.0
    assert rev.unit == "INR crore"
    assert rev.source_document == "tcs_q3_fy25.pdf"
    assert rev.source_page == 1
    assert rev.evidence is not None and "63,973" in rev.evidence

    rev_g = report.metrics["revenue_growth"]
    assert rev_g.status == "extracted"
    assert rev_g.value == 5.6
    assert rev_g.unit == "%"
    assert rev_g.growth_basis == "yoy"

    pat = report.metrics["net_profit"]
    assert pat.status == "extracted"
    assert pat.value == 12380.0
    assert pat.unit == "INR crore"

    pat_g = report.metrics["net_profit_growth"]
    assert pat_g.status == "extracted"
    assert pat_g.value == 11.9
    assert pat_g.growth_basis == "yoy"

    margin = report.metrics["operating_margin"]
    assert margin.status == "extracted"
    assert margin.value == 24.5
    assert margin.unit == "%"
    assert margin.source_page == 2

    margin_chg = report.metrics["operating_margin_change"]
    assert margin_chg.status == "extracted"
    assert margin_chg.value == -50.0
    assert margin_chg.unit == "bps"
    assert margin_chg.growth_basis == "yoy"
    assert margin_chg.source_page == 2


def test_missing_metrics_are_unavailable_and_never_fabricated(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()

    _create_pdf(
        raw_dir / "partial_q1_fy25.pdf",
        pages=[
            "Q1 FY25 Summary\nTotal Revenue: INR 62,613 crore\n"
        ],
    )

    ingest_financial_reports(raw_dir=raw_dir, processed_dir=processed_dir)
    processed_doc = ProcessedFinancialDocument.model_validate_json(
        (processed_dir / "partial_q1_fy25.json").read_text(encoding="utf-8")
    )
    report = extract_metrics_from_document(processed_doc)

    assert report.metrics["total_revenue"].status == "extracted"
    assert report.metrics["total_revenue"].value == 62613.0

    for missing_key in (
        "revenue_growth",
        "net_profit",
        "net_profit_growth",
        "operating_margin",
        "operating_margin_change",
    ):
        metric = report.metrics[missing_key]
        assert metric.status == "unavailable"
        assert metric.value is None
        assert metric.confidence == 0.0
        assert metric.notes
        assert missing_key in report.missing_metrics


def test_ungrounded_llm_extraction_is_rejected(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    _create_pdf(raw_dir / "q2_fy25.pdf", pages=["Q2 FY25 Summary\nTotal Revenue: INR 64,259 crore"])
    ingest_financial_reports(raw_dir=raw_dir, processed_dir=processed_dir)
    processed_doc = ProcessedFinancialDocument.model_validate_json(
        (processed_dir / "q2_fy25.json").read_text(encoding="utf-8")
    )

    class _HallucinatingLLM:
        def extract_metric(
            self, metric_name: str, document: ProcessedFinancialDocument
        ) -> ExtractedMetric | None:
            if metric_name == "net_profit":
                return ExtractedMetric(
                    metric_name="net_profit",
                    status="extracted",
                    value=99999.0,
                    unit="INR crore",
                    period=document.detected_period,
                    source_document=document.source_filename,
                    source_page=1,
                    evidence="Fabricated line not present in document",
                    confidence=0.9,
                    extraction_method="llm_assisted",
                )
            return None

    report = extract_metrics_from_document(
        processed_doc, llm_extractor=_HallucinatingLLM()
    )
    assert report.metrics["net_profit"].status == "unavailable"
    assert report.metrics["net_profit"].value is None
    assert any("Rejected ungrounded LLM extraction" in w for w in report.warnings)


def test_financial_data_extractor_tool_and_idempotent_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()

    _create_pdf(
        raw_dir / "tcs_q2_fy25.pdf",
        pages=[
            "Q2 FY25 Financial Results\n"
            "Revenue from Operations: INR 64,259 crore (up 7.6% YoY)\n"
            "Net Profit: INR 11,909 crore (up 5.0% YoY)\n"
            "Operating Margin: 24.1% (-20 bps YoY)\n"
        ],
    )
    _create_pdf(
        raw_dir / "tcs_q3_fy25.pdf",
        pages=[
            "Q3 FY25 Financial Results\n"
            "Revenue from Operations: INR 63,973 crore (up 5.6% YoY)\n"
            "Net Profit: INR 12,380 crore (up 11.9% YoY)\n"
            "Operating Margin: 24.5% (+40 bps QoQ)\n"
        ],
    )
    (raw_dir / "corrupt_report.pdf").write_bytes(b"corrupt")

    # First CLI run processes 2 valid PDFs and reports 1 failure
    exit_code = ingest_cli_main(
        ["--raw-dir", str(raw_dir), "--processed-dir", str(processed_dir)]
    )
    assert exit_code == 0
    out_first = capsys.readouterr().out
    assert "Documents discovered: 3" in out_first
    assert "Successfully processed: 2" in out_first
    assert "Extraction failures:  1" in out_first

    # Second CLI run skips the 2 unchanged valid PDFs
    ingest_cli_main(
        ["--raw-dir", str(raw_dir), "--processed-dir", str(processed_dir)]
    )
    out_second = capsys.readouterr().out
    assert "Skipped (unchanged):  2" in out_second

    # Verify FinancialDataExtractorTool directly as a LangChain BaseTool
    tool = FinancialDataExtractorTool(processed_dir=processed_dir)
    assert tool.name == "FinancialDataExtractorTool"

    raw_json = tool.invoke({"quarters": 2})
    parsed = FinancialExtractionOutput.model_validate_json(raw_json)
    assert parsed.company == "TCS"
    assert len(parsed.reports) == 2
    assert parsed.reports[0].period is not None
    assert parsed.reports[0].period.fiscal_quarter == "Q3 FY25"
    assert parsed.reports[0].metrics["total_revenue"].value == 63973.0
    assert parsed.reports[1].period is not None
    assert parsed.reports[1].period.fiscal_quarter == "Q2 FY25"

    # Specific quarter selection
    q2_only = tool.extract(quarter_labels=["Q2 FY25"], metrics=["total_revenue", "operating_margin"])
    assert len(q2_only.reports) == 1
    assert q2_only.reports[0].metrics["operating_margin"].value == 24.1


def test_table_layer_extraction_picks_matching_quarter_column() -> None:
    from datetime import datetime, timezone

    from app.models.financial import ProcessedPage

    doc = ProcessedFinancialDocument(
        document_id="table_q3",
        source_filename="table_q3.pdf",
        source_path="data/financial_reports/raw/table_q3.pdf",
        file_hash="abc123",
        document_type="pdf",
        ingested_at=datetime.now(timezone.utc),
        page_count=1,
        detected_period=identify_quarter_period("Results for Q3 FY25"),
        detected_currency="INR",
        detected_unit="INR crore",
        pages=[
            ProcessedPage(
                page_number=1,
                text="Consolidated Results (INR crore)",
                char_count=32,
                tables=[
                    [
                        ["Particulars (INR crore)", "Q2 FY25", "Q3 FY25"],
                        ["Revenue from Operations", "64,259", "63,973"],
                        ["Profit for the Period", "11,909", "12,380"],
                        ["Operating Margin", "24.1%", "24.5%"],
                    ]
                ],
            )
        ],
        full_text="[Page 1]\nConsolidated Results (INR crore)",
    )

    report = extract_metrics_from_document(doc)
    rev = report.metrics["total_revenue"]
    assert rev.extraction_method == "deterministic_table"
    assert rev.value == 63973.0
    assert rev.unit == "INR crore"
    assert report.metrics["net_profit"].value == 12380.0
    assert report.metrics["operating_margin"].value == 24.5
