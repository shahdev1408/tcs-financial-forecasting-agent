"""Offline tests for Phase 7 TCS source metadata, downloader, and real-layout smoke flow."""

from pathlib import Path

import httpx2
import pymupdf

from app.agent.orchestrator import ForecastOrchestrator
from app.config.settings import Settings
from app.extraction.ingestion import ingest_financial_reports, load_processed_documents
from app.extraction.metrics_extractor import extract_metrics_from_document
from app.models.forecast import ForecastResult
from app.models.requests import ForecastRequest
from app.rag.pipeline import TranscriptRAGPipeline
from app.rag.vector_store import LocalFAISSVectorStore
from app.services.forecast_service import ForecastService
from app.sources.document_downloader import DocumentDownloader, load_sources_manifest
from app.sources.tcs_sources import (
    TCS_DOCUMENT_SOURCES,
    DocumentSourceSpec,
    get_tcs_document_sources,
)
from app.tools.financial_extractor import FinancialDataExtractorTool
from app.tools.qualitative_analyzer import QualitativeAnalysisTool
from tests.test_api_forecast import _DeterministicTestEmbeddingProvider


def _pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_tcs_source_definitions_are_valid() -> None:
    assert len(TCS_DOCUMENT_SOURCES) == 6
    fin = get_tcs_document_sources(document_type="financial_report")
    calls = get_tcs_document_sources(document_type="earnings_call_transcript")
    assert len(fin) == 3
    assert len(calls) == 3

    quarters = {s.quarter for s in TCS_DOCUMENT_SOURCES}
    assert quarters == {"Q4 FY26", "Q1 FY27", "Q2 FY27"}
    filenames = [s.local_filename for s in TCS_DOCUMENT_SOURCES]
    assert len(filenames) == len(set(filenames))
    assert all(s.source_url.startswith("https://www.tcs.com/") for s in TCS_DOCUMENT_SOURCES)


def test_downloader_success_dedup_and_checksum_update(tmp_path: Path) -> None:
    payload_v1 = _pdf_bytes("TCS Q2 FY27 Report v1")
    payload_v2 = _pdf_bytes("TCS Q2 FY27 Report v2 updated")
    current_payload = {"bytes": payload_v1}

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=current_payload["bytes"],
        )

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    downloader = DocumentDownloader(http_client=client, max_retries=1)
    spec = DocumentSourceSpec(
        quarter="Q2 FY27",
        document_type="financial_report",
        title="TCS Q2 FY27 Report",
        source_url="https://www.tcs.com/mock/q2.pdf",
        local_filename="tcs_q2.pdf",
        period_ended="2026-09-30",
    )

    fin_raw = tmp_path / "fin_raw"
    call_raw = tmp_path / "call_raw"
    manifest_path = tmp_path / "sources_manifest.json"

    # 1. Initial download
    s1 = downloader.download_all([spec], fin_raw, call_raw, manifest_path)
    assert s1.downloaded == 1
    assert s1.failed == 0
    assert (fin_raw / "tcs_q2.pdf").read_bytes() == payload_v1
    manifest = load_sources_manifest(manifest_path)
    assert "tcs_q2.pdf" in manifest
    assert manifest["tcs_q2.pdf"].source_url == spec.source_url

    # 2. Second run skips unchanged file
    s2 = downloader.download_all([spec], fin_raw, call_raw, manifest_path)
    assert s2.skipped_unchanged == 1
    assert s2.downloaded == 0

    # 3. Force re-fetch with changed upstream bytes updates file & checksum
    current_payload["bytes"] = payload_v2
    s3 = downloader.download_all([spec], fin_raw, call_raw, manifest_path, force=True)
    assert s3.updated == 1
    assert (fin_raw / "tcs_q2.pdf").read_bytes() == payload_v2
    assert load_sources_manifest(manifest_path)["tcs_q2.pdf"].sha256 != manifest["tcs_q2.pdf"].sha256


def test_downloader_handles_timeout_http_errors_and_invalid_payloads(tmp_path: Path) -> None:
    specs = [
        DocumentSourceSpec(
            quarter="Q1 FY27",
            document_type="financial_report",
            title="Timeout Doc",
            source_url="https://www.tcs.com/timeout.pdf",
            local_filename="timeout.pdf",
            period_ended="2026-06-30",
        ),
        DocumentSourceSpec(
            quarter="Q1 FY27",
            document_type="financial_report",
            title="404 Doc",
            source_url="https://www.tcs.com/missing.pdf",
            local_filename="missing.pdf",
            period_ended="2026-06-30",
        ),
        DocumentSourceSpec(
            quarter="Q1 FY27",
            document_type="financial_report",
            title="403 Doc",
            source_url="https://www.tcs.com/forbidden.pdf",
            local_filename="forbidden.pdf",
            period_ended="2026-06-30",
        ),
        DocumentSourceSpec(
            quarter="Q1 FY27",
            document_type="financial_report",
            title="HTML Error Page",
            source_url="https://www.tcs.com/html.pdf",
            local_filename="html.pdf",
            period_ended="2026-06-30",
        ),
        DocumentSourceSpec(
            quarter="Q1 FY27",
            document_type="financial_report",
            title="Empty Body",
            source_url="https://www.tcs.com/empty.pdf",
            local_filename="empty.pdf",
            period_ended="2026-06-30",
        ),
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if "timeout" in path:
            raise httpx2.ReadTimeout("Simulated timeout")
        if "missing" in path:
            return httpx2.Response(404, text="Not Found")
        if "forbidden" in path:
            return httpx2.Response(403, text="Forbidden")
        if "html" in path:
            return httpx2.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<html><body>Blocked</body></html>",
            )
        return httpx2.Response(200, headers={"content-type": "application/pdf"}, content=b"")

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    downloader = DocumentDownloader(http_client=client, max_retries=1)
    summary = downloader.download_all(
        specs,
        tmp_path / "fin_raw",
        tmp_path / "call_raw",
        tmp_path / "sources_manifest.json",
    )
    assert summary.discovered == 5
    assert summary.failed == 5
    assert summary.downloaded == 0
    assert not (tmp_path / "fin_raw" / "html.pdf").exists()
    assert not (tmp_path / "fin_raw" / "empty.pdf").exists()
    errors = {r.local_filename: r.error or "" for r in summary.results}
    assert "ReadTimeout" in errors["timeout.pdf"]
    assert "HTTP 404" in errors["missing.pdf"]
    assert "HTTP 403" in errors["forbidden.pdf"]
    assert "Expected PDF" in errors["html.pdf"]
    assert "Empty response" in errors["empty.pdf"]


def test_real_tcs_layout_smoke_pipeline_offline(tmp_path: Path) -> None:
    """Smoke-test real TCS Press Release phrasing & transcript pipeline offline."""
    fin_raw = tmp_path / "data" / "financial_reports" / "raw"
    fin_proc = tmp_path / "data" / "financial_reports" / "processed"
    call_raw = tmp_path / "data" / "earnings_calls" / "raw"
    call_proc = tmp_path / "data" / "earnings_calls" / "processed"
    vs_dir = tmp_path / "data" / "vector_store"
    manifest_path = tmp_path / "data" / "sources_manifest.json"

    fixtures: dict[str, bytes] = {
        "tcs_q4_fy26_press_release_inr.pdf": _pdf_bytes(
            "Ind-AS & IFRS\n"
            "MUMBAI, April 9, 2026: Tata Consultancy Services reported its consolidated financial results "
            "for the quarter and full year ending March 31, 2026.\n"
            "4QFY26 Revenue INR 70,698 crore, Growth +5.4% QoQ; +1.2% QoQ in CC\n"
            "FY 26 Revenue INR 267,021 crore, Growth +4.6% YoY\n"
            "Annualized AI Revenue crosses US$ 2.3 billion in Q4FY26\n"
            "FY26 Operating Margin* at 25%; up 70 basis points YoY\n"
            "Operating Margin: 25.3%, +10 basis points QoQ*\n"
            "Profit for the Period: INR 13,718 crore\n"
        ),
        "tcs_q2_fy27_press_release_inr.pdf": _pdf_bytes(
            "Ind-AS & IFRS\n"
            "MUMBAI, October 8, 2026: Tata Consultancy Services reported its consolidated financial results "
            "for the quarter ending September 30, 2026.\n"
            "Q2 Revenue at INR 73,188 crore; Growth +1.3% QoQ, +11.2% YoY in INR\n"
            "Annualized AI Revenue at US$ 3.1 billion in Q2FY27\n"
            "Operating Margin at 24.0%\n"
            "Net Profit at INR 13,884 crore | Net Margin at 19.0%\n"
        ),
        "tcs_q4_fy26_transcript.pdf": _pdf_bytes(
            "Tata Consultancy Services Limited\nTranscript for Earnings Conference Call\nApril 09, 2026\n"
            "K Krithivasan:\n"
            "AI-led transformation demand and deal opportunities continue to accelerate while macro-economic uncertainty remains a risk.\n"
            "Samir Seksaria:\n"
            "Operating margins expanded sequentially and we expect disciplined cost execution and demand growth.\n"
        ),
        "tcs_q2_fy27_transcript.pdf": _pdf_bytes(
            "Tata Consultancy Services Limited\nTranscript for Earnings Conference Call\nOctober 08, 2026\n"
            "K Krithivasan:\n"
            "Annualized AI revenue crossed $3.1 billion and we expect broad-based deal pipeline opportunities and demand growth.\n"
            "Samir Seksaria:\n"
            "Defending operating margins amid talent and pricing pressure risks remains an important focus.\n"
        ),
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        for fname, content in fixtures.items():
            if fname in request.url.path:
                return httpx2.Response(
                    200,
                    headers={"content-type": "application/pdf"},
                    content=content,
                )
        return httpx2.Response(404)

    mock_specs = [
        DocumentSourceSpec(
            quarter="Q4 FY26",
            document_type="financial_report",
            title="Q4 FY26 PR",
            source_url="https://www.tcs.com/mock/tcs_q4_fy26_press_release_inr.pdf",
            local_filename="tcs_q4_fy26_press_release_inr.pdf",
            period_ended="2026-03-31",
        ),
        DocumentSourceSpec(
            quarter="Q2 FY27",
            document_type="financial_report",
            title="Q2 FY27 PR",
            source_url="https://www.tcs.com/mock/tcs_q2_fy27_press_release_inr.pdf",
            local_filename="tcs_q2_fy27_press_release_inr.pdf",
            period_ended="2026-09-30",
        ),
        DocumentSourceSpec(
            quarter="Q4 FY26",
            document_type="earnings_call_transcript",
            title="Q4 FY26 Transcript",
            source_url="https://www.tcs.com/mock/tcs_q4_fy26_transcript.pdf",
            local_filename="tcs_q4_fy26_transcript.pdf",
            period_ended="2026-03-31",
        ),
        DocumentSourceSpec(
            quarter="Q2 FY27",
            document_type="earnings_call_transcript",
            title="Q2 FY27 Transcript",
            source_url="https://www.tcs.com/mock/tcs_q2_fy27_transcript.pdf",
            local_filename="tcs_q2_fy27_transcript.pdf",
            period_ended="2026-09-30",
        ),
    ]

    downloader = DocumentDownloader(
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=1,
    )
    dl_summary = downloader.download_all(mock_specs, fin_raw, call_raw, manifest_path)
    assert dl_summary.downloaded == 4

    ing_summary = ingest_financial_reports(fin_raw, fin_proc)
    assert ing_summary.processed == 2
    docs = load_processed_documents(fin_proc)
    q4_doc = next(d for d in docs if d.detected_period and d.detected_period.fiscal_quarter == "Q4 FY26")
    assert q4_doc.source_url == "https://www.tcs.com/mock/tcs_q4_fy26_press_release_inr.pdf"
    q4_report = extract_metrics_from_document(q4_doc)
    assert q4_report.metrics["total_revenue"].value == 70698.0
    assert q4_report.metrics["operating_margin"].value == 25.3
    assert q4_report.metrics["operating_margin_change"].value == 10.0

    q2_doc = next(d for d in docs if d.detected_period and d.detected_period.fiscal_quarter == "Q2 FY27")
    q2_report = extract_metrics_from_document(q2_doc)
    assert q2_report.metrics["total_revenue"].value == 73188.0
    assert q2_report.metrics["net_profit"].value == 13884.0
    assert q2_report.metrics["operating_margin"].value == 24.0

    cfg = Settings(
        llm_provider="none",
        llm_api_key="",
        financial_reports_raw_dir=fin_raw,
        financial_reports_processed_dir=fin_proc,
        earnings_calls_raw_dir=call_raw,
        earnings_calls_processed_dir=call_proc,
        vector_store_dir=vs_dir,
    )
    emb = _DeterministicTestEmbeddingProvider()
    vs = LocalFAISSVectorStore(emb, vs_dir, cfg.vector_collection_name)
    pipe = TranscriptRAGPipeline(emb, vs, settings=cfg)
    rag_summary = pipe.ingest_and_index(call_raw, call_proc, rebuild=True)
    assert rag_summary.documents_processed == 2

    svc = ForecastService(
        ForecastOrchestrator(
            financial_tool=FinancialDataExtractorTool(processed_dir=fin_proc),
            qualitative_tool=QualitativeAnalysisTool(rag_pipeline=pipe, settings=cfg),
            settings=cfg,
        )
    )
    forecast = svc.generate_forecast(
        ForecastRequest(
            company="TCS",
            quarters=["Q4 FY26", "Q2 FY27"],
            forecast_period="upcoming_quarter",
        )
    )
    ForecastResult.model_validate(forecast.model_dump())
    assert forecast.status == "completed"
