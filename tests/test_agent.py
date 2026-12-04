"""Unit and end-to-end orchestration tests for Phase 4 ForecastOrchestrator and ForecastService."""

from pathlib import Path
from typing import Any

import pymupdf
import pytest
from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from app.agent.llm_factory import LLMProvider, is_llm_configured
from app.agent.orchestrator import MAX_TOOL_CALLS, ForecastOrchestrator
from app.config.settings import Settings
from app.extraction.ingestion import ingest_financial_reports
from app.models.forecast import ForecastResult
from app.models.requests import ForecastRequest
from app.rag.embeddings import SentenceTransformerEmbeddingProvider
from app.rag.pipeline import TranscriptRAGPipeline
from app.rag.vector_store import LocalFAISSVectorStore
from app.services.forecast_service import ForecastService
from app.tools.financial_extractor import FinancialDataExtractorTool
from app.tools.qualitative_analyzer import QualitativeAnalysisTool


def _create_pdf(path: Path, text: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text, fontsize=11)
    doc.save(path)
    doc.close()


@pytest.fixture(scope="module")
def shared_embedder() -> SentenceTransformerEmbeddingProvider:
    return SentenceTransformerEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def _setup_synthetic_three_quarter_workspace(
    tmp_path: Path, embedder: SentenceTransformerEmbeddingProvider
) -> tuple[Path, TranscriptRAGPipeline, Settings]:
    fin_raw = tmp_path / "fin_raw"
    fin_proc = tmp_path / "fin_proc"
    call_raw = tmp_path / "call_raw"
    call_proc = tmp_path / "call_proc"
    vs_dir = tmp_path / "vs"
    fin_raw.mkdir()
    call_raw.mkdir()

    _create_pdf(
        fin_raw / "tcs_q1_fy27.pdf",
        "TCS Q1 FY27 Financial Report\n"
        "Revenue from Operations: INR 62,613 crore (up 5.4% YoY)\n"
        "Net Profit: INR 12,040 crore (up 8.7% YoY)\n"
        "Operating Margin: 24.7% (+150 bps YoY)\n",
    )
    _create_pdf(
        fin_raw / "tcs_q2_fy27.pdf",
        "TCS Q2 FY27 Financial Report\n"
        "Revenue from Operations: INR 64,259 crore (up 7.6% YoY)\n"
        "Net Profit: INR 11,909 crore (up 5.0% YoY)\n"
        "Operating Margin: 24.1% (-20 bps YoY)\n",
    )
    _create_pdf(
        fin_raw / "tcs_q3_fy27.pdf",
        "TCS Q3 FY27 Financial Report\n"
        "Revenue from Operations: INR 65,120 crore (up 6.2% YoY)\n"
        "Net Profit: INR 12,510 crore (up 9.4% YoY)\n"
        "Operating Margin: 24.6% (+50 bps QoQ)\n",
    )
    ingest_financial_reports(raw_dir=fin_raw, processed_dir=fin_proc)

    (call_raw / "tcs_q1_fy27.txt").write_text(
        "TCS Q1 FY27 Earnings Call\nDate: 2026-07-10\n\n"
        "CEO:\nManagement expects AI-related demand to remain strong with healthy large deal wins.\n\n"
        "CFO:\nOperating margins should remain broadly stable despite macro uncertainty.\n",
        encoding="utf-8",
    )
    (call_raw / "tcs_q2_fy27.txt").write_text(
        "TCS Q2 FY27 Earnings Call\nDate: 2026-10-10\n\n"
        "CEO:\nManagement again highlights strong AI transformation demand and improving North America pipeline.\n\n"
        "CFO:\nClient caution on discretionary spend and pricing pressure persist in parts of Europe.\n",
        encoding="utf-8",
    )
    (call_raw / "tcs_q3_fy27.txt").write_text(
        "TCS Q3 FY27 Earnings Call\nDate: 2027-01-12\n\n"
        "CEO:\nManagement says AI-led opportunities continue to expand and bookings will likely grow next quarter.\n\n"
        "CFO:\nMargins are expected to remain resilient in the coming quarter.\n",
        encoding="utf-8",
    )

    settings = Settings(
        llm_provider="none",
        llm_api_key="",
        financial_reports_raw_dir=fin_raw,
        financial_reports_processed_dir=fin_proc,
        earnings_calls_raw_dir=call_raw,
        earnings_calls_processed_dir=call_proc,
        vector_store_dir=vs_dir,
    )
    store = LocalFAISSVectorStore(
        embedding_provider=embedder,
        store_dir=vs_dir,
        collection_name=settings.vector_collection_name,
    )
    pipeline = TranscriptRAGPipeline(
        embedding_provider=embedder,
        vector_store=store,
        settings=settings,
    )
    pipeline.ingest_and_index(raw_dir=call_raw, processed_dir=call_proc, rebuild=True)
    return fin_proc, pipeline, settings


def test_request_validation() -> None:
    valid = ForecastRequest(
        company="TCS",
        quarters=["Q1 FY27", "Q2 FY27", "Q3 FY27"],
        forecast_period="Q4 FY27",
        include_qualitative=True,
        analysis_focus=["revenue", "margin", "management_outlook", "risks", "opportunities"],
    )
    assert valid.company == "TCS"

    with pytest.raises(ValidationError):
        ForecastRequest(company="", quarters=3, forecast_period="Q4 FY27")

    with pytest.raises(ValidationError):
        ForecastRequest(company="UNKNOWN_CORP", quarters=3, forecast_period="Q4 FY27")

    with pytest.raises(ValidationError):
        ForecastRequest(company="TCS", quarters=[], forecast_period="Q4 FY27")

    with pytest.raises(ValidationError):
        ForecastRequest(
            company="TCS",
            quarters=3,
            forecast_period="Q4 FY27",
            analysis_focus=["invalid_focus_metric"],  # type: ignore[list-item]
        )


def test_llm_provider_none_disables_llm() -> None:
    cfg = Settings(llm_provider="none", llm_api_key="some-key")
    assert is_llm_configured(cfg) is False


def test_orchestrator_end_to_end_deterministic_and_evidence_separation(
    tmp_path: Path, shared_embedder: SentenceTransformerEmbeddingProvider
) -> None:
    fin_proc, pipeline, settings = _setup_synthetic_three_quarter_workspace(
        tmp_path, shared_embedder
    )
    fin_tool = FinancialDataExtractorTool(processed_dir=fin_proc)
    qual_tool = QualitativeAnalysisTool(rag_pipeline=pipeline, settings=settings)

    orchestrator = ForecastOrchestrator(
        financial_tool=fin_tool,
        qualitative_tool=qual_tool,
        settings=settings,
    )
    service = ForecastService(orchestrator=orchestrator)

    request = ForecastRequest(
        company="TCS",
        quarters=["Q1 FY27", "Q2 FY27", "Q3 FY27"],
        forecast_period="Q4 FY27",
        include_qualitative=True,
        analysis_focus=[
            "revenue",
            "margin",
            "management_outlook",
            "risks",
            "opportunities",
        ],
    )
    result = service.generate_forecast(request)

    # Validate Pydantic serialization round-trip
    parsed = ForecastResult.model_validate_json(result.model_dump_json())
    assert parsed.status == "completed"
    assert parsed.company == "TCS"
    assert parsed.forecast_period == "Q4 FY27"
    assert parsed.analysis_period.quarters == ["Q1 FY27", "Q2 FY27", "Q3 FY27"]

    # Tool orchestration checks
    tool_names = [tc["tool"] for tc in parsed.tool_calls]
    assert "FinancialDataExtractorTool" in tool_names
    assert "QualitativeAnalysisTool" in tool_names
    executed_count = sum(1 for tc in parsed.tool_calls if tc["status"] == "completed")
    assert executed_count <= MAX_TOOL_CALLS

    # Historical vs management outlook vs agent forecast separation
    assert len(parsed.financial_trends) == 3
    rev_trend = next(t for t in parsed.financial_trends if t.metric == "revenue")
    assert rev_trend.trend == "improving"
    assert any(ev.source_document == "tcs_q3_fy27.pdf" and ev.source_page == 1 for ev in rev_trend.evidence)
    assert all(ev.evidence_origin == "historical_financial" for ev in rev_trend.evidence)

    assert parsed.management_outlook.sentiment in {"cautiously_optimistic", "optimistic", "mixed"}
    assert len(parsed.management_outlook.evidence) >= 1
    assert any("AI" in t for t in parsed.management_outlook.recurring_themes)

    assert parsed.forecast.outlook in {"positive", "moderately_positive"}
    assert 0.0 < parsed.forecast.confidence <= 0.92
    assert len(parsed.reasoning_summary) >= 2
    assert len(parsed.risks) >= 1
    assert len(parsed.opportunities) >= 1


def test_orchestrator_skips_qualitative_when_disabled(
    tmp_path: Path, shared_embedder: SentenceTransformerEmbeddingProvider
) -> None:
    fin_proc, pipeline, settings = _setup_synthetic_three_quarter_workspace(
        tmp_path, shared_embedder
    )
    orchestrator = ForecastOrchestrator(
        financial_tool=FinancialDataExtractorTool(processed_dir=fin_proc),
        qualitative_tool=QualitativeAnalysisTool(rag_pipeline=pipeline, settings=settings),
        settings=settings,
    )
    result = orchestrator.run(
        ForecastRequest(
            company="TCS",
            quarters=["Q1 FY27", "Q2 FY27"],
            forecast_period="Q3 FY27",
            include_qualitative=False,
            analysis_focus=["revenue", "margin"],
        )
    )
    tool_names = [tc["tool"] for tc in result.tool_calls]
    assert tool_names == ["FinancialDataExtractorTool"]
    assert result.management_outlook.sentiment == "insufficient_evidence"
    assert result.status == "completed"


def test_orchestrator_deduplicates_identical_calls_and_enforces_budget(
    tmp_path: Path, shared_embedder: SentenceTransformerEmbeddingProvider
) -> None:
    fin_proc, pipeline, settings = _setup_synthetic_three_quarter_workspace(
        tmp_path, shared_embedder
    )

    class _CountingQualTool(QualitativeAnalysisTool):
        call_count: int = 0

        def _run(self, *args: Any, **kwargs: Any) -> str:
            self.call_count += 1
            return super()._run(*args, **kwargs)

    counting_qual = _CountingQualTool(rag_pipeline=pipeline, settings=settings)

    # 'management_outlook' and 'themes' share the same planned query; orchestrator deduplicates.
    # Also test max_tool_calls=2 budget enforcement (1 financial + 1 qualitative).
    orchestrator = ForecastOrchestrator(
        financial_tool=FinancialDataExtractorTool(processed_dir=fin_proc),
        qualitative_tool=counting_qual,
        settings=settings,
        max_tool_calls=2,
    )
    result = orchestrator.run(
        ForecastRequest(
            company="TCS",
            quarters=["Q1 FY27", "Q2 FY27", "Q3 FY27"],
            forecast_period="Q4 FY27",
            include_qualitative=True,
            analysis_focus=["revenue", "margin", "risks", "opportunities"],
        )
    )
    assert counting_qual.call_count == 1
    assert any(tc["status"] == "skipped" for tc in result.tool_calls)
    assert any("budget" in w.lower() for w in result.warnings)


def test_orchestrator_caches_duplicate_tool_invocations(
    tmp_path: Path, shared_embedder: SentenceTransformerEmbeddingProvider
) -> None:
    fin_proc, pipeline, settings = _setup_synthetic_three_quarter_workspace(
        tmp_path, shared_embedder
    )
    orchestrator = ForecastOrchestrator(
        financial_tool=FinancialDataExtractorTool(processed_dir=fin_proc),
        qualitative_tool=QualitativeAnalysisTool(rag_pipeline=pipeline, settings=settings),
        settings=settings,
    )
    from app.agent.state import AgentState

    state = AgentState(
        request=ForecastRequest(company="TCS", quarters=2, forecast_period="Q4 FY27")
    )
    cache: dict[str, Any] = {}
    cnt = orchestrator._execute_financial_tool(state, cache, 0)
    cnt2 = orchestrator._execute_financial_tool(state, cache, cnt)
    assert cnt == 1
    assert cnt2 == 1
    assert state.tool_calls[0].status == "completed"
    assert state.tool_calls[1].status == "cached"


def test_orchestrator_handles_tool_failure_gracefully(
    tmp_path: Path, shared_embedder: SentenceTransformerEmbeddingProvider
) -> None:
    _, pipeline, settings = _setup_synthetic_three_quarter_workspace(
        tmp_path, shared_embedder
    )

    class _FailingFinancialTool(FinancialDataExtractorTool):
        def _run(self, *args: Any, **kwargs: Any) -> str:
            raise RuntimeError("Simulated PDF store outage")

    orchestrator = ForecastOrchestrator(
        financial_tool=_FailingFinancialTool(processed_dir=tmp_path / "missing"),
        qualitative_tool=QualitativeAnalysisTool(rag_pipeline=pipeline, settings=settings),
        settings=settings,
    )
    result = orchestrator.run(
        ForecastRequest(
            company="TCS",
            quarters=["Q1 FY27", "Q2 FY27", "Q3 FY27"],
            forecast_period="Q4 FY27",
            include_qualitative=True,
            analysis_focus=["management_outlook", "risks"],
        )
    )
    assert result.status == "partial"
    assert any(
        tc["tool"] == "FinancialDataExtractorTool" and tc["status"] == "failed"
        for tc in result.tool_calls
    )
    assert any("FinancialDataExtractorTool failed" in w for w in result.warnings)
    assert len(result.risks) >= 1


def test_orchestrator_returns_insufficient_evidence_when_no_data_exists(
    tmp_path: Path, shared_embedder: SentenceTransformerEmbeddingProvider
) -> None:
    empty_fin_proc = tmp_path / "empty_fin"
    empty_fin_proc.mkdir()
    empty_vs = LocalFAISSVectorStore(
        embedding_provider=shared_embedder,
        store_dir=tmp_path / "empty_vs",
        collection_name="empty",
    )
    cfg = Settings(llm_provider="none", llm_api_key="")
    empty_pipe = TranscriptRAGPipeline(
        embedding_provider=shared_embedder,
        vector_store=empty_vs,
        settings=cfg,
    )

    orchestrator = ForecastOrchestrator(
        financial_tool=FinancialDataExtractorTool(processed_dir=empty_fin_proc),
        qualitative_tool=QualitativeAnalysisTool(rag_pipeline=empty_pipe, settings=cfg),
        settings=cfg,
    )
    result = orchestrator.run(
        ForecastRequest(company="TCS", quarters=3, forecast_period="Q4 FY27")
    )
    assert result.status == "insufficient_evidence"
    assert result.forecast.outlook == "insufficient_evidence"
    assert result.forecast.confidence == 0.0


def test_confidence_guardrail_caps_overconfident_llm_output(
    tmp_path: Path, shared_embedder: SentenceTransformerEmbeddingProvider
) -> None:
    # Only 1 partial financial report + no qualitative data -> calibrated cap is low
    fin_raw = tmp_path / "fin_raw"
    fin_proc = tmp_path / "fin_proc"
    fin_raw.mkdir()
    _create_pdf(
        fin_raw / "tcs_q1_fy27.pdf",
        "TCS Q1 FY27 Summary\nTotal Revenue: INR 62,613 crore\n",
    )
    ingest_financial_reports(raw_dir=fin_raw, processed_dir=fin_proc)

    class _OverconfidentLLM(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "mock"

        @property
        def model_name(self) -> str:
            return "mock"

        def invoke_structured(
            self, messages: list[BaseMessage], output_schema: type[ForecastResult]
        ) -> ForecastResult:
            from app.models.forecast import (
                AnalysisPeriod,
                ForecastOutlook,
                ManagementOutlookSection,
            )

            return output_schema(
                status="completed",
                company="TCS",
                analysis_period=AnalysisPeriod(quarters=["Q1 FY27"]),
                forecast_period="Q2 FY27",
                financial_trends=[],
                management_outlook=ManagementOutlookSection(
                    summary="Mock",
                    sentiment="insufficient_evidence",
                    confidence=0.0,
                ),
                forecast=ForecastOutlook(
                    outlook="positive",
                    summary="Mock overconfident summary",
                    confidence=0.99,
                ),
            )

    empty_vs = LocalFAISSVectorStore(
        embedding_provider=shared_embedder,
        store_dir=tmp_path / "empty_vs",
        collection_name="empty",
    )
    cfg = Settings(llm_provider="none", llm_api_key="")
    orchestrator = ForecastOrchestrator(
        financial_tool=FinancialDataExtractorTool(processed_dir=fin_proc),
        qualitative_tool=QualitativeAnalysisTool(
            rag_pipeline=TranscriptRAGPipeline(
                embedding_provider=shared_embedder,
                vector_store=empty_vs,
                settings=cfg,
            ),
            settings=cfg,
        ),
        llm_provider=_OverconfidentLLM(),
        settings=cfg,
    )
    result = orchestrator.run(
        ForecastRequest(
            company="TCS",
            quarters=["Q1 FY27"],
            forecast_period="Q2 FY27",
            include_qualitative=False,
        )
    )
    assert result.forecast.confidence <= 0.4
    assert any("Fewer than 2 quarters" in w for w in result.warnings)


def test_financial_trends_do_not_propagate_prior_quarter_growth_or_mislabel_basis(
    tmp_path: Path, shared_embedder: SentenceTransformerEmbeddingProvider
) -> None:
    fin_raw = tmp_path / "fin_raw"
    fin_proc = tmp_path / "fin_proc"
    fin_raw.mkdir()

    # Pattern mirrors real Q4 FY26 -> Q1 FY27 -> Q2 FY27 disclosures:
    # - Q4 FY26 reports margin +10 bps QoQ, Revenue +5.4% QoQ, no net profit growth
    # - Q1 FY27 reports Revenue +13.9% YoY, Net Income +8.5% YoY, no margin change
    # - Q2 FY27 reports Revenue +11.2% YoY, Net Profit without growth %, Margin 24.0% without bps change
    _create_pdf(
        fin_raw / "tcs_q4_fy26.pdf",
        "TCS Q4 FY26 Financial Results\n"
        "Revenue from Operations: INR 70,698 crore, +5.4% QoQ\n"
        "Net Profit: INR 13,718 crore\n"
        "Operating Margin: 25.3%, +10 basis points QoQ\n",
    )
    _create_pdf(
        fin_raw / "tcs_q1_fy27.pdf",
        "TCS Q1 FY27 Financial Results\n"
        "Revenue from Operations: INR 72,275 crore, +13.9% YoY\n"
        "Net Income: INR 13,849 crore, +8.5% YoY\n"
        "Operating Margin: 24.0%\n",
    )
    _create_pdf(
        fin_raw / "tcs_q2_fy27.pdf",
        "TCS Q2 FY27 Financial Results\n"
        "Revenue from Operations: INR 73,188 crore, +11.2% YoY\n"
        "Net Profit: INR 13,884 crore\n"
        "Operating Margin: 24.0%\n",
    )
    ingest_financial_reports(raw_dir=fin_raw, processed_dir=fin_proc)

    empty_vs = LocalFAISSVectorStore(
        embedding_provider=shared_embedder,
        store_dir=tmp_path / "empty_vs",
        collection_name="empty",
    )
    cfg = Settings(
        llm_provider="none",
        llm_api_key="",
        financial_reports_raw_dir=fin_raw,
        financial_reports_processed_dir=fin_proc,
    )
    orchestrator = ForecastOrchestrator(
        financial_tool=FinancialDataExtractorTool(processed_dir=fin_proc),
        qualitative_tool=QualitativeAnalysisTool(
            rag_pipeline=TranscriptRAGPipeline(
                embedding_provider=shared_embedder,
                vector_store=empty_vs,
                settings=cfg,
            ),
            settings=cfg,
        ),
        settings=cfg,
    )
    result = orchestrator.run(
        ForecastRequest(
            company="TCS",
            quarters=["Q4 FY26", "Q1 FY27", "Q2 FY27"],
            forecast_period="upcoming_quarter",
            include_qualitative=False,
            analysis_focus=["revenue", "margin", "profit"],
        )
    )

    by_metric = {t.metric: t for t in result.financial_trends}
    assert "Latest reported change/growth (YOY in Q2 FY27): +11.20 %." in by_metric["revenue"].summary

    np_trend = by_metric["net_profit"]
    assert "8.50" not in np_trend.summary
    assert "Latest-quarter (Q2 FY27) net profit growth: unavailable in source report." in np_trend.summary

    om_trend = by_metric["operating_margin"]
    assert om_trend.trend == "declining"
    assert "10.00 bps" not in om_trend.summary
    assert "Latest-quarter (Q2 FY27) operating margin change: unavailable in source report." in om_trend.summary

    assert any("net_profit_growth" in w and "Q2 FY27" in w for w in result.warnings)
    assert any("operating_margin_change" in w and "Q2 FY27" in w for w in result.warnings)


def test_financial_trends_treat_unknown_growth_basis_as_unavailable(
    tmp_path: Path, shared_embedder: SentenceTransformerEmbeddingProvider
) -> None:
    fin_raw = tmp_path / "fin_raw"
    fin_proc = tmp_path / "fin_proc"
    fin_raw.mkdir()

    _create_pdf(
        fin_raw / "tcs_q2_fy27.pdf",
        "TCS Q2 FY27 Financial Results\n"
        "Revenue from Operations: INR 73,188 crore (up 7.5%)\n"
        "Net Profit: INR 13,884 crore\n"
        "Operating Margin: 24.0%\n",
    )
    ingest_financial_reports(raw_dir=fin_raw, processed_dir=fin_proc)

    empty_vs = LocalFAISSVectorStore(
        embedding_provider=shared_embedder,
        store_dir=tmp_path / "empty_vs",
        collection_name="empty",
    )
    cfg = Settings(
        llm_provider="none",
        llm_api_key="",
        financial_reports_raw_dir=fin_raw,
        financial_reports_processed_dir=fin_proc,
    )
    orchestrator = ForecastOrchestrator(
        financial_tool=FinancialDataExtractorTool(processed_dir=fin_proc),
        qualitative_tool=QualitativeAnalysisTool(
            rag_pipeline=TranscriptRAGPipeline(
                embedding_provider=shared_embedder,
                vector_store=empty_vs,
                settings=cfg,
            ),
            settings=cfg,
        ),
        settings=cfg,
    )
    result = orchestrator.run(
        ForecastRequest(
            company="TCS",
            quarters=["Q2 FY27"],
            forecast_period="Q3 FY27",
            include_qualitative=False,
        )
    )
    rev_trend = next(t for t in result.financial_trends if t.metric == "revenue")
    assert "(YOY)" not in rev_trend.summary
    assert "(QOQ)" not in rev_trend.summary
    assert "unavailable" in rev_trend.summary.lower()
    assert any("revenue_growth" in w and "basis" in w.lower() for w in result.warnings)


def test_provenance_traceability_retained_on_forecast_result(
    tmp_path: Path, shared_embedder: SentenceTransformerEmbeddingProvider
) -> None:
    fin_proc, pipeline, settings = _setup_synthetic_three_quarter_workspace(
        tmp_path, shared_embedder
    )
    orchestrator = ForecastOrchestrator(
        financial_tool=FinancialDataExtractorTool(processed_dir=fin_proc),
        qualitative_tool=QualitativeAnalysisTool(rag_pipeline=pipeline, settings=settings),
        settings=settings,
    )
    result = orchestrator.run(
        ForecastRequest(
            company="TCS",
            quarters=["Q1 FY27", "Q2 FY27", "Q3 FY27"],
            forecast_period="Q4 FY27",
            include_qualitative=True,
        )
    )
    assert len(result.source_documents) >= 3
    assert all(doc.sha256 for doc in result.source_documents)
    rev_refs = next(t for t in result.financial_trends if t.metric == "revenue").evidence
    assert all(ref.sha256 for ref in rev_refs)
    assert any(ref.chunk_id for ref in result.management_outlook.evidence)
