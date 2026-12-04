"""Unit and integration tests for Phase 3 transcript ingestion, RAG, and QualitativeAnalysisTool."""

from pathlib import Path

import numpy as np
import pymupdf
import pytest
from langchain_core.messages import BaseMessage

from app.agent.llm_factory import LLMProvider
from app.models.qualitative import (
    ProcessedTranscript,
    QualitativeAnalysisOutput,
    QualitativeFinding,
    SentimentAssessment,
    TranscriptMetadata,
    TranscriptPage,
)
from app.rag.chunker import TranscriptChunker, estimate_tokens
from app.rag.embeddings import SentenceTransformerEmbeddingProvider
from app.rag.pipeline import (
    TranscriptParseError,
    TranscriptRAGPipeline,
    parse_transcript_file,
)
from app.rag.vector_store import LocalFAISSVectorStore
from app.tools.qualitative_analyzer import QualitativeAnalysisTool
from scripts.ingest_earnings_calls import main as ingest_calls_cli_main


def _create_transcript_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_text((50, 72), page_text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def _sample_three_quarter_transcripts(raw_dir: Path) -> None:
    (raw_dir / "tcs_q1_fy27.txt").write_text(
        (
            "Tata Consultancy Services Q1 FY27 Earnings Call Transcript\n"
            "Date: 2026-07-10\n\n"
            "CEO:\n"
            "Management expects AI-related demand to remain strong across BFSI and retail clients. "
            "Our large deal pipeline stays healthy with strong cloud transformation wins.\n\n"
            "CFO:\n"
            "Operating margins should remain broadly stable, though we monitor macroeconomic uncertainty "
            "and delayed discretionary spending in certain geographies.\n"
        ),
        encoding="utf-8",
    )
    (raw_dir / "tcs_q2_fy27.md").write_text(
        (
            "# TCS Q2 FY27 Earnings Call Transcript\n"
            "Date: October 10, 2026\n\n"
            "CEO:\n"
            "We expect North America demand to recover gradually while management again highlights "
            "strong AI transformation demand and vendor consolidation bookings. "
            "Client caution on discretionary spend persists in parts of Europe.\n\n"
            "CFO:\n"
            "Margins will likely remain resilient due to utilization improvements, despite pricing pressure "
            "in select renewals.\n"
        ),
        encoding="utf-8",
    )
    (raw_dir / "tcs_q3_fy27.txt").write_text(
        (
            "Tata Consultancy Services Q3 FY27 Earnings Call Transcript\n"
            "Date: 2027-01-12\n\n"
            "CEO:\n"
            "Management says AI-led opportunities continue to expand across enterprise clients, "
            "and our AI pipeline is expected to drive bookings next quarter. "
            "We also launched a specialized quantum computing lab partnership this quarter.\n\n"
            "CFO:\n"
            "We anticipate steady margin performance in the coming quarter, balancing talent costs "
            "against operational efficiency programs.\n"
        ),
        encoding="utf-8",
    )


def test_transcript_parsing_supports_txt_md_pdf_and_rejects_invalid(tmp_path: Path) -> None:
    txt_file = tmp_path / "q1.txt"
    txt_file.write_text("CEO:\nStrong demand in Q1 FY27.", encoding="utf-8")
    doc_type, pages = parse_transcript_file(txt_file)
    assert doc_type == "txt"
    assert len(pages) == 1
    assert pages[0].page_number is None

    md_file = tmp_path / "q2.md"
    md_file.write_text("# Q2 FY27\n\nCFO:\nMargins stable.", encoding="utf-8")
    doc_type_md, pages_md = parse_transcript_file(md_file)
    assert doc_type_md == "md"
    assert pages_md[0].page_number is None

    pdf_file = _create_transcript_pdf(
        tmp_path / "q3.pdf",
        pages=["Page 1 Q3 FY27\nCEO:\nAI demand strong.", "Page 2 Q3 FY27\nCFO:\nMargins steady."],
    )
    doc_type_pdf, pages_pdf = parse_transcript_file(pdf_file)
    assert doc_type_pdf == "pdf"
    assert len(pages_pdf) == 2
    assert pages_pdf[0].page_number == 1
    assert pages_pdf[1].page_number == 2

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(TranscriptParseError, match="Empty transcript"):
        parse_transcript_file(empty_file)

    bad_ext = tmp_path / "transcript.docx"
    bad_ext.write_text("dummy", encoding="utf-8")
    with pytest.raises(TranscriptParseError, match="Unsupported transcript format"):
        parse_transcript_file(bad_ext)


def test_speaker_aware_chunking_preserves_metadata_and_overlap() -> None:
    from datetime import datetime, timezone

    # Build a long multi-speaker transcript to verify splitting + overlap
    para_a = " ".join(["North America demand outlook remains constructive."] * 40)
    para_b = " ".join(["Operating margin discipline offsets wage cost headwinds."] * 40)
    para_c = " ".join(["AI transformation bookings continue to accelerate."] * 40)

    transcript = ProcessedTranscript(
        document_id="tcs_q2_fy27",
        source_filename="tcs_q2_fy27.pdf",
        source_path="data/earnings_calls/raw/tcs_q2_fy27.pdf",
        file_hash="hash123",
        document_type="pdf",
        ingested_at=datetime.now(timezone.utc),
        metadata=TranscriptMetadata(
            company="TCS",
            quarter="Q2 FY27",
            fiscal_year="FY27",
            transcript_date="2026-10-10",
            source_document="tcs_q2_fy27.pdf",
            sort_key=20272,
        ),
        pages=[
            TranscriptPage(
                page_number=4,
                text=f"CEO:\n{para_a}\n\nCFO:\n{para_b}\n\nCOO:\n{para_c}",
            )
        ],
        normalized_text=f"CEO:\n{para_a}\n\nCFO:\n{para_b}\n\nCOO:\n{para_c}",
    )

    chunker = TranscriptChunker(target_tokens=500, max_tokens=750, overlap_tokens=120)
    chunks = chunker.chunk_transcript(transcript)

    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks):
        assert ch.metadata.document_id == "tcs_q2_fy27"
        assert ch.metadata.source_document == "tcs_q2_fy27.pdf"
        assert ch.metadata.source_page == 4
        assert ch.metadata.quarter == "Q2 FY27"
        assert ch.metadata.fiscal_year == "FY27"
        assert ch.metadata.chunk_id == f"tcs_q2_fy27::chunk_{idx:04d}"
        assert len(ch.metadata.speakers) >= 1
        assert estimate_tokens(ch.text) > 0

    # Verify overlap preserves trailing speaker context into subsequent chunk
    assert "CFO:" in chunks[0].text or "COO:" in chunks[1].text
    assert "North America demand" in chunks[0].text
    assert (
        "Operating margin discipline offsets wage cost headwinds." in chunks[0].text
        and "Operating margin discipline offsets wage cost headwinds." in chunks[1].text
    )


@pytest.fixture(scope="module")
def shared_embedding_provider() -> SentenceTransformerEmbeddingProvider:
    """Reuse local sentence-transformer embedding provider across module tests."""
    return SentenceTransformerEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def test_embedding_provider_dimensions_and_repeatability(
    shared_embedding_provider: SentenceTransformerEmbeddingProvider,
) -> None:
    assert shared_embedding_provider.dimension == 384
    v1 = shared_embedding_provider.embed_query("North America AI transformation demand")
    v2 = shared_embedding_provider.embed_query("North America AI transformation demand")
    assert len(v1) == 384
    cosine_sim = float(np.dot(np.array(v1), np.array(v2)))
    assert cosine_sim > 0.9999


def test_vector_store_search_persistence_and_quarter_filter(
    tmp_path: Path,
    shared_embedding_provider: SentenceTransformerEmbeddingProvider,
) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    vs_dir = tmp_path / "vector_store"
    raw_dir.mkdir()
    _sample_three_quarter_transcripts(raw_dir)

    store = LocalFAISSVectorStore(
        embedding_provider=shared_embedding_provider,
        store_dir=vs_dir,
        collection_name="test_calls",
    )
    pipeline = TranscriptRAGPipeline(
        embedding_provider=shared_embedding_provider,
        vector_store=store,
    )
    summary = pipeline.ingest_and_index(raw_dir=raw_dir, processed_dir=proc_dir, rebuild=True)

    assert summary.documents_discovered == 3
    assert summary.documents_processed == 3
    assert summary.chunks_created >= 3
    assert (vs_dir / "test_calls" / "index.faiss").exists()

    # Reload from persisted disk into a fresh vector store instance
    reloaded_store = LocalFAISSVectorStore(
        embedding_provider=shared_embedding_provider,
        store_dir=vs_dir,
        collection_name="test_calls",
    )
    reloaded_pipeline = TranscriptRAGPipeline(
        embedding_provider=shared_embedding_provider,
        vector_store=reloaded_store,
    )

    q2_results = reloaded_pipeline.retrieve(
        query="What is management's outlook for North America demand?",
        top_k=3,
        filters={"quarter": "Q2 FY27"},
    )
    assert len(q2_results) >= 1
    assert all(r.metadata.quarter == "Q2 FY27" for r in q2_results)
    assert any("North America" in r.text for r in q2_results)


def test_qualitative_tool_recurring_themes_sentiment_and_insufficient_evidence(
    tmp_path: Path,
    shared_embedding_provider: SentenceTransformerEmbeddingProvider,
) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    vs_dir = tmp_path / "vector_store"
    raw_dir.mkdir()
    _sample_three_quarter_transcripts(raw_dir)

    store = LocalFAISSVectorStore(
        embedding_provider=shared_embedding_provider,
        store_dir=vs_dir,
        collection_name="tool_calls",
    )
    pipeline = TranscriptRAGPipeline(
        embedding_provider=shared_embedding_provider,
        vector_store=store,
    )
    pipeline.ingest_and_index(raw_dir=raw_dir, processed_dir=proc_dir, rebuild=True)

    tool = QualitativeAnalysisTool(rag_pipeline=pipeline)
    assert tool.name == "QualitativeAnalysisTool"

    # 1. Recurring theme across 3 quarters (AI demand)
    themes_out = tool.analyze(
        query="What recurring themes appear across the last three quarters?",
        top_k=6,
        analysis_type="themes",
    )
    assert themes_out.status == "completed"
    ai_themes = [
        t for t in themes_out.recurring_themes if "AI" in t.theme
    ]
    assert ai_themes
    assert ai_themes[0].theme_scope == "recurring_multi_quarter"
    assert len(ai_themes[0].quarters_observed) >= 2

    # 2. Single-quarter topic must NOT be marked recurring_multi_quarter
    q3_only = tool.analyze(
        query="quantum computing lab partnership",
        quarters=["Q3 FY27"],
        top_k=3,
        analysis_type="themes",
    )
    assert all(
        t.theme_scope == "single_quarter_observation"
        for t in q3_only.recurring_themes
    )

    # 3. Sentiment + forward-looking + risks
    risks_out = tool.analyze(
        query="What are the major risks mentioned by management?",
        top_k=6,
        analysis_type="risks",
    )
    assert risks_out.status == "completed"
    assert len(risks_out.risks) >= 1
    assert risks_out.sentiment.sentiment in {
        "cautiously_optimistic",
        "mixed",
        "cautious",
        "optimistic",
    }
    assert len(risks_out.forward_looking_statements) >= 1

    # 4. Insufficient evidence on empty vector store
    empty_store = LocalFAISSVectorStore(
        embedding_provider=shared_embedding_provider,
        store_dir=tmp_path / "empty_vs",
        collection_name="empty",
    )
    empty_pipeline = TranscriptRAGPipeline(
        embedding_provider=shared_embedding_provider,
        vector_store=empty_store,
    )
    empty_tool = QualitativeAnalysisTool(rag_pipeline=empty_pipeline)
    insufficient = empty_tool.analyze(query="What is the outlook for AI demand?")
    assert insufficient.status == "insufficient_evidence"
    assert insufficient.sentiment.sentiment == "insufficient_evidence"

    # 5. Insufficient evidence when query topic is unrelated to indexed transcripts
    unrelated = tool.analyze(
        query="offshore oil drilling rig vessel maintenance schedule"
    )
    assert unrelated.status == "insufficient_evidence"


def test_llm_hallucinated_evidence_is_stripped_by_grounding_guardrail(
    tmp_path: Path,
    shared_embedding_provider: SentenceTransformerEmbeddingProvider,
) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    vs_dir = tmp_path / "vector_store"
    raw_dir.mkdir()
    _sample_three_quarter_transcripts(raw_dir)

    store = LocalFAISSVectorStore(
        embedding_provider=shared_embedding_provider,
        store_dir=vs_dir,
        collection_name="guardrail_test",
    )
    pipeline = TranscriptRAGPipeline(
        embedding_provider=shared_embedding_provider,
        vector_store=store,
    )
    pipeline.ingest_and_index(raw_dir=raw_dir, processed_dir=proc_dir, rebuild=True)

    class _MockHallucinatingLLM(LLMProvider):
        @property
        def provider_name(self) -> str:
            return "mock"

        @property
        def model_name(self) -> str:
            return "mock-model"

        def invoke_structured(
            self, messages: list[BaseMessage], output_schema: type[QualitativeAnalysisOutput]
        ) -> QualitativeAnalysisOutput:
            return output_schema(
                status="completed",
                query="AI outlook",
                analysis_type="forward_outlook",
                quarters_analyzed=["Q1 FY27"],
                summary="Mocked response with one real and one fabricated quote.",
                sentiment=SentimentAssessment(
                    sentiment="cautiously_optimistic",
                    confidence=0.8,
                    rationale="Grounded rationale.",
                    signals_observed=["ai_demand"],
                    evidence=[],
                ),
                findings=[
                    QualitativeFinding(
                        finding="Real AI demand statement.",
                        finding_type="direct_management_statement",
                        evidence="Management expects AI-related demand to remain strong across BFSI and retail clients.",
                        source_document="tcs_q1_fy27.txt",
                        quarter="Q1 FY27",
                        confidence=0.9,
                    ),
                    QualitativeFinding(
                        finding="Fabricated revenue guidance.",
                        finding_type="direct_management_statement",
                        evidence="We guarantee 45% revenue growth next quarter in Antarctica.",
                        source_document="tcs_q1_fy27.txt",
                        quarter="Q1 FY27",
                        confidence=0.9,
                    ),
                ],
            )

    tool = QualitativeAnalysisTool(
        rag_pipeline=pipeline,
        llm_provider=_MockHallucinatingLLM(),
    )
    result = tool.analyze(query="AI outlook", analysis_type="forward_outlook")
    assert result.status == "completed"
    assert len(result.findings) == 1
    assert "AI-related demand" in result.findings[0].evidence
    assert any("could not be verified" in w for w in result.warnings)


def test_ingest_earnings_calls_cli_runs_and_rebuilds_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    vs_dir = tmp_path / "vector_store"
    raw_dir.mkdir()
    _sample_three_quarter_transcripts(raw_dir)

    exit_code = ingest_calls_cli_main(
        [
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(proc_dir),
            "--vector-store-dir",
            str(vs_dir),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Documents discovered: 3" in stdout
    assert "Documents processed:  3" in stdout
    assert "Chunks created:" in stdout
    assert "Embeddings generated:" in stdout


def test_recurring_theme_generic_query_succeeds_across_quarters_and_rejects_unrelated(
    tmp_path: Path,
    shared_embedding_provider: SentenceTransformerEmbeddingProvider,
) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    vs_dir = tmp_path / "vector_store"
    raw_dir.mkdir()
    _sample_three_quarter_transcripts(raw_dir)

    store = LocalFAISSVectorStore(
        embedding_provider=shared_embedding_provider,
        store_dir=vs_dir,
        collection_name="generic_theme_test",
    )
    pipeline = TranscriptRAGPipeline(
        embedding_provider=shared_embedding_provider,
        vector_store=store,
    )
    pipeline.ingest_and_index(raw_dir=raw_dir, processed_dir=proc_dir, rebuild=True)

    tool = QualitativeAnalysisTool(rag_pipeline=pipeline)
    themes_out = tool.analyze(
        query="What recurring themes appear across the selected quarters?",
        quarters=["Q1 FY27", "Q2 FY27", "Q3 FY27"],
        top_k=6,
        analysis_type="themes",
    )
    assert themes_out.status == "completed"
    multi_q = [
        t for t in themes_out.recurring_themes if t.theme_scope == "recurring_multi_quarter"
    ]
    assert len(multi_q) >= 1
    assert all(len(set(t.quarters_observed)) >= 2 for t in multi_q)
    assert all(
        ev.chunk_id and ev.source_document and ev.quarter
        for t in multi_q
        for ev in t.supporting_evidence
    )

    # Unrelated corpus must still return insufficient_evidence (never fabricate themes)
    bad_raw = tmp_path / "bad_raw"
    bad_proc = tmp_path / "bad_proc"
    bad_vs_dir = tmp_path / "bad_vs"
    bad_raw.mkdir()
    (bad_raw / "rig_q1_fy27.txt").write_text(
        "Q1 FY27 Marine Log\nCEO:\nOffshore drilling rig pump calibration and hull paint inspection.\n",
        encoding="utf-8",
    )
    bad_store = LocalFAISSVectorStore(
        embedding_provider=shared_embedding_provider,
        store_dir=bad_vs_dir,
        collection_name="bad_calls",
    )
    bad_pipe = TranscriptRAGPipeline(
        embedding_provider=shared_embedding_provider,
        vector_store=bad_store,
    )
    bad_pipe.ingest_and_index(raw_dir=bad_raw, processed_dir=bad_proc, rebuild=True)
    bad_tool = QualitativeAnalysisTool(rag_pipeline=bad_pipe)
    unrelated_themes = bad_tool.analyze(
        query="What recurring themes appear across the selected quarters?",
        top_k=6,
        analysis_type="themes",
    )
    assert unrelated_themes.status == "insufficient_evidence"
    assert unrelated_themes.recurring_themes == []
