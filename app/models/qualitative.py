"""Pydantic schemas for earnings-call ingestion, RAG chunks, and qualitative analysis."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

AnalysisType = Literal[
    "themes",
    "sentiment",
    "forward_outlook",
    "risks",
    "opportunities",
    "general",
]

EvidenceType = Literal[
    "direct_management_statement",
    "inferred_theme",
    "analytical_interpretation",
]

SentimentLabel = Literal[
    "optimistic",
    "cautiously_optimistic",
    "neutral",
    "cautious",
    "pessimistic",
    "mixed",
    "insufficient_evidence",
]


class TranscriptMetadata(BaseModel):
    """Metadata detected from an earnings-call transcript document."""

    company: str = "TCS"
    quarter: str | None = Field(
        default=None, description="Normalized quarter label, e.g. 'Q2 FY27'."
    )
    fiscal_year: str | None = Field(
        default=None, description="Fiscal year label, e.g. 'FY27'."
    )
    transcript_date: str | None = Field(
        default=None, description="Transcript date in YYYY-MM-DD if detected."
    )
    source_document: str
    title: str | None = None
    source_url: str | None = None
    retrieved_at: datetime | None = None
    sort_key: int = 0


class TranscriptPage(BaseModel):
    """Page-level normalized transcript text (source_page=None for txt/md)."""

    page_number: int | None = Field(default=None, ge=1)
    text: str


class ProcessedTranscript(BaseModel):
    """Processed transcript persisted under data/earnings_calls/processed/."""

    document_id: str
    source_filename: str
    source_path: str
    file_hash: str
    document_type: str
    ingested_at: datetime
    metadata: TranscriptMetadata
    pages: list[TranscriptPage]
    normalized_text: str


class TranscriptChunkMetadata(BaseModel):
    """Metadata preserved on every chunk stored in the vector index."""

    document_id: str
    source_document: str
    source_page: int | None = Field(default=None, ge=1)
    quarter: str | None = None
    fiscal_year: str | None = None
    transcript_date: str | None = None
    company: str = "TCS"
    chunk_id: str
    chunk_index: int = Field(..., ge=0)
    speakers: list[str] = Field(default_factory=list)
    token_estimate: int = Field(default=0, ge=0)


class TranscriptChunk(BaseModel):
    """Speaker/paragraph-aware transcript chunk ready for embedding."""

    chunk_id: str
    text: str
    metadata: TranscriptChunkMetadata


class RetrievedChunk(BaseModel):
    """Vector-search result returned by the RAG pipeline."""

    chunk_id: str
    text: str
    metadata: TranscriptChunkMetadata
    similarity_score: float


class QualitativeFinding(BaseModel):
    """Single evidence-grounded qualitative finding."""

    finding: str
    finding_type: EvidenceType
    evidence: str
    source_document: str
    source_page: int | None = Field(default=None, ge=1)
    chunk_id: str | None = None
    quarter: str | None = None
    speaker: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def require_evidence(self) -> "QualitativeFinding":
        """Ensure every finding retains verbatim supporting evidence."""
        if not self.evidence.strip():
            raise ValueError("QualitativeFinding requires non-empty supporting evidence.")
        return self


class RecurringTheme(BaseModel):
    """Theme observed across transcripts, separating multi-quarter vs single-quarter."""

    theme: str
    theme_scope: Literal["recurring_multi_quarter", "single_quarter_observation"]
    quarters_observed: list[str] = Field(default_factory=list)
    description: str
    supporting_evidence: list[QualitativeFinding] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def enforce_multi_quarter_rule(self) -> "RecurringTheme":
        """Prevent labeling a single-quarter observation as recurring."""
        unique_quarters = {q.strip() for q in self.quarters_observed if q.strip()}
        if self.theme_scope == "recurring_multi_quarter" and len(unique_quarters) < 2:
            self.theme_scope = "single_quarter_observation"
        return self


class ForwardLookingStatement(BaseModel):
    """Forward-looking management statement grounded in transcript text."""

    statement: str
    quarter: str | None = None
    speaker: str | None = None
    source_document: str
    source_page: int | None = Field(default=None, ge=1)
    chunk_id: str | None = None
    evidence: str
    topic: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class SentimentAssessment(BaseModel):
    """Nuanced management sentiment assessment backed by transcript signals."""

    sentiment: SentimentLabel
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale: str
    signals_observed: list[str] = Field(default_factory=list)
    evidence: list[QualitativeFinding] = Field(default_factory=list)


class QualitativeAnalysisInput(BaseModel):
    """Input schema for QualitativeAnalysisTool."""

    query: str = Field(..., min_length=2, description="Qualitative research question.")
    quarters: list[str] | None = Field(
        default=None,
        description="Optional list of fiscal quarters to focus on, e.g. ['Q1 FY27', 'Q2 FY27'].",
    )
    top_k: int = Field(
        default=6,
        ge=1,
        le=30,
        description="Maximum number of transcript chunks to retrieve.",
    )
    analysis_type: AnalysisType = Field(
        default="general",
        description=(
            "Focus area: themes, sentiment, forward_outlook, risks, "
            "opportunities, or general."
        ),
    )


class QualitativeAnalysisOutput(BaseModel):
    """Structured output returned by QualitativeAnalysisTool."""

    status: Literal["completed", "insufficient_evidence"]
    query: str
    analysis_type: AnalysisType
    quarters_analyzed: list[str] = Field(default_factory=list)
    summary: str
    sentiment: SentimentAssessment
    findings: list[QualitativeFinding] = Field(default_factory=list)
    recurring_themes: list[RecurringTheme] = Field(default_factory=list)
    forward_looking_statements: list[ForwardLookingStatement] = Field(
        default_factory=list
    )
    risks: list[QualitativeFinding] = Field(default_factory=list)
    opportunities: list[QualitativeFinding] = Field(default_factory=list)
    retrieved_chunks_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class TranscriptIngestionSummary(BaseModel):
    """Summary returned by the earnings-call ingestion & indexing pipeline."""

    documents_discovered: int = 0
    documents_processed: int = 0
    documents_failed: int = 0
    chunks_created: int = 0
    embeddings_generated: int = 0
    vector_index_path: str = ""
    errors: list[str] = Field(default_factory=list)
