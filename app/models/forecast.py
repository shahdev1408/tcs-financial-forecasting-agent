"""Pydantic output schemas for the orchestrated TCS qualitative forecast."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.qualitative import SentimentLabel

EvidenceOrigin = Literal[
    "historical_financial",
    "direct_management_statement",
    "inferred_theme",
    "analytical_interpretation",
]

TrendDirection = Literal[
    "improving",
    "stable",
    "declining",
    "mixed",
    "insufficient_data",
]

OutlookDirection = Literal[
    "positive",
    "moderately_positive",
    "neutral",
    "cautious",
    "negative",
    "insufficient_evidence",
]


class EvidenceReference(BaseModel):
    """Source-grounded evidence item preserved across orchestration."""

    source_document: str
    source_page: int | None = Field(default=None, ge=1)
    chunk_id: str | None = None
    quarter: str | None = None
    speaker: str | None = None
    evidence: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_origin: EvidenceOrigin
    source_url: str | None = None
    retrieved_at: datetime | None = None
    sha256: str | None = None


class SourceProvenanceItem(BaseModel):
    """Provenance record tracing forecast evidence to an underlying source document."""

    source_document: str
    document_type: Literal["financial_report", "earnings_call_transcript", "unknown"] = "unknown"
    quarter: str | None = None
    title: str | None = None
    source_url: str | None = None
    retrieved_at: datetime | None = None
    sha256: str | None = None


class AnalysisPeriod(BaseModel):
    """Historical quarters included in the forecast analysis."""

    quarters: list[str] = Field(default_factory=list)


class FinancialTrendItem(BaseModel):
    """Observed historical quantitative trend for a financial metric."""

    metric: str
    trend: TrendDirection
    quarters_covered: list[str] = Field(default_factory=list)
    summary: str
    evidence: list[EvidenceReference] = Field(default_factory=list)


class ManagementOutlookSection(BaseModel):
    """Management commentary, sentiment, and recurring qualitative themes."""

    summary: str
    sentiment: SentimentLabel
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    recurring_themes: list[str] = Field(default_factory=list)
    forward_looking_highlights: list[str] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)


class RiskItem(BaseModel):
    """Evidence-backed downside risk identified during analysis."""

    risk: str
    evidence: list[EvidenceReference] = Field(default_factory=list)


class OpportunityItem(BaseModel):
    """Evidence-backed growth or margin opportunity identified during analysis."""

    opportunity: str
    evidence: list[EvidenceReference] = Field(default_factory=list)


class ForecastOutlook(BaseModel):
    """Agent-synthesized qualitative outlook for the upcoming quarter."""

    outlook: OutlookDirection
    summary: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ForecastResult(BaseModel):
    """Structured forecast output produced by ForecastOrchestrator."""

    request_id: str | None = Field(
        default=None,
        description="UUID correlation identifier assigned to the forecast request.",
    )
    status: Literal["completed", "partial", "insufficient_evidence"]
    company: str = "TCS"
    analysis_period: AnalysisPeriod
    forecast_period: str
    financial_trends: list[FinancialTrendItem] = Field(default_factory=list)
    management_outlook: ManagementOutlookSection
    risks: list[RiskItem] = Field(default_factory=list)
    opportunities: list[OpportunityItem] = Field(default_factory=list)
    forecast: ForecastOutlook
    reasoning_summary: list[str] = Field(default_factory=list)
    key_drivers: list[str] = Field(default_factory=list)
    key_uncertainties: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    source_documents: list[SourceProvenanceItem] = Field(default_factory=list)
