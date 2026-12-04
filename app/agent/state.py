"""Structured agent state and aggregated intermediate evidence models."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.financial import (
    ExtractedMetric,
    FinancialExtractionOutput,
    QuarterFinancialReport,
)
from app.models.forecast import EvidenceReference
from app.models.qualitative import (
    ForwardLookingStatement,
    QualitativeAnalysisOutput,
    QualitativeFinding,
    RecurringTheme,
    SentimentAssessment,
)
from app.models.requests import ForecastRequest


class ToolCallRecord(BaseModel):
    """Operational trace for a single bounded tool invocation."""

    tool: str
    input: dict[str, Any]
    status: Literal["completed", "cached", "failed", "skipped"]
    error: str | None = None


class ForecastEvidence(BaseModel):
    """Aggregated quantitative + qualitative evidence with full source attribution."""

    quarters_covered: list[str] = Field(default_factory=list)
    financial_reports: list[QuarterFinancialReport] = Field(default_factory=list)
    financial_metrics: dict[str, list[ExtractedMetric]] = Field(default_factory=dict)
    financial_sources: list[EvidenceReference] = Field(default_factory=list)
    qualitative_findings: list[QualitativeFinding] = Field(default_factory=list)
    forward_looking_statements: list[ForwardLookingStatement] = Field(
        default_factory=list
    )
    recurring_themes: list[RecurringTheme] = Field(default_factory=list)
    risks: list[QualitativeFinding] = Field(default_factory=list)
    opportunities: list[QualitativeFinding] = Field(default_factory=list)
    sentiments: list[SentimentAssessment] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AgentState(BaseModel):
    """Execution state tracked across controlled ForecastOrchestrator steps."""

    request: ForecastRequest
    financial_evidence: FinancialExtractionOutput | None = None
    qualitative_evidence: list[QualitativeAnalysisOutput] = Field(default_factory=list)
    aggregated_evidence: ForecastEvidence | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    status: Literal[
        "initialized",
        "running",
        "completed",
        "partial",
        "insufficient_evidence",
        "failed",
    ] = "initialized"
