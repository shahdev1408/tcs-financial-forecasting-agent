"""Pydantic schemas for financial document ingestion and metric extraction."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

MetricStatus = Literal["extracted", "uncertain", "unavailable"]
GrowthBasis = Literal["yoy", "qoq", "unknown"]
ExtractionMethod = Literal[
    "deterministic_table",
    "deterministic_pattern",
    "llm_assisted",
    "none",
]

CORE_FINANCIAL_METRICS: tuple[str, ...] = (
    "total_revenue",
    "revenue_growth",
    "net_profit",
    "net_profit_growth",
    "operating_margin",
    "operating_margin_change",
)

EXTENDED_FINANCIAL_METRICS: tuple[str, ...] = CORE_FINANCIAL_METRICS + (
    "operating_profit",
    "total_contract_value",
    "basic_eps",
)


class QuarterPeriod(BaseModel):
    """Explicit representation of a financial reporting period.

    Separates Indian fiscal quarters (e.g., Q3 FY25 for Oct-Dec 2024) from
    calendar quarters (e.g., Q4 CY24) so reporting periods are never conflated.
    """

    period_type: Literal["fiscal", "calendar", "unknown"] = "unknown"
    fiscal_quarter: str | None = Field(
        default=None, description="Canonical fiscal quarter label, e.g. 'Q3 FY25'."
    )
    fiscal_year: str | None = Field(
        default=None, description="Fiscal year label, e.g. 'FY25'."
    )
    quarter_number: int | None = Field(default=None, ge=1, le=4)
    calendar_quarter: str | None = Field(
        default=None, description="Calendar quarter label if known, e.g. 'Q4 CY24'."
    )
    period_end_date: str | None = Field(
        default=None, description="Period end date in YYYY-MM-DD format if detected."
    )
    raw_label: str = Field(
        default="", description="Verbatim period text extracted from the document."
    )
    sort_key: int = Field(
        default=0,
        description="Numeric key (e.g. 20253 for Q3 FY25) for chronological sorting.",
    )


class ExtractedMetric(BaseModel):
    """Evidence-first representation of a single extracted financial metric."""

    metric_name: str
    display_label: str | None = None
    status: MetricStatus
    value: float | None = None
    unit: str | None = None
    growth_basis: GrowthBasis | None = None
    period: QuarterPeriod | None = None
    source_document: str
    source_page: int | None = Field(default=None, ge=1)
    evidence: str | None = Field(
        default=None,
        description="Verbatim line or table row supporting the extracted value.",
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    extraction_method: ExtractionMethod = "none"
    notes: str | None = None

    @model_validator(mode="after")
    def validate_evidence_grounding(self) -> "ExtractedMetric":
        """Ensure extracted/uncertain numeric values preserve source evidence."""
        if self.status == "unavailable":
            if self.value is not None:
                raise ValueError("Unavailable metrics must have value=None.")
            if self.confidence != 0.0:
                raise ValueError("Unavailable metrics must have confidence=0.0.")
        elif self.value is not None and not self.evidence:
            raise ValueError(
                f"Metric '{self.metric_name}' with numeric value requires verbatim evidence."
            )
        return self


class ProcessedPage(BaseModel):
    """Normalized text and table content for a single document page."""

    page_number: int = Field(..., ge=1)
    text: str
    char_count: int = Field(..., ge=0)
    tables: list[list[list[str]]] = Field(default_factory=list)


class ProcessedFinancialDocument(BaseModel):
    """Processed representation persisted under data/financial_reports/processed/."""

    document_id: str
    source_filename: str
    source_path: str
    file_hash: str
    document_type: str = "pdf"
    title: str | None = None
    source_url: str | None = None
    retrieved_at: datetime | None = None
    ingested_at: datetime
    page_count: int = Field(..., ge=1)
    detected_period: QuarterPeriod | None = None
    detected_currency: str | None = None
    detected_unit: str | None = None
    pages: list[ProcessedPage]
    full_text: str


class IngestionFileResult(BaseModel):
    """Per-file outcome reported by the document ingestion pipeline."""

    filename: str
    status: Literal["processed", "skipped", "failed"]
    output_path: str | None = None
    detected_quarter: str | None = None
    page_count: int | None = None
    error: str | None = None


class IngestionSummary(BaseModel):
    """Aggregate report returned by the financial document ingestion run."""

    discovered: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    results: list[IngestionFileResult] = Field(default_factory=list)


class QuarterFinancialReport(BaseModel):
    """Structured financial metrics extracted for one quarterly report document."""

    company: str = "TCS"
    period: QuarterPeriod | None = None
    source_document: str
    metrics: dict[str, ExtractedMetric] = Field(default_factory=dict)
    missing_metrics: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class FinancialExtractorInput(BaseModel):
    """Input schema for FinancialDataExtractorTool."""

    quarters: int = Field(
        default=3,
        ge=1,
        le=12,
        description="Number of most recent quarterly financial reports to analyze.",
    )
    quarter_labels: list[str] | None = Field(
        default=None,
        description="Optional specific fiscal quarter labels to select, e.g. ['Q3 FY25'].",
    )
    document_names: list[str] | None = Field(
        default=None,
        description="Optional specific source filenames or document IDs to inspect.",
    )
    metrics: list[str] | None = Field(
        default=None,
        description=(
            "Canonical metric names to extract. Defaults to the 6 core metrics: "
            "total_revenue, revenue_growth, net_profit, net_profit_growth, "
            "operating_margin, operating_margin_change."
        ),
    )
    growth_basis: Literal["yoy", "qoq", "any"] = Field(
        default="any",
        description="Preferred basis for growth/change metrics ('yoy', 'qoq', or 'any').",
    )


class FinancialExtractionOutput(BaseModel):
    """Structured output returned by FinancialDataExtractorTool."""

    company: str = "TCS"
    requested_quarters: int
    requested_metrics: list[str]
    reports: list[QuarterFinancialReport] = Field(default_factory=list)
    available_documents: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
