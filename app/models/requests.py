"""Pydantic request schemas for financial forecasting."""

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

AnalysisFocus = Literal[
    "revenue",
    "margin",
    "profit",
    "management_outlook",
    "themes",
    "risks",
    "opportunities",
]

SUPPORTED_COMPANIES: dict[str, str] = {
    "tcs": "TCS",
    "tata consultancy services": "TCS",
}

_QUARTER_LABEL_RE = re.compile(
    r"^Q([1-4])\s*[-/]?\s*(FY|CY)\s*'?(\d{2,4})$", re.IGNORECASE
)


def normalize_quarter_label(raw_label: str) -> str:
    """Validate and canonicalize quarter labels such as 'Q1 FY27' or 'q3fy2025'."""
    cleaned = raw_label.strip()
    match = _QUARTER_LABEL_RE.match(cleaned)
    if not match:
        raise ValueError(
            f"Invalid quarter format '{raw_label}'. Expected format like 'Q1 FY27' or 'Q4 CY26'."
        )
    q_num = match.group(1)
    kind = match.group(2).upper()
    year_int = int(match.group(3))
    short_year = year_int % 100 if year_int >= 100 else year_int
    return f"Q{q_num} {kind}{short_year:02d}"


class ForecastRequest(BaseModel):
    """Structured request for generating a qualitative business outlook forecast."""

    company: str = Field(
        ...,
        min_length=1,
        description="Target company identifier (currently optimized for 'TCS').",
    )
    quarters: int | list[str] = Field(
        default=3,
        description=(
            "Either number of recent quarters (e.g. 3) or explicit fiscal quarter "
            "labels (e.g. ['Q1 FY27', 'Q2 FY27', 'Q3 FY27'])."
        ),
    )
    forecast_period: str = Field(
        default="upcoming_quarter",
        min_length=1,
        description="Target forecast horizon, e.g. 'Q4 FY27' or 'upcoming_quarter'.",
    )
    include_qualitative: bool = Field(
        default=True,
        description="Whether to run RAG-based earnings-call transcript analysis.",
    )
    analysis_focus: list[AnalysisFocus] = Field(
        default_factory=lambda: [
            "revenue",
            "margin",
            "management_outlook",
            "risks",
            "opportunities",
        ],
        min_length=1,
        description="Analytical dimensions to evaluate.",
    )

    @field_validator("company")
    @classmethod
    def validate_company(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Company must not be empty.")
        canonical = SUPPORTED_COMPANIES.get(cleaned.lower())
        if canonical is None:
            raise ValueError(
                f"Unsupported company '{value}'. Currently supported: TCS."
            )
        return canonical

    @field_validator("quarters")
    @classmethod
    def validate_quarters(cls, value: int | list[str]) -> int | list[str]:
        if isinstance(value, int):
            if value < 1 or value > 12:
                raise ValueError("quarters integer must be between 1 and 12.")
            return value
        cleaned = [q.strip() for q in value if q and q.strip()]
        if not cleaned:
            raise ValueError("quarters list must contain at least one quarter label.")
        return [normalize_quarter_label(q) for q in cleaned]

    @field_validator("forecast_period")
    @classmethod
    def validate_forecast_period(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("forecast_period must not be empty.")
        if cleaned.lower() in {"upcoming_quarter", "next_quarter"}:
            return cleaned.lower()
        if _QUARTER_LABEL_RE.match(cleaned):
            return normalize_quarter_label(cleaned)
        return cleaned

    @field_validator("analysis_focus")
    @classmethod
    def deduplicate_focus(cls, value: list[AnalysisFocus]) -> list[AnalysisFocus]:
        if not value:
            raise ValueError("analysis_focus must contain at least one focus area.")
        return list(dict.fromkeys(value))
