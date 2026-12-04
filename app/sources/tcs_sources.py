"""Verified official TCS Investor Relations document sources."""

from typing import Literal

from pydantic import BaseModel, Field

DocumentCategory = Literal["financial_report", "earnings_call_transcript"]


class DocumentSourceSpec(BaseModel):
    """Metadata specification for a real publicly available TCS document."""

    company: str = "TCS"
    quarter: str = Field(..., description="Fiscal quarter label, e.g. 'Q2 FY27'.")
    document_type: DocumentCategory
    title: str
    source_url: str
    local_filename: str
    period_ended: str


# Three most recent completed TCS reporting quarters (as of Nov 2026):
# Q4 FY26 (ended Mar 31, 2026), Q1 FY27 (ended Jun 30, 2026), Q2 FY27 (ended Sep 30, 2026).
TCS_DOCUMENT_SOURCES: tuple[DocumentSourceSpec, ...] = (
    DocumentSourceSpec(
        company="TCS",
        quarter="Q4 FY26",
        document_type="financial_report",
        title="TCS Q4 FY26 Ind-AS & IFRS Consolidated Financial Results Press Release (INR)",
        source_url=(
            "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/"
            "2025-26/q4/IND%20AS/Press%20Release%20-%20INR.pdf"
        ),
        local_filename="tcs_q4_fy26_press_release_inr.pdf",
        period_ended="2026-03-31",
    ),
    DocumentSourceSpec(
        company="TCS",
        quarter="Q1 FY27",
        document_type="financial_report",
        title="TCS Q1 FY27 Ind-AS & IFRS Consolidated Financial Results Press Release (INR)",
        source_url=(
            "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/"
            "2026-27/q1/IND%20AS/Press%20Release%20-%20INR.pdf"
        ),
        local_filename="tcs_q1_fy27_press_release_inr.pdf",
        period_ended="2026-06-30",
    ),
    DocumentSourceSpec(
        company="TCS",
        quarter="Q2 FY27",
        document_type="financial_report",
        title="TCS Q2 FY27 Ind-AS & IFRS Consolidated Financial Results Press Release (INR)",
        source_url=(
            "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/"
            "2026-27/q2/IND%20AS/Press%20Release%20-%20INR.pdf"
        ),
        local_filename="tcs_q2_fy27_press_release_inr.pdf",
        period_ended="2026-09-30",
    ),
    DocumentSourceSpec(
        company="TCS",
        quarter="Q4 FY26",
        document_type="earnings_call_transcript",
        title="Transcript of the Q4 2025-26 Earnings Conference Call held on April 9, 2026",
        source_url=(
            "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/"
            "2025-26/q4/Management%20Commentary/"
            "Transcript%20of%20the%20Q4%202025-26%20Earnings%20Conference%20Call%20"
            "held%20at%201900%20hrs%20IST%20on%20April%209,%202026.pdf"
        ),
        local_filename="tcs_q4_fy26_transcript.pdf",
        period_ended="2026-03-31",
    ),
    DocumentSourceSpec(
        company="TCS",
        quarter="Q1 FY27",
        document_type="earnings_call_transcript",
        title="Transcript of the Q1 2026-27 Earnings Conference Call held on Jul 9, 2026",
        source_url=(
            "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/"
            "2026-27/q1/Management%20Commentary/"
            "Transcript%20of%20the%20Q1%202026-27%20Earnings%20Conference%20Call%20"
            "held%20on%20Jul%209,%202026.pdf"
        ),
        local_filename="tcs_q1_fy27_transcript.pdf",
        period_ended="2026-06-30",
    ),
    DocumentSourceSpec(
        company="TCS",
        quarter="Q2 FY27",
        document_type="earnings_call_transcript",
        title="Transcript of the Q2 2026-27 Earnings Conference Call held on Oct 8, 2026",
        source_url=(
            "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/"
            "2026-27/q2/Management%20Commentary/"
            "Transcript%20of%20the%20Q2%202026-27%20Earnings%20Conference%20Call%20"
            "held%20on%20Oct%208,%202026.pdf"
        ),
        local_filename="tcs_q2_fy27_transcript.pdf",
        period_ended="2026-09-30",
    ),
)


def get_tcs_document_sources(
    quarters: list[str] | None = None,
    document_type: DocumentCategory | None = None,
) -> list[DocumentSourceSpec]:
    """Return configured official TCS sources filtered optionally by quarter/type."""
    wanted_q = {q.strip().upper() for q in quarters} if quarters else None
    results: list[DocumentSourceSpec] = []
    for spec in TCS_DOCUMENT_SOURCES:
        if wanted_q is not None and spec.quarter.upper() not in wanted_q:
            continue
        if document_type is not None and spec.document_type != document_type:
            continue
        results.append(spec)
    return results
