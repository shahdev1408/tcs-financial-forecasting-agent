"""LangChain tool for selecting and extracting structured TCS financial metrics."""

from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field

from app.config.settings import get_settings
from app.extraction.ingestion import load_processed_documents
from app.extraction.metrics_extractor import extract_metrics_from_document
from app.models.financial import (
    CORE_FINANCIAL_METRICS,
    FinancialExtractionOutput,
    FinancialExtractorInput,
    ProcessedFinancialDocument,
    QuarterFinancialReport,
)


def _normalize_quarter_token(label: str) -> str:
    return label.strip().lower().replace(" ", "").replace("-", "").replace("_", "")


class FinancialDataExtractorTool(BaseTool):
    """LangChain tool that extracts evidence-backed metrics from processed reports."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "FinancialDataExtractorTool"
    description: str = (
        "Extract structured quarterly financial metrics (Total Revenue, Revenue Growth, "
        "Net Profit, Net Profit Growth, Operating Margin, Operating Margin Change) "
        "from ingested TCS quarterly financial reports with source citations and evidence."
    )
    args_schema: type[BaseModel] = FinancialExtractorInput
    processed_dir: Path | None = Field(default=None, exclude=True)
    llm_extractor: Any = Field(default=None, exclude=True)

    def _resolve_processed_dir(self) -> Path:
        if self.processed_dir is not None:
            return self.processed_dir
        return get_settings().financial_reports_processed_dir

    def select_documents(
        self,
        quarters: int = 3,
        quarter_labels: list[str] | None = None,
        document_names: list[str] | None = None,
    ) -> tuple[list[ProcessedFinancialDocument], list[str], list[str]]:
        """Select matching processed financial documents and return warnings."""
        processed_dir = self._resolve_processed_dir()
        all_docs = load_processed_documents(processed_dir)
        available_names = [doc.source_filename for doc in all_docs]
        warnings: list[str] = []

        if not all_docs:
            warnings.append(
                f"No processed financial reports found in '{processed_dir}'. "
                "Run document ingestion first."
            )
            return [], available_names, warnings

        selected = list(all_docs)

        if document_names:
            wanted_docs = {name.strip().lower() for name in document_names if name.strip()}
            selected = [
                doc
                for doc in selected
                if doc.source_filename.lower() in wanted_docs
                or doc.document_id.lower() in wanted_docs
            ]
            if not selected:
                warnings.append(
                    f"No processed documents matched requested document_names={document_names}."
                )

        if quarter_labels and selected:
            wanted_quarters = {
                _normalize_quarter_token(q) for q in quarter_labels if q.strip()
            }
            matched: list[ProcessedFinancialDocument] = []
            for doc in selected:
                if doc.detected_period is None:
                    continue
                candidates = {
                    _normalize_quarter_token(tok)
                    for tok in (
                        doc.detected_period.fiscal_quarter or "",
                        doc.detected_period.calendar_quarter or "",
                        doc.detected_period.raw_label or "",
                    )
                    if tok
                }
                if candidates & wanted_quarters:
                    matched.append(doc)

            selected = matched
            if not selected:
                warnings.append(
                    f"No processed documents matched requested quarter_labels={quarter_labels}."
                )

        if not quarter_labels and not document_names:
            selected = selected[:quarters]
            if len(selected) < quarters:
                warnings.append(
                    f"Requested {quarters} quarter(s), but only {len(selected)} "
                    "processed report(s) are available."
                )

        return selected, available_names, warnings

    def extract(
        self,
        quarters: int = 3,
        quarter_labels: list[str] | None = None,
        document_names: list[str] | None = None,
        metrics: list[str] | None = None,
        growth_basis: Literal["yoy", "qoq", "any"] = "any",
    ) -> FinancialExtractionOutput:
        """Run document selection, extraction, and validation returning typed output."""
        requested_metrics = list(metrics or CORE_FINANCIAL_METRICS)
        selected_docs, available_names, warnings = self.select_documents(
            quarters=quarters,
            quarter_labels=quarter_labels,
            document_names=document_names,
        )

        reports: list[QuarterFinancialReport] = [
            extract_metrics_from_document(
                document=doc,
                requested_metrics=requested_metrics,
                growth_basis=growth_basis,
                llm_extractor=self.llm_extractor,
            )
            for doc in selected_docs
        ]

        return FinancialExtractionOutput(
            company="TCS",
            requested_quarters=quarters,
            requested_metrics=requested_metrics,
            reports=reports,
            available_documents=available_names,
            warnings=warnings,
        )

    def _run(
        self,
        quarters: int = 3,
        quarter_labels: list[str] | None = None,
        document_names: list[str] | None = None,
        metrics: list[str] | None = None,
        growth_basis: Literal["yoy", "qoq", "any"] = "any",
        **_kwargs: Any,
    ) -> str:
        """Execute tool synchronously for LangChain callers and return JSON."""
        result = self.extract(
            quarters=quarters,
            quarter_labels=quarter_labels,
            document_names=document_names,
            metrics=metrics,
            growth_basis=growth_basis,
        )
        return result.model_dump_json(indent=2)
