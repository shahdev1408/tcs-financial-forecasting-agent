"""Controlled, bounded LangChain orchestrator for TCS qualitative forecasting."""

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.llm_factory import LLMProvider, create_llm_provider, is_llm_configured
from app.agent.prompts import (
    FORECAST_SYNTHESIS_PROMPT,
    build_forecast_synthesis_prompt,
)
from app.agent.state import AgentState, ForecastEvidence, ToolCallRecord
from app.config.settings import Settings, get_settings
from app.models.financial import (
    CORE_FINANCIAL_METRICS,
    ExtractedMetric,
    FinancialExtractionOutput,
    QuarterPeriod,
)
from app.models.forecast import (
    AnalysisPeriod,
    EvidenceReference,
    FinancialTrendItem,
    ForecastOutlook,
    ForecastResult,
    ManagementOutlookSection,
    OpportunityItem,
    OutlookDirection,
    RiskItem,
    SourceProvenanceItem,
    TrendDirection,
)
from app.models.qualitative import (
    AnalysisType,
    QualitativeAnalysisOutput,
    QualitativeFinding,
    SentimentLabel,
)
from app.models.requests import AnalysisFocus, ForecastRequest
from app.tools.financial_extractor import FinancialDataExtractorTool
from app.tools.qualitative_analyzer import QualitativeAnalysisTool
from app.utils.logging import get_logger

logger = get_logger(__name__)

MAX_TOOL_CALLS = 6

_FOCUS_TO_QUALITATIVE_QUERY: dict[AnalysisFocus, tuple[str, AnalysisType]] = {
    "revenue": (
        "What is management's outlook for demand and revenue growth?",
        "forward_outlook",
    ),
    "margin": (
        "What is management's outlook for operating margins and profitability?",
        "forward_outlook",
    ),
    "profit": (
        "What is management's outlook for operating margins and profitability?",
        "forward_outlook",
    ),
    "management_outlook": (
        "What recurring themes appear across the selected quarters?",
        "themes",
    ),
    "themes": (
        "What recurring themes appear across the selected quarters?",
        "themes",
    ),
    "risks": (
        "What major risks does management highlight?",
        "risks",
    ),
    "opportunities": (
        "What opportunities does management highlight?",
        "opportunities",
    ),
}


def _cache_key(tool_name: str, payload: dict[str, Any]) -> str:
    return f"{tool_name}:{json.dumps(payload, sort_keys=True, default=str)}"


class ForecastOrchestrator:
    """Controlled multi-step orchestrator coordinating quantitative + qualitative tools."""

    def __init__(
        self,
        financial_tool: FinancialDataExtractorTool | None = None,
        qualitative_tool: QualitativeAnalysisTool | None = None,
        llm_provider: LLMProvider | None = None,
        settings: Settings | None = None,
        max_tool_calls: int = MAX_TOOL_CALLS,
    ) -> None:
        if max_tool_calls < 1 or max_tool_calls > MAX_TOOL_CALLS:
            raise ValueError(
                f"max_tool_calls must be between 1 and {MAX_TOOL_CALLS}."
            )
        self.settings = settings or get_settings()
        self.financial_tool = financial_tool or FinancialDataExtractorTool(
            processed_dir=self.settings.financial_reports_processed_dir
        )
        self.qualitative_tool = qualitative_tool or QualitativeAnalysisTool(
            settings=self.settings
        )
        self.llm_provider = llm_provider
        self.max_tool_calls = max_tool_calls

    def _plan_qualitative_queries(
        self, request: ForecastRequest
    ) -> list[tuple[str, AnalysisType]]:
        """Select focused qualitative queries matching request.analysis_focus."""
        planned: list[tuple[str, AnalysisType]] = []
        seen: set[tuple[str, AnalysisType]] = set()
        for focus in request.analysis_focus:
            item = _FOCUS_TO_QUALITATIVE_QUERY.get(focus)
            if item and item not in seen:
                seen.add(item)
                planned.append(item)
        return planned

    def _execute_financial_tool(
        self,
        state: AgentState,
        cache: dict[str, Any],
        executed_count: int,
    ) -> int:
        if executed_count >= self.max_tool_calls:
            msg = f"Tool call budget exhausted ({self.max_tool_calls}) before FinancialDataExtractorTool."
            state.warnings.append(msg)
            state.tool_calls.append(
                ToolCallRecord(
                    tool=self.financial_tool.name,
                    input={},
                    status="skipped",
                    error=msg,
                )
            )
            return executed_count

        if isinstance(state.request.quarters, int):
            payload: dict[str, Any] = {
                "quarters": state.request.quarters,
                "metrics": list(CORE_FINANCIAL_METRICS),
            }
        else:
            payload = {
                "quarters": len(state.request.quarters),
                "quarter_labels": list(state.request.quarters),
                "metrics": list(CORE_FINANCIAL_METRICS),
            }

        key = _cache_key(self.financial_tool.name, payload)
        if key in cache:
            state.financial_evidence = cache[key]
            state.tool_calls.append(
                ToolCallRecord(
                    tool=self.financial_tool.name,
                    input=payload,
                    status="cached",
                )
            )
            return executed_count

        try:
            raw_result = self.financial_tool.invoke(payload)
            executed_count += 1
            parsed = (
                raw_result
                if isinstance(raw_result, FinancialExtractionOutput)
                else FinancialExtractionOutput.model_validate_json(str(raw_result))
            )
            cache[key] = parsed
            state.financial_evidence = parsed
            state.warnings.extend(parsed.warnings)
            state.tool_calls.append(
                ToolCallRecord(
                    tool=self.financial_tool.name,
                    input=payload,
                    status="completed",
                )
            )
        except Exception as exc:
            executed_count += 1
            err_msg = f"FinancialDataExtractorTool failed: {exc}"
            state.warnings.append(err_msg)
            state.tool_calls.append(
                ToolCallRecord(
                    tool=self.financial_tool.name,
                    input=payload,
                    status="failed",
                    error=str(exc),
                )
            )
            logger.warning(
                "Financial tool failed during orchestration",
                extra={"error": str(exc)},
            )

        return executed_count

    def _execute_qualitative_tools(
        self,
        state: AgentState,
        cache: dict[str, Any],
        executed_count: int,
    ) -> int:
        if not state.request.include_qualitative:
            return executed_count

        quarter_filter = (
            list(state.request.quarters)
            if isinstance(state.request.quarters, list)
            else None
        )
        queries = self._plan_qualitative_queries(state.request)

        for query_text, analysis_type in queries:
            payload: dict[str, Any] = {
                "query": query_text,
                "quarters": quarter_filter,
                "top_k": 6,
                "analysis_type": analysis_type,
            }
            key = _cache_key(self.qualitative_tool.name, payload)
            if key in cache:
                state.qualitative_evidence.append(cache[key])
                state.tool_calls.append(
                    ToolCallRecord(
                        tool=self.qualitative_tool.name,
                        input=payload,
                        status="cached",
                    )
                )
                continue

            if executed_count >= self.max_tool_calls:
                msg = (
                    f"Tool call budget reached (MAX_TOOL_CALLS={self.max_tool_calls}); "
                    f"skipped remaining qualitative query '{query_text}'."
                )
                state.warnings.append(msg)
                state.tool_calls.append(
                    ToolCallRecord(
                        tool=self.qualitative_tool.name,
                        input=payload,
                        status="skipped",
                        error=msg,
                    )
                )
                break

            try:
                raw_result = self.qualitative_tool.invoke(payload)
                executed_count += 1
                parsed = (
                    raw_result
                    if isinstance(raw_result, QualitativeAnalysisOutput)
                    else QualitativeAnalysisOutput.model_validate_json(str(raw_result))
                )
                cache[key] = parsed
                state.qualitative_evidence.append(parsed)
                state.warnings.extend(parsed.warnings)
                state.tool_calls.append(
                    ToolCallRecord(
                        tool=self.qualitative_tool.name,
                        input=payload,
                        status="completed",
                    )
                )
            except Exception as exc:
                executed_count += 1
                err_msg = f"QualitativeAnalysisTool failed for '{query_text}': {exc}"
                state.warnings.append(err_msg)
                state.tool_calls.append(
                    ToolCallRecord(
                        tool=self.qualitative_tool.name,
                        input=payload,
                        status="failed",
                        error=str(exc),
                    )
                )
                logger.warning(
                    "Qualitative tool failed during orchestration",
                    extra={"query": query_text, "error": str(exc)},
                )

        return executed_count

    def _aggregate_evidence(self, state: AgentState) -> ForecastEvidence:
        """Consolidate quantitative and qualitative tool outputs without losing attribution."""
        metrics_by_name: dict[str, list[ExtractedMetric]] = defaultdict(list)
        financial_sources: list[EvidenceReference] = []
        quarter_sort_map: dict[str, int] = {}

        reports = (
            list(state.financial_evidence.reports)
            if state.financial_evidence is not None
            else []
        )
        # Sort reports oldest -> newest when calculating historical progression
        reports_sorted = sorted(
            reports,
            key=lambda r: (
                r.period.sort_key if r.period else 0,
                r.source_document,
            ),
        )

        for report in reports_sorted:
            q_label = (
                (report.period.fiscal_quarter or report.period.calendar_quarter)
                if report.period
                else None
            )
            if q_label:
                quarter_sort_map[q_label] = report.period.sort_key if report.period else 0

            for metric_name, metric in report.metrics.items():
                metrics_by_name[metric_name].append(metric)
                if metric.status != "unavailable" and metric.evidence:
                    financial_sources.append(
                        EvidenceReference(
                            source_document=metric.source_document,
                            source_page=metric.source_page,
                            quarter=q_label,
                            evidence=metric.evidence,
                            confidence=metric.confidence,
                            evidence_origin="historical_financial",
                        )
                    )

        qual_findings: list[QualitativeFinding] = []
        fwd_statements = []
        recurring_themes = []
        risks: list[QualitativeFinding] = []
        opportunities: list[QualitativeFinding] = []
        sentiments = []

        seen_finding_keys: set[tuple[str, str]] = set()
        seen_risk_keys: set[tuple[str, str]] = set()
        seen_opp_keys: set[tuple[str, str]] = set()
        seen_fwd_keys: set[tuple[str, str]] = set()
        seen_themes: dict[str, Any] = {}

        for q_out in state.qualitative_evidence:
            for q_lbl in q_out.quarters_analyzed:
                if q_lbl and q_lbl not in quarter_sort_map:
                    quarter_sort_map[q_lbl] = 0

            if q_out.sentiment.sentiment != "insufficient_evidence":
                sentiments.append(q_out.sentiment)

            for f in q_out.findings:
                k = (f.source_document, f.evidence)
                if k not in seen_finding_keys:
                    seen_finding_keys.add(k)
                    qual_findings.append(f)

            for r in q_out.risks:
                k = (r.source_document, r.evidence)
                if k not in seen_risk_keys:
                    seen_risk_keys.add(k)
                    risks.append(r)

            for o in q_out.opportunities:
                k = (o.source_document, o.evidence)
                if k not in seen_opp_keys:
                    seen_opp_keys.add(k)
                    opportunities.append(o)

            for s in q_out.forward_looking_statements:
                k = (s.source_document, s.evidence)
                if k not in seen_fwd_keys:
                    seen_fwd_keys.add(k)
                    fwd_statements.append(s)

            for t in q_out.recurring_themes:
                existing = seen_themes.get(t.theme)
                if existing is None or len(t.quarters_observed) > len(existing.quarters_observed):
                    seen_themes[t.theme] = t

        recurring_themes = sorted(
            seen_themes.values(),
            key=lambda t: (
                t.theme_scope == "recurring_multi_quarter",
                len(t.quarters_observed),
            ),
            reverse=True,
        )

        if not quarter_sort_map and isinstance(state.request.quarters, list):
            for q in state.request.quarters:
                quarter_sort_map[q] = 0

        quarters_covered = sorted(
            quarter_sort_map.keys(),
            key=lambda q: (quarter_sort_map[q], q),
        )

        return ForecastEvidence(
            quarters_covered=quarters_covered,
            financial_reports=reports_sorted,
            financial_metrics=dict(metrics_by_name),
            financial_sources=financial_sources,
            qualitative_findings=qual_findings,
            forward_looking_statements=fwd_statements,
            recurring_themes=recurring_themes,
            risks=risks,
            opportunities=opportunities,
            sentiments=sentiments,
            warnings=list(dict.fromkeys(state.warnings)),
        )

    @staticmethod
    def _period_key(period: QuarterPeriod | None) -> tuple[int, str]:
        if period is None:
            return (0, "")
        label = period.fiscal_quarter or period.calendar_quarter or period.raw_label or ""
        return (period.sort_key or 0, label)

    def _load_provenance_index(self) -> dict[str, SourceProvenanceItem]:
        """Load verified document provenance (URL, retrieval timestamp, SHA-256) by filename."""
        index: dict[str, SourceProvenanceItem] = {}

        fin_dir = Path(
            getattr(self.financial_tool, "processed_dir", None)
            or self.settings.financial_reports_processed_dir
        )
        call_dir = Path(self.settings.earnings_calls_processed_dir)
        manifest: dict[str, dict[str, Any]] = {}
        for m_path in (
            fin_dir.parent.parent / "sources_manifest.json",
            call_dir.parent.parent / "sources_manifest.json",
        ):
            if m_path.exists():
                try:
                    manifest = json.loads(m_path.read_text(encoding="utf-8"))
                    break
                except Exception:
                    pass

        def _parse_dt(raw_dt: Any) -> datetime | None:
            if not raw_dt:
                return None
            if isinstance(raw_dt, datetime):
                return raw_dt
            try:
                return datetime.fromisoformat(str(raw_dt).replace("Z", "+00:00"))
            except ValueError:
                return None

        if fin_dir.exists():
            for jf in sorted(fin_dir.glob("*.json")):
                try:
                    payload = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                fname = payload.get("source_filename")
                if not fname:
                    continue
                fhash = payload.get("file_hash")
                m_entry = manifest.get(fname, {})
                manifest_match = bool(
                    m_entry and fhash and m_entry.get("sha256") == fhash
                )
                period_obj = payload.get("detected_period") or {}
                q_lbl = period_obj.get("fiscal_quarter") or period_obj.get(
                    "calendar_quarter"
                )
                index[fname] = SourceProvenanceItem(
                    source_document=fname,
                    document_type="financial_report",
                    quarter=q_lbl or (m_entry.get("quarter") if manifest_match else None),
                    title=payload.get("title")
                    or (m_entry.get("title") if manifest_match else None),
                    source_url=payload.get("source_url")
                    or (m_entry.get("source_url") if manifest_match else None),
                    retrieved_at=_parse_dt(payload.get("retrieved_at"))
                    or (_parse_dt(m_entry.get("retrieved_at")) if manifest_match else None),
                    sha256=fhash,
                )

        if call_dir.exists():
            for jf in sorted(call_dir.glob("*.json")):
                try:
                    payload = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                fname = payload.get("source_filename")
                if not fname:
                    continue
                fhash = payload.get("file_hash")
                meta = payload.get("metadata") or {}
                m_entry = manifest.get(fname, {})
                manifest_match = bool(
                    m_entry and fhash and m_entry.get("sha256") == fhash
                )
                index[fname] = SourceProvenanceItem(
                    source_document=fname,
                    document_type="earnings_call_transcript",
                    quarter=meta.get("quarter")
                    or (m_entry.get("quarter") if manifest_match else None),
                    title=meta.get("title")
                    or (m_entry.get("title") if manifest_match else None),
                    source_url=meta.get("source_url")
                    or (m_entry.get("source_url") if manifest_match else None),
                    retrieved_at=_parse_dt(meta.get("retrieved_at"))
                    or (_parse_dt(m_entry.get("retrieved_at")) if manifest_match else None),
                    sha256=fhash,
                )

        return index

    @staticmethod
    def _attach_provenance(
        ref: EvidenceReference,
        provenance_index: dict[str, SourceProvenanceItem],
    ) -> EvidenceReference:
        prov = provenance_index.get(ref.source_document)
        if prov is None:
            return ref
        return ref.model_copy(
            update={
                "source_url": ref.source_url or prov.source_url,
                "retrieved_at": ref.retrieved_at or prov.retrieved_at,
                "sha256": ref.sha256 or prov.sha256,
            }
        )

    @staticmethod
    def _finding_to_ref(
        f: QualitativeFinding,
        provenance_index: dict[str, SourceProvenanceItem] | None = None,
    ) -> EvidenceReference:
        ref = EvidenceReference(
            source_document=f.source_document,
            source_page=f.source_page,
            chunk_id=f.chunk_id,
            quarter=f.quarter,
            speaker=f.speaker,
            evidence=f.evidence,
            confidence=f.confidence,
            evidence_origin=f.finding_type,
        )
        return (
            ForecastOrchestrator._attach_provenance(ref, provenance_index)
            if provenance_index
            else ref
        )

    @staticmethod
    def _metric_to_ref(
        m: ExtractedMetric,
        provenance_index: dict[str, SourceProvenanceItem] | None = None,
    ) -> EvidenceReference:
        q_lbl = (
            (m.period.fiscal_quarter or m.period.calendar_quarter)
            if m.period
            else None
        )
        ref = EvidenceReference(
            source_document=m.source_document,
            source_page=m.source_page,
            quarter=q_lbl,
            evidence=m.evidence or "",
            confidence=m.confidence,
            evidence_origin="historical_financial",
        )
        return (
            ForecastOrchestrator._attach_provenance(ref, provenance_index)
            if provenance_index
            else ref
        )

    def _compute_financial_trends(
        self,
        evidence: ForecastEvidence,
        provenance_index: dict[str, SourceProvenanceItem] | None = None,
    ) -> tuple[list[FinancialTrendItem], list[str]]:
        """Derive historical financial trends without cross-quarter metric propagation."""
        trends: list[FinancialTrendItem] = []
        trend_warnings: list[str] = []

        # Ordered quarters oldest -> newest from ingested reports
        reports_ordered = sorted(
            evidence.financial_reports,
            key=lambda r: (self._period_key(r.period), r.source_document),
        )
        latest_report = reports_ordered[-1] if reports_ordered else None
        latest_p_key = self._period_key(latest_report.period) if latest_report else (0, "")
        latest_q_label = (
            (latest_report.period.fiscal_quarter or latest_report.period.calendar_quarter)
            if latest_report and latest_report.period
            else None
        )

        specs = (
            ("revenue", "total_revenue", "revenue_growth"),
            ("net_profit", "net_profit", "net_profit_growth"),
            ("operating_margin", "operating_margin", "operating_margin_change"),
        )

        for label, value_key, growth_key in specs:
            val_items = sorted(
                (
                    m
                    for m in evidence.financial_metrics.get(value_key, [])
                    if m.status != "unavailable" and m.value is not None
                ),
                key=lambda m: (self._period_key(m.period), m.source_document),
            )
            all_growth_items = sorted(
                (
                    m
                    for m in evidence.financial_metrics.get(growth_key, [])
                    if m.status != "unavailable" and m.value is not None
                ),
                key=lambda m: (self._period_key(m.period), m.source_document),
            )

            target_p_key = (
                latest_p_key
                if latest_report is not None
                else (
                    self._period_key(val_items[-1].period)
                    if val_items
                    else (
                        self._period_key(all_growth_items[-1].period)
                        if all_growth_items
                        else (0, "")
                    )
                )
            )
            target_q_label = latest_q_label or (
                (val_items[-1].period.fiscal_quarter or val_items[-1].period.calendar_quarter)
                if val_items and val_items[-1].period
                else None
            )

            # Match latest-quarter growth strictly to the target latest quarter
            raw_latest_g = next(
                (
                    m
                    for m in reversed(all_growth_items)
                    if self._period_key(m.period) == target_p_key
                ),
                None,
            )

            verified_latest_g: ExtractedMetric | None = None
            latest_growth_status_note: str | None = None
            growth_display = growth_key.replace("_", " ")

            if raw_latest_g is not None:
                if raw_latest_g.status == "extracted" and raw_latest_g.growth_basis in {
                    "yoy",
                    "qoq",
                }:
                    verified_latest_g = raw_latest_g
                else:
                    basis_warn = (
                        f"Comparison basis (YoY vs QoQ) for '{growth_key}' in "
                        f"{target_q_label or 'latest quarter'} could not be verified; "
                        "treated as unavailable."
                    )
                    trend_warnings.append(basis_warn)
                    latest_growth_status_note = (
                        f"Latest-quarter ({target_q_label or 'latest quarter'}) "
                        f"{growth_display}: unavailable (comparison basis unverified)."
                    )
            elif evidence.financial_reports:
                latest_growth_status_note = (
                    f"Latest-quarter ({target_q_label or 'latest quarter'}) "
                    f"{growth_display}: unavailable in source report."
                )
                trend_warnings.append(
                    f"Latest-quarter ({target_q_label or 'latest quarter'}) '{growth_key}' is "
                    "unavailable in the source document; prior-quarter comparisons were not propagated."
                )

            evidence_metrics = list(val_items)
            if verified_latest_g is not None:
                evidence_metrics.append(verified_latest_g)

            refs: list[EvidenceReference] = [
                self._metric_to_ref(m, provenance_index)
                for m in evidence_metrics
                if m.evidence
            ]
            quarters = list(dict.fromkeys(r.quarter for r in refs if r.quarter))

            if not val_items and verified_latest_g is None:
                trends.append(
                    FinancialTrendItem(
                        metric=label,
                        trend="insufficient_data",
                        quarters_covered=quarters,
                        summary=f"No reliable extracted data available for {label}.",
                        evidence=[],
                    )
                )
                continue

            direction: TrendDirection = "insufficient_data"
            summary_parts: list[str] = []

            if len(val_items) >= 2:
                first_v = val_items[0].value
                last_v = val_items[-1].value
                assert first_v is not None and last_v is not None
                unit = val_items[-1].unit or ""
                if label == "operating_margin":
                    diff = last_v - first_v
                    if abs(diff) <= 0.3:
                        direction = "stable"
                    elif diff > 0.3:
                        direction = "improving"
                    else:
                        direction = "declining"
                    summary_parts.append(
                        f"Operating margin moved from {first_v}{unit} to {last_v}{unit} across {len(val_items)} quarters."
                    )
                else:
                    pct_delta = ((last_v - first_v) / abs(first_v)) * 100.0 if first_v else 0.0
                    if pct_delta > 1.0:
                        direction = "improving"
                    elif pct_delta < -1.0:
                        direction = "declining"
                    else:
                        direction = "stable"
                    summary_parts.append(
                        f"Observed {label.replace('_', ' ')} moved from {first_v:,.2f} {unit} to {last_v:,.2f} {unit} across {len(val_items)} quarters."
                    )
            elif len(val_items) == 1:
                v = val_items[0]
                summary_parts.append(
                    f"Single-quarter {label.replace('_', ' ')}: {v.value:,.2f} {v.unit or ''}".strip()
                    + "."
                )

            if verified_latest_g is not None:
                assert verified_latest_g.value is not None and verified_latest_g.growth_basis
                basis_label = verified_latest_g.growth_basis.upper()
                q_suffix = f" in {target_q_label}" if target_q_label else ""
                unit_str = f" {verified_latest_g.unit}" if verified_latest_g.unit else ""
                summary_parts.append(
                    f"Latest reported change/growth ({basis_label}{q_suffix}): {verified_latest_g.value:+.2f}{unit_str}."
                )
                if direction == "insufficient_data":
                    if verified_latest_g.value > 0:
                        direction = "improving"
                    elif verified_latest_g.value < 0:
                        direction = "declining"
                    else:
                        direction = "stable"
            elif latest_growth_status_note:
                summary_parts.append(latest_growth_status_note)

            trends.append(
                FinancialTrendItem(
                    metric=label,
                    trend=direction,
                    quarters_covered=quarters,
                    summary=" ".join(summary_parts),
                    evidence=refs[:6],
                )
            )

        return trends, trend_warnings

    def _compute_calibrated_confidence(
        self,
        state: AgentState,
        evidence: ForecastEvidence,
        trends: list[FinancialTrendItem],
        dominant_sentiment: SentimentLabel,
    ) -> tuple[float, list[str]]:
        """Deterministic confidence scoring bounded by evidence quality and coverage."""
        notes: list[str] = []

        # 1. Financial metric coverage across reports
        total_slots = max(1, len(evidence.financial_reports) * len(CORE_FINANCIAL_METRICS))
        extracted_slots = sum(
            1
            for report in evidence.financial_reports
            for m in report.metrics.values()
            if m.status == "extracted"
        )
        uncertain_slots = sum(
            1
            for report in evidence.financial_reports
            for m in report.metrics.values()
            if m.status == "uncertain"
        )
        fin_coverage = (
            (extracted_slots + 0.5 * uncertain_slots) / total_slots
            if evidence.financial_reports
            else 0.0
        )

        # 2. Qualitative coverage & sentiment confidence
        has_qual = bool(
            evidence.qualitative_findings
            or evidence.forward_looking_statements
            or evidence.recurring_themes
            or evidence.risks
            or evidence.opportunities
        )
        avg_sent_conf = (
            sum(s.confidence for s in evidence.sentiments) / len(evidence.sentiments)
            if evidence.sentiments
            else 0.0
        )
        qual_score = avg_sent_conf if has_qual else 0.0

        if not evidence.financial_reports and not has_qual:
            return 0.0, ["No quantitative or qualitative evidence available."]

        # Base weighted score
        if evidence.financial_reports and has_qual:
            score = 0.45 * fin_coverage + 0.40 * qual_score + 0.15
        elif evidence.financial_reports:
            score = 0.65 * fin_coverage
            notes.append("Qualitative transcript evidence unavailable; confidence reduced.")
        else:
            score = 0.60 * qual_score
            notes.append("Historical financial report metrics unavailable; confidence reduced.")

        # Quarter coverage adjustment
        num_quarters = len(evidence.quarters_covered)
        if num_quarters < 2:
            score -= 0.15
            notes.append("Fewer than 2 quarters of historical coverage available.")
        elif num_quarters >= 3:
            score += 0.05

        # Missing metrics penalty
        if evidence.financial_reports and fin_coverage < 0.5:
            score -= 0.12
            notes.append("More than half of requested core financial metrics are unavailable.")

        # Tool failure penalty
        failed_tools = [tc for tc in state.tool_calls if tc.status == "failed"]
        if failed_tools:
            score -= 0.12 * len(failed_tools)
            notes.append(f"{len(failed_tools)} tool invocation(s) failed during orchestration.")

        # Conflicting signal penalty
        improving_trends = sum(1 for t in trends if t.trend == "improving")
        declining_trends = sum(1 for t in trends if t.trend == "declining")
        if (improving_trends > 0 and declining_trends > 0) or (
            improving_trends > 0 and dominant_sentiment in {"cautious", "pessimistic", "mixed"}
        ) or (
            declining_trends > 0 and dominant_sentiment in {"optimistic", "cautiously_optimistic"}
        ):
            score -= 0.08
            notes.append("Mixed or partially conflicting financial and qualitative signals detected.")

        bounded = round(max(0.05, min(0.92, score)), 2)
        return bounded, notes

    def _collect_source_documents(
        self,
        evidence: ForecastEvidence,
        trends: list[FinancialTrendItem],
        mgmt_refs: list[EvidenceReference],
        risk_items: list[RiskItem],
        opp_items: list[OpportunityItem],
        provenance_index: dict[str, SourceProvenanceItem],
    ) -> list[SourceProvenanceItem]:
        """Return deduplicated provenance entries for all cited/analyzed source documents."""
        ordered_names: list[str] = []
        for report in evidence.financial_reports:
            ordered_names.append(report.source_document)
        for tr in trends:
            for ref in tr.evidence:
                ordered_names.append(ref.source_document)
        for ref in mgmt_refs:
            ordered_names.append(ref.source_document)
        for r in risk_items:
            for ref in r.evidence:
                ordered_names.append(ref.source_document)
        for o in opp_items:
            for ref in o.evidence:
                ordered_names.append(ref.source_document)

        result: list[SourceProvenanceItem] = []
        seen: set[str] = set()
        for name in ordered_names:
            if not name or name in seen:
                continue
            seen.add(name)
            prov = provenance_index.get(name)
            if prov is not None:
                result.append(prov)
        return result

    def _synthesize_deterministic(
        self, state: AgentState, evidence: ForecastEvidence
    ) -> ForecastResult:
        """Synthesize a structured, evidence-grounded ForecastResult without an LLM."""
        provenance_index = self._load_provenance_index()
        trends, trend_warnings = self._compute_financial_trends(
            evidence, provenance_index=provenance_index
        )
        has_financial = any(
            m.status != "unavailable" and m.value is not None
            for metrics_list in evidence.financial_metrics.values()
            for m in metrics_list
        )
        has_qual = bool(
            evidence.qualitative_findings
            or evidence.forward_looking_statements
            or evidence.recurring_themes
            or evidence.risks
            or evidence.opportunities
        )

        # Aggregate dominant sentiment
        dominant_sentiment: SentimentLabel = "insufficient_evidence"
        sent_conf = 0.0
        sent_rationales: list[str] = []
        sent_refs: list[EvidenceReference] = []
        if evidence.sentiments:
            # Prefer sentiment from broadest/highest-confidence qualitative output
            best_sent = max(
                evidence.sentiments,
                key=lambda s: (len(s.evidence), s.confidence),
            )
            dominant_sentiment = best_sent.sentiment
            sent_conf = best_sent.confidence
            sent_rationales.append(best_sent.rationale)
            sent_refs = [
                self._finding_to_ref(e, provenance_index) for e in best_sent.evidence[:4]
            ]

        if not has_financial and not has_qual:
            return ForecastResult(
                status="insufficient_evidence",
                company=state.request.company,
                analysis_period=AnalysisPeriod(quarters=evidence.quarters_covered),
                forecast_period=state.request.forecast_period,
                financial_trends=trends,
                management_outlook=ManagementOutlookSection(
                    summary="Insufficient transcript evidence to determine management outlook.",
                    sentiment="insufficient_evidence",
                    confidence=0.0,
                    recurring_themes=[],
                    forward_looking_highlights=[],
                    evidence=[],
                ),
                risks=[],
                opportunities=[],
                forecast=ForecastOutlook(
                    outlook="insufficient_evidence",
                    summary=(
                        "Unable to produce a grounded forecast because neither financial "
                        "metrics nor qualitative transcript evidence were available."
                    ),
                    confidence=0.0,
                ),
                reasoning_summary=[
                    "No usable quantitative metrics or qualitative transcript findings were returned by the tools."
                ],
                key_drivers=[],
                key_uncertainties=["Required financial reports and/or earnings transcripts are missing."],
                warnings=list(dict.fromkeys(evidence.warnings + trend_warnings)),
                tool_calls=[tc.model_dump(mode="json") for tc in state.tool_calls],
            )

        calibrated_conf, conf_notes = self._compute_calibrated_confidence(
            state=state,
            evidence=evidence,
            trends=trends,
            dominant_sentiment=dominant_sentiment,
        )

        # Build Management Outlook section
        recurring_labels = [
            f"{t.theme} ({t.theme_scope.replace('_', ' ')})"
            for t in evidence.recurring_themes[:5]
        ]
        fwd_highlights = [
            f"[{s.quarter or 'Unknown'}] {s.statement}"
            for s in evidence.forward_looking_statements[:5]
        ]
        mgmt_refs = list(sent_refs)
        for s in evidence.forward_looking_statements[:3]:
            mgmt_refs.append(
                self._attach_provenance(
                    EvidenceReference(
                        source_document=s.source_document,
                        source_page=s.source_page,
                        chunk_id=s.chunk_id,
                        quarter=s.quarter,
                        speaker=s.speaker,
                        evidence=s.evidence,
                        confidence=s.confidence,
                        evidence_origin="direct_management_statement",
                    ),
                    provenance_index,
                )
            )
        if not mgmt_refs:
            mgmt_refs = [
                self._finding_to_ref(f, provenance_index)
                for f in evidence.qualitative_findings[:4]
            ]

        mgmt_summary = (
            " ".join(sent_rationales)
            if sent_rationales
            else (
                "Qualitative transcript analysis was disabled or returned no sentiment signals."
                if not state.request.include_qualitative
                else "Limited qualitative commentary retrieved from transcripts."
            )
        )

        # Build Risks and Opportunities
        risk_items = [
            RiskItem(
                risk=r.finding,
                evidence=[self._finding_to_ref(r, provenance_index)],
            )
            for r in evidence.risks[:6]
        ]
        opp_items = [
            OpportunityItem(
                opportunity=o.finding,
                evidence=[self._finding_to_ref(o, provenance_index)],
            )
            for o in evidence.opportunities[:6]
        ]

        # Compute overall qualitative forecast direction
        improving_n = sum(1 for t in trends if t.trend == "improving")
        declining_n = sum(1 for t in trends if t.trend == "declining")
        score_signal = improving_n - declining_n
        if dominant_sentiment == "optimistic":
            score_signal += 2
        elif dominant_sentiment == "cautiously_optimistic":
            score_signal += 1
        elif dominant_sentiment == "cautious":
            score_signal -= 1
        elif dominant_sentiment == "pessimistic":
            score_signal -= 2

        outlook: OutlookDirection
        if score_signal >= 3:
            outlook = "positive"
        elif score_signal >= 1:
            outlook = "moderately_positive"
        elif score_signal == 0:
            outlook = "neutral"
        elif score_signal == -1:
            outlook = "cautious"
        else:
            outlook = "negative"

        reasoning_summary: list[str] = []
        for t in trends:
            if t.trend != "insufficient_data":
                reasoning_summary.append(
                    f"Historical {t.metric.replace('_', ' ')} trend is {t.trend}: {t.summary}"
                )
        if recurring_labels:
            reasoning_summary.append(
                f"Transcript themes identified: {', '.join(recurring_labels[:3])}."
            )
        if dominant_sentiment != "insufficient_evidence":
            reasoning_summary.append(
                f"Management tone is assessed as {dominant_sentiment.replace('_', ' ')}."
            )
        if risk_items:
            reasoning_summary.append(
                f"Key downside risks cited in transcripts ({len(risk_items)} items) temper near-term upside."
            )

        key_drivers = [
            t.summary for t in trends if t.trend in {"improving", "stable"}
        ][:3] + [
            t.theme
            for t in evidence.recurring_themes
            if t.theme_scope == "recurring_multi_quarter"
        ][:3]

        key_uncertainties = [r.risk for r in risk_items[:4]] + conf_notes + trend_warnings
        all_warnings = list(dict.fromkeys(evidence.warnings + trend_warnings + conf_notes))
        source_docs = self._collect_source_documents(
            evidence=evidence,
            trends=trends,
            mgmt_refs=mgmt_refs[:6],
            risk_items=risk_items,
            opp_items=opp_items,
            provenance_index=provenance_index,
        )

        status_val: str = "completed"
        if any(tc.status == "failed" for tc in state.tool_calls) or (
            has_financial and not has_qual and state.request.include_qualitative
        ) or (not has_financial and has_qual):
            status_val = "partial"

        forecast_summary = (
            f"Based on available historical financial trends ({', '.join(evidence.quarters_covered) or 'unspecified'}) "
            f"and management commentary, the qualitative outlook for {state.request.forecast_period} is "
            f"{outlook.replace('_', ' ')} (confidence {calibrated_conf:.2f})."
        )

        return ForecastResult(
            status=status_val,  # type: ignore[arg-type]
            company=state.request.company,
            analysis_period=AnalysisPeriod(quarters=evidence.quarters_covered),
            forecast_period=state.request.forecast_period,
            financial_trends=trends,
            management_outlook=ManagementOutlookSection(
                summary=mgmt_summary,
                sentiment=dominant_sentiment,
                confidence=round(sent_conf, 2),
                recurring_themes=recurring_labels,
                forward_looking_highlights=fwd_highlights,
                evidence=mgmt_refs[:6],
            ),
            risks=risk_items,
            opportunities=opp_items,
            forecast=ForecastOutlook(
                outlook=outlook,
                summary=forecast_summary,
                confidence=calibrated_conf,
            ),
            reasoning_summary=reasoning_summary,
            key_drivers=list(dict.fromkeys(key_drivers)),
            key_uncertainties=list(dict.fromkeys(key_uncertainties)),
            warnings=all_warnings,
            tool_calls=[tc.model_dump(mode="json") for tc in state.tool_calls],
            source_documents=source_docs,
        )

    def _synthesize_with_llm(
        self,
        provider: LLMProvider,
        state: AgentState,
        evidence: ForecastEvidence,
    ) -> ForecastResult:
        """Run LLM synthesis over aggregated evidence and apply confidence guardrails."""
        provenance_index = self._load_provenance_index()
        trends, trend_warnings = self._compute_financial_trends(
            evidence, provenance_index=provenance_index
        )
        has_financial = any(
            m.status != "unavailable" and m.value is not None
            for metrics_list in evidence.financial_metrics.values()
            for m in metrics_list
        )
        has_qual = bool(
            evidence.qualitative_findings
            or evidence.forward_looking_statements
            or evidence.recurring_themes
            or evidence.risks
            or evidence.opportunities
        )
        if not has_financial and not has_qual:
            return self._synthesize_deterministic(state, evidence)

        dominant_sentiment: SentimentLabel = (
            evidence.sentiments[0].sentiment
            if evidence.sentiments
            else "insufficient_evidence"
        )
        calibrated_conf, conf_notes = self._compute_calibrated_confidence(
            state=state,
            evidence=evidence,
            trends=trends,
            dominant_sentiment=dominant_sentiment,
        )

        messages = [
            SystemMessage(content=FORECAST_SYNTHESIS_PROMPT),
            HumanMessage(content=build_forecast_synthesis_prompt(state.request, evidence)),
        ]
        llm_result = provider.invoke_structured(messages, ForecastResult)

        # Enforce deterministic guardrails over LLM output
        llm_result.company = state.request.company
        llm_result.forecast_period = state.request.forecast_period
        llm_result.tool_calls = [tc.model_dump(mode="json") for tc in state.tool_calls]
        llm_result.warnings = list(
            dict.fromkeys(llm_result.warnings + evidence.warnings + trend_warnings + conf_notes)
        )
        llm_result.forecast.confidence = min(
            llm_result.forecast.confidence, calibrated_conf
        )
        for tr in llm_result.financial_trends:
            tr.evidence = [
                self._attach_provenance(ref, provenance_index) for ref in tr.evidence
            ]
        llm_result.management_outlook.evidence = [
            self._attach_provenance(ref, provenance_index)
            for ref in llm_result.management_outlook.evidence
        ]
        for r in llm_result.risks:
            r.evidence = [
                self._attach_provenance(ref, provenance_index) for ref in r.evidence
            ]
        for o in llm_result.opportunities:
            o.evidence = [
                self._attach_provenance(ref, provenance_index) for ref in o.evidence
            ]
        llm_result.source_documents = self._collect_source_documents(
            evidence=evidence,
            trends=llm_result.financial_trends,
            mgmt_refs=llm_result.management_outlook.evidence,
            risk_items=llm_result.risks,
            opp_items=llm_result.opportunities,
            provenance_index=provenance_index,
        )
        return llm_result

    def run(self, request: ForecastRequest) -> ForecastResult:
        """Execute the controlled forecast workflow and return a validated ForecastResult."""
        validated_request = ForecastRequest.model_validate(request)
        state = AgentState(request=validated_request, status="running")
        cache: dict[str, Any] = {}
        executed_count = 0

        # Step 1-2: Financial metric extraction
        executed_count = self._execute_financial_tool(state, cache, executed_count)

        # Step 3: Focused qualitative transcript analysis
        executed_count = self._execute_qualitative_tools(state, cache, executed_count)

        # Step 4: Evidence aggregation preserving full source attribution
        evidence = self._aggregate_evidence(state)
        state.aggregated_evidence = evidence

        # Step 5: Synthesis (LLM if configured, otherwise deterministic test/local mode)
        provider = self.llm_provider
        if provider is None and is_llm_configured(self.settings):
            provider = create_llm_provider(self.settings)

        if provider is not None:
            try:
                result = self._synthesize_with_llm(provider, state, evidence)
            except Exception as exc:
                state.warnings.append(
                    f"LLM synthesis failed ({exc}); fell back to deterministic synthesis."
                )
                evidence.warnings.append(state.warnings[-1])
                result = self._synthesize_deterministic(state, evidence)
        else:
            result = self._synthesize_deterministic(state, evidence)

        state.status = result.status
        return result
