"""LangChain QualitativeAnalysisTool backed by transcript RAG and grounded analysis."""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field

from app.agent.llm_factory import LLMProvider, create_llm_provider, is_llm_configured
from app.agent.prompts import QUALITATIVE_SYSTEM_PROMPT, build_qualitative_user_prompt
from app.config.settings import Settings, get_settings
from app.models.qualitative import (
    AnalysisType,
    ForwardLookingStatement,
    QualitativeAnalysisInput,
    QualitativeAnalysisOutput,
    QualitativeFinding,
    RecurringTheme,
    RetrievedChunk,
    SentimentAssessment,
    SentimentLabel,
)
from app.rag.pipeline import TranscriptRAGPipeline

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_SPEAKER_PREFIX_RE = re.compile(r"^(?P<speaker>[A-Z][A-Za-z0-9 .,'&/\-]{1,40}):\s*(?P<body>.*)$")
_NEGATED_RISK_RE = re.compile(
    r"\b(?:no|not|without|minimal|zero)\s+(?:significant\s+|meaningful\s+)?"
    r"(?:pricing\s+pressure|headwinds?|weakness|margin\s+pressure)\b",
    re.IGNORECASE,
)

_FORWARD_MARKERS = re.compile(
    r"\b(expect|expects|expected|anticipate|anticipates|anticipated|outlook|should|will|"
    r"likely|pipeline|guidance|next\s+quarter|coming\s+quarter|next\s+few\s+quarters|"
    r"upcoming\s+quarter|demand\s+expected|margin\s+expected|visibility|poised\s+to)\b",
    re.IGNORECASE,
)

_RISK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "macro_uncertainty",
        re.compile(
            r"\b(macro(?:economic)?\s+uncertainty|macro\s+headwinds?|geopolitical|economic\s+uncertainty|volatile\s+environment)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "client_budget_and_discretionary_pressure",
        re.compile(
            r"\b(budget\s+pressure|discretionary\s+spend(?:ing)?\s+(?:delay|caution|pause|softness|deferral)|delayed\s+discretionary|spending\s+caution|client\s+caution)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pricing_pressure",
        re.compile(
            r"\b(pricing\s+pressure|rate\s+pressure|competitive\s+pricing|margin\s+dilution)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "geographic_weakness",
        re.compile(
            r"\b(softness\s+in\s+(?:europe|uk|north\s+america|bfsi)|weakness\s+in|muted\s+demand\s+in|regional\s+headwind)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "margin_and_cost_pressure",
        re.compile(
            r"\b(margin\s+pressure|margin\s+headwind|wage\s+hike|talent\s+cost|attrition\s+cost|currency\s+headwind|fx\s+headwind)\b",
            re.IGNORECASE,
        ),
    ),
)

_OPPORTUNITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ai_demand",
        re.compile(
            r"\b(ai[- ]led|ai[- ]related|generative\s+ai|genai|artificial\s+intelligence|ai\s+demand|ai\s+pipeline|ai\s+transformation|ai\s+bookings)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "large_deal_wins_and_pipeline",
        re.compile(
            r"\b(large\s+deal|deal\s+wins?|record\s+tcv|strong\s+pipeline|order\s+book|bookings?\s+momentum|total\s+contract\s+value)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cloud_and_modernization",
        re.compile(
            r"\b(cloud\s+transformation|cloud\s+migration|digital\s+transformation|modernization)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vendor_consolidation_and_cost_opt",
        re.compile(
            r"\b(vendor\s+consolidation|cost\s+optimization|efficiency\s+programs?|wallet\s+share\s+gain|cross[- ]selling)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "geographic_recovery",
        re.compile(
            r"\b(recovery\s+in\s+(?:north\s+america|bfsi|europe)|improving\s+demand\s+in|strong\s+demand\s+in\s+north\s+america)\b",
            re.IGNORECASE,
        ),
    ),
)

_THEME_BUCKETS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "AI & GenAI Transformation Demand",
        "Management commentary around AI, GenAI adoption, and AI-led deal pipeline.",
        re.compile(
            r"\b(ai[- ]led|ai[- ]related|generative\s+ai|genai|artificial\s+intelligence|ai\s+demand|ai\s+pipeline|ai\s+transformation|ai[- ]driven|ai\s+opportunities)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Deal Pipeline & Large Contract Wins",
        "Commentary on total contract value (TCV), large deal wins, and order pipeline.",
        re.compile(
            r"\b(large\s+deal|deal\s+wins?|tcv|total\s+contract\s+value|pipeline|bookings?|order\s+book)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Operating Margin & Cost Execution",
        "Management commentary on operating margins, utilization, and cost discipline.",
        re.compile(
            r"\b(operating\s+margin|ebit\s+margin|margin\s+(?:expansion|stability|headwind|pressure|resilience)|utilization|cost\s+discipline)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Macro Uncertainty & Discretionary Spend Caution",
        "Commentary regarding macroeconomic uncertainty, client budgets, and discretionary spending.",
        re.compile(
            r"\b(macro(?:economic)?|discretionary|budget\s+pressure|client\s+caution|cautious|uncertainty|pricing\s+pressure)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Cloud & Enterprise Modernization",
        "Commentary around cloud migration, vendor consolidation, and digital transformation.",
        re.compile(
            r"\b(cloud|modernization|vendor\s+consolidation|digital\s+transformation|cost\s+optimization)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Geographic & Vertical Demand Trends",
        "Commentary on regional performance such as North America, Europe, UK, or BFSI.",
        re.compile(
            r"\b(north\s+america|europe|uk|bfsi|retail|manufacturing|healthcare)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Hiring & Talent Management",
        "Commentary on headcount, fresher hiring, attrition, and wage costs.",
        re.compile(
            r"\b(hiring|headcount|attrition|talent|wage\s+hike|campus)\b",
            re.IGNORECASE,
        ),
    ),
)

_POSITIVE_SIGNALS = re.compile(
    r"\b(strong|confident|confidence|robust|accelerating|momentum|expanding|expand|"
    r"resilient|encouraging|healthy|optimistic|improved|improving|record|solid|upbeat|growth)\b",
    re.IGNORECASE,
)
_CAUTION_SIGNALS = re.compile(
    r"\b(cautious|caution|uncertain|uncertainty|headwind|pressure|softness|muted|"
    r"delayed|deferral|slowdown|challenging|volatile|decline|weakness|constrained)\b",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "what",
        "is",
        "are",
        "the",
        "for",
        "and",
        "across",
        "last",
        "three",
        "two",
        "quarters",
        "quarter",
        "management",
        "managements",
        "mentioned",
        "by",
        "about",
        "with",
        "from",
        "that",
        "this",
        "have",
        "been",
        "there",
        "their",
        "into",
        "major",
        "recurring",
        "themes",
        "appear",
        "outlook",
        "risks",
        "opportunities",
        "sentiment",
    }
)


_RECURRING_THEME_SUBQUERIES: tuple[str, ...] = (
    "AI generative AI cloud modernization digital transformation demand",
    "deal pipeline total contract value large deal wins bookings",
    "operating margin profitability cost discipline utilization",
    "macroeconomic uncertainty discretionary spending client caution headwinds",
    "North America Europe BFSI manufacturing geographic vertical growth",
)
_BROAD_THEME_QUERY_RE = re.compile(
    r"\b(recurring|themes?|topics?|across\s+(?:the\s+)?quarters?|management\s+focus)\b",
    re.IGNORECASE,
)


@dataclass
class _ExtractedSentence:
    sentence: str
    speaker: str | None
    quarter: str | None
    source_document: str
    source_page: int | None
    chunk_id: str
    similarity_score: float


def _normalize_for_substring_match(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _evidence_exists_in_chunks(
    evidence: str, chunks: list[RetrievedChunk]
) -> bool:
    """Verify that an evidence quote is genuinely grounded in retrieved chunks."""
    norm_ev = _normalize_for_substring_match(evidence)
    if len(norm_ev) < 8:
        return False
    for chunk in chunks:
        norm_chunk = _normalize_for_substring_match(chunk.text)
        if norm_ev in norm_chunk:
            return True
    # Fallback: check high contiguous/token overlap (>80% of content tokens)
    ev_tokens = [t for t in re.findall(r"[a-z0-9]+", norm_ev) if len(t) > 2]
    if len(ev_tokens) < 4:
        return False
    for chunk in chunks:
        chunk_tokens = set(re.findall(r"[a-z0-9]+", chunk.text.lower()))
        overlap = sum(1 for tok in ev_tokens if tok in chunk_tokens) / len(ev_tokens)
        if overlap >= 0.8:
            return True
    return False


def _extract_sentences_from_chunks(
    chunks: list[RetrievedChunk],
) -> list[_ExtractedSentence]:
    """Extract speaker-attributed sentences from retrieved chunks, rejoining wrapped PDF lines."""
    items: list[_ExtractedSentence] = []
    seen: set[tuple[str, str]] = set()

    for chunk in chunks:
        current_speaker: str | None = (
            chunk.metadata.speakers[0] if len(chunk.metadata.speakers) == 1 else None
        )
        # Group lines into speaker/paragraph blocks before splitting sentences so
        # PDF line wraps inside a paragraph remain intact.
        blocks: list[tuple[str | None, str]] = []
        buf: list[str] = []

        def _flush_block() -> None:
            if buf:
                blocks.append((current_speaker, " ".join(buf).strip()))
                buf.clear()

        for line in chunk.text.splitlines():
            stripped = line.strip()
            if not stripped:
                _flush_block()
                continue
            sp_match = _SPEAKER_PREFIX_RE.match(stripped)
            if sp_match:
                candidate_speaker = sp_match.group("speaker").strip()
                if len(candidate_speaker.split()) <= 5 and not candidate_speaker.endswith(")"):
                    _flush_block()
                    current_speaker = candidate_speaker
                    body = sp_match.group("body").strip()
                    if body:
                        buf.append(body)
                    continue
                if candidate_speaker.endswith("(cont.)"):
                    _flush_block()
                    current_speaker = candidate_speaker.replace("(cont.)", "").strip()
                    body = sp_match.group("body").strip()
                    if body:
                        buf.append(body)
                    continue
            buf.append(stripped)
        _flush_block()

        for speaker, block_text in blocks:
            for raw_sent in _SENTENCE_RE.split(block_text):
                sent = raw_sent.strip()
                if len(sent) < 20:
                    continue
                dedup_key = (chunk.metadata.source_document, sent)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                items.append(
                    _ExtractedSentence(
                        sentence=sent,
                        speaker=speaker,
                        quarter=chunk.metadata.quarter,
                        source_document=chunk.metadata.source_document,
                        source_page=chunk.metadata.source_page,
                        chunk_id=chunk.chunk_id,
                        similarity_score=chunk.similarity_score,
                    )
                )
    return items


def _query_terms(query: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
    return tokens - _STOPWORDS


def _is_broad_theme_query(query: str, analysis_type: AnalysisType) -> bool:
    """Return True when themes analysis asks a broad cross-quarter synthesis question."""
    if analysis_type != "themes":
        return False
    return not _query_terms(query) or bool(_BROAD_THEME_QUERY_RE.search(query))


def _is_query_supported(
    query: str,
    chunks: list[RetrievedChunk],
    sentences: list[_ExtractedSentence],
    effective_queries: tuple[str, ...] | None = None,
) -> bool:
    """Detect whether retrieved chunks actually address the user's query."""
    if not chunks or not sentences:
        return False

    max_sim = max(c.similarity_score for c in chunks)
    if effective_queries:
        combined_terms: set[str] = set()
        for q_text in effective_queries:
            combined_terms.update(_query_terms(q_text))
        combined_text = " ".join(c.text.lower() for c in chunks)
        matched_terms = sum(1 for t in combined_terms if t in combined_text)
        return (matched_terms >= 2 and max_sim >= 0.15) or max_sim >= 0.35

    terms = _query_terms(query)
    if not terms:
        return max_sim >= 0.15

    combined_text = " ".join(c.text.lower() for c in chunks)
    matched_terms = sum(1 for t in terms if t in combined_text)
    term_coverage = matched_terms / len(terms)

    # Require either direct query term overlap or meaningful semantic similarity
    return term_coverage > 0 or max_sim >= 0.35


def _analyze_grounded_extractive(
    query: str,
    analysis_type: AnalysisType,
    chunks: list[RetrievedChunk],
    effective_queries: tuple[str, ...] | None = None,
) -> QualitativeAnalysisOutput:
    """Deterministic, zero-hallucination qualitative analyzer over retrieved chunks."""
    sentences = _extract_sentences_from_chunks(chunks)
    quarters_analyzed = sorted(
        {c.metadata.quarter for c in chunks if c.metadata.quarter}
    )

    if not _is_query_supported(
        query, chunks, sentences, effective_queries=effective_queries
    ):
        return QualitativeAnalysisOutput(
            status="insufficient_evidence",
            query=query,
            analysis_type=analysis_type,
            quarters_analyzed=quarters_analyzed,
            summary=(
                "Insufficient evidence in the retrieved earnings-call transcripts "
                f"to reliably answer: '{query}'."
            ),
            sentiment=SentimentAssessment(
                sentiment="insufficient_evidence",
                confidence=0.0,
                rationale="Retrieved transcript excerpts lacked relevant evidence for the query.",
                signals_observed=[],
                evidence=[],
            ),
            retrieved_chunks_count=len(chunks),
            warnings=["Insufficient relevant transcript evidence for this query."],
        )

    findings: list[QualitativeFinding] = []
    forward_statements: list[ForwardLookingStatement] = []
    risks: list[QualitativeFinding] = []
    opportunities: list[QualitativeFinding] = []

    # 1. Extract forward-looking statements, risks, and opportunities
    for item in sentences:
        conf = round(min(0.95, max(0.55, 0.55 + item.similarity_score * 0.4)), 2)

        if _FORWARD_MARKERS.search(item.sentence):
            forward_statements.append(
                ForwardLookingStatement(
                    statement=item.sentence,
                    quarter=item.quarter,
                    speaker=item.speaker,
                    source_document=item.source_document,
                    source_page=item.source_page,
                    chunk_id=item.chunk_id,
                    evidence=item.sentence,
                    confidence=conf,
                )
            )

        for risk_label, risk_re in _RISK_PATTERNS:
            if risk_re.search(item.sentence) and not _NEGATED_RISK_RE.search(item.sentence):
                risks.append(
                    QualitativeFinding(
                        finding=f"Management highlighted {risk_label.replace('_', ' ')}: {item.sentence}",
                        finding_type="direct_management_statement",
                        evidence=item.sentence,
                        source_document=item.source_document,
                        source_page=item.source_page,
                        chunk_id=item.chunk_id,
                        quarter=item.quarter,
                        speaker=item.speaker,
                        confidence=conf,
                    )
                )
                break

        for opp_label, opp_re in _OPPORTUNITY_PATTERNS:
            if opp_re.search(item.sentence):
                opportunities.append(
                    QualitativeFinding(
                        finding=f"Management noted {opp_label.replace('_', ' ')} opportunity: {item.sentence}",
                        finding_type="direct_management_statement",
                        evidence=item.sentence,
                        source_document=item.source_document,
                        source_page=item.source_page,
                        chunk_id=item.chunk_id,
                        quarter=item.quarter,
                        speaker=item.speaker,
                        confidence=conf,
                    )
                )
                break

    # 2. Identify recurring themes across quarters (only recurring when >= 2 quarters)
    recurring_themes: list[RecurringTheme] = []
    for theme_name, theme_desc, theme_re in _THEME_BUCKETS:
        matched_items = [s for s in sentences if theme_re.search(s.sentence)]
        if not matched_items:
            continue
        quarters_with_theme = sorted(
            {s.quarter for s in matched_items if s.quarter}
        )
        scope = (
            "recurring_multi_quarter"
            if len(quarters_with_theme) >= 2
            else "single_quarter_observation"
        )

        # Pick up to 1 representative evidence quote per quarter (up to 4 total)
        ev_by_q: dict[str, _ExtractedSentence] = {}
        for m in matched_items:
            q_key = m.quarter or m.source_document
            if q_key not in ev_by_q:
                ev_by_q[q_key] = m

        supporting = [
            QualitativeFinding(
                finding=f"{theme_name} observed in {ev.quarter or ev.source_document}.",
                finding_type="inferred_theme",
                evidence=ev.sentence,
                source_document=ev.source_document,
                source_page=ev.source_page,
                chunk_id=ev.chunk_id,
                quarter=ev.quarter,
                speaker=ev.speaker,
                confidence=round(min(0.92, 0.6 + 0.1 * len(quarters_with_theme)), 2),
            )
            for ev in list(ev_by_q.values())[:4]
        ]

        recurring_themes.append(
            RecurringTheme(
                theme=theme_name,
                theme_scope=scope,
                quarters_observed=quarters_with_theme,
                description=theme_desc,
                supporting_evidence=supporting,
                confidence=round(min(0.95, 0.6 + 0.1 * len(quarters_with_theme)), 2),
            )
        )

    recurring_themes.sort(
        key=lambda t: (
            t.theme_scope == "recurring_multi_quarter",
            len(t.quarters_observed),
            len(t.supporting_evidence),
        ),
        reverse=True,
    )

    # 3. Build nuanced management sentiment assessment
    pos_hits = [s for s in sentences if _POSITIVE_SIGNALS.search(s.sentence)]
    caution_hits = [s for s in sentences if _CAUTION_SIGNALS.search(s.sentence)]
    signals_observed: list[str] = []
    for sig_name, sig_re in (
        ("ai_demand", _OPPORTUNITY_PATTERNS[0][1]),
        ("deal_pipeline", _OPPORTUNITY_PATTERNS[1][1]),
        ("margin_outlook", _THEME_BUCKETS[2][2]),
        ("macro_uncertainty", _RISK_PATTERNS[0][1]),
        ("client_spending", _RISK_PATTERNS[1][1]),
        ("pricing_pressure", _RISK_PATTERNS[2][1]),
        ("geographic_demand", _THEME_BUCKETS[5][2]),
        ("hiring", _THEME_BUCKETS[6][2]),
    ):
        if any(sig_re.search(s.sentence) for s in sentences):
            signals_observed.append(sig_name)

    pos_n, cau_n = len(pos_hits), len(caution_hits)
    sentiment_label: SentimentLabel
    if pos_n == 0 and cau_n == 0:
        sentiment_label = "neutral"
        sent_conf = 0.5
        rationale = (
            "Management commentary is largely factual without strong optimistic or cautious qualifiers."
        )
    elif pos_n > 0 and cau_n > 0:
        if pos_n >= cau_n * 1.5:
            sentiment_label = "cautiously_optimistic"
            rationale = (
                f"Management highlights constructive demand/pipeline signals ({pos_n} positive indicators) "
                f"tempered by explicit caution/macro commentary ({cau_n} cautious indicators)."
            )
        elif cau_n >= pos_n * 1.5:
            sentiment_label = "cautious"
            rationale = (
                f"Cautionary commentary ({cau_n} indicators) outweighs positive signals ({pos_n} indicators)."
            )
        else:
            sentiment_label = "mixed"
            rationale = (
                f"Balanced mix of positive outlook statements ({pos_n}) and cautionary remarks ({cau_n})."
            )
        sent_conf = round(min(0.9, 0.65 + 0.03 * (pos_n + cau_n)), 2)
    elif pos_n > 0:
        sentiment_label = "optimistic"
        sent_conf = round(min(0.9, 0.65 + 0.04 * pos_n), 2)
        rationale = f"Management tone is consistently constructive across {pos_n} retrieved statements."
    else:
        sentiment_label = "cautious"
        sent_conf = round(min(0.9, 0.65 + 0.04 * cau_n), 2)
        rationale = f"Management tone reflects caution across {cau_n} retrieved statements."

    sentiment_evidence = [
        QualitativeFinding(
            finding="Supporting statement for management sentiment.",
            finding_type="direct_management_statement",
            evidence=s.sentence,
            source_document=s.source_document,
            source_page=s.source_page,
            chunk_id=s.chunk_id,
            quarter=s.quarter,
            speaker=s.speaker,
            confidence=sent_conf,
        )
        for s in (pos_hits[:2] + caution_hits[:2])
    ]

    # 4. Assemble primary findings prioritized by analysis_type and query relevance
    terms = _query_terms(query)
    scored_sentences = sorted(
        sentences,
        key=lambda s: (
            sum(1 for t in terms if t in s.sentence.lower()),
            s.similarity_score,
        ),
        reverse=True,
    )

    if analysis_type == "risks" and risks:
        findings = list(risks[:6])
    elif analysis_type == "opportunities" and opportunities:
        findings = list(opportunities[:6])
    elif analysis_type == "forward_outlook" and forward_statements:
            findings = [
            QualitativeFinding(
                finding=f"Forward-looking statement: {f.statement}",
                finding_type="direct_management_statement",
                evidence=f.evidence,
                source_document=f.source_document,
                source_page=f.source_page,
                chunk_id=f.chunk_id,
                quarter=f.quarter,
                speaker=f.speaker,
                confidence=f.confidence,
            )
            for f in forward_statements[:6]
        ]
    elif analysis_type == "themes" and recurring_themes:
        for theme in recurring_themes[:5]:
            if theme.supporting_evidence:
                ev = theme.supporting_evidence[0]
                findings.append(
                    QualitativeFinding(
                        finding=f"[{theme.theme_scope}] {theme.theme} across {', '.join(theme.quarters_observed) or 'unknown quarter'}.",
                        finding_type="inferred_theme",
                        evidence=ev.evidence,
                        source_document=ev.source_document,
                        source_page=ev.source_page,
                        chunk_id=ev.chunk_id,
                        quarter=ev.quarter,
                        speaker=ev.speaker,
                        confidence=theme.confidence,
                    )
                )
    else:
        for s in scored_sentences[:6]:
            findings.append(
                QualitativeFinding(
                    finding=s.sentence,
                    finding_type="direct_management_statement",
                    evidence=s.sentence,
                    source_document=s.source_document,
                    source_page=s.source_page,
                    chunk_id=s.chunk_id,
                    quarter=s.quarter,
                    speaker=s.speaker,
                    confidence=round(min(0.95, max(0.55, 0.55 + s.similarity_score * 0.4)), 2),
                )
            )

    recurring_names = [
        t.theme for t in recurring_themes if t.theme_scope == "recurring_multi_quarter"
    ]
    summary_parts = [
        f"Analyzed {len(chunks)} retrieved transcript excerpt(s) across quarters: {', '.join(quarters_analyzed) or 'unspecified'}."
    ]
    if recurring_names:
        summary_parts.append(f"Recurring multi-quarter themes: {', '.join(recurring_names[:3])}.")
    summary_parts.append(f"Overall management sentiment appears {sentiment_label.replace('_', ' ')}.")

    return QualitativeAnalysisOutput(
        status="completed",
        query=query,
        analysis_type=analysis_type,
        quarters_analyzed=quarters_analyzed,
        summary=" ".join(summary_parts),
        sentiment=SentimentAssessment(
            sentiment=sentiment_label,
            confidence=sent_conf,
            rationale=rationale,
            signals_observed=signals_observed,
            evidence=sentiment_evidence,
        ),
        findings=findings,
        recurring_themes=recurring_themes,
        forward_looking_statements=forward_statements[:8],
        risks=risks[:6],
        opportunities=opportunities[:6],
        retrieved_chunks_count=len(chunks),
        warnings=[],
    )


def _validate_and_ground_output(
    output: QualitativeAnalysisOutput,
    chunks: list[RetrievedChunk],
) -> QualitativeAnalysisOutput:
    """Strip any LLM-hallucinated items whose evidence does not exist in retrieved chunks."""
    warnings = list(output.warnings)
    dropped = 0

    def _filter_findings(items: list[QualitativeFinding]) -> list[QualitativeFinding]:
        nonlocal dropped
        kept: list[QualitativeFinding] = []
        for item in items:
            if _evidence_exists_in_chunks(item.evidence, chunks):
                kept.append(item)
            else:
                dropped += 1
        return kept

    output.findings = _filter_findings(output.findings)
    output.risks = _filter_findings(output.risks)
    output.opportunities = _filter_findings(output.opportunities)
    output.sentiment.evidence = _filter_findings(output.sentiment.evidence)

    valid_fwd: list[ForwardLookingStatement] = []
    for stmt in output.forward_looking_statements:
        if _evidence_exists_in_chunks(stmt.evidence, chunks):
            valid_fwd.append(stmt)
        else:
            dropped += 1
    output.forward_looking_statements = valid_fwd

    valid_themes: list[RecurringTheme] = []
    for theme in output.recurring_themes:
        theme.supporting_evidence = _filter_findings(theme.supporting_evidence)
        unique_q = sorted(
            {
                ev.quarter
                for ev in theme.supporting_evidence
                if ev.quarter
            }
        )
        theme.quarters_observed = unique_q
        theme.theme_scope = (
            "recurring_multi_quarter"
            if len(unique_q) >= 2
            else "single_quarter_observation"
        )
        if theme.supporting_evidence:
            valid_themes.append(theme)
    output.recurring_themes = valid_themes

    if dropped:
        warnings.append(
            f"Removed {dropped} item(s) whose evidence could not be verified in retrieved chunks."
        )

    if (
        output.status == "completed"
        and not output.findings
        and not output.risks
        and not output.opportunities
        and not output.forward_looking_statements
        and not output.recurring_themes
    ):
        output.status = "insufficient_evidence"
        warnings.append(
            "Downgraded to insufficient_evidence because no findings passed grounding verification."
        )

    output.warnings = warnings
    output.retrieved_chunks_count = len(chunks)
    return output


class QualitativeAnalysisTool(BaseTool):
    """LangChain tool for RAG-based qualitative analysis of TCS earnings-call transcripts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "QualitativeAnalysisTool"
    description: str = (
        "Analyze TCS earnings-call transcripts using semantic RAG search to identify "
        "recurring themes across quarters, management sentiment, forward-looking statements, "
        "risks, and opportunities with verbatim source evidence."
    )
    args_schema: type[BaseModel] = QualitativeAnalysisInput
    rag_pipeline: TranscriptRAGPipeline | None = Field(default=None, exclude=True)
    llm_provider: LLMProvider | None = Field(default=None, exclude=True)
    settings: Settings | None = Field(default=None, exclude=True)

    def _get_pipeline(self) -> TranscriptRAGPipeline:
        if self.rag_pipeline is not None:
            return self.rag_pipeline
        return TranscriptRAGPipeline(settings=self.settings or get_settings())

    def _retrieve_balanced_chunks(
        self,
        pipeline: TranscriptRAGPipeline,
        query: str,
        quarters: list[str] | None,
        top_k: int,
        analysis_type: AnalysisType,
    ) -> tuple[list[RetrievedChunk], tuple[str, ...] | None]:
        """Retrieve relevant chunks balanced across quarters.

        For broad recurring-theme questions, fans out across focused domain sub-queries
        so every quarter's recurring topics are grounded via real similarity matches
        rather than lowering retrieval thresholds.
        """
        use_theme_subqueries = _is_broad_theme_query(query, analysis_type)
        queries_to_run: tuple[str, ...] = (
            _RECURRING_THEME_SUBQUERIES if use_theme_subqueries else (query,)
        )
        effective_queries = _RECURRING_THEME_SUBQUERIES if use_theme_subqueries else None
        target_k = max(top_k * 2, 15) if use_theme_subqueries else top_k

        by_chunk_id: dict[str, RetrievedChunk] = {}
        if quarters:
            per_q = 2 if use_theme_subqueries else max(2, top_k // max(1, len(quarters)))
            for sub_q in queries_to_run:
                for q in quarters:
                    for ch in pipeline.retrieve(
                        query=sub_q, top_k=per_q, filters={"quarter": q}
                    ):
                        prev = by_chunk_id.get(ch.chunk_id)
                        if prev is None or ch.similarity_score > prev.similarity_score:
                            by_chunk_id[ch.chunk_id] = ch
        else:
            per_query_k = max(4, top_k) if use_theme_subqueries else (
                max(top_k, 12) if analysis_type in {"themes", "general"} else top_k
            )
            for sub_q in queries_to_run:
                for ch in pipeline.retrieve(query=sub_q, top_k=per_query_k, filters=None):
                    prev = by_chunk_id.get(ch.chunk_id)
                    if prev is None or ch.similarity_score > prev.similarity_score:
                        by_chunk_id[ch.chunk_id] = ch

        candidates = sorted(
            by_chunk_id.values(), key=lambda c: c.similarity_score, reverse=True
        )
        if len(candidates) <= target_k:
            return candidates, effective_queries

        # Balance across distinct quarters while preserving top similarity chunks
        by_quarter: dict[str, list[RetrievedChunk]] = defaultdict(list)
        for ch in candidates:
            by_quarter[ch.metadata.quarter or "__unknown__"].append(ch)

        if len(by_quarter) <= 1:
            return candidates[:target_k], effective_queries

        balanced: list[RetrievedChunk] = []
        seen: set[str] = set()
        # Round-robin pick best per quarter up to target_k
        max_rounds = max(len(v) for v in by_quarter.values())
        for r_idx in range(max_rounds):
            for q_key in sorted(by_quarter.keys()):
                q_list = by_quarter[q_key]
                if r_idx < len(q_list):
                    ch = q_list[r_idx]
                    if ch.chunk_id not in seen:
                        seen.add(ch.chunk_id)
                        balanced.append(ch)
                        if len(balanced) >= target_k:
                            return balanced, effective_queries
        return balanced[:target_k], effective_queries

    def analyze(
        self,
        query: str,
        quarters: list[str] | None = None,
        top_k: int = 6,
        analysis_type: AnalysisType = "general",
    ) -> QualitativeAnalysisOutput:
        """Execute RAG retrieval and grounded qualitative analysis."""
        pipeline = self._get_pipeline()
        chunks, effective_queries = self._retrieve_balanced_chunks(
            pipeline=pipeline,
            query=query,
            quarters=quarters,
            top_k=top_k,
            analysis_type=analysis_type,
        )

        if not chunks:
            return QualitativeAnalysisOutput(
                status="insufficient_evidence",
                query=query,
                analysis_type=analysis_type,
                quarters_analyzed=quarters or [],
                summary=(
                    "No matching earnings-call transcript chunks were found in the vector store. "
                    "Ingest transcripts via scripts/ingest_earnings_calls.py first."
                ),
                sentiment=SentimentAssessment(
                    sentiment="insufficient_evidence",
                    confidence=0.0,
                    rationale="No transcript chunks retrieved.",
                    signals_observed=[],
                    evidence=[],
                ),
                retrieved_chunks_count=0,
                warnings=["Vector store returned zero chunks for the query/filters."],
            )

        cfg = self.settings or get_settings()
        provider = self.llm_provider
        if provider is None and is_llm_configured(cfg):
            provider = create_llm_provider(cfg)

        if provider is not None:
            messages = [
                SystemMessage(content=QUALITATIVE_SYSTEM_PROMPT),
                HumanMessage(
                    content=build_qualitative_user_prompt(
                        query=query, analysis_type=analysis_type, chunks=chunks
                    )
                ),
            ]
            raw_output = provider.invoke_structured(messages, QualitativeAnalysisOutput)
            return _validate_and_ground_output(raw_output, chunks)

        return _analyze_grounded_extractive(
            query=query,
            analysis_type=analysis_type,
            chunks=chunks,
            effective_queries=effective_queries,
        )

    def _run(
        self,
        query: str,
        quarters: list[str] | None = None,
        top_k: int = 6,
        analysis_type: AnalysisType = "general",
        **_kwargs: Any,
    ) -> str:
        """Execute tool synchronously for LangChain callers and return JSON."""
        result = self.analyze(
            query=query,
            quarters=quarters,
            top_k=top_k,
            analysis_type=analysis_type,
        )
        return result.model_dump_json(indent=2)
