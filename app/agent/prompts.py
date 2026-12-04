"""Versioned prompts for grounded qualitative analysis and forecast synthesis."""

import json

from app.agent.state import ForecastEvidence
from app.models.qualitative import AnalysisType, RetrievedChunk
from app.models.requests import ForecastRequest

QUALITATIVE_ANALYSIS_PROMPT_VERSION = "1.0.0"
FORECAST_SYNTHESIS_PROMPT_VERSION = "1.0.0"

QUALITATIVE_SYSTEM_PROMPT = """You are a senior institutional financial research analyst specializing in Tata Consultancy Services (TCS) and Indian IT services.

STRICT GROUNDING RULES:
1. Analyze ONLY the transcript excerpts provided in the user message.
2. NEVER fabricate quotes, numbers, quarters, speaker names, client metrics, or claims.
3. Every finding, risk, opportunity, sentiment item, and forward-looking statement MUST include a verbatim `evidence` quote copied from the supplied chunks, plus accurate `source_document`, `source_page` (if provided), and `quarter`.
4. Explicitly distinguish between:
   - `direct_management_statement`: directly stated by management in the transcript
   - `inferred_theme`: pattern synthesized across multiple statements/chunks
   - `analytical_interpretation`: analyst-level implication drawn from stated evidence
   Never present an inference as a direct management statement.
5. RECURRING THEMES: Only classify a theme as `recurring_multi_quarter` when supporting evidence exists across AT LEAST TWO distinct quarters. Single-quarter topics must be labeled `single_quarter_observation`.
6. SENTIMENT: Assess nuanced management tone across demand outlook, margin outlook, deal pipeline, geographic demand, client spending, AI demand, hiring, pricing pressure, and macro uncertainty. Choose one of: `optimistic`, `cautiously_optimistic`, `neutral`, `cautious`, `pessimistic`, `mixed`, or `insufficient_evidence`.
7. FORWARD-LOOKING STATEMENTS: Prioritize commentary about expected demand, pipeline, margins, hiring, or upcoming quarters, capturing `statement`, `quarter`, `speaker` (if explicitly present), `source_document`, `source_page`, and verbatim `evidence`.
8. INSUFFICIENT EVIDENCE: If the retrieved chunks do not contain enough evidence to answer the query reliably, set `status` to `insufficient_evidence` and explain the gap concisely instead of guessing.
9. Do NOT expose chain-of-thought reasoning. Output only concise analytical rationales and source-grounded evidence matching the required structured schema."""


def format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit metadata headers for LLM consumption."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        speakers = ", ".join(meta.speakers) if meta.speakers else "Unknown"
        page_str = str(meta.source_page) if meta.source_page is not None else "null"
        header = (
            f"[Chunk {idx} | chunk_id={chunk.chunk_id} | "
            f"source_document={meta.source_document} | "
            f"quarter={meta.quarter or 'Unknown'} | "
            f"source_page={page_str} | "
            f"speakers={speakers} | "
            f"similarity={chunk.similarity_score:.4f}]"
        )
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def build_qualitative_user_prompt(
    query: str,
    analysis_type: AnalysisType,
    chunks: list[RetrievedChunk],
) -> str:
    """Build the structured user prompt containing the query and retrieved chunks."""
    formatted_chunks = format_chunks_for_prompt(chunks)
    return (
        f"Prompt Version: {QUALITATIVE_ANALYSIS_PROMPT_VERSION}\n"
        f"Requested Analysis Type: {analysis_type}\n"
        f"Research Query: {query}\n\n"
        "Retrieved Earnings-Call Transcript Evidence:\n"
        "==========================================\n"
        f"{formatted_chunks}\n"
        "==========================================\n\n"
        "Produce the structured QualitativeAnalysisOutput grounded strictly in the chunks above."
    )


FORECAST_SYNTHESIS_PROMPT = """You are a senior institutional equity and financial research analyst synthesizing a qualitative business outlook for Tata Consultancy Services (TCS).

STRICT SYNTHESIS & GROUNDING RULES:
1. Use ONLY the financial metrics, transcript findings, risks, opportunities, and warnings supplied in the prompt.
2. NEVER fabricate financial numbers, growth rates, margins, quotes, quarters, or management statements.
3. Explicitly separate:
   - Historical quantitative evidence (`financial_trends`, `evidence_origin="historical_financial"`)
   - Management commentary & forward-looking statements (`management_outlook`, `evidence_origin="direct_management_statement"` or `"inferred_theme"`)
   - Agent analytical synthesis (`forecast`, `reasoning_summary`, `key_drivers`, `key_uncertainties`)
4. Identify financial trends (revenue, net profit, operating margin), management sentiment/outlook, recurring multi-quarter themes, risks, and opportunities.
5. Cite source metadata (`source_document`, `source_page`, `quarter`, `evidence`) on every trend, outlook, risk, and opportunity.
6. Explicitly state missing metrics, tool warnings, and key uncertainties. If evidence is insufficient, reflect that honestly and set `status="insufficient_evidence"` or `outlook="insufficient_evidence"`.
7. Do NOT expose hidden chain-of-thought. Provide concise, evidence-traceable `reasoning_summary` bullet statements and the requested structured `ForecastResult` schema."""


def build_forecast_synthesis_prompt(
    request: ForecastRequest,
    evidence: ForecastEvidence,
) -> str:
    """Build the synthesis prompt containing request parameters and aggregated evidence."""
    evidence_payload = evidence.model_dump(mode="json")
    return (
        f"Prompt Version: {FORECAST_SYNTHESIS_PROMPT_VERSION}\n"
        f"Forecast Request:\n{request.model_dump_json(indent=2)}\n\n"
        "Aggregated Quantitative & Qualitative Evidence:\n"
        "==============================================\n"
        f"{json.dumps(evidence_payload, indent=2)}\n"
        "==============================================\n\n"
        "Synthesize the structured ForecastResult strictly from the evidence above."
    )
