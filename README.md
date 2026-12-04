# TCS Financial Forecasting Agent

An evidence-grounded AI financial analysis backend built with **FastAPI**, **LangChain**, **PyMuPDF**, **FAISS**, **Sentence Transformers**, **Pydantic v2**, and **MySQL 8.0**. The service analyzes official Tata Consultancy Services (TCS) quarterly financial press releases and earnings-call transcripts to produce a structured, source-traceable qualitative business outlook for an upcoming quarter.

---

## Table of Contents

- [Project Overview & Objectives](#project-overview--objectives)
- [Main Features](#main-features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Technology Stack & Design Rationale](#technology-stack--design-rationale)
- [Core Tools](#core-tools)
  - [1. `FinancialDataExtractorTool` & PDF Extraction Workflow](#1-financialdataextractortool--pdf-extraction-workflow)
  - [2. `QualitativeAnalysisTool` & Earnings-Call RAG Workflow](#2-qualitativeanalysistool--earnings-call-rag-workflow)
- [Agent Orchestration & Master Prompts](#agent-orchestration--master-prompts)
- [Guardrails, Evidence Validation & Confidence Calibration](#guardrails-evidence-validation--confidence-calibration)
- [Real TCS Data Sources & Provenance](#real-tcs-data-sources--provenance)
- [Installation, Configuration & Running Locally](#installation-configuration--running-locally)
- [API Reference & Examples](#api-reference--examples)
- [MySQL 8.0 Setup & Verified Persistence Workflow](#mysql-80-setup--verified-persistence-workflow)
- [Verified Test & Integration Results](#verified-test--integration-results)
- [Limitations, Trade-Offs & Future Improvements](#limitations-trade-offs--future-improvements)

---

## Project Overview & Objectives

Financial analysis agents frequently fail in two ways: they fabricate missing numbers or quotes, or they blur historical reported facts together with forward-looking speculation. This project addresses both issues with an evidence-first, deterministic-by-default pipeline designed specifically around TCS's quarterly Ind-AS/IFRS press releases and earnings conference call transcripts.

**Primary Objectives:**
- Extract core quantitative financial metrics (`total_revenue`, `revenue_growth`, `net_profit`, `net_profit_growth`, `operating_margin`, `operating_margin_change`) strictly from source PDFs without inventing or cross-propagating missing values.
- Index earnings conference call transcripts into a local vector store and analyze management commentary across multiple quarters using retrieval-augmented generation (RAG).
- Separate historical quantitative trends, verbatim management statements, recurring multi-quarter themes, and agent synthesis inside a strongly typed Pydantic JSON contract (`ForecastResult`).
- Persist every forecast request, outcome, latency, and sanitized failure to **MySQL 8.0** via **SQLAlchemy 2.x** with resilient fallback if the database is temporarily unreachable.

---

## Main Features

- **Controlled Orchestration**: Bounded `ForecastOrchestrator` (`MAX_TOOL_CALLS = 6`) with in-run deduplication caching, explicit focus-to-query mapping, and graceful partial degradation on tool failures.
- **Evidence-First Financial Extraction**: Layered table parsing -> narrative pattern extraction -> optional evidence-verified LLM fallback; preserves `growth_basis` (`yoy`, `qoq`, `unknown`) and reports missing figures as `unavailable`.
- **Speaker-Aware Transcript RAG**: Preserves speaker turns (`CEO`, `CFO`, executive & analyst names), PDF page numbers, chunk IDs, and quarter metadata across a local FAISS `IndexFlatIP` store.
- **Multi-Quarter Theme Rule & Multi-Subquery Retrieval**: Broad recurring-theme queries fan out across focused domain queries rather than blindly lowering similarity thresholds, and only classify a theme as `recurring_multi_quarter` when supported across at least **2 distinct quarters**.
- **Dual Synthesis Modes**: Supports OpenAI-compatible structured LLM output via LangChain (`LLM_PROVIDER=openai`) or deterministic zero-API-key grounded synthesis (`LLM_PROVIDER=none` or placeholder key).
- **Full Source Provenance**: Traces citations back to `source_document`, `source_page`, `chunk_id`, `quarter`, `speaker`, `source_url`, `retrieved_at`, and file `sha256`.
- **MySQL 8.0 Request/Response Logging**: Persists structured `request_json`, `response_json`, status lifecycle, timestamps, and duration (`duration_ms`) in `forecast_logs`.

---

## Architecture

```text
HTTP Client (PowerShell / curl / Swagger UI)
   │
   ▼
FastAPI Layer (app/main.py, app/api/health.py, app/api/forecast.py)
   │  • Request validation (Pydantic) & UUID X-Request-ID assignment
   │
   ▼
MySQL Initial Log (app/db/repository.py -> forecast_logs [status="processing"])
   │
   ▼
ForecastService (app/services/forecast_service.py)
   │
   ▼
ForecastOrchestrator (app/agent/orchestrator.py) [MAX_TOOL_CALLS = 6]
   ├──► FinancialDataExtractorTool ──► PyMuPDF JSONs (data/financial_reports/processed/)
   └──► QualitativeAnalysisTool    ──► FAISS RAG Index (data/vector_store/tcs_earnings_calls/)
   │
   ▼
ForecastEvidence Aggregation (app/agent/state.py)
   │  • Separates historical metrics, direct quotes, themes, risks, opportunities
   │  • Attaches SHA-256, source_url, retrieved_at & chunk_id provenance
   │
   ▼
Synthesis & Guardrails
   │  • Configured LLM (FORECAST_SYNTHESIS_PROMPT) OR deterministic synthesis
   │  • No prior-quarter growth propagation, calibrated confidence cap (0.0–0.92)
   │
   ▼
ForecastResult (Pydantic v2 JSON) ──► MySQL Update (status, response_json, duration_ms)
```

---

## Project Structure

```text
tcs-financial-forecasting-agent/
├── app/
│   ├── __init__.py
│   ├── main.py                      # FastAPI app factory, lifespan logging, routers
│   ├── agent/
│   │   ├── llm_factory.py           # Modular LLMProvider interface & OpenAI provider
│   │   ├── orchestrator.py          # Controlled bounded agent workflow & guardrails
│   │   ├── prompts.py               # Versioned qualitative & forecast synthesis prompts
│   │   └── state.py                 # AgentState, ToolCallRecord, ForecastEvidence schemas
│   ├── api/
│   │   ├── forecast.py              # POST /api/v1/forecast route & dependency factories
│   │   └── health.py                # GET /health (and /api/v1/health) liveness route
│   ├── config/
│   │   └── settings.py              # Pydantic Settings loaded from environment / .env
│   ├── db/
│   │   ├── database.py              # SQLAlchemy 2.x engine builder & credential redaction
│   │   ├── models.py                # ForecastLog ORM table (`forecast_logs`)
│   │   └── repository.py            # CRUD & error-isolated persistence repository
│   ├── extraction/
│   │   ├── ingestion.py             # Quarterly financial ingestion & period detection
│   │   ├── metrics_extractor.py     # Multi-layer table/line metric extractor
│   │   └── parser.py                # PyMuPDF text/table parser & noise normalization
│   ├── models/
│   │   ├── financial.py             # Financial document & metric Pydantic schemas
│   │   ├── forecast.py              # ForecastResult, trends & provenance schemas
│   │   ├── qualitative.py           # Transcript chunk, RAG & finding schemas
│   │   └── requests.py              # ForecastRequest & quarter canonicalization
│   ├── rag/
│   │   ├── chunker.py               # Speaker- & paragraph-aware chunker
│   │   ├── embeddings.py            # SentenceTransformers / OpenAI embedding providers
│   │   ├── pipeline.py              # End-to-end transcript ingestion, indexing & retrieval
│   │   └── vector_store.py          # LocalFAISSVectorStore (`IndexFlatIP`) persistence
│   ├── services/
│   │   └── forecast_service.py      # Thin application service delegating to orchestrator
│   ├── sources/
│   │   ├── document_downloader.py   # Retrying HTTP downloader, PDF validation & manifest
│   │   └── tcs_sources.py           # Registry of official TCS Investor Relations URLs
│   ├── tools/
│   │   ├── financial_extractor.py   # LangChain FinancialDataExtractorTool
│   │   └── qualitative_analyzer.py  # LangChain QualitativeAnalysisTool
│   └── utils/
│       └── logging.py               # Single-line structured JSON logging formatter
├── scripts/
│   ├── fetch_tcs_documents.py       # CLI to download real TCS PDFs & write manifest
│   ├── ingest_documents.py          # CLI to parse & normalize raw financial reports
│   ├── ingest_earnings_calls.py     # CLI to ingest transcripts & rebuild FAISS index
│   └── init_db.py                   # CLI to create `forecast_logs` table safely
├── data/                            # Local data & generated artifacts (excluded from Git via .gitignore)
│   ├── financial_reports/raw/       # (.gitkeep tracked; downloaded PDFs ignored)
│   ├── financial_reports/processed/ # (.gitkeep tracked; extracted JSONs ignored)
│   ├── earnings_calls/raw/          # (.gitkeep tracked; transcript PDFs ignored)
│   ├── earnings_calls/processed/    # (.gitkeep tracked; normalized JSONs ignored)
│   └── vector_store/                # (.gitkeep tracked; FAISS index files ignored)
├── tests/
│   ├── conftest.py
│   ├── test_agent.py                # Orchestration, budgets, trends & provenance tests
│   ├── test_api_forecast.py         # FastAPI route, error codes & DB fallback tests
│   ├── test_database.py             # ORM schema, URL builder & SQLite repository tests
│   ├── test_extraction.py           # PDF parsing, tables, metrics & grounding tests
│   ├── test_health.py               # Health endpoint checks
│   ├── test_rag.py                  # Chunking, embeddings, FAISS & recurring-theme tests
│   └── test_sources.py              # Source specs, downloader dedup & offline smoke tests
├── .env.example                     # Safe configuration template with placeholders
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Technology Stack & Design Rationale

| Component | Technology | Why Selected |
| :--- | :--- | :--- |
| **Language & Runtime** | Python `3.11+` (supports `3.10+`) | Native typing (`\|` union syntax), strong AI/PDF ecosystem, async ASGI compatibility. |
| **Web API Framework** | `FastAPI` + `Uvicorn` | Automatic OpenAPI/Swagger generation, native Pydantic validation, clean dependency injection. |
| **Agent & Tooling** | `LangChain` (`langchain-core`, `langchain-openai`) | Standardized `BaseTool` definitions, structured message formatting, modular `.with_structured_output()` binding without an uncontrolled ReAct loop. |
| **LLM Integration** | OpenAI-compatible (`ChatOpenAI`, default `gpt-4o-mini`) + deterministic mode | Config-driven via `LLM_PROVIDER` & `LLM_API_KEY`; abstracted behind `LLMProvider` so additional providers can be added cleanly, while deterministic mode allows reproducible testing without API spend. |
| **PDF Parsing** | `PyMuPDF` (`pymupdf`) | Fast, reliable text and `find_tables()` extraction preserving page boundaries for multi-page Ind-AS statements and transcripts. |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-d) | Local CPU execution with zero paid embedding dependency and deterministic cosine search once cached; optional `OpenAIEmbeddingProvider` supported. |
| **Vector Store** | `FAISS` (`faiss-cpu`, `IndexFlatIP`) | Exact inner-product search over L2-normalized vectors with disk persistence (`index.faiss`, `chunks.json`) and zero extra database services. |
| **Schema & Config** | `Pydantic v2` + `pydantic-settings` | Enforces strict types, validators (`unavailable` metrics cannot hold numbers), and `.env` validation. |
| **Relational Persistence** | `SQLAlchemy 2.x` + `PyMySQL` + `MySQL 8.0` | Production-grade JSON column logging (`request_json`, `response_json`) with indexed lookup fields and clean SQLite compatibility in offline unit tests. |
| **Testing** | `Pytest` + `httpx` / `TestClient` | Deterministic offline unit/API tests covering extraction, RAG, orchestration, schemas, and DB logging. |

---

## Core Tools

### 1. `FinancialDataExtractorTool` & PDF Extraction Workflow

- **Location**: [`app/tools/financial_extractor.py`](file:///e:/personal/tcs-financial-forecasting-agent/app/tools/financial_extractor.py)
- **Inputs (`FinancialExtractorInput`)**:
  - `quarters` (`int`, default `3`, range `1..12`): number of most recent processed quarters to inspect.
  - `quarter_labels` (`list[str] | None`): explicit quarters such as `["Q4 FY26", "Q1 FY27", "Q2 FY27"]`.
  - `document_names` (`list[str] | None`): optional filename/document ID filter.
  - `metrics` (`list[str] | None`): defaults to `CORE_FINANCIAL_METRICS` (`total_revenue`, `revenue_growth`, `net_profit`, `net_profit_growth`, `operating_margin`, `operating_margin_change`); also supports `operating_profit`, `total_contract_value`, and `basic_eps`.
  - `growth_basis` (`"yoy" | "qoq" | "any"`).
- **Outputs (`FinancialExtractionOutput`)**: Returns typed `QuarterFinancialReport` records containing `ExtractedMetric` objects with `status` (`extracted | uncertain | unavailable`), `value`, `unit`, `growth_basis`, `period` (`QuarterPeriod` separating fiscal vs calendar quarters), `source_document`, `source_page`, verbatim `evidence`, `confidence`, and `extraction_method`.

**Financial PDF Extraction Pipeline (`app/extraction/`):**
1. **`parser.py`**: Opens PDFs with PyMuPDF (`parse_pdf_document`), rejects empty/corrupt/password-protected files cleanly, normalizes whitespace and Unicode ligatures (`ﬀ`–`ﬄ`), and extracts structured tables per page (`find_tables()`).
2. **`ingestion.py`**: Scans `data/financial_reports/raw/` (`.pdf`, `.txt`, `.md`), detects fiscal vs calendar quarters (`Q4 FY26`, `4QFY26`, `quarter ending March 31, 2026`), enriches provenance from `data/sources_manifest.json`, and saves SHA-256-deduplicated JSON artifacts to `data/financial_reports/processed/`.
3. **`metrics_extractor.py`**: Runs three ordered layers per metric:
   - **Layer 1 (`deterministic_table`)**: Matches multi-row column headers to the document's quarter/period end date, skips full-year-only tables on quarterly reports, prefers `INR crore` Ind-AS tables over `INR million`, and avoids false positives via excluded phrases (`annualized`, `ai revenue`, `net cash`, `fy26`/`fy27`).
   - **Layer 2 (`deterministic_pattern`)**: Scans narrative highlight lines after the matched label segment (`_extract_from_lines`) and multi-clause inline lines (`_extract_inline_growth_or_margin_change`), guarding against cross-clause YoY/QoQ contamination and wrapped line suffixes (e.g., `QoQ*`).
   - **Layer 3 (`llm_assisted`, optional)**: Verifies any LLM candidate verbatim against `document.full_text` and numeric tokens before accepting it. Missing figures become `status="unavailable"`, `value=None`.

---

### 2. `QualitativeAnalysisTool` & Earnings-Call RAG Workflow

- **Location**: [`app/tools/qualitative_analyzer.py`](file:///e:/personal/tcs-financial-forecasting-agent/app/tools/qualitative_analyzer.py)
- **Inputs (`QualitativeAnalysisInput`)**:
  - `query` (`str`): qualitative research question.
  - `quarters` (`list[str] | None`): optional fiscal quarter filter.
  - `top_k` (`int`, `1..30`, default `6`): chunk retrieval budget.
  - `analysis_type`: `"themes" | "sentiment" | "forward_outlook" | "risks" | "opportunities" | "general"`.
- **Outputs (`QualitativeAnalysisOutput`)**: Returns `status` (`completed | insufficient_evidence`), `summary`, `sentiment` (`SentimentAssessment`), `findings`, `recurring_themes` (`RecurringTheme`), `forward_looking_statements`, `risks`, `opportunities`, `retrieved_chunks_count`, and `warnings`.

**End-to-End Transcript RAG Workflow (`app/rag/`):**
1. **Transcript Ingestion (`pipeline.py`)**: Reads `.txt`, `.md`, and `.pdf` transcripts from `data/earnings_calls/raw/`, preserves page numbers for PDFs (`null` for `.txt`/`.md`), detects company/quarter/date metadata, enriches manifest provenance, and writes normalized `ProcessedTranscript` JSONs to `data/earnings_calls/processed/`. Raw files are never modified.
2. **Speaker- & Paragraph-Aware Chunking (`chunker.py`)**: Groups speaker prefixes (`CEO:`, `K Krithivasan:`, `Samir Seksaria:`, `Vibhor Singhal:`, etc.) with their statements (`target_tokens=650`, `max_tokens=950`, `overlap_tokens=120`) without splitting mid-sentence, generating unique `chunk_id`s such as `tcs_q2_fy27_transcript::chunk_0011`.
3. **Embeddings (`embeddings.py`)**: Encodes chunks with `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized; configurable to `openai`).
4. **FAISS Indexing (`vector_store.py`)**: Stores normalized vectors in `faiss.IndexFlatIP` under `data/vector_store/tcs_earnings_calls/` (`index.faiss`, `chunks.json`, `index_meta.json`). Supports exact metadata filtering by `quarter` over the full vector set before applying `top_k`.
5. **Retrieval & Broad Theme Fan-Out (`qualitative_analyzer.py`)**:
   - Focused questions execute balanced per-quarter semantic retrieval (`TranscriptRAGPipeline.retrieve`).
   - Broad recurring-theme questions (`_is_broad_theme_query`, such as `"What recurring themes appear across the selected quarters?"` with `analysis_type="themes"`) fan out across five curated domain queries (AI/cloud, deal pipeline/TCV, margins/cost execution, macro/discretionary caution, and geography/verticals) balanced round-robin across quarters, rather than lowering similarity thresholds.
6. **Grounded Analysis**: Uses either the configured LLM (`QUALITATIVE_SYSTEM_PROMPT` + `_validate_and_ground_output`, which drops any quote not verified in retrieved chunks) or the deterministic grounded extractive analyzer (rejoining PDF-wrapped sentences, filtering negated risk phrases like `"no pricing pressure"`, and enforcing `len(unique_quarters) >= 2` for `recurring_multi_quarter`). Returns `insufficient_evidence` when the index is empty or excerpts do not support the query.

---

## Agent Orchestration & Master Prompts

`ForecastOrchestrator` (`app/agent/orchestrator.py`) uses a deterministic state machine (`AgentState`) capped at `MAX_TOOL_CALLS = 6`:
1. Calls `FinancialDataExtractorTool` once for all selected quarters and `CORE_FINANCIAL_METRICS` (1 call).
2. Maps requested `analysis_focus` values (`revenue`, `margin`, `profit`, `management_outlook`, `themes`, `risks`, `opportunities`) to up to 5 deduplicated `QualitativeAnalysisTool` queries (with `"margin"` and `"profit"` unified under one profitability query so all 7 focus areas fit within `MAX_TOOL_CALLS = 6`).
3. Aggregates quantitative metrics and qualitative findings into `ForecastEvidence`, loads verified document provenance (`sha256`, `source_url`, `retrieved_at`), computes historical trends without cross-quarter metric propagation, and runs synthesis (configured LLM if `LLM_PROVIDER=openai` with a valid key, or `_synthesize_deterministic` otherwise).

### Master Prompts (`app/agent/prompts.py`)

Both system prompts are versioned (`QUALITATIVE_ANALYSIS_PROMPT_VERSION = "1.0.0"`, `FORECAST_SYNTHESIS_PROMPT_VERSION = "1.0.0"`).

**1. Qualitative Analysis System Prompt (`QUALITATIVE_SYSTEM_PROMPT`):**
- Instructs the model to act as a senior institutional financial research analyst for TCS and analyze **only** the supplied retrieved chunks.
- Prohibits fabricating quotes, numbers, quarters, speaker names, or claims, requiring verbatim `evidence`, `source_document`, `source_page`, and `quarter`.
- Enforces explicit typing across `direct_management_statement`, `inferred_theme`, and `analytical_interpretation`, requires `>= 2` distinct quarters for `recurring_multi_quarter`, requires `status="insufficient_evidence"` on weak evidence, and forbids exposing chain-of-thought.

**2. Master Forecast Synthesis Prompt (`FORECAST_SYNTHESIS_PROMPT`):**
```text
You are a senior institutional equity and financial research analyst synthesizing a qualitative business outlook for Tata Consultancy Services (TCS).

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
7. Do NOT expose hidden chain-of-thought. Provide concise, evidence-traceable `reasoning_summary` bullet statements and the requested structured `ForecastResult` schema.
```

Together with `build_forecast_synthesis_prompt(request, evidence)`, this guarantees that historical financial evidence, verbatim management commentary, and analytical synthesis remain cleanly separated in the final JSON response.

---

## Guardrails, Evidence Validation & Confidence Calibration

- **No Cross-Quarter Metric Propagation**: In `ForecastOrchestrator._compute_financial_trends`, latest-quarter growth/margin comparisons are accepted **only** from the latest analyzed quarter (`target_p_key`), and only when `status == "extracted"` and `growth_basis` is explicitly `"yoy"` or `"qoq"`. Prior-quarter growth rates (e.g., `Q1 FY27` Net Income `+8.5% YoY` or `Q4 FY26` Margin `+10 bps QoQ`) are never carried forward onto `Q2 FY27`; missing comparisons report `unavailable` and emit warnings.
- **LLM Quote & Number Grounding**: `_validate_llm_candidate` rejects LLM-extracted numbers not present verbatim in the document text, and `_validate_and_ground_output` strips any LLM finding whose quote does not match the retrieved transcript chunks.
- **Evidence Schema Validators**: `ExtractedMetric` rejects `status="unavailable"` items with non-null `value` or non-zero `confidence`, and requires verbatim `evidence` for numeric values. `QualitativeFinding` requires non-empty `evidence`, and `RecurringTheme` automatically downgrades single-quarter observations from `recurring_multi_quarter`.
- **Calibrated Confidence Scoring (`_compute_calibrated_confidence`)**:
  - Weighted score when both financial and qualitative evidence exist: `0.45 * fin_coverage + 0.40 * qual_score + 0.15` (with lower base weights `0.65 * fin_coverage` or `0.60 * qual_score` when one side is absent).
  - Applies adjustments: `+0.05` for `>= 3` quarters, `-0.15` for `< 2` quarters, `-0.12` when financial metric coverage `< 50%`, `-0.12` per failed tool call, and `-0.08` when historical trends conflict (e.g., improving revenue/profit alongside declining operating margin) or diverge from sentiment.
  - Clamped to `[0.05, 0.92]` (or `0.0` if no usable evidence exists). In LLM mode, `llm_result.forecast.confidence` is capped at `min(llm_confidence, calibrated_conf)`.

---

## Real TCS Data Sources & Provenance

All real verification runs use publicly available Investor Relations PDFs published on `www.tcs.com` for the three completed reporting quarters **`Q4 FY26`**, **`Q1 FY27`**, and **`Q2 FY27`**:

| Quarter | Period Ended | Document Type | Local Filename | Official TCS Source URL |
| :--- | :--- | :--- | :--- | :--- |
| `Q4 FY26` | `2026-03-31` | Financial Report (Ind-AS INR) | `tcs_q4_fy26_press_release_inr.pdf` | `https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2025-26/q4/IND%20AS/Press%20Release%20-%20INR.pdf` |
| `Q4 FY26` | `2026-03-31` | Earnings Call Transcript | `tcs_q4_fy26_transcript.pdf` | `https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2025-26/q4/Management%20Commentary/Transcript%20of%20the%20Q4%202025-26%20Earnings%20Conference%20Call%20held%20at%201900%20hrs%20IST%20on%20April%209,%202026.pdf` |
| `Q1 FY27` | `2026-06-30` | Financial Report (Ind-AS INR) | `tcs_q1_fy27_press_release_inr.pdf` | `https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2026-27/q1/IND%20AS/Press%20Release%20-%20INR.pdf` |
| `Q1 FY27` | `2026-06-30` | Earnings Call Transcript | `tcs_q1_fy27_transcript.pdf` | `https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2026-27/q1/Management%20Commentary/Transcript%20of%20the%20Q1%202026-27%20Earnings%20Conference%20Call%20held%20on%20Jul%209,%202026.pdf` |
| `Q2 FY27` | `2026-09-30` | Financial Report (Ind-AS INR) | `tcs_q2_fy27_press_release_inr.pdf` | `https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2026-27/q2/IND%20AS/Press%20Release%20-%20INR.pdf` |
| `Q2 FY27` | `2026-09-30` | Earnings Call Transcript | `tcs_q2_fy27_transcript.pdf` | `https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2026-27/q2/Management%20Commentary/Transcript%20of%20the%20Q2%202026-27%20Earnings%20Conference%20Call%20held%20on%20Oct%208,%202026.pdf` |

**How Provenance Works:**
- `DocumentDownloader` (`app/sources/document_downloader.py`) verifies PDF headers (`%PDF-`) and 25 MB size limits, skips unchanged files via SHA-256, and writes `data/sources_manifest.json` (`source_url`, `sha256`, `size_bytes`, `retrieved_at`).
- During ingestion, manifest provenance is propagated into processed JSON metadata. `ForecastOrchestrator` verifies matching SHA-256 hashes before attaching `source_url`, `retrieved_at`, `sha256`, `chunk_id` (for transcripts), and `source_page` to `EvidenceReference` objects and `ForecastResult.source_documents`.
- Raw PDFs, processed JSONs, `data/sources_manifest.json`, `.env`, and generated FAISS index files under `data/` are excluded from Git via `.gitignore` and can be regenerated cleanly from the CLI scripts below.

---

## Installation, Configuration & Running Locally

### 1. Create Virtual Environment & Install Dependencies

**Windows PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux (`bash`):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### 2. Configure `.env` (Placeholders Only)

Edit `.env` for your local environment (never commit `.env` to Git):

```env
# Application
APP_NAME=tcs-financial-forecasting-agent
APP_ENV=development
APP_DEBUG=false
APP_HOST=127.0.0.1
APP_PORT=8000
LOG_LEVEL=INFO

# LLM Configuration (use LLM_PROVIDER=none for zero-API-key deterministic mode)
LLM_PROVIDER=openai
LLM_API_KEY=your-llm-api-key-here
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.1
LLM_MAX_RETRIES=3
LLM_TIMEOUT_SECONDS=60

# Embedding & Vector Store Configuration
EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_API_KEY=
VECTOR_STORE_DIR=./data/vector_store
VECTOR_COLLECTION_NAME=tcs_earnings_calls
RAG_CHUNK_SIZE_TOKENS=650
RAG_CHUNK_OVERLAP_TOKENS=120

# Data Directories
FINANCIAL_REPORTS_RAW_DIR=./data/financial_reports/raw
FINANCIAL_REPORTS_PROCESSED_DIR=./data/financial_reports/processed
EARNINGS_CALLS_RAW_DIR=./data/earnings_calls/raw
EARNINGS_CALLS_PROCESSED_DIR=./data/earnings_calls/processed

# MySQL 8.0 Configuration (optional DATABASE_URL overrides MYSQL_* fields)
MYSQL_ENABLED=true
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_DATABASE=tcs_forecasting
MYSQL_USER=root
MYSQL_PASSWORD=your-mysql-password-here
MYSQL_POOL_SIZE=5
MYSQL_MAX_OVERFLOW=10
DATABASE_URL=
```

*(Note: Leaving `LLM_API_KEY=your-llm-api-key-here` or setting `LLM_PROVIDER=none` runs the deterministic grounded mode without calling an external LLM API.)*

### 3. Download Real TCS Documents, Ingest Data, Initialize MySQL & Start API

Run in **Windows PowerShell** from the project root (`.\.venv\Scripts\Activate.ps1` active):

```powershell
# 1. Fetch official TCS press releases & transcripts (6 PDFs, SHA-256 deduplicated)
python scripts/fetch_tcs_documents.py

# 2. Parse financial PDFs into data/financial_reports/processed/
python scripts/ingest_documents.py

# 3. Ingest transcripts, chunk into 55 speaker-aware chunks & build FAISS index
python scripts/ingest_earnings_calls.py

# 4. Create the MySQL 8.0 `forecast_logs` table (requires database `tcs_forecasting` created first)
python scripts/init_db.py

# 5. Start the FastAPI server
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 4. Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## API Reference & Examples

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service liveness check (also available at `/api/v1/health`). Returns `{"status": "ok", "service": "tcs-financial-forecasting-agent"}`. |
| `POST` | `/api/v1/forecast` | Validates request, runs `ForecastOrchestrator`, logs to `forecast_logs`, returns `ForecastResult` with `X-Request-ID` header. |
| `GET` | `/docs` | Interactive OpenAPI Swagger UI. |
| `GET` | `/openapi.json` | OpenAPI 3 specification JSON. |

**HTTP Error Semantics:**
- `400 Bad Request` (`INVALID_FORECAST_REQUEST`): Business validation error (e.g., unsupported company other than `TCS`/`Tata Consultancy Services`, invalid quarter syntax).
- `422 Unprocessable Entity`: Malformed JSON types or missing required fields.
- `500 Internal Server Error` (`FORECAST_GENERATION_FAILED`): Sanitized error envelope without stack traces or credentials.

### Calling the API in Windows PowerShell

```powershell
# 1. Liveness check
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get

# 2. Forecast request across Q4 FY26, Q1 FY27, and Q2 FY27
$body = @{
  company = "TCS"
  quarters = @("Q4 FY26", "Q1 FY27", "Q2 FY27")
  forecast_period = "Q3 FY27"
  include_qualitative = $true
  analysis_focus = @("revenue", "margin", "profit", "management_outlook", "themes", "risks", "opportunities")
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/forecast" -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 10
```

*(Same `curl` payload for Linux/macOS:)*
```bash
curl -X POST http://127.0.0.1:8000/api/v1/forecast \
  -H "Content-Type: application/json" \
  -d '{"company":"TCS","quarters":["Q4 FY26","Q1 FY27","Q2 FY27"],"forecast_period":"Q3 FY27","include_qualitative":true,"analysis_focus":["revenue","margin","profit","management_outlook","themes","risks","opportunities"]}'
```

### Illustrative Response Structure (Abbreviated)

*Note: The snippet below is an illustrative structural example showing schema shape and field separation; see [Verified Forecast Outcome](#verified-forecast-outcome-q4-fy26--q1-fy27--q2-fy27---q3-fy27) for actual live numbers.*

```json
{
  "request_id": "example-uuid",
  "status": "completed",
  "company": "TCS",
  "analysis_period": { "quarters": ["Q4 FY26", "Q1 FY27", "Q2 FY27"] },
  "forecast_period": "Q3 FY27",
  "financial_trends": [
    {
      "metric": "revenue",
      "trend": "improving",
      "quarters_covered": ["Q4 FY26", "Q1 FY27", "Q2 FY27"],
      "summary": "Observed revenue moved from 70,698.00 INR crore to 73,188.00 INR crore across 3 quarters. Latest reported change/growth (YOY in Q2 FY27): +11.20 %.",
      "evidence": [
        {
          "source_document": "tcs_q2_fy27_press_release_inr.pdf",
          "source_page": 9,
          "chunk_id": null,
          "quarter": "Q2 FY27",
          "speaker": null,
          "evidence": "Revenue | 65,799 | 72,275 | 73,188",
          "confidence": 0.95,
          "evidence_origin": "historical_financial",
          "source_url": "https://www.tcs.com/.../Press%20Release%20-%20INR.pdf",
          "sha256": "<sha256-hex>"
        }
      ]
    }
  ],
  "management_outlook": {
    "summary": "Management highlights constructive demand/pipeline signals tempered by explicit caution/macro commentary.",
    "sentiment": "cautiously_optimistic",
    "confidence": 0.9,
    "recurring_themes": [
      "Operating Margin & Cost Execution (recurring multi quarter)",
      "AI & GenAI Transformation Demand (recurring multi quarter)"
    ],
    "forward_looking_highlights": [],
    "evidence": []
  },
  "risks": [],
  "opportunities": [],
  "forecast": {
    "outlook": "moderately_positive",
    "summary": "Based on available historical financial trends (Q4 FY26, Q1 FY27, Q2 FY27) and management commentary, the qualitative outlook for Q3 FY27 is moderately positive (confidence 0.83).",
    "confidence": 0.83
  },
  "reasoning_summary": [],
  "key_drivers": [],
  "key_uncertainties": [],
  "warnings": [],
  "tool_calls": [],
  "source_documents": []
}
```

---

## MySQL 8.0 Setup & Verified Persistence Workflow

Live MySQL 8.0 persistence has been configured and **verified end-to-end against MySQL Server `8.0.46`**.

### 1. Create the Database

Start MySQL 8.0 on port `3306` and run:

```sql
CREATE DATABASE IF NOT EXISTS tcs_forecasting
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;
```

### 2. Initialize the `forecast_logs` Table

```powershell
python scripts/init_db.py
```

`scripts/init_db.py` creates `forecast_logs` safely via SQLAlchemy `Base.metadata.create_all(...)` without dropping existing rows or printing database passwords.

### 3. Persisted Schema & Request Lifecycle

Table `forecast_logs` (`app/db/models.py`) stores:
- Identity & indexed metadata: `id`, `request_id` (UUID, unique index), `company` (indexed), `quarters` (`JSON`), `forecast_period`, `include_qualitative`, `analysis_focus` (`JSON`), `status` (indexed), `created_at` (indexed).
- Payloads & timing: `request_json` (`JSON`), `response_json` (`JSON`, nullable), `error_code`, `error_message` (sanitized text, no stack traces or secrets), `completed_at`, `duration_ms`.

On every `POST /api/v1/forecast`:
1. `ForecastLogRepository.create_request_log(...)` inserts an initial row (`status="processing"`).
2. `ForecastService` -> `ForecastOrchestrator` generates the `ForecastResult`.
3. `ForecastLogRepository.update_success(...)` updates the row with `response_json`, final `status` (`completed`, `partial`, or `insufficient_evidence`), `completed_at`, and `duration_ms`.
4. Invalid business requests (`400`) or internal exceptions (`500`) call `record_failure(...)` to persist `status="failed"` alongside a sanitized `error_code` and `error_message`.

### 4. Verified Live MySQL 8.0.46 Persistence Record

Verified against live **MySQL `8.0.46`** (`tcs_forecasting.forecast_logs`):
- `request_id`: `a2e01493-2f01-4d5c-baff-19129a7deea8`
- `company`: `TCS`
- `forecast_period`: `Q3 FY27`
- `status`: `completed`
- `response_json IS NOT NULL`: `1`
- `duration_ms`: `74732.9` (~`74.73` seconds)

### 5. Offline Tests & Best-Effort Database Fallback

- When running automated tests (`tests/test_database.py`, `tests/test_api_forecast.py`), repository CRUD, credential redaction (`sanitize_db_error`), rollback handling, and `init_db.py` are also verified offline using SQLite.
- If a MySQL instance is temporarily unreachable at runtime, `ForecastLogRepository` rolls back safely, logs `db_persistence_status="failed"` with redacted error strings (`://***:***@`), and `POST /api/v1/forecast` still returns the validated `ForecastResult` JSON (`HTTP 200`).

---

## Verified Test & Integration Results

### Automated Test Suite

- **Command**: `.\.venv\Scripts\python.exe -m pytest -v`
- **Result**: **`46 passed, 0 failed, 0 skipped`** across [`tests/test_agent.py`](file:///e:/personal/tcs-financial-forecasting-agent/tests/test_agent.py), [`tests/test_api_forecast.py`](file:///e:/personal/tcs-financial-forecasting-agent/tests/test_api_forecast.py), [`tests/test_database.py`](file:///e:/personal/tcs-financial-forecasting-agent/tests/test_database.py), [`tests/test_extraction.py`](file:///e:/personal/tcs-financial-forecasting-agent/tests/test_extraction.py), [`tests/test_health.py`](file:///e:/personal/tcs-financial-forecasting-agent/tests/test_health.py), [`tests/test_rag.py`](file:///e:/personal/tcs-financial-forecasting-agent/tests/test_rag.py), and [`tests/test_sources.py`](file:///e:/personal/tcs-financial-forecasting-agent/tests/test_sources.py).

### Real Corpus Statistics

- **Financial reports processed**: `3` official TCS Ind-AS INR press releases (`Q4 FY26`, `Q1 FY27`, `Q2 FY27`).
- **Earnings-call transcripts processed**: `3` official TCS call transcripts (`Q4 FY26`, `Q1 FY27`, `Q2 FY27`).
- **FAISS transcript index**: `55` chunks (`20` Q4 FY26 + `16` Q1 FY27 + `19` Q2 FY27), 384-d `all-MiniLM-L6-v2` embeddings.

### Verified Extracted Financial Metrics

| Quarter | Total Revenue (INR Cr) | Revenue Growth | Net Profit (INR Cr) | Net Profit Growth | Operating Margin | Operating Margin Change |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Q4 FY26` | `₹70,698 Cr` (p.12) | `+5.4% QoQ` (p.1) | `₹13,718 Cr` (p.12) | `unavailable` | `25.3%` (p.1) | `+10.0 bps QoQ` (p.1) |
| `Q1 FY27` | `₹72,275 Cr` (p.10) | `+13.9% YoY` (p.1) | `₹13,849 Cr` (p.10) | `+8.5% YoY` (p.1) | `24.0%` (p.1) | `unavailable` |
| `Q2 FY27` | `₹73,188 Cr` (p.9) | `+11.2% YoY` (p.1) | `₹13,884 Cr` (p.9) | `unavailable` | `24.0%` (p.1) | `unavailable` |

### Verified Forecast Outcome (`Q4 FY26` → `Q1 FY27` → `Q2 FY27` → `Q3 FY27`)

- **Revenue progression**: `₹70,698 Cr` → `₹72,275 Cr` → `₹73,188 Cr` (`improving`; latest `Q2 FY27` growth `+11.20% YoY`)
- **Net profit progression**: `₹13,718 Cr` → `₹13,849 Cr` → `₹13,884 Cr` (`improving`; `Q2 FY27` growth `unavailable` in source report)
- **Operating margin progression**: `25.3%` → `24.0%` → `24.0%` (`declining`; `Q2 FY27` bps change `unavailable` in source report)
- **Management sentiment**: `cautiously_optimistic`
- **Recurring multi-quarter themes**: `Operating Margin & Cost Execution`, `AI & GenAI Transformation Demand`, `Deal Pipeline & Large Contract Wins`, `Macro Uncertainty & Discretionary Spend Caution`, `Cloud & Enterprise Modernization`
- **Final forecast**: `outlook = "moderately_positive"`, `confidence = 0.83` (`status = "completed"`)

> **Disclaimer:** The verified forecast output above is strictly the result of analyzing the three historical TCS quarterly reports and earnings-call transcripts (`Q4 FY26`, `Q1 FY27`, `Q2 FY27`). It is a grounded qualitative synthesis for evaluation purposes and is **not** investment advice or a guarantee of TCS's actual future financial performance.

---

## Limitations, Trade-Offs & Future Improvements

### Current Limitations & Trade-Offs
- **Scope boundaries**: Live market/stock-price data (`MarketDataTool`), equity price prediction, frontend UI, authentication, and container/cloud deployment manifests are outside the current backend scope and are not implemented.
- **Database availability**: Live MySQL 8.0.46 persistence has been successfully verified on `localhost:3306`. A completed TCS `Q3 FY27` forecast request was saved in `tcs_forecasting.forecast_logs`, including its complete JSON response. When MySQL is stopped or unreachable on a given environment, `POST /api/v1/forecast` falls back gracefully (`db_persistence_status="failed"` logged without secrets) and still returns `HTTP 200`.
- **CPU latency on embedding model loading**: `SentenceTransformerEmbeddingProvider` loads `all-MiniLM-L6-v2` per pipeline instantiation, resulting in ~`35–75` second latencies on CPU for full multi-focus forecast requests (especially when HuggingFace Hub metadata checks are performed online).
- **PDF font glyph quirks**: Official TCS PDFs use Wingdings bullets (`\uf0b7`) and Calibri custom-encoded `ff`/`ffi` glyphs (`\u01af`, e.g., `tariƯ`, `eƯiciency`) in PyMuPDF output alongside standard Unicode ligatures (`ﬀ`–`ﬄ`, which are normalized).
- **Deterministic extractive fallback tradeoffs**: When running without an external `LLM_API_KEY`, sentence-level keyword/pattern rules can occasionally classify an analyst's Q&A question containing risk or forward-looking keywords alongside management responses.
- **Single-company & local vector index optimization**: Validation and source definitions target TCS (`TCS` / `Tata Consultancy Services`), and `LocalFAISSVectorStore` targets single-node local datasets rather than distributed multi-tenant vector clusters.
- **Heuristic confidence score**: `forecast.confidence` reflects deterministic evidence coverage and cross-signal alignment (`0.0`–`0.92`), not a calibrated probabilistic error bar.

### Future Improvements
1. Cache the `SentenceTransformer` model and FAISS index at application startup / process singleton level to reduce `/api/v1/forecast` latency from tens of seconds to sub-second retrieval in deterministic mode.
2. Add custom Calibri `\u01af` / `\uf0b7` cleanup and separate analyst Q&A turns from executive remarks before extractive classification.
3. Expand `app/sources/` and `app/models/requests.py` to support automated scheduled IR polling and peer IT-services benchmarks if needed.
4. Add Docker Compose (`FastAPI` + `MySQL 8.0`) and API authentication/rate limiting for deployment.
