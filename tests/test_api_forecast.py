"""Deterministic API tests for POST /api/v1/forecast, OpenAPI, and /health."""

import hashlib
import math
import re
from pathlib import Path
from uuid import UUID

import pymupdf
from fastapi.testclient import TestClient

from app.agent.orchestrator import ForecastOrchestrator
from app.api.forecast import get_forecast_log_repository, get_forecast_service
from app.config.settings import Settings
from app.db.database import create_db_engine, create_session_factory, init_database
from app.db.repository import ForecastLogRepository
from app.extraction.ingestion import ingest_financial_reports
from app.main import create_app
from app.models.forecast import ForecastResult
from app.rag.embeddings import EmbeddingProvider
from app.rag.pipeline import TranscriptRAGPipeline
from app.rag.vector_store import LocalFAISSVectorStore
from app.services.forecast_service import ForecastService
from app.tools.financial_extractor import FinancialDataExtractorTool
from app.tools.qualitative_analyzer import QualitativeAnalysisTool


class _DeterministicTestEmbeddingProvider(EmbeddingProvider):
    """Offline, zero-download bag-of-tokens hash embedding provider for API tests."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def model_name(self) -> str:
        return "deterministic-test-hash-64d"

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = re.findall(r"[a-z0-9]+", text.lower()) or ["empty"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self._dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def _create_pdf(path: Path, text: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text, fontsize=11)
    doc.save(path)
    doc.close()


def _build_synthetic_service(tmp_path: Path, empty: bool = False) -> ForecastService:
    fin_raw = tmp_path / "fin_raw"
    fin_proc = tmp_path / "fin_proc"
    call_raw = tmp_path / "call_raw"
    call_proc = tmp_path / "call_proc"
    vs_dir = tmp_path / "vs"
    fin_raw.mkdir(parents=True, exist_ok=True)
    fin_proc.mkdir(parents=True, exist_ok=True)
    call_raw.mkdir(parents=True, exist_ok=True)
    call_proc.mkdir(parents=True, exist_ok=True)

    if not empty:
        _create_pdf(
            fin_raw / "tcs_q1_fy27.pdf",
            "TCS Q1 FY27 Report\n"
            "Revenue from Operations: INR 62,613 crore (up 5.4% YoY)\n"
            "Net Profit: INR 12,040 crore (up 8.7% YoY)\n"
            "Operating Margin: 24.7% (+150 bps YoY)\n",
        )
        _create_pdf(
            fin_raw / "tcs_q2_fy27.pdf",
            "TCS Q2 FY27 Report\n"
            "Revenue from Operations: INR 64,259 crore (up 7.6% YoY)\n"
            "Net Profit: INR 11,909 crore (up 5.0% YoY)\n"
            "Operating Margin: 24.1% (-20 bps YoY)\n",
        )
        _create_pdf(
            fin_raw / "tcs_q3_fy27.pdf",
            "TCS Q3 FY27 Report\n"
            "Revenue from Operations: INR 65,120 crore (up 6.2% YoY)\n"
            "Net Profit: INR 12,510 crore (up 9.4% YoY)\n"
            "Operating Margin: 24.6% (+50 bps QoQ)\n",
        )
        ingest_financial_reports(fin_raw, fin_proc)

        (call_raw / "tcs_q1_fy27.txt").write_text(
            "TCS Q1 FY27 Earnings Call\nCEO:\nManagement expects AI-related demand to remain strong.\n",
            encoding="utf-8",
        )
        (call_raw / "tcs_q2_fy27.txt").write_text(
            "TCS Q2 FY27 Earnings Call\nCEO:\nManagement highlights strong AI transformation demand.\n"
            "CFO:\nClient caution on discretionary spend persists in Europe.\n",
            encoding="utf-8",
        )
        (call_raw / "tcs_q3_fy27.txt").write_text(
            "TCS Q3 FY27 Earnings Call\nCEO:\nManagement says AI-led opportunities continue to expand next quarter.\n"
            "CFO:\nMargins are expected to remain resilient.\n",
            encoding="utf-8",
        )

    cfg = Settings(
        llm_provider="none",
        llm_api_key="",
        financial_reports_raw_dir=fin_raw,
        financial_reports_processed_dir=fin_proc,
        earnings_calls_raw_dir=call_raw,
        earnings_calls_processed_dir=call_proc,
        vector_store_dir=vs_dir,
    )
    embedder = _DeterministicTestEmbeddingProvider()
    vs = LocalFAISSVectorStore(
        embedding_provider=embedder,
        store_dir=vs_dir,
        collection_name=cfg.vector_collection_name,
    )
    pipeline = TranscriptRAGPipeline(
        embedding_provider=embedder,
        vector_store=vs,
        settings=cfg,
    )
    if not empty:
        pipeline.ingest_and_index(call_raw, call_proc, rebuild=True)

    orchestrator = ForecastOrchestrator(
        financial_tool=FinancialDataExtractorTool(processed_dir=fin_proc),
        qualitative_tool=QualitativeAnalysisTool(rag_pipeline=pipeline, settings=cfg),
        settings=cfg,
    )
    return ForecastService(orchestrator=orchestrator)


def _build_test_repository(tmp_path: Path) -> ForecastLogRepository:
    db_path = tmp_path / "api_forecast_logs.db"
    engine = create_db_engine(database_url=f"sqlite:///{db_path}")
    init_database(engine)
    return ForecastLogRepository(create_session_factory(engine))


def test_post_forecast_success_and_correlation_id(tmp_path: Path) -> None:
    app = create_app()
    service = _build_synthetic_service(tmp_path)
    repo = _build_test_repository(tmp_path)
    app.dependency_overrides[get_forecast_service] = lambda: service
    app.dependency_overrides[get_forecast_log_repository] = lambda: repo

    payload = {
        "company": "TCS",
        "quarters": ["Q1 FY27", "Q2 FY27", "Q3 FY27"],
        "forecast_period": "Q4 FY27",
        "include_qualitative": True,
        "analysis_focus": [
            "revenue",
            "margin",
            "management_outlook",
            "themes",
            "risks",
            "opportunities",
        ],
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/forecast", json=payload)

    assert response.status_code == 200
    body = response.json()
    validated = ForecastResult.model_validate(body)

    assert validated.request_id is not None
    UUID(validated.request_id)
    assert response.headers["X-Request-ID"] == validated.request_id
    assert validated.company == "TCS"
    assert validated.forecast_period == "Q4 FY27"
    assert validated.status == "completed"
    assert len(validated.financial_trends) == 3
    assert validated.forecast.confidence > 0.0

    # Verify DB persistence matches API response
    logged = repo.get_by_request_id(validated.request_id)
    assert logged is not None
    assert logged.request_id == validated.request_id
    assert logged.status == "completed"
    assert logged.request_json["company"] == "TCS"
    assert logged.response_json is not None
    assert logged.response_json["request_id"] == validated.request_id
    assert logged.duration_ms is not None and logged.duration_ms >= 0.0


def test_post_forecast_schema_validation_returns_422(tmp_path: Path) -> None:
    app = create_app()
    app.dependency_overrides[get_forecast_service] = lambda: _build_synthetic_service(
        tmp_path, empty=True
    )
    app.dependency_overrides[get_forecast_log_repository] = (
        lambda: _build_test_repository(tmp_path)
    )

    with TestClient(app) as client:
        # Missing required company field
        r1 = client.post("/api/v1/forecast", json={"quarters": 3})
        assert r1.status_code == 422

        # Wrong type for quarters
        r2 = client.post(
            "/api/v1/forecast",
            json={"company": "TCS", "quarters": "three"},
        )
        assert r2.status_code == 422

        # Unsupported analysis_focus enum value
        r3 = client.post(
            "/api/v1/forecast",
            json={"company": "TCS", "analysis_focus": ["unsupported_topic"]},
        )
        assert r3.status_code == 422

        # Malformed JSON body
        r4 = client.post(
            "/api/v1/forecast",
            content="{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        assert r4.status_code == 422


def test_post_forecast_business_validation_returns_400(tmp_path: Path) -> None:
    app = create_app()
    app.dependency_overrides[get_forecast_service] = lambda: _build_synthetic_service(
        tmp_path, empty=True
    )
    app.dependency_overrides[get_forecast_log_repository] = (
        lambda: _build_test_repository(tmp_path)
    )

    with TestClient(app) as client:
        # Unsupported company
        r1 = client.post(
            "/api/v1/forecast",
            json={"company": "INFOSYS", "quarters": 3, "forecast_period": "Q4 FY27"},
        )
        assert r1.status_code == 400
        err1 = r1.json()["error"]
        assert err1["code"] == "INVALID_FORECAST_REQUEST"
        UUID(err1["request_id"])

        # Empty quarters list
        r2 = client.post(
            "/api/v1/forecast",
            json={"company": "TCS", "quarters": [], "forecast_period": "Q4 FY27"},
        )
        assert r2.status_code == 400

        # Invalid quarter label format
        r3 = client.post(
            "/api/v1/forecast",
            json={"company": "TCS", "quarters": ["INVALID_Q"], "forecast_period": "Q4 FY27"},
        )
        assert r3.status_code == 400

        # Empty analysis_focus list
        r4 = client.post(
            "/api/v1/forecast",
            json={
                "company": "TCS",
                "quarters": ["Q1 FY27"],
                "forecast_period": "Q2 FY27",
                "analysis_focus": [],
            },
        )
        assert r4.status_code == 400

        # Blank forecast_period
        r5 = client.post(
            "/api/v1/forecast",
            json={"company": "TCS", "quarters": 2, "forecast_period": "   "},
        )
        assert r5.status_code == 400


def test_post_forecast_qualitative_disabled(tmp_path: Path) -> None:
    app = create_app()
    app.dependency_overrides[get_forecast_service] = lambda: _build_synthetic_service(
        tmp_path
    )
    app.dependency_overrides[get_forecast_log_repository] = (
        lambda: _build_test_repository(tmp_path)
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/forecast",
            json={
                "company": "Tata Consultancy Services",
                "quarters": ["Q1 FY27", "Q2 FY27", "Q3 FY27"],
                "forecast_period": "Q4 FY27",
                "include_qualitative": False,
                "analysis_focus": ["revenue", "margin"],
            },
        )

    assert response.status_code == 200
    validated = ForecastResult.model_validate(response.json())
    assert validated.company == "TCS"
    assert validated.status == "completed"
    assert [tc["tool"] for tc in validated.tool_calls] == ["FinancialDataExtractorTool"]


def test_post_forecast_insufficient_evidence_does_not_fabricate(tmp_path: Path) -> None:
    app = create_app()
    repo = _build_test_repository(tmp_path)
    app.dependency_overrides[get_forecast_service] = lambda: _build_synthetic_service(
        tmp_path, empty=True
    )
    app.dependency_overrides[get_forecast_log_repository] = lambda: repo

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/forecast",
            json={"company": "TCS", "quarters": 3, "forecast_period": "Q4 FY27"},
        )

    assert response.status_code == 200
    validated = ForecastResult.model_validate(response.json())
    assert validated.status == "insufficient_evidence"
    assert validated.forecast.outlook == "insufficient_evidence"
    assert validated.forecast.confidence == 0.0
    assert len(validated.warnings) >= 1

    assert validated.request_id is not None
    logged = repo.get_by_request_id(validated.request_id)
    assert logged is not None
    assert logged.status == "insufficient_evidence"
    assert logged.response_json is not None


def test_post_forecast_internal_error_is_sanitized_500(tmp_path: Path) -> None:
    app = create_app()
    repo = _build_test_repository(tmp_path)

    class _CrashingService:
        def generate_forecast(self, request: object, request_id: str | None = None) -> ForecastResult:
            raise RuntimeError("secret-api-key-sk-12345 /internal/path/secret.db")

    app.dependency_overrides[get_forecast_service] = lambda: _CrashingService()
    app.dependency_overrides[get_forecast_log_repository] = lambda: repo

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/forecast",
            json={"company": "TCS", "quarters": 3, "forecast_period": "Q4 FY27"},
        )

    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "FORECAST_GENERATION_FAILED"
    assert body["error"]["message"] == "Unable to generate forecast."
    req_id = body["error"]["request_id"]
    UUID(req_id)
    assert "secret" not in response.text
    assert "Traceback" not in response.text

    logged = repo.get_by_request_id(req_id)
    assert logged is not None
    assert logged.status == "failed"
    assert logged.error_code == "FORECAST_GENERATION_FAILED"
    assert logged.response_json is None
    assert logged.error_message is not None and "secret" not in logged.error_message


def test_post_forecast_succeeds_when_database_unavailable(tmp_path: Path) -> None:
    app = create_app()
    service = _build_synthetic_service(tmp_path)

    class _UnavailableRepo(ForecastLogRepository):
        def __init__(self) -> None:
            pass

        def create_request_log(self, *args: object, **kwargs: object) -> bool:
            return False

        def update_success(self, *args: object, **kwargs: object) -> bool:
            return False

        def record_failure(self, *args: object, **kwargs: object) -> bool:
            return False

    app.dependency_overrides[get_forecast_service] = lambda: service
    app.dependency_overrides[get_forecast_log_repository] = lambda: _UnavailableRepo()

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/forecast",
            json={
                "company": "TCS",
                "quarters": ["Q1 FY27", "Q2 FY27", "Q3 FY27"],
                "forecast_period": "Q4 FY27",
            },
        )

    assert response.status_code == 200
    validated = ForecastResult.model_validate(response.json())
    assert validated.status == "completed"
    assert "mysql_password" not in response.text
    assert "DATABASE_URL" not in response.text


def test_health_and_openapi_routes() -> None:
    app = create_app()
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {
            "status": "ok",
            "service": "tcs-financial-forecasting-agent",
        }

        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        schema = openapi_resp.json()
        assert "/api/v1/forecast" in schema["paths"]
        post_spec = schema["paths"]["/api/v1/forecast"]["post"]
        assert "Forecast" in post_spec["tags"]
        assert "Generate a structured TCS business outlook" in post_spec["description"]
        assert "400" in post_spec["responses"]
        assert "422" in post_spec["responses"]
        assert "500" in post_spec["responses"]

        docs_resp = client.get("/docs")
        assert docs_resp.status_code == 200
