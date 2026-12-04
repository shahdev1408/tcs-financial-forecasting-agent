"""Unit and repository tests for Phase 6 database persistence (SQLite test DB + MySQL URL checks)."""

from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from app.config.settings import Settings
from app.db.database import (
    build_database_url,
    create_db_engine,
    create_session_factory,
    init_database,
    sanitize_db_error,
)
from app.db.models import ForecastLog
from app.db.repository import ForecastLogRepository
from app.models.forecast import (
    AnalysisPeriod,
    ForecastOutlook,
    ForecastResult,
    ManagementOutlookSection,
)
from scripts.init_db import main as init_db_cli_main


def _make_sqlite_repo(tmp_path: Path) -> tuple[ForecastLogRepository, Path]:
    db_file = tmp_path / "test_forecast_logs.db"
    engine = create_db_engine(database_url=f"sqlite:///{db_file}")
    init_database(engine)
    session_factory = create_session_factory(engine)
    return ForecastLogRepository(session_factory), db_file


def _sample_forecast_result(
    request_id: str,
    status: str = "completed",
    outlook: str = "positive",
    confidence: float = 0.84,
) -> ForecastResult:
    return ForecastResult(
        request_id=request_id,
        status=status,  # type: ignore[arg-type]
        company="TCS",
        analysis_period=AnalysisPeriod(quarters=["Q1 FY27", "Q2 FY27", "Q3 FY27"]),
        forecast_period="Q4 FY27",
        financial_trends=[],
        management_outlook=ManagementOutlookSection(
            summary="Constructive demand commentary.",
            sentiment="cautiously_optimistic" if status == "completed" else "insufficient_evidence",
            confidence=confidence,
        ),
        forecast=ForecastOutlook(
            outlook=outlook,  # type: ignore[arg-type]
            summary="Synthetic test forecast summary.",
            confidence=confidence,
        ),
    )


def test_forecast_log_model_schema_and_indexes(tmp_path: Path) -> None:
    db_file = tmp_path / "schema.db"
    engine = create_db_engine(database_url=f"sqlite:///{db_file}")
    init_database(engine)

    inspector = inspect(engine)
    assert "forecast_logs" in inspector.get_table_names()

    columns = {col["name"] for col in inspector.get_columns("forecast_logs")}
    expected_columns = {
        "id",
        "request_id",
        "company",
        "quarters",
        "forecast_period",
        "include_qualitative",
        "analysis_focus",
        "request_json",
        "response_json",
        "status",
        "error_code",
        "error_message",
        "created_at",
        "completed_at",
        "duration_ms",
    }
    assert expected_columns.issubset(columns)

    indexes = inspector.get_indexes("forecast_logs")
    indexed_cols = {col for idx in indexes for col in idx["column_names"]}
    assert {"request_id", "created_at", "status", "company"}.issubset(indexed_cols)
    req_idx = next(idx for idx in indexes if idx["column_names"] == ["request_id"])
    assert bool(req_idx["unique"]) is True


def test_mysql_url_builder_and_error_redaction() -> None:
    cfg = Settings(
        mysql_host="db.internal",
        mysql_port=3306,
        mysql_user="svc_user",
        mysql_password="super-secret-password",
        mysql_database="tcs_forecasting",
        database_url="",
    )
    url = build_database_url(cfg)
    assert str(url).startswith("mysql+pymysql://svc_user:")
    assert "db.internal:3306/tcs_forecasting" in str(url)

    exc = RuntimeError(
        "OperationalError connecting to mysql+pymysql://svc_user:super-secret-password@db.internal:3306/tcs_forecasting"
    )
    sanitized = sanitize_db_error(exc)
    assert "super-secret-password" not in sanitized
    assert "://***:***@" in sanitized


def test_repository_create_update_insufficient_failure_and_rollback(
    tmp_path: Path,
) -> None:
    repo, _ = _make_sqlite_repo(tmp_path)
    req_payload = {
        "company": "TCS",
        "quarters": ["Q1 FY27", "Q2 FY27", "Q3 FY27"],
        "forecast_period": "Q4 FY27",
        "include_qualitative": True,
        "analysis_focus": ["revenue", "margin"],
    }

    # 1. Create and update successful forecast
    req_id_ok = str(uuid4())
    assert repo.create_request_log(req_id_ok, req_payload) is True
    res_ok = _sample_forecast_result(req_id_ok, status="completed")
    assert repo.update_success(req_id_ok, res_ok, duration_ms=123.45) is True

    row_ok = repo.get_by_request_id(req_id_ok)
    assert row_ok is not None
    assert row_ok.status == "completed"
    assert row_ok.request_json["company"] == "TCS"
    assert row_ok.response_json is not None
    assert row_ok.response_json["forecast"]["outlook"] == "positive"
    assert row_ok.duration_ms == 123.45
    assert row_ok.completed_at is not None

    # 2. Persist insufficient_evidence response
    req_id_insuff = str(uuid4())
    assert repo.create_request_log(req_id_insuff, req_payload) is True
    res_insuff = _sample_forecast_result(
        req_id_insuff,
        status="insufficient_evidence",
        outlook="insufficient_evidence",
        confidence=0.0,
    )
    assert repo.update_success(req_id_insuff, res_insuff, duration_ms=15.2) is True
    row_insuff = repo.get_by_request_id(req_id_insuff)
    assert row_insuff is not None
    assert row_insuff.status == "insufficient_evidence"
    assert row_insuff.response_json is not None
    assert row_insuff.response_json["forecast"]["confidence"] == 0.0

    # 3. Record failure safely
    req_id_fail = str(uuid4())
    assert repo.create_request_log(req_id_fail, req_payload) is True
    assert (
        repo.record_failure(
            request_id=req_id_fail,
            error_code="FORECAST_GENERATION_FAILED",
            error_message="Unable to generate forecast.",
            duration_ms=42.0,
        )
        is True
    )
    row_fail = repo.get_by_request_id(req_id_fail)
    assert row_fail is not None
    assert row_fail.status == "failed"
    assert row_fail.error_code == "FORECAST_GENERATION_FAILED"
    assert row_fail.response_json is None

    # 4. Duplicate request_id triggers IntegrityError rollback cleanly
    with pytest.raises(IntegrityError):
        repo.create_request_log(req_id_ok, req_payload, raise_on_error=True)
    # Safe default mode returns False without raising
    assert repo.create_request_log(req_id_ok, req_payload) is False
    # Repository remains healthy after rollback
    req_id_after = str(uuid4())
    assert repo.create_request_log(req_id_after, req_payload) is True


def test_init_db_script_creates_tables_without_printing_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_file = tmp_path / "cli_init.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    from app.config.settings import get_settings

    get_settings.cache_clear()
    try:
        exit_code = init_db_cli_main()
        assert exit_code == 0
        out = capsys.readouterr().out
        assert "Database initialization succeeded" in out
        assert "forecast_logs" in out
        assert "sqlite:///" not in out
    finally:
        get_settings.cache_clear()
