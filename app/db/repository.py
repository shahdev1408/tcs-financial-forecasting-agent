"""Repository layer for safe MySQL 8.0 forecast request/response persistence."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.db.database import sanitize_db_error
from app.db.models import ForecastLog
from app.models.forecast import ForecastResult
from app.utils.logging import get_logger

logger = get_logger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ForecastLogRepository:
    """Handles forecast_logs persistence with safe commit/rollback and error isolation."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create_request_log(
        self,
        request_id: str,
        request_payload: dict[str, Any],
        status: str = "processing",
        *,
        raise_on_error: bool = False,
    ) -> bool:
        """Persist initial incoming forecast request record."""
        session = self._session_factory()
        try:
            row = ForecastLog(
                request_id=request_id,
                company=str(request_payload.get("company", ""))[:50],
                quarters=request_payload.get("quarters", []),
                forecast_period=str(request_payload.get("forecast_period", ""))[:100],
                include_qualitative=bool(
                    request_payload.get("include_qualitative", True)
                ),
                analysis_focus=request_payload.get("analysis_focus", []),
                request_json=request_payload,
                response_json=None,
                status=status[:30],
                created_at=_utc_now(),
            )
            session.add(row)
            session.commit()
            return True
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error(
                "Database error creating forecast request log",
                extra={
                    "request_id": request_id,
                    "db_persistence_status": "failed",
                    "error": sanitize_db_error(exc),
                },
            )
            if raise_on_error:
                raise
            return False
        except Exception as exc:
            session.rollback()
            logger.error(
                "Unexpected error creating forecast request log",
                extra={
                    "request_id": request_id,
                    "db_persistence_status": "failed",
                    "error": sanitize_db_error(exc),
                },
            )
            if raise_on_error:
                raise
            return False
        finally:
            session.close()

    def update_success(
        self,
        request_id: str,
        result: ForecastResult,
        duration_ms: float,
        request_payload: dict[str, Any] | None = None,
        *,
        raise_on_error: bool = False,
    ) -> bool:
        """Update forecast log with final structured ForecastResult JSON."""
        session = self._session_factory()
        try:
            row = session.scalar(
                select(ForecastLog).where(ForecastLog.request_id == request_id)
            )
            response_payload = result.model_dump(mode="json")
            now = _utc_now()

            if row is None:
                req = request_payload or {}
                row = ForecastLog(
                    request_id=request_id,
                    company=str(req.get("company", result.company))[:50],
                    quarters=req.get("quarters", result.analysis_period.quarters),
                    forecast_period=str(
                        req.get("forecast_period", result.forecast_period)
                    )[:100],
                    include_qualitative=bool(req.get("include_qualitative", True)),
                    analysis_focus=req.get("analysis_focus", []),
                    request_json=req,
                    created_at=now,
                )
                session.add(row)

            row.response_json = response_payload
            row.status = result.status[:30]
            row.error_code = None
            row.error_message = None
            row.completed_at = now
            row.duration_ms = round(float(duration_ms), 2)
            session.commit()
            return True
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error(
                "Database error updating forecast response log",
                extra={
                    "request_id": request_id,
                    "db_persistence_status": "failed",
                    "error": sanitize_db_error(exc),
                },
            )
            if raise_on_error:
                raise
            return False
        except Exception as exc:
            session.rollback()
            logger.error(
                "Unexpected error updating forecast response log",
                extra={
                    "request_id": request_id,
                    "db_persistence_status": "failed",
                    "error": sanitize_db_error(exc),
                },
            )
            if raise_on_error:
                raise
            return False
        finally:
            session.close()

    def record_failure(
        self,
        request_id: str,
        error_code: str,
        error_message: str,
        duration_ms: float,
        request_payload: dict[str, Any] | None = None,
        *,
        status: str = "failed",
        raise_on_error: bool = False,
    ) -> bool:
        """Persist failure status and sanitized error without stack traces."""
        session = self._session_factory()
        try:
            row = session.scalar(
                select(ForecastLog).where(ForecastLog.request_id == request_id)
            )
            now = _utc_now()
            sanitized_msg = error_message.replace("\r", " ").replace("\n", " ")[:1000]

            if row is None:
                req = request_payload or {}
                row = ForecastLog(
                    request_id=request_id,
                    company=str(req.get("company", ""))[:50],
                    quarters=req.get("quarters", []),
                    forecast_period=str(req.get("forecast_period", ""))[:100],
                    include_qualitative=bool(req.get("include_qualitative", True)),
                    analysis_focus=req.get("analysis_focus", []),
                    request_json=req,
                    created_at=now,
                )
                session.add(row)

            row.response_json = None
            row.status = status[:30]
            row.error_code = error_code[:100]
            row.error_message = sanitized_msg
            row.completed_at = now
            row.duration_ms = round(float(duration_ms), 2)
            session.commit()
            return True
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error(
                "Database error recording forecast failure",
                extra={
                    "request_id": request_id,
                    "db_persistence_status": "failed",
                    "error": sanitize_db_error(exc),
                },
            )
            if raise_on_error:
                raise
            return False
        except Exception as exc:
            session.rollback()
            logger.error(
                "Unexpected error recording forecast failure",
                extra={
                    "request_id": request_id,
                    "db_persistence_status": "failed",
                    "error": sanitize_db_error(exc),
                },
            )
            if raise_on_error:
                raise
            return False
        finally:
            session.close()

    def get_by_request_id(self, request_id: str) -> ForecastLog | None:
        """Fetch a persisted forecast log entry by UUID request_id."""
        session = self._session_factory()
        try:
            return session.scalar(
                select(ForecastLog).where(ForecastLog.request_id == request_id)
            )
        finally:
            session.close()
