"""FastAPI router for POST /api/v1/forecast with MySQL request/response logging."""

import time
from uuid import uuid4

from fastapi import APIRouter, Depends, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from app.config.settings import get_settings
from app.db.database import get_default_session_factory
from app.db.repository import ForecastLogRepository
from app.models.forecast import ForecastResult
from app.models.requests import AnalysisFocus, ForecastRequest
from app.services.forecast_service import ForecastService
from app.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Forecast"])


class ForecastRequestBody(BaseModel):
    """HTTP request payload schema for forecast generation."""

    company: str = Field(
        ...,
        description="Target company identifier (currently supports 'TCS' / 'Tata Consultancy Services').",
        examples=["TCS"],
    )
    quarters: int | list[str] = Field(
        default=3,
        description="Number of recent quarters (1-12) or explicit fiscal quarter labels.",
        examples=[["Q1 FY27", "Q2 FY27", "Q3 FY27"]],
    )
    forecast_period: str = Field(
        default="upcoming_quarter",
        description="Target forecast period (e.g. 'Q4 FY27' or 'upcoming_quarter').",
        examples=["Q4 FY27"],
    )
    include_qualitative: bool = Field(
        default=True,
        description="Include RAG-based qualitative earnings-call transcript analysis.",
    )
    analysis_focus: list[AnalysisFocus] = Field(
        default_factory=lambda: [
            "revenue",
            "margin",
            "management_outlook",
            "themes",
            "risks",
            "opportunities",
        ],
        description="Analytical focus categories to evaluate.",
    )


class ErrorDetail(BaseModel):
    """Structured API error detail."""

    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    """Standardized structured JSON error envelope."""

    error: ErrorDetail


def get_forecast_service() -> ForecastService:
    """FastAPI dependency factory for ForecastService."""
    return ForecastService()


def get_forecast_log_repository() -> ForecastLogRepository | None:
    """FastAPI dependency factory for ForecastLogRepository."""
    settings = get_settings()
    if not settings.mysql_enabled and not settings.database_url.strip():
        return None
    return ForecastLogRepository(get_default_session_factory())


def _format_validation_message(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()))
        msg = err.get("msg", "Invalid value")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) if parts else "Invalid forecast request."


@router.post(
    "/forecast",
    response_model=ForecastResult,
    summary="Generate qualitative business outlook forecast",
    description=(
        "Generate a structured TCS business outlook from historical financial "
        "metrics and earnings-call evidence."
    ),
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Invalid business input (e.g., unsupported company or invalid quarter).",
        },
        500: {
            "model": ErrorResponse,
            "description": "Unexpected internal error during forecast generation.",
        },
    },
)
async def create_forecast(
    payload: ForecastRequestBody,
    response: Response,
    service: ForecastService = Depends(get_forecast_service),
    repository: ForecastLogRepository | None = Depends(get_forecast_log_repository),
) -> ForecastResult | JSONResponse:
    """Validate forecast parameters, persist request/response logs, and return ForecastResult."""
    request_id = str(uuid4())
    start_time = time.perf_counter()
    raw_payload = payload.model_dump(mode="json")

    try:
        validated_request = ForecastRequest.model_validate(raw_payload)
    except ValidationError as exc:
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        message = _format_validation_message(exc)
        db_status = "disabled"
        if repository is not None:
            persisted = repository.record_failure(
                request_id=request_id,
                error_code="INVALID_FORECAST_REQUEST",
                error_message=message,
                duration_ms=duration_ms,
                request_payload=raw_payload,
                status="failed",
            )
            db_status = "persisted" if persisted else "failed"

        logger.warning(
            "Invalid forecast request rejected",
            extra={
                "request_id": request_id,
                "company": payload.company,
                "quarters": payload.quarters,
                "forecast_period": payload.forecast_period,
                "include_qualitative": payload.include_qualitative,
                "status": "bad_request",
                "duration_ms": duration_ms,
                "error_code": "INVALID_FORECAST_REQUEST",
                "db_persistence_status": db_status,
            },
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error=ErrorDetail(
                    code="INVALID_FORECAST_REQUEST",
                    message=message,
                    request_id=request_id,
                )
            ).model_dump(),
            headers={"X-Request-ID": request_id},
        )

    validated_payload = validated_request.model_dump(mode="json")
    initial_persisted = False
    if repository is not None:
        initial_persisted = repository.create_request_log(
            request_id=request_id,
            request_payload=validated_payload,
            status="processing",
        )

    try:
        result = service.generate_forecast(validated_request, request_id=request_id)
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        db_status = "disabled"
        if repository is not None:
            if initial_persisted:
                updated = repository.update_success(
                    request_id=request_id,
                    result=result,
                    duration_ms=duration_ms,
                    request_payload=validated_payload,
                )
                db_status = "persisted" if updated else "failed"
            else:
                db_status = "failed"

        response.headers["X-Request-ID"] = request_id
        logger.info(
            "Forecast request completed",
            extra={
                "request_id": request_id,
                "company": validated_request.company,
                "quarters": validated_request.quarters,
                "forecast_period": validated_request.forecast_period,
                "include_qualitative": validated_request.include_qualitative,
                "status": result.status,
                "duration_ms": duration_ms,
                "db_persistence_status": db_status,
            },
        )
        return result
    except Exception as exc:
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        db_status = "disabled"
        if repository is not None:
            if initial_persisted:
                recorded = repository.record_failure(
                    request_id=request_id,
                    error_code="FORECAST_GENERATION_FAILED",
                    error_message="Unable to generate forecast.",
                    duration_ms=duration_ms,
                    request_payload=validated_payload,
                    status="failed",
                )
                db_status = "persisted" if recorded else "failed"
            else:
                db_status = "failed"

        logger.error(
            "Forecast generation failed",
            extra={
                "request_id": request_id,
                "company": validated_request.company,
                "quarters": validated_request.quarters,
                "forecast_period": validated_request.forecast_period,
                "include_qualitative": validated_request.include_qualitative,
                "status": "error",
                "duration_ms": duration_ms,
                "error_type": type(exc).__name__,
                "db_persistence_status": db_status,
            },
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error=ErrorDetail(
                    code="FORECAST_GENERATION_FAILED",
                    message="Unable to generate forecast.",
                    request_id=request_id,
                )
            ).model_dump(),
            headers={"X-Request-ID": request_id},
        )
