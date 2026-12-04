"""Health-check router."""

from fastapi import APIRouter
from pydantic import BaseModel

from app.config.settings import get_settings

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    """Structured response for service health checks."""

    status: str
    service: str


@router.get("/health", response_model=HealthResponse)
@router.get("/api/v1/health", response_model=HealthResponse, include_in_schema=False)
async def health_check() -> HealthResponse:
    """Return service liveness status without requiring external dependencies."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service=settings.app_name,
    )
