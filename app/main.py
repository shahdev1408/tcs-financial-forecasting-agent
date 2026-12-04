"""FastAPI application entrypoint and router wiring."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.forecast import router as forecast_router
from app.api.health import router as health_router
from app.config.settings import get_settings
from app.utils.logging import configure_logging, get_logger


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize application logging and lifecycle hooks."""
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = get_logger(__name__)
    logger.info(
        "Application starting",
        extra={
            "service": settings.app_name,
            "environment": settings.app_env,
            "mysql_enabled": settings.mysql_enabled,
        },
    )
    yield
    logger.info("Application shutting down", extra={"service": settings.app_name})


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(
        title="TCS Financial Forecasting Agent",
        description=(
            "AI financial analysis agent for Tata Consultancy Services (TCS) "
            "quarterly financial reports and earnings-call transcripts."
        ),
        version="0.1.0",
        debug=settings.app_debug,
        lifespan=lifespan,
    )
    application.include_router(health_router)
    application.include_router(forecast_router)
    return application


app = create_app()
