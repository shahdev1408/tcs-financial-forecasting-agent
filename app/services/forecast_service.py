"""Thin application service layer for forecast generation."""

from uuid import uuid4

from app.agent.orchestrator import ForecastOrchestrator
from app.models.forecast import ForecastResult
from app.models.requests import ForecastRequest


class ForecastService:
    """Validates forecast requests and delegates execution to ForecastOrchestrator."""

    def __init__(self, orchestrator: ForecastOrchestrator | None = None) -> None:
        self.orchestrator = orchestrator or ForecastOrchestrator()

    def generate_forecast(
        self,
        request: ForecastRequest | dict,
        request_id: str | None = None,
    ) -> ForecastResult:
        """Validate input request, invoke orchestrator, and attach correlation ID."""
        correlation_id = request_id or str(uuid4())
        validated = ForecastRequest.model_validate(request)
        result = self.orchestrator.run(validated)
        result.request_id = correlation_id
        return result
