"""Agent orchestration, prompts, state, and configurable LLM abstraction."""

from app.agent.llm_factory import (
    LLMProvider,
    OpenAILLMProvider,
    create_llm_provider,
    is_llm_configured,
)
from app.agent.prompts import (
    FORECAST_SYNTHESIS_PROMPT,
    FORECAST_SYNTHESIS_PROMPT_VERSION,
    QUALITATIVE_ANALYSIS_PROMPT_VERSION,
    QUALITATIVE_SYSTEM_PROMPT,
    build_forecast_synthesis_prompt,
    build_qualitative_user_prompt,
)
from app.agent.state import AgentState, ForecastEvidence, ToolCallRecord

__all__ = [
    "AgentState",
    "FORECAST_SYNTHESIS_PROMPT",
    "FORECAST_SYNTHESIS_PROMPT_VERSION",
    "ForecastEvidence",
    "LLMProvider",
    "OpenAILLMProvider",
    "QUALITATIVE_ANALYSIS_PROMPT_VERSION",
    "QUALITATIVE_SYSTEM_PROMPT",
    "ToolCallRecord",
    "build_forecast_synthesis_prompt",
    "build_qualitative_user_prompt",
    "create_llm_provider",
    "is_llm_configured",
]
