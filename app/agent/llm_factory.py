"""Modular LLM provider abstraction with a single configurable default provider."""

from abc import ABC, abstractmethod
from typing import TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from app.config.settings import Settings, get_settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_PLACEHOLDER_KEYS = frozenset({"", "your-llm-api-key-here", "changeme", "placeholder"})


class LLMProvider(ABC):
    """Abstract interface for structured LLM invocation."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Configured provider identifier."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model identifier."""

    @abstractmethod
    def invoke_structured(
        self,
        messages: list[BaseMessage],
        output_schema: type[SchemaT],
    ) -> SchemaT:
        """Invoke the LLM and return a validated Pydantic schema instance."""


class OpenAILLMProvider(LLMProvider):
    """Single configurable LLM provider using LangChain ChatOpenAI."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.1,
        max_retries: int = 3,
        timeout_seconds: int = 60,
    ) -> None:
        if not api_key or api_key.strip().lower() in _PLACEHOLDER_KEYS:
            raise ValueError("A valid LLM_API_KEY is required for OpenAILLMProvider.")

        from langchain_openai import ChatOpenAI

        self._model_name = model
        self._client = ChatOpenAI(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_retries=max_retries,
            timeout=timeout_seconds,
        )

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model_name

    def invoke_structured(
        self,
        messages: list[BaseMessage],
        output_schema: type[SchemaT],
    ) -> SchemaT:
        structured_llm = self._client.with_structured_output(output_schema)
        result = structured_llm.invoke(messages)
        if isinstance(result, output_schema):
            return result
        return output_schema.model_validate(result)


def is_llm_configured(settings: Settings | None = None) -> bool:
    """Return True when an LLM provider (not 'none') and real API key are configured."""
    cfg = settings or get_settings()
    provider = (cfg.llm_provider or "").strip().lower()
    if provider in {"", "none", "disabled", "deterministic"}:
        return False
    key = (cfg.llm_api_key or "").strip()
    return bool(key) and key.lower() not in _PLACEHOLDER_KEYS


def create_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Instantiate the configured LLM provider from environment settings."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()

    if provider in {"none", "disabled", "deterministic"}:
        raise ValueError(
            "LLM_PROVIDER is set to deterministic/disabled mode ('none')."
        )

    if provider == "openai":
        return OpenAILLMProvider(
            api_key=cfg.llm_api_key,
            model=cfg.llm_model,
            temperature=cfg.llm_temperature,
            max_retries=cfg.llm_max_retries,
            timeout_seconds=cfg.llm_timeout_seconds,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{cfg.llm_provider}'. "
        "Supported values: 'openai', 'none'."
    )
