from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application settings
    app_name: str = Field(default="tcs-financial-forecasting-agent")
    app_env: Literal["development", "staging", "production", "test"] = Field(
        default="development"
    )
    app_debug: bool = Field(default=False)
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO"
    )

    # Single configurable LLM provider (modular interface for later phases)
    llm_provider: str = Field(default="openai")
    llm_api_key: str = Field(default="", repr=False)
    llm_model: str = Field(default="gpt-4o-mini")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_timeout_seconds: int = Field(default=60, ge=5, le=300)

    # Embedding & Vector Store settings (Phase 3 RAG)
    embedding_provider: str = Field(default="sentence_transformers")
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    embedding_api_key: str = Field(default="", repr=False)
    vector_store_dir: Path = Field(default=Path("data/vector_store"))
    vector_collection_name: str = Field(default="tcs_earnings_calls")
    rag_chunk_size_tokens: int = Field(default=650, ge=200, le=2000)
    rag_chunk_overlap_tokens: int = Field(default=120, ge=0, le=500)

    # Data ingestion directories
    financial_reports_raw_dir: Path = Field(default=Path("data/financial_reports/raw"))
    financial_reports_processed_dir: Path = Field(
        default=Path("data/financial_reports/processed")
    )
    earnings_calls_raw_dir: Path = Field(default=Path("data/earnings_calls/raw"))
    earnings_calls_processed_dir: Path = Field(
        default=Path("data/earnings_calls/processed")
    )

    # MySQL 8.0 persistence settings (Phase 6)
    mysql_enabled: bool = Field(default=True)
    mysql_host: str = Field(default="localhost")
    mysql_port: int = Field(default=3306, ge=1, le=65535)
    mysql_user: str = Field(default="root")
    mysql_password: str = Field(default="", repr=False)
    mysql_database: str = Field(default="tcs_forecasting")
    mysql_pool_size: int = Field(default=5, ge=1, le=50)
    mysql_max_overflow: int = Field(default=10, ge=0, le=100)
    database_url: str = Field(default="", repr=False)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
