"""SQLAlchemy 2.x ORM models for MySQL 8.0 forecast request/response logging."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for database ORM models."""


class ForecastLog(Base):
    """Persistent log of every POST /api/v1/forecast request and response."""

    __tablename__ = "forecast_logs"
    __table_args__ = (
        Index("ix_forecast_logs_created_at", "created_at"),
        Index("ix_forecast_logs_status", "status"),
        Index("ix_forecast_logs_company", "company"),
        {
            "mysql_charset": "utf8mb4",
            "mysql_collate": "utf8mb4_unicode_ci",
        },
    )

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    request_id: Mapped[str] = mapped_column(
        String(36),
        unique=True,
        index=True,
        nullable=False,
    )
    company: Mapped[str] = mapped_column(String(50), nullable=False)
    quarters: Mapped[Any] = mapped_column(JSON, nullable=False)
    forecast_period: Mapped[str] = mapped_column(String(100), nullable=False)
    include_qualitative: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True
    )
    analysis_focus: Mapped[Any] = mapped_column(JSON, nullable=False)
    request_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    response_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(100), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
