"""CLI script to initialize MySQL 8.0 tables safely without printing credentials."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config.settings import get_settings
from app.db.database import create_db_engine, init_database, sanitize_db_error


def main() -> int:
    """Create required database tables if they do not already exist."""
    settings = get_settings()
    target_label = (
        "configured DATABASE_URL"
        if settings.database_url.strip()
        else f"MySQL ({settings.mysql_host}:{settings.mysql_port}/{settings.mysql_database})"
    )

    try:
        engine = create_db_engine(settings)
        init_database(engine)
        print(f"Database initialization succeeded for {target_label} (tables verified: forecast_logs).")
        return 0
    except Exception as exc:
        print(
            f"Database initialization failed for {target_label}: {sanitize_db_error(exc)}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
