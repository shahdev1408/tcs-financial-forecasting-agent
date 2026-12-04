"""CLI script for ingesting raw TCS financial reports into processed JSON."""

import argparse
import sys
from pathlib import Path

# Allow direct execution via `python scripts/ingest_documents.py` from repo root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config.settings import get_settings
from app.extraction.ingestion import ingest_financial_reports
from app.utils.logging import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for financial document ingestion."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Ingest raw TCS quarterly financial reports into processed JSON."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=settings.financial_reports_raw_dir,
        help="Directory containing raw financial report files (default from settings).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=settings.financial_reports_processed_dir,
        help="Directory where processed JSON files are written (default from settings).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-process documents even if file hash matches existing output.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print ingestion summary as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run financial report ingestion CLI and print summary report."""
    settings = get_settings()
    configure_logging(settings.log_level)
    args = build_parser().parse_args(argv)

    summary = ingest_financial_reports(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        force=args.force,
    )

    if args.json:
        print(summary.model_dump_json(indent=2))
    else:
        print("=== Financial Document Ingestion Summary ===")
        print(f"Raw directory:        {args.raw_dir}")
        print(f"Processed directory:  {args.processed_dir}")
        print(f"Documents discovered: {summary.discovered}")
        print(f"Successfully processed: {summary.processed}")
        print(f"Skipped (unchanged):  {summary.skipped}")
        print(f"Extraction failures:  {summary.failed}")
        if summary.results:
            print("\nDetails:")
            for item in summary.results:
                quarter = f" [{item.detected_quarter}]" if item.detected_quarter else ""
                pages = f" ({item.page_count} pages)" if item.page_count else ""
                err = f" -> ERROR: {item.error}" if item.error else ""
                print(f"  - {item.filename}: {item.status}{quarter}{pages}{err}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
