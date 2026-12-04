"""CLI script to fetch official TCS financial reports and earnings-call transcripts."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config.settings import get_settings
from app.sources.document_downloader import DocumentDownloader
from app.sources.tcs_sources import get_tcs_document_sources
from app.utils.logging import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for real TCS document acquisition."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Download official TCS quarterly reports and earnings-call transcripts."
    )
    parser.add_argument(
        "--quarters",
        nargs="+",
        default=None,
        help="Optional fiscal quarters to fetch (e.g. 'Q4 FY26' 'Q1 FY27' 'Q2 FY27').",
    )
    parser.add_argument(
        "--financial-raw-dir",
        type=Path,
        default=settings.financial_reports_raw_dir,
        help="Target directory for raw financial report PDFs.",
    )
    parser.add_argument(
        "--earnings-raw-dir",
        type=Path,
        default=settings.earnings_calls_raw_dir,
        help="Target directory for raw earnings-call transcript PDFs.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("data/sources_manifest.json"),
        help="Path to source metadata manifest JSON.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP request timeout in seconds.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download documents even if unchanged local files exist.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print acquisition summary as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Download official TCS documents and report summary."""
    settings = get_settings()
    configure_logging(settings.log_level)
    args = build_parser().parse_args(argv)

    sources = get_tcs_document_sources(quarters=args.quarters)
    downloader = DocumentDownloader(timeout_seconds=args.timeout)
    summary = downloader.download_all(
        sources=sources,
        financial_raw_dir=args.financial_raw_dir,
        earnings_raw_dir=args.earnings_raw_dir,
        manifest_path=args.manifest_path,
        force=args.force,
    )

    if args.json:
        print(summary.model_dump_json(indent=2))
    else:
        print("=== TCS Real Document Acquisition Summary ===")
        print(f"Sources discovered: {summary.discovered}")
        print(f"Downloaded (new):   {summary.downloaded}")
        print(f"Updated:            {summary.updated}")
        print(f"Skipped unchanged:  {summary.skipped_unchanged}")
        print(f"Failed:             {summary.failed}")
        print(f"Manifest saved:     {summary.manifest_path}")
        if summary.results:
            print("\nDetails:")
            for item in summary.results:
                size_kb = f" ({item.size_bytes // 1024} KB)" if item.size_bytes else ""
                err = f" -> ERROR: {item.error}" if item.error else ""
                print(
                    f"  - [{item.quarter}] {item.document_type}: "
                    f"{item.local_filename} -> {item.status}{size_kb}{err}"
                )

    return 1 if summary.failed > 0 and (summary.downloaded + summary.skipped_unchanged + summary.updated) == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
