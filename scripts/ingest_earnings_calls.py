"""CLI script to ingest earnings-call transcripts, chunk, embed, and persist FAISS index."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config.settings import get_settings
from app.rag.embeddings import create_embedding_provider
from app.rag.pipeline import TranscriptRAGPipeline
from app.rag.vector_store import LocalFAISSVectorStore
from app.utils.logging import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for earnings-call transcript ingestion."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Ingest TCS earnings-call transcripts and build the local FAISS RAG index."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=settings.earnings_calls_raw_dir,
        help="Directory containing raw transcript files (.txt, .md, .pdf).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=settings.earnings_calls_processed_dir,
        help="Directory where processed transcript JSON files are saved.",
    )
    parser.add_argument(
        "--vector-store-dir",
        type=Path,
        default=settings.vector_store_dir,
        help="Base directory where the FAISS index is persisted.",
    )
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        help="Append to existing index instead of rebuilding from raw transcripts.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output summary as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run transcript ingestion and vector index build."""
    settings = get_settings()
    configure_logging(settings.log_level)
    args = build_parser().parse_args(argv)

    embedding_provider = create_embedding_provider(settings)
    vector_store = LocalFAISSVectorStore(
        embedding_provider=embedding_provider,
        store_dir=args.vector_store_dir,
        collection_name=settings.vector_collection_name,
    )
    pipeline = TranscriptRAGPipeline(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        settings=settings,
    )

    summary = pipeline.ingest_and_index(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        rebuild=not args.no_rebuild,
    )

    if args.json:
        print(summary.model_dump_json(indent=2))
    else:
        print("=== Earnings-Call Transcript Ingestion Summary ===")
        print(f"Documents discovered: {summary.documents_discovered}")
        print(f"Documents processed:  {summary.documents_processed}")
        print(f"Documents failed:     {summary.documents_failed}")
        print(f"Chunks created:       {summary.chunks_created}")
        print(f"Embeddings generated: {summary.embeddings_generated}")
        print(f"Vector index saved:   {summary.vector_index_path}")
        if summary.errors:
            print("\nErrors:")
            for err in summary.errors:
                print(f"  - {err}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
