"""End-to-end transcript ingestion, chunking, indexing, and retrieval pipeline."""

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config.settings import Settings, get_settings
from app.extraction.ingestion import identify_quarter_period
from app.extraction.parser import (
    DocumentParseError,
    normalize_text,
    parse_pdf_document,
)
from app.models.qualitative import (
    ProcessedTranscript,
    RetrievedChunk,
    TranscriptChunk,
    TranscriptIngestionSummary,
    TranscriptMetadata,
    TranscriptPage,
)
from app.rag.chunker import TranscriptChunker
from app.rag.embeddings import EmbeddingProvider, create_embedding_provider
from app.rag.vector_store import LocalFAISSVectorStore
from app.utils.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_TRANSCRIPT_EXTENSIONS = frozenset({".txt", ".md", ".pdf"})

_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_TEXT_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),?\s+(20\d{2})\b",
    re.IGNORECASE,
)
_MONTH_MAP = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


class TranscriptParseError(Exception):
    """Raised when an earnings-call transcript cannot be parsed."""


def _detect_transcript_date(text: str) -> str | None:
    sample = text[:2500]
    iso = _ISO_DATE_RE.search(sample)
    if iso:
        return iso.group(1)

    m = _TEXT_DATE_RE.search(sample)
    if m:
        month = _MONTH_MAP[m.group(1).lower()]
        day = int(m.group(2))
        year = int(m.group(3))
        return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def detect_transcript_metadata(text: str, filename: str) -> TranscriptMetadata:
    """Detect company, fiscal quarter, fiscal year, and date from transcript text."""
    period = identify_quarter_period(text, filename=filename)
    quarter = None
    fiscal_year = None
    sort_key = 0
    if period is not None:
        quarter = period.fiscal_quarter or period.calendar_quarter
        fiscal_year = period.fiscal_year
        sort_key = period.sort_key

    company = "TCS"
    if re.search(r"\b(TCS|Tata\s+Consultancy\s+Services)\b", text[:3000], re.IGNORECASE):
        company = "TCS"

    return TranscriptMetadata(
        company=company,
        quarter=quarter,
        fiscal_year=fiscal_year,
        transcript_date=_detect_transcript_date(text),
        source_document=filename,
        sort_key=sort_key,
    )


def parse_transcript_file(file_path: Path) -> tuple[str, list[TranscriptPage]]:
    """Parse a .txt, .md, or .pdf transcript preserving page boundaries for PDFs."""
    if not file_path.exists() or not file_path.is_file():
        raise TranscriptParseError(f"Transcript file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_TRANSCRIPT_EXTENSIONS:
        raise TranscriptParseError(
            f"Unsupported transcript format '{suffix}' for '{file_path.name}'."
        )

    if file_path.stat().st_size == 0:
        raise TranscriptParseError(f"Empty transcript file (0 bytes): {file_path.name}")

    if suffix == ".pdf":
        try:
            pdf_pages = parse_pdf_document(file_path)
        except DocumentParseError as exc:
            raise TranscriptParseError(str(exc)) from exc
        return "pdf", [
            TranscriptPage(page_number=p.page_number, text=p.text)
            for p in pdf_pages
            if p.text
        ]

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise TranscriptParseError(
            f"Transcript '{file_path.name}' is not valid UTF-8: {exc}"
        ) from exc

    normalized = normalize_text(raw_text)
    if not normalized:
        raise TranscriptParseError(
            f"Transcript '{file_path.name}' contains no extractable text."
        )

    return suffix.lstrip("."), [TranscriptPage(page_number=None, text=normalized)]


def _sha256_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TranscriptRAGPipeline:
    """Coordinates transcript ingestion, chunking, embedding, FAISS indexing, and retrieval."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: LocalFAISSVectorStore | None = None,
        chunker: TranscriptChunker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_provider = embedding_provider or create_embedding_provider(
            self.settings
        )
        self.vector_store = vector_store or LocalFAISSVectorStore(
            embedding_provider=self.embedding_provider,
            store_dir=self.settings.vector_store_dir,
            collection_name=self.settings.vector_collection_name,
        )
        self.chunker = chunker or TranscriptChunker(
            target_tokens=self.settings.rag_chunk_size_tokens,
            overlap_tokens=self.settings.rag_chunk_overlap_tokens,
        )

    def ingest_and_index(
        self,
        raw_dir: Path | None = None,
        processed_dir: Path | None = None,
        rebuild: bool = True,
    ) -> TranscriptIngestionSummary:
        """Ingest raw transcripts, persist processed JSON, and rebuild/update FAISS index."""
        raw_path = Path(raw_dir or self.settings.earnings_calls_raw_dir)
        proc_path = Path(processed_dir or self.settings.earnings_calls_processed_dir)
        summary = TranscriptIngestionSummary(
            vector_index_path=str(self.vector_store.collection_dir)
        )

        if not raw_path.exists():
            logger.warning(
                "Raw earnings calls directory does not exist",
                extra={"raw_dir": str(raw_path)},
            )
            return summary

        proc_path.mkdir(parents=True, exist_ok=True)
        files = sorted(
            p
            for p in raw_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_TRANSCRIPT_EXTENSIONS
        )
        summary.documents_discovered = len(files)

        if rebuild:
            self.vector_store.clear()
        else:
            self.vector_store.load()

        all_chunks: list[TranscriptChunk] = []
        manifest: dict[str, dict] = {}
        for m_path in (
            raw_path.parent.parent / "sources_manifest.json",
            Path("data/sources_manifest.json"),
        ):
            if m_path.exists():
                try:
                    import json

                    manifest = json.loads(m_path.read_text(encoding="utf-8"))
                    break
                except Exception:
                    pass

        for file_path in files:
            try:
                doc_type, pages = parse_transcript_file(file_path)
                normalized_text = "\n\n".join(p.text for p in pages)
                metadata = detect_transcript_metadata(normalized_text, file_path.name)
                m_entry = manifest.get(file_path.name, {})
                if m_entry:
                    metadata.title = m_entry.get("title") or metadata.title
                    metadata.source_url = m_entry.get("source_url") or metadata.source_url
                    if m_entry.get("retrieved_at"):
                        try:
                            metadata.retrieved_at = datetime.fromisoformat(
                                str(m_entry["retrieved_at"]).replace("Z", "+00:00")
                            )
                        except ValueError:
                            pass

                processed = ProcessedTranscript(
                    document_id=file_path.stem,
                    source_filename=file_path.name,
                    source_path=str(file_path),
                    file_hash=_sha256_file(file_path),
                    document_type=doc_type,
                    ingested_at=datetime.now(timezone.utc),
                    metadata=metadata,
                    pages=pages,
                    normalized_text=normalized_text,
                )

                out_file = proc_path / f"{file_path.stem}.json"
                out_file.write_text(
                    processed.model_dump_json(indent=2), encoding="utf-8"
                )

                chunks = self.chunker.chunk_transcript(processed)
                all_chunks.extend(chunks)
                summary.documents_processed += 1
                summary.chunks_created += len(chunks)

                logger.info(
                    "Processed earnings-call transcript",
                    extra={
                        "source_filename": file_path.name,
                        "quarter": metadata.quarter,
                        "chunks": len(chunks),
                    },
                )
            except TranscriptParseError as exc:
                summary.documents_failed += 1
                summary.errors.append(f"{file_path.name}: {exc}")
                logger.error(
                    "Failed to parse transcript",
                    extra={"source_filename": file_path.name, "error": str(exc)},
                )
            except Exception as exc:
                summary.documents_failed += 1
                summary.errors.append(f"{file_path.name}: Unexpected error: {exc}")
                logger.exception(
                    "Unexpected error processing transcript",
                    extra={"source_filename": file_path.name},
                )

        if all_chunks:
            added = self.vector_store.add_documents(all_chunks)
            summary.embeddings_generated = added
            saved_dir = self.vector_store.save()
            summary.vector_index_path = str(saved_dir)

        return summary

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve semantically relevant transcript chunks, loading persisted index if needed."""
        if self.vector_store.count == 0:
            self.vector_store.load()

        if self.vector_store.count == 0:
            return []

        return self.vector_store.similarity_search_with_score(
            query=query, top_k=top_k, filters=filters
        )
