"""Local FAISS vector store with metadata persistence and quarter filtering."""

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.models.qualitative import RetrievedChunk, TranscriptChunk
from app.rag.embeddings import EmbeddingProvider


def _normalize_filter_value(value: str) -> str:
    return value.strip().lower().replace(" ", "").replace("-", "").replace("_", "")


def _matches_filters(
    chunk: TranscriptChunk, filters: dict[str, Any] | None
) -> bool:
    """Evaluate metadata equality/membership filters against a chunk."""
    if not filters:
        return True

    meta_dict = chunk.metadata.model_dump()
    for key, expected in filters.items():
        if expected is None:
            continue
        actual = meta_dict.get(key)
        if actual is None:
            return False

        if isinstance(expected, (list, tuple, set)):
            expected_norm = {_normalize_filter_value(str(v)) for v in expected if v}
            if not expected_norm:
                continue
            if isinstance(actual, list):
                actual_norm = {_normalize_filter_value(str(v)) for v in actual}
                if not (actual_norm & expected_norm):
                    return False
            elif _normalize_filter_value(str(actual)) not in expected_norm:
                return False
        else:
            exp_norm = _normalize_filter_value(str(expected))
            if isinstance(actual, list):
                actual_norm = {_normalize_filter_value(str(v)) for v in actual}
                if exp_norm not in actual_norm:
                    return False
            elif _normalize_filter_value(str(actual)) != exp_norm:
                return False
    return True


class LocalFAISSVectorStore:
    """Reproducible local FAISS vector store persisted under data/vector_store/."""

    INDEX_FILENAME = "index.faiss"
    CHUNKS_FILENAME = "chunks.json"
    META_FILENAME = "index_meta.json"

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        store_dir: Path,
        collection_name: str = "tcs_earnings_calls",
    ) -> None:
        self.embedding_provider = embedding_provider
        self.store_dir = Path(store_dir)
        self.collection_name = collection_name
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[TranscriptChunk] = []

    @property
    def collection_dir(self) -> Path:
        return self.store_dir / self.collection_name

    @property
    def index_path(self) -> Path:
        return self.collection_dir / self.INDEX_FILENAME

    @property
    def chunks_path(self) -> Path:
        return self.collection_dir / self.CHUNKS_FILENAME

    @property
    def meta_path(self) -> Path:
        return self.collection_dir / self.META_FILENAME

    @property
    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        """Reset in-memory index and chunks."""
        self._index = None
        self._chunks = []

    def add_documents(self, chunks: list[TranscriptChunk]) -> int:
        """Embed and add transcript chunks to the FAISS index."""
        if not chunks:
            return 0

        vectors = self.embedding_provider.embed_documents([c.text for c in chunks])
        matrix = np.asarray(vectors, dtype="float32")
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("Embedding provider returned unexpected matrix shape.")

        if self._index is None:
            self._index = faiss.IndexFlatIP(matrix.shape[1])
        elif self._index.d != matrix.shape[1]:
            raise ValueError(
                f"Embedding dimension mismatch: index expects {self._index.d}, got {matrix.shape[1]}."
            )

        self._index.add(matrix)
        self._chunks.extend(chunks)
        return len(chunks)

    def similarity_search_with_score(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k matching chunks with cosine similarity scores."""
        if self._index is None or not self._chunks or top_k <= 0:
            return []

        query_vec = np.asarray(
            [self.embedding_provider.embed_query(query)], dtype="float32"
        )
        # Search across all indexed vectors when filtering so filtered subsets are not truncated.
        search_k = len(self._chunks) if filters else min(top_k, len(self._chunks))
        scores, indices = self._index.search(query_vec, search_k)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            if not _matches_filters(chunk, filters):
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    similarity_score=round(float(score), 4),
                )
            )
            if len(results) >= top_k:
                break

        return results

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[TranscriptChunk]:
        """Return top-k matching TranscriptChunk objects."""
        scored = self.similarity_search_with_score(
            query=query, top_k=top_k, filters=filters
        )
        return [
            TranscriptChunk(chunk_id=r.chunk_id, text=r.text, metadata=r.metadata)
            for r in scored
        ]

    def save(self) -> Path:
        """Persist FAISS index, chunk payload JSON, and index metadata to disk."""
        self.collection_dir.mkdir(parents=True, exist_ok=True)
        dim = self._index.d if self._index is not None else self.embedding_provider.dimension
        index_to_write = self._index or faiss.IndexFlatIP(dim)

        faiss.write_index(index_to_write, str(self.index_path))
        self.chunks_path.write_text(
            json.dumps(
                [chunk.model_dump(mode="json") for chunk in self._chunks],
                indent=2,
            ),
            encoding="utf-8",
        )
        self.meta_path.write_text(
            json.dumps(
                {
                    "collection_name": self.collection_name,
                    "embedding_model": self.embedding_provider.model_name,
                    "dimension": dim,
                    "chunk_count": len(self._chunks),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return self.collection_dir

    def load(self) -> bool:
        """Load persisted FAISS index and chunks from disk if present."""
        if not self.index_path.exists() or not self.chunks_path.exists():
            return False

        self._index = faiss.read_index(str(self.index_path))
        raw_chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        self._chunks = [TranscriptChunk.model_validate(item) for item in raw_chunks]
        return True
