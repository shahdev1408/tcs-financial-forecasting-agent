"""RAG pipeline package for earnings-call transcripts."""

from app.rag.chunker import TranscriptChunker, estimate_tokens
from app.rag.embeddings import (
    EmbeddingProvider,
    OpenAIEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    create_embedding_provider,
)
from app.rag.pipeline import (
    TranscriptParseError,
    TranscriptRAGPipeline,
    detect_transcript_metadata,
    parse_transcript_file,
)
from app.rag.vector_store import LocalFAISSVectorStore

__all__ = [
    "EmbeddingProvider",
    "LocalFAISSVectorStore",
    "OpenAIEmbeddingProvider",
    "SentenceTransformerEmbeddingProvider",
    "TranscriptChunker",
    "TranscriptParseError",
    "TranscriptRAGPipeline",
    "create_embedding_provider",
    "detect_transcript_metadata",
    "estimate_tokens",
    "parse_transcript_file",
]
