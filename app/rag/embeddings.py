"""Configurable embedding abstraction for earnings-call RAG."""

from abc import ABC, abstractmethod
from typing import Any

from app.config.settings import Settings, get_settings


class EmbeddingProvider(ABC):
    """Abstract interface for text embedding providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimensionality produced by this provider."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for a batch of documents."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for a search query."""


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Local CPU-friendly embedding provider backed by sentence-transformers.

    Default model: ``sentence-transformers/all-MiniLM-L6-v2`` (384 dimensions).
    Chosen for zero-cost local reproducibility, fast CPU inference, and offline
    compatibility once cached.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._model: Any = None
        self._dimension: int | None = None

    def _load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device=self._device)
            dim_fn = getattr(
                self._model,
                "get_embedding_dimension",
                self._model.get_sentence_embedding_dimension,
            )
            self._dimension = int(dim_fn())
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load_model()
        assert self._dimension is not None
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vec.astype(float).tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        model = self._load_model()
        vector = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vector.astype(float).tolist()


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """API-based embedding provider using OpenAI embeddings via LangChain."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-3-small",
    ) -> None:
        if not api_key:
            raise ValueError(
                "EMBEDDING_API_KEY or LLM_API_KEY must be set when EMBEDDING_PROVIDER='openai'."
            )
        from langchain_openai import OpenAIEmbeddings

        self._model_name = model_name
        self._client = OpenAIEmbeddings(model=model_name, api_key=api_key)
        self._dimension = 3072 if "large" in model_name else 1536

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @staticmethod
    def _l2_normalize(vec: list[float]) -> list[float]:
        norm = sum(x * x for x in vec) ** 0.5
        if norm == 0.0:
            return vec
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        raw_vectors = self._client.embed_documents(texts)
        return [self._l2_normalize(v) for v in raw_vectors]

    def embed_query(self, text: str) -> list[float]:
        raw = self._client.embed_query(text)
        return self._l2_normalize(raw)


def create_embedding_provider(
    settings: Settings | None = None,
) -> EmbeddingProvider:
    """Create the configured EmbeddingProvider from application settings."""
    cfg = settings or get_settings()
    provider = cfg.embedding_provider.strip().lower()

    if provider in {"sentence_transformers", "sentence-transformers", "local"}:
        return SentenceTransformerEmbeddingProvider(model_name=cfg.embedding_model)

    if provider == "openai":
        api_key = cfg.embedding_api_key or cfg.llm_api_key
        return OpenAIEmbeddingProvider(
            api_key=api_key,
            model_name=cfg.embedding_model,
        )

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER '{cfg.embedding_provider}'. "
        "Supported providers: 'sentence_transformers', 'openai'."
    )
