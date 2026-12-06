"""Dense semantic and BM25 sparse embedding service powered by FastEmbed."""

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client.models import SparseVector

from app.core.exceptions import RetrievalError
from app.logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Generates paired dense and BM25 sparse vectors for documents and queries."""

    def __init__(
        self,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        sparse_model_name: str = "Qdrant/bm25",
    ) -> None:
        self._dense_model_name = dense_model_name
        self._sparse_model_name = sparse_model_name
        self._dense_model: TextEmbedding | None = None
        self._sparse_model: SparseTextEmbedding | None = None

    @property
    def dense_model(self) -> TextEmbedding:
        """Lazily load the dense ONNX embedding model."""
        if self._dense_model is None:
            logger.info("Loading dense embedding model: %s", self._dense_model_name)
            self._dense_model = TextEmbedding(model_name=self._dense_model_name)
        return self._dense_model

    @property
    def sparse_model(self) -> SparseTextEmbedding:
        """Lazily load the BM25 sparse embedding model."""
        if self._sparse_model is None:
            logger.info("Loading sparse BM25 model: %s", self._sparse_model_name)
            self._sparse_model = SparseTextEmbedding(model_name=self._sparse_model_name)
        return self._sparse_model

    def embed_passages(self, texts: list[str]) -> tuple[list[list[float]], list[SparseVector]]:
        """Embed document chunks using passage-specific dense and BM25 encoders."""
        if not texts:
            return [], []

        try:
            dense_vecs = [vec.tolist() for vec in self.dense_model.passage_embed(texts)]
            sparse_vecs = [
                SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist())
                for sp in self.sparse_model.passage_embed(texts)
            ]
            return dense_vecs, sparse_vecs
        except Exception as exc:
            raise RetrievalError(f"Failed to embed passages: {exc}") from exc

    def embed_query(self, query: str) -> tuple[list[float], SparseVector]:
        """Embed a user search query using query-specific dense and BM25 encoders."""
        cleaned = query.strip()
        if not cleaned:
            raise RetrievalError("Cannot embed an empty query.")

        try:
            dense_vec = next(iter(self.dense_model.query_embed(cleaned))).tolist()
            sparse_raw = next(iter(self.sparse_model.query_embed(cleaned)))
            sparse_vec = SparseVector(
                indices=sparse_raw.indices.tolist(),
                values=sparse_raw.values.tolist(),
            )
            return dense_vec, sparse_vec
        except Exception as exc:
            raise RetrievalError(f"Failed to embed query: {exc}") from exc
