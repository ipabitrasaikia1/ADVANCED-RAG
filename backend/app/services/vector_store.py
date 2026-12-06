"""Qdrant vector store management for indexing and inspecting CounselBot chunks."""

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from app.core.exceptions import RetrievalError
from app.logging_config import get_logger
from app.models.schemas import ChunkMetadata, RetrievedChunk
from ingestion.parser_chunker import ChunkRecord

logger = get_logger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class VectorStoreService:
    """Manages Qdrant collection schema, idempotent upserts, and point inspection."""

    def __init__(
        self,
        collection_name: str,
        embedding_dimension: int = 384,
        qdrant_path: Path | str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension
        if client is not None:
            self.client = client
        elif qdrant_path == ":memory:":
            self.client = QdrantClient(":memory:")
        elif qdrant_path is not None:
            path_obj = Path(qdrant_path)
            path_obj.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path_obj))
        else:
            raise RetrievalError("Either qdrant_path or an existing QdrantClient must be provided.")

    def ensure_collection(self, recreate: bool = False) -> None:
        """Create the Qdrant collection with named dense + BM25 sparse vectors."""
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            logger.warning("Recreating Qdrant collection '%s'", self.collection_name)
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.embedding_dimension,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )
            logger.info(
                "Created Qdrant collection '%s' (dense=%d COSINE, sparse=BM25 IDF)",
                self.collection_name,
                self.embedding_dimension,
            )

    def delete_document_chunks(self, source_document: str) -> None:
        """Remove existing chunks for a document so updated/shrunk docs leave no stale points."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source_document",
                            match=models.MatchValue(value=source_document),
                        )
                    ]
                )
            ),
        )

    def upsert_chunks(
        self,
        chunks: list[ChunkRecord],
        dense_vectors: list[list[float]],
        sparse_vectors: list[models.SparseVector],
    ) -> int:
        """Upsert chunk points with both dense + sparse vectors and full metadata payload."""
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise RetrievalError("Mismatch between chunks and embedding vector counts.")
        if not chunks:
            return 0

        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector={
                    DENSE_VECTOR_NAME: dense_vec,
                    SPARSE_VECTOR_NAME: sparse_vec,
                },
                payload={
                    **chunk.metadata.model_dump(),
                    "text": chunk.text,
                },
            )
            for chunk, dense_vec, sparse_vec in zip(chunks, dense_vectors, sparse_vectors, strict=True)
        ]

        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(points)

    def get_collection_stats(self) -> dict[str, Any]:
        """Return basic collection statistics for health checks and verification."""
        if not self.client.collection_exists(self.collection_name):
            return {"exists": False, "points_count": 0}
        info = self.client.get_collection(self.collection_name)
        return {
            "exists": True,
            "collection_name": self.collection_name,
            "points_count": info.points_count,
            "status": str(info.status),
        }

    def inspect_points(
        self,
        limit: int = 5,
        payload_filter: models.Filter | None = None,
    ) -> list[dict[str, Any]]:
        """Scroll stored points (optionally filtered) for debugging metadata and payloads."""
        records, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=payload_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [{"id": str(rec.id), "payload": rec.payload} for rec in records]

    def dense_search(
        self,
        query_vector: list[float],
        query_filter: models.Filter | None = None,
        limit: int = 3,
    ) -> list[RetrievedChunk]:
        """Search the named dense vector space using cosine similarity."""
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                using=DENSE_VECTOR_NAME,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise RetrievalError(f"Dense search failed: {exc}") from exc
        return self._points_to_retrieved_chunks(response.points)

    def sparse_search(
        self,
        sparse_vector: models.SparseVector,
        query_filter: models.Filter | None = None,
        limit: int = 10,
    ) -> list[RetrievedChunk]:
        """Search the named BM25 sparse vector space."""
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=sparse_vector,
                using=SPARSE_VECTOR_NAME,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise RetrievalError(f"Sparse search failed: {exc}") from exc
        return self._points_to_retrieved_chunks(response.points)

    def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: models.SparseVector,
        query_filter: models.Filter | None = None,
        prefetch_limit: int = 20,
        limit: int = 10,
    ) -> list[RetrievedChunk]:
        """Execute single-query Hybrid Search (Dense + BM25) fused via RRF.

        Security: `query_filter` is attached to BOTH Prefetch branches so restricted
        chunks never enter either candidate list before RRF fusion.
        """
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector,
                        using=DENSE_VECTOR_NAME,
                        filter=query_filter,
                        limit=prefetch_limit,
                    ),
                    models.Prefetch(
                        query=sparse_vector,
                        using=SPARSE_VECTOR_NAME,
                        filter=query_filter,
                        limit=prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise RetrievalError(f"Hybrid search failed: {exc}") from exc
        return self._points_to_retrieved_chunks(response.points)

    @staticmethod
    def _points_to_retrieved_chunks(points: list[Any]) -> list[RetrievedChunk]:
        """Convert Qdrant ScoredPoint results into validated RetrievedChunk models."""
        results: list[RetrievedChunk] = []
        for point in points:
            payload = point.payload or {}
            text = str(payload.get("text", "")).strip()
            if not text:
                continue
            metadata = ChunkMetadata(
                source_document=payload["source_document"],
                collection=payload["collection"],
                access_roles=payload["access_roles"],
                matter_id=payload["matter_id"],
                section_title=payload["section_title"],
                chunk_type=payload["chunk_type"],
            )
            results.append(
                RetrievedChunk(
                    chunk_id=str(point.id),
                    score=float(point.score),
                    text=text,
                    metadata=metadata,
                )
            )
        return results
