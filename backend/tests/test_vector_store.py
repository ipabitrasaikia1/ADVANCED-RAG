"""Phase 3 tests: dense + BM25 embeddings, Qdrant indexing, idempotency, and payload filters."""

from qdrant_client import models

from app.models.schemas import ChunkMetadata
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStoreService
from ingestion.parser_chunker import ChunkRecord


def _sample_chunk(chunk_id: str, doc: str, matter: str, text: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            source_document=doc,
            collection="contracts",
            access_roles=["corporate_counsel", "general_counsel"],
            matter_id=matter,
            section_title="1. Overview",
            chunk_type="text",
        ),
    )


def test_embedding_service_produces_dense_and_sparse_vectors() -> None:
    """Verify FastEmbed outputs 384-d dense vectors and BM25 sparse vectors."""
    embedder = EmbeddingService()
    dense_vecs, sparse_vecs = embedder.embed_passages(
        ["Clause 12.1 Limitation of Liability: Vendor liability is capped at fees paid."]
    )
    assert len(dense_vecs) == 1
    assert len(dense_vecs[0]) == 384
    assert len(sparse_vecs) == 1
    assert len(sparse_vecs[0].indices) > 0
    assert len(sparse_vecs[0].indices) == len(sparse_vecs[0].values)

    q_dense, q_sparse = embedder.embed_query("Clause 12.1")
    assert len(q_dense) == 384
    assert len(q_sparse.indices) > 0


def test_vector_store_upsert_stale_cleanup_and_metadata_filter() -> None:
    """Verify indexing, stale-chunk cleanup when a doc shrinks, and payload filtering."""
    embedder = EmbeddingService()
    store = VectorStoreService(
        collection_name="test_legal_docs",
        embedding_dimension=384,
        qdrant_path=":memory:",
    )
    store.ensure_collection(recreate=True)

    initial_chunks = [
        _sample_chunk("00000000-0000-0000-0000-000000000001", "DocA.pdf", "NONE", "General contract rule."),
        _sample_chunk("00000000-0000-0000-0000-000000000002", "DocA.pdf", "NONE", "Old deleted clause."),
        _sample_chunk("00000000-0000-0000-0000-000000000003", "Falcon.pdf", "MTR-017", "Project Falcon memo."),
    ]
    d_vecs, s_vecs = embedder.embed_passages([c.text for c in initial_chunks])
    assert store.upsert_chunks(initial_chunks, d_vecs, s_vecs) == 3
    assert store.get_collection_stats()["points_count"] == 3

    # Simulate DocA.pdf shrinking from 2 chunks to 1 chunk: stale chunk 2 must disappear.
    store.delete_document_chunks("DocA.pdf")
    updated_doc_a = [
        _sample_chunk("00000000-0000-0000-0000-000000000001", "DocA.pdf", "NONE", "Updated contract rule.")
    ]
    ud_vecs, us_vecs = embedder.embed_passages([c.text for c in updated_doc_a])
    store.upsert_chunks(updated_doc_a, ud_vecs, us_vecs)

    assert store.get_collection_stats()["points_count"] == 2

    # Inspect filtered points: only MTR-017 should appear when filtered by matter_id == MTR-017.
    mtr_points = store.inspect_points(
        limit=10,
        payload_filter=models.Filter(
            must=[models.FieldCondition(key="matter_id", match=models.MatchValue(value="MTR-017"))]
        ),
    )
    assert len(mtr_points) == 1
    assert mtr_points[0]["payload"]["source_document"] == "Falcon.pdf"
