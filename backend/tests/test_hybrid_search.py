"""Phase 5 tests: single-query Qdrant Hybrid Search (Dense + BM25 + RRF)."""

from qdrant_client import models

from app.models.schemas import ChunkMetadata
from app.services.embeddings import EmbeddingService
from app.services.rag_pipeline import HybridRAGPipeline
from app.services.vector_store import VectorStoreService
from ingestion.parser_chunker import ChunkRecord
from tests.test_basic_rag import FakeLLMService


def _make_chunk(
    chunk_id: str,
    doc: str,
    section: str,
    text: str,
    matter_id: str = "NONE",
    collection: str = "ip",
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            source_document=doc,
            collection=collection,  # type: ignore[arg-type]
            access_roles=["litigation_counsel", "general_counsel"],
            matter_id=matter_id,
            section_title=section,
            chunk_type="text",
        ),
    )


def test_hybrid_search_ranks_exact_identifier_above_generic_semantic_chunk() -> None:
    """BM25 + RRF fusion must surface exact legal identifiers like TM-4851122 at rank #1."""
    embedder = EmbeddingService()
    store = VectorStoreService("test_hybrid", 384, ":memory:")
    store.ensure_collection(recreate=True)

    chunks = [
        _make_chunk(
            "00000000-0000-0000-0000-000000000101",
            "Trademark_Guide.pdf",
            "Trademark Overview",
            "General brand protection overview and portfolio governance guidelines.",
        ),
        _make_chunk(
            "00000000-0000-0000-0000-000000000102",
            "Trademark_Guide.pdf",
            "1. Registered Marks",
            "Mark VERIDIAN, registration TM-4851122, Classes 1, 5 and 35.",
        ),
        _make_chunk(
            "00000000-0000-0000-0000-000000000103",
            "Patent_Guide.pdf",
            "2. Granted Patents",
            "Granted patent IN 512345 covers a sustained-release pharmaceutical coating.",
        ),
    ]
    d_vecs, s_vecs = embedder.embed_passages([c.text for c in chunks])
    store.upsert_chunks(chunks, d_vecs, s_vecs)

    q_dense, q_sparse = embedder.embed_query("What does trademark TM-4851122 cover?")
    hybrid_hits = store.hybrid_search(q_dense, q_sparse, limit=3)

    assert len(hybrid_hits) == 3
    assert hybrid_hits[0].metadata.section_title == "1. Registered Marks"
    assert "TM-4851122" in hybrid_hits[0].text


def test_hybrid_search_applies_filter_to_both_dense_and_sparse_branches() -> None:
    """Restricted matter chunks must never enter either dense or sparse prefetch branch."""
    embedder = EmbeddingService()
    store = VectorStoreService("test_hybrid_filter", 384, ":memory:")
    store.ensure_collection(recreate=True)

    chunks = [
        _make_chunk(
            "00000000-0000-0000-0000-000000000201",
            "Public_Policy.pdf",
            "1. General",
            "Standard contract policy for Veridian vendors.",
            matter_id="NONE",
            collection="contracts",
        ),
        _make_chunk(
            "00000000-0000-0000-0000-000000000202",
            "Project_Falcon_Due_Diligence_Memo.pdf",
            "2. Findings",
            "Confidential code FALCON-TERM-99 affects Tessera Motors.",
            matter_id="MTR-017",
            collection="contracts",
        ),
    ]
    d_vecs, s_vecs = embedder.embed_passages([c.text for c in chunks])
    store.upsert_chunks(chunks, d_vecs, s_vecs)

    no_falcon_filter = models.Filter(
        must=[models.FieldCondition(key="matter_id", match=models.MatchValue(value="NONE"))]
    )
    q_dense, q_sparse = embedder.embed_query("FALCON-TERM-99")
    hits = store.hybrid_search(q_dense, q_sparse, query_filter=no_falcon_filter, limit=5)

    assert all(h.metadata.matter_id == "NONE" for h in hits)
    assert all("FALCON-TERM-99" not in h.text for h in hits)


def test_hybrid_rag_pipeline_returns_ok_and_sources() -> None:
    """Verify HybridRAGPipeline passes top fused chunks to LLM and returns citations."""
    embedder = EmbeddingService()
    store = VectorStoreService("test_hybrid_pipe", 384, ":memory:")
    store.ensure_collection(recreate=True)

    chunks = [
        _make_chunk(
            "00000000-0000-0000-0000-000000000301",
            "Patent_Guide.pdf",
            "2. Granted Patents",
            "Patent IN 512345 covers a sustained-release pharmaceutical coating.",
        )
    ]
    d_vecs, s_vecs = embedder.embed_passages([c.text for c in chunks])
    store.upsert_chunks(chunks, d_vecs, s_vecs)

    fake_llm = FakeLLMService("Patent IN 512345 covers a sustained-release coating.")
    pipe = HybridRAGPipeline(embedder=embedder, vector_store=store, llm=fake_llm)  # type: ignore[arg-type]
    res = pipe.run("What does patent IN 512345 cover?")

    assert res.access_status == "ok"
    assert len(res.sources) == 1
    assert res.sources[0].source_document == "Patent_Guide.pdf"
