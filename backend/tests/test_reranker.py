"""Phase 6 tests: Cross-Encoder reranking and top-10 -> top-3 pipeline integration."""

from app.models.schemas import ChunkMetadata, RetrievedChunk
from app.services.embeddings import EmbeddingService
from app.services.rag_pipeline import HybridRAGPipeline
from app.services.reranker import CrossEncoderReranker
from app.services.vector_store import VectorStoreService
from ingestion.parser_chunker import ChunkRecord
from tests.test_basic_rag import FakeLLMService


def _retrieved(chunk_id: str, doc: str, section: str, text: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=score,
        text=text,
        metadata=ChunkMetadata(
            source_document=doc,
            collection="contracts",
            access_roles=["corporate_counsel", "general_counsel"],
            matter_id="NONE",
            section_title=section,
            chunk_type="text",
        ),
    )


def test_cross_encoder_reranks_relevant_chunk_to_top() -> None:
    """Reranker should promote the genuinely answering passage above keyword/overview decoys."""
    reranker = CrossEncoderReranker()
    candidates = [
        _retrieved(
            "1",
            "Playbook.pdf",
            "5. Prohibited Clauses",
            "Prohibited clauses include uncapped liability and unilateral termination.",
            score=0.9,
        ),
        _retrieved(
            "2",
            "Vendor_MSA_Template.pdf",
            "12. Limitation of Liability",
            "Clause 12.1 caps aggregate vendor liability at twelve months of fees paid.",
            score=0.8,
        ),
        _retrieved(
            "3",
            "Handbook.pdf",
            "Office Locations",
            "Veridian Legal Hub operates in Mumbai, Pune, and Delhi.",
            score=0.7,
        ),
    ]

    top = reranker.rerank("What does Clause 12.1 say about liability?", candidates, top_k=2)

    assert len(top) == 2
    assert top[0].metadata.section_title == "12. Limitation of Liability"
    assert top[0].score > top[1].score


def test_cross_encoder_min_score_filters_out_irrelevant_chunks() -> None:
    """All-irrelevant candidates below min_score return an empty list."""
    reranker = CrossEncoderReranker()
    candidates = [
        _retrieved("1", "Handbook.pdf", "Offices", "Legal Hub offices are in Mumbai and Pune.")
    ]
    top = reranker.rerank("What is the cafeteria lunch menu?", candidates, top_k=3, min_score=0.0)
    assert top == []


def test_hybrid_pipeline_passes_only_reranked_top_k_to_llm() -> None:
    """Verify HybridRAGPipeline narrows 5 candidates -> top 2 reranked chunks in LLM prompt."""
    embedder = EmbeddingService()
    reranker = CrossEncoderReranker()
    store = VectorStoreService("test_rerank_pipe", 384, ":memory:")
    store.ensure_collection(recreate=True)

    records = [
        ChunkRecord(
            chunk_id=f"00000000-0000-0000-0000-00000000040{i}",
            text=text,
            metadata=ChunkMetadata(
                source_document="Vendor_MSA_Template.pdf",
                collection="contracts",
                access_roles=["corporate_counsel", "general_counsel"],
                matter_id="NONE",
                section_title=sec,
                chunk_type="text",
            ),
        )
        for i, (sec, text) in enumerate(
            [
                ("1. Definitions", "Definitions of Agreement, Vendor, and Services."),
                ("5. Payment", "Invoices are payable within 45 days."),
                ("8. Data Protection", "Vendor must notify Veridian of any data breach within 24 hours."),
                ("10. Audit", "Veridian may audit vendor compliance once per year."),
                ("15. Notices", "Notices must be sent in writing to LegalDesk."),
            ],
            start=1,
        )
    ]
    d_vecs, s_vecs = embedder.embed_passages([r.text for r in records])
    store.upsert_chunks(records, d_vecs, s_vecs)

    fake_llm = FakeLLMService("Vendor must notify within 24 hours.")
    pipe = HybridRAGPipeline(embedder=embedder, vector_store=store, llm=fake_llm, reranker=reranker)  # type: ignore[arg-type]
    res = pipe.run("How fast must a vendor report a data breach?", top_k=5, context_k=2)

    assert res.access_status == "ok"
    assert len(res.retrieved_chunks) == 2
    assert res.retrieved_chunks[0].metadata.section_title == "8. Data Protection"
    assert "[Source 3]" not in fake_llm.last_user_prompt
