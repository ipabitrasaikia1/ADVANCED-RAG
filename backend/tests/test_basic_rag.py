"""Phase 4 tests: Basic dense RAG pipeline, prompt formatting, and source citations."""

from qdrant_client import models

from app.models.schemas import ChunkMetadata
from app.prompts.rag_prompts import NEUTRAL_NO_RESULTS_MESSAGE, build_rag_user_prompt
from app.services.embeddings import EmbeddingService
from app.services.rag_pipeline import BasicRAGPipeline
from app.services.vector_store import VectorStoreService
from ingestion.parser_chunker import ChunkRecord


class FakeLLMService:
    """Deterministic test double for GroqLLMService."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.last_system_prompt: str = ""
        self.last_user_prompt: str = ""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return self.reply


def _build_seeded_store(embedder: EmbeddingService) -> VectorStoreService:
    store = VectorStoreService("test_basic_rag", 384, ":memory:")
    store.ensure_collection(recreate=True)
    chunks = [
        ChunkRecord(
            chunk_id="00000000-0000-0000-0000-000000000011",
            text="3. Term of Obligations\nConfidentiality obligations continue for three (3) years.",
            metadata=ChunkMetadata(
                source_document="NDA_Clause_Library.md",
                collection="contracts",
                access_roles=["corporate_counsel", "paralegal", "general_counsel"],
                matter_id="NONE",
                section_title="3. Term of Obligations",
                chunk_type="code",
            ),
        ),
        ChunkRecord(
            chunk_id="00000000-0000-0000-0000-000000000012",
            text="3. Term of Obligations\nTrade secrets remain protected as long as they remain trade secrets.",
            metadata=ChunkMetadata(
                source_document="NDA_Clause_Library.md",
                collection="contracts",
                access_roles=["corporate_counsel", "paralegal", "general_counsel"],
                matter_id="NONE",
                section_title="3. Term of Obligations",
                chunk_type="code",
            ),
        ),
    ]
    d_vecs, s_vecs = embedder.embed_passages([c.text for c in chunks])
    store.upsert_chunks(chunks, d_vecs, s_vecs)
    return store


def test_basic_rag_returns_grounded_answer_and_deduplicated_sources() -> None:
    """Verify dense retrieval passes formatted context to LLM and deduplicates citations."""
    embedder = EmbeddingService()
    store = _build_seeded_store(embedder)
    fake_llm = FakeLLMService(
        "Confidentiality lasts 3 years [NDA_Clause_Library.md — 3. Term of Obligations]."
    )

    pipeline = BasicRAGPipeline(embedder=embedder, vector_store=store, llm=fake_llm)  # type: ignore[arg-type]
    result = pipeline.run("How long do NDA confidentiality obligations last?", top_k=2)

    assert result.access_status == "ok"
    assert "3 years" in result.answer
    assert len(result.sources) == 1
    assert result.sources[0].source_document == "NDA_Clause_Library.md"
    assert "<context>" in fake_llm.last_user_prompt
    assert "[Source 1]" in fake_llm.last_user_prompt


def test_basic_rag_returns_neutral_message_when_store_empty() -> None:
    """Verify missing retrieval results return neutral message without calling LLM."""
    embedder = EmbeddingService()
    store = VectorStoreService("empty_rag", 384, ":memory:")
    store.ensure_collection(recreate=True)
    fake_llm = FakeLLMService("Should not be called")

    pipeline = BasicRAGPipeline(embedder=embedder, vector_store=store, llm=fake_llm)  # type: ignore[arg-type]
    result = pipeline.run("What is the policy?")

    assert result.access_status == "no_accessible_results"
    assert result.answer == NEUTRAL_NO_RESULTS_MESSAGE
    assert result.sources == []
    assert fake_llm.last_user_prompt == ""


def test_basic_rag_suppresses_sources_when_llm_reports_insufficient_context() -> None:
    """If LLM replies with the neutral fallback, sources must stay empty."""
    embedder = EmbeddingService()
    store = _build_seeded_store(embedder)
    fake_llm = FakeLLMService(NEUTRAL_NO_RESULTS_MESSAGE)

    pipeline = BasicRAGPipeline(embedder=embedder, vector_store=store, llm=fake_llm)  # type: ignore[arg-type]
    result = pipeline.run("What is our cafeteria menu?", top_k=1)

    assert result.access_status == "no_accessible_results"
    assert result.sources == []
    assert build_rag_user_prompt("q", result.retrieved_chunks).startswith("<context>")
