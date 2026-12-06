"""Basic RAG pipeline (Phase 4): Question -> Dense Retrieval -> Context -> LLM -> Answer."""

from pydantic import BaseModel, Field
from qdrant_client import models

from app.core.access_control import build_qdrant_access_filter, check_role_restriction
from app.logging_config import get_logger
from app.models.schemas import AccessStatus, RetrievedChunk, SourceCitation, UserIdentity
from app.prompts.rag_prompts import (
    NEUTRAL_NO_RESULTS_MESSAGE,
    RAG_SYSTEM_PROMPT,
    build_rag_user_prompt,
)
from app.services.embeddings import EmbeddingService
from app.services.llm import GroqLLMService
from app.services.reranker import CrossEncoderReranker
from app.services.vector_store import VectorStoreService

logger = get_logger(__name__)


class RAGResult(BaseModel):
    """Output from the document RAG pipeline including debug chunks."""

    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    access_status: AccessStatus
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)


def deduplicate_sources(chunks: list[RetrievedChunk]) -> list[SourceCitation]:
    """Build unique source citations preserving retrieval order."""
    seen: set[tuple[str, str, str]] = set()
    citations: list[SourceCitation] = []
    for chunk in chunks:
        key = (
            chunk.metadata.source_document,
            chunk.metadata.section_title,
            chunk.metadata.collection,
        )
        if key not in seen:
            seen.add(key)
            citations.append(chunk.to_citation())
    return citations


class BasicRAGPipeline:
    """Phase 4 baseline RAG pipeline using dense-only vector retrieval."""

    def __init__(
        self,
        embedder: EmbeddingService,
        vector_store: VectorStoreService,
        llm: GroqLLMService,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._llm = llm

    def run(self, question: str, top_k: int = 3) -> RAGResult:
        """Retrieve top-k chunks via dense similarity and generate a grounded answer."""
        dense_vec, _ = self._embedder.embed_query(question)
        chunks = self._vector_store.dense_search(query_vector=dense_vec, limit=top_k)

        for rank, chunk in enumerate(chunks, start=1):
            logger.debug(
                "Dense rank=%d score=%.4f doc=%s section=%s",
                rank,
                chunk.score,
                chunk.metadata.source_document,
                chunk.metadata.section_title,
            )

        if not chunks:
            return RAGResult(
                answer=NEUTRAL_NO_RESULTS_MESSAGE,
                sources=[],
                access_status="no_accessible_results",
                retrieved_chunks=[],
            )

        user_prompt = build_rag_user_prompt(question=question, chunks=chunks)
        answer = self._llm.generate(system_prompt=RAG_SYSTEM_PROMPT, user_prompt=user_prompt)

        if answer.strip() == NEUTRAL_NO_RESULTS_MESSAGE:
            return RAGResult(
                answer=NEUTRAL_NO_RESULTS_MESSAGE,
                sources=[],
                access_status="no_accessible_results",
                retrieved_chunks=chunks,
            )

        return RAGResult(
            answer=answer,
            sources=deduplicate_sources(chunks),
            access_status="ok",
            retrieved_chunks=chunks,
        )


class HybridRAGPipeline:
    """Phase 5-7 RAG pipeline: Qdrant Hybrid Search -> Cross-Encoder Reranking -> Grounded LLM."""

    def __init__(
        self,
        embedder: EmbeddingService,
        vector_store: VectorStoreService,
        llm: GroqLLMService,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._llm = llm
        self._reranker = reranker

    def run(
        self,
        question: str,
        top_k: int = 10,
        context_k: int = 3,
        query_filter: models.Filter | None = None,
        min_rerank_score: float | None = None,
        user: UserIdentity | None = None,
    ) -> RAGResult:
        """Retrieve broad candidates with access filters, rerank, and generate answer."""
        if user is not None:
            restricted, denial_msg = check_role_restriction(question, user)
            if restricted and denial_msg:
                return RAGResult(
                    answer=denial_msg,
                    sources=[],
                    access_status="role_restricted",
                    retrieved_chunks=[],
                )
            if query_filter is None:
                query_filter = build_qdrant_access_filter(user)

        dense_vec, sparse_vec = self._embedder.embed_query(question)
        candidates = self._vector_store.hybrid_search(
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            query_filter=query_filter,
            prefetch_limit=max(top_k * 2, 20),
            limit=top_k,
        )

        for rank, chunk in enumerate(candidates, start=1):
            logger.debug(
                "Hybrid RRF rank=%d score=%.4f doc=%s section=%s",
                rank,
                chunk.score,
                chunk.metadata.source_document,
                chunk.metadata.section_title,
            )

        if self._reranker is not None and candidates:
            selected = self._reranker.rerank(
                query=question,
                candidates=candidates,
                top_k=context_k,
                min_score=min_rerank_score,
            )
        else:
            selected = candidates[:context_k]

        if not selected:
            return RAGResult(
                answer=NEUTRAL_NO_RESULTS_MESSAGE,
                sources=[],
                access_status="no_accessible_results",
                retrieved_chunks=[],
            )

        user_prompt = build_rag_user_prompt(question=question, chunks=selected)
        answer = self._llm.generate(system_prompt=RAG_SYSTEM_PROMPT, user_prompt=user_prompt)

        if answer.strip() == NEUTRAL_NO_RESULTS_MESSAGE:
            return RAGResult(
                answer=NEUTRAL_NO_RESULTS_MESSAGE,
                sources=[],
                access_status="no_accessible_results",
                retrieved_chunks=selected,
            )

        return RAGResult(
            answer=answer,
            sources=deduplicate_sources(selected),
            access_status="ok",
            retrieved_chunks=selected,
        )
