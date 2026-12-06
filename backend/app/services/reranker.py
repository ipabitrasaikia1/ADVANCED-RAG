"""Cross-encoder reranking service for fine-grained relevance scoring."""

import time

from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.core.exceptions import RetrievalError
from app.logging_config import get_logger
from app.models.schemas import RetrievedChunk

logger = get_logger(__name__)


class CrossEncoderReranker:
    """Scores (query, chunk) pairs jointly to narrow broad hybrid candidates to top-K."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self._model_name = model_name
        self._model: TextCrossEncoder | None = None

    @property
    def model(self) -> TextCrossEncoder:
        """Lazily load the ONNX cross-encoder model."""
        if self._model is None:
            logger.info("Loading cross-encoder reranker: %s", self._model_name)
            self._model = TextCrossEncoder(model_name=self._model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 3,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Score every candidate jointly with the query and return top_k sorted descending."""
        if not candidates or top_k <= 0:
            return []

        start = time.perf_counter()
        try:
            raw_scores = list(
                self.model.rerank(
                    query=query,
                    documents=[chunk.text for chunk in candidates],
                )
            )
        except Exception as exc:
            raise RetrievalError(f"Cross-encoder reranking failed: {exc}") from exc

        scored: list[RetrievedChunk] = []
        for idx, (chunk, score) in enumerate(zip(candidates, raw_scores, strict=True), start=1):
            rerank_score = float(score)
            logger.info(
                "Rerank pre_rank=%d rerank_score=%.4f doc=%s section=%s",
                idx,
                rerank_score,
                chunk.metadata.source_document,
                chunk.metadata.section_title,
            )
            if min_score is not None and rerank_score < min_score:
                continue
            scored.append(chunk.model_copy(update={"score": rerank_score}))

        scored.sort(key=lambda c: c.score, reverse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000
        top_results = scored[:top_k]
        logger.info(
            "Reranked %d -> %d chunks in %.0fms",
            len(candidates),
            len(top_results),
            elapsed_ms,
        )
        return top_results
