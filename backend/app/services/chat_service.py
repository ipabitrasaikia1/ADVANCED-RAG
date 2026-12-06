"""Chat orchestration service routing queries between Hybrid+Rerank RAG and SQL RAG."""

from app.config import Settings
from app.core.access_control import check_role_restriction, is_analytical_question
from app.logging_config import get_logger
from app.models.schemas import ChatResponse, UserIdentity
from app.services.llm import GroqLLMService
from app.services.rag_pipeline import HybridRAGPipeline
from app.services.sql_rag import sql_rag_chain

logger = get_logger(__name__)


class ChatService:
    """Routes authenticated user questions while enforcing role and matter boundaries."""

    def __init__(
        self,
        settings: Settings,
        rag_pipeline: HybridRAGPipeline,
        llm: GroqLLMService,
    ) -> None:
        self._settings = settings
        self._rag_pipeline = rag_pipeline
        self._llm = llm

    def handle_question(self, question: str, user: UserIdentity) -> ChatResponse:
        """Process a question using server-authenticated UserIdentity only."""
        analytical = is_analytical_question(question)
        restricted, denial_message = check_role_restriction(question, user)
        if restricted and denial_message:
            logger.info(
                "Role restriction triggered user=%s role=%s analytical=%s",
                user.username,
                user.role,
                analytical,
            )
            return ChatResponse(
                answer=denial_message,
                sources=[],
                retrieval_type="sql_rag" if analytical else "hybrid_rag",
                role=user.role,
                access_status="role_restricted",
            )

        if analytical:
            logger.info("Routing user=%s (%s) to SQL RAG", user.username, user.role)
            sql_answer = sql_rag_chain(
                question,
                user.matters,
                role=user.role,
                llm=self._llm,
                db_path=self._settings.sqlite_db_path,
            )
            return ChatResponse(
                answer=sql_answer,
                sources=[],
                retrieval_type="sql_rag",
                role=user.role,
                access_status="ok",
            )

        logger.info("Routing user=%s (%s) to Hybrid+Rerank RAG", user.username, user.role)
        rag_result = self._rag_pipeline.run(
            question=question,
            top_k=self._settings.hybrid_top_k,
            context_k=self._settings.rerank_top_k,
            min_rerank_score=self._settings.min_rerank_score,
            user=user,
        )
        return ChatResponse(
            answer=rag_result.answer,
            sources=rag_result.sources,
            retrieval_type="hybrid_rag",
            role=user.role,
            access_status=rag_result.access_status,
        )
