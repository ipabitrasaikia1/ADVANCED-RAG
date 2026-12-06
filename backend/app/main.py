"""FastAPI application entrypoint with lifespan resource management and CORS."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import Settings, get_settings
from app.core.exceptions import (
    AccessDeniedError,
    AuthenticationError,
    ConfigurationError,
    CounselBotError,
    LLMServiceError,
    SQLValidationError,
)
from app.logging_config import configure_logging, get_logger
from app.services.chat_service import ChatService
from app.services.embeddings import EmbeddingService
from app.services.llm import GroqLLMService
from app.services.rag_pipeline import HybridRAGPipeline
from app.services.reranker import CrossEncoderReranker
from app.services.vector_store import VectorStoreService

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    llm_override: GroqLLMService | None = None,
    vector_store_override: VectorStoreService | None = None,
) -> FastAPI:
    """Create and configure the CounselBot FastAPI application."""
    active_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(active_settings.log_level)
        embedder = EmbeddingService(
            dense_model_name=active_settings.dense_embedding_model,
            sparse_model_name=active_settings.sparse_embedding_model,
        )
        vector_store = vector_store_override or VectorStoreService(
            collection_name=active_settings.qdrant_collection,
            embedding_dimension=active_settings.embedding_dimension,
            qdrant_path=active_settings.qdrant_path,
        )
        reranker = CrossEncoderReranker(model_name=active_settings.reranker_model)
        llm = llm_override or GroqLLMService(active_settings)
        rag_pipeline = HybridRAGPipeline(
            embedder=embedder,
            vector_store=vector_store,
            llm=llm,
            reranker=reranker,
        )
        chat_service = ChatService(
            settings=active_settings,
            rag_pipeline=rag_pipeline,
            llm=llm,
        )

        app.state.settings = active_settings
        app.state.vector_store = vector_store
        app.state.chat_service = chat_service
        logger.info("CounselBot API initialized (collection=%s)", active_settings.qdrant_collection)
        try:
            yield
        finally:
            if vector_store_override is None:
                vector_store.client.close()
                logger.info("Closed Qdrant client cleanly.")

    app = FastAPI(
        title="CounselBot Legal RAG API",
        version="0.1.0",
        description="Veridian Legal Hub AI assistant with Hybrid+Rerank RAG, Ethical Walls, and SQL RAG.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(AuthenticationError)
    async def handle_auth_error(_request: Request, exc: AuthenticationError) -> JSONResponse:
        return JSONResponse(status_code=401, content={"detail": exc.message})

    @app.exception_handler(AccessDeniedError)
    async def handle_access_error(_request: Request, exc: AccessDeniedError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": exc.message})

    @app.exception_handler(SQLValidationError)
    async def handle_sql_error(_request: Request, exc: SQLValidationError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": exc.message})

    @app.exception_handler(ConfigurationError)
    async def handle_config_error(_request: Request, exc: ConfigurationError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": exc.message})

    @app.exception_handler(LLMServiceError)
    async def handle_llm_error(_request: Request, exc: LLMServiceError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": exc.message})

    @app.exception_handler(CounselBotError)
    async def handle_generic_error(_request: Request, exc: CounselBotError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": exc.message})

    app.include_router(router)
    return app


app = create_app()
