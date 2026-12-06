"""FastAPI route definitions for CounselBot."""

from typing import Any

from fastapi import APIRouter, Depends

from app.api.dependencies import (
    get_app_settings,
    get_chat_service,
    get_current_user,
    get_vector_store,
)
from app.config import Settings
from app.core.access_control import get_allowed_collections
from app.core.security import authenticate_user, create_access_token
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    CollectionName,
    LoginRequest,
    LoginResponse,
    Role,
    UserIdentity,
)
from app.services.chat_service import ChatService
from app.services.vector_store import VectorStoreService

router = APIRouter()


@router.get("/health")
def health_check(
    settings: Settings = Depends(get_app_settings),
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> dict[str, Any]:
    """Verify Qdrant collection and SQLite database readiness."""
    qdrant_stats = vector_store.get_collection_stats()
    return {
        "status": "ok",
        "qdrant": qdrant_stats,
        "sqlite_ready": settings.sqlite_db_path.is_file(),
    }


@router.post("/login", response_model=LoginResponse)
def login(
    payload: LoginRequest,
    settings: Settings = Depends(get_app_settings),
) -> LoginResponse:
    """Authenticate demo user against users_seed.json and issue a signed session token."""
    user = authenticate_user(payload.username, payload.password, settings)
    token = create_access_token(user, settings)
    return LoginResponse(access_token=token, user=user)


@router.get("/me", response_model=UserIdentity)
def read_current_user(user: UserIdentity = Depends(get_current_user)) -> UserIdentity:
    """Return the authenticated user's role, accessible collections, and matters."""
    return user


@router.get("/collections/{role}")
def get_role_collections(role: Role) -> dict[str, Any]:
    """Return the document collections accessible to the given role."""
    collections: list[CollectionName] = get_allowed_collections(role)
    return {"role": role, "collections": collections}


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    user: UserIdentity = Depends(get_current_user),
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Answer a legal question scoped strictly to the token-authenticated user."""
    return chat_service.handle_question(question=payload.question, user=user)
