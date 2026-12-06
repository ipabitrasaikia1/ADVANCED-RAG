"""FastAPI dependency injection helpers for auth and shared services."""

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings
from app.core.exceptions import AuthenticationError
from app.core.security import decode_access_token
from app.models.schemas import UserIdentity
from app.services.chat_service import ChatService
from app.services.vector_store import VectorStoreService

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    """Retrieve application Settings initialized during app lifespan."""
    return request.app.state.settings


def get_vector_store(request: Request) -> VectorStoreService:
    """Retrieve shared VectorStoreService initialized during app lifespan."""
    return request.app.state.vector_store


def get_chat_service(request: Request) -> ChatService:
    """Retrieve shared ChatService initialized during app lifespan."""
    return request.app.state.chat_service


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_app_settings),
) -> UserIdentity:
    """Derive authenticated UserIdentity strictly from the Bearer JWT."""
    if credentials is None or not credentials.credentials:
        raise AuthenticationError("Missing Bearer authentication token.")
    return decode_access_token(credentials.credentials, settings)
