"""Centralized configuration for CounselBot using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import ConfigurationError

# Resolve repository root dynamically so commands work from any directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Cloud LLM (Groq)
    groq_api_key: SecretStr = Field(default=SecretStr(""))
    groq_model: str = "openai/gpt-oss-120b"

    # Vector Store & Embeddings (Qdrant local mode + FastEmbed)
    qdrant_path: Path = PROJECT_ROOT / "qdrant_data"
    qdrant_collection: str = "veridian_legal_docs"
    dense_embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_embedding_model: str = "Qdrant/bm25"
    embedding_dimension: int = 384
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    hybrid_top_k: int = 10
    rerank_top_k: int = 3
    min_rerank_score: float = -3.5

    # Dataset paths (read-only source of truth)
    dataset_dir: Path = PROJECT_ROOT / "veridian_legal_dataset"

    # Auth & Session Tokens
    jwt_secret_key: SecretStr = Field(
        default=SecretStr("dev-only-change-this-secret-key-before-deploying")
    )
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 480

    # Observability
    log_level: str = "INFO"
    environment: Literal["development", "test", "production"] = "development"

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Ensure log level is a valid standard Python logging level."""
        normalized = value.strip().upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in allowed:
            raise ValueError(f"Invalid LOG_LEVEL '{value}'. Must be one of {sorted(allowed)}.")
        return normalized

    @field_validator("qdrant_path", "dataset_dir", mode="after")
    @classmethod
    def resolve_relative_path(cls, path_value: Path) -> Path:
        """Anchor relative paths from .env to PROJECT_ROOT."""
        if not path_value.is_absolute():
            return (PROJECT_ROOT / path_value).resolve()
        return path_value

    @property
    def manifest_path(self) -> Path:
        """Path to dataset manifest.json."""
        return self.dataset_dir / "manifest.json"

    @property
    def users_seed_path(self) -> Path:
        """Path to server-side users_seed.json."""
        return self.dataset_dir / "users_seed.json"

    @property
    def sqlite_db_path(self) -> Path:
        """Path to veridian_legal.db SQLite database."""
        return self.dataset_dir / "veridian_legal.db"

    def require_groq_api_key(self) -> str:
        """Return Groq API key or raise ConfigurationError if missing."""
        key = self.groq_api_key.get_secret_value().strip()
        if not key or key == "your_groq_api_key_here":
            raise ConfigurationError(
                "GROQ_API_KEY is not configured. Copy .env.example to .env and set GROQ_API_KEY."
            )
        return key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()
