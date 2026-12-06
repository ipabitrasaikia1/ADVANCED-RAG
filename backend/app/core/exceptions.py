"""Domain-specific exceptions for clean error handling across CounselBot."""


class CounselBotError(Exception):
    """Base exception for all CounselBot application errors."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class ConfigurationError(CounselBotError):
    """Raised when required environment variables or dataset files are invalid/missing."""


class AuthenticationError(CounselBotError):
    """Raised when login credentials or session tokens are invalid or expired."""


class AccessDeniedError(CounselBotError):
    """Raised when a user attempts an action outside their role or matter scope."""


class IngestionError(CounselBotError):
    """Raised when document parsing, chunking, or indexing fails."""


class RetrievalError(CounselBotError):
    """Raised when vector search or reranking fails."""


class SQLValidationError(CounselBotError):
    """Raised when generated SQL violates read-only or schema rules."""


class LLMServiceError(CounselBotError):
    """Raised when the cloud LLM API call fails or times out."""
