"""Cloud LLM inference client powered by Groq."""

import time

from groq import APIConnectionError, APIError, AuthenticationError, Groq, RateLimitError

from app.config import Settings
from app.core.exceptions import ConfigurationError, LLMServiceError
from app.logging_config import get_logger

logger = get_logger(__name__)


class GroqLLMService:
    """Thin wrapper around the Groq Chat Completions API with timing & error handling."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Groq | None = None

    @property
    def client(self) -> Groq:
        """Lazily initialize Groq client so missing API keys fail only when LLM is called."""
        if self._client is None:
            api_key = self._settings.require_groq_api_key()
            self._client = Groq(api_key=api_key, timeout=30.0, max_retries=2)
        return self._client

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        """Send a chat completion request to Groq and return the generated text."""
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self._settings.groq_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except ConfigurationError:
            raise
        except AuthenticationError as exc:
            raise LLMServiceError("Groq authentication failed. Check GROQ_API_KEY in .env.") from exc
        except RateLimitError as exc:
            raise LLMServiceError("Groq rate limit reached. Please retry shortly.") from exc
        except (APIConnectionError, APIError) as exc:
            raise LLMServiceError(f"Groq API request failed: {exc}") from exc
        except Exception as exc:
            raise LLMServiceError(f"Unexpected LLM failure: {exc}") from exc

        elapsed_ms = (time.perf_counter() - start) * 1000
        content = (response.choices[0].message.content or "").strip()
        usage = getattr(response, "usage", None)
        logger.info(
            "Groq completion model=%s latency=%.0fms prompt_tokens=%s completion_tokens=%s",
            self._settings.groq_model,
            elapsed_ms,
            getattr(usage, "prompt_tokens", "?"),
            getattr(usage, "completion_tokens", "?"),
        )
        if not content:
            raise LLMServiceError("Groq returned an empty response.")
        return content
