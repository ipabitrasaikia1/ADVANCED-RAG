"""Phase 1 unit tests: configuration, logging, exceptions, and Pydantic schemas."""

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.core.exceptions import ConfigurationError, CounselBotError
from app.logging_config import configure_logging, get_logger
from app.models.schemas import ChatRequest, ChatResponse, ChunkMetadata


def test_settings_dataset_paths_exist() -> None:
    """Verify default Settings point to the real assignment dataset files."""
    settings = Settings(_env_file=None)
    assert settings.dataset_dir.exists()
    assert settings.manifest_path.is_file()
    assert settings.users_seed_path.is_file()
    assert settings.sqlite_db_path.is_file()


def test_require_groq_api_key_raises_when_missing() -> None:
    """Verify missing or placeholder API key raises ConfigurationError."""
    settings = Settings(_env_file=None, groq_api_key="")
    with pytest.raises(ConfigurationError):
        settings.require_groq_api_key()


def test_logging_configuration_is_idempotent() -> None:
    """Verify repeated configure_logging calls do not duplicate handlers."""
    import logging

    configure_logging("INFO")
    count_after_first = len(logging.getLogger().handlers)
    configure_logging("DEBUG")
    count_after_second = len(logging.getLogger().handlers)

    assert count_after_first >= 1
    assert count_after_second == count_after_first
    assert get_logger("counselbot.test").name == "counselbot.test"


def test_chat_request_rejects_spoofed_role_or_matters() -> None:
    """Security boundary: /chat must accept only 'question' and reject role/matters."""
    valid = ChatRequest(question="  What is the NDA term?  ")
    assert valid.question == "What is the NDA term?"

    with pytest.raises(ValidationError):
        ChatRequest(question="Show settlements", role="general_counsel")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        ChatRequest(question="Show Falcon", matters=["MTR-017"])  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        ChatRequest(question="   ")


def test_chunk_metadata_and_chat_response_schemas() -> None:
    """Verify metadata and chat response schemas match assignment specifications."""
    meta = ChunkMetadata(
        source_document="Vendor_MSA_Template.pdf",
        collection="contracts",
        access_roles=["corporate_counsel", "paralegal", "general_counsel"],
        matter_id="NONE",
        section_title="12.1 Limitation of Liability",
        chunk_type="text",
    )
    assert meta.collection == "contracts"

    # Fail-closed check: missing or malformed matter_id must fail validation.
    with pytest.raises(ValidationError):
        ChunkMetadata(
            source_document="Vendor_MSA_Template.pdf",
            collection="contracts",
            access_roles=["corporate_counsel"],
            section_title="12.1",
            chunk_type="text",
        )  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        ChunkMetadata(
            source_document="Vendor_MSA_Template.pdf",
            collection="contracts",
            access_roles=["corporate_counsel"],
            matter_id="MTR-17",
            section_title="12.1",
            chunk_type="text",
        )

    resp = ChatResponse(
        answer="I couldn't find anything relevant in the documents you are authorised to access.",
        sources=[],
        retrieval_type="hybrid_rag",
        role="corporate_counsel",
        access_status="no_accessible_results",
    )
    assert resp.access_status == "no_accessible_results"
    assert issubclass(ConfigurationError, CounselBotError)
