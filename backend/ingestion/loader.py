"""Load and validate dataset documents from manifest.json."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.core.exceptions import IngestionError
from app.logging_config import get_logger
from app.models.schemas import CollectionName, Role

logger = get_logger(__name__)


class ManifestEntry(BaseModel):
    """Validated record from veridian_legal_dataset/manifest.json."""

    source_document: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    path: str = Field(..., min_length=1)
    collection: CollectionName
    access_roles: list[Role] = Field(..., min_length=1)
    matter_id: str = Field(..., pattern=r"^(NONE|MTR-\d{3})$")
    format: Literal["pdf", "md"]

    def resolve_file_path(self, dataset_dir: Path) -> Path:
        """Return the absolute path to the source document on disk."""
        return (dataset_dir / self.path).resolve()


def load_manifest(settings: Settings) -> list[ManifestEntry]:
    """Read, validate, and verify existence of all files listed in manifest.json.

    Raises IngestionError immediately if manifest.json is invalid or any file is missing.
    """
    manifest_path = settings.manifest_path
    if not manifest_path.is_file():
        raise IngestionError(f"Manifest file not found: {manifest_path}")

    try:
        raw_items = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IngestionError(f"Failed to read manifest.json: {exc}") from exc

    if not isinstance(raw_items, list) or not raw_items:
        raise IngestionError("manifest.json must contain a non-empty JSON list.")

    entries: list[ManifestEntry] = []
    for idx, item in enumerate(raw_items):
        try:
            entry = ManifestEntry.model_validate(item)
        except ValidationError as exc:
            raise IngestionError(f"Invalid manifest entry at index {idx}: {exc}") from exc

        doc_path = entry.resolve_file_path(settings.dataset_dir)
        if not doc_path.is_file():
            raise IngestionError(
                f"Document missing on disk for {entry.source_document}: {doc_path}"
            )
        entries.append(entry)

    logger.info("Validated %d documents from %s", len(entries), manifest_path.name)
    return entries
