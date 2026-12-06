"""Structural PDF/Markdown parsing and hierarchical chunking using Docling."""

import uuid
from pathlib import Path

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.base import BaseChunk
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from app.core.exceptions import IngestionError
from app.logging_config import get_logger
from app.models.schemas import ChunkMetadata, ChunkType
from ingestion.loader import ManifestEntry

logger = get_logger(__name__)

DEFAULT_TOKENIZER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class ChunkRecord(BaseModel):
    """A single context-enriched chunk ready for embedding and vector indexing."""

    chunk_id: str
    text: str = Field(..., min_length=1)
    metadata: ChunkMetadata


def _build_tokenizer(model_name: str, max_tokens: int) -> HuggingFaceTokenizer:
    """Load tokenizer from local cache first to avoid unnecessary Hub requests."""
    try:
        hf_tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        hf_tok = AutoTokenizer.from_pretrained(model_name)
    return HuggingFaceTokenizer(tokenizer=hf_tok, max_tokens=max_tokens)


def _infer_chunk_type(chunk: BaseChunk) -> ChunkType:
    """Map Docling DocItem labels into the assignment's four ChunkType values."""
    doc_items = getattr(chunk.meta, "doc_items", None) or []
    labels = {str(getattr(item, "label", "")).lower() for item in doc_items}

    if any("table" in label for label in labels):
        return "table"
    if any("code" in label for label in labels):
        return "code"
    if labels and labels.issubset({"section_header", "title"}):
        return "heading"
    return "text"


def _extract_section_title(chunk: BaseChunk, fallback: str) -> str:
    """Extract hierarchical heading breadcrumb for the chunk."""
    headings = getattr(chunk.meta, "headings", None) or []
    cleaned = [h.strip() for h in headings if h and h.strip()]
    return " > ".join(cleaned) if cleaned else fallback


def _deterministic_chunk_id(doc_id: str, chunk_index: int) -> str:
    """Generate a stable UUIDv5 so re-ingesting overwrites rather than duplicates."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"counselbot:{doc_id}:{chunk_index}"))


class LegalDocumentProcessor:
    """Parses legal PDFs and Markdown files with Docling and HybridChunker."""

    def __init__(
        self,
        tokenizer_model: str = DEFAULT_TOKENIZER_MODEL,
        max_tokens: int = 384,
    ) -> None:
        self._converter = DocumentConverter()
        tokenizer = _build_tokenizer(tokenizer_model, max_tokens=max_tokens)
        self._chunker = HybridChunker(
            tokenizer=tokenizer,
            merge_peers=True,
            repeat_table_header=True,
        )

    def process_document(self, entry: ManifestEntry, dataset_dir: Path) -> list[ChunkRecord]:
        """Parse one document into metadata-enriched ChunkRecords."""
        doc_path = entry.resolve_file_path(dataset_dir)
        try:
            conversion = self._converter.convert(doc_path)
            raw_chunks = list(self._chunker.chunk(dl_doc=conversion.document))
        except Exception as exc:
            raise IngestionError(f"Docling failed on {entry.source_document}: {exc}") from exc

        if not raw_chunks:
            raise IngestionError(f"No chunks produced for {entry.source_document}")

        records: list[ChunkRecord] = []
        for idx, chunk in enumerate(raw_chunks):
            contextualized_text = self._chunker.contextualize(chunk).strip()
            if not contextualized_text:
                continue

            metadata = ChunkMetadata(
                source_document=entry.source_document,
                collection=entry.collection,
                access_roles=entry.access_roles,
                matter_id=entry.matter_id,
                section_title=_extract_section_title(chunk, fallback=entry.source_document),
                chunk_type=_infer_chunk_type(chunk),
            )
            records.append(
                ChunkRecord(
                    chunk_id=_deterministic_chunk_id(entry.doc_id, len(records)),
                    text=contextualized_text,
                    metadata=metadata,
                )
            )

        if not records:
            raise IngestionError(f"All chunks were empty for {entry.source_document}")

        logger.info(
            "Parsed %s (%s, matter=%s) -> %d chunks",
            entry.source_document,
            entry.collection,
            entry.matter_id,
            len(records),
        )
        return records

    def process_all(self, entries: list[ManifestEntry], dataset_dir: Path) -> list[ChunkRecord]:
        """Parse and chunk all documents in manifest order."""
        all_chunks: list[ChunkRecord] = []
        for entry in entries:
            all_chunks.extend(self.process_document(entry, dataset_dir))
        logger.info("Total chunks generated across %d documents: %d", len(entries), len(all_chunks))
        return all_chunks
