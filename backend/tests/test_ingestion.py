"""Phase 2 tests for manifest loading and Docling structural chunking."""

from pathlib import Path

import pytest

from app.config import Settings
from app.core.exceptions import IngestionError
from ingestion.loader import load_manifest
from ingestion.parser_chunker import LegalDocumentProcessor


def test_load_manifest_validates_all_19_documents() -> None:
    """Verify all 19 dataset entries load cleanly and resolve to existing files."""
    settings = Settings(_env_file=None)
    entries = load_manifest(settings)

    assert len(entries) == 19
    by_name = {entry.source_document: entry for entry in entries}

    falcon = by_name["Project_Falcon_Due_Diligence_Memo.pdf"]
    assert falcon.collection == "contracts"
    assert falcon.matter_id == "MTR-017"
    assert "paralegal" not in falcon.access_roles
    assert falcon.resolve_file_path(settings.dataset_dir).is_file()

    novagen = by_name["NovaGen_Patent_Dispute_Strategy_Note.pdf"]
    assert novagen.collection == "ip"
    assert novagen.matter_id == "MTR-044"
    assert "corporate_counsel" not in novagen.access_roles


def test_load_manifest_raises_on_missing_file(tmp_path: Path) -> None:
    """Verify missing manifest.json fails loudly with IngestionError."""
    bad_settings = Settings(_env_file=None, dataset_dir=tmp_path)
    with pytest.raises(IngestionError):
        load_manifest(bad_settings)


def test_docling_chunks_markdown_with_code_and_heading_context() -> None:
    """Verify Markdown fenced clauses and fallback tables keep headings and chunk_type."""
    settings = Settings(_env_file=None)
    entries = {e.source_document: e for e in load_manifest(settings)}
    nda_entry = entries["NDA_Clause_Library.md"]

    processor = LegalDocumentProcessor()
    chunks = processor.process_document(nda_entry, settings.dataset_dir)

    assert len(chunks) >= 5
    chunk_types = {c.metadata.chunk_type for c in chunks}
    assert "code" in chunk_types
    assert "table" in chunk_types

    # Verify parent heading context is carried inside the embedded text itself.
    term_chunks = [c for c in chunks if "Term of Obligations" in c.metadata.section_title]
    assert term_chunks
    assert "Term of Obligations" in term_chunks[0].text
    assert term_chunks[0].metadata.matter_id == "NONE"
    assert term_chunks[0].metadata.collection == "contracts"


def test_docling_chunks_pdf_with_tables_and_deterministic_ids() -> None:
    """Verify PDF tables are preserved and chunk IDs are deterministic across runs."""
    settings = Settings(_env_file=None)
    entries = {e.source_document: e for e in load_manifest(settings)}
    matrix_entry = entries["Settlement_Authority_Matrix.pdf"]

    processor = LegalDocumentProcessor()
    first_run = processor.process_document(matrix_entry, settings.dataset_dir)
    second_run = processor.process_document(matrix_entry, settings.dataset_dir)

    assert len(first_run) >= 3
    assert any(c.metadata.chunk_type == "table" for c in first_run)
    assert [c.chunk_id for c in first_run] == [c.chunk_id for c in second_run]
    assert all(c.metadata.access_roles == ["litigation_counsel", "general_counsel"] for c in first_run)

