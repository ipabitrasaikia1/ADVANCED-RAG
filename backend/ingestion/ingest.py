"""Standalone ingestion CLI: Document -> Docling -> HybridChunker -> Embeddings -> Qdrant."""

import argparse
import sys
from pathlib import Path

# Allow running directly as `uv run python backend/ingestion/ingest.py` from repo root.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.logging_config import configure_logging, get_logger
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStoreService
from ingestion.loader import load_manifest
from ingestion.parser_chunker import LegalDocumentProcessor

logger = get_logger(__name__)


def run_ingestion(recreate: bool = False) -> int:
    """Execute the full ingestion pipeline and return total indexed chunk count."""
    settings = get_settings()
    configure_logging(settings.log_level)

    entries = load_manifest(settings)
    processor = LegalDocumentProcessor()
    embedder = EmbeddingService(
        dense_model_name=settings.dense_embedding_model,
        sparse_model_name=settings.sparse_embedding_model,
    )
    store = VectorStoreService(
        collection_name=settings.qdrant_collection,
        embedding_dimension=settings.embedding_dimension,
        qdrant_path=settings.qdrant_path,
    )
    store.ensure_collection(recreate=recreate)

    total_upserted = 0
    for entry in entries:
        chunks = processor.process_document(entry, settings.dataset_dir)
        texts = [c.text for c in chunks]
        dense_vecs, sparse_vecs = embedder.embed_passages(texts)

        if not recreate:
            store.delete_document_chunks(entry.source_document)

        total_upserted += store.upsert_chunks(chunks, dense_vecs, sparse_vecs)

    stats = store.get_collection_stats()
    logger.info(
        "Ingestion complete. Upserted=%d | Collection='%s' points_count=%s",
        total_upserted,
        settings.qdrant_collection,
        stats.get("points_count"),
    )
    return total_upserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Veridian Legal Hub dataset into Qdrant.")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the Qdrant collection before indexing.",
    )
    args = parser.parse_args()
    run_ingestion(recreate=args.recreate)


if __name__ == "__main__":
    main()
