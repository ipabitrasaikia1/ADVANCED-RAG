# CounselBot — Project Progress

## Locked Architectural Decisions
- **Python**: 3.12 managed via `uv`
- **Cloud LLM API**: Groq (`GROQ_API_KEY`, e.g. `llama-3.3-70b-versatile`)
- **Vector Store**: Qdrant (Option A — local embedded/server mode, no Docker)
- **Embeddings & Reranker**: Local ONNX / Cross-Encoder (`fastembed` / `sentence-transformers` in upcoming phases)
- **Dataset**: `veridian_legal_dataset/` (kept strictly read-only)

## Milestone Tracker
- [x] **Phase 0**: Assignment Analysis, Dataset Audit, & Architecture Design
- [x] **Phase 1**: Python Project Setup & Engineering Foundations (config, logging, exceptions, Pydantic schemas, unit tests)
- [x] **Phase 2**: Document Ingestion Pipeline (`Docling` + `HybridChunker` + `manifest.json` metadata)
- [x] **Phase 3**: Embeddings & Qdrant Indexing (Dense + BM25 Sparse + Collection Inspection)
- [x] **Phase 4**: Basic RAG Pipeline (Dense retrieval + Grounded prompting + Citations)
- [x] **Phase 5**: Hybrid Search (Qdrant `Prefetch` + RRF Fusion in one query)
- [x] **Phase 6**: Cross-Encoder Reranking (Top-10 -> Top-3 + score logging)
- [x] **Phase 7**: Role-Based Access & Ethical Walls (Qdrant branch filters + adversarial checks)
- [x] **Phase 8**: SQL RAG (`sql_rag_chain`, matter-scoped views, single-SELECT guard)
- [x] **Phase 9**: FastAPI Backend (`/login`, `/chat`, `/me`, `/collections/{role}`, `/health`)
- [x] **Phase 10**: Next.js Frontend
- [x] **Phase 11**: Comprehensive Tests, 6 Adversarial Scenarios, & 5-Query Retrieval Comparison
- [x] **Phase 12**: Production Readiness Review & Final `README.md`
