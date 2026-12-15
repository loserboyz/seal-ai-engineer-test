"""Pipeline ingestion lengkap: PDF -> parsing multimodal -> chunking -> embedding -> ChromaDB.

Dipakai oleh endpoint POST /ingest. Karena parsing di-cache per hash file, mengunggah
PDF yang sama untuk kedua kalinya hanya butuh beberapa detik (tanpa memanggil Vision LLM).
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from app.chunking import build_chunks
from app.parsing import file_sha256, parse_pdf
from app.vectorstore import count_chunks, index_chunks


def ingest_pdf(pdf_path: Path) -> dict:
    started = time.perf_counter()
    doc_id = file_sha256(pdf_path)[:16]

    pages = parse_pdf(pdf_path, use_vision=True)
    chunks = build_chunks(pages, source=pdf_path.name, doc_id=doc_id)
    index_chunks(chunks, doc_id)

    return {
        "doc_id": doc_id,
        "filename": pdf_path.name,
        "pages": len(pages),
        "chunks": len(chunks),
        "chunks_by_type": dict(Counter(c.metadata["type"] for c in chunks)),
        "chart_pairs_from_pdf_colors": sum(len(p.chart_hints) for p in pages),
        "total_chunks_in_db": count_chunks(),
        "duration_seconds": round(time.perf_counter() - started, 2),
    }