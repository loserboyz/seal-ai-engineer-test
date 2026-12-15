"""Tahap 2b — Embedding (Gemini) + penyimpanan & pencarian di ChromaDB.

- Embedding: GoogleGenerativeAIEmbeddings. LangChain otomatis memakai task type
  RETRIEVAL_DOCUMENT saat meng-embed dokumen dan RETRIEVAL_QUERY saat meng-embed
  pertanyaan, sehingga vektor dokumen & pertanyaan dioptimalkan untuk pencarian.
- Vector DB: ChromaDB, disimpan di disk (data/chroma) -> tidak perlu server terpisah,
  dan data tetap ada setelah aplikasi ditutup.
- Jarak: cosine (standar untuk embedding teks).
"""
from __future__ import annotations

import logging
import time
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import settings
from app.parsing import _friendly_error, _retry_reason

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY belum diisi di file .env")
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.google_api_key,
    )


@lru_cache(maxsize=1)
def get_vectorstore():
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def _with_retry(fn, *args, **kwargs):
    """Panggil fungsi yang memakai API Gemini; ulangi hanya untuk error sementara."""
    delay = 10.0
    for attempt in range(1, settings.max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            reason = _retry_reason(exc)
            if reason is None:
                raise RuntimeError(_friendly_error(exc).replace(
                    "VISION_MODEL", "EMBEDDING_MODEL")) from exc
            if attempt == settings.max_retries:
                raise
            logger.warning("Percobaan %d gagal (%s). Ulang dalam %.0f detik...",
                           attempt, reason, delay)
            time.sleep(delay)
            delay = min(delay * 2, 120)
    raise RuntimeError("unreachable")


def index_chunks(chunks: list[Document], doc_id: str) -> int:
    """Simpan chunk ke ChromaDB. Chunk lama dari dokumen yang sama dihapus dulu,
    jadi meng-index ulang PDF yang sama tidak membuat data ganda."""
    vs = get_vectorstore()
    vs.delete(where={"doc_id": doc_id})
    ids = [c.metadata["chunk_id"] for c in chunks]
    _with_retry(vs.add_documents, chunks, ids=ids)
    return len(chunks)


def count_chunks() -> int:
    return get_vectorstore()._collection.count()


def search(query: str, k: int | None = None) -> list[tuple[Document, float]]:
    """Cari chunk paling relevan. Skor = kemiripan cosine (makin besar makin mirip)."""
    vs = get_vectorstore()
    return _with_retry(vs.similarity_search_with_relevance_scores, query, k=k or settings.retrieval_k)