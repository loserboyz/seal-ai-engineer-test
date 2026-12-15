"""Tahap 3 — REST API (FastAPI).

Endpoint:
  POST /ingest  : unggah PDF -> parsing multimodal -> chunking -> embedding -> ChromaDB
  POST /query   : pertanyaan -> retrieval -> jawaban LLM + metadata halaman sumber
  GET  /health  : status layanan & jumlah chunk di vector DB

Jalankan:
    uvicorn app.main:app --reload
Lalu buka http://127.0.0.1:8000/docs untuk mencoba endpoint lewat browser (Swagger UI).
"""
from __future__ import annotations

import logging
import re

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.config import settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
_NOISY = ("httpx", "httpcore", "google_genai", "google.genai", "langsmith", "chromadb")
for _h in logging.getLogger().handlers:  # sembunyikan log INFO teknis dari library
    _h.addFilter(lambda r: r.levelno >= logging.WARNING or not r.name.startswith(_NOISY))

app = FastAPI(
    title="Multimodal RAG — Laporan Tahunan Bank Mandiri 2025",
    version="1.0.0",
    description=(
        "Sistem tanya-jawab atas dokumen PDF yang berisi teks, tabel, grafik, infografis, "
        "dan gambar. Alur: **/ingest** (unggah & index PDF) lalu **/query** (bertanya)."
    ),
)


# ---------------------------------------------------------------------------
# Skema request/response (tampil otomatis di /docs)
# ---------------------------------------------------------------------------
class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int
    chunks_by_type: dict[str, int]
    chart_pairs_from_pdf_colors: int
    total_chunks_in_db: int
    duration_seconds: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=[
        "Sebutkan presentase komposisi dana pihak ketiga (DPK) di Bank Mandiri pada tahun 2024 dan 2025?"
    ])
    k: int | None = Field(None, ge=1, le=20, description="Jumlah chunk yang diambil (default 5)")


class Source(BaseModel):
    rank: int
    page: int = Field(description="Nomor halaman PDF (1 = halaman pertama file)")
    printed_page: int | None = Field(description="Nomor halaman yang tercetak di dokumen")
    type: str = Field(description="text / table / chart / infographic / image")
    title: str
    source: str
    score: float = Field(description="Kemiripan cosine (makin besar makin relevan)")
    excerpt: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    found: bool
    cited_pages: list[int] = Field(description="Halaman yang dipakai LLM untuk menjawab")
    sources: list[Source] = Field(description="Semua chunk hasil retrieval (untuk debugging)")
    model: str
    latency_ms: int


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Sistem"])
def health():
    from app.vectorstore import count_chunks

    return {
        "status": "ok",
        "chunks_in_db": count_chunks(),
        "collection": settings.collection_name,
        "models": {
            "vision": settings.vision_model,
            "llm": settings.llm_model,
            "embedding": settings.embedding_model,
        },
    }


@app.post("/ingest", response_model=IngestResponse, tags=["RAG"])
def ingest(file: UploadFile = File(..., description="File PDF yang akan di-index")):
    """Unggah PDF lalu proses: parsing multimodal -> chunking -> embedding -> ChromaDB.

    PDF baru butuh ±1–3 menit (setiap halaman dibaca Vision LLM).
    PDF yang sama diunggah ulang = beberapa detik (hasil parsing diambil dari cache).
    """
    from app.ingest import ingest_pdf

    name = re.sub(r"[^\w.\- ]", "_", (file.filename or "dokumen.pdf")).strip() or "dokumen.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Hanya file PDF yang didukung.")

    content = file.file.read()
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="File bukan PDF yang valid.")

    path = settings.raw_dir / name
    path.write_bytes(content)
    try:
        return ingest_pdf(path)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
def query(req: QueryRequest):
    """Jawab pertanyaan berdasarkan dokumen yang sudah di-index, beserta halaman sumbernya."""
    from app.rag import answer_question

    try:
        return answer_question(req.question, k=req.k)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc