"""Konfigurasi terpusat. Semua nilai bisa diubah lewat file .env tanpa menyentuh kode."""
from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
# override=True: nilai di .env proyek menang atas environment variable sistem
load_dotenv(BASE_DIR / ".env", override=True)

# LangSmith (layanan tracing LangChain) dimatikan kecuali diaktifkan eksplisit.
# Jika di laptop ada environment variable LANGSMITH_TRACING / LANGCHAIN_TRACING_V2=true
# dari proyek lain, data (termasuk gambar halaman PDF) akan ikut terkirim ke LangSmith.
if os.getenv("ENABLE_LANGSMITH", "false").lower() != "true":
    # LangSmith mengecek keempat nama ini; matikan semuanya
    for _var in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2",
                 "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
        os.environ[_var] = "false"

# ChromaDB mengirim telemetri anonim secara default; matikan.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


class Settings:
    # --- API key Google AI Studio ---
    google_api_key: str | None = os.getenv("GOOGLE_API_KEY")

    # --- Model (nama model Gemini berubah-ubah; cek dengan scripts/list_models.py) ---
    vision_model: str = os.getenv("VISION_MODEL", "gemini-3.5-flash-lite")
    llm_model: str = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

    # --- Parsing ---
    render_dpi: int = int(os.getenv("RENDER_DPI", "200"))
    # jeda minimum antar-request ke Gemini (detik), untuk menghormati batas RPM free tier
    request_interval_s: float = float(os.getenv("REQUEST_INTERVAL_S", "6"))
    max_retries: int = int(os.getenv("MAX_RETRIES", "5"))

    # --- Retrieval ---
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "5"))

    # --- Folder data ---
    data_dir: Path = BASE_DIR / "data"
    raw_dir: Path = data_dir / "raw"
    cache_dir: Path = data_dir / "cache"
    parsed_dir: Path = data_dir / "parsed"
    chroma_dir: Path = data_dir / "chroma"
    eval_dir: Path = data_dir / "evaluation"

    @property
    def collection_name(self) -> str:
        """Nama koleksi ChromaDB memuat nama model embedding.

        Vektor dari model embedding berbeda TIDAK bisa dicampur (dimensi & ruang vektornya
        lain). Dengan nama koleksi per model, ganti model = otomatis koleksi baru.
        """
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", self.embedding_model).strip("_")
        return f"laporan_{slug}"[:63]


settings = Settings()
for _d in (settings.raw_dir, settings.cache_dir, settings.parsed_dir, settings.chroma_dir):
    _d.mkdir(parents=True, exist_ok=True)