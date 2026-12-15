"""Tahap 3 — Retrieval + synthesis jawaban dengan LLM (LangChain).

Alur satu pertanyaan:
  1. retrieve : cari k chunk paling relevan di ChromaDB (app.vectorstore.search)
  2. context  : susun chunk menjadi teks bernomor [Sumber 1], [Sumber 2], ... + halamannya
  3. generate : LLM menjawab HANYA dari konteks, dalam format terstruktur
                (jawaban, halaman yang dikutip, apakah jawabannya ditemukan)
  4. validasi : halaman yang dikutip LLM wajib termasuk halaman yang benar-benar diambil
                -> mencegah LLM "mengarang" nomor halaman
"""
from __future__ import annotations

import time
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.config import settings
from app.vectorstore import _with_retry, search

SYSTEM_PROMPT = """Kamu adalah asisten analis yang menjawab pertanyaan tentang Laporan Tahunan \
Bank Mandiri 2025. Jawab dalam Bahasa Indonesia yang jelas dan ringkas.

ATURAN WAJIB:
1. Jawab HANYA berdasarkan KONTEKS di bawah. Jangan memakai pengetahuan di luar konteks.
2. Jika informasi tidak ada di konteks, katakan dengan jujur bahwa informasi tersebut tidak \
ditemukan di dokumen (found = false). Jangan menebak.
3. Angka harus disalin PERSIS dari konteks beserta satuannya. Jika tabel bersatuan "Rp juta", \
boleh tambahkan konversi ke triliun dalam kurung, mis. 11.614.853 juta (≈ Rp11,61 triliun).
4. Untuk pertanyaan ya/tidak yang membutuhkan penalaran (mis. apakah boleh dilakukan pada \
jam tertentu), beri kesimpulan tegas di kalimat pertama, lalu sebutkan aturan yang menjadi dasarnya.
5. Untuk daftar atau alur/proses, tulis LENGKAP sebagai daftar bernomor sesuai urutan di konteks.
6. Untuk data per tahun (mis. komposisi persentase), sajikan per tahun agar mudah dibandingkan.
7. Cantumkan halaman sumber di akhir kalimat/bagian yang relevan dengan format (Hal. X).
8. Isi cited_pages dengan nomor halaman yang BENAR-BENAR kamu pakai untuk menjawab."""

USER_PROMPT = """KONTEKS:
{context}

PERTANYAAN: {question}"""


class LLMAnswer(BaseModel):
    answer: str = Field(description="Jawaban lengkap dalam Bahasa Indonesia, dengan (Hal. X)")
    cited_pages: list[int] = Field(description="Nomor halaman yang dipakai untuk menjawab")
    found: bool = Field(description="False jika jawaban tidak ada di konteks")


@lru_cache(maxsize=1)
def get_answer_chain():
    """Rantai LangChain (LCEL): prompt -> LLM -> output terstruktur (Pydantic)."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY belum diisi di file .env")
    llm = ChatGoogleGenerativeAI(model=settings.llm_model, api_key=settings.google_api_key)
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", USER_PROMPT)])
    return prompt | llm.with_structured_output(LLMAnswer)


def format_context(results: list[tuple[Document, float]]) -> str:
    blocks = []
    for i, (doc, score) in enumerate(results, 1):
        m = doc.metadata
        blocks.append(
            f"[Sumber {i}] halaman {m['page']} | jenis: {m['type']} | relevansi: {score:.2f}\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_question(question: str, k: int | None = None) -> dict:
    started = time.perf_counter()
    results = search(question, k=k or settings.retrieval_k)

    sources = [
        {
            "rank": i,
            "page": d.metadata["page"],
            "printed_page": d.metadata.get("printed_page"),
            "type": d.metadata["type"],
            "title": d.metadata.get("title", ""),
            "source": d.metadata.get("source", ""),
            "score": round(score, 4),
            "excerpt": d.page_content[:300],
        }
        for i, (d, score) in enumerate(results, 1)
    ]

    if not results:
        return {
            "question": question,
            "answer": "Belum ada dokumen yang di-index. Unggah PDF lewat endpoint /ingest dulu.",
            "found": False,
            "cited_pages": [],
            "sources": [],
            "model": settings.llm_model,
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }

    out: LLMAnswer = _with_retry(
        get_answer_chain().invoke,
        {"context": format_context(results), "question": question},
    )

    retrieved_pages = {s["page"] for s in sources}
    cited = sorted({p for p in out.cited_pages if p in retrieved_pages})
    if out.found and not cited:  # LLM lupa/ salah mengutip -> pakai halaman chunk teratas
        cited = [sources[0]["page"]]

    return {
        "question": question,
        "answer": out.answer,
        "found": out.found,
        "cited_pages": cited,
        "sources": sources,
        "model": settings.llm_model,
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }