"""Tahap 2 — Bangun index vector DB dari PDF, lalu uji kualitas retrieval.

Alur:
  1. parse_pdf()     -> elemen per halaman (memakai cache tahap 1, tanpa memanggil API lagi)
  2. build_chunks()  -> potongan + metadata
  3. index_chunks()  -> embedding Gemini -> ChromaDB
  4. evaluasi        -> untuk 6 pertanyaan uji: apakah chunk jawaban muncul di hasil teratas?

Contoh:
    python -m scripts.build_index data/raw/Laporan_Keuangan_Bank_Mandiri_2025.pdf
    python -m scripts.build_index data/raw/Laporan_Keuangan_Bank_Mandiri_2025.pdf --eval-only
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from app.chunking import build_chunks
from app.config import settings
from app.parsing import file_sha256, parse_pdf


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    noisy = ("httpx", "httpcore", "google_genai", "google.genai", "langsmith", "chromadb")

    def hide_library_info(record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING or not record.name.startswith(noisy)

    for handler in logging.getLogger().handlers:
        handler.addFilter(hide_library_info)


def is_hit(doc, q: dict) -> bool:
    """Chunk dianggap 'benar' jika dari halaman yang diharapkan DAN memuat kata kunci jawaban."""
    text = doc.page_content.lower()
    return doc.metadata["page"] == q["expected_page"] and all(
        kw.lower() in text for kw in q["must_contain"]
    )


def evaluate_retrieval(k: int) -> None:
    from app.vectorstore import search

    questions = json.loads((settings.eval_dir / "questions.json").read_text(encoding="utf-8"))
    ranks: list[int | None] = []
    print(f"\n=== Evaluasi retrieval (top-{k}) ===")
    for q in questions:
        results = search(q["question"], k=k)
        rank = next((i for i, (d, _) in enumerate(results, 1) if is_hit(d, q)), None)
        ranks.append(rank)
        status = f"✅ peringkat {rank}" if rank else "❌ tidak ditemukan"
        print(f"\nQ{q['id']}: {q['question']}")
        print(f"   Diharapkan: halaman {q['expected_page']} ({q['expected_type']}) -> {status}")
        for i, (d, score) in enumerate(results, 1):
            m = d.metadata
            mark = "←" if is_hit(d, q) else " "
            print(f"   {mark} {i}. skor {score:.3f} | hlm {m['page']} | {m['type']:<11} | {m['title'][:60]}")

    n = len(ranks)
    hit1 = sum(1 for r in ranks if r == 1) / n
    hit3 = sum(1 for r in ranks if r and r <= 3) / n
    hitk = sum(1 for r in ranks if r) / n
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"\nRingkasan: Hit@1 = {hit1:.0%} | Hit@3 = {hit3:.0%} | Hit@{k} = {hitk:.0%} | MRR = {mrr:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--eval-only", action="store_true", help="lewati indexing, langsung evaluasi")
    ap.add_argument("-k", type=int, default=settings.retrieval_k)
    args = ap.parse_args()
    setup_logging()

    if not args.eval_only:
        from app.vectorstore import count_chunks, index_chunks

        doc_id = file_sha256(args.pdf)[:16]
        pages = parse_pdf(args.pdf, use_vision=True)
        chunks = build_chunks(pages, source=args.pdf.name, doc_id=doc_id)

        # simpan chunk untuk diperiksa manual
        out = settings.parsed_dir / f"{args.pdf.stem}_chunks.json"
        out.write_text(json.dumps(
            [{"metadata": c.metadata, "content": c.page_content} for c in chunks],
            ensure_ascii=False, indent=2), encoding="utf-8")

        types = Counter(c.metadata["type"] for c in chunks)
        lengths = [len(c.page_content) for c in chunks]
        print(f"\nChunk: {len(chunks)} buah | per jenis: {dict(types)}")
        print(f"Panjang chunk (karakter): min {min(lengths)}, rata-rata {sum(lengths)//len(lengths)}, "
              f"maks {max(lengths)}")
        print(f"Detail chunk disimpan ke: {out}")

        print(f"\nMembuat embedding ({settings.embedding_model}) & menyimpan ke ChromaDB...")
        index_chunks(chunks, doc_id)
        print(f"Selesai. Koleksi '{settings.collection_name}' berisi {count_chunks()} chunk.")

    evaluate_retrieval(args.k)


if __name__ == "__main__":
    main()