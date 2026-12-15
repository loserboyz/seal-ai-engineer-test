"""Evaluasi END-TO-END: jalankan 6 pertanyaan uji lewat pipeline RAG lengkap, lalu
cek jawaban LLM terhadap kunci jawaban (data/evaluation/questions.json).

Untuk tiap pertanyaan dicek:
  - fakta kunci  : semua pola di "answer_checks" harus muncul di jawaban (regex, tanpa
                   membedakan huruf besar/kecil), mis. untuk DPK: "Giro ... 39,31"
  - halaman      : halaman yang dikutip (cited_pages) harus memuat expected_page

Hasil lengkap disimpan ke data/evaluation/answers_<waktu>.json (bahan README & demo).

Contoh:
    python -m scripts.eval_answers
    python -m scripts.eval_answers --only 4
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime

from app.config import settings
from app.rag import answer_question
from scripts.build_index import setup_logging


def check_answer(result: dict, q: dict) -> tuple[list[str], bool]:
    text = result["answer"]
    missing = [pat for pat in q["answer_checks"] if not re.search(pat, text, re.IGNORECASE)]
    page_ok = q["expected_page"] in result["cited_pages"]
    return missing, page_ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*", help="jalankan hanya nomor pertanyaan tertentu")
    args = ap.parse_args()
    setup_logging()

    questions = json.loads((settings.eval_dir / "questions.json").read_text(encoding="utf-8"))
    if args.only:
        questions = [q for q in questions if q["id"] in args.only]

    records, passed = [], 0
    for i, q in enumerate(questions):
        if i:  # jeda antar pertanyaan agar tidak melewati batas request per menit
            time.sleep(settings.request_interval_s)
        result = answer_question(q["question"])
        missing, page_ok = check_answer(result, q)
        ok = not missing and page_ok
        passed += ok

        print("\n" + "=" * 90)
        print(f"Q{q['id']}: {q['question']}")
        print("-" * 90)
        print(result["answer"])
        print("-" * 90)
        print(f"Halaman dikutip: {result['cited_pages']} (diharapkan {q['expected_page']}) "
              f"{'✅' if page_ok else '❌'} | latensi {result['latency_ms']} ms")
        if missing:
            print(f"❌ Fakta kunci tidak ditemukan di jawaban: {missing}")
        print(f"HASIL: {'✅ LULUS' if ok else '❌ GAGAL'}")

        records.append({**result, "id": q["id"], "expected_page": q["expected_page"],
                        "missing_checks": missing, "page_ok": page_ok, "passed": ok})

    print("\n" + "=" * 90)
    print(f"RINGKASAN: {passed}/{len(questions)} pertanyaan lulus | model LLM: {settings.llm_model}")

    out = settings.eval_dir / f"answers_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Detail disimpan ke: {out}")


if __name__ == "__main__":
    main()