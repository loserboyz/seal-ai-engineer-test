"""Jalankan parsing PDF dari terminal dan simpan hasilnya untuk diperiksa.

Contoh:
    python -m scripts.parse_pdf data/raw/Laporan_Keuangan_Bank_Mandiri_2025.pdf
    python -m scripts.parse_pdf data/raw/Laporan_Keuangan_Bank_Mandiri_2025.pdf --no-vision
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from app.config import settings
from app.parsing import parse_pdf, save_parsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--no-vision", action="store_true", help="baseline: text layer saja")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    # Sembunyikan log INFO teknis dari library (HTTP Request, AFC, dll.) agar progres kita
    # mudah dibaca. Dipasang sebagai FILTER di handler, bukan setLevel di logger, karena
    # sebagian versi library mengatur ulang level logger-nya sendiri saat di-import.
    noisy = ("httpx", "httpcore", "google_genai", "google.genai", "langsmith")

    def hide_library_info(record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING or not record.name.startswith(noisy)

    for handler in logging.getLogger().handlers:
        handler.addFilter(hide_library_info)
    pages = parse_pdf(args.pdf, use_vision=not args.no_vision)

    mode = "text_only" if args.no_vision else "vision"
    out = settings.parsed_dir / f"{args.pdf.stem}_{mode}.json"
    save_parsed(pages, out)

    print(f"\n{'Hal':>3} | {'Cetak':>5} | {'Bab':<32} | {'Grafik':>6} | Elemen")
    print("-" * 70)
    for p in pages:
        kinds = ", ".join(f"{e.type}" for e in p.elements)
        print(f"{p.page:>3} | {str(p.printed_page):>5} | {str(p.chapter):<32} | "
              f"{len(p.chart_hints):>6} | {kinds}")
    print(f"\nHasil disimpan ke: {out}")


if __name__ == "__main__":
    main()