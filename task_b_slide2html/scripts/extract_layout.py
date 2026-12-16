"""Jalankan tahap B1 untuk semua slide di folder input/.

Contoh (PowerShell, dari folder task_b_slide2html):
    python -m scripts.extract_layout
    python -m scripts.extract_layout --only slide_3.jpg

Output per slide di output/<nama_slide>/:
    layout.json  -> semua baris (teks, kotak, style, role) + paragraf
    debug.jpg    -> visualisasi kotak (hijau = teks, oranye = dekorasi, ungu = logo, biru = paragraf)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slide2html.extract import extract_slide  # noqa: E402
from slide2html.ocr import tesseract_available  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "input"))
    ap.add_argument("--output", default=str(ROOT / "output"))
    ap.add_argument("--only", help="nama file tertentu, mis. slide_3.jpg")
    args = ap.parse_args()

    if not tesseract_available():
        print("[PERINGATAN] Tesseract tidak ditemukan -> spasi antar kata bisa hilang. "
              "Cek instalasi Tesseract-OCR.")

    files = sorted(p for p in Path(args.input).iterdir() if p.suffix.lower() in IMAGE_EXT)
    if args.only:
        files = [p for p in files if p.name == args.only]
    if not files:
        sys.exit(f"Tidak ada gambar di {args.input}")

    for path in files:
        data, debug = extract_slide(path)
        out_dir = Path(args.output) / path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "layout.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        ok, buf = cv2.imencode(".jpg", debug, [cv2.IMWRITE_JPEG_QUALITY, 85])
        buf.tofile(str(out_dir / "debug.jpg"))

        roles = [l["role"] for l in data["lines"]]
        print(f"\n=== {path.name}  ({data['width']}x{data['height']}, {data['duration_seconds']} s)")
        print(f"    baris: {len(roles)} | teks {roles.count('text')} | dekorasi {roles.count('decorative')} "
              f"| logo {roles.count('logo')} | paragraf {len(data['paragraphs'])}")
        lines = {l["id"]: l for l in data["lines"]}
        for p in data["paragraphs"]:
            text = " / ".join(lines[i]["text"] for i in p["line_ids"])
            print(f"    P{p['id']:<2} {p['align']:<6} {p['font_size_px']:>5.0f}px w{p['font_weight']} "
                  f"{p['color']}  {text}")


if __name__ == "__main__":
    main()