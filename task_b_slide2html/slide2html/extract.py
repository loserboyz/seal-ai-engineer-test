"""Pipeline tahap B1: gambar slide -> data layout (JSON) + gambar debug.

Alur:
  1. read_lines      : deteksi kotak baris teks + baca teks (RapidOCR + Tesseract)   [ocr.py]
  2. analyze_line    : warna teks, warna latar, kontras, ukuran font, ketebalan      [style.py]
  3. classify        : tandai dekorasi latar & logo (tidak dijadikan teks HTML)        [layout.py]
  4. group_paragraphs: gabungkan baris menjadi paragraf + deteksi perataan              [layout.py]
Hasilnya disimpan sebagai JSON supaya tahap berikutnya (inpainting & render HTML) bisa
dijalankan ulang tanpa mengulang OCR yang lambat.
"""
from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .layout import Line, classify, group_paragraphs
from .ocr import read_lines
from .style import analyze_line

ROLE_COLORS = {"text": (0, 170, 0), "decorative": (0, 140, 255), "logo": (255, 0, 200)}


def load_image(path: str | Path) -> np.ndarray:
    # cv2.imread gagal untuk path Windows yang mengandung karakter non-ASCII -> pakai imdecode
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gambar tidak bisa dibaca: {path}")
    return img


def extract_slide(path: str | Path) -> tuple[dict, np.ndarray]:
    t0 = time.time()
    img = load_image(path)
    h, w = img.shape[:2]

    lines = []
    for i, ocr in enumerate(read_lines(img)):
        lines.append(Line(
            id=i, text=ocr.text, box=tuple(int(v) for v in ocr.box), conf=round(ocr.conf, 3),
            source=ocr.source, style=analyze_line(img, ocr.box, len(ocr.text.split())),
        ))
    classify(lines, h)
    paragraphs = group_paragraphs(lines)

    data = {
        "image": Path(path).name,
        "width": w,
        "height": h,
        "duration_seconds": round(time.time() - t0, 1),
        "lines": [asdict(l) for l in lines],
        "paragraphs": [asdict(p) for p in paragraphs],
    }
    return data, draw_debug(img, lines, paragraphs)


def draw_debug(img: np.ndarray, lines: list[Line], paragraphs) -> np.ndarray:
    """Gambar kotak hasil deteksi: hijau = teks, oranye = dekorasi, ungu = logo, biru = paragraf."""
    out = img.copy()
    th = max(2, img.shape[1] // 800)
    for p in paragraphs:
        x0, y0, x1, y1 = p.box
        cv2.rectangle(out, (x0 - 8, y0 - 8), (x1 + 8, y1 + 8), (255, 80, 0), th)
        cv2.putText(out, f"P{p.id} {p.align[0].upper()} {p.font_size_px:.0f}px w{p.font_weight}",
                    (x0 - 8, y0 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.0004 * img.shape[1], (255, 80, 0), th)
    for ln in lines:
        x0, y0, x1, y1 = ln.box
        cv2.rectangle(out, (x0, y0), (x1, y1), ROLE_COLORS[ln.role], th)
    return out