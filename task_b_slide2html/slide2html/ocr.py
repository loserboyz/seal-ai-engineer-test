"""Langkah 1 — Deteksi & pembacaan teks (OCR hybrid).

Masalah:
  - RapidOCR (model PP-OCR) sangat baik MENEMUKAN baris teks beserta kotaknya (termasuk
    judul besar di latar gradasi), tetapi model pengenalnya dilatih untuk teks Mandarin
    sehingga SPASI antarkata Latin sering hilang: "TalentDevelopment", "PTLinkApisindo".
  - Tesseract rapi soal spasi & tanda baca, tetapi sering GAGAL menemukan teks pada
    desain slide (latar gelap/gradasi).

Solusi hybrid:
  1. RapidOCR  -> kotak (bounding box) setiap baris + teks + skor keyakinan.
  2. Tesseract -> membaca ulang potongan gambar di dalam setiap kotak (mode 1 baris).
  3. Gabungkan:
       - jika keduanya sama (setelah spasi/tanda baca diabaikan) -> pakai versi Tesseract
       - jika berbeda -> pakai huruf versi RapidOCR, tetapi sisipkan spasi di posisi
         yang dideteksi Tesseract (contoh: "Jl.Akordeon" + "J!. Akordeon" -> "Jl. Akordeon")
"""
from __future__ import annotations

import difflib
import logging
import os
import re
import shutil
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Deteksi dijalankan pada gambar yang diperkecil (sisi terpanjang <= nilai ini) agar cepat
# dan stabil; kotak lalu diskalakan kembali ke resolusi asli.
DETECT_MAX_SIDE = 2600

_WINDOWS_TESSERACT = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


@dataclass
class OcrLine:
    box: tuple[int, int, int, int]   # x0, y0, x1, y1 (piksel gambar asli)
    text: str                        # teks final
    text_rapid: str                  # teks mentah RapidOCR
    text_tess: str                   # teks mentah Tesseract ("" jika tidak tersedia)
    conf: float                      # skor keyakinan RapidOCR (0-1)
    source: str                      # "tesseract" | "merged" | "rapidocr"


@lru_cache(maxsize=1)
def _rapid():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


@lru_cache(maxsize=1)
def tesseract_available() -> bool:
    """Cari program Tesseract; di Windows juga cek lokasi instalasi bawaan."""
    try:
        import pytesseract
    except ImportError:
        return False
    if not shutil.which("tesseract"):
        for path in _WINDOWS_TESSERACT:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                break
        else:
            logger.warning("Tesseract tidak ditemukan -> teks memakai RapidOCR saja "
                           "(spasi antarkata bisa hilang).")
            return False
    return True


def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


def restore_spaces(rapid: str, tess: str) -> str:
    """Sisipkan spasi ke teks RapidOCR mengikuti posisi spasi pada teks Tesseract.

    Karakter RapidOCR dipertahankan (lebih akurat secara huruf), hanya spasinya yang
    "dipinjam" dari Tesseract. Penyelarasan memakai difflib pada versi tanpa spasi.
    """
    r_chars = [c for c in rapid if c != " "]
    t_chars, t_space_after = [], set()
    for c in tess:
        if c == " ":
            if t_chars:
                t_space_after.add(len(t_chars) - 1)
        else:
            t_chars.append(c)

    sm = difflib.SequenceMatcher(None, [c.lower() for c in r_chars],
                                 [c.lower() for c in t_chars], autojunk=False)
    t2r = {}
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            t2r[b + k] = a + k
    r_space_after = {t2r[i] for i in t_space_after if i in t2r}
    # pertahankan juga spasi yang memang sudah ada di RapidOCR
    idx = -1
    for c in rapid:
        if c == " ":
            r_space_after.add(idx)
        else:
            idx += 1

    out = []
    for i, c in enumerate(r_chars):
        out.append(c)
        if i in r_space_after and i != len(r_chars) - 1:
            out.append(" ")
    return "".join(out)


# Karakter "sampah" yang kadang ditambahkan Tesseract di awal/akhir baris
# (bekas tepi kotak, bayangan, atau garis dekorasi yang terbaca sebagai tanda kutip).
_EDGE_JUNK = "‘’‚‛“”„\"'`´|_~^*•·"


def _trim_edge_junk(tess: str, rapid: str) -> str:
    """Buang karakter sampah di awal/akhir hasil Tesseract yang TIDAK ada di hasil RapidOCR.

    Contoh: Tesseract "‘digital." vs RapidOCR "digital." -> "digital."
    Kalau RapidOCR juga membaca tanda kutip di tepi yang sama, tanda kutip itu dipertahankan.
    """
    rapid = rapid.strip()
    while tess and tess[0] in _EDGE_JUNK and not rapid.startswith(tess[0]):
        tess = tess[1:].lstrip()
    while tess and tess[-1] in _EDGE_JUNK and not rapid.endswith(tess[-1]):
        tess = tess[:-1].rstrip()
    return tess


def _tesseract_line(img: np.ndarray, box: tuple[int, int, int, int]) -> str:
    import pytesseract

    x0, y0, x1, y1 = box
    h = y1 - y0
    pad = int(h * 0.25)
    crop = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = 64 / max(h, 1)  # normalisasi tinggi huruf agar optimal untuk Tesseract
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (binary == 0).mean() > 0.5:  # pastikan teks gelap di atas latar terang
        binary = 255 - binary
    return pytesseract.image_to_string(binary, config="--psm 7").strip()


def read_lines(img: np.ndarray) -> list[OcrLine]:
    """Deteksi semua baris teks pada gambar dan baca isinya (hybrid)."""
    h, w = img.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img

    result, _ = _rapid()(small)
    use_tess = tesseract_available()
    lines: list[OcrLine] = []
    for poly, text, conf in result or []:
        pts = np.array(poly, dtype=np.float32) / scale
        x0, y0 = np.floor(pts.min(axis=0)).astype(int)
        x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
        box = (max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1)))

        tess = _trim_edge_junk(_tesseract_line(img, box), text) if use_tess else ""
        if tess and _norm(tess) == _norm(text):
            final, source = tess, "tesseract"
        elif tess:
            final, source = restore_spaces(text, tess), "merged"
        else:
            final, source = text, "rapidocr"
        lines.append(OcrLine(box, final.strip(), text, tess, float(conf), source))
    return lines