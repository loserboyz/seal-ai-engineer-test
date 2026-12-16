"""Langkah 2-3 — Analisis piksel di dalam setiap kotak teks: masker teks, warna, kontras,
ukuran font, dan ketebalan huruf.

Ide dasarnya: di dalam kotak teks hanya ada dua "warna besar", yaitu warna LATAR dan warna
TEKS. Warna latar diambil dari tepi kotak (tepi hampir pasti latar), lalu setiap piksel
diukur jaraknya dari warna latar. Piksel yang jauh = piksel huruf -> itulah "masker teks".

Dari masker teks diturunkan:
  - warna teks   : median piksel INTI huruf (tepi huruf yang anti-alias diabaikan)
  - kontras      : rasio kontras WCAG antara warna teks & warna latar
                   (< 2 = hampir tak terlihat -> dekorasi latar, bukan teks konten)
  - ukuran font  : tinggi huruf kapital/ascender (atas tinta -> garis dasar) / CAP_RATIO
  - tebal/tipis  : lebar goresan relatif terhadap tinggi huruf (dipetakan ke font-weight di layout.py)
  - garis dasar  : posisi y bawah huruf (dipakai HTML agar teks duduk di garis yang sama)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Pada font sans-serif umum, tinggi huruf kapital/ascender ≈ 0,72 x font-size (em).
CAP_RATIO = 0.72


@dataclass
class LineStyle:
    color: str            # warna teks "#rrggbb"
    background: str       # warna latar di sekitar teks "#rrggbb"
    contrast: float       # rasio kontras WCAG (1 - 21)
    font_size_px: float   # perkiraan font-size dalam piksel gambar asli
    stroke_ratio: float   # lebar goresan / tinggi huruf (makin besar = makin tebal)
    ink_top: int          # batas atas tinta (y, piksel gambar asli)
    baseline: int         # garis dasar huruf (y, piksel gambar asli)
    word_strokes: list[float] | None = None  # rasio goresan per kata (deteksi kata tebal di tengah baris)


def to_hex(bgr) -> str:
    b, g, r = (int(round(float(v))) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def _luminance(bgr) -> float:
    c = np.array(bgr[::-1], dtype=float) / 255.0  # BGR -> RGB
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def contrast_ratio(bgr1, bgr2) -> float:
    l1, l2 = sorted([_luminance(bgr1), _luminance(bgr2)], reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def _region(img: np.ndarray, box, pad_ratio: float = 0.12):
    x0, y0, x1, y1 = box
    pad = max(2, int((y1 - y0) * pad_ratio))
    h, w = img.shape[:2]
    rx0, ry0, rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    return img[ry0:ry1, rx0:rx1], (rx0, ry0)


def text_mask(img: np.ndarray, box) -> tuple[np.ndarray, tuple[int, int], np.ndarray, np.ndarray]:
    """Kembalikan (masker teks, offset region, warna latar BGR, jarak Lab tiap piksel)."""
    region, offset = _region(img, box)
    lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg_lab = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg_lab, axis=2)

    d8 = np.clip(dist * (255.0 / max(dist.max(), 1e-6)), 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(t * dist.max() / 255.0, 12.0)  # jarak Lab minimum agar noise latar tidak ikut
    mask = (dist > thr).astype(np.uint8)

    border_bgr = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
    bg_bgr = np.median(border_bgr, axis=0)
    return mask, offset, bg_bgr, dist


def analyze_line(img: np.ndarray, box, n_words: int = 1) -> LineStyle:
    region, _ = _region(img, box)
    mask, offset, bg_bgr, dist = text_mask(img, box)

    # --- warna teks: hanya piksel "inti" huruf (jarak dari latar paling besar) ---
    on = dist[mask > 0]
    if on.size == 0:
        fg_bgr = bg_bgr
    else:
        core = (mask > 0) & (dist >= np.percentile(on, 60))
        fg_bgr = np.median(region[core], axis=0)

    # --- metrik vertikal dari setiap huruf (connected component) ---
    # garis dasar = MEDIAN dasar semua huruf -> huruf berekor (g, p, y) yang jumlahnya
    # sedikit tidak menggeser garis dasar. Puncak = median puncak huruf tinggi
    # (kapital & ascender: b, d, k, l, t, ...).
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = stats[1:]
    # buang komponen yang menempel tepi region: itu potongan baris tetangga / gradasi latar
    hh, ww = mask.shape
    x, y = comps[:, cv2.CC_STAT_LEFT], comps[:, cv2.CC_STAT_TOP]
    cw, ch = comps[:, cv2.CC_STAT_WIDTH], comps[:, cv2.CC_STAT_HEIGHT]
    inside = (x > 0) & (y > 0) & (x + cw < ww) & (y + ch < hh)
    if inside.any():
        comps = comps[inside]
    if len(comps):
        big = comps[comps[:, cv2.CC_STAT_HEIGHT] >= 0.3 * comps[:, cv2.CC_STAT_HEIGHT].max()]
        tops = big[:, cv2.CC_STAT_TOP]
        bottoms = big[:, cv2.CC_STAT_TOP] + big[:, cv2.CC_STAT_HEIGHT]
        base = int(np.median(bottoms))
        heights = base - tops
        tall = tops[heights >= 0.85 * heights.max()]
        top = int(np.median(tall))
    else:
        top, base = 0, mask.shape[0] - 1
    cap_h = max(base - top, 1)

    # --- ketebalan goresan: transformasi jarak pada masker ---
    # Untuk goresan selebar w, nilai transformasi jarak maksimum di tengah goresan = w/2.
    # Ambil nilai di "punggung" goresan (persentil atas) agar tepi anti-alias tidak berpengaruh.
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    vals = dt[mask > 0]
    stroke = 2.0 * float(np.percentile(vals, 90)) if vals.size else 0.0
    stroke_ratio = stroke / cap_h
    word_strokes = _word_strokes(mask, dt, n_words, cap_h)

    return LineStyle(
        color=to_hex(fg_bgr),
        background=to_hex(bg_bgr),
        contrast=round(contrast_ratio(fg_bgr, bg_bgr), 2),
        font_size_px=round(cap_h / CAP_RATIO, 1),
        stroke_ratio=round(stroke_ratio, 3),
        ink_top=offset[1] + top,
        baseline=offset[1] + base,
        word_strokes=word_strokes,
    )


def _word_strokes(mask: np.ndarray, dt: np.ndarray, n_words: int, cap_h: int) -> list[float] | None:
    """Pisahkan masker menjadi n_words kata memakai celah kolom terlebar, lalu ukur goresan tiap kata.

    Dipakai untuk baris campuran seperti "**Lokasi:** Jl. Akordeon" (label tebal + isi biasa).
    Kembalikan None kalau jumlah celah tidak cocok dengan jumlah kata hasil OCR.
    """
    if n_words < 2:
        return None
    cols = mask.any(axis=0)
    xs = np.where(cols)[0]
    if xs.size == 0:
        return None
    # kumpulkan semua celah kosong di antara tinta
    gaps, start = [], None
    for x in range(xs[0], xs[-1] + 1):
        if not cols[x] and start is None:
            start = x
        elif cols[x] and start is not None:
            gaps.append((x - start, start, x))
            start = None
    if len(gaps) < n_words - 1:
        return None
    word_gaps = sorted(sorted(gaps, reverse=True)[: n_words - 1], key=lambda g: g[1])
    # celah antar kata harus jelas lebih lebar dari celah antar huruf
    rest = sorted(gaps, reverse=True)[n_words - 1:]
    if rest and word_gaps and min(g[0] for g in word_gaps) < 1.3 * rest[0][0]:
        return None
    bounds, left = [], xs[0]
    for g in word_gaps:
        bounds.append((left, g[1]))
        left = g[2]
    bounds.append((left, xs[-1] + 1))
    out = []
    for a, b in bounds:
        v = dt[:, a:b][mask[:, a:b] > 0]
        out.append(round(2.0 * float(np.percentile(v, 90)) / cap_h, 3) if v.size else 0.0)
    return out