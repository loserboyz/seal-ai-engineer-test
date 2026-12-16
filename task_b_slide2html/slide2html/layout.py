"""Langkah 4-5 — Menyaring baris yang bukan teks konten, lalu mengelompokkan baris menjadi paragraf.

Kenapa perlu disaring?
  OCR membaca SEMUA yang mirip huruf, termasuk:
  - teks dekorasi samar di latar (mis. "Data", "User" pada ilustrasi dashboard) -> kontras < 2
  - logo "pis" dan tagline kecil di bawahnya -> bagian dari gambar logo, bukan teks yang boleh diedit
  Kalau ikut dijadikan teks HTML, hasilnya justru tidak mirip slide asli (teks samar jadi tegas,
  logo hilang/terbaca salah). Jadi baris seperti itu dibiarkan tetap menjadi bagian gambar latar.

Kenapa perlu paragraf?
  OCR bekerja per baris. Satu paragraf (mis. isi kartu 4 baris) seharusnya punya ukuran font,
  warna, ketebalan, dan perataan (kiri/tengah/kanan) yang SAMA. Dengan mengelompokkan baris:
  - ukuran font & ketebalan diambil dari median/mayoritas semua barisnya -> lebih stabil
  - perataan teks bisa dideteksi dari tepi kiri/tengah/kanan baris-barisnya
  - saat teks diedit di HTML, gaya satu paragraf tetap konsisten
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .style import LineStyle

MIN_CONTRAST = 2.0    # di bawah ini teks hampir tak terlihat -> dekorasi latar
LOGO_CONF = 0.70      # RapidOCR ragu ...
LOGO_MIN_H = 0.06     # ... dan "teksnya" sangat besar (> 6% tinggi slide) -> kemungkinan logo


@dataclass
class Line:
    id: int
    text: str
    box: tuple[int, int, int, int]
    conf: float
    source: str
    style: LineStyle
    para: int = -1
    role: str = "text"          # "text" | "decorative" | "logo"
    font_weight: int = 400      # ketebalan akhir baris (sudah diselaraskan dengan paragrafnya)
    runs: list[dict] = field(default_factory=list)  # potongan teks dgn ketebalan berbeda, mis. label tebal


@dataclass
class Paragraph:
    id: int
    line_ids: list[int] = field(default_factory=list)
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    align: str = "left"         # left | center | right
    font_size_px: float = 0.0
    font_weight: int = 400
    color: str = "#000000"
    line_pitch_px: float = 0.0  # jarak antar garis dasar (untuk line-height)


def font_weight(stroke_ratio: float) -> int:
    """Ubah rasio lebar goresan/tinggi huruf menjadi font-weight CSS."""
    if stroke_ratio >= 0.185:
        return 700
    if stroke_ratio >= 0.160:
        return 600
    return 400


def _hex_to_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)


def classify(lines: list[Line], img_h: int) -> None:
    """Tandai baris dekorasi & logo (role != "text" tidak dijadikan teks HTML)."""
    logos = []
    for ln in lines:
        h = ln.box[3] - ln.box[1]
        # dua mesin OCR tidak sepakat (source != tesseract) + RapidOCR ragu + ukuran sangat besar
        if ln.conf < LOGO_CONF and ln.source != "tesseract" and h > LOGO_MIN_H * img_h:
            ln.role = "logo"
            logos.append(ln.box)
        elif ln.style.contrast < MIN_CONTRAST:
            ln.role = "decorative"

    # tagline kecil yang berada di dalam / tepat di bawah logo ikut menjadi bagian logo
    for ln in lines:
        if ln.role != "text":
            continue
        x0, y0, x1, y1 = ln.box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for lx0, ly0, lx1, ly1 in logos:
            lh = ly1 - ly0
            if (y1 - y0) < 0.4 * lh and lx0 - 0.2 * lh <= cx <= lx1 + 0.4 * lh \
                    and ly0 <= cy <= ly1 + 0.4 * lh:
                ln.role = "logo"


def _compatible(a: Line, b: Line) -> bool:
    """Apakah baris b (di bawah) adalah lanjutan paragraf dari baris a (di atas)?"""
    sa, sb = a.style, b.style
    fs = max(sa.font_size_px, sb.font_size_px)
    # 1) ukuran font mirip (toleransi 15%)
    if abs(sa.font_size_px - sb.font_size_px) > 0.15 * fs:
        return False
    # 2) warna mirip
    if np.linalg.norm(_hex_to_rgb(sa.color) - _hex_to_rgb(sb.color)) > 60:
        return False
    # 3) jarak vertikal antar garis dasar wajar (maks ~1,9 x ukuran font)
    pitch = sb.baseline - sa.baseline
    if not (0.6 * fs <= pitch <= 1.9 * fs):
        return False
    # 4) posisi horizontal tumpang tindih (bukan kolom lain)
    overlap = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
    return overlap > 0.3 * min(a.box[2] - a.box[0], b.box[2] - b.box[0])


def _detect_align(boxes: list[tuple[int, int, int, int]], fs: float) -> str:
    if len(boxes) < 2:
        return "left"
    b = np.array(boxes, dtype=float)
    spread = {
        "left": np.ptp(b[:, 0]),
        "center": np.ptp((b[:, 0] + b[:, 2]) / 2),
        "right": np.ptp(b[:, 2]),
    }
    best = min(spread, key=spread.get)
    # kalau semua tepi sama rata (mis. baris sama panjang), anggap rata kiri
    if spread["left"] <= 0.3 * fs:
        return "left"
    return best


def group_paragraphs(lines: list[Line]) -> list[Paragraph]:
    text_lines = sorted((l for l in lines if l.role == "text"), key=lambda l: (l.style.baseline, l.box[0]))
    paras: list[list[Line]] = []
    for ln in text_lines:
        target = None
        for p in paras:
            if _compatible(p[-1], ln):
                target = p
                break
        if target is None:
            paras.append([ln])
        else:
            target.append(ln)

    paras = _reading_order(paras)

    result = []
    for pid, members in enumerate(paras):
        boxes = [l.box for l in members]
        fs = float(np.median([l.style.font_size_px for l in members]))
        _assign_weights(members)
        weights = [l.font_weight for l in members]
        pitches = np.diff([l.style.baseline for l in members])
        colors = np.median([_hex_to_rgb(l.style.color) for l in members], axis=0)
        for ln in members:
            ln.para = pid
        result.append(Paragraph(
            id=pid,
            line_ids=[l.id for l in members],
            box=(min(b[0] for b in boxes), min(b[1] for b in boxes),
                 max(b[2] for b in boxes), max(b[3] for b in boxes)),
            align=_detect_align(boxes, fs),
            font_size_px=round(fs, 1),
            font_weight=max(sorted(set(weights)), key=weights.count),
            color="#%02x%02x%02x" % tuple(int(round(c)) for c in colors),
            line_pitch_px=round(float(np.median(pitches)), 1) if len(pitches) else round(fs * 1.2, 1),
        ))
    return result


def _reading_order(paras: list[list[Line]]) -> list[list[Line]]:
    """Urutan baca: kelompokkan paragraf per "baris visual" (puncak berdekatan), lalu kiri -> kanan."""
    paras = sorted(paras, key=lambda p: p[0].box[1])
    rows: list[list[list[Line]]] = []
    for p in paras:
        top, fs = p[0].box[1], p[0].style.font_size_px
        if rows and abs(top - rows[-1][0][0].box[1]) <= 1.5 * fs:
            rows[-1].append(p)
        else:
            rows.append([p])
    return [p for row in rows for p in sorted(row, key=lambda q: q[0].box[0])]


def _assign_weights(members: list[Line]) -> None:
    """Tentukan font-weight tiap baris + potongan kata tebal di dalam baris.

    Pengukuran ketebalan per baris sedikit "berisik" (600 vs 700 bisa tertukar), jadi:
      - baris yang terdeteksi tipis (400) tetap 400
      - baris tebal memakai median ketebalan baris-baris tebal di paragrafnya
    Selain itu, kalau ada KATA yang jauh lebih tebal dari baris lainnya (label seperti
    "Lokasi:"), kata itu dibuat menjadi potongan (run) tersendiri dengan font-weight tebal.
    """
    raw = [font_weight(l.style.stroke_ratio) for l in members]
    bold = [w for w in raw if w > 400]
    bold_w = int(np.median(bold)) if bold else 700
    bold_w = 700 if bold_w > 650 else 600
    for ln, w in zip(members, raw):
        ln.font_weight = 400 if w == 400 else bold_w
        ln.runs = [{"text": ln.text, "weight": ln.font_weight}]

        strokes = ln.style.word_strokes
        words = ln.text.split()
        if not strokes or len(strokes) != len(words):
            continue
        word_w = [font_weight(sr) if abs(sr - ln.style.stroke_ratio) >= 0.03 else ln.font_weight
                  for sr in strokes]
        if len(set(word_w)) == 1:
            continue
        # hanya pola "Label: isi" -> kata-kata tebal harus berupa awalan baris yang diakhiri ":"
        n_bold = next((i for i, w in enumerate(word_w) if w <= ln.font_weight), len(word_w))
        if n_bold == 0 or not words[n_bold - 1].endswith(":") or any(
                w > ln.font_weight for w in word_w[n_bold:]):
            continue
        word_w = [max(word_w[:n_bold])] * n_bold + [ln.font_weight] * (len(words) - n_bold)
        runs: list[dict] = []
        for word, w in zip(words, word_w):
            if runs and runs[-1]["weight"] == w:
                runs[-1]["text"] += " " + word
            else:
                runs.append({"text": (" " if runs else "") + word, "weight": w})
        # spasi pemisah diletakkan di awal potongan berikutnya agar teks utuh tetap sama
        ln.runs = runs