"""Ekstraksi pasangan label-nilai grafik secara DETERMINISTIK dari data vektor PDF.

Masalah yang dipecahkan:
    Pada grafik donat, text layer hanya berisi angka persen TANPA label, dan urutannya
    tidak mengikuti legenda. Vision LLM (terutama model "lite") cenderung memasangkan
    angka sesuai urutan legenda -> hasilnya bisa tertukar (contoh: DPK hlm 6).

Ide:
    Di PDF ini, WARNA teks angka persen = warna potongan donat = warna garis legenda.
    Jadi:  angka persen --(warna sama)--> garis legenda --(posisi)--> teks label legenda
           angka persen --(jarak terdekat)--> label tahun di tengah donat ("2024"/"2025")

Hasilnya dipakai sebagai "petunjuk pasti" yang disisipkan ke prompt Vision LLM.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import pymupdf

PERCENT_RE = re.compile(r"^-?\d+(?:[.,]\d+)?%$")
YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")

COLOR_TOLERANCE = 12      # selisih maksimum per kanal RGB (0-255) agar dianggap warna sama
MAX_YEAR_DISTANCE = 150   # jarak maksimum (pt) dari angka persen ke label tahun


@dataclass
class _Span:
    text: str
    rgb: tuple[int, int, int]
    bbox: pymupdf.Rect

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox.x0 + self.bbox.x1) / 2, (self.bbox.y0 + self.bbox.y1) / 2)


@dataclass
class _LegendItem:
    label: str
    rgb: tuple[int, int, int]
    rect: pymupdf.Rect
    title: str | None


def _int_to_rgb(c: int) -> tuple[int, int, int]:
    return (c >> 16) & 255, (c >> 8) & 255, c & 255


def _float_to_rgb(c: tuple[float, ...]) -> tuple[int, int, int]:
    return tuple(round(v * 255) for v in c[:3])  # type: ignore[return-value]


def _same_color(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    return all(abs(x - y) <= COLOR_TOLERANCE for x, y in zip(a, b))


def _spans(page: pymupdf.Page) -> list[_Span]:
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for s in line["spans"]:
                if s["text"].strip():
                    out.append(_Span(s["text"].strip(), _int_to_rgb(s["color"]), pymupdf.Rect(s["bbox"])))
    return out


def _legend_items(page: pymupdf.Page, spans: list[_Span]) -> list[_LegendItem]:
    """Garis/kotak kecil berwarna yang di sebelah kanannya ada teks = item legenda."""
    items = []
    for d in page.get_drawings():
        r = d["rect"]
        if not (r.width <= 20 and r.height <= 8):
            continue
        color = d.get("color") or d.get("fill")
        if not color:
            continue
        rgb = _float_to_rgb(color)
        if max(rgb) - min(rgb) < 20:  # abaikan hitam/abu-abu/putih (bukan warna kategori)
            continue
        # teks label: mulai sedikit di kanan swatch, sejajar vertikal
        first = [s for s in spans
                 if 0 <= s.bbox.x0 - r.x1 <= 20 and abs(s.center[1] - (r.y0 + r.y1) / 2) <= 8]
        if not first:
            continue
        first.sort(key=lambda s: s.bbox.y0)
        x0, y = first[0].bbox.x0, first[0].bbox.y1
        lines = [first[0].text]
        # label legenda bisa 2 baris: ambil baris di bawahnya dengan x0 yang sama
        for s in sorted(spans, key=lambda s: s.bbox.y0):
            if abs(s.bbox.x0 - x0) <= 2 and 0 <= s.bbox.y0 - y <= 4:
                lines.append(s.text)
                y = s.bbox.y1
        items.append(_LegendItem(" ".join(lines), rgb, r, _chart_title(spans, r)))
    return items


def _chart_title(spans: list[_Span], legend_rect: pymupdf.Rect) -> str | None:
    """Judul grafik = baris HURUF KAPITAL terdekat di atas legenda (maks 45 pt)."""
    cands = [s for s in spans
             if s.text.isupper() and len(s.text) > 8 and 0 < legend_rect.y0 - s.bbox.y1 <= 45]
    if not cands:
        return None
    nearest = max(cands, key=lambda s: s.bbox.y1)
    # judul bisa 2 baris kapital yang bertumpuk
    parts = [s.text for s in sorted(cands, key=lambda s: s.bbox.y0)
             if nearest.bbox.y1 - s.bbox.y1 <= 14]
    return " ".join(parts)


def extract_chart_hints(page: pymupdf.Page) -> list[dict]:
    """Kembalikan daftar {chart, year, label, value} yang dipetakan lewat warna."""
    spans = _spans(page)
    legend = _legend_items(page, spans)
    if not legend:
        return []
    years = [s for s in spans if YEAR_RE.match(s.text) and s.rgb != (255, 255, 255)]

    def nearest_year(s: _Span) -> str | None:
        near = [(math.dist(s.center, y.center), y.text) for y in years]
        near = [n for n in near if n[0] <= MAX_YEAR_DISTANCE]
        return min(near)[1] if near else None

    def own_legend(s: _Span) -> list[_LegendItem]:
        """Blok legenda milik grafik ini = legenda terdekat DI ATAS angka (+ baris kedua)."""
        above = [li for li in legend if li.rect.y0 < s.bbox.y0]
        if not above:
            return []
        top_y = max(li.rect.y0 for li in above)
        return [li for li in above if top_y - li.rect.y0 <= 30]

    hints: list[dict] = []
    unmatched: list[_Span] = []

    # Putaran 1: warna identik (toleransi kecil)
    for s in (s for s in spans if PERCENT_RE.match(s.text)):
        same = [li for li in own_legend(s) if _same_color(li.rgb, s.rgb)]
        if not same:
            unmatched.append(s)
            continue
        li = min(same, key=lambda li: s.bbox.y0 - li.rect.y0)
        hints.append({"chart": li.title, "year": nearest_year(s), "label": li.label,
                      "value": s.text, "match": "exact"})

    # Putaran 2: PDF kadang memakai warna sedikit berbeda untuk teks vs legenda
    # (contoh hlm 4: teks Sindikasi (0,174,239) vs legenda (55,163,220)).
    # Pilih warna PALING MIRIP di antara kategori yang belum terpakai pada grafik & tahun sama.
    for s in unmatched:
        year = nearest_year(s)
        cands = own_legend(s)
        if not cands or year is None:
            continue  # angka persen biasa (mis. di tabel), bukan bagian grafik
        title = cands[0].title
        used = {h["label"] for h in hints if h["chart"] == title and h["year"] == year}
        free = [li for li in cands if li.label not in used]
        if not free:
            continue
        li = min(free, key=lambda li: math.dist(li.rgb, s.rgb))
        if math.dist(li.rgb, s.rgb) <= 100:
            hints.append({"chart": li.title, "year": year, "label": li.label,
                          "value": s.text, "match": "nearest_color"})
    return hints


def format_chart_hints(hints: list[dict]) -> str:
    """Ubah hasil ekstraksi menjadi teks untuk disisipkan ke prompt."""
    if not hints:
        return ""
    lines = []
    for h in sorted(hints, key=lambda h: (h["chart"] or "", h["year"] or "", h["label"])):
        chart = h["chart"] or "Grafik"
        lines.append(f"- {chart} | Tahun {h['year']} | {h['label']}: {h['value']}")
    return "\n".join(lines)