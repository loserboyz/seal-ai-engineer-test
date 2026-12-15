"""Tahap 1 — Multimodal parsing PDF.

Strategi HYBRID per halaman:
  1. PyMuPDF  -> text layer (karakter & angka akurat, tapi urutan bisa acak dan
                 label grafik terlepas dari nilainya).
  2. PyMuPDF  -> render halaman jadi gambar PNG.
  3. Gemini Vision menerima GAMBAR + TEXT LAYER, lalu mengembalikan daftar
     "elemen" terstruktur (text / table / chart / infographic / image).
     - gambar dipakai untuk tata letak, urutan panah, dan pasangan label-nilai
     - text layer dipakai untuk ejaan & angka yang persis
  Catatan: SEMUA halaman dikirim ke vision. Heuristik "halaman ini punya grafik?"
  berbasis objek vektor PyMuPDF terbukti tidak andal (halaman teks bisa punya ratusan
  kurva, halaman ber-grafik bisa hanya belasan), dan dokumen ini hanya 9 halaman.
  3b. Khusus GRAFIK: pasangan label-nilai diambil secara deterministik dari warna di PDF
     (lihat app/chart_hints.py), disisipkan ke prompt, lalu dipakai untuk MENIMPA isi
     elemen chart dari LLM. Alasan: model vision "lite" terbukti salah memetakan warna
     (Giro/Tabungan tertukar pada grafik DPK hlm 6).
  4. Hasil tiap halaman di-cache ke JSON (berdasarkan hash file), sehingga PDF
     yang sama tidak perlu diproses ulang -> hemat kuota free tier.

Mode `use_vision=False` = BASELINE (text layer saja). Berguna sebagai pembanding
untuk menunjukkan kenapa parsing multimodal diperlukan.
"""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, Field

from app.chart_hints import extract_chart_hints, format_chart_hints
from app.config import settings

logger = logging.getLogger(__name__)

PARSER_VERSION = "v2"  # naikkan jika prompt/skema berubah, supaya cache lama tidak dipakai

ElementType = Literal["text", "table", "chart", "infographic", "image"]


# ---------------------------------------------------------------------------
# Skema data
# ---------------------------------------------------------------------------
class Element(BaseModel):
    """Satu unit konten bermakna di sebuah halaman."""

    type: ElementType = Field(description="Jenis elemen")
    title: str = Field(
        description="Judul/heading elemen. Untuk tabel & grafik pakai judul aslinya "
        "beserta satuannya, mis. 'Kredit ... Berdasarkan Sektor Ekonomi (Dalam Rp juta)'. "
        "Untuk paragraf pakai subjudul bagian tempat paragraf itu berada."
    )
    content: str = Field(description="Isi elemen dalam Markdown, Bahasa Indonesia")


class PageElements(BaseModel):
    elements: list[Element] = Field(description="Elemen halaman sesuai urutan baca")


class PageParse(BaseModel):
    page: int                       # nomor halaman PDF (mulai 1) -> dipakai penilai
    printed_page: int | None        # nomor yang tercetak di footer dokumen
    chapter: str | None             # mis. "ANALISIS & PEMBAHASAN MANAJEMEN"
    parse_method: Literal["vision", "text_only"]
    raw_text: str
    chart_hints: list[dict] = []    # pasangan label-nilai grafik hasil ekstraksi warna PDF
    elements: list[Element]


# ---------------------------------------------------------------------------
# Prompt untuk Vision LLM
# ---------------------------------------------------------------------------
VISION_PROMPT = """Kamu adalah parser dokumen keuangan. Ubah halaman PDF pada gambar menjadi \
daftar elemen terstruktur untuk sistem RAG (pencarian dokumen).

Kamu menerima dua sumber:
- GAMBAR halaman: gunakan untuk tata letak, urutan baca, arah panah, warna legenda, dan \
  pasangan label-nilai pada grafik.
- TEXT LAYER (di bawah): ejaan dan angkanya akurat, tetapi URUTANNYA BISA ACAK dan label \
  grafik bisa terlepas dari nilainya. Pakai untuk menyalin angka/teks secara persis.

Aturan per jenis elemen:
- "text": salin paragraf/daftar apa adanya (jangan diringkas). Jika ada daftar bernomor, \
  sertakan kalimat pengantarnya dalam elemen yang SAMA agar konteksnya tidak hilang. \
  Satu elemen = satu subbagian bertopik sama.
- "table": tabel Markdown lengkap (semua baris & kolom). Tulis satuan (mis. "Dalam Rp juta") \
  di title. Angka harus persis seperti di dokumen.
- "chart": untuk setiap grafik (donut/pie/bar), tulis per tahun/seri pasangan \
  "Label kategori: nilai" dengan mencocokkan WARNA segmen ke LEGENDA. Periksa ulang: \
  jumlah persentase per tahun ≈ 100%, dan cocokkan dengan angka di paragraf jika ada. \
  Akhiri dengan 1 kalimat ringkasan perubahan.
- "infographic": diagram alur/proses. Setiap KOTAK adalah satu langkah. Ikuti panah satu \
  per satu dari awal sampai akhir (alur bisa berbelok, mis. kiri->kanan di baris atas lalu \
  kanan->kiri di baris bawah; kotak besar di tengah bisa dilewati lebih dari sekali). \
  Tulis langkah BERNOMOR beserta sub-poin di dalam kotaknya. Teks berwarna di LUAR kotak \
  adalah keterangan untuk kotak terdekat, BUKAN langkah tersendiri.
- "image": gambar berisi informasi (mis. kumpulan ikon/kartu). Daftarkan SETIAP item \
  lengkap dengan detailnya (nomor telepon, akun, alamat web, email, dll).

Abaikan: header/footer halaman, nomor halaman, label tab samping, dan dekorasi tanpa info.
Jika sebuah kalimat muncul dua kali (di badan teks dan di dalam gambar), tulis sekali saja.
Jangan menambah informasi yang tidak ada di halaman.
{chart_hints}
TEXT LAYER:
<<<
{raw_text}
>>>"""


# ---------------------------------------------------------------------------
# Utilitas PDF
# ---------------------------------------------------------------------------
CHART_HINTS_BLOCK = """
PASANGAN LABEL-NILAI GRAFIK (diekstrak otomatis dari warna teks & legenda di PDF, DIJAMIN
BENAR). Untuk elemen "chart", gunakan pasangan ini apa adanya, jangan dipasangkan ulang:
{hints}
"""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract_page_info(page: pymupdf.Page) -> tuple[int | None, str | None]:
    """Ambil nomor halaman tercetak & nama bab berdasarkan POSISI teks.

    - Nomor tercetak = angka yang berdiri sendiri di 8% bagian bawah halaman
      (mis. 329, 878). Berbeda dengan nomor halaman PDF (1-9) yang dipakai penilai.
    - Nama bab = teks vertikal pada tab samping, mis. 'ANALISIS & PEMBAHASAN MANAJEMEN'.
    Pendekatan posisi lebih andal daripada regex pada teks mentah, karena urutan
    teks mentah bisa berubah-ubah.
    """
    height = page.rect.height
    printed, chapter = None, None
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if not text:
                continue
            if line["dir"] != (1.0, 0.0) and chapter is None:
                chapter = text
            elif line["bbox"][1] > height * 0.92 and text.isdigit() and printed is None:
                printed = int(text)
    return printed, chapter


def render_page_png(page: pymupdf.Page, dpi: int) -> bytes:
    return page.get_pixmap(dpi=dpi).tobytes("png")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def _text_only_elements(raw_text: str) -> list[Element]:
    """BASELINE: seluruh text layer jadi satu elemen teks."""
    return [Element(type="text", title="", content=raw_text.strip())]


class VisionParser:
    """Membungkus panggilan Gemini Vision lewat LangChain, dengan rate limit & retry."""

    def __init__(self, model: str | None = None):
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY belum diisi di file .env")
        llm = ChatGoogleGenerativeAI(
            model=model or settings.vision_model,
            api_key=settings.google_api_key,
            # temperature dibiarkan default: model Gemini 3.x menyarankan nilai bawaan
        )
        self.chain = llm.with_structured_output(PageElements)
        self._last_call = 0.0

    def _wait_for_slot(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < settings.request_interval_s:
            time.sleep(settings.request_interval_s - elapsed)
        self._last_call = time.monotonic()

    def parse(self, png: bytes, raw_text: str, chart_hints_text: str = "") -> list[Element]:
        from langchain_core.messages import HumanMessage

        b64 = base64.b64encode(png).decode()
        hints_block = CHART_HINTS_BLOCK.format(hints=chart_hints_text) if chart_hints_text else ""
        prompt = VISION_PROMPT.format(raw_text=raw_text, chart_hints=hints_block)
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]
        )
        delay = 10.0
        for attempt in range(1, settings.max_retries + 1):
            self._wait_for_slot()
            try:
                result: PageElements = self.chain.invoke([message])
                if result is None or not result.elements:
                    raise ValueError("Model tidak mengembalikan elemen")
                return result.elements
            except Exception as exc:  # noqa: BLE001
                reason = _retry_reason(exc)
                if reason is None:
                    # Error permanen (model salah, key salah, request tidak valid):
                    # mengulang hanya membuang waktu, jadi langsung hentikan.
                    raise RuntimeError(_friendly_error(exc)) from exc
                if attempt == settings.max_retries:
                    raise
                logger.warning(
                    "Percobaan %d gagal (%s). Ulang dalam %.0f detik...", attempt, reason, delay
                )
                time.sleep(delay)
                delay = min(delay * 2, 120)
        raise RuntimeError("unreachable")


_RETRYABLE = {
    "429": "kuota/rate limit",
    "RESOURCE_EXHAUSTED": "kuota/rate limit",
    "500": "server Google error",
    "502": "server Google error",
    "503": "server Google sibuk",
    "UNAVAILABLE": "server Google sibuk",
    "DEADLINE_EXCEEDED": "timeout",
    "timed out": "timeout",
}


def _retry_reason(exc: Exception) -> str | None:
    """Kembalikan alasan jika error bersifat SEMENTARA (layak diulang), selain itu None."""
    if isinstance(exc, ValueError):  # output kosong / tidak sesuai skema -> coba lagi
        return "output model tidak valid"
    msg = str(exc)
    for key, reason in _RETRYABLE.items():
        if key in msg:
            return reason
    return None


def _friendly_error(exc: Exception) -> str:
    msg = str(exc)
    if "404" in msg or "NOT_FOUND" in msg:
        hint = ("Nama model tidak tersedia untuk API key ini. Jalankan "
                "`python -m scripts.list_models` lalu ganti VISION_MODEL di .env.")
    elif "API_KEY_INVALID" in msg or "401" in msg or "403" in msg:
        hint = "API key ditolak. Cek GOOGLE_API_KEY di .env (tanpa spasi/tanda kutip)."
    elif "400" in msg or "INVALID_ARGUMENT" in msg:
        hint = "Request ditolak Google (400). Kirim pesan error lengkap untuk dicek."
    else:
        hint = "Error tidak terduga."
    return f"{hint}\nDetail: {msg[:400]}"


def _chart_content(group: list[dict]) -> str:
    """Susun isi elemen chart dari hasil ekstraksi warna, dikelompokkan per tahun."""
    lines = []
    for year in sorted({h["year"] for h in group}):
        lines.append(f"Tahun {year}:")
        for h in sorted((h for h in group if h["year"] == year),
                        key=lambda h: -float(h["value"].rstrip("%").replace(",", "."))):
            lines.append(f"- {h['label']}: {h['value']}")
    return "\n".join(lines)


def apply_chart_hints(elements: list[Element], hints: list[dict]) -> list[Element]:
    """Timpa isi elemen chart dari LLM dengan pasangan label-nilai yang pasti benar.

    Elemen chart LLM dicocokkan ke grafik hasil ekstraksi berdasarkan kemiripan judul.
    Grafik yang tidak ditemukan padanannya ditambahkan sebagai elemen baru.
    """
    if not hints:
        return elements
    groups: dict[str, list[dict]] = {}
    for h in hints:
        groups.setdefault(h["chart"] or "Grafik", []).append(h)

    result = list(elements)
    for title, group in groups.items():
        content = _chart_content(group)
        charts = [(i, e) for i, e in enumerate(result) if e.type == "chart"]
        best = max(
            charts,
            key=lambda ie: difflib.SequenceMatcher(None, ie[1].title.upper(), title.upper()).ratio(),
            default=None,
        )
        if best and difflib.SequenceMatcher(None, best[1].title.upper(), title.upper()).ratio() >= 0.6:
            i, _ = best
            result[i] = Element(type="chart", title=title, content=content)
        else:
            result.append(Element(type="chart", title=title, content=content))
    return result


def parse_pdf(pdf_path: str | Path, use_vision: bool = True) -> list[PageParse]:
    """Parse seluruh halaman PDF. Hasil per halaman di-cache, jadi aman di-resume."""
    pdf_path = Path(pdf_path)
    mode = "vision" if use_vision else "text_only"
    cache_dir = settings.cache_dir / f"{file_sha256(pdf_path)[:16]}_{mode}_{PARSER_VERSION}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    vision: VisionParser | None = None
    results: list[PageParse] = []

    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            cache_file = cache_dir / f"page_{idx:03d}.json"
            if cache_file.exists():
                results.append(PageParse.model_validate_json(cache_file.read_text(encoding="utf-8")))
                logger.info("Halaman %d: dari cache", idx)
                continue

            # Urutan bawaan (content stream) membaca per kolom dengan benar;
            # sort=True justru menggabungkan dua kolom menjadi satu baris.
            raw_text = page.get_text("text")
            printed, chapter = extract_page_info(page)
            hints = extract_chart_hints(page)

            if use_vision:
                vision = vision or VisionParser()
                logger.info("Halaman %d/%d: memanggil Vision LLM... (%d petunjuk grafik)",
                            idx, len(doc), len(hints))
                elements = vision.parse(
                    render_page_png(page, settings.render_dpi), raw_text, format_chart_hints(hints)
                )
                elements = apply_chart_hints(elements, hints)
            else:
                elements = _text_only_elements(raw_text)

            parsed = PageParse(
                page=idx,
                printed_page=printed,
                chapter=chapter,
                parse_method=mode,
                raw_text=raw_text,
                chart_hints=hints,
                elements=elements,
            )
            cache_file.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
            results.append(parsed)

    return results


def save_parsed(pages: list[PageParse], out_path: Path) -> None:
    """Simpan hasil gabungan untuk diperiksa manual (debugging)."""
    out_path.write_text(
        json.dumps([p.model_dump() for p in pages], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )