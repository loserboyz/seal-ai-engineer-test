"""Tahap 2a — Chunking: hasil parsing (elemen per halaman) -> potongan untuk vector DB.

Prinsip "smart chunking" yang dipakai:
  1. SATU ELEMEN = SATU CHUNK. Parser sudah memotong halaman per makna (subbab, tabel,
     grafik, infografis), jadi batas elemen = batas konteks yang alami.
  2. TABEL, GRAFIK, INFOGRAFIS, GAMBAR TIDAK PERNAH DIPOTONG. Tabel yang terpotong
     kehilangan header/satuan; grafik yang terpotong kehilangan sebagian kategori.
  3. TEKS PANJANG dipotong dengan overlap, dan setiap potongan tetap membawa header.
  4. PARAGRAF PENGANTAR digabung ke elemen sesudahnya, mis. paragraf "Simpanan Nasabah"
     yang diakhiri "...sebagai berikut:" + grafik Komposisi DPK -> satu chunk. Dengan begitu
     chunk grafik juga memuat istilah dari paragrafnya ("dana pihak ketiga (DPK)").
  5. HEADER KONTEKS di awal setiap chunk: halaman, bab, subbab, jenis, judul.
     Membantu embedding (tahu chunk ini tentang apa) dan LLM (tahu sumbernya).
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.parsing import Element, PageParse

MAX_CHARS = 1800          # batas panjang chunk teks sebelum dipotong
OVERLAP = 200             # tumpang-tindih antar potongan teks panjang
SHORT_INTRO_CHARS = 350   # teks lebih pendek dari ini dianggap pengantar -> digabung ke berikutnya
ATOMIC_TYPES = {"table", "chart", "infographic", "image"}

TYPE_LABEL = {
    "text": "Teks",
    "table": "Tabel",
    "chart": "Grafik",
    "infographic": "Infografis",
    "image": "Gambar",
}

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=MAX_CHARS,
    chunk_overlap=OVERLAP,
    separators=["\n\n", "\n", ". ", " "],
)


def _header(page: PageParse, el: Element, section: str | None) -> str:
    parts = [f"Halaman {page.page}"]
    if page.chapter:
        parts.append(page.chapter)
    redundant = {(el.title or "").lower(), (page.chapter or "").lower()}
    if section and section.lower() not in redundant:
        parts.append(f"Subbab: {section}")
    parts.append(TYPE_LABEL.get(el.type, el.type))
    title = el.title.strip() if el.title else ""
    return f"[{' | '.join(parts)}]" + (f"\n## {title}" if title else "")


def _merge_intros(elements: list[Element]) -> list[tuple[Element, str | None]]:
    """Gabungkan teks PENGANTAR ke elemen sesudahnya (dalam halaman yang sama).

    Sebuah teks dianggap pengantar jika:
      a) diakhiri titik dua (":"), mis. "...digambarkan pada bagan berikut ini:"
         -> selalu digabung ke elemen berikutnya (apa pun jenisnya); atau
      b) pendek (< SHORT_INTRO_CHARS) DAN elemen berikutnya tabel/grafik/infografis/gambar.
    Teks pendek yang diikuti teks lain TIDAK digabung, karena biasanya itu subbab tersendiri
    (mis. "Liabilitas Segera" tidak boleh tercampur dengan "Simpanan Nasabah").

    Mengembalikan pasangan (elemen, judul_pengantar). Judul pengantar dipakai sebagai
    "Subbab" di header chunk, mis. grafik DPK -> Subbab: Simpanan Nasabah.
    """
    merged: list[tuple[Element, str | None]] = []
    carry = ""
    carry_title: str | None = None
    for i, el in enumerate(elements):
        nxt = elements[i + 1] if i + 1 < len(elements) else None
        if el.type == "text" and nxt is not None and len(el.content) <= MAX_CHARS:
            ends_with_colon = el.content.rstrip().endswith(":")
            short_before_visual = len(el.content) < SHORT_INTRO_CHARS and nxt.type in ATOMIC_TYPES
            if ends_with_colon or short_before_visual:
                heading = f"### {el.title}\n" if el.title else ""
                carry += heading + el.content.strip() + "\n\n"
                carry_title = el.title or carry_title
                continue
        if carry:
            el = Element(type=el.type, title=el.title, content=carry + el.content)
        merged.append((el, carry_title if carry else None))
        carry, carry_title = "", None
    return merged


def build_chunks(pages: list[PageParse], source: str, doc_id: str) -> list[Document]:
    """Ubah semua halaman menjadi daftar Document LangChain siap di-embed."""
    docs: list[Document] = []
    for page in pages:
        section: str | None = None   # judul elemen teks terakhir = konteks subbab
        for el, intro_title in _merge_intros(page.elements):
            if intro_title:
                section = intro_title
            elif el.type == "text" and el.title:
                section = el.title
            header = _header(page, el, section if el.type in ATOMIC_TYPES else None)

            if el.type in ATOMIC_TYPES or len(el.content) <= MAX_CHARS:
                bodies = [el.content]
            else:
                bodies = _splitter.split_text(el.content)

            for part, body in enumerate(bodies):
                idx = len(docs)
                docs.append(Document(
                    page_content=f"{header}\n{body.strip()}",
                    metadata={
                        # ChromaDB hanya menerima str/int/float/bool -> None diganti nilai kosong
                        "source": source,
                        "doc_id": doc_id,
                        "chunk_id": f"{doc_id}-{idx:04d}",
                        "page": page.page,
                        "printed_page": page.printed_page or -1,
                        "chapter": page.chapter or "",
                        "type": el.type,
                        "title": el.title or "",
                        "part": part,
                        "n_parts": len(bodies),
                    },
                ))
    return docs