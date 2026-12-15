# SEAL — AI Engineer Intern Technical Test

> Dokumen ini masih draf dan akan dilengkapi seiring pengerjaan.

| Bagian | Folder | Status |
|---|---|---|
| A. Multimodal RAG (FastAPI + LangChain) | `task_a_rag/` | Tahap 1: parsing ✅ |
| B. Layout-aware text extraction (slide → HTML) | `task_b_slide2html/` | Belum mulai |

## Task A — Multimodal RAG

### Setup
```bash
cd task_a_rag
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # lalu isi GOOGLE_API_KEY
python -m scripts.list_models      # pilih nama model, isi ke .env
```

### Tahap 1 — Parsing multimodal
```bash
# Baseline: text layer saja (tanpa API)
python -m scripts.parse_pdf data/raw/Laporan_Keuangan_Bank_Mandiri_2025.pdf --no-vision

# Hybrid: text layer + Gemini Vision (9 request, di-cache per halaman)
python -m scripts.parse_pdf data/raw/Laporan_Keuangan_Bank_Mandiri_2025.pdf
```
Hasil: `data/parsed/<nama>_<mode>.json`

**Kenapa hybrid?** Text layer PDF punya angka yang akurat, tetapi:
- Grafik donat: persentase terekstrak **tanpa label** dan urutannya tidak sama dengan legenda
  (hlm 6: `20,57% 39,31% 40,12%`; padahal Giro = 39,31%, Tabungan = 40,12%, Deposito = 20,57%).
- Infografis alur pengaduan (hlm 8): urutan langkah teracak; urutan hanya terlihat dari panah.
- Gambar saluran pengaduan (hlm 9): teks terpotong-potong dan sebagian terduplikasi.

Karena itu setiap halaman dirender menjadi gambar lalu dikirim ke Gemini **bersama** text layer-nya:
gambar dipakai untuk tata letak dan pasangan label-nilai, text layer untuk angka yang persis.
Output-nya berupa elemen terstruktur (`text`, `table`, `chart`, `infographic`, `image`).

**Metadata per halaman:** `page` (nomor halaman PDF, 1–9, sesuai acuan soal), `printed_page`
(nomor tercetak, mis. 338), `chapter` (bab, dari teks vertikal di tab samping).
