# SEAL — AI Engineer (Intern) Technical Test

Repositori ini berisi dua tugas. Masing-masing berdiri sendiri di foldernya, dengan `requirements.txt`,
virtual environment, dan README sendiri.

| Tugas | Folder | Ringkasan | Hasil |
|---|---|---|---|
| **A. Multimodal RAG** | [`task_a_rag/`](task_a_rag/) | REST API (FastAPI + LangChain) untuk tanya-jawab atas PDF berisi teks, tabel, grafik, infografis, dan gambar; jawaban disertai halaman sumber | 6/6 pertanyaan uji benar · Hit@3 retrieval 100% |
| **B. Layout Aware Text Extraction** | [`task_b_slide2html/`](task_b_slide2html/) | Pipeline Python yang mengubah gambar slide menjadi HTML (lapisan gambar latar + lapisan teks `<span>` berposisi), lengkap dengan warna, ukuran font, dan ketebalan | 5 slide · teks bisa diedit · tanpa *double text* (inpainting) |

**Video demo:** _(tautan video)_

## Tugas A — Multimodal RAG

```
PDF ──► parsing hybrid (PyMuPDF + Gemini Vision + warna vektor grafik)
    ──► chunk per elemen (text/table/chart/infographic/image) + metadata halaman
    ──► embedding Gemini ──► ChromaDB
pertanyaan ──► retrieval top-k ──► LLM (jawab hanya dari konteks) ──► jawaban + halaman sumber
```

- Endpoint: `POST /ingest` (unggah PDF), `POST /query` (bertanya), `GET /health`.
- Stack: FastAPI, LangChain, PyMuPDF, Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-001`), ChromaDB.
- Detail, cara menjalankan, dan evaluasi: [task_a_rag/README.md](task_a_rag/README.md).

Mulai cepat:

```powershell
cd task_a_rag
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env          # isi GOOGLE_API_KEY
uvicorn app.main:app --reload   # buka http://127.0.0.1:8000/docs
```

## Tugas B — Layout Aware Text Extraction

```
gambar slide ──► OCR hybrid (RapidOCR deteksi + Tesseract spasi)
             ──► gaya per baris (warna, kontras, ukuran font, ketebalan, garis dasar)
             ──► saring dekorasi & logo, kelompokkan paragraf
             ──► inpainting (hapus teks dari gambar) ──► HTML (latar + <span contenteditable>)
```

- Berjalan lokal di CPU, tanpa API berbayar.
- Hasil siap dilihat tanpa instalasi: buka [`task_b_slide2html/output/index.html`](task_b_slide2html/output/index.html)
  setelah repo di-clone/diunduh.
- Detail, cara menjalankan, dan keterbatasan: [task_b_slide2html/README.md](task_b_slide2html/README.md).

Mulai cepat (perlu [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) terinstal):

```powershell
cd task_b_slide2html
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m scripts.build_html --reextract   # lalu buka output\index.html di browser
```

## Struktur repositori

```
seal-ai-engineer-test/
├─ task_a_rag/          Tugas A — Multimodal RAG (FastAPI + LangChain)
├─ task_b_slide2html/   Tugas B — Slide image → HTML
├─ .gitignore           .env, .venv, cache & database lokal tidak ikut di-commit
└─ README.md
```

Lingkungan uji: Windows 11, Python 3.11.