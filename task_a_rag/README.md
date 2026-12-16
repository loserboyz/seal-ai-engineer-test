# Tugas A — Multimodal RAG (FastAPI + LangChain)

REST API tanya-jawab atas dokumen PDF yang berisi **teks, tabel, grafik, infografis, dan gambar**.
Setiap jawaban disertai **nomor halaman sumber**, sehingga bisa diperiksa langsung ke dokumen.

Dokumen uji: `Laporan_Keuangan_Bank_Mandiri_2025.pdf` (9 halaman).

| Komponen | Pilihan |
|---|---|
| API | FastAPI (+ Swagger UI di `/docs`) |
| Orkestrasi | LangChain (prompt template, structured output, vector store) |
| Parsing | PyMuPDF (text layer + render halaman) + Gemini Vision (structured output) |
| Embedding | `gemini-embedding-001` |
| Vector DB | ChromaDB (persisten, cosine) |
| LLM | `gemini-3.5-flash-lite` (Google AI Studio, free tier) |

## Alur sistem

```
POST /ingest (PDF)
  1. Parsing hybrid per halaman
     - PyMuPDF: text layer (angka persis) + render halaman jadi PNG
     - Pasangan label–nilai grafik diambil deterministik dari warna vektor PDF (chart_hints.py)
     - Gemini Vision membaca gambar halaman + text layer + petunjuk grafik
       -> elemen terstruktur: text / table / chart / infographic / image
     - Hasil di-cache per halaman (hash file + versi parser) -> ingest ulang tidak memanggil API lagi
  2. Chunking: 1 elemen = 1 chunk; tabel/grafik/infografis/gambar tidak pernah dipotong;
     teks panjang dipotong (1800 karakter, overlap 200); setiap chunk diberi header konteks
     [Halaman N | BAB | Subbab | Tipe]
  3. Embedding Gemini -> ChromaDB (metadata: page, printed_page, chapter, type, title)

POST /query (pertanyaan)
  4. Retrieval top-k (default 5) dari ChromaDB
  5. LLM menjawab HANYA dari konteks yang diambil (structured output: answer, cited_pages, found)
  6. Halaman kutipan divalidasi terhadap halaman hasil retrieval -> response + sumber
```

### Kenapa parsing hybrid?

Text layer PDF memberi angka yang persis, tetapi kehilangan struktur visual:

- **Grafik donat (hlm 2–6):** persentase terekstrak tanpa label dan urutannya tidak sama dengan legenda.
  Contoh hlm 6: `20,57% 39,31% 40,12%`, padahal Giro = 39,31%, Tabungan = 40,12%, Deposito = 20,57%.
- **Infografis alur pengaduan (hlm 8):** urutan langkah teracak; urutan hanya terlihat dari panah.
- **Gambar saluran pengaduan (hlm 9):** teks terpotong dan sebagian terduplikasi.

Karena itu gambar halaman dipakai untuk tata letak, dan text layer untuk angka. Untuk grafik, pasangan
label–nilai diambil langsung dari warna objek vektor PDF (warna teks persentase = warna legenda), lalu
dipakai untuk menimpa hasil vision. Ini memperbaiki kesalahan model vision yang sempat menukar nilai
Giro dan Tabungan.

## Cara menjalankan (Windows / PowerShell)

```powershell
cd task_a_rag
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env      # lalu isi GOOGLE_API_KEY dari https://aistudio.google.com/apikey
```

Diuji dengan Python 3.11. Nama model bisa dicek dengan `python -m scripts.list_models`.

### Jalankan API

```powershell
uvicorn app.main:app --reload
```

Buka <http://127.0.0.1:8000/docs> (Swagger UI):

1. **`POST /ingest`** — unggah PDF. Ingest pertama memanggil Gemini Vision sekali per halaman
   (± 1–2 menit untuk 9 halaman karena jeda rate-limit free tier); ingest ulang memakai cache.
2. **`POST /query`** — kirim pertanyaan, contoh:

```json
{ "question": "Sebutkan presentase komposisi dana pihak ketiga (DPK) di Bank Mandiri pada tahun 2024 dan 2025?" }
```

Contoh bentuk response (dipersingkat; skor dan latensi bervariasi tiap pemanggilan):

```json
{
  "answer": "Tahun 2024: Giro & Giro Wadiah 39,31%, Tabungan & Tabungan Wadiah 40,12%, Deposito Berjangka 20,57%. Tahun 2025: Giro 36,66%, Tabungan 34,23%, Deposito 29,11% (Hal. 6).",
  "found": true,
  "cited_pages": [6],
  "sources": [
    { "rank": 1, "page": 6, "printed_page": 338, "type": "chart",
      "title": "...", "score": 0.81, "excerpt": "..." }
  ],
  "model": "gemini-3.5-flash-lite",
  "latency_ms": 4800
}
```

| Endpoint | Fungsi |
|---|---|
| `POST /ingest` | Unggah PDF → parsing → chunking → embedding → simpan ke ChromaDB. Ingest ulang file yang sama tidak menduplikasi data. |
| `POST /query` | `question` (wajib), `k` (opsional, 1–20). Mengembalikan jawaban, halaman yang dikutip, dan semua chunk sumber beserta skornya. |
| `GET /health` | Status API, model, dan jumlah chunk di database. |

### Script pendukung (opsional)

| Perintah | Fungsi |
|---|---|
| `python -m scripts.parse_pdf data/raw/<file>.pdf` | Parsing saja, simpan hasil ke `data/parsed/` untuk diperiksa (`--no-vision` = baseline text layer) |
| `python -m scripts.build_index data/raw/<file>.pdf` | Parsing + index + evaluasi retrieval 6 pertanyaan uji |
| `python -m scripts.eval_answers` | Evaluasi end-to-end 6 pertanyaan uji lewat pipeline RAG lengkap |

## Evaluasi

Kunci jawaban 6 pertanyaan uji ada di `data/evaluation/questions.json` (halaman yang diharapkan,
fakta kunci dalam bentuk regex).

**Retrieval** (35 chunk, top-5):

| Metrik | Hasil |
|---|---|
| Hit@1 | 83% (5/6) |
| Hit@3 | 100% |
| Hit@5 | 100% |
| MRR | 0,89 |

Satu-satunya yang tidak di peringkat 1 adalah pertanyaan alur pengaduan (peringkat 3), karena
chunk saluran pengaduan dan teks pengaduan sangat mirip secara makna.

**End-to-end** (`/query`): **6/6 lulus**. Fakta kunci ditemukan di jawaban dan halaman yang
dikutip benar. Jawaban juga ditinjau manual terhadap dokumen.

| # | Pertanyaan | Halaman | Hasil |
|---|---|---|---|
| 1 | Peran Unit Pelindungan Nasabah (POJK 22/2023) | 7 | ✅ 9 tugas lengkap |
| 2 | Penagihan via Perusahaan Jasa Penagihan pukul 21.00? | 7 | ✅ Tidak boleh (hanya 08.00–20.00) |
| 3 | Pertumbuhan kredit sektor tambang & konstruksi | 4 (tabel) | ✅ Rp11,61 T (7,98%) & Rp8,26 T (8,27%) |
| 4 | Komposisi DPK 2024 & 2025 | 6 (grafik) | ✅ pasangan label–nilai benar |
| 5 | Alur penanganan pengaduan | 8 (infografis) | ✅ urutan langkah benar |
| 6 | Saluran pengaduan | 9 (gambar) | ✅ 9 saluran lengkap |

**Uji anti-halusinasi:** pertanyaan yang jawabannya tidak ada di dokumen
("Siapa Direktur Utama Bank Mandiri dan berapa laba bersih tahun 2025?") dijawab dengan
`found: false`, `cited_pages: []`, dan pernyataan bahwa informasinya tidak ditemukan.

## Keputusan desain

- **Parsing per elemen, bukan per halaman mentah.** Tabel, grafik, infografis, dan gambar disimpan
  utuh sebagai satu chunk (dalam bentuk Markdown/teks terstruktur) agar baris tabel tidak terpisah
  dari judul dan satuannya ("dalam Rp juta").
- **Penggabungan kalimat pengantar.** Teks yang diakhiri ":" digabung dengan elemen berikutnya
  (mis. "Jika penagihan dilakukan melalui Perusahaan Jasa Penagihan:" + daftar butirnya), dan teks
  pendek sebelum grafik digabung ke chunk grafik. Tanpa aturan ini, pertanyaan DPK tidak ditemukan.
- **Dua nomor halaman.** `page` = nomor halaman file PDF (1–9, sesuai acuan soal), `printed_page` =
  nomor yang tercetak di dokumen (mis. 338).
- **Ketahanan API free tier.** Jeda antar-request, retry untuk error sementara (429/5xx/timeout),
  dan pesan error yang jelas untuk error permanen (model tidak tersedia, API key salah).
- **Grounding.** Prompt mewajibkan jawaban hanya dari konteks, angka ditulis persis, satuan
  dikonversi bila perlu, dan setiap jawaban menyebut halaman. Halaman yang dikutip LLM disaring agar
  hanya berisi halaman yang benar-benar ada di hasil retrieval.

## Keterbatasan & pengembangan lanjut

- Model vision versi *lite* kadang menyederhanakan infografis (kotak "Sistem Pengaduan" digabung
  dengan langkah investigasi) dan sesekali merusak pemisah kolom tabel.
- Retrieval murni vektor; *hybrid search* (BM25 + vektor) atau *reranker* bisa menaikkan Hit@1.
- Latensi jawaban 2–23 detik bergantung panjang jawaban dan beban API free tier.

## Struktur kode

```
task_a_rag/
├─ app/
│  ├─ main.py          FastAPI: /ingest, /query, /health
│  ├─ config.py        pengaturan dari .env
│  ├─ parsing.py       parsing hybrid (PyMuPDF + Gemini Vision) + cache
│  ├─ chart_hints.py   pasangan label–nilai grafik dari warna vektor PDF
│  ├─ chunking.py      elemen -> chunk + metadata
│  ├─ vectorstore.py   embedding Gemini + ChromaDB
│  ├─ ingest.py        pipeline ingest
│  └─ rag.py           retrieval + jawaban LLM (LangChain)
├─ scripts/            list_models, parse_pdf, build_index, eval_answers
├─ data/
│  ├─ raw/             PDF masukan
│  ├─ parsed/          hasil parsing & chunk (untuk diperiksa)
│  └─ evaluation/      pertanyaan uji + kunci jawaban
├─ requirements.txt
└─ .env.example
```