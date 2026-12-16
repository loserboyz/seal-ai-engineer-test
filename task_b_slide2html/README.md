# Tugas B — Layout Aware Text Extraction (Slide → HTML)

Pipeline Python yang mengubah gambar slide presentasi menjadi halaman HTML yang **tampak sama dengan
slide aslinya**, tetapi semua teksnya berupa teks HTML sungguhan yang **bisa diedit**.

Setiap halaman HTML terdiri dari dua lapisan:

1. **Lapisan latar** — gambar slide yang teksnya sudah dihapus (inpainting), sehingga tidak ada *double text*.
2. **Lapisan teks** — satu `<span>` per baris teks, diposisikan dengan CSS `left/top/width/height`, dengan
   warna, ukuran font, dan ketebalan yang diambil dari gambar.

## Alur pipeline

```
gambar slide (input/)
 │
 ├─ B1. EKSTRAKSI LAYOUT  (scripts/extract_layout.py → output/<slide>/layout.json, debug.jpg)
 │   1. ocr.py     Deteksi kotak tiap baris teks (RapidOCR) lalu baca ulang tiap baris dengan
 │                 Tesseract; hasil keduanya digabung (huruf dari RapidOCR, spasi dari Tesseract).
 │   2. style.py   Di dalam tiap kotak: pisahkan piksel huruf vs latar, lalu ukur warna teks,
 │                 warna latar, kontras (WCAG), ukuran font, ketebalan huruf, dan garis dasar.
 │   3. layout.py  Saring teks dekorasi (kontras < 2) dan logo; gabungkan baris menjadi paragraf;
 │                 deteksi perataan (kiri/tengah/kanan) dan kata tebal di awal baris ("Lokasi:").
 │
 └─ B2. RENDER HTML  (scripts/build_html.py → output/<slide>/index.html, background.jpg)
     4. inpaint.py Hapus teks asli dari gambar (masker huruf + cv2.inpaint Telea).
     5. render.py  Susun HTML: <img> latar + <span contenteditable> per baris teks.
```

## Cara menjalankan (Windows / PowerShell)

### 1. Install Tesseract OCR (sekali saja)

Unduh installer Windows dari <https://github.com/UB-Mannheim/tesseract/wiki> dan install di lokasi bawaan
(`C:\Program Files\Tesseract-OCR`). Pipeline akan menemukannya secara otomatis.

### 2. Siapkan environment

```powershell
cd task_b_slide2html
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Diuji dengan Python 3.11.

### 3. Jalankan

Letakkan gambar slide di folder `input/` (`.jpg`, `.jpeg`, `.png`, `.webp`), lalu:

```powershell
python -m scripts.build_html --reextract
```

Perintah ini menjalankan B1 (OCR) lalu B2 (HTML) untuk semua slide. Buka `output\index.html` di browser
(Chrome/Edge) untuk melihat galeri hasil.

Perintah lain:

| Perintah | Fungsi |
|---|---|
| `python -m scripts.extract_layout` | Hanya tahap B1, cetak ringkasan teks & paragraf per slide |
| `python -m scripts.build_html` | Hanya tahap B2, memakai `layout.json` yang sudah ada (cepat, tanpa OCR) |
| `... --only slide_3.jpg` | Proses satu slide saja |

## Output per slide (`output/<slide>/`)

| File | Isi |
|---|---|
| `index.html` | **Hasil akhir**: latar + teks HTML yang bisa diedit |
| `background.jpg` | Slide yang teksnya sudah dihapus (lapisan latar) |
| `original.jpg` | Slide asli (dipakai tombol pembanding) |
| `layout.json` | Data lengkap: teks, kotak, warna, ukuran font, ketebalan, peran (teks/dekorasi/logo), paragraf |
| `debug.jpg` | Visualisasi deteksi: hijau = teks, oranye = dekorasi, ungu = logo, biru = paragraf |
| `mask.png` | Area piksel yang dihapus saat inpainting |

Toolbar di halaman HTML membantu memeriksa hasil:

- **Kotak teks** — tampilkan batas setiap `<span>`.
- **Sembunyikan teks HTML** — lihat lapisan latar saja (bukti teks asli sudah terhapus).
- **Latar asli** — tampilkan masalah *double text* bila teks asli tidak dihapus.
- **Bandingkan dgn asli (50%)** — tumpuk slide asli secara transparan untuk memeriksa ketepatan posisi.
- **Unduh HTML hasil edit** — simpan halaman setelah teks diedit.

## Bagaimana setiap kriteria ditangani

| Kriteria | Pendekatan |
|---|---|
| **Akurasi teks** | OCR hybrid. RapidOCR (PP-OCR) unggul menemukan teks di latar gelap/gradasi tetapi sering menghilangkan spasi antarkata Latin ("TalentDevelopment"). Tesseract membaca ulang setiap baris (crop dinormalisasi ke tinggi 64 px, biner Otsu) dan dipakai sebagai sumber spasi lewat penyelarasan `difflib`. Karakter sampah di tepi baris dari Tesseract dibuang. |
| **Akurasi posisi** | Kotak per baris dari detektor RapidOCR, disimpan dalam % lebar/tinggi slide. Di browser, script kecil menyamakan garis dasar huruf HTML dengan garis dasar huruf asli (diukur dari gambar) dan mengatur `letter-spacing` agar lebar teks sama dengan lebar kotak OCR (dibatasi ±0,12 em). |
| **Warna teks** | Median piksel inti huruf (piksel yang paling jauh dari warna latar di ruang warna Lab). |
| **Ukuran font** | Tinggi huruf kapital/ascender (median per huruf, garis dasar tidak terpengaruh huruf berekor g/p/y) dibagi 0,72; diseragamkan per paragraf. Font memakai satuan `cqw` sehingga skala mengikuti lebar slide. |
| **Ketebalan** | Lebar goresan dari *distance transform* dibagi tinggi huruf → `font-weight` 400/600/700; label tebal di awal baris ("Lokasi:") dibuat `<span>` tersendiri. |
| **Bonus: double text** | Inpainting: masker huruf dibuat dari proyeksi warna piksel terhadap arah warna teks–latar (termasuk tepi anti-alias dan cincin artefak JPEG), lalu diisi dengan `cv2.inpaint` (Telea). |
| **Bonus: teks bisa diedit** | Setiap baris `contenteditable`; hasil edit bisa diunduh sebagai HTML baru. |

Teks yang sengaja **tidak** dijadikan HTML dan dibiarkan sebagai bagian gambar:

- **Teks dekorasi samar** di ilustrasi (mis. "Data", "User" pada slide 3), dengan kontras < 2.
- **Logo "pis"** beserta taglinenya: kedua mesin OCR tidak sepakat, keyakinan rendah, dan ukuran sangat besar.

## Hasil pada 5 slide uji

| Slide | Baris terdeteksi | Teks HTML | Dekorasi | Logo | Paragraf |
|---|---|---|---|---|---|
| 1 — Cover | 7 | 5 | 0 | 2 | 3 |
| 2 — Tentang Perusahaan | 14 | 12 | 0 | 2 | 4 |
| 3 — Portofolio Layanan Utama | 24 | 17 | 5 | 2 | 7 |
| 4 — Ekosistem Inovasi Terintegrasi | 18 | 16 | 0 | 2 | 7 |
| 5 — Jangkauan Pasar dan Kontak | 13 | 11 | 0 | 2 | 4 |

Semua teks konten pada kelima slide terbaca sesuai slide asli, termasuk spasi dan tanda baca. Waktu proses
sekitar 3–10 detik per slide di laptop (CPU), tanpa GPU dan tanpa API berbayar.

## Keterbatasan

- **Jenis font tidak dideteksi.** HTML memakai font sistem (Segoe UI/Roboto/Arial). Lebar teks dikompensasi
  dengan `letter-spacing`, tetapi bentuk huruf tetap sedikit berbeda dari font desain aslinya.
- **Jejak inpainting.** Pada latar bertekstur (peta, gradasi), bekas teks yang dihapus masih terlihat samar
  bila lapisan teks disembunyikan. Saat teks ditampilkan, jejak ini tertutup.
- **Perataan untuk paragraf satu baris** tidak bisa disimpulkan dari tepi baris lain, sehingga default rata
  kiri. Posisinya tetap tepat; perbedaan hanya terasa saat teks diedit menjadi lebih panjang/pendek.
- **Kata tebal di tengah baris** hanya dideteksi untuk pola label di awal baris ("Label: isi").
- Ambang batas (kontras < 2, keyakinan logo < 0,7, rasio ketebalan) ditentukan dari slide uji dan mungkin
  perlu disesuaikan untuk desain slide yang sangat berbeda.

## Struktur kode

```
task_b_slide2html/
├─ input/                 gambar slide
├─ output/                hasil (HTML, latar, JSON, debug)
├─ requirements.txt
├─ scripts/
│  ├─ extract_layout.py   CLI tahap B1
│  └─ build_html.py       CLI tahap B1 + B2
└─ slide2html/
   ├─ ocr.py              deteksi & pembacaan teks (RapidOCR + Tesseract)
   ├─ style.py            warna, kontras, ukuran font, ketebalan, garis dasar
   ├─ layout.py           penyaringan dekorasi/logo, paragraf, perataan, font-weight
   ├─ extract.py          pipeline B1 → layout.json + debug.jpg
   ├─ inpaint.py          penghapusan teks dari gambar
   └─ render.py           penyusunan HTML
```