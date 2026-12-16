"""Langkah 6 — Menghapus teks asli dari gambar (inpainting) supaya tidak terjadi "double text".

Masalah: kalau gambar slide asli dipakai langsung sebagai latar, lalu teks HTML ditaruh di atasnya,
akan terlihat dua teks bertumpuk (teks di gambar + teks HTML). Saat teks HTML diedit, teks lama
di gambar tetap kelihatan. Solusinya: buat versi gambar latar yang teksnya sudah dihapus.

Cara kerja per baris teks:
  1. Perkirakan latar lokal dengan median blur berukuran besar. Goresan huruf itu tipis, jadi
     median pada jendela ~1,6 x tinggi huruf "melewatkan" huruf dan menyisakan warna latarnya.
  2. Hitung alpha tiap piksel = seberapa mirip piksel itu dengan warna teks dibanding latarnya
     (proyeksi vektor warna). |alpha| besar = piksel huruf, termasuk tepi anti-alias dan
     "cincin" artefak JPEG di sekitar huruf (alpha negatif) yang kalau ditinggal jadi bayangan.
  3. Masker dibatasi pada kotak baris itu sendiri, lalu diperlebar sedikit (dilasi).
  4. Semua masker digabung, lalu diisi dengan cv2.inpaint (metode Telea): piksel yang dihapus
     diisi dari piksel latar di sekelilingnya, sehingga gradasi/tekstur latar tetap menyambung.
  5. Area hasil isian dihaluskan sedikit untuk menghilangkan bintik artefak warna JPEG.
"""
from __future__ import annotations

import cv2
import numpy as np


def _hex_to_bgr(h: str) -> np.ndarray:
    return np.array([int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)], dtype=np.float32)


def line_mask(img: np.ndarray, line: dict) -> tuple[np.ndarray, tuple[int, int]]:
    """Masker piksel huruf untuk satu baris. Kembalikan (masker uint8 0/1, offset region)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = line["box"]
    st = line["style"]
    cap = max(8, st["baseline"] - st["ink_top"])          # tinggi huruf kapital (px)
    pad = max(6, int(cap * 0.9))
    rx0, ry0, rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    reg = img[ry0:ry1, rx0:rx1]

    # 1) latar lokal
    k = int(cap * 1.6) | 1
    bg = cv2.medianBlur(reg, k).astype(np.float32)
    bg = cv2.GaussianBlur(bg, (0, 0), cap * 0.15)

    # 2) alpha = proyeksi (piksel - latar) ke arah (warna teks - latar)
    fg = _hex_to_bgr(st["color"])
    d = fg[None, None, :] - bg
    alpha = np.sum((reg.astype(np.float32) - bg) * d, axis=2) / np.maximum(np.sum(d * d, axis=2), 1.0)
    mask = (np.abs(alpha) > 0.08).astype(np.uint8)

    # 3) batasi ke kotak baris sendiri (+ margin kecil), lalu dilasi
    m = int(cap * 0.15) + 2
    limit = np.zeros_like(mask)
    limit[max(0, y0 - ry0 - m): y1 - ry0 + m, max(0, x0 - rx0 - m): x1 - rx0 + m] = 1
    mask &= limit
    kk = max(5, int(cap * 0.22)) | 1
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    return mask, (rx0, ry0)


def remove_text(img: np.ndarray, lines: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Hapus semua baris ber-role "text". Kembalikan (gambar bersih, masker gabungan 0/255)."""
    H, W = img.shape[:2]
    full = np.zeros((H, W), np.uint8)
    for line in lines:
        if line["role"] != "text":
            continue
        mask, (ox, oy) = line_mask(img, line)
        full[oy:oy + mask.shape[0], ox:ox + mask.shape[1]] |= mask
    full *= 255

    # radius inpaint ikut skala gambar (gambar 5734 px butuh radius lebih besar dari 2576 px)
    radius = max(3, round(W / 500))
    clean = cv2.inpaint(img, full, radius, cv2.INPAINT_TELEA)
    smooth = cv2.GaussianBlur(clean, (0, 0), max(1.5, W / 850))
    sel = full > 0
    clean[sel] = smooth[sel]
    return clean, full