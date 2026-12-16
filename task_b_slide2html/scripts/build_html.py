"""Tahap B2: layout.json + gambar asli -> background.jpg (teks dihapus) + index.html per slide.

Contoh (PowerShell, dari folder task_b_slide2html):
    python -m scripts.build_html               # pakai layout.json yang sudah ada (jalankan B1 dulu)
    python -m scripts.build_html --reextract   # jalankan ulang OCR (tahap B1) sebelum membuat HTML

Output:
    output/<slide>/background.jpg  -> latar tanpa teks (untuk lapisan 1)
    output/<slide>/original.jpg    -> slide asli (untuk tombol pembanding)
    output/<slide>/mask.png        -> masker piksel teks yang dihapus (debug)
    output/<slide>/index.html      -> hasil akhir: latar + teks HTML yang bisa diedit
    output/index.html              -> galeri semua slide
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slide2html.extract import extract_slide, load_image  # noqa: E402
from slide2html.inpaint import remove_text  # noqa: E402
from slide2html.render import render_html, render_index  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MAX_OUT_WIDTH = 2560   # gambar latar diperkecil agar file HTML ringan; posisi teks memakai %, jadi tetap pas


def save_jpg(path: Path, img, quality: int = 90) -> None:
    h, w = img.shape[:2]
    if w > MAX_OUT_WIDTH:
        img = cv2.resize(img, (MAX_OUT_WIDTH, round(h * MAX_OUT_WIDTH / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    buf.tofile(str(path))   # tofile aman untuk path Windows ber-karakter non-ASCII


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "input"))
    ap.add_argument("--output", default=str(ROOT / "output"))
    ap.add_argument("--only", help="nama file tertentu, mis. slide_3.jpg")
    ap.add_argument("--reextract", action="store_true", help="jalankan ulang OCR walau layout.json sudah ada")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.input).iterdir() if p.suffix.lower() in IMAGE_EXT)
    if args.only:
        files = [p for p in files if p.name == args.only]
    if not files:
        sys.exit(f"Tidak ada gambar di {args.input}")

    gallery = []
    for path in files:
        out_dir = Path(args.output) / path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        layout_path = out_dir / "layout.json"

        if args.reextract or not layout_path.exists():
            print(f"[B1] OCR {path.name} ...")
            layout, debug = extract_slide(path)
            layout_path.write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
            save_jpg(out_dir / "debug.jpg", debug, 85)
        layout = json.loads(layout_path.read_text(encoding="utf-8"))

        img = load_image(path)
        if (img.shape[1], img.shape[0]) != (layout["width"], layout["height"]):
            sys.exit(f"Ukuran {path.name} berbeda dari layout.json -> jalankan dengan --reextract")

        clean, mask = remove_text(img, layout["lines"])
        save_jpg(out_dir / "background.jpg", clean)
        save_jpg(out_dir / "original.jpg", img)
        cv2.imencode(".png", mask)[1].tofile(str(out_dir / "mask.png"))

        html_text = render_html(layout, "background.jpg", "original.jpg", title=path.stem)
        (out_dir / "index.html").write_text(html_text, encoding="utf-8")

        n_text = sum(1 for l in layout["lines"] if l["role"] == "text")
        gallery.append({"name": path.stem, "href": f"{path.stem}/index.html",
                        "thumb": f"{path.stem}/original.jpg", "n_lines": n_text})
        print(f"[B2] {path.name}: {n_text} baris teks -> {out_dir / 'index.html'}")

    (Path(args.output) / "index.html").write_text(render_index(gallery), encoding="utf-8")
    print(f"\nSelesai. Buka {Path(args.output) / 'index.html'} di browser.")


if __name__ == "__main__":
    main()