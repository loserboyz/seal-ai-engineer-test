"""Langkah 7 — Menyusun HTML: lapisan gambar latar + lapisan teks.

Struktur halaman:
  <div class="slide">                       -> kontainer seukuran rasio slide asli
     <img class="bg" src="background.jpg">  -> lapisan 1: gambar latar yang teksnya sudah dihapus
     <div class="text-layer">               -> lapisan 2: satu <span> per baris teks
        <span class="line" contenteditable style="left/top/width/height/font-size/color...">

Kenapa memakai satuan relatif?
  - posisi (left/top/width/height) dalam % dari lebar/tinggi slide
  - ukuran font dalam cqw (1cqw = 1% lebar kontainer)
  Jadi slide bisa ditampilkan di layar berukuran berapa pun dan semua teks tetap di posisi yang sama.

Kenapa ada sedikit JavaScript (fungsi fit)?
  Font di HTML tidak persis sama dengan font di gambar, sehingga lebar & letak garis dasar bisa meleset.
  Setelah font termuat, script:
  1. mengatur letter-spacing agar lebar teks = lebar kotak OCR (batas ±0,12 em supaya huruf tetap wajar)
  2. menghitung posisi top agar garis dasar (baseline) huruf HTML jatuh tepat di garis dasar huruf asli
  Nilai dari Python (left/top/width/height) tetap ada sebagai posisi awal / fallback.
"""
from __future__ import annotations

import html

FONT_STACK = '"Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'


def _pct(v: float, total: float) -> str:
    return f"{v / total * 100:.3f}%"


def _line_html(line: dict, para: dict, w: int, h: int) -> str:
    x0, y0, x1, y1 = line["box"]
    fs_cqw = para["font_size_px"] / w * 100
    style = (
        f"left:{_pct(x0, w)};top:{_pct(y0, h)};width:{_pct(x1 - x0, w)};height:{_pct(y1 - y0, h)};"
        f"font-size:{fs_cqw:.3f}cqw;font-weight:{line['font_weight']};color:{para['color']};"
        f"text-align:{para['align']}"
    )
    runs = line.get("runs") or [{"text": line["text"], "weight": line["font_weight"]}]
    if len(runs) == 1:
        inner = html.escape(runs[0]["text"])
    else:
        inner = "".join(
            f'<span style="font-weight:{r["weight"]}">{html.escape(r["text"])}</span>'
            if r["weight"] != line["font_weight"] else html.escape(r["text"])
            for r in runs
        )
    return (
        f'      <span class="line" contenteditable="true" spellcheck="false" '
        f'data-para="{para["id"]}" data-baseline="{line["style"]["baseline"] / h:.5f}" '
        f'data-target-width="{(x1 - x0) / w:.5f}" style="{style}">{inner}</span>'
    )


def render_html(layout: dict, background: str, original: str, title: str) -> str:
    w, h = layout["width"], layout["height"]
    lines = {l["id"]: l for l in layout["lines"]}
    spans = []
    for para in layout["paragraphs"]:
        spans.append(f"      <!-- paragraf {para['id']} ({para['align']}) -->")
        for lid in para["line_ids"]:
            spans.append(_line_html(lines[lid], para, w, h))
    body = "\n".join(spans)

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{ --font: {FONT_STACK}; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #20232a; font-family: system-ui, sans-serif; color: #e6e6e6; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 10px 16px; }}
  .toolbar b {{ margin-right: 8px; }}
  .toolbar button {{ background: #3a3f4b; color: #fff; border: 1px solid #555; border-radius: 6px;
                     padding: 6px 12px; cursor: pointer; font-size: 13px; }}
  .toolbar button.on {{ background: #2f6fde; border-color: #2f6fde; }}
  .stage {{ padding: 0 16px 16px; }}
  .slide {{ position: relative; margin: 0 auto; overflow: hidden; container-type: inline-size;
            aspect-ratio: {w} / {h}; width: min(100%, calc((100vh - 90px) * {w / h:.5f})); }}
  .slide img {{ position: absolute; inset: 0; width: 100%; height: 100%; display: block; user-select: none; }}
  .slide img.original {{ opacity: 0; transition: opacity .2s; }}
  .text-layer {{ position: absolute; inset: 0; }}
  .line {{ position: absolute; white-space: nowrap; font-family: var(--font); line-height: 1.2;
           outline: none; cursor: text; }}
  .line:focus {{ outline: 2px solid rgba(47,111,222,.8); outline-offset: 2px; }}
  .show-boxes .line {{ outline: 1px dashed rgba(255,60,60,.9); }}
  .hide-text .text-layer {{ visibility: hidden; }}
  .compare img.original {{ opacity: .5; }}
  .use-original img.original {{ opacity: 1; }}
</style>
</head>
<body>
<div class="toolbar">
  <b>{html.escape(title)}</b>
  <button data-toggle="show-boxes">Kotak teks</button>
  <button data-toggle="hide-text">Sembunyikan teks HTML</button>
  <button data-toggle="use-original">Latar asli (lihat double text)</button>
  <button data-toggle="compare">Bandingkan dgn asli (50%)</button>
  <button id="download">Unduh HTML hasil edit</button>
  <span style="opacity:.7">Klik teks pada slide untuk mengedit.</span>
</div>
<div class="stage">
  <div class="slide" id="slide">
    <img class="bg" src="{html.escape(background)}" alt="latar slide tanpa teks">
    <img class="original" src="{html.escape(original)}" alt="slide asli">
    <div class="text-layer">
{body}
    </div>
  </div>
</div>
<script>
// ---------- penyesuaian lebar & garis dasar setelah font termuat ----------
const slide = document.getElementById("slide");
const canvas = document.createElement("canvas").getContext("2d");

function fit() {{
  const W = slide.clientWidth, H = slide.clientHeight;
  for (const el of slide.querySelectorAll(".line")) {{
    const cs = getComputedStyle(el);
    const fontPx = parseFloat(cs.fontSize);
    // 1) lebar: atur letter-spacing agar teks selebar kotak OCR (lewati baris yang sudah diedit)
    if (!el.dataset.edited) {{
      el.style.letterSpacing = "0px";
      el.style.width = "auto";
      const natural = el.getBoundingClientRect().width;
      const target = parseFloat(el.dataset.targetWidth) * W;
      const n = Math.max(el.textContent.length - 1, 1);
      let ls = (target - natural) / n;
      ls = Math.max(-0.12 * fontPx, Math.min(0.12 * fontPx, ls));
      el.style.letterSpacing = ls.toFixed(2) + "px";
      el.style.width = (parseFloat(el.dataset.targetWidth) * 100).toFixed(3) + "%";
    }}
    // 2) garis dasar: hitung posisi baseline di dalam kotak baris lalu geser top
    canvas.font = `${{cs.fontWeight}} ${{fontPx}}px ${{cs.fontFamily}}`;
    const m = canvas.measureText("Hg");
    const asc = m.fontBoundingBoxAscent ?? fontPx * 0.9;
    const desc = m.fontBoundingBoxDescent ?? fontPx * 0.25;
    const lineH = fontPx * 1.2;
    const baselineInBox = (lineH - (asc + desc)) / 2 + asc;
    const top = parseFloat(el.dataset.baseline) * H - baselineInBox;
    el.style.top = (top / H * 100).toFixed(3) + "%";
    el.style.height = (lineH / H * 100).toFixed(3) + "%";
  }}
}}
document.fonts.ready.then(fit);
new ResizeObserver(fit).observe(slide);
slide.addEventListener("input", e => {{
  const el = e.target.closest(".line");
  if (el) {{ el.dataset.edited = "1"; el.style.width = "auto"; }}
}});

// ---------- tombol toolbar ----------
for (const btn of document.querySelectorAll("[data-toggle]")) {{
  btn.addEventListener("click", () => {{
    slide.classList.toggle(btn.dataset.toggle);
    btn.classList.toggle("on");
  }});
}}
document.getElementById("download").addEventListener("click", () => {{
  const blob = new Blob(["<!DOCTYPE html>\\n" + document.documentElement.outerHTML], {{type: "text/html"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "slide_edited.html";
  a.click();
}});
</script>
</body>
</html>
"""


def render_index(items: list[dict]) -> str:
    cards = "\n".join(
        f'  <a class="card" href="{html.escape(it["href"])}"><img src="{html.escape(it["thumb"])}" alt="">'
        f'<span>{html.escape(it["name"])} — {it["n_lines"]} baris teks</span></a>'
        for it in items
    )
    return f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8"><title>Slide to HTML — hasil</title>
<style>
  body {{ margin: 0; padding: 24px; background: #20232a; color: #e6e6e6; font-family: system-ui, sans-serif; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 16px; }}
  .card {{ display: block; color: inherit; text-decoration: none; background: #2b2f38; border-radius: 10px;
           overflow: hidden; }}
  .card img {{ width: 100%; display: block; }}
  .card span {{ display: block; padding: 10px 12px; }}
</style></head>
<body>
<h1>Layout Aware Text Extraction — hasil</h1>
<div class="grid">
{cards}
</div>
</body></html>
"""