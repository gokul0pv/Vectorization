"""Plain-language result figures for the README (no torch needed).

docs/smaller_than_avif.png   GSH1 vs AVIF on the 23 test pictures (results/auto_gsh1.json)
docs/own_screenshots.png     GSH1 vs AVIF on 17 private screenshots (numbers only, results/shots_gsh1.json)
docs/side_by_side_text.png   original | our file | AVIF file of the same size, with a zoom
docs/side_by_side_*.png      the same for an app window, ClearType code, a chart and a photo (SIDES)
usage: python tools/make_readme_figs.py
"""
import io
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from gsimg import hybrid

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
OURS, AVIF = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
})


def psnr(rec, img):
    mse = ((rec.astype(np.float64) - img) ** 2).mean()
    return 10 * math.log10(255 ** 2 / mse) if mse > 0 else float("inf")


def bars(rows, title, sub, path, groups):
    """rows: [(label, pct, group)]; one horizontal bar per picture, AVIF = 100%."""
    rows = rows[::-1]
    h = 0.32 * len(rows) + 1.6
    fig, ax = plt.subplots(figsize=(8.6, h))
    y = np.arange(len(rows))
    ax.barh(y, [100] * len(rows), color=GRID, height=0.72, label="AVIF file (100%)")
    for g, col in groups.items():
        idx = [i for i, r in enumerate(rows) if r[2] == g]
        ax.barh(idx, [100 + rows[i][1] for i in idx], color=col, height=0.72, label=g)
    for i, (_, pct, _) in enumerate(rows):
        ax.text(100 + pct + 1.2, i, f"{pct:+.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "AVIF = 100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("our file size as a share of AVIF's, at the same picture quality (shorter is better)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    ax.set_title(sub, loc="left", fontsize=9.5, color=INK2, pad=26)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=8.5, frameon=False,
              borderaxespad=0.2, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


NAMES = {
    "doc": "Text document (drawn)", "chart": "Bar chart (drawn)", "ui": "App screen (drawn)",
    "ui2": "App screen, gradients (drawn)", "mpl_bars_scatter": "matplotlib bars + scatter",
    "mpl_heatmap": "matplotlib heat map", "mpl_lines": "matplotlib line chart", "qt_code": "Qt code editor",
    "qt_dashboard": "Qt dashboard with a photo", "qt_doc": "Qt document", "qt_settings": "Qt settings page",
    "qt_table": "Qt table", "web_article": "Web article (Chromium)", "web_dashboard": "Web dashboard (Chromium)",
    "web_form": "Web form (Chromium)", "ct_code": "Code, ClearType text", "ct_doc": "Document, ClearType text",
    "kodim05": "Kodak photo 5", "kodim20": "Kodak photo 20", "kodim23": "Kodak photo 23",
    "commons_07": "Tile pattern photo (open)", "commons_14": "1918 poster (open)", "nasa_19": "Earthrise (NASA)",
}
GROUP = {"syn": "Screenshots and charts", "real": "Screenshots and charts", "web": "Screenshots and charts",
         "ctype": "Screenshots and charts", "photo": "Photos", "open": "Photos"}


def test_pictures():
    d = json.loads((ROOT / "results" / "auto_gsh1.json").read_text())
    rows = [(NAMES[k], v["vs_avif"], GROUP[v["kind"]]) for k, v in d.items() if v["vs_avif"] is not None]
    rows.sort(key=lambda r: (r[2] == "Photos", r[1]))
    bars(rows, "Smaller than AVIF on every test picture",
         f"{len(rows)} pictures, one encoder (GSH1). Grey = AVIF's file; colour = ours at the same quality.",
         DOCS / "smaller_than_avif.png", {"Screenshots and charts": OURS, "Photos": "#1baf7a"})


SHOT_NAMES = [  # plain names from docs/real_screenshots.html, same order as the BD-rates there
    "Full-screen app window", "Wide result banner", "Tall settings page", "App window, short strip",
    "App window, wide strip", "Large app window", "Very large app window", "Window holding a photo",
    "Photo filling the screen", "Wide toolbar strip", "App window with a large photo",
    "Full-screen editor, zoomed photo", "Editor, zoomed photo + side panel", "Dark toolbar, soft shading",
    "App window, two camera pictures", "Glossy logos with colour fades",
]


def own_screenshots():
    d = json.loads((ROOT / "results" / "shots_gsh1.json").read_text())
    vals = sorted((v["vs_avif"], v["photo_tiles"]) for v in d.values() if v["vs_avif"] is not None)
    rows = []
    for name, (pct, photo) in zip(SHOT_NAMES, vals):
        g = "Fades / shading" if "shading" in name or "fades" in name else (
            "With photos" if photo > 0.2 else "Plain app windows")
        rows.append((name, pct, g))
    bars(rows, "Real work-PC screenshots: 37% smaller than AVIF on average",
         "16 screenshots up to 3838 x 2070 px; a 17th was stored exactly (9.3 KB vs AVIF's best 15.8 KB).",
         DOCS / "own_screenshots.png",
         {"Plain app windows": OURS, "With photos": "#1baf7a", "Fades / shading": "#eda100"})


def avif_at_size(img, nbytes):
    """Best-quality AVIF (4:2:0 or 4:4:4) whose file is no bigger than nbytes."""
    im, best = Image.fromarray(img), None
    for sub in ("4:2:0", "4:4:4"):
        for q in range(1, 101):
            b = io.BytesIO()
            im.save(b, "AVIF", quality=q, subsampling=sub)
            if b.tell() > nbytes:
                break
            rec = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
            p = psnr(rec, img)
            if best is None or p > best[1]:
                best = (b.tell(), p, rec)
    return best


def font(size, bold=False):
    try:
        return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default()


def side_by_side(src, step, crop, zoom, out, title):
    """Whole pictures on top, the same crop magnified below."""
    img = np.asarray(Image.open(src).convert("RGB"))
    buf, rec = hybrid.encode_auto(img, step)
    assert np.array_equal(hybrid.decode(buf), rec)
    ab, ap, arec = avif_at_size(img, len(buf))
    panels = [("Original", img), (f"Ours: {len(buf) / 1000:.1f} KB, {psnr(rec, img):.1f} dB", rec),
              (f"AVIF: {ab / 1000:.1f} KB, {ap:.1f} dB", arec)]
    H, W = img.shape[:2]
    s = 420 / W
    tw, th = 420, round(H * s)
    x0, y0, cw, ch = crop
    zw, zh = cw * zoom, ch * zoom
    pad, head = 14, 34
    cols = max(tw, zw)
    canvas = Image.new("RGB", (pad + 3 * (cols + pad), 52 + head + th + pad + zh + pad), SURFACE)
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 12), title, fill=INK, font=font(20, True))
    for i, (label, a) in enumerate(panels):
        x = pad + i * (cols + pad)
        dr.text((x, 52), label, fill=OURS if i == 1 else AVIF if i == 2 else INK, font=font(15, True))
        canvas.paste(Image.fromarray(a).resize((tw, th), Image.LANCZOS), (x, 52 + head))
        dr.rectangle([x + x0 * s, 52 + head + y0 * s, x + (x0 + cw) * s, 52 + head + (y0 + ch) * s],
                     outline="#d03b3b", width=2)
        z = Image.fromarray(a[y0:y0 + ch, x0:x0 + cw]).resize((zw, zh), Image.NEAREST)
        canvas.paste(z, (x, 52 + head + th + pad))
    canvas.save(out, optimize=True)
    print(out.name, len(buf), ab, round(psnr(rec, img), 2), round(ap, 2))


# (picture, step, crop x, y, w, h, zoom, output, title); all publishable (rendered here, or CC0)
SIDES = [
    ("testimgs/real/qt_dashboard.png", 24.0, (190, 425, 180, 60), 3, "side_by_side_app.png",
     "App window with a photo inside: same file size"),
    ("testimgs/real/ct_code.png", 10.0, (55, 75, 180, 90), 3, "side_by_side_cleartype.png",
     "Code editor with ClearType text (coloured letter edges): same file size"),
    ("testimgs/real/mpl_bars_scatter.png", 10.0, (40, 40, 180, 90), 3, "side_by_side_chart.png",
     "Chart: same file size"),
    ("open_images/skimage_chelsea.png", 10.0, (130, 80, 180, 90), 3, "side_by_side_photo.png",
     "Photo (CC0): same file size"),
]


def more_sides():
    for src, step, crop, zoom, out, title in SIDES:
        side_by_side(ROOT / src, step, crop, zoom, DOCS / out, title)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["sides"]:
        more_sides()
        sys.exit()
    test_pictures()
    own_screenshots()
    side_by_side(ROOT / "testimgs/real/web_article.png", 10.0, (20, 140, 180, 90), 3,
                 DOCS / "side_by_side_text.png", "Web page: same file size, ours keeps the text sharp")
    more_sides()
