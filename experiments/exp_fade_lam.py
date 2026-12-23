"""Lossy GSP alone with a higher lambda on fade and edge pixels (pal.FADE_LAM,
pal.EDGE_LAM) against the same lambda everywhere: BD-rate on the fade screens
and the other test screens, every file decoded. TUNE pictures chose the factors.
usage: python experiments/exp_fade_lam.py [fade,edge ...]   (default: 3,6)"""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from bench import ROOT
from exp_hybrid import bd_rate_lossy, envelope
from gsimg import pal

LAMS = (0.12, 0.25, 0.5, 1.0, 2.0, 4.0)
TUNE = ["fades/logo", "fades/toolbar", "fades/hero", "fades/cards", "real/qt_doc", "real/web_article", "real/mpl_lines", "ui2"]
HELD = ["fades/player", "fades/weather", "fades/buttons", "fades/dialog", "chart", "doc", "ui", "real/ct_code", "real/ct_doc",
        "real/mpl_bars_scatter", "real/mpl_heatmap", "real/qt_code", "real/qt_settings", "real/qt_table", "real/web_code",
        "real/web_dashboard", "real/web_form"]


def one(args):
    name, factors = args
    img = np.asarray(Image.open(ROOT / "testimgs" / f"{name}.png").convert("RGB"))
    curves = []
    for fade, edge in [(1, 1)] + factors:
        pts = []
        for lam in LAMS:
            buf, rec = pal.encode(img, lam, fade=fade, edge=edge)
            assert np.array_equal(pal.decode(buf), rec), (name, lam)
            pts.append((len(buf), 10 * math.log10(255 ** 2 / max(((rec.astype(np.float64) - img) ** 2).mean(), 1e-12))))
        curves.append(envelope(pts))
    return [bd_rate_lossy(curves[0], c) for c in curves[1:]]


def main():
    factors = [tuple(map(float, a.split(","))) for a in sys.argv[1:]] or [(pal.FADE_LAM, pal.EDGE_LAM)]
    out = {}
    with ProcessPoolExecutor(4) as ex:
        for kind, names in (("tune", TUNE), ("held", HELD)):
            rows = dict(zip(names, ex.map(one, [(n, factors) for n in names])))
            for n, r in rows.items():
                print(f"{kind} {n:22s}" + " ".join(f"{x:+7.2f}%" for x in r), flush=True)
            print(f"{kind} mean" + " " * 18 + " ".join(f"{x:+7.2f}%" for x in np.mean(list(rows.values()), 0)))
            out[kind] = rows
    (ROOT / "results" / "fade_lam.json").write_text(json.dumps(dict(factors=factors, bd_rate_vs_same_lambda=out), indent=1) + "\n")


if __name__ == "__main__":
    main()
