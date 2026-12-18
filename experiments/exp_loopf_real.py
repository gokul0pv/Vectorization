"""GSRD / GSRE (loop filter, gsimg/loopf.py) against GSRB / GSRC, real files,
no blob base: BD-rate of the new set against the old and both against AVIF, on
the 24 Kodak pictures (6 tuning first) and the 8 held-out open pictures. Every
file is decoded and checked. Writes results/loopf_real.json.
usage: python experiments/exp_loopf_real.py [kodak6]"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from bench import OUT, ROOT
from exp_hybrid import bd_rate, envelope
from gsimg import resid

TUNE = ("kodim02", "kodim05", "kodim09", "kodim13", "kodim20", "kodim23")
KODAK = tuple(f"kodim{i:02d}" for i in range(1, 25))
OPEN = ("commons_00", "commons_07", "commons_14", "commons_21", "commons_28", "nasa_05", "nasa_12", "nasa_19")
STEPS = (1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)


def one(name):
    p = ROOT / "kodak" / f"{name}.png"
    img = np.asarray(Image.open(p if p.exists() else OUT / f"{name}_orig.png").convert("RGB"))
    out, secs = {}, {}
    for lf in (False, True):
        resid.LOOPF = lf
        pts, t0 = [], time.perf_counter()
        for s in STEPS:
            buf, rec = resid.encode(img, b"", s)
            assert np.array_equal(resid.decode(buf), rec), (name, s)
            pts.append((len(buf), 10 * math.log10(255 ** 2 / ((rec.astype(np.float64) - img) ** 2).mean())))
        out["new" if lf else "old"] = envelope(pts)
        secs["new" if lf else "old"] = time.perf_counter() - t0
    return name, out, secs


def main():
    names = TUNE if sys.argv[1:] == ["kodak6"] else KODAK + OPEN
    cc = json.loads((OUT / "gsr2" / "curves.json").read_text())
    cc.update(json.loads((OUT / "gsr2" / "curves_open.json").read_text()))
    rows = {}
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        for name, c, secs in ex.map(one, names):
            avif = [tuple(x) for x in cc[name]["AVIF"]]
            jxl = [tuple(x) for x in cc[name]["JXL"]] if "JXL" in cc[name] else None
            r = dict(new_vs_old=bd_rate(c["old"], c["new"]), old_vs_avif=bd_rate(avif, c["old"]),
                     new_vs_avif=bd_rate(avif, c["new"]), time=secs["new"] / secs["old"], curves=c)
            if jxl:
                r["old_vs_jxl"], r["new_vs_jxl"] = bd_rate(jxl, c["old"]), bd_rate(jxl, c["new"])
            rows[name] = r
            print(f"{name:11s} loop filter vs old {r['new_vs_old']:+6.2f}% | vs AVIF {r['old_vs_avif']:+6.1f}% -> "
                  f"{r['new_vs_avif']:+6.1f}% | encode x{r['time']:.2f}", flush=True)
    sets = (("Kodak 6", TUNE), ("Kodak 24", KODAK), ("open 8", OPEN))
    summ = {}
    for label, ns in sets:
        ns = [n for n in ns if n in rows]
        if not ns:
            continue
        m = {k: float(np.mean([rows[n][k] for n in ns])) for k in ("new_vs_old", "old_vs_avif", "new_vs_avif")}
        if all("new_vs_jxl" in rows[n] for n in ns):
            m.update({k: float(np.mean([rows[n][k] for n in ns])) for k in ("old_vs_jxl", "new_vs_jxl")})
        m["better"] = sum(rows[n]["new_vs_old"] < 0 for n in ns)
        m["n"] = len(ns)
        summ[label] = m
        print(f"{label}: loop filter vs old {m['new_vs_old']:+.2f}% ({m['better']}/{m['n']} better) | vs AVIF "
              f"{m['old_vs_avif']:+.1f}% -> {m['new_vs_avif']:+.1f}%" +
              (f" | vs JPEG XL {m['old_vs_jxl']:+.1f}% -> {m['new_vs_jxl']:+.1f}%" if "new_vs_jxl" in m else ""))
    if len(names) > len(TUNE):
        (ROOT / "results" / "loopf_real.json").write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))


if __name__ == "__main__":
    main()
