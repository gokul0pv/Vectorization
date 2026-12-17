"""GSH1 vs AVIF on the user's own real screenshots (~/Pictures/Screenshots).
Pictures are private: only numbers are saved (results/shots_gsh1.json), never the images.
Work is split per (screenshot, step / lambda) so every core is busy; the encoders are
single-threaded, and one task per screenshot left the biggest ones on one core for hours.
usage: python experiments/exp_shots.py [--out results/x.json] [--workers N] [name ...]"""
import argparse
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from bench import ROOT, curve
from exp_auto import STEPS, psnr
from exp_gsp import LAMS
from exp_hybrid import bd_rate, envelope
from gsimg import hybrid, pal

SHOTS = sorted(Path.home().joinpath("Pictures", "Screenshots").glob("Screenshot*.png"))


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def task(path, kind, x):
    """One point: ('gsh', step) | ('gsp', lam) | ('avif', None) | ('info', None)."""
    img = load(path)
    if kind == "gsh":
        buf, rec = hybrid.encode_auto(img, x)
        assert np.array_equal(hybrid.decode(buf), rec), (path.name, x)
        return [(len(buf), psnr(rec, img))]
    if kind == "gsp":
        buf, rec = pal.encode(img, x)
        mse = ((rec.astype(np.float64) - img) ** 2).mean()
        return [(len(buf), 10 * math.log10(255 ** 2 / mse))] if mse > 0 else []
    if kind == "avif":
        return [(b, p) for b, p, _ in curve(Image.fromarray(img), "AVIF")]
    return [list(img.shape[:2]), float(hybrid.photo_mask(img).mean())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "shots_gsh1.json"))
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("names", nargs="*", help="only these (last 6 chars of the file name)")
    a = ap.parse_args()
    res = Path(a.out)
    rows = json.loads(res.read_text()) if res.exists() else {}
    todo = [p for p in SHOTS if p.stem[-6:] not in rows and (not a.names or p.stem[-6:] in a.names)]
    # longest tasks first (big pictures, low steps / lambdas) so the tail is short
    jobs = [(p, "info", None) for p in todo] + [(p, "avif", None) for p in todo]
    jobs += [(p, "gsh", s) for p in todo for s in STEPS] + [(p, "gsp", l) for p in todo for l in LAMS]
    area = {p: np.prod(Image.open(p).size) for p in todo}
    jobs.sort(key=lambda j: -area[j[0]] / (j[2] if j[1] in ("gsh", "gsp") and j[2] else 1))
    left = defaultdict(int)
    for p, *_ in jobs:
        left[p] += 1
    got = defaultdict(lambda: defaultdict(list))
    f = lambda v: "   n/a " if v is None else f"{v:+6.1f}%"
    print(f"{len(todo)} screenshots, {len(jobs)} tasks, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(task, *j): j for j in jobs}
        for fut in as_completed(futs):
            p, kind, _ = futs[fut]
            got[p][kind] += fut.result()
            left[p] -= 1
            if left[p]:
                continue
            g = got.pop(p)
            (h, w), frac = g["info"]
            gsh, gsp, avif = envelope(g["gsh"]), envelope(g["gsp"]), envelope(g["avif"])
            r = dict(size=[h, w], photo_tiles=frac, vs_avif=bd_rate(avif, gsh), gsp_vs_avif=bd_rate(avif, gsp), gsh=gsh)
            rows[p.stem[-6:]] = r
            res.write_text(json.dumps(rows, indent=1) + "\n")
            print(f"{p.stem[-6:]} {w}x{h} photo tiles {frac:4.0%} | GSH1 vs AVIF {f(r['vs_avif'])} (GSP {f(r['gsp_vs_avif'])})", flush=True)
    v = [r["vs_avif"] for r in rows.values() if r["vs_avif"] is not None]
    print(f"mean {np.mean(v):+.1f}% (smaller on {sum(x < 0 for x in v)}/{len(v)})")


if __name__ == "__main__":
    main()
