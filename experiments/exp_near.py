"""GSP4/GSP5: near-lossless new colours. Lossy GSP coded every new colour
exactly; with near > 0 its residuals are multiples of 2 near + 1 (JPEG-LS).
For each picture: GSP2 curve over LAMS (near 0) vs the envelope over
(lam, near) pairs, and which near each envelope point used.
Own screenshots (names = last 6 chars) are private: numbers only.
results/near_gsp2*.json are the first version (residual quantised relative to
the prediction, no flag); results/near2_*.json the kept one (grid snap + flag;
near2_r2/r8 = --rare 2/8).
usage: python experiments/exp_near.py [--workers N] [--magic GSP2|GSP3] [shot names ...]"""
import argparse
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from bench import ROOT
from exp_gsp import LAMS
from exp_hybrid import bd_rate, envelope
from exp_shots import SHOTS
from gsimg import pal

NEARS = (0, 1, 2, 3, 5, 8)


def pictures(shots, test=True):
    t = ROOT / "testimgs"
    out = [(n, t / f"{n}.png") for n in ("doc", "chart", "ui", "ui2")] if test else []
    out += [(p.stem, p) for p in sorted((t / "real").glob("*.png"))] if test else []
    out += [(p.stem[-6:], p) for p in SHOTS if p.stem[-6:] in shots]
    return out


def task(path, lam, near, magic, rare=0):
    img = np.asarray(Image.open(path).convert("RGB"))
    buf, rec = pal.encode(img, lam, magic.encode(), near=near, rare=rare)
    mse = ((rec.astype(np.float64) - img) ** 2).mean()
    return len(buf), (10 * math.log10(255 ** 2 / mse) if mse > 0 else 99.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--magic", default="GSP2")
    ap.add_argument("--shots-only", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rare", type=int, default=0, help="snap only colours with at most this many pixels (0: any)")
    ap.add_argument("shots", nargs="*")
    a = ap.parse_args()
    pics = pictures(a.shots, not a.shots_only)
    jobs = [(n, p, l, k) for n, p in pics for l in LAMS for k in NEARS]
    area = {n: Image.open(p).size[0] * Image.open(p).size[1] for n, p in pics}
    jobs.sort(key=lambda j: -area[j[0]] / j[2])
    got = defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(task, p, l, k, a.magic, a.rare): (n, l, k) for n, p, l, k in jobs}
        for f in as_completed(futs):
            n, l, k = futs[f]
            b, q = f.result()
            got[n].append((b, q, l, k))
    res, rows = {}, []
    for n, _ in pics:
        pts = got[n]
        base = envelope([(b, q) for b, q, _, k in pts if k == 0 and q < 99])
        allp = [(b, q) for b, q, _, _ in pts if q < 99]
        env = envelope(allp)
        used = sorted({k for b, q, _, k in pts if (b, q) in set(map(tuple, env))})
        r = bd_rate(base, env) if len(base) > 1 and len(env) > 1 else None
        per = {k: bd_rate(base, envelope([(b, q) for b, q, _, kk in pts if kk == k and q < 99])) for k in NEARS[1:]}
        res[n] = dict(vs_near0=r, nears_on_envelope=used, fixed_near=per,
                      pts=[list(x) for x in sorted(pts)])
        rows.append(r)
        fp = " ".join(f"n{k}:{'n/a' if v is None else f'{v:+.1f}'}" for k, v in per.items())
        print(f"{n:22s} envelope vs near 0: {'n/a' if r is None else f'{r:+6.2f}%'}  uses {used}  | {fp}", flush=True)
    v = [x for x in rows if x is not None]
    print(f"mean {np.mean(v):+.2f}% over {len(v)}")
    (ROOT / (a.out or f"results/near_{a.magic.lower()}.json")).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
