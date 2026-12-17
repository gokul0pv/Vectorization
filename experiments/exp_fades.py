"""Smooth fades in screenshots: do tiles with many small steps (1-6 levels from
the nearer of W/N) do better in the transform coder? encode_auto also tries
the photo mask OR'd with "fade tiles" (share of small-step pixels >= t).
Numbers only (own screenshots are private).
usage: python experiments/exp_fades.py [--workers N] name ..."""
import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from bench import ROOT
from exp_auto import STEPS, psnr
from exp_hybrid import bd_rate, envelope
from exp_shots import SHOTS, load
from gsimg import hybrid

FADE_T = (0.05, 0.1, 0.2)


def fade_share(img, tile=hybrid.TILE):
    a = img.astype(np.int16)
    H, W, _ = a.shape
    dW = np.full((H, W), 999, np.int16)
    dW[:, 1:] = np.abs(a[:, 1:] - a[:, :-1]).max(2)
    dN = np.full((H, W), 999, np.int16)
    dN[1:] = np.abs(a[1:] - a[:-1]).max(2)
    d = np.minimum(dW, dN)
    small = (d > 0) & (d <= 6)
    th, tw = -(-H // tile), -(-W // tile)
    s = np.zeros((th * tile, tw * tile))
    c = np.zeros_like(s)
    s[:H, :W] = small
    c[:H, :W] = 1
    return s.reshape(th, tile, tw, tile).sum((1, 3)) / c.reshape(th, tile, tw, tile).sum((1, 3))


def task(path, variant, step):
    img = load(path)
    if variant == "base":
        buf, rec = hybrid.encode_auto(img, step)
    else:
        sh = fade_share(img)
        masks = [hybrid.photo_mask(img, rep=r) for r in hybrid.PICK_REPS]
        extra = [m | (sh >= t) for m in masks[:1] for t in FADE_T]
        th, tw = sh.shape
        best = None
        for m in masks + extra + [np.ones((th, tw), bool), np.zeros((th, tw), bool)]:
            b, r = hybrid.encode(img, step, mask=m)
            j = ((r.astype(np.float64) - img) ** 2).sum() + hybrid.C_PICK * step * step * 8 * len(b)
            if best is None or j < best[0]:
                best = (j, b, r, int(m.sum()))
        _, buf, rec, _ = best
    return len(buf), psnr(rec, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    paths = [p for p in SHOTS if p.stem[-6:] in a.names]
    jobs = [(p, v, s) for p in paths for v in ("base", "fade") for s in STEPS]
    got = defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(task, *j): j for j in jobs}
        for f in as_completed(futs):
            p, v, s = futs[f]
            got[(p.stem[-6:], v)].append(f.result())
    out = {}
    for p in paths:
        n = p.stem[-6:]
        b, f = envelope(got[(n, "base")]), envelope(got[(n, "fade")])
        out[n] = dict(base=b, fade=f, fade_vs_base=bd_rate(b, f))
        print(f"{n}: fade masks vs current {out[n]['fade_vs_base']:+.2f}%")
    (ROOT / "results" / "fades.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
