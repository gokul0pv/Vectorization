"""GSH1 with GSP4 snapped new colours (hybrid.encode_auto nears=(1, 2)) against
the same encoder without them (nears=()), per step, on the exp_auto pictures
and on own screenshots (names = last 6 chars; private: numbers only).
Prints BD-rate near vs none, and the new GSH1 vs AVIF from the saved AVIF
curves (results/auto_gsh1.json has none, so vs AVIF = old vs_avif composed).
usage: python experiments/exp_near_gsh.py [--workers N] [--no-test] [shot names ...]"""
import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from bench import ROOT
from exp_auto import PICS, STEPS, psnr
from exp_hybrid import bd_rate_lossy, envelope, lossless_change
from exp_shots import SHOTS
from gsimg import hybrid


def task(path, step, nears):
    img = np.asarray(Image.open(path).convert("RGB"))
    t = time.perf_counter()
    buf, rec = hybrid.encode_auto(img, step, nears=nears)
    dt = time.perf_counter() - t
    assert np.array_equal(hybrid.decode(buf), rec), (path.name, step)
    th, tw = -(-img.shape[0] // buf[8]), -(-img.shape[1] // buf[8])
    o = 10 + ((th * tw + 7) // 8 if buf[9] == 2 else 0)
    return len(buf), psnr(rec, img), dt, buf[o + 4:o + 8]   # GSP magic ("" if no GSP part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("shots", nargs="*")
    a = ap.parse_args()
    pics = [] if a.no_test else [(k, n, p) for k, n, p in PICS]
    pics += [("shot", p.stem[-6:], p) for p in SHOTS if p.stem[-6:] in a.shots]
    jobs = [(n, p, s, v) for _, n, p in pics for s in STEPS for v in ((), hybrid.PICK_NEARS)]
    area = {n: np.prod(Image.open(p).size) for _, n, p in pics}
    jobs.sort(key=lambda j: -area[j[0]] / j[2])
    got = defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(task, p, s, v): (n, s, v) for n, p, s, v in jobs}
        for f in as_completed(futs):
            n, s, v = futs[f]
            got[(n, bool(v))].append((s,) + f.result())
    old = {**json.loads((ROOT / "results" / "auto_gsh1.json").read_text()),
           **json.loads((ROOT / "results" / "shots_gsh1.json").read_text())}
    res = {}
    for kind, n, _ in pics:
        b0 = envelope([(b, q) for _, b, q, _, _ in got[(n, False)]])
        b1 = envelope([(b, q) for _, b, q, _, _ in got[(n, True)]])
        used = sum(m in (b"GSP4", b"GSP5") for *_, m in got[(n, True)])
        t0 = sum(x[3] for x in got[(n, False)])
        t1 = sum(x[3] for x in got[(n, True)])
        r = bd_rate_lossy(b0, b1)   # lossy points only; lossless size apart
        ll = lossless_change(b0, b1)
        va = old.get(n, {}).get("vs_avif")
        new_va = None if va is None or r is None else 100 * ((1 + va / 100) * (1 + r / 100) - 1)
        res[n] = dict(kind=kind, near_vs_none=r, lossless=ll, steps_with_near=used, time=[t0, t1], vs_avif_old=va, vs_avif_new=new_va,
                      none=b0, near=b1)
        f = lambda v: "   n/a " if v is None else f"{v:+6.2f}%"
        print(f"{kind:5s} {n:17s} near vs none {f(r)} ({used}/{len(STEPS)} steps use it) | vs AVIF {f(va)} -> {f(new_va)} | "
              f"lossless {f(ll)} | time x{t1 / t0:.2f}", flush=True)
    for kind in dict.fromkeys(k for k, _, _ in pics):
        v = [r["near_vs_none"] for r in res.values() if r["kind"] == kind and r["near_vs_none"] is not None]
        print(f"{kind}: mean {np.mean(v):+.2f}% (better on {sum(x < 0 for x in v)}/{len(v)})")
    (ROOT / "results" / ("near_gsh_shots.json" if a.no_test else "near_gsh.json")).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
