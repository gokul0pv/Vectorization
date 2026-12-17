"""GSH1 with the GSP6 blend symbol (hybrid.encode_auto bsym=True) against the
same encoder without it (PICK_BSYM: tried as one more candidate on the chosen mask), per step, on the exp_auto pictures and on own
screenshots (names = last 6 chars; private: numbers only). Both use the
current PICK_NEARS. vs AVIF composes with the saved near_gsh*.json numbers.
usage: python experiments/exp_bsym_gsh.py [--workers N] [--no-test] [--out NAME] [shot names ...]"""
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


def task(path, step, bsym):
    img = np.asarray(Image.open(path).convert("RGB"))
    t = time.perf_counter()
    hybrid.PICK_BSYM = bsym   # per task: workers keep module globals
    buf, rec = hybrid.encode_auto(img, step)
    dt = time.perf_counter() - t
    assert np.array_equal(hybrid.decode(buf), rec), (path.name, step)
    th, tw = -(-img.shape[0] // buf[8]), -(-img.shape[1] // buf[8])
    o = 10 + ((th * tw + 7) // 8 if buf[9] == 2 else 0)
    return len(buf), psnr(rec, img), dt, buf[o + 4:o + 8]   # GSP magic ("" if no GSP part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("shots", nargs="*")
    a = ap.parse_args()
    pics = [] if a.no_test else [(k, n, p) for k, n, p in PICS]
    pics += [("shot", p.stem[-6:], p) for p in SHOTS if p.stem[-6:] in a.shots]
    jobs = [(n, p, s, v) for _, n, p in pics for s in STEPS for v in (False, True)]
    area = {n: np.prod(Image.open(p).size) for _, n, p in pics}
    jobs.sort(key=lambda j: -area[j[0]] / j[2])
    got = defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(task, p, s, v): (n, s, v) for n, p, s, v in jobs}
        for f in as_completed(futs):
            n, s, v = futs[f]
            got[(n, bool(v))].append((s,) + f.result())
    old = {**json.loads((ROOT / "results" / "near_gsh.json").read_text()),
           **json.loads((ROOT / "results" / "near_gsh_shots.json").read_text())}
    res = {}
    for kind, n, _ in pics:
        b0 = envelope([(b, q) for _, b, q, _, _ in got[(n, False)]])
        b1 = envelope([(b, q) for _, b, q, _, _ in got[(n, True)]])
        used = sum(m in (b"GSP6", b"GSP7") for *_, m in got[(n, True)])   # steps that kept GSP6
        t0 = sum(x[3] for x in got[(n, False)])
        t1 = sum(x[3] for x in got[(n, True)])
        r = bd_rate_lossy(b0, b1)   # lossy points only; lossless size apart
        ll = lossless_change(b0, b1)
        va = old.get(n, {}).get("vs_avif_new")
        new_va = None if va is None or r is None else 100 * ((1 + va / 100) * (1 + r / 100) - 1)
        res[n] = dict(kind=kind, bsym_vs_none=r, lossless=ll, steps_with_gsp=used, time=[t0, t1], vs_avif_old=va, vs_avif_new=new_va,
                      none=b0, bsym=b1)
        f = lambda v: "   n/a " if v is None else f"{v:+6.2f}%"
        print(f"{kind:5s} {n:17s} bsym vs none {f(r)} ({used}/{len(STEPS)} steps keep GSP6) | vs AVIF {f(va)} -> {f(new_va)} | "
              f"lossless {f(ll)} | time x{t1 / t0:.2f}", flush=True)
    for kind in dict.fromkeys(k for k, _, _ in pics):
        v = [r["bsym_vs_none"] for r in res.values() if r["kind"] == kind and r["bsym_vs_none"] is not None]
        print(f"{kind}: mean {np.mean(v):+.2f}% (better on {sum(x < 0 for x in v)}/{len(v)})")
    (ROOT / "results" / (a.out or ("bsym_gsh_shots.json" if a.no_test else "bsym_gsh.json"))).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
