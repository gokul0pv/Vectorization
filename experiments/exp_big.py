"""Time and memory of the GSH1 encoder on large pictures (default 3838 x 2070).

screens: the real screenshots (testimgs/real), repeated to fill the picture.
mixed:   the same, with every third place an open photo.
Each run is its own process, one at a time; run it when the machine is idle
(the instruction counts are steady either way).
Python's start-up is not in the seconds, but is in the memory.

python experiments/exp_big.py [--size 3838x2070] [--step 5] [--workers 1,4] [--reps 1] [--gsimg DIR]
--gsimg: the folder that holds another gsimg/ (an older copy), to compare with.
"""
import argparse
import ctypes
import glob
import hashlib
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import _root  # noqa: F401  (paths start at the repository)


def picture(kind, W, H):
    """Rows of pictures, 500 high, cut at the borders."""
    names = sorted(glob.glob("testimgs/real/*.png"))
    if kind == "mixed":
        photos = sorted(glob.glob("open_images/commons_*.jpg"))
        names = [photos[i // 3] if i % 3 == 2 else names[i % len(names)] for i in range(3 * len(names))]
    out, i = np.zeros((H, W, 3), np.uint8), 0
    for y in range(0, H, 500):
        x = 0
        while x < W:
            a = np.array(Image.open(names[i % len(names)]).convert("RGB"))[:500, :800]
            a = a[:H - y, :W - x]
            out[y:y + a.shape[0], x:x + a.shape[1]] = a
            x += a.shape[1]
            i += 1
    return out


def instructions():
    """10^9 instructions of this process so far (macOS only): steady when other programs run."""
    if sys.platform != "darwin":
        return float("nan")
    buf = (ctypes.c_uint64 * 64)()
    ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, buf)
    return buf[2 + 29] / 1e9   # rusage_info_v4: 16 bytes of uuid, then ri_instructions is field 29


def child(a):
    from gsimg import hybrid
    img = picture(a.child, *a.wh)
    i0, c0, t0 = instructions(), time.process_time(), time.perf_counter()
    buf, rec = hybrid.encode_auto(img, a.step, workers=int(a.workers))
    t1, c1, i1 = time.perf_counter(), time.process_time(), instructions()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 if sys.platform == "darwin" else 1024) / 2**20
    ok = bool((hybrid.decode(buf) == rec).all())
    print(json.dumps(dict(wall=t1 - t0, cpu=c1 - c0, ins=i1 - i0, peak=peak, dec=time.perf_counter() - t1, size=len(buf), ok=ok,
                          photo=buf[9], psnr=float(10 * np.log10(255**2 / max(1e-9, ((rec.astype(float) - img)**2).mean()))),
                          md5=hashlib.md5(buf).hexdigest()[:10])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="3838x2070")
    ap.add_argument("--step", type=float, default=5.0)
    ap.add_argument("--workers", default="1,4")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--kinds", default="screens,mixed")
    ap.add_argument("--gsimg")
    ap.add_argument("--child")
    a = ap.parse_args()
    a.wh = tuple(int(v) for v in a.size.split("x"))
    if a.gsimg:
        sys.path.insert(0, a.gsimg)
    if a.child:
        child(a)
        sys.exit()
    print(f"{a.size}, step {a.step:g}\n{'picture':8} workers  wall s   cpu s  10^9 ins  peak MB  decode s    bytes  PSNR  md5")
    for kind in a.kinds.split(","):
        for w in a.workers.split(","):
            for _ in range(a.reps):
                cmd = [sys.executable, __file__, "--child", kind, "--size", a.size, "--step", str(a.step), "--workers", w]
                r = subprocess.run(cmd + (["--gsimg", a.gsimg] if a.gsimg else []), capture_output=True, text=True)
                if r.returncode:
                    print(f"{kind:8} {w:>7}  failed ({r.returncode}): {r.stderr.strip()[-300:]}")
                    continue
                d = json.loads(r.stdout.splitlines()[-1])
                print(f"{kind:8} {w:>7} {d['wall']:7.1f} {d['cpu']:7.1f} {d['ins']:9.1f} {d['peak']:8.0f} {d['dec']:9.1f} {d['size']:8d} {d['psnr']:5.1f}  "
                      f"{d['md5']}{'' if d['ok'] else '  DECODE DIFFERS'}", flush=True)
