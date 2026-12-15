"""GSH1 vs AVIF on the user's own real screenshots (~/Pictures/Screenshots).
Pictures are private: only numbers are saved (results/shots_gsh1.json), never the images.
usage: python exp_shots.py"""
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from bench import ROOT, curve
from exp_auto import STEPS, psnr
from exp_gsp import gsp_curve
from exp_hybrid import bd_rate, envelope
from gsimg import hybrid

SHOTS = sorted(Path.home().joinpath("Pictures", "Screenshots").glob("Screenshot*.png"))


def one(path):
    im = Image.open(path).convert("RGB")
    img = np.asarray(im)
    mask = hybrid.photo_mask(img)
    gsh = []
    for s in STEPS:
        buf, rec = hybrid.encode_auto(img, s)
        assert np.array_equal(hybrid.decode(buf), rec), (path.name, s)
        gsh.append((len(buf), psnr(rec, img)))
    avif = envelope([(b, p) for b, p, _ in curve(im, "AVIF")])
    return path.stem[-6:], img.shape[:2], float(mask.mean()), envelope(gsh), gsp_curve(img), avif


def main():
    res = ROOT / "results" / "shots_gsh1.json"
    rows = json.loads(res.read_text()) if res.exists() else {}
    todo = sorted((p for p in SHOTS if p.stem[-6:] not in rows), key=lambda p: Image.open(p).size[0] * Image.open(p).size[1])
    f = lambda v: "   n/a " if v is None else f"{v:+6.1f}%"
    with ProcessPoolExecutor(min(5, os.cpu_count() or 1)) as ex:
        for fut in as_completed([ex.submit(one, p) for p in todo]):
            name, hw, frac, gsh, gsp, avif = fut.result()
            r = dict(size=hw, photo_tiles=frac, vs_avif=bd_rate(avif, gsh), gsp_vs_avif=bd_rate(avif, gsp), gsh=gsh)
            rows[name] = r
            res.write_text(json.dumps(rows, indent=1) + "\n")
            print(f"{name} {hw[1]}x{hw[0]} photo tiles {frac:4.0%} | GSH1 vs AVIF {f(r['vs_avif'])} (GSP {f(r['gsp_vs_avif'])})", flush=True)
    v = [r["vs_avif"] for r in rows.values() if r["vs_avif"] is not None]
    print(f"mean {np.mean(v):+.1f}% (smaller on {sum(x < 0 for x in v)}/{len(v)})")


if __name__ == "__main__":
    main()
