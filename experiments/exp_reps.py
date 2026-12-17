"""Which photo-tile thresholds would help GSH1 on a screenshot: BD-rate vs AVIF
of encode_auto with wider PICK_REPS sets. Prints numbers only.
usage: python experiments/exp_reps.py <picture.png> [...]"""
import sys

import numpy as np
from PIL import Image

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from bench import curve
from exp_auto import STEPS, psnr
from exp_hybrid import bd_rate, envelope
from gsimg import hybrid

SETS = {"now (0.5,0.7)": (0.5, 0.7), "+0.8,0.9": (0.5, 0.7, 0.8, 0.9), "+0.8,0.9,0.95": (0.5, 0.7, 0.8, 0.9, 0.95)}


def main():
    for path in sys.argv[1:]:
        im = Image.open(path).convert("RGB")
        img = np.asarray(im)
        avif = envelope([(b, p) for b, p, _ in curve(im, "AVIF")])
        for r in (0.5, 0.7, 0.8, 0.9, 0.95):
            print(f"  rep {r}: photo tiles {hybrid.photo_mask(img, rep=r).mean():4.0%}")
        for name, reps in SETS.items():
            pts = []
            for s in STEPS:
                buf, rec = hybrid.encode_auto(img, s, reps=reps)
                pts.append((len(buf), psnr(rec, img)))
            print(f"{path[-10:]} {name:15s} vs AVIF {bd_rate(avif, envelope(pts)):+6.1f}%", flush=True)


if __name__ == "__main__":
    main()
