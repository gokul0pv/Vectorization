"""Estimate: an encoder-trained loop filter on GSRC output (no blob base).

After decoding (deblocking included), each channel of the YCoCg picture gets a
7x7 diamond filter whose 12 symmetric taps the encoder solves by least squares
against the original and sends (DC kept: taps act on x(p+o) + x(p-o) - 2 x(p)).
Pixels are classed by local activity and direction (computed from the decoded
picture, so the decoder can do the same); one filter per class; per 64x64 area
and channel an on/off flag. Side cost: 1 byte per tap (quantised to 1/128),
1 bit per flag.
Prints BD-rate of filtered vs plain GSRC and both vs AVIF (Kodak 6 + open 8).
usage: python experiments/exp_alf.py [classes: 1|act|actdir]"""
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

import _root  # noqa: F401
from bench import OUT, ROOT
from exp_hybrid import bd_rate, envelope
from gsimg import resid

KODAK = ("kodim02", "kodim05", "kodim09", "kodim13", "kodim20", "kodim23")
OPEN = ("commons_00", "commons_07", "commons_14", "commons_21", "commons_28", "nasa_05", "nasa_12", "nasa_19")
STEPS = (1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0)
OFFS = [(dy, dx) for dy in range(-3, 4) for dx in range(-3, 4)
        if abs(dy) + abs(dx) <= 3 and (dy > 0 or (dy == 0 and dx > 0))]   # 12 half-plane taps
QF = 128      # tap precision
CTU = 64


def _shift(x, dy, dx):
    p = np.pad(x, 3, mode="edge")
    H, W = x.shape
    return p[3 + dy:3 + dy + H, 3 + dx:3 + dx + W]


def feats(x, c=None):
    if c is None:
        return np.stack([_shift(x, dy, dx) + _shift(x, -dy, -dx) - 2 * x for dy, dx in OFFS], -1)
    return np.stack([np.clip(_shift(x, dy, dx) - x, -c, c) + np.clip(_shift(x, -dy, -dx) - x, -c, c) for dy, dx in OFFS], -1)


def classes(x, mode):
    if mode == "1":
        return np.zeros(x.shape, np.int32), 1
    gh = np.abs(2 * x - _shift(x, 0, 1) - _shift(x, 0, -1))
    gv = np.abs(2 * x - _shift(x, 1, 0) - _shift(x, -1, 0))
    k = np.ones((5, 5)) / 25
    import cv2
    sh, sv = cv2.filter2D(gh, -1, k), cv2.filter2D(gv, -1, k)
    a = sh + sv
    act = np.searchsorted(np.array([1, 2.5, 5, 10, 20]), a).astype(np.int32)   # 6 levels
    if mode == "act":
        return act, 6
    d = np.where(sh > 2 * sv, 1, np.where(sv > 2 * sh, 2, 0))
    return act * 3 + d, 18


WCH = (3.0, 2.0, 3.0)   # RGB squared error per unit YCoCg squared error, per channel
C_LAM = 0.12            # J = SSE (RGB) + C_LAM * step^2 * bits, as hybrid.C_PICK


def _alf_ch(x, tc, cl, nc, lam, wch, clip):
    """One channel: returns (correction, bits, J gain)."""
    F = feats(x, clip)
    y = np.zeros_like(x)
    bits = 0
    for c in range(nc):
        m = cl == c
        if m.sum() < 64:
            continue
        A, b = F[m], (tc - x)[m]
        w = np.linalg.lstsq(A.T @ A + 1e-3 * np.eye(len(OFFS)), A.T @ b, rcond=None)[0]
        wi = np.round(w * QF).astype(np.int64)
        d = A @ (wi / QF)
        tb = sum(_eg(v) for v in wi) if EG else 8 * len(OFFS)
        if wch * (((b ** 2).sum() - ((b - d) ** 2).sum())) > lam * tb:
            y[m] = d
            bits += tb + 1
        else:
            bits += 1
    e0 = (tc - x) ** 2
    e1 = (tc - x - y) ** 2
    H, W = x.shape
    gain = 0.0
    for yy in range(0, H, CTU):
        for xx in range(0, W, CTU):
            s = (slice(yy, yy + CTU), slice(xx, xx + CTU))
            g = wch * (e0[s].sum() - e1[s].sum())
            if g > lam:
                gain += g
            else:
                y[s] = 0
            bits += 1
    return y, bits, gain - lam * bits


EG = os.environ.get("ALF_EG", "1") == "1"      # tap bits = signed Exp-Golomb k=1 length
RGB = os.environ.get("ALF_RGB", "0") == "1"    # filter R, G, B instead of Y, Co, Cg


def _eg(v, k=1):
    u = 2 * abs(int(v)) - (v > 0)
    return 2 * int(u + (1 << k)).bit_length() - 1 - k


def alf(rec, img, mode, step):
    """Returns (filtered uint8 RGB, side bits)."""
    lam = C_LAM * step * step
    if RGB:
        r, t = np.moveaxis(rec.astype(np.float64), -1, 0).copy(), np.moveaxis(img.astype(np.float64), -1, 0)
    else:
        r, t = resid._ycc(rec.astype(np.float64)), resid._ycc(img.astype(np.float64))
    out = r.copy()
    bits = 0
    clips = (None, 1.0, 2.0, 4.0) if mode.endswith("+c") else (None,)
    mode = mode.removesuffix("+c")
    for ch in range(3):
        cl, nc = classes((r[0] + 2 * r[1] + r[2]) / 4 if RGB else r[0], mode)
        sc = step * (1.15 if ch and not RGB else 1.0)
        best = None
        for k in clips:
            y, b, g = _alf_ch(r[ch], t[ch], cl, nc, lam, 1.0 if RGB else WCH[ch], None if k is None else k * sc)
            if best is None or g > best[2]:
                best = (y, b, g)
        out[ch] += best[0]
        bits += best[1] + (2 if len(clips) > 1 else 0)
    o = np.moveaxis(out, 0, -1) if RGB else resid._rgb(out)
    return np.clip(np.round(o), 0, 255).astype(np.uint8), bits


def psnr(a, b):
    return 10 * math.log10(255 ** 2 / max(((a.astype(np.float64) - b) ** 2).mean(), 1e-12))


def one(args):
    name, mode = args
    p = ROOT / "kodak" / f"{name}.png"
    img = np.asarray(Image.open(p if p.exists() else OUT / f"{name}_orig.png").convert("RGB"))
    plain, filt = [], {m: [] for m in MODES}
    for s in STEPS:
        buf, rec = resid.encode(img, b"", s)
        plain.append((len(buf), psnr(rec, img)))
        for m in MODES:
            f, bits = alf(rec, img, m, s)
            filt[m].append((len(buf) + (bits + 7) // 8, psnr(f, img)))
    return name, envelope(plain), {m: envelope(v) for m, v in filt.items()}


MODES = tuple(os.environ.get("ALF_MODES", "act,act+c,actdir+c").split(","))


def main():
    cc = json.loads((OUT / "gsr2" / "curves.json").read_text())
    cc.update(json.loads((OUT / "gsr2" / "curves_open.json").read_text()))
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        done = list(ex.map(one, [(n, None) for n in KODAK + OPEN]))
    rows = {}
    for name, a, fb in done:
        avif = [tuple(x) for x in cc[name]["AVIF"]]
        rows[name] = [bd_rate(avif, a)] + [bd_rate(a, fb[m]) for m in MODES]
        print(f"{name:11s} plain vs AVIF {rows[name][0]:+6.1f}% | alf vs plain " +
              " ".join(f"{m}:{v:+6.2f}%" for m, v in zip(MODES, rows[name][1:])), flush=True)
    for label, names in (("Kodak 6", KODAK), ("open 8", OPEN)):
        m = np.mean([rows[n] for n in names], 0)
        print(f"{label}: plain vs AVIF {m[0]:+.1f}% | alf vs plain " + " ".join(f"{k}:{v:+.2f}%" for k, v in zip(MODES, m[1:])))


if __name__ == "__main__":
    main()
