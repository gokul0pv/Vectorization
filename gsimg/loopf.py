"""Loop filter for GSRD / GSRE (resid.py): an encoder-trained 7x7 diamond filter
on the decoded RGB picture. Integer only, so native/cpp/loopf.hpp gives the same
pixels.

Per pixel a class from local activity (luma r + 2g + b, second differences
summed over 5x5, 6 levels). Per channel: on/off; a clip index (no clip, 1, 2 or
4 quantiser steps); per class on/off and 12 taps (1/128) acting on
clip(x(p+o) - x(p)) + clip(x(p-o) - x(p)) (DC kept); per 64x64 area on/off.
The encoder solves the taps by least squares against the original and keeps
what lowers SSE + C_LAM * step^2 * bits.

Section bits (MSB first, padded to a byte), per channel: on; if on: clip (2),
class mask (6), the taps of each class on (signed Exp-Golomb k=1), area flags.
exp_alf.py: about -1.5% bytes (Kodak 6), -1.3% (open 8) vs GSRB/GSRC."""
import ctypes

import numpy as np

from . import ac

OFFS = [(dy, dx) for dy in range(-3, 4) for dx in range(-3, 4)
        if abs(dy) + abs(dx) <= 3 and (dy > 0 or (dy == 0 and dx > 0))]   # 12 taps, half plane
NT = len(OFFS)
NC = 6
EDGES = np.array([100, 250, 500, 1000, 2000], np.int64)   # activity (5x5 sum of |2L - L- - L+|, L = r+2g+b)
CLIPK = (0, 1, 2, 4)   # 0 = no clip
QS = 7                 # taps in 1/128
CTU = 64
C_LAM = 0.12           # as hybrid.C_PICK: J = SSE (RGB) + C_LAM * step^2 * bits
TAPMAX = 2047

if ac.NATIVE:
    if not hasattr(ac._lib, "loopf_sums"):
        raise ImportError("gsimg/ac_native.dll is older than gsimg/ac_native.cpp: build it again (see README, Run)")
    _v, _i, _l = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    for _name, _args in (("loopf_sums", [_v, _v, _v, _l, _l, _i, _i, _v, _v, _v]),
                         ("loopf_apply", [_v, _v, _v, _l, _l, _i, _i, _v, _v, _v])):
        _fn = getattr(ac._lib, _name)
        _fn.restype = None
        _fn.argtypes = _args


def _pad(x, r):
    return np.pad(x, r, mode="edge")


def classes(img):
    """img uint8 H x W x 3 -> class 0..5 per pixel."""
    L = img.astype(np.int64) @ np.array([1, 2, 1], np.int64)
    H, W = L.shape
    p = _pad(L, 1)
    g = np.abs(2 * L - p[1:-1, :-2] - p[1:-1, 2:]) + np.abs(2 * L - p[:-2, 1:-1] - p[2:, 1:-1])
    q = _pad(g, 2)
    a = np.zeros_like(g)
    for dy in range(5):
        for dx in range(5):
            a += q[dy:dy + H, dx:dx + W]
    return np.searchsorted(EDGES, a, side="left").astype(np.int64)


def clip_of(step, ci):
    s16 = int(float(np.float32(step)) * 16 + 0.5)
    k = CLIPK[ci]
    return 255 if k == 0 else max(1, (k * s16 + 8) >> 4)


def feats(x, c):
    """x (0..255) H x W -> int16 H x W x 12 clipped symmetric differences (at most +-510)."""
    H, W = x.shape
    x = x.astype(np.int16)
    p = _pad(x, 3)
    f = np.empty((H, W, NT), np.int16)
    for j, (dy, dx) in enumerate(OFFS):
        a = p[3 + dy:3 + dy + H, 3 + dx:3 + dx + W] - x
        b = p[3 - dy:3 - dy + H, 3 - dx:3 - dx + W] - x
        f[..., j] = np.clip(a, -c, c) + np.clip(b, -c, c)
    return f


def _filter(x, F, taps, cl):
    """x + ((F . taps[cl] + 64) >> 7) clipped to 0..255; taps NC x 12 (0 rows = off)."""
    d = np.einsum("hwj,hwj->hw", F, taps.astype(np.int32)[cl])   # at most 12 * 510 * 2047: fits int32
    return np.clip(x + ((d + (1 << (QS - 1))) >> QS), 0, 255)


# ---- bits ----
class _BitW:
    def __init__(self):
        self.b = []

    def put(self, v, n):
        self.b += [(v >> (n - 1 - i)) & 1 for i in range(n)]

    def eg(self, v, k=1):
        v = int(v)
        u = 2 * abs(v) - (v > 0) + (1 << k)
        n = u.bit_length()
        self.put(0, n - 1 - k)
        self.put(u, n)

    def bytes(self):
        b = self.b + [0] * (-len(self.b) % 8)
        return np.packbits(np.array(b, np.uint8)).tobytes() if b else b""


class _BitR:
    def __init__(self, buf):
        self.b = np.unpackbits(np.frombuffer(buf, np.uint8)).tolist()
        self.i = 0

    def get(self, n):
        v = 0
        for _ in range(n):
            if self.i >= len(self.b):
                raise ValueError("loop filter section too short")
            v = (v << 1) | self.b[self.i]
            self.i += 1
        return v

    def eg(self, k=1):
        z = 0
        while self.get(1) == 0:
            z += 1
            if z > 30:
                raise ValueError("bad Exp-Golomb code")
        n = z + k + 1
        u = (1 << (n - 1)) | self.get(n - 1)
        u -= 1 << k
        return (u + 1) // 2 if u & 1 else -(u // 2)


def eg_bits(v, k=1):
    v = int(v)
    u = 2 * abs(v) - (v > 0) + (1 << k)
    return 2 * u.bit_length() - 1 - k


# ---- encoder ----
def _sums(rec, img, cl, ch, c):
    """Per class: pixels (NC), sum of f f' (NC x 12 x 12) and of f (img - rec) (NC x 12),
    f = feats of channel ch; cl: uint8 classes."""
    n, G, r = np.zeros(NC, np.int64), np.zeros((NC, NT, NT), np.int64), np.zeros((NC, NT), np.int64)
    ac._lib.loopf_sums(rec.ctypes.data, img.ctypes.data, cl.ctypes.data, *cl.shape, ch, c, n.ctypes.data, G.ctypes.data,
                       r.ctypes.data)
    return n, G.astype(np.float64), r.astype(np.float64)   # whole numbers, so exact


def _apply(rec, img, cl, ch, c, taps):
    """(channel ch filtered as _filter does, the squared error saved per 64x64 area)."""
    H, W = cl.shape
    y, g = np.empty((H, W), np.uint8), np.zeros((-(-H // CTU), -(-W // CTU)), np.int64)
    taps = np.ascontiguousarray(taps, np.int32)
    ac._lib.loopf_apply(rec.ctypes.data, img.ctypes.data, cl.ctypes.data, H, W, ch, c, taps.ctypes.data, y.ctypes.data,
                        g.ctypes.data)
    return y, g


def _fit_channel(n, G, r, lam):
    """n, G, r: _sums. Returns (taps NC x 12 int64, bits of the taps + class mask)."""
    taps = np.zeros((NC, NT), np.int64)
    bits = NC
    for c in range(NC):
        if n[c] < 64:
            continue
        w = np.linalg.solve(G[c] + 1e-3 * np.eye(NT), r[c])
        wi = np.clip(np.round(w * (1 << QS)), -TAPMAX, TAPMAX).astype(np.int64)
        d = wi / (1 << QS)
        tb = sum(eg_bits(v) for v in wi)
        if 2 * d @ r[c] - d @ G[c] @ d > lam * tb:   # b.b - |b - A d|^2, the squared error saved
            taps[c] = wi
            bits += tb
    return taps, bits


def encode(rec, img, step):
    """rec decoded uint8 H x W x 3, img the original. Returns (section bytes, the
    filtered picture); b"" when no channel pays."""
    lam = C_LAM * float(step) * float(step)
    rec, img = np.ascontiguousarray(rec), np.ascontiguousarray(img)
    cl = classes(rec).astype(np.uint8)
    H, W = cl.shape
    th, tw = -(-H // CTU), -(-W // CTU)
    out = rec.copy()
    chosen = []
    for ch in range(3):
        best = (0.0, None)
        for ci in range(len(CLIPK)):
            c = clip_of(step, ci)
            taps, bits = _fit_channel(*_sums(rec, img, cl, ch, c), lam)
            if not taps.any():
                continue
            y, gs = _apply(rec, img, cl, ch, c, taps)
            flags = gs > lam
            j = float(gs[flags].sum()) - lam * (bits + 2 + th * tw)
            if j > best[0]:
                best = (j, (ci, taps, flags, y))
        chosen.append(best[1])
        if best[1] is not None:
            ci, taps, flags, y = best[1]
            on = np.repeat(np.repeat(flags, CTU, 0), CTU, 1)[:H, :W]
            out[..., ch][on] = y[on]
    if all(c is None for c in chosen):
        return b"", rec
    bw = _BitW()
    for c in chosen:
        bw.put(c is not None, 1)
        if c is None:
            continue
        ci, taps, flags, _ = c
        bw.put(ci, 2)
        for k in range(NC):
            bw.put(int(taps[k].any()), 1)
        for k in range(NC):
            if taps[k].any():
                for v in taps[k]:
                    bw.eg(int(v))
        for f in flags.ravel():
            bw.put(int(f), 1)
    return bw.bytes(), out


def decode(buf, rec, step):
    """Applies the section buf to rec (uint8 H x W x 3)."""
    if not buf:
        return rec
    br = _BitR(buf)
    cl = classes(rec)
    H, W = cl.shape
    th, tw = -(-H // CTU), -(-W // CTU)
    out = rec.copy()
    for ch in range(3):
        if not br.get(1):
            continue
        ci = br.get(2)
        mask = [br.get(1) for _ in range(NC)]
        taps = np.zeros((NC, NT), np.int64)
        for k in range(NC):
            if mask[k]:
                taps[k] = [br.eg() for _ in range(NT)]
        flags = np.array([br.get(1) for _ in range(th * tw)], bool).reshape(th, tw)
        x = rec[..., ch].astype(np.int64)
        y = _filter(x, feats(x, clip_of(step, ci)), taps, cl)
        on = np.repeat(np.repeat(flags, CTU, 0), CTU, 1)[:H, :W]
        out[..., ch] = np.where(on, y, x).astype(np.uint8)
    return out
