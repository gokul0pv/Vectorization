"""GSH1: screenshot with photos inside = GSP2 colour-index coder for the flat
parts + GSRC transform coder for the photo parts.

File:  b"GSH1" | uint16 H, W | uint8 tile | uint8 mask kind (0 none, 1 all, 2 bits) |
       [mask bits: ceil(H/tile) x ceil(W/tile), row-major, np.packbits] |
       uint32 GSP length | GSP file | GSR file
A set mask bit sends that tile to the transform coder: the GSR file codes the
picture with every other pixel replaced (mid-grey in 32x32 areas with no
photo tile, so their residual is zero and nearly free; inpainted in areas
that have one, so the tile edges stay smooth), and the GSP file skips those
tiles (they count as outside the picture). Either part may be empty.
Tiles go to the transform coder when under REP of their pixels exactly repeat
the left or upper pixel's colour (screenshot tiles: 0.75-1.0; photo tiles,
smooth or not: 0.0-0.3). A first rule, "at least 128 colours", sent smooth
photo areas to the colour-index coder (Kodak +41% vs AVIF).
"""
import functools
import struct
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import pal, resid

MAGIC = b"GSH1"
HEAD = struct.Struct("<4sHHBB")
TILE = 16
REP = 0.5      # photo tile: fewer of its pixels than this repeat W or N exactly
K_LAM = 0.0075 # GSP lambda = K_LAM * step^2, on flat pixels; pal.FADE_LAM / EDGE_LAM times that elsewhere (0.015 before those)


def photo_mask(img, tile=TILE, rep=REP):
    """(ceil(H/tile), ceil(W/tile)) bool: tiles where under rep of the pixels
    have exactly the colour of their left or upper neighbour."""
    H, W, _ = img.shape
    same = np.zeros((H, W), bool)
    same[:, 1:] = (img[:, 1:] == img[:, :-1]).all(2)
    same[1:] |= (img[1:] == img[:-1]).all(2)
    th, tw = -(-H // tile), -(-W // tile)
    s = np.zeros((th * tile, tw * tile))
    c = np.zeros((th * tile, tw * tile))
    s[:H, :W] = same
    c[:H, :W] = 1
    r = s.reshape(th, tile, tw, tile).sum((1, 3)) / c.reshape(th, tile, tw, tile).sum((1, 3))
    return r < rep


def _pixels(mask, tile, H, W):
    return np.repeat(np.repeat(mask, tile, 0), tile, 1)[:H, :W]


def _fill(img, skip):
    """The picture the transform coder sees: photo pixels kept, the rest grey,
    or inpainted inside 32x32 areas that hold photo pixels."""
    H, W, _ = img.shape
    out = np.where(skip[..., None], img, np.uint8(128))
    areas = np.maximum.reduceat(np.maximum.reduceat(skip, np.arange(0, H, 32), 0), np.arange(0, W, 32), 1)
    near = _pixels(areas, 32, H, W)
    hole = (near & ~skip).astype(np.uint8)
    if hole.any():
        out = cv2.inpaint(out, hole, 3, cv2.INPAINT_TELEA)
        out[~near] = 128
    return out


def _sse(a, b, mask=None):
    """Summed squared error of two uint8 pictures, over the pixels of mask (exact: whole numbers)."""
    return cv2.norm(a, b, cv2.NORM_L2SQR, None if mask is None else mask.astype(np.uint8))


def _photo_part(img, mask, tile, step, stop=None):
    """(GSR file, its picture) of the photo tiles; (b"", None) if there are none.
    stop: as in resid.encode; None if it was stopped."""
    if not mask.any():
        return b"", None
    return resid.encode(_fill(img, _pixels(mask, tile, *img.shape[:2])), b"", step, stop=stop)


def _flat_part(img, mask, tile, lam, near, bsym, stop=None):
    """(GSP file, its picture) of the other tiles; (b"", None) if there are none.
    stop: as in pal.encode; None if it was stopped."""
    if mask.all():
        return b"", None
    skip = _pixels(mask, tile, *img.shape[:2]) if mask.any() else None
    return pal.encode(img, lam, skip=skip, near=near, bsym=bsym, stop=stop)


def _join(img, mask, tile, photo, flat):
    """Both parts as one GSH1 file. Returns (bytes, the decoded picture)."""
    H, W, _ = img.shape
    (gsr, r_photo), (gsp, r_flat) = photo, flat
    skip = _pixels(mask, tile, H, W)
    rec = np.zeros_like(img)
    if r_photo is not None:
        np.copyto(rec, r_photo, where=skip[..., None])
    if r_flat is not None:
        np.copyto(rec, r_flat, where=~skip[..., None])
    kind = 0 if not mask.any() else 1 if mask.all() else 2
    bits = np.packbits(mask.ravel()).tobytes() if kind == 2 else b""
    return HEAD.pack(MAGIC, H, W, tile, kind) + bits + struct.pack("<I", len(gsp)) + gsp + gsr, rec


def encode(img, step=5.0, lam=None, mask=None, tile=TILE, near=0, bsym=False):
    """Returns (bytes, the decoded picture). lam defaults to K_LAM * step^2.
    near > 0: the colour-index part may snap new colours (GSP4, pal.encode);
    bsym: with the blend symbol (GSP6)."""
    img = np.ascontiguousarray(np.asarray(img, np.uint8))
    mask = photo_mask(img, tile) if mask is None else mask
    lam = K_LAM * step * step if lam is None else lam
    return _join(img, mask, tile, _photo_part(img, mask, tile, step), _flat_part(img, mask, tile, lam, near, bsym))


C_PICK = 0.12          # encode_auto: J = SSE (RGB, summed) + C_PICK * step^2 * bits
PICK_REPS = (0.5, 0.7)  # masks tried by encode_auto, besides all-photo and none
PICK_NEARS = (1, 2)     # then, on the best mask, GSP4 snapped new colours with these near
PICK_BSYM = True        # then GSP6 (blend symbol) with the best near, kept if J is lower
PICK_FINER = (0.5, 0.25)   # if photo tiles won: no photo tiles with lam times these, kept if J is lower and the file not bigger
BSYM_NO_GROW = True     # ... and the file is not bigger (a lower J at more bytes left the curve: mpl_heatmap +6%)


def encode_auto(img, step=5.0, c=C_PICK, reps=PICK_REPS, nears=PICK_NEARS, bsym=False, workers=1):
    """Tries the masks of PICK_REPS, all tiles to the transform coder and none,
    and keeps the file with the least SSE + c * step^2 * bits; then the same
    mask with each near of nears (if it has colour-index tiles). At a high lam
    the colour-index coder can break up fades and lose to photo tiles that are
    worse than its own finer file, so PICK_FINER is tried when photo tiles win.
    The photo part depends only on the mask, so it is coded once per mask. A
    part is given up once its score (photo part: its bytes), with that of the
    other part if known, passes the best file's: it could not win, so the result
    is the same. So all photo and none are coded first, the likelier one before
    the other, and of the masks between the part that is likelier to be stopped.
    workers > 1 codes the parts of the candidates in threads: same bytes, more
    memory (leave it at 1 inside a process pool, and for very large pictures)."""
    img = np.ascontiguousarray(np.asarray(img, np.uint8))
    lam = K_LAM * step * step
    th, tw = -(-img.shape[0] // TILE), -(-img.shape[1] // TILE)
    masks = [photo_mask(img, rep=r) for r in reps] + [np.ones((th, tw), bool), np.zeros((th, tw), bool)]
    masks = list({m.tobytes(): m for m in masks}.values())   # each once, first come first
    pool = ThreadPoolExecutor(workers) if workers > 1 else None

    def later(f, *a):
        """A function that returns f(*a), computed once: in the pool, or when first asked."""
        return pool.submit(f, *a).result if pool else functools.cache(lambda: f(*a))

    per_byte = c * step * step * 8
    limit = np.array([np.inf])   # the best score so far; running parts read it

    def score(part, m, own):
        """Sets own to what the finished part of the pixels m adds to the score (0 until then)."""
        if part is not None and part[1] is not None:
            own[0] = _sse(part[1], img, m) + per_byte * len(part[0])
        return part

    def photo_part(m, own, other):
        return score(_photo_part(img, m, TILE, step, (limit, other, per_byte)), _pixels(m, TILE, *img.shape[:2]), own)

    def flat_part(m, near, sym, f, own, other):
        return score(_flat_part(img, m, TILE, lam * f, near, sym, (limit, other, per_byte)),
                     ~_pixels(m, TILE, *img.shape[:2]), own)

    def flat(m, near, sym, other, f=1):
        """other: the score of the photo part."""
        return later(flat_part, m, near, sym, f, np.zeros(1), other)

    def finish(m, photo, part, photo_first=False):
        parts = [None, None]
        for j in (0, 1) if photo_first else (1, 0):
            parts[j] = (photo, part)[j]()
            if parts[j] is None:   # stopped: worse than the best
                return np.inf, None, None
        photo, part = parts
        buf, rec = _join(img, m, TILE, photo, part)
        return _sse(rec, img) + per_byte * len(buf), buf, rec

    try:
        likely = np.ones_like(masks[0]) if masks[0].mean() > 0.3 else np.zeros_like(masks[0])
        jobs = []
        for i in sorted(range(len(masks)), key=lambda i: ((masks[i] != likely).any(), 0 < masks[i].mean() < 1)):
            own, own_flat = np.zeros(1), np.zeros(1)   # the scores of the photo and of the flat part
            part = later(flat_part, masks[i], 0, bsym, 1, own_flat, own)
            jobs.append((i, own, later(photo_part, masks[i], own, own_flat), part))
        best = None
        for i, own, photo, part in jobs:
            cand = finish(masks[i], photo, part, photo_first=best is not None and mask.all())
            if best is None or (cand[0], i) < (best[0], bi):   # equal: the first of masks
                best, bi, mask, best_photo, best_own = cand, i, masks[i], photo, own
                limit[0] = best[0]
        fine = 1
        if mask.any():
            none = np.zeros_like(mask)
            for f, part in [(f, flat(none, 0, bsym, np.zeros(1), f)) for f in PICK_FINER]:
                cand = finish(none, lambda: (b"", None), part)
                if cand[0] < best[0] and len(cand[1]) <= len(best[1]):
                    best, mask, best_photo, best_own, fine = cand, none, lambda: (b"", None), np.zeros(1), f
                    limit[0] = best[0]
        if not mask.all():
            bk = 0
            for k, part in [(k, flat(mask, k, bsym, best_own, fine)) for k in nears]:
                cand = finish(mask, best_photo, part)
                if cand[0] < best[0]:
                    best, bk = cand, k
                    limit[0] = best[0]
            if PICK_BSYM and not bsym:   # then the blend symbol (GSP6) with the best near
                cand = finish(mask, best_photo, flat(mask, bk, True, best_own, fine))
                if cand[0] < best[0] and (not BSYM_NO_GROW or len(cand[1]) <= len(best[1])):
                    best = cand
        return best[1], best[2]
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


def decode(buf):
    magic, H, W, tile, kind = HEAD.unpack_from(buf)
    assert magic == MAGIC, magic
    th, tw = -(-H // tile), -(-W // tile)
    nb = (th * tw + 7) // 8 if kind == 2 else 0
    o = HEAD.size
    if kind == 2:
        mask = np.unpackbits(np.frombuffer(buf[o:o + nb], np.uint8))[:th * tw].reshape(th, tw).astype(bool)
    else:
        mask = np.full((th, tw), kind == 1)
    o += nb
    (n,) = struct.unpack_from("<I", buf, o)
    o += 4
    gsp, gsr = bytes(buf[o:o + n]), bytes(buf[o + n:])
    skip = _pixels(mask, tile, H, W)
    rec = np.zeros((H, W, 3), np.uint8)
    if gsr:
        rec[skip] = resid.decode(gsr)[skip]
    if gsp:
        rec[~skip] = pal.decode(gsp, skip=skip if mask.any() else None)[~skip]
    return rec
