"""GSP1 / GSP2 / GSP3: colour-index coder for screenshots and flat art (native/cpp/pal.hpp).

File:  b"GSP3" (or b"GSP2", b"GSP1") | uint16 H, W | float32 lam | arithmetic-coded pixels
Each pixel repeats a neighbour's colour (W, N, NE, NW, WW, NN), or takes a
colour seen before (index in order of first appearance), or is a new colour
(G, R-G, B-G as differences from the left pixel); every decision is mixed
from adaptive counters as in the GSR9+ coefficient coder. lam = 0 is
lossless; above it, the encoder picks per pixel the option (a neighbour's
colour, the nearest seen colour, the exact colour) with the least squared
RGB error + lam * bits under the live model (lam stored for information only).
GSP2 adds a match model: the colour that followed the last place with the
same 2-D neighbourhood is one more candidate and a context. GSP3 (the
default for lossless files; lossy files use GSP2) predicts a new colour by MED of W, N, NW per channel, or as a blend
A + alpha/16 (B - A) of two neighbour colours (pair and alpha coded), which
ever the model codes in fewer bits.
GSP4 / GSP5 (= GSP2 / GSP3 + uint8 near after the header): lossy files where a
new colour may instead be snapped to the grid of multiples of 2 near + 1 per
channel (one coded flag per new colour). The snapped colour depends only on
the original, so a colour that repeats keeps one id.
GSP6 / GSP7 (= GSP4 / GSP5 + a blend symbol, near byte always present): after
the neighbours, a pixel may take A + alpha/16 (B - A), alpha 1..15, of a pair
of the first 4 distinct candidate colours, with no residual (anti-aliased
edges over fades).
Needs the native coder (gsimg/ac_native.dll)."""
import ctypes
import struct

import numpy as np

from . import ac

MAGIC = None   # default: GSP3 lossless (lam 0), GSP2 lossy (GSP3 lossy is 2-4% bigger: open question)
VERSION = {b"GSP1": 1, b"GSP2": 2, b"GSP3": 3, b"GSP4": 2, b"GSP5": 3, b"GSP6": 2 | 16, b"GSP7": 3 | 16}
NEAR_MAGIC = {2: b"GSP4", 3: b"GSP5"}   # GSP2 / GSP3 + uint8 near after the header
BSYM_MAGIC = {2: b"GSP6", 3: b"GSP7"}   # GSP4 / GSP5 + blend symbol
HAS_NEAR = (b"GSP4", b"GSP5", b"GSP6", b"GSP7")
HEAD = struct.Struct("<4sHHf")
# lossy: lam times these on pixels 1..6 levels from the nearer of W / N, and on pixels further away
# (an error on a flat pixel is copied on by its neighbours, one on an edge is not)
FADE_LAM, EDGE_LAM = 3.0, 6.0

if ac.NATIVE:
    _v, _l = ctypes.c_void_p, ctypes.c_int64
    ac._lib.pal_put.restype = _l
    ac._lib.pal_put.argtypes = [_v, _l, _l, _v, _v, ctypes.c_double, ctypes.c_int, _v, _v, ctypes.c_int, ctypes.c_int]
    if not hasattr(ac._lib, "pal_put3"):
        raise ImportError("gsimg/ac_native.dll is older than gsimg/ac_native.cpp: build it again (see README, Run)")
    ac._lib.pal_put3.restype = _l
    ac._lib.pal_put3.argtypes = ac._lib.pal_put.argtypes + [ctypes.c_double, ctypes.c_double, _v, _v, ctypes.c_double]
    ac._lib.pal_get.restype = _l
    ac._lib.pal_get.argtypes = [_v, _l, _l, _v, _v, ctypes.c_int, _v, ctypes.c_int]


def encode(img, lam=0.0, magic=MAGIC, skip=None, cost=None, near=0, rare=0, bsym=False, fade=None, edge=None,
           stop=None):
    """img uint8 H x W x 3; skip: optional H x W bool, pixels left out (hybrid);
    cost: optional H x W float32 array, filled with the bits spent per pixel;
    near > 0: a new colour may be snapped to multiples of 2 near + 1 (GSP4 / GSP5),
    if it has at most rare pixels in the picture (rare 0: any);
    bsym: blend symbol (GSP6 / GSP7);
    fade, edge: factors on lam (default FADE_LAM, EDGE_LAM; 1 and 1 give the files of before 23 December).
    stop: optional (limit, own, k), the first two float64 arrays of one element: gives up and
    returns None once own + squared error + k * bytes passes limit (both may change meanwhile).
    Returns (bytes, the decoded picture; skipped pixels as given)."""
    magic = magic or (b"GSP3" if lam == 0 else b"GSP2")
    if bsym:
        magic = BSYM_MAGIC[VERSION[magic] & 15]
    elif near:
        magic = NEAR_MAGIC[VERSION[magic] & 15]
    rgb = np.ascontiguousarray(np.asarray(img, np.uint8)).copy()
    H, W, _ = rgb.shape
    ids = np.zeros((H, W), np.int32)
    enc = ac.Encoder()
    skip = _skip(skip, H, W)
    limit, own, k = stop or (None, None, 0.0)
    n = ac._lib.pal_put3(enc.h, H, W, rgb.ctypes.data, ids.ctypes.data, float(lam), VERSION[magic], _ptr(skip),
                         None if cost is None else cost.ctypes.data, int(near), int(rare),
                         float(FADE_LAM if fade is None else fade), float(EDGE_LAM if edge is None else edge),
                         _ptr(limit), _ptr(own), float(k))
    if n < 0:
        return None
    nb = bytes([near]) if magic in HAS_NEAR else b""
    return HEAD.pack(magic, H, W, float(lam)) + nb + enc.finish(), rgb


def _skip(skip, H, W):
    """skip as the native coder reads it. The caller keeps the array alive during the call."""
    return None if skip is None else np.ascontiguousarray(skip, np.uint8).reshape(H, W)


def _ptr(a):
    return None if a is None else a.ctypes.data


def decode(buf, skip=None):
    magic, H, W, _ = HEAD.unpack_from(buf)
    assert magic in VERSION, magic
    rgb = np.zeros((H, W, 3), np.uint8)
    ids = np.zeros((H, W), np.int32)
    near = buf[HEAD.size] if magic in HAS_NEAR else 0
    dec = ac.Decoder(bytes(buf[HEAD.size + (magic in HAS_NEAR):]))
    skip = _skip(skip, H, W)
    ac._lib.pal_get(dec.h, H, W, rgb.ctypes.data, ids.ctypes.data, VERSION[magic], _ptr(skip), near)
    return rgb
