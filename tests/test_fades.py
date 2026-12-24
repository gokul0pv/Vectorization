"""Lossy GSP spends its error where it does not spread: a higher lambda on fade
and edge pixels (pal.FADE_LAM, pal.EDGE_LAM; encoder only).
usage: python tests/test_fades.py"""
import math
from pathlib import Path

import numpy as np
from PIL import Image

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from exp_hybrid import bd_rate_lossy, envelope
from gsimg import hybrid, pal

ROOT = Path(__file__).resolve().parents[1]
load = lambda n: np.asarray(Image.open(ROOT / "testimgs" / f"{n}.png").convert("RGB"))
sse = lambda r, img: float(((r.astype(np.float64) - img) ** 2).sum())
hero, article, weather = load("fades/hero")[40:260, 30:500], load("real/web_article"), load("fades/weather")


def curve(img, **k):
    pts = []
    for lam in (0.12, 0.25, 0.5, 1.0, 2.0, 4.0):
        buf, rec = pal.encode(img, lam, **k)
        assert np.array_equal(pal.decode(buf), rec), lam
        pts.append((len(buf), 10 * math.log10(255 ** 2 * img.size / max(sse(rec, img), 1e-9))))
    return envelope(pts)


def test_smaller_at_equal_quality():
    for name, img in (("hero", hero), ("article", article[:250])):
        r = bd_rate_lossy(curve(img, fade=1, edge=1), curve(img))
        assert r < -4, f"{name} {r:+.1f}%"


def test_lossless_is_not_affected():
    a, b = pal.encode(hero[:60, :90], 0, fade=1, edge=1), pal.encode(hero[:60, :90], 0)
    assert a[0] == b[0] and np.array_equal(b[1], hero[:60, :90])


def test_search_is_not_beaten_outright_by_a_finer_flat_file():
    for name, img, step in (("weather", weather, 10.0), ("article", article, 28.0)):
        buf, rec = hybrid.encode_auto(img, step)
        none = np.zeros((-(-img.shape[0] // hybrid.TILE), -(-img.shape[1] // hybrid.TILE)), bool)
        for f in (0.5, 0.25):
            b, r = hybrid.encode(img, step, lam=hybrid.K_LAM * step * step * f, mask=none)
            assert not (len(b) < len(buf) and sse(r, img) < sse(rec, img)), \
                f"{name}, lambda x {f}: {len(b)} B, SSE {sse(r, img):.0f} against {len(buf)} B, {sse(rec, img):.0f}"


if __name__ == "__main__":
    failed = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("ok  ", name, flush=True)
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, e, flush=True)
    raise SystemExit(f"{failed} failed" if failed else print("fades ok"))
