"""hybrid.encode_auto must give the same bytes however fast it runs: against a
plain loop over hybrid.encode (every candidate coded from scratch), with
threads, and its helpers against simple reference versions.
usage: python tests/test_encode_auto.py"""
from pathlib import Path

import numpy as np
from PIL import Image

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from gsimg import ac, hybrid, loopf, pal, resid, tree

ROOT = Path(__file__).resolve().parents[1]
dash = np.asarray(Image.open(ROOT / "testimgs" / "real" / "qt_dashboard.png").convert("RGB"))
ui = np.asarray(Image.open(ROOT / "testimgs" / "ui.png").convert("RGB"))
photo = np.asarray(Image.open(ROOT / "open_images" / "commons_07.jpg").convert("RGB"))[100:196, 100:230]
CASES = [("dashboard part", dash[37:290, 301:700], 5.0), ("ui part", ui[:160, :200], 1.6), ("photo", photo, 6.0),
         ("fade part", np.asarray(Image.open(ROOT / "testimgs" / "fades" / "weather.png").convert("RGB"))[:160, 20:340], 14.0)]


def plain_auto(img, step):
    """encode_auto's search, each candidate coded from scratch."""
    H, W, _ = img.shape
    shape = -(-H // hybrid.TILE), -(-W // hybrid.TILE)
    cost = lambda buf, rec: ((rec.astype(np.float64) - img) ** 2).sum() + hybrid.C_PICK * step * step * 8 * len(buf)
    best = None
    for m in [hybrid.photo_mask(img, rep=r) for r in hybrid.PICK_REPS] + [np.ones(shape, bool), np.zeros(shape, bool)]:
        buf, rec = hybrid.encode(img, step, mask=m)
        if best is None or cost(buf, rec) < best[0]:
            best = cost(buf, rec), buf, rec, m
    m, near, lam, none = best[3], 0, hybrid.K_LAM * step * step, np.zeros(shape, bool)
    if m.any():
        for f in hybrid.PICK_FINER:
            buf, rec = hybrid.encode(img, step, mask=none, lam=hybrid.K_LAM * step * step * f)
            if cost(buf, rec) < best[0] and len(buf) <= len(best[1]):
                best, m, lam = (cost(buf, rec), buf, rec, none), none, hybrid.K_LAM * step * step * f
    if not m.all():
        for k in hybrid.PICK_NEARS:
            buf, rec = hybrid.encode(img, step, mask=m, near=k, lam=lam)
            if cost(buf, rec) < best[0]:
                best, near = (cost(buf, rec), buf, rec, m), k
        buf, rec = hybrid.encode(img, step, mask=m, near=near, bsym=True, lam=lam)
        if cost(buf, rec) < best[0] and len(buf) <= len(best[1]):
            best = cost(buf, rec), buf, rec, m
    return best[1], best[2]


def test_same_bytes_as_plain_search():
    for name, img, step in CASES:
        want, got = plain_auto(img, step), hybrid.encode_auto(img, step)
        assert got[0] == want[0] and np.array_equal(got[1], want[1]), name


def test_photo_part_coded_once_per_mask():
    seen, real = [], resid.encode

    def spy(img, *a, **k):
        seen.append(np.asarray(img).tobytes())
        return real(img, *a, **k)

    resid.encode = spy
    try:
        hybrid.encode_auto(CASES[0][1], 5.0)
    finally:
        resid.encode = real
    assert len(seen) == len(set(seen)), f"{len(seen)} photo codings of {len(set(seen))} different pictures"


def test_hopeless_flat_part_is_stopped_early():
    """A photo coded as colour indexes loses to photo tiles after a few rows."""
    got, real = [], pal.encode

    def spy(img, *a, **k):
        got.append(real(img, *a, **k))
        return got[-1]

    pal.encode = spy
    try:
        hybrid.encode_auto(photo, 6.0)
    finally:
        pal.encode = real
    assert any(g is None for g in got), "every flat part was coded to its end"


def test_stop_only_when_the_score_is_passed():
    img = dash[37:137, 301:460]
    k = 24.0
    buf, rec = pal.encode(img, 0.2)
    score = float(((rec.astype(np.float64) - img) ** 2).sum()) + k * len(buf)
    for own in (0.0, 1000.0):
        same = pal.encode(img, 0.2, stop=(np.array([score + own]), np.array([own]), k))
        assert same is not None and same[0] == buf and np.array_equal(same[1], rec)
        assert pal.encode(img, 0.2, stop=(np.array([score / 2 + own]), np.array([own]), k)) is None


def test_photo_part_stops_only_when_its_bytes_pass():
    k = 24.0
    buf, rec = resid.encode(photo, b"", 6.0)
    same = resid.encode(photo, b"", 6.0, stop=(np.array([k * len(buf)]), np.zeros(1), k))
    assert same[0] == buf and np.array_equal(same[1], rec)
    for limit, own in ((k * len(buf) / 2, 0.0), (k * len(buf), k * len(buf) / 2)):
        assert resid.encode(photo, b"", 6.0, stop=(np.array([limit]), np.array([own]), k)) is None


def test_top_of_the_picture_is_coded_as_in_the_whole():
    """resid._partitions relies on it: the same partition and the same levels, channel by channel."""
    img = resid._pad(np.asarray(Image.open(ROOT / "open_images" / "commons_07.jpg").convert("RGB"))[:320, :256], 32)
    res, steps, h = resid._ycc(img.astype(np.float64) - 128), resid._steps(6.0, 1.15), 96
    whole = tree.choose_each(res, steps, resid.DEADZONE, (False, True), tree.SIZES4)
    top = tree.choose_each(res[:, :h], steps, resid.DEADZONE, (False, True), tree.SIZES4)
    for dc, a, b in zip((False, True), whole, top):
        assert np.array_equal(a[:h // 4], b), dc
        ea, eb = ac.Encoder(), ac.Encoder()
        qa = resid._tree_put(ea, res, a, steps, None, dc, 4, None)
        qb = resid._tree_put(eb, res[:, :h], b, steps, None, dc, 4, None)
        assert all(np.array_equal(x[:len(y)], y) for x, y in zip(qa, qb)), dc
        assert len(ea.finish()) > len(eb.finish())


def test_early_stops_do_not_change_the_file():
    """The search with every part coded to its end must pick the same file."""
    stopped, real = [0, 0], (pal.encode, resid.encode)
    for name, img, step in CASES:
        want = hybrid.encode_auto(img, step)

        def count(j):
            def f(*a, **k):
                r = real[j](*a, **k)
                stopped[j] += r is None
                return r
            return f

        def full(j):
            return lambda *a, **k: real[j](*a, **{**k, "stop": None})

        try:
            pal.encode, resid.encode = count(0), count(1)
            hybrid.encode_auto(img, step)
            pal.encode, resid.encode = full(0), full(1)
            got = hybrid.encode_auto(img, step)
        finally:
            pal.encode, resid.encode = real
        assert got[0] == want[0] and np.array_equal(got[1], want[1]), (name, step)
    assert min(stopped) > 0, f"nothing was stopped (flat, photo): {stopped}"


def test_fit_gain_from_sums_is_the_error_it_saves():
    """loopf's fit works on sums of products; the taps must be those of the plain fit."""
    rng = np.random.default_rng(2)
    x = photo[..., 1].astype(np.int64)
    t = np.clip(x + rng.integers(-6, 7, x.shape), 0, 255)
    cl = loopf.classes(photo)
    rec, img = np.ascontiguousarray(photo), np.repeat(t[..., None], 3, 2).astype(np.uint8)
    for c in (6, 255):
        F = loopf.feats(x, c)
        for lam in (0.5, 40.0):
            want, bits = np.zeros((loopf.NC, loopf.NT), np.int64), loopf.NC
            for k in range(loopf.NC):
                A, b = F[cl == k].astype(np.float64), (t - x)[cl == k].astype(np.float64)
                if len(b) < 64:
                    continue
                w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(loopf.NT), A.T @ b)
                w = np.clip(np.round(w * 128), -loopf.TAPMAX, loopf.TAPMAX).astype(np.int64)
                n = sum(loopf.eg_bits(v) for v in w)
                if (b ** 2).sum() - ((b - A @ (w / 128)) ** 2).sum() > lam * n:
                    want[k], bits = w, bits + n
            got = loopf._fit_channel(*loopf._sums(rec, img, cl.astype(np.uint8), 1, c), lam)
            assert np.array_equal(got[0], want) and got[1] == bits, (c, lam)


def test_native_loop_filter_is_the_numpy_one():
    """Sums over more than 8192 pixels of a class with the largest differences, odd sizes, all clips."""
    rng = np.random.default_rng(3)
    noise = (rng.integers(0, 2, (131, 197, 3)) * 255).astype(np.uint8)
    for rec, img in ((photo[:70, :129], photo[1:71, 1:130]), (noise, 255 - noise), (noise[:2, :3], noise[1:3, 1:4])):
        rec, img = np.ascontiguousarray(rec), np.ascontiguousarray(img)
        cl = loopf.classes(rec)
        for ch in range(3):
            x, t = rec[..., ch].astype(np.int64), img[..., ch].astype(np.int64)
            for c in (3, 24, 255):
                F = loopf.feats(x, c)
                n, G, r = loopf._sums(rec, img, cl.astype(np.uint8), ch, c)
                for k in range(loopf.NC):
                    A, b = F[cl == k].astype(np.int64), (t - x)[cl == k]
                    assert n[k] == len(b) and np.array_equal(G[k], A.T @ A) and np.array_equal(r[k], A.T @ b), (ch, c, k)
                taps = rng.integers(-2047, 2048, (loopf.NC, loopf.NT)) // rng.choice([1, 16, 200])
                y, g = loopf._apply(rec, img, cl.astype(np.uint8), ch, c, taps)
                want = loopf._filter(x, F, taps, cl)
                e = (t - x) ** 2 - (t - want) ** 2
                assert np.array_equal(y, want), (ch, c)
                for i, j in np.ndindex(g.shape):
                    assert g[i, j] == e[i * 64:i * 64 + 64, j * 64:j * 64 + 64].sum(), (ch, c, i, j)


def test_threads_give_same_bytes():
    for name, img, step in CASES:
        one, four = hybrid.encode_auto(img, step), hybrid.encode_auto(img, step, workers=4)
        assert one[0] == four[0] and np.array_equal(one[1], four[1]), name


def _residual():
    """A photo with an empty part (blocks of zeros have a path of their own)."""
    img = np.asarray(Image.open(ROOT / "open_images" / "commons_07.jpg").convert("RGB"))[:320, :416]
    res = resid._ycc(img.astype(np.float64) - 128)
    res[:, 40:200, 30:300] = 0
    return res


def test_native_partition_cost_is_the_numpy_one():
    """Strip by strip, with both DC modes; a step of 0.1 gives escapes."""
    x = _residual()[0]
    for step in (0.1, 5.0, 14.0):
        for n in tree.SIZES4:
            cost, states = tree._Cost(n, x.shape[1], (False, True)), ({}, {})
            for y in range(0, len(x), 128):
                part = np.ascontiguousarray(x[y:y + 128])
                e, bits = cost.strip(part, step, resid.DEADZONE)
                c = tree.blocks(part, n)
                q = np.sign(c) * np.floor(np.abs(c) / step + 0.5 - resid.DEADZONE)
                assert np.allclose(e.ravel(), ((c - q * step) ** 2).sum(1), rtol=1e-9, atol=1e-9), (step, n, y)
                for dc in (False, True):
                    want = tree._est_bits(q.astype(np.int64), n, x.shape[1] // n, dc, states[dc])
                    assert np.allclose(bits[int(dc)].ravel(), want, rtol=1e-9, atol=1e-9), (step, n, y, dc)


def test_native_transforms_and_picture_are_the_numpy_ones():
    res = _residual()
    H, W = res.shape[1:]
    base = np.random.default_rng(4).integers(0, 256, (H, W, 3), np.uint8)
    for step in (0.7, 5.0, 14.0):
        steps = resid._steps(step, 1.15)
        size = tree.choose(res, steps, resid.DEADZONE, True, tree.SIZES4)
        lv = tree.leaves(size, 4)
        assert {n for _, _, n in lv} == set(tree.SIZES4), step
        slow = [tree.gather(res[ch], lv, 4) for ch in range(3)]
        for ch in range(3):
            # on a Mac the very same doubles; other BLAS libraries may round the last bit differently
            assert np.allclose(tree.coefs(res[ch], size, 4), slow[ch], rtol=0, atol=1e-9), (step, ch)
        qs = [np.round(slow[ch] / steps[ch]).astype(np.int64) for ch in range(3)]
        want = resid._reconstruct_tree(base, qs, steps, lv, H, W, 4)
        assert np.array_equal(resid._picture(base, qs, steps, size, 4), want), step


def test_est_bits_is_the_adaptive_code_length():
    rng = np.random.default_rng(0)
    for n, bw in ((4, 8), (8, 4), (16, 2)):
        q = np.round(rng.laplace(0, 1.5, (bw * 6, n * n))).astype(np.int64)
        q[3, 0], q[5, 1] = 40, -200   # escapes
        for dc in (False, True):
            m = np.abs(tree._med_dc(q, bw) if dc else q)
            band, seen, total = tree.T[n][3], {}, {}
            want = np.zeros(len(m))
            for b in range(len(m)):
                nz = 0
                for i in range(n * n):
                    v = int(m[b, i])
                    lu = (int(m[b - 1, i]) if b % bw else 0) + (int(m[b - bw, i]) if b >= bw else 0)
                    c, s = (int(band[i]), min(nz, 2), min(lu, 2)), min(v, 15)
                    want[b] -= np.log2((1 + tree.INC * seen.get((c, s), 0)) / (16 + tree.INC * total.get(c, 0)))
                    seen[c, s], total[c] = seen.get((c, s), 0) + 1, total.get(c, 0) + 1
                    want[b] += (2 * np.floor(np.log2(v - 14)) + 1 if v >= 15 else 0) + (v > 0)
                    nz += v > 0
            assert np.allclose(tree._est_bits(q, n, bw, dc), want, rtol=1e-12, atol=0), (n, dc)


def test_loop_filter_round_trip_on_partial_areas():
    rng = np.random.default_rng(1)
    img = photo[:70, :129]   # not a multiple of the 64-pixel areas
    rec = np.clip(img + rng.integers(-9, 10, img.shape), 0, 255).astype(np.uint8)
    sec, out = loopf.encode(rec, img, 6.0)
    assert sec and np.array_equal(loopf.decode(sec, rec, 6.0), out)
    assert ((out.astype(int) - img) ** 2).sum() < ((rec.astype(int) - img) ** 2).sum()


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
    raise SystemExit(f"{failed} failed" if failed else print("encode_auto ok"))
