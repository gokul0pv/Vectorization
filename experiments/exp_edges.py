"""Where GSP spends its bits on anti-aliased edges over fades (own screenshots,
numbers only). Each colour-index pixel is put in a kind (repeat of a neighbour,
seen colour index, new colour) and a class (from the original: same as W or N,
fade 1-6 levels, edge > 6), and the bits are summed per kind x class.
For seen and new edge pixels it also asks how near the colour is to a blend of
two neighbour colours (the GSP3 blend model) and to the blend of a neighbour
colour with the background predicted from the fade (planar W + N - NW).
usage: python experiments/exp_edges.py [--step S ...] name ..."""
import argparse

import numpy as np

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from exp_shots import SHOTS, load
from gsimg import hybrid, pal

NB = ((0, -1), (-1, 0), (-1, 1), (-1, -1), (0, -2), (-2, 0))


def shift(a, dy, dx, fill=-1):
    out = np.full_like(a, fill)
    H, W = a.shape[:2]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = a[ys, xs]
    return out


def analyse(img, step, rep=0.5):
    H, W, _ = img.shape
    mask = hybrid.photo_mask(img, rep=rep)
    skip = hybrid._pixels(mask, hybrid.TILE, H, W)
    lam = hybrid.K_LAM * step * step
    cost = np.zeros((H, W), np.float32)
    _, rec = pal.encode(img, lam, skip=skip if mask.any() else None, cost=cost)
    code = (rec[..., 0].astype(np.int64) << 16) | (rec[..., 1].astype(np.int64) << 8) | rec[..., 2]
    code[skip] = -1
    # kind: 0 neighbour repeat, 1 seen, 2 new
    rep_ = np.zeros((H, W), bool)
    for dy, dx in NB:
        s = shift(code, -dy, -dx)   # value of the neighbour at (y+dy, x+dx)
        rep_ |= (s == code) & (s >= 0)
    flat = code.ravel()
    first = np.full(flat.shape, False)
    _, idx = np.unique(flat, return_index=True)
    first[idx] = True
    first = first.reshape(H, W)
    kind = np.where(rep_, 0, np.where(first, 2, 1))
    # (the match-model candidate is not modelled: a few "seen" pixels are really repeats)
    a = img.astype(np.int16)
    dW = np.full((H, W), 999, np.int16)
    dW[:, 1:] = np.abs(a[:, 1:] - a[:, :-1]).max(2)
    dN = np.full((H, W), 999, np.int16)
    dN[1:] = np.abs(a[1:] - a[:-1]).max(2)
    d = np.minimum(dW, dN)
    cls = np.where(d == 0, 0, np.where(d <= 6, 1, 2))
    keep = ~skip
    tot = cost[keep].sum()
    print(f"  step {step}: {keep.mean()*100:.0f}% px colour-index, {tot/8/1024:.1f} KB, {len(idx)-(1 if skip.any() else 0)} colours")
    names = ("same", "fade", "edge")
    for k, kn in enumerate(("repeat", "seen", "new")):
        row = []
        for c in range(3):
            sel = keep & (kind == k) & (cls == c)
            row.append(f"{names[c]} {sel.sum()/keep.sum()*100:5.2f}% px {cost[sel].sum()/tot*100:5.1f}% bits ({cost[sel].mean() if sel.any() else 0:5.1f} b/px)")
        print(f"   {kn:6s} " + " | ".join(row))
    # edge pixels coded as seen/new: error of the best blend of two neighbour colours,
    # and of the best blend of a neighbour colour with a planar background
    r = rec.astype(np.int32)
    o = img.astype(np.int32)
    nbs = [shift(r, -dy, -dx, -999) for dy, dx in NB]
    sel = keep & (cls == 2) & (kind > 0)
    ys, xs = np.nonzero(sel)
    P = o[ys, xs]
    al = np.arange(17)[:, None, None] / 16
    best2 = np.full(len(ys), 1e9)
    for u in range(4):
        for v in range(u + 1, 4):
            A, B = nbs[u][ys, xs], nbs[v][ys, xs]
            ok = (A[:, 0] > -999) & (B[:, 0] > -999)
            q = A[None] * (1 - al) + B[None] * al
            e = np.abs(q - P[None]).sum(2).min(0)
            best2 = np.where(ok, np.minimum(best2, e), best2)
    Wc, Nc, NWc = nbs[0][ys, xs], nbs[1][ys, xs], nbs[3][ys, xs]
    ok = (Wc[:, 0] > -999) & (Nc[:, 0] > -999) & (NWc[:, 0] > -999)
    bg = np.clip(Wc + Nc - NWc, 0, 255)
    bestp = np.full(len(ys), 1e9)
    for u in range(6):
        F = nbs[u][ys, xs]
        okf = ok & (F[:, 0] > -999)
        q = bg[None] * (1 - al) + F[None] * al
        e = np.abs(q - P[None]).sum(2).min(0)
        bestp = np.where(okf, np.minimum(bestp, e), bestp)
    med = np.abs(np.clip(Wc + Nc - NWc, 0, 255) - P).sum(1)
    for nm, e in (("2-neighbour blend", best2), ("planar-bg blend", bestp), ("planar alone", np.where(ok, med, 1e9))):
        e = e[e < 1e8]
        print(f"   edge seen/new, L1 error of {nm:17s}: median {np.median(e):5.1f}, <=3: {np.mean(e<=3)*100:4.1f}%, <=8: {np.mean(e<=8)*100:4.1f}%")
    # RD estimate: every seen/new pixel may instead take (A) the per-channel MED colour
    # of W, N, NW for bA bits or (B) the best blend of two of the first 4 distinct
    # neighbour colours (17 alphas) for bB bits, no residual. Neighbours are the
    # current decoded ones (later contexts are not re-simulated).
    sel = keep & (kind > 0)
    ys, xs = np.nonzero(sel)
    P = o[ys, xs].astype(np.float64)
    cur = ((r[ys, xs] - o[ys, xs]) ** 2).sum(1) + lam * cost[ys, xs]
    Wc, Nc, NWc = (nbs[k][ys, xs] for k in (0, 1, 3))
    ok = (Wc[:, 0] > -999) & (Nc[:, 0] > -999) & (NWc[:, 0] > -999)
    mx, mn = np.maximum(Wc, Nc), np.minimum(Wc, Nc)
    medc = np.where(NWc >= mx, mn, np.where(NWc <= mn, mx, Wc + Nc - NWc))
    eA = np.where(ok, ((medc - P) ** 2).sum(1), 1e18)
    # first 4 distinct neighbour colours, as GSP3 does
    col = np.stack([nbs[k][ys, xs] for k in range(6)], 1)  # n x 6 x 3
    eB = np.full(len(ys), 1e18)
    keyc = (col[..., 0].astype(np.int64) << 16) | (col[..., 1].astype(np.int64) << 8) | col[..., 2]
    keyc[col[..., 0] < 0] = -1
    dist = np.full((len(ys), 4), -1, np.int64)
    pos = np.zeros((len(ys), 4), np.int64)
    cnt = np.zeros(len(ys), np.int64)
    for k in range(6):
        kk = keyc[:, k]
        new = (kk >= 0) & (cnt < 4) & ~(dist == kk[:, None]).any(1)
        rows = np.nonzero(new)[0]
        dist[rows, cnt[rows]] = kk[rows]
        pos[rows, cnt[rows]] = k
        cnt[rows] += 1
    alv = np.arange(17)[:, None, None]
    for u in range(4):
        for v in range(u + 1, 4):
            okp = (dist[:, u] >= 0) & (dist[:, v] >= 0)
            A = col[np.arange(len(ys)), pos[:, u]]
            B = col[np.arange(len(ys)), pos[:, v]]
            q = (A[None] * (16 - alv) + B[None] * alv + 8) >> 4
            e = ((q - P[None]) ** 2).sum(2).min(0)
            eB = np.where(okp, np.minimum(eB, e), eB)
    for bA, bB in ((2, 5), (3, 7), (4, 9)):
        jA, jB = eA + lam * bA, eB + lam * bB
        j = np.minimum(cur, np.minimum(jA, jB))
        gain = (cur - j).sum() / lam / tot * 100   # bits-equivalent share of the GSP total
        print(f"   RD est (MED {bA} b, blend {bB} b): saves {gain:4.1f}% of GSP bits-eq; "
              f"MED taken {np.mean(jA <= np.minimum(cur, jB))*100:4.1f}%, blend {np.mean(jB < np.minimum(cur, jA))*100:4.1f}% of seen/new px")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, nargs="+", default=[2.4, 7.0])
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    for p in SHOTS:
        if p.stem[-6:] not in a.names:
            continue
        img = load(p)
        print(f"{p.stem[-6:]} {img.shape[1]}x{img.shape[0]}")
        for s in a.step:
            analyse(img, s)


if __name__ == "__main__":
    main()
