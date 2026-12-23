"""Fit, compress, decode, compare with JPEG / WebP / AVIF at the same bytes.

usage: python tools/bench.py IMG [IMG ...] [--mode sq|vq] [--n 4000,8000] [--lam 0.02,0.05]
       [--size 512] [--iters 2000] [--tag run1] [--device auto|cuda|cpu|mps] [--quick]
       [--sq-iters 1000,600]
--device auto is CUDA if there is one, else the CPU. mps (Apple GPU) only fits the
blobs: quantising needs float64, which it lacks, so the rest runs on the CPU.
--quick checks that everything works (10 steps per stage, no baselines); its
quality numbers mean nothing.
Baselines are fair: best of 4:2:0 and 4:4:4 colour (JPEG/AVIF), sharp YUV (WebP),
JPEG XL effort 7 (if pillow-jxl-plugin is installed; lossless size reported too).
"""
import argparse
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
from gsimg import codec, rects, sq, symbols
from gsimg.codec import render_decoded
from gsimg.model import fit, psnr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
CACHE = OUT / "cache"
BASE_OPTS = {"JPEG": [dict(subsampling=2), dict(subsampling=0)],
             "AVIF": [dict(subsampling="4:2:0"), dict(subsampling="4:4:4")],
             "WEBP": [dict(method=6), dict(method=6, use_sharp_yuv=True)],
             "JXL": [dict(effort=7)]}
try:
    import pillow_jxl  # noqa: F401  (registers JPEG XL with Pillow: pip install pillow-jxl-plugin)
    FORMATS = ("JPEG", "WEBP", "AVIF", "JXL")
except ImportError:
    FORMATS = ("JPEG", "WEBP", "AVIF")


def load(p, size):
    im = Image.open(p).convert("RGB")
    s = size / max(im.size)
    return im.resize((round(im.width * s) // 2 * 2, round(im.height * s) // 2 * 2), Image.LANCZOS)


def pick_device(name):
    """auto -> cuda if there is one, else cpu (the Apple GPU was slower than the
    CPU up to 1,000 blobs, docs/MAC_DEVELOPMENT_PLAN.md). ValueError if name is missing here."""
    have = dict(cpu=True, cuda=torch.cuda.is_available(), mps=torch.backends.mps.is_available())
    if name == "auto":
        return "cuda" if have["cuda"] else "cpu"
    if not have[name]:
        raise ValueError(f"{name} is not available here (this machine has: {', '.join(d for d in have if have[d])})")
    return name


def sync(device):
    """Wait for the device's queued work (for timing)."""
    if device != "cpu":
        getattr(torch, device).synchronize()


def move(m, device):
    """The fitted model on device, with the plain tensors .to() leaves behind (boxes, symbol tables)."""
    m = m.to(device)
    for k, v in vars(m).items():
        if isinstance(v, torch.Tensor):
            setattr(m, k, v.to(device))
    return m


def to_t(im, device="cuda"):
    return torch.tensor(np.asarray(im), dtype=torch.float32, device=device) / 255


def to_im(t):
    return Image.fromarray((t.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())


def psnr8(rec, tgt):
    """PSNR of the decoded picture after rounding to 8-bit pixels (as saved)."""
    r = (rec.clamp(0, 1) * 255 + 0.5).floor()
    t = (tgt * 255).round()
    mse = ((r - t) ** 2).mean().item()
    return 10 * math.log10(255 ** 2 / max(mse, 1e-12))


def curve(im, fmt):
    """[(bytes, psnr, save_kwargs)] over qualities and colour options."""
    ref = np.asarray(im, np.float64) / 255
    pts = []
    for o in BASE_OPTS[fmt]:
        for q in list(range(5, 85, 3)) + list(range(85, 100 if fmt == "JXL" else 101)):   # JXL q100 = use lossless
            b = io.BytesIO()
            im.save(b, fmt, quality=q, **o)
            d = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"), np.float64) / 255
            pts.append((b.tell(), 10 * np.log10(1 / max(((d - ref) ** 2).mean(), 1e-12)), dict(quality=q, **o)))
    return pts


def at_size(pts, nbytes):
    ok = [p for p in pts if p[0] <= nbytes]
    return max(ok, key=lambda p: p[1]) if ok else None


def bytes_for(pts, target_psnr):
    """Bytes the codec needs for target_psnr: log-linear interpolation on its
    best-quality-per-size envelope (None if it never gets there)."""
    env = []
    for b, p, *_ in sorted(pts, key=lambda x: x[0]):
        if not env or p > env[-1][1]:
            env.append((b, p))
    if target_psnr > env[-1][1]:
        return None
    if target_psnr <= env[0][1]:
        return env[0][0]
    for (b0, p0), (b1, p1) in zip(env, env[1:]):
        if p0 <= target_psnr <= p1:
            f = (target_psnr - p0) / (p1 - p0)
            return round(math.exp(math.log(b0) + f * (math.log(b1) - math.log(b0))))


def cached_fit(name, tgt, N, iters, beta=False, img=None, learned_init=False, cache=CACHE, info=None):
    """img given = try the symbol layer (repeated shapes); plain fit if none found.
    Cached per device of tgt. info: optional dict, gets fit_cached and fit_s (None if cached)."""
    info = {} if info is None else info
    cache.mkdir(parents=True, exist_ok=True)
    dev = tgt.device.type
    f = cache / f"{name}_{tgt.shape[1]}_{N}_{iters}_r20{'_beta' if beta else ''}{'_layers' + ('g' if rects.GRAD_BOXES else '') + ('3' if rects.GRAD_BOXES and rects.GRAD_THROUGH_TEXT else '') if img is not None else ''}{'_li' if learned_init and img is None else ''}{'' if dev == 'cuda' else '_' + dev}.pt"
    if f.exists():
        info.update(fit_cached=True, fit_s=None)
        return torch.load(f, weights_only=False, map_location=tgt.device)
    sync(dev)
    t0 = time.time()
    m = symbols.fit_auto(img, tgt, N, iters, log=print) if img is not None else None
    if m is None:
        m = fit(tgt, N, iters, log=print, beta=beta, learned_init=learned_init)
    sync(dev)
    info.update(fit_cached=False, fit_s=round(time.time() - t0, 2))
    torch.save(m, f)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("imgs", nargs="+")
    ap.add_argument("--mode", default="sq", choices=["sq", "vq"])
    ap.add_argument("--n", default="4000,8000")
    ap.add_argument("--lam", default="0.05")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--sq-iters", default=None, metavar="A,B", help="quantisation steps, relaxed then hard (default 1000,600)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"], help="where to fit the blobs")
    ap.add_argument("--quick", action="store_true", help="functional check: 10 steps per stage, no baselines")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default: out/)")
    ap.add_argument("--fast", action="store_true", help="500 fit steps from the learned initialiser (models/init_net.npz)")
    ap.add_argument("--k", type=float, default=sq.K_POS)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--beta", action="store_true", help="Beta blobs (sharpness k per blob, GSQ4)")
    ap.add_argument("--symbols", action="store_true", help="layers: boxes (panels, bars, lines) + symbols (repeated text, icons)")
    ap.add_argument("--gsq4", action="store_true", help="write legacy GSQ4 (7-byte column headers) instead of GSQ5")
    a = ap.parse_args()
    if a.gsq4 and a.mode != "sq":
        ap.error("--gsq4 requires --mode sq")
    try:
        fit_dev = pick_device(a.device)
    except ValueError as e:
        ap.error(f"--device {a.device}: {e}")
    dev = "cpu" if fit_dev == "mps" else fit_dev   # quantise, code, decode, measure
    print(f"fit on {fit_dev}, everything else on {dev}")
    try:
        sq_a, sq_b = map(int, (a.sq_iters or ("10,10" if a.quick else "1000,600")).split(","))
    except ValueError:
        ap.error("--sq-iters needs two numbers, for example 100,60")
    iters = 10 if a.quick else 500 if a.fast else a.iters
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    res = out / f"results_{a.tag}.json"
    rows = []
    for path in a.imgs:
        name = Path(path).stem
        im = load(path, a.size)
        im.save(out / f"{name}_orig.png")
        fit_tgt, tgt = to_t(im, fit_dev), to_t(im, dev)
        png = (out / f"{name}_orig.png").stat().st_size
        curves = {} if a.quick else {f: curve(im, f) for f in FORMATS}
        lossless = {}
        if "JXL" in curves:
            b = io.BytesIO()
            im.save(b, "JXL", lossless=True, effort=7)
            lossless["jxl_lossless_bytes"] = b.tell()
        lams = [float(x) for x in a.lam.split(",")] if a.mode == "sq" else [None]
        for N in map(int, a.n.split(",")):
            info = {}
            m = cached_fit(name, fit_tgt, N, iters, a.beta,
                           np.asarray(im) if a.symbols else None, learned_init=a.fast, cache=out / "cache", info=info)
            m = move(m, dev)
            raw = psnr(m().detach(), tgt)
            for lam in lams:
                print(f"{name} {im.size} N={N} mode={a.mode} lam={lam}")
                t0 = time.time()
                if a.mode == "sq":
                    q = sq.train(m, tgt, lam, k=a.k, iters_a=sq_a, iters_b=sq_b, log=print)
                    buf, dec, ext = sq.encode(q, compact=not a.gsq4), sq.decode, "gsq"
                else:
                    q = codec.quantize(m, tgt, 1, 1, 10 if a.quick else 1500, log=print)
                    buf, dec, ext = codec.encode(q), codec.decode, "gsi"
                t_enc = time.time() - t0
                stem = f"{name}_{N}_{a.mode}{'' if lam is None else f'_{lam}'}{'_beta' if a.beta else ''}{'_sym' if a.symbols else ''}{'_gsq4' if a.gsq4 else ''}{'_quick' if a.quick else ''}{f'_sq{sq_a}-{sq_b}' if a.sq_iters else ''}{'' if fit_dev == 'cuda' else '_' + fit_dev}"
                (out / f"{stem}.{ext}").write_bytes(buf)
                t1 = time.time()
                d = dec(buf, device=dev)
                with torch.no_grad():
                    rec = render_decoded(d)
                    sync(dev)
                    t_dec = time.time() - t1
                    # measured on the real 8-bit picture, exactly like JPEG/WebP/AVIF
                    p = psnr8(rec, tgt)
                    to_im(rec).save(out / f"{stem}_gs.png")
                row = dict(image=name, N=N, beta=a.beta, symbols=a.symbols, kept=int(d["xy"].shape[0]), mode=a.mode, lam=lam,
                           bytes=len(buf), bpp=round(8 * len(buf) / (im.width * im.height), 3),
                           psnr_float=round(raw, 2), psnr_file=round(p, 2), png_bytes=png,
                           enc_s=round(t_enc, 1), dec_s=round(t_dec, 2), quick=a.quick, iters=iters,
                           sq_iters=[sq_a, sq_b] if a.mode == "sq" else None,
                           fit_device=fit_dev, codec_device=dev, **info, **lossless)
                for f, pts in curves.items():
                    r = at_size(pts, len(buf))
                    row[f.lower()] = round(r[1], 2) if r else None
                    row[f.lower() + "_bytes_same_psnr"] = bytes_for(pts, p)
                    if r and f == "AVIF":
                        b = io.BytesIO()
                        im.save(b, f, **r[2])
                        Image.open(io.BytesIO(b.getvalue())).convert("RGB").save(out / f"{stem}_avif.png")
                print("  ->", json.dumps(row))
                rows.append(row)
                res.write_text(json.dumps(rows, indent=1))
    if a.quick:
        return
    print("\n image      N    kept   lam    bytes   GS    JPEG   WebP   AVIF  | AVIF bytes for same PSNR")
    for r in rows:
        print(f" {r['image'][:8]:8} {r['N']:6} {r['kept']:6} {r['lam']!s:5} {r['bytes']:7}  {r['psnr_file']:5}"
              f"  {r['jpeg']!s:5}  {r['webp']!s:5}  {r['avif']!s:5} | {r['avif_bytes_same_psnr']}")


if __name__ == "__main__":
    main()
