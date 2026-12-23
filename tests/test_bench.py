"""tools/bench.py without CUDA: device choice, a quick run on each device this
machine has, a second run from the cached fit, and the C++ viewer on the file.
usage: python tests/test_bench.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import _root  # noqa: F401  (repo root, tools/, experiments/ on sys.path)
import bench
from gsimg import resid

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "samples" / "ribbons" / "original.png"
HAVE = dict(cpu=True, mps=torch.backends.mps.is_available(), cuda=torch.cuda.is_available())


def run(out, *args, img=IMG):
    return subprocess.run([sys.executable, str(ROOT / "tools" / "bench.py"), str(img), "--out", str(out), "--quick", "--size", "64",
                           "--n", "64", "--lam", "0.2", *args], capture_output=True, text=True, cwd=ROOT)


def test_auto_is_cuda_else_cpu():
    assert bench.pick_device("auto") == ("cuda" if HAVE["cuda"] else "cpu")


def test_missing_device_is_explained():
    for d in ("cuda", "mps"):
        if not HAVE[d]:
            with tempfile.TemporaryDirectory() as t:
                r = run(t, "--device", d)
            assert r.returncode == 2 and f"{d} is not available" in r.stderr and "Traceback" not in r.stderr, r.stderr


def quick(dev, *extra, img=IMG, shape=(40, 64, 3)):
    with tempfile.TemporaryDirectory() as t:
        for cached in (False, True):
            r = run(t, "--device", dev, *extra, img=img)
            assert r.returncode == 0, r.stderr[-1500:]
            (row,) = json.loads((Path(t) / "results_run.json").read_text())
            assert row["fit_device"] == dev and row["codec_device"] == ("cuda" if dev == "cuda" else "cpu"), row
            assert row["quick"] and row["fit_cached"] == cached and (row["fit_s"] is None) == cached, row
            assert "avif" not in row, "quick mode skips the baselines"
        (gsq,), (png,) = Path(t).glob("*.gsq"), Path(t).glob("*_gs.png")
        assert dev in gsq.name and row["bytes"] == gsq.stat().st_size
        subprocess.run([str(resid.VIEWER), str(gsq), str(Path(t) / "cpp.png")], check=True, capture_output=True)
        a, b = (np.asarray(Image.open(p).convert("RGB")).astype(int) for p in (png, Path(t) / "cpp.png"))
        assert a.shape == b.shape == shape and np.abs(a - b).max() <= 1, np.abs(a - b).max()


def test_quick_run_cpu():
    quick("cpu")


def test_sq_steps_can_be_set():
    with tempfile.TemporaryDirectory() as t:
        r = run(t, "--device", "cpu", "--sq-iters", "4,3")
        assert r.returncode == 0, r.stderr[-1500:]
        (row,) = json.loads((Path(t) / "results_run.json").read_text())
        assert row["iters"] == 10 and row["sq_iters"] == [4, 3], row
        assert "A it     3" in r.stdout and "B it     2" in r.stdout, r.stdout   # the last step of each phase
        assert any("sq4-3" in p.name for p in Path(t).glob("*.gsq"))


def test_quick_run_mps():
    if HAVE["mps"]:
        quick("mps")


def test_quick_run_cuda():
    if HAVE["cuda"]:
        quick("cuda")


def test_boxes_without_symbols():
    quick("cpu", "--symbols")   # ribbons at 64 px: boxes, no repeated shapes


def test_symbol_layer_on_every_device():
    for dev in HAVE:
        if HAVE[dev]:
            quick(dev, "--symbols", "--size", "512", "--n", "500", img=ROOT / "testimgs" / "doc.png", shape=(320, 512, 3))


if __name__ == "__main__":
    failed = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("ok  ", name, flush=True)
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, str(e)[-700:], flush=True)
    raise SystemExit(f"{failed} failed" if failed else print("bench ok"))
