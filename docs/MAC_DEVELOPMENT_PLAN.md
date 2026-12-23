# Vectorization development plan for an 8 GB Mac M2

Work on the CPU by default. The screenshot and photo encoder (GSH1) runs entirely on the CPU, so it can be developed in full on this Mac. Only the blob files (`.gsq`) use a GPU, and only for speed. The Apple GPU (MPS) can fit blobs, but quantization, encoding and decoding then run on the CPU. Reserve NVIDIA access for CUDA-specific work and large experiments. No cloud account is needed for the first three stages.

## 1. Establish a local baseline today

Run from the Vectorization repository root. The Python 3.12 environment and Mac binaries are already installed on this machine. The binaries keep the filenames expected by the Python code.

```bash
source .venv/bin/activate
python tests/test_ac_native.py
mkdir -p out
native/cpp/gsq_view.exe samples/ribbons/ribbons.gsq out/ribbons_mac.png
```

The native coder test passed and the viewer decoded the committed 4,000-blob sample at 512 × 320. Run the following small experiment to exercise fitting, scalar quantization (SQ), encoding, decoding and rendering without changing the source.

```bash
python - <<'PY'
import numpy as np
import torch
from PIL import Image
from gsimg import model, sq
from gsimg.codec import render_decoded

image = Image.open("samples/ribbons/original.png").convert("RGB").resize((64, 40))
for device in ("cpu", "mps"):
    if device == "mps" and not torch.backends.mps.is_available():
        continue
    torch.manual_seed(42)
    target = torch.tensor(np.array(image), device=device) / 255.0
    fitted = model.fit(target, 64, iters=10)
    q = sq.train(fitted.cpu(), target.cpu(), lam=0.2, iters_a=10, iters_b=10)
    data = sq.encode(q)
    with torch.no_grad():
        result = render_decoded(sq.decode(data, device='cpu'))
    assert result.shape == target.shape and torch.isfinite(result).all()
    print(device, len(data), "bytes", tuple(result.shape))
PY
```

Both runs produced finite 40 × 64 RGB arrays on this Mac. The CPU fit yielded 431 bytes and the MPS fit yielded 438 bytes. These are observations, not required byte counts. Independent fits can differ. Ten steps per stage check functionality only.

**Why switch devices?** Fitting worked on MPS, but running SQ there failed in [blob_scale](../gsimg/sq.py) when it requested float64. Keeping SQ on CPU preserves its precision. [The benchmark](../tools/bench.py) does this switch itself with `--device mps`.

### Rebuild only if the local environment is missing

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
/usr/bin/clang++ -O2 -std=c++17 -dynamiclib '-D__declspec(x)=' gsimg/ac_native.cpp -o gsimg/ac_native.dll
/usr/bin/clang++ -O3 -std=c++17 -ffp-contract=off native/cpp/gsq_view.cpp -o native/cpp/gsq_view.exe
```

## 2. Check codec correctness

Checked on this Mac on 23 December; every suite passes. Run them again after any encoder change.

```bash
python tests/test_ac_native.py     # native and Python coder: same bytes
python tests/test_gsp.py           # GSP ok, GSH1 ok (about 1 minute)
python tests/test_gsr2.py          # GSR ok, worst C++ difference 0 (about 1.5 minutes)
python tests/test_encode_auto.py   # the GSH1 search: same bytes however it is run
python tests/test_bench.py         # bench.py on every device this machine has
```

If a check fails, record the image, codec and settings. Reproduce the failing case before changing precision or comparison rules. Python and C++ must agree for the same encoded stream.

GSH1 files made here were also compared with the sizes and PSNR saved from the Windows PC (`results/bsym_gsh.json`): 19 of 21 match exactly. The other two (`qt_dashboard`, `web_code`, step 5) have photo tiles and are not on the saved curves. The loop filter added after those results is the likely reason; this has not been checked.

## 3. Work on GSH1 (no GPU needed)

```python
from gsimg import hybrid
data, picture = hybrid.encode_auto(img, step=5.0, workers=4)   # img: uint8 H x W x 3
```

- `workers=4` codes the candidates in threads and gives the same bytes. Keep the default of 1 inside a process pool, as the experiments do, and for very large screenshots, because each thread needs its own memory.
- The first round of speed work made encoding 1.2 to 2 times faster on one thread and 2.2 to 4.7 times with four ([lab notes](FOLLOWUP.md#faster-gsh1-encoding-and-a-benchmark-without-cuda-23-december)). The second takes another 3.6 times fewer instructions on real screenshots and 1.9 on fade screens ([lab notes](FOLLOWUP.md#faster-gsh1-encoding-second-round-23-december)).
- `experiments/exp_auto.py` also needs the Kodak photos (`tools/get_kodak.sh`) and three pictures in `out/`, which are not in the repository.

Open work, in the README's order:

- [ ] Smooth fades: anti-aliased edges over a gradient take most of the bits.
- [x] Faster encoding, second round: colour-index coder, early stops, loop filter fit. Pictures with photo tiles have the most left to gain (`tree.put`).

## 4. Use the blob benchmark locally

```bash
# does everything run? (seconds; the quality numbers mean nothing)
python tools/bench.py samples/ribbons/original.png --quick --size 64 --n 64 --lam 0.2 --tag cpu_check
python tools/bench.py samples/ribbons/original.png --quick --size 64 --n 64 --lam 0.2 --tag mps_check --device mps

# largest local trial (68 s here, including the JPEG / WebP / AVIF baselines)
python tools/bench.py samples/ribbons/original.png --size 256 --n 1000 --iters 500 --sq-iters 100,60 --lam 0.2 --tag local
```

`--device auto` (the default) takes CUDA if there is one, else the CPU. Fits are cached per device, file names carry the device, and the JSON rows record the devices, the steps and the fitting time (`fit_s`, empty when the fit came from the cache).

### CPU or MPS

Milliseconds per fitting step on the ribbons sample, from short runs:

| Long edge | Blobs | CPU | MPS |
|---:|---:|---:|---:|
| 128 px | 256 | **10** | 111 |
| 256 px | 1,000 | **38** | 101 |
| 512 px | 4,000 | 151 | **129** |

Other programs change the CPU figure a lot: with another job running, the 256 px case took 48 to 208 ms per step on the CPU, while MPS stayed at 101 to 112 and left the CPU free. Use the CPU on an idle machine and MPS when the CPU is busy or the picture is large.

A full-quality fit (512 px, 4,000 blobs, 6,000 steps and full SQ) should take about 19 minutes on an idle CPU. This is estimated from the short runs above. Run one job at a time, close other programs before timing (this Mac was using 8 to 9 GB of swap), and keep reduced-step results apart from published quality comparisons.

## 5. Use remote CUDA only when needed

This is for full-quality blob sweeps. GSH1 work does not need it.

| Need | First choice | Check before committing time or money |
|---|---|---|
| Occasional NVIDIA test | [Colab](https://research.google.com/colaboratory/faq.html) if a GPU is available | Verify CUDA availability and run a tiny plain PyTorch fit first. Sessions can end early. |
| Longer batch | [RunPod GPU pod](https://docs.runpod.io/pods/overview) | Check the hourly rate and storage charges. Time one image and estimate the batch cost before starting it. |
| Reproduce the original custom kernel | Windows NVIDIA machine with the original build toolchain | Build with [build.bat](../native/cuda/build.bat) and verify the CUDA kernel actually loaded. |

Linux GPU runtimes need compatible native builds. The Windows DLL and Mac binaries cannot be reused there. Start with `GSQ_KERNEL=torch` for the PyTorch renderer on CUDA. This setting selects a renderer and does not change the tensor device. Validate a Linux port separately before making custom-kernel performance claims.

- [ ] Use public samples first. Keep private screenshots and credentials off remote machines.
- [ ] Record the Git revision, GPU, PyTorch version, renderer, seed and settings. Start with one 512 px image, 4,000 blobs, 6,000 fitting steps and full SQ defaults before expanding the sweep.
- [ ] Download GSQ files, PNGs, JSON and logs. Verify one output locally and terminate paid compute. Check for retained storage charges.
- [ ] Compare quality and size at matched settings. Report speed separately by hardware and renderer.

**First milestone (reached 23 December):** a local change can be tested on one image, decoded by both implementations and compared against the saved baseline without renting a GPU.
