# Handover

Read this first and only open other files when the task needs them. Update it when a part is finished or a session ends; keep it under 60 lines.

**Last updated:** 23 December 2026, branch `mac-dev` (pushed to origin).

## State

- Everything runs on the 8 GB M2 Mac without CUDA. `.venv` (Python 3.12) and the native binaries are built; rebuild commands are in `docs/MAC_DEVELOPMENT_PLAN.md` section 1.
- **GSH1 encoder** (`gsimg/hybrid.py`, screenshots and photos, CPU only): 1.2 to 2 times faster on one thread, 2.2 to 4.7 times with `encode_auto(..., workers=4)`. 26/26 files byte-identical to the old encoder.
- **Blob benchmark** (`tools/bench.py`, `.gsq` files): `--device auto|cuda|cpu|mps`, `--quick`, `--sq-iters A,B`, `--out`.
- **Fades** (23 December): higher λ on fade and edge pixels, encoder only. GSH1 5.1% smaller on 8 fade screens, 8.1% on 6 other screens, photos unchanged. Details: last section of `docs/FOLLOWUP.md`; script `experiments/exp_fade_lam.py` (30 s).
- **Fixed:** pictures with boxes but no repeated shapes can now be saved with `--symbols` (`gsimg/sq.py`).
- All six test suites passed on 23 December.

## Next, in order

1. **On the Windows PC:** rebuild `gsimg/ac_native.dll` (required), run all tests (`bench.py`'s CUDA path was edited but never run), then measure the private screenshots again (`experiments/exp_shots.py`), above all the glossy logo and dark toolbar.
2. **Refresh the README numbers** with `experiments/exp_auto.py` once 1 is done. They predate the fade change.
3. **Fades, continued:** edge pixels still hold most of the bits. Ideas not tried: blending a neighbour colour with the predicted gradient background (needs a new format version), and finer classes than 1-6 / more than 6 levels.
4. **Faster encoding, continued:** `loopf._fit_channel` and `pal_put2` (in `pal.hpp`), then `tree.put`.
5. Measure speed and memory on large screenshots (up to 3838 x 2070). Not done.

## Decisions

- CPU is the default on the Mac. MPS only fits blobs (it has no float64); it is slower up to 1,000 blobs, but useful when the CPU is busy.
- `workers` stays 1 by default: the experiments already run one process per core, and threads need more memory.
- Judge encoder changes by BD-rate, not by J alone: more λ values gave J -15% but no smaller files. Points above 60 dB with gaps make BD-rate misleading.
- Tune on `TUNE` pictures only and check once on `HELD` (lists in `exp_fade_lam.py`).
- Encoder speed work must keep the output byte-identical. Compare against a copy of the old `gsimg/`.
- CUDA rental only for full-quality blob sweeps.

## Tests

```bash
source .venv/bin/activate
python tests/test_encode_auto.py   # after changing the encoder search, tree.py or loopf.py
python tests/test_fades.py         # after changing pal or hybrid
python tests/test_bench.py         # after changing bench.py, sq.py or symbols.py
python tests/test_ac_native.py     # after changing the arithmetic coder
python tests/test_gsp.py           # about 1 minute; after changing pal, hybrid or any format
python tests/test_gsr2.py          # about 1.5 minutes; after changing resid, tree or loopf
```

They are independent and can run at the same time. After changing a header in `native/cpp/`, rebuild both binaries first.

## Watch out

- CPU timings here swing 2 to 4 times when other programs run. Check the load first and time one job at a time.
- `experiments/exp_auto.py` needs the Kodak photos and three pictures in `out/`; neither is on this Mac.
- Two GSH1 files (`qt_dashboard`, `web_code`, step 5) are not on the saved Windows curves. The later loop filter is the likely reason; not checked.
