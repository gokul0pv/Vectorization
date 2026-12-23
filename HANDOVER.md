# Handover

Read this first and only open other files when the task needs them. Update it when a part is finished or a session ends; keep it under 60 lines.

**Last updated:** 23 December 2026, branch `mac-dev` (local, not pushed).

## State

- Everything runs on the 8 GB M2 Mac without CUDA. `.venv` (Python 3.12) and the native binaries are built; rebuild commands are in `docs/MAC_DEVELOPMENT_PLAN.md` section 1.
- **GSH1 encoder** (`gsimg/hybrid.py`, screenshots and photos, CPU only): 1.2 to 2 times faster on one thread, 2.2 to 4.7 times with `encode_auto(..., workers=4)`. 26/26 files byte-identical to the old encoder.
- **Blob benchmark** (`tools/bench.py`, `.gsq` files): `--device auto|cuda|cpu|mps`, `--quick`, `--sq-iters A,B`, `--out`.
- **Fixed:** pictures with boxes but no repeated shapes can now be saved with `--symbols` (`gsimg/sq.py`).
- All five test suites passed on 23 December.

## Next, in order

1. **Smooth fades** (not started; the README's top weak spot). Anti-aliased edges over a gradient take most of the bits. Read only these parts of `docs/FOLLOWUP.md`: "Smooth fades" (16 December) and "Blend symbol" (17 December). Code: `native/cpp/pal.hpp`, `gsimg/pal.py`, `experiments/exp_fades.py`, `experiments/exp_edges.py`. May need a new format version; old files must still decode.
2. **Faster encoding, continued.** What takes the most time now: `loopf._fit_channel` and `pal_put` (in `pal.hpp`), then `tree.put`.
3. **On the Windows PC:** run `python tests/test_bench.py`. The CUDA path of `bench.py` was edited but never run.
4. Measure speed and memory on large screenshots (up to 3838 x 2070). Not done.

## Decisions

- CPU is the default on the Mac. MPS only fits blobs (it has no float64); it is slower up to 1,000 blobs, but useful when the CPU is busy.
- `workers` stays 1 by default: the experiments already run one process per core, and threads need more memory.
- Encoder speed work must keep the output byte-identical. Compare against a copy of the old `gsimg/`.
- CUDA rental only for full-quality blob sweeps.

## Tests

```bash
source .venv/bin/activate
python tests/test_encode_auto.py   # after changing the encoder search, tree.py or loopf.py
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
