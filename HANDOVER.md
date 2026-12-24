# Handover

Read this first and only open other files when the task needs them. Update it when a part is finished or a session ends; keep it under 60 lines.

**Last updated:** 24 December 2026, branch `mac-dev`, pushed to origin including the fourth speed round.

## State

- Everything runs on the 8 GB M2 Mac without CUDA. `.venv` (Python 3.12) and the native binaries are built; rebuild commands are in `docs/MAC_DEVELOPMENT_PLAN.md` section 1.
- **GSH1 encoder** (`gsimg/hybrid.py`, screenshots and photos, CPU only): sped up four times on 23 December with the same bytes. The fourth round (66/66 files) needs 1.53 times fewer instructions on real screenshots, 1.15 on photos; the numpy parts are now in `native/cpp/tree_enc.hpp`. 3838 x 2070 takes about 1.2 GB and, before the fourth round, 34 s (screens) and 117 s (mixed) with 1 worker. Details: last section of `docs/FOLLOWUP.md`; script `experiments/exp_big.py`.
- **Blob benchmark** (`tools/bench.py`, `.gsq` files): `--device auto|cuda|cpu|mps`, `--quick`, `--sq-iters A,B`, `--out`.
- **Fades** (23 December): higher λ on fade and edge pixels, encoder only. GSH1 5.1% smaller on 8 fade screens, 8.1% on 6 other screens, photos unchanged. Details: "Fades" section of `docs/FOLLOWUP.md`; script `experiments/exp_fade_lam.py` (30 s).
- **Fixed:** pictures with boxes but no repeated shapes can now be saved with `--symbols` (`gsimg/sq.py`).
- All six test suites passed on 23 December.

## Next, in order

1. **On the Windows PC:** rebuild `gsimg/ac_native.dll` (required; `tree.py` refuses an older one), run all tests (`bench.py`'s CUDA path was edited but never run), then measure the private screenshots again (`experiments/exp_shots.py`), above all the glossy logo and dark toolbar.
2. **Refresh the README numbers** with `experiments/exp_auto.py` once 1 is done. They predate the fade change.
3. **Fades, continued:** nothing left that is worth trying on the pictures here. Four ideas for edge pixels were tested on 23 December and none gained enough to keep ("Edge pixels on fades" in `docs/FOLLOWUP.md`). Come back to it only if the private screenshots in step 1 are still weak.
4. **Seconds at 3838 x 2070 after the fourth round:** run `python experiments/exp_big.py` when nothing else runs (3 to 5 minutes; check `uptime` first). The run on 23 December met a Rust build.
5. **Faster encoding, if still needed:** what is left is the coding itself: `gspal::walk` (about 80% on screenshots) and the mixing model in `mix.hpp`; then the loop filter fit on photos. Decoding still uses numpy.

## Decisions

- CPU is the default on the Mac. MPS only fits blobs (it has no float64); it is slower up to 1,000 blobs, but useful when the CPU is busy.
- `workers` stays 1 by default: the experiments already run one process per core, and threads need more memory.
- Judge encoder changes by BD-rate, not by J alone: more λ values gave J -15% but no smaller files. Points above 60 dB with gaps make BD-rate misleading.
- Check encoder changes in the full search (`hybrid.encode_auto`), not only in GSP alone: gains there often vanish.
- Tune on `TUNE` pictures only and check once on `HELD` (lists in `exp_fade_lam.py`).
- Encoder speed work must keep the output byte-identical. Coefficients of exactly half a step are common, so even the last bit of the DCT matters (`tree_enc.hpp`, `product`). Compare against a copy of the old `gsimg/` (`git archive`, with its own `ac_native.dll`). Test the plain loops too (`-DGSMIX_SCALAR`): Windows uses them.
- CUDA rental only for full-quality blob sweeps.

## Tests

```bash
source .venv/bin/activate
python tests/test_encode_auto.py   # after changing the encoder search, tree.py or loopf.py
python tests/test_fades.py         # after changing pal or hybrid
python tests/test_bench.py         # up to 4 minutes; after changing bench.py, sq.py or symbols.py
python tests/test_ac_native.py     # after changing the arithmetic coder
python tests/test_gsp.py           # about 1 minute; after changing pal, hybrid or any format
python tests/test_gsr2.py          # about 1.5 minutes; after changing resid, tree or loopf
```

They are independent and can run at the same time. After changing a header in `native/cpp/`, rebuild both binaries first.

## Watch out

- CPU timings here swing 2 to 4 times when other programs run. Check the load first and time one job at a time, or count instructions (`proc_pid_rusage`, field `ri_instructions`; `exp_big.instructions()`).
- `experiments/exp_auto.py` needs the Kodak photos and three pictures in `out/`; neither is on this Mac.
- Two GSH1 files (`qt_dashboard`, `web_code`, step 5) are not on the saved Windows curves. The later loop filter is the likely reason; not checked.
