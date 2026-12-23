# Vectorization: a try

**A new image format, built from scratch, that makes screenshots about half the size of AVIF at the same picture quality.**

It started as one question: *can a picture be stored as shapes instead of pixels?* The answer led to three coders. One encoder now picks the right one for each part of a picture:

| Part of the picture | What stores it | Idea in one line |
|---|---|---|
| Flat colour, text, UI, charts | **GSP**, a colour-index coder | Most pixels repeat a neighbour's colour or one seen before, so it predicts which one and stores only the surprise. |
| Photos | **GSRC / GSRE**, a transform coder | Like AVIF/JPEG (4×4 to 32×32 blocks), with a stronger context-mixing entropy coder and a loop filter the encoder trains on each picture. |
| Gloss, gradients, art (the original idea) | **Blobs + boxes + symbols** (`.gsq`) | The picture as soft ellipses, rectangles and repeated letter shapes. It can be redrawn at any size and read as a list of parts. |

**GSH1** splits a screenshot into tiles, sends photo tiles to GSRC and everything else to GSP. That is the encoder behind the results below.

---

## Results in pictures

### Same file size, side by side

A web page (drawn by Chromium) stored by our encoder and by AVIF, both at about **8.4 KB**. The bottom row zooms into the red box.

![Web page: original, ours at 8.5 KB, AVIF at 8.3 KB; AVIF's text is blocky](docs/side_by_side_text.png)

At the same file size, ours is almost a perfect copy (55 dB), while AVIF blurs and smears the letters (26 dB).

More pictures, made the same way: our file first, then the best AVIF that is no bigger. The top row shows the whole picture; the bottom row magnifies the red box. All of these pictures may be published (they were drawn on this PC, or the photo is CC0). Higher dB means a closer copy.

**Code editor with ClearType text** (letters with coloured edges): ours 10.0 KB at 52.5 dB, AVIF 9.6 KB at 28.5 dB. AVIF washes out the colour edges and leaves smudges around the letters.

![Code editor with ClearType text: ours 52.5 dB, AVIF 28.5 dB at the same size](docs/side_by_side_cleartype.png)

**App window with a photo inside:** ours 14.5 KB at 38.4 dB, AVIF 14.0 KB at 34.7 dB. The window parts are stored as colours and the photo by the transform coder. AVIF leaves ringing around the text.

![App window with a photo inside: ours 38.4 dB, AVIF 34.7 dB at the same size](docs/side_by_side_app.png)

**Chart:** ours 12.3 KB at 57.8 dB, AVIF 12.1 KB at 44.7 dB. The legend text and the edges of the bars stay sharp.

![Chart: ours 57.8 dB, AVIF 44.7 dB at the same size](docs/side_by_side_chart.png)

**Photo:** ours 19.6 KB at 39.6 dB, AVIF 19.2 KB at 38.8 dB. On photos the two are close, and the difference is hard to see.

![Photo: ours 39.6 dB, AVIF 38.8 dB at the same size](docs/side_by_side_photo.png)

The screenshots from the work PC in the section below are private, so they appear there only as numbers.

### Every test picture is smaller than AVIF

Each bar is one test picture. Grey is AVIF's file; the coloured bar is ours **at the same picture quality**. Shorter means a smaller file.

![Smaller than AVIF on all 23 test pictures](docs/smaller_than_avif.png)

- **Screenshots, documents and charts:** 33–85% smaller. Text-heavy pages gain the most.
- **Photos:** 9–44% smaller. These are the standard Kodak photos plus public-domain pictures.

### Real screenshots from a work PC

The same encoder on 17 real screenshots of up to 3838 × 2070 pixels (app windows, settings pages, windows with camera photos). The pictures are private, so only the numbers are published.

![Real screenshots: 37% smaller than AVIF on average](docs/own_screenshots.png)

| Kind of screenshot | Smaller than AVIF by |
|---|---|
| Plain app windows, banners, strips | **50% on average** (33–66%) |
| Windows that hold photos | 11–38% |
| Smooth fades and soft shading | 2–12% (**the weak spot**) |
| One plain screen | stored as an exact copy in 9.3 KB; AVIF's best is 15.8 KB |

### How to read these numbers

- **AVIF** is one of the newest and best image formats in use (2019, from the AV1 video codec), so it is the bar to beat. **JPEG XL** and **WebP** were also tested; AVIF was usually the strongest.
- **"Same quality"** means the same PSNR in decibels (dB): how close the decoded picture is to the original. Above about 40 dB the difference is hard to see; 50 dB and up is close to exact.
- **"X% smaller"** is the average saving over the whole quality range both formats reach (the BD-rate), not one hand-picked point.

---

## Where it is not better yet

1. **Smooth colour fades.** Glossy logos are only 2% smaller and a softly shaded dark toolbar 12%. A fade is neither flat nor photo-like, so neither coder fits it well. On 23 December the encoder got 5% better on eight new fade screens ([notes](docs/FOLLOWUP.md#fades-a-higher-λ-where-errors-do-not-spread-23-december)); the numbers in this README are from before that.
2. **Windows full of photos** gain about 30%, against 50% on plain windows.
3. **Encoding speed.** A large screenshot still takes minutes, against about one second for AVIF. Opening a file is fast.
4. **The shape idea itself.** On photos, blobs alone make files 2.2× AVIF's size, and a blob base adds nothing under the photo coder. The photo gains come from GSRC alone. The shape files win only on renders and glossy art (next section).
5. **Test pictures.** The screenshots in `testimgs/real/` were drawn on one PC (Qt, Chromium, matplotlib, ClearType-style text). The 17 private screenshots are real, but from one work PC.

---

## The shape files (`.gsq`)

The original idea: store a picture as layers of parts instead of pixels.

- **Soft coloured ellipses ("blobs")** for gloss, gradients and curves.
- **Boxes** for flat panels, bars and thin lines.
- **A symbol layer** for shapes that repeat, such as letters and icons. Each is stored once and drawn wherever it appears; on the text sample, 617 letters became 44 stored shapes.

What storing shapes gives you:
- **Any size from one file:** the same file draws at 2× or 4×.
- **Content a program can read:** every part is a row of numbers (position, size, angle, colour), exported as CSV.
- **Smaller files on renders and art:** 10–50% smaller than AVIF at high quality.

### Samples

Every folder in [`samples/`](samples/) holds the original, the `.gsq` file, the decoded picture, a **4× render from the same file**, and AVIF at the same size.

| Sample | Our file | Best of JPEG / WebP / AVIF / JPEG XL at the same quality |
|---|---|---|
| [Colour ribbons](samples/ribbons/) (generated here) | **24.8 KB**, 52.3 dB | none of them reaches 52.3 dB at any size; **+3.3 dB** over the best at our size |
| [Glossy spheres](samples/spheres/) (ray-traced here) | **18.5 KB**, 51.5 dB | JPEG XL 18.4 KB: about even |
| [Text document](samples/doc/) (drawn here) | **9.2 KB**, 44.1 dB | AVIF needs 9.6 KB; JPEG XL needs only 8.5 KB |
| [Earthrise](samples/earthrise/) (NASA, public domain) | 45.0 KB, 48.2 dB | 19.6 KB: ours 2.3× bigger (photos are not its strength) |

![Ribbons: original, blob file, AVIF at the same size, the blobs, zooms, 2× render](samples/ribbons/comparison.png)

![Text document: the letters are a symbol layer, each letter shape stored once](samples/doc/comparison.png)

### How a shape file is made

```mermaid
flowchart LR
    A[Pixel image] --> L[Find layers<br/>boxes · repeated shapes]
    L --> B[Fit everything together on the GPU<br/>6000 steps, CUDA C++ kernel]
    B --> C[Learned quantisation<br/>similar values share one cheap value]
    C --> D[Adaptive precision<br/>strong blobs precise, faint blobs rough]
    D --> E[Arithmetic coder]
    E --> F[(.gsq file)]
    F --> G[Decoders<br/>Python · Rust · C++]
    G --> H[Picture at any size]
    G --> I[Parts list as CSV]
```

```
pixel = base_grid(p)                                  tiny colour grid for the smooth background
      + Σ boxes   colour_b  · [p inside box b]        flat panels, bars, 1 px lines
      + Σ blobs   colour_i  · exp(−½ · dᵀ Σ_i⁻¹ d)    soft ellipses, d = p − position_i
      + Σ copies  (the blobs of one stored shape, moved to where the copy is)
```

All layers are trained together, so a stored letter shape learns from every copy of itself. A symbol copy is just a shape number and a position, which can be a fraction of a pixel (unlike pixel-based symbol dictionaries such as JBIG2).

---

## Detailed history

### How we got here

```mermaid
flowchart TB
    classDef done fill:#d9ecd9,stroke:#0ca30c,color:#0b0b0b
    classDef now fill:#cde2fb,stroke:#2a78d6,color:#0b0b0b,stroke-width:3px
    classDef next fill:#f3f2ee,stroke:#8a8984,color:#0b0b0b,stroke-dasharray:5 4
    classDef drop fill:#fbe3e3,stroke:#d03b3b,color:#0b0b0b

    I[Idea: pixels → shapes]:::done
    V[v1–v6 · Blobs, learned quantisation,<br/>adaptive precision<br/>beats AVIF on renders]:::done
    SB[Symbol layer + boxes<br/>text 6× → 0.95× AVIF, UI 8× → 2× AVIF]:::done
    S1[Speed · CUDA kernels + graphs,<br/>Rust and C++ decoders]:::done
    R[GSR2 → GSRE photo coder<br/>transforms + context mixing<br/>+ trained loop filter<br/>photos −17.9% vs AVIF]:::done
    GP[GSP colour-index coder<br/>screenshots −57% vs AVIF]:::done
    GH[GSH1 one encoder for all<br/>smaller than AVIF on 23/23]:::done
    SH[15 Dec · real screenshots −37%,<br/>lossy GSP 4× faster]:::done
    NOW((WE ARE HERE)):::now
    N[Next · smooth fades,<br/>faster encoding]:::next
    X[Tried and dropped: codebook hopping,<br/>learned blob shapes, texture pyramid,<br/>AVIF + blobs hybrids, intra prediction,<br/>chroma from luma, and more]:::drop

    I --> V --> SB --> R --> GP --> GH --> SH --> NOW
    V --> S1
    V -.- X
    NOW -.-> N
```

Every step, including the ideas that did not pay off, is written up in [docs/FOLLOWUP.md](docs/FOLLOWUP.md). The latest entry is [real screenshots and a 4× faster lossy encoder (15 December)](docs/FOLLOWUP.md#real-screenshots-and-a-4-faster-lossy-gsp-encoder-15-december).

### Shape-file progress on one image

A 3D render with 8,000 blobs. Each bar is the quality difference against AVIF at the *same file size*:

![Progress against AVIF per milestone](docs/journey.png)

*Measurement note:* milestones 1–5 measured our quality before rounding the decoded picture to 8-bit pixels, while the other formats were measured after. That flatters us by about 0.1–0.5 dB. Milestone 6 and later use the fair 8-bit measure.

### Shape files: size against quality

![File size vs quality for 7 images](docs/rd_curves.png)

On the Kodak photo set, blob files alone are 2.2× AVIF's size, which is why photos moved to GSRC:

![Kodak: blob file size against each format](docs/kodak.png)

### Screenshots before GSP: what boxes and the symbol layer did

![Screenshots before and after boxes and the symbol layer](docs/screens.png)

![App screen: original, our file, AVIF, the blobs and boxes, zooms](docs/figure_ui.png)

### Lossless

GSP also stores screenshots **exactly**. On the 14 real-renderer screenshots it is 22% smaller than the better of WebP (method 6) and JPEG XL (effort 9) on average, and loses on two (a dashboard with a photo, +4%; a web form, +1.5%).

### Speed (RTX 5060)

| Step | First version | Now |
|---|---|---|
| One blob fitting step (8,000 blobs) | 27 ms (PyTorch) | **3.1 ms** (CUDA C++ kernel + CUDA graph) |
| Fit with boxes + symbols (2,000 steps) | 27.6 s | **7.2 s** |
| Lossy GSP + GSH1 test run (21 pictures, 302 files) | 1158 s | **291 s** (same files, bit for bit) |
| Open a `.gsq` file | about 350 ms (Python) | **5 ms** (C++) / 6 ms (Rust) |
| Draw a `.gsq` at 4× (2048×1280) | n/a | about 0.5 s (C++, CPU only) |

---

## Repository layout

```
.
├── gsimg/          Python library: encoders, decoders, models, native coder bindings
├── native/
│   ├── cpp/        C++ decoders: gsq.hpp, gsr.hpp, pal.hpp, mix.hpp, gsq_view.cpp
│   ├── rust/       Rust decoder gsq_view (.gsq files)
│   └── cuda/       CUDA C++ blob renderer (gsq_splat.dll)
├── tools/          Command-line tools: benchmark, figures, test pictures, downloads
├── experiments/    One script per experiment (exp_*.py); results in results/
├── tests/          Round-trip tests: Python and C++ decoders must match exactly
├── testimgs/       Screenshot test pictures (drawn, real-renderer, fades)
├── open_images/    56 public-domain / CC0 / NASA test pictures with sources
├── samples/        Sample files and their decoded outputs
├── models/         Weights of the learned initialiser
├── results/        Benchmark numbers (JSON)
└── docs/           Technical notes, lab notes, research map, figures
```

| Path | What |
|---|---|
| `gsimg/hybrid.py` | **GSH1:** the one encoder; finds photo tiles and splits the picture between GSP and GSRC |
| `gsimg/pal.py`, `native/cpp/pal.hpp` | **GSP:** colour-index coder for screenshots and flat art |
| `gsimg/resid.py`, `gsimg/tree.py`, `native/cpp/gsr.hpp`, `native/cpp/mix.hpp`, `native/cpp/tree_enc.hpp` (encoder only) | **GSR2–GSRE:** photo transform coder and its context-mixing coefficient coder |
| `gsimg/loopf.py`, `native/cpp/loopf.hpp` | **Loop filter** of GSRD / GSRE: 7×7 filter trained by the encoder per picture |
| `gsimg/model.py` | Blob model, renderer (CUDA, Triton or PyTorch kernel), CUDA-graph fitting loop |
| `gsimg/rects.py` | Boxes: finding flat regions and lines |
| `gsimg/symbols.py` | Symbol layer: finding repeated shapes; the layered model and its fit |
| `gsimg/sq.py` | `.gsq` codec: learned quantisation, adaptive precision |
| `gsimg/ac.py`, `gsimg/ac_native.cpp` | Arithmetic coders (Python and native) |
| `gsimg/tri.py`, `gsimg/cuda_splat.py`, `native/cuda/` | GPU kernels: Triton and CUDA C++ |
| `native/rust/` | Rust decoder `gsq_view` (`--scale`, `--csv`) |
| `native/cpp/` | C++ decoders: single-header `gsq.hpp` + `gsq_view.cpp` (reads every format) |
| `tools/bench.py` | Fit, compress, decode, compare against JPEG / WebP / AVIF / JPEG XL |
| `tools/make_readme_figs.py` | The result pictures at the top of this README |
| `tools/make_charts.py`, `tools/make_figure.py` | The history charts and figures |
| `tools/make_tests.py`, `tools/make_screens.py` | Screenshot test pictures (drawn and real-renderer) |
| `tools/get_kodak.sh`, `tools/get_open_images.py` | Download the Kodak set and the open test pictures |
| `experiments/exp_auto.py`, `exp_gsp.py`, `exp_gsp_real.py`, `exp_shots.py` | The GSH1 and GSP benchmarks behind the charts above |
| `tests/` | `test_gsp.py`, `test_gsr2.py`, `test_ac_native.py`, `test_encode_auto.py`, `test_bench.py`, `test_fades.py` |
| `docs/TECHNICAL.md` | File formats, commands, everything tried |
| `docs/FOLLOWUP.md` | Dated lab notes from 30 November on |
| `docs/RESEARCH.md` | Research map: papers, books and open source, 1980 to 2026 |

The Kodak photos and some Windows wallpapers used in tests are not included (copyright); `tools/get_kodak.sh` downloads Kodak.

## Run

Run everything from the repository root. Scripts in `tools/`, `experiments/` and `tests/` find the library on their own.

```bash
# Python 3.12; torch with CUDA for the blob fitter; pillow-jxl-plugin optional
pip install -r requirements.txt

# build the native coder (needed by GSP, GSR and GSH1) and the C++ viewer
g++ -O2 -shared -static -o gsimg/ac_native.dll gsimg/ac_native.cpp
g++ -O3 -march=native -std=c++17 native/cpp/gsq_view.cpp -o native/cpp/gsq_view.exe -static

# tests: Python and C++ decoders give exactly the encoder's picture
python tests/test_gsp.py
python tests/test_gsr2.py
python tests/test_encode_auto.py
python tests/test_fades.py
python tests/test_bench.py

# one encoder for any picture: GSH1 vs AVIF over a quality range
python experiments/exp_auto.py

# shape files: fit + benchmark
python tools/bench.py my_image.png --n 4000,8000 --lam 0.2,0.8 --tag test
python tools/bench.py my_screenshot.png --n 1000,2000 --lam 0.02,0.05 --symbols --tag test
python tools/bench.py my_image.png --quick --n 500 --lam 0.2   # does it run here? (no GPU needed)

# decode any file (no Python, no GPU)
native/cpp/gsq_view.exe out/my_image_8000_sq_0.8.gsq picture.png --scale 4 --csv blobs.csv

# rebuild the README result pictures
python tools/make_readme_figs.py
```

Build commands for the Rust and CUDA parts are in [docs/TECHNICAL.md](docs/TECHNICAL.md). For a Mac (build commands, what runs without CUDA), see [docs/MAC_DEVELOPMENT_PLAN.md](docs/MAC_DEVELOPMENT_PLAN.md).

## Further reading

[docs/RESEARCH.md](docs/RESEARCH.md) maps the related work, from vector quantization (1980) and JBIG2 to GaussianImage, Cool-chic, Beta and triangle splatting, and LLM-to-SVG models (2026), and explains what each could add here.
