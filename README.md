# Chroma · Video LUT Generator

A compact neural model trained locally to predict a color lookup table from a
source frame and a reference photograph, plus a static web interface that runs
the trained model with **WebGPU**. No inference server or media uploads are used.

The included checkpoint is trained and usable now. This is the compact approach
chosen for local training and browser deployment, inspired by the explicit-LUT
workflow of [Shin et al., ICCV 2025](https://arxiv.org/abs/2508.00548).
It replaces their diffusion architecture; it is not a reproduction of their
trained model. See [MODEL_CARD.md](MODEL_CARD.md) for scope and measured results.

## Batch grading and presets

Select multiple source photos and one reference. Chroma generates a LUT per
photo by default. Turn on **Use one LUT for all images** and select a source
photo to generate a shared LUT. Choose any photo to preview its result and
export its PNG or .cube.

Open **Saved LUT presets** to save the current LUT and intensity under a name.
To reuse it, select the new source files and apply the preset. A preset applies
the same transform to every image in the batch without a reference image.
Presets stay in that browser and site origin. Export a .cube to keep a portable
copy.

## Run the web interface

Requires Node.js 20.19+ or 22.12+; Chrome or Edge with WebGPU is the primary target.

```sh
npm ci
npm run dev
```

Open the printed local URL, normally **http://127.0.0.1:5173**. Choose **Try a
sample look**, then **Generate look**, or choose your own source image/video
and a reference image. For video, seek to a representative frame before
generating. One LUT is reused for every frame.

Chroma also accepts DNG source photos. It loads [LibRaw WASM](https://github.com/ybouane/LibRaw-Wasm/tree/32fd36a9883a10c1632bc20073f1ea88cc60487a)
on demand and develops the sensor data in a browser worker using the camera
white balance. Grading uses the resulting 8-bit sRGB image. If the decoder
cannot open a particular DNG, develop it to sRGB PNG or JPEG in your RAW editor.

- ONNX inference selects WebGPU and falls back to local WebAssembly CPU when
  WebGPU is unavailable. The active backend appears in the interface.
- Drag the preview divider to compare. Intensity is included in both .cube and
  media exports. The PNG export contains the full grade without the divider.
- Video export uses browser recording, includes source audio, and runs in real
  time at up to 30 fps / 1920 pixels on the longest side. Keep the tab visible.
  Export can be cancelled. Export availability depends on browser capture and
  codec support; desktop Chrome was checked. PNG exports cap the longest side
  at 4096 pixels.
- Display RGB/SDR media is the intended input. Camera log, HDR, professional
  color management and high bit depth export are outside this version's scope.

The model is 482,570 bytes. ONNX Runtime's local WASM support binary adds about
25.5 MB to the initial load. The app serves runtime assets locally, with no CDN
dependency for inference. The interface's optional fonts load from Google Fonts;
system fonts are used if unavailable.

Build a static version:

```sh
npm run build
npm run preview
```

Deploy `dist/` on any static host at the origin root. WebGPU needs HTTPS or a
trusted loopback origin. The static frontend can run on its own.

## FastAPI and Cloudflare Workers

The Python Worker serves FastAPI at `/api/*`, including `/api/health` and
`/api/docs`. Cloudflare serves the frontend, ONNX model, and WASM runtime as
static assets. The browser processes photos and stores presets locally.

With Python 3.14, uv, and Node.js 22.12 or newer, build and run the full
Worker locally:

```sh
npm ci
npm run build
cd backend
uv run --locked pywrangler dev
```

Open the printed URL and append `/api/health` to check the API. From
`backend/`, run `uv run --locked pywrangler deploy --dry-run` to check the
deployment bundle. Once the Cloudflare account and release scope are confirmed,
run `uv run --locked pywrangler deploy` from the same directory. Keep generated
WASM assets below Cloudflare's 25 MiB individual file limit.

## Train locally

Requires Python 3.12 or 3.13. Apple MPS, CUDA and CPU are supported. With
[uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked
uv run python -m lutgen.data
uv run python -m lutgen.train --steps 3000 --batch-size 16
uv run python -m lutgen.export
```

The downloader retrieves the 22 MB BSDS300 images archive from Berkeley.
**BSDS300 and the included demo images are for non-commercial research and
educational use.** This first checkpoint is supplied as a research demo. Use
appropriately licensed data and assess model rights before commercial use.
The source and archive SHA-256 are recorded in `data/bsds300/provenance.json`.

Training reserves every tenth sorted image in the official training folder for
validation (180 train / 20 validation). The official 100 test images are opened
only after the checkpoint is selected. Synthetic exposure, contrast, saturation,
white balance and split-tone transforms generate reference/target pairs, with
random reference crops and some identity examples. Losses supervise the entire
LUT, reconstructed thumbnail colors, smoothness and channel monotonicity.

Outputs in `runs/compact-v1/`:

- `best.pt` / `last.pt`: trained weights, optimizer, step and sampling RNG state.
- `history.jsonl` / `config.json`: progress and training configuration.
- `report.json`: validation and final held-out synthetic-grade evaluation.

Resume training in the same output directory:

```sh
uv run python -m lutgen.train --resume runs/compact-v1/last.pt --steps 6000
uv run python -m lutgen.export
```

To use your own image corpus, provide `--images /path/to/images` containing
`train/*.jpg` and `test/*.jpg`. Replace the initial checkpoint rather than mixing
datasets into a resumed run. `.pt` training files and datasets are ignored by
Git; the exported ONNX, metadata and training report are committed.

## Model and file layout

```text
lutgen/model.py       Shared CNN + conditional polynomial LUT decoder
lutgen/data.py        Dataset download, deterministic split, grade supervision
lutgen/train.py       MPS/CUDA/CPU training, validation, final evaluation
lutgen/export.py      ONNX export, graph checks and numerical parity
lutgen/lut.py         Trilinear interpolation and LUT regularizers
web/                 Browser inference, preview, controls and exports
public/models/       Trained ONNX, metadata and evaluation report
public/demo/         Attributed research example
scripts/             Local ONNX Runtime asset preparation
tests/               LUT math, model invariants and export checks
```

Inputs are two RGB `[1, 3, 128, 128]` tensors in `[0,1]`. Output is
`[1, 4096, 3]`, with red varying fastest, then green, then blue. WebGL 2 renders
the LUT using explicit trilinear interpolation on a float 3D texture. The
inference network uses ONNX opset 17 and simple operators supported by WebGPU.

## Validation

```sh
uv run python -m pytest -q
npm test
npm run build
```

ONNX export also checks PyTorch/ONNX numerical parity. Browser observations and
the validation inventory are in [docs/VALIDATION.md](docs/VALIDATION.md).

## References

- Shin et al., [Video Color Grading via Look-Up Table Generation](https://arxiv.org/abs/2508.00548), ICCV 2025.
  [Author implementation](https://github.com/seunghyuns98/VideoColorGrading).
- Martin, Fowlkes, Tal, Malik, [A Database of Human Segmented Natural Images and its
  Application to Evaluating Segmentation Algorithms and Measuring Ecological Statistics](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/), ICCV 2001.
