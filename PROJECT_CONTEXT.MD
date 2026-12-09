# Project context

## Purpose and decision

Build a reference-guided video LUT generator with browser inference, inspired by
Shin et al., “Video Color Grading via Look-Up Table Generation” (ICCV 2025).
The user chose a compact model trained locally, then exported for WebGPU, after
reviewing the original diffusion architecture's resource requirements. This
implementation replaces the original model; no paper-quality equivalence is claimed.

## Application

Chroma is intended as a free FastAPI application on Cloudflare's Free plan.
The browser compares a source and a reference image to generate a LUT.
The **Use one LUT for all images** checkbox selects between generating one
LUT from a chosen source and generating a LUT for every source. Users can
preview any image and export its PNG or LUT. Saved presets store the LUT and
intensity in browser local storage and can grade a new batch without a reference.

`backend/` contains the FastAPI application and Python Worker deployment.
Cloudflare routes `/api/*` to FastAPI and serves the Vite output, model, and
WASM directly from static assets. There is no database or media upload API.
The Worker uses a separate Python environment from model training.

DNG source photos are developed on device with LibRaw WASM 1.6.0. The app
loads the decoder on demand and runs RAW development in a browser worker,
using the camera white balance and full image dimensions to produce 8-bit
sRGB. A failed decode reports an error. The embedded preview is not used
for grading. PNG export caps the longest edge at 4096 pixels. DNG input is
live on Cloudflare Workers. The About panel links the decoder source and
third-party license notices.

## Implementation

- Python/PyTorch 2.8 training with MPS, CUDA or CPU; Python 3.12–3.13 dependencies
  are defined in `pyproject.toml` and locked with uv.
- `lutgen/model.py`: 53,728-parameter shared CNN and RGB-moment encoder, conditional
  MLP, smooth polynomial decoder producing an explicit 16³ RGB LUT. Identical
  source/reference tensors produce exactly the identity LUT.
- `lutgen/data.py`, `train.py`, `export.py`: dataset preparation, synthetic grade
  supervision, validation/checkpoints, final evaluation and ONNX export/parity.
- Vite 7 / vanilla JavaScript interface in `web/`, with ONNX Runtime Web 1.23.2
  WebGPU inference and explicit local WASM CPU fallback. WebGL 2 applies the LUT
  to frames. No backend inference or media uploads.
- The responsive color-grading workspace uses shared light and dark CSS colors
  and a neutral preview surround in both themes. The theme defaults to System.
  Explicit Light and Dark selections are saved in browser local storage.
- Features: image/video source, reference image, manual source-frame selection,
  before/after divider, strength, .cube, PNG and real-time video exports, export
  cancellation, attributed sample pair, model information/report. The comparison
  slider follows the displayed image or video bounds when the preview has black bars.
  Video export uses native media capture including audio; browser/codec support varies.
  Local video loading waits for a decoded frame across multiple readiness
  events and reports a timeout or codec error when a frame cannot be opened.
- `public/models/` contains the trained ONNX (482,570 bytes), metadata, model hash,
  provenance and report. Runtime WASM assets are copied from npm dependencies by
  `scripts/copy-runtime.mjs`; no inference CDN is required. Fonts are optional
  Google Fonts with local fallbacks.

## Training and measured state

- Local run: 3,000 steps, batch 16, seed 42, MPS, 174.5 seconds including evaluation.
- BSDS300: 180 training / 20 validation photographs from the official train split;
  100 official test photographs reserved for final evaluation. Data permits
  non-commercial research and education; this checkpoint is a research demo.
- Supervision uses known exposure/contrast/saturation/balance/split-tone grades,
  with related reference crops. No teacher distillation or professional film grades.
- Final test: 200 sampled synthetic pairs, reconstruction on 32×32 thumbnails;
  31.37 dB PSNR versus 21.10 dB unchanged, 90.58% MSE reduction. These results do
  not measure artistic transfer across unrelated scenes or match the paper's protocol.
- ONNX/PyTorch maximum absolute error: 2.07685e-7. WebGPU and CPU browser generation,
  exports, audio, invalid inputs, replacement states and mobile layout were checked
  in Chrome. Python/JS tests and validation records live in `tests/` and `docs/`.
- Ignored local `data/` and `runs/compact-v1/` retain the downloaded corpus,
  provenance, logs and resumable best/last checkpoints. Exported weights are tracked.

## Running and limitations

- `npm ci && npm run dev` serves the app at the printed loopback URL.
- `uv sync --locked`, then `uv run python -m lutgen.data`, `lutgen.train`, and
  `lutgen.export` prepare data, retrain and export. See `README.md` and `MODEL_CARD.md`.
- Display RGB/SDR only; no log/HDR pipeline, CLIP/semantic matching, text prompting,
  automatic scene cuts or evidence of paper-level mood/style transfer. Larger
  licensed datasets and/or teacher supervision are future work.
- `npm run build` produces the static `dist/` assets. Run `uv run --locked
  pywrangler dev` from `backend/` to serve the full application locally.
  The noncommercial research demo is deployed on Cloudflare Workers at
  https://chroma-lut.pbhagyadeep.workers.dev. Wrangler OAuth needed
  `workers_scripts:write` in addition to `workers:write` for deployment.
