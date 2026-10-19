# Validation inventory

## Required behavior

- Train a compact neural LUT predictor locally, save weights, and export ONNX.
- Run the exported model in the browser with WebGPU, with an explicit local CPU fallback.
- Show a generated grade on a photograph or video, compare it against the original,
  adjust intensity, and export a valid .cube and graded media.
- Keep media on the device. Clearly identify the compact model and its training limits.

## Checks

| Area | Functional check | Visual check |
| --- | --- | --- |
| Startup | Model loads and performs a warm-up; backend label is accurate | Empty editor, available controls and model status |
| Image | Source/reference load; generation changes output | Original/graded split tracks comparison slider |
| Intensity | Full, zero, and restored strength | Original image at zero intensity |
| LUT | Download contains 4096 red-fastest RGB rows; intensity is baked in | Export button becomes enabled after inference |
| Media | Download PNG; play, seek, generate and export a short video | Correct orientation/aspect, no overlay in export |
| Model info | Expand and collapse; report link resolves | Training scope and metrics are readable |
| Responsive | Desktop and mobile widths; no horizontal overflow | Core controls and text remain visible |
| Invalid input | Malformed image/video gives an error, preserves usable UI | Error remains legible |
| State replacement | Replace reference/source; old LUT/export is invalidated | Comparison labels disappear until regeneration |
| Privacy | No outgoing media requests during load/generation/export | Accurate files-stay-local statement |
| Fallback | Force unavailable WebGPU in a separate browser context | CPU label; generation still works locally |

## Evidence

Python tests cover LUT convention,
trilinear interpolation and gradients, identity invariance, supervision consistency,
smoothness, and shipped checkpoint integrity. JavaScript tests cover .cube ordering,
intensity baking, invalid model outputs and time formatting. Export checks ONNX
graph validity and numerical parity against PyTorch.

### Recorded results (2026-10-19)

- Training: 3,000 MPS steps completed in 174.5 seconds including evaluation.
  The selected checkpoint and final synthetic-grade metrics are in the shipped
  `public/models/training-report.json`. Metrics use 32×32 reconstructions, not
  full-resolution footage or the paper's evaluation protocol.
- ONNX: graph checker passed; five random-pair comparisons against PyTorch had
  maximum absolute error `2.076849341392517e-7`.
- Six Python and four JavaScript tests pass. Static production build passes.
- Chrome desktop: WebGPU session loaded and warmed up, generated a real sample
  LUT; a subsequent observed generation took 26 ms. Startup compilation was
  slower (about one second in an earlier run); these are observations on this
  machine, not device-independent benchmarks.
- In a separate browser context with WebGPU unavailable, the local CPU backend
  loaded and generated a sample look (observed 50 ms).
- Image/.cube flow: exported table contained 4,096 red-fastest RGB rows. The
  481×321 exported PNG matched independent Python trilinear application of the
  exported LUT to the source within `0.001961` maximum RGB error, consistent with
  8-bit quantization. Mean output change from the source was `0.03265`, verifying
  that inference and LUT rendering changed the image.
- Controls: zero/full/restored strength, comparison slider, source/reference
  replacement invalidation, about panel open/close, malformed image handling,
  video play/pause/seek and export cancellation were exercised through UI controls.
- Video: a two-second MP4 fixture with a moving marker and 440 Hz source audio
  was graded and exported. Exported audio decoded successfully with RMS `0.6606`
  (source RMS `0.7064`), confirming audible audio rather than a silent track.
  The exported WebM reimported and its initially absent duration was discovered.
- Layout: desktop 1440×1000 and mobile 390×844 initial and generated states were
  visually inspected. No horizontal overflow occurred; the mobile editor is
  intentionally scrollable. Text and primary controls remained visible, with no
  distorted preview or misplaced comparison divider. Exploratory input replacement,
  invalid files, cancellation and reimport uncovered issues that were corrected.
- Privacy: source code and exercised flows use only local file/blob handling;
  no media upload endpoint exists. Model/runtime/sample requests are same-origin;
  optional fonts are the only external resources used by the interface.

The in-app Browser backend was unavailable in this session, so browser QA used
the Playwright skill with installed desktop Chrome. Safari/Firefox, other GPUs,
long or high-resolution export, unsupported codecs and log/HDR workflows were
not verified. Screenshots and generated fixtures were temporary local QA artifacts.
