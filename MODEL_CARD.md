# Compact LUT v1

## Intended use

Browser-based, reference-guided SDR color grading research. This checkpoint is
a locally trained compact alternative to Shin et al.'s video grading model.
It uses their single-LUT workflow but **does not implement GS-Extractor or
L-Diffuser**, use diffusion, inherit their pretrained weights, or reproduce
their reported quality. No teacher distillation has been performed.

The model learns synthetic color transformations on natural photographs. It
works best when source and reference depict related scenes. Reference content
and lighting changes can be mistaken for a desired grade. It has no semantic
scene matching, CLIP encoder, text prompting, film-style supervision, HDR/log
conversion or scene-cut detection.

## Architecture

- 53,728 trainable parameters, float32; exported ONNX size 482,570 bytes.
- Shared CNN: 3→16 (5×5, stride 2), 16→32 and 32→64 (3×3, stride 2), ReLU,
  global average pooling. Per-channel first, second and third RGB moments are
  concatenated to the 64 learned features, giving 73 features per image.
- A bias-free 146→128→64→39 MLP conditions on feature differences and their
  product with summed features. It predicts 39 coefficients for a smooth cubic
  polynomial basis in RGB. The decoded residual is added to an identity LUT
  and clipped to `[0,1]`.
- A single explicit 16³ RGB LUT is generated per source/reference pair. The
  exact identity LUT is guaranteed when source and reference tensors are equal.
- This constrained decoder trades diffusion's expressive capacity for small
  size, smooth outputs, low training cost, and simple WebGPU-compatible ops.

## Training and data

Trained from random initialization on this Apple Silicon Mac using MPS, seed
42, 3,000 AdamW steps, batch size 16, cosine learning rate 0.001→0.0001. The
measured training and evaluation run took 174.5 seconds. Runtime is specific to
this machine and concurrent workload; it is not a browser performance promise.

BSDS300 supplies 180 training and 20 validation photographs, split from the
official 200 training images by sorted index modulo 10. The official 100 test
photographs are kept separate. Source images are resized to 128×128. Reference
images are different overlapping crops of the same photograph, then graded
with sampled exposure, contrast, saturation, RGB white balance and split-tone
parameters. The exact transform is also evaluated on the RGB lattice to provide
the target LUT. Ten percent of generated examples use an identity transform.

Loss: LUT MSE + 0.5×reconstruction MSE on 24×24 source thumbnails +
0.05×LUT curvature + 0.1×channel monotonicity penalty. The best checkpoint is
selected by validation reconstruction MSE every 500 steps.

The dataset permits non-commercial research and educational use; see
[Berkeley's dataset page](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/).
The checkpoint and supplied examples are presented as a research demo, not
cleared for commercial deployment. Dataset provenance and downloaded archive
checksum are recorded locally. No source training photographs are uploaded.

## Evaluation

Final evaluation uses 200 randomly sampled synthetic-grade pairs drawn from
the 100 held-out test photographs, seed 20261019. The reference is a related
crop of the same photograph. Reconstruction metrics are calculated on
**32×32 thumbnails**, and use mean RGB squared error over all evaluated pixels.
The target reconstruction applies the ground-truth LUT with trilinear sampling.

| Metric | Compact LUT | Unchanged source |
| --- | ---: | ---: |
| RGB reconstruction MSE | 0.0007302 | 0.0077550 |
| PSNR derived from aggregate MSE | 31.37 dB | 21.10 dB |
| Relative MSE reduction | 90.58% | — |

LUT MSE: 0.002233. These metrics measure recovery of the sampled synthetic
grades, not similarity to an artistic reference from another scene. They are
not comparable to the paper's metrics, datasets, resolution or protocol.
No user study or general cross-scene grading benchmark has been performed.

ONNX export passed graph validation and matched PyTorch across five random
input pairs with maximum absolute error `2.07685e-7`. ONNX/WebGPU and the
complete UI were exercised in desktop Chrome, with a separate CPU fallback
check. Details and export rendering checks are in [docs/VALIDATION.md](docs/VALIDATION.md).

## Artifacts and next steps

- `public/models/compact-lut.onnx`: trained browser model.
- `public/models/metadata.json`: input/output contract, model hash and metrics.
- `public/models/training-report.json`: recorded training/test result.
- Local checkpoints: `runs/compact-v1/best.pt` and `last.pt` (ignored by Git).

To pursue the paper's artistic qualities, collect licensed professional-grade
reference/target pairs or distill outputs from its pretrained teacher on a
larger, diverse video corpus. Retraining this compact architecture on those
targets and evaluating across different scenes is a separate experiment; no
quality gain from that work is claimed by this checkpoint.
