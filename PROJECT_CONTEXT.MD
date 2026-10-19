# Project context

## Purpose

Build a web interface recreating reference-based video color grading from Shin et al., “Video Color Grading via Look-Up Table Generation” (ICCV 2025). The first requested step is an assessment of whether inference and video processing can run entirely in the client browser.

## Current state

- Git is initialized. The repository contains agent instructions and this context file; no application source exists yet.
- No programming language, framework, build system, or test commands have been selected.
- `AGENTS.md` contains the session instructions for maintaining this file and committing completed changes.

## Reference implementation and feasibility

- Paper: https://arxiv.org/html/2508.00548v1 (author preprint; the supplied CVF PDF returned HTTP 403 during research).
- Author code: https://github.com/seunghyuns98/VideoColorGrading; pretrained weight download is linked in its README. Weights have not been downloaded or evaluated.
- The method selects matching source/reference key frames with CLIP, generates a 16×16×16 RGB LUT using GS-Extractor and L-Diffuser, then applies that LUT throughout the video. The paper specifies 25 DDIM denoising steps.
- The released implementation uses Python/PyTorch, Stable Diffusion 1.5 components, CLIP, and custom reference attention. It is not a browser implementation.
- Browser LUT rendering and supported video export are feasible with browser graphics and media APIs. Full model inference would require a browser-compatible model port and device benchmarks; runtime, memory requirements, and output parity are unverified.

## Decisions and unknowns

- Required interface: web. Target devices and acceptable generation latency: unknown.
- Supported video formats, LUT formats, and processing approach: unknown.
- Technology stack and architecture: undecided. No choice between fully browser-based inference and a GPU backend has been made.
