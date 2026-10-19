"""Train locally on CPU, Apple MPS, or CUDA. Checkpoints include RNG state."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import DATA_HOME, load_images, make_batch
from .lut import apply_lut, identity_lut, regularization
from .model import CompactLUT


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


@torch.no_grad()
def evaluate(model, images, device, batches=12, batch_size=8, seed=90210):
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    lut_mse, pixel_mse, baseline_mse = [], [], []
    for _ in range(batches):
        source, reference, target = make_batch(images, batch_size, generator, device)
        predicted = model(source, reference)
        thumbnail = F.interpolate(source, (32, 32), mode="bilinear", align_corners=False)
        expected = apply_lut(thumbnail, target)
        lut_mse.append(F.mse_loss(predicted, target).item())
        pixel_mse.append(F.mse_loss(apply_lut(thumbnail, predicted), expected).item())
        baseline_mse.append(F.mse_loss(thumbnail, expected).item())
    model.train()
    pixel_error, baseline = float(np.mean(pixel_mse)), float(np.mean(baseline_mse))
    return {"lut_mse": float(np.mean(lut_mse)), "image_mse": pixel_error,
            "image_psnr_db": -10 * math.log10(max(pixel_error, 1e-12)),
            "identity_image_mse": baseline, "identity_psnr_db": -10 * math.log10(max(baseline, 1e-12)),
            "mse_reduction_vs_identity": 1 - pixel_error / max(baseline, 1e-12)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=DATA_HOME / "BSDS300/images")
    parser.add_argument("--output", type=Path, default=Path("runs/compact-v1"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch-size must be positive")
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    generator = torch.Generator().manual_seed(args.seed)
    model = CompactLUT().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    training = load_images(args.images, "train")
    validation = load_images(args.images, "validation")
    args.output.mkdir(parents=True, exist_ok=True)
    start_step, best = 0, float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["rng_state"])
        start_step, best = checkpoint["step"], checkpoint["best_validation_mse"]
    started = time.monotonic()
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"device_used": str(device), "parameters": sum(p.numel() for p in model.parameters()),
                   "training_images": len(training), "validation_images": len(validation),
                   "supervision": "Synthetic color transforms on natural photographs; no teacher distillation"})
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config), flush=True)
    history_path = args.output / "history.jsonl"
    model.train()
    for step in range(start_step + 1, args.steps + 1):
        source, reference, target = make_batch(training, args.batch_size, generator, device)
        predicted = model(source, reference)
        thumbnail = F.interpolate(source, (24, 24), mode="bilinear", align_corners=False)
        image_loss = F.mse_loss(apply_lut(thumbnail, predicted), apply_lut(thumbnail, target))
        smooth, monotone = regularization(predicted)
        loss = F.mse_loss(predicted, target) + image_loss * 0.5 + smooth * 0.05 + monotone * 0.1
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = 0.0001 + 0.0009 * (1 + math.cos(math.pi * step / args.steps)) / 2
        if step % 100 == 0 or step == 1:
            row = {"step": step, "loss": loss.item(), "elapsed_seconds": round(time.monotonic() - started, 2)}
            print(json.dumps(row), flush=True)
            with history_path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
        if step % 500 == 0 or step == args.steps:
            metrics = evaluate(model, validation, device)
            improved = metrics["image_mse"] < best
            best = min(best, metrics["image_mse"])
            checkpoint = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                          "optimizer": optimizer.state_dict(), "step": step,
                          "rng_state": generator.get_state(), "best_validation_mse": best,
                          "config": config, "validation": metrics}
            torch.save(checkpoint, args.output / "last.pt")
            if improved:
                torch.save(checkpoint, args.output / "best.pt")
            row = {"step": step, "validation": metrics, "best": improved}
            print(json.dumps(row), flush=True)
            with history_path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
    best_checkpoint = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best_checkpoint["model"])
    # Official test images are opened only after model selection is complete.
    test_images = load_images(args.images, "test")
    metrics = evaluate(model, test_images, device, batches=25, seed=20261019)
    report = {"training": config, "selected_step": best_checkpoint["step"],
              "validation": best_checkpoint["validation"], "test": metrics,
              "test_examples": 200, "test_protocol": "Synthetic grades; different crop of the same held-out photograph",
              "metric_resolution": [32, 32], "available_test_photographs": len(test_images),
              "limitations": ["Not the original diffusion model", "No paper-quality or cross-scene transfer claim",
                              "BSDS300 data is for non-commercial research/education"],
              "elapsed_seconds": round(time.monotonic() - started, 2)}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
