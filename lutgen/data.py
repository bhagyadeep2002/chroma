"""Natural-image training data and reproducible synthetic grade supervision."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image, ImageOps
import requests
import torch

from .lut import identity_lut
from .model import INPUT_SIZE

DATA_URL = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/BSDS300-images.tgz"
DATA_HOME = Path("data/bsds300")


def download(destination: Path = DATA_HOME):
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "images.tgz"
    if not (destination / "BSDS300/images/train").is_dir():
        print("Downloading BSDS300 images (22 MB), for non-commercial research/education.", flush=True)
        with requests.get(DATA_URL, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with archive.open("wb") as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        with tarfile.open(archive) as tar:
            tar.extractall(destination, filter="data")
        (destination / "provenance.json").write_text(json.dumps({
            "url": DATA_URL, "sha256": digest,
            "terms": "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/",
            "usage": "Non-commercial research and educational purposes",
        }, indent=2) + "\n")
        archive.unlink()
    print(destination / "BSDS300/images", flush=True)


def load_images(root: Path, split: str) -> torch.Tensor:
    """Use 180 official training images, 20 validation, and 100 final test images."""
    if split == "test":
        files = sorted((root / "test").glob("*.jpg"))
    else:
        files = sorted((root / "train").glob("*.jpg"))
        files = files[::10] if split == "validation" else [f for i, f in enumerate(files) if i % 10]
    if not files:
        raise ValueError(f"No {split} images found under {root}; run python -m lutgen.data")
    images = []
    for path in files:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
            images.append(torch.from_numpy(np.array(image, dtype=np.float32) / 255).permute(2, 0, 1))
    return torch.stack(images)


def random_parameters(batch: int, generator: torch.Generator) -> torch.Tensor:
    return torch.rand(batch, 12, generator=generator) * 2 - 1


def grade(image: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
    """Bounded exposure, contrast, saturation, white balance and split toning.

    The same transform is applied to a reference photograph and an RGB lattice
    to supply an explicit ground-truth LUT, rather than a preset class label.
    """
    p = parameters.to(image.device)
    shape = (image.shape[0], 3) + (1,) * (image.ndim - 2)
    scalar_shape = (image.shape[0], 1) + (1,) * (image.ndim - 2)
    exposure = (p[:, 0] * 0.35).exp2().reshape(scalar_shape)
    contrast = (1 + p[:, 1] * 0.3).reshape(scalar_shape)
    saturation = (1 + p[:, 2] * 0.4).reshape(scalar_shape)
    balance = (p[:, 3:6] * 0.055).reshape(shape)
    shadows = (p[:, 6:9] * 0.10).reshape(shape)
    highlights = (p[:, 9:12] * 0.10).reshape(shape)
    result = (image * exposure - 0.5) * contrast + 0.5 + balance
    luma = result[:, 0:1] * 0.2126 + result[:, 1:2] * 0.7152 + result[:, 2:3] * 0.0722
    result = luma + saturation * (result - luma)
    result = result + shadows * (1 - image).square() + highlights * image.square()
    return result.clamp(0, 1)


def make_batch(images: torch.Tensor, batch: int, generator: torch.Generator, device: torch.device,
               crop: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    indices = torch.randint(len(images), (batch,), generator=generator)
    source = images[indices].to(device)
    parameters = random_parameters(batch, generator).to(device)
    # Identity examples prevent edits caused merely by a content crop.
    parameters[torch.rand(batch, generator=generator).to(device) < 0.1] = 0
    reference = source
    if crop:
        # A shared crop direction per batch avoids expensive per-sample copies.
        offset = int(torch.randint(0, 17, (), generator=generator))
        reference = torch.nn.functional.interpolate(reference[:, :, offset:112 + offset, :112],
                                                   size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
    reference = grade(reference, parameters)
    target = grade(identity_lut().to(device).expand(batch, -1, -1).transpose(1, 2), parameters).transpose(1, 2)
    return source, reference, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, default=DATA_HOME)
    download(parser.parse_args().destination)
