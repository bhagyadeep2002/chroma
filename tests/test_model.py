import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from lutgen.data import grade, random_parameters
from lutgen.lut import apply_lut, identity_lut, regularization
from lutgen.model import CompactLUT


def test_identity_interpolation_and_cube_axis_order():
    image = torch.rand(2, 3, 17, 19)
    image[0, :, 0, 0] = torch.tensor([0.0, 0.5, 1.0])
    lut = identity_lut()
    torch.testing.assert_close(apply_lut(image, lut), image, atol=2e-7, rtol=2e-6)
    torch.testing.assert_close(lut[0, 1], torch.tensor([1 / 15, 0.0, 0.0]))
    torch.testing.assert_close(lut[0, 16], torch.tensor([0.0, 1 / 15, 0.0]))
    torch.testing.assert_close(lut[0, 256], torch.tensor([0.0, 0.0, 1 / 15]))


def test_trilinear_lut_supports_learning():
    lut = identity_lut().requires_grad_()
    image = torch.rand(1, 3, 9, 11)
    result = apply_lut(image, lut)
    result.square().mean().backward()
    assert lut.grad is not None and torch.isfinite(lut.grad).all()
    assert lut.grad.abs().sum() > 0


def test_equal_inputs_are_exact_identity_for_arbitrary_weights():
    model = CompactLUT().eval()
    image = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.2, 0.2)
        result = model(image, image)
    torch.testing.assert_close(result, identity_lut().expand(2, -1, -1), rtol=0, atol=0)


def test_synthetic_grade_matches_ground_truth_lut():
    parameters = random_parameters(2, torch.Generator().manual_seed(23))
    image = torch.rand(2, 3, 16, 16)
    target = grade(identity_lut().expand(2, -1, -1).transpose(1, 2), parameters).transpose(1, 2)
    # A finite LUT approximates the analytic transform near clipping boundaries.
    error = (apply_lut(image, target) - grade(image, parameters)).abs()
    assert error.mean() < 0.0015
    assert error.max() < 0.025


def test_identity_is_smooth_and_monotone():
    smooth, monotone = regularization(identity_lut())
    assert smooth < 1e-12 and monotone == 0


def test_shipped_checkpoint_and_onnx_match_training():
    root = Path("public/models")
    metadata = json.loads((root / "metadata.json").read_text())
    model_bytes = (root / "compact-lut.onnx").read_bytes()
    assert hashlib.sha256(model_bytes).hexdigest() == metadata["sha256"]
    assert metadata["trained"] and metadata["training_step"] > 0
    assert metadata["report"]["test"]["mse_reduction_vs_identity"] > 0.5
    session = ort.InferenceSession(str(root / "compact-lut.onnx"), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(11)
    source = rng.random((1, 3, 128, 128), dtype=np.float32)
    identity = session.run(None, {"source": source, "reference": source})[0]
    np.testing.assert_allclose(identity, identity_lut().numpy(), atol=1e-6)
    reference = np.clip(source * np.array([1.12, 0.95, 0.85], dtype=np.float32)[None, :, None, None], 0, 1)
    predicted = session.run(None, {"source": source, "reference": reference})[0]
    assert predicted.shape == (1, 4096, 3)
    assert np.isfinite(predicted).all() and predicted.min() >= 0 and predicted.max() <= 1
    assert np.mean(np.abs(predicted - identity)) > 0.005
