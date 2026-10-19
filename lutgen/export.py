"""Export trained weights and compare ONNX inference with PyTorch."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .model import CompactLUT, INPUT_SIZE, LUT_SIZE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/compact-v1/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("public/models"))
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = CompactLUT().eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "compact-lut.onnx"
    generator = torch.Generator().manual_seed(123)
    example = tuple(torch.rand(1, 3, INPUT_SIZE, INPUT_SIZE, generator=generator) for _ in range(2))
    torch.onnx.export(model, example, str(destination), input_names=["source", "reference"],
                      output_names=["lut"], opset_version=17, dynamo=False)
    graph = onnx.load(destination)
    onnx.checker.check_model(graph, full_check=True)
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    errors = []
    for _ in range(5):
        source, reference = (torch.rand(1, 3, INPUT_SIZE, INPUT_SIZE, generator=generator) for _ in range(2))
        with torch.no_grad():
            expected = model(source, reference).numpy()
        actual = session.run(None, {"source": source.numpy(), "reference": reference.numpy()})[0]
        errors.append(float(np.max(np.abs(expected - actual))))
    if max(errors) > 1e-5:
        raise RuntimeError(f"ONNX parity failed: {max(errors)}")
    report_path = args.checkpoint.parent / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else None
    metadata = {
        "name": "Compact LUT", "version": 1, "architecture": "Siamese CNN with polynomial LUT decoder",
        "parameters": sum(p.numel() for p in model.parameters()),
        "input_size": INPUT_SIZE, "lut_size": LUT_SIZE,
        "input_names": ["source", "reference"], "output_name": "lut",
        "output_shape": [1, LUT_SIZE**3, 3], "lut_order": "red fastest, green, blue; interleaved RGB",
        "color_space": "Display RGB [0,1]; not a camera-log or HDR transform",
        "training_step": checkpoint["step"], "trained": True,
        "supervision": checkpoint["config"]["supervision"],
        "bytes": destination.stat().st_size, "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "onnx_opset": 17, "onnx_parity_max_abs_error": max(errors),
        "onnx_operators": sorted({node.op_type for node in graph.graph.node}),
        "report": report,
    }
    provenance_path = Path("data/bsds300/provenance.json")
    if provenance_path.exists():
        metadata["dataset_provenance"] = json.loads(provenance_path.read_text())
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if report_path.exists():
        shutil.copy2(report_path, args.output / "training-report.json")
    print(json.dumps({k: v for k, v in metadata.items() if k != "report"}, indent=2))


if __name__ == "__main__":
    main()
