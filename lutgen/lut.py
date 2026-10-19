"""RGB LUT conventions shared by training, ONNX, WebGL, and .cube files.

Tables have shape [batch, size**3, 3], with red varying fastest, then green,
then blue. Input and output values are display RGB in [0, 1].
"""

import torch


def identity_lut(size: int = 16) -> torch.Tensor:
    axis = torch.linspace(0, 1, size)
    b, g, r = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack((r, g, b), -1).reshape(1, size**3, 3)


def apply_lut(image: torch.Tensor, lut: torch.Tensor, size: int = 16) -> torch.Tensor:
    """Differentiable trilinear interpolation, including on Apple MPS."""
    batch, _, height, width = image.shape
    positions = image.permute(0, 2, 3, 1).reshape(batch, -1, 3).clamp(0, 1) * (size - 1)
    lower = positions.floor().long().clamp(max=size - 2)
    weights = positions - lower
    result = torch.zeros_like(positions)
    for db in (0, 1):
        for dg in (0, 1):
            for dr in (0, 1):
                index = (lower[..., 2] + db) * size**2 + (lower[..., 1] + dg) * size + lower[..., 0] + dr
                color = torch.gather(lut.expand(batch, -1, -1), 1, index.unsqueeze(-1).expand(-1, -1, 3))
                weight = torch.ones_like(weights[..., :1])
                for channel, corner in enumerate((dr, dg, db)):
                    w = weights[..., channel:channel + 1]
                    weight = weight * (w if corner else 1 - w)
                result = result + weight * color
    return result.reshape(batch, height, width, 3).permute(0, 3, 1, 2)


def regularization(lut: torch.Tensor, size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    table = lut.reshape(-1, size, size, size, 3)
    smooth = lut.new_zeros(())
    monotone = lut.new_zeros(())
    # Curvature penalty preserves the slope of an identity LUT.
    for axis, channel in ((1, 2), (2, 1), (3, 0)):
        first = table.diff(dim=axis)
        smooth = smooth + first.diff(dim=axis).square().mean()
        monotone = monotone + torch.relu(-first[..., channel]).square().mean()
    return smooth, monotone
