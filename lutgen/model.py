"""Small Siamese encoder predicting a smooth, explicit 16³ color LUT.

This is a compact alternative inspired by the paper's reference conditioning
and single-LUT video workflow. It replaces GS-Extractor and L-Diffuser; it is
not the original paper architecture or a distilled teacher checkpoint.
"""

import torch
from torch import nn

from .lut import identity_lut

INPUT_SIZE = 128
LUT_SIZE = 16


class CompactLUT(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        # 64 learned features + 3 channel means, second and third moments.
        self.head = nn.Sequential(
            nn.Linear(146, 128, bias=False), nn.ReLU(),
            nn.Linear(128, 64, bias=False), nn.ReLU(),
            nn.Linear(64, 39, bias=False),
        )
        nn.init.normal_(self.head[-1].weight, std=0.001)
        identity = identity_lut(LUT_SIZE)
        r, g, b = (identity[0, :, c] - 0.5 for c in range(3))
        # A fixed smooth basis constrains unobserved colors without a large
        # dense 4096-cell output layer. All 39 coefficients are inferred.
        basis = torch.stack((torch.ones_like(r), r, g, b, r*r, g*g, b*b,
                             r*g, r*b, g*b, r*r*r, g*g*g, b*b*b))
        self.register_buffer("identity", identity)
        self.register_buffer("basis", basis)

    def features(self, image: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.encoder(image), image.mean((2, 3)),
                          (image * image).mean((2, 3)),
                          (image * image * image).mean((2, 3))), dim=1)

    def forward(self, source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        source_features, reference_features = self.features(source), self.features(reference)
        difference = reference_features - source_features
        condition = torch.cat((difference, difference * (reference_features + source_features)), dim=1)
        # Bias-free head guarantees an exactly identity LUT for identical inputs.
        coefficients = self.head(condition).reshape(-1, 3, 13)
        residual = torch.matmul(coefficients, self.basis).transpose(1, 2)
        return (self.identity + residual).clamp(0, 1)
