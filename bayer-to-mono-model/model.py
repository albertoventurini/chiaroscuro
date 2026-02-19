"""BayerToMonoNet: 4 half-res Bayer planes → 1 full-res luminance.

Conditioned on (w_R, w_G, w_B) colour filter weights via FiLM layers,
so a single model handles any B&W filter (neutral, yellow, orange, red, etc.).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation: scale and shift feature maps
    based on a conditioning vector."""

    def __init__(self, num_features: int, cond_dim: int):
        super().__init__()
        self.gamma_fc = nn.Linear(cond_dim, num_features)
        self.beta_fc = nn.Linear(cond_dim, num_features)
        # Initialise gamma to 1, beta to 0 (identity at init)
        nn.init.ones_(self.gamma_fc.bias)
        nn.init.zeros_(self.gamma_fc.weight)
        nn.init.zeros_(self.beta_fc.bias)
        nn.init.zeros_(self.beta_fc.weight)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W), cond: (B, cond_dim)
        gamma = self.gamma_fc(cond).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = self.beta_fc(cond).unsqueeze(-1).unsqueeze(-1)
        return gamma * x + beta


class FiLMResBlock(nn.Module):
    """Residual block with FiLM conditioning on both conv layers.

    Structure: conv → FiLM → ReLU → conv → FiLM → ReLU + skip
    """

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.film1 = FiLMLayer(channels, cond_dim)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.film2 = FiLMLayer(channels, cond_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.film1(h, cond)
        h = F.leaky_relu(h, 0.1)
        h = self.conv2(h)
        h = self.film2(h, cond)
        h = F.leaky_relu(h + x, 0.1)  # residual connection
        return h


class BayerToMonoNet(nn.Module):
    """Quality-first CNN: 4 half-res Bayer planes → 1 full-res luminance.

    Architecture:
        1×1 projection (4 → channels)
        N ResBlocks (conv+FiLM+ReLU+conv+FiLM+ReLU+skip)
        PixelShuffle(2)  (upscale to full-res)
        Conv2d(1×1)      (project to scalar luminance)
    """

    def __init__(self, channels: int = 128, cond_dim: int = 3,
                 num_blocks: int = 4):
        super().__init__()

        # 1×1 projection from 4 Bayer planes to feature channels
        self.proj = nn.Conv2d(4, channels, 1)

        # Residual blocks
        self.blocks = nn.ModuleList([
            FiLMResBlock(channels, cond_dim)
            for _ in range(num_blocks)
        ])

        # PixelShuffle: channels → channels//4 at 2× resolution
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=2)
        shuffle_out = channels // 4  # 128 // 4 = 32

        # Final 1×1 conv to produce scalar luminance
        self.head = nn.Conv2d(shuffle_out, 1, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:    (B, 4, H/2, W/2) — packed Bayer half-res planes
            cond: (B, 3) — [w_R, w_G, w_B]

        Returns:
            (B, 1, H, W) — predicted luminance at full resolution
        """
        h = F.leaky_relu(self.proj(x), 0.1)

        for block in self.blocks:
            h = block(h, cond)

        h = self.pixel_shuffle(h)  # (B, 32, H, W)
        h = self.head(h)           # (B, 1, H, W)
        return h
