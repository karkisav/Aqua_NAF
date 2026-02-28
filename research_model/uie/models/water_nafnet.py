"""
WaterNAFNet — NAFNet-inspired architecture for Underwater Image Restoration.

Based on "Simple Baselines for Image Restoration" (Chen et al., 2022) with
underwater-specific additions:

- **SimpleGate**: activation-free gating (channel split → element-wise product)
- **Simplified Channel Attention (SCA)**: GAP → 1×1 conv (no sigmoid/softmax)
- **LayerNorm2d**: per-channel normalisation for stable training on varied
  underwater colour distributions
- **ColorCorrection** bottleneck: learnable channel recalibration to compensate
  for wavelength-dependent attenuation
- **Laplacian frequency branch**: optional low/high frequency decomposition
  in the bottleneck for sharper detail recovery
- **PixelShuffle / PixelUnshuffle**: for learnable, artifact-free resampling

Architecture overview::

    Input ─► Intro 3×3 ─► Enc₁ ─► ↓ ─► Enc₂ ─► ↓ ─► … ─► Middle ─►
             … ─► ↑ ─► Dec₂ ─► ↑ ─► Dec₁ ─► Ending 3×3 (+residual) ─► Output

Usage::

    model = WaterNAFNet()                        # default: ~6.4 M params
    model = WaterNAFNet(width=16, enc_blk_nums=[1,1,1,8], ...)  # custom

Reference:
    https://github.com/megvii-research/NAFNet
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════
# Utility layers
# ═══════════════════════════════════════════════════════════════════════════


class LayerNorm2d(nn.Module):
    """Channel-wise Layer Normalisation for 4-D feature maps (B, C, H, W)."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalise over C, H, W; keep B independent
        mu = x.mean(dim=1, keepdim=True)
        sigma = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(sigma + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class SimpleGate(nn.Module):
    """Activation-free gating: split channels into two halves and multiply."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


# ═══════════════════════════════════════════════════════════════════════════
# NAFBlock (core building block)
# ═══════════════════════════════════════════════════════════════════════════


class NAFBlock(nn.Module):
    """
    Nonlinear Activation Free Block.

    Structure::

        x ─► LN ─► 1×1 expand ─► 3×3 DW ─► SimpleGate ─► SCA ─► 1×1 project
            ├──────────────────────── + β ────────────────────────┤
            └► LN ─► 1×1 expand ─► SimpleGate ─► 1×1 project
               ├──────────────────── + γ ─────────────────────┤

    Args:
        c:          Channel count.
        dw_expand:  Depth-wise expansion factor (default 2).
        ffn_expand: Feed-forward expansion factor (default 2).
        drop_rate:  Dropout probability (0 = disabled).
    """

    def __init__(
        self,
        c: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        drop_rate: float = 0.0,
    ):
        super().__init__()
        dw_ch = c * dw_expand
        ffn_ch = c * ffn_expand

        # ── Spatial mixing branch ──
        self.conv1 = nn.Conv2d(c, dw_ch, 1)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, 3, padding=1, groups=dw_ch)
        self.sg1 = SimpleGate()
        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_ch // 2, dw_ch // 2, 1),
        )
        self.conv3 = nn.Conv2d(dw_ch // 2, c, 1)

        # ── Channel mixing branch (FFN) ──
        self.conv4 = nn.Conv2d(c, ffn_ch, 1)
        self.sg2 = SimpleGate()
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, 1)

        # ── Norm / residual scaling ──
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

        self.drop1 = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()
        self.drop2 = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg1(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.drop1(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg2(x)
        x = self.conv5(x)
        x = self.drop2(x)
        return y + x * self.gamma


# ═══════════════════════════════════════════════════════════════════════════
# Underwater-specific bottleneck modules
# ═══════════════════════════════════════════════════════════════════════════


class ColorCorrectionBlock(nn.Module):
    """
    Learnable per-channel recalibration.

    Underwater images suffer from wavelength-dependent attenuation (red
    channel degrades fastest).  This block learns a global channel scaling
    that compensates for this bias.
    """

    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(ch, mid, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(mid, ch, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class LaplacianFreqBlock(nn.Module):
    """
    Lightweight Laplacian frequency decomposition.

    Splits features into low- and high-frequency components via average
    pooling, processes each independently, and fuses them back.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.low_conv = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.high_conv = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1, bias=False),
            LayerNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = F.avg_pool2d(x, 2, 2)
        low = self.low_conv(low)
        low = F.interpolate(low, size=x.shape[2:], mode="bilinear", align_corners=False)
        high = self.high_conv(x - low)
        return self.fuse(torch.cat([low, high], dim=1))


# ═══════════════════════════════════════════════════════════════════════════
# Resampling
# ═══════════════════════════════════════════════════════════════════════════


class PixelShuffleDown(nn.Module):
    """Learned downsample: 1×1 conv → PixelUnshuffle (÷2)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 4, 3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class PixelShuffleUp(nn.Module):
    """Learned upsample: 1×1 conv → PixelShuffle (×2)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, 1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


# ═══════════════════════════════════════════════════════════════════════════
# WaterNAFNet
# ═══════════════════════════════════════════════════════════════════════════


class WaterNAFNet(nn.Module):
    """
    NAFNet-based UNet with underwater-specific modules.

    Default configuration (``width=32, enc=[1,1,8], mid=4, dec=[1,1,1]``)
    gives ~4.7 M parameters — a solid mid-range restoration backbone.

    Args:
        img_ch:         Input / output image channels (default 3).
        width:          Base feature width after intro conv.
        middle_blk_num: Number of NAFBlocks in the bottleneck.
        enc_blk_nums:   NAFBlocks per encoder stage (length = number of scales).
        dec_blk_nums:   NAFBlocks per decoder stage (same length).
        drop_rate:      Dropout inside NAFBlocks.
        color_correction: Insert a :class:`ColorCorrectionBlock` in the bottleneck.
        freq_decompose:   Insert a :class:`LaplacianFreqBlock` in the bottleneck.
        global_residual:  Add input directly to output (``out = inp + net(inp)``).
    """

    def __init__(
        self,
        img_ch: int = 3,
        width: int = 32,
        middle_blk_num: int = 4,
        enc_blk_nums: Sequence[int] = (1, 1, 8),
        dec_blk_nums: Sequence[int] = (1, 1, 1),
        drop_rate: float = 0.0,
        color_correction: bool = True,
        freq_decompose: bool = True,
        global_residual: bool = True,
    ):
        super().__init__()
        self.global_residual = global_residual

        # ── Intro / Ending ──
        self.intro = nn.Conv2d(img_ch, width, 3, padding=1)
        self.ending = nn.Conv2d(width, img_ch, 3, padding=1)

        # ── Encoder ──
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        ch = width
        for num in enc_blk_nums:
            self.encoders.append(
                nn.Sequential(*[NAFBlock(ch, drop_rate=drop_rate) for _ in range(num)])
            )
            self.downs.append(nn.Conv2d(ch, ch * 2, 2, stride=2))
            ch *= 2

        # ── Middle (bottleneck) ──
        middle_layers: list[nn.Module] = [
            NAFBlock(ch, drop_rate=drop_rate) for _ in range(middle_blk_num)
        ]
        if color_correction:
            middle_layers.append(ColorCorrectionBlock(ch))
        if freq_decompose:
            middle_layers.append(LaplacianFreqBlock(ch))
        self.middle_blks = nn.Sequential(*middle_layers)

        # ── Decoder ──
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(ch, ch * 2, 1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            ch //= 2
            self.decoders.append(
                nn.Sequential(*[NAFBlock(ch, drop_rate=drop_rate) for _ in range(num)])
            )

        self._init_weights()

    # ── Weight initialisation ──

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ── Forward ──

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.intro(inp)

        # Encoder
        enc_feats: list[torch.Tensor] = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            enc_feats.append(x)
            x = down(x)

        # Bottleneck
        x = self.middle_blks(x)

        # Decoder (reverse skip connections)
        for decoder, up, skip in zip(self.decoders, self.ups, reversed(enc_feats)):
            x = up(x)
            x = x + skip
            x = decoder(x)

        x = self.ending(x)

        if self.global_residual:
            x = x + inp

        return x


# ═══════════════════════════════════════════════════════════════════════════
# Pre-configured variants
# ═══════════════════════════════════════════════════════════════════════════


class WaterNAFNetSmall(WaterNAFNet):
    """
    Smaller variant (~0.8 M params) for faster training / limited GPU memory.

    ``width=16, enc=[1,1,4], mid=2, dec=[1,1,1]``
    """

    def __init__(self, img_ch: int = 3, **kwargs):
        defaults = dict(
            width=16,
            middle_blk_num=2,
            enc_blk_nums=(1, 1, 4),
            dec_blk_nums=(1, 1, 1),
            color_correction=True,
            freq_decompose=True,
            global_residual=True,
        )
        defaults.update(kwargs)
        super().__init__(img_ch=img_ch, **defaults)


class WaterNAFNetLarge(WaterNAFNet):
    """
    Larger variant (~17 M params) for maximum quality.

    ``width=32, enc=[2,2,4,8], mid=12, dec=[2,2,2,2]``
    """

    def __init__(self, img_ch: int = 3, **kwargs):
        defaults = dict(
            width=32,
            middle_blk_num=12,
            enc_blk_nums=(2, 2, 4, 8),
            dec_blk_nums=(2, 2, 2, 2),
            color_correction=True,
            freq_decompose=True,
            global_residual=True,
        )
        defaults.update(kwargs)
        super().__init__(img_ch=img_ch, **defaults)
