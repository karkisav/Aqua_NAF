"""
Common building blocks for underwater image enhancement models.

Contains reusable components:
- ConvINReLU: Conv → InstanceNorm → ReLU
- ResidualBlock: Residual connection with InstanceNorm
- LaplacianBlock: Frequency decomposition via Laplacian filtering
- ColorCorrection: Channel-wise color scaling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvINReLU(nn.Module):
    """Conv → InstanceNorm → ReLU"""

    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    """Residual block with InstanceNorm."""

    def __init__(self, ch):
        super().__init__()
        self.conv1 = ConvINReLU(ch, ch)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(ch, affine=True),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.conv2(self.conv1(x)))


class LaplacianBlock(nn.Module):
    """
    Simple frequency decomposition using Laplacian filtering.
    Lightweight and stable for student models.
    """

    def __init__(self, ch):
        super().__init__()
        self.low = nn.Conv2d(ch, ch, 3, 1, 1, bias=False)
        self.high = nn.Conv2d(ch, ch, 3, 1, 1, bias=False)
        self.fuse = ConvINReLU(ch * 2, ch)

    def forward(self, x):
        low = self.low(F.avg_pool2d(x, 2, 2))
        low = F.interpolate(low, size=x.shape[2:], mode="bilinear", align_corners=False)
        high = self.high(x - low)
        return self.fuse(torch.cat([low, high], dim=1))


class ColorCorrection(nn.Module):
    """Channel-wise color scaling (underwater color bias correction)."""

    def __init__(self, ch):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(ch, ch // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 4, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        g = torch.mean(x, dim=[2, 3], keepdim=True)
        scale = self.fc(g)
        return x * scale


class PixelAttention(nn.Module):
    """Spatial attention for varying underwater degradation."""

    def __init__(self, ch):
        super().__init__()
        self.pa = nn.Sequential(
            nn.Conv2d(ch, ch // 4, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch // 4, 1, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.pa(x)


class FactorizedBlock(nn.Module):
    """
    Efficient 1D factorized convolution (1x3 + 3x1).
    Reduces parameters vs standard 3x3 convolutions.
    """

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.is_res = stride == 1 and in_ch == out_ch

        self.conv = nn.Sequential(
            # Horizontal 1D (depthwise)
            nn.Conv2d(
                in_ch, in_ch, (1, 3), stride=(1, stride),
                padding=(0, 1), groups=in_ch, bias=False,
            ),
            # Vertical 1D (depthwise)
            nn.Conv2d(
                in_ch, in_ch, (3, 1), stride=(stride, 1),
                padding=(1, 0), groups=in_ch, bias=False,
            ),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            # Pointwise projection
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.pa = PixelAttention(out_ch)

    def forward(self, x):
        out = self.pa(self.conv(x))
        return x + out if self.is_res else out
