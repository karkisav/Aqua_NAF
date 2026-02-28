"""
Frequency-Aware Student UNet for Underwater Image Enhancement.

Models:
- StudentUNetFreq: Full frequency-aware residual UNet
- StudentUNetLite: Lightweight variant with fewer blocks/channels
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ColorCorrection, ConvINReLU, LaplacianBlock, ResidualBlock


class StudentUNetFreq(nn.Module):
    """
    Frequency-aware Residual UNet for Underwater Image Enhancement.

    Key properties:
    - Global color correction
    - InstanceNorm for UIE stability
    - Laplacian frequency decomposition bottleneck
    - Distillation-friendly
    """

    def __init__(self, in_ch=3, out_ch=3, base_ch=32, num_res=2):
        super().__init__()

        ch = base_ch

        # Encoder
        self.enc1 = self._make_enc(in_ch, ch, num_res)
        self.enc2 = self._make_enc(ch, ch * 2, num_res)
        self.enc3 = self._make_enc(ch * 2, ch * 4, num_res)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualBlock(ch * 4),
            LaplacianBlock(ch * 4),
            ResidualBlock(ch * 4),
        )

        # Color correction
        self.color_corr = ColorCorrection(ch * 4)

        # Decoder
        self.dec3 = self._make_dec(ch * 4, ch * 2, num_res)
        self.dec2 = self._make_dec(ch * 2, ch, num_res)
        self.dec1 = self._make_dec(ch, ch, num_res)

        # Output (NO sigmoid)
        self.out = nn.Conv2d(ch, out_ch, 3, 1, 1)

        self.down = nn.MaxPool2d(2)
        self._init_weights()

    def _make_enc(self, in_ch, out_ch, num_res):
        layers = [ConvINReLU(in_ch, out_ch)]
        layers += [ResidualBlock(out_ch) for _ in range(num_res)]
        return nn.Sequential(*layers)

    def _make_dec(self, in_ch, out_ch, num_res):
        layers = [ConvINReLU(in_ch * 2, out_ch)]
        layers += [ResidualBlock(out_ch) for _ in range(num_res)]
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.down(e1))
        e3 = self.enc3(self.down(e2))

        # Bottleneck
        b = self.bottleneck(self.down(e3))
        b = self.color_corr(b)

        # Decoder
        d3 = self.dec3(
            torch.cat(
                [F.interpolate(b, e3.shape[2:], mode="bilinear", align_corners=False), e3],
                dim=1,
            )
        )

        d2 = self.dec2(
            torch.cat(
                [F.interpolate(d3, e2.shape[2:], mode="bilinear", align_corners=False), e2],
                dim=1,
            )
        )

        d1 = self.dec1(
            torch.cat(
                [F.interpolate(d2, e1.shape[2:], mode="bilinear", align_corners=False), e1],
                dim=1,
            )
        )

        return self.out(d1)


class StudentUNetLite(StudentUNetFreq):
    """
    Lighter version of StudentUNetFreq with fewer residual blocks
    and smaller base channels. Useful for faster inference or
    resource-constrained environments.
    """

    def __init__(self, in_ch=3, out_ch=3, base_ch=16, num_res=1):
        super().__init__(in_ch, out_ch, base_ch, num_res)
