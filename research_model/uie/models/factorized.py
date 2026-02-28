"""
Factorized Aqua Student — Ultra-lightweight underwater enhancement network.

Uses factorized (separable) convolutions and pixel attention
for efficient inference with minimal parameters.
"""

import torch
import torch.nn as nn

from .blocks import FactorizedBlock


class FactorizedAquaStudent(nn.Module):
    """
    Ultra-lightweight underwater enhancement network.

    Args:
        in_ch: Input channels (default: 3)
        out_ch: Output channels (default: 3)
        base_ch: Base channel width (default: 24)
        residual_output: Add input to output (default: True)
    """

    def __init__(self, in_ch=3, out_ch=3, base_ch=24, residual_output=True):
        super().__init__()
        self.residual_output = residual_output

        # Encoder
        self.intro = nn.Conv2d(in_ch, base_ch, 3, 1, 1)
        self.enc1 = FactorizedBlock(base_ch, base_ch)
        self.down1 = FactorizedBlock(base_ch, base_ch * 2, stride=2)

        self.enc2 = FactorizedBlock(base_ch * 2, base_ch * 2)
        self.down2 = FactorizedBlock(base_ch * 2, base_ch * 4, stride=2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            FactorizedBlock(base_ch * 4, base_ch * 4),
            FactorizedBlock(base_ch * 4, base_ch * 4),
        )

        # Decoder
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = FactorizedBlock(base_ch * 4 + base_ch * 2, base_ch * 2)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = FactorizedBlock(base_ch * 2 + base_ch, base_ch)

        self.out = nn.Conv2d(base_ch, out_ch, 3, 1, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        identity = x

        # Encoder
        e1 = self.enc1(self.intro(x))
        e2 = self.enc2(self.down1(e1))

        # Bottleneck
        b = self.bottleneck(self.down2(e2))

        # Decoder with skip connections
        d1 = self.dec1(torch.cat([self.up1(b), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e1], dim=1))

        out = self.out(d2)

        if self.residual_output:
            return torch.clamp(identity + out, 0.0, 1.0)
        return torch.sigmoid(out)
