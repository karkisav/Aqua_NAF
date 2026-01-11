"""
Student model architecture for spectral distillation.
Efficient residual UNet with depthwise-separable convolutions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution for efficiency."""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size, stride, padding, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ResidualBlock(nn.Module):
    """Residual block with depthwise separable convs."""
    def __init__(self, channels, use_se=False):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(channels, channels)
        self.conv2 = DepthwiseSeparableConv(channels, channels)
        self.se = SEBlock(channels) if use_se else None
    
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        if self.se is not None:
            out = self.se(out)
        out = out + residual
        return out


class DownBlock(nn.Module):
    """Downsampling block with residual connection."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            DepthwiseSeparableConv(in_ch, out_ch, stride=2, padding=1),
            ResidualBlock(out_ch)
        )
    
    def forward(self, x):
        return self.conv(x)


class UpBlock(nn.Module):
    """Upsampling block with skip connection."""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Sequential(
            DepthwiseSeparableConv(in_ch + skip_ch, out_ch),
            ResidualBlock(out_ch)
        )
    
    def forward(self, x, skip):
        x = self.up(x)
        # Handle size mismatch
        if x.size()[2:] != skip.size()[2:]:
            x = F.interpolate(x, size=skip.size()[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class SpectralStudent(nn.Module):
    """
    Lightweight UNet student for spectral distillation.
    
    Args:
        in_channels: Number of input channels (default: 3 for RGB)
        out_channels: Number of output channels (default: 3 for RGB)
        base_ch: Base number of channels (controls model capacity)
        use_se: Whether to use Squeeze-Excitation blocks in bottleneck
        residual_output: If True, output is residual (input + prediction)
    """
    def __init__(self, in_channels=3, out_channels=3, base_ch=32, use_se=True, residual_output=True):
        super().__init__()
        self.residual_output = residual_output
        
        # Encoder
        self.input_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True)
        )
        
        self.down1 = DownBlock(base_ch, base_ch * 2)      # /2
        self.down2 = DownBlock(base_ch * 2, base_ch * 4)  # /4
        self.down3 = DownBlock(base_ch * 4, base_ch * 8)  # /8
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualBlock(base_ch * 8, use_se=use_se),
            ResidualBlock(base_ch * 8, use_se=use_se)
        )
        
        # Decoder
        self.up1 = UpBlock(base_ch * 8, base_ch * 4, base_ch * 4)  # /4
        self.up2 = UpBlock(base_ch * 4, base_ch * 2, base_ch * 2)  # /2
        self.up3 = UpBlock(base_ch * 2, base_ch, base_ch)          # /1
        
        # Output
        self.output_conv = nn.Conv2d(base_ch, out_channels, 3, padding=1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Store input for residual connection
        input_image = x
        
        # Encoder
        x1 = self.input_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        
        # Bottleneck
        x = self.bottleneck(x4)
        
        # Decoder with skip connections
        x = self.up1(x, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        
        # Output
        out = self.output_conv(x)
        
        if self.residual_output:
            # Add residual and clamp to valid range
            out = torch.clamp(input_image + out, 0.0, 1.0)
        else:
            out = torch.sigmoid(out)
        
        return out
    
    def count_parameters(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_model():
    """Test model creation and forward pass."""
    model = SpectralStudent(base_ch=32, use_se=True, residual_output=True)
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Output range: [{y.min():.3f}, {y.max():.3f}]")
    
    # Test different capacities
    for base_ch in [24, 32, 48]:
        model = SpectralStudent(base_ch=base_ch)
        params = model.count_parameters()
        print(f"base_ch={base_ch}: {params:,} parameters ({params/1e6:.2f}M)")


if __name__ == "__main__":
    test_model()