import torch
import torch.nn as nn
from mamba_ssm import Mamba
from einops import rearrange

class OceanMambaBlock(nn.Module):
    """
    Novelty: Bidirectional Spatial-Sequential Modeling.
    Uses the official mamba_ssm kernels for 1D sequences but applies 
    them to 2D image patches in both directions to overcome causal decay.
    """
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        # Official Mamba Block (v1.0.1)
        self.mamba_fwd = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
        self.mamba_bwd = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
        self.proj = nn.Linear(dim * 2, dim)

    def forward(self, x):
        B, C, H, W = x.shape
        # Convert 2D image to 1D Sequence (B, L, C)
        x = rearrange(x, 'b c h w -> b (h w) c')
        x_norm = self.norm(x)
        
        # Bidirectional Scan: Forward and Backward
        out_fwd = self.mamba_fwd(x_norm)
        out_bwd = self.mamba_bwd(x_norm.flip(dims=[4])).flip(dims=[4])
        
        # Concatenate and Project back to original dimension
        out = torch.cat([out_fwd, out_bwd], dim=-1)
        out = self.proj(out)
        
        # Convert back to 2D (B, C, H, W)
        return rearrange(out, 'b (h w) c -> b c h w', h=H, w=W)

class OceanMambaNet(nn.Module):
    """
    Full-fledged U-shaped Hybrid Architecture.
    Combines Residual CNN blocks for local edges and Mamba for global color.
    """
    def __init__(self):
        super().__init__()
        # Encoder: Local Feature Extraction
        self.enc1 = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1), nn.ReLU(True))
        self.res1 = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True))
        
        # Bottleneck: Global Mamba Modeling
        self.bottleneck = OceanMambaBlock(64)
        
        # Decoder: Reconstruction
        self.dec1 = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(True))
        self.final = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, x):
        identity = x
        feat = self.enc1(x)
        res = self.res1(feat) + feat
        
        # Apply Mamba to model global light/color dependencies [5, 6]
        mamba_feat = self.bottleneck(res)
        
        out = self.dec1(mamba_feat + res)
        # Residual learning: Predict the difference (haze/color cast)
        return torch.sigmoid(self.final(out) + identity)