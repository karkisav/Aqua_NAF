"""
Utility functions for spectral distillation:
- Spectral losses (FFT, wavelet)
- Metrics (PSNR, SSIM, LPIPS)
- Helper functions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional
import lpips


class SpectralLoss(nn.Module):
    """
    Spectral loss using FFT.
    Supports both magnitude-only and complex-valued matching.
    """
    def __init__(self, use_magnitude_only=True, use_band_weights=True, num_bands=100):
        super().__init__()
        self.use_magnitude_only = use_magnitude_only
        self.use_band_weights = use_band_weights
        self.num_bands = num_bands
        self.band_weights = None
    
    def _get_band_weights(self, h, w, device):
        """Compute radial frequency band weights (cached)."""
        if self.band_weights is not None and self.band_weights.shape == (h, w // 2 + 1):
            return self.band_weights
        
        # Create frequency grid
        freq_h = torch.fft.fftfreq(h, device=device)
        freq_w = torch.fft.rfftfreq(w, device=device)
        
        # Compute radial distance
        fh = freq_h.view(-1, 1).expand(h, w // 2 + 1)
        fw = freq_w.view(1, -1).expand(h, w // 2 + 1)
        radial_freq = torch.sqrt(fh ** 2 + fw ** 2)
        
        # Normalize to [0, 1]
        radial_freq = radial_freq / radial_freq.max()
        
        # Weight increases with frequency (emphasize high frequencies)
        # Power of 2 gives good balance
        weights = (radial_freq ** 2) + 0.1  # Add small constant to avoid zero weight at DC
        
        self.band_weights = weights
        return weights
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted image (B, C, H, W)
            target: Target image (B, C, H, W)
        Returns:
            Spectral loss value
        """
        # Convert to grayscale for frequency analysis (optional)
        # You can also process each channel separately
        pred_gray = 0.299 * pred[:, 0] + 0.587 * pred[:, 1] + 0.114 * pred[:, 2]
        target_gray = 0.299 * target[:, 0] + 0.587 * target[:, 1] + 0.114 * target[:, 2]
        
        # Compute FFT
        pred_fft = torch.fft.rfft2(pred_gray)
        target_fft = torch.fft.rfft2(target_gray)
        
        if self.use_magnitude_only:
            # Magnitude-only matching
            pred_mag = torch.abs(pred_fft)
            target_mag = torch.abs(target_fft)
            diff = pred_mag - target_mag
        else:
            # Complex-valued matching
            diff = pred_fft - target_fft
            diff = torch.abs(diff)  # Magnitude of difference
        
        # Apply frequency band weights
        if self.use_band_weights:
            h, w = pred_gray.shape[-2:]
            weights = self._get_band_weights(h, w, pred.device)
            diff = diff * weights.unsqueeze(0)
        
        # Compute loss
        loss = torch.mean(diff ** 2)
        return loss


class WaveletLoss(nn.Module):
    """
    Wavelet-based loss using Haar wavelets.
    Provides localized frequency analysis.
    """
    def __init__(self, num_levels=3):
        super().__init__()
        self.num_levels = num_levels
        
        try:
            from pytorch_wavelets import DWTForward
            self.dwt = DWTForward(J=num_levels, wave='haar', mode='zero')
            self.available = True
        except ImportError:
            print("Warning: pytorch_wavelets not installed. Wavelet loss disabled.")
            self.available = False
    
    def forward(self, pred, target):
        """Compute wavelet loss at multiple levels."""
        if not self.available:
            return torch.tensor(0.0, device=pred.device)
        
        # Decompose both images
        pred_yl, pred_yh = self.dwt(pred)
        target_yl, target_yh = self.dwt(target)
        
        # Loss on low-frequency component
        loss = F.l1_loss(pred_yl, target_yl)
        
        # Loss on high-frequency components at each level
        for pred_level, target_level in zip(pred_yh, target_yh):
            for pred_orient, target_orient in zip(pred_level, target_level):
                loss += F.l1_loss(pred_orient, target_orient)
        
        return loss


class CombinedLoss(nn.Module):
    """
    Combined loss for spectral distillation.
    Includes L1, spectral, wavelet, and perceptual losses.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # L1 loss
        self.l1_loss = nn.L1Loss()
        
        # Spectral loss
        self.spectral_loss = SpectralLoss(
            use_magnitude_only=config.loss.use_magnitude_only,
            use_band_weights=config.loss.use_band_weights,
            num_bands=config.loss.num_freq_bands
        )
        
        # Wavelet loss
        self.wavelet_loss = WaveletLoss(num_levels=config.loss.wavelet_levels)
        
        # LPIPS loss
        try:
            self.lpips_loss = lpips.LPIPS(net=config.loss.lpips_net).eval()
            self.lpips_available = True
            # Freeze LPIPS parameters
            for param in self.lpips_loss.parameters():
                param.requires_grad = False
        except:
            print("Warning: LPIPS not available. Perceptual loss disabled.")
            self.lpips_available = False
        
        self.epoch = 0
    
    def update_epoch(self, epoch):
        """Update epoch for loss weight scheduling."""
        self.epoch = epoch
    
    def get_loss_weights(self):
        """Get current loss weights based on warmup/ramp schedule."""
        cfg = self.config.loss
        
        # Warmup phase: only L1
        if self.epoch < cfg.warmup_epochs:
            return {
                'l1': cfg.w_l1,
                'freq': 0.0,
                'wave': 0.0,
                'lpips': 0.0
            }
        
        # Ramp phase: gradually increase freq loss
        elif self.epoch < cfg.warmup_epochs + cfg.freq_ramp_epochs:
            progress = (self.epoch - cfg.warmup_epochs) / cfg.freq_ramp_epochs
            freq_weight = cfg.w_freq * progress
            return {
                'l1': cfg.w_l1,
                'freq': freq_weight,
                'wave': cfg.w_wave * progress,
                'lpips': cfg.w_lpips * progress
            }
        
        # Full training: all losses active
        else:
            return {
                'l1': cfg.w_l1,
                'freq': cfg.w_freq,
                'wave': cfg.w_wave,
                'lpips': cfg.w_lpips
            }
    
    def forward(self, pred, target):
        """
        Compute combined loss.
        
        Args:
            pred: Predicted image (B, C, H, W) in [0, 1]
            target: Teacher output (B, C, H, W) in [0, 1]
        
        Returns:
            total_loss, loss_dict
        """
        weights = self.get_loss_weights()
        losses = {}
        
        # L1 loss
        if weights['l1'] > 0:
            losses['l1'] = self.l1_loss(pred, target)
        else:
            losses['l1'] = torch.tensor(0.0, device=pred.device)
        
        # Spectral loss
        if weights['freq'] > 0:
            losses['freq'] = self.spectral_loss(pred, target)
        else:
            losses['freq'] = torch.tensor(0.0, device=pred.device)
        
        # Wavelet loss
        if weights['wave'] > 0:
            losses['wave'] = self.wavelet_loss(pred, target)
        else:
            losses['wave'] = torch.tensor(0.0, device=pred.device)
        
        # LPIPS loss (input needs to be in [-1, 1])
        if weights['lpips'] > 0 and self.lpips_available:
            pred_norm = pred * 2.0 - 1.0
            target_norm = target * 2.0 - 1.0
            losses['lpips'] = self.lpips_loss(pred_norm, target_norm).mean()
        else:
            losses['lpips'] = torch.tensor(0.0, device=pred.device)
        
        # Weighted sum
        total_loss = (
            weights['l1'] * losses['l1'] +
            weights['freq'] * losses['freq'] +
            weights['wave'] * losses['wave'] +
            weights['lpips'] * losses['lpips']
        )
        
        # Add weights to loss dict for logging
        loss_dict = {
            'total': total_loss.item(),
            'l1': losses['l1'].item(),
            'freq': losses['freq'].item(),
            'wave': losses['wave'].item(),
            'lpips': losses['lpips'].item(),
            'w_l1': weights['l1'],
            'w_freq': weights['freq'],
            'w_wave': weights['wave'],
            'w_lpips': weights['lpips']
        }
        
        return total_loss, loss_dict


# ============================================================================
# Metrics
# ============================================================================

def calculate_psnr(img1, img2, max_val=1.0):
    """Calculate PSNR between two images."""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(max_val / torch.sqrt(mse))


def calculate_ssim(img1, img2, window_size=11, max_val=1.0):
    """
    Calculate SSIM between two images.
    Simplified version - for production use skimage.metrics.structural_similarity
    """
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2
    
    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=window_size // 2)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=window_size // 2)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool2d(img1 ** 2, window_size, stride=1, padding=window_size // 2) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 ** 2, window_size, stride=1, padding=window_size // 2) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=window_size // 2) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean()


class MetricsCalculator:
    """Calculate multiple metrics efficiently."""
    def __init__(self, device='cuda'):
        self.device = device
        try:
            self.lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
            self.lpips_available = True
        except:
            self.lpips_available = False
    
    def __call__(self, pred, target):
        """
        Calculate all metrics.
        
        Args:
            pred: (B, C, H, W) in [0, 1]
            target: (B, C, H, W) in [0, 1]
        
        Returns:
            dict of metrics
        """
        metrics = {}
        
        with torch.no_grad():
            # PSNR
            metrics['psnr'] = calculate_psnr(pred, target).item()
            
            # SSIM
            metrics['ssim'] = calculate_ssim(pred, target).item()
            
            # LPIPS
            if self.lpips_available:
                pred_norm = pred * 2.0 - 1.0
                target_norm = target * 2.0 - 1.0
                metrics['lpips'] = self.lpips_fn(pred_norm, target_norm).mean().item()
            else:
                metrics['lpips'] = 0.0
        
        return metrics


# ============================================================================
# Utility Functions
# ============================================================================

def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Make cudnn deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(model, optimizer, scheduler, epoch, metrics, path, config=None):
    """Save training checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    if config is not None:
        from dataclasses import asdict
        checkpoint['config'] = asdict(config)
    
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(path, model, optimizer=None, scheduler=None, device='cuda'):
    """Load training checkpoint."""
    checkpoint = torch.load(path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    metrics = checkpoint.get('metrics', {})
    
    print(f"Checkpoint loaded from {path} (epoch {epoch})")
    return epoch, metrics


def compute_radial_spectrum(img, num_bins=100):
    """
    Compute radial average of FFT magnitude for spectral analysis.
    
    Args:
        img: (C, H, W) or (H, W) image tensor
        num_bins: Number of radial bins
    
    Returns:
        radial_freq, radial_mag: Arrays of radial frequencies and magnitudes
    """
    if img.ndim == 3:
        # Convert to grayscale
        img = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
    
    # Compute FFT
    fft = torch.fft.rfft2(img)
    mag = torch.abs(fft).cpu().numpy()
    
    h, w = mag.shape
    
    # Create radial distance map
    y, x = np.ogrid[:h, :w]
    center_y, center_x = 0, 0
    r = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
    
    # Bin by radius
    r_max = np.sqrt(h**2 + w**2) / 2
    r_bins = np.linspace(0, r_max, num_bins + 1)
    
    radial_mag = []
    radial_freq = []
    
    for i in range(num_bins):
        mask = (r >= r_bins[i]) & (r < r_bins[i + 1])
        if mask.sum() > 0:
            radial_mag.append(mag[mask].mean())
            radial_freq.append((r_bins[i] + r_bins[i + 1]) / 2 / r_max)
    
    return np.array(radial_freq), np.array(radial_mag)


class AverageMeter:
    """Compute and store the average and current value."""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


if __name__ == "__main__":
    # Test losses
    print("Testing spectral loss components...")
    
    pred = torch.randn(2, 3, 256, 256)
    target = torch.randn(2, 3, 256, 256)
    
    # Test spectral loss
    spec_loss = SpectralLoss(use_magnitude_only=True)
    loss_val = spec_loss(pred, target)
    print(f"Spectral loss (magnitude): {loss_val.item():.4f}")
    
    spec_loss_complex = SpectralLoss(use_magnitude_only=False)
    loss_val = spec_loss_complex(pred, target)
    print(f"Spectral loss (complex): {loss_val.item():.4f}")
    
    # Test metrics
    metrics_calc = MetricsCalculator(device='cpu')
    pred_norm = torch.rand(2, 3, 256, 256)
    target_norm = torch.rand(2, 3, 256, 256)
    metrics = metrics_calc(pred_norm, target_norm)
    print(f"\nMetrics: {metrics}")