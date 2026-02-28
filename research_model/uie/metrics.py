"""
Image quality metrics for underwater enhancement evaluation.

Provides:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- LPIPS (Learned Perceptual Image Patch Similarity)
"""

import logging

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """
    Calculate Peak Signal-to-Noise Ratio.
    
    Args:
        pred: Predicted image (B, C, H, W)
        target: Target image (B, C, H, W)
        max_val: Maximum pixel value (1.0 for normalized, 255 for uint8)
    
    Returns:
        PSNR value in dB
    """
    mse = torch.mean((pred - target) ** 2)
    if mse < 1e-10:
        return torch.tensor(float('inf'), device=pred.device)
    return 20 * torch.log10(torch.tensor(max_val, device=pred.device) / torch.sqrt(mse))


def compute_ssim(
    pred: torch.Tensor, 
    target: torch.Tensor, 
    window_size: int = 11, 
    max_val: float = 1.0
) -> torch.Tensor:
    """
    Calculate Structural Similarity Index.
    
    Uses uniform window averaging. For production, consider using
    skimage.metrics.structural_similarity for Gaussian weighting.
    
    Args:
        pred: Predicted image (B, C, H, W)
        target: Target image (B, C, H, W)
        window_size: Averaging window size
        max_val: Maximum pixel value
    
    Returns:
        Mean SSIM value
    """
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2
    pad = window_size // 2
    
    mu1 = F.avg_pool2d(pred, window_size, stride=1, padding=pad)
    mu2 = F.avg_pool2d(target, window_size, stride=1, padding=pad)
    
    mu1_sq, mu2_sq = mu1 ** 2, mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool2d(pred ** 2, window_size, stride=1, padding=pad) - mu1_sq
    sigma2_sq = F.avg_pool2d(target ** 2, window_size, stride=1, padding=pad) - mu2_sq
    sigma12 = F.avg_pool2d(pred * target, window_size, stride=1, padding=pad) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean()


class MetricsCalculator:
    """
    Unified metrics calculator with LPIPS support.
    
    Usage:
        calc = MetricsCalculator(device='cuda')
        metrics = calc(pred, target)
        # {'psnr': 28.5, 'ssim': 0.92, 'lpips': 0.12}
    """
    
    def __init__(self, device: str = 'cuda'):
        self.device = device
        self.lpips_fn = None
        
        if LPIPS_AVAILABLE:
            try:
                self.lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
            except Exception:
                pass

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        """
        Compute all metrics.
        
        Args:
            pred: Predicted image (B, C, H, W) in [0, 1]
            target: Target image (B, C, H, W) in [0, 1]
        
        Returns:
            Dictionary with psnr, ssim, and lpips values
        """
        metrics = {
            'psnr': compute_psnr(pred, target).item(),
            'ssim': compute_ssim(pred, target).item(),
            'lpips': 0.0
        }
        
        if self.lpips_fn is not None:
            # LPIPS expects [-1, 1] range
            metrics['lpips'] = self.lpips_fn(
                pred * 2 - 1, 
                target * 2 - 1
            ).mean().item()
        
        return metrics
