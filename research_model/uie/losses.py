"""
Loss functions for Underwater Image Enhancement.

Components:
- SpectralLoss: FFT-based frequency domain loss (per-channel)
- WaveletLoss: Multi-scale wavelet decomposition loss
- CombinedLoss: Unified loss with scheduling, EMA normalization, and
                proper train/eval separation
"""

import logging
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    logger.warning("lpips not installed — perceptual loss disabled.")

# Maximum magnitude for spectral loss to avoid NaN/Inf from extreme FFT values
_SPECTRAL_CLAMP_MAX = 1e4


class SpectralLoss(nn.Module):
    """
    FFT-based spectral loss with optional frequency band weighting.
    
    Operates **per-channel** to preserve colour-frequency information,
    which is critical for underwater enhancement where different channels
    (especially red) suffer different attenuation patterns.
    """
    
    def __init__(self, use_magnitude_only: bool = True, use_band_weights: bool = True):
        super().__init__()
        self.use_magnitude_only = use_magnitude_only
        self.use_band_weights = use_band_weights
        # Registered as buffer so it survives .to(device) / .cuda() / state_dict
        self.register_buffer("_band_weights", None)
        self._cached_shape: Tuple[int, int] | None = None

    def _get_band_weights(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        """Return radial frequency weights, recomputing only when spatial dims change."""
        if self._cached_shape == (h, w) and self._band_weights is not None:
            return self._band_weights
        
        freq_h = torch.fft.fftfreq(h)
        freq_w = torch.fft.rfftfreq(w)
        
        # Radial distance grid
        fh = freq_h.view(-1, 1).expand(h, w // 2 + 1)
        fw = freq_w.view(1, -1).expand(h, w // 2 + 1)
        radial = torch.sqrt(fh ** 2 + fw ** 2)
        
        # Normalize and weight (quadratic emphasis on high frequencies)
        radial = radial / (radial.max() + 1e-8)
        weights = radial ** 2 + 0.1  # Small DC bias
        
        self._band_weights = weights.to(device)
        self._cached_shape = (h, w)
        return self._band_weights

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute per-channel spectral loss.
        
        Args:
            pred: Predicted image (B, C, H, W)
            target: Target image (B, C, H, W)
        """
        # Per-channel FFT preserves colour frequency information
        pred_fft = torch.fft.rfft2(pred)       # (B, C, H, W//2+1)
        target_fft = torch.fft.rfft2(target)
        
        if self.use_magnitude_only:
            diff = torch.abs(pred_fft) - torch.abs(target_fft)
        else:
            diff = torch.abs(pred_fft - target_fft)
        
        # Clamp to prevent NaN/Inf from extreme FFT magnitudes
        diff = diff.clamp(-_SPECTRAL_CLAMP_MAX, _SPECTRAL_CLAMP_MAX)
        
        if self.use_band_weights:
            h, w = pred.shape[-2:]
            weights = self._get_band_weights(h, w, pred.device)
            # weights shape: (H, W//2+1) → broadcast over (B, C, H, W//2+1)
            diff = diff * weights.unsqueeze(0).unsqueeze(0)
        
        return torch.mean(diff ** 2)


class WaveletLoss(nn.Module):
    """
    Haar wavelet decomposition loss for multi-scale frequency analysis.
    
    Provides better spatial localization than pure FFT-based losses.
    """
    
    def __init__(self, num_levels: int = 3):
        super().__init__()
        self.num_levels = num_levels
        self.dwt = None
        self.available = False
        
        try:
            from pytorch_wavelets import DWTForward
            self.dwt = DWTForward(J=num_levels, wave='haar', mode='zero')
            self.available = True
        except ImportError:
            logger.warning("pytorch_wavelets not installed — WaveletLoss disabled.")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute wavelet loss across all decomposition levels."""
        if not self.available:
            return torch.tensor(0.0, device=pred.device)
        
        pred_low, pred_high = self.dwt(pred)
        target_low, target_high = self.dwt(target)
        
        # Low-frequency (approximation) loss
        loss = F.l1_loss(pred_low, target_low)
        
        # High-frequency (detail) losses at each level
        for pred_level, target_level in zip(pred_high, target_high):
            loss = loss + F.l1_loss(pred_level, target_level)
        
        return loss


class CombinedLoss(nn.Module):
    """
    Multi-component loss with EMA normalization and epoch-based scheduling.
    
    Components:
    - L1: Pixel-wise reconstruction
    - Spectral: Per-channel frequency domain matching
    - Wavelet: Multi-scale frequency matching
    - LPIPS: Perceptual similarity (kept frozen in eval mode)
    
    Scheduling:
    - Warmup: L1 only
    - Ramp: Gradually introduce spectral/wavelet
    - Full: All losses including LPIPS
    
    Notes:
    - EMA normalization is only updated during ``training`` to prevent
      validation passes from corrupting the running statistics.
    - ``train()`` is overridden so LPIPS always stays in eval mode
      (its batch-norm layers must use running stats, not batch stats).
    """
    
    def __init__(self, config):
        super().__init__()
        self.cfg = config.loss
        
        # Loss components
        self.l1_loss = nn.L1Loss()
        self.spectral_loss = SpectralLoss(
            use_magnitude_only=self.cfg.use_magnitude_only,
            use_band_weights=self.cfg.use_band_weights
        )
        self.wavelet_loss = WaveletLoss(num_levels=self.cfg.wavelet_levels)
        
        # LPIPS (frozen pretrained network — always kept in eval mode)
        self.lpips_loss = None
        self.lpips_available = False
        if LPIPS_AVAILABLE:
            try:
                self.lpips_loss = lpips.LPIPS(net=self.cfg.lpips_net).eval()
                for p in self.lpips_loss.parameters():
                    p.requires_grad = False
                self.lpips_available = True
            except Exception as e:
                logger.warning("LPIPS init failed: %s", e)
        
        # EMA buffers for loss normalization
        self.register_buffer("l1_ema", torch.tensor(1.0))
        self.register_buffer("freq_ema", torch.tensor(1.0))
        self.register_buffer("wave_ema", torch.tensor(1.0))
        self.register_buffer("lpips_ema", torch.tensor(1.0))
        self.ema_momentum = 0.99
        
        # Scheduling state
        self.current_epoch = 0
        self.warmup_epochs = self.cfg.warmup_epochs
        self.freq_ramp_epochs = self.cfg.freq_ramp_epochs

    # ── Overrides ──────────────────────────────────────────────────────────

    def train(self, mode: bool = True):
        """Override to keep LPIPS permanently in eval mode."""
        super().train(mode)
        if self.lpips_loss is not None:
            self.lpips_loss.eval()
        return self

    # ── Public helpers ─────────────────────────────────────────────────────

    def update_epoch(self, epoch: int) -> None:
        """Update epoch for loss scheduling."""
        self.current_epoch = epoch

    def _ema_normalize(self, loss: torch.Tensor, ema: torch.Tensor) -> torch.Tensor:
        """
        Normalize loss using exponential moving average.
        
        EMA statistics are only updated when ``self.training is True``
        so that validation/inference passes do not corrupt them.
        """
        if self.training:
            with torch.no_grad():
                ema.mul_(self.ema_momentum).add_(loss.detach() * (1 - self.ema_momentum))
        return loss / (ema + 1e-6)

    def _get_loss_weights(self) -> dict:
        """Compute dynamic loss weights based on current epoch."""
        epoch = self.current_epoch
        
        # Warmup phase: L1 only
        if epoch < self.warmup_epochs:
            return {"l1": self.cfg.w_l1, "freq": 0.0, "wave": 0.0, "lpips": 0.0}
        
        # Ramp phase: linear interpolation
        ramp_end = self.warmup_epochs + self.freq_ramp_epochs
        if epoch < ramp_end:
            progress = (epoch - self.warmup_epochs) / max(1, self.freq_ramp_epochs)
        else:
            progress = 1.0
        
        # LPIPS only after ramp phase
        lpips_active = 1.0 if epoch >= ramp_end else 0.0
        
        return {
            "l1": self.cfg.w_l1,
            "freq": self.cfg.w_freq * progress,
            "wave": self.cfg.w_wave * progress,
            "lpips": self.cfg.w_lpips * lpips_active
        }

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined loss.
        
        Returns:
            total_loss: Weighted sum of all losses
            log_dict: Dictionary of loss values and weights for logging
        """
        weights = self._get_loss_weights()
        
        # Cheap zero constant for disabled components (avoids graph allocation)
        _zero = torch.tensor(0.0, device=pred.device)
        
        # L1 (always computed)
        l1 = self._ema_normalize(self.l1_loss(pred, target), self.l1_ema)
        
        # Spectral (per-channel)
        if weights["freq"] > 0:
            freq = self._ema_normalize(self.spectral_loss(pred, target), self.freq_ema)
        else:
            freq = _zero
        
        # Wavelet
        if weights["wave"] > 0:
            wave = self._ema_normalize(self.wavelet_loss(pred, target), self.wave_ema)
        else:
            wave = _zero
        
        # LPIPS (requires [-1, 1] normalization)
        if self.lpips_available and weights["lpips"] > 0:
            lp = self.lpips_loss(pred * 2 - 1, target * 2 - 1).mean()
            lp = self._ema_normalize(lp, self.lpips_ema)
        else:
            lp = _zero
        
        # Weighted combination
        total = (
            weights["l1"] * l1 +
            weights["freq"] * freq +
            weights["wave"] * wave +
            weights["lpips"] * lp
        )
        
        log_dict = {
            "total": total.item(),
            "l1": l1.item(),
            "freq": freq.item(),
            "wave": wave.item(),
            "lpips": lp.item(),
            "w_l1": weights["l1"],
            "w_freq": weights["freq"],
            "w_wave": weights["wave"],
            "w_lpips": weights["lpips"],
        }
        
        return total, log_dict
