"""
UIE — Underwater Image Enhancement package.

Provides models, losses, metrics, data loading, and utilities
for training and evaluating underwater image enhancement networks.
"""

from .config import Config, load_config
from .dataloader import create_dataloader, create_val_loader, create_valLoader
from .losses import CombinedLoss
from .metrics import MetricsCalculator, compute_psnr, compute_ssim
from .models import get_model
from .utils import (
    AverageMeter,
    barrier,
    cleanup_distributed,
    create_meters,
    is_main_process,
    load_checkpoint,
    meters_to_dict,
    reduce_meters,
    save_checkpoint,
    set_seed,
    setup_distributed,
    unwrap_model,
    update_meters,
)

__all__ = [
    # Config
    "Config",
    "load_config",
    # Data
    "create_dataloader",
    "create_val_loader",
    "create_valLoader",  # backward compat alias
    # Models
    "get_model",
    # Losses
    "CombinedLoss",
    # Metrics
    "compute_psnr",
    "compute_ssim",
    "MetricsCalculator",
    # Utils
    "set_seed",
    "save_checkpoint",
    "load_checkpoint",
    "AverageMeter",
    "create_meters",
    "update_meters",
    "meters_to_dict",
    # Distributed
    "setup_distributed",
    "cleanup_distributed",
    "is_main_process",
    "barrier",
    "reduce_meters",
    "unwrap_model",
]
