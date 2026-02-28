"""
General utilities for training pipeline.

Contains:
- Seed management
- Checkpoint I/O
- AverageMeter for metric tracking
- Shared meter helpers for training loops
"""

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================================================================
# Distributed Training Helpers
# =========================================================================

def setup_distributed() -> Tuple[int, int, bool]:
    """
    Initialise the distributed process group when launched via ``torchrun``.

    Reads the ``LOCAL_RANK`` environment variable that ``torchrun`` sets
    automatically.  When the variable is absent (single-GPU run) the
    function is a no-op.

    Returns:
        rank:        Global rank of this process (0 when single-GPU).
        local_rank:  GPU index on this node.
        distributed: Whether this is a multi-GPU run.
    """
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if local_rank == -1:
        return 0, 0, False

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    logger.info(
        "DDP initialised — rank %d/%d, local_rank %d",
        rank, world_size, local_rank,
    )
    return rank, local_rank, True


def cleanup_distributed() -> None:
    """Destroy the distributed process group (no-op if not initialised)."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int = 0) -> bool:
    """Return *True* on rank 0 or when running in single-GPU mode."""
    return rank == 0


def barrier() -> None:
    """Synchronise all ranks (no-op when not distributed)."""
    if dist.is_initialized():
        dist.barrier()


def reduce_meters(meters: Dict[str, "AverageMeter"]) -> None:
    """
    All-reduce meter *sums* and *counts* across ranks (in-place).

    No-op when running single-GPU.
    """
    if not dist.is_initialized():
        return

    keys = sorted(meters.keys())
    sums = torch.tensor(
        [meters[k].sum for k in keys], dtype=torch.float64, device="cuda",
    )
    counts = torch.tensor(
        [meters[k].count for k in keys], dtype=torch.float64, device="cuda",
    )
    dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)

    for i, k in enumerate(keys):
        meters[k].sum = sums[i].item()
        meters[k].count = int(counts[i].item())
        meters[k].avg = meters[k].sum / meters[k].count if meters[k].count > 0 else 0.0


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the raw model, stripping any DDP / DataParallel wrapper."""
    return model.module if hasattr(model, "module") else model


# =========================================================================
# Checkpointing
# =========================================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    epoch: int,
    metrics: Dict[str, Any],
    path: str,
    config: Optional[Any] = None,
    model_name: Optional[str] = None,
) -> None:
    """Save training checkpoint (auto-unwraps DDP / DataParallel).

    Args:
        model_name: Architecture registry name (e.g. ``"water_nafnet"``).
                    Stored in the checkpoint so inference scripts can
                    auto-detect the correct model class.
    """
    raw_model = unwrap_model(model)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': raw_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }

    if model_name is not None:
        checkpoint['model_name'] = model_name
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    if config is not None:
        try:
            from dataclasses import asdict
            checkpoint['config'] = asdict(config)
        except TypeError:
            checkpoint['config'] = config.to_dict() if hasattr(config, 'to_dict') else str(config)
    
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    logger.info("Checkpoint saved: %s", path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    device: str = 'cuda'
) -> Tuple[int, Dict[str, Any]]:
    """
    Load training checkpoint.
    
    Returns:
        epoch: Last completed epoch
        metrics: Saved metrics dict
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    epoch = checkpoint.get('epoch', 0)
    metrics = checkpoint.get('metrics', {})

    logger.info("Checkpoint loaded: %s (epoch %d)", path, epoch)
    return epoch, metrics


class AverageMeter:
    """
    Running average tracker for metrics.
    
    Usage:
        meter = AverageMeter()
        for batch in loader:
            meter.update(loss.item(), batch_size)
        print(meter.avg)
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0
    
    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0


# =========================================================================
# Shared meter helpers (used by both train.py and train_sweep.py)
# =========================================================================

LOSS_METER_KEYS: List[str] = ["total", "l1", "freq", "wave", "lpips"]
METRIC_METER_KEYS: List[str] = ["psnr", "ssim"]
ALL_METER_KEYS: List[str] = LOSS_METER_KEYS + METRIC_METER_KEYS


def create_meters(keys: Optional[List[str]] = None) -> Dict[str, AverageMeter]:
    """Create a dictionary of AverageMeters for the given keys."""
    keys = keys or ALL_METER_KEYS
    return {k: AverageMeter() for k in keys}


def update_meters(
    meters: Dict[str, AverageMeter],
    loss_dict: Dict[str, float],
    psnr: float,
    ssim: float,
    batch_size: int,
) -> None:
    """Update all meters with batch values from a loss dict."""
    for key in LOSS_METER_KEYS:
        if key in loss_dict and key in meters:
            meters[key].update(loss_dict[key], batch_size)
    if "psnr" in meters:
        meters["psnr"].update(psnr, batch_size)
    if "ssim" in meters:
        meters["ssim"].update(ssim, batch_size)


def meters_to_dict(meters: Dict[str, AverageMeter], prefix: str) -> Dict[str, float]:
    """Convert meters to a flat logging dict with a prefix."""
    return {f"{prefix}/{k}": meters[k].avg for k in meters}
