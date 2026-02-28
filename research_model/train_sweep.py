"""
W&B Sweep Training Script for Loss Function Optimization

This script is designed to work with W&B sweeps to find optimal loss weights.

USAGE (run directly from wandb, no custom launch script needed):
    1. Create sweep:   wandb sweep --project underwater-loss-opt sweep_config.yaml
    2. Run agent:      wandb agent <sweep_id>
    3. Parallel runs:  Run step 2 in multiple terminals
    
    For local testing: python train_sweep.py --test

VISUALIZATIONS (automatic in W&B):
    - Parallel Coordinates: Hyperparameters vs. val/psnr
    - Parameter Importance: Which loss weights affect PSNR most
    - Loss Component Breakdown: Per-epoch loss contributions
    - Sample Images: Input → Prediction → Target comparison
"""

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from tqdm import tqdm

from uie.config import Config
from uie.dataloader import create_dataloader
from uie.losses import CombinedLoss
from uie.metrics import compute_psnr, compute_ssim
from uie.models import get_model
from uie.utils import AverageMeter, save_checkpoint, set_seed

logger = logging.getLogger(__name__)


def get_device_info():
    """Get device info respecting CUDA_VISIBLE_DEVICES."""
    if not torch.cuda.is_available():
        return "cpu", 0

    # CUDA_VISIBLE_DEVICES already filters what torch.cuda sees
    num_gpus = torch.cuda.device_count()
    device = "cuda"

    # Log actual GPU being used
    if num_gpus > 0:
        gpu_name = torch.cuda.get_device_name(0)
        logger.info("Using GPU: %s (visible devices: %d)", gpu_name, num_gpus)

    return device, num_gpus


# =============================================================================
# Default Configuration (overridden by sweep)
# =============================================================================

# Load val_dirs from config.yaml to avoid hardcoded absolute paths
_base_cfg = {}
try:
    import yaml
    with open(Path(__file__).parent / "configs" / "config.yaml", "r") as _f:
        _base_cfg = yaml.safe_load(_f)
except Exception:
    pass

DEFAULT_CONFIG = {
    # Data
    "data_dir": "./data",
    "val_dirs": _base_cfg.get("data", {}).get("val_dirs", []),
    "image_size": 256,
    "split_ratio": 0.1,
    "num_workers": 4,
    
    # Model - Options: student_unet, student_unet_lite, factorized
    "model_name": "student_unet",
    "base_channels": 32,
    
    # Training
    "epochs": 50,  # Shorter for sweep
    "batch_size": 16,
    "lr": 1e-4,
    "weight_decay": 1e-5,
    "seed": 42,
    
    # Loss weights (sweep parameters)
    "w_l1": 1.0,
    "w_freq": 0.1,
    "w_wave": 0.05,
    "w_lpips": 0.1,
    
    # Loss scheduling
    "warmup_epochs": 5,
    "freq_ramp_epochs": 10,
    
    # Spectral loss
    "use_magnitude_only": True,
    "use_band_weights": True,
    "num_freq_bands": 100,
    
    # Wavelet loss
    "wavelet_levels": 3,
    
    # LPIPS
    "lpips_net": "alex",
    
    # Checkpoint
    "checkpoint_dir": "./checkpoints/sweep",
    "save_best_only": True,
    
    # Multi-GPU
    "use_multi_gpu": False,  # DataParallel for single run with multiple GPUs
}


def create_config_from_wandb(wandb_config):
    """
    Create a Config object that matches the structure expected by CombinedLoss.
    Maps flat wandb config to nested structure.
    """
    # Start with defaults
    cfg_dict = DEFAULT_CONFIG.copy()
    
    # Update with wandb sweep values
    for key, value in wandb_config.items():
        if key in cfg_dict:
            cfg_dict[key] = value
    
    # Build nested config structure for CombinedLoss compatibility
    nested_config = {
        "data": {
            "data_dir": cfg_dict["data_dir"],
            "val_dirs": cfg_dict["val_dirs"],
            "image_size": cfg_dict["image_size"],
            "split_ratio": cfg_dict["split_ratio"],
            "num_workers": cfg_dict["num_workers"],
        },
        "model": {
            "name": cfg_dict["model_name"],
            "base_channels": cfg_dict["base_channels"],
        },
        "training": {
            "epochs": cfg_dict["epochs"],
            "batch_size": cfg_dict["batch_size"],
            "lr": cfg_dict["lr"],
            "weight_decay": cfg_dict["weight_decay"],
            "seed": cfg_dict["seed"],
        },
        "loss": {
            "w_l1": cfg_dict["w_l1"],
            "w_freq": cfg_dict["w_freq"],
            "w_wave": cfg_dict["w_wave"],
            "w_lpips": cfg_dict["w_lpips"],
            "warmup_epochs": cfg_dict["warmup_epochs"],
            "freq_ramp_epochs": cfg_dict["freq_ramp_epochs"],
            "use_magnitude_only": cfg_dict["use_magnitude_only"],
            "use_band_weights": cfg_dict["use_band_weights"],
            "num_freq_bands": cfg_dict["num_freq_bands"],
            "wavelet_levels": cfg_dict["wavelet_levels"],
            "lpips_net": cfg_dict["lpips_net"],
        },
        "checkpoint": {
            "dir": cfg_dict["checkpoint_dir"],
            "save_best_only": cfg_dict["save_best_only"],
        },
        "use_multi_gpu": cfg_dict.get("use_multi_gpu", False),
    }
    
    # Auto-detect device
    device, num_gpus = get_device_info()
    nested_config["device"] = device
    nested_config["num_gpus"] = num_gpus
    
    # Validation: ensure warmup + ramp doesn't exceed total epochs
    total_ramp = nested_config["loss"]["warmup_epochs"] + nested_config["loss"]["freq_ramp_epochs"]
    total_epochs = nested_config["training"]["epochs"]
    if total_ramp >= total_epochs:
        # Cap ramp epochs to leave at least 20% for full training
        max_ramp = int(total_epochs * 0.8)
        if nested_config["loss"]["warmup_epochs"] > max_ramp // 2:
            nested_config["loss"]["warmup_epochs"] = max_ramp // 2
        nested_config["loss"]["freq_ramp_epochs"] = max_ramp - nested_config["loss"]["warmup_epochs"]
        logger.warning(
            "Capped warmup=%d, ramp=%d",
            nested_config['loss']['warmup_epochs'],
            nested_config['loss']['freq_ramp_epochs'],
        )
    
    return Config(nested_config)


# =============================================================================
# Training Functions
# =============================================================================

def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    """Train for one epoch with detailed loss component tracking."""
    model.train()
    criterion.update_epoch(epoch)
    
    meters = {
        'loss': AverageMeter(),
        'psnr': AverageMeter(),
        'ssim': AverageMeter(),
        # Individual loss components for visualization
        'l1': AverageMeter(),
        'freq': AverageMeter(),
        'wave': AverageMeter(),
        'lpips': AverageMeter(),
    }
    
    for hr, sr, inp in tqdm(loader, desc=f"Epoch {epoch+1}", leave=False):
        inp = inp.to(device)
        sr = sr.to(device)
        
        pred = model(inp)
        total_loss, loss_dict = criterion(pred, sr)
        
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()
        
        # Metrics
        with torch.no_grad():
            psnr = compute_psnr(pred, sr).item()
            ssim = compute_ssim(pred, sr).item()
        
        batch_size = inp.size(0)
        meters['loss'].update(loss_dict['total'], batch_size)
        meters['psnr'].update(psnr, batch_size)
        meters['ssim'].update(ssim, batch_size)
        
        # Track individual loss components (if available)
        if 'l1' in loss_dict:
            meters['l1'].update(loss_dict['l1'], batch_size)
        if 'freq' in loss_dict:
            meters['freq'].update(loss_dict['freq'], batch_size)
        if 'wave' in loss_dict:
            meters['wave'].update(loss_dict['wave'], batch_size)
        if 'lpips' in loss_dict:
            meters['lpips'].update(loss_dict['lpips'], batch_size)
    
    return {
        'train/loss': meters['loss'].avg,
        'train/psnr': meters['psnr'].avg,
        'train/ssim': meters['ssim'].avg,
        # Loss component breakdown (for W&B visualization)
        'loss_components/l1': meters['l1'].avg,
        'loss_components/freq': meters['freq'].avg,
        'loss_components/wave': meters['wave'].avg,
        'loss_components/lpips': meters['lpips'].avg,
    }


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate on test split."""
    model.eval()
    
    meters = {
        'loss': AverageMeter(),
        'psnr': AverageMeter(),
        'ssim': AverageMeter(),
    }
    
    # Store samples for visualization
    sample_images = None
    
    for i, (hr, sr, inp) in enumerate(loader):
        inp = inp.to(device)
        sr = sr.to(device)
        
        pred = model(inp)
        _, loss_dict = criterion(pred, sr)
        
        batch_size = inp.size(0)
        meters['loss'].update(loss_dict['total'], batch_size)
        meters['psnr'].update(compute_psnr(pred, sr).item(), batch_size)
        meters['ssim'].update(compute_ssim(pred, sr).item(), batch_size)
        
        # Capture first batch samples for visualization
        if i == 0:
            sample_images = (inp[:4], pred[:4], sr[:4])
    
    return {
        'val/loss': meters['loss'].avg,
        'val/psnr': meters['psnr'].avg,
        'val/ssim': meters['ssim'].avg,
    }, sample_images


def log_sample_images(sample_images, epoch):
    """
    Log sample image comparisons to W&B.
    Creates a grid: Input | Prediction | Target
    """
    if sample_images is None:
        return
    
    inputs, preds, targets = sample_images
    
    # Convert to numpy and denormalize
    def to_numpy(tensor):
        # Assuming images are in [0, 1] or [-1, 1] range
        img = tensor.cpu().numpy()
        if img.min() < 0:  # [-1, 1] -> [0, 1]
            img = (img + 1) / 2
        img = np.clip(img, 0, 1)
        # CHW -> HWC
        img = np.transpose(img, (1, 2, 0))
        return (img * 255).astype(np.uint8)
    
    # Create comparison images
    comparisons = []
    for i in range(min(4, len(inputs))):
        inp_img = to_numpy(inputs[i])
        pred_img = to_numpy(preds[i])
        target_img = to_numpy(targets[i])
        
        # Horizontal concatenation: Input | Prediction | Target
        comparison = np.concatenate([inp_img, pred_img, target_img], axis=1)
        comparisons.append(wandb.Image(comparison, caption=f"Sample {i+1}: Input | Pred | Target"))
    
    wandb.log({
        "samples/comparison": comparisons,
        "epoch": epoch + 1
    })


def create_loss_weight_summary(cfg):
    """
    Create a summary table of loss weights for W&B.
    Helps visualize the hyperparameter configuration.
    """
    # Create a custom bar chart for loss weights
    loss_weights = [
        ["L1", cfg.loss.w_l1],
        ["Frequency", cfg.loss.w_freq],
        ["Wavelet", cfg.loss.w_wave],
        ["LPIPS", cfg.loss.w_lpips],
    ]
    
    table = wandb.Table(data=loss_weights, columns=["Loss Component", "Weight"])
    wandb.log({
        "loss_config/weights_bar": wandb.plot.bar(
            table, "Loss Component", "Weight",
            title="Loss Weight Configuration"
        )
    })


# =============================================================================
# Main Sweep Function
# =============================================================================

def train():
    """Main training function called by W&B agent."""
    # Initialize W&B run
    run = wandb.init()
    
    # Create config from sweep parameters
    cfg = create_config_from_wandb(wandb.config)
    set_seed(cfg.training.seed)
    
    # Create checkpoint directory with run ID
    ckpt_dir = Path(cfg.checkpoint.dir) / wandb.run.id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    # -------------------------------------------------------------------------
    # Log Loss Configuration Summary (for visualization)
    # -------------------------------------------------------------------------
    create_loss_weight_summary(cfg)
    
    # Log sweep parameters as summary for parallel coordinates plot
    wandb.run.summary["loss/w_l1"] = cfg.loss.w_l1
    wandb.run.summary["loss/w_freq"] = cfg.loss.w_freq
    wandb.run.summary["loss/w_wave"] = cfg.loss.w_wave
    wandb.run.summary["loss/w_lpips"] = cfg.loss.w_lpips
    
    # -------------------------------------------------------------------------
    # Data
    # -------------------------------------------------------------------------
    train_loader, test_loader = create_dataloader(
        cfg.data.data_dir,
        batch_size=cfg.training.batch_size,
        size=cfg.data.image_size,
        num_workers=cfg.data.num_workers,
        split_ratio=cfg.data.split_ratio
    )
    
    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    model = get_model(cfg.model.name, base_channels=cfg.model.base_channels)
    model = model.to(cfg.device)
    
    # Multi-GPU support via DataParallel (for single run using all GPUs)
    if cfg.use_multi_gpu and cfg.num_gpus > 1:
        logger.info("Using DataParallel across %d GPUs", cfg.num_gpus)
        model = nn.DataParallel(model)
    
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    wandb.log({"model/params_M": num_params, "num_gpus": cfg.num_gpus})
    
    # -------------------------------------------------------------------------
    # Loss & Optimizer
    # -------------------------------------------------------------------------
    criterion = CombinedLoss(cfg).to(cfg.device)
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.training.epochs, eta_min=1e-6
    )
    
    # -------------------------------------------------------------------------
    # Training Loop
    # -------------------------------------------------------------------------
    best_psnr = 0.0
    best_ssim = 0.0
    
    for epoch in range(cfg.training.epochs):
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, cfg.device, epoch
        )
        
        # Validate (now also returns sample images)
        val_metrics, sample_images = validate(model, test_loader, criterion, cfg.device)
        
        # LR step
        scheduler.step()
        
        # Log to W&B
        wandb.log({
            **train_metrics,
            **val_metrics,
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]['lr'],
        })
        
        # Log sample images every 10 epochs (reduces storage)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            log_sample_images(sample_images, epoch)
        
        # Track best
        if val_metrics['val/psnr'] > best_psnr:
            best_psnr = val_metrics['val/psnr']
            best_ssim = val_metrics['val/ssim']
            
            if cfg.checkpoint.save_best_only:
                save_checkpoint(
                    model, optimizer, scheduler, epoch + 1,
                    {"best_psnr": best_psnr, **val_metrics},
                    str(ckpt_dir / "best.pth")
                )
        
        logger.info(
            "[%03d] Loss: %.4f | PSNR: %.2f | Val PSNR: %.2f",
            epoch + 1, train_metrics['train/loss'],
            train_metrics['train/psnr'], val_metrics['val/psnr'],
        )
    
    # -------------------------------------------------------------------------
    # Final Summary (important for sweep comparison)
    # -------------------------------------------------------------------------
    wandb.run.summary["best_psnr"] = best_psnr
    wandb.run.summary["best_ssim"] = best_ssim
    wandb.run.summary["final_train_loss"] = train_metrics['train/loss']
    
    # Log final loss equation for easy interpretation
    loss_equation = (
        f"L = {cfg.loss.w_l1:.2f}*L1 + {cfg.loss.w_freq:.3f}*Freq + "
        f"{cfg.loss.w_wave:.3f}*Wave + {cfg.loss.w_lpips:.3f}*LPIPS"
    )
    wandb.run.summary["loss_equation"] = loss_equation
    
    wandb.finish()
    
    return best_psnr


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    # For testing without sweep agent
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        # Local test run with default config
        wandb.init(
            project="underwater-loss-optimization",
            name="local-test-run",
            config=DEFAULT_CONFIG,
            tags=["test", "local"]
        )
        train()
    else:
        # Called by sweep agent - wandb.init() is called in train()
        train()
