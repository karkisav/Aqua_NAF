"""
W&B Sweep Agent — Loss Weight Tuning for Underwater Image Enhancement

This script is called by `wandb agent` during a sweep. It:
  1. Receives loss weights from the sweep controller
  2. Loads the base config and overrides the loss weights + proxy settings
  3. Runs a shortened training loop (proxy: fewer epochs, smaller images)
  4. Reports val/psnr back to W&B for Bayesian optimization

Usage (called automatically by the sweep agent, but can also run standalone):
    python sweep_train.py                              # uses defaults from sweep
    python sweep_train.py --base_config configs/config.yaml  # explicit base config

Prerequisites:
    pip install wandb pyyaml torch
"""

import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from tqdm import tqdm

from uie.config import load_config
from uie.dataloader import create_dataloader, create_val_loader
from uie.losses import CombinedLoss
from uie.metrics import compute_psnr, compute_ssim
from uie.models import get_model
from uie.utils import set_seed

logger = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────

def build_sweep_config(sweep_params: dict):
    """
    Load the base YAML config and override it with sweep parameters.

    The sweep injects: w_l1, w_freq, w_wave, w_lpips,
                       proxy_epochs, proxy_image_size, base_config
    """
    base_path = sweep_params.get("base_config", "configs/config.yaml")
    cfg = load_config(base_path)

    # Override loss weights from sweep
    for key in ("w_l1", "w_freq", "w_wave", "w_lpips"):
        if key in sweep_params:
            setattr(cfg.loss, key, sweep_params[key])

    # Proxy training overrides (faster iterations)
    if "proxy_epochs" in sweep_params:
        cfg.training.epochs = int(sweep_params["proxy_epochs"])
    if "proxy_image_size" in sweep_params:
        cfg.data.image_size = int(sweep_params["proxy_image_size"])

    # Disable heavy logging for sweep runs to save time
    cfg.logging.log_images_every = 999_999
    cfg.logging.log_table_every = 999_999
    cfg.logging.log_artifacts = False
    cfg.logging.log_gradients = False

    # Disable checkpointing for sweep runs
    cfg.checkpoint.save_every = 999_999

    return cfg


# ── Training & Validation ─────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, epoch, total_epochs):
    """Lightweight single-GPU training loop for sweep proxy runs."""
    model.train()
    criterion.update_epoch(epoch)

    total_loss = 0.0
    total_psnr = 0.0
    count = 0

    pbar = tqdm(loader, desc=f"[Sweep] Epoch {epoch+1}/{total_epochs}", leave=False)
    for _hr, sr, inp in pbar:
        inp = inp.to(device, non_blocking=True)
        sr = sr.to(device, non_blocking=True)

        pred = model(inp)
        loss, loss_dict = criterion(pred, sr)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        with torch.no_grad():
            psnr = compute_psnr(pred, sr).item()

        bs = inp.size(0)
        total_loss += loss_dict["total"] * bs
        total_psnr += psnr * bs
        count += bs

        pbar.set_postfix(loss=f"{loss_dict['total']:.4f}", psnr=f"{psnr:.2f}")

    return {
        "train/loss": total_loss / max(count, 1),
        "train/psnr": total_psnr / max(count, 1),
    }


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Evaluate on the held-out test split."""
    model.eval()

    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    count = 0

    for _hr, sr, inp in loader:
        inp = inp.to(device, non_blocking=True)
        sr = sr.to(device, non_blocking=True)

        pred = model(inp)
        _, loss_dict = criterion(pred, sr)
        psnr = compute_psnr(pred, sr).item()
        ssim = compute_ssim(pred, sr).item()

        bs = inp.size(0)
        total_loss += loss_dict["total"] * bs
        total_psnr += psnr * bs
        total_ssim += ssim * bs
        count += bs

    n = max(count, 1)
    return {
        "val/loss": total_loss / n,
        "val/psnr": total_psnr / n,
        "val/ssim": total_ssim / n,
    }


# ── Sweep Entry Point ─────────────────────────────────────────────────────

def sweep_run():
    """
    A single sweep trial. Called by wandb.agent() or directly.

    The function:
      1. Initialises a W&B run (sweep controller provides hyperparams)
      2. Builds config with sweep overrides
      3. Trains a proxy model and reports val/psnr every epoch
    """
    # Init W&B run — the sweep controller populates wandb.config
    run = wandb.init(reinit=True)
    sweep_params = dict(wandb.config)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Build config from base + sweep overrides
    cfg = build_sweep_config(sweep_params)
    set_seed(cfg.training.seed)

    device = torch.device(cfg.device)
    logger.info(
        "Sweep trial: w_l1=%.3f  w_freq=%.3f  w_wave=%.3f  w_lpips=%.3f | "
        "%d epochs @ %dpx on %s",
        cfg.loss.w_l1, cfg.loss.w_freq, cfg.loss.w_wave, cfg.loss.w_lpips,
        cfg.training.epochs, cfg.data.image_size, device,
    )

    # ── Data ──
    train_loader, test_loader = create_dataloader(
        cfg.data.data_dir,
        batch_size=cfg.training.batch_size,
        size=cfg.data.image_size,
        num_workers=cfg.data.num_workers,
        split_ratio=cfg.data.split_ratio,
        distributed=False,                  # No DDP for sweep proxy runs
    )

    # ── Model ──
    model = get_model(cfg.model.name, base_channels=cfg.model.base_channels).to(device)
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info("Model: %s (%.2fM params)", cfg.model.name, num_params)

    # ── Loss / Optimiser / Scheduler ──
    criterion = CombinedLoss(cfg).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )
    effective_epochs = max(1, cfg.training.epochs - cfg.loss.warmup_epochs)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=effective_epochs, eta_min=1e-6,
    )

    # ── Training loop ──
    best_psnr = 0.0

    for epoch in range(cfg.training.epochs):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion,
            device, epoch, cfg.training.epochs,
        )
        val_metrics = validate(model, test_loader, criterion, device)
        scheduler.step()

        best_psnr = max(best_psnr, val_metrics["val/psnr"])

        # Report to sweep controller (val/psnr is the optimisation target)
        wandb.log(
            {
                **train_metrics,
                **val_metrics,
                "best_psnr": best_psnr,
                "epoch": epoch + 1,
                "loss/w_l1": cfg.loss.w_l1,
                "loss/w_freq": cfg.loss.w_freq,
                "loss/w_wave": cfg.loss.w_wave,
                "loss/w_lpips": cfg.loss.w_lpips,
            },
            step=epoch + 1,
        )

        logger.info(
            "  [%02d/%d] train_loss=%.4f  val_psnr=%.2f  best=%.2f",
            epoch + 1, cfg.training.epochs,
            train_metrics["train/loss"],
            val_metrics["val/psnr"],
            best_psnr,
        )

    # Final summary
    wandb.run.summary["best_psnr"] = best_psnr
    wandb.run.summary["best_ssim"] = val_metrics["val/ssim"]
    wandb.run.summary["w_l1"] = cfg.loss.w_l1
    wandb.run.summary["w_freq"] = cfg.loss.w_freq
    wandb.run.summary["w_wave"] = cfg.loss.w_wave
    wandb.run.summary["w_lpips"] = cfg.loss.w_lpips

    logger.info("Trial complete — best val/psnr: %.2f", best_psnr)
    wandb.finish()


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    """
    Entry point — supports two modes:

    1. **Sweep mode** (default): Called by `wandb agent`. Params come from
       the sweep controller via wandb.config.

    2. **Standalone mode**: For testing a single configuration manually.
       Pass --standalone with explicit loss weights:
           python sweep_train.py --standalone --w_l1 0.3 --w_freq 0.5 \
                                 --w_wave 0.7 --w_lpips 0.2
    """
    parser = argparse.ArgumentParser(description="Sweep training agent")
    parser.add_argument("--standalone", action="store_true",
                        help="Run a single trial without W&B sweep controller")
    parser.add_argument("--base_config", type=str, default="configs/config.yaml")
    parser.add_argument("--proxy_epochs", type=int, default=20)
    parser.add_argument("--proxy_image_size", type=int, default=128)
    parser.add_argument("--w_l1", type=float, default=0.3)
    parser.add_argument("--w_freq", type=float, default=0.5)
    parser.add_argument("--w_wave", type=float, default=0.7)
    parser.add_argument("--w_lpips", type=float, default=0.2)
    args = parser.parse_args()

    if args.standalone:
        # Manual single-trial run (useful for debugging)
        wandb.init(
            project="underwater-sweep",
            name="standalone-trial",
            config={
                "base_config": args.base_config,
                "proxy_epochs": args.proxy_epochs,
                "proxy_image_size": args.proxy_image_size,
                "w_l1": args.w_l1,
                "w_freq": args.w_freq,
                "w_wave": args.w_wave,
                "w_lpips": args.w_lpips,
            },
            reinit=True,
        )
        sweep_run.__wrapped__ = True  # marker for standalone
        sweep_run()
    else:
        # Normal sweep agent mode
        sweep_run()


if __name__ == "__main__":
    main()
