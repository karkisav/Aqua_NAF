"""
Training Script for Underwater Image Enhancement

Supports single-GPU and multi-GPU training via PyTorch DDP.

Usage:
    # Single GPU
    python train.py

    # Multi-GPU (Distributed Data Parallel)
    torchrun --nproc_per_node=NUM_GPUS train.py

    # Custom config with CLI overrides
    python train.py --config custom.yaml --epochs 200 --lr 1e-3
"""

import argparse
import logging
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
import wandb
from tqdm import tqdm

from uie.config import load_config
from uie.dataloader import create_dataloader, create_val_loader
from uie.losses import CombinedLoss
from uie.logging_utils import (
    init_wandb,
    log_comparison_table,
    log_gradient_flow,
    log_images,
    log_model_summary,
)
from uie.metrics import compute_psnr, compute_ssim
from uie.models import get_model
from uie.utils import (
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

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────

GRAD_CLIP_NORM = 5.0
PSNR_IMPROVEMENT_THRESHOLD = 0.5  # dB improvement to trigger W&B alert
GRADIENT_LOG_MULTIPLIER = 5       # log gradients every N × log_images_every


# ── CLI / Config ───────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train underwater enhancement model")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--wandb", action="store_true", default=None)
    parser.add_argument("--run_name", type=str, default=None)
    return parser.parse_args()


def get_config():
    """Load YAML config and apply CLI overrides."""
    args = parse_args()
    overrides = {
        "training.epochs": args.epochs,
        "training.batch_size": args.batch_size,
        "training.lr": args.lr,
        "model.name": args.model,
        "logging.wandb": args.wandb,
        "logging.run_name": args.run_name,
    }
    cfg = load_config(args.config, overrides)
    cfg.resume = args.resume
    return cfg


# ── Training Loop ──────────────────────────────────────────────────────────

def train_one_epoch(
    model, loader, optimizer, criterion, cfg,
    epoch, global_step, val_loader=None, *, rank=0,
):
    """Train for one epoch with optional DDP synchronisation."""
    model.train()
    criterion.update_epoch(epoch)

    # DistributedSampler must know the epoch for proper shuffling
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)

    meters = create_meters()
    last_batch = None
    is_main = is_main_process(rank)

    pbar = tqdm(
        loader,
        desc=f"Epoch {epoch + 1}/{cfg.training.epochs}",
        disable=not is_main,
    )

    for hr, sr, inp in pbar:
        # Forward
        inp = inp.to(cfg.device, non_blocking=True)
        sr = sr.to(cfg.device, non_blocking=True)
        pred = model(inp)

        total_loss, loss_dict = criterion(pred, sr)

        # Backward
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
        optimizer.step()

        # Metrics (local, aggregated after epoch)
        with torch.no_grad():
            psnr = compute_psnr(pred, sr).item()
            ssim = compute_ssim(pred, sr).item()

        batch_size = inp.size(0)
        update_meters(meters, loss_dict, psnr, ssim, batch_size)
        last_batch = (hr.cpu(), sr.cpu(), inp.cpu())
        global_step += 1

        # Logging — rank 0 only
        if is_main and cfg.logging.wandb:
            _log_step(cfg, global_step, loss_dict, psnr, ssim, grad_norm, optimizer, epoch)
            _log_visuals(cfg, global_step, model, last_batch, val_loader)

        if is_main:
            pbar.set_postfix(
                loss=f"{meters['total'].avg:.4f}",
                psnr=f"{meters['psnr'].avg:.2f}",
                step=global_step,
            )

    # Aggregate metrics across all ranks (no-op for single GPU)
    reduce_meters(meters)
    return meters_to_dict(meters, prefix="train"), last_batch, global_step


def _log_step(cfg, step, loss_dict, psnr, ssim, grad_norm, optimizer, epoch):
    """Log per-step training scalars to W&B."""
    if step % cfg.logging.log_every != 0:
        return

    wandb.log(
        {
            "train/loss_total": loss_dict["total"],
            "train/loss_l1": loss_dict["l1"],
            "train/loss_freq": loss_dict["freq"],
            "train/loss_wave": loss_dict["wave"],
            "train/loss_lpips": loss_dict["lpips"],
            "train/w_l1": loss_dict["w_l1"],
            "train/w_freq": loss_dict["w_freq"],
            "train/w_wave": loss_dict["w_wave"],
            "train/w_lpips": loss_dict["w_lpips"],
            "train/psnr": psnr,
            "train/ssim": ssim,
            "train/grad_norm": (
                grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm
            ),
            "lr": optimizer.param_groups[0]["lr"],
            "epoch": epoch + 1,
            "step": step,
        },
        step=step,
    )


def _log_visuals(cfg, step, model, last_batch, val_loader):
    """Log sample images and gradient flow at appropriate intervals."""
    raw = unwrap_model(model)

    if step % cfg.logging.log_images_every == 0:
        log_images(raw, last_batch, val_loader, cfg, step)
        model.train()

    if step % (cfg.logging.log_images_every * GRADIENT_LOG_MULTIPLIER) == 0:
        log_gradient_flow(raw.named_parameters(), step)


@torch.no_grad()
def validate(model, loader, criterion, cfg):
    """Evaluate on the held-out split.  Metrics are reduced across ranks."""
    model.eval()
    meters = create_meters()

    for hr, sr, inp in loader:
        inp = inp.to(cfg.device, non_blocking=True)
        sr = sr.to(cfg.device, non_blocking=True)
        pred = model(inp)

        _, loss_dict = criterion(pred, sr)
        psnr = compute_psnr(pred, sr).item()
        ssim = compute_ssim(pred, sr).item()
        update_meters(meters, loss_dict, psnr, ssim, inp.size(0))

    reduce_meters(meters)
    return meters_to_dict(meters, prefix="val")


# ── Component Setup ────────────────────────────────────────────────────────

def setup_training(cfg, *, distributed=False, local_rank=0):
    """Build data loaders, model, loss, optimiser, and scheduler."""

    # ── Data ──
    train_loader, test_loader = create_dataloader(
        cfg.data.data_dir,
        batch_size=cfg.training.batch_size,
        size=cfg.data.image_size,
        num_workers=cfg.data.num_workers,
        split_ratio=cfg.data.split_ratio,
        distributed=distributed,
    )

    val_loader = None
    if cfg.data.val_dirs:
        val_loader = create_val_loader(
            cfg.data.val_dirs,
            size=cfg.data.image_size,
            batch_size=cfg.training.batch_size,
            num_workers=cfg.data.num_workers,
        )

    # ── Model ──
    model = get_model(cfg.model.name, base_channels=cfg.model.base_channels)
    model = model.to(cfg.device)

    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
        logger.info("Wrapped model with DDP on cuda:%d", local_rank)

    # ── Loss & Optimiser ──
    criterion = CombinedLoss(cfg).to(cfg.device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    effective_epochs = max(1, cfg.training.epochs - cfg.loss.warmup_epochs)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=effective_epochs, eta_min=1e-6,
    )

    return {
        "train_loader": train_loader,
        "test_loader": test_loader,
        "val_loader": val_loader,
        "model": model,
        "criterion": criterion,
        "optimizer": optimizer,
        "scheduler": scheduler,
    }


# ── Entry Point ────────────────────────────────────────────────────────────

def main():
    # 1. Distributed process group (no-op for single GPU)
    rank, local_rank, distributed = setup_distributed()
    is_main = is_main_process(rank)

    logging.basicConfig(
        level=logging.INFO if is_main else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 2. Config & seed
    cfg = get_config()
    set_seed(cfg.training.seed)

    if distributed:
        cfg.device = f"cuda:{local_rank}"

    # 3. Directories (rank 0 only to avoid filesystem race)
    ckpt_dir = Path(cfg.checkpoint.dir)
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 4. Build components
    components = setup_training(cfg, distributed=distributed, local_rank=local_rank)
    model     = components["model"]
    optimizer = components["optimizer"]
    scheduler = components["scheduler"]
    criterion = components["criterion"]

    # 5. Resume from checkpoint
    start_epoch, best_psnr = 0, 0.0
    if cfg.resume:
        start_epoch, metrics = load_checkpoint(
            cfg.resume, unwrap_model(model), optimizer, scheduler, cfg.device,
        )
        best_psnr = metrics.get("best_psnr", 0.0)

    # 6. W&B (rank 0 only)
    if is_main and cfg.logging.wandb:
        init_wandb(cfg)
        wandb.watch(model, log="all", log_freq=cfg.logging.log_every * 2, log_graph=True)
        log_model_summary(unwrap_model(model), cfg)

    # 7. Training summary
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info("=" * 60)
    logger.info("  Model: %s (%.2fM params)", cfg.model.name, num_params)
    logger.info("  Device: %s | DDP: %s", cfg.device, distributed)
    if distributed:
        logger.info("  World size: %d", dist.get_world_size())
    logger.info("  Train: %d samples", len(components["train_loader"].dataset))
    logger.info("  Test:  %d samples", len(components["test_loader"].dataset))
    if components["val_loader"]:
        logger.info("  Val:   %d samples", len(components["val_loader"].dataset))
    logger.info("=" * 60)

    # 8. Training loop
    log_table_every = cfg.get("logging.log_table_every", 10)
    global_step = start_epoch * len(components["train_loader"])
    val_metrics: dict = {}

    for epoch in range(start_epoch, cfg.training.epochs):
        train_metrics, _, global_step = train_one_epoch(
            model, components["train_loader"], optimizer, criterion,
            cfg, epoch, global_step, components["val_loader"],
            rank=rank,
        )

        val_metrics = validate(model, components["test_loader"], criterion, cfg)
        scheduler.step()

        # ── Rank-0 bookkeeping ──
        if is_main:
            is_best = val_metrics["val/psnr"] > best_psnr

            if cfg.logging.wandb:
                wandb.log(
                    {**val_metrics, "epoch": epoch + 1, "step": global_step},
                    step=global_step,
                )
                if (epoch + 1) % log_table_every == 0 or epoch == 0:
                    log_comparison_table(
                        unwrap_model(model), components["test_loader"],
                        cfg, global_step,
                        table_name=f"val/comparison_epoch_{epoch + 1}",
                    )
                if is_best and val_metrics["val/psnr"] > best_psnr + PSNR_IMPROVEMENT_THRESHOLD:
                    wandb.alert(
                        title="New Best Model!",
                        text=f"PSNR: {val_metrics['val/psnr']:.2f} at epoch {epoch + 1}",
                        level=wandb.AlertLevel.INFO,
                    )

            logger.info(
                "[%03d/%d] Loss: %.4f | PSNR: %.2f | Val PSNR: %.2f",
                epoch + 1, cfg.training.epochs,
                train_metrics["train/total"], train_metrics["train/psnr"],
                val_metrics["val/psnr"],
            )

            if is_best:
                best_psnr = val_metrics["val/psnr"]

            ckpt_payload = {"best_psnr": best_psnr, **val_metrics}
            save_checkpoint(
                model, optimizer, scheduler, epoch + 1,
                ckpt_payload, str(ckpt_dir / "latest.pth"),
                model_name=cfg.model.name,
            )
            if is_best:
                save_checkpoint(
                    model, optimizer, scheduler, epoch + 1,
                    ckpt_payload, str(ckpt_dir / "best.pth"),
                    model_name=cfg.model.name,
                )
            if (epoch + 1) % cfg.checkpoint.save_every == 0:
                save_checkpoint(
                    model, optimizer, scheduler, epoch + 1,
                    ckpt_payload, str(ckpt_dir / f"epoch_{epoch + 1:03d}.pth"),
                    model_name=cfg.model.name,
                )

    # 9. Wrap up
    if is_main:
        logger.info("=" * 60)
        logger.info("  Training complete — best PSNR: %.2f", best_psnr)
        logger.info("=" * 60)

        if cfg.logging.wandb:
            wandb.run.summary["final/best_psnr"] = best_psnr
            wandb.run.summary["final/best_ssim"] = val_metrics.get("val/ssim", 0)
            wandb.run.summary["final/total_epochs"] = cfg.training.epochs

            log_comparison_table(
                unwrap_model(model), components["test_loader"],
                cfg, global_step,
                table_name="final/test_comparison", max_samples=32,
            )
            wandb.alert(
                title="Training Complete",
                text=f"Best PSNR: {best_psnr:.2f}",
                level=wandb.AlertLevel.INFO,
            )
            wandb.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()
