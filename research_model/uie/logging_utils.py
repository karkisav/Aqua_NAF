"""
Weights & Biases logging utilities for training visualization.

Extracted from train.py for cleaner separation of concerns.
"""

import logging
from datetime import datetime
from typing import Optional

import torch
import torchvision.utils as vutils
import torchvision.transforms.functional as TF
import wandb

from .metrics import compute_psnr, compute_ssim

logger = logging.getLogger(__name__)


def init_wandb(cfg) -> wandb.sdk.wandb_run.Run:
    """
    Initialize W&B with comprehensive config and custom metrics.
    
    Sets up:
    - Informative run naming
    - Custom metric definitions
    - Step-based tracking
    """
    run_name = cfg.logging.run_name
    if run_name is None:
        timestamp = datetime.now().strftime("%m%d_%H%M")
        run_name = f"{cfg.model.name}_ch{cfg.model.base_channels}_{timestamp}"
    
    run = wandb.init(
        project=cfg.logging.project_name,
        name=run_name,
        config=cfg.flat_dict(),
        reinit=True,
        save_code=True,
        tags=[
            cfg.model.name,
            f"bs{cfg.training.batch_size}",
            f"lr{cfg.training.lr}",
            f"img{cfg.data.image_size}",
        ],
        notes=f"Underwater enhancement with {cfg.model.name}",
    )
    
    # Define metric tracking
    wandb.define_metric("step")
    wandb.define_metric("epoch")
    wandb.define_metric("train/*", step_metric="step")
    wandb.define_metric("val/*", step_metric="step")
    wandb.define_metric("train/psnr", step_metric="step", summary="max")
    wandb.define_metric("val/psnr", step_metric="step", summary="max")
    wandb.define_metric("val/ssim", step_metric="step", summary="max")
    wandb.define_metric("lr", step_metric="step")
    
    wandb.alert(
        title="Training Started",
        text=f"Starting run: {run_name}",
        level=wandb.AlertLevel.INFO,
        wait_duration=0
    )
    
    return run


def log_images(
    model: torch.nn.Module,
    train_batch: tuple,
    val_loader: Optional[torch.utils.data.DataLoader],
    cfg,
    step: int
) -> None:
    """Log sample images and error maps to W&B."""
    model.eval()
    images = {}
    
    with torch.no_grad():
        # Training samples
        hr, sr, inp = train_batch
        inp = inp[:4].to(cfg.device)
        sr = sr[:4].to(cfg.device)
        pred = torch.clamp(model(inp), 0, 1)

        # Input | Prediction | Target grid
        train_grid = vutils.make_grid(
            torch.cat([inp.cpu(), pred.cpu(), sr.cpu()], dim=0),
            nrow=4, normalize=False, padding=2
        )
        images["train/samples"] = wandb.Image(
            train_grid, caption="Input | Prediction | Target"
        )
        
        # Error map (normalized)
        error = torch.abs(pred - sr).mean(dim=1, keepdim=True)
        error = error / (error.max() + 1e-6)
        error_grid = vutils.make_grid(error.cpu(), nrow=4, padding=2)
        images["train/error_map"] = wandb.Image(error_grid)
        
        # Validation samples
        if val_loader is not None:
            val_in, val_out = [], []
            num_samples = cfg.logging.num_val_samples
            
            for batch in val_loader:
                if len(val_in) * cfg.training.batch_size >= num_samples:
                    break
                imgs = batch.to(cfg.device)
                out = torch.clamp(model(imgs), 0, 1)
                val_in.append(imgs.cpu())
                val_out.append(out.cpu())
            
            if val_in:
                val_in = torch.cat(val_in)[:num_samples]
                val_out = torch.cat(val_out)[:num_samples]
                val_grid = vutils.make_grid(
                    torch.cat([val_in, val_out], dim=0),
                    nrow=num_samples, padding=2
                )
                images["val/samples"] = wandb.Image(
                    val_grid, caption="Input | Enhanced"
                )
    
    wandb.log(images, step=step)
    model.train()


def log_comparison_table(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    cfg,
    step: int,
    table_name: str = "val/comparison",
    max_samples: int = 16
) -> None:
    """Log detailed per-sample comparison table with metrics."""
    model.eval()
    
    columns = ["idx", "input", "prediction", "target", "error_map", "psnr", "ssim", "l1"]
    table = wandb.Table(columns=columns)
    count = 0
    
    with torch.no_grad():
        for hr, sr, inp in loader:
            if count >= max_samples:
                break

            inp = inp.to(cfg.device)
            sr = sr.to(cfg.device)
            pred = torch.clamp(model(inp), 0, 1)

            for i in range(inp.size(0)):
                if count >= max_samples:
                    break
                
                inp_t, out, tgt = inp[i].cpu(), pred[i].cpu(), sr[i].cpu()
                
                # Per-sample metrics
                psnr = compute_psnr(pred[i:i+1], sr[i:i+1]).item()
                ssim = compute_ssim(pred[i:i+1], sr[i:i+1]).item()
                l1 = torch.mean(torch.abs(out - tgt)).item()
                
                # Error visualization
                error = torch.abs(out - tgt).mean(dim=0)
                error = (error / (error.max() + 1e-6) * 255).byte().numpy()
                
                table.add_data(
                    count,
                    wandb.Image(TF.to_pil_image(inp_t)),
                    wandb.Image(TF.to_pil_image(out)),
                    wandb.Image(TF.to_pil_image(tgt)),
                    wandb.Image(error),
                    round(psnr, 2),
                    round(ssim, 4),
                    round(l1, 4)
                )
                count += 1
    
    wandb.log({table_name: table}, step=step)
    model.train()


def log_gradient_flow(named_parameters, step: int) -> None:
    """Log gradient statistics for debugging."""
    grad_data = []
    
    for name, param in named_parameters:
        if param.grad is not None:
            grad = param.grad.abs()
            grad_data.append([
                name.replace('.', '/'),
                grad.mean().item(),
                grad.max().item(),
                grad.std().item() if param.grad.numel() > 1 else 0.0
            ])
    
    if grad_data:
        table = wandb.Table(
            data=grad_data,
            columns=["layer", "mean", "max", "std"]
        )
        wandb.log({"gradients/flow": table}, step=step)


def log_model_summary(model: torch.nn.Module, cfg) -> None:
    """Log model architecture statistics."""
    param_counts = {}
    
    for name, module in model.named_modules():
        if not list(module.children()):  # Leaf module
            module_type = type(module).__name__
            num_params = sum(p.numel() for p in module.parameters())
            if num_params > 0:
                param_counts[module_type] = param_counts.get(module_type, 0) + num_params
    
    # Bar chart of parameters by layer type
    table_data = [[k, v / 1e6] for k, v in sorted(param_counts.items(), key=lambda x: -x[1])]
    table = wandb.Table(data=table_data, columns=["layer_type", "params_M"])
    wandb.log({
        "model/params_by_type": wandb.plot.bar(
            table, "layer_type", "params_M",
            title="Parameters by Layer Type (Millions)"
        )
    })
    
    # Summary stats
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    wandb.run.summary["model/total_params_M"] = total / 1e6
    wandb.run.summary["model/trainable_params_M"] = trainable / 1e6
    wandb.run.summary["model/name"] = cfg.model.name
