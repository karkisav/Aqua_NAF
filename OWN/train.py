"""
Training script for spectral distillation.
Complete training loop with logging, checkpointing, and validation.
"""

import os
import argparse
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from colorama import Fore, Style, init as colorama_init
import torchvision.utils as vutils

# Initialize colorama
colorama_init(autoreset=True)

from model import SpectralStudent
from config import Config, get_default_config
from utils import (
    CombinedLoss, MetricsCalculator, set_seed,
    save_checkpoint, load_checkpoint, AverageMeter
)

# Assume you have a dataset.py with PairedDataset
# from dataset import PairedDataset


class Trainer:
    """Training manager for spectral distillation."""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.training.device)
        
        # Set random seed
        set_seed(config.training.seed)
        
        # Build model
        self.model = self._build_model()
        
        # Build optimizer and scheduler
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        
        # Build loss and metrics
        self.criterion = CombinedLoss(config).to(self.device)
        self.metrics_calc = MetricsCalculator(device=self.device)
        
        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if config.training.use_amp else None
        
        # Logging
        self.writer = None
        if config.training.use_tensorboard:
            self.writer = SummaryWriter(log_dir=config.paths.log_dir)
        
        # Wandb
        if config.training.use_wandb:
            import wandb
            wandb.init(
                project=config.training.wandb_project,
                entity=config.training.wandb_entity,
                name=config.experiment_name,
                config=config.__dict__
            )
            self.wandb = wandb
        else:
            self.wandb = None
        
        # Training state
        self.start_epoch = 0
        self.best_lpips = float('inf')
        self.global_step = 0
        
        # Resume if checkpoint provided
        if config.training.resume_from:
            self._resume_training(config.training.resume_from)
    
    def _build_model(self):
        """Build student model."""
        model = SpectralStudent(
            in_channels=self.config.model.in_channels,
            out_channels=self.config.model.out_channels,
            base_ch=self.config.model.base_ch,
            use_se=self.config.model.use_se,
            residual_output=self.config.model.residual_output
        ).to(self.device)
        
        num_params = model.count_parameters()
        print(f"Model built: {num_params:,} parameters ({num_params/1e6:.2f}M)")
        
        return model
    
    def _build_optimizer(self):
        """Build optimizer."""
        cfg = self.config.training
        
        if cfg.optimizer.lower() == 'adam':
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay
            )
        elif cfg.optimizer.lower() == 'adamw':
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")
        
        return optimizer
    
    def _build_scheduler(self):
        """Build learning rate scheduler."""
        if not self.config.training.use_scheduler:
            return None
        
        cfg = self.config.training
        
        if cfg.scheduler_type == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=cfg.scheduler_t_max
            )
        elif cfg.scheduler_type == 'step':
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=cfg.epochs // 3,
                gamma=0.1
            )
        elif cfg.scheduler_type == 'plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                patience=5
            )
        else:
            raise ValueError(f"Unknown scheduler: {cfg.scheduler_type}")
        
        return scheduler
    
    def _resume_training(self, checkpoint_path):
        """Resume training from checkpoint."""
        self.start_epoch, metrics = load_checkpoint(
            checkpoint_path,
            self.model,
            self.optimizer,
            self.scheduler,
            self.device
        )
        self.best_lpips = metrics.get('best_lpips', float('inf'))
        print(f"Resumed from epoch {self.start_epoch}, best LPIPS: {self.best_lpips:.4f}")
    
    def train_epoch(self, train_loader, epoch):
        """Train for one epoch."""
        self.model.train()
        self.criterion.update_epoch(epoch)
        
        # Meters for averaging
        loss_meters = {
            'total': AverageMeter(),
            'l1': AverageMeter(),
            'freq': AverageMeter(),
            'wave': AverageMeter(),
            'lpips': AverageMeter()
        }
        
        # Store samples for tensorboard logging
        log_images = None
        
        pbar = tqdm(
            train_loader,
            desc=f"{Fore.CYAN}Train{Style.RESET_ALL} [{Fore.GREEN}Epoch {epoch+1:02d}/{self.config.training.epochs}{Style.RESET_ALL}]",
            bar_format='{l_bar}{bar:20}{r_bar}',
            colour='green',
            dynamic_ncols=True
        )
        
        for batch_idx, (inputs, teachers) in enumerate(pbar):
            inputs = inputs.to(self.device)
            teachers = teachers.to(self.device)
            
            # Forward pass with mixed precision
            if self.config.training.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(inputs)
                
                # Compute loss outside autocast to avoid dtype mismatch with pytorch_wavelets
                loss, loss_dict = self.criterion(outputs.float(), teachers.float())
                
                # Backward pass
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config.training.clip_grad_norm:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.clip_grad_norm
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(inputs)
                loss, loss_dict = self.criterion(outputs, teachers)
                
                self.optimizer.zero_grad()
                loss.backward()
                
                if self.config.training.clip_grad_norm:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.clip_grad_norm
                    )
                
                self.optimizer.step()
            
            # Update meters
            batch_size = inputs.size(0)
            for key in loss_meters:
                if key in loss_dict:
                    loss_meters[key].update(loss_dict[key], batch_size)
            
            # Update progress bar with formatted output
            pbar.set_postfix_str(
                f"{Fore.YELLOW}loss{Style.RESET_ALL}={loss_meters['total'].avg:.4f} │ "
                f"{Fore.BLUE}L1{Style.RESET_ALL}={loss_meters['l1'].avg:.4f} │ "
                f"{Fore.MAGENTA}freq{Style.RESET_ALL}={loss_meters['freq'].avg:.4f} │ "
                f"{Fore.CYAN}lr{Style.RESET_ALL}={self.optimizer.param_groups[0]['lr']:.2e}"
            )
            
            # Store first batch images for logging
            if batch_idx == 0:
                log_images = (inputs[:4].detach(), outputs[:4].detach(), teachers[:4].detach())
            
            # Log to tensorboard
            if self.writer and batch_idx % self.config.training.log_freq == 0:
                for key, meter in loss_meters.items():
                    self.writer.add_scalar(f'train/{key}', meter.val, self.global_step)
                self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], self.global_step)
            
            self.global_step += 1
        
        # Log images to tensorboard at end of epoch
        if self.writer and log_images is not None:
            inputs_img, outputs_img, teachers_img = log_images
            # Clamp values to [0, 1] for proper visualization
            inputs_img = torch.clamp(inputs_img, 0, 1)
            outputs_img = torch.clamp(outputs_img, 0, 1)
            teachers_img = torch.clamp(teachers_img, 0, 1)
            
            # Create image grids
            input_grid = vutils.make_grid(inputs_img, nrow=2, normalize=False, padding=2)
            output_grid = vutils.make_grid(outputs_img, nrow=2, normalize=False, padding=2)
            teacher_grid = vutils.make_grid(teachers_img, nrow=2, normalize=False, padding=2)
            
            self.writer.add_image('train/input', input_grid, epoch)
            self.writer.add_image('train/output', output_grid, epoch)
            self.writer.add_image('train/teacher', teacher_grid, epoch)
            
            # Side-by-side comparison
            comparison = torch.cat([input_grid, output_grid, teacher_grid], dim=2)
            self.writer.add_image('train/comparison_input_output_teacher', comparison, epoch)
        
        # Epoch summary
        epoch_loss = {k: v.avg for k, v in loss_meters.items()}
        return epoch_loss
    
    @torch.no_grad()
    def validate(self, val_loader, epoch):
        """Validate the model."""
        self.model.eval()
        
        loss_meters = {
            'total': AverageMeter(),
            'l1': AverageMeter(),
            'freq': AverageMeter(),
            'wave': AverageMeter(),
            'lpips': AverageMeter()
        }
        
        metric_meters = {
            'psnr': AverageMeter(),
            'ssim': AverageMeter(),
            'lpips': AverageMeter()
        }
        
        # Store samples for tensorboard logging
        log_images = None
        
        pbar = tqdm(
            val_loader,
            desc=f"{Fore.MAGENTA}Valid{Style.RESET_ALL} [{Fore.GREEN}Epoch {epoch+1:02d}/{self.config.training.epochs}{Style.RESET_ALL}]",
            bar_format='{l_bar}{bar:20}{r_bar}',
            colour='magenta',
            dynamic_ncols=True
        )
        
        for batch_idx, (inputs, teachers) in enumerate(pbar):
            inputs = inputs.to(self.device)
            teachers = teachers.to(self.device)
            
            # Forward pass
            outputs = self.model(inputs)
            loss, loss_dict = self.criterion(outputs, teachers)
            
            # Metrics
            metrics = self.metrics_calc(outputs, teachers)
            
            # Update meters
            batch_size = inputs.size(0)
            for key in loss_meters:
                if key in loss_dict:
                    loss_meters[key].update(loss_dict[key], batch_size)
            
            for key in metric_meters:
                if key in metrics:
                    metric_meters[key].update(metrics[key], batch_size)
            
            # Store first batch images for logging
            if batch_idx == 0:
                log_images = (inputs[:4].detach(), outputs[:4].detach(), teachers[:4].detach())
            
            pbar.set_postfix_str(
                f"{Fore.GREEN}PSNR{Style.RESET_ALL}={metric_meters['psnr'].avg:.2f}dB │ "
                f"{Fore.BLUE}SSIM{Style.RESET_ALL}={metric_meters['ssim'].avg:.4f} │ "
                f"{Fore.RED}LPIPS{Style.RESET_ALL}={metric_meters['lpips'].avg:.4f}"
            )
        
        # Log validation metrics
        val_loss = {k: v.avg for k, v in loss_meters.items()}
        val_metrics = {k: v.avg for k, v in metric_meters.items()}
        
        if self.writer:
            for key, val in val_loss.items():
                self.writer.add_scalar(f'val/loss_{key}', val, epoch)
            for key, val in val_metrics.items():
                self.writer.add_scalar(f'val/{key}', val, epoch)
            
            # Log validation images
            if log_images is not None:
                inputs_img, outputs_img, teachers_img = log_images
                # Clamp values to [0, 1] for proper visualization
                inputs_img = torch.clamp(inputs_img, 0, 1)
                outputs_img = torch.clamp(outputs_img, 0, 1)
                teachers_img = torch.clamp(teachers_img, 0, 1)
                
                # Create image grids
                input_grid = vutils.make_grid(inputs_img, nrow=2, normalize=False, padding=2)
                output_grid = vutils.make_grid(outputs_img, nrow=2, normalize=False, padding=2)
                teacher_grid = vutils.make_grid(teachers_img, nrow=2, normalize=False, padding=2)
                
                self.writer.add_image('val/input', input_grid, epoch)
                self.writer.add_image('val/output', output_grid, epoch)
                self.writer.add_image('val/teacher', teacher_grid, epoch)
                
                # Side-by-side comparison
                comparison = torch.cat([input_grid, output_grid, teacher_grid], dim=2)
                self.writer.add_image('val/comparison_input_output_teacher', comparison, epoch)
        
        if self.wandb:
            log_dict = {f'val/loss_{k}': v for k, v in val_loss.items()}
            log_dict.update({f'val/{k}': v for k, v in val_metrics.items()})
            self.wandb.log(log_dict, step=epoch)
        
        return val_loss, val_metrics
    
    def save_model(self, epoch, metrics, is_best=False):
        """Save model checkpoint."""
        # Save regular checkpoint
        if not self.config.training.save_best_only or epoch % self.config.training.save_freq == 0:
            checkpoint_path = os.path.join(
                self.config.paths.checkpoint_dir,
                f"checkpoint_epoch_{epoch}.pth"
            )
            save_checkpoint(
                self.model, self.optimizer, self.scheduler,
                epoch, metrics, checkpoint_path, self.config
            )
        
        # Save best model
        if is_best:
            best_path = self.config.paths.best_model_path
            save_checkpoint(
                self.model, self.optimizer, self.scheduler,
                epoch, metrics, best_path, self.config
            )
            print(f"{Fore.GREEN}✓ New best model saved!{Style.RESET_ALL} LPIPS: {Fore.YELLOW}{metrics.get('lpips', 0):.4f}{Style.RESET_ALL}")
    
    def train(self, train_loader, val_loader):
        """Main training loop."""
        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}{'Starting Training':^60}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(self.config)
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}\n")
        
        for epoch in range(self.start_epoch, self.config.training.epochs):
            # Train
            train_loss = self.train_epoch(train_loader, epoch)
            
            # Validate
            if epoch % self.config.training.val_freq == 0:
                val_loss, val_metrics = self.validate(val_loader, epoch)
                
                # Check if best model
                current_lpips = val_metrics.get('lpips', float('inf'))
                is_best = current_lpips < self.best_lpips
                if is_best:
                    self.best_lpips = current_lpips
                
                # Save checkpoint
                metrics = {
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'val_metrics': val_metrics,
                    'best_lpips': self.best_lpips
                }
                self.save_model(epoch, metrics, is_best)
                
                # # Print summary
                # print(f"\nEpoch {epoch} Summary:")
                # print(f"  Train Loss: {train_loss['total']:.4f}")
                # print(f"  Val PSNR: {val_metrics['psnr']:.2f} dB")
                # print(f"  Val SSIM: {val_metrics['ssim']:.4f}")
                # print(f"  Val LPIPS: {val_metrics['lpips']:.4f} (best: {self.best_lpips:.4f})")
            
            # Step scheduler
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss['total'])
                else:
                    self.scheduler.step()
        
        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}{'✓ Training Complete!':^60}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}Best LPIPS: {self.best_lpips:.4f}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        
        if self.writer:
            self.writer.close()
        
        if self.wandb:
            self.wandb.finish()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train spectral distillation student")
    
    # Config file
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config JSON file')
    
    # Override config options
    parser.add_argument('--train_inputs', type=str, default=None)
    parser.add_argument('--train_teachers', type=str, default=None)
    parser.add_argument('--val_inputs', type=str, default=None)
    parser.add_argument('--val_teachers', type=str, default=None)
    parser.add_argument('--image_size', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--base_ch', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--name', type=str, default=None)
    
    args = parser.parse_args()
    
    # Load config
    if args.config:
        config = Config.load(args.config)
    else:
        config = get_default_config()
    
    # Override with command line arguments
    if args.train_inputs:
        config.paths.train_inputs = args.train_inputs
    if args.train_teachers:
        config.paths.train_teachers = args.train_teachers
    if args.val_inputs:
        config.paths.val_inputs = args.val_inputs
    if args.val_teachers:
        config.paths.val_teachers = args.val_teachers
    if args.image_size:
        config.data.image_size = args.image_size
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.epochs:
        config.training.epochs = args.epochs
    if args.base_ch:
        config.model.base_ch = args.base_ch
    if args.lr:
        config.training.learning_rate = args.lr
    if args.seed:
        config.training.seed = args.seed
    if args.resume:
        config.training.resume_from = args.resume
    if args.name:
        config.experiment_name = args.name
    
    # Create directories
    config.paths.create_dirs()
    
    # Save config
    config.save(os.path.join(config.paths.checkpoint_dir, 'config.json'))
    
    # Build dataloaders using your TripleImageDataset
    from dataloader import create_dataloaders
    
    train_loader, val_loader = create_dataloaders(config)
    
    # Create trainer and train
    trainer = Trainer(config)
    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()