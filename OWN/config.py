"""
Configuration file for spectral distillation training.
All hyperparameters and paths in one place.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PathConfig:
    """File paths and directories."""
    # Data paths
    train_inputs: str = "data/pairs_train/inputs"
    train_teachers: str = "data/pairs_train/teachers"
    val_inputs: str = "data/pairs_val/inputs"
    val_teachers: str = "data/pairs_val/teachers"
    
    # Output paths
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    results_dir: str = "results"
    
    # Best model save path
    best_model_path: str = "checkpoints/best_model.pth"
    
    def create_dirs(self):
        """Create necessary directories."""
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    in_channels: int = 3
    out_channels: int = 3
    base_ch: int = 32  # 24, 32, or 48 for different capacities
    use_se: bool = True  # Squeeze-Excitation blocks
    residual_output: bool = True  # Output as residual


@dataclass
class DataConfig:
    """Data loading configuration."""
    image_size: int = 256  # 256 for experiments, 512 for final
    batch_size: int = 8  # Reduce to 4 for 512x512
    num_workers: int = 4
    pin_memory: bool = True
    
    # Augmentation
    use_augmentation: bool = True
    horizontal_flip: float = 0.5
    vertical_flip: float = 0.0
    rotation_prob: float = 0.0


@dataclass
class LossConfig:
    """Loss function weights and configuration."""
    # Loss weights (final values after warmup)
    w_l1: float = 1.0
    w_freq: float = 0.5
    w_wave: float = 0.1
    w_lpips: float = 0.1
    
    # Warmup configuration
    warmup_epochs: int = 5  # Epochs with only L1 loss
    freq_ramp_epochs: int = 10  # Epochs to ramp up freq loss from 0 to w_freq
    
    # Spectral loss configuration
    use_magnitude_only: bool = True  # True = magnitude only, False = complex
    use_band_weights: bool = True  # Weight different frequency bands
    num_freq_bands: int = 100  # Number of radial frequency bands
    
    # Wavelet configuration
    wavelet_levels: int = 3
    wavelet_type: str = "haar"  # "haar", "db1", "db2", etc.
    
    # LPIPS configuration
    lpips_net: str = "alex"  # "alex", "vgg", or "squeeze"


@dataclass
class TrainingConfig:
    """Training loop configuration."""
    # Basic training
    epochs: int = 60
    seed: int = 42
    device: str = "cuda"  # "cuda" or "cpu"
    
    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 1e-6
    optimizer: str = "adamw"  # "adam" or "adamw"
    
    # Learning rate scheduling
    use_scheduler: bool = True
    scheduler_type: str = "cosine"  # "cosine", "step", or "plateau"
    scheduler_t_max: Optional[int] = None  # For cosine (defaults to epochs)
    
    # Mixed precision training
    use_amp: bool = True
    
    # Gradient clipping
    clip_grad_norm: Optional[float] = 1.0
    
    # Checkpointing
    save_freq: int = 5  # Save checkpoint every N epochs
    save_best_only: bool = False  # Also save periodic checkpoints
    
    # Logging
    log_freq: int = 50  # Log every N iterations
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    
    # Validation
    val_freq: int = 1  # Validate every N epochs
    
    # Resume training
    resume_from: Optional[str] = None  # Path to checkpoint to resume from


@dataclass
class Config:
    """Main configuration combining all sub-configs."""
    paths: PathConfig = field(default_factory=PathConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    # Experiment tracking
    experiment_name: str = "spectral_distillation"
    description: str = "Baseline spectral distillation experiment"
    tags: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        """Post-initialization setup."""
        # Set scheduler T_max to epochs if not specified
        if self.training.scheduler_t_max is None:
            self.training.scheduler_t_max = self.training.epochs
        
        # Create directories
        self.paths.create_dirs()
    
    def save(self, path: str):
        """Save configuration to file."""
        import json
        from dataclasses import asdict
        
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)
    
    @classmethod
    def load(cls, path: str):
        """Load configuration from file."""
        import json
        
        with open(path, 'r') as f:
            config_dict = json.load(f)
        
        return cls(
            paths=PathConfig(**config_dict['paths']),
            model=ModelConfig(**config_dict['model']),
            data=DataConfig(**config_dict['data']),
            loss=LossConfig(**config_dict['loss']),
            training=TrainingConfig(**config_dict['training']),
            experiment_name=config_dict.get('experiment_name', 'spectral_distillation'),
            description=config_dict.get('description', ''),
            tags=config_dict.get('tags', [])
        )
    
    def __str__(self):
        """Pretty print configuration."""
        lines = ["=" * 60]
        lines.append("Configuration Summary")
        lines.append("=" * 60)
        
        lines.append(f"\nExperiment: {self.experiment_name}")
        lines.append(f"Description: {self.description}")
        if self.tags:
            lines.append(f"Tags: {', '.join(self.tags)}")
        
        lines.append("\n[Model]")
        lines.append(f"  Base channels: {self.model.base_ch}")
        lines.append(f"  Use SE blocks: {self.model.use_se}")
        lines.append(f"  Residual output: {self.model.residual_output}")
        
        lines.append("\n[Data]")
        lines.append(f"  Image size: {self.data.image_size}")
        lines.append(f"  Batch size: {self.data.batch_size}")
        lines.append(f"  Augmentation: {self.data.use_augmentation}")
        
        lines.append("\n[Loss]")
        lines.append(f"  L1 weight: {self.loss.w_l1}")
        lines.append(f"  Freq weight: {self.loss.w_freq}")
        lines.append(f"  Wave weight: {self.loss.w_wave}")
        lines.append(f"  LPIPS weight: {self.loss.w_lpips}")
        lines.append(f"  Warmup epochs: {self.loss.warmup_epochs}")
        lines.append(f"  Magnitude only: {self.loss.use_magnitude_only}")
        
        lines.append("\n[Training]")
        lines.append(f"  Epochs: {self.training.epochs}")
        lines.append(f"  Learning rate: {self.training.learning_rate}")
        lines.append(f"  Optimizer: {self.training.optimizer}")
        lines.append(f"  Mixed precision: {self.training.use_amp}")
        lines.append(f"  Scheduler: {self.training.scheduler_type if self.training.use_scheduler else 'None'}")
        
        lines.append("\n[Paths]")
        lines.append(f"  Train inputs: {self.paths.train_inputs}")
        lines.append(f"  Train teachers: {self.paths.train_teachers}")
        lines.append(f"  Checkpoints: {self.paths.checkpoint_dir}")
        
        lines.append("=" * 60)
        return "\n".join(lines)


def get_default_config():
    """Get default configuration."""
    return Config()


def get_ablation_configs():
    """Get configurations for ablation study."""
    configs = {}
    
    base = Config()
    
    # A0: Baseline L1 only (no teacher)
    configs['A0_baseline_l1'] = Config(
        experiment_name="A0_baseline_l1",
        description="Baseline with L1 loss only (no spectral)",
        tags=["ablation", "baseline"],
        loss=LossConfig(w_l1=1.0, w_freq=0.0, w_wave=0.0, w_lpips=0.0)
    )
    
    # A1: L1 to teacher
    configs['A1_l1_teacher'] = Config(
        experiment_name="A1_l1_teacher",
        description="L1 loss to teacher outputs",
        tags=["ablation", "l1-only"],
        loss=LossConfig(w_l1=1.0, w_freq=0.0, w_wave=0.0, w_lpips=0.0)
    )
    
    # A3: L1 + Spectral (magnitude)
    configs['A3_spectral_mag'] = Config(
        experiment_name="A3_spectral_magnitude",
        description="L1 + magnitude-only spectral loss",
        tags=["ablation", "spectral", "magnitude"],
        loss=LossConfig(w_l1=1.0, w_freq=0.5, w_wave=0.0, w_lpips=0.0, use_magnitude_only=True)
    )
    
    # A6: L1 + Spectral (complex)
    configs['A6_spectral_complex'] = Config(
        experiment_name="A6_spectral_complex",
        description="L1 + complex spectral loss",
        tags=["ablation", "spectral", "complex"],
        loss=LossConfig(w_l1=1.0, w_freq=0.5, w_wave=0.0, w_lpips=0.0, use_magnitude_only=False)
    )
    
    # A4: Full (L1 + Spectral + Wavelet)
    configs['A4_full'] = Config(
        experiment_name="A4_full_spectral_wavelet",
        description="L1 + spectral + wavelet losses",
        tags=["ablation", "full"],
        loss=LossConfig(w_l1=1.0, w_freq=0.5, w_wave=0.1, w_lpips=0.1)
    )
    
    return configs


if __name__ == "__main__":
    # Example usage
    config = get_default_config()
    print(config)
    
    # Save and load test
    config.save("config_test.json")
    loaded = Config.load("config_test.json")
    print("\n\nLoaded config matches:", str(config) == str(loaded))