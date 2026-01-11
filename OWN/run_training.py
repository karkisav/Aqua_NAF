"""
Complete training example for spectral distillation.
This script shows how to set up and run training with your TripleImageDataset.
"""

from config import Config, PathConfig, ModelConfig, DataConfig, LossConfig, TrainingConfig
from train import main as train_main
import sys


def setup_basic_experiment():
    """Basic experiment with default settings."""
    
    # Define your data directories
    # Option 1: Single directory
    train_dir = [
        '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_251230_155559/results',
        '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_260101_034336/results',
        '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_251230_154814/results'
    ]
    val_dir = ["/home/iit-dharwad/Underwater/DATASETS/EUVP/Paired/underwater_imagenet/validation", 
               "/home/iit-dharwad/Underwater/DATASETS/EUVP/Paired/underwater_dark/validation",
               "/home/iit-dharwad/Underwater/DATASETS/EUVP/Paired/underwater_scenes/validation"]
    
    # Option 2: Multiple directories (recommended - combine all your data)
    # train_dirs = [
    #     "/path/to/experiment1/results",
    #     "/path/to/experiment2/results",
    #     "/path/to/experiment3/results",
    # ]
    # For multiple dirs, pass as list in PathConfig
    
    config = Config(
        experiment_name="spectral_distillation_baseline",
        description="Baseline spectral distillation with L1 + FFT loss",
        tags=["baseline", "256px"],
        
        paths=PathConfig(
            train_inputs=train_dir,
            val_inputs=val_dir,
            checkpoint_dir="checkpoints/baseline",
            log_dir="logs/baseline"
        ),
        
        model=ModelConfig(
            base_ch=32,  # ~2M params
            use_se=True,
            residual_output=True
        ),
        
        data=DataConfig(
            image_size=256,
            batch_size=8,
            num_workers=4,
            use_augmentation=True,
            horizontal_flip=0.5
        ),
        
        loss=LossConfig(
            w_l1=1.0,
            w_freq=0.5,
            w_wave=0.1,
            w_lpips=0.1,
            warmup_epochs=5,
            freq_ramp_epochs=10,
            use_magnitude_only=True
        ),
        
        training=TrainingConfig(
            epochs=60,
            learning_rate=1e-4,
            use_amp=True,
            use_scheduler=True,
            scheduler_type="cosine",
            save_freq=5,
            use_tensorboard=True
        )
    )
    
    return config


def setup_ablation_magnitude_vs_complex():
    """Ablation: magnitude-only vs complex spectral loss."""
    
    configs = []
    
    # A3: Magnitude-only
    config_mag = Config(
        experiment_name="A3_spectral_magnitude",
        description="L1 + magnitude-only FFT loss",
        tags=["ablation", "magnitude"],
        paths=PathConfig(
            train_inputs="YOUR_TRAIN_DIR",
            val_inputs="YOUR_VAL_DIR",
            checkpoint_dir="checkpoints/A3_magnitude",
            log_dir="logs/A3_magnitude"
        ),
        model=ModelConfig(base_ch=32),
        data=DataConfig(image_size=256, batch_size=8),
        loss=LossConfig(
            w_l1=1.0,
            w_freq=0.5,
            w_wave=0.0,
            w_lpips=0.0,
            use_magnitude_only=True
        ),
        training=TrainingConfig(epochs=40, learning_rate=1e-4)
    )
    
    # A6: Complex
    config_complex = Config(
        experiment_name="A6_spectral_complex",
        description="L1 + complex FFT loss",
        tags=["ablation", "complex"],
        paths=PathConfig(
            train_inputs="YOUR_TRAIN_DIR",
            val_inputs="YOUR_VAL_DIR",
            checkpoint_dir="checkpoints/A6_complex",
            log_dir="logs/A6_complex"
        ),
        model=ModelConfig(base_ch=32),
        data=DataConfig(image_size=256, batch_size=8),
        loss=LossConfig(
            w_l1=1.0,
            w_freq=0.5,
            w_wave=0.0,
            w_lpips=0.0,
            use_magnitude_only=False  # Complex mode
        ),
        training=TrainingConfig(epochs=40, learning_rate=1e-4)
    )
    
    configs.append(config_mag)
    configs.append(config_complex)
    
    return configs


def setup_capacity_sweep():
    """Ablation: different model capacities."""
    
    configs = []
    
    for base_ch, name in [(24, "small"), (32, "medium"), (48, "large")]:
        config = Config(
            experiment_name=f"capacity_{name}_{base_ch}ch",
            description=f"Capacity sweep: base_ch={base_ch}",
            tags=["ablation", "capacity", name],
            paths=PathConfig(
                train_inputs="YOUR_TRAIN_DIR",
                val_inputs="YOUR_VAL_DIR",
                checkpoint_dir=f"checkpoints/capacity_{name}",
                log_dir=f"logs/capacity_{name}"
            ),
            model=ModelConfig(base_ch=base_ch),
            data=DataConfig(image_size=256, batch_size=8),
            loss=LossConfig(w_l1=1.0, w_freq=0.5, w_wave=0.1, w_lpips=0.1),
            training=TrainingConfig(epochs=60, learning_rate=1e-4)
        )
        configs.append(config)
    
    return configs


def setup_high_resolution():
    """Final model at 512x512 resolution."""
    
    config = Config(
        experiment_name="spectral_distillation_512",
        description="Final model at 512x512 resolution",
        tags=["final", "512px"],
        
        paths=PathConfig(
            train_inputs="YOUR_TRAIN_DIR",
            val_inputs="YOUR_VAL_DIR",
            checkpoint_dir="checkpoints/final_512",
            log_dir="logs/final_512"
        ),
        
        model=ModelConfig(
            base_ch=48,  # Larger capacity for higher resolution
            use_se=True,
            residual_output=True
        ),
        
        data=DataConfig(
            image_size=512,  # Higher resolution
            batch_size=4,     # Reduce batch size due to memory
            num_workers=4,
            use_augmentation=True
        ),
        
        loss=LossConfig(
            w_l1=1.0,
            w_freq=0.5,
            w_wave=0.1,
            w_lpips=0.1,
            warmup_epochs=5
        ),
        
        training=TrainingConfig(
            epochs=80,  # More epochs for better quality
            learning_rate=1e-4,
            use_amp=True,
            save_freq=5
        )
    )
    
    return config


def setup_with_multiple_dirs():
    """Example with multiple training directories combined."""
    
    # Combine all your experiment results
    train_dirs = [
        '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_251230_155559/results',
        '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_260101_034336/results',
        '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_251230_154814/results'
    ]
    
    # Use one for validation
    val_dir = '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_260101_034336/results'
    
    config = Config(
        experiment_name="spectral_multi_source",
        description="Training with multiple data sources combined",
        tags=["multi-source", "large-dataset"],
        
        paths=PathConfig(
            train_inputs=train_dirs,  # List of directories
            val_inputs=val_dir,
            checkpoint_dir="checkpoints/multi_source",
            log_dir="logs/multi_source"
        ),
        
        model=ModelConfig(base_ch=32),
        data=DataConfig(image_size=256, batch_size=8, use_augmentation=True),
        loss=LossConfig(w_l1=1.0, w_freq=0.5, w_wave=0.1, w_lpips=0.1),
        training=TrainingConfig(epochs=60, learning_rate=1e-4, use_amp=True)
    )
    
    return config


# ============================================================================
# Main execution functions
# ============================================================================

def run_experiment(config, save_config=True):
    """Run a single experiment with the given config."""
    
    # Save config
    if save_config:
        config_path = f"{config.paths.checkpoint_dir}/config.json"
        config.paths.create_dirs()
        config.save(config_path)
        print(f"Config saved to {config_path}")
    
    # Print summary
    print(config)
    
    # Run training (by temporarily modifying sys.argv)
    original_argv = sys.argv.copy()
    sys.argv = ['train.py']  # Reset argv for train.py
    
    # Import here to use the config
    from train import Trainer
    from dataloader import create_dataloaders
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(config)
    
    # Create trainer and run
    trainer = Trainer(config)
    trainer.train(train_loader, val_loader)
    
    # Restore argv
    sys.argv = original_argv


def run_all_ablations():
    """Run complete ablation study."""
    
    print("="*60)
    print("Running Complete Ablation Study")
    print("="*60)
    
    # Update these with your actual paths
    TRAIN_DIR = "YOUR_TRAIN_DIR"
    VAL_DIR = "YOUR_VAL_DIR"
    
    # 1. Baseline (L1 only)
    print("\n--- Running A1: L1 only ---")
    config_a1 = Config(
        experiment_name="A1_l1_only",
        paths=PathConfig(train_inputs=TRAIN_DIR, val_inputs=VAL_DIR,
                        checkpoint_dir="checkpoints/A1", log_dir="logs/A1"),
        loss=LossConfig(w_l1=1.0, w_freq=0.0, w_wave=0.0, w_lpips=0.0),
        training=TrainingConfig(epochs=40)
    )
    run_experiment(config_a1)
    
    # 2. L1 + Spectral (magnitude)
    print("\n--- Running A3: L1 + Spectral (magnitude) ---")
    config_a3 = Config(
        experiment_name="A3_spectral_mag",
        paths=PathConfig(train_inputs=TRAIN_DIR, val_inputs=VAL_DIR,
                        checkpoint_dir="checkpoints/A3", log_dir="logs/A3"),
        loss=LossConfig(w_l1=1.0, w_freq=0.5, w_wave=0.0, w_lpips=0.0, use_magnitude_only=True),
        training=TrainingConfig(epochs=40)
    )
    run_experiment(config_a3)
    
    # 3. Full (L1 + Spectral + Wavelet + LPIPS)
    print("\n--- Running A4: Full ---")
    config_a4 = Config(
        experiment_name="A4_full",
        paths=PathConfig(train_inputs=TRAIN_DIR, val_inputs=VAL_DIR,
                        checkpoint_dir="checkpoints/A4", log_dir="logs/A4"),
        loss=LossConfig(w_l1=1.0, w_freq=0.5, w_wave=0.1, w_lpips=0.1),
        training=TrainingConfig(epochs=40)
    )
    run_experiment(config_a4)


# ============================================================================
# Command-line interface
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run spectral distillation experiments")
    parser.add_argument('--mode', type=str, default='basic',
                       choices=['basic', 'ablation', 'capacity', 'high_res', 'multi_source', 'all_ablations'],
                       help='Experiment mode to run')
    parser.add_argument('--train_dir', type=str, 
                       default='/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_251230_155559/results',
                       help='Training data directory')
    parser.add_argument('--val_dir', type=str,
                       default='/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_260101_034336/results',
                       help='Validation data directory')
    
    args = parser.parse_args()
    
    # Update paths in configs
    def update_paths(cfg):
        cfg.paths.train_inputs = args.train_dir
        cfg.paths.val_inputs = args.val_dir
        return cfg
    
    if args.mode == 'basic':
        config = setup_basic_experiment()
        config = update_paths(config)
        run_experiment(config)
    
    elif args.mode == 'multi_source':
        config = setup_with_multiple_dirs()
        # Use default paths from config for multi-source
        run_experiment(config)
    
    elif args.mode == 'high_res':
        config = setup_high_resolution()
        config = update_paths(config)
        run_experiment(config)
    
    elif args.mode == 'all_ablations':
        run_all_ablations()
    
    else:
        print(f"Mode {args.mode} not fully implemented. Use 'basic' mode.")
        config = setup_basic_experiment()
        config = update_paths(config)
        run_experiment(config)