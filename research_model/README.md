# Underwater Image Enhancement — Research Model

Frequency-aware student network for real-time underwater image enhancement, trained via knowledge distillation.

## Project Structure

```
research_model/
├── configs/                  # YAML configuration files
│   ├── config.yaml           #   Training hyperparameters
│   └── sweep_config.yaml     #   W&B sweep definition
│
├── scripts/                  # Utility & shell scripts
│   ├── run_sweep.sh          #   Launch multi-GPU sweep agents
│   └── organize_data.py      #   Reorganize raw images into hr/sr/inf
│
├── uie/                      # Python package (Underwater Image Enhancement)
│   ├── __init__.py            #   Public API
│   ├── config.py              #   YAML config loader with dot-notation access
│   ├── dataloader.py          #   Triplet dataset & DataLoader factories
│   ├── losses.py              #   Spectral, Wavelet, LPIPS, combined loss
│   ├── metrics.py             #   PSNR, SSIM, LPIPS metrics
│   ├── utils.py               #   Seeds, checkpoints, AverageMeter
│   ├── logging_utils.py       #   W&B logging helpers
│   └── models/                #   Model architectures
│       ├── __init__.py        #     Registry & get_model() factory
│       ├── blocks.py          #     Reusable building blocks
│       ├── student_unet.py    #     StudentUNetFreq & Lite
│       └── factorized.py      #     FactorizedAquaStudent
│
├── train.py                  # Main training entry point
├── train_sweep.py            # W&B hyperparameter sweep entry point
├── inference.py              # Single-image / batch inference & benchmarking
│
├── checkpoints/              # Saved model weights (gitignored)
└── data/                     # Training data: hr/, sr/, inf/ (gitignored)
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Organise raw distilled images into `data/{hr,sr,inf}/`:

```bash
python scripts/organize_data.py <input_folder> -o ./data
```

### 3. Train

```bash
# Default config
python train.py

# Custom config with overrides
python train.py --config configs/config.yaml --epochs 200 --lr 1e-3

# Resume from checkpoint
python train.py --resume checkpoints/latest.pth
```

### 4. Hyperparameter Sweep (W&B)

```bash
# Create sweep
wandb sweep --project underwater-loss-opt configs/sweep_config.yaml

# Launch agents (2 GPUs)
./scripts/run_sweep.sh <entity>/<project>/<sweep_id>
```

### 5. Inference

```bash
# Single image
python inference.py -i image.jpg -c checkpoints/best.pth

# Directory batch
python inference.py -i ./input_images -o ./enhanced -c checkpoints/best.pth

# Benchmark speed
python inference.py -c checkpoints/best.pth --benchmark
```

## Available Models

| Name | Params | Description |
|------|--------|-------------|
| `student_unet` | ~1.2M | Frequency-aware residual UNet (default) |
| `student_unet_lite` | ~0.3M | Lightweight UNet variant |
| `factorized` | ~0.1M | Ultra-lightweight separable convolutions |

## Loss Components

- **L1**: Pixel-wise reconstruction
- **Spectral**: FFT-based frequency domain matching
- **Wavelet**: Multi-scale Haar wavelet loss
- **LPIPS**: Perceptual similarity (AlexNet backbone)

Loss scheduling: L1-only warmup → gradual spectral/wavelet ramp → full training with LPIPS.
