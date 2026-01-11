# Quick Start Guide - Spectral Distillation

Complete guide to get your spectral distillation training running in minutes.

---

## 📁 File Structure

Your project should look like this:

```
your_project/
├── model.py                    # Student architecture
├── config.py                   # Configuration classes
├── utils.py                    # Losses, metrics, helpers
├── dataset.py                  # Dataset adapter (with your TripleImageDataset)
├── train.py                    # Training loop
├── run_training.py             # Example training scripts
├── requirements.txt            # Dependencies
└── data/                       # Your data
    ├── experiment1/results/
    │   ├── image001_hr.png
    │   ├── image001_inf.png
    │   ├── image001_sr.png
    │   └── ...
    └── experiment2/results/
        └── ...
```

---

## 🚀 Installation

### Step 1: Create Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 2: Install Dependencies

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install lpips scikit-image tqdm matplotlib tensorboard
pip install pytorch_wavelets  # Optional but recommended
```

Or use requirements.txt:

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
torch>=2.0.0
torchvision>=0.15.0
lpips>=0.1.4
scikit-image>=0.20.0
tqdm>=4.65.0
matplotlib>=3.7.0
tensorboard>=2.13.0
pytorch_wavelets>=1.3.0
Pillow>=9.5.0
```

---

## 🎯 Basic Usage

### Option 1: Using run_training.py (Recommended)

```bash
# Simple training with your data
python run_training.py \
  --mode basic \
  --train_dir /path/to/your/train/results \
  --val_dir /path/to/your/val/results
```

### Option 2: Using train.py directly

```bash
python train.py \
  --train_inputs /path/to/train/results \
  --val_inputs /path/to/val/results \
  --image_size 256 \
  --batch_size 8 \
  --epochs 60 \
  --base_ch 32 \
  --name my_experiment
```

---

## 📊 Your Data Format

Your dataset already has the correct format! Each directory should contain triplets:

```
results/
├── image001_hr.png    # Ground truth (high resolution)
├── image001_inf.png   # Input (underwater/degraded)
├── image001_sr.png    # Teacher output (diffusion enhanced)
├── image002_hr.png
├── image002_inf.png
├── image002_sr.png
└── ...
```

The code automatically:
- Uses `_inf.png` as **input** (degraded underwater images)
- Uses `_sr.png` as **teacher** (your diffusion model outputs)
- Optionally uses `_hr.png` for ground-truth evaluation

---

## 🔧 Quick Configuration

### Edit run_training.py

Update the paths at the top of `setup_basic_experiment()`:

```python
def setup_basic_experiment():
    # CHANGE THESE TO YOUR PATHS
    train_dir = "/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_251230_155559/results"
    val_dir = "/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_260101_034336/results"
    
    # Or use multiple directories
    train_dirs = [
        "/path/to/experiment1/results",
        "/path/to/experiment2/results",
        "/path/to/experiment3/results",
    ]
```

Then run:

```bash
python run_training.py --mode basic
```

---

## 🎓 Training Modes

### 1. Basic Training (Start Here)

```bash
python run_training.py --mode basic
```

**What it does:**
- 60 epochs at 256×256 resolution
- L1 + Spectral + Wavelet + LPIPS losses
- Warmup + curriculum learning
- ~2M parameter model (base_ch=32)
- Saves checkpoints every 5 epochs

**Expected time:** 12-24 hours on RTX 3090

---

### 2. Multi-Source Training

Combine multiple experiment directories:

```python
# In run_training.py, setup_with_multiple_dirs()
train_dirs = [
    '/path/to/exp1/results',
    '/path/to/exp2/results',
    '/path/to/exp3/results'
]
```

```bash
python run_training.py --mode multi_source
```

---

### 3. High Resolution (512×512)

```bash
python run_training.py --mode high_res
```

**Changes:**
- Resolution: 512×512
- Batch size: 4 (reduced for memory)
- Model: base_ch=48 (~5M params)
- Epochs: 80

**Expected time:** 48-72 hours on RTX 3090

---

## 📈 Monitoring Training

### TensorBoard

```bash
tensorboard --logdir logs/
```

Open browser: `http://localhost:6006`

**Metrics to watch:**
- `train/total`: Should decrease steadily
- `val/lpips`: **Main metric** - lower is better (target: <0.10)
- `val/psnr`: Should increase (target: >25 dB)
- `val/ssim`: Should increase (target: >0.85)

---

## 🧪 Running Ablations

Test what loss components matter:

```bash
# A1: L1 only (baseline)
python train.py --name A1_l1_only \
  --train_inputs /your/train \
  --val_inputs /your/val \
  --epochs 40

# A3: L1 + Spectral (magnitude)
# Edit config to set: w_freq=0.5, w_wave=0.0, w_lpips=0.0

# A4: Full (all losses)
# Edit config to set: w_freq=0.5, w_wave=0.1, w_lpips=0.1
```

Or create a config file:

```python
from config import Config, LossConfig

config = Config(
    experiment_name="A3_spectral",
    loss=LossConfig(w_l1=1.0, w_freq=0.5, w_wave=0.0, w_lpips=0.0)
)
config.save("configs/A3.json")
```

```bash
python train.py --config configs/A3.json
```

---

## 🎯 Expected Results

After 60 epochs at 256×256:

| Metric | Target Value | Meaning |
|--------|-------------|---------|
| **LPIPS** | **< 0.10** | Perceptual similarity to teacher |
| **PSNR** | > 25 dB | Pixel accuracy |
| **SSIM** | > 0.85 | Structural similarity |
| **FPS** | > 30 | Inference speed (256×256) |

---

## 🐛 Troubleshooting

### Out of Memory

**Solution 1:** Reduce batch size
```bash
python train.py --batch_size 4  # or 2
```

**Solution 2:** Use smaller model
```bash
python train.py --base_ch 24
```

**Solution 3:** Disable mixed precision
Edit config: `training.use_amp = False`

---

### Loss Not Decreasing

**Check 1:** Is data loading correctly?

```python
from dataset import PairedDatasetAdapter
dataset = PairedDatasetAdapter("/your/train/dir", image_size=256)
print(f"Found {len(dataset)} samples")

# Check a sample
input_img, teacher_img = dataset[0]
print(f"Input range: [{input_img.min()}, {input_img.max()}]")
```

**Check 2:** Reduce spectral loss weight

Edit config: `loss.w_freq = 0.1` (instead of 0.5)

**Check 3:** Enable gradient clipping

Config already has: `training.clip_grad_norm = 1.0`

---

### Artifacts in Output

**Checkerboard pattern:**
- Model architecture already uses bilinear upsampling (correct)
- Reduce `w_freq` to 0.3 or 0.1

**Ringing/oscillations:**
- Use magnitude-only spectral loss: `loss.use_magnitude_only = True`
- Add small TV loss (need to implement in utils.py)

---

## 📊 Visualizing Results

### During Training

Checkpoints are saved with metrics. Load and visualize:

```python
import torch
from model import SpectralStudent
from PIL import Image
from torchvision import transforms

# Load model
model = SpectralStudent(base_ch=32)
checkpoint = torch.load("checkpoints/best_model.pth")
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Process image
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

input_img = Image.open("test_input.png").convert('RGB')
input_tensor = transform(input_img).unsqueeze(0)

with torch.no_grad():
    output = model(input_tensor)

# Save
output_img = transforms.ToPILImage()(output[0])
output_img.save("output.png")
```

---

## 🎓 Next Steps

### 1. Run Basic Experiment

```bash
python run_training.py --mode basic
```

### 2. Monitor Progress

```bash
tensorboard --logdir logs/
```

### 3. Check Results

Look for `checkpoints/best_model.pth` with lowest LPIPS.

### 4. Run Inference

```python
from model import SpectralStudent
model = SpectralStudent(base_ch=32)
checkpoint = torch.load("checkpoints/best_model.pth")
model.load_state_dict(checkpoint['model_state_dict'])
# ... inference code above
```

### 5. Ablations (Optional)

Run experiments A1, A3, A4 to prove spectral loss helps:

```bash
# Edit run_training.py and use setup_ablation_magnitude_vs_complex()
```

### 6. Paper Results

Generate figures from technical guide:
- Radial FFT plots
- Visual comparisons
- Ablation tables

---

## 💡 Tips

1. **Start small:** Train for 10-20 epochs first to verify everything works
2. **Monitor LPIPS:** This is your main metric for matching teacher
3. **Save often:** Config already saves every 5 epochs
4. **Use multiple GPUs:** Modify train.py to use DataParallel if needed
5. **Combine data sources:** Use multiple experiment directories for more training data

---

## 📞 Common Commands Summary

```bash
# Basic training
python run_training.py --mode basic

# With custom paths
python run_training.py --mode basic \
  --train_dir /your/train \
  --val_dir /your/val

# Direct training script
python train.py \
  --train_inputs /train/dir \
  --val_inputs /val/dir \
  --batch_size 8 \
  --epochs 60 \
  --name exp1

# Resume training
python train.py --resume checkpoints/checkpoint_epoch_30.pth

# TensorBoard monitoring
tensorboard --logdir logs/

# Test dataset
python dataset.py
```

---

**You're ready to train! Start with basic mode and monitor TensorBoard.** 🚀