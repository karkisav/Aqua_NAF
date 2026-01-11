"""
Dataset wrapper for spectral distillation training.
Adapts TripleImageDataset to return (input, teacher) pairs.
"""

import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
import random


class TripleImageDataset(Dataset):
    """Original triple image dataset (hr, inf, sr)."""
    def __init__(self, root_dirs, transform=None):
        """
        Args:
            root_dirs (list or string): A list of directories (or a single directory path) 
                                        containing the images.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        # Ensure inputs are always a list, even if the user passes a single string
        if isinstance(root_dirs, str):
            root_dirs = [root_dirs]
            
        self.root_dirs = root_dirs
        self.transform = transform
        self.samples = []

        # Loop through every directory provided
        for current_dir in root_dirs:
            # 1. Find all Ground Truth (*_hr.png) files in the current directory
            hr_files = glob.glob(os.path.join(current_dir, '*_hr.png'))

            # 2. Match them with corresponding _inf and _sr files
            for hr_path in hr_files:
                base_path = hr_path.replace('_hr.png', '')
                
                inf_path = f"{base_path}_inf.png"
                sr_path = f"{base_path}_sr.png"

                # 3. Verify existence
                if os.path.exists(inf_path) and os.path.exists(sr_path):
                    self.samples.append({
                        'hr_path': hr_path,
                        'inf_path': inf_path,
                        'sr_path': sr_path
                    })
                else:
                    print(f"Warning: Missing parts in {current_dir} for {os.path.basename(base_path)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        paths = self.samples[idx]

        hr_image = Image.open(paths['hr_path']).convert('RGB')
        inf_image = Image.open(paths['inf_path']).convert('RGB')
        sr_image = Image.open(paths['sr_path']).convert('RGB')

        if self.transform:
            hr_image = self.transform(hr_image)
            inf_image = self.transform(inf_image)
            sr_image = self.transform(sr_image)

        return {
            'hr': hr_image,
            'inf': inf_image,
            'sr': sr_image,
            'filename': os.path.basename(paths['hr_path'])
        }


class PairedDatasetAdapter(Dataset):
    """
    Adapter for spectral distillation training.
    Returns (input, teacher) pairs where:
    - input = inf (underwater image)
    - teacher = sr (teacher output from diffusion)
    """
    def __init__(self, root_dirs, image_size=256, augment=False, 
                 horizontal_flip_prob=0.5, vertical_flip_prob=0.0, 
                 rotation_prob=0.0):
        """
        Args:
            root_dirs: Directory or list of directories with triplet images
            image_size: Target image size for training
            augment: Whether to apply data augmentation
            horizontal_flip_prob: Probability of horizontal flip
            vertical_flip_prob: Probability of vertical flip
            rotation_prob: Probability of random rotation
        """
        self.image_size = image_size
        self.augment = augment
        self.h_flip_prob = horizontal_flip_prob
        self.v_flip_prob = vertical_flip_prob
        self.rot_prob = rotation_prob
        
        # Base transform (resize + to tensor)
        self.base_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        
        # Load underlying dataset
        self.dataset = TripleImageDataset(
            root_dirs=root_dirs,
            transform=None  # We'll apply transforms manually
        )
        
        print(f"Loaded {len(self.dataset)} samples from {root_dirs}")
    
    def __len__(self):
        return len(self.dataset)
    
    def _apply_augmentation(self, input_img, teacher_img):
        """Apply synchronized augmentation to both images."""
        # Horizontal flip
        if random.random() < self.h_flip_prob:
            input_img = TF.hflip(input_img)
            teacher_img = TF.hflip(teacher_img)
        
        # Vertical flip
        if random.random() < self.v_flip_prob:
            input_img = TF.vflip(input_img)
            teacher_img = TF.vflip(teacher_img)
        
        # Random rotation (90, 180, 270 degrees)
        if random.random() < self.rot_prob:
            angle = random.choice([90, 180, 270])
            input_img = TF.rotate(input_img, angle)
            teacher_img = TF.rotate(teacher_img, angle)
        
        return input_img, teacher_img
    
    def __getitem__(self, idx):
        # Get triplet
        sample = self.dataset[idx]
        
        # Extract input (inf) and teacher (sr)
        input_pil = sample['inf']
        teacher_pil = sample['sr']
        
        # Apply augmentation (if enabled) BEFORE converting to tensor
        if self.augment:
            input_pil, teacher_pil = self._apply_augmentation(input_pil, teacher_pil)
        
        # Apply base transforms (resize + to tensor)
        input_tensor = self.base_transform(input_pil)
        teacher_tensor = self.base_transform(teacher_pil)
        
        # Return pair (input, teacher)
        return input_tensor, teacher_tensor


class PairedDatasetWithGroundTruth(Dataset):
    """
    Extended version that also returns ground truth for additional evaluation.
    Returns (input, teacher, ground_truth).
    """
    def __init__(self, root_dirs, image_size=256, augment=False,
                 horizontal_flip_prob=0.5, vertical_flip_prob=0.0,
                 rotation_prob=0.0):
        """
        Args:
            root_dirs: Directory or list of directories with triplet images
            image_size: Target image size
            augment: Whether to apply augmentation
        """
        self.image_size = image_size
        self.augment = augment
        self.h_flip_prob = horizontal_flip_prob
        self.v_flip_prob = vertical_flip_prob
        self.rot_prob = rotation_prob
        
        self.base_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        
        self.dataset = TripleImageDataset(
            root_dirs=root_dirs,
            transform=None
        )
        
        print(f"Loaded {len(self.dataset)} samples (with GT) from {root_dirs}")
    
    def __len__(self):
        return len(self.dataset)
    
    def _apply_augmentation(self, *images):
        """Apply synchronized augmentation to multiple images."""
        images = list(images)
        
        # Horizontal flip
        if random.random() < self.h_flip_prob:
            images = [TF.hflip(img) for img in images]
        
        # Vertical flip
        if random.random() < self.v_flip_prob:
            images = [TF.vflip(img) for img in images]
        
        # Random rotation
        if random.random() < self.rot_prob:
            angle = random.choice([90, 180, 270])
            images = [TF.rotate(img, angle) for img in images]
        
        return tuple(images)
    
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        
        input_pil = sample['inf']
        teacher_pil = sample['sr']
        gt_pil = sample['hr']
        
        # Apply augmentation
        if self.augment:
            input_pil, teacher_pil, gt_pil = self._apply_augmentation(
                input_pil, teacher_pil, gt_pil
            )
        
        # Convert to tensors
        input_tensor = self.base_transform(input_pil)
        teacher_tensor = self.base_transform(teacher_pil)
        gt_tensor = self.base_transform(gt_pil)
        
        return input_tensor, teacher_tensor, gt_tensor


def create_dataloaders(config):
    """
    Create train and validation dataloaders from config.
    
    Args:
        config: Configuration object with paths and data settings
    
    Returns:
        train_loader, val_loader
    """
    # Get directories from config
    train_dirs = config.paths.train_inputs  # Can be a list or single dir
    val_dirs = config.paths.val_inputs
    
    # Create datasets
    train_dataset = PairedDatasetAdapter(
        root_dirs=train_dirs,
        image_size=config.data.image_size,
        augment=config.data.use_augmentation,
        horizontal_flip_prob=config.data.horizontal_flip,
        vertical_flip_prob=config.data.vertical_flip,
        rotation_prob=config.data.rotation_prob
    )
    
    val_dataset = PairedDatasetAdapter(
        root_dirs=val_dirs,
        image_size=config.data.image_size,
        augment=False  # No augmentation for validation
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        drop_last=True  # Drop incomplete batches
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory
    )
    
    print(f"\nDataloaders created:")
    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples, {len(val_loader)} batches")
    
    return train_loader, val_loader


# --- Testing and Usage Example ---

def test_dataset():
    """Test the dataset adapter."""
    from config import get_default_config
    
    print("Testing PairedDatasetAdapter...")
    
    # Example directories (replace with your actual paths)
    test_dirs = [
        '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_251230_155559/results',
        '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_260101_034336/results',
        '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_251230_154814/results'
    ]
    
    # Create dataset
    dataset = PairedDatasetAdapter(
        root_dirs=test_dirs,
        image_size=256,
        augment=True,
        horizontal_flip_prob=0.5
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Get a sample
    if len(dataset) > 0:
        input_img, teacher_img = dataset[0]
        print(f"Input shape: {input_img.shape}")
        print(f"Teacher shape: {teacher_img.shape}")
        print(f"Input range: [{input_img.min():.3f}, {input_img.max():.3f}]")
        print(f"Teacher range: [{teacher_img.min():.3f}, {teacher_img.max():.3f}]")
        
        # Create dataloader
        loader = DataLoader(dataset, batch_size=4, shuffle=True)
        
        # Get a batch
        batch_input, batch_teacher = next(iter(loader))
        print(f"\nBatch input shape: {batch_input.shape}")
        print(f"Batch teacher shape: {batch_teacher.shape}")
    else:
        print("No samples found!")


if __name__ == '__main__':
    test_dataset()