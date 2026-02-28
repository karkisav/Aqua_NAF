"""
Underwater Image Dataset Loader

Loads triplet images from hr/, sr/, inf/ folders:
- HR: Ground Truth | SR: Teacher output | INF: Input (degraded) images
"""

import glob
import logging
import os
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff")


def _glob_images(directory: str) -> List[str]:
    """Glob all supported image files in a directory."""
    paths: List[str] = []
    for ext in IMAGE_EXTENSIONS:
        paths.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(paths)


def _read_rgb(path: str) -> np.ndarray:
    """Read an image as RGB, raising on failure."""
    img = cv2.imread(path)
    if img is None:
        raise IOError(f"Failed to load image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class TripletDataset(Dataset):
    """Dataset for loading HR/SR/INF image triplets."""

    def __init__(self, hr_paths, sr_paths, inp_paths, transform=None):
        if not (len(hr_paths) == len(sr_paths) == len(inp_paths)):
            raise ValueError(
                f"Path count mismatch: hr={len(hr_paths)}, "
                f"sr={len(sr_paths)}, inp={len(inp_paths)}"
            )
        self.hr_paths = hr_paths
        self.sr_paths = sr_paths
        self.inp_paths = inp_paths
        self.transform = transform

    def __len__(self):
        return len(self.hr_paths)

    def __getitem__(self, idx):
        img_hr = _read_rgb(self.hr_paths[idx])
        img_sr = _read_rgb(self.sr_paths[idx])
        img_inp = _read_rgb(self.inp_paths[idx])

        if self.transform:
            img_hr = self.transform(img_hr)
            img_sr = self.transform(img_sr)
            img_inp = self.transform(img_inp)

        # return img_hr, img_sr, img_inp # GT as Diffusion Model output
        return img_sr, img_hr, img_inp # GT as orignal dataset GT


class ValidationDataset(Dataset):
    """Dataset containing only input (degraded) images for validation."""

    def __init__(self, inp_paths, transform=None):
        self.inp_paths = inp_paths
        self.transform = transform

    def __len__(self):
        return len(self.inp_paths)

    def __getitem__(self, idx):
        img_inp = _read_rgb(self.inp_paths[idx])

        if self.transform:
            img_inp = self.transform(img_inp)

        return img_inp


def get_transform(size: int = 256) -> transforms.Compose:
    """Default transforms: resize and convert to tensor."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])


def _make_sampler(
    dataset: Dataset, shuffle: bool, distributed: bool,
) -> Optional["torch.utils.data.Sampler"]:
    """Return a ``DistributedSampler`` when *distributed* is True, else None."""
    if not distributed:
        return None
    from torch.utils.data.distributed import DistributedSampler
    return DistributedSampler(dataset, shuffle=shuffle)


def create_dataloader(
    data_dir: str,
    batch_size: int = 8,
    size: int = 256,
    shuffle: bool = True,
    num_workers: int = 4,
    split_ratio: Optional[float] = None,
    seed: int = 42,
    distributed: bool = False,
) -> Union[DataLoader, Tuple[DataLoader, DataLoader]]:
    """Create DataLoader from directory with hr/, sr/, inf/ subfolders.

    When *distributed* is ``True`` a ``DistributedSampler`` is used for the
    training split so that each DDP rank receives a disjoint shard.  Call
    ``loader.sampler.set_epoch(epoch)`` each epoch for proper shuffling.

    Returns a single DataLoader when *split_ratio* is ``None``, otherwise
    a ``(train_loader, test_loader)`` tuple.
    """
    hr_paths = _glob_images(os.path.join(data_dir, "hr"))
    sr_paths = _glob_images(os.path.join(data_dir, "sr"))
    inp_paths = _glob_images(os.path.join(data_dir, "inf"))

    if not hr_paths:
        raise FileNotFoundError(f"No images found in {data_dir}/hr/")

    logger.info(
        "Dataset: %d HR, %d SR, %d INP images", len(hr_paths), len(sr_paths), len(inp_paths)
    )

    transform = get_transform(size)

    if split_ratio is None:
        dataset = TripletDataset(hr_paths, sr_paths, inp_paths, transform=transform)
        sampler = _make_sampler(dataset, shuffle, distributed)
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=(sampler is None and shuffle),
            sampler=sampler, num_workers=num_workers, pin_memory=True, drop_last=True,
        )

    hr_arr, sr_arr, inp_arr = np.array(hr_paths), np.array(sr_paths), np.array(inp_paths)

    train_idx, test_idx = train_test_split(
        np.arange(len(hr_arr)), test_size=split_ratio, random_state=seed,
    )

    train_dataset = TripletDataset(
        hr_arr[train_idx].tolist(), sr_arr[train_idx].tolist(),
        inp_arr[train_idx].tolist(), transform=transform,
    )
    test_dataset = TripletDataset(
        hr_arr[test_idx].tolist(), sr_arr[test_idx].tolist(),
        inp_arr[test_idx].tolist(), transform=transform,
    )

    train_sampler = _make_sampler(train_dataset, shuffle=True, distributed=distributed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    return train_loader, test_loader


def create_val_loader(
    val_dirs: Union[str, List[str]],
    size: int = 256,
    batch_size: int = 8,
    num_workers: int = 4,
) -> DataLoader:
    """Create DataLoader for validation dataset (PEP 8 naming)."""
    if not isinstance(val_dirs, list):
        val_dirs = [val_dirs]

    inp_paths: List[str] = []
    for val_dir in val_dirs:
        inp_paths.extend(_glob_images(val_dir))

    logger.info("Validation: %d images from %d dirs", len(inp_paths), len(val_dirs))

    val_dataset = ValidationDataset(inp_paths, transform=get_transform(size))
    return DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )


# Backward-compatible alias (deprecated, use create_val_loader instead)
create_valLoader = create_val_loader


if __name__ == "__main__":
    import torch
    import torchvision.utils as vutils
    from uie.config import load_config

    # Load paths from config.yaml instead of hardcoding
    cfg = load_config("configs/config.yaml")
    DATA_DIR = cfg.data.data_dir
    VAL_DIRS = cfg.data.val_dirs

    # Load datasets
    train_loader, test_loader = create_dataloader(DATA_DIR, batch_size=8, num_workers=4, split_ratio=0.1)
    val_loader = create_valLoader(VAL_DIRS, batch_size=8, num_workers=4)
    
    # Print stats
    print(f"Train: {len(train_loader.dataset)} samples | Test: {len(test_loader.dataset)} samples")
    print(f"Validation: {len(val_loader.dataset)} samples")
    
    # Verify shapes
    hr, sr, inf = next(iter(train_loader))
    print(f"Triplet shapes: HR={list(hr.shape)}, SR={list(sr.shape)}, INF={list(inf.shape)}")
    
    # Save sample grids
    idx = torch.randperm(hr.size(0))[:3]
    grid = vutils.make_grid(torch.cat([sr[idx], hr[idx], inf[idx]], dim=0), nrow=3, padding=5)
    vutils.save_image(grid, "sample_triplet.png")
    
    val_idx = torch.randperm(len(val_loader.dataset))[:9]
    val_grid = vutils.make_grid(torch.stack([val_loader.dataset[i] for i in val_idx]), nrow=3, padding=5)
    vutils.save_image(val_grid, "sample_validation.png")
    
    print("Saved: sample_triplet.png, sample_validation.png")
