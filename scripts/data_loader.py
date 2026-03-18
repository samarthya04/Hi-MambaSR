import os
import math
import logging
import numpy as np
from pathlib import Path
from PIL import Image

log = logging.getLogger(__name__)

import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

# --- CUDA-Safe Multiprocessing for Mamba ---
# Mamba's CUDA kernels can conflict with the default 'fork' on Linux.
# 'spawn' ensures workers have a clean memory space.
try:
    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method('spawn')
except RuntimeError:
    pass

class ResizeByScale:
    """Efficient callable for scaling factors."""
    def __init__(self, scale):
        self.scale = scale
        self.interpolation = transforms.InterpolationMode.BICUBIC

    def __call__(self, img: Image) -> Image:
        new_size = (int(img.height * self.scale), int(img.width * self.scale))
        return transforms.functional.resize(img, new_size, interpolation=self.interpolation, antialias=True)

class PairedImagesDataset(Dataset):
    """Memory-mapped ready dataset for paired Super-Resolution images."""
    def __init__(self, lr_dir: Path, hr_dir: Path, transform_hr=None, transform_lr=None):
        self.lr_dir, self.hr_dir = lr_dir.resolve(), hr_dir.resolve()
        self.transform_hr, self.transform_lr = transform_hr, transform_lr
        
        # Performance: Pre-filter file list to avoid filesystem thrashing
        valid_exts = ('.jpg', '.jpeg', '.png', '.webp', '.tif')
        lr_files = [f for f in sorted(os.listdir(lr_dir)) if f.lower().endswith(valid_exts)]
        
        # Validate that each LR file has a matching HR pair.
        # Missing pairs cause FileNotFoundError mid-epoch; filter them at init.
        self.file_pairs = []
        for f in lr_files:
            if (Path(hr_dir) / f).exists():
                self.file_pairs.append(f)
            else:
                log.warning(f"Skipping '{f}': missing HR pair in {hr_dir}")

    def __len__(self) -> int:
        return len(self.file_pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Retry loop: if an image is corrupt/truncated, skip to the next valid one.
        # Prevents a single bad file from crashing a multi-hour training run.
        for attempt_offset in range(min(5, len(self.file_pairs))):
            try:
                actual_idx = (idx + attempt_offset) % len(self.file_pairs)
                filename = self.file_pairs[actual_idx]
                
                img_lr = Image.open(self.lr_dir / filename).convert("RGB")
                img_hr = Image.open(self.hr_dir / filename).convert("RGB")

                if self.transform_hr: img_hr = self.transform_hr(img_hr)
                if self.transform_lr: img_lr = self.transform_lr(img_lr)

                return img_lr, img_hr
            except (OSError, IOError, SyntaxError) as e:
                log.warning(f"Skipping corrupt image '{self.file_pairs[(idx + attempt_offset) % len(self.file_pairs)]}': {e}")
        
        # If all retries fail, raise to prevent infinite loops
        raise RuntimeError(f"Failed to load any valid image near index {idx}")

class PairedImagesDataModule(pl.LightningDataModule):
    """
    Lightning DataModule optimized for GPU throughput.
    Includes Pin-Memory, Persistent Workers, and Vectorized Batching.
    """
    def __init__(self, cfg, lr_dir: Path, hr_dir: Path, batch_size: int = 32, scale: int = None):
        super().__init__()
        self.cfg = cfg
        self.lr_dir, self.hr_dir = lr_dir.resolve(), hr_dir.resolve()
        self.batch_size = batch_size
        self.scale = scale if scale is not None else self.cfg.dataset.scale

        # Normalize RGB images from [0, 1] to [-1, 1] for all 3 channels
        # Note: (0.5,) is a 1-element tuple — it only normalizes 1 channel.
        # Must use (0.5, 0.5, 0.5) for proper 3-channel normalization.
        transform_list = [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ]
        
        if self.cfg.dataset.resize:
            self.transform_hr = transforms.Compose(transform_list)
            self.transform_lr = transforms.Compose([ResizeByScale(self.scale)] + transform_list)
        else:
            self.transform_hr = transforms.Compose(transform_list)
            self.transform_lr = transforms.Compose(transform_list)

    def setup(self, stage=None):
        """Prepares train, val, and test splits with path safety."""
        scale_str = f"X{self.scale}"
    
        if stage == "train_test":
            # logic for DIV2K / RealSR (uses 'test' as 'val')
            self.paired_images_train = PairedImagesDataset(
                self.lr_dir / "train" / scale_str / "LR", 
                self.hr_dir / "train" / scale_str / "HR", 
                self.transform_hr, self.transform_lr
            )
            self.paired_images_val = PairedImagesDataset(
                self.lr_dir / "test" / scale_str / "LR", 
                self.hr_dir / "test" / scale_str / "HR", 
                self.transform_hr, self.transform_lr
            )
            self.paired_images_test = self.paired_images_val
    
        elif stage == "train_val_test":
            # logic for CelebA / ImageNet (uses true 'val' split)
            self.paired_images_train = PairedImagesDataset(
                self.lr_dir / "train" / scale_str / "LR", 
                self.hr_dir / "train" / scale_str / "HR", 
                self.transform_hr, self.transform_lr
            )
            self.paired_images_val = PairedImagesDataset(
                self.lr_dir / "val" / scale_str / "LR", 
                self.hr_dir / "val" / scale_str / "HR", 
                self.transform_hr, self.transform_lr
            )
            self.paired_images_test = PairedImagesDataset(
                self.lr_dir / "test" / scale_str / "LR", 
                self.hr_dir / "test" / scale_str / "HR", 
                self.transform_hr, self.transform_lr
            )
    
        elif stage == "only_test":
            self.paired_images_test = PairedImagesDataset(
                self.lr_dir, self.hr_dir, self.transform_hr, self.transform_lr
            )

    def train_dataloader(self):
        """Optimized for non-blocking GPU data transfer."""
        return DataLoader(
            self.paired_images_train,
            batch_size=self.batch_size,
            shuffle=True,
            # Caps workers at 4. Utilizing 'spawn' multiprocessing with many workers 
            # duplicates the Python interpreter memory footprint and causes RAM OOMs.
            num_workers=min(4, os.cpu_count() or 1), 
            collate_fn=self.collate_cropping_fn,
            persistent_workers=True, # Prevents overhead between epochs
            pin_memory=True,         # Faster CPU -> GPU transfer via DMA
            prefetch_factor=2        # Prepares next batches while current is training
        )

    def val_dataloader(self):
        return DataLoader(
            self.paired_images_val, 
            batch_size=self.batch_size, 
            num_workers=min(2, os.cpu_count() or 1), 
            collate_fn=self.collate_padding_fn, 
            persistent_workers=True, 
            pin_memory=True
        )

    def test_dataloader(self):
        if not hasattr(self, 'paired_images_test'):
            return None
        return DataLoader(
            self.paired_images_test, 
            batch_size=self.batch_size, 
            num_workers=min(2, os.cpu_count() or 1), 
            collate_fn=self.collate_padding_fn, 
            persistent_workers=True, 
            pin_memory=True
        )

    def collate_cropping_fn(self, batch):
        """Vectorized random cropping that correctly handles LR/HR dimension mismatch."""
        k = 64
        
        # Compute crop sizes independently for LR and HR
        min_h_lr = min(img.size(1) for img, _ in batch) // k * k
        min_w_lr = min(img.size(2) for img, _ in batch) // k * k
        min_h_hr = min(img.size(1) for _, img in batch) // k * k
        min_w_hr = min(img.size(2) for _, img in batch) // k * k

        lr_list, hr_list, orig_sizes = [], [], []
        for img_lr, img_hr in batch:
            h_lr, w_lr = img_lr.shape[1], img_lr.shape[2]
            h_hr, w_hr = img_hr.shape[1], img_hr.shape[2]
            
            # Use proportional crop positions so LR and HR patches are spatially aligned
            ry = np.random.rand()
            rx = np.random.rand()
            
            y_lr = int(ry * (h_lr - min_h_lr))
            x_lr = int(rx * (w_lr - min_w_lr))
            y_hr = int(ry * (h_hr - min_h_hr))
            x_hr = int(rx * (w_hr - min_w_hr))
            
            lr_list.append(img_lr[:, y_lr : y_lr + min_h_lr, x_lr : x_lr + min_w_lr])
            hr_list.append(img_hr[:, y_hr : y_hr + min_h_hr, x_hr : x_hr + min_w_hr])
            orig_sizes.append((w_lr, h_lr))

        return {
            "lr": torch.stack(lr_list), 
            "hr": torch.stack(hr_list), 
            "original_size": orig_sizes
        }

    def collate_padding_fn(self, batch):
        """Zero-pads images for validation/inference to preserve exact aspect ratios."""
        k = 64
        max_h = math.ceil(max(img.size(1) for img, _ in batch) / k) * k
        max_w = math.ceil(max(img.size(2) for img, _ in batch) / k) * k
        
        lr_list, hr_list, p_lr, p_hr = [], [], [], []
        for img_lr, img_hr in batch:
            pad_h, pad_w = max_h - img_lr.size(1), max_w - img_lr.size(2)
            
            # Use F.pad for faster tensor operations
            lr_list.append(F.pad(img_lr, (0, pad_w, 0, pad_h)))
            hr_list.append(F.pad(img_hr, (0, pad_w, 0, pad_h)))
            p_lr.append((img_lr.size(2), img_lr.size(1)))
            p_hr.append((img_hr.size(2), img_hr.size(1)))

        return {
            "lr": torch.stack(lr_list), 
            "hr": torch.stack(hr_list), 
            "padding_data_lr": p_lr, 
            "padding_data_hr": p_hr
        }

def train_val_test_loader(cfg):
    """Factory for loading dataset paths from YAML."""
    name, scale = cfg.dataset.name, cfg.dataset.scale
    
    # Root directory for the dataset
    base_dir = Path(f"data/{name}")
    
    if name in ["div2k", "realsr_canon", "realsr_nikon"]:
        # These datasets use 'train' and 'test' folders
        dm = PairedImagesDataModule(cfg, base_dir, base_dir, cfg.dataset.batch_size)
        dm.setup(stage="train_test")
    elif name in ["celeb", "imagenet"]:
        # These use 'train', 'val', and 'test' folders
        dm = PairedImagesDataModule(cfg, base_dir, base_dir, cfg.dataset.batch_size)
        dm.setup(stage="train_val_test")
    elif name in ["Set14", "urban100"]:
        # Benchmark sets (Test only)
        hr_dir = base_dir / f"X{scale}/HR"
        lr_dir = base_dir / f"X{scale}/LR"
        dm = PairedImagesDataModule(cfg, lr_dir, hr_dir, cfg.dataset.batch_size)
        dm.setup("only_test")
        return None, None, dm.test_dataloader()
    else:
        raise ValueError(f"Dataset '{name}' not recognized.")

    return dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader()