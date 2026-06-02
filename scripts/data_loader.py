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

# CUDA-Safe Multiprocessing for Mamba
# Mamba's CUDA kernels can conflict with the default 'fork' on Linux.
# 'spawn' ensures workers have a clean memory space.
try:
    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method('spawn')
except RuntimeError:
    pass

class ResizeByScale:
    """Efficient callable for image scaling operations."""
    def __init__(self, scale):
        self.scale = scale
        self.interpolation = transforms.InterpolationMode.BICUBIC

    def __call__(self, img: Image) -> Image:
        new_size = (int(img.height * self.scale), int(img.width * self.scale))
        return transforms.functional.resize(img, new_size, interpolation=self.interpolation, antialias=True)

class PairedImagesDataset(Dataset):
    """Dataset for paired low-resolution and high-resolution image training."""
    def __init__(self, lr_dir: Path, hr_dir: Path, transform_hr=None, transform_lr=None):
        self.lr_dir, self.hr_dir = lr_dir, hr_dir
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

class ResumableDataLoader(DataLoader):
    """
    DataLoader wrapper supporting state_dict for mid-epoch resumption.
    Fast-forwards the batch_sampler to avoid redundant data fetching.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sampler_state = {"batches_yielded": 0, "resume_yielded": 0}
        
        original_sampler = self.batch_sampler
        
        class WrappedBatchSampler:
            def __init__(self, sampler, state):
                self.sampler = sampler
                self.state = state
                
            def __iter__(self):
                iterator = iter(self.sampler)
                for _ in range(self.state["resume_yielded"]):
                    try:
                        next(iterator)
                    except StopIteration:
                        break
                yield from iterator
                
            def __len__(self):
                return len(self.sampler)
                
        # Bypass DataLoader's __setattr__ check
        object.__setattr__(self, 'batch_sampler', WrappedBatchSampler(original_sampler, self._sampler_state))

    def __iter__(self):
        self._sampler_state["batches_yielded"] = self._sampler_state.get("resume_yielded", 0)
        iterator = super().__iter__()
        for batch in iterator:
            self._sampler_state["batches_yielded"] += 1
            yield batch
        self._sampler_state["resume_yielded"] = 0

    def state_dict(self):
        return {"batches_yielded": self._sampler_state.get("batches_yielded", 0)}

    def load_state_dict(self, state_dict):
        if state_dict is not None and "batches_yielded" in state_dict:
            self._sampler_state["resume_yielded"] = state_dict["batches_yielded"]

class PairedImagesDataModule(pl.LightningDataModule):
    """
    Lightning DataModule optimized for GPU throughput with pin-memory,
    persistent workers, and vectorized batching for efficient data loading.
    """
    def __init__(self, cfg=None, lr_dir: Path=None, hr_dir: Path=None, batch_size: int = 32, scale: int = None, 
                 data_path: str = None, num_workers: int = 4, scale_factor: int = 4, patch_size: int = 64):
        super().__init__()
        self.cfg = cfg
        
        # Support both legacy (cfg, dirs) and new (data_path, etc) initialization
        if data_path:
            self.lr_dir = Path(data_path) / "LR"
            self.hr_dir = Path(data_path) / "HR"
            self.scale = scale_factor
            self.batch_size = batch_size
            self.num_workers = num_workers
            self.patch_size = patch_size
        else:
            self.lr_dir = lr_dir
            self.hr_dir = hr_dir
            self.batch_size = batch_size
            self.scale = scale if scale is not None else (self.cfg.dataset.scale if self.cfg else 4)
            self.patch_size = patch_size

        # Normalize RGB images from [0, 1] to [-1, 1] for all 3 channels
        transform_list = [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ]
        
        if self.cfg and hasattr(self.cfg, 'dataset') and self.cfg.dataset.resize:
            self.transform_hr = transforms.Compose(transform_list)
            self.transform_lr = transforms.Compose([ResizeByScale(self.scale)] + transform_list)
        else:
            self.transform_hr = transforms.Compose(transform_list)
            self.transform_lr = transforms.Compose(transform_list)

    def setup(self, stage=None):
        """Prepares train, val, and test splits with path safety."""
        def resolve_split_path(base_path, split):
            path_str = str(base_path)
            for placeholder in ["|train_test|", "|train_val_test|", "|train_test_val|"]:
                if placeholder in path_str:
                    path_str = path_str.replace(placeholder, split)
            return Path(path_str)

        if stage == "fit" or stage is None:
            # Check if self.lr_dir has train/val subdirectories directly
            if (self.lr_dir / "train").exists() and (self.hr_dir / "train").exists():
                train_lr = self.lr_dir / "train"
                train_hr = self.hr_dir / "train"
                val_lr = self.lr_dir / "val" if (self.lr_dir / "val").exists() else train_lr
                val_hr = self.hr_dir / "val" if (self.hr_dir / "val").exists() else train_hr
            else:
                train_lr = resolve_split_path(self.lr_dir, "train")
                train_hr = resolve_split_path(self.hr_dir, "train")
                val_lr = resolve_split_path(self.lr_dir, "val")
                val_hr = resolve_split_path(self.hr_dir, "val")
                
                # If resolve_split_path did not change the path, fall back to base directories
                if train_lr == self.lr_dir:
                    train_lr = self.lr_dir
                    train_hr = self.hr_dir
                    val_lr = self.lr_dir
                    val_hr = self.hr_dir

            self.paired_images_train = PairedImagesDataset(train_lr, train_hr, self.transform_hr, self.transform_lr)
            self.paired_images_val = PairedImagesDataset(val_lr, val_hr, self.transform_hr, self.transform_lr)
        
        elif stage == "train_val_test" or stage == "train_test":
            splits = ["train", "val", "test"] if stage == "train_val_test" else ["train", "test"]
            for s in splits:
                path_lr = resolve_split_path(self.lr_dir, s)
                path_hr = resolve_split_path(self.hr_dir, s)
                if not path_lr.is_dir() or not path_hr.is_dir():
                    log.warning(f"Split '{s}' not found at {path_lr} / {path_hr} — skipping.")
                    continue
                setattr(self, f"paired_images_{s}", PairedImagesDataset(path_lr, path_hr, self.transform_hr, self.transform_lr))
            
            # If train_test is used, validation loop will need paired_images_val. 
            # We alias the test set to validation to allow check_val_every_n_epoch to function.
            if stage == "train_test" and hasattr(self, "paired_images_test"):
                self.paired_images_val = self.paired_images_test
                
        elif stage == "only_test":
            if not Path(self.lr_dir).is_dir() or not Path(self.hr_dir).is_dir():
                raise FileNotFoundError(f"Test data not found: LR={self.lr_dir}, HR={self.hr_dir}")
            self.paired_images_test = PairedImagesDataset(self.lr_dir, self.hr_dir, self.transform_hr, self.transform_lr)

    def train_dataloader(self):
        """Optimized for non-blocking GPU data transfer."""
        return ResumableDataLoader(
            self.paired_images_train,
            batch_size=self.batch_size,
            shuffle=True,
            # Caps workers at 4. Utilizing 'spawn' multiprocessing with many workers 
            # duplicates the Python interpreter memory footprint and causes RAM OOMs.
            num_workers=min(4, os.cpu_count() or 1), 
            collate_fn=CroppingCollateFn(self.scale),
            persistent_workers=True, # Prevents overhead between epochs
            pin_memory=True,         # Faster CPU -> GPU transfer via DMA
            prefetch_factor=2        # Prepares next batches while current is training
        )

    def val_dataloader(self):
        return DataLoader(
            self.paired_images_val, 
            batch_size=self.batch_size, 
            num_workers=min(2, os.cpu_count() or 1), 
            collate_fn=PaddingCollateFn(self.scale), 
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
            collate_fn=PaddingCollateFn(self.scale), 
            persistent_workers=True, 
            pin_memory=True
        )


class CroppingCollateFn:
    """Vectorized random cropping for LR/HR dimension mismatch handling."""
    def __init__(self, scale):
        self.scale = scale

    def __call__(self, batch):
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
            
            # Guard: ensure images are at least k in width/height.
            # If an image is too small, upscale it to at least k before slicing.
            if h_lr < k or w_lr < k:
                new_h = max(h_lr, k)
                new_w = max(w_lr, k)
                img_lr = F.interpolate(img_lr.unsqueeze(0), size=(new_h, new_w), mode='bicubic', align_corners=False).squeeze(0)
                h_lr, w_lr = img_lr.shape[1], img_lr.shape[2]
            
            if h_hr < k * self.scale or w_hr < k * self.scale:
                new_h = max(h_hr, k * self.scale)
                new_w = max(w_hr, k * self.scale)
                img_hr = F.interpolate(img_hr.unsqueeze(0), size=(new_h, new_w), mode='bicubic', align_corners=False).squeeze(0)
                h_hr, w_hr = img_hr.shape[1], img_hr.shape[2]

            # Recalculate crop bounds after potential resizing
            ry = np.random.rand()
            rx = np.random.rand()
            
            y_lr = int(ry * (h_lr - k))
            x_lr = int(rx * (w_lr - k))
            y_hr = int(ry * (h_hr - k * self.scale))
            x_hr = int(rx * (w_hr - k * self.scale))
            
            lr_list.append(img_lr[:, y_lr : y_lr + k, x_lr : x_lr + k])
            hr_list.append(img_hr[:, y_hr : y_hr + k * self.scale, x_hr : x_hr + k * self.scale])
            orig_sizes.append((w_lr, h_lr))

        return {
            "lr": torch.stack(lr_list), 
            "hr": torch.stack(hr_list), 
            "original_size": orig_sizes
        }


class PaddingCollateFn:
    """Zero-padding collate function for validation/inference to preserve aspect ratios."""
    def __init__(self, scale):
        self.scale = scale

    def __call__(self, batch):
        k = 96
        max_h = math.ceil(max(img.size(1) for img, _ in batch) / k) * k
        max_w = math.ceil(max(img.size(2) for img, _ in batch) / k) * k
        
        lr_list, hr_list, p_lr, p_hr = [], [], [], []
        for img_lr, img_hr in batch:
            pad_h, pad_w = max_h - img_lr.size(1), max_w - img_lr.size(2)
            
            # Use F.pad for faster tensor operations
            lr_list.append(F.pad(img_lr, (0, pad_w, 0, pad_h)))
            hr_list.append(F.pad(img_hr, (0, pad_w * self.scale, 0, pad_h * self.scale)))
            p_lr.append((img_lr.size(2), img_lr.size(1)))
            p_hr.append((img_hr.size(2), img_hr.size(1)))

        return {
            "lr": torch.stack(lr_list), 
            "hr": torch.stack(hr_list), 
            "padding_data_lr": p_lr, 
            "padding_data_hr": p_hr
        }

def train_val_test_loader(cfg):
    """Factory function for loading dataset paths from configuration."""
    name, scale = cfg.dataset.name, cfg.dataset.scale
    normalized_name = str(name).lower()

    benchmark_aliases = {
        "set5": "Set5",
        "set14": "Set14",
        "bsd100": "BSD100",
        "b100": "BSD100",
        "urban100": "Urban100",
        "manga109": "Manga109",
    }

    if normalized_name in ["div2k", "df2k", "realsr_canon", "realsr_nikon"]:
        dataset_dir = "DF2K" if normalized_name == "df2k" else name
        hr_dir = Path(f"data/{dataset_dir}/|train_test|/X{scale}/HR")
        lr_dir = Path(f"data/{dataset_dir}/|train_test|/X{scale}/LR")
        dm = PairedImagesDataModule(cfg, lr_dir, hr_dir, cfg.dataset.batch_size)
        dm.setup(stage="train_test")
    elif normalized_name in ["celeb", "imagenet"]:
        hr_dir = Path(f"data/{name}/|train_val_test|/X{scale}/HR")
        lr_dir = Path(f"data/{name}/|train_val_test|/X{scale}/LR")
        dm = PairedImagesDataModule(cfg, lr_dir, hr_dir, cfg.dataset.batch_size)
        dm.setup("train_val_test")
    elif normalized_name in benchmark_aliases:
        benchmark_name = benchmark_aliases[normalized_name]
        hr_dir = Path(f"data/{benchmark_name}/X{scale}/HR")
        lr_dir = Path(f"data/{benchmark_name}/X{scale}/LR")
        dm = PairedImagesDataModule(cfg, lr_dir, hr_dir, cfg.dataset.batch_size)
        dm.setup("only_test")
        return None, None, dm.test_dataloader()
    else:
        raise ValueError(f"Dataset '{name}' not recognized.")

    return dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader()

# Alias for compatibility with training scripts
SRDataModule = PairedImagesDataModule