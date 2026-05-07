"""Quick single-pass validation to test the new plot layout."""
import os
os.environ.setdefault("WANDB_MODE", "disabled")

import torch
import torch.multiprocessing as mp
from pytorch_lightning import Trainer, seed_everything
from omegaconf import OmegaConf


def main():
    seed_everything(42)
    torch.set_float32_matmul_precision('medium')

    # Load config
    cfg = OmegaConf.load("conf/config_mamba.yaml")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Initialize model + data
    from scripts.model_config import model_selection
    from scripts.data_loader import train_val_test_loader

    model = model_selection(cfg=cfg, device=device)
    _, val_loader, _ = train_val_test_loader(cfg=cfg)

    # Load checkpoint weights
    ckpt_path = "models/checkpoints/last-v1.ckpt"
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'], strict=False)

    # Run a single validation pass (1 batch only)
    trainer = Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=1,
        precision=cfg.trainer.precision,
        limit_val_batches=1,
        logger=False,
        enable_checkpointing=False,
    )

    print("Running single validation pass...")
    trainer.validate(model, val_loader)
    print("Done! Check outputs/validations/ for the new plot.")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
