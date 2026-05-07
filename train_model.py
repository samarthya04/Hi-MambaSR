"""Hi-MambaSR Training Entry Point.

Features:
- Reproducibility: seed_everything(42) for deterministic LPIPS/PSNR across runs.
- Fault-tolerant W&B: graceful recovery from broken pipes in long training sessions.
- Adaptive fine-tuning: automatic plateau detection with LR decay and loss rebalancing.
- Dual checkpointing: best LPIPS (perceptual) and best PSNR (distortion) saved independently.
- Periodic checkpointing: saves every N steps regardless of validation for crash safety.
- State-dict serialization: exports clean .pth weights after training for community sharing.
- Flexible loading: supports both .ckpt (full training state) and .pth (weights only).
"""

import os
# Prevent W&B socket issues in long-running training sessions
os.environ.setdefault("WANDB_START_METHOD", "thread")

import hydra
import torch
import logging
import wandb
from omegaconf import OmegaConf
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger, WandbLogger

from scripts.data_loader import train_val_test_loader
from scripts.exceptions import (
    EvaluateFreshInitializedModelException,
    UnknownModeException,
)
from scripts.model_config import model_selection
from scripts.utilis import model_path
from scripts.adaptive_finetune import AdaptiveFineTuneCallback

log = logging.getLogger(__name__)


class FaultTolerantWandbLogger(WandbLogger):
    """
    A WandbLogger wrapper that gracefully handles BrokenPipeError and
    ConnectionError. When the W&B background service dies (common in
    long training runs), this prevents the logging failure from crashing
    the entire training process. Training continues and checkpoints are
    still saved normally.

    After MAX_WARNINGS consecutive failures, W&B logging is fully disabled
    to avoid log spam. A reconnection is attempted after RECONNECT_INTERVAL
    steps to recover if the W&B service comes back.
    """

    MAX_WARNINGS = 5
    RECONNECT_INTERVAL = 500  # steps between reconnection attempts

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._wandb_failed_count = 0
        self._wandb_disabled = False
        self._last_reconnect_step = 0

    def _try_reconnect(self, step):
        """Attempt to reinitialize W&B connection after cooldown period."""
        if step is None or (step - self._last_reconnect_step) < self.RECONNECT_INTERVAL:
            return False
        self._last_reconnect_step = step
        try:
            # Test if wandb is still alive by checking the run object
            if wandb.run is not None and wandb.run._backend is not None:
                # Try a lightweight operation
                wandb.run.log({}, commit=False)
                log.info(f"W&B connection recovered at step {step}. Resuming logging.")
                self._wandb_disabled = False
                self._wandb_failed_count = 0
                return True
        except Exception:
            pass
        return False

    def log_metrics(self, metrics, step=None):
        if self._wandb_disabled:
            # Periodically try to reconnect
            if not self._try_reconnect(step):
                return
        try:
            super().log_metrics(metrics, step=step)
            # Reset failure count on success
            if self._wandb_failed_count > 0:
                self._wandb_failed_count = 0
        except (BrokenPipeError, ConnectionError, OSError) as e:
            self._wandb_failed_count += 1
            if self._wandb_failed_count <= self.MAX_WARNINGS:
                log.warning(
                    f"W&B logging failed (step={step}): {e}. "
                    f"({self._wandb_failed_count}/{self.MAX_WARNINGS} warnings before suppression)"
                )
            if self._wandb_failed_count == self.MAX_WARNINGS:
                log.warning(
                    "W&B logging disabled for this run due to persistent connection failure. "
                    f"Will retry every {self.RECONNECT_INTERVAL} steps. "
                    "Training and checkpointing continue normally."
                )
                self._wandb_disabled = True
                self._last_reconnect_step = step or 0

    def log_hyperparams(self, params):
        if self._wandb_disabled:
            return
        try:
            super().log_hyperparams(params)
        except (BrokenPipeError, ConnectionError, OSError) as e:
            log.warning(f"W&B hyperparams logging failed: {e}.")


@hydra.main(version_base=None, config_path="conf", config_name="config_mamba")
def main(cfg) -> None:
    """
    Main execution script for Hi-MambaSR.
    Handles lifecycle management for training, multi-step evaluation, and state-dict serialization.
    """
    # Set global seed for research reproducibility
    seed_everything(cfg.get("seed", 42), workers=True)
    
    # Optimization for NVIDIA Ampere+ GPUs
    torch.set_float32_matmul_precision('medium')
    
    final_model_path = model_path(cfg)
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    
    # Initialize Research Logger (Fault-Tolerant WandB)
    logger = FaultTolerantWandbLogger(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=final_model_path.split("/")[-1],
        config=config_dict,
        save_dir="logs",
    )
    csv_logger = CSVLogger(save_dir="logs", name="csv_logs", version=final_model_path.split("/")[-1])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Initialize Model and Data
    model = model_selection(cfg=cfg, device=device)
    train_loader, val_loader, test_loader = train_val_test_loader(cfg=cfg)

    # Configure Checkpointing for Perceptual Fidelity (LPIPS — lower is better)
    checkpoint_lpips = ModelCheckpoint(
        monitor='val_LPIPS',
        dirpath=cfg.checkpoint.dirpath,
        filename="Hi-MambaSR-{epoch:02d}-{step}",
        save_top_k=cfg.checkpoint.save_top_k,
        mode='min',
        save_last=True,
        auto_insert_metric_name=False,
    )

    # Secondary checkpoint: Distortion Fidelity (PSNR — higher is better)
    # Useful for paper ablations: best perceptual vs best distortion checkpoint.
    checkpoint_psnr = ModelCheckpoint(
        monitor='val_PSNR',
        dirpath=cfg.checkpoint.dirpath,
        filename="Hi-MambaSR-PSNR-{epoch:02d}-{step}",
        save_top_k=2,
        mode='max',
        save_last=False,  # Only LPIPS callback manages last.ckpt
        auto_insert_metric_name=False,
    )

    every_n_train_steps = cfg.trainer.get("every_n_train_steps", 2000)

    # Periodic checkpoint: saves every N steps INDEPENDENTLY of validation.
    # Prevents catastrophic loss when validation crashes (e.g. W&B broken pipe).
    periodic_checkpoint = ModelCheckpoint(
        dirpath=cfg.checkpoint.dirpath,
        filename="periodic-{epoch:02d}-{step}",
        every_n_train_steps=every_n_train_steps,
        save_top_k=1,           # Only keep the single most recent periodic save
        save_last=True,         # Always update last.ckpt
    )

    lr_monitor = LearningRateMonitor(logging_interval='step')

    # Build callback list
    callbacks = [checkpoint_lpips, checkpoint_psnr, periodic_checkpoint, lr_monitor]

    # Adaptive Fine-Tuning: auto-triggers when validation metric plateaus
    ft_cfg = cfg.get('finetune', {})
    if ft_cfg.get('enabled', False):
        finetune_cb = AdaptiveFineTuneCallback(
            monitor=ft_cfg.get('monitor', 'val_LPIPS'),
            mode=ft_cfg.get('mode', 'min'),
            patience=ft_cfg.get('patience', 3),
            lr_decay_factor=ft_cfg.get('lr_decay_factor', 0.5),
            min_lr=ft_cfg.get('min_lr', 1e-6),
            max_triggers=ft_cfg.get('max_triggers', 3),
            adjust_loss_weights=ft_cfg.get('adjust_loss_weights', True),
            perceptual_decay=ft_cfg.get('perceptual_decay', 0.8),
            color_boost=ft_cfg.get('color_boost', 1.25),
            edge_boost=ft_cfg.get('edge_boost', 1.15),
            fft_boost=ft_cfg.get('fft_boost', 1.15),
            min_delta=ft_cfg.get('min_delta', 1e-4),
        )
        callbacks.append(finetune_cb)
        log.info(
            f"[AdaptiveFineTune] Enabled — monitoring '{ft_cfg.monitor}' "
            f"with patience={ft_cfg.patience}, lr_decay={ft_cfg.lr_decay_factor}, "
            f"max_triggers={ft_cfg.max_triggers}"
        )

    # Initialize High-Performance Trainer
    trainer = Trainer(
        max_epochs=cfg.trainer.max_epochs,
        max_steps=cfg.trainer.max_steps,
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        callbacks=callbacks,
        logger=[logger, csv_logger],
        check_val_every_n_epoch=cfg.trainer.check_val_every_n_epoch,
        limit_val_batches=cfg.trainer.limit_val_batches,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        precision=cfg.trainer.precision,
        benchmark=cfg.trainer.get("benchmark", False),
        deterministic=False  # deterministic=True is incompatible with Flash Attention & Mamba CUDA kernels
    )

    ckpt_path = cfg.trainer.get("resume_from_checkpoint")

    if cfg.mode in ["train", "train-test"]:
        # Phase 1: Training Loop
        trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path)
        
        # Phase 2: Post-Train State Recovery
        best_ckpt_path = checkpoint_lpips.best_model_path
        if not best_ckpt_path:
            best_ckpt_path = checkpoint_lpips.last_model_path

        if best_ckpt_path:
            try:
                print(f"Convergence reached. Loading weights from: {best_ckpt_path}")
                
                # Load the state dict manually to bypass __init__ compilation issues
                checkpoint = torch.load(best_ckpt_path, map_location=device)
                
                # Use the existing model instance to load weights
                model.load_state_dict(checkpoint['state_dict'])
                
                # Now save the clean state_dict
                save_path = f"{final_model_path}_best.pth"
                torch.save(model.state_dict(), save_path)
                print(f"Research weights serialized to: {save_path}")
            except Exception as e:
                log.error(f"Post-training state serialization failed: {e}. "
                          f"The checkpoint at '{best_ckpt_path}' is still valid.")

        if cfg.mode == "train-test" and best_ckpt_path:
            print("Entering Evaluation Phase...")
            model = adjust_model_for_testing(cfg, model)
            trainer.test(model, test_loader)

    elif cfg.mode == "test":
        if cfg.model.load_model is None:
            raise EvaluateFreshInitializedModelException()

        print(f"Loading Hi-MambaSR Weights: {cfg.model.load_model}")
        ckpt = torch.load(cfg.model.load_model, map_location=device)
        
        # Support for both PL checkpoints and raw state_dicts
        state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
        model.load_state_dict(state_dict)
        
        model = adjust_model_for_testing(cfg, model)
        trainer.test(model, test_loader)

    else:
        raise UnknownModeException()


def adjust_model_for_testing(cfg, model):
    """
    Adjusts diffusion parameters (Timesteps/Posterior) for high-fidelity 
    inference benchmarks.
    """
    # Identify models utilizing the Hi-MambaSR diffusion engine
    target_models = {"Hi-MambaSR", "SupResDiffGAN", "SupResDiffGAN_Hybrid"}

    if cfg.model.name in target_models:
        if cfg.diffusion.get("validation_timesteps"):
            print(f"Setting Evaluation Timesteps: {cfg.diffusion.validation_timesteps}")
            model.diffusion.set_timesteps(cfg.diffusion.validation_timesteps)

        if cfg.diffusion.get("validation_posterior_type"):
            print(f"Setting Evaluation Posterior: {cfg.diffusion.validation_posterior_type}")
            model.diffusion.set_posterior_type(cfg.diffusion.validation_posterior_type)

    return model


if __name__ == "__main__":
    main()