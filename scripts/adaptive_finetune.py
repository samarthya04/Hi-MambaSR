"""
Adaptive Fine-Tuning Callback for Hi-MambaSR.

Monitors the primary validation metric (e.g. val_LPIPS). When the metric plateaus
or degrades for `patience` consecutive validation checks, the callback:

  1. Reloads the best checkpoint weights into the current model.
  2. Reduces the learning rate by `lr_decay_factor`.
  3. Optionally shifts loss weights toward distortion fidelity (lower perceptual,
     higher color/edge) for tighter GT alignment.
  4. Logs the fine-tuning event to the console and to W&B / CSV loggers.

The callback supports multiple successive fine-tuning triggers (up to `max_triggers`),
each time decaying the LR further and tightening loss weights. Once `max_triggers` is
reached, training continues with the last settings until max_epochs.

All parameters are config-driven via the `finetune:` section in config_mamba.yaml.
"""

import logging
import torch
from pytorch_lightning.callbacks import Callback

log = logging.getLogger(__name__)


class AdaptiveFineTuneCallback(Callback):
    """Plateau-aware fine-tuning callback for Hi-MambaSR.

    Args:
        monitor:          Metric name to watch (default: 'val_LPIPS').
        mode:             'min' if lower is better, 'max' if higher is better.
        patience:         Number of consecutive non-improving validation checks
                          before triggering fine-tuning.
        lr_decay_factor:  Factor to multiply the current LR by on each trigger.
        min_lr:           Floor learning rate — fine-tuning won't reduce below this.
        max_triggers:     Maximum number of times fine-tuning can be triggered.
        adjust_loss_weights: Whether to shift loss weights on each trigger.
        perceptual_decay: Multiplicative decay for alfa_perceptual per trigger.
        color_boost:      Multiplicative boost for alfa_color per trigger.
        edge_boost:       Multiplicative boost for alfa_edge per trigger.
        fft_boost:        Multiplicative boost for alfa_fft per trigger.
    """

    def __init__(
        self,
        monitor: str = "val_LPIPS",
        mode: str = "min",
        patience: int = 3,
        lr_decay_factor: float = 0.5,
        min_lr: float = 1e-6,
        max_triggers: int = 3,
        adjust_loss_weights: bool = True,
        perceptual_decay: float = 0.95,
        color_boost: float = 1.2,
        edge_boost: float = 1.1,
        fft_boost: float = 1.1,
        min_delta: float = 1e-4,
        # New Composite Score Weights
        w_lpips: float = 1.0,
        w_psnr: float = 0.01,
        w_ssim: float = 0.5,
        w_color: float = 0.1,
    ):
        super().__init__()
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.lr_decay_factor = lr_decay_factor
        self.min_lr = min_lr
        self.max_triggers = max_triggers
        self.adjust_loss_weights = adjust_loss_weights
        self.perceptual_decay = perceptual_decay
        self.color_boost = color_boost
        self.edge_boost = edge_boost
        self.fft_boost = fft_boost
        self.min_delta = min_delta
        
        # Scoring weights
        self.w_lpips = w_lpips
        self.w_psnr = w_psnr
        self.w_ssim = w_ssim
        self.w_color = w_color

        # Internal state
        self._best_score = None
        self._wait = 0
        self._trigger_count = 0
        self._best_ckpt_path = None

    # ------------------------------------------------------------------
    # State persistence — critical for checkpoint resume
    # ------------------------------------------------------------------
    def state_dict(self):
        """Serialize callback state into the checkpoint.
        
        Without this, every training restart resets _best_score, _wait,
        and _trigger_count to initial values, preventing fine-tuning from
        ever triggering across multiple resumed runs.
        """
        return {
            "best_score": self._best_score,
            "wait": self._wait,
            "trigger_count": self._trigger_count,
            "best_ckpt_path": self._best_ckpt_path,
        }

    def load_state_dict(self, state_dict):
        """Restore callback state from a checkpoint."""
        self._best_score = state_dict.get("best_score", None)
        self._wait = state_dict.get("wait", 0)
        self._trigger_count = state_dict.get("trigger_count", 0)
        self._best_ckpt_path = state_dict.get("best_ckpt_path", None)
        log.info(
            f"[AdaptiveFineTune] Restored state: best_score={self._best_score}, "
            f"wait={self._wait}/{self.patience}, triggers={self._trigger_count}/{self.max_triggers}"
        )

    # ------------------------------------------------------------------
    # Comparison helpers
    # ------------------------------------------------------------------
    def _is_improvement(self, current: float) -> bool:
        if self._best_score is None:
            return True
        if self.mode == "min":
            return current < (self._best_score - self.min_delta)
        return current > (self._best_score + self.min_delta)

    # ------------------------------------------------------------------
    # Core hook — runs after every validation epoch
    # ------------------------------------------------------------------
    def on_validation_epoch_end(self, trainer, pl_module):
        # Skip sanity-check validation (epoch 0, step 0)
        if trainer.sanity_checking:
            return

        # Read all relevant metrics for a composite evaluation
        metrics = trainer.callback_metrics
        
        lpips = float(metrics.get("val_LPIPS", 1.0))
        psnr = float(metrics.get("val_PSNR", 0.0))
        ssim = float(metrics.get("val_SSIM", 0.0))
        color_err = float(metrics.get("val_ColorDiff", 1.0))

        # Calculate a Composite Fidelity Score (Lower is Better)
        # PSNR is mapped to (Target - Current) / Target to normalize
        target_psnr = 35.0
        psnr_score = max(0, target_psnr - psnr) / target_psnr
        
        current_composite = (
            self.w_lpips * lpips +
            self.w_ssim * (1.0 - ssim) +
            self.w_psnr * psnr_score * 10.0 + # Boosted importance for distortion
            self.w_color * color_err
        )
        
        # Log for logging and monitoring
        pl_module.log("val_CompositeScore", current_composite, prog_bar=True, sync_dist=True)

        # Track the best checkpoint path from the primary ModelCheckpoint
        for cb in trainer.callbacks:
            if hasattr(cb, "best_model_path") and cb.best_model_path:
                if hasattr(cb, "monitor") and cb.monitor == self.monitor:
                    self._best_ckpt_path = cb.best_model_path
                    break

        if self._is_improvement(current_composite):
            self._best_score = current_composite
            self._wait = 0
            return

        self._wait += 1
        log.info(
            f"[AdaptiveFineTune] Composite Score: {current_composite:.4f} "
            f"(best={self._best_score:.4f}). Patience {self._wait}/{self.patience}."
        )

        if self._wait < self.patience:
            return

        # --- Trigger fine-tuning ---
        if self._trigger_count >= self.max_triggers:
            log.info(
                f"[AdaptiveFineTune] Max triggers ({self.max_triggers}) reached. "
                f"Continuing with current settings."
            )
            return

        self._trigger_count += 1
        self._wait = 0
        log.warning(
            f"[AdaptiveFineTune] *** FINE-TUNING TRIGGERED (#{self._trigger_count}) ***"
        )

        # 1. Reload best checkpoint weights
        self._reload_best_weights(trainer, pl_module)

        # 2. Reset optimizer momentum states (critical — prevents diverged
        # trajectory from corrupting the freshly reloaded weights)
        self._reset_optimizer_states(pl_module)

        # 3. Reduce learning rate AND update schedulers
        self._reduce_lr(pl_module, trainer)

        # 4. Adjust loss weights toward GT fidelity
        if self.adjust_loss_weights:
            self._shift_loss_weights(pl_module)

    # ------------------------------------------------------------------
    # Step 1: Reload best checkpoint
    # ------------------------------------------------------------------
    def _reload_best_weights(self, trainer, pl_module):
        if not self._best_ckpt_path:
            log.warning(
                "[AdaptiveFineTune] No best checkpoint path available — "
                "skipping weight reload."
            )
            return

        log.info(f"[AdaptiveFineTune] Reloading weights from: {self._best_ckpt_path}")
        try:
            checkpoint = torch.load(
                self._best_ckpt_path, map_location=pl_module.device
            )
            state_dict = checkpoint.get("state_dict", checkpoint)

            # Load with strict=False to tolerate minor architecture diffs
            missing, unexpected = pl_module.load_state_dict(state_dict, strict=False)
            if missing:
                log.warning(
                    f"[AdaptiveFineTune] Missing keys during reload: {len(missing)}"
                )
            if unexpected:
                log.warning(
                    f"[AdaptiveFineTune] Unexpected keys during reload: {len(unexpected)}"
                )

            # Also refresh the EMA weights from the reloaded generator
            if hasattr(pl_module, "ema_generator") and pl_module.ema_generator is not None:
                import copy
                ema_device = next(pl_module.ema_generator.parameters()).device
                pl_module.ema_generator = copy.deepcopy(pl_module._raw_generator).to(ema_device)
                pl_module.ema_generator.eval()
                for p in pl_module.ema_generator.parameters():
                    p.requires_grad = False
                log.info("[AdaptiveFineTune] EMA generator re-synced from reloaded weights.")

            log.info("[AdaptiveFineTune] Best checkpoint weights restored successfully.")
        except Exception as e:
            log.error(f"[AdaptiveFineTune] Failed to reload checkpoint: {e}")

    # ------------------------------------------------------------------
    # Step 2: Reset optimizer states
    # ------------------------------------------------------------------
    def _reset_optimizer_states(self, pl_module):
        """Zero out Adam momentum buffers after weight reload.
        
        Without this, exp_avg and exp_avg_sq from the diverged trajectory
        immediately push the reloaded 'best' weights in the wrong direction.
        """
        optimizers = pl_module.optimizers()
        if not isinstance(optimizers, (list, tuple)):
            optimizers = [optimizers]

        for opt_idx, optimizer in enumerate(optimizers):
            opt = optimizer.optimizer if hasattr(optimizer, "optimizer") else optimizer
            for state in opt.state.values():
                # Zero Adam momentum buffers
                for key in ['exp_avg', 'exp_avg_sq', 'exp_inf']:
                    if key in state:
                        state[key].zero_()
                # Reset step counter for fresh momentum accumulation
                if 'step' in state:
                    state['step'] = torch.tensor(0.0) if isinstance(state['step'], torch.Tensor) else 0
            opt_name = "generator" if opt_idx == 0 else "discriminator"
            log.info(f"[AdaptiveFineTune] {opt_name} optimizer state reset (momentum zeroed).")

    # ------------------------------------------------------------------
    # Step 3: Reduce learning rate + sync schedulers
    # ------------------------------------------------------------------
    def _reduce_lr(self, pl_module, trainer=None):
        optimizers = pl_module.optimizers()
        if not isinstance(optimizers, (list, tuple)):
            optimizers = [optimizers]

        new_lr = None
        for opt_idx, optimizer in enumerate(optimizers):
            # Handle LightningOptimizer wrapper
            opt = optimizer.optimizer if hasattr(optimizer, "optimizer") else optimizer
            for pg in opt.param_groups:
                old_lr = pg["lr"]
                new_lr = max(old_lr * self.lr_decay_factor, self.min_lr)
                pg["lr"] = new_lr
                # Also update the scheduler's base_lr so it doesn't overwrite on next step()
                pg["initial_lr"] = new_lr
            opt_name = "generator" if opt_idx == 0 else "discriminator"
            log.info(
                f"[AdaptiveFineTune] {opt_name} LR: {old_lr:.2e} → {new_lr:.2e} "
                f"(×{self.lr_decay_factor}, floor={self.min_lr:.2e})"
            )

        # Update LR schedulers so they resume from the new base LR
        # instead of overwriting it on the next epoch
        if hasattr(pl_module, 'lr_schedulers'):
            schedulers = pl_module.lr_schedulers()
            if schedulers is not None:
                if not isinstance(schedulers, (list, tuple)):
                    schedulers = [schedulers]
                for sch in schedulers:
                    if hasattr(sch, 'base_lrs'):
                        sch.base_lrs = [new_lr] * len(sch.base_lrs)
                        log.info(f"[AdaptiveFineTune] Scheduler base_lrs updated to {new_lr:.2e}")
                    # Handle SequentialLR — update the inner schedulers too
                    if hasattr(sch, '_schedulers'):
                        for inner_sch in sch._schedulers:
                            if hasattr(inner_sch, 'base_lrs'):
                                inner_sch.base_lrs = [new_lr] * len(inner_sch.base_lrs)
                            if hasattr(inner_sch, 'eta_min'):
                                inner_sch.eta_min = max(new_lr * 0.01, 1e-7)

        # Also log for monitoring
        if hasattr(pl_module, "log") and new_lr is not None:
            pl_module.log(
                "finetune/trigger_count", float(self._trigger_count), prog_bar=False
            )
            pl_module.log("finetune/lr_after", new_lr, prog_bar=True)

    # ------------------------------------------------------------------
    # Step 3: Shift loss weights toward distortion fidelity
    # ------------------------------------------------------------------
    def _shift_loss_weights(self, pl_module):
        """Intelligently diagnose the failure mode and adjust loss weights."""
        metrics = pl_module.trainer.callback_metrics
        lpips = float(metrics.get("val_LPIPS", 0.5))
        psnr = float(metrics.get("val_PSNR", 20.0))
        ssim = float(metrics.get("val_SSIM", 0.6))
        color_err = float(metrics.get("val_ColorDiff", 0.05))

        changes = []
        
        # --- DIAGNOSTIC 1: Severe Reconstruction Failure (PSNR < 15dB) ---
        if psnr < 15.0:
            log.warning("[AdaptiveFineTune] Diagnostic: Severe Reconstruction Failure. Prioritizing content and color.")
            if hasattr(pl_module, "alfa_color"):
                pl_module.alfa_color *= 2.0
                changes.append(f"alfa_color (URGENT BOOST): {pl_module.alfa_color:.4f}")
            if hasattr(pl_module, "alfa_lat_reg"):
                pl_module.alfa_lat_reg *= 2.0
                changes.append(f"alfa_lat_reg (URGENT BOOST): {pl_module.alfa_lat_reg:.4f}")
            # Reduce adversarial influence to stabilize
            if hasattr(pl_module, "alfa_adv"):
                pl_module.alfa_adv *= 0.5
                changes.append(f"alfa_adv (STABILIZE REDUCTION): {pl_module.alfa_adv:.4f}")
        
        # --- DIAGNOSTIC 2: Blurriness / Loss of Detail (High LPIPS, Good PSNR) ---
        elif lpips > 0.4 and psnr > 18.0:
            log.info("[AdaptiveFineTune] Diagnostic: Blurry output. Prioritizing Perceptual & Adv.")
            if hasattr(pl_module, "alfa_perceptual"):
                # Actually BOOST perceptual if it's too blurry
                pl_module.alfa_perceptual *= 1.2
                changes.append(f"alfa_perceptual (SHARPNESS BOOST): {pl_module.alfa_perceptual:.4f}")
            if hasattr(pl_module, "alfa_adv"):
                pl_module.alfa_adv *= 1.15
                changes.append(f"alfa_adv (GAN BOOST): {pl_module.alfa_adv:.4f}")

        # --- DIAGNOSTIC 3: Structural artifacts / Frequency errors ---
        if ssim < 0.65 or lpips > 0.5:
            log.info("[AdaptiveFineTune] Diagnostic: Structural distortion. Boosting Edge & FFT.")
            if hasattr(pl_module, "alfa_edge"):
                pl_module.alfa_edge *= self.edge_boost
                changes.append(f"alfa_edge: {pl_module.alfa_edge:.4f}")
            if hasattr(pl_module, "alfa_fft"):
                pl_module.alfa_fft *= self.fft_boost
                changes.append(f"alfa_fft: {pl_module.alfa_fft:.4f}")

        # --- DIAGNOSTIC 4: Color Shift ---
        if color_err > 0.08:
            log.info("[AdaptiveFineTune] Diagnostic: Color shift detected. Boosting Color loss.")
            if hasattr(pl_module, "alfa_color"):
                pl_module.alfa_color *= self.color_boost
                changes.append(f"alfa_color: {pl_module.alfa_color:.4f}")

        # Fallback/Safety: Mild perceptual decay if no specific failure is diagnosed
        # but we triggered due to plateau. Prevents over-hallucination.
        if not changes and hasattr(pl_module, "alfa_perceptual"):
            old = pl_module.alfa_perceptual
            pl_module.alfa_perceptual = max(old * self.perceptual_decay, 0.05)
            changes.append(f"alfa_perceptual (SAFETY DECAY): {old:.4f} → {pl_module.alfa_perceptual:.4f}")

        # Update hparams for all changed values
        if hasattr(pl_module, "hparams"):
            for attr in ["alfa_perceptual", "alfa_color", "alfa_edge", "alfa_fft", "alfa_adv", "alfa_lat_reg"]:
                if hasattr(pl_module, attr):
                    setattr(pl_module.hparams, attr, getattr(pl_module, attr))

        if changes:
            log.info(
                "[AdaptiveFineTune] Loss weight adjustment:\n  "
                + "\n  ".join(changes)
            )

        # Log the new weights
        if hasattr(pl_module, "log_dict"):
            pl_module.log_dict(
                {
                    "finetune/alfa_perceptual": getattr(pl_module, "alfa_perceptual", 0),
                    "finetune/alfa_color": getattr(pl_module, "alfa_color", 0),
                    "finetune/alfa_edge": getattr(pl_module, "alfa_edge", 0),
                    "finetune/alfa_fft": getattr(pl_module, "alfa_fft", 0),
                },
                prog_bar=False,
            )
