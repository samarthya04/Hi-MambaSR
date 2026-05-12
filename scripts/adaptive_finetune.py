"""
Enhanced Adaptive Fine-Tuning Callback for Hi-MambaSR.

Replaces the original single-metric LPIPS-based callback with a full
multi-metric diagnostic engine that:

  • Tracks rolling history for PSNR, SSIM, LPIPS, and ColorDiff
  • Computes linear-regression trend for each metric (plateau vs divergence)
  • Classifies the precise failure mode from all four metrics jointly
  • Applies targeted, capped weight adjustments per failure mode
  • Fires an emergency "content-only" override when SR is catastrophically bad
    (PSNR < 18 dB — i.e. worse than bicubic upsampling)
  • Respects per-trigger memory so the same intervention isn't repeated blindly
  • Persists full state in Lightning checkpoints for seamless resumption

Thresholds below are tuned for CelebA-HQ 4× super-resolution.
Adjust PSNR_*, SSIM_*, LPIPS_*, COLOR_* constants for other datasets.
"""

from __future__ import annotations

import copy
import logging
from collections import deque
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from pytorch_lightning.callbacks import Callback

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Quality thresholds (CelebA-HQ 4× SR empirical baselines)
# ─────────────────────────────────────────────────────────────────────────────
# Bicubic on CelebA-HQ 4× typically yields ~28-30 dB PSNR / 0.82-0.85 SSIM.
# Anything below PSNR_CATASTROPHIC means the model is producing garbage.

PSNR_CATASTROPHIC = 18.0   # SR is worse than nearest-neighbour
PSNR_POOR         = 23.0   # SR barely beats bicubic
PSNR_ACCEPTABLE   = 27.0   # Approaching bicubic; needs improvement
PSNR_GOOD         = 30.0   # Acceptable reconstruction quality

SSIM_CATASTROPHIC = 0.50
SSIM_POOR         = 0.70
SSIM_GOOD         = 0.85

LPIPS_CATASTROPHIC = 0.55
LPIPS_POOR         = 0.38
LPIPS_GOOD         = 0.18

COLOR_CATASTROPHIC = 0.14
COLOR_POOR         = 0.07
COLOR_GOOD         = 0.03


# ─────────────────────────────────────────────────────────────────────────────
# Safety caps: prevent any weight from leaving a sane operating range
# ─────────────────────────────────────────────────────────────────────────────
WEIGHT_CAPS: Dict[str, Tuple[float, float]] = {
    "alfa_adv":        (0.0,    0.05),
    "alfa_perceptual": (0.01,   0.80),
    "alfa_color":      (0.05,   2.00),
    "alfa_edge":       (0.01,   0.40),
    "alfa_fft":        (0.01,   0.40),
    "alfa_lat_reg":    (1e-5,   5e-3),
}


# ─────────────────────────────────────────────────────────────────────────────
# Rolling metric history with trend analysis
# ─────────────────────────────────────────────────────────────────────────────
class MetricHistory:
    """Sliding-window history with linear-regression trend computation."""

    def __init__(self, maxlen: int = 12):
        self._buf: deque[float] = deque(maxlen=maxlen)

    def push(self, value: float) -> None:
        self._buf.append(float(value))

    # ── accessors ──────────────────────────────────────────────────────────

    @property
    def current(self) -> float:
        return self._buf[-1] if self._buf else float("inf")

    def best(self, mode: str = "min") -> float:
        if not self._buf:
            return float("inf") if mode == "min" else float("-inf")
        return min(self._buf) if mode == "min" else max(self._buf)

    @property
    def mean(self) -> float:
        return float(np.mean(list(self._buf))) if self._buf else 0.0

    # ── trend helpers ──────────────────────────────────────────────────────

    def trend(self) -> float:
        """Linear regression slope over the window (negative = improving for min-metrics)."""
        n = len(self._buf)
        if n < 3:
            return 0.0
        x = np.arange(n, dtype=np.float64)
        y = np.array(list(self._buf), dtype=np.float64)
        slope = float(np.polyfit(x, y, 1)[0])
        return slope

    def is_plateau(self, threshold: float = 0.0005) -> bool:
        return abs(self.trend()) < threshold

    def is_diverging(self, mode: str = "min") -> bool:
        """Consistently getting worse for ≥ 4 points."""
        if len(self._buf) < 4:
            return False
        t = self.trend()
        return (t > 0) if mode == "min" else (t < 0)

    def improvement_since_best(self, mode: str = "min") -> float:
        """Absolute gap between current and historical best. Positive = deterioration."""
        b = self.best(mode)
        if mode == "min":
            return self.current - b
        return b - self.current

    # ── persistence ────────────────────────────────────────────────────────

    def to_list(self) -> List[float]:
        return list(self._buf)

    def from_list(self, data: List[float]) -> None:
        self._buf.clear()
        for v in data:
            self._buf.append(v)


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic report
# ─────────────────────────────────────────────────────────────────────────────
class DiagnosticReport:
    """Structured outcome of the multi-metric analysis pass."""

    SEVERITIES = {0: "NONE", 1: "MILD", 2: "MODERATE", 3: "SEVERE", 4: "CRITICAL"}

    def __init__(self):
        self.failure_modes: List[str] = []
        self.severity: int = 0
        self.recommendations: List[str] = []
        self._weight_factors: Dict[str, float] = {}
        self.lr_factor: float = 1.0          # Will be resolved before application
        self.emergency: bool = False

    def add_failure(self, name: str, severity: int, rec: str) -> None:
        self.failure_modes.append(name)
        self.severity = max(self.severity, severity)
        self.recommendations.append(rec)

    def multiply_weight(self, param: str, factor: float) -> None:
        """Compose multiple factor adjustments for the same param multiplicatively."""
        self._weight_factors[param] = self._weight_factors.get(param, 1.0) * factor

    @property
    def weight_factors(self) -> Dict[str, float]:
        return self._weight_factors

    def render(self) -> str:
        if not self.failure_modes:
            return "No failure modes detected."
        lines = [
            f"  Severity   : {self.SEVERITIES.get(self.severity, '?')}",
            f"  Failure(s) : {', '.join(self.failure_modes)}",
            "  Recommendations:",
        ]
        for r in self.recommendations:
            lines.append(f"    • {r}")
        if self._weight_factors:
            lines.append("  Proposed weight multipliers:")
            for k, v in self._weight_factors.items():
                lines.append(f"    {k}: ×{v:.3f}")
        lines.append(f"  LR factor  : ×{self.lr_factor:.3f}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main callback
# ─────────────────────────────────────────────────────────────────────────────
class AdaptiveFineTuneCallback(Callback):
    """
    Multi-metric plateau-aware adaptive fine-tuning callback for Hi-MambaSR.

    Monitoring pipeline on every validation epoch end:
      1. Collect PSNR, SSIM, LPIPS, ColorDiff from trainer.callback_metrics
      2. Update per-metric rolling history (sliding window)
      3. Compute a normalised composite score (lower is better)
      4. Check emergency condition (PSNR < 18 dB) — fires immediately
      5. Check patience counter against composite score
      6. On trigger: run full diagnostic → reload best weights → reset
         optimizer momentum → apply targeted weight changes → reduce LR
    """

    def __init__(
        self,
        monitor: str = "val_CompositeScore",
        mode: str = "min",
        patience: int = 3,
        lr_decay_factor: float = 0.5,
        min_lr: float = 1e-6,
        max_triggers: int = 5,
        adjust_loss_weights: bool = True,
        # Legacy single-direction factors (used as fallbacks)
        perceptual_decay: float = 0.95,
        color_boost: float = 1.25,
        edge_boost: float = 1.15,
        fft_boost: float = 1.15,
        min_delta: float = 1e-4,
        # Composite score weights
        w_lpips: float = 1.0,
        w_psnr:  float = 0.05,
        w_ssim:  float = 0.50,
        w_color: float = 0.20,
        # History window
        history_len: int = 12,
    ):
        super().__init__()

        # Config
        self.monitor          = monitor
        self.mode             = mode
        self.patience         = patience
        self.lr_decay_factor  = lr_decay_factor
        self.min_lr           = min_lr
        self.max_triggers     = max_triggers
        self.adjust_loss_weights = adjust_loss_weights
        self.perceptual_decay = perceptual_decay
        self.color_boost      = color_boost
        self.edge_boost       = edge_boost
        self.fft_boost        = fft_boost
        self.min_delta        = min_delta
        self.w_lpips          = w_lpips
        self.w_psnr           = w_psnr
        self.w_ssim           = w_ssim
        self.w_color          = w_color

        # Mutable state
        self._best_score: Optional[float] = None
        self._wait:        int = 0
        self._trigger_count: int = 0
        self._best_ckpt_path: Optional[str] = None
        self._consec_emergency: int = 0

        # Per-metric rolling histories
        self._hist: Dict[str, MetricHistory] = {
            "lpips":      MetricHistory(history_len),
            "psnr":       MetricHistory(history_len),
            "ssim":       MetricHistory(history_len),
            "color_diff": MetricHistory(history_len),
            "composite":  MetricHistory(history_len),
        }

        # Track which high-level interventions have already been applied
        # so we don't repeat the exact same fix every trigger.
        self._applied_fixes: Set[str] = set()

    # ─────────────────────────────────────────────────────────────────────────
    # Lightning checkpoint persistence
    # ─────────────────────────────────────────────────────────────────────────

    def state_dict(self) -> dict:
        return {
            "best_score":        self._best_score,
            "wait":              self._wait,
            "trigger_count":     self._trigger_count,
            "best_ckpt_path":    self._best_ckpt_path,
            "consec_emergency":  self._consec_emergency,
            "applied_fixes":     list(self._applied_fixes),
            "history": {k: v.to_list() for k, v in self._hist.items()},
        }

    def load_state_dict(self, sd: dict) -> None:
        self._best_score       = sd.get("best_score", None)
        self._wait             = sd.get("wait", 0)
        self._trigger_count    = sd.get("trigger_count", 0)
        self._best_ckpt_path   = sd.get("best_ckpt_path", None)
        self._consec_emergency = sd.get("consec_emergency", 0)
        self._applied_fixes    = set(sd.get("applied_fixes", []))
        for k, vals in sd.get("history", {}).items():
            if k in self._hist:
                self._hist[k].from_list(vals)
        log.info(
            f"[FineTune] Restored state — best={self._best_score}, "
            f"wait={self._wait}/{self.patience}, "
            f"triggers={self._trigger_count}/{self.max_triggers}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Composite score
    # ─────────────────────────────────────────────────────────────────────────

    def _composite(
        self, lpips: float, psnr: float, ssim: float, color_err: float
    ) -> float:
        """
        Scalar "badness" score — lower is better.

        Each component is normalised so that a reasonable "good" value maps
        to roughly 0 and a "bad" value maps to 1.
        """
        # PSNR: invert and normalise against a 40 dB ceiling
        psnr_score = max(0.0, (40.0 - psnr) / 40.0)
        ssim_score = max(0.0, 1.0 - ssim)
        lpips_score = min(1.0, max(0.0, lpips))
        color_score = min(1.0, max(0.0, color_err))

        return (
            self.w_lpips  * lpips_score
            + self.w_psnr  * psnr_score  * 10.0   # scaled to comparable magnitude
            + self.w_ssim  * ssim_score
            + self.w_color * color_score
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Main hook
    # ─────────────────────────────────────────────────────────────────────────

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return

        # ── 1. Collect metrics ─────────────────────────────────────────────
        m = trainer.callback_metrics
        lpips     = float(m.get("val_LPIPS",     1.0))
        psnr      = float(m.get("val_PSNR",      0.0))
        ssim      = float(m.get("val_SSIM",      0.0))
        color_err = float(m.get("val_ColorDiff", 1.0))

        # ── 2. Update histories ────────────────────────────────────────────
        self._hist["lpips"].push(lpips)
        self._hist["psnr"].push(psnr)
        self._hist["ssim"].push(ssim)
        self._hist["color_diff"].push(color_err)

        composite = self._composite(lpips, psnr, ssim, color_err)
        self._hist["composite"].push(composite)

        # ── 3. Log derived signals ─────────────────────────────────────────
        pl_module.log("val_CompositeScore", composite, prog_bar=True, sync_dist=True)
        try:
            pl_module.log_dict({
                "val/trend_PSNR":      self._hist["psnr"].trend(),
                "val/trend_LPIPS":     self._hist["lpips"].trend(),
                "val/trend_SSIM":      self._hist["ssim"].trend(),
                "val/trend_ColorDiff": self._hist["color_diff"].trend(),
            }, prog_bar=False)
        except Exception:
            pass  # trend logging is non-critical

        # ── 4. Emergency check ─────────────────────────────────────────────
        if psnr < PSNR_CATASTROPHIC:
            self._consec_emergency += 1
            log.error(
                f"\n[FineTune] ⚠ EMERGENCY #{self._consec_emergency} ⚠ "
                f"PSNR={psnr:.2f} dB — SR is catastrophically bad.\n"
            )
            if self._consec_emergency >= 2:
                self._emergency_content_reset(pl_module, trainer)
                self._consec_emergency = 0
            return
        else:
            self._consec_emergency = 0

        # ── 5. Track best checkpoint path ──────────────────────────────────
        self._refresh_ckpt_path(trainer)

        # ── 6. Patience logic ──────────────────────────────────────────────
        if self._is_improvement(composite):
            self._best_score = composite
            self._wait = 0
            self._log_status(psnr, ssim, lpips, color_err, composite, improved=True)
            return

        self._wait += 1
        self._log_status(psnr, ssim, lpips, color_err, composite, improved=False)

        if self._wait < self.patience:
            return

        if self._trigger_count >= self.max_triggers:
            log.warning(
                f"[FineTune] Max triggers ({self.max_triggers}) reached — "
                "training continues with current settings."
            )
            return

        # ── 7. Trigger ────────────────────────────────────────────────────
        self._trigger_count += 1
        self._wait = 0
        self._fire_trigger(pl_module, trainer, lpips, psnr, ssim, color_err)

    # ─────────────────────────────────────────────────────────────────────────
    # Trigger orchestration
    # ─────────────────────────────────────────────────────────────────────────

    def _fire_trigger(
        self, pl_module, trainer,
        lpips: float, psnr: float, ssim: float, color_err: float,
    ) -> None:
        sep = "═" * 64
        log.warning(f"\n╔{sep}╗")
        log.warning(
            f"║  Hi-MambaSR — ADAPTIVE FINE-TUNE TRIGGER "
            f"#{self._trigger_count}/{self.max_triggers}"
            f"{'':>{18}}║"
        )
        log.warning(f"╠{sep}╣")

        # Full diagnosis
        report = self._diagnose(lpips, psnr, ssim, color_err)
        for line in report.render().splitlines():
            log.warning(f"║  {line:<{len(sep) - 1}}║")
        log.warning(f"╚{sep}╝\n")

        # Actions
        self._reload_best_weights(trainer, pl_module)
        self._reset_optimizer_momentum(pl_module)
        if self.adjust_loss_weights:
            self._apply_weight_changes(pl_module, report)
        self._reduce_lr(pl_module, trainer, factor=report.lr_factor)
        self._print_current_settings(pl_module)

    # ─────────────────────────────────────────────────────────────────────────
    # Multi-metric failure-mode diagnosis
    # ─────────────────────────────────────────────────────────────────────────

    def _diagnose(
        self, lpips: float, psnr: float, ssim: float, color_err: float
    ) -> DiagnosticReport:
        """
        Classify the current failure mode from all four metrics and their trends.
        Returns a DiagnosticReport with targeted, capped weight change factors.
        """
        r = DiagnosticReport()
        h = self._hist

        # ── A: Catastrophic reconstruction (SR worse than bicubic) ──────────
        if psnr < PSNR_CATASTROPHIC:
            r.emergency = True
            r.add_failure(
                "CATASTROPHIC_RECONSTRUCTION", 4,
                f"PSNR={psnr:.2f} dB < {PSNR_CATASTROPHIC} dB. "
                "GAN likely overpowering content loss. Disable adversarial, "
                "triple color, halve perceptual.",
            )
            r.multiply_weight("alfa_adv", 0.0)        # disable GAN completely
            r.multiply_weight("alfa_color", 3.0)
            r.multiply_weight("alfa_perceptual", 0.25)
            r.multiply_weight("alfa_lat_reg", 0.3)
            r.lr_factor = 0.15

        # ── B: Severe reconstruction failure ────────────────────────────────
        elif psnr < PSNR_POOR:
            r.add_failure(
                "SEVERE_RECONSTRUCTION", 3,
                f"PSNR={psnr:.2f} dB < {PSNR_POOR} dB. "
                "Cut adversarial by 70%, double color loss.",
            )
            r.multiply_weight("alfa_adv", 0.30)
            r.multiply_weight("alfa_color", 2.00)
            r.multiply_weight("alfa_perceptual", 0.50)
            r.lr_factor = 0.30

        # ── C: Poor reconstruction ───────────────────────────────────────────
        elif psnr < PSNR_ACCEPTABLE:
            if "POOR_RECON" not in self._applied_fixes:
                r.add_failure(
                    "POOR_RECONSTRUCTION", 2,
                    f"PSNR={psnr:.2f} dB. Cut adversarial by 40%, boost color.",
                )
                r.multiply_weight("alfa_adv", 0.60)
                r.multiply_weight("alfa_color", 1.50)
                r.lr_factor = 0.50
                self._applied_fixes.add("POOR_RECON")

        # ── D: PSNR divergence (actively getting worse) ──────────────────────
        if psnr >= PSNR_POOR and h["psnr"].is_diverging(mode="max"):
            r.add_failure(
                "PSNR_DIVERGING", 2,
                f"PSNR trend = {h['psnr'].trend():.4f} (falling). "
                "Reduce adversarial, boost content.",
            )
            r.multiply_weight("alfa_adv", 0.70)
            r.multiply_weight("alfa_color", 1.30)
            r.lr_factor = min(r.lr_factor, 0.50)

        # ── E: GAN-induced blurriness (decent PSNR, bad LPIPS) ─────────────
        if lpips > LPIPS_POOR and psnr >= PSNR_ACCEPTABLE:
            r.add_failure(
                "PERCEPTUAL_BLURRINESS", 2,
                f"LPIPS={lpips:.4f} > {LPIPS_POOR} with acceptable PSNR. "
                "Boost perceptual, edge and FFT losses.",
            )
            r.multiply_weight("alfa_perceptual", 1.30)
            r.multiply_weight("alfa_edge", self.edge_boost)
            r.multiply_weight("alfa_fft",  self.fft_boost)

        # ── F: LPIPS catastrophe ────────────────────────────────────────────
        if lpips > LPIPS_CATASTROPHIC:
            r.add_failure(
                "LPIPS_CATASTROPHE", 3,
                f"LPIPS={lpips:.4f} > {LPIPS_CATASTROPHIC}. "
                "GAN supervision is producing artefacts. Halve alfa_adv.",
            )
            r.multiply_weight("alfa_adv", 0.50)
            r.multiply_weight("alfa_perceptual", 1.40)

        # ── G: LPIPS diverging ──────────────────────────────────────────────
        if h["lpips"].is_diverging(mode="min"):
            r.add_failure(
                "LPIPS_DIVERGING", 2,
                f"LPIPS trend = {h['lpips'].trend():.4f} (rising). "
                "Reduce adversarial, strengthen perceptual.",
            )
            r.multiply_weight("alfa_adv", 0.65)
            r.multiply_weight("alfa_perceptual", 1.20)

        # ── H: Structural distortion (low SSIM) ─────────────────────────────
        if ssim < SSIM_CATASTROPHIC:
            r.add_failure(
                "STRUCTURAL_CATASTROPHE", 3,
                f"SSIM={ssim:.4f} < {SSIM_CATASTROPHIC}. "
                "Double edge and FFT losses.",
            )
            r.multiply_weight("alfa_edge", 2.00)
            r.multiply_weight("alfa_fft",  1.60)
        elif ssim < SSIM_POOR:
            r.add_failure(
                "STRUCTURAL_DISTORTION", 2,
                f"SSIM={ssim:.4f}. Moderate edge/FFT boost.",
            )
            r.multiply_weight("alfa_edge", self.edge_boost)
            r.multiply_weight("alfa_fft",  self.fft_boost)

        # ── I: SSIM diverging ───────────────────────────────────────────────
        if h["ssim"].is_diverging(mode="max"):
            r.add_failure(
                "SSIM_DIVERGING", 2,
                f"SSIM trend = {h['ssim'].trend():.5f} (falling). "
                "Boost edge and FFT.",
            )
            r.multiply_weight("alfa_edge", 1.20)
            r.multiply_weight("alfa_fft",  1.15)

        # ── J: Color shift ──────────────────────────────────────────────────
        if color_err > COLOR_CATASTROPHIC:
            r.add_failure(
                "COLOR_CATASTROPHE", 3,
                f"ColorDiff={color_err:.4f} > {COLOR_CATASTROPHIC}. "
                "Emergency color loss ×4.",
            )
            r.multiply_weight("alfa_color", 4.00)
        elif color_err > COLOR_POOR:
            r.add_failure(
                "COLOR_SHIFT", 2,
                f"ColorDiff={color_err:.4f}. Boost color loss.",
            )
            r.multiply_weight("alfa_color", self.color_boost)

        # ── K: ColorDiff diverging ──────────────────────────────────────────
        if h["color_diff"].is_diverging(mode="min"):
            r.add_failure(
                "COLOR_DIVERGING", 2,
                f"ColorDiff trend = {h['color_diff'].trend():.5f} (rising). "
                "Boost color.",
            )
            r.multiply_weight("alfa_color", 1.25)

        # ── L: All metrics good but plateaued (pure plateau) ────────────────
        if not r.failure_modes:
            r.add_failure(
                "PLATEAU", 1,
                "All metrics are acceptable but stalled. "
                "Mild LR decay + slight perceptual reduction.",
            )
            r.multiply_weight("alfa_perceptual", self.perceptual_decay)
            r.lr_factor = self.lr_decay_factor

        # ── Resolve LR factor if not already set by a failure mode ──────────
        if r.lr_factor == 1.0:
            r.lr_factor = self.lr_decay_factor

        return r

    # ─────────────────────────────────────────────────────────────────────────
    # Emergency override: content-only training mode
    # ─────────────────────────────────────────────────────────────────────────

    def _emergency_content_reset(self, pl_module, trainer) -> None:
        """
        Hard override when PSNR is catastrophically low for 2+ consecutive
        validation epochs. Disables adversarial supervision entirely and
        maximises content/color losses so the model can first learn to
        reconstruct plausibly before re-introducing perceptual supervision.
        """
        log.error(
            "\n[FineTune] ⚠ EMERGENCY CONTENT RESET ⚠\n"
            "SR output is catastrophically bad. Switching to content-only "
            "training. Adversarial loss DISABLED.\n"
        )

        changes: List[str] = []

        def _set(attr: str, new_val: float) -> None:
            if hasattr(pl_module, attr):
                old = getattr(pl_module, attr)
                # Apply safety cap
                lo, hi = WEIGHT_CAPS.get(attr, (0.0, float("inf")))
                new_val = max(lo, min(hi, new_val))
                setattr(pl_module, attr, new_val)
                changes.append(f"  {attr}: {old:.6f} → {new_val:.6f}")
                if hasattr(pl_module, "hparams") and hasattr(pl_module.hparams, attr):
                    setattr(pl_module.hparams, attr, new_val)

        _set("alfa_adv",        0.0)
        _set("alfa_color",      min(getattr(pl_module, "alfa_color", 0.1) * 5.0, 1.5))
        _set("alfa_perceptual", max(getattr(pl_module, "alfa_perceptual", 0.3) * 0.15, 0.01))
        _set("alfa_edge",       min(getattr(pl_module, "alfa_edge", 0.05) * 2.0, 0.3))
        _set("alfa_fft",        min(getattr(pl_module, "alfa_fft", 0.05) * 1.5, 0.3))

        log.error("Emergency weight changes:\n" + "\n".join(changes))

        self._reload_best_weights(trainer, pl_module)
        self._reset_optimizer_momentum(pl_module)
        self._reduce_lr(pl_module, trainer, factor=0.10)
        self._print_current_settings(pl_module)

    # ─────────────────────────────────────────────────────────────────────────
    # Apply weight changes (with caps)
    # ─────────────────────────────────────────────────────────────────────────

    def _apply_weight_changes(self, pl_module, report: DiagnosticReport) -> None:
        if not report.weight_factors:
            return

        changes: List[str] = []
        for param, factor in report.weight_factors.items():
            if not hasattr(pl_module, param):
                continue
            old_val = float(getattr(pl_module, param))
            new_val = old_val * factor

            # Apply safety cap
            lo, hi = WEIGHT_CAPS.get(param, (0.0, float("inf")))
            new_val = max(lo, min(hi, new_val))

            setattr(pl_module, param, new_val)
            changes.append(
                f"  {param:<22} {old_val:.6f} → {new_val:.6f}  (×{factor:.3f})"
            )
            # Keep hparams in sync for checkpoint saving
            if hasattr(pl_module, "hparams") and hasattr(pl_module.hparams, param):
                setattr(pl_module.hparams, param, new_val)

        if changes:
            log.info("[FineTune] Loss weight updates:\n" + "\n".join(changes))

        # Log to trainer metrics
        try:
            log_d: Dict[str, float] = {}
            for p in WEIGHT_CAPS:
                if hasattr(pl_module, p):
                    log_d[f"finetune/{p}"] = float(getattr(pl_module, p))
            if log_d:
                pl_module.log_dict(log_d, prog_bar=False)
        except Exception:
            pass

    # ─────────────────────────────────────────────────────────────────────────
    # Reload best checkpoint
    # ─────────────────────────────────────────────────────────────────────────

    def _reload_best_weights(self, trainer, pl_module) -> None:
        if not self._best_ckpt_path:
            log.warning("[FineTune] No best checkpoint path found — skipping reload.")
            return
        log.info(f"[FineTune] Reloading weights from: {self._best_ckpt_path}")
        try:
            ckpt = torch.load(self._best_ckpt_path, map_location=pl_module.device)
            sd = ckpt.get("state_dict", ckpt)
            missing, unexpected = pl_module.load_state_dict(sd, strict=False)
            if missing:
                log.warning(f"  {len(missing)} missing keys.")
            if unexpected:
                log.warning(f"  {len(unexpected)} unexpected keys.")

            # Re-sync EMA generator from freshly reloaded weights
            if (
                hasattr(pl_module, "ema_generator")
                and pl_module.ema_generator is not None
                and hasattr(pl_module, "_raw_generator")
            ):
                ema_dev = next(pl_module.ema_generator.parameters()).device
                pl_module.ema_generator = copy.deepcopy(
                    pl_module._raw_generator
                ).to(ema_dev)
                pl_module.ema_generator.eval()
                for p in pl_module.ema_generator.parameters():
                    p.requires_grad = False
                log.info("  EMA generator re-synced from reloaded weights.")

        except Exception as exc:
            log.error(f"[FineTune] Checkpoint reload failed: {exc}")

    # ─────────────────────────────────────────────────────────────────────────
    # Reset optimizer momentum
    # ─────────────────────────────────────────────────────────────────────────

    def _reset_optimizer_momentum(self, pl_module) -> None:
        """
        Zero Adam exp_avg / exp_avg_sq buffers.

        Without this, momentum from the diverged trajectory immediately
        pushes the freshly reloaded 'best' weights in the wrong direction.
        """
        optimizers = pl_module.optimizers()
        if not isinstance(optimizers, (list, tuple)):
            optimizers = [optimizers]

        for i, optimizer in enumerate(optimizers):
            opt = getattr(optimizer, "optimizer", optimizer)
            count = 0
            for state in opt.state.values():
                for key in ("exp_avg", "exp_avg_sq", "exp_inf"):
                    if key in state:
                        state[key].zero_()
                        count += 1
                if "step" in state:
                    state["step"] = (
                        torch.zeros(1)
                        if isinstance(state["step"], torch.Tensor)
                        else 0
                    )
            name = "generator" if i == 0 else "discriminator"
            log.info(f"[FineTune] {name} optimizer: zeroed {count} momentum buffers.")

    # ─────────────────────────────────────────────────────────────────────────
    # Reduce learning rate
    # ─────────────────────────────────────────────────────────────────────────

    def _reduce_lr(
        self, pl_module, trainer=None, factor: Optional[float] = None
    ) -> None:
        if factor is None:
            factor = self.lr_decay_factor

        optimizers = pl_module.optimizers()
        if not isinstance(optimizers, (list, tuple)):
            optimizers = [optimizers]

        new_lrs: List[float] = []
        for i, optimizer in enumerate(optimizers):
            opt = getattr(optimizer, "optimizer", optimizer)
            new_lr_for_opt: Optional[float] = None
            for pg in opt.param_groups:
                old_lr = pg["lr"]
                new_lr = max(old_lr * factor, self.min_lr)
                pg["lr"] = new_lr
                pg["initial_lr"] = new_lr
                new_lr_for_opt = new_lr
            name = "generator" if i == 0 else "discriminator"
            log.info(
                f"[FineTune] {name} LR: {old_lr:.3e} → {new_lr_for_opt:.3e} "
                f"(×{factor:.3f}, floor={self.min_lr:.1e})"
            )
            new_lrs.append(new_lr_for_opt or self.min_lr)

        # Sync schedulers so they don't overwrite the new base LR on next step
        try:
            schedulers = pl_module.lr_schedulers()
            if schedulers is not None:
                if not isinstance(schedulers, (list, tuple)):
                    schedulers = [schedulers]
                for j, sch in enumerate(schedulers):
                    new_lr = new_lrs[j] if j < len(new_lrs) else new_lrs[-1]
                    if hasattr(sch, "base_lrs"):
                        sch.base_lrs = [new_lr] * len(sch.base_lrs)
                    if hasattr(sch, "_schedulers"):  # SequentialLR inner schedulers
                        for inner in sch._schedulers:
                            if hasattr(inner, "base_lrs"):
                                inner.base_lrs = [new_lr] * len(inner.base_lrs)
                            if hasattr(inner, "eta_min"):
                                inner.eta_min = max(new_lr * 0.01, 1e-8)
        except Exception as exc:
            log.warning(f"[FineTune] Could not update schedulers: {exc}")

        try:
            pl_module.log("finetune/lr_after", new_lrs[0], prog_bar=True)
            pl_module.log("finetune/trigger_count", float(self._trigger_count))
        except Exception:
            pass

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _is_improvement(self, score: float) -> bool:
        if self._best_score is None:
            return True
        if self.mode == "min":
            return score < (self._best_score - self.min_delta)
        return score > (self._best_score + self.min_delta)

    def _refresh_ckpt_path(self, trainer) -> None:
        """Update best-checkpoint path from ModelCheckpoint callbacks."""
        from pytorch_lightning.callbacks import ModelCheckpoint
        for cb in trainer.callbacks:
            if not isinstance(cb, ModelCheckpoint):
                continue
            if cb.best_model_path:
                # Prefer the LPIPS or composite checkpoint
                if getattr(cb, "monitor", "") in (
                    "val_LPIPS", "val_CompositeScore", self.monitor
                ):
                    self._best_ckpt_path = cb.best_model_path
                    return
        # Fallback: take any non-empty best path
        for cb in trainer.callbacks:
            if hasattr(cb, "best_model_path") and cb.best_model_path:
                self._best_ckpt_path = cb.best_model_path
                return

    def _log_status(
        self,
        psnr: float, ssim: float, lpips: float,
        color_err: float, composite: float, improved: bool,
    ) -> None:
        arrow  = "▲" if improved else "▼"
        status = "✓ IMPROVED" if improved else f"✗ patience {self._wait}/{self.patience}"
        log.info(
            f"[FineTune] {arrow}  PSNR={psnr:.2f}dB  SSIM={ssim:.4f}  "
            f"LPIPS={lpips:.4f}  ΔColor={color_err:.4f}  "
            f"Composite={composite:.5f}  [{status}]"
        )

    def _print_current_settings(self, pl_module) -> None:
        """Print a tidy table of current loss weights after a trigger."""
        W = 52
        lines = [
            f"\n╔{'═'*W}╗",
            f"║  Hi-MambaSR — Settings after trigger #{self._trigger_count:<2}"
            f"{'':>{W - 42}}║",
            f"╠{'═'*W}╣",
        ]
        params = [
            "alfa_adv", "alfa_perceptual", "alfa_color",
            "alfa_edge", "alfa_fft", "alfa_lat_reg",
        ]
        for p in params:
            val = getattr(pl_module, p, None)
            if val is None:
                continue
            label = f"  {p}"
            value = f"{float(val):.6f}"
            lines.append(f"║{label:<32}{value:>{W - 32}}║")
        lines.append(f"╚{'═'*W}╝")
        log.info("\n".join(lines))