import torch
import numpy as np
import logging
from collections import deque
from pytorch_lightning.callbacks import Callback

logger = logging.getLogger(__name__)

def calculate_oscillation_score(values):
    """Detects flips in the derivative to identify GAN instability."""
    if len(values) < 4: return 0.0
    diffs = np.diff(values)
    signs = np.sign(diffs)
    signs = signs[signs != 0]
    if len(signs) < 2: return 0.0
    flips = np.sum(signs[:-1] != signs[1:])
    return flips / max(1, len(signs) - 1)

class AdaptiveFinetune:
    def __init__(self, window_size=10):
        self.window_size = window_size
        self.history = {
            'lpips': deque(maxlen=window_size),
            'psnr': deque(maxlen=window_size),
            'ssim': deque(maxlen=window_size),
            'color_diff': deque(maxlen=window_size),
            'hfen': deque(maxlen=window_size)
        }
        self.trigger_memory = {
            'lpips': 0, 'psnr': 0, 'ssim': 0, 'color_diff': 0,
            'catastrophic': 0, 'oscillation': 0, 'grad_imbalance': 0
        }
        self.bicubic_baseline = {'psnr': 26.0, 'ssim': 0.7500, 'lpips': 0.400}
        self.weight_caps = {
            'min_l1': 0.5,  'max_l1': 10.0,
            'min_vgg': 0.05, 'max_vgg': 2.0,
            'min_gan': 0.005, 'max_gan': 0.5
        }

    def update_history(self, metrics):
        for k in self.history.keys():
            if k in metrics:
                self.history[k].append(metrics[k])

    def check_catastrophic(self, metrics):
        return (metrics.get('psnr', 100) < self.bicubic_baseline['psnr'] or 
                metrics.get('ssim', 1.0) < self.bicubic_baseline['ssim'] or
                metrics.get('lpips', 0.0) > self.bicubic_baseline['lpips'])

    def analyze_trends(self):
        trends, oscillations = {}, {}
        for k, v in self.history.items():
            if len(v) < 3:
                trends[k] = 'gathering'; oscillations[k] = 0.0; continue
            y = np.array(v); x = np.arange(len(y))
            slope, _ = np.polyfit(x, y, 1)
            is_higher_better = k in ['psnr', 'ssim']
            if abs(slope) < 1e-4: trends[k] = 'plateau'
            elif (slope > 0 and is_higher_better) or (slope < 0 and not is_higher_better):
                trends[k] = 'improving'
            else: trends[k] = 'diverging'
            oscillations[k] = calculate_oscillation_score(v)
        return trends, oscillations

    def get_dynamic_composite_weights(self, psnr):
        if psnr < 26.5: return {'lpips': 0.15, 'psnr': 0.45, 'ssim': 0.35, 'color': 0.05}
        elif psnr < 28.5: return {'lpips': 0.35, 'psnr': 0.30, 'ssim': 0.25, 'color': 0.10}
        else: return {'lpips': 0.60, 'psnr': 0.10, 'ssim': 0.20, 'color': 0.10}

    def adjust_weights(self, current_weights, current_metrics):
        self.update_history(current_metrics)
        trends, oscillations = self.analyze_trends()
        new_weights = current_weights.copy()
        grad_ratio = current_metrics.get('grad_ratio', 1.0)
        
        # Hierarchy of Interventions: 
        # 1. Emergency Reconstruction (Highest Priority)
        # 2. Adversarial Stability (Oscillation/D-Dominance)
        # 3. Targeted Heuristics (Structure/Color/Perception)
        # 4. Learning Rate Decay (Lowest Priority)

        if self.check_catastrophic(current_metrics):
            self.trigger_memory['catastrophic'] += 1
            new_weights['l1'] = min(current_weights.get('l1', 1.0) * 3.0, self.weight_caps['max_l1'])
            new_weights['vgg'] = self.weight_caps['min_vgg']; new_weights['gan'] = self.weight_caps['min_gan']
            return new_weights, 0.4, "Emergency"

        # Stability Checks
        is_oscillating = oscillations.get('lpips', 0) > 0.6
        is_d_dominant = grad_ratio > 10.0
        
        if is_oscillating or is_d_dominant:
            policy = "Oscillation" if is_oscillating else "D-Dominance"
            self.trigger_memory[policy.lower()] += 1
            new_weights['gan'] = max(new_weights['gan'] * 0.7, self.weight_caps['min_gan'])
            return new_weights, 0.85, policy

        # Heuristic Diagnostics (Mutually Exclusive for stability)
        if (trends.get('psnr') == 'diverging' and trends.get('ssim') == 'diverging'):
            new_weights['l1'] = min(new_weights['l1'] * 1.5, self.weight_caps['max_l1'])
            new_weights['gan'] = max(new_weights['gan'] * 0.6, self.weight_caps['min_gan'])
            self.trigger_memory['psnr'] += 1
            return new_weights, 1.0, "Structure"

        elif trends.get('color_diff') == 'diverging':
            new_weights['l1'] = min(new_weights['l1'] * 1.3, self.weight_caps['max_l1'])
            new_weights['vgg'] = max(new_weights['vgg'] * 0.8, self.weight_caps['min_vgg'])
            self.trigger_memory['color_diff'] += 1
            return new_weights, 1.0, "Color"

        elif trends.get('lpips') == 'diverging':
            new_weights['vgg'] = min(new_weights['vgg'] * 1.15, self.weight_caps['max_vgg'])
            new_weights['gan'] = min(new_weights['gan'] * 1.1, self.weight_caps['max_gan'])
            self.trigger_memory['lpips'] += 1
            return new_weights, 1.0, "Perception"

        if all(t == 'plateau' for t in trends.values() if t != 'gathering'):
            return new_weights, 0.85, "Plateau"

        return new_weights, 1.0, "None"

class AdaptiveFineTuneCallback(Callback):
    def __init__(self, **kwargs):
        super().__init__()
        self.tuner = AdaptiveFinetune(window_size=kwargs.get('window_size', 10))
        self.mapping = {'l1': 'alfa_color', 'vgg': 'alfa_perceptual', 'gan': 'alfa_adv'}
        self.monitor = kwargs.get('monitor', 'val_CompositeScore')
        self._best_score = None 
        self.best_individual = {} # Pareto frontier tracking
        
        self.cooldown_epochs = kwargs.get('cooldown_epochs', 5)
        self.last_trigger_epoch = -self.cooldown_epochs
        self.consecutive_failure_limit = kwargs.get('patience', 3)
        self.failure_counter = 0
        
        # Discriminator Hysteresis
        self.d_freeze_duration = 0
        self.d_lr_multiplier = 1.0

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking: return
        current_epoch = trainer.current_epoch
        m = trainer.callback_metrics
        
        # 1. Collect and log Pareto frontier metrics
        val_metrics = {
            'psnr': float(m.get('val_PSNR', 0.0)),
            'ssim': float(m.get('val_SSIM', 0.0)),
            'lpips': float(m.get('val_LPIPS', 1.0)),
            'color_diff': float(m.get('val_ColorDiff', 1.0)),
            'hfen': float(m.get('val_HFEN', 1.0)),
            'grad_ratio': float(m.get('grad_ratio', 1.0)),
            'ema_gap': float(m.get('val_EMA_Gap', 0.0))
        }
        
        pareto_improvement = False
        for k in ['psnr', 'ssim', 'lpips', 'hfen']:
            v = val_metrics[k]
            is_min = k in ['lpips', 'hfen']
            if k not in self.best_individual:
                self.best_individual[k] = v
            else:
                if (is_min and v < self.best_individual[k]) or (not is_min and v > self.best_individual[k]):
                    self.best_individual[k] = v
                    pareto_improvement = True
        
        if pareto_improvement:
            pl_module.log("pareto_hit", 1.0, on_epoch=True)
            logger.info(f"AdaptiveFinetune: Pareto Frontier updated for {k}.")

        # 2. Dynamic Composite Score
        weights = self.tuner.get_dynamic_composite_weights(val_metrics['psnr'])
        psnr_score = max(0.0, (40.0 - val_metrics['psnr']) / 40.0)
        ssim_score = max(0.0, 1.0 - val_metrics['ssim'])
        
        composite_score = (
            weights['lpips'] * val_metrics['lpips'] +
            weights['psnr']  * psnr_score * 10.0 +
            weights['ssim']  * ssim_score +
            weights['color'] * val_metrics['color_diff']
        )
        pl_module.log("val_CompositeScore", composite_score, on_epoch=True, sync_dist=True)
        
        # Log controller state to WandB
        for k, v in self.tuner.trigger_memory.items():
            pl_module.log(f"controller/trigger_{k}", float(v), on_epoch=True)
        
        if self._best_score is None or composite_score < self._best_score:
            self._best_score = composite_score; self.failure_counter = 0
        else: self.failure_counter += 1

        # 3. Queue & Cooldown
        if self.failure_counter < self.consecutive_failure_limit or current_epoch < self.last_trigger_epoch + self.cooldown_epochs:
            # Gradual D-LR recovery if in recovery phase
            if self.d_lr_multiplier < 1.0:
                self.d_lr_multiplier = min(1.0, self.d_lr_multiplier + 0.1)
                self._apply_d_lr(pl_module)
            return

        # 4. Extract weights & Policy Adjust
        current_weights = {
            'l1': float(getattr(pl_module, 'alfa_color', 1.0)),
            'vgg': float(getattr(pl_module, 'alfa_perceptual', 1.0)),
            'gan': float(getattr(pl_module, 'alfa_adv', 0.1))
        }
        new_weights, lr_multiplier, policy = self.tuner.adjust_weights(current_weights, val_metrics)
        
        if policy != "None":
            self.last_trigger_epoch = current_epoch; self.failure_counter = 0
            pl_module.log("controller/active_policy", 1.0 if policy != "None" else 0.0, on_epoch=True)
            
            for k, v in new_weights.items():
                attr = self.mapping.get(k)
                if attr and hasattr(pl_module, attr):
                    setattr(pl_module, attr, v)
                    if hasattr(pl_module, 'hparams') and attr in pl_module.hparams:
                        pl_module.hparams[attr] = v
            
            if lr_multiplier != 1.0:
                for opt in pl_module.optimizers() if isinstance(pl_module.optimizers(), list) else [pl_module.optimizers()]:
                    actual_opt = getattr(opt, 'optimizer', opt)
                    for pg in actual_opt.param_groups:
                        pg['lr'] = max(pg['lr'] * lr_multiplier, 1e-6)
                logger.info(f"AdaptiveFinetune [{policy}]: Applied global LR multiplier: {lr_multiplier}")

            if policy == "D-Dominance":
                self.d_lr_multiplier = 0.5
                self._apply_d_lr(pl_module)
                logger.info("AdaptiveFinetune: Discriminator entering Hysteresis Recovery.")


    def _apply_d_lr(self, pl_module):
        """Applies hysteresis-aware LR to the discriminator optimizer."""
        optimizers = pl_module.optimizers()
        if isinstance(optimizers, list) and len(optimizers) > 1:
            # Assumes index 1 is Discriminator per configure_optimizers
            opt_d = optimizers[1]
            actual_opt = getattr(opt_d, 'optimizer', opt_d)
            # We base the D-LR on the base generator LR for stability
            base_lr = pl_module.lr
            for pg in actual_opt.param_groups:
                pg['lr'] = base_lr * self.d_lr_multiplier

    def state_dict(self) -> dict:
        return {
            'history': {k: list(v) for k, v in self.tuner.history.items()},
            'trigger_memory': self.tuner.trigger_memory,
            'best_score': self._best_score,
            'last_trigger_epoch': self.last_trigger_epoch,
            'failure_counter': self.failure_counter,
            'best_individual': self.best_individual,
            'd_lr_multiplier': self.d_lr_multiplier
        }

    def load_state_dict(self, state_dict: dict) -> None:
        history_data = state_dict.get('history', {})
        for k, v in history_data.items():
            if k in self.tuner.history:
                self.tuner.history[k].clear(); self.tuner.history[k].extend(v)
        self.tuner.trigger_memory = state_dict.get('trigger_memory', self.tuner.trigger_memory)
        self._best_score = state_dict.get('best_score', None)
        self.last_trigger_epoch = state_dict.get('last_trigger_epoch', 0)
        self.failure_counter = state_dict.get('failure_counter', 0)
        self.best_individual = state_dict.get('best_individual', {})
        self.d_lr_multiplier = state_dict.get('d_lr_multiplier', 1.0)