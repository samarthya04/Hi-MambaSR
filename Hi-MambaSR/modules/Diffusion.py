"""
Diffusion Module for Hi-MambaSR.

This module implements the forward and reverse diffusion processes for latent
denoising, supporting both DDPM (stochastic) and DDIM (deterministic) sampling
strategies with optimized coefficient caching for efficient inference.

Schedule types:
- 'cosine': Improved DDPM cosine schedule (Nichol & Dhariwal, 2021)
- 'linear': Standard linear β schedule
- 'edm': EDM sigma-space schedule (Karras et al., 2022) — optimal for SR tasks
"""

import math
from typing import Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

class Diffusion:
    """
    Hi-MambaSR Diffusion Engine.

    Implements a robust Latent Diffusion process with support for both 
    stochastic (DDPM) and deterministic (DDIM) reverse-time trajectories.
    Optimized for latent manifold denoising in 4x Super-Resolution tasks.

    Now supports EDM-style sigma-space scheduling (Karras et al., 2022) which
    provides improved noise level distribution and training stability for SR.

    Attributes
    ----------
    timesteps : int
        Total diffusion steps for the forward/reverse process.
    beta_type : str
        Noise schedule geometry ('cosine', 'linear', or 'edm').
    posterior_type : str
        Inference sampling strategy ('ddpm' or 'ddim').
    """

    def __init__(
        self,
        timesteps: int = 1000,
        beta_type: Literal["cosine", "linear", "edm"] = "cosine",
        posterior_type: Literal["ddpm", "ddim"] = "ddpm",

        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = 7.0,           
        sigma_data: float = 0.5,    
    ):
        self.beta_type = beta_type
        self.posterior_type = posterior_type
        self.train_timesteps = timesteps

        self._sigma_min = sigma_min
        self._sigma_max = sigma_max
        self._rho = rho
        self._sigma_data = sigma_data
        self._is_edm = (beta_type == "edm")

        if self._is_edm:

            self._edm_sigmas = self._sigma_schedule_edm(self.train_timesteps)
            self.train_betas, self.train_alphas, self.train_alphas_cumprod = \
                self._sigmas_to_alpha_bar(self._edm_sigmas)
        elif self.beta_type == "cosine":
            self.train_betas = self._beta_schedule_cosine(self.train_timesteps)
            self.train_alphas = 1.0 - self.train_betas
            self.train_alphas_cumprod = np.cumprod(self.train_alphas)
        else:
            self.train_betas = self._beta_schedule_linear(self.train_timesteps)
            self.train_alphas = 1.0 - self.train_betas
            self.train_alphas_cumprod = np.cumprod(self.train_alphas)

        self.set_timesteps(timesteps)

    def _sigma_schedule_edm(self, num_steps: int) -> np.ndarray:
        """EDM sigma schedule (Karras et al., 2022, Eq. 5).

        Generates a geometrically-spaced sequence of noise levels in sigma
        space, with curvature controlled by rho. The resulting distribution
        concentrates more steps at lower noise levels where detail refinement
        matters most for super-resolution.

        Ordered sigma_min → sigma_max to match DDPM convention:
        - t=0 → sigma_min → alpha_bar ≈ 1.0 (clean)
        - t=T-1 → sigma_max → alpha_bar ≈ 0.0 (noisy)

        Args:
            num_steps: Number of discrete timesteps.

        Returns:
            Array of sigma values from sigma_min to sigma_max (increasing noise).
        """
        rho_inv = 1.0 / self._rho
        steps = np.arange(num_steps, dtype=np.float64) / max(num_steps - 1, 1)
        sigmas = (
            self._sigma_min ** rho_inv +
            steps * (self._sigma_max ** rho_inv - self._sigma_min ** rho_inv)
        ) ** self._rho
        return sigmas

    @staticmethod
    def _sigmas_to_alpha_bar(sigmas: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert EDM sigma schedule to α_bar for compatibility with DDPM/DDIM.

        Uses the relationship: α_bar = 1 / (1 + σ²), which comes from the
        correspondence between the variance-exploding (VE) and variance-
        preserving (VP) formulations.

        Args:
            sigmas: EDM sigma schedule array.

        Returns:
            Tuple of (betas, alphas, alpha_bars) numpy arrays.
        """
        alpha_bars = 1.0 / (1.0 + sigmas ** 2)

        alpha_bars = np.clip(alpha_bars, 1e-8, 1.0 - 1e-8)

        alpha_bar_prev = np.append(1.0, alpha_bars[:-1])
        alphas = alpha_bars / alpha_bar_prev
        alphas = np.clip(alphas, 1e-8, 1.0)
        betas = 1.0 - alphas
        betas = np.clip(betas, 0.0, 0.999)

        return betas, alphas, alpha_bars

    def get_edm_preconditioning(self, sigma: torch.Tensor) -> dict:
        """Compute EDM preconditioning coefficients (Karras et al., 2022, Table 1).

        These coefficients scale the UNet input, output, and skip connection
        to ensure the network operates in a well-conditioned regime regardless
        of the noise level.

        Args:
            sigma: Noise level tensor of shape (B,) or (B, 1, 1, 1).

        Returns:
            Dict with keys 'c_skip', 'c_out', 'c_in', 'c_noise'.
        """
        s = self._sigma_data
        sigma_sq = sigma ** 2
        s_sq = s ** 2

        c_skip = s_sq / (sigma_sq + s_sq)
        c_out = sigma * s / torch.sqrt(sigma_sq + s_sq)
        c_in = 1.0 / torch.sqrt(sigma_sq + s_sq)
        c_noise = 0.25 * torch.log(sigma + 1e-8)  

        if sigma.dim() == 1:
            c_skip = c_skip.view(-1, 1, 1, 1)
            c_out = c_out.view(-1, 1, 1, 1)
            c_in = c_in.view(-1, 1, 1, 1)

        return {'c_skip': c_skip, 'c_out': c_out, 'c_in': c_in, 'c_noise': c_noise}

    def timestep_to_sigma(self, t: torch.Tensor) -> torch.Tensor:
        """Convert discrete timestep indices to EDM sigma values.

        Args:
            t: Integer timestep tensor of shape (B,).

        Returns:
            Sigma values of shape (B,).
        """
        if not self._is_edm:

            self._ensure_device_cache(t.device)
            ab = self._alpha_bars_device[t]
            return torch.sqrt((1.0 - ab) / ab)

        self._ensure_device_cache(t.device)
        return self._edm_sigmas_device[t]

    def set_timesteps(self, timesteps: int) -> None:
        """
        Updates the schedule parameters for the specified timestep resolution.
        Properly subsamples the continuous DDIM schedule from the base training 
        schedule to prevent alpha_bar mismatch during fast inference.
        """
        self.timesteps = timesteps

        if timesteps == self.train_timesteps:
            self.alpha_bar = self.train_alphas_cumprod.copy()
            self.beta = self.train_betas.copy()
            self.alpha_bar_prev = np.append(1.0, self.alpha_bar[:-1])
        else:

            step_ratio = self.train_timesteps // self.timesteps
            seq = (np.arange(1, self.timesteps + 1) * step_ratio) - 1

            self.alpha_bar = self.train_alphas_cumprod[seq]

            self.alpha_bar_prev = np.append(1.0, self.train_alphas_cumprod[seq[:-1]])

            self.beta = 1.0 - (self.alpha_bar / self.alpha_bar_prev)
            self.beta = np.clip(self.beta, 0.0, 0.999)

            self.seq_torch = torch.from_numpy(seq).long()

        if timesteps == self.train_timesteps:

            self.seq_torch = torch.arange(self.train_timesteps).long()

        self.alpha = 1.0 - self.beta

        self.sqrt_alpha_bar = np.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = np.sqrt(1.0 - self.alpha_bar)

        self.alpha_bars_torch = torch.from_numpy(self.alpha_bar).float()
        self._sqrt_ab_torch = torch.from_numpy(self.sqrt_alpha_bar).float()
        self._sqrt_om_ab_torch = torch.from_numpy(self.sqrt_one_minus_alpha_bar).float()

        if self._is_edm:
            if timesteps == self.train_timesteps:
                self._current_sigmas = self._edm_sigmas.copy()
            else:
                self._current_sigmas = self._sigma_schedule_edm(timesteps)
            self._edm_sigmas_torch = torch.from_numpy(self._current_sigmas).float()

        self._cached_device = None

    def _ensure_device_cache(self, device: torch.device) -> None:
        """Move pre-computed schedule tensors to the target device once."""
        if self._cached_device != device:
            self._sqrt_ab_device = self._sqrt_ab_torch.to(device)
            self._sqrt_om_ab_device = self._sqrt_om_ab_torch.to(device)
            self._alpha_bars_device = self.alpha_bars_torch.to(device)
            if self._is_edm:
                self._edm_sigmas_device = self._edm_sigmas_torch.to(device)
            self._cached_device = device

    def forward(
        self, x_0: torch.Tensor, t: torch.Tensor, epsilon: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward Diffusion (Noise Injection).
        Projects the ground-truth latent x_0 onto the manifold at timestep t.
        """
        if epsilon is None:
            epsilon = torch.randn_like(x_0)

        self._ensure_device_cache(x_0.device)
        sqrt_ab = self._extract_cached(self._sqrt_ab_device, t, x_0.shape)
        sqrt_om_ab = self._extract_cached(self._sqrt_om_ab_device, t, x_0.shape)

        return sqrt_ab * x_0 + sqrt_om_ab * epsilon

    def posterior(
        self, x_t: torch.Tensor, x_0: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Stochastic Reverse Posterior (DDPM).
        Estimates x_{t-1} using the Markovian assumption and Predicted x_0.
        """

        coef_x0 = self._extract(
            (np.sqrt(self.alpha_bar_prev) * self.beta) / (1.0 - self.alpha_bar), t, x_t.shape
        )
        coef_xt = self._extract(
            (np.sqrt(self.alpha) * (1.0 - self.alpha_bar_prev)) / (1.0 - self.alpha_bar), t, x_t.shape
        )

        var = self._extract(
            np.sqrt((1.0 - self.alpha_bar_prev) / (1.0 - self.alpha_bar) * self.beta), t, x_t.shape
        )

        noise = torch.randn_like(x_t) if (t > 0).any() else 0
        return coef_x0 * x_0 + coef_xt * x_t + var * noise

    def ddim_posterior(
        self, x_t: torch.Tensor, x_0: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Deterministic Reverse Posterior (DDIM).
        Solves the probability flow ODE for accelerated inference.
        """
        coef_xt = self._extract(
            np.sqrt((1.0 - self.alpha_bar_prev) / (1.0 - self.alpha_bar)), t, x_t.shape
        )
        coef_x0 = self._extract(
            np.sqrt(self.alpha_bar_prev) - np.sqrt(
                self.alpha_bar * (1.0 - self.alpha_bar_prev) / (1.0 - self.alpha_bar)
            ), t, x_t.shape
        )
        return coef_xt * x_t + coef_x0 * x_0

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        lr_latent: torch.Tensor,
        sample_size: Tuple[int, int, int, int],
    ) -> torch.Tensor:
        """
        High-Fidelity Latent Sampling Loop.

        Iteratively reconstructs the high-resolution latent manifold using the 
        Hi-MambaSR backbone as the denoising score estimator.
        """
        device = next(model.parameters()).device
        x_t = torch.randn(sample_size, device=device)

        ab_cache = self.alpha_bars_torch.to(device)

        for i in reversed(range(self.timesteps)):
            t = torch.full((sample_size[0],), i, device=device, dtype=torch.long)

            if i == self.timesteps - 1:
                self._seq_device = self.seq_torch.to(device)

            pred_x_0 = model(lr_latent, x_t, self._seq_device[t])

            if i > 0:
                if self.posterior_type == "ddim":
                    x_t = self.ddim_posterior(x_t, pred_x_0, t)
                else:
                    x_t = self.posterior(x_t, pred_x_0, t)
            else:
                x_t = pred_x_0
        return x_t.detach()

    def _extract_cached(self, factors_tensor: torch.Tensor, t: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        """Extracts schedule factors from pre-cached GPU tensors (zero-allocation)."""
        out = factors_tensor[t]
        return out.view(t.shape[0], *((1,) * (len(shape) - 1)))

    def _extract(self, factors: np.ndarray, t: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        """Legacy: Extracts schedule factors for a batch of timesteps (used by sampling loop)."""
        out = torch.from_numpy(factors).to(t.device)[t].float()
        return out.view(t.shape[0], *((1,) * (len(shape) - 1)))

    def _beta_schedule_linear(self, timesteps: int) -> np.ndarray:
        """Linear schedule (Standard for pixel-space models)."""
        scale = 1000 / timesteps
        return np.linspace(scale * 0.0001, scale * 0.02, timesteps, dtype=np.float64)

    def _beta_schedule_cosine(self, timesteps: int, s: float = 0.008) -> np.ndarray:
        """
        Cosine schedule (Proposed in 'Improved DDPM'). 
        Prevents abrupt information loss at the end of the diffusion chain.
        """
        steps = timesteps + 1
        x = np.linspace(0, timesteps, steps)
        alphas_cumprod = np.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return np.clip(betas, a_min=0, a_max=0.999)

    def set_posterior_type(self, p_type: Literal["ddpm", "ddim"]) -> None:
        self.posterior_type = p_type