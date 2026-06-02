import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import os
import wandb
import time
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/training environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

class HiMambaSR(pl.LightningModule):
    """
    Hi-MambaSR: Hierarchical State-Space Refinement for Latent Diffusion Super-Resolution.
    
    This architecture integrates Selective State-Space Models (SSMs) into a latent 
    diffusion framework to resolve the quadratic complexity of global attention 
    in high-resolution synthesis. The model leverages:
    - Mamba2 (SSD) for linear-time global contextual modeling.
    - 4-directional spatial scanning to maintain 2D spatial locality.
    - Relativistic Patch-GAN supervision for high-frequency perceptual fidelity.
    - FFT-domain focal loss for magnitude-aware frequency reconstruction.
    
    The framework is explicitly optimized for deployment on hardware with 
    constrained memory profiles (e.g., 6 GB VRAM).
    """

    def __init__(
        self,
        ae: nn.Module,
        discriminator: nn.Module,
        unet: nn.Module,
        diffusion: nn.Module,
        learning_rate: float = 1e-4,
        alfa_perceptual: float = 2e-2,
        alfa_adv: float = 5e-3,
        alfa_color: float = 0.1,
        alfa_edge: float = 0.05,
        alfa_lat_reg: float = 5e-4,
        alfa_fft: float = 0.05,
        ema_decay: float = 0.999,
        validation_timesteps: int = 50,
        validation_posterior_type: str = "ddim",
        use_self_ensemble: bool = True,
        accumulate_grad_batches: int = 16,
        gradient_clip_val: float = 1.0,
        validation_save_dir: str = "outputs/validations",
        scale: int = 4,
        vgg_loss: nn.Module | None = None,
        optimizer_8bit: bool = False,
        r1_gamma: float = 10.0,
        d_train_ratio: int = 2,
        r1_interval: int = 16,
        # Phased loss warm-up schedule (epoch ranges)
        loss_warmup_start: int = 30,     # Epoch to begin ramping perceptual/adversarial
        loss_warmup_end: int = 80,       # Epoch at which full loss weights are active
    ) -> None:
        super(HiMambaSR, self).__init__()
        self.save_hyperparameters(ignore=["ae", "discriminator", "unet", "diffusion", "vgg_loss"])
        
        self.ae = ae
        self.discriminator = discriminator
        self.generator = unet
        self.diffusion = diffusion
        self.vgg_loss = vgg_loss

        # Spatial-domain L1 objective to bound pixel-level distortion. 
        # Empirically demonstrated to yield sharper edge preservation compared to L2 (MSE) formulations in SISR.
        self.content_loss = nn.L1Loss()
        self.adversarial_loss = nn.BCEWithLogitsLoss()
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
        
        # Freeze perceptual backbone parameters to ensure deterministic metric evaluation.
        for param in self.lpips.parameters():
            param.requires_grad = False

        self.lr = learning_rate
        self.alfa_adv = alfa_adv
        self.alfa_perceptual = alfa_perceptual
        self.alfa_color = alfa_color
        self.alfa_edge = alfa_edge
        self.alfa_lat_reg = alfa_lat_reg
        self.alfa_fft = alfa_fft
        self.betas = (0.9, 0.999)
        self._optimizer_8bit = optimizer_8bit
        self.ema_decay = ema_decay
        self._validation_timesteps = validation_timesteps
        self._validation_posterior_type = validation_posterior_type
        self._use_self_ensemble = use_self_ensemble
        self.accumulate_grad_batches = accumulate_grad_batches
        self._gradient_clip_val = gradient_clip_val
        self._validation_save_dir = validation_save_dir
        self._scale = scale
        self._r1_gamma = r1_gamma
        self._d_train_ratio = d_train_ratio
        self._r1_interval = r1_interval
        self._d_update_count = 0

        # Freeze the pre-trained Variational Autoencoder (VAE) to preserve latent manifold.
        for param in self.ae.parameters():
            param.requires_grad = False

        self.automatic_optimization = False
        self.test_step_outputs = []
        
        # Memory Bounded Execution: Enable latent slicing and spatial tiling to circumvent 
        # quadratic memory scaling during extreme high-resolution decoding.
        self.ae.enable_slicing()
        self.ae.enable_tiling()
        
        # Host-Device Memory Orchestration: The Exponential Moving Average (EMA) generator 
        # is systematically offloaded to CPU memory during active training phases. 
        # This architectural decision strictly bounds GPU memory overhead, facilitating 
        # batch-level gradient accumulation on constrained hardware profiles.
        self.ema_generator = copy.deepcopy(self.generator).cpu()
        self.ema_generator.eval()
        for p in self.ema_generator.parameters():
            p.requires_grad = False
        
        self.ema_weight = 0.99
        self.ema_mean = 0.5
        self.s = 0
        
        # Phased loss warm-up: store target weights and schedule
        self._target_alfa_perceptual = alfa_perceptual
        self._target_alfa_adv = alfa_adv
        self._target_alfa_edge = alfa_edge
        self._target_alfa_lat_reg = alfa_lat_reg
        self._loss_warmup_start = loss_warmup_start
        self._loss_warmup_end = loss_warmup_end

        self._register_sobel_kernels()
        self._register_fft_buffers()
        self._register_hfen_kernels()

    def _register_hfen_kernels(self):
        """Pre-compute Laplacian of Gaussian (LoG) for HFEN metric."""
        # Standard LoG kernel (5x5, sigma=1.5)
        kernel = torch.tensor([
            [0, 0, 1, 0, 0],
            [0, 1, 2, 1, 0],
            [1, 2, -16, 2, 1],
            [0, 1, 2, 1, 0],
            [0, 0, 1, 0, 0]
        ], dtype=torch.float32).view(1, 1, 5, 5)
        self.register_buffer('log_kernel', kernel)

    def _register_fft_buffers(self):
        """Pre-compute frequency distance maps to avoid re-allocation overhead."""
        # rfft2 output shape for spatial (H, W) is (H, W//2+1)
        # Standard latent: 32×32 → rfft2 → 32×17
        h, w_rfft = 32, 32 // 2 + 1
        freq_dist = self._build_freq_dist(h, w_rfft)
        self.register_buffer('fft_freq_dist', freq_dist, persistent=False)

    @staticmethod
    def _build_freq_dist(H: int, W: int) -> torch.Tensor:
        """Build a 2D frequency distance map of shape (H, W)."""
        freq_y = torch.arange(H, dtype=torch.float32).view(-1, 1)
        freq_x = torch.arange(W, dtype=torch.float32).view(1, -1)
        return torch.sqrt(freq_y ** 2 + freq_x ** 2) + 1.0

    def _epoch_end_cleanup(self) -> None:
        """Execute garbage collection to reclaim Python-level memory."""
        import gc
        gc.collect()
        # NOTE: Intentionally NOT calling torch.cuda.empty_cache() here.
        # The CUDA allocator's internal block caching is more efficient than
        # forcing it to release and re-acquire memory from the OS every epoch.

    def on_train_start(self) -> None:
        """Handle Lightning state restoration by moving EMA back to host memory."""
        if self.ema_generator is not None and next(self.ema_generator.parameters()).is_cuda:
            self.ema_generator.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Clean optimizer states during precision/quantization transitions."""
        if self._optimizer_8bit and 'optimizer_states' in checkpoint:
            for opt_state in checkpoint['optimizer_states']:
                if 'state' in opt_state:
                    for param_id, state in opt_state['state'].items():
                        if 'exp_avg' in state or 'exp_avg_sq' in state:
                            opt_state['state'] = {}
                            print("[Checkpoint] Purged AdamW states for 8-bit optimizer transition.")
                            break

    def _register_sobel_kernels(self):
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_kx', kx)
        self.register_buffer('sobel_ky', ky)

    def normalize_for_lpips(self, x: torch.Tensor) -> torch.Tensor:
        """Map [-1, 1] input to [0, 1] perceptual evaluation domain."""
        return torch.clamp((x.float() + 1.0) / 2.0, 0, 1)

    def _move_ema_generator(self, device: torch.device | str) -> None:
        if self.ema_generator is not None:
            self.ema_generator = self.ema_generator.to(device)

    def on_train_epoch_start(self) -> None:
        """Ensure the diffusion schedule is reset to full training resolution."""
        # Critical for publication-grade convergence: prevent validation's 
        # subsampled 25-step schedule from leaking into the 1000-step training loop.
        # Sync the diffusion engine with the actual training timesteps from config
        self.diffusion.set_timesteps(self.diffusion.train_timesteps)
        self.diffusion.set_posterior_type("ddpm")

    @staticmethod
    def _crop_to_size(img: torch.Tensor, size_hw: tuple[int, int]) -> torch.Tensor:
        h, w = size_hw
        return img[..., :h, :w]

    def on_validation_epoch_start(self) -> None:
        """Prepare EMA generator for high-fidelity validation sampling."""
        self._move_ema_generator(self.device)
        self.diffusion.set_timesteps(self._validation_timesteps)
        self.diffusion.set_posterior_type(self._validation_posterior_type)

    def on_validation_epoch_end(self) -> None:
        """Offload EMA to host memory to maximize training VRAM efficiency."""
        self._move_ema_generator("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_test_epoch_start(self) -> None:
        self._move_ema_generator(self.device)

    def on_test_epoch_end(self) -> None:
        if not self.test_step_outputs:
            self._move_ema_generator("cpu")
            return

        avg_res = {k: np.mean([x[k] for x in self.test_step_outputs]) for k in self.test_step_outputs[0].keys()}
        self.log_dict(avg_res, on_epoch=True, prog_bar=True)
        self.test_step_outputs.clear()
        self._move_ema_generator("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        total_params = sum(p.numel() for p in self.generator.parameters())
        trainable_params = sum(p.numel() for p in self.generator.parameters() if p.requires_grad)
        print(f"\n{'='*60}")
        print(f"Hi-MambaSR v2 Model Complexity Report")
        print(f"{'='*60}")
        print(f"Generator Parameters: {total_params / 1e6:.2f}M")
        print(f"Trainable Parameters: {trainable_params / 1e6:.2f}M")
        print(f"Discriminator Parameters: {sum(p.numel() for p in self.discriminator.parameters()) / 1e6:.2f}M")
        print(f"{'='*60}\n")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Inference loop: Encode -> Refine -> Decode (uses EMA weights if available)."""
        gen = self.ema_generator if (self.ema_generator is not None and not self.training) else self.generator

        with torch.no_grad():
            posterior = self.ae.encode(x).latent_dist
            x_lat = posterior.mode() * self.ae.config.scaling_factor

        target_shape = (x_lat.shape[0], x_lat.shape[1], x_lat.shape[2] * self._scale, x_lat.shape[3] * self._scale)
        x_gen = self.diffusion.sample(gen, x_lat, target_shape)

        with torch.no_grad():
            x_out = self.ae.decode(x_gen.to(torch.float32) / self.ae.config.scaling_factor).sample.to(x_lat.dtype)
            
        # Note: The generator synthesizes the complete HR latent space representation.
        # Direct pixel-space residual addition (commonly used in CNN SR models) is omitted 
        # here to prevent exposure saturation and out-of-distribution manifold shifts during decoding.
        return x_out

    def micro_batch_decode(self, latent_tensor: torch.Tensor, micro_batch_size: int = 1) -> torch.Tensor:
        """Sequential decoding to limit peak VRAM on 6GB GPUs."""
        scale = self.ae.config.scaling_factor
        decoded_chunks = []
        for i in range(0, latent_tensor.shape[0], micro_batch_size):
            chunk = latent_tensor[i : i + micro_batch_size]
            decoded = self.ae.decode(chunk.to(torch.float32) / scale).sample.to(latent_tensor.dtype)
            decoded_chunks.append(decoded)
        # return concatenated tensor
        out = torch.cat(decoded_chunks, dim=0)
        return out

    def calculate_edge_loss(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        def get_gradients(x):
            x_padded = F.pad(x, (1, 1, 1, 1), mode='reflect')
            c = x.size(1)
            gx = F.conv2d(x_padded, self.sobel_kx.repeat(c, 1, 1, 1), groups=c)
            gy = F.conv2d(x_padded, self.sobel_ky.repeat(c, 1, 1, 1), groups=c)
            return torch.sqrt(gx**2 + gy**2 + 1e-8)
        with torch.no_grad():
            hr_grads = get_gradients(hr)
        return F.l1_loss(get_gradients(sr), hr_grads)
    def calculate_hfen(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        """High-Frequency Error Norm (HFEN) using Laplacian of Gaussian."""
        def apply_log(x):
            x_y = 16./255. + (65.481/255. * x[:, 0:1] + 128.553/255. * x[:, 1:2] + 24.966/255. * x[:, 2:3])
            padding = (self.log_kernel.shape[-1] - 1) // 2
            return F.conv2d(F.pad(x_y, (padding,)*4, mode='reflect'), self.log_kernel)
        
        with torch.no_grad():
            log_sr = apply_log(sr)
            log_hr = apply_log(hr)
            hfen = torch.norm(log_hr - log_sr, p=2) / (torch.norm(log_hr, p=2) + 1e-8)
        return hfen

    def _compute_r1_penalty(self, real_input: torch.Tensor, real_output: torch.Tensor) -> torch.Tensor:
        """R1 gradient penalty (Mescheder et al., 2018 / StyleGAN2).
        
        Penalizes the squared L2 norm of D's gradient w.r.t. real inputs.
        This prevents the discriminator from forming overly sharp decision
        boundaries, keeping it from reaching near-zero loss (mode collapse).
        
        The penalty encourages D to be a smooth function — D can still
        distinguish real from fake, but with gentler confidence, maintaining
        useful gradient flow to the generator.
        """
        # Ensure real_input requires grad for autograd.grad computation
        real_input_for_grad = real_input.detach().requires_grad_(True)
        real_pred = self.discriminator(real_input_for_grad)
        
        grad_real = torch.autograd.grad(
            outputs=real_pred.sum(),
            inputs=real_input_for_grad,
            create_graph=True,
        )[0]
        
        # Squared L2 norm of gradients, averaged over batch
        r1_penalty = grad_real.pow(2).reshape(grad_real.size(0), -1).sum(dim=1).mean()
        return r1_penalty

    def calculate_fft_loss(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        """Frequency-domain loss with pre-computed buffer optimizations."""
        sr_fft = torch.fft.rfft2(sr.float(), norm='ortho')
        hr_fft = torch.fft.rfft2(hr.detach().float(), norm='ortho')
        
        sr_mag = torch.abs(sr_fft)
        hr_mag = torch.abs(hr_fft)
        
        # Use pre-computed buffer; rebuild and cache on shape mismatch
        _, _, H, W = sr_mag.shape
        if not hasattr(self, 'fft_freq_dist') or self.fft_freq_dist.shape != (H, W):
            self.fft_freq_dist = self._build_freq_dist(H, W).to(sr.device)
        freq_weight = self.fft_freq_dist
            
        return F.l1_loss(sr_mag * freq_weight, hr_mag * freq_weight)

    def _get_loss_warmup_factor(self) -> float:
        """Smooth ramp from 0→1 over [loss_warmup_start, loss_warmup_end] epochs."""
        epoch = self.current_epoch
        if epoch < self._loss_warmup_start:
            return 0.0
        if epoch >= self._loss_warmup_end:
            return 1.0
        progress = (epoch - self._loss_warmup_start) / max(1, self._loss_warmup_end - self._loss_warmup_start)
        # Smooth cosine ramp (avoids gradient shock from linear ramp)
        return 0.5 * (1.0 - float(torch.cos(torch.tensor(progress * 3.14159))))

    def training_step(self, batch: dict, batch_idx: int):
        lr_img, hr_img = batch["lr"], batch["hr"]

        # --- Phased Loss Warm-Up ---
        # Smoothly ramp perceptual/adversarial/edge/latent-reg losses from 0 to target
        # Prevents early-training gradient shock and late-training plateau from pure L1
        warmup_f = self._get_loss_warmup_factor()
        self.alfa_perceptual = self._target_alfa_perceptual * warmup_f
        self.alfa_adv = self._target_alfa_adv * warmup_f
        self.alfa_edge = self._target_alfa_edge * warmup_f
        self.alfa_lat_reg = self._target_alfa_lat_reg * warmup_f
        
        # --- Data Augmentation (Random Flips) ---
        if torch.rand(1).item() > 0.5:
            lr_img = torch.flip(lr_img, dims=[-1])
            hr_img = torch.flip(hr_img, dims=[-1])
        if torch.rand(1).item() > 0.5:
            lr_img = torch.flip(lr_img, dims=[-2])
            hr_img = torch.flip(hr_img, dims=[-2])
        
        optimizer_g, optimizer_d = self.optimizers()
        scale = self.ae.config.scaling_factor
        
        # --- Upsample LR for Discriminator Conditioning ---
        lr_upsampled = F.interpolate(lr_img, size=hr_img.shape[2:], mode='bicubic', align_corners=False)
        
        is_accumulation_step = (batch_idx + 1) % self.accumulate_grad_batches == 0

        # 1. Feature Extraction (Latent Space)
        with torch.no_grad():
            lr_lat = self.ae.encode(lr_img).latent_dist.mode().detach() * scale
            x0_lat = self.ae.encode(hr_img).latent_dist.mode().detach() * scale

        # 2. Diffusion logic
        t = torch.randint(0, self.diffusion.timesteps, (x0_lat.shape[0],), device=self.device)
        x_t = self.diffusion.forward(x0_lat, t)
        # Use the pre-cached device tensor from Diffusion (zero-allocation)
        self.diffusion._ensure_device_cache(self.device)
        alfa_bars = self.diffusion._alpha_bars_device[t]
        
        # 3. Generator Core Pass (Pass integer timestep 't' for correct embedding)
        x_gen_0 = self.generator(lr_lat, x_t, t)

        # --- GENERATOR UPDATE ---
        self.toggle_optimizer(optimizer_g)
        
        if batch_idx % self.accumulate_grad_batches == 0:
            optimizer_g.zero_grad(set_to_none=True)
        
        l_content = self.content_loss(x_gen_0, x0_lat)
        
        # --- LATENT REGULARIZATION (Soft L1) ---
        l_lat_reg = torch.mean(torch.abs(x_gen_0))
        
        # --- FFT FREQUENCY LOSS (Latent Space) ---
        # Applied in latent space for VRAM efficiency (4-ch 32×32 vs 3-ch 512×512)
        l_fft = self.calculate_fft_loss(x_gen_0, x0_lat)
        
        # Sequential Micro-Batch Decoding
        # Transforms batched latents into RGB space sequentially to bound peak memory 
        # allocation prior to perceptual (VGG/LPIPS) feature extraction.
        sr_decoded = self.micro_batch_decode(x_gen_0)
        # The generator predicts the full HR latent (x0_lat); decoding produces the HR image.
        # Removing the skip connection addition to prevent 10dB PSNR saturation artifacts.
        sr_img = sr_decoded
        
        # --- Perceptual Loss Downsampling (6GB VRAM) ---
        sr_img_perc = F.interpolate(sr_img, size=(256, 256), mode='bilinear', align_corners=False)
        hr_img_perc = F.interpolate(hr_img, size=(256, 256), mode='bilinear', align_corners=False)
        
        l_lpips = self.lpips(self.normalize_for_lpips(sr_img_perc), self.normalize_for_lpips(hr_img_perc))
        self.lpips.reset() # Critical: Prevent internal state accumulation and memory leak
        l_vgg = self.vgg_loss(sr_img_perc, hr_img_perc) if self.vgg_loss else 0.0
        l_edge = self.calculate_edge_loss(sr_img, hr_img)
        
        # --- Color Fidelity Loss (Pixel-Space RGB L1) ---
        l_color = F.l1_loss(sr_img, hr_img)
        
        # Relativistic conditional GAN objective with LR conditioning.
        # This keeps the discriminator aligned with the paper/architecture figure:
        # candidate RGB image concatenated with the LR condition.
        with torch.no_grad():
            pred_real = self.discriminator(torch.cat([hr_img, lr_upsampled], dim=1))
        pred_fake_for_g = self.discriminator(torch.cat([sr_img, lr_upsampled], dim=1))
        l_adv = self.adversarial_loss(
            pred_fake_for_g - pred_real.mean(dim=0, keepdim=True),
            torch.ones_like(pred_fake_for_g),
        )

        g_loss = l_content \
                 + (self.alfa_perceptual * (l_lpips + l_vgg)) \
                 + (self.alfa_color * l_color) \
                 + (self.alfa_edge * l_edge) \
                 + (self.alfa_lat_reg * l_lat_reg) \
                 + (self.alfa_fft * l_fft) \
                 + (self.alfa_adv * l_adv)
        
        self.manual_backward(g_loss / self.accumulate_grad_batches)
        
        if is_accumulation_step:
            # Diagnostics: Capture total gradient norm before clipping
            g_norm = torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=1e6).detach()
            self.log("grad/g_norm", g_norm, on_step=True, prog_bar=False)
            
            self.clip_gradients(optimizer_g, gradient_clip_val=self._gradient_clip_val, gradient_clip_algorithm="norm")
            optimizer_g.step()
            
            # Update EMA weights (runs on whichever device ema_generator currently lives on)
            # Use non_blocking=True for faster GPU-to-CPU transfer (~15% throughput boost)
            if self.ema_generator is not None:
                with torch.no_grad():
                    for ema_p, raw_p in zip(
                        self.ema_generator.parameters(),
                        self.generator.parameters()
                    ):
                        # Transfer to CPU without blocking the next GPU kernel launch
                        raw_data = raw_p.data.to(ema_p.device, non_blocking=True)
                        ema_p.data.mul_(self.ema_decay).add_(raw_data, alpha=1.0 - self.ema_decay)
        
        self.untoggle_optimizer(optimizer_g)
        
        # Detach logged tensors to prevent memory leaks from graph accumulation
        self.log_dict({
            "train/g_loss": g_loss.detach(), 
            "train/l_content": l_content.detach(),
            "train/g_lpips": l_lpips.detach(),
            "train/l_color": l_color.detach(),
            "train/l_edge": l_edge.detach(),
            "train/l_fft": l_fft.detach(),
            "train/l_vgg": l_vgg.detach() if isinstance(l_vgg, torch.Tensor) else 0.0,
            "train/l_adv": l_adv.detach(),
            "train/l_lat_reg": l_lat_reg.detach(),
        }, prog_bar=True, batch_size=lr_img.shape[0])
        self.calculate_ema_noise_step(pred_fake_for_g.detach(), torch.ones_like(pred_fake_for_g))

        # --- Adversarial Optimization Phase ---
        # The discriminator undergoes gradient updates at an alternating frequency defined 
        # by `d_train_ratio`. This asymmetric update schedule prevents discriminator 
        # over-convergence and subsequent generator mode collapse, a known instability 
        # in joint diffusion-GAN training paradigms.
        d_loss = torch.tensor(0.0, device=self.device)
        if self.alfa_adv > 0 and batch_idx % self._d_train_ratio == 0:
            self.toggle_optimizer(optimizer_d)
            
            if batch_idx % (self.accumulate_grad_batches * self._d_train_ratio) == 0:
                optimizer_d.zero_grad(set_to_none=True)

            # Real/fake discrimination with relativistic averaging
            d_real_input = torch.cat([hr_img, lr_upsampled], dim=1)
            pred_real_d = self.discriminator(d_real_input)
            pred_fake_d = self.discriminator(torch.cat([sr_img.detach(), lr_upsampled], dim=1))
            d_loss_real = self.adversarial_loss(
                pred_real_d - pred_fake_d.mean(dim=0, keepdim=True),
                torch.ones_like(pred_real_d),
            )
            d_loss_fake = self.adversarial_loss(
                pred_fake_d - pred_real_d.mean(dim=0, keepdim=True),
                torch.zeros_like(pred_fake_d),
            )
            d_loss = 0.5 * (d_loss_real + d_loss_fake)
            
            # Lazy R1 Gradient Penalty (StyleGAN2) — prevents D from becoming
            # trivially perfect by penalizing gradient norm on real images.
            # "Lazy" means it only runs every r1_interval D updates for efficiency.
            r1_penalty = torch.tensor(0.0, device=self.device)
            self._d_update_count += 1
            if self._r1_gamma > 0 and self._d_update_count % self._r1_interval == 0:
                r1_penalty = self._compute_r1_penalty(d_real_input, pred_real_d)
                d_loss = d_loss + self._r1_gamma * 0.5 * r1_penalty * self._r1_interval
            
            self.manual_backward(d_loss / self.accumulate_grad_batches)
            
            d_is_accum = (batch_idx // self._d_train_ratio + 1) % self.accumulate_grad_batches == 0
            if d_is_accum or is_accumulation_step:
                # Diagnostics: Capture total gradient norm
                d_norm = torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=1e6).detach()
                self.log("grad/d_norm", d_norm, on_step=True, prog_bar=False)
                
                # Grad Ratio: Detect Adversarial Imbalance
                if 'g_norm' in locals() or hasattr(self, '_last_g_norm'):
                    current_g_norm = g_norm if 'g_norm' in locals() else self._last_g_norm
                    self.log("grad/ratio", d_norm / (current_g_norm + 1e-8), on_step=True, on_epoch=True)
                self._last_d_norm = d_norm
                
                self.clip_gradients(optimizer_d, gradient_clip_val=self._gradient_clip_val, gradient_clip_algorithm="norm")
                optimizer_d.step()
            self.untoggle_optimizer(optimizer_d)
            if 'g_norm' in locals(): self._last_g_norm = g_norm
            
            if r1_penalty.item() > 0:
                self.log("train/r1_penalty", r1_penalty.detach(), prog_bar=False, batch_size=lr_img.shape[0])
        
        self.log("train/d_loss", d_loss.detach(), prog_bar=True, batch_size=lr_img.shape[0])

        # NOTE: Removed torch.cuda.empty_cache() — it forces the CUDA allocator to
        # release ALL cached memory, causing expensive re-allocation on the next step.
        # This was a primary cause of the it/s degradation. The allocator's internal
        # caching is more efficient than manual clearing.

    def calculate_ema_noise_step(self, pred: torch.Tensor, y: torch.Tensor) -> None:
        acc = ((torch.sigmoid(pred) > 0.5).float() == y).float().mean().item()
        self.ema_mean = acc * (1 - self.ema_weight) + self.ema_mean * self.ema_weight
        self.s = int(np.clip((self.ema_mean - 0.5) * 2 * self.diffusion.timesteps, 0, self.diffusion.timesteps - 1))
        # Log step-wise; avoid on_epoch=True here to prevent unnecessary list accumulation
        self.log_dict({"train/ema_s": self.s, "train/ema_acc": acc}, on_step=True, on_epoch=False, batch_size=pred.shape[0])

    def configure_optimizers(self):
        gen_params = list(self.generator.parameters())
        
        if self._optimizer_8bit:
            import bitsandbytes as bnb
            opt_g = bnb.optim.AdamW8bit(gen_params, lr=self.lr, betas=self.betas, weight_decay=1e-4)
            # D gets equal LR — it needs to keep pace with G to provide useful gradients
            opt_d = bnb.optim.AdamW8bit(self.discriminator.parameters(), lr=self.lr, betas=self.betas, weight_decay=1e-4)
            print("[Optimizer] Using bitsandbytes AdamW8bit (~75% optimizer state memory savings)")
        else:
            opt_g = torch.optim.AdamW(gen_params, lr=self.lr, betas=self.betas, weight_decay=1e-4)
            opt_d = torch.optim.AdamW(self.discriminator.parameters(), lr=self.lr, betas=self.betas, weight_decay=1e-4)
        
        t_max = self.trainer.max_epochs 
        warmup_epochs = max(1, t_max // 25)  # ~20 epochs warmup for 500 total
        
        warmup_g = torch.optim.lr_scheduler.LinearLR(opt_g, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
        cosine_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=t_max - warmup_epochs, eta_min=1e-7)
        sch_g = torch.optim.lr_scheduler.SequentialLR(opt_g, schedulers=[warmup_g, cosine_g], milestones=[warmup_epochs])

        warmup_d = torch.optim.lr_scheduler.LinearLR(opt_d, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
        cosine_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=t_max - warmup_epochs, eta_min=1e-7)
        sch_d = torch.optim.lr_scheduler.SequentialLR(opt_d, schedulers=[warmup_d, cosine_d], milestones=[warmup_epochs])

        return [opt_g, opt_d], [sch_g, sch_d]

    def on_train_epoch_end(self):
        """LR scheduler step + periodic memory cleanup."""
        sch_g, sch_d = self.lr_schedulers()
        self.log("lr/gen", sch_g.get_last_lr()[0], on_epoch=True, prog_bar=True)
        self.log("lr/disc", sch_d.get_last_lr()[0], on_epoch=True, prog_bar=True)
        sch_g.step()
        sch_d.step()
        # Merged from previous duplicate: periodic GC cleanup
        self._epoch_end_cleanup()

    @staticmethod
    def _rgb_to_ycbcr_y(img_np: np.ndarray) -> np.ndarray:
        """Convert RGB [0,1] numpy array (H,W,3) to Y channel. Research standard for PSNR/SSIM."""
        return 16./255. + (65.481/255. * img_np[..., 0] + 128.553/255. * img_np[..., 1] + 24.966/255. * img_np[..., 2])

    @staticmethod
    def _compute_color_diff(hr_np: np.ndarray, sr_np: np.ndarray) -> float:
        """Compute mean per-pixel color difference (simplified ΔE in RGB space)."""
        diff = hr_np.astype(np.float64) - sr_np.astype(np.float64)
        per_pixel_dist = np.sqrt(np.sum(diff ** 2, axis=-1))
        return float(np.mean(per_pixel_dist))

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        lr_img, hr_img = batch["lr"], batch["hr"]
        sr_img = self(lr_img)
        padding_info = {"lr": batch["padding_data_lr"], "hr": batch["padding_data_hr"]}

        # Y-channel metrics (research standard)
        border = self._scale
        psnr_vals, ssim_vals = [], []
        psnr_rgb_vals = []
        color_diff_vals = []
        hr_np_list, sr_np_list = [], []
        for i in range(hr_img.shape[0]):
            valid_w, valid_h = padding_info["hr"][i]
            hr_valid = self._crop_to_size(hr_img[i], (valid_h, valid_w))
            sr_valid = self._crop_to_size(sr_img[i], (valid_h, valid_w))
            hr_np = np.clip((hr_valid.cpu().numpy().transpose(1, 2, 0) + 1) / 2, 0, 1)
            sr_np = np.clip((sr_valid.float().cpu().numpy().transpose(1, 2, 0) + 1) / 2, 0, 1)
            hr_np_list.append(hr_np)
            sr_np_list.append(sr_np)

            hr_y = self._rgb_to_ycbcr_y(hr_np)
            sr_y = self._rgb_to_ycbcr_y(sr_np)
            if border > 0:
                hr_y = hr_y[border:-border, border:-border]
                sr_y = sr_y[border:-border, border:-border]
            psnr_vals.append(peak_signal_noise_ratio(hr_y, sr_y, data_range=1.0))
            ssim_vals.append(structural_similarity(hr_y, sr_y, data_range=1.0))
            hr_rgb_crop = hr_np[border:-border, border:-border] if border > 0 else hr_np
            sr_rgb_crop = sr_np[border:-border, border:-border] if border > 0 else sr_np
            psnr_rgb_vals.append(peak_signal_noise_ratio(hr_rgb_crop, sr_rgb_crop, data_range=1.0))
            color_diff_vals.append(self._compute_color_diff(hr_rgb_crop, sr_rgb_crop))
        
        # Compute per-image LPIPS (needed for both logging and plot)
        lpips_vals = []
        for i in range(hr_img.shape[0]):
            lp_i = self.lpips(
                self.normalize_for_lpips(self._crop_to_size(hr_img[i], (padding_info["hr"][i][1], padding_info["hr"][i][0])).unsqueeze(0)),
                self.normalize_for_lpips(self._crop_to_size(sr_img[i], (padding_info["hr"][i][1], padding_info["hr"][i][0])).unsqueeze(0)),
            ).cpu().item()
            lpips_vals.append(lp_i)
        self.lpips.reset()  # Prevent metric state accumulation across validation batches

        val_psnr = float(np.mean(psnr_vals))
        val_ssim = float(np.mean(ssim_vals))
        val_psnr_rgb = float(np.mean(psnr_rgb_vals))
        val_color_diff = float(np.mean(color_diff_vals))
        val_lpips = float(np.mean(lpips_vals))
        
        # Diagnostics: HFEN and EMA Divergence (Expensive metrics)
        val_hfen = self.calculate_hfen(sr_img, hr_img).item()
        
        # EMA Gap: Periodic calculation (every 4 epochs) to save VRAM on 6GB hardware
        ema_gap = 0.0
        if self.current_epoch % 4 == 0:
            with torch.no_grad():
                scale = self.ae.config.scaling_factor
                lr_lat = self.ae.encode(lr_img).latent_dist.mode().detach() * scale
                target_shape = (lr_lat.shape[0], lr_lat.shape[1], lr_lat.shape[2] * self._scale, lr_lat.shape[3] * self._scale)
                sr_ema = self.ema_generator.to(self.device)(lr_lat, torch.zeros(target_shape, device=self.device, dtype=lr_lat.dtype), torch.zeros(lr_lat.shape[0], device=self.device, dtype=torch.long))
                sr_ema_decoded = self.micro_batch_decode(sr_ema)
                sr_img_perc = F.interpolate(sr_img, size=(256, 256), mode='bilinear', align_corners=False)
                sr_ema_perc = F.interpolate(sr_ema_decoded, size=(256, 256), mode='bilinear', align_corners=False)
                ema_gap = self.lpips(self.normalize_for_lpips(sr_img_perc), self.normalize_for_lpips(sr_ema_perc)).item()
                self.lpips.reset()
        else:
            # Carry over last known gap from tuner history if possible
            for cb in self.trainer.callbacks:
                if cb.__class__.__name__ == "AdaptiveFineTuneCallback":
                    history = cb.tuner.history.get('ema_gap', [])
                    if history: ema_gap = history[-1]
                    break

        # Compute Composite Score inline so ModelCheckpoint always has access,
        # regardless of whether AdaptiveFineTuneCallback is active.
        # Formula mirrors adaptive_finetune.py defaults: lower is better.
        _w_lpips, _w_psnr, _w_ssim, _w_color = 1.0, 0.05, 0.5, 0.2
        psnr_score = max(0.0, (40.0 - val_psnr) / 40.0)
        ssim_score = max(0.0, 1.0 - val_ssim)
        val_composite = (
            _w_lpips * val_lpips +
            _w_psnr  * psnr_score * 10.0 +
            _w_ssim  * ssim_score +
            _w_color * val_color_diff
        )

        self.log_dict({
            "val_PSNR": val_psnr, 
            "val_PSNR_RGB": val_psnr_rgb,
            "val_SSIM": val_ssim, 
            "val_LPIPS": val_lpips,
            "val_ColorDiff": val_color_diff,
            "val_HFEN": val_hfen,
            "val_EMA_Gap": ema_gap,
            "val_CompositeScore": val_composite,
        }, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=hr_img.shape[0])

        # Reuse already-computed values — no second loop needed
        per_image_metrics_list = list(zip(
            psnr_vals, ssim_vals, lpips_vals, psnr_rgb_vals, color_diff_vals
        ))
        
        if batch_idx == 0:
            img_grid = self.plot_images_with_metrics(
                hr_img.float(), lr_img.float(), sr_img.float(), padding_info,
                f"Hi-MambaSR v2 | Epoch {self.current_epoch}", per_image_metrics_list
            )
            
            try:
                save_dir = self._validation_save_dir
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f"epoch_{self.current_epoch:03d}_step_{self.global_step}.png")
                from PIL import Image as PILImage
                PILImage.fromarray(img_grid).save(save_path)
                print(f"[Validation] Saved local snapshot: {save_path}")
            except Exception as e:
                print(f"[Validation] Failed to save local snapshot: {e}")

            try:
                # self.logger is a list [WandbLogger, CSVLogger] — index into it
                loggers = self.logger if isinstance(self.logger, list) else [self.logger]
                for lgr in loggers:
                    if hasattr(lgr, "experiment") and lgr.experiment and hasattr(lgr.experiment, "log"):
                        lgr.experiment.log({"val_samples": wandb.Image(img_grid)})
                        break  # Only log once (to WandB)
            except Exception as e:
                print(f"[Validation] W&B Image logging skipped: {e}")

        # --- Formatted Console Validation Summary ---
        if batch_idx == 0:
            # Extract Adaptive Fine-Tuning or Checkpoint monitor status
            best_score = None
            monitored_metric = "val_CompositeScore"  # Matches ModelCheckpoint monitor

            # Try to find AdaptiveFineTuneCallback first
            for cb in self.trainer.callbacks:
                if cb.__class__.__name__ == "AdaptiveFineTuneCallback":
                    monitored_metric = getattr(cb, "monitor", monitored_metric)
                    best_score = getattr(cb, "_best_score", None)
                    break

            # Fallback to ModelCheckpoint best score
            if best_score is None:
                from pytorch_lightning.callbacks import ModelCheckpoint
                for cb in self.trainer.callbacks:
                    if isinstance(cb, ModelCheckpoint) and cb.monitor == monitored_metric:
                        best_score = cb.best_model_score
                        if best_score is not None and hasattr(best_score, "item"):
                            best_score = best_score.item()
                        break

            # Use locally-computed values for immediate feedback
            metric_map = {
                "val_PSNR": val_psnr, "val_PSNR_RGB": val_psnr_rgb,
                "val_SSIM": val_ssim, "val_LPIPS": val_lpips,
                "val_ColorDiff": val_color_diff,
                "val_CompositeScore": val_composite,
            }
            current_score = metric_map.get(monitored_metric)
            if current_score is None:
                current_score = self.trainer.callback_metrics.get(monitored_metric, 0.0)
            if hasattr(current_score, "item"):
                current_score = current_score.item()
            current_score = float(current_score)

            # Determine improvement status
            if best_score is not None:
                best_score = float(best_score)
                # For 'min' mode metrics (LPIPS, ColorDiff) lower is better
                is_min = monitored_metric in ("val_LPIPS", "val_ColorDiff", "val_CompositeScore")
                improved = (current_score < best_score) if is_min else (current_score > best_score)
                status = "✓ New Best" if improved else "✗ No Improvement"
            else:
                improved = True
                status = "✓ First Run"

            best_display = f"{best_score:.5f}" if best_score is not None else "  N/A"
            curr_display = f"{current_score:.5f}"

            W = 52  # Fixed box width
            print(f"\n╔{'═'*W}╗")
            print(f"║  Hi-MambaSR v2 — Validation Report (Epoch {self.current_epoch:<4})    ║")
            print(f"╠{'═'*W}╣")
            print(f"║  PSNR-Y:  {val_psnr:>7.2f} dB  ↑     SSIM:  {val_ssim:.4f}  ↑   ║")
            print(f"║  PSNR-RGB:{val_psnr_rgb:>7.2f} dB  ↑     LPIPS: {val_lpips:.4f}  ↓   ║")
            print(f"║  ΔColor:  {val_color_diff:>7.4f}     ↓                        ║")
            print(f"╠{'═'*W}╣")
            score_line = f"  Score ({monitored_metric}):  {curr_display}"
            print(f"║{score_line:<{W}}║")
            best_line = f"  Best Score (Target):      {best_display}"
            print(f"║{best_line:<{W}}║")
            status_line = f"  Status: {status}"
            print(f"║{status_line:<{W}}║")
            print(f"╚{'═'*W}╝\n")

    def plot_images_with_metrics(self, hr_img, lr_img, sr_img, padding_info, title, per_image_metrics) -> np.ndarray:
        """Paper-ready validation visualization with error heatmap and smart detail crops."""
        num_samples = min(4, hr_img.shape[0])
        
        # --- Color Palette ---
        C_TEXT     = '#1a1a2e'
        C_TITLE    = '#0f3460'
        C_PSNR     = '#1565C0'
        C_SSIM     = '#2E7D32'
        C_LPIPS    = '#D84315'
        C_PSNR_RGB = '#6A1B9A'
        C_CDIFF    = '#B71C1C'
        C_BORDER   = '#b0bec5'
        C_CROP_BOX = '#FF6D00'
        C_BG_MET   = '#fafafa'
        
        crop_size = 96
        
        # 5 rows: HR | LR↑ | SR | Error Map | Detail Crop
        fig = plt.figure(figsize=(4.8 * num_samples + 4.5, 22), dpi=200)
        fig.patch.set_facecolor('white')
        
        gs = gridspec.GridSpec(
            5, num_samples + 1, figure=fig,
            width_ratios=[1] * num_samples + [1.15],
            height_ratios=[1, 1, 1, 0.55, 0.7],
            hspace=0.15, wspace=0.10,
        )
        
        fig.suptitle(title, fontsize=20, color=C_TITLE, fontweight='bold',
                     y=0.975, fontfamily='serif')
        
        row_labels = [
            "Ground Truth (HR)", "Bicubic Input (LR↑)",
            "Hi-MambaSR v2 (SR)", "Error Map |HR − SR|",
            f"Detail Crop ({crop_size}×{crop_size})",
        ]
        
        from PIL import Image as PILImage
        
        for i in range(num_samples):
            # Crop to valid (non-padded) regions using padding_info
            valid_w_hr, valid_h_hr = padding_info["hr"][i]
            valid_w_lr, valid_h_lr = padding_info["lr"][i]
            
            hr_valid = hr_img[i][:, :valid_h_hr, :valid_w_hr]
            sr_valid = sr_img[i][:, :valid_h_hr, :valid_w_hr]
            lr_valid = lr_img[i][:, :valid_h_lr, :valid_w_lr]
            
            hr_np = np.clip((hr_valid.detach().cpu().float().numpy().transpose(1, 2, 0) + 1) / 2, 0, 1)
            lr_np_raw = np.clip((lr_valid.detach().cpu().float().numpy().transpose(1, 2, 0) + 1) / 2, 0, 1)
            sr_np = np.clip((sr_valid.detach().cpu().float().numpy().transpose(1, 2, 0) + 1) / 2, 0, 1)
            
            lr_pil = PILImage.fromarray((lr_np_raw * 255).astype(np.uint8))
            lr_up_pil = lr_pil.resize((hr_np.shape[1], hr_np.shape[0]), PILImage.BICUBIC)
            lr_np = np.array(lr_up_pil).astype(np.float32) / 255.0
            
            # --- Smart Crop: target upper-left quadrant (eye region for faces) ---
            h, w = hr_np.shape[:2]
            cy, cx = h // 3, w // 3  # Upper-left region
            y1 = max(0, cy - crop_size // 2)
            x1 = max(0, cx - crop_size // 2)
            y2 = min(h, y1 + crop_size)
            x2 = min(w, x1 + crop_size)
            # Clamp if near edge
            if y2 - y1 < crop_size:
                y1 = max(0, y2 - crop_size)
            if x2 - x1 < crop_size:
                x1 = max(0, x2 - crop_size)
            
            # --- Rows 0-2: HR, LR↑, SR ---
            img_sets = [
                (hr_np, row_labels[0], 0),
                (lr_np, row_labels[1], 1),
                (sr_np, row_labels[2], 2),
            ]
            
            for img_np, lbl, row_idx in img_sets:
                ax = fig.add_subplot(gs[row_idx, i])
                ax.imshow(img_np, interpolation='lanczos')
                rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=1.8, edgecolor=C_CROP_BOX,
                                 facecolor='none', linestyle='--')
                ax.add_patch(rect)
                if i == 0:
                    ax.set_ylabel(lbl, fontsize=9, color=C_TEXT,
                                  fontweight='semibold', fontfamily='serif', labelpad=6)
                if row_idx == 0:
                    ax.set_title(f"Sample {i+1}", fontsize=10, color=C_TEXT,
                                 fontweight='semibold', fontfamily='serif', pad=6)
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color(C_BORDER); spine.set_linewidth(0.5)
            
            # --- Row 3: Error Heatmap |HR − SR| ---
            ax_err = fig.add_subplot(gs[3, i])
            err_map = np.mean(np.abs(hr_np - sr_np), axis=2)  # Mean across RGB
            ax_err.imshow(err_map, cmap='inferno', vmin=0, vmax=0.5, interpolation='bilinear')
            if i == 0:
                ax_err.set_ylabel(row_labels[3], fontsize=9, color=C_TEXT,
                                  fontweight='semibold', fontfamily='serif', labelpad=6)
            ax_err.set_xticks([]); ax_err.set_yticks([])
            for spine in ax_err.spines.values():
                spine.set_color(C_BORDER); spine.set_linewidth(0.5)
            
            # --- Row 4: Side-by-side Detail Crops (GT | SR) ---
            ax_crop = fig.add_subplot(gs[4, i])
            hr_crop = hr_np[y1:y2, x1:x2]
            sr_crop = sr_np[y1:y2, x1:x2]
            
            divider_w = 3
            combined = np.ones((crop_size, crop_size * 2 + divider_w, 3), dtype=np.float32)
            combined[:, :crop_size] = hr_crop
            combined[:, crop_size:crop_size + divider_w] = 0.82
            combined[:, crop_size + divider_w:] = sr_crop
            
            ax_crop.imshow(combined, interpolation='nearest')
            ax_crop.set_xticks([]); ax_crop.set_yticks([])
            ax_crop.text(crop_size * 0.5, -3, 'GT', fontsize=8,
                         color=C_PSNR, ha='center', va='bottom', fontweight='bold', fontfamily='serif')
            ax_crop.text(crop_size * 1.5 + divider_w, -3, 'SR', fontsize=8,
                         color=C_LPIPS, ha='center', va='bottom', fontweight='bold', fontfamily='serif')
            if i == 0:
                ax_crop.set_ylabel(row_labels[4], fontsize=9, color=C_TEXT,
                                   fontweight='semibold', fontfamily='serif', labelpad=6)
            for spine in ax_crop.spines.values():
                spine.set_color(C_CROP_BOX); spine.set_linewidth(1.0)
            
            # Per-image metric labels under crop
            if i < len(per_image_metrics):
                psnr_v, ssim_v, lpips_v, psnr_rgb_v, cdiff_v = per_image_metrics[i]
                ax_crop.text(crop_size + divider_w // 2, crop_size + 8,
                             f"PSNR: {psnr_v:.2f}  |  SSIM: {ssim_v:.3f}  |  LPIPS: {lpips_v:.3f}",
                             fontsize=6.5, color=C_TEXT, ha='center', va='top',
                             fontfamily='monospace')
        
        # ═══════════════════════════════════════════════════════════
        # Metrics Panel (right column, spanning all 5 rows)
        # ═══════════════════════════════════════════════════════════
        ax_m = fig.add_subplot(gs[:, num_samples])
        ax_m.set_facecolor(C_BG_MET)
        ax_m.set_xlim(0, 1); ax_m.set_ylim(0, 1)
        ax_m.axis('off')
        
        ax_m.text(0.5, 0.97, "Validation Metrics", fontsize=14, color=C_TITLE,
                  ha='center', va='top', fontweight='bold', fontfamily='serif',
                  transform=ax_m.transAxes)
        ax_m.axhline(y=0.955, xmin=0.08, xmax=0.92, color=C_BORDER, linewidth=0.8)
        
        metric_names  = ["PSNR-Y (dB)", "PSNR-RGB (dB)", "SSIM", "LPIPS", "ΔColor"]
        metric_colors = [C_PSNR, C_PSNR_RGB, C_SSIM, C_LPIPS, C_CDIFF]
        metric_arrows = ["↑", "↑", "↑", "↓", "↓"]
        
        n_display = min(num_samples, len(per_image_metrics))
        n_metrics = len(metric_names)
        
        # Dynamic vertical layout: cards + average + footer
        line_h   = 0.022
        header_h = 0.025
        card_h   = header_h + n_metrics * line_h + 0.008
        needs_avg = n_display > 1
        avg_h    = (header_h + n_metrics * line_h + 0.015) if needs_avg else 0
        footer_h = 0.08
        total_needed = n_display * card_h + avg_h + footer_h
        usable    = 0.93  # from y=0.94 down to ~0.01
        
        # Scale spacing if too many samples
        if total_needed > usable:
            scale = usable / total_needed
            card_h  *= scale
            line_h  *= scale
            header_h *= scale
            avg_h   *= scale
        
        y_cursor = 0.93
        
        for s_idx in range(n_display):
            psnr_v, ssim_v, lpips_v, psnr_rgb_v, cdiff_v = per_image_metrics[s_idx]
            all_vals = [psnr_v, psnr_rgb_v, ssim_v, lpips_v, cdiff_v]
            
            ax_m.text(0.5, y_cursor, f"— Sample {s_idx + 1} —", fontsize=9.5,
                      color=C_TEXT, ha='center', va='top', fontweight='semibold',
                      fontfamily='serif', fontstyle='italic', transform=ax_m.transAxes)
            y_cursor -= header_h
            
            for m_i, (m_name, m_val, m_col, m_arr) in enumerate(
                    zip(metric_names, all_vals, metric_colors, metric_arrows)):
                y_pos = y_cursor - m_i * line_h
                ax_m.text(0.06, y_pos, m_arr, fontsize=9, color=m_col,
                          ha='left', va='top', fontweight='bold', transform=ax_m.transAxes)
                ax_m.text(0.15, y_pos, f"{m_name}:", fontsize=7.5, color=C_TEXT,
                          ha='left', va='top', fontfamily='serif', transform=ax_m.transAxes)
                ax_m.text(0.94, y_pos, f"{m_val:.4f}", fontsize=8.5, color=m_col,
                          ha='right', va='top', fontweight='bold', fontfamily='monospace',
                          transform=ax_m.transAxes)
            y_cursor -= n_metrics * line_h + 0.008
        
        # --- Batch Average ---
        if needs_avg:
            avg_vals = [
                float(np.mean([m[0] for m in per_image_metrics[:n_display]])),
                float(np.mean([m[3] for m in per_image_metrics[:n_display]])),
                float(np.mean([m[1] for m in per_image_metrics[:n_display]])),
                float(np.mean([m[2] for m in per_image_metrics[:n_display]])),
                float(np.mean([m[4] for m in per_image_metrics[:n_display]])),
            ]
            y_cursor -= 0.005
            ax_m.axhline(y=y_cursor + 0.008, xmin=0.08, xmax=0.92,
                         color=C_BORDER, linewidth=0.6)
            ax_m.text(0.5, y_cursor, "Batch Average", fontsize=10, color=C_TITLE,
                      ha='center', va='top', fontweight='bold', fontfamily='serif',
                      transform=ax_m.transAxes)
            y_cursor -= header_h
            for m_i, (m_name, m_val, m_col) in enumerate(
                    zip(metric_names, avg_vals, metric_colors)):
                y_pos = y_cursor - m_i * line_h
                ax_m.text(0.15, y_pos, f"{m_name}:", fontsize=7.5, color=C_TEXT,
                          ha='left', va='top', fontfamily='serif', transform=ax_m.transAxes)
                ax_m.text(0.94, y_pos, f"{m_val:.4f}", fontsize=8.5, color=m_col,
                          ha='right', va='top', fontweight='bold', fontfamily='monospace',
                          transform=ax_m.transAxes)
        
        # --- Footer ---
        ax_m.text(0.5, 0.065, "↑ higher is better", fontsize=8.5, color=C_SSIM,
                  ha='center', va='center', fontfamily='serif', transform=ax_m.transAxes)
        ax_m.text(0.5, 0.038, "↓ lower is better", fontsize=8.5, color=C_LPIPS,
                  ha='center', va='center', fontfamily='serif', transform=ax_m.transAxes)
        ax_m.text(0.5, 0.012, f"Epoch {self.current_epoch}", fontsize=11,
                  color=C_TITLE, ha='center', va='center', fontweight='bold',
                  fontfamily='serif', transform=ax_m.transAxes,
                  bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                            edgecolor=C_TITLE, linewidth=1.2))
        
        fig.canvas.draw()
        img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(
            fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        plt.clf()
        plt.cla()
        return img_array

    def _self_ensemble(self, lr_img: torch.Tensor) -> torch.Tensor:
        """Self-ensemble (TTA): average predictions over 8 geometric transforms."""
        outputs = []
        for flip_h in [False, True]:
            for flip_v in [False, True]:
                for transpose in [False, True]:
                    x = lr_img
                    if flip_h:
                        x = torch.flip(x, [-1])
                    if flip_v:
                        x = torch.flip(x, [-2])
                    if transpose:
                        x = x.permute(0, 1, 3, 2)
                    
                    pred = self(x)
                    
                    if transpose:
                        pred = pred.permute(0, 1, 3, 2)
                    if flip_v:
                        pred = torch.flip(pred, [-2])
                    if flip_h:
                        pred = torch.flip(pred, [-1])
                    outputs.append(pred)
        return torch.stack(outputs).mean(0)

    def test_step(self, batch: dict, batch_idx: int) -> dict:
        lr_img, hr_img = batch["lr"].float(), batch["hr"].float()
        start = time.perf_counter()
        sr_img = (self._self_ensemble(lr_img) if self._use_self_ensemble else self(lr_img)).float()
        inf_time = time.perf_counter() - start

        border = self._scale
        psnr_vals, ssim_vals, lpips_vals, psnr_rgb_vals, color_diff_vals = [], [], [], [], []
        padding_hr = batch.get("padding_data_hr")
        for i in range(hr_img.shape[0]):
            if padding_hr is not None:
                valid_w, valid_h = padding_hr[i]
                hr_valid = self._crop_to_size(hr_img[i], (valid_h, valid_w))
                sr_valid = self._crop_to_size(sr_img[i], (valid_h, valid_w))
            else:
                hr_valid = hr_img[i]
                sr_valid = sr_img[i]

            hr_np = np.clip((hr_valid.cpu().numpy().transpose(1, 2, 0) + 1) / 2, 0, 1)
            sr_np = np.clip((sr_valid.cpu().numpy().transpose(1, 2, 0) + 1) / 2, 0, 1)

            hr_y = self._rgb_to_ycbcr_y(hr_np)
            sr_y = self._rgb_to_ycbcr_y(sr_np)
            if border > 0:
                hr_y = hr_y[border:-border, border:-border]
                sr_y = sr_y[border:-border, border:-border]
            psnr_vals.append(peak_signal_noise_ratio(hr_y, sr_y, data_range=1.0))
            ssim_vals.append(structural_similarity(hr_y, sr_y, data_range=1.0))

            hr_rgb_crop = hr_np[border:-border, border:-border] if border > 0 else hr_np
            sr_rgb_crop = sr_np[border:-border, border:-border] if border > 0 else sr_np
            psnr_rgb_vals.append(peak_signal_noise_ratio(hr_rgb_crop, sr_rgb_crop, data_range=1.0))
            color_diff_vals.append(self._compute_color_diff(hr_rgb_crop, sr_rgb_crop))
            lpips_vals.append(
                self.lpips(
                    self.normalize_for_lpips(hr_valid.unsqueeze(0)),
                    self.normalize_for_lpips(sr_valid.unsqueeze(0)),
                ).cpu().item()
            )

        result = {
            "test_PSNR": float(np.mean(psnr_vals)),
            "test_PSNR_RGB": float(np.mean(psnr_rgb_vals)),
            "test_SSIM": float(np.mean(ssim_vals)),
            "test_LPIPS": float(np.mean(lpips_vals)),
            "test_ColorDiff": float(np.mean(color_diff_vals)),
            "test_inference_time": inf_time,
        }
        self.test_step_outputs.append(result)
        return result