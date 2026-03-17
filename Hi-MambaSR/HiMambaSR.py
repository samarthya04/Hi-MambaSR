import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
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
    Hardened for 6GB VRAM with Latent Regularization and Micro-Batch Decoding.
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
        vgg_loss: nn.Module | None = None,
        optimizer_8bit: bool = False,
    ) -> None:
        super(HiMambaSR, self).__init__()
        self.save_hyperparameters(ignore=["ae", "discriminator", "unet", "diffusion", "vgg_loss"])
        
        self.ae = ae
        self.discriminator = discriminator
        self.generator = unet
        self.diffusion = diffusion
        self.vgg_loss = vgg_loss

        # L1 produces sharper gradients than MSE for pixel/latent reconstruction
        self.content_loss = nn.L1Loss()
        self.adversarial_loss = nn.BCEWithLogitsLoss()
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
        # Freeze LPIPS backbone — it's a metric, not a trainable loss component.
        # Without this, AlexNet accumulates gradients, wasting VRAM and risking metric drift.
        for param in self.lpips.parameters():
            param.requires_grad = False

        self.lr = learning_rate
        self.alfa_adv = alfa_adv
        self.alfa_perceptual = alfa_perceptual
        self.alfa_color = alfa_color
        self.betas = (0.9, 0.999)
        self._optimizer_8bit = optimizer_8bit

        # Freeze the ENTIRE VAE (encoder + decoder)
        # Unfreezing the decoder is destabilizing: the skip connection already handles
        # high-frequency pixel-space detail, and the decoder's pre-trained weights produce
        # cleaner outputs than partially fine-tuned ones on a small dataset.
        for param in self.ae.parameters():
            param.requires_grad = False

        # Store reference to raw (uncompiled) generator for EMA + checkpointing.
        # torch.compile wraps the module in an opaque _dynamo object — deepcopy-ing
        # the compiled wrapper is unreliable and cannot always be serialized.
        self._raw_generator = unet

        # Compile U-Net/Mamba Generator for faster training throughput.
        if hasattr(torch, 'compile'):
            self.generator = torch.compile(self.generator)

        self.automatic_optimization = False
        self.accumulate_grad_batches = 16  # Manual grad accumulation (batch_size=2 × 16 = 32 effective)
        self.test_step_outputs = []
        
        # EMA (Exponential Moving Average) for generator weights
        # This creates a smoothed copy of the generator that is used at inference time.
        # EMA weights are less noisy than per-step weights, producing more stable
        # and higher-quality outputs. Standard in ESRGAN, Real-ESRGAN, SwinIR.
        self.ema_decay = 0.999
        self.ema_generator = copy.deepcopy(self._raw_generator)
        self.ema_generator.eval()
        for p in self.ema_generator.parameters():
            p.requires_grad = False        
        # Noise difficulty progression (EMA)
        self.ema_weight = 0.99
        self.ema_mean = 0.5
        self.s = 0

        # VAE VRAM Optimizations
        self.ae.enable_slicing()
        self.ae.enable_tiling()
        
        self._register_sobel_kernels()

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Clear incompatible optimizer states when switching optimizer types.
        
        Standard AdamW stores states as {exp_avg, exp_avg_sq} in fp32.
        bitsandbytes AdamW8bit stores states as {state1, state2} in int8.
        Loading one format into the other causes KeyError crashes.
        Clearing the optimizer states forces the new optimizer to re-initialize
        its own format from scratch, while model weights + epoch are preserved.
        """
        if self._optimizer_8bit and 'optimizer_states' in checkpoint:
            for opt_state in checkpoint['optimizer_states']:
                if 'state' in opt_state:
                    # Check if any param state has the old AdamW format
                    for param_id, state in opt_state['state'].items():
                        if 'exp_avg' in state or 'exp_avg_sq' in state:
                            opt_state['state'] = {}
                            print("[Checkpoint] Cleared incompatible AdamW optimizer states "
                                  "(switching to AdamW8bit — states will re-initialize)")
                            break

    def _register_sobel_kernels(self):
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_kx', kx)
        self.register_buffer('sobel_ky', ky)

    def normalize_for_lpips(self, x: torch.Tensor) -> torch.Tensor:
        """Rescale from [-1, 1] to [0, 1] for LPIPS (initialized with normalize=True)."""
        return torch.clamp((x.float() + 1.0) / 2.0, 0, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Inference loop: Encode -> Refine -> Decode (uses EMA weights if available)."""
        # Use EMA generator for inference if available (stabilizes output quality)
        gen = self.ema_generator if (self.ema_generator is not None and not self.training) else self.generator
        
        with torch.no_grad():
            posterior = self.ae.encode(x).latent_dist
            x_lat = posterior.mode() * self.ae.config.scaling_factor
        
        # Use DDIM with more timesteps for higher quality inference
        orig_timesteps = self.diffusion.timesteps
        orig_posterior = self.diffusion.posterior_type
        self.diffusion.set_timesteps(50)
        self.diffusion.set_posterior_type('ddim')
        
        x_gen = self.diffusion.sample(gen, x_lat, x_lat.shape)
        
        # Restore original settings
        self.diffusion.set_timesteps(orig_timesteps)
        self.diffusion.set_posterior_type(orig_posterior)
        
        with torch.no_grad():
            x_out = self.ae.decode(x_gen.to(torch.float32) / self.ae.config.scaling_factor).sample.to(x_lat.dtype)
            
        # High-Frequency Skip Connection (Pixel-Space Residual)
        x_upsampled = F.interpolate(x, size=x_out.shape[-2:], mode='bicubic', align_corners=False)
        return torch.clamp(x_out + x_upsampled, -1, 1)

    def micro_batch_decode(self, latent_tensor: torch.Tensor, micro_batch_size: int = 1) -> torch.Tensor:
        """Sequential decoding to limit peak VRAM on 6GB GPUs."""
        scale = self.ae.config.scaling_factor
        decoded_chunks = []
        for i in range(0, latent_tensor.shape[0], micro_batch_size):
            chunk = latent_tensor[i : i + micro_batch_size]
            # Force fp32 during decoding to prevent NaNs/black images in mixed precision
            decoded = self.ae.decode(chunk.to(torch.float32) / scale).sample.to(latent_tensor.dtype)
            decoded_chunks.append(decoded)
        return torch.cat(decoded_chunks, dim=0)

    def calculate_edge_loss(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        def get_gradients(x):
            x_padded = F.pad(x, (1, 1, 1, 1), mode='reflect')
            c = x.size(1)
            gx = F.conv2d(x_padded, self.sobel_kx.repeat(c, 1, 1, 1), groups=c)
            gy = F.conv2d(x_padded, self.sobel_ky.repeat(c, 1, 1, 1), groups=c)
            return torch.sqrt(gx**2 + gy**2 + 1e-8)
        # Detach HR gradients — edge loss should only guide the SR output
        with torch.no_grad():
            hr_grads = get_gradients(hr)
        return F.l1_loss(get_gradients(sr), hr_grads)

    def training_step(self, batch: dict, batch_idx: int):
        lr_img, hr_img = batch["lr"], batch["hr"]
        
        # --- Data Augmentation (Random Flips) ---
        # Applied identically to both LR and HR to maintain spatial alignment
        if torch.rand(1).item() > 0.5:
            lr_img = torch.flip(lr_img, dims=[-1])  # Horizontal flip
            hr_img = torch.flip(hr_img, dims=[-1])
        if torch.rand(1).item() > 0.5:
            lr_img = torch.flip(lr_img, dims=[-2])  # Vertical flip
            hr_img = torch.flip(hr_img, dims=[-2])
        
        optimizer_g, optimizer_d = self.optimizers()
        scale = self.ae.config.scaling_factor
        
        # Manual gradient accumulation flag
        is_accumulation_step = (batch_idx + 1) % self.accumulate_grad_batches == 0

        # 1. Feature Extraction (Latent Space)
        # Using .mode() (deterministic mean) instead of .sample() (stochastic)
        # .sample() injects random noise from the VAE posterior on every forward pass,
        # meaning the same image produces different latent targets each epoch.
        # This forces the Generator to chase a moving target, severely slowing convergence.
        with torch.no_grad():
            lr_lat = self.ae.encode(lr_img).latent_dist.mode().detach() * scale
            x0_lat = self.ae.encode(hr_img).latent_dist.mode().detach() * scale

        # 2. Diffusion logic
        t = torch.randint(0, self.diffusion.timesteps, (x0_lat.shape[0],), device=self.device)
        x_t = self.diffusion.forward(x0_lat, t)
        alfa_bars = self.diffusion.alpha_bars_torch.to(self.device)[t]
        
        # 3. Generator Core Pass
        x_gen_0 = self.generator(lr_lat, x_t, alfa_bars)

        # --- GENERATOR UPDATE ---
        # Gradients are accumulated over `accumulate_grad_batches` micro-batches.
        # optimizer.step() and zero_grad() only fire at accumulation boundaries.
        self.toggle_optimizer(optimizer_g)
        
        # Zero gradients only at the start of each accumulation window
        if batch_idx % self.accumulate_grad_batches == 0:
            optimizer_g.zero_grad(set_to_none=True)
        
        l_content = self.content_loss(x_gen_0, x0_lat)
        
        # --- LATENT REGULARIZATION (Soft L1) ---
        # L1 is softer than L2 for regularization; L2 penalizes large values quadratically
        # which over-suppresses high-magnitude latent activations that encode fine detail.
        l_lat_reg = torch.mean(torch.abs(x_gen_0))
        
        # Micro-Batch Decode for Perceptual Loss (with Skip Connection)
        sr_decoded = self.micro_batch_decode(x_gen_0)
        lr_upsampled = F.interpolate(lr_img, size=sr_decoded.shape[-2:], mode='bicubic', align_corners=False)
        sr_img = torch.clamp(sr_decoded + lr_upsampled, -1, 1)
        
        l_lpips = self.lpips(self.normalize_for_lpips(sr_img), self.normalize_for_lpips(hr_img))
        l_edge = self.calculate_edge_loss(sr_img, hr_img)
        
        # --- Color Fidelity Loss (Pixel-Space RGB L1) ---
        # Directly penalizes RGB color drift that latent-space and feature-space
        # losses miss. Y-channel metrics (PSNR/SSIM) are blind to chrominance
        # errors — this loss anchors the model's color reproduction to GT.
        l_color = F.l1_loss(sr_img, hr_img)
        
        # VGG/FeatureExtractor perceptual loss (multi-scale)
        l_vgg = self.vgg_loss(sr_img, hr_img) if self.vgg_loss else 0.0

        # --- Relativistic GAN loss (detached from generator graph for 6GB VRAM) ---
        # On 6GB VRAM, maintaining 3 VAE decoder computation graphs simultaneously
        # causes OOM. The adversarial signal (α_adv=1e-3) is marginal compared to
        # LPIPS+VGG+edge losses. Detaching here keeps VRAM bounded while the
        # discriminator still trains properly in its own update block below.
        with torch.no_grad():
            s_tensor = torch.full((x0_lat.shape[0],), self.s, device=self.device, dtype=torch.long)
            
            sr_s_decoded = self.micro_batch_decode(self.diffusion.forward(x_gen_0, s_tensor))
            sr_s_img = torch.clamp(sr_s_decoded + lr_upsampled, -1, 1)
            
            hr_s_img = torch.clamp(self.micro_batch_decode(self.diffusion.forward(x0_lat, s_tensor)), -1, 1)
            
            y = torch.randint(0, 2, (hr_s_img.shape[0],), device=self.device).view(-1, 1, 1, 1)
            first = torch.where(y == 0, hr_s_img, sr_s_img)
            second = torch.where(y == 0, sr_s_img, hr_s_img)
            
            prediction = self.discriminator(torch.cat([first, second], dim=1))
            l_adv = self.adversarial_loss(prediction, 1.0 - y.float())

        # Composite Loss (v6: rebalanced for LPIPS convergence)
        # l_content: latent-space L1 reconstruction — scaled DOWN to 0.5
        #            (pixel-perfect latent reconstruction fights perceptual quality)
        # l_lpips: direct perceptual similarity (gradient ✓) — PRIMARY driver via alfa_perceptual
        # l_vgg: multi-scale VGG feature matching (gradient ✓)
        # l_color: pixel-space RGB L1 for color fidelity (gradient ✓)
        # l_adv: adversarial realism (logged only, no gradient to generator)
        # l_edge: Sobel edge preservation — scaled DOWN to 0.03
        # l_lat_reg: soft latent magnitude regularization (gradient ✓)
        g_loss = (0.5 * l_content) \
                 + (self.hparams.alfa_perceptual * (l_lpips + l_vgg)) \
                 + (self.alfa_color * l_color) \
                 + (0.03 * l_edge) \
                 + (5e-4 * l_lat_reg)
        
        # Scale loss by accumulation count for correct gradient magnitude
        self.manual_backward(g_loss / self.accumulate_grad_batches)
        
        # Step optimizer only at accumulation boundary
        if is_accumulation_step:
            self.clip_gradients(optimizer_g, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
            optimizer_g.step()
        self.untoggle_optimizer(optimizer_g)
        
        # Update EMA weights on the raw (uncompiled) parameter tensors
        if self.ema_generator is not None:
            with torch.no_grad():
                for ema_p, raw_p in zip(
                    self.ema_generator.parameters(),
                    self._raw_generator.parameters()
                ):
                    ema_p.data.mul_(self.ema_decay).add_(raw_p.data, alpha=1.0 - self.ema_decay)
        
        self.log_dict({
            "train/g_loss": g_loss, 
            "train/l_content": l_content,
            "train/g_lpips": l_lpips,
            "train/l_color": l_color,
            "train/l_edge": l_edge,
            "train/l_vgg": l_vgg if isinstance(l_vgg, torch.Tensor) else 0.0,
            "train/l_adv": l_adv,
            "train/l_lat_reg": l_lat_reg,
        }, prog_bar=True, batch_size=lr_img.shape[0])
        self.calculate_ema_noise_step(prediction.detach(), y.float())

        # --- DISCRIMINATOR UPDATE (Every 4th Step, with Accumulation) ---
        # Reduced from every 2nd step: the discriminator converges faster than
        # the generator in SR-GANs. Updating every 4th step reduces overhead
        # and reuses cached decoded images from the generator adversarial block.
        if batch_idx % 4 == 0:
            self.toggle_optimizer(optimizer_d)
            
            # Zero gradients only at the start of each accumulation window
            if batch_idx % self.accumulate_grad_batches == 0:
                optimizer_d.zero_grad(set_to_none=True)
            
            # PERF: Reuse sr_s_img and hr_s_img from the generator adversarial block.
            # These were already decoded above — no need to re-decode the same latents.
            # This eliminates 2 redundant VAE decode calls per discriminator step.
            
            y = torch.randint(0, 2, (hr_s_img.shape[0],), device=self.device).view(-1, 1, 1, 1)
            first = torch.where(y == 0, hr_s_img, sr_s_img)
            second = torch.where(y == 0, sr_s_img, hr_s_img)
            
            prediction = self.discriminator(torch.cat([first, second], dim=1))
            d_loss = self.adversarial_loss(prediction, y.float())
            
            self.manual_backward(d_loss / self.accumulate_grad_batches)
            
            if is_accumulation_step:
                self.clip_gradients(optimizer_d, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
                optimizer_d.step()
            self.untoggle_optimizer(optimizer_d)
            self.log("train/d_loss", d_loss, prog_bar=True, batch_size=lr_img.shape[0])

        if batch_idx % 50 == 0:
            torch.cuda.empty_cache()

    def calculate_ema_noise_step(self, pred: torch.Tensor, y: torch.Tensor) -> None:
        acc = ((torch.sigmoid(pred) > 0.5).float() == y).float().mean().item()
        self.ema_mean = acc * (1 - self.ema_weight) + self.ema_mean * self.ema_weight
        self.s = int(np.clip((self.ema_mean - 0.5) * 2 * self.diffusion.timesteps, 0, self.diffusion.timesteps - 1))
        self.log_dict({"train/ema_s": self.s, "train/ema_acc": acc}, on_epoch=True, batch_size=pred.shape[0])

    def configure_optimizers(self):
        gen_params = list(self.generator.parameters())
        
        # 8-bit Adam via bitsandbytes: quantizes optimizer states (m, v) from fp32
        # to int8, reducing optimizer memory by ~75%. Unlike DeepSpeed, this works
        # with multiple optimizers — critical for GAN dual-optimizer training.
        if self._optimizer_8bit:
            import bitsandbytes as bnb
            opt_g = bnb.optim.AdamW8bit(gen_params, lr=self.lr, betas=self.betas, weight_decay=1e-4)
            opt_d = bnb.optim.AdamW8bit(self.discriminator.parameters(), lr=self.lr * 0.5, betas=self.betas, weight_decay=1e-4)
            print("[Optimizer] Using bitsandbytes AdamW8bit (~75% optimizer state memory savings)")
        else:
            # Standard AdamW: decouples weight decay from gradient update
            opt_g = torch.optim.AdamW(gen_params, lr=self.lr, betas=self.betas, weight_decay=1e-4)
            opt_d = torch.optim.AdamW(self.discriminator.parameters(), lr=self.lr * 0.5, betas=self.betas, weight_decay=1e-4)
        
        t_max = self.trainer.max_epochs 
        warmup_epochs = max(1, t_max // 10)
        
        warmup_g = torch.optim.lr_scheduler.LinearLR(opt_g, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
        cosine_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=t_max - warmup_epochs, eta_min=1e-7)
        sch_g = torch.optim.lr_scheduler.SequentialLR(opt_g, schedulers=[warmup_g, cosine_g], milestones=[warmup_epochs])

        warmup_d = torch.optim.lr_scheduler.LinearLR(opt_d, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
        cosine_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=t_max - warmup_epochs, eta_min=1e-7)
        sch_d = torch.optim.lr_scheduler.SequentialLR(opt_d, schedulers=[warmup_d, cosine_d], milestones=[warmup_epochs])

        return [opt_g, opt_d], [sch_g, sch_d]

    def on_train_epoch_end(self):
        sch_g, sch_d = self.lr_schedulers()
        self.log("lr/gen", sch_g.get_last_lr()[0], on_epoch=True, prog_bar=True)
        sch_g.step()
        sch_d.step()

    @staticmethod
    def _rgb_to_ycbcr_y(img_np: np.ndarray) -> np.ndarray:
        """Convert RGB [0,1] numpy array (H,W,3) to Y channel. Research standard for PSNR/SSIM."""
        return 16./255. + (65.481/255. * img_np[..., 0] + 128.553/255. * img_np[..., 1] + 24.966/255. * img_np[..., 2])

    @staticmethod
    def _compute_color_diff(hr_np: np.ndarray, sr_np: np.ndarray) -> float:
        """Compute mean per-pixel color difference (simplified ΔE in RGB space).
        Returns the average Euclidean distance in RGB [0,1] space across all pixels.
        Lower is better. A value < 0.02 indicates near-perfect color reproduction."""
        diff = hr_np.astype(np.float64) - sr_np.astype(np.float64)
        per_pixel_dist = np.sqrt(np.sum(diff ** 2, axis=-1))  # Euclidean in RGB
        return float(np.mean(per_pixel_dist))

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        lr_img, hr_img = batch["lr"], batch["hr"]
        sr_img = self(lr_img)
        padding_info = {"lr": batch["padding_data_lr"], "hr": batch["padding_data_hr"]}

        # Convert to [0,1] numpy for metric computation
        hr_np = np.clip((hr_img.float().cpu().numpy().transpose(0, 2, 3, 1) + 1) / 2, 0, 1)
        sr_np = np.clip((sr_img.float().cpu().numpy().transpose(0, 2, 3, 1) + 1) / 2, 0, 1)

        # Y-channel metrics (research standard: crop border by scale factor)
        border = self.hparams.get('scale', 4) if hasattr(self.hparams, 'get') else 4
        psnr_vals, ssim_vals = [], []
        psnr_rgb_vals = []  # RGB PSNR to monitor color accuracy
        color_diff_vals = []  # Per-pixel RGB color difference (simplified ΔE)
        for i in range(hr_np.shape[0]):
            hr_y = self._rgb_to_ycbcr_y(hr_np[i])
            sr_y = self._rgb_to_ycbcr_y(sr_np[i])
            # Crop border pixels (standard in SR evaluation)
            if border > 0:
                hr_y = hr_y[border:-border, border:-border]
                sr_y = sr_y[border:-border, border:-border]
            psnr_vals.append(peak_signal_noise_ratio(hr_y, sr_y, data_range=1.0))
            ssim_vals.append(structural_similarity(hr_y, sr_y, data_range=1.0))
            # RGB PSNR (captures color accuracy that Y-channel PSNR misses)
            hr_rgb_crop = hr_np[i][border:-border, border:-border] if border > 0 else hr_np[i]
            sr_rgb_crop = sr_np[i][border:-border, border:-border] if border > 0 else sr_np[i]
            psnr_rgb_vals.append(peak_signal_noise_ratio(hr_rgb_crop, sr_rgb_crop, data_range=1.0))
            color_diff_vals.append(self._compute_color_diff(hr_rgb_crop, sr_rgb_crop))
        
        val_psnr = float(np.mean(psnr_vals))
        val_ssim = float(np.mean(ssim_vals))
        val_psnr_rgb = float(np.mean(psnr_rgb_vals))
        val_color_diff = float(np.mean(color_diff_vals))
        val_lpips = self.lpips(self.normalize_for_lpips(hr_img), self.normalize_for_lpips(sr_img)).cpu().item()
        
        # Per-image metrics for all samples in the batch
        per_image_psnr, per_image_ssim, per_image_lpips = [], [], []
        per_image_psnr_rgb, per_image_color_diff = [], []
        for i in range(hr_np.shape[0]):
            hr_y_i = self._rgb_to_ycbcr_y(hr_np[i])
            sr_y_i = self._rgb_to_ycbcr_y(sr_np[i])
            if border > 0:
                hr_y_i = hr_y_i[border:-border, border:-border]
                sr_y_i = sr_y_i[border:-border, border:-border]
            per_image_psnr.append(peak_signal_noise_ratio(hr_y_i, sr_y_i, data_range=1.0))
            per_image_ssim.append(structural_similarity(hr_y_i, sr_y_i, data_range=1.0))
            # Per-image LPIPS
            lp_i = self.lpips(
                self.normalize_for_lpips(hr_img[i:i+1]),
                self.normalize_for_lpips(sr_img[i:i+1])
            ).cpu().item()
            per_image_lpips.append(lp_i)
            # Per-image RGB PSNR and color diff
            hr_rgb_i = hr_np[i][border:-border, border:-border] if border > 0 else hr_np[i]
            sr_rgb_i = sr_np[i][border:-border, border:-border] if border > 0 else sr_np[i]
            per_image_psnr_rgb.append(peak_signal_noise_ratio(hr_rgb_i, sr_rgb_i, data_range=1.0))
            per_image_color_diff.append(self._compute_color_diff(hr_rgb_i, sr_rgb_i))
        
        if batch_idx == 0:
            per_metrics = list(zip(
                per_image_psnr, per_image_ssim, per_image_lpips,
                per_image_psnr_rgb, per_image_color_diff
            ))
            img_grid = self.plot_images_with_metrics(
                hr_img.float(), lr_img.float(), sr_img.float(), padding_info,
                f"Hi-MambaSR | Epoch {self.current_epoch}", per_metrics
            )
            try:
                self.logger.experiment.log({"val_samples": wandb.Image(img_grid)})
            except (BrokenPipeError, ConnectionError, OSError):
                pass  # W&B connection lost — validation metrics still logged via FaultTolerantWandbLogger

        self.log_dict({
            "val/PSNR": val_psnr, 
            "val/PSNR_RGB": val_psnr_rgb,
            "val/SSIM": val_ssim, 
            "val/LPIPS": val_lpips,
            "val/ColorDiff": val_color_diff,
        }, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=hr_img.shape[0])

    def plot_images_with_metrics(self, hr_img, lr_img, sr_img, padding_info, title, per_image_metrics) -> np.ndarray:
        """
        Paper-ready validation visualization with white background, high DPI,
        professional academic color scheme, and zoomed-in crop patches for
        detail comparison. Now includes RGB PSNR and Color Diff (ΔE) metrics.
        """
        num_samples = min(4, hr_img.shape[0])
        
        # --- Academic color palette ---
        COLOR_TEXT = '#1a1a2e'        # Near-black for text
        COLOR_TITLE = '#0f3460'       # Deep navy for title
        COLOR_PSNR = '#2196F3'        # Material blue
        COLOR_SSIM = '#4CAF50'        # Material green
        COLOR_LPIPS = '#E64A19'       # Deep orange
        COLOR_PSNR_RGB = '#7B1FA2'    # Purple for RGB PSNR
        COLOR_COLORDIFF = '#C62828'   # Dark red for Color Diff
        COLOR_BORDER = '#b0bec5'      # Subtle grey for borders
        COLOR_CROP_BOX = '#E64A19'    # Orange for crop region highlight
        COLOR_BG_METRIC = '#f5f5f5'   # Very light grey for metric cards
        
        # Layout: 4 rows (GT, Bicubic, SR, Zoomed Crop) × (num_samples + 1 metrics column)
        fig = plt.figure(figsize=(4.5 * num_samples + 4.2, 18), dpi=300)
        fig.patch.set_facecolor('white')
        
        # Use gridspec for precise layout control
        gs = gridspec.GridSpec(4, num_samples + 1, figure=fig,
                               width_ratios=[1] * num_samples + [1.1],
                               height_ratios=[1, 1, 1, 1],
                               hspace=0.25, wspace=0.12)
        
        fig.suptitle(title, fontsize=18, color=COLOR_TITLE, fontweight='bold',
                     y=0.97, fontfamily='serif')
        
        row_labels = ["Ground Truth (HR)", "Bicubic Input (LR↑)", "Hi-MambaSR (SR)", "Detail Crop (64×64)"]
        
        # Crop region: center 64×64 patch for detail comparison
        crop_size = 64
        
        for i in range(num_samples):
            hr_np = np.clip((hr_img[i].detach().cpu().float().numpy().transpose(1, 2, 0) + 1) / 2, 0, 1)
            lr_np_raw = np.clip((lr_img[i].detach().cpu().float().numpy().transpose(1, 2, 0) + 1) / 2, 0, 1)
            sr_np = np.clip((sr_img[i].detach().cpu().float().numpy().transpose(1, 2, 0) + 1) / 2, 0, 1)
            
            # Bicubic upsample LR for display at HR resolution
            from PIL import Image as PILImage
            lr_pil = PILImage.fromarray((lr_np_raw * 255).astype(np.uint8))
            lr_up_pil = lr_pil.resize((hr_np.shape[1], hr_np.shape[0]), PILImage.BICUBIC)
            lr_np = np.array(lr_up_pil).astype(np.float32) / 255.0
            
            # Determine crop region (center of image)
            h, w = hr_np.shape[:2]
            cy, cx = h // 2, w // 2
            y1 = max(0, cy - crop_size // 2)
            x1 = max(0, cx - crop_size // 2)
            y2 = min(h, y1 + crop_size)
            x2 = min(w, x1 + crop_size)
            
            img_sets = [
                (hr_np, row_labels[0], 0),
                (lr_np, row_labels[1], 1),
                (sr_np, row_labels[2], 2),
            ]
            
            for img_np, lbl, row_idx in img_sets:
                ax = fig.add_subplot(gs[row_idx, i])
                ax.imshow(img_np, interpolation='lanczos')
                
                # Draw crop region rectangle on the main images
                rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=1.5, edgecolor=COLOR_CROP_BOX,
                                 facecolor='none', linestyle='--')
                ax.add_patch(rect)
                
                if i == 0:
                    ax.set_ylabel(lbl, fontsize=10, color=COLOR_TEXT, fontweight='semibold',
                                  fontfamily='serif', labelpad=8)
                if row_idx == 0:
                    ax.set_title(f"Sample {i+1}", fontsize=10, color=COLOR_TEXT,
                                 fontweight='semibold', fontfamily='serif', pad=8)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color(COLOR_BORDER)
                    spine.set_linewidth(0.5)
            
            # --- Row 4: Zoomed crop patches (GT vs SR side-by-side) ---
            ax_crop = fig.add_subplot(gs[3, i])
            hr_crop = hr_np[y1:y2, x1:x2]
            sr_crop = sr_np[y1:y2, x1:x2]
            
            # Side-by-side: GT | SR with a thin divider
            divider_width = 2
            combined = np.ones((crop_size, crop_size * 2 + divider_width, 3), dtype=np.float32)
            combined[:, :crop_size] = hr_crop
            combined[:, crop_size:crop_size + divider_width] = 0.85  # Light grey divider
            combined[:, crop_size + divider_width:] = sr_crop
            
            ax_crop.imshow(combined, interpolation='nearest')  # nearest to show pixel detail
            ax_crop.set_xticks([])
            ax_crop.set_yticks([])
            
            # Labels on the crop
            ax_crop.text(crop_size * 0.5, crop_size + 4, 'GT', fontsize=7,
                         color=COLOR_PSNR, ha='center', va='top', fontweight='bold', fontfamily='serif')
            ax_crop.text(crop_size * 1.5 + divider_width, crop_size + 4, 'SR', fontsize=7,
                         color=COLOR_LPIPS, ha='center', va='top', fontweight='bold', fontfamily='serif')
            
            if i == 0:
                ax_crop.set_ylabel(row_labels[3], fontsize=10, color=COLOR_TEXT, fontweight='semibold',
                                   fontfamily='serif', labelpad=8)
            for spine in ax_crop.spines.values():
                spine.set_color(COLOR_CROP_BOX)
                spine.set_linewidth(1.0)
        
        # --- Metrics panel (rightmost column, spanning all rows) ---
        ax_metrics = fig.add_subplot(gs[:, num_samples])
        ax_metrics.set_facecolor(COLOR_BG_METRIC)
        ax_metrics.set_xlim(0, 1)
        ax_metrics.set_ylim(0, 1)
        ax_metrics.axis('off')
        for spine in ax_metrics.spines.values():
            spine.set_visible(False)
        
        # Panel title
        ax_metrics.text(0.5, 0.97, "Validation Metrics", fontsize=13, color=COLOR_TITLE,
                        ha='center', va='top', fontweight='bold', fontfamily='serif',
                        transform=ax_metrics.transAxes)
        ax_metrics.axhline(y=0.95, xmin=0.1, xmax=0.9, color=COLOR_BORDER, linewidth=0.8)
        
        # Extended metric set: Y-PSNR, RGB-PSNR, SSIM, LPIPS, ColorDiff
        metric_names = ["PSNR-Y (dB)", "PSNR-RGB (dB)", "SSIM", "LPIPS", "ΔColor"]
        metric_colors = [COLOR_PSNR, COLOR_PSNR_RGB, COLOR_SSIM, COLOR_LPIPS, COLOR_COLORDIFF]
        metric_arrows = ["↑", "↑", "↑", "↓", "↓"]
        
        # Per-sample metric cards
        n_display = min(num_samples, len(per_image_metrics))
        card_height = min(0.22, 0.80 / max(n_display, 1))
        
        for s_idx in range(n_display):
            psnr_v, ssim_v, lpips_v, psnr_rgb_v, color_diff_v = per_image_metrics[s_idx]
            all_vals = [psnr_v, psnr_rgb_v, ssim_v, lpips_v, color_diff_v]
            y_start = 0.90 - s_idx * (card_height + 0.02)
            
            # Sample header
            ax_metrics.text(0.5, y_start, f"— Sample {s_idx + 1} —", fontsize=9,
                            color=COLOR_TEXT, ha='center', va='top', fontweight='semibold',
                            fontfamily='serif', fontstyle='italic',
                            transform=ax_metrics.transAxes)
            
            for m_i, (m_name, m_val, m_col, m_arr) in enumerate(zip(
                    metric_names, all_vals, metric_colors, metric_arrows)):
                y_pos = y_start - 0.028 * (m_i + 1)
                ax_metrics.text(0.08, y_pos, f"{m_arr}", fontsize=9, color=m_col,
                                ha='left', va='top', fontweight='bold',
                                transform=ax_metrics.transAxes)
                ax_metrics.text(0.17, y_pos, f"{m_name}:", fontsize=7.5, color=COLOR_TEXT,
                                ha='left', va='top', fontfamily='serif',
                                transform=ax_metrics.transAxes)
                ax_metrics.text(0.92, y_pos, f"{m_val:.4f}", fontsize=8.5, color=m_col,
                                ha='right', va='top', fontweight='bold',
                                fontfamily='monospace', transform=ax_metrics.transAxes)
        
        # Compute batch averages
        if len(per_image_metrics) > 1:
            avg_psnr = float(np.mean([m[0] for m in per_image_metrics[:n_display]]))
            avg_ssim = float(np.mean([m[1] for m in per_image_metrics[:n_display]]))
            avg_lpips = float(np.mean([m[2] for m in per_image_metrics[:n_display]]))
            avg_psnr_rgb = float(np.mean([m[3] for m in per_image_metrics[:n_display]]))
            avg_color_diff = float(np.mean([m[4] for m in per_image_metrics[:n_display]]))
            
            y_avg = 0.90 - n_display * (card_height + 0.02) - 0.02
            ax_metrics.axhline(y=y_avg + 0.015, xmin=0.1, xmax=0.9, color=COLOR_BORDER,
                               linewidth=0.6)
            ax_metrics.text(0.5, y_avg, "Batch Average", fontsize=9.5, color=COLOR_TITLE,
                            ha='center', va='top', fontweight='bold', fontfamily='serif',
                            transform=ax_metrics.transAxes)
            all_avg_vals = [avg_psnr, avg_psnr_rgb, avg_ssim, avg_lpips, avg_color_diff]
            for m_i, (m_name, m_val, m_col) in enumerate(zip(
                    metric_names, all_avg_vals, metric_colors)):
                y_pos = y_avg - 0.028 * (m_i + 1)
                ax_metrics.text(0.17, y_pos, f"{m_name}:", fontsize=7.5, color=COLOR_TEXT,
                                ha='left', va='top', fontfamily='serif',
                                transform=ax_metrics.transAxes)
                ax_metrics.text(0.92, y_pos, f"{m_val:.4f}", fontsize=8.5, color=m_col,
                                ha='right', va='top', fontweight='bold',
                                fontfamily='monospace', transform=ax_metrics.transAxes)
        
        # Legend at bottom of metrics panel
        ax_metrics.text(0.5, 0.06, "↑ higher is better", fontsize=8, color=COLOR_SSIM,
                        ha='center', va='center', fontfamily='serif',
                        transform=ax_metrics.transAxes)
        ax_metrics.text(0.5, 0.03, "↓ lower is better", fontsize=8, color=COLOR_LPIPS,
                        ha='center', va='center', fontfamily='serif',
                        transform=ax_metrics.transAxes)
        
        # Epoch badge
        ax_metrics.text(0.5, 0.11, f"Epoch {self.current_epoch}",
                        fontsize=11, color=COLOR_TITLE, ha='center', va='center',
                        fontweight='bold', fontfamily='serif',
                        transform=ax_metrics.transAxes,
                        bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                                  edgecolor=COLOR_TITLE, linewidth=1.2))
        
        fig.canvas.draw()
        img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(
            fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        return img_array

    def _self_ensemble(self, lr_img: torch.Tensor) -> torch.Tensor:
        """Self-ensemble (TTA): average predictions over 8 geometric transforms.
        Standard technique in SR papers to boost PSNR/SSIM by ~0.1-0.3 dB."""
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
                    
                    # Reverse transforms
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
        # Self-ensemble for best test metrics (paper-quality numbers)
        sr_img = self._self_ensemble(lr_img).float()
        inf_time = time.perf_counter() - start
        
        # Y-channel metrics (matches validation)
        hr_np = np.clip((hr_img.cpu().numpy().transpose(0, 2, 3, 1) + 1) / 2, 0, 1)
        sr_np = np.clip((sr_img.cpu().numpy().transpose(0, 2, 3, 1) + 1) / 2, 0, 1)
        
        border = 4
        psnr_vals, ssim_vals = [], []
        for i in range(hr_np.shape[0]):
            hr_y = self._rgb_to_ycbcr_y(hr_np[i])
            sr_y = self._rgb_to_ycbcr_y(sr_np[i])
            if border > 0:
                hr_y = hr_y[border:-border, border:-border]
                sr_y = sr_y[border:-border, border:-border]
            psnr_vals.append(peak_signal_noise_ratio(hr_y, sr_y, data_range=1.0))
            ssim_vals.append(structural_similarity(hr_y, sr_y, data_range=1.0))
        
        psnr = float(np.mean(psnr_vals))
        ssim = float(np.mean(ssim_vals))
        lpips = self.lpips(self.normalize_for_lpips(hr_img), self.normalize_for_lpips(sr_img)).cpu().item()
        
        result = {"test/PSNR": psnr, "test/SSIM": ssim, "test/LPIPS": lpips, "test/inference_time": inf_time}
        self.test_step_outputs.append(result)
        return result

    def on_test_epoch_end(self) -> None:
        if not self.test_step_outputs: return
        avg_res = {k: np.mean([x[k] for x in self.test_step_outputs]) for k in self.test_step_outputs[0].keys()}
        self.log_dict(avg_res, on_epoch=True, prog_bar=True)
        self.test_step_outputs.clear()
        
        # Log model complexity (for paper's efficiency table)
        total_params = sum(p.numel() for p in self.generator.parameters())
        trainable_params = sum(p.numel() for p in self.generator.parameters() if p.requires_grad)
        print(f"\n{'='*60}")
        print(f"Hi-MambaSR Model Complexity Report")
        print(f"{'='*60}")
        print(f"Generator Parameters: {total_params / 1e6:.2f}M")
        print(f"Trainable Parameters: {trainable_params / 1e6:.2f}M")
        print(f"Discriminator Parameters: {sum(p.numel() for p in self.discriminator.parameters()) / 1e6:.2f}M")
        print(f"{'='*60}\n")