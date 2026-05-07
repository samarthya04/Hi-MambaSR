# Hi-MambaSR

### Hierarchical State-Space Refinement for Latent Diffusion Super-Resolution

<div align="center">
  <p><em>A hybrid framework unifying Latent Denoising Diffusion, Relativistic GANs, Swin Transformers, and Mamba State-Space Models for high-fidelity single-image super-resolution — engineered to train end-to-end on 6 GB consumer GPUs.</em></p>
</div>

<div align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://lightning.ai/docs/pytorch/stable/"><img src="https://img.shields.io/badge/Lightning-2.2%2B-792ee5?logo=pytorch-lightning&logoColor=white" alt="PyTorch Lightning"></a>
  <a href="https://hydra.cc/"><img src="https://img.shields.io/badge/Config-Hydra_1.3-89b8cd" alt="Hydra"></a>
  <a href="https://wandb.ai/"><img src="https://img.shields.io/badge/Tracking-W%26B-FFBE00?logo=weightsandbiases&logoColor=black" alt="Weights & Biases"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</div>

---

## Overview

**Hi-MambaSR** proposes a multi-paradigm generator that operates entirely in the latent space of a pre-trained variational autoencoder. The denoising backbone is a `UNet2DModel` whose deepest encoder stage, mid-block, and deepest decoder stage are augmented with:

| Injection Point | Module | Role |
|---|---|---|
| Deepest encoder block | **SwinBlock** (Flash-Attention, windowed shifted self-attention) | Captures precise local high-frequency textures |
| Mid-block | **HiMambaBottleneck** (bi-directional Mamba SSM + parallel spatial gate) | Linear-complexity global structural coherence |
| Deepest decoder block | **SwinBlock** | Reconstructs fine detail from skip connections |

A **Relativistic Patch-GAN discriminator** with Spectral Normalisation and Instance Normalisation drives adversarial training, while a multi-scale **VGG-19 perceptual loss** (with gradient checkpointing) and a **Sobel edge-aware loss** guide the generator toward natural image manifolds.

A **pixel-space residual skip** (bicubic up-sample + VAE residual) bypasses autoencoder blurring, and the inference trajectory is fully config-driven through `diffusion.validation_timesteps`, `diffusion.validation_posterior_type`, and `evaluation.use_self_ensemble`.

<div align="center">
  <img src="figures/himambasr_architecture.png" width="85%" alt="Hi-MambaSR Architecture">
  <p><em>Figure 1 — End-to-end Hi-MambaSR pipeline: LR → Latent Encoding → Hybrid UNet Denoising → Latent Decoding + Pixel Residual → SR output.</em></p>
</div>

---

## Key Contributions

1. **6 GB VRAM-Hardened Training Pipeline**
   - Micro-batch size of 2 with gradient accumulation of 8 (effective batch = 16).
   - **8-bit Adam** (`bitsandbytes.optim.AdamW8bit`) reduces optimizer state memory by ~75%.
   - Targeted gradient checkpointing in SwinBlocks, Mamba SSM bottleneck, and the UNet backbone.
   - Sequential micro-batch VAE decoding with cached outputs to minimise redundant decode calls.
   - Frozen VAE + LPIPS backbone eliminates gradient storage for ~86M non-trainable parameters.

2. **Stable Mamba Integration**
   - RMSNorm replaces LayerNorm to prevent mixed-precision instability in the SSM state matrix.
   - Linear warmup (10 % of total epochs) + global gradient clipping (norm ≤ 1.0) to suppress exploding gradients.

3. **Hybrid Attention–SSM Bottleneck**
   - Swin Transformer blocks at the deepest U-Net level for localised pixel-precise attention.
   - Bi-directional Mamba selective scan for *O(n)* global context — fused with a learnable spatial gating branch.

4. **Small-Batch GAN Stability**
   - Instance Normalisation in the discriminator prevents batch-statistics collapse at batch size 2–4.
   - Spectral Normalisation enforces Lipschitz continuity across all convolutional layers.
   - R1 Gradient Penalty stabilizes the discriminator training dynamics on high-frequency manifolds.

5. **Accelerated, Config-Driven Inference & Reliability**
   - 500-step cosine DDPM training schedule properly sub-sampled to configurable DDIM trajectories.
   - Auto-resumable dataloaders track dataset iteration state without physical worker overhead, allowing flawless mid-epoch resumptions.
   - Automatic CPU fallback support for development and debugging on headless non-GPU environments.

<div align="center">
  <img src="figures/himamba_bottleneck_detail.png" width="70%" alt="HiMamba Bottleneck Detail">
  <p><em>Figure 2 — HiMambaBottleneck: RMSNorm → Bi-directional SSM ⊕ Sigmoid-gated DWConv → Learnable residual scale.</em></p>
</div>

---

## Project Structure

```
Hi-MambaSR/
├── Hi-MambaSR/                     # Core model package
│   ├── HiMambaSR.py                # PyTorch Lightning module (training, validation, test loops)
│   └── modules/
│       ├── UNet.py                 # HybridUNet, SwinBlock, MultiHeadSelectiveScan, HiMambaBottleneck
│       ├── Diffusion.py            # DDPM/DDIM noise schedules & sampling loops
│       ├── Discriminator.py        # Relativistic PatchGAN + ResNet50 discriminator (ablation)
│       ├── FeatureExtractor.py     # Multi-scale VGG-19 perceptual loss
│       └── VggLoss.py              # Single-scale Conv4_4 VGG loss (alternative)
├── scripts/
│   ├── adaptive_finetune.py        # Plateau-aware adaptive fine-tuning callback
│   ├── data_loader.py              # CelebA-HQ / DIV2K data pipeline
│   ├── model_config.py             # Model & component construction from Hydra config
│   ├── run_benchmark_matrix.py     # Canonical benchmark sweep runner
│   ├── run_ablation_matrix.py      # Canonical ablation sweep runner
│   └── utilis.py                   # Path & naming utilities
├── conf/
│   ├── config_mamba.yaml           # Default 6 GB-optimised Hydra configuration
│   ├── config_mamba_kaggle.yaml    # Kaggle T4 cloud configuration
│   └── ablation_*.yaml             # Ablation-specific config overrides
├── train_model.py                  # Training entry point
├── evaluate_model.py               # Multi-step evaluation suite
├── generate_figures.py             # Publication figure generation
├── get_data.sh                     # Automated dataset download & LR generation
├── requirements-gpu.txt            # GPU training dependencies
├── requirements-data.txt           # Data-processing dependencies
├── CONFIGS.md                      # Configuration parameter reference
├── RESULTS.md                      # Results workflow documentation
├── ABLATIONS.md                    # Ablation matrix documentation
└── LICENSE
```

---

## Getting Started

### Prerequisites

| Requirement | Version |
|---|---|
| Python | ≥ 3.9 (tested on 3.10) |
| PyTorch | ≥ 2.0 (`torch.compile`, Flash Attention) |
| CUDA | ≥ 11.8 (required by `mamba-ssm`) |
| GPU VRAM | ≥ 6 GB |

### Installation

```bash
# Clone the repository
git clone https://github.com/samarthya04/Hi-MambaSR.git
cd Hi-MambaSR

# Create a conda environment
conda create -n himamba python=3.10 -y
conda activate himamba

# Install data-processing dependencies
pip install -r requirements-data.txt

# Install GPU/training dependencies (installs PyTorch, Lightning, Mamba, etc.)
pip install -r requirements-gpu.txt

# Authenticate with Weights & Biases
wandb login
```

### Dataset Preparation

Hi-MambaSR uses **CelebA-HQ** by default for face-centric experiments. The evaluation stack also supports standard SISR benchmark datasets such as `Set5`, `Set14`, `BSD100`, `Urban100`, and `Manga109`.

```bash
bash get_data.sh -c
```

The script will:
1. Download the HQ dataset via the Kaggle API.
2. Organise images into `data/{train,val,test}/` splits.
3. Generate the corresponding 4× down-sampled LR images.

> **Note:** Ensure the Kaggle CLI is configured (`~/.kaggle/kaggle.json`) before running.

---

## Usage

### Training

All hyper-parameters are managed declaratively through [Hydra](https://hydra.cc/). The default configuration targets 6 GB VRAM GPUs:

```bash
python train_model.py -cn config_mamba
```

Key default settings (see [`conf/config_mamba.yaml`](conf/config_mamba.yaml)):

| Parameter | Value | Rationale |
|---|---|---|
| `dataset.batch_size` | 2 | Fits within 6 GB VRAM |
| `trainer.accumulate_grad_batches` | 8 | Effective batch size = 16 |
| `trainer.precision` | `bf16-mixed` | Reduces memory; stable with RMSNorm |
| `trainer.optimizer_8bit` | `true` | 8-bit Adam via bitsandbytes (~75% optimizer memory savings) |
| `trainer.gradient_clip_val` | 1.0 | Prevents Mamba state-matrix divergence |
| `trainer.check_val_every_n_epoch` | 5 | Reduces validation overhead |
| `diffusion.timesteps` | 500 | Balanced quality/speed for training |
| `diffusion.beta_type` | `cosine` | Smoother noise schedule for latent diffusion |
| `checkpoint.monitor` | `val_LPIPS` | Optimises for perceptual fidelity |
| `finetune.enabled` | `true` | Auto-finetunes when validation plateaus |

#### Resuming from Checkpoint

```yaml
# conf/config_mamba.yaml
trainer:
  resume_from_checkpoint: "models/checkpoints/last.ckpt"
```

#### Adaptive Fine-Tuning (Automatic)

Hi-MambaSR includes an automatic fine-tuning mechanism. When `finetune.enabled: true` (default), the system monitors `val_LPIPS` during training. If the metric fails to improve for `patience` consecutive validation checks, it automatically:

1. Reloads the best checkpoint weights (including EMA).
2. Reduces the learning rate by `lr_decay_factor` (default: ×0.5).
3. Shifts loss weights toward GT fidelity (lower perceptual, higher color/edge/FFT).

This can trigger up to `max_triggers` times (default: 3), progressively tightening the model.

```yaml
finetune:
  enabled: true
  monitor: 'val_LPIPS'
  patience: 3
  lr_decay_factor: 0.5
  min_lr: 1.0e-6
  max_triggers: 3
  adjust_loss_weights: true
```

```bash
python train_model.py -cn config_mamba
```

### Evaluation

```bash
python evaluate_model.py -cn config_mamba
```

Before running, set the model path and evaluation sweep in `conf/config_mamba.yaml`:

```yaml
model:
  load_model: "models/checkpoints/<your_best_checkpoint>.ckpt"
evaluation:
  mode: 'all'                          # 'all' | 'steps' | 'posterior'
  steps: [25, 50]                      # Timestep configurations to sweep
  posteriors: ['ddim']                 # Posterior types to sweep
  use_self_ensemble: true              # Toggle x8 self-ensemble
  benchmark_datasets: ['set5', 'set14', 'bsd100', 'urban100', 'manga109']
  benchmark_scales: [2, 3, 4]
  results_file: 'evaluation_results/hi_mambasr_benchmarks.csv'
```

The evaluation suite will:
- Run inference across every `(posterior, steps)` combination.
- Sweep dataset/scale benchmark matrices from the same config.
- Export metrics (PSNR, SSIM, LPIPS) to a CSV file.
- Log comparative bar-charts to Weights & Biases.

Canonical benchmark command:

```bash
python scripts/run_benchmark_matrix.py --checkpoint models/checkpoints/last.ckpt
```

Canonical ablation command:

```bash
python scripts/run_ablation_matrix.py --checkpoint models/checkpoints/last.ckpt
```

### Publication Figures

```bash
python generate_figures.py
```

Generates architecture diagrams, bottleneck schematics, and VRAM comparison charts to `figures/`.

---

## Architecture Details

### Generator — `HybridUNet`

```
Input: [x_t ∣ z_lr] ∈ ℝ^{B×8×H×W}         (noisy latent ∥ LR latent)
  │
   ├─ Encoder (UNet2DModel down_blocks)
   │     └── Deepest block wrapped with SwinBlock (Flash-Attention, window 8, shift 4)
   │
   ├─ Mid-Block → HiMambaBottleneck
   │     ├── RMSNorm
   │     ├── 4-direction Mamba2 SSD scan (d_state=64, d_conv=4, chunk_size=256)
   │     ├── Sigmoid-gated DWConv spatial branch
   │     ├── Optional channel attention
   │     └── Learnable residual scale (initialised to 0)
   │
   └─ Decoder (UNet2DModel up_blocks)
         └── Deepest block wrapped with SwinBlock
        
Output: ε̂ ∈ ℝ^{B×4×H×W}                   (predicted noise)
```

### Discriminator — `Discriminator`

- **Type:** Relativistic PatchGAN (`BCEWithLogitsLoss`)
- **Input:** Concatenated `[SR ∣ LR]` or `[HR ∣ LR]` (6 channels)
- **Normalisation:** InstanceNorm2d (affine) + SpectralNorm on all convolutions
- **Channels:** `[64, 128, 256]` → AdaptiveAvgPool → `1×1` logit

### Loss Function

```
L_total = L_content + α_p · (L_LPIPS + L_VGG) + α_adv · L_adv + α_c · L_color + α_e · L_edge + α_lat · L_lat_reg + α_fft · L_fft

L_content     = L1(z_SR, z_HR)                              (latent-space reconstruction)
L_LPIPS       = LPIPS(SR, HR)                                (direct perceptual similarity)
L_VGG         = Σ_k w_k · L1(VGG_k(SR), VGG_k(HR))          (k ∈ {conv1_2 … conv5_4})
L_color       = L1(SR, HR)                                  (pixel-space RGB color fidelity)
L_edge        = L1(Sobel(SR), Sobel(HR))                     (edge preservation)
L_lat_reg     = mean(|z_SR|)                                 (soft latent regularisation)
L_fft         = focal L1 in Fourier magnitude space          (high-frequency sharpness)
L_adv         = relativistic conditional GAN loss            (generator and discriminator)
```

### Diffusion Engine

| Property | Training | Inference |
|---|---|---|
| Schedule | Cosine β, 500 steps | Sub-sampled from training schedule |
| Posterior | DDPM (stochastic) | DDIM (deterministic, config-driven steps) |
| Latent space | AutoencoderKL (frozen) | Same encoder; micro-batch decoder |

---

## Metrics

The framework evaluates on the **Y channel** (YCbCr) following standard SR conventions:

| Metric | Description | Target |
|---|---|---|
| **PSNR** | Peak Signal-to-Noise Ratio (dB) | ↑ Higher is better |
| **SSIM** | Structural Similarity Index | ↑ Higher is better |
| **LPIPS** | Learned Perceptual Image Patch Similarity | ↓ Lower is better |

Self-ensemble (8-fold geometric TTA) is supported at test time for an additional ~0.1–0.3 dB PSNR gain.

---

## Configuration Reference

See [`CONFIGS.md`](CONFIGS.md) for a complete parameter-by-parameter reference of all Hydra configuration options.

---

## Reproducibility

- Global random seed is fixed at `42` via `seed_everything(42, workers=True)`.
- `torch.set_float32_matmul_precision('medium')` is enabled for Ampere+ GPU acceleration.
- `deterministic=False` is used because `deterministic=True` is incompatible with Flash Attention and Mamba CUDA kernels.

---

## Acknowledgements

This work builds upon foundational research from:

- **Mamba: Linear-Time Sequence Modelling with Selective State Spaces** — Gu & Dao, 2023
- **Swin Transformer: Hierarchical Vision Transformer using Shifted Windows** — Liu et al., 2021
- **High-Resolution Image Synthesis with Latent Diffusion Models** — Rombach et al., 2022
- **Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data** — Wang et al., 2021
- **Improved Denoising Diffusion Probabilistic Models** — Nichol & Dhariwal, 2021

We also acknowledge the open-source ecosystems of [🤗 Diffusers](https://github.com/huggingface/diffusers), [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning), and [mamba-ssm](https://github.com/state-spaces/mamba).

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## Citation

If you find Hi-MambaSR useful in your research, please consider citing:

```bibtex
@software{chattree2026himambasr,
  author    = {Chattree, Samarthya Earnest},
  title     = {{Hi-MambaSR}: Hierarchical State-Space Refinement for Latent Diffusion Super-Resolution},
  year      = {2026},
  url       = {https://github.com/samarthya04/Hi-MambaSR}
}
```
