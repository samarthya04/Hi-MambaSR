# Hi-MambaSR: Hierarchical State-Space Refinement for Latent Diffusion Super-Resolution

<div align="center">
  <p><em>Official PyTorch implementation</em></p>
  <p>
    <strong>Samarthya Earnest Chattree</strong><br>
    IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI) — Under Review
  </p>
</div>

<div align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://lightning.ai/docs/pytorch/stable/"><img src="https://img.shields.io/badge/Lightning-2.2%2B-792ee5?logo=pytorch-lightning&logoColor=white" alt="Lightning"></a>
  <a href="https://github.com/state-spaces/mamba"><img src="https://img.shields.io/badge/Mamba2-SSD-00897B" alt="Mamba2"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</div>

---

## Abstract

**Hi-MambaSR** is a single-image super-resolution (SISR) framework that integrates **Selective State-Space Models (Mamba2)** into a **Latent Diffusion** backbone.  The architecture introduces a **Hierarchical Closed-Loop Optimisation Controller** that treats training as a controlled stabilisation problem, navigating a multi-objective Pareto frontier of perception and distortion.  Hi-MambaSR achieves state-of-the-art perceptual realism while maintaining rigorous structural integrity — all within a strict **6 GB VRAM** envelope on consumer-grade GPUs.

### Key Contributions

| # | Contribution | Details |
|---|---|---|
| 1 | **Hybrid Swin–Mamba U-Net** | Mamba2 bottleneck with 4-directional spatial scanning for linear-time global context; Swin Transformer blocks at deep levels for local texture refinement. |
| 2 | **Closed-Loop Optimisation** | Autonomous controller monitoring adversarial gradient ratios, oscillation scores, and EMA divergence to dynamically shift loss weights across training phases. |
| 3 | **Pareto Checkpoint Archive** | Non-dominated frontier tracking across PSNR, SSIM, LPIPS, and HFEN for multi-objective model selection. |
| 4 | **6 GB VRAM Training** | 8-bit AdamW, BF16 mixed precision, CPU-side EMA, sequential micro-batch decoding, and gradient checkpointing. |

---

## Repository Structure

```
Hi-MambaSR/
├── Hi-MambaSR/                  # Core architecture package
│   ├── HiMambaSR.py             # LightningModule — training, validation, and inference logic
│   └── modules/
│       ├── UNet.py              # Hybrid U-Net with Mamba2 bottleneck and Swin Transformer
│       ├── Diffusion.py         # DDPM / DDIM latent diffusion engine
│       ├── Discriminator.py     # Relativistic PatchGAN with spectral normalisation
│       ├── FeatureExtractor.py  # Multi-scale VGG-19 perceptual loss
│       └── VggLoss.py           # Single-layer VGG-19 perceptual loss
├── scripts/
│   ├── adaptive_finetune.py     # Hierarchical closed-loop optimisation controller
│   ├── data_loader.py           # Multi-dataset data pipeline
│   ├── model_config.py          # Model factory and weight loading
│   ├── exceptions.py            # Custom exception classes
│   ├── utils.py                 # Versioned model path utilities
│   └── data_scripts/            # Dataset partitioning helpers
├── conf/                        # Hydra YAML configurations
│   ├── config_mamba.yaml        # Primary training / evaluation config
│   ├── ablation_*.yaml          # Ablation study configs
│   └── config_benchmark_standard.yaml
├── figures/                     # Publication figures
├── train_model.py               # Training entry point
├── evaluate_model.py            # Evaluation / benchmarking entry point
├── get_data.sh                  # Dataset download and preparation
├── requirements.txt             # Python dependencies
├── main.tex                     # Paper source (LaTeX)
├── references.bib               # BibTeX references
└── LICENSE
```

---

## Getting Started

### 1. Prerequisites

| Requirement | Minimum |
|---|---|
| **GPU** | NVIDIA with ≥ 6 GB VRAM (Ampere+ recommended for BF16) |
| **CUDA** | ≥ 11.8 |
| **Python** | 3.10 |
| **OS** | Linux (Ubuntu 20.04+) |

### 2. Environment Setup

```bash
# Create and activate a conda environment
conda create -n himamba python=3.10 -y
conda activate himamba

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install all dependencies
pip install -r requirements.txt
```

> **Note on Mamba2:** The `mamba-ssm` package requires a CUDA-capable GPU for compilation.  If compilation fails, ensure that your CUDA toolkit version matches your PyTorch CUDA version and that `nvcc` is on your PATH.

### 3. Dataset Preparation

The project supports multiple standard SR benchmarks.  Use the provided download script:

```bash
# Download CelebA-HQ (primary training set)
bash get_data.sh --celeba

# Download evaluation benchmarks
bash get_data.sh --set14
bash get_data.sh --urban100

# Additional datasets (optional)
bash get_data.sh --div2k     # DIV2K
bash get_data.sh --realsr    # RealSR v3
bash get_data.sh --imagenet  # ImageNet (requires manual access)
```

After downloading, datasets are automatically split into `train/`, `val/`, and `test/` under `data/`.  The expected directory layout:

```
data/
├── celeb/
│   ├── train/val/test/
│   │   └── X4/
│   │       ├── HR/    ← Ground-truth high-resolution images
│   │       └── LR/    ← Bicubic-downsampled low-resolution images
├── Set14/
│   └── X4/
│       ├── HR/
│       └── LR/
└── ...
```

---

## Training

### Standard Training

```bash
python train_model.py -cn config_mamba
```

This launches the full training pipeline with:
- **8-bit AdamW** for memory-efficient optimisation
- **BF16 mixed precision** for speed
- **Cosine LR scheduling** with linear warmup
- **Adaptive fine-tuning** (auto-triggers on validation plateau)
- **Weights & Biases** logging (optional; configure `wandb` section in config)
- **Periodic checkpointing** every 500 steps

### Resuming from a Checkpoint

```bash
python train_model.py -cn config_mamba trainer.resume_from_checkpoint=models/checkpoints/last.ckpt
```

### Key Configuration Options

All parameters are in `conf/config_mamba.yaml`.  Common overrides:

```bash
# Change dataset
python train_model.py -cn config_mamba dataset.name=div2k

# Adjust batch size for different VRAM
python train_model.py -cn config_mamba dataset.batch_size=1

# Disable W&B logging (train offline)
python train_model.py -cn config_mamba wandb.project=null

# Change scale factor
python train_model.py -cn config_mamba dataset.scale=2
```

### Training Outputs

| Output | Location |
|---|---|
| Checkpoints | `models/checkpoints/` |
| CSV logs | `logs/csv_logs/` |
| Validation snapshots | `outputs/validations/` |
| W&B dashboard | Online at wandb.ai |

---

## Evaluation

### Benchmark Evaluation

```bash
python evaluate_model.py -cn config_mamba \
    model.load_model=models/checkpoints/last.ckpt \
    mode=test
```

### Full Benchmark Sweep

The default configuration evaluates across all standard benchmarks (Set5, Set14, BSD100, Urban100, Manga109) at scales ×2, ×3, ×4 using DDIM sampling with 25 steps:

```bash
python evaluate_model.py -cn config_mamba \
    model.load_model=models/checkpoints/last.ckpt
```

Results are saved to `evaluation_results/hi_mambasr_benchmarks.csv`.

### Inference on Custom Images

To generate super-resolved outputs on arbitrary images, set the mode to `test` and point the dataset paths to your custom directory:

```bash
python evaluate_model.py -cn config_mamba \
    model.load_model=weights/best_model.pth \
    mode=test \
    dataset.name=set14
```

---

## Ablation Studies

Ablation configurations are provided in `conf/ablation_*.yaml`:

```bash
# Without Mamba2 bottleneck
python train_model.py -cn ablation_no_mamba

# Without Swin Transformer blocks
python train_model.py -cn ablation_no_swin

# Without FFT frequency loss
python train_model.py -cn ablation_no_fft

# Without adversarial training
python train_model.py -cn ablation_no_gan

# Without test-time augmentation
python train_model.py -cn ablation_no_tta
```

---

## Model Architecture

```
Input: LR image (H×W×3)
  │
  ├─── VAE Encoder ──→ LR latent (H/8 × W/8 × 4)
  │                          │
  │                    ┌─────┴─────┐
  │                    │  Diffusion │ ←── Gaussian noise schedule
  │                    │  Forward   │     (cosine β, T=500)
  │                    └─────┬─────┘
  │                          │
  │              ┌───────────┴───────────┐
  │              │   Hybrid U-Net        │
  │              │  ┌─────────────────┐  │
  │              │  │ Encoder (×4)    │  │
  │              │  │  Conv + GroupNorm│  │
  │              │  │  + Swin @ L4    │  │
  │              │  ├─────────────────┤  │
  │              │  │ Bottleneck      │  │
  │              │  │  Mamba2 (4-dir) │  │
  │              │  │  + SE Attention │  │
  │              │  ├─────────────────┤  │
  │              │  │ Decoder (×4)    │  │
  │              │  │  + Swin @ L4    │  │
  │              │  └─────────────────┘  │
  │              └───────────┬───────────┘
  │                          │
  │                    Predicted x̂₀ latent
  │                          │
  └─── VAE Decoder ──→ SR image (4H × 4W × 3)
```

---

## Hardware Requirements

The framework is designed for consumer-grade GPUs.  Measured peak VRAM:

| GPU | Batch Size | Grad Accum | Peak VRAM |
|---|---|---|---|
| RTX 4050 (6 GB) | 2 | 8 | ~5.2 GB |
| RTX 3060 (6 GB) | 2 | 8 | ~5.4 GB |
| RTX 4060 (8 GB) | 4 | 4 | ~6.8 GB |

> **Note:** Inference uses significantly less memory.  A single image can be super-resolved with < 3 GB VRAM.

---

## Citation

```bibtex
@article{chattree2026himambasr,
  author    = {Chattree, Samarthya Earnest},
  title     = {{Hi-MambaSR}: Hierarchical State-Space Refinement for
               Latent Diffusion Super-Resolution},
  journal   = {IEEE Transactions on Pattern Analysis and Machine
               Intelligence},
  year      = {2026},
  note      = {Under Review}
}
```

## Acknowledgements

- [Mamba / Mamba2 (SSD)](https://github.com/state-spaces/mamba) — linear-time sequence modelling.
- [SwinIR](https://github.com/JingyunLiang/SwinIR) — windowed self-attention for image restoration.
- [HuggingFace Diffusers](https://github.com/huggingface/diffusers) — latent diffusion infrastructure.
- [StabilityAI SD-VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) — pre-trained variational autoencoder.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
# Hi-MambaSR
