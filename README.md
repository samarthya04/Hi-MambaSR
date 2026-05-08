# Hi-MambaSR: Hierarchical State-Space Refinement for Latent Diffusion Super-Resolution

<div align="center">
  <p><em>Official implementation of "Hi-MambaSR: Hierarchical State-Space Refinement for Latent Diffusion Super-Resolution" (IEEE TPAMI Submission).</em></p>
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

## Abstract
Hi-MambaSR is a hybrid generative framework designed for high-fidelity Single Image Super-Resolution (SISR). By integrating the linear-time complexity of Selective State-Space Models (SSMs) with the generative prior of Latent Diffusion Models (LDMs), the architecture achieves superior global contextual coherence and perceptual fidelity. Engineered for hardware-constrained environments, Hi-MambaSR enables training and inference of state-of-the-art diffusion models within a strict **6 GB VRAM** envelope.

## Key Technical Highlights

### 1. 4-Directional Selective State-Space Scanning
To overcome the inherent 1D sequential bias of Mamba SSMs in 2D spatial tasks, we implement a **4-directional scanning strategy** (Top-Bottom, Bottom-Top, Left-Right, Right-Left). This ensures the hidden state captures spatial dependencies across all fundamental axes, preserving geometric continuity in the latent space.

### 2. Hierarchical Transformer-SSM Hybrid
The denoising U-Net utilizes a hierarchical separation of duties:
*   **Localized Context**: Windowed Swin Transformer blocks handle high-frequency texture reconstruction at the encoder/decoder extremities.
*   **Global Context**: A Mamba2-based bottleneck manages long-range structural coherence via State-Space Duality (SSD) optimization.

### 3. Hardware-Aware Optimization Stack
*   **BFloat16 Mixed Precision**: Stable training with recursive SSM state updates.
*   **8-bit AdamW**: Quantized gradient momentum reduces optimizer memory footprint by ~75%.
*   **Gradient Checkpointing**: Strategically applied to heavy attention and scan blocks.
*   **Adaptive Fine-Tuning**: Automated control loop for plateau-aware learning rate decay and loss rebalancing.

---

## Project Structure

```
Hi-MambaSR/
├── Hi-MambaSR/                     # Core architecture package
│   ├── HiMambaSR.py                # LightningModule (Training/Validation Logic)
│   └── modules/
│       ├── UNet.py                 # Hybrid U-Net, SwinBlock, 4-Dir Mamba Bottleneck
│       ├── Diffusion.py            # Latent Diffusion Engine (DDPM/DDIM)
│       ├── Discriminator.py        # Relativistic PatchGAN (Bf16/SpectralNorm)
│       ├── FeatureExtractor.py     # Perceptual Loss (VGG-19)
│       └── VggLoss.py              # Utility loss functions
├── scripts/
│   ├── adaptive_finetune.py        # Adaptive training callback
│   ├── data_loader.py              # Multi-dataset pipeline (CelebA-HQ, DIV2K)
│   ├── model_config.py             # Hydra-to-PyTorch construction logic
│   └── utilis.py                   # Path and metric utilities
├── conf/                           # Hydra configuration profiles
├── figures/                        # Publication figures and qualitative grids
├── weights/                        # External weights and serialized model states
├── train_model.py                  # Training entry point
├── evaluate_model.py               # Inference and benchmark suite
├── generate_figures.py             # Automated visual comparison generator
├── get_data.sh                     # Dataset preparation script
└── README.md
```

---

## Installation & Setup

### Prerequisites
*   **OS**: Linux (Ubuntu recommended)
*   **Hardware**: NVIDIA GPU with ≥ 6 GB VRAM (Ampere architecture or newer for BFloat16)
*   **CUDA**: ≥ 11.8 (required for `mamba-ssm` kernels)

```bash
# Environment Setup
conda create -n himamba python=3.10 -y && conda activate himamba
pip install -r requirements-data.txt
pip install -r requirements-gpu.txt
```

### Dataset Preparation
We utilize **CelebA-HQ** for facial domain fidelity and standard benchmarks (Set5, Set14) for generalized SISR.
```bash
bash get_data.sh -c  # Download and prepare 4x downsampled CelebA-HQ
```

---

## Execution

### Training
The default configuration is optimized for 6 GB VRAM devices:
```bash
python train_model.py -cn config_mamba
```

### Evaluation & Benchmarking
Run the multi-dataset benchmark suite to generate PSNR/SSIM/LPIPS metrics:
```bash
python evaluate_model.py -cn config_mamba model.load_model=weights/best_model.pth
```

### Qualitative Comparison
To generate the visual comparison grid (including Vanilla GAN and Bicubic baselines):
```bash
python generate_figures.py model.load_model=weights/best_model.pth
```

---

## Acknowledgements
This implementation leverages the following open-source frameworks:
*   [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning) for scalable training.
*   [State-Spaces/Mamba](https://github.com/state-spaces/mamba) for selective scan kernels.
*   [HuggingFace Diffusers](https://github.com/huggingface/diffusers) for latent diffusion primitives.

## Citation
```bibtex
@article{chattree2026himambasr,
  author    = {Chattree, Samarthya Earnest},
  title     = {Hi-MambaSR: Hierarchical State-Space Refinement for Latent Diffusion Super-Resolution},
  journal   = {IEEE Transactions on Pattern Analysis and Machine Intelligence (Under Review)},
  year      = {2026}
}
```
