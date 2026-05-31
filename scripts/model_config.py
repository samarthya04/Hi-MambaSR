"""Model factory for Hi-MambaSR architecture initialization.

Handles component construction and weight loading for training and
evaluation modes.  All architectural components are imported here
to keep the rest of the codebase import-agnostic.
"""

import os
import sys
import torch
from diffusers import AutoencoderKL, AutoencoderTiny

# ---------------------------------------------------------------------------
# Path resolution – the inner ``Hi-MambaSR/`` package lives one level below
# the repository root.  We add both the root and the package directory to
# ``sys.path`` so that the ``modules.*`` and ``HiMambaSR`` imports resolve
# regardless of the caller's working directory.
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))

for _p in (_ROOT_DIR, os.path.join(_ROOT_DIR, "Hi-MambaSR")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Component imports
# ---------------------------------------------------------------------------
from modules.Diffusion import Diffusion as Diffusion_engine
from modules.Discriminator import Discriminator as Discriminator_engine
from modules.FeatureExtractor import FeatureExtractor as FeatureExtractor_engine
from modules.UNet import UNet as HybridUNet_backbone
from modules.VggLoss import VGGLoss as VGGLoss_engine
from HiMambaSR import HiMambaSR


# ---------------------------------------------------------------------------
# VAE loader
# ---------------------------------------------------------------------------

def get_vae(vae_type: str = "VAE", device: str = "cuda"):
    """Load the pre-trained Variational Autoencoder for latent projection.

    Parameters
    ----------
    vae_type : str
        ``"VAE"`` for the StabilityAI MSE-tuned VAE (recommended for
        maximum fidelity) or ``"TinyVAE"`` for the TAESD variant used
        during rapid prototyping.
    device : str
        Target device (used only for error messages; the caller moves
        the model to the correct device later).

    Returns
    -------
    diffusers.AutoencoderKL or diffusers.AutoencoderTiny
        Frozen VAE with ``scaling_factor`` guaranteed in its config.
    """
    if vae_type == "TinyVAE":
        vae = AutoencoderTiny.from_pretrained("madebyollin/taesd")
    else:
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")

    # Ensure the scaling factor is available via ``vae.config``.
    if not hasattr(vae.config, "scaling_factor") or vae.config.scaling_factor is None:
        vae.config.scaling_factor = 0.18215

    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    return vae


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------

def model_selection(cfg, device: str):
    """Construct and optionally load a Hi-MambaSR model from *cfg*.

    Parameters
    ----------
    cfg : omegaconf.DictConfig
        Hydra configuration tree.
    device : str
        ``"cuda"`` or ``"cpu"``.

    Returns
    -------
    HiMambaSR
        Initialised ``LightningModule`` ready for training or evaluation.
    """
    if cfg.model.name != "Hi-MambaSR":
        raise ValueError(
            f"Unknown model '{cfg.model.name}'.  "
            f"This codebase only supports 'Hi-MambaSR'."
        )

    return _initialize_model(cfg, device)


def _initialize_model(cfg, device: str):
    """Assemble all sub-modules and return the ``LightningModule``."""

    # 1. Latent projector (VAE) ------------------------------------------------
    autoencoder = get_vae(cfg.autoencoder, device)

    # 2. Discriminator ---------------------------------------------------------
    discriminator = Discriminator_engine(
        in_channels=cfg.discriminator.in_channels,
        channels=cfg.discriminator.channels,
    )

    # 3. Denoising backbone (Hybrid Swin–Mamba U-Net) --------------------------
    unet = HybridUNet_backbone(cfg.unet)

    # 4. Diffusion schedule ----------------------------------------------------
    diffusion = Diffusion_engine(
        timesteps=cfg.diffusion.timesteps,
        beta_type=cfg.diffusion.beta_type,
        posterior_type=cfg.diffusion.posterior_type,
    )

    # 5. Perceptual loss -------------------------------------------------------
    vgg_loss = None
    if cfg.use_perceptual_loss:
        if cfg.feature_extractor:
            vgg_loss = FeatureExtractor_engine()
        else:
            vgg_loss = VGGLoss_engine()

    # 6. Assemble LightningModule ----------------------------------------------
    model_kwargs = dict(
        ae=autoencoder,
        discriminator=discriminator,
        unet=unet,
        diffusion=diffusion,
        learning_rate=cfg.model.lr,
        alfa_perceptual=cfg.model.alfa_perceptual,
        alfa_adv=cfg.model.alfa_adv,
        alfa_color=cfg.model.get("alfa_color", 0.1),
        alfa_edge=cfg.model.get("alfa_edge", 0.05),
        alfa_lat_reg=cfg.model.get("alfa_lat_reg", 5e-4),
        alfa_fft=cfg.model.get("alfa_fft", 0.05),
        ema_decay=cfg.model.get("ema_decay", 0.999),
        validation_timesteps=cfg.diffusion.get("validation_timesteps", 50),
        validation_posterior_type=cfg.diffusion.get(
            "validation_posterior_type", "ddim"
        ),
        use_self_ensemble=cfg.evaluation.get("use_self_ensemble", True),
        accumulate_grad_batches=cfg.trainer.get("accumulate_grad_batches", 16),
        gradient_clip_val=cfg.trainer.get("gradient_clip_val", 1.0),
        validation_save_dir=cfg.get("outputs", {}).get(
            "validation_dir", "outputs/validations"
        ),
        scale=cfg.dataset.get("scale", 4),
        vgg_loss=vgg_loss,
        optimizer_8bit=cfg.trainer.get("optimizer_8bit", False),
        r1_gamma=cfg.model.get("r1_gamma", 10.0),
        d_train_ratio=cfg.model.get("d_train_ratio", 2),
        r1_interval=cfg.model.get("r1_interval", 16),
    )

    model = HiMambaSR(**model_kwargs)

    # 7. Optional weight loading -----------------------------------------------
    if cfg.model.load_model:
        m_path = cfg.model.load_model
        _, ext = os.path.splitext(m_path)
        print(f"Loading pre-trained state from {m_path} …")

        if ext == ".pth":
            state_dict = torch.load(m_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
        elif ext == ".ckpt":
            model = HiMambaSR.load_from_checkpoint(
                m_path,
                map_location=device,
                strict=False,
                **model_kwargs,
            )
        else:
            raise ValueError(f"Unsupported weight format: {ext}")

    return model