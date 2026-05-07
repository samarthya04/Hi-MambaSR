"""
Hi-MambaSR v2: Hierarchical State-Space Refinement for Latent Diffusion Super-Resolution.
Upgraded to Mamba2 (SSD) for ~2x faster training with lower memory via chunked computation.
Ultra-Optimized for 6GB VRAM: Flash Attention + Activation Checkpointing + Mamba2 SSD.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from diffusers.models.unets import UNet2DModel
from mamba_ssm import Mamba2
from typing import List, Union


class RMSNorm(nn.Module):
    """Root Mean Square Normalization for stabilizing State-Space models."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class SwinBlock(nn.Module):
    """
    Optimized Swin Transformer Block.
    Uses Flash Attention and Gradient Checkpointing to survive low VRAM environments.
    """
    def __init__(self, dim: int, num_heads: int = 8, window_size: int = 8, shift_size: int = 4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 4, dim),
            nn.Dropout(0.1),
        )

    def _attention_block(self, x, H, W):
        """Internal function for checkpointing attention mechanism."""
        B, Hp, Wp, C = x.shape
        # Cyclic Shift
        if self.shift_size > 0:
            actual_shift = self.shift_size % self.window_size
            x = torch.roll(x, shifts=(-actual_shift, -actual_shift), dims=(1, 2))

        # Partition
        x = x.view(B, Hp // self.window_size, self.window_size, Wp // self.window_size, self.window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.window_size * self.window_size, C)

        # QKV Split
        qkv = self.qkv(windows).reshape(-1, self.window_size * self.window_size, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Memory Efficient Scaled Dot Product Attention (Flash Attention)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(-1, self.window_size, self.window_size, C)
        attn_out = self.proj(attn_out)

        # Reverse
        x = attn_out.view(B, Hp // self.window_size, Wp // self.window_size, self.window_size, self.window_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, C)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(actual_shift, actual_shift), dims=(1, 2))
        
        return x[:, :H, :W, :].contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        shortcut = x
        x = x.permute(0, 2, 3, 1) # To B, H, W, C
        x = self.norm1(x)

        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        
        # Apply Gradient Checkpointing to the memory-heavy attention part
        x = checkpoint(self._attention_block, x, H, W, use_reentrant=False)

        x = x.permute(0, 3, 1, 2) + shortcut 
        
        # FFN
        res = x
        x = self.norm2(x.permute(0, 2, 3, 1))
        x = res + self.mlp(x).permute(0, 3, 1, 2)
        return x


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation channel attention for adaptive feature recalibration.
    Lightweight (two FC layers) — negligible VRAM overhead but improves feature selection."""
    def __init__(self, dim: int, reduction: int = 8):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, max(dim // reduction, 8)),
            nn.GELU(),
            nn.Linear(max(dim // reduction, 8), dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        w = self.attention(x).view(B, C, 1, 1)
        return x * w


class MultiDirectionalMamba2Scan(nn.Module):
    """Mamba2 (SSD) with 4-directional spatial scanning for 2D feature maps.
    
    Mamba2 improvements over Mamba1:
    - SSD (State Space Duality) algorithm: ~2x faster training via chunked parallel computation
    - Larger state dimension (d_state=64 vs 32) with lower memory via structured matrices
    - Built-in RMSNorm for pre-normalization stability
    - Hardware-optimized chunked scanning (chunk_size=256)
    
    4-directional scanning captures spatial relationships from all orientations,
    critical for 2D image features where Mamba's sequential scanning creates 
    directional bias.
    """
    def __init__(
        self,
        dim: int,
        scale_factor: int = 4,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 1,
        chunk_size: int = 256,
        scan_directions: int = 4,
    ):
        super().__init__()
        # Mamba2 with SSD: larger state (64 vs 32), structured head dim, built-in norm
        headdim = min(64, dim)  # Head dimension must divide d_model
        # Ensure d_model is divisible by headdim
        if dim % headdim != 0:
            headdim = dim  # Fallback: single head
            
        self.mamba2 = Mamba2(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv, 
            expand=expand,
            headdim=headdim,
            rmsnorm=True,      # Built-in RMSNorm (replaces external pre-norm)
            chunk_size=chunk_size,
        )
        self.scale_modulator = nn.Parameter(torch.ones(1) * (1.0 / scale_factor))
        self.scan_directions = scan_directions

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # --- 4-Directional Scanning for 2D Spatial Coverage ---
        # Row-major forward (standard left→right, top→bottom)
        x_row_fwd = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        
        # Row-major backward (right→left, bottom→top)
        x_row_bwd = x_row_fwd.flip(dims=[1])
        
        # Column-major forward (top→bottom, left→right)
        x_col_fwd = x.permute(0, 3, 2, 1).reshape(B, H * W, C)
        
        # Column-major backward
        x_col_bwd = x_col_fwd.flip(dims=[1])
        
        # Process row-major directions first; optionally add column-major passes.
        out_row_fwd = self.mamba2(x_row_fwd)
        out_row_bwd = self.mamba2(x_row_bwd).flip(dims=[1])
        out_row = (out_row_fwd + out_row_bwd).view(B, H, W, C)

        if self.scan_directions >= 4:
            out_col_fwd = self.mamba2(x_col_fwd)
            out_col_bwd = self.mamba2(x_col_bwd).flip(dims=[1])
            out_col = (out_col_fwd + out_col_bwd).view(B, W, H, C).permute(0, 2, 1, 3)
            out = 0.25 * (out_row + out_col) * self.scale_modulator
        else:
            out = 0.5 * out_row * self.scale_modulator
        return out.permute(0, 3, 1, 2)


class HiMambaBottleneck(nn.Module):
    """Optimized Mamba2 Bottleneck with Parallel Spatial Gating and Channel Attention.
    
    Upgrades from v1:
    - Mamba2 SSD for faster, more memory-efficient sequential modeling
    - 4-directional scanning for complete spatial coverage
    - Channel Attention (SE block) for adaptive feature re-weighting
    """
    def __init__(
        self,
        dim: int,
        use_channel_attention: bool = True,
        mamba_kwargs: dict | None = None,
    ):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.global_ssm = MultiDirectionalMamba2Scan(dim, **(mamba_kwargs or {}))
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.channel_attn = ChannelAttention(dim, reduction=8) if use_channel_attention else nn.Identity()
        self.res_scale = nn.Parameter(torch.zeros(1)) 

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x_norm = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        # Checkpoint the SSM block as it is the VRAM peak in the bottleneck
        global_feat = checkpoint(self.global_ssm, x_norm, use_reentrant=False)
        local_feat = torch.sigmoid(self.dwconv(x_norm)) * x_norm
        
        # Fuse global (Mamba2) + local (DWConv) features with channel attention
        fused = self.channel_attn(global_feat + local_feat)
        
        return shortcut + self.res_scale * fused


class HybridUNet(nn.Module):
    def __init__(
        self,
        channels: List[int] = [64, 96, 128, 192],
        use_swin: bool = True,
        use_mamba: bool = True,
        use_channel_attention: bool = True,
        swin_window_size: int = 8,
        swin_shift_size: int = 4,
        mamba_kwargs: dict | None = None,
    ):
        super().__init__()
        # Reduced deepest channel: [64,96,128,256] → [64,96,128,192]
        # Mamba2's 2x larger state (64 vs 32) + 4-way scanning compensate
        # All channels divisible by 32 (required by UNet2DModel GroupNorm)
        self.backbone = UNet2DModel(
            in_channels=8, out_channels=4,
            block_out_channels=channels,
            layers_per_block=2,  # Reduced from 3 → 2 for VRAM savings (~15%)
            add_attention=[False, False, True, True],  # Attention only at deep levels
        )
        # Hierarchical SwinBlock at deepest level only (VRAM-optimal)
        self.use_swin = use_swin
        self.use_mamba = use_mamba
        self.swin_l4_down = SwinBlock(dim=channels[3], window_size=swin_window_size, shift_size=swin_shift_size)
        self.swin_l4_up = SwinBlock(dim=channels[3], window_size=swin_window_size, shift_size=swin_shift_size)
        self.mamba_bottleneck = HiMambaBottleneck(
            dim=channels[3],
            use_channel_attention=use_channel_attention,
            mamba_kwargs=mamba_kwargs,
        )
        self._inject_custom_logic()
        
        # Enable backbone level checkpointing
        if hasattr(self.backbone, "enable_gradient_checkpointing"):
            self.backbone.enable_gradient_checkpointing()

    def _inject_custom_logic(self):
        class MambaMidWrapper(nn.Module):
            def __init__(self, mid, mamba):
                super().__init__()
                self.mid, self.mamba = mid, mamba
            def forward(self, sample, emb):
                return self.mamba(self.mid(sample, emb))

        class SwinBlockWrapper(nn.Module):
            def __init__(self, block, swin):
                super().__init__()
                self.block, self.swin = block, swin
            def forward(self, hidden_states, temb=None, **kwargs):
                out, res = self.block(hidden_states=hidden_states, temb=temb, **kwargs)
                return self.swin(out), res
            def __getattr__(self, name):
                try: return super().__getattr__(name)
                except AttributeError: return getattr(self.block, name)

        class SwinUpBlockWrapper(nn.Module):
            def __init__(self, block, swin):
                super().__init__()
                self.block, self.swin = block, swin
            def forward(self, hidden_states, res_hidden_states_tuple, temb=None, **kwargs):
                out = self.block(hidden_states, res_hidden_states_tuple, temb, **kwargs)
                return self.swin(out)
            def __getattr__(self, name):
                try: return super().__getattr__(name)
                except AttributeError: return getattr(self.block, name)

        if self.use_mamba:
            self.backbone.mid_block = MambaMidWrapper(self.backbone.mid_block, self.mamba_bottleneck)
        
        # Inject SwinBlocks at Level 4 (Deepest) only — single deep level is sufficient
        # and saves ~200MB VRAM compared to dual-level injection
        if self.use_swin:
            self.backbone.down_blocks[3] = SwinBlockWrapper(self.backbone.down_blocks[3], self.swin_l4_down)
            self.backbone.up_blocks[0] = SwinUpBlockWrapper(self.backbone.up_blocks[0], self.swin_l4_up)

    def forward(self, lr_latent, x_t, t):
        if lr_latent.shape[-2:] != x_t.shape[-2:]:
            lr_latent = F.interpolate(lr_latent, size=x_t.shape[-2:], mode='bicubic', align_corners=False)
        return self.backbone(torch.cat([x_t, lr_latent], dim=1), timestep=t).sample


class UNet(nn.Module):
    def __init__(self, cfg_unet: Union[List[int], object]):
        super().__init__()
        if hasattr(cfg_unet, "channels"):
            channels = list(cfg_unet.channels)
            use_swin = bool(getattr(cfg_unet, "use_swin", True))
            use_mamba = bool(getattr(cfg_unet, "use_mamba", True))
            use_channel_attention = bool(getattr(cfg_unet, "use_channel_attention", True))
            swin_window_size = int(getattr(cfg_unet, "swin_window_size", 8))
            swin_shift_size = int(getattr(cfg_unet, "swin_shift_size", 4))
            mamba_kwargs = {
                "scale_factor": int(getattr(cfg_unet, "mamba_scale_factor", 4)),
                "d_state": int(getattr(cfg_unet, "mamba_d_state", 64)),
                "d_conv": int(getattr(cfg_unet, "mamba_d_conv", 4)),
                "expand": int(getattr(cfg_unet, "mamba_expand", 1)),
                "chunk_size": int(getattr(cfg_unet, "mamba_chunk_size", 256)),
                "scan_directions": int(getattr(cfg_unet, "scan_directions", 4)),
            }
        else:
            channels = list(cfg_unet) if hasattr(cfg_unet, '__iter__') else [64, 96, 128, 192]
            use_swin = True
            use_mamba = True
            use_channel_attention = True
            swin_window_size = 8
            swin_shift_size = 4
            mamba_kwargs = None
        self.model = HybridUNet(
            channels=channels,
            use_swin=use_swin,
            use_mamba=use_mamba,
            use_channel_attention=use_channel_attention,
            swin_window_size=swin_window_size,
            swin_shift_size=swin_shift_size,
            mamba_kwargs=mamba_kwargs,
        )

    def forward(self, lr_latent, x_t, t):
        return self.model(lr_latent, x_t, t)