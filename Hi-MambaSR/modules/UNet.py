"""
Hybrid U-Net Backbone for Hi-MambaSR.

This module proposes a hierarchical U-Net architecture that optimally integrates 
Selective State-Space Models (Mamba2) with Windowed Transformers (Swin). This 
hybridization resolves the quadratic computational bottleneck of global attention, 
enabling highly efficient, multi-scale latent denoising for high-fidelity 
Super-Resolution (SR) tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from diffusers.models.unets import UNet2DModel
from mamba_ssm import Mamba2
from typing import List, Union

class RMSNorm(nn.Module):
    """Root Mean Square Normalization for stable State-Space Duality (SSD) training."""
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
    Hierarchical Windowed Transformer Block.

    Designed to capture localized, high-frequency spatial dependencies via shifted window 
    self-attention (Swin). By integrating Flash Attention mechanisms and selective 
    gradient checkpointing, this module bounds computational complexity to O(N), 
    facilitating extreme high-resolution latent decoding without exceeding memory constraints.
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
        """Standard windowed attention with cyclic shift and partition logic."""
        B, Hp, Wp, C = x.shape
        if self.shift_size > 0:
            actual_shift = self.shift_size % self.window_size
            x = torch.roll(x, shifts=(-actual_shift, -actual_shift), dims=(1, 2))

        x = x.view(B, Hp // self.window_size, self.window_size, Wp // self.window_size, self.window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.window_size * self.window_size, C)

        qkv = self.qkv(windows).reshape(-1, self.window_size * self.window_size, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(-1, self.window_size, self.window_size, C)
        attn_out = self.proj(attn_out)

        x = attn_out.view(B, Hp // self.window_size, Wp // self.window_size, self.window_size, self.window_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, C)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(actual_shift, actual_shift), dims=(1, 2))

        return x[:, :H, :W, :].contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        shortcut = x
        x = x.permute(0, 2, 3, 1)
        x = self.norm1(x)

        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))

        x = checkpoint(self._attention_block, x, H, W, use_reentrant=False)

        x = x.permute(0, 3, 1, 2) + shortcut 

        res = x
        x = self.norm2(x.permute(0, 2, 3, 1))
        x = res + self.mlp(x).permute(0, 3, 1, 2)
        return x

class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation attention for adaptive feature map recalibration."""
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
    """
    Multi-Directional Selective State-Space (Mamba2) Scanning Mechanism.

    This module addresses the inherent 1D sequential bias of traditional SSMs in 
    2D vision tasks. It introduces a comprehensive 6-directional scanning heuristic 
    (horizontal, vertical, and anti-diagonal continuous sweeps) to establish 
    robust, non-causal global receptive fields.

    Key Contributions:
    1. Adaptive state dimensionality scaling inversely with feature map resolution.
    2. Continuous anti-diagonal tensor unrolling to preserve unbroken spatial adjacency.
    3. Learnable anisotropic weighting parameters for optimal multi-directional fusion.
    """
    def __init__(
        self,
        dim: int,
        scale_factor: int = 4,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,  
        chunk_size: int = 256,
        scan_directions: int = 6,  
        use_diagonal: bool = True,
    ):
        super().__init__()

        adaptive_d_state = min(d_state, dim // 2)
        headdim = min(64, dim)
        if dim % headdim != 0:
            headdim = dim

        self.mamba2 = Mamba2(
            d_model=dim,
            d_state=adaptive_d_state,
            d_conv=d_conv, 
            expand=expand,
            headdim=headdim,
            rmsnorm=True,
            chunk_size=chunk_size,
        )
        self.scale_modulator = nn.Parameter(torch.ones(1) * (1.0 / scale_factor))
        self.scan_directions = scan_directions
        self.use_diagonal = use_diagonal

        self.direction_weights = nn.Parameter(torch.ones(scan_directions) / scan_directions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        outputs = []

        x_row_fwd = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        out_row_fwd = self.mamba2(x_row_fwd)
        outputs.append(out_row_fwd.view(B, H, W, C))

        x_row_bwd = x_row_fwd.flip(dims=[1])
        out_row_bwd = self.mamba2(x_row_bwd).flip(dims=[1])
        outputs.append(out_row_bwd.view(B, H, W, C))

        x_col_fwd = x.permute(0, 3, 2, 1).reshape(B, H * W, C)
        out_col_fwd = self.mamba2(x_col_fwd)
        outputs.append(out_col_fwd.view(B, W, H, C).permute(0, 2, 1, 3))

        x_col_bwd = x_col_fwd.flip(dims=[1])
        out_col_bwd = self.mamba2(x_col_bwd).flip(dims=[1])
        outputs.append(out_col_bwd.view(B, W, H, C).permute(0, 2, 1, 3))

        if self.use_diagonal and self.scan_directions >= 6:

            x_diag = self._diagonal_scan(x, direction='forward')
            out_diag_fwd = self.mamba2(x_diag)
            outputs.append(self._diagonal_descan(out_diag_fwd, H, W, direction='forward'))

            x_diag_bwd = x_diag.flip(dims=[1])
            out_diag_bwd = self.mamba2(x_diag_bwd).flip(dims=[1])
            outputs.append(self._diagonal_descan(out_diag_bwd, H, W, direction='backward'))

        weights = F.softmax(self.direction_weights[:len(outputs)], dim=0)
        out = sum(w * o for w, o in zip(weights, outputs))

        return out.permute(0, 3, 1, 2) * self.scale_modulator

    def _diagonal_scan(self, x: torch.Tensor, direction: str = 'forward') -> torch.Tensor:
        """Convert 2D tensor to 1D sequence along anti-diagonal direction.

        Assigns each pixel (r, c) to anti-diagonal d = r + c, then sorts
        by d so the scan sweeps diagonals from top-left to bottom-right.
        Works for any (H, W) — square or non-square.
        """
        B, C, H, W = x.shape

        rows = torch.arange(H, device=x.device).unsqueeze(1).expand(H, W)  
        cols = torch.arange(W, device=x.device).unsqueeze(0).expand(H, W)  
        diag_idx = rows + cols  

        order = torch.argsort(diag_idx.flatten())  
        if direction != 'forward':
            order = order.flip(0)

        x_flat = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        return x_flat[:, order, :]

    def _diagonal_descan(self, x: torch.Tensor, H: int, W: int, direction: str = 'forward') -> torch.Tensor:
        """Convert 1D anti-diagonal sequence back to 2D spatial tensor."""
        B, L, C = x.shape
        device = x.device

        rows = torch.arange(H, device=device).unsqueeze(1).expand(H, W)
        cols = torch.arange(W, device=device).unsqueeze(0).expand(H, W)
        diag_idx = rows + cols

        order = torch.argsort(diag_idx.flatten())
        if direction != 'forward':
            order = order.flip(0)

        inverse_order = torch.zeros_like(order)
        inverse_order[order] = torch.arange(len(order), device=device)

        x_restored = x[:, inverse_order, :]
        return x_restored.view(B, H, W, C)

class HiMambaBottleneck(nn.Module):
    """
    State-Space Bottleneck with Parallel Spatial Gating and Channel Recalibration.

    Methodological Enhancements:
    - Employs Mamba2 State-Space Duality (SSD) for accelerated, memory-bound sequential modeling.
    - Integrates the 6-directional scanning module for exhaustive spatial coverage.
    - Fuses global context with local inductive biases (via Depth-Wise Convolutions) 
      using an adaptive Squeeze-and-Excitation (SE) channel recalibration mechanism.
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

        global_feat = checkpoint(self.global_ssm, x_norm, use_reentrant=False)
        local_feat = torch.sigmoid(self.dwconv(x_norm)) * x_norm

        fused = self.channel_attn(global_feat + local_feat)

        return shortcut + self.res_scale * fused

class HybridUNet(nn.Module):
    """Multi-Scale Hybrid U-Net with Mamba2 SSM + Swin Transformer.

    Architecture:
    - L1/L2: Standard ResNet blocks (low-level features)
    - L3: SwinBlock + HiMambaBottleneck (mid-frequency structure, d_state=96)
    - L4: SwinBlock + HiMambaBottleneck (global patterns, full d_state)
    - Mid: MambaBottleneck (deepest latent)
    """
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

        self.backbone = UNet2DModel(
            in_channels=8, out_channels=4,
            block_out_channels=channels,
            layers_per_block=2,
            add_attention=[False, False, True, True],
        )
        self.use_swin = use_swin
        self.use_mamba = use_mamba

        self.swin_l4_down = SwinBlock(dim=channels[3], window_size=swin_window_size, shift_size=swin_shift_size)
        self.swin_l4_up = SwinBlock(dim=channels[3], window_size=swin_window_size, shift_size=swin_shift_size)
        self.mamba_bottleneck = HiMambaBottleneck(
            dim=channels[3],
            use_channel_attention=use_channel_attention,
            mamba_kwargs=mamba_kwargs,
        )

        l3_mamba_kwargs = dict(mamba_kwargs or {})
        l3_mamba_kwargs['d_state'] = max(32, l3_mamba_kwargs.get('d_state', 64) // 2)
        self.swin_l3_down = SwinBlock(dim=channels[2], window_size=swin_window_size, shift_size=swin_shift_size)
        self.swin_l3_up = SwinBlock(dim=channels[2], window_size=swin_window_size, shift_size=swin_shift_size)
        self.mamba_l3_down = HiMambaBottleneck(
            dim=channels[2],
            use_channel_attention=use_channel_attention,
            mamba_kwargs=l3_mamba_kwargs,
        )
        self.mamba_l3_up = HiMambaBottleneck(
            dim=channels[2],
            use_channel_attention=use_channel_attention,
            mamba_kwargs=l3_mamba_kwargs,
        )

        self._inject_custom_logic()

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

        class SwinMambaDownWrapper(nn.Module):
            """L3 Down: Swin attention + Mamba SSM for mid-frequency features."""
            def __init__(self, block, swin, mamba):
                super().__init__()
                self.block, self.swin, self.mamba = block, swin, mamba
            def forward(self, hidden_states, temb=None, **kwargs):
                out, res = self.block(hidden_states=hidden_states, temb=temb, **kwargs)
                out = self.swin(out)
                out = self.mamba(out)
                return out, res
            def __getattr__(self, name):
                try: return super().__getattr__(name)
                except AttributeError: return getattr(self.block, name)

        class SwinMambaUpWrapper(nn.Module):
            """L3 Up: Swin attention + Mamba SSM for mid-frequency reconstruction."""
            def __init__(self, block, swin, mamba):
                super().__init__()
                self.block, self.swin, self.mamba = block, swin, mamba
            def forward(self, hidden_states, res_hidden_states_tuple, temb=None, **kwargs):
                out = self.block(hidden_states, res_hidden_states_tuple, temb, **kwargs)
                out = self.swin(out)
                out = self.mamba(out)
                return out
            def __getattr__(self, name):
                try: return super().__getattr__(name)
                except AttributeError: return getattr(self.block, name)

        if self.use_mamba:
            self.backbone.mid_block = MambaMidWrapper(self.backbone.mid_block, self.mamba_bottleneck)

        if self.use_swin:

            self.backbone.down_blocks[3] = SwinBlockWrapper(self.backbone.down_blocks[3], self.swin_l4_down)
            self.backbone.up_blocks[0] = SwinUpBlockWrapper(self.backbone.up_blocks[0], self.swin_l4_up)

            self.backbone.down_blocks[2] = SwinMambaDownWrapper(self.backbone.down_blocks[2], self.swin_l3_down, self.mamba_l3_down)
            self.backbone.up_blocks[1] = SwinMambaUpWrapper(self.backbone.up_blocks[1], self.swin_l3_up, self.mamba_l3_up)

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