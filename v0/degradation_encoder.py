"""
DegradationEncoder / DegradationDecoder

Compresses Z_res [B, 384, 8, 8] into a compact degradation code z_d [B, 256]
using a VAE-style encoder with a Transformer aggregation.

Architecture (Encoder):
  Z_res [B,384,8,8]
    -> Conv2d(384->256, groups=4) + GELU   # depthwise spatial projection
    -> [B, 64, 256] spatial tokens
    -> TransformerEncoder (2 layers, nhead=4)
    -> AdaptiveAvgPool -> [B, 256]
    -> mu_head, logvar_head
    -> reparameterize -> z_d [B, 256] (L2-normalized)

Architecture (Decoder):
  z_d [B, 256]
    -> Linear(256 -> 256*8*8)
    -> Reshape [B, 256, 8, 8]
    -> Conv2d(256->384) + GELU + Conv2d(384->384)
    -> z_res_recon [B, 384, 8, 8]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DegradationEncoder(nn.Module):
    """
    Encodes Z_res (degradation-specific residual latent) into a compact
    degradation code z_d using Transformer-based global aggregation + VAE.

    Args:
        in_channels:  channels of Z_res (default 384, matches BaryNet dim*8)
        spatial_size: spatial H=W of Z_res (default 8, for patch_size=128)
        d_model:      dimension of z_d (default 256)
        num_heads:    Transformer attention heads
        num_layers:   Transformer encoder layers
    """

    def __init__(
        self,
        in_channels: int = 384,
        spatial_size: int = 8,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.spatial_size = spatial_size
        num_tokens = spatial_size * spatial_size  # 64

        # Stage 1: depthwise spatial projection (preserves local degradation texture)
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(in_channels, d_model, kernel_size=3, padding=1,
                      groups=min(4, in_channels // d_model) if in_channels >= d_model else 1),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
        )

        # Stage 2: Transformer over spatial tokens [B, num_tokens, d_model]
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Stage 3: global pooling + VAE heads
        self.mu_head = nn.Linear(d_model, d_model)
        self.logvar_head = nn.Linear(d_model, d_model)

    def forward(self, z_res: torch.Tensor):
        """
        Args:
            z_res: [B, 384, H, W]  (H=W=spatial_size)
        Returns:
            z_d:       [B, d_model]  L2-normalized degradation code
            z_d_mu:    [B, d_model]  mean
            z_d_logvar:[B, d_model]  log-variance
        """
        B = z_res.shape[0]

        # Instance-norm Z_res to amplify weak degradation signals before encoding.
        # Without this, Z_res magnitude (~1e-3) is dwarfed by Z_source/Z_bary (~1e-1),
        # making it extremely hard for the encoder to extract meaningful z_d.
        x = F.instance_norm(z_res)

        x = self.spatial_proj(x)                              # [B, d_model, H, W]
        _, C, H, W = x.shape
        x = x.view(B, C, H * W).permute(0, 2, 1)             # [B, H*W, d_model]
        x = self.transformer(x)                               # [B, H*W, d_model]
        x = x.mean(dim=1)                                     # [B, d_model]

        z_d_mu = self.mu_head(x)                              # [B, d_model]
        z_d_logvar = self.logvar_head(x)                      # [B, d_model]

        # reparameterization
        std = (0.5 * z_d_logvar).exp()
        z_d = z_d_mu + torch.randn_like(z_d_mu) * std        # [B, d_model]
        z_d = F.normalize(z_d, dim=-1)                        # unit hypersphere

        return z_d, z_d_mu, z_d_logvar


class DegradationDecoder(nn.Module):
    """
    Decodes compact degradation code z_d [B, 256] back to spatial Z_res [B, 384, H, W].
    Used for VAE-style reconstruction loss in Phase 2.

    BaryNet latent spatial size = input_size / 2^3 = input_size / 8.
    For patch_size=128 → 16×16, for patch_size=144 → 18×18.

    Args:
        d_model:      dimension of z_d (default 256)
        out_channels: channels of reconstructed Z_res (default 384)
        spatial_size: spatial H=W of internal projection (default 16 for patch_size=128)
    """

    def __init__(
        self,
        d_model: int = 256,
        out_channels: int = 384,
        spatial_size: int = 16,
    ):
        super().__init__()
        self.spatial_size = spatial_size
        self.d_model = d_model

        self.proj = nn.Linear(d_model, d_model * spatial_size * spatial_size)
        self.decode = nn.Sequential(
            nn.Conv2d(d_model, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, z_d: torch.Tensor, target_size: int | None = None) -> torch.Tensor:
        """
        Args:
            z_d:         [B, d_model]
            target_size: if given, bilinear-upsample the internal projection to this
                         spatial size before decode (handles variable input resolutions).
                         BaryNet Z_res spatial = input_H / 8.
        Returns:
            z_res_recon: [B, out_channels, H', W']  where H'=W'=target_size or spatial_size
        """
        B = z_d.shape[0]
        x = self.proj(z_d)                                       # [B, d_model*H*W]
        x = x.view(B, self.d_model, self.spatial_size, self.spatial_size)

        # Adapt to different input resolutions (e.g., patch_size=128→16, 144→18)
        if target_size is not None and target_size != self.spatial_size:
            x = F.interpolate(x, size=(target_size, target_size),
                              mode='bilinear', align_corners=False)

        return self.decode(x)                                    # [B, out_channels, H', W']
