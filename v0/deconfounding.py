"""
DeconfoundingModule

Implements Pearl's backdoor adjustment in the BaryIR latent space.

Given:
    Z_bary     [B, 384, H, W]   - Wasserstein Barycenter latent (potentially confounded)
    z_d_cf     [B, K, 256]      - K counterfactual degradation codes from CF diffusion
    lambda_weights [K]          - P(D=k), the degradation type prior (from BaryIR's Lambda)

Computes Z_bary_deconf via weighted cross-attention:
    For each k: attn_k = softmax(Q · K_k^T / sqrt(d))   [B, HW, 1]
                out_k  = attn_k · V_k                    [B, HW, C]
    Z_bary_deconf = GroupNorm(sum_k Lambda[k] * out_k) + Z_bary   (residual)

This implements the backdoor adjustment formula:
    P(Z_bary | do(D=d)) = sum_k P(Z_bary | D=d, d_k) * P(d_k)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeconfoundingModule(nn.Module):
    """
    Cross-attention based backdoor adjustment for Z_bary deconfounding.

    The K counterfactual codes z_d_cf act as "interventional contexts" —
    each represents the degradation distribution under do(D=k).
    The weighted sum removes the confounding path: C -> spurious D -> Z_bary.

    Args:
        bary_channels: channels of Z_bary (default 384)
        d_dim:         dimension of z_d (default 256)
        K:             number of degradation types (default 5)
    """

    def __init__(
        self,
        bary_channels: int = 384,
        d_dim: int = 256,
        K: int = 5,
    ):
        super().__init__()
        self.K = K
        self.bary_channels = bary_channels
        self.scale = bary_channels ** -0.5

        # Project z_d_cf [B, 256] -> key and value [B, bary_channels] each
        self.kv_proj = nn.Linear(d_dim, bary_channels * 2)
        # Project Z_bary spatial features -> queries
        self.q_proj = nn.Conv2d(bary_channels, bary_channels, kernel_size=1)
        # Output projection + normalization
        self.out_proj = nn.Conv2d(bary_channels, bary_channels, kernel_size=1)
        self.norm = nn.GroupNorm(8, bary_channels)

        # Learnable scale factor for adaptive magnitude alignment (init=0.1)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        z_bary: torch.Tensor,
        z_d_cf: torch.Tensor,
        lambda_weights: list,
    ) -> torch.Tensor:
        """
        Args:
            z_bary:          [B, bary_channels, H, W]
            z_d_cf:          [B, K, d_dim]
            lambda_weights:  list of K floats summing to 1.0  (BaryIR's Lambda)
        Returns:
            z_bary_deconf:   [B, bary_channels, H, W]
        """
        B, C, H, W = z_bary.shape
        assert z_d_cf.shape[1] == self.K, \
            f"Expected K={self.K} counterfactual codes, got {z_d_cf.shape[1]}"

        # Queries from Z_bary spatial tokens: [B, HW, C]
        Q = self.q_proj(z_bary)                              # [B, C, H, W]
        Q = Q.view(B, C, H * W).permute(0, 2, 1)            # [B, HW, C]

        # Accumulate weighted cross-attention output over K interventions
        weighted_out = torch.zeros(B, H * W, C, device=z_bary.device)

        for k in range(self.K):
            z_d_k = z_d_cf[:, k, :]                         # [B, d_dim]
            kv = self.kv_proj(z_d_k)                        # [B, 2*C]
            K_k, V_k = kv.chunk(2, dim=-1)                  # each [B, C]

            # Treat each z_d_k as a single global "key/value token"
            K_k = K_k.unsqueeze(1)                          # [B, 1, C]
            V_k = V_k.unsqueeze(1)                          # [B, 1, C]

            # Attention scores: [B, HW, 1]
            attn = torch.bmm(Q, K_k.permute(0, 2, 1)) * self.scale
            attn = attn.softmax(dim=-1)                     # [B, HW, 1]

            out_k = torch.bmm(attn, V_k)                   # [B, HW, C]
            weighted_out = weighted_out + lambda_weights[k] * out_k

        # Reshape and apply output projection
        correction = weighted_out.permute(0, 2, 1).view(B, C, H, W)  # [B, C, H, W]
        correction = self.out_proj(correction)

        # Adaptive scale alignment: match correction magnitude to Z_bary
        z_bary_scale = z_bary.abs().mean()
        corr_scale = correction.abs().mean()
        adaptive_scale = z_bary_scale / (corr_scale + 1e-8)
        correction = correction * adaptive_scale * self.gamma

        return self.norm(z_bary + correction)                       # residual connection
