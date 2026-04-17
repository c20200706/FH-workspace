"""
BaryIR_DGCFR

A non-intrusive wrapper around BaryNet that injects DGCFR modules.
The original model_bary.py is NOT modified.

Forward pass is controlled by 'phase' argument:
    'phase1': only BaryNet (standard BaryIR forward)
    'phase2': BaryNet (frozen) + DegradationEncoder/Decoder
    'phase3': same as phase2, diffusion trained separately offline
    'phase4': full pipeline with deconfounding

Usage:
    from DGCFR import BaryIR_DGCFR
    model = BaryIR_DGCFR(barynet=my_barynet, K=5)
    out, src, bary, res, extras = model(img, lambda_weights, phase='phase4')
"""

import torch
import torch.nn as nn

from .degradation_encoder import DegradationEncoder, DegradationDecoder
from .cf_diffusion import CounterfactualDiffusion
from .deconfounding import DeconfoundingModule


class BaryIR_DGCFR(nn.Module):
    """
    Wrapper that augments BaryNet with DGCFR modules.

    Args:
        barynet:       pretrained BaryNet instance (from model_bary.py)
        K:             number of degradation types (default 5)
        d_model:       degradation code dimension (default 256)
        spatial_size:  Z_res spatial H=W (default 16, for patch_size=128; BaryNet = input_size/8)
        bary_channels: Z_bary channels (default 384)
        T:             diffusion timesteps (default 1000)
        cfg_scale:     classifier-free guidance scale (default 3.0)
        use_deconf:    whether to apply deconfounding in phase4 (default True)
    """

    def __init__(
        self,
        barynet: nn.Module,
        K: int = 5,
        d_model: int = 256,
        spatial_size: int = 16,
        bary_channels: int = 384,
        T: int = 1000,
        cfg_scale: float = 3.0,
        use_deconf: bool = True,
    ):
        super().__init__()
        self.barynet = barynet
        self.K = K
        self.use_deconf = use_deconf

        self.deg_enc = DegradationEncoder(
            in_channels=bary_channels,
            spatial_size=spatial_size,
            d_model=d_model,
        )
        self.deg_dec = DegradationDecoder(
            d_model=d_model,
            out_channels=bary_channels,
            spatial_size=spatial_size,
        )
        self.cf_diff = CounterfactualDiffusion(
            d_model=d_model,
            K=K,
            T=T,
            cfg_scale=cfg_scale,
        )
        self.deconf = DeconfoundingModule(
            bary_channels=bary_channels,
            d_dim=d_model,
            K=K,
        )

        # Cache for counterfactual codes (updated every N iterations in phase4)
        self._cached_z_d_cf: torch.Tensor | None = None

    def forward(
        self,
        inp_img: torch.Tensor,
        lambda_weights: list | None = None,
        phase: str = 'phase1',
        ddim_steps: int = 20,
    ):
        """
        Args:
            inp_img:         [B, 3, H, W]  degraded input
            lambda_weights:  list of K floats (BaryIR's Lambda, sum=1)
                             Required for phase4 deconfounding.
            phase:           'phase1' | 'phase2' | 'phase3' | 'phase4'
            ddim_steps:      DDIM steps for counterfactual sampling (phase4)

        Returns:
            out_restored:    [B, 3, H, W]
            source_latent:   [B, C, H', W']
            bary_latent:     [B, C, H', W']
            res_bary:        [B, C, H', W']
            extras:          dict with DGCFR intermediate outputs
        """
        # ---- Phase 1: standard BaryNet only ----
        out, source_latent, bary_latent, res_bary = self.barynet(inp_img)

        if phase == 'phase1':
            return out, source_latent, bary_latent, res_bary, {}

        # ---- Phase 2+: encode Z_res -> z_d ----
        # In phase2, barynet is frozen -> detach Z_res
        z_res_input = res_bary if phase != 'phase2' else res_bary.detach()
        z_d, z_d_mu, z_d_logvar = self.deg_enc(z_res_input)
        # Pass actual Z_res spatial size to decoder for adaptive upsampling
        z_res_spatial = z_res_input.shape[-1]
        z_res_recon = self.deg_dec(z_d, target_size=z_res_spatial)

        extras = {
            'z_d': z_d,
            'z_d_mu': z_d_mu,
            'z_d_logvar': z_d_logvar,
            'z_res_recon': z_res_recon,
        }

        if phase in ('phase2', 'phase3'):
            return out, source_latent, bary_latent, res_bary, extras

        # ---- Phase 4: deconfounding ----
        if phase == 'phase4' and self.use_deconf and lambda_weights is not None:
            all_de_ids = list(range(self.K))
            z_d_cf = self.cf_diff.sample_counterfactual(
                z_d, all_de_ids, ddim_steps=ddim_steps
            )                                                   # [B, K, d_model]
            bary_latent_deconf = self.deconf(bary_latent, z_d_cf, lambda_weights)
            extras['z_d_cf'] = z_d_cf
            extras['bary_latent_deconf'] = bary_latent_deconf

        return out, source_latent, bary_latent, res_bary, extras

    def get_barynet_parameters(self):
        return self.barynet.parameters()

    def get_dgcfr_parameters(self, include_diffusion: bool = True):
        params = (
            list(self.deg_enc.parameters())
            + list(self.deg_dec.parameters())
            + list(self.deconf.parameters())
        )
        if include_diffusion:
            params += list(self.cf_diff.parameters())
        return params

    def freeze_barynet(self):
        for p in self.barynet.parameters():
            p.requires_grad = False
        self.barynet.eval()

    def unfreeze_barynet(self):
        for p in self.barynet.parameters():
            p.requires_grad = True
        self.barynet.train()

    def freeze_diffusion(self):
        for p in self.cf_diff.parameters():
            p.requires_grad = False
        self.cf_diff.eval()

    def freeze_encoder(self):
        for p in self.deg_enc.parameters():
            p.requires_grad = False
        for p in self.deg_dec.parameters():
            p.requires_grad = False
        self.deg_enc.eval()
        self.deg_dec.eval()
