"""
CounterfactualDiffusion

A conditional DDPM operating in the compact degradation code space (z_d, dim=256).
Inspired by LD-RPS (ICCV 2025): diffusion in latent space avoids pixel-space noise.

Training: standard DDPM with epsilon-prediction loss
          10% CFG dropout for classifier-free guidance
Inference: DDIM sampling (20 steps) conditioned on target degradation type k

Components:
    CosineNoiseScheduler    - cosine beta schedule, T=1000
    SinusoidalPositionEmbeddings - timestep embeddings
    DenoisingBlock          - AdaLayerNorm + FFN residual block
    DegradationDenoiser     - 4-layer MLP denoiser with type conditioning
    CounterfactualDiffusion - top-level module (ddpm_loss + sample_counterfactual)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineNoiseScheduler:
    """
    Cosine noise schedule (Nichol & Dhariwal, 2021).
    Registers all tensors as buffers via the parent module.
    """

    def __init__(self, T: int = 1000, s: float = 0.008):
        self.T = T
        t = torch.arange(T + 1, dtype=torch.float64)
        alphas_bar = torch.cos(((t / T + s) / (1 + s)) * math.pi / 2) ** 2
        alphas_bar = alphas_bar / alphas_bar[0]
        betas = (1 - alphas_bar[1:] / alphas_bar[:-1]).clamp(max=0.999).float()

        self.betas = betas
        self.alphas = 1.0 - betas
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_bar = self.alphas_bar.sqrt()
        self.sqrt_one_minus_alphas_bar = (1.0 - self.alphas_bar).sqrt()

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_bar = self.alphas_bar.to(device)
        self.sqrt_alphas_bar = self.sqrt_alphas_bar.to(device)
        self.sqrt_one_minus_alphas_bar = self.sqrt_one_minus_alphas_bar.to(device)
        return self


class SinusoidalPositionEmbeddings(nn.Module):
    """Standard sinusoidal timestep embeddings."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        """
        Args:
            timestep: [B] long tensor with step indices
        Returns:
            emb: [B, dim]
        """
        device = timestep.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = timestep[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class DenoisingBlock(nn.Module):
    """
    A single residual denoising block.
    Applies AdaLayerNorm conditioning (scale+shift from cond) then FFN.
    """

    def __init__(self, d_model: int, cond_dim: int, hidden: int = 512):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.scale_shift = nn.Linear(cond_dim, d_model * 2)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:    [B, d_model]
            cond: [B, cond_dim]  (timestep + type embedding)
        Returns:
            [B, d_model]
        """
        h = self.norm(x)
        scale, shift = self.scale_shift(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale) + shift
        return x + self.ffn(h)


class DegradationDenoiser(nn.Module):
    """
    Epsilon-prediction network for the degradation code DDPM.

    Conditioning:
      - Timestep t  via sinusoidal embedding -> MLP -> t_emb [B, t_dim]
      - Degradation type k via nn.Embedding(K+1, t_dim)
        (index K is the "unconditional" token used in CFG training)

    Architecture: 4 DenoisingBlocks with AdaLayerNorm conditioning.

    Args:
        d_model:  dimension of z_d (default 256)
        K:        number of degradation types (default 5)
        t_dim:    timestep embedding dimension (default 128)
        hidden:   FFN hidden dimension inside each block (default 512)
    """

    def __init__(
        self,
        d_model: int = 256,
        K: int = 5,
        t_dim: int = 128,
        hidden: int = 512,
    ):
        super().__init__()
        self.K = K

        self.t_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(t_dim),
            nn.Linear(t_dim, t_dim * 2),
            nn.SiLU(),
            nn.Linear(t_dim * 2, t_dim),
        )
        # K classes + 1 unconditional token
        self.de_embed = nn.Embedding(K + 1, t_dim)

        self.blocks = nn.ModuleList([
            DenoisingBlock(d_model, t_dim, hidden) for _ in range(4)
        ])
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        z_t: torch.Tensor,
        timestep: torch.Tensor,
        de_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            z_t:      [B, d_model]  noisy degradation code at step t
            timestep: [B]           integer timestep indices
            de_id:    [B]           degradation type labels (0..K-1)
                                    or None -> unconditional (uses token K)
        Returns:
            eps_pred: [B, d_model]  predicted noise
        """
        t_emb = self.t_embed(timestep)                              # [B, t_dim]

        if de_id is not None:
            c_emb = self.de_embed(de_id) + t_emb                   # [B, t_dim]
        else:
            unc = torch.full((z_t.shape[0],), self.K,
                             dtype=torch.long, device=z_t.device)
            c_emb = self.de_embed(unc) + t_emb

        x = z_t
        for blk in self.blocks:
            x = blk(x, c_emb)
        return self.out_proj(x)                                     # [B, d_model]


class CounterfactualDiffusion(nn.Module):
    """
    Top-level counterfactual diffusion module.

    Wraps the denoiser + scheduler to provide:
      - ddpm_loss():            training loss (epsilon-prediction)
      - sample_counterfactual(): DDIM inference -> z_d_cf [B, K, d_model]

    The diffusion operates entirely in the compact z_d space (dim=256),
    following the latent-space diffusion philosophy of LD-RPS (ICCV 2025).

    Args:
        d_model:    dimension of z_d
        K:          number of degradation types
        T:          diffusion timesteps
        cfg_scale:  classifier-free guidance strength (default 3.0)
    """

    def __init__(
        self,
        d_model: int = 256,
        K: int = 5,
        T: int = 1000,
        cfg_scale: float = 3.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.cfg_scale = cfg_scale

        self.denoiser = DegradationDenoiser(d_model=d_model, K=K)
        self.scheduler = CosineNoiseScheduler(T=T)
        self._scheduler_on_device = False

    def _ensure_scheduler_device(self, device):
        if not self._scheduler_on_device:
            self.scheduler.to(device)
            self._scheduler_on_device = True

    def ddpm_loss(
        self,
        z_d: torch.Tensor,
        de_id: torch.Tensor,
        cfg_drop_prob: float = 0.1,
    ) -> torch.Tensor:
        """
        Standard DDPM epsilon-prediction loss with CFG training.

        Args:
            z_d:   [B, d_model]  clean degradation codes (detached from encoder)
            de_id: [B]           degradation type labels
            cfg_drop_prob: probability of dropping condition (for CFG)
        Returns:
            loss: scalar MSE between predicted and true noise
        """
        device = z_d.device
        self._ensure_scheduler_device(device)
        B = z_d.shape[0]

        t = torch.randint(0, self.scheduler.T, (B,), device=device)
        eps = torch.randn_like(z_d)

        # forward diffusion
        sqrt_ab = self.scheduler.sqrt_alphas_bar[t].unsqueeze(-1)        # [B,1]
        sqrt_1ab = self.scheduler.sqrt_one_minus_alphas_bar[t].unsqueeze(-1)
        z_t = sqrt_ab * z_d + sqrt_1ab * eps

        # CFG dropout: replace de_id with unconditional token K for ~cfg_drop_prob fraction
        drop_mask = torch.rand(B, device=device) < cfg_drop_prob
        de_id_in = de_id.clone()
        de_id_in[drop_mask] = self.denoiser.K

        eps_pred = self.denoiser(z_t, t, de_id_in)
        return F.mse_loss(eps_pred, eps)

    @torch.no_grad()
    def sample_counterfactual(
        self,
        z_d_real: torch.Tensor,
        target_de_ids: list[int],
        ddim_steps: int = 20,
    ) -> torch.Tensor:
        """
        DDIM sampling with CFG to generate counterfactual degradation codes.

        Args:
            z_d_real:      [B, d_model]  real degradation codes (for device ref)
            target_de_ids: list of K degradation type indices to generate
            ddim_steps:    number of DDIM denoising steps
        Returns:
            z_d_cf: [B, len(target_de_ids), d_model]
        """
        device = z_d_real.device
        self._ensure_scheduler_device(device)
        B, D = z_d_real.shape

        results = []
        # linearly spaced timesteps for DDIM
        timesteps = torch.linspace(
            self.scheduler.T - 1, 0, ddim_steps, dtype=torch.long, device=device
        )

        for k_id in target_de_ids:
            de_id = torch.full((B,), k_id, dtype=torch.long, device=device)
            z = torch.randn(B, D, device=device)

            for i, t_val in enumerate(timesteps):
                t_batch = t_val.expand(B)

                # classifier-free guidance
                eps_cond = self.denoiser(z, t_batch, de_id)
                eps_uncond = self.denoiser(z, t_batch, None)
                eps = eps_uncond + self.cfg_scale * (eps_cond - eps_uncond)

                alpha_bar_t = self.scheduler.alphas_bar[t_val]

                # predict x0
                x0_pred = (z - (1.0 - alpha_bar_t).sqrt() * eps) / alpha_bar_t.sqrt()
                x0_pred = x0_pred.clamp(-3.0, 3.0)

                if i < ddim_steps - 1:
                    t_prev = timesteps[i + 1]
                    alpha_bar_prev = self.scheduler.alphas_bar[t_prev]
                    # DDIM deterministic update
                    z = (alpha_bar_prev.sqrt() * x0_pred
                         + (1.0 - alpha_bar_prev).sqrt() * eps)
                else:
                    z = x0_pred  # final step: return denoised code

            # L2-normalize to stay on unit hypersphere (consistent with encoder)
            z = F.normalize(z, dim=-1)
            results.append(z)

        return torch.stack(results, dim=1)   # [B, K, d_model]
