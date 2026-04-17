"""
DGCFR Loss Functions

Three new loss functions for the four training phases:

    deg_encoder_loss()   - Phase 2: VAE reconstruction + KL + InfoNCE contrastive
    diffusion_loss()     - Phase 3: DDPM epsilon-prediction (delegated to cf_diff)
    causal_deconf_loss() - Phase 4: backdoor alignment + counterfactual diversity
"""

import torch
import torch.nn.functional as F


def deg_encoder_loss(
    z_d: torch.Tensor,
    z_d_mu: torch.Tensor,
    z_d_logvar: torch.Tensor,
    z_res: torch.Tensor,
    z_res_recon: torch.Tensor,
    de_id: torch.Tensor,
    temperature: float = 0.07,
    lambda_kl: float = 1e-4,
    lambda_contra: float = 0.1,
) -> tuple[torch.Tensor, dict]:
    """
    Phase 2 loss for DegradationEncoder + DegradationDecoder.

    L_enc = L_recon + lambda_kl * L_KL + lambda_contra * L_contra

    Args:
        z_d:         [B, d_model]  reparameterized degradation code (L2-normed)
        z_d_mu:      [B, d_model]  VAE mean
        z_d_logvar:  [B, d_model]  VAE log-variance
        z_res:       [B, C, H, W]  ground-truth Z_res from frozen BaryNet
        z_res_recon: [B, C, H, W]  reconstructed Z_res from decoder
        de_id:       [B]           degradation type labels
        temperature: InfoNCE temperature tau (default 0.07)
        lambda_kl:   weight for KL divergence (default 1e-4)
        lambda_contra: weight for contrastive loss (default 0.1)

    Returns:
        loss:   scalar total loss
        info:   dict with individual loss values for logging
    """
    # (1) Spatial reconstruction loss (L1 preserves structure better than MSE)
    L_recon = F.l1_loss(z_res_recon, z_res.detach())

    # (2) KL divergence: KL(q(z_d|Z_res) || N(0,I))
    L_KL = -0.5 * torch.mean(
        1.0 + z_d_logvar - z_d_mu.pow(2) - z_d_logvar.exp()
    )

    # (3) Batch-level InfoNCE contrastive loss on z_d
    #     Same degradation type -> positive pair, different -> negative pair
    B = z_d.shape[0]
    if B < 2:
        L_contra = torch.tensor(0.0, device=z_d.device)
    else:
        z_d_norm = F.normalize(z_d, dim=-1)                    # [B, d]
        sim = torch.mm(z_d_norm, z_d_norm.T) / temperature    # [B, B]

        # Masks: positive = same de_id, not self
        same_type = de_id.unsqueeze(0) == de_id.unsqueeze(1)  # [B, B]
        eye = torch.eye(B, dtype=torch.bool, device=z_d.device)
        mask_pos = same_type & ~eye
        mask_neg = ~same_type

        exp_sim = sim.exp()
        pos_sum = (exp_sim * mask_pos.float()).sum(dim=1).clamp(min=1e-6)
        neg_sum = (exp_sim * mask_neg.float()).sum(dim=1).clamp(min=1e-6)

        # Only compute contrastive for samples that have at least one positive
        has_pos = mask_pos.any(dim=1)
        if has_pos.any():
            L_contra = -torch.log(pos_sum / (pos_sum + neg_sum))
            L_contra = L_contra[has_pos].mean()
        else:
            L_contra = torch.tensor(0.0, device=z_d.device)

    loss = L_recon + lambda_kl * L_KL + lambda_contra * L_contra
    info = {
        'enc/L_recon': L_recon.item(),
        'enc/L_KL': L_KL.item(),
        'enc/L_contra': L_contra.item() if isinstance(L_contra, torch.Tensor) else 0.0,
    }
    return loss, info


def diffusion_loss(
    cf_diff,
    z_d: torch.Tensor,
    de_id: torch.Tensor,
) -> torch.Tensor:
    """
    Phase 3 loss for CounterfactualDiffusion.
    Delegates to cf_diff.ddpm_loss().

    Args:
        cf_diff:  CounterfactualDiffusion module
        z_d:      [B, d_model]  clean degradation codes (should be detached)
        de_id:    [B]           degradation type labels
    Returns:
        loss: scalar DDPM epsilon-prediction MSE
    """
    return cf_diff.ddpm_loss(z_d.detach(), de_id)


def causal_deconf_loss(
    bary_latent_deconf: torch.Tensor,
    bary_latent_clean: torch.Tensor,
    z_d_cf: torch.Tensor,
    lambda_align: float = 1.0,
    lambda_div: float = 0.1,
) -> tuple[torch.Tensor, dict]:
    """
    Phase 4 causal deconfounding loss.

    L_causal = lambda_align * L_bary_align + lambda_div * L_cf_div

    L_bary_align: deconfounded Z_bary should match the clean image's Z_bary
                  (the "ground truth" degradation-agnostic representation)
    L_cf_div:     counterfactual codes should be diverse across K types
                  (prevents mode collapse in the diffusion model)

    Args:
        bary_latent_deconf: [B, C, H, W]  deconfounded Z_bary from DeconfoundingModule
        bary_latent_clean:  [B, C, H, W]  Z_bary from forward pass on clean target
                                           (computed with no_grad in trainer)
        z_d_cf:             [B, K, d_model]  K counterfactual degradation codes
        lambda_align:       alignment loss weight (default 1.0)
        lambda_div:         diversity loss weight (default 0.01)

    Returns:
        loss: scalar total causal loss
        info: dict with individual loss values
    """
    # (1) Alignment: deconfounded Z_bary -> clean Z_bary
    L_align = F.mse_loss(bary_latent_deconf, bary_latent_clean.detach())

    # (2) Counterfactual diversity: penalize similar z_d_cf across types
    #     Encourages the diffusion model to produce varied interventional distributions
    B, K, D = z_d_cf.shape
    if K > 1:
        z_cf_norm = F.normalize(z_d_cf, dim=-1)                   # [B, K, D]
        # Pairwise cosine similarity between K codes [B, K, K]
        sim = torch.bmm(z_cf_norm, z_cf_norm.permute(0, 2, 1))
        # Exclude diagonal (self-similarity = 1)
        off_diag_mask = ~torch.eye(K, dtype=torch.bool, device=z_d_cf.device)
        off_diag_mask = off_diag_mask.unsqueeze(0).expand(B, -1, -1)
        L_div = sim[off_diag_mask].abs().mean()
    else:
        L_div = torch.tensor(0.0, device=z_d_cf.device)

    loss = lambda_align * L_align + lambda_div * L_div
    info = {
        'causal/L_align': L_align.item(),
        'causal/L_div': L_div.item() if isinstance(L_div, torch.Tensor) else 0.0,
    }
    return loss, info
