"""
DGCFR: Degradation-Guided Counterfactual Feature Restoration

A plug-in extension for BaryIR that addresses:
1. Spurious correlation between semantic features and degradation patterns
2. Biased estimation of degradation representations

Method: Counterfactual diffusion in the Z_res latent space + Pearl backdoor adjustment
"""

from .degradation_encoder import DegradationEncoder, DegradationDecoder
from .cf_diffusion import CounterfactualDiffusion, CosineNoiseScheduler
from .deconfounding import DeconfoundingModule
from .dgcfr_wrapper import BaryIR_DGCFR
from .losses import deg_encoder_loss, diffusion_loss, causal_deconf_loss

__all__ = [
    "DegradationEncoder",
    "DegradationDecoder",
    "CounterfactualDiffusion",
    "CosineNoiseScheduler",
    "DeconfoundingModule",
    "BaryIR_DGCFR",
    "deg_encoder_loss",
    "diffusion_loss",
    "causal_deconf_loss",
]
