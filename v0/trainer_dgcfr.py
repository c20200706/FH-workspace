"""
DGCFR Trainer (Phases 2, 3, 4)

Reuses the DataLoader and DDP infrastructure from the parent directory's
trainer_bary_ddp.py. Phase 1 is simply the existing BaryIR training.

Usage:
    # Phase 2: train degradation encoder (after Phase 1 checkpoint exists)
    python DGCFR/trainer_dgcfr.py --phase 2 \
        --resume checkpoint/phase1_baryir.pt \
        --nEpochs 30 --batchSize 3 --gpus 0,1

    # Phase 3: train counterfactual diffusion
    python DGCFR/trainer_dgcfr.py --phase 3 \
        --resume checkpoint/phase1_baryir.pt \
        --enc_resume checkpoint/phase2_enc.pt \
        --nEpochs 50 --batchSize 6

    # Phase 4: joint causal fine-tuning
    python DGCFR/trainer_dgcfr.py --phase 4 \
        --resume checkpoint/phase1_baryir.pt \
        --enc_resume checkpoint/phase2_enc.pt \
        --diff_resume checkpoint/phase3_diff.pt \
        --nEpochs 50 --batchSize 3
"""

import argparse
import os
import sys
import glob

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# Add parent directory to path to access BaryIR modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_bary import BaryNet, Potentials
from util.universal_dataset import TrainDataset
from utils import unfreeze, freeze

from DGCFR.degradation_encoder import DegradationEncoder, DegradationDecoder
from DGCFR.cf_diffusion import CounterfactualDiffusion
from DGCFR.deconfounding import DeconfoundingModule
from DGCFR.dgcfr_wrapper import BaryIR_DGCFR
from DGCFR.losses import deg_encoder_loss, diffusion_loss, causal_deconf_loss


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(description='DGCFR Training (Phases 2-4)')

    # Phase selection
    parser.add_argument('--phase', type=int, default=2, choices=[2, 3, 4],
                        help='Training phase: 2=encoder, 3=diffusion, 4=joint finetune')

    # Checkpoints
    parser.add_argument('--resume', type=str, default='',
                        help='Path to Phase 1 BaryIR checkpoint (.pt)')
    parser.add_argument('--enc_resume', type=str, default='',
                        help='Path to Phase 2 encoder checkpoint (.pt)')
    parser.add_argument('--diff_resume', type=str, default='',
                        help='Path to Phase 3 diffusion checkpoint (.pt)')

    # Training hyperparameters
    parser.add_argument('--nEpochs', type=int, default=30)
    parser.add_argument('--batchSize', type=int, default=3)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--patch_size', type=int, default=128)

    # Dataset args (mirror trainer_bary_ddp.py)
    parser.add_argument('--de_type', nargs='+',
                        default=['derain', 'dehaze', 'deblur', 'denoise_25', 'lowlight'])
    parser.add_argument('--num_sources', type=int, default=5)
    parser.add_argument('--denoise_dir', type=str, default='data/Train/Denoise/')
    parser.add_argument('--derain_dir', type=str, default='data/Train/Derain/')
    parser.add_argument('--dehaze_dir', type=str, default='data/Train/Dehaze/')
    parser.add_argument('--deblur_dir', type=str, default='data/Train/Deblur/')
    parser.add_argument('--lowlight_dir', type=str, default='data/Train/lowlight/')
    parser.add_argument('--single_dir', type=str, default='data/Train/single/')
    parser.add_argument('--data_file_dir', type=str, default='data_dir/')
    parser.add_argument('--degset', type=str,
                        default='./data/test/derain/Rain100L/input/')
    parser.add_argument('--tarset', type=str,
                        default='./data/test/derain/Rain100L/target/')
    parser.add_argument('--pairnum', type=int, default=10000000)
    parser.add_argument('--type', type=str, default='all')
    parser.add_argument('--Sigma', type=float, default=10000.0)
    parser.add_argument('--sigma', type=float, default=1.0)

    # DGCFR hyperparameters
    parser.add_argument('--d_model', type=int, default=256,
                        help='Degradation code dimension')
    parser.add_argument('--T', type=int, default=1000,
                        help='Diffusion timesteps')
    parser.add_argument('--cfg_scale', type=float, default=3.0,
                        help='CFG scale for counterfactual sampling')
    parser.add_argument('--ddim_steps', type=int, default=20,
                        help='DDIM steps for phase4 inference')
    parser.add_argument('--cf_update_freq', type=int, default=4,
                        help='Update counterfactual codes every N iterations (phase4)')

    # DDP
    parser.add_argument('--local_rank', type=int, default=-1)

    return parser


# ---------------------------------------------------------------------------
# DDP utilities
# ---------------------------------------------------------------------------

def setup_ddp(local_rank):
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(local_rank)


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def save_checkpoint(path, **kwargs):
    if is_main():
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save(kwargs, path)
        print(f'  [checkpoint saved] -> {path}')


# ---------------------------------------------------------------------------
# Lambda (degradation type prior) — mirrors trainer_bary_ddp.py lines 193-198
# ---------------------------------------------------------------------------

def compute_lambda(train_set):
    counts = train_set.get_num_samples()
    inv = [1.0 / c for c in counts]
    total = sum(inv)
    return [v / total for v in inv]


# ---------------------------------------------------------------------------
# Load BaryIR Phase 1 checkpoint
# ---------------------------------------------------------------------------

def load_baryir(opt, device):
    channels_latent = 48 * 8  # dim * 8 = 384
    barynet = BaryNet(decoder=True).to(device)
    pots = Potentials(num_potentials=opt.num_sources,
                      channels=channels_latent,
                      size=opt.patch_size).to(device)

    if opt.resume and os.path.isfile(opt.resume):
        ckpt = torch.load(opt.resume, map_location=device)
        # Handle DDP state dicts
        def strip_ddp(sd):
            return {k.replace('module.', ''): v for k, v in sd.items()}

        if 'BaryIR' in ckpt:
            barynet.load_state_dict(strip_ddp(ckpt['BaryIR'].state_dict()
                                              if hasattr(ckpt['BaryIR'], 'state_dict')
                                              else ckpt['BaryIR']), strict=False)
        if 'Pots' in ckpt:
            pots.load_state_dict(strip_ddp(ckpt['Pots'].state_dict()
                                           if hasattr(ckpt['Pots'], 'state_dict')
                                           else ckpt['Pots']), strict=False)
        if is_main():
            print(f'  [loaded BaryIR] <- {opt.resume}')
    else:
        if is_main():
            print('  [warning] no BaryIR checkpoint found, using random init')

    return barynet, pots


# ---------------------------------------------------------------------------
# Phase 2: Train DegradationEncoder + DegradationDecoder
# ---------------------------------------------------------------------------

def train_phase2(opt):
    local_rank = opt.local_rank
    use_ddp = local_rank >= 0

    if use_ddp:
        setup_ddp(local_rank)
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- Models ----
    barynet, _ = load_baryir(opt, device)
    barynet.eval()
    for p in barynet.parameters():
        p.requires_grad = False

    deg_enc = DegradationEncoder(d_model=opt.d_model).to(device)
    deg_dec = DegradationDecoder(d_model=opt.d_model).to(device)

    if use_ddp:
        barynet = DDP(barynet, device_ids=[local_rank], find_unused_parameters=False)
        deg_enc = DDP(deg_enc, device_ids=[local_rank], find_unused_parameters=False)
        deg_dec = DDP(deg_dec, device_ids=[local_rank], find_unused_parameters=False)

    # ---- Data ----
    train_set = TrainDataset(opt)
    lambda_weights = compute_lambda(train_set)

    sampler = DistributedSampler(train_set, shuffle=True) if use_ddp else None
    loader = DataLoader(train_set, batch_size=opt.batchSize,
                        sampler=sampler,
                        shuffle=(sampler is None),
                        num_workers=opt.threads,
                        pin_memory=True)

    # ---- Optimizer ----
    optimizer = torch.optim.Adam(
        list(deg_enc.parameters()) + list(deg_dec.parameters()),
        lr=opt.lr
    )

    # ---- Training loop ----
    for epoch in range(1, opt.nEpochs + 1):
        if sampler:
            sampler.set_epoch(epoch)

        total_loss = 0.0
        for it, batch in enumerate(loader):
            degraded = batch['degraded_patch'].to(device)
            de_id = batch['de_id'].to(device)

            # Get Z_res from frozen BaryNet
            with torch.no_grad():
                _, _, _, res_bary = barynet(degraded)

            # Encode
            z_d, z_d_mu, z_d_logvar = deg_enc(res_bary.detach())
            z_res_recon = deg_dec(z_d, target_size=res_bary.shape[-1])

            # Loss
            loss, info = deg_encoder_loss(
                z_d, z_d_mu, z_d_logvar,
                res_bary, z_res_recon,
                de_id,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if is_main() and it % 200 == 0:
                print(f'  Ep{epoch}({it}/{len(loader)}) '
                      f'recon={info["enc/L_recon"]:.4f} '
                      f'KL={info["enc/L_KL"]:.4f} '
                      f'contra={info["enc/L_contra"]:.4f}')

        if is_main():
            avg = total_loss / len(loader)
            print(f'[Phase2] Epoch {epoch}/{opt.nEpochs}  avg_loss={avg:.4f}')
            save_checkpoint(
                f'checkpoint/phase2_enc_ep{epoch}.pt',
                deg_enc=deg_enc.state_dict(),
                deg_dec=deg_dec.state_dict(),
                epoch=epoch,
            )

    if use_ddp:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Phase 3: Train CounterfactualDiffusion
# ---------------------------------------------------------------------------

def train_phase3(opt):
    local_rank = opt.local_rank
    use_ddp = local_rank >= 0

    if use_ddp:
        setup_ddp(local_rank)
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- Models ----
    barynet, _ = load_baryir(opt, device)
    barynet.eval()
    for p in barynet.parameters():
        p.requires_grad = False

    deg_enc = DegradationEncoder(d_model=opt.d_model).to(device)
    if opt.enc_resume and os.path.isfile(opt.enc_resume):
        ckpt = torch.load(opt.enc_resume, map_location=device)
        deg_enc.load_state_dict(
            {k.replace('module.', ''): v for k, v in ckpt['deg_enc'].items()}
        )
        if is_main():
            print(f'  [loaded encoder] <- {opt.enc_resume}')
    deg_enc.eval()
    for p in deg_enc.parameters():
        p.requires_grad = False

    cf_diff = CounterfactualDiffusion(
        d_model=opt.d_model, K=opt.num_sources, T=opt.T, cfg_scale=opt.cfg_scale
    ).to(device)

    if use_ddp:
        barynet = DDP(barynet, device_ids=[local_rank], find_unused_parameters=False)
        deg_enc = DDP(deg_enc, device_ids=[local_rank], find_unused_parameters=False)
        cf_diff_ddp = DDP(cf_diff, device_ids=[local_rank], find_unused_parameters=False)
    else:
        cf_diff_ddp = cf_diff

    # ---- Data ----
    train_set = TrainDataset(opt)
    sampler = DistributedSampler(train_set, shuffle=True) if use_ddp else None
    loader = DataLoader(train_set, batch_size=opt.batchSize * 2,  # larger batch for diffusion
                        sampler=sampler,
                        shuffle=(sampler is None),
                        num_workers=opt.threads,
                        pin_memory=True)

    # ---- Optimizer with warmup ----
    optimizer = torch.optim.Adam(cf_diff.parameters(), lr=opt.lr * 0.5)
    warmup_steps = 500
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps
    )

    global_step = 0

    for epoch in range(1, opt.nEpochs + 1):
        if sampler:
            sampler.set_epoch(epoch)

        total_loss = 0.0
        for it, batch in enumerate(loader):
            degraded = batch['degraded_patch'].to(device)
            de_id = batch['de_id'].to(device)

            # Get z_d from frozen encoder pipeline
            with torch.no_grad():
                _, _, _, res_bary = barynet(degraded)
                z_d, _, _ = deg_enc(res_bary.detach())

            # Compute DDPM loss
            if use_ddp:
                loss = cf_diff_ddp.module.ddpm_loss(z_d.detach(), de_id)
            else:
                loss = cf_diff.ddpm_loss(z_d.detach(), de_id)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cf_diff.parameters(), 1.0)
            optimizer.step()

            if global_step < warmup_steps:
                scheduler.step()

            global_step += 1
            total_loss += loss.item()

            if is_main() and it % 200 == 0:
                print(f'  Ep{epoch}({it}/{len(loader)}) diff_loss={loss.item():.5f}')

        if is_main():
            avg = total_loss / len(loader)
            print(f'[Phase3] Epoch {epoch}/{opt.nEpochs}  avg_loss={avg:.5f}')
            save_checkpoint(
                f'checkpoint/phase3_diff_ep{epoch}.pt',
                cf_diff=cf_diff.state_dict(),
                epoch=epoch,
            )

    if use_ddp:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Phase 4: Causal joint fine-tuning
# ---------------------------------------------------------------------------

def train_phase4(opt):
    local_rank = opt.local_rank
    use_ddp = local_rank >= 0

    if use_ddp:
        setup_ddp(local_rank)
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- Build DGCFR wrapper ----
    barynet, pots = load_baryir(opt, device)

    dgcfr = BaryIR_DGCFR(
        barynet=barynet,
        K=opt.num_sources,
        d_model=opt.d_model,
        T=opt.T,
        cfg_scale=opt.cfg_scale,
    ).to(device)

    # Load Phase 2 encoder
    if opt.enc_resume and os.path.isfile(opt.enc_resume):
        ckpt = torch.load(opt.enc_resume, map_location=device)
        dgcfr.deg_enc.load_state_dict(
            {k.replace('module.', ''): v for k, v in ckpt['deg_enc'].items()}
        )
        dgcfr.deg_dec.load_state_dict(
            {k.replace('module.', ''): v for k, v in ckpt['deg_dec'].items()}
        )
        if is_main():
            print(f'  [loaded encoder] <- {opt.enc_resume}')

    # Load Phase 3 diffusion
    if opt.diff_resume and os.path.isfile(opt.diff_resume):
        ckpt = torch.load(opt.diff_resume, map_location=device)
        dgcfr.cf_diff.load_state_dict(
            {k.replace('module.', ''): v for k, v in ckpt['cf_diff'].items()}
        )
        if is_main():
            print(f'  [loaded diffusion] <- {opt.diff_resume}')

    # Freeze diffusion (inference-only in Phase 4)
    dgcfr.freeze_diffusion()

    if use_ddp:
        dgcfr = DDP(dgcfr, device_ids=[local_rank], find_unused_parameters=True)

    def get_module(m):
        return m.module if use_ddp else m

    # ---- Optimizers ----
    # BaryNet: fine-tune with smaller lr (0.1x)
    optimizer_main = torch.optim.Adam(
        get_module(dgcfr).get_barynet_parameters(), lr=opt.lr * 0.1
    )
    # DGCFR encoder + decoder + deconf: normal lr
    optimizer_dgcfr = torch.optim.Adam(
        get_module(dgcfr).get_dgcfr_parameters(include_diffusion=False),
        lr=opt.lr
    )

    # ---- Data ----
    train_set = TrainDataset(opt)
    lambda_weights = compute_lambda(train_set)
    sampler = DistributedSampler(train_set, shuffle=True) if use_ddp else None
    loader = DataLoader(train_set, batch_size=opt.batchSize,
                        sampler=sampler,
                        shuffle=(sampler is None),
                        num_workers=opt.threads,
                        pin_memory=True)

    # Cached counterfactual codes (updated every cf_update_freq iterations)
    cached_z_d_cf = None

    for epoch in range(1, opt.nEpochs + 1):
        if sampler:
            sampler.set_epoch(epoch)

        total_loss = 0.0

        for it, batch in enumerate(loader):
            degraded = batch['degraded_patch'].to(device)
            target = batch['clean_patch'].to(device)
            de_id = batch['de_id'].to(device)

            # Forward pass on degraded image
            out, src_lat, bary_lat, res_bary, extras = get_module(dgcfr).barynet(degraded)
            # Unpack BaryNet outputs directly for loss computation
            out_restored, source_latent, bary_latent, res_bary_out = out, src_lat, bary_lat, res_bary

            # Re-run through full DGCFR (phase2 part for encoder loss)
            z_d, z_d_mu, z_d_logvar = get_module(dgcfr).deg_enc(res_bary_out)
            z_res_recon = get_module(dgcfr).deg_dec(z_d, target_size=res_bary_out.shape[-1])

            # Get clean target's Z_bary (no gradient needed)
            with torch.no_grad():
                _, _, bary_lat_clean, _ = get_module(dgcfr).barynet(target)

            # Update counterfactual cache every cf_update_freq iterations
            if it % opt.cf_update_freq == 0:
                with torch.no_grad():
                    cached_z_d_cf = get_module(dgcfr).cf_diff.sample_counterfactual(
                        z_d.detach(), list(range(opt.num_sources)),
                        ddim_steps=opt.ddim_steps
                    )

            # Apply deconfounding with cached z_d_cf
            bary_lat_deconf = get_module(dgcfr).deconf(
                bary_latent, cached_z_d_cf.detach(), lambda_weights
            )

            # ---- Loss computation ----
            # (A) BaryIR original reconstruction loss
            L_recon = opt.Sigma * F.l1_loss(out_restored, target)

            # (B) Encoder loss (same as Phase 2, but now gradients flow through)
            L_enc, enc_info = deg_encoder_loss(
                z_d, z_d_mu, z_d_logvar,
                res_bary_out, z_res_recon, de_id,
            )

            # (C) Causal deconfounding loss
            L_causal, causal_info = causal_deconf_loss(
                bary_lat_deconf, bary_lat_clean,
                cached_z_d_cf.detach(),
            )

            L_total = L_recon + 0.1 * L_enc + L_causal

            # ---- Backward ----
            optimizer_main.zero_grad()
            optimizer_dgcfr.zero_grad()
            L_total.backward()
            torch.nn.utils.clip_grad_norm_(get_module(dgcfr).parameters(), 1.0)
            optimizer_main.step()
            optimizer_dgcfr.step()

            total_loss += L_total.item()

            if is_main() and it % 100 == 0:
                print(f'  Ep{epoch}({it}/{len(loader)}) '
                      f'L_total={L_total.item():.2f} '
                      f'L_recon={L_recon.item():.2f} '
                      f'L_enc={L_enc.item():.4f} '
                      f'L_align={causal_info["causal/L_align"]:.4f} '
                      f'L_div={causal_info["causal/L_div"]:.4f}')

        if is_main():
            avg = total_loss / len(loader)
            print(f'[Phase4] Epoch {epoch}/{opt.nEpochs}  avg_loss={avg:.4f}')
            save_checkpoint(
                f'checkpoint/phase4_dgcfr_ep{epoch}.pt',
                barynet=get_module(dgcfr).barynet.state_dict(),
                deg_enc=get_module(dgcfr).deg_enc.state_dict(),
                deg_dec=get_module(dgcfr).deg_dec.state_dict(),
                deconf=get_module(dgcfr).deconf.state_dict(),
                epoch=epoch,
            )

    if use_ddp:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = build_parser()
    opt = parser.parse_args()

    # Auto-detect local_rank from environment (torchrun sets LOCAL_RANK)
    if opt.local_rank == -1:
        opt.local_rank = int(os.environ.get('LOCAL_RANK', -1))

    if opt.phase == 2:
        train_phase2(opt)
    elif opt.phase == 3:
        train_phase3(opt)
    elif opt.phase == 4:
        train_phase4(opt)
    else:
        raise ValueError(f'Unsupported phase: {opt.phase}. Use 2, 3, or 4.')
