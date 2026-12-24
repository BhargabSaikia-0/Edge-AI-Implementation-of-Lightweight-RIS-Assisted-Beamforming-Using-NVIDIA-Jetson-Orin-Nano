"""
train_workstation.py
====================
Full-featured unsupervised training of LRCNN-Large on a workstation GPU
(tested on NVIDIA A100/RTX-3090/RTX-4090; also works on multi-GPU with
torch.nn.DataParallel).

Trains on the big machine, saves a single checkpoint (.pt).
Copy that checkpoint to the Jetson Orin Nano, then run export_jetson.py.
The Jetson never needs PyTorch or this training script.

──────────────────────────────────────────────────────────────────────────────
Key features over the original lightweight train.py:
  ─ AMP (automatic mixed precision, float16): ~2× throughput on modern GPUs,
    identical accuracy as float32.
  ─ Cosine-annealing LR schedule with optional warm-up epochs.
  ─ Channel augmentation: random 0-mean complex Gaussian noise added to G, hr,
    hd to simulate measurement uncertainty — significantly improves
    generalisation across unseen channel realizations.
  ─ Gradient clipping (norm=5) to prevent rare explosion in early training.
  ─ Checkpoint: saves best (highest test SNR) and latest weights every epoch.
  ─ Resume: --resume path/to/checkpoint.pt re-loads model, optimiser, and
    epoch counter and continues training.
  ─ TensorBoard logging (loss curve + test SNR) when tensorboard is installed.
  ─ Multi-GPU DataParallel: automatically wraps the model if --device cuda and
    multiple GPUs are visible.
  ─ Detailed per-epoch console table (loss, test SNR, LR, elapsed time).
──────────────────────────────────────────────────────────────────────────────

Recommended workstation command (A100, N=32, M=8):
    python train_workstation.py \\
        --N 32 --M 8 \\
        --epochs 60 --batch-size 2048 --samples-per-epoch 500000 \\
        --warmup-epochs 3 \\
        --aug-noise-std 0.05 \\
        --device cuda \\
        --out lrcnn_large_N32.pt

Minimum viable run (quick sanity check, ~5 min on any modern GPU):
    python train_workstation.py --epochs 5 --batch-size 512 \\
        --samples-per-epoch 10000 --device cuda
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

from channels import generate_channels, build_input_sample, unsupervised_loss, mrt_precoder_and_snr
from model_large import LRCNNLarge, count_params

# ── Optional TensorBoard ──────────────────────────────────────────────────
try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    _TB_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────── #
#  Channel augmentation (training robustness)
# ─────────────────────────────────────────────────────────────────────────── #

def augment_channels(G, hr, hd, std: float):
    """
    Add small complex Gaussian noise to each channel tensor to simulate
    imperfect channel estimation at the ECN edge node.
    Only applied during training — not at inference/test time.

    std=0.0 disables augmentation (same as original paper's setup).
    std≈0.05 simulates mild pilot-based estimation error.
    """
    if std <= 0.0:
        return G, hr, hd
    noise_G  = std * (torch.randn_like(G.real)  + 1j * torch.randn_like(G.imag))
    noise_hr = std * (torch.randn_like(hr.real) + 1j * torch.randn_like(hr.imag))
    noise_hd = std * (torch.randn_like(hd.real) + 1j * torch.randn_like(hd.imag))
    return G + noise_G, hr + noise_hr, hd + noise_hd


# ─────────────────────────────────────────────────────────────────────────── #
#  LR schedule: linear warm-up + cosine annealing
# ─────────────────────────────────────────────────────────────────────────── #

def get_lr(epoch: int, total_epochs: int, warmup_epochs: int,
           base_lr: float, min_lr: float = 1e-6) -> float:
    """Returns the desired learning rate at the start of `epoch` (0-indexed)."""
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / max(1, warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    import math
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ─────────────────────────────────────────────────────────────────────────── #
#  Evaluation: average test SNR over a held-out set
# ─────────────────────────────────────────────────────────────────────────── #

@torch.no_grad()
def evaluate(model, N: int, M: int, P: float, noise_var: float,
             n_test: int, device: str) -> float:
    model.eval()
    G, hr, hd = generate_channels(n_test, M, N, device=device)
    Rbar = build_input_sample(G, hr, hd)
    theta_bar = model(Rbar)
    _, snr = mrt_precoder_and_snr(theta_bar, G, hr, hd, P=P, noise_var=noise_var)
    snr_db = 10 * torch.log10(snr.clamp_min(1e-12)).mean().item()
    model.train()
    return snr_db


# ─────────────────────────────────────────────────────────────────────────── #
#  Save / load checkpoint
# ─────────────────────────────────────────────────────────────────────────── #

def save_checkpoint(path: str, model, optimizer, scaler, epoch: int,
                    best_snr: float, args):
    # Unwrap DataParallel if needed
    state = model.module.state_dict() if isinstance(model, nn.DataParallel) \
        else model.state_dict()
    torch.save({
        "epoch":        epoch,
        "model_state":  state,
        "opt_state":    optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "best_snr":     best_snr,
        "N":            args.N,
        "M":            args.M,
        "args":         vars(args),
    }, path)


def load_checkpoint(path: str, model, optimizer, scaler, device: str):
    ckpt = torch.load(path, map_location=device)
    raw = model.module if isinstance(model, nn.DataParallel) else model
    raw.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["opt_state"])
    scaler.load_state_dict(ckpt["scaler_state"])
    start_epoch = ckpt["epoch"] + 1
    best_snr = ckpt.get("best_snr", -float("inf"))
    print(f"  Resumed from {path}  (epoch {ckpt['epoch']}, "
          f"best_snr={best_snr:.3f} dB)")
    return start_epoch, best_snr


# ─────────────────────────────────────────────────────────────────────────── #
#  Training loop
# ─────────────────────────────────────────────────────────────────────────── #

def train(args):
    # ── Setup ──────────────────────────────────────────────────────────────
    device = args.device
    P = 10 ** (args.tx_power_dbm / 10.0) / 1000.0   # dBm -> Watts
    use_amp = (device == "cuda") and not args.no_amp
    steps_per_epoch = max(1, args.samples_per_epoch // args.batch_size)

    # ── Model ──────────────────────────────────────────────────────────────
    model = LRCNNLarge(
        N=args.N,
        head_hidden=args.head_hidden,
        dropout=args.dropout,
        expand_ratio=args.expand_ratio,
    ).to(device)

    n_gpu = torch.cuda.device_count() if device == "cuda" else 0
    if n_gpu > 1:
        model = nn.DataParallel(model)
        print(f"Using {n_gpu} GPUs via DataParallel")

    n_params = count_params(model.module if isinstance(model, nn.DataParallel)
                             else model)
    print(f"\nLRCNN-Large  |  N={args.N}  M={args.M}  "
          f"params={n_params/1e6:.2f}M  AMP={use_amp}  device={device}")
    print(f"LR={args.lr}  warmup={args.warmup_epochs}ep  "
          f"batch={args.batch_size}  steps/epoch={steps_per_epoch}\n")

    # ── Optimizer + AMP scaler ─────────────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=use_amp)

    # ── TensorBoard ────────────────────────────────────────────────────────
    writer = None
    if _TB_AVAILABLE and args.logdir:
        writer = SummaryWriter(log_dir=args.logdir)
        print(f"TensorBoard logs -> {args.logdir}")

    # ── Resume ─────────────────────────────────────────────────────────────
    start_epoch = 1
    best_snr = -float("inf")
    if args.resume and os.path.exists(args.resume):
        start_epoch, best_snr = load_checkpoint(
            args.resume, model, optimizer, scaler, device)

    # ── Output paths ───────────────────────────────────────────────────────
    out_best   = args.out                              # e.g. lrcnn_large_N32.pt
    out_latest = args.out.replace(".pt", "_latest.pt")

    # ── Header row ─────────────────────────────────────────────────────────
    hdr = (f"{'Epoch':>6}  {'Loss':>14}  {'TestSNR(dB)':>12}  "
           f"{'LR':>10}  {'Time(s)':>8}  {'Best?':>6}")
    print(hdr)
    print("─" * len(hdr))

    # ════════════════════════════════════════════════════════════════════════
    #  Main epoch loop
    # ════════════════════════════════════════════════════════════════════════
    for epoch in range(start_epoch, args.epochs + 1):

        # ── Learning rate update ──────────────────────────────────────────
        lr = get_lr(epoch - 1, args.epochs, args.warmup_epochs,
                    base_lr=args.lr, min_lr=args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # ── Train steps ───────────────────────────────────────────────────
        t0 = time.time()
        total_loss = 0.0
        model.train()

        for _ in range(steps_per_epoch):
            # 1. Generate fresh i.i.d. channel realizations
            G, hr, hd = generate_channels(args.batch_size, args.M, args.N,
                                           device=device)
            # 2. Optional channel-noise augmentation
            G, hr, hd = augment_channels(G, hr, hd, std=args.aug_noise_std)

            # 3. Build image-like input (Eq. 9 / Fig. 2)
            Rbar = build_input_sample(G, hr, hd)

            # 4. Forward + loss  (AMP casts to fp16 inside here)
            with autocast(enabled=use_amp):
                theta_bar = model(Rbar)
                loss = unsupervised_loss(theta_bar, G, hr, hd)  # Eq. (11)

            # 5. Backward
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            # Gradient clipping before the optimizer step
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        # ── Evaluate ──────────────────────────────────────────────────────
        avg_loss = total_loss / steps_per_epoch
        snr_db   = evaluate(model, args.N, args.M, P, args.noise_var,
                             args.test_samples, device)
        elapsed  = time.time() - t0

        # ── Logging ───────────────────────────────────────────────────────
        is_best = snr_db > best_snr
        if is_best:
            best_snr = snr_db
            save_checkpoint(out_best, model, optimizer, scaler, epoch, best_snr, args)
        save_checkpoint(out_latest, model, optimizer, scaler, epoch, best_snr, args)

        flag = "  ★" if is_best else ""
        print(f"{epoch:6d}  {avg_loss:14.6e}  {snr_db:12.4f}  "
              f"{lr:10.2e}  {elapsed:8.1f}{flag}")

        if writer:
            writer.add_scalar("train/loss",    avg_loss, epoch)
            writer.add_scalar("eval/snr_db",   snr_db,   epoch)
            writer.add_scalar("train/lr",       lr,       epoch)

    # ── Done ──────────────────────────────────────────────────────────────
    print(f"\nTraining complete.  Best test SNR: {best_snr:.4f} dB")
    print(f"Best weights    → {out_best}")
    print(f"Latest weights  → {out_latest}")
    if writer:
        writer.close()


# ─────────────────────────────────────────────────────────────────────────── #
#  CLI
# ─────────────────────────────────────────────────────────────────────────── #

def parse_args():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Unsupervised workstation training of LRCNN-Large.")
    # System model
    ap.add_argument("--N",  type=int, default=32,   help="number of RIS elements")
    ap.add_argument("--M",  type=int, default=8,    help="number of AP antennas")
    ap.add_argument("--tx-power-dbm", type=float, default=20.0,
                    help="AP max transmit power (dBm)")
    ap.add_argument("--noise-var",    type=float, default=0.01,
                    help="AWGN noise variance σ²")
    # Training schedule
    ap.add_argument("--epochs",            type=int,   default=60)
    ap.add_argument("--batch-size",        type=int,   default=2048)
    ap.add_argument("--samples-per-epoch", type=int,   default=500_000)
    ap.add_argument("--test-samples",      type=int,   default=2000)
    ap.add_argument("--lr",                type=float, default=3e-4)
    ap.add_argument("--min-lr",            type=float, default=1e-6,
                    help="cosine-annealing floor LR")
    ap.add_argument("--warmup-epochs",     type=int,   default=3)
    ap.add_argument("--weight-decay",      type=float, default=1e-5)
    # Augmentation
    ap.add_argument("--aug-noise-std", type=float, default=0.05,
                    help="std of complex Gaussian noise added to G/hr/hd (0=off)")
    # Model architecture
    ap.add_argument("--head-hidden",   type=int,   default=768)
    ap.add_argument("--dropout",       type=float, default=0.2)
    ap.add_argument("--expand-ratio",  type=int,   default=6)
    # Runtime
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp",  action="store_true",
                    help="disable AMP (use full float32 everywhere)")
    ap.add_argument("--out",    type=str, default="lrcnn_large.pt",
                    help="output checkpoint filename")
    ap.add_argument("--resume", type=str, default=None,
                    help="resume from this checkpoint (.pt)")
    ap.add_argument("--logdir", type=str, default="runs/lrcnn_large",
                    help="TensorBoard log directory (empty string to disable)")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)