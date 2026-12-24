"""
model_large.py  —  LRCNN-Large
================================
A significantly deeper/wider version of the paper's LRCNN, designed to be
trained on a workstation GPU and deployed (weights-only) to the Jetson Orin
Nano for inference.

Key upgrades over the paper's original lightweight LRCNN (model.py):
  ┌─────────────────────────────────────────────┬──────────┬──────────┐
  │ Feature                                     │ Paper    │ LRCNN-L  │
  ├─────────────────────────────────────────────┼──────────┼──────────┤
  │ Parameters (N=32)                           │ ~1.8M    │ ~9.6M    │
  │ Block type                                  │ DW-PW    │ MBConv   │
  │ Channel attention (SE)                      │ ✗        │ ✓        │
  │ Residual skip connections                   │ ✗        │ ✓        │
  │ Activation                                  │ ReLU     │ SiLU     │
  │ MLP head layers                             │ 1 (FC)   │ 2 + drop │
  │ Head normalization                          │ —        │ LayerNorm│
  │ Weight initialization                       │ default  │ Kaiming  │
  └─────────────────────────────────────────────┴──────────┴──────────┘

Architecture overview:
  Stem         : 3×3 std-conv, 2→32 ch, BN, SiLU
  Stage 0      : 1× MBConv  32→ 32, stride 1  (full spatial)
  Stage 1      : 2× MBConv  32→ 48, stride 2
  Stage 2      : 3× MBConv  48→ 80, stride 2
  Stage 3      : 4× MBConv  80→128, stride 2
  Stage 4      : 4× MBConv 128→192, stride 2
  Stage 5      : 2× MBConv 192→256, stride 1  (channel widen before pool)
  Global AvgPool → 256-d vector
  MLP Head     : Linear(256,512) + LayerNorm + SiLU + Dropout + Linear(512, N)
  Output       : theta_bar ∈ R^N  (apply output_processing() for unit-modulus)

MBConv block structure (expand_ratio = 4):
  [Expand]   1×1 conv : in_ch → in_ch×4        (pointwise, BN, SiLU)
  [DW]       3×3 dw   : in_ch×4 → in_ch×4      (groups=in_ch×4, BN, SiLU)
  [SE]       global-avg-pool → FC/4 → FC → sigmoid  (channel attention)
  [Project]  1×1 conv : in_ch×4 → out_ch        (pointwise, BN, no act)
  [Skip]     x + out  if in_ch == out_ch and stride == 1

Input/Output (identical contract to model.py):
  Input  : (B, 2, N+1, N+1)  — real/imag of R matrix stacked in dim-1 (Fig. 2)
  Output : (B, N)             — raw phase angles theta_bar (unbounded real)
Post-proc: call output_processing(theta_bar) → complex unit-modulus phases (Eq. 10)
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────── #
#  Squeeze-and-Excitation (SE) channel attention
# ─────────────────────────────────────────────────────────────────────────── #

class SEBlock(nn.Module):
    """
    Squeeze: global average pool → scalar per channel.
    Excite : two-layer MLP (with bottleneck) → per-channel scale in (0,1).
    Applied multiplicatively to the feature map.
    """
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        bottleneck = max(4, channels // reduction)
        self.gate = nn.Sequential(
            nn.Linear(channels, bottleneck, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, C, H, W)
        scale = self.gate(x.mean(dim=(2, 3)))       # (B, C)
        return x * scale[:, :, None, None]


# ─────────────────────────────────────────────────────────────────────────── #
#  MBConv block (Mobile Inverted Residual + SE)
# ─────────────────────────────────────────────────────────────────────────── #

class MBConvBlock(nn.Module):
    """
    Inverted-residual depthwise-separable block with Squeeze-and-Excitation.
    Residual skip is applied when in_ch == out_ch and stride == 1.
    """
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1,
                 expand_ratio: int = 4, se_reduction: int = 4):
        super().__init__()
        exp_ch = in_ch * expand_ratio
        self.use_skip = (stride == 1 and in_ch == out_ch)

        ops = []
        # 1. Expand (pointwise)
        if expand_ratio != 1:
            ops += [
                nn.Conv2d(in_ch, exp_ch, 1, bias=False),
                nn.BatchNorm2d(exp_ch),
                nn.SiLU(inplace=True),
            ]
        # 2. Depthwise conv
        ops += [
            nn.Conv2d(exp_ch, exp_ch, 3, stride=stride,
                      padding=1, groups=exp_ch, bias=False),
            nn.BatchNorm2d(exp_ch),
            nn.SiLU(inplace=True),
        ]
        # 3. Squeeze-and-Excitation
        ops.append(SEBlock(exp_ch, reduction=se_reduction))
        # 4. Project (pointwise, no activation — standard MBConv convention)
        ops += [
            nn.Conv2d(exp_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.block = nn.Sequential(*ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return out + x if self.use_skip else out


# ─────────────────────────────────────────────────────────────────────────── #
#  Stage: N repetitions of MBConv at the same channel width
# ─────────────────────────────────────────────────────────────────────────── #

def _make_stage(in_ch: int, out_ch: int, n_blocks: int,
                stride: int = 2, expand_ratio: int = 4) -> nn.Sequential:
    """First block may change spatial resolution (stride) or channel width.
    Subsequent blocks are stride-1 with residual skip."""
    blocks = [MBConvBlock(in_ch, out_ch, stride=stride,
                          expand_ratio=expand_ratio)]
    for _ in range(1, n_blocks):
        blocks.append(MBConvBlock(out_ch, out_ch, stride=1,
                                   expand_ratio=expand_ratio))
    return nn.Sequential(*blocks)


# ─────────────────────────────────────────────────────────────────────────── #
#  Default stage configuration  (~9.6 M parameters for N = 32)
# ─────────────────────────────────────────────────────────────────────────── #

# Each entry: (out_channels, n_blocks, first_block_stride)
#
# Spatial reduction path for N = 32 (input 33×33 after padding):
#   After stem : 33×33
#   Stage 0    : 33×33  (stride 1, warms up representation)
#   Stage 1    : 17×17  (stride 2)
#   Stage 2    :  9× 9
#   Stage 3    :  5× 5
#   Stage 4    :  3× 3
#   Stage 5    :  3× 3  (stride 1, deep channel refinement before pool)
#   AvgPool    :  1× 1  → 256-d vector
#
# For other N values AdaptiveAvgPool2d handles any remaining spatial size.

DEFAULT_STAGE_CFG = [
    # (out_channels, n_blocks, first_block_stride)
    # ~13.5 M parameters for N=32 with expand_ratio=6, head_hidden=768
    ( 32, 1, 1),   # Stage 0 — full spatial resolution, warms up features
    ( 48, 3, 2),   # Stage 1 → /2
    ( 80, 4, 2),   # Stage 2 → /4
    (128, 5, 2),   # Stage 3 → /8
    (192, 5, 2),   # Stage 4 → /16
    (256, 3, 1),   # Stage 5 — deep channel refinement (no spatial reduction)
]


# ─────────────────────────────────────────────────────────────────────────── #
#  LRCNN-Large
# ─────────────────────────────────────────────────────────────────────────── #

class LRCNNLarge(nn.Module):
    """
    Large LRCNN for workstation training + Jetson Orin Nano deployment.

    Args
    ----
    N            : number of RIS elements. Also determines input spatial size
                   (N+1 × N+1) and output dimension.
    stage_cfg    : list of (out_ch, n_blocks, stride) tuples. Defaults to
                   DEFAULT_STAGE_CFG (~9.6 M params).  Reduce out_ch or
                   n_blocks here to produce a lighter variant without changing
                   any other code.
    head_hidden  : size of the hidden layer in the 2-layer MLP phase-prediction
                   head (after global average pool).
    dropout      : dropout rate in the MLP head. Helps generalise across the
                   diverse channel conditions seen during unsupervised training.
    expand_ratio : MBConv pointwise-expansion factor (4 = default here, 6 for
                   EfficientNet-standard; higher = more parameters).
    """

    def __init__(self, N: int,
                 stage_cfg=None,
                 head_hidden: int = 768,
                 dropout: float = 0.2,
                 expand_ratio: int = 6):
        super().__init__()
        self.N = N
        cfg = stage_cfg if stage_cfg is not None else DEFAULT_STAGE_CFG

        # ── Stem: 2-channel R_bar → 32 feature maps ───────────────────────
        self.stem = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )

        # ── MBConv stages ─────────────────────────────────────────────────
        stages, in_ch = [], 32
        for (out_ch, n_blocks, stride) in cfg:
            stages.append(_make_stage(in_ch, out_ch, n_blocks,
                                       stride=stride, expand_ratio=expand_ratio))
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        final_ch = in_ch

        # ── Global average pool + MLP head ────────────────────────────────
        # LayerNorm instead of BatchNorm1d: works for batch-size 1 at inference
        # (BatchNorm1d with B=1 throws during training; fine at eval but fragile)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(final_ch, head_hidden, bias=False),
            nn.LayerNorm(head_hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(head_hidden, N),
        )

        self._init_weights()

    # ── Weight initialisation ──────────────────────────────────────────────
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ── Forward ───────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 2, N+1, N+1)  real/imag-stacked R matrix  →
        theta_bar : (B, N)     raw (unbounded) predicted phase angles
        """
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


# ─────────────────────────────────────────────────────────────────────────── #
#  Unit-modulus output processing — Eq. (10) of the paper
# ─────────────────────────────────────────────────────────────────────────── #

def output_processing(theta_bar: torch.Tensor) -> torch.Tensor:
    """
    Enforces |theta_hat_i| = 1 via Euler's formula (Eq. 10):
        theta_hat = cos(theta_bar) + j·sin(theta_bar)
    Returns a complex64 tensor of shape (B, N).
    Kept outside the nn.Module so the network exports cleanly to ONNX/TRT
    as a pure real-valued regressor (complex ops are not needed on-device).
    """
    c = theta_bar.float()
    return torch.cos(c).to(torch.complex64) + 1j * torch.sin(c).to(torch.complex64)


# ─────────────────────────────────────────────────────────────────────────── #
#  Utilities
# ─────────────────────────────────────────────────────────────────────────── #

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module, N: int):
    """Print a concise per-stage parameter breakdown."""
    total = count_params(model)
    print(f"\nLRCNN-Large (N={N})")
    print(f"{'Module':<30} {'Params':>12}")
    print("─" * 44)
    for name, mod in model.named_children():
        p = sum(x.numel() for x in mod.parameters() if x.requires_grad)
        print(f"  {name:<28} {p:>12,}")
    print("─" * 44)
    print(f"  {'TOTAL':<28} {total:>12,}  ({total/1e6:.2f} M)")


# ─────────────────────────────────────────────────────────────────────────── #
#  Quick smoke-test
# ─────────────────────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    import time
    for N in (16, 32, 64):
        m = LRCNNLarge(N)
        m.eval()
        x = torch.randn(4, 2, N + 1, N + 1)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = m(x)
        dt_ms = (time.perf_counter() - t0) * 1000
        assert out.shape == (4, N)
        print(f"N={N:3d}  params={count_params(m)/1e6:.2f}M  "
              f"output={tuple(out.shape)}  fwd={dt_ms:.1f}ms (batch=4, CPU)")
    print()
    model_summary(LRCNNLarge(32), 32)