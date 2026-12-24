"""
Unsupervised Learning for Joint Beamforming Design in RIS-Aided ISAC Systems
Paper implementation skeleton — PyTorch

System:
  - BS with M antennas transmits to K single-antenna users
  - RIS with N passive elements assists both sensing and communication
  - One sensing target (angle estimation via CRB)

Variables:
  W  : (M, M) complex transmit beamforming matrix at BS
  phi: (N,)   complex RIS phase shifts (unit modulus)
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# 0.  SYSTEM PARAMETERS  (match the paper)
# ─────────────────────────────────────────────
M  = 8          # BS antennas
N  = 32         # RIS elements
K  = 1          # communication users
Pt = 10 ** (8 / 10)   # max transmit power  (8 dBm → linear)
sigma2_n = 10 ** (-20 / 10)   # noise power (-20 dBm)
tau_c    = 10 ** (10 / 10)    # min SINR threshold for user (10 dB)
alpha    = 0.8  # balancing coefficient in loss (sensing vs correlation)

BATCH  = 500    # training batch size (channel samples per step)
EPOCHS = 30
LR     = 1e-3

device = torch.device("cpu")   # force CPU — avoids CUDA allocator bug in some envs
print(f"Using device: {device}")


# ─────────────────────────────────────────────
# 1.  CHANNEL GENERATION
#     Rician fading — treated as i.i.d. complex Gaussian here for simplicity
#     Replace with ULA steering vectors for a more faithful implementation
# ─────────────────────────────────────────────
def generate_channels(batch_size):
    """
    Returns complex channel matrices (as real tensors with 2× last dim).
    G  : BS → RIS          shape (B, N, M)
    h_r: RIS → target path shape (B, N, 1)   (one-way; echo uses G^H Θ h_r)
    h_c: RIS → user        shape (B, N, 1)
    """
    def cplx(shape):
        r = torch.randn(*shape) / np.sqrt(2)
        i = torch.randn(*shape) / np.sqrt(2)
        return torch.complex(r, i)

    G   = cplx((batch_size, N, M))
    h_r = cplx((batch_size, N, 1))
    h_c = cplx((batch_size, N, 1))
    return G.to(device), h_r.to(device), h_c.to(device)


# ─────────────────────────────────────────────
# 2.  CHANNEL SAMPLE CONSTRUCTION
#     Paper Section III-B-1:
#     Samples are built from Φ̃_t = Φ̄_t Φ̄_t^H  and  Φ̃_c = Φ̄_c Φ̄_c^H
#     where Φ̄_t = diag(h_r^H) G  and  Φ̄_c = diag(h_c^H) G
#     Real + imaginary parts stacked → 4×N×N tensor per sample
# ─────────────────────────────────────────────
def build_samples(G, h_r, h_c):
    """
    Input:  G (B,N,M), h_r (B,N,1), h_c (B,N,1)
    Output: (B, 4, N, N) real tensor — the 'image-shaped' input to IBF-Net
    """
    # Φ̄_t = diag(h_r^H) @ G  →  element-wise: (B,N,1)* @ ... simpler:
    Phi_bar_t = h_r.conj() * G          # (B, N, M)  broadcast conjugate
    Phi_bar_c = h_c.conj() * G          # (B, N, M)

    # Φ̃ = Φ̄ Φ̄^H  →  (B, N, N)
    Phi_t = torch.bmm(Phi_bar_t, Phi_bar_t.conj().transpose(-1, -2))
    Phi_c = torch.bmm(Phi_bar_c, Phi_bar_c.conj().transpose(-1, -2))

    # Split real/imag → 4 channels
    sample = torch.stack([
        Phi_t.real, Phi_t.imag,
        Phi_c.real, Phi_c.imag
    ], dim=1)                            # (B, 4, N, N)

    return sample.float()


# ─────────────────────────────────────────────
# 3.  IBF-NET ARCHITECTURE
#     Paper Section III-B-2:
#     Standard Conv → L+1 DW-PW (depthwise-pointwise) blocks → AvgPool → FC
#     L = log2(N) − 1  →  for N=32: L=4 blocks after the first standard one
#
#     Output: θ̃ ∈ R^N  (raw phase values) → converted to unit-modulus via Euler
# ─────────────────────────────────────────────
class DWPWBlock(nn.Module):
    """Depthwise + Pointwise conv block (lightweight MobileNet-style)."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                            groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class IBFNet(nn.Module):
    """
    ISAC Beamforming Network.
    Input : (B, 4, N, N) real tensor (channel samples)
    Output: theta (B, N)  — RIS phase shifts in [0, 2π)
    """
    def __init__(self, N=32):
        super().__init__()
        L = int(np.log2(N)) - 1   # number of DW-PW blocks

        # Standard conv block (Conv + BN + ReLU)
        self.std_conv = nn.Sequential(
            nn.Conv2d(4, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # L+1 DW-PW blocks: first keeps spatial size, rest halve it
        blocks = [DWPWBlock(32, 64, stride=1)]
        in_ch = 64
        for i in range(L):
            out_ch = in_ch * 2
            blocks.append(DWPWBlock(in_ch, out_ch, stride=2))
            in_ch = out_ch
        self.backbone = nn.Sequential(*blocks)

        # After L halvings, spatial size = N / 2^L = 2
        final_ch = in_ch          # 64 * 2^L
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.fc   = nn.Linear(final_ch * 2 * 2, N)

    def forward(self, x):
        x = self.std_conv(x)
        x = self.backbone(x)
        x = self.pool(x)
        x = x.flatten(1)
        theta_raw = self.fc(x)                    # (B, N) real

        # Post-processing: unit-modulus constraint (eq. 11 in paper)
        # phi = cos(θ̃) + j·sin(θ̃)  →  |phi_n| = 1 for all n
        phi = torch.polar(torch.ones_like(theta_raw), theta_raw)  # (B, N) complex
        return phi


# ─────────────────────────────────────────────
# 4.  TRANSMIT BEAMFORMER  (Theorem 1 — closed form)
#     Given phi (hence Θ), channels H_t and h_c are fixed.
#     The optimal W is derived analytically in the paper.
#     Here we implement the simpler case: W = sqrt(Pt) * h_c / ||h_c||
#     (MRT toward user when channels are well-correlated)
# ─────────────────────────────────────────────
def compute_transmit_beamformer(phi, G, h_r, h_c):
    """
    phi: (B, N) complex — RIS phase shifts
    Returns W: (B, M, 1) complex transmit beamformer
    """
    # Θ = diag(phi)  applied via element-wise multiply
    # End-to-end comm channel: h_c^H = h_c^H Θ G  (B, M)
    Theta_phi = phi.unsqueeze(-1)                     # (B, N, 1)
    h_c_eff = (h_c.conj() * Theta_phi).squeeze(-1)   # (B, N)  after Θ
    h_c_eff = (h_c_eff.unsqueeze(1) @ G)             # (B, 1, M)
    h_c_eff = h_c_eff.squeeze(1)                      # (B, M)

    # MRT beamformer: w = sqrt(Pt) * h_c_eff^H / ||h_c_eff||
    norm = torch.norm(h_c_eff, dim=-1, keepdim=True).clamp(min=1e-8)
    W = (np.sqrt(Pt) * h_c_eff.conj() / norm).unsqueeze(-1)  # (B, M, 1)
    return W


# ─────────────────────────────────────────────
# 5.  LOSS FUNCTION
#     Paper eq. (13):  l2 = −(1/S) Σ [ ||H_t^s h_c^s||₂  +  α ||H_t^s||_F ]
#
#     - First term: maximize correlation between sensing & comm channels
#       → allows power reuse, easier to satisfy SINR while sensing
#     - Second term: directly maximize sensing channel gain
#     - α balances the two
#
#     Note: paper also adds SINR penalty; simplified version shown here
# ─────────────────────────────────────────────
def compute_loss(phi, G, h_r, h_c, W, alpha=0.8):
    """
    Compute unsupervised loss (negative = we minimize, so maximizing the gains).
    """
    Theta_phi = phi.unsqueeze(-1)     # (B, N, 1)

    # Effective sensing channel H_t = h_r h_r^H Θ G  → (B, N, M)
    # Simplified: H_t = (Theta @ h_r) @ ... let's use the compact form:
    # h_t^H = h_r^H Θ G  →  (B, 1, M)
    h_t_eff = (h_r.conj() * Theta_phi).squeeze(-1)   # (B, N)
    h_t_eff = (h_t_eff.unsqueeze(1) @ G).squeeze(1)  # (B, M)

    # Effective comm channel
    h_c_eff = (h_c.conj() * Theta_phi).squeeze(-1)
    h_c_eff = (h_c_eff.unsqueeze(1) @ G).squeeze(1)  # (B, M)

    # Channel correlation term: ||H_t^H h_c||  → simplified as |h_t^H h_c|
    corr = torch.abs(
        (h_t_eff.conj() * h_c_eff).sum(dim=-1)       # (B,)  inner product
    )

    # Sensing gain term: ||H_t||_F  → simplified as ||h_t||
    sensing_gain = torch.norm(h_t_eff, dim=-1)        # (B,)

    # SINR check (penalty if below threshold)
    # SINR = |h_c_eff @ W|^2 / sigma2
    signal_power = torch.abs(
        (h_c_eff.unsqueeze(1) @ W).squeeze()
    ) ** 2                                             # (B,)
    sinr = signal_power / sigma2_n
    sinr_penalty = torch.relu(tau_c - sinr).mean()    # penalize if below τ_c

    # Total loss (negative because we want to maximize)
    loss = -(corr + alpha * sensing_gain).mean() + sinr_penalty
    return loss


# ─────────────────────────────────────────────
# 6.  TRAINING LOOP
# ─────────────────────────────────────────────
def train():
    model = IBFNet(N=N).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    loss_history = []

    print(f"\nTraining IBF-Net | M={M}, N={N}, K={K}, α={alpha}")
    print(f"{'Epoch':>6} | {'Loss':>10} | {'Sensing SNR (dB)':>18}")
    print("-" * 42)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        G, h_r, h_c = generate_channels(BATCH)
        samples = build_samples(G, h_r, h_c)

        phi = model(samples)                           # (B, N) complex
        W   = compute_transmit_beamformer(phi, G, h_r, h_c)
        loss = compute_loss(phi, G, h_r, h_c, W, alpha=alpha)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Quick sensing SNR estimate for monitoring
        with torch.no_grad():
            Theta_phi = phi.unsqueeze(-1)
            h_t_eff = (h_r.conj() * Theta_phi).squeeze(-1)
            h_t_eff = (h_t_eff.unsqueeze(1) @ G).squeeze(1)
            sensing_snr_db = 10 * torch.log10(
                (torch.norm(h_t_eff, dim=-1)**2 / sigma2_n).mean()
            ).item()

        loss_history.append(loss.item())
        print(f"{epoch:>6} | {loss.item():>10.4f} | {sensing_snr_db:>18.2f}")

    return model, loss_history


# ─────────────────────────────────────────────
# 7.  EVALUATION
# ─────────────────────────────────────────────
def evaluate(model, n_test=100):
    model.eval()
    with torch.no_grad():
        G, h_r, h_c = generate_channels(n_test)
        samples = build_samples(G, h_r, h_c)
        phi = model(samples)
        W   = compute_transmit_beamformer(phi, G, h_r, h_c)

        # Sensing SNR
        Theta_phi = phi.unsqueeze(-1)
        h_t_eff = (h_r.conj() * Theta_phi).squeeze(-1)
        h_t_eff = (h_t_eff.unsqueeze(1) @ G).squeeze(1)
        sensing_snr = (torch.norm(h_t_eff, dim=-1)**2 / sigma2_n)

        # Comm SNR
        h_c_eff = (h_c.conj() * Theta_phi).squeeze(-1)
        h_c_eff = (h_c_eff.unsqueeze(1) @ G).squeeze(1)
        signal_power = torch.abs((h_c_eff.unsqueeze(1) @ W).squeeze())**2
        comm_snr = signal_power / sigma2_n

        print(f"\n── Evaluation on {n_test} test samples ──")
        print(f"  Avg sensing SNR : {10*torch.log10(sensing_snr.mean()).item():.2f} dB")
        print(f"  Avg comm SNR    : {10*torch.log10(comm_snr.mean()).item():.2f} dB")
        print(f"  SINR constraint : {10*np.log10(tau_c):.1f} dB threshold")
        frac_met = (comm_snr >= tau_c).float().mean().item()
        print(f"  SINR constraint met: {frac_met*100:.1f}% of samples")


# ─────────────────────────────────────────────
# 8.  PLOT LOSS CURVE
# ─────────────────────────────────────────────
def plot_loss(loss_history):
    plt.figure(figsize=(7, 4))
    plt.plot(loss_history, linewidth=1.5)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("IBF-Net training loss (unsupervised)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/loss_curve.png", dpi=150)
    plt.close()
    print("\nLoss curve saved to loss_curve.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    model, loss_history = train()
    evaluate(model)
    plot_loss(loss_history)
    torch.save(model.state_dict(), "/mnt/user-data/outputs/ibfnet_weights.pth")
    print("Model weights saved to ibfnet_weights.pth")
