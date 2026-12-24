"""
channels.py
-----------
Implements the SU-MISO RIS channel model of Section II and the image-like
training-sample construction of Section IV-A in:

  Z. Chen et al., "A Light-weight Learning Framework for RIS-assisted
  Beamforming Design with Mobile Edge Computing," IEEE ICCC 2023.

System model (Eq. 1-2):
    r = (hd^H + hr^H Theta^H G^H) w x + n
    h = G @ Theta @ hr + hd                       (overall M x 1 channel)

Shapes (paper notation):
    G  : M x N   (AP -> RIS)
    hr : N x 1   (RIS -> user)
    hd : M x 1   (AP -> user, direct link)
    Theta = diag(exp(j*theta)), theta in R^N      (RIS phase-shift matrix)

This module:
  1. Generates batched Rician (G, hr) and Rayleigh (hd) channels on a ULA,
     matching the simulation setup in Section V (8-antenna AP, N-element RIS,
     user random in a circular service zone -> modeled here via random AoA/AoD).
  2. Builds the SDR-equivalent matrix R (Eq. 9) and the real/imag-stacked
     image-like sample R_bar of shape (N+1, N+1, 2) used as CNN input (Fig. 2).
  3. Provides the unsupervised loss (Eq. 11) computed directly from
     (G, Theta, hr, hd) -- no R needed for the loss itself.

All tensor ops are batched and run happily on a Jetson Orin Nano GPU.
"""

import torch


# --------------------------------------------------------------------------- #
# Steering vectors / Rician-Rayleigh channel generation
# --------------------------------------------------------------------------- #

def _ula_steering(n_elems: int, angles: torch.Tensor, spacing: float = 0.5) -> torch.Tensor:
    """Uniform linear array steering vectors.

    Args:
        n_elems: number of antenna/RIS elements.
        angles:  (..., ) tensor of angles-of-arrival/departure in radians.
        spacing: element spacing in wavelengths (0.5 = half-wavelength).

    Returns:
        complex tensor of shape (..., n_elems)
    """
    idx = torch.arange(n_elems, device=angles.device, dtype=angles.dtype)
    phase = 2 * torch.pi * spacing * idx * torch.sin(angles).unsqueeze(-1)
    return torch.exp(1j * phase)


def generate_channels(batch_size: int, M: int, N: int, k_factor_db: float = 10.0,
                       device: str = "cpu", dtype=torch.complex64):
    """Generate one mini-batch of (G, hr, hd) channels.

    - G  (AP -> RIS) and hr (RIS -> user): Rician fading, ULA geometry,
      LoS component from random AoA/AoD + NLoS Rayleigh scatter component.
    - hd (AP -> user, direct path): pure Rayleigh fading (paper Section V).

    Returns:
        G  : (B, M, N) complex
        hr : (B, N)    complex
        hd : (B, M)    complex
    """
    real_dtype = torch.float32
    k = 10 ** (k_factor_db / 10.0)

    # ---- G: AP -> RIS (Rician) ----
    aod_ap = (torch.rand(batch_size, device=device, dtype=real_dtype) * 2 - 1) * (torch.pi / 3)
    aoa_ris = (torch.rand(batch_size, device=device, dtype=real_dtype) * 2 - 1) * (torch.pi / 3)
    a_M = _ula_steering(M, aod_ap)          # (B, M)
    a_N = _ula_steering(N, aoa_ris)         # (B, N)
    los_G = torch.einsum("bm,bn->bmn", a_M, a_N)
    nlos_G = (torch.randn(batch_size, M, N, device=device, dtype=real_dtype) +
              1j * torch.randn(batch_size, M, N, device=device, dtype=real_dtype)) / (2 ** 0.5)
    G = (k / (k + 1)) ** 0.5 * los_G + (1 / (k + 1)) ** 0.5 * nlos_G
    G = G.to(dtype)

    # ---- hr: RIS -> user (Rician) ----
    aod_ris = (torch.rand(batch_size, device=device, dtype=real_dtype) * 2 - 1) * (torch.pi / 3)
    a_N2 = _ula_steering(N, aod_ris)        # (B, N)
    los_hr = a_N2
    nlos_hr = (torch.randn(batch_size, N, device=device, dtype=real_dtype) +
               1j * torch.randn(batch_size, N, device=device, dtype=real_dtype)) / (2 ** 0.5)
    hr = (k / (k + 1)) ** 0.5 * los_hr + (1 / (k + 1)) ** 0.5 * nlos_hr
    hr = hr.to(dtype)

    # ---- hd: AP -> user (Rayleigh, direct path) ----
    hd = (torch.randn(batch_size, M, device=device, dtype=real_dtype) +
          1j * torch.randn(batch_size, M, device=device, dtype=real_dtype)) / (2 ** 0.5)
    hd = hd.to(dtype)

    # Simple large-scale path-loss shaping so direct vs. cascaded links are
    # comparable in magnitude (typical RIS literature: direct link weaker).
    G = G * 0.5
    hd = hd * 0.3

    return G, hr, hd


# --------------------------------------------------------------------------- #
# Eq. (9): R matrix  and  Fig. 2: image-like sample R_bar
# --------------------------------------------------------------------------- #

def build_R(G: torch.Tensor, hr: torch.Tensor, hd: torch.Tensor) -> torch.Tensor:
    """Builds the (N+1) x (N+1) complex matrix R of Eq. (9), batched.

        Phi = diag(conj(hr)) @ G^H            (N x M)
        R   = [[Phi Phi^H,   Phi hd   ],
               [hd^H Phi^H,  0        ]]

    Args:
        G : (B, M, N) complex
        hr: (B, N)    complex
        hd: (B, M)    complex
    Returns:
        R : (B, N+1, N+1) complex
    """
    B, M, N = G.shape
    Gh = G.conj().transpose(-1, -2)                       # (B, N, M)
    Phi = hr.conj().unsqueeze(-1) * Gh                     # (B, N, M)  (diag(hr*) @ G^H)
    PhiPhiH = torch.bmm(Phi, Phi.conj().transpose(-1, -2))  # (B, N, N)
    Phihd = torch.bmm(Phi, hd.unsqueeze(-1)).squeeze(-1)    # (B, N)

    R = torch.zeros(B, N + 1, N + 1, dtype=G.dtype, device=G.device)
    R[:, :N, :N] = PhiPhiH
    R[:, :N, N] = Phihd
    R[:, N, :N] = Phihd.conj()
    # R[:, N, N] stays 0, matching Eq. (9)
    return R


def build_input_sample(G: torch.Tensor, hr: torch.Tensor, hd: torch.Tensor) -> torch.Tensor:
    """Builds the CNN input sample R_bar (Fig. 2): real/imag of R stacked in
    a third ("channel") dimension -> shape (B, 2, N+1, N+1), NCHW for conv2d.
    """
    R = build_R(G, hr, hd)
    real = R.real
    imag = R.imag
    R_bar = torch.stack([real, imag], dim=1)  # (B, 2, N+1, N+1)
    return R_bar


# --------------------------------------------------------------------------- #
# Eq. (11): unsupervised loss, computed directly from channels + predicted theta
# --------------------------------------------------------------------------- #

def unsupervised_loss(theta_bar: torch.Tensor, G: torch.Tensor, hr: torch.Tensor,
                       hd: torch.Tensor) -> torch.Tensor:
    """l = -1/S * sum || G Theta hr + hd ||^2,   Theta = diag(exp(j*theta_bar))

    Since Theta is diagonal, Theta @ hr == exp(j*theta_bar) * hr (elementwise).
    """
    theta_unit = torch.exp(1j * theta_bar.to(torch.complex64))   # (B, N)
    theta_hr = theta_unit * hr                                    # (B, N)
    h_eff = torch.bmm(G, theta_hr.unsqueeze(-1)).squeeze(-1) + hd  # (B, M)
    power = (h_eff.abs() ** 2).sum(dim=-1)                         # (B,)
    return -power.mean()


# --------------------------------------------------------------------------- #
# MRT precoder + achieved SNR, given a chosen Theta (Eq. 2, Section II)
# --------------------------------------------------------------------------- #

def mrt_precoder_and_snr(theta_bar: torch.Tensor, G: torch.Tensor, hr: torch.Tensor,
                          hd: torch.Tensor, P: float, noise_var: float):
    """Computes the optimal MRT AP precoder w for a given RIS phase choice,
    and the resulting receive SNR (Eq. 2).

    Returns:
        w   : (B, M) complex, ||w||^2 = P
        snr : (B,)   real
    """
    theta_unit = torch.exp(1j * theta_bar.to(torch.complex64))
    theta_hr = theta_unit * hr
    h_eff = torch.bmm(G, theta_hr.unsqueeze(-1)).squeeze(-1) + hd      # (B, M)
    norm = h_eff.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w = (P ** 0.5) * (h_eff.conj() / norm)
    snr = (P * (h_eff.abs() ** 2).sum(dim=-1)) / noise_var
    return w, snr