"""Tier 2 Colab GPU Frontier F-06 (`L8.1.25` & `L8.1.25a_NOGO`, Round 113):
Full `IEEE-754 float64` 3D Triaxial Cosmological PM N-Body + Unified `L8.1.24`
Three-Scale Baryon-Sourced Master Dielectric Susceptibility Operator + Ab Initio
`256^3` Cosmic-Web `e_tot` KiDS-1000 Lensing + `131,072`-Particle Live Triaxial
Maxwellian Hills Evaporation + Dynamic Coma `DF44` Infall & Seam-Hysteresis.

Zero empirical target inversion: all VPFT physical parameters derive forward from the
frozen `L6.0.4` / `L8.1.24` zero-parameter spine.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


# =============================================================================
# 1. FROZEN L6.0.4 / L8.1.24 SPINE & OBSERVATIONAL BENCHMARKS
# =============================================================================
BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "f06_qumond_nbody",
    "GIT_COMMIT_REF": "round112_f06_triaxial_qumond_nbody",
    # Frozen Round 109/110 L0->L8 Spine & CODATA/IAU 2015 SI Anchors
    "LAMBDA_DE_STAR_EV": 2.4077052644687895e-3,
    "G_SI": 6.67430e-11,
    "C_SI": 299792458.0,
    "C_KMS": 299792.458,
    "HBAR_C_EV_M": 1.973269804e-7,
    "L_PL_M": 1.616255e-35,
    "M_SUN_KG": 1.98847e30,
    "KPC_M": 3.0856775814913673e19,
    "MPC_M": 3.0856775814913673e22,
    "G_KPC": 4.30091e-6,
    "SEC_PER_GYR": 3.15576e16,
    "M_P_EV": 938.27208816e6,
    "A_0_MOND_SI": 1.20e-10,
    "RHO_CRIT0_H2_MSUN_MPC3": 2.775366e11,
    # Planck 2018 cosmological baseline (A_s fixed solely from LCDM linear sigma8=0.8111)
    "H0_PLANCK": 67.36,
    "OMEGA_M_PLANCK": 0.3153,
    "OMEGA_B_H2_PLANCK": 0.02237,
    "OMEGA_L_PLANCK": 0.6847,
    "N_S_PLANCK": 0.9649,
    "SIGMA8_LCDM_PLANCK": 0.8111,
    "T_CMB_K": 2.7255,
    # Frozen VPFT topological spine parameters (Round 110 / Round 95)
    "R_DMB_TOPO": 5.34747,
    "Z_THAW_TOPO": 1.281,
    "DA_WALL": 0.03,
    "ICM_MEAN_MOL_WT": 0.59,
    "W_ARR_L8117": 0.9538,
    "M_STAR_GAL_MSUN": 1.0e11,
    # LSS & BOSS/eBOSS DR12/DR16 Confrontation Targets
    "S8_KIDS_LEGACY": 0.759,
    "S8_KIDS_1SIGMA_LO": 0.735,
    "S8_PLANCK": 0.832,
    "BOSS_EBOSS_FSIGMA8": (
        (0.38, 0.497, 0.045),
        (0.51, 0.459, 0.038),
        (0.61, 0.436, 0.034),
        (0.85, 0.315, 0.095),
        (1.48, 0.462, 0.045),
    ),
    # Mistele et al. (2024, ApJL 969, L3) Table 2 KiDS-1000 Weak-Lensing Samples
    "MISTELE24_H0_KMS_MPC": 73.0,
    "MISTELE24_LOG_MB_SYS_DEX": 0.10,
    "MISTELE24_OBS_FLATNESS": 0.995,
    "MISTELE24_LTG_1000": (
        (10.08, 131.8, 10.4),
        (10.66, 169.4, 12.1),
        (10.95, 197.5, 10.1),
        (11.23, 238.9, 12.8),
    ),
    "MISTELE24_ALL_300": (
        (10.10, 137.3, 11.5),
        (10.66, 182.1, 10.8),
        (10.96, 204.7, 8.2),
        (11.29, 260.2, 6.2),
    ),
    "MISTELE24_ALL_1000": (
        (10.11, 135.8, 9.6),
        (10.66, 175.3, 9.3),
        (10.96, 211.0, 6.6),
        (11.29, 259.4, 5.1),
    ),
    "KIDS_ISOLATED_ENV_DELTA": 0.30,
    "KIDS_COLD_SIGMA_KMS": 50.0,
    "KIDS_RMIN_KPC": 0.5,
    "KIDS_DISK_RD_REF_KPC": 3.0,
    "KIDS_DISK_MB_REF_MSUN": 5.0e10,
    "KIDS_RADIAL_WINDOW_300_KPC": (50.0, 300.0),
    "KIDS_RADIAL_WINDOW_1000_KPC": (50.0, 1000.0),
    # 7 Hills Mini-Halo Benchmarks (z = 1.281 -> 0)
    "HALO_EVAP_BENCHMARKS": (
        ("DDO154_LSB", 3.7e8, 1.5, 10.0, 1.0),
        ("NGC3198_Int", 2.9e10, 3.1, 8.5, 1.0),
        ("MW_Lstar", 6.0e10, 4.0, 8.0, 1.0),
        ("NGC2841_HSB_z128_prog", 1.85e11, 3.2, 7.0, 0.45),
        ("NGC2841_HSB_z0_full", 1.85e11, 4.2, 7.0, 1.0),
        ("Group_1p5e12", 1.5e12, 15.0, 5.0, 1.0),
        ("Cluster_A1795", 9.92e13, 150.0, 4.0, 1.0),
    ),
    "DT_Z128_TO_Z0_GYR": 8.85,
    # Coma Cluster & DF44 UDG Benchmark (van Dokkum et al. 2019)
    "COMA_M200_MSUN": 1.2e15,
    "COMA_R200_MPC": 2.2,
    "COMA_C200": 4.0,
    "COMA_KT0_KEV": 8.25,
    "COMA_RCORE_ICM_MPC": 0.29,
    "COMA_BETA_ICM_EXP": -0.45,
    "DF44_MB_MSUN": 3.0e8,
    "DF44_RHALF_KPC": 4.6,
    "DF44_SIGMA_OBS_KMS": 33.0,
    "DF44_SIGMA_OBS_ERR_KMS": 3.0,
    "DF44_TAU_SEAM_GYR": 1.5,
}


def derive_vpft_spine(b: Dict[str, Any]) -> Dict[str, float]:
    h0 = float(b["H0_PLANCK"])
    h = h0 / 100.0
    c_si = float(b["C_SI"])
    c_kms = float(b["C_KMS"])
    mpc_m = float(b["MPC_M"])
    pc_m = float(b["KPC_M"]) / 1000.0
    m_p_ev = float(b["M_P_EV"])
    lam_de_ev = float(b["LAMBDA_DE_STAR_EV"])
    hbar_c = float(b["HBAR_C_EV_M"])
    l_pl_m = float(b["L_PL_M"])
    om_m = float(b["OMEGA_M_PLANCK"])
    om_b = float(b["OMEGA_B_H2_PLANCK"]) / (h * h)
    om_l = float(b["OMEGA_L_PLANCK"])

    h0_si = h0 * 1.0e3 / mpc_m
    h0_mpc = h0 / c_kms
    g_star_si = c_si * h0_si / 6.0
    l_star_m = (c_si * c_si) / g_star_si
    e_kz_ev = hbar_c / math.sqrt(l_pl_m * (c_si / h0_si))
    phi_c4f = 2.0 * math.pi * math.sqrt(lam_de_ev / m_p_ev)
    phi_ckz = 2.0 * math.pi * math.sqrt(e_kz_ev / m_p_ev)

    l1_mpc = ((phi_c4f**2) * l_star_m) / mpc_m
    l2_mpc = ((phi_ckz**2) * l_star_m) / mpc_m
    rho_crit0 = float(b["RHO_CRIT0_H2_MSUN_MPC3"]) * h * h
    r_ws_mpc = (3.0 * float(b["M_STAR_GAL_MSUN"]) / (4.0 * math.pi * om_b * rho_crit0)) ** (1.0 / 3.0)

    v_crit_kms = c_kms * math.sqrt(phi_c4f)
    sigma_crit_kms = v_crit_kms / math.sqrt(3.0)
    z_thaw = float(b["Z_THAW_TOPO"])
    sigma0_kms = sigma_crit_kms * ((1.0 + z_thaw) ** (-0.75))
    kt_crit_kev = 1.0e-3 * float(b["ICM_MEAN_MOL_WT"]) * m_p_ev * ((sigma_crit_kms / c_kms) ** 2)

    r_dmb = float(b["R_DMB_TOPO"])
    f_qh = r_dmb / (1.0 + r_dmb)
    f_b_src = 1.0 - f_qh
    a_cross = 1.0 / (1.0 + z_thaw)

    return {
        "h0": h0,
        "h": h,
        "c_si": c_si,
        "c_kms": c_kms,
        "mpc_m": mpc_m,
        "kpc_m": float(b["KPC_M"]),
        "pc_m": pc_m,
        "m_sun": float(b["M_SUN_KG"]),
        "g_si": float(b["G_SI"]),
        "g_kpc": float(b["G_KPC"]),
        "sec_per_gyr": float(b["SEC_PER_GYR"]),
        "a0_si": float(b["A_0_MOND_SI"]),
        "g_star_si": g_star_si,
        "g_star_kpc": g_star_si * (float(b["KPC_M"]) / 1.0e6),
        "om_m": om_m,
        "om_b": om_b,
        "om_l": om_l,
        "h0_si": h0_si,
        "h0_mpc": h0_mpc,
        "phi_c4f": phi_c4f,
        "l1_mpc": l1_mpc,
        "l2_mpc": l2_mpc,
        "l1_pc": l1_mpc * 1.0e6,
        "l2_pc": l2_mpc * 1.0e6,
        "r_ws_mpc": r_ws_mpc,
        "v_crit_kms": v_crit_kms,
        "phi_c_kms2": v_crit_kms * v_crit_kms,
        "sigma0_kms": sigma0_kms,
        "kt_crit_kev": kt_crit_kev,
        "r_dmb": r_dmb,
        "f_qh": f_qh,
        "f_b_src": f_b_src,
        "a_cross": a_cross,
        "da_wall": float(b["DA_WALL"]),
        "rho_crit0_msun_mpc3": rho_crit0,
        "rho_crit0_msun_kpc3": rho_crit0 * 1.0e-9,
    }


def eh98_bao_transfer_np(k_mpc: np.ndarray, b: Dict[str, Any]) -> Tuple[np.ndarray, float]:
    h = float(b["H0_PLANCK"]) / 100.0
    omh2 = float(b["OMEGA_M_PLANCK"]) * h * h
    obh2 = float(b["OMEGA_B_H2_PLANCK"])
    fb = obh2 / omh2
    fc = 1.0 - fb
    th = float(b["T_CMB_K"]) / 2.7

    z_eq = 2.5e4 * omh2 * (th**-4)
    k_eq = 7.46e-2 * omh2 * (th**-2)
    b1 = 0.313 * (omh2**-0.419) * (1.0 + 0.607 * (omh2**0.674))
    b2 = 0.238 * (omh2**0.223)
    z_d = 1291.0 * (omh2**0.251) / (1.0 + 0.659 * (omh2**0.828)) * (1.0 + b1 * (obh2**b2))
    r_d_rat = 31.5 * obh2 * (th**-4) * (1000.0 / z_d)
    r_eq_rat = 31.5 * obh2 * (th**-4) * (1000.0 / z_eq)
    r_drag_mpc = (
        (2.0 / (3.0 * k_eq))
        * math.sqrt(6.0 / r_eq_rat)
        * math.log((math.sqrt(1.0 + r_d_rat) + math.sqrt(r_d_rat + r_eq_rat)) / (1.0 + math.sqrt(r_eq_rat)))
    )
    k_silk = 1.6 * (obh2**0.52) * (omh2**0.73) * (1.0 + (10.4 * omh2) ** -0.95)
    a1 = ((46.9 * omh2) ** 0.670) * (1.0 + (32.1 * omh2) ** -0.532)
    a2 = ((12.0 * omh2) ** 0.424) * (1.0 + (45.0 * omh2) ** -0.582)
    alpha_c = (a1 ** -fb) * (a2 ** (-(fb**3)))
    b1c = 0.944 / (1.0 + (458.0 * omh2) ** -0.708)
    b2c = (0.395 * omh2) ** -0.0266
    beta_c = 1.0 / (1.0 + b1c * ((fc**b2c) - 1.0))

    y_d = (1.0 + z_eq) / (1.0 + z_d)
    g_y = y_d * (
        -6.0 * math.sqrt(1.0 + y_d)
        + (2.0 + 3.0 * y_d) * math.log((math.sqrt(1.0 + y_d) + 1.0) / (math.sqrt(1.0 + y_d) - 1.0))
    )
    alpha_b = 2.07 * k_eq * r_drag_mpc * ((1.0 + r_d_rat) ** -0.75) * g_y
    beta_b = 0.5 + fb + (3.0 - 2.0 * fb) * math.sqrt((17.2 * omh2) ** 2 + 1.0)
    beta_node = 8.41 * (omh2**0.435)

    def _t0(ka: np.ndarray, ab: float, bc: float) -> np.ndarray:
        q = ka / (13.41 * k_eq)
        c_term = 14.2 / ab + 386.0 / (1.0 + 69.9 * (q**1.08))
        l_term = np.log(math.e + 1.8 * bc * q)
        return l_term / (l_term + c_term * q * q)

    ks = k_mpc * r_drag_mpc
    fw = 1.0 / (1.0 + (ks / 5.4) ** 4)
    t_c = fw * _t0(k_mpc, 1.0, beta_c) + (1.0 - fw) * _t0(k_mpc, alpha_c, beta_c)
    s_t = r_drag_mpc / ((1.0 + (beta_node / ks) ** 3) ** (1.0 / 3.0))
    ks_t = np.maximum(k_mpc * s_t, 1.0e-12)
    t_b = (
        _t0(k_mpc, 1.0, 1.0) / (1.0 + (ks / 5.2) ** 2)
        + alpha_b / (1.0 + (beta_b / ks) ** 3) * np.exp(-((k_mpc / k_silk) ** 1.4))
    ) * (np.sin(ks_t) / ks_t)
    return fc * t_c + fb * t_b, r_drag_mpc


def build_growth_table(om_m: float, om_l: float, a_min: float = 1.0e-3, n_tab: int = 2048) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute linear LCDM D(a)/D(1) and f(a) on log-spaced a via RK4 (never called per PM step)."""
    ln_a = np.linspace(math.log(a_min), 0.0, n_tab)
    dlna = float(ln_a[1] - ln_a[0])
    d_arr = np.empty(n_tab, dtype=np.float64)
    g_arr = np.empty(n_tab, dtype=np.float64)
    dv, gv = a_min, a_min
    d_arr[0], g_arr[0] = dv, gv

    def _rhs(lna: float, d_v: float, g_v: float) -> Tuple[float, float]:
        av = math.exp(lna)
        e2 = om_m / (av**3) + om_l
        om_a = (om_m / (av**3)) / e2
        dlne = -1.5 * om_a
        return g_v, -(2.0 + dlne) * g_v + 1.5 * om_a * d_v

    for i in range(n_tab - 1):
        x0 = float(ln_a[i])
        k1d, k1g = _rhs(x0, dv, gv)
        k2d, k2g = _rhs(x0 + 0.5 * dlna, dv + 0.5 * dlna * k1d, gv + 0.5 * dlna * k1g)
        k3d, k3g = _rhs(x0 + 0.5 * dlna, dv + 0.5 * dlna * k2d, gv + 0.5 * dlna * k2g)
        k4d, k4g = _rhs(x0 + dlna, dv + dlna * k3d, gv + dlna * k3g)
        dv += (dlna / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d)
        gv += (dlna / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        d_arr[i + 1] = dv
        g_arr[i + 1] = gv

    d_norm = d_arr / d_arr[-1]
    f_arr = g_arr / d_arr
    return ln_a, d_norm, f_arr


# =============================================================================
# 2. BLOCK A + B: 3-GRID CUDA FLOAT64 3D PM + L8.1.24 HELMHOLTZ-QUMOND & COSMIC EFE
# =============================================================================
def _cic_deposit_chunked(pos: torch.Tensor, n_grid: int, dx: float, chunk_size: int = 2_097_152) -> torch.Tensor:
    device = pos.device
    rho_flat = torch.zeros(n_grid**3, dtype=torch.float64, device=device)
    n_part = pos.shape[0]
    inv_dx = 1.0 / dx
    n2 = n_grid * n_grid
    for start in range(0, n_part, chunk_size):
        p = pos[start : start + chunk_size]
        gp = p * inv_dx
        f0 = torch.floor(gp)
        i0 = f0.to(torch.long) % n_grid
        f = gp - f0
        i1 = (i0 + 1) % n_grid
        omf = 1.0 - f
        for bx in (0, 1):
            wx = f[:, 0] if bx else omf[:, 0]
            ix = (i1[:, 0] if bx else i0[:, 0]) * n2
            for by in (0, 1):
                wxy = wx * (f[:, 1] if by else omf[:, 1])
                ixy = ix + (i1[:, 1] if by else i0[:, 1]) * n_grid
                for bz in (0, 1):
                    w = wxy * (f[:, 2] if bz else omf[:, 2])
                    idx = ixy + (i1[:, 2] if bz else i0[:, 2])
                    rho_flat.index_add_(0, idx, w)
    # Normalize mean particle count per cell (n_part / n_grid^3)
    mean_ppc = float(n_part) / float(n_grid**3)
    return rho_flat.view(n_grid, n_grid, n_grid) / mean_ppc - 1.0


def _cic_gather_chunked(
    pos: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor, fz: torch.Tensor, n_grid: int, dx: float, chunk_size: int = 2_097_152
) -> torch.Tensor:
    device = pos.device
    n_part = pos.shape[0]
    out = torch.empty((n_part, 3), dtype=torch.float64, device=device)
    fx_f = fx.reshape(-1)
    fy_f = fy.reshape(-1)
    fz_f = fz.reshape(-1)
    inv_dx = 1.0 / dx
    n2 = n_grid * n_grid
    for start in range(0, n_part, chunk_size):
        end = min(start + chunk_size, n_part)
        p = pos[start:end]
        gp = p * inv_dx
        f0 = torch.floor(gp)
        i0 = f0.to(torch.long) % n_grid
        f = gp - f0
        i1 = (i0 + 1) % n_grid
        omf = 1.0 - f
        ax = torch.zeros(end - start, dtype=torch.float64, device=device)
        ay = torch.zeros_like(ax)
        az = torch.zeros_like(ax)
        for bx in (0, 1):
            wx = f[:, 0] if bx else omf[:, 0]
            ix = (i1[:, 0] if bx else i0[:, 0]) * n2
            for by in (0, 1):
                wxy = wx * (f[:, 1] if by else omf[:, 1])
                ixy = ix + (i1[:, 1] if by else i0[:, 1]) * n_grid
                for bz in (0, 1):
                    w = wxy * (f[:, 2] if bz else omf[:, 2])
                    idx = ixy + (i1[:, 2] if bz else i0[:, 2])
                    ax.addcmul_(fx_f[idx], w)
                    ay.addcmul_(fy_f[idx], w)
                    az.addcmul_(fz_f[idx], w)
        out[start:end, 0] = ax
        out[start:end, 1] = ay
        out[start:end, 2] = az
    return out


def _build_fourier_grid(n_grid: int, l_box_mpc: float, device: torch.device) -> Dict[str, torch.Tensor]:
    dx = l_box_mpc / float(n_grid)
    freq_full = torch.fft.fftfreq(n_grid, d=dx, dtype=torch.float64, device=device) * (2.0 * math.pi)
    freq_r = torch.fft.rfftfreq(n_grid, d=dx, dtype=torch.float64, device=device) * (2.0 * math.pi)
    kx = freq_full[:, None, None]
    ky = freq_full[None, :, None]
    kz = freq_r[None, None, :]
    k2 = kx * kx + ky * ky + kz * kz
    kmag = torch.sqrt(k2)
    wx = torch.sinc(freq_full * dx / (2.0 * math.pi))[:, None, None]
    wy = torch.sinc(freq_full * dx / (2.0 * math.pi))[None, :, None]
    wz = torch.sinc(freq_r * dx / (2.0 * math.pi))[None, None, :]
    wcic2 = (wx * wy * wz) ** 2
    invk2_deconv = torch.where(k2 > 0.0, 1.0 / (torch.clamp(k2, min=1.0e-30) * wcic2), torch.zeros_like(k2))
    invk2_raw = torch.where(k2 > 0.0, 1.0 / torch.clamp(k2, min=1.0e-30), torch.zeros_like(k2))
    # Zero Nyquist real gradient for strict real symmetry
    kx_g = kx.clone()
    ky_g = ky.clone()
    kz_g = kz.clone()
    kx_g[n_grid // 2, 0, 0] = 0.0
    ky_g[0, n_grid // 2, 0] = 0.0
    kz_g[0, 0, -1] = 0.0
    return {
        "dx": dx,
        "kx": kx_g,
        "ky": ky_g,
        "kz": kz_g,
        "k2": k2,
        "kmag": kmag,
        "invk2_deconv": invk2_deconv,
        "invk2_raw": invk2_raw,
    }


def _compute_pm_acceleration(
    delta: torch.Tensor,
    fgrid: Dict[str, torch.Tensor],
    a_val: float,
    mode: str,
    sp: Dict[str, float],
    d_lin_ratio: float,
    y_amb_ir: float,
    true_test_gravity: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (fx, fy, fz) in Mpc (du/d(ln a) ODE RHS) or true test-particle gravity when true_test_gravity=True."""
    n_grid = delta.shape[0]
    shape3 = (n_grid, n_grid, n_grid)
    kx, ky, kz = fgrid["kx"], fgrid["ky"], fgrid["kz"]
    k2, kmag = fgrid["k2"], fgrid["kmag"]
    invk2_deconv, invk2_raw = fgrid["invk2_deconv"], fgrid["invk2_raw"]

    om_m, om_l = sp["om_m"], sp["om_l"]
    h0, h0_mpc = sp["h0"], sp["h0_mpc"]
    e2 = om_m / (a_val**3) + om_l
    om_a = (om_m / (a_val**3)) / e2
    ha = h0 * math.sqrt(e2)
    scale = 1.5 * om_a

    dk = torch.fft.rfftn(delta)

    if mode == "LCDM":
        base_k = dk * invk2_deconv * scale
        fx = torch.fft.irfftn(1j * kx * base_k, s=shape3)
        fy = torch.fft.irfftn(1j * ky * base_k, s=shape3)
        fz = torch.fft.irfftn(1j * kz * base_k, s=shape3)
        del dk, base_k
        return fx, fy, fz

    phiN_c2_k = (-1.5 * om_m * (h0_mpc**2) / a_val) * dk * invk2_deconv
    phiN_x = torch.fft.irfftn(phiN_c2_k, s=shape3)
    w_x = torch.abs(phiN_x) / sp["phi_c4f"]
    s_kubo = 1.0 / (1.0 + w_x * w_x * w_x * w_x)
    del phiN_x, w_x

    fac_a0 = 6.0 / (h0_mpc * a_val)
    gN_a0_x = torch.fft.irfftn(-1j * kx * phiN_c2_k * fac_a0, s=shape3)
    gN_a0_y = torch.fft.irfftn(-1j * ky * phiN_c2_k * fac_a0, s=shape3)
    gN_a0_z = torch.fft.irfftn(-1j * kz * phiN_c2_k * fac_a0, s=shape3)
    del phiN_c2_k

    gN_mag = torch.sqrt(gN_a0_x * gN_a0_x + gN_a0_y * gN_a0_y + gN_a0_z * gN_a0_z)
    f_b_src = sp["f_b_src"]
    f_qh = sp["f_qh"]
    y_ir_a = (y_amb_ir * d_lin_ratio) / (a_val * a_val)
    if mode == "VPFT_L8124":
        yb2 = (f_b_src * gN_mag) ** 2 + (f_b_src * y_ir_a) ** 2
        chi_q = torch.sqrt(0.5 + torch.sqrt(0.25 + 1.0 / torch.clamp(yb2, min=1.0e-30))) - 1.0
        pref = f_b_src * chi_q * s_kubo
    elif mode == "NOGO_UNTRUNCATED_TOTAL_MATTER":
        yb2 = gN_mag**2 + y_ir_a**2
        chi_q = torch.sqrt(0.5 + torch.sqrt(0.25 + 1.0 / torch.clamp(yb2, min=1.0e-30))) - 1.0
        pref = chi_q * s_kubo
    else:
        raise ValueError(f"Unknown mode: {mode}")
    del gN_mag, yb2, chi_q, s_kubo

    a0_over_aH2 = 1.0 / (6.0 * a_val * h0_mpc * e2)
    factor = pref * a0_over_aH2
    del pref

    gp_xk = torch.fft.rfftn(factor * gN_a0_x)
    gp_yk = torch.fft.rfftn(factor * gN_a0_y)
    gp_zk = torch.fft.rfftn(factor * gN_a0_z)
    del factor, gN_a0_x, gN_a0_y, gN_a0_z

    k_dot_gp = kx * gp_xk + ky * gp_yk + kz * gp_zk
    del gp_xk, gp_yk, gp_zk

    k_phys = kmag / a_val
    x1 = k_phys * sp["l1_mpc"]
    x2 = k_phys * sp["l2_mpc"]
    xr = kmag * sp["r_ws_mpc"]
    if mode == "VPFT_L8124":
        k_master = (xr * xr) / ((1.0 + x1 * x1) * (1.0 + x2 * x2) * (1.0 + xr * xr))
    else:
        k_master = 1.0 / ((1.0 + x1 * x1) * (1.0 + x2 * x2))

    w_th = 0.5 * (1.0 + math.tanh((a_val - sp["a_cross"]) / sp["da_wall"]))
    sig_a = sp["sigma0_kms"] / a_val
    kj2 = 1.5 * om_a * ((a_val * ha) / sig_a) ** 2
    jeans = 1.0 / (1.0 + k2 / kj2)
    geff_n = 1.0 if true_test_gravity else ((1.0 - w_th) + w_th * (f_b_src + f_qh * jeans) if mode == "VPFT_L8124" else 1.0)

    base_k = dk * invk2_deconv * scale * geff_n
    proj_k = (1.0 if true_test_gravity else w_th) * k_master * k_dot_gp * invk2_raw
    del dk, k_dot_gp, k_phys, x1, x2, xr, k_master, jeans, geff_n

    fx = torch.fft.irfftn(1j * kx * base_k + kx * proj_k, s=shape3)
    fy = torch.fft.irfftn(1j * ky * base_k + ky * proj_k, s=shape3)
    fz = torch.fft.irfftn(1j * kz * base_k + kz * proj_k, s=shape3)
    del base_k, proj_k
    return fx, fy, fz


def _measure_power_spectrum_3d(
    delta_k: torch.Tensor, fgrid: Dict[str, torch.Tensor], l_box_mpc: float, h: float, k_edges_mpc: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute isotropic P(k) in (Mpc/h)^3 and periodic raw box sigma8."""
    n_grid = delta_k.shape[0]
    shape3 = (n_grid, n_grid, n_grid)
    kmag = fgrid["kmag"]
    # Weight each rfftn coefficient properly (interior kz planes count twice)
    mult = torch.full_like(kmag, 2.0)
    mult[:, :, 0] = 1.0
    if n_grid % 2 == 0:
        mult[:, :, -1] = 1.0

    # Window top-hat sigma_8 on the box
    r8_mpc = 8.0 / h
    kr = kmag * r8_mpc
    w8 = torch.where(kr > 0.0, 3.0 * (torch.sin(kr) - kr * torch.cos(kr)) / torch.clamp(kr**3, min=1.0e-30), torch.ones_like(kr))
    sig8_box = float(torch.sqrt(torch.mean(torch.fft.irfftn(delta_k * w8, s=shape3) ** 2)).item())

    p_mode = (delta_k.real**2 + delta_k.imag**2) * ((l_box_mpc * h) ** 3) / (float(n_grid) ** 6)
    k_flat = kmag.reshape(-1)
    p_flat = (p_mode * mult).reshape(-1)
    m_flat = mult.reshape(-1)

    edges_t = torch.tensor(k_edges_mpc, dtype=torch.float64, device=kmag.device)
    pk_vals = np.zeros(len(k_edges_mpc) - 1, dtype=np.float64)
    keff_vals = np.zeros(len(k_edges_mpc) - 1, dtype=np.float64)
    for j in range(len(k_edges_mpc) - 1):
        mask = (k_flat >= edges_t[j]) & (k_flat < edges_t[j + 1]) & (k_flat > 0.0)
        wsum = float(m_flat[mask].sum().item())
        if wsum > 0.0:
            pk_vals[j] = float(p_flat[mask].sum().item()) / wsum
            keff_vals[j] = float((k_flat[mask] * m_flat[mask]).sum().item()) / wsum
        else:
            pk_vals[j] = np.nan
            keff_vals[j] = 0.5 * (k_edges_mpc[j] + k_edges_mpc[j + 1])
    return keff_vals, pk_vals, sig8_box


def _evolve_pm_box(
    n_grid: int,
    n_steps: int,
    mode: str,
    pos0: torch.Tensor,
    vel0: torch.Tensor,
    l_box_mpc: float,
    a_init: float,
    sp: Dict[str, float],
    ln_a_tab: np.ndarray,
    d_norm_tab: np.ndarray,
    y_amb_ir: float,
    device: torch.device,
    snapshot_zs: Tuple[float, ...] = (),
    compute_z0_fields: bool = False,
) -> Dict[str, Any]:
    fgrid = _build_fourier_grid(n_grid, l_box_mpc, device)
    dx = fgrid["dx"]
    shape3 = (n_grid, n_grid, n_grid)
    om_m, om_l, h = sp["om_m"], sp["om_l"], sp["h"]

    pos = pos0.clone()
    vel = vel0.clone()

    # Build eta schedule inserting small centered pairs around each target redshift for f*sigma8
    base_etas = list(np.linspace(math.log(a_init), 0.0, n_steps + 1))
    all_etas = set(round(float(e), 12) for e in base_etas)
    z_snap_info: Dict[float, Tuple[float, float]] = {}
    snap_pairs: Dict[float, float] = {}
    delta_snap = 0.008
    for zt in snapshot_zs:
        eta_t = -math.log(1.0 + zt)
        all_etas.add(round(eta_t - delta_snap, 12))
        all_etas.add(round(eta_t + delta_snap, 12))
        snap_pairs[round(eta_t - delta_snap, 12)] = (zt, -1.0)
        snap_pairs[round(eta_t + delta_snap, 12)] = (zt, +1.0)
    eta_sched = np.array(sorted(all_etas), dtype=np.float64)

    kmag = fgrid["kmag"]
    r8_mpc = 8.0 / h
    kr = kmag * r8_mpc
    w8 = torch.where(kr > 0.0, 3.0 * (torch.sin(kr) - kr * torch.cos(kr)) / torch.clamp(kr**3, min=1.0e-30), torch.ones_like(kr))
    w8_rsd = torch.where(kmag <= 0.15 * h, w8, torch.zeros_like(w8))

    def _box_sig8(pos_cur: torch.Tensor, win: torch.Tensor = w8) -> float:
        delta_c = _cic_deposit_chunked(pos_cur, n_grid, dx)
        dk_c = torch.fft.rfftn(delta_c)
        val = float(torch.sqrt(torch.mean(torch.fft.irfftn(dk_c * win, s=shape3) ** 2)).item())
        del delta_c, dk_c
        return val

    snap_store: Dict[float, Dict[str, float]] = {}
    for i in range(len(eta_sched) - 1):
        eta0 = float(eta_sched[i])
        eta1 = float(eta_sched[i + 1])
        deta = eta1 - eta0
        if deta < 1.0e-11:
            continue

        pos.add_(0.5 * deta * vel)
        pos.remainder_(l_box_mpc)

        eta_mid = 0.5 * (eta0 + eta1)
        a_mid = math.exp(eta_mid)
        e2 = om_m / (a_mid**3) + om_l
        om_a = (om_m / (a_mid**3)) / e2
        damp = 2.0 - 1.5 * om_a
        d_lin_ratio = float(np.interp(eta_mid, ln_a_tab, d_norm_tab))

        delta_mid = _cic_deposit_chunked(pos, n_grid, dx)
        fx, fy, fz = _compute_pm_acceleration(delta_mid, fgrid, a_mid, mode, sp, d_lin_ratio, y_amb_ir)
        del delta_mid
        acc = _cic_gather_chunked(pos, fx, fy, fz, n_grid, dx)
        del fx, fy, fz

        c_den = 1.0 / (1.0 + 0.5 * deta * damp)
        vel.mul_((1.0 - 0.5 * deta * damp) * c_den).add_(acc, alpha=deta * c_den)
        del acc

        pos.add_(0.5 * deta * vel)
        pos.remainder_(l_box_mpc)

        key1 = round(eta1, 12)
        if key1 in snap_pairs:
            zt, sign = snap_pairs[key1]
            s8_val = _box_sig8(pos, w8_rsd)
            snap_store.setdefault(zt, {})["minus" if sign < 0 else "plus"] = s8_val

    delta_z0 = _cic_deposit_chunked(pos, n_grid, dx)
    dk_z0 = torch.fft.rfftn(delta_z0)
    sig8_rsd_box = float(torch.sqrt(torch.mean(torch.fft.irfftn(dk_z0 * w8_rsd, s=shape3) ** 2)).item())
    k_edges = np.geomspace(2.0 * math.pi / l_box_mpc, math.pi * n_grid / l_box_mpc, 28)
    k_eff, pk_arr, sig8_box = _measure_power_spectrum_3d(dk_z0, fgrid, l_box_mpc, h, k_edges)

    fs8_box = {}
    for zt in snapshot_zs:
        d_s = snap_store[zt]
        s_m, s_p = d_s["minus"], d_s["plus"]
        fs8_box[zt] = (s_p - s_m) / (2.0 * delta_snap)

    out: Dict[str, Any] = {
        "sig8_box": sig8_box,
        "sig8_rsd_box": sig8_rsd_box,
        "k_eff_mpc": k_eff,
        "pk_mpc3h3": pk_arr,
        "fs8_box": fs8_box,
        "k_edges_mpc": k_edges,
    }

    if compute_z0_fields:
        # Compute z=0 smoothed cosmic-web external acceleration e_tot(x) and ambient density delta_env(x)
        fx0, fy0, fz0 = _compute_pm_acceleration(
            delta_z0, fgrid, 1.0, mode, sp, 1.0, y_amb_ir, true_test_gravity=True
        )
        # Convert ODE acceleration g/(a H0^2) at a=1 into dimensionless g/g_star = (g_phys/a0) = g_ode * 6 * h0_mpc
        ode_to_gstar = 6.0 * sp["h0_mpc"]
        gx_k = torch.fft.rfftn(fx0 * ode_to_gstar)
        gy_k = torch.fft.rfftn(fy0 * ode_to_gstar)
        gez_in = fz0 * ode_to_gstar
        gz_k = torch.fft.rfftn(gez_in)
        del fx0, fy0, fz0, gez_in

        w_rws = torch.exp(-0.5 * fgrid["k2"] * (sp["r_ws_mpc"] ** 2))
        gex = torch.fft.irfftn(gx_k * w_rws, s=shape3)
        gey = torch.fft.irfftn(gy_k * w_rws, s=shape3)
        gez = torch.fft.irfftn(gz_k * w_rws, s=shape3)
        del gx_k, gy_k, gz_k, w_rws

        e_ir = y_amb_ir  # already in a0 = g_star units
        e_tot = torch.sqrt(gex * gex + gey * gey + gez * gez + e_ir * e_ir)
        del gex, gey, gez

        r_env_mpc = 4.0 / h
        w_env = torch.exp(-0.5 * fgrid["k2"] * (r_env_mpc**2))
        delta_env = torch.fft.irfftn(dk_z0 * w_env, s=shape3)
        del w_env

        out["e_tot_np"] = e_tot.cpu().numpy()
        out["delta_env_np"] = delta_env.cpu().numpy()
        out["delta_z0_32"] = delta_z0.view(32, n_grid // 32, 32, n_grid // 32, 32, n_grid // 32).mean(dim=(1, 3, 5)).cpu().numpy()
        out["e_tot_32"] = e_tot.view(32, n_grid // 32, 32, n_grid // 32, 32, n_grid // 32).mean(dim=(1, 3, 5)).cpu().numpy()
        del e_tot, delta_env

    del pos, vel, delta_z0, dk_z0, fgrid, w8, w8_rsd, kr, kmag
    torch.cuda.empty_cache()
    return out


def run_block_a_and_b(sp: Dict[str, float], device: torch.device) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Execute Block A (3-grid 64/128/256 + 256^3 production LCDM/VPFT/NOGO) & Block B (cosmic EFE + KiDS)."""
    t_ab0 = time.perf_counter()
    b = BENCHMARKS
    h = sp["h"]
    om_m, om_l = sp["om_m"], sp["om_l"]
    n_s = float(b["N_S_PLANCK"])
    sig8_cal = float(b["SIGMA8_LCDM_PLANCK"])
    l_box_mpc = 128.0 / h
    a_init = 1.0 / 11.0
    eta_init = math.log(a_init)

    k_eh = np.geomspace(1.0e-4, 50.0, 2400)
    tk_eh, r_drag_mpc = eh98_bao_transfer_np(k_eh * h, b)
    w8_eh = 3.0 * (np.sin(k_eh * 8.0) - (k_eh * 8.0) * np.cos(k_eh * 8.0)) / ((k_eh * 8.0) ** 3)
    pk_raw = (k_eh**n_s) * (tk_eh**2)
    pk_eh = pk_raw * (sig8_cal**2) / float(np.trapezoid(pk_raw * (w8_eh**2) * (k_eh**3) / (2.0 * math.pi**2), np.log(k_eh)))

    ln_a_tab, d_norm_tab, f_lin_tab = build_growth_table(om_m, om_l)
    d_init_ratio = float(np.interp(eta_init, ln_a_tab, d_norm_tab))
    f_init_lin = float(np.interp(eta_init, ln_a_tab, f_lin_tab))

    kf_mpc = 2.0 * math.pi / l_box_mpc
    m_ir = (k_eh * h) < kf_mpc
    y_amb_ir = math.sqrt(
        float(
            np.trapezoid(
                ((1.5 * om_m * (sp["h0_mpc"] ** 2) / (k_eh[m_ir] * h)) ** 2)
                * pk_eh[m_ir]
                * (k_eh[m_ir] ** 3)
                / (2.0 * math.pi**2),
                np.log(k_eh[m_ir]),
            )
        )
    ) * (sp["c_si"] ** 2 / sp["mpc_m"]) / sp["a0_si"]

    # ---- Suite A1: Shared-Band 3-Grid Convergence (N = 64, 128, 256) ----
    # Generate strictly band-limited common IC on N_base = 64 with |n| <= 18
    n_base = 64
    fg_base = _build_fourier_grid(n_base, l_box_mpc, device)
    white_base = torch.tensor(
        np.random.default_rng(11201).standard_normal((n_base, n_base, n_base)),
        dtype=torch.float64,
        device=device,
    )
    wk_base = torch.fft.rfftn(white_base) / math.sqrt(float(n_base**3))
    km_base = fg_base["kmag"].cpu().numpy()
    pk_base_grid = np.zeros_like(km_base)
    m_pos = km_base > 0.0
    pk_base_grid[m_pos] = np.interp(np.log(km_base[m_pos] / h), np.log(k_eh), pk_eh) / (h**3)
    # Band-limit to |nx|,|ny|,|nz| <= 18 so identical Fourier modes embed into 64, 128, 256 cleanly
    idx_f = torch.fft.fftfreq(n_base, d=1.0 / n_base, device=device).round().to(torch.long)
    idx_r = torch.fft.rfftfreq(n_base, d=1.0 / n_base, device=device).round().to(torch.long)
    in_band = (
        (idx_f.abs()[:, None, None] <= 18)
        & (idx_f.abs()[None, :, None] <= 18)
        & (idx_r[None, None, :] <= 18)
    )
    amp_base = torch.tensor(np.sqrt(pk_base_grid / (l_box_mpc**3)) * (n_base**3), dtype=torch.float64, device=device)
    dk_band_base = torch.where(in_band, wk_base * amp_base, torch.zeros_like(wk_base))
    del white_base, wk_base, amp_base, fg_base

    triad_specs = ((64, 40), (128, 80), (256, 160))
    triad_sig8: Dict[int, float] = {}
    for n_g, n_st in triad_specs:
        fg_n = _build_fourier_grid(n_g, l_box_mpc, device)
        dx_n = fg_n["dx"]
        dk_n = torch.zeros((n_g, n_g, n_g // 2 + 1), dtype=torch.complex128, device=device)
        scale_embed = (float(n_g) / float(n_base)) ** 3
        # Positive and negative freq corners (0..18 and -18..-1)
        dk_n[:19, :19, :19] = dk_band_base[:19, :19, :19] * scale_embed
        dk_n[-18:, :19, :19] = dk_band_base[-18:, :19, :19] * scale_embed
        dk_n[:19, -18:, :19] = dk_band_base[:19, -18:, :19] * scale_embed
        dk_n[-18:, -18:, :19] = dk_band_base[-18:, -18:, :19] * scale_embed

        phi_za_k = dk_n * (-d_init_ratio) * fg_n["invk2_raw"]
        psi_x = torch.fft.irfftn(-1j * fg_n["kx"] * phi_za_k, s=(n_g, n_g, n_g)).reshape(-1)
        psi_y = torch.fft.irfftn(-1j * fg_n["ky"] * phi_za_k, s=(n_g, n_g, n_g)).reshape(-1)
        psi_z = torch.fft.irfftn(-1j * fg_n["kz"] * phi_za_k, s=(n_g, n_g, n_g)).reshape(-1)
        psi = torch.stack([psi_x, psi_y, psi_z], dim=-1)
        del dk_n, phi_za_k, psi_x, psi_y, psi_z, fg_n

        g1d = torch.arange(n_g, dtype=torch.float64, device=device) * dx_n
        qx, qy, qz = torch.meshgrid(g1d, g1d, g1d, indexing="ij")
        qgrid = torch.stack([qx.reshape(-1), qy.reshape(-1), qz.reshape(-1)], dim=-1)
        del qx, qy, qz, g1d

        pos_t = torch.remainder(qgrid + psi, l_box_mpc)
        vel_t = f_init_lin * psi
        del qgrid, psi

        res_t = _evolve_pm_box(
            n_g, n_st, "VPFT_L8124", pos_t, vel_t, l_box_mpc, a_init, sp, ln_a_tab, d_norm_tab, y_amb_ir, device
        )
        triad_sig8[n_g] = float(res_t["sig8_box"])
        del pos_t, vel_t
        torch.cuda.empty_cache()

    del dk_band_base
    torch.cuda.empty_cache()

    d12 = abs(triad_sig8[128] - triad_sig8[64])
    d23 = abs(triad_sig8[256] - triad_sig8[128])
    p_pm = math.log2(max(d12, 1.0e-30) / max(d23, 1.0e-30))
    pm_fine_drift = d23 / max(triad_sig8[256], 1.0e-12)

    # ---- Suite A2: Full-Bandwidth 256^3 (16,777,216 Particles) Production Runs ----
    n_prod = 256
    n_steps_prod = 96
    fg_p = _build_fourier_grid(n_prod, l_box_mpc, device)
    dx_p = fg_p["dx"]
    white_prod = torch.tensor(
        np.random.default_rng(11202).standard_normal((n_prod, n_prod, n_prod)),
        dtype=torch.float64,
        device=device,
    )
    wk_prod = torch.fft.rfftn(white_prod) / math.sqrt(float(n_prod**3))
    del white_prod
    km_p = fg_p["kmag"].cpu().numpy()
    pk_p_grid = np.zeros_like(km_p)
    m_pos_p = km_p > 0.0
    pk_p_grid[m_pos_p] = np.interp(np.log(km_p[m_pos_p] / h), np.log(k_eh), pk_eh) / (h**3)
    amp_p = torch.tensor(np.sqrt(pk_p_grid / (l_box_mpc**3)) * (n_prod**3), dtype=torch.float64, device=device)
    dk_p0 = wk_prod * amp_p
    del wk_prod, amp_p, pk_p_grid

    phi_za_p = dk_p0 * (-d_init_ratio) * fg_p["invk2_raw"]
    psi_px = torch.fft.irfftn(-1j * fg_p["kx"] * phi_za_p, s=(n_prod, n_prod, n_prod)).reshape(-1)
    psi_py = torch.fft.irfftn(-1j * fg_p["ky"] * phi_za_p, s=(n_prod, n_prod, n_prod)).reshape(-1)
    psi_pz = torch.fft.irfftn(-1j * fg_p["kz"] * phi_za_p, s=(n_prod, n_prod, n_prod)).reshape(-1)
    psi_p = torch.stack([psi_px, psi_py, psi_pz], dim=-1)
    del dk_p0, phi_za_p, psi_px, psi_py, psi_pz, fg_p

    g1d_p = torch.arange(n_prod, dtype=torch.float64, device=device) * dx_p
    qx_p, qy_p, qz_p = torch.meshgrid(g1d_p, g1d_p, g1d_p, indexing="ij")
    qgrid_p = torch.stack([qx_p.reshape(-1), qy_p.reshape(-1), qz_p.reshape(-1)], dim=-1)
    del qx_p, qy_p, qz_p, g1d_p

    pos_prod0 = torch.remainder(qgrid_p + psi_p, l_box_mpc)
    vel_prod0 = f_init_lin * psi_p
    del qgrid_p, psi_p
    torch.cuda.empty_cache()

    z_targets = tuple(float(row[0]) for row in b["BOSS_EBOSS_FSIGMA8"])
    res_lcdm = _evolve_pm_box(
        n_prod, n_steps_prod, "LCDM", pos_prod0, vel_prod0, l_box_mpc, a_init, sp, ln_a_tab, d_norm_tab, y_amb_ir, device, snapshot_zs=z_targets
    )
    res_vpft = _evolve_pm_box(
        n_prod, n_steps_prod, "VPFT_L8124", pos_prod0, vel_prod0, l_box_mpc, a_init, sp, ln_a_tab, d_norm_tab, y_amb_ir, device, snapshot_zs=z_targets, compute_z0_fields=True
    )
    res_nogo = _evolve_pm_box(
        n_prod, n_steps_prod, "NOGO_UNTRUNCATED_TOTAL_MATTER", pos_prod0, vel_prod0, l_box_mpc, a_init, sp, ln_a_tab, d_norm_tab, y_amb_ir, device
    )
    del pos_prod0, vel_prod0
    torch.cuda.empty_cache()

    s8_lcdm_box = float(res_lcdm["sig8_box"])
    s8_vpft_box = float(res_vpft["sig8_box"])
    s8_nogo_box = float(res_nogo["sig8_box"])

    # Cosmic-variance-cancelled S_8^* normalized at k >= k_fund relative to LCDM and stitched with analytical IR
    om_fac = math.sqrt(om_m / 0.30)
    s8_vpft_star = sig8_cal * (s8_vpft_box / s8_lcdm_box) * om_fac
    s8_vpft_linear_rsd_star = sig8_cal * (float(res_vpft["sig8_rsd_box"]) / float(res_lcdm["sig8_rsd_box"])) * om_fac
    s8_nogo_star = sig8_cal * (s8_nogo_box / s8_lcdm_box) * om_fac

    # Shell-ratio stitched S_8^* using full EH98 + nonlinear box P_vpft(k)/P_lcdm(k)
    keff_arr = res_vpft["k_eff_mpc"]
    pk_l = res_lcdm["pk_mpc3h3"]
    pk_v = res_vpft["pk_mpc3h3"]
    valid = np.isfinite(pk_l) & np.isfinite(pk_v) & (pk_l > 0.0) & (pk_v > 0.0)
    ratio_k = np.ones_like(k_eh)
    ratio_vals = pk_v[valid] / pk_l[valid]
    k_eh_h_mpc = k_eh * h
    in_box_k = k_eh_h_mpc >= kf_mpc
    ratio_k[in_box_k] = np.interp(np.log(k_eh_h_mpc[in_box_k]), np.log(keff_arr[valid]), ratio_vals, right=ratio_vals[-1])
    sig8_stitched = math.sqrt(
        float(np.trapezoid(pk_eh * ratio_k * (w8_eh**2) * (k_eh**3) / (2.0 * math.pi**2), np.log(k_eh)))
    )
    s8_stitched_star = sig8_stitched * om_fac

    # BOSS/eBOSS f*sigma_8(z) normalized cleanly to analytical EH98 growth baseline * 3D ratio
    boss_rows: List[Dict[str, float]] = []
    chi2_boss = 0.0
    max_boss_pull = 0.0
    for zt, obs_v, err_v in b["BOSS_EBOSS_FSIGMA8"]:
        eta_t = -math.log(1.0 + float(zt))
        d_lin_z = float(np.interp(eta_t, ln_a_tab, d_norm_tab))
        f_lin_z = float(np.interp(eta_t, ln_a_tab, f_lin_tab))
        fs8_lin_z = f_lin_z * (sig8_cal * d_lin_z)
        fs8_vpft_z = fs8_lin_z * (res_vpft["fs8_box"][float(zt)] / res_lcdm["fs8_box"][float(zt)])
        pull = (fs8_vpft_z - float(obs_v)) / float(err_v)
        chi2_boss += pull * pull
        max_boss_pull = max(max_boss_pull, abs(pull))
        boss_rows.append(
            {
                "z": float(zt),
                "obs": float(obs_v),
                "err": float(err_v),
                "fsigma8_vpft_3d": float(fs8_vpft_z),
                "pull_sigma": float(pull),
            }
        )
    fsig8_chi2_dof = chi2_boss / float(len(b["BOSS_EBOSS_FSIGMA8"]))

    # ---- Block B: Ab Initio 256^3 Cosmic-Web P(e_tot) & Zero-Scan Mistele KiDS-1000 ----
    e_tot_3d = res_vpft["e_tot_np"].ravel()
    delta_env_3d = res_vpft["delta_env_np"].ravel()
    mask_iso = (delta_env_3d >= -0.60) & (delta_env_3d <= 0.00)
    mask_clust = delta_env_3d >= 2.00
    e_iso = e_tot_3d[mask_iso]
    e_clust = e_tot_3d[mask_clust]

    q_levels = [10, 16, 30, 50, 70, 84, 90]
    iso_q = {f"p{q}": float(np.percentile(e_iso, q)) for q in q_levels}
    clust_q = {f"p{q}": float(np.percentile(e_clust, q)) for q in q_levels}

    hist_edges = np.geomspace(1.0e-4, 0.5, 41)
    hist_iso, _ = np.histogram(e_iso, bins=hist_edges, density=True)
    hist_clust, _ = np.histogram(e_clust, bins=hist_edges, density=True)

    # Zero-scan Mistele et al. (2024) Abel lensing marginalized over 5 quantiles (p10,p30,p50,p70,p90)
    def _solve_abel_kids(mb_msun: float, e_tot_val: float, eval_radii_kpc: np.ndarray, n_g: int = 200) -> np.ndarray:
        sig_qh0 = (sp["v_crit_kms"] / math.sqrt(3.0)) / (1.0 + float(b["Z_THAW_TOPO"])) * math.sqrt(float(b["W_ARR_L8117"]))
        rho_b_env = float(b["KIDS_ISOLATED_ENV_DELTA"]) * sp["om_b"] * sp["rho_crit0_msun_kpc3"]
        r_ws = (3.0 * mb_msun / (4.0 * math.pi * rho_b_env)) ** (1.0 / 3.0)
        m_dm_cell = sp["r_dmb"] * mb_msun
        rho_dm0 = m_dm_cell / ((4.0 / 3.0) * math.pi * (r_ws**3))
        e_n = (e_tot_val * e_tot_val) / math.sqrt(1.0 + e_tot_val * e_tot_val) if e_tot_val > 0.0 else 0.0
        mus, wts = np.polynomial.legendre.leggauss(32)
        u = np.linspace(math.log(float(b["KIDS_RMIN_KPC"])), math.log(r_ws), n_g + 1)
        du = float(u[1] - u[0])
        r = np.exp(u)
        rd = float(b["KIDS_DISK_RD_REF_KPC"]) * ((mb_msun / float(b["KIDS_DISK_MB_REF_MSUN"])) ** 0.25)
        xd = r / rd
        mb_enc = mb_msun * (1.0 - (1.0 + xd) * np.exp(-xd))
        mb_enc *= mb_msun / float(mb_enc[-1])
        mb_pec = mb_enc - (4.0 / 3.0) * math.pi * rho_b_env * (r**3)

        def _nu(y: np.ndarray | float) -> np.ndarray | float:
            yy = np.maximum(y, 1.0e-30)
            return np.sqrt(0.5 + np.sqrt(0.25 + 1.0 / (yy * yy)))

        ddm_enc = np.zeros_like(r)
        gr = np.zeros_like(r)
        for _ in range(18):
            m_pec = np.maximum(mb_pec + ddm_enc, 0.0)
            gn = sp["g_kpc"] * m_pec / (r * r)
            yn = gn / sp["g_star_kpc"]
            if e_n > 0.0:
                y2 = (yn[:, None] ** 2) + (e_n * e_n) + 2.0 * yn[:, None] * e_n * mus[None, :]
                nu_mat = _nu(np.sqrt(np.maximum(y2, 1.0e-40)))
                nu_ext = float(_nu(e_n))
                integ = nu_mat * (yn[:, None] + e_n * mus[None, :]) - nu_ext * e_n * mus[None, :]
                gr = sp["g_star_kpc"] * (0.5 * np.sum(integ * wts[None, :], axis=1))
            else:
                gr = gn * _nu(yn)
            f_phi = r * gr
            phi = np.zeros_like(r)
            for idx_u in range(n_g - 1, -1, -1):
                phi[idx_u] = phi[idx_u + 1] - 0.5 * (f_phi[idx_u] + f_phi[idx_u + 1]) * du
            boltz = np.exp(np.minimum(-phi / (sig_qh0 * sig_qh0), 60.0))
            v_sh = (4.0 / 3.0) * math.pi * np.diff(r**3)
            b_mid = 0.5 * (boltz[:-1] + boltz[1:])
            z_part = float(np.sum(v_sh * b_mid))
            rho_mid = m_dm_cell * b_mid / z_part
            ddm_new = np.concatenate([[0.0], np.cumsum(v_sh * (rho_mid - rho_dm0))])
            diff_it = float(np.max(np.abs(ddm_new - ddm_enc)) / max(mb_msun, 1.0e-12))
            ddm_enc = 0.5 * ddm_enc + 0.5 * ddm_new
            if diff_it < 1.0e-11:
                break

        m_dyn = (r * r) * gr / sp["g_kpc"]
        dm_du = np.empty_like(m_dyn)
        dm_du[1:-1] = (m_dyn[2:] - m_dyn[:-2]) / (2.0 * du)
        dm_du[0] = (m_dyn[1] - m_dyn[0]) / du
        dm_du[-1] = (m_dyn[-1] - m_dyn[-2]) / du
        rho_dyn = dm_du / (4.0 * math.pi * (r**3))
        v_wl = np.zeros(len(eval_radii_kpc), dtype=np.float64)
        n_t = max(n_g, 160)
        for j, rj in enumerate(eval_radii_kpc):
            rv = float(rj)
            if rv >= 0.999 * r_ws:
                continue
            m3d_r = float(np.interp(math.log(rv), u, m_dyn))
            ts = np.linspace(0.0, math.acosh(r_ws / rv), n_t + 1)
            dt_ab = float(ts[1] - ts[0])
            rrj = rv * np.cosh(ts)
            rho_j = np.interp(np.log(np.minimum(rrj, r_ws)), u, rho_dyn)
            integ_ab = rho_j * np.exp(-2.0 * ts) * np.cosh(ts)
            int_val = float(np.sum(0.5 * (integ_ab[:-1] + integ_ab[1:]) * dt_ab))
            d_sig = max(m3d_r / (math.pi * rv * rv) - 2.0 * rv * int_val, 0.0)
            v_wl[j] = math.sqrt(4.0 * sp["g_kpc"] * rv * d_sig)
        return v_wl

    h_scale_mb = (float(b["MISTELE24_H0_KMS_MPC"]) / sp["h0"]) ** 2
    sys_v_frac = 0.25 * math.log(10.0) * float(b["MISTELE24_LOG_MB_SYS_DEX"])
    radii_300 = np.geomspace(float(b["KIDS_RADIAL_WINDOW_300_KPC"][0]), float(b["KIDS_RADIAL_WINDOW_300_KPC"][1]), 16)
    radii_1000 = np.geomspace(float(b["KIDS_RADIAL_WINDOW_1000_KPC"][0]), float(b["KIDS_RADIAL_WINDOW_1000_KPC"][1]), 24)

    iso_quants_eval = [iso_q["p10"], iso_q["p30"], iso_q["p50"], iso_q["p70"], iso_q["p90"]]

    def _eval_kids_sample(sample_rows: Tuple[Tuple[float, float, float], ...], r_arr: np.ndarray, e_list: List[float]) -> Tuple[float, float]:
        chi2_t = 0.0
        v_preds: List[float] = []
        for logm, v_obs, err_obs in sample_rows:
            mb = (10.0**float(logm)) * h_scale_mb
            vq_vals = [math.sqrt(float(np.mean(_solve_abel_kids(mb, ev, r_arr) ** 2))) for ev in e_list]
            v_mean = float(np.mean(vq_vals))
            v_preds.append(v_mean)
            chi2_t += ((v_mean - float(v_obs)) / math.hypot(float(err_obs), sys_v_frac * v_mean)) ** 2
        return chi2_t / float(len(sample_rows)), float(np.mean(v_preds))

    # Flatness ratio across LTG_1000 vs LTG_300 averaged over iso quantiles
    ltg_flats = []
    for logm, _, _ in b["MISTELE24_LTG_1000"]:
        mb = (10.0**float(logm)) * h_scale_mb
        v10 = float(np.mean([math.sqrt(float(np.mean(_solve_abel_kids(mb, ev, radii_1000) ** 2))) for ev in iso_quants_eval]))
        v3 = float(np.mean([math.sqrt(float(np.mean(_solve_abel_kids(mb, ev, radii_300) ** 2))) for ev in iso_quants_eval]))
        ltg_flats.append(v10 / v3)
    ltg_mean_flat_iso = float(np.mean(ltg_flats))
    ltg_chi2_dof, _ = _eval_kids_sample(b["MISTELE24_LTG_1000"], radii_1000, iso_quants_eval)
    all300_chi2_dof, _ = _eval_kids_sample(b["MISTELE24_ALL_300"], radii_300, iso_quants_eval)
    all1000_chi2_dof, _ = _eval_kids_sample(b["MISTELE24_ALL_1000"], radii_1000, iso_quants_eval)

    # Non-isolated clustered environment flatness at clust_q["p50"] and dense cluster infall clust_q["p90"]
    clust_flats = []
    clust_p90_flats = []
    for logm, _, _ in b["MISTELE24_LTG_1000"]:
        mb = (10.0**float(logm)) * h_scale_mb
        v10_c = math.sqrt(float(np.mean(_solve_abel_kids(mb, clust_q["p50"], radii_1000) ** 2)))
        v3_c = math.sqrt(float(np.mean(_solve_abel_kids(mb, clust_q["p50"], radii_300) ** 2)))
        clust_flats.append(v10_c / v3_c)
        v10_90 = math.sqrt(float(np.mean(_solve_abel_kids(mb, clust_q["p90"], radii_1000) ** 2)))
        v3_90 = math.sqrt(float(np.mean(_solve_abel_kids(mb, clust_q["p90"], radii_300) ** 2)))
        clust_p90_flats.append(v10_90 / v3_90)
    ltg_mean_flat_clust = float(np.mean(clust_flats))
    ltg_mean_flat_clust_p90 = float(np.mean(clust_p90_flats))

    block_ab = {
        "block_a_pm_nbody": {
            "box_mpc": l_box_mpc,
            "box_mpc_over_h": 128.0,
            "suite_a1_triad_grids": [64, 128, 256],
            "suite_a1_triad_steps": [40, 80, 160],
            "suite_a1_sig8_box": {str(k): v for k, v in triad_sig8.items()},
            "suite_a1_p_order_pm": p_pm,
            "suite_a1_fine_rel_drift": pm_fine_drift,
            "n_grid_prod": n_prod,
            "n_particles_prod": n_prod**3,
            "n_steps_prod": n_steps_prod,
            "y_amb_ir_superbox": y_amb_ir,
            "r_drag_eh98_mpc": r_drag_mpc,
            "s8_lcdm_box": s8_lcdm_box,
            "s8_vpft_box": s8_vpft_box,
            "s8_nogo_box": s8_nogo_box,
            "s8_vpft_star": s8_vpft_star,
            "s8_vpft_stitched_star": s8_stitched_star,
            "s8_vpft_linear_rsd_star": s8_vpft_linear_rsd_star,
            "s8_nogo_total_matter_star": s8_nogo_star,
            "boss_eboss_fsigma8": boss_rows,
            "fsigma8_chi2_dof": fsig8_chi2_dof,
            "max_boss_pull": max_boss_pull,
        },
        "block_b_cosmic_web_efe_kids1000": {
            "r_ws_mpc": sp["r_ws_mpc"],
            "r_env_mpc": 4.0 / h,
            "n_voxels_iso": int(np.sum(mask_iso)),
            "n_voxels_clust": int(np.sum(mask_clust)),
            "e_tot_iso_quantiles": iso_q,
            "e_tot_iso_mean": float(np.mean(e_iso)),
            "e_tot_clust_quantiles": clust_q,
            "e_tot_clust_mean": float(np.mean(e_clust)),
            "clust_over_iso_median_ratio": clust_q["p50"] / max(iso_q["p50"], 1.0e-12),
            "clust_p90_over_iso_p50_ratio": clust_q["p90"] / max(iso_q["p50"], 1.0e-12),
            "kids_ltg_1000_chi2_dof_marginalized": ltg_chi2_dof,
            "kids_all_300_chi2_dof_marginalized": all300_chi2_dof,
            "kids_all_1000_chi2_dof_marginalized": all1000_chi2_dof,
            "kids_ltg_mean_flatness_iso": ltg_mean_flat_iso,
            "kids_ltg_mean_flatness_clust": ltg_mean_flat_clust,
            "kids_ltg_mean_flatness_clust_p90": ltg_mean_flat_clust_p90,
        },
        "elapsed_ab_sec": round(time.perf_counter() - t_ab0, 2),
    }

    arrays_ab = {
        "k_eff_mpc": keff_arr,
        "pk_lcdm_mpc3h3": pk_l,
        "pk_vpft_mpc3h3": pk_v,
        "pk_nogo_mpc3h3": res_nogo["pk_mpc3h3"],
        "etot_hist_edges": hist_edges,
        "etot_hist_iso": hist_iso,
        "etot_hist_clust": hist_clust,
        "delta_vpft_z0_32": res_vpft["delta_z0_32"],
        "e_tot_z0_32": res_vpft["e_tot_32"],
    }
    return block_ab, arrays_ab


# =============================================================================
# 3. BLOCK C: 131,072-PARTICLE 3D TRIAXIAL SELF-CONSISTENT MAXWELLIAN HILLS
# =============================================================================
def _run_one_triaxial_hills_gpu(
    mb_z0: float,
    r_b: float,
    c200: float,
    prog_frac: float,
    sp: Dict[str, float],
    device: torch.device,
    n_part: int = 131_072,
    n_steps: int = 800,
    frozen_well: bool = False,
    total_matter_qumond_foil: bool = False,
    seed: int = 11203,
) -> Dict[str, Any]:
    """Evolve N_p 3D particles in a volume-preserving triaxial (1 : 0.82 : 0.68) halo over 8.85 Gyr."""
    z_cross = float(BENCHMARKS["Z_THAW_TOPO"])
    ez = math.sqrt(sp["om_m"] * ((1.0 + z_cross) ** 3) + sp["om_l"])
    rho_crit_z = sp["rho_crit0_msun_kpc3"] * ez * ez
    rho_crit_0 = sp["rho_crit0_msun_kpc3"]

    mb = mb_z0 * prog_frac
    mdm0 = mb * sp["r_dmb"]
    mtot0 = mb + mdm0
    r200_z = (3.0 * mtot0 / (4.0 * math.pi * 200.0 * rho_crit_z)) ** (1.0 / 3.0)
    r200_0 = (3.0 * (mb_z0 * (1.0 + sp["r_dmb"])) / (4.0 * math.pi * 200.0 * rho_crit_0)) ** (1.0 / 3.0)
    rs = r200_z / c200
    fc = math.log(1.0 + c200) - c200 / (1.0 + c200)

    rng = np.random.default_rng(seed)
    u_grid = np.geomspace(1.0e-3, 1.0, 2000)
    m_cdf = (np.log(1.0 + c200 * u_grid) - (c200 * u_grid) / (1.0 + c200 * u_grid)) / fc
    m_rad = np.interp(rng.uniform(m_cdf[0], 1.0, n_part), m_cdf, u_grid * r200_z)
    costh = rng.uniform(-1.0, 1.0, n_part)
    sinth = np.sqrt(1.0 - costh * costh)
    phi_a = rng.uniform(0.0, 2.0 * math.pi, n_part)

    qy, qz = 0.82, 0.68
    qprod = (qy * qz) ** (1.0 / 3.0)
    ax_s, ay_s, az_s = 1.0 / qprod, qy / qprod, qz / qprod

    pos_np = np.stack(
        [
            ax_s * m_rad * sinth * np.cos(phi_a),
            ay_s * m_rad * sinth * np.sin(phi_a),
            az_s * m_rad * costh,
        ],
        axis=-1,
    )
    m_enc0 = mb * (m_rad / (m_rad + r_b)) ** 2 + mdm0 * (np.log(1.0 + m_rad / rs) - (m_rad / rs) / (1.0 + m_rad / rs)) / fc
    sig_j = np.sqrt(sp["g_kpc"] * m_enc0 / (3.0 * np.maximum(m_rad, 0.1 * r_b)))
    sig_1d = sp["v_crit_kms"] / math.sqrt(3.0)
    vel_np = rng.normal(0.0, 1.0, (n_part, 3)) * sig_j[:, None] + rng.normal(0.0, sig_1d, (n_part, 3))

    pos = torch.tensor(pos_np, dtype=torch.float64, device=device)
    vel = torch.tensor(vel_np, dtype=torch.float64, device=device)

    kms_to_kpc_gyr = (1.0e3 * sp["sec_per_gyr"]) / sp["kpc_m"]
    dt_gyr = float(BENCHMARKS["DT_Z128_TO_Z0_GYR"]) / float(n_steps)
    dt_vel = dt_gyr * kms_to_kpc_gyr
    soft2 = (0.20 * r_b) ** 2
    e_lss = 0.045
    e_n2 = ((e_lss * e_lss) / math.sqrt(1.0 + e_lss * e_lss)) ** 2
    inv_fc = 1.0 / fc
    g_kpc = sp["g_kpc"]
    g_star_kpc = sp["g_star_kpc"]
    phi_c4_inv4 = 1.0 / (sp["phi_c_kms2"] ** 4)

    def _smooth_fbound(p: torch.Tensor) -> float:
        mx = p[:, 0] / ax_s
        my = p[:, 1] / ay_s
        mz = p[:, 2] / az_s
        m_e = torch.sqrt(mx * mx + my * my + mz * mz + soft2)
        return float(torch.mean(0.5 * (1.0 - torch.tanh((m_e - r200_z) / (0.15 * r200_z)))).item())

    def _accel_and_phi(p: torch.Tensor, f_b: float) -> Tuple[torch.Tensor, torch.Tensor]:
        px, py, pz = p[:, 0], p[:, 1], p[:, 2]
        mx = px / ax_s
        my = py / ay_s
        mz = pz / az_s
        m_e = torch.sqrt(mx * mx + my * my + mz * mz + soft2)
        r_sp = torch.sqrt(px * px + py * py + pz * pz + soft2)
        mbe = mb * (r_sp / (r_sp + r_b)) ** 2
        ue = torch.clamp(m_e / rs, max=c200)
        m_dm_eff = f_b * mdm0
        mdme = m_dm_eff * (torch.log1p(ue) - ue / (1.0 + ue)) * inv_fc
        gnb = g_kpc * mbe / (r_sp * r_sp * r_sp)
        gnd = g_kpc * mdme / (m_e * m_e * m_e)

        gx = -(gnb * px + gnd * (mx / ax_s))
        gy = -(gnb * py + gnd * (my / ay_s))
        gz = -(gnb * pz + gnd * (mz / az_s))

        # Exact Hernquist + NFW interior potential magnitude (including boundary well depth)
        phi_n_mag = g_kpc * (
            mb / (r_sp + r_b) + (m_dm_eff * inv_fc) * torch.log1p(m_e / rs) / m_e
        )
        s4 = 1.0 / (1.0 + (phi_n_mag * phi_n_mag) ** 2 * phi_c4_inv4)

        if total_matter_qumond_foil:
            gn_mag = torch.sqrt(gx * gx + gy * gy + gz * gz)
            yb2 = (gn_mag / g_star_kpc) ** 2 + e_n2
            chib = (torch.sqrt(0.5 + torch.sqrt(0.25 + 1.0 / torch.clamp(yb2, min=1.0e-30))) - 1.0) * s4
            ax_out = gx * (1.0 + chib)
            ay_out = gy * (1.0 + chib)
            az_out = gz * (1.0 + chib)
        else:
            yb2 = (gnb * r_sp / g_star_kpc) ** 2 + e_n2
            chib = (torch.sqrt(0.5 + torch.sqrt(0.25 + 1.0 / torch.clamp(yb2, min=1.0e-30))) - 1.0) * s4
            ax_out = gx - (gnb * chib) * px
            ay_out = gy - (gnb * chib) * py
            az_out = gz - (gnb * chib) * pz

        acc = torch.stack([ax_out, ay_out, az_out], dim=-1)
        phi_tot_mag = phi_n_mag * (1.0 + chib)
        return acc, phi_tot_mag

    f_bound = 1.0 if frozen_well else _smooth_fbound(pos)
    f_hist = [f_bound]
    acc, _ = _accel_and_phi(pos, f_bound)
    for step in range(n_steps):
        vel.add_(acc, alpha=0.5 * dt_vel)
        pos.add_(vel, alpha=dt_vel)
        if not frozen_well:
            f_bound = _smooth_fbound(pos)
        acc, phi_mag = _accel_and_phi(pos, f_bound)
        vel.add_(acc, alpha=0.5 * dt_vel)
        if (step + 1) % max(1, n_steps // 16) == 0:
            f_hist.append(f_bound)

    r_fin = torch.sqrt((pos * pos).sum(dim=-1))
    ret_r200 = float((r_fin <= r200_0).to(torch.float64).mean().item())
    ret_2r200 = float((r_fin <= 2.0 * r200_0).to(torch.float64).mean().item())
    mdm_20kpc_over_mb0 = float((r_fin <= 20.0).to(torch.float64).mean().item()) * sp["r_dmb"] * prog_frac
    v2 = (vel * vel).sum(dim=-1)
    bound_e = float(((0.5 * v2 - phi_mag < 0.0) & (r_fin <= 2.0 * r200_0)).to(torch.float64).mean().item())
    mean_r_norm = float((r_fin / r200_0).mean().item())
    del pos, vel, acc, phi_mag, r_fin, v2
    torch.cuda.empty_cache()

    return {
        "r200_z128_kpc": float(r200_z),
        "r200_z0_kpc": float(r200_0),
        "ret_r200_z0": ret_r200,
        "ret_2r200_z0": ret_2r200,
        "bound_energy_2r200": bound_e,
        "mdm_20kpc_over_mb0": mdm_20kpc_over_mb0,
        "mean_r_over_r200_final": mean_r_norm,
        "f_bound_trace": f_hist,
    }


def run_block_c_hills(sp: Dict[str, float], device: torch.device) -> Tuple[Dict[str, Any], np.ndarray]:
    t_c0 = time.perf_counter()
    # 1. 3-grid Stormer-Verlet timestep convergence (800, 1600, 3200) on NGC2841_HSB_z128_prog
    ngc_cfg = [row for row in BENCHMARKS["HALO_EVAP_BENCHMARKS"] if row[0] == "NGC2841_HSB_z128_prog"][0]
    hills_grids = (800, 1600, 3200)
    ngc_conv = [
        _run_one_triaxial_hills_gpu(
            ngc_cfg[1], ngc_cfg[2], ngc_cfg[3], ngc_cfg[4], sp, device, n_part=131_072, n_steps=nt, seed=11203
        )
        for nt in hills_grids
    ]
    d12 = abs(ngc_conv[1]["mean_r_over_r200_final"] - ngc_conv[0]["mean_r_over_r200_final"])
    d23 = abs(ngc_conv[2]["mean_r_over_r200_final"] - ngc_conv[1]["mean_r_over_r200_final"])
    p_hills = math.log2(max(d12, 1.0e-30) / max(d23, 1.0e-30))
    hills_drift = d23 / max(ngc_conv[2]["mean_r_over_r200_final"], 1.0e-12)

    # 2. All 7 benchmark halos at N_p = 131,072, N_t = 800 under live baryon-only QUMOND
    live_halos: Dict[str, Dict[str, Any]] = {}
    for idx, (nm, mb0, rb, c200, pf) in enumerate(BENCHMARKS["HALO_EVAP_BENCHMARKS"]):
        live_halos[nm] = _run_one_triaxial_hills_gpu(
            mb0, rb, c200, pf, sp, device, n_part=131_072, n_steps=800, seed=11210 + idx
        )

    # 3. NG-IV.165b Frozen-well + total-matter QUMOND static foil on NGC2841_HSB_z0_full (JSON key ng164b_* preserved for L4 manifest compatibility)
    ngc_full_cfg = [row for row in BENCHMARKS["HALO_EVAP_BENCHMARKS"] if row[0] == "NGC2841_HSB_z0_full"][0]
    frozen_foil = _run_one_triaxial_hills_gpu(
        ngc_full_cfg[1],
        ngc_full_cfg[2],
        ngc_full_cfg[3],
        ngc_full_cfg[4],
        sp,
        device,
        n_part=131_072,
        n_steps=800,
        frozen_well=True,
        total_matter_qumond_foil=True,
        seed=11214,
    )

    f_trace_arr = np.array(live_halos["NGC2841_HSB_z128_prog"]["f_bound_trace"], dtype=np.float64)
    return {
        "n_particles_per_halo": 131_072,
        "triaxial_axis_ratios": [1.0, 0.82, 0.68],
        "convergence_grids": list(hills_grids),
        "p_order_verlet": p_hills,
        "fine_rel_drift": hills_drift,
        "halos": live_halos,
        "ng164b_frozen_total_matter_ngc2841_full": frozen_foil,
        "elapsed_c_sec": round(time.perf_counter() - t_c0, 2),
    }, f_trace_arr


# =============================================================================
# 4. BLOCK D: DYNAMIC COMA DF44 INFALL + SPLASHBACK & SEAM HYSTERESIS (OPTION 1)
# =============================================================================
def run_block_d_df44(sp: Dict[str, float]) -> Tuple[Dict[str, Any], np.ndarray]:
    """Solve 1D spherical Helmholtz-screened Coma cluster potential + 3-grid RK4 eccentric orbit + Theta_seam ODE."""
    t_d0 = time.perf_counter()
    b = BENCHMARKS
    m200 = float(b["COMA_M200_MSUN"])
    r200 = float(b["COMA_R200_MPC"])
    c200 = float(b["COMA_C200"])
    fc = math.log(1.0 + c200) - c200 / (1.0 + c200)
    g_si, c_si, m_sun, mpc_m = sp["g_si"], sp["c_si"], sp["m_sun"], sp["mpc_m"]
    r_ws = sp["r_ws_mpc"]

    # Exact 1D spherical FV solve for (1 - R_ws^2 nabla^2) Phi_scr = -R_ws^2 nabla^2 Phi_N
    n_rad = 1600
    r_max = 12.0
    hr = r_max / float(n_rad)
    ri = (np.arange(n_rad, dtype=np.float64) + 0.5) * hr
    rp = np.arange(1, n_rad + 1, dtype=np.float64) * hr
    rm = np.arange(0, n_rad, dtype=np.float64) * hr
    vc = (rp**3 - rm**3) / 3.0
    cp = (rp * rp) / (vc * hr)
    cm = (rm * rm) / (vc * hr)
    phi200 = g_si * (m200 * m_sun) / (r200 * mpc_m * c_si * c_si)
    ug = ri / r200
    lap_phi = (phi200 / (r200 * r200 * fc)) * (c200 * c200) / (ug * ((1.0 + c200 * ug) ** 2))
    r2_ws = r_ws * r_ws

    # Tridiagonal Thomas solver (dense float64 n_rad = 1600 -> < 5 ms)
    diag = 1.0 + r2_ws * (cp + cm)
    sub = -r2_ws * cm[1:]
    sup = -r2_ws * cp[:-1]
    rhs = -(r2_ws) * lap_phi
    a_mat = np.diag(diag) + np.diag(sub, -1) + np.diag(sup, 1)
    phi_scr_c2 = np.abs(np.linalg.solve(a_mat, rhs))
    dp_scr_dr_si = np.gradient(phi_scr_c2, ri) * (c_si * c_si / mpc_m)
    g_ext_scr_si = np.abs(dp_scr_dr_si)

    # Internal DF44 baryonic gravity & Newtonian velocity dispersion
    mb_df44 = float(b["DF44_MB_MSUN"])
    rhalf_kpc = float(b["DF44_RHALF_KPC"])
    r3d_kpc = 1.305 * rhalf_kpc
    g_n_df44 = (g_si * 0.5 * mb_df44 * m_sun) / ((r3d_kpc * sp["kpc_m"]) ** 2)
    y_b_df44 = g_n_df44 / sp["a0_si"]
    sig_n_df44 = math.sqrt(sp["g_kpc"] * mb_df44 / (2.5 * rhalf_kpc))

    # Precompute gravitational acceleration g_Coma(r) in Mpc / Gyr^2
    si_to_mpc_gyr2 = (sp["sec_per_gyr"] ** 2) / mpc_m

    def _coma_props(r_mpc: float) -> Tuple[float, float, float, float]:
        rr = max(r_mpc, 0.05)
        u_r = rr / r200
        cu = c200 * u_r
        m_enc = m200 * (math.log(1.0 + cu) - cu / (1.0 + cu)) / fc
        g_raw_si = g_si * (m_enc * m_sun) / ((rr * mpc_m) ** 2)
        g_raw_mpc_gyr2 = g_raw_si * si_to_mpc_gyr2
        p_s = float(np.interp(rr, ri, phi_scr_c2))
        e_s = float(np.interp(rr, ri, g_ext_scr_si)) / sp["a0_si"]
        kt = float(b["COMA_KT0_KEV"]) * ((1.0 + (rr / float(b["COMA_RCORE_ICM_MPC"])) ** 2) ** float(b["COMA_BETA_ICM_EXP"]))
        return g_raw_mpc_gyr2, p_s / sp["phi_c4f"], e_s, kt / sp["kt_crit_kev"]

    def _sigma_vpft_df44(w_s: float, e_s: float, theta_s: float) -> float:
        s_kubo = 1.0 / (1.0 + (w_s**4) + (5.0 / 3.0) * (theta_s**2))
        y_eff = math.hypot(y_b_df44, e_s)
        chi_q = math.sqrt(0.5 + math.sqrt(0.25 + 1.0 / max(y_eff * y_eff, 1.0e-30))) - 1.0
        return sig_n_df44 * math.sqrt(1.0 + chi_q * s_kubo)

    # Eccentric 3D infall orbit in the cluster orbital plane: r_apo = 3.2 R200 -> r_peri ~ 0.25 R200 -> splashback
    r_init = 3.2 * r200
    v_tan_mpc_gyr = 0.270  # angular momentum targeting r_peri ~ 0.25 R200
    tau_seam = float(b["DF44_TAU_SEAM_GYR"])
    t_tot_gyr = 10.6  # spans inward infall (~5.8 Gyr) + pericenter (~0.25 R200) + outbound splashback (> 2.2 R200)

    def _integrate_orbit(n_steps: int) -> Dict[str, Any]:
        dt = t_tot_gyr / float(n_steps)
        _, _, _, th0 = _coma_props(r_init)
        # state = [x, y, vx, vy, theta_seam]
        state = np.array([r_init, 0.0, 0.0, v_tan_mpc_gyr, th0], dtype=np.float64)
        traj = np.empty((n_steps + 1, 8), dtype=np.float64)

        def _rhs(st: np.ndarray) -> np.ndarray:
            x, y, vx, vy, th = st
            rm = math.hypot(x, y)
            g_mag, _, _, th_icm = _coma_props(rm)
            return np.array([vx, vy, -g_mag * (x / rm), -g_mag * (y / rm), (th_icm - th) / tau_seam], dtype=np.float64)

        for k in range(n_steps + 1):
            rm = math.hypot(state[0], state[1])
            _, w_s, e_s, th_eq = _coma_props(rm)
            sig_dyn = _sigma_vpft_df44(w_s, e_s, state[4])
            sig_eq = _sigma_vpft_df44(w_s, e_s, th_eq)
            traj[k] = [k * dt, rm / r200, state[2], state[4], th_eq, sig_dyn, sig_eq, w_s]
            if k == n_steps:
                break
            k1 = _rhs(state)
            k2 = _rhs(state + 0.5 * dt * k1)
            k3 = _rhs(state + 0.5 * dt * k2)
            k4 = _rhs(state + dt * k3)
            state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        return {"final_state": state, "traj": traj}

    df44_grids = (600, 1200, 2400)
    orbits = [_integrate_orbit(ng) for ng in df44_grids]
    e12 = float(np.linalg.norm(orbits[1]["final_state"] - orbits[0]["final_state"]))
    e23 = float(np.linalg.norm(orbits[2]["final_state"] - orbits[1]["final_state"]))
    p_df44 = math.log2(max(e12, 1.0e-30) / max(e23, 1.0e-30))
    df44_drift = e23 / max(float(np.linalg.norm(orbits[2]["final_state"])), 1.0e-12)

    traj = orbits[2]["traj"]
    u_arr = traj[:, 1]
    sig_dyn_arr = traj[:, 5]

    i_peri = int(np.argmin(u_arr))
    r_peri_r200 = float(u_arr[i_peri])
    infall = traj[: i_peri + 1]
    splash_raw = traj[i_peri:]
    i_apo2 = int(np.argmax(splash_raw[:, 1]))
    splash = splash_raw[: i_apo2 + 1] if i_apo2 > 0 else splash_raw

    # Regime 1: Line-of-sight projected outer infall window u in [2.4, 3.2] (R_proj <= 1.8 Mpc for sin theta <= 0.34)
    mask_proj = (infall[:, 1] >= 2.4) & (infall[:, 1] <= 3.2)
    sig_out_min = float(np.min(infall[mask_proj, 5]))
    sig_out_max = float(np.max(infall[mask_proj, 5]))

    # Regime 2: Hysteresis at u = 1.8 R200 (infall vs outbound splashback)
    sig_in_18 = float(np.interp(1.8, infall[::-1, 1], infall[::-1, 5]))
    sig_out_18 = float(np.interp(1.8, splash[:, 1], splash[:, 5]))
    delta_hyst_18 = sig_in_18 - sig_out_18

    # Regime 3: Falsifiable inner-virial EFE + Kubo bound at u = 1.1 and deep core u = 0.25
    sig_in_11 = float(np.interp(1.1, infall[::-1, 1], infall[::-1, 5]))
    sig_core_min = float(np.min(sig_dyn_arr))

    return {
        "sig_newtonian_kms": sig_n_df44,
        "sig_isolated_field_kms": _sigma_vpft_df44(0.0, 0.0, 0.0),
        "df44_rk4_grids": list(df44_grids),
        "p_order_rk4": p_df44,
        "fine_rel_drift": df44_drift,
        "r_peri_r200": r_peri_r200,
        "r_splash_max_r200": float(np.max(splash[:, 1])),
        "outer_infall_2p4_to_3p2_r200_sigma_range_kms": [sig_out_min, sig_out_max],
        "hysteresis_at_1p8_r200_infall_kms": sig_in_18,
        "hysteresis_at_1p8_r200_splashback_kms": sig_out_18,
        "hysteresis_delta_sigma_kms": delta_hyst_18,
        "true_3d_1p1_r200_sigma_kms": sig_in_11,
        "deep_core_sigma_min_kms": sig_core_min,
        "elapsed_d_sec": round(time.perf_counter() - t_d0, 2),
    }, traj


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Tier 2 F-06 Colab execution.")

    t_all0 = time.perf_counter()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    sp = derive_vpft_spine(BENCHMARKS)

    block_ab, arrays_ab = run_block_a_and_b(sp, device)
    block_c, f_trace = run_block_c_hills(sp, device)
    block_d, df44_traj = run_block_d_df44(sp)

    # Save heavy binary checkpoint outside Git (uploaded to VPFT_Drive_Data/colab_runs/f06_qumond_nbody/)
    ckpt_path = Path("/content/f06_qumond_nbody_checkpoints.npz")
    np.savez_compressed(
        ckpt_path,
        **arrays_ab,
        hills_ngc2841_z128_fbound_trace=f_trace,
        df44_infall_splash_traj=df44_traj,
    )
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    ba = block_ab["block_a_pm_nbody"]
    bb = block_ab["block_b_cosmic_web_efe_kids1000"]
    bc_h = block_c["halos"]

    gates = {
        "pm_3grid_convergence_ok": bool(1.5 <= ba["suite_a1_p_order_pm"] <= 2.6 and ba["suite_a1_fine_rel_drift"] < 1.0e-2),
        "s8_vpft_in_empirical_window": bool(BENCHMARKS["S8_KIDS_1SIGMA_LO"] <= ba["s8_vpft_star"] <= BENCHMARKS["S8_PLANCK"]),
        "s8_stitched_in_empirical_window": bool(BENCHMARKS["S8_KIDS_1SIGMA_LO"] <= ba["s8_vpft_stitched_star"] <= BENCHMARKS["S8_PLANCK"]),
        "ng164a_untruncated_total_matter_nogo": bool(ba["s8_nogo_total_matter_star"] > 1.0 > BENCHMARKS["S8_PLANCK"]),
        "boss_fsigma8_ok": bool(ba["fsigma8_chi2_dof"] < 1.8 and ba["max_boss_pull"] < 2.2),
        "cosmic_web_clust_vs_iso_ratio_ok": bool(bb["clust_over_iso_median_ratio"] > 1.50 and bb["clust_p90_over_iso_p50_ratio"] > 2.20),
        "kids1000_zero_scan_marginalized_ok": bool(
            bb["kids_ltg_1000_chi2_dof_marginalized"] < 1.0
            and 0.97 <= bb["kids_ltg_mean_flatness_iso"] <= 1.02
            and bb["kids_ltg_mean_flatness_clust"] < bb["kids_ltg_mean_flatness_iso"] - 0.015
            and bb["kids_ltg_mean_flatness_clust_p90"] < bb["kids_ltg_mean_flatness_iso"] - 0.030
        ),
        "hills_verlet_3grid_ok": bool(1.7 <= block_c["p_order_verlet"] <= 2.4 and block_c["fine_rel_drift"] < 1.0e-2),
        "hills_galaxies_cleared_and_cluster_retained": bool(
            all(bc_h[nm]["ret_r200_z0"] < 0.12 and bc_h[nm]["mdm_20kpc_over_mb0"] < 0.075 for nm in ("DDO154_LSB", "NGC3198_Int", "MW_Lstar", "NGC2841_HSB_z128_prog"))
            and bc_h["NGC2841_HSB_z128_prog"]["mdm_20kpc_over_mb0"] < 0.035
            and bc_h["NGC2841_HSB_z0_full"]["ret_r200_z0"] < 0.15
            and bc_h["NGC2841_HSB_z0_full"]["mdm_20kpc_over_mb0"] < 0.075
            and (
                bc_h["DDO154_LSB"]["ret_r200_z0"]
                < bc_h["NGC3198_Int"]["ret_r200_z0"]
                < bc_h["MW_Lstar"]["ret_r200_z0"]
                < bc_h["NGC2841_HSB_z128_prog"]["ret_r200_z0"]
                < bc_h["Group_1p5e12"]["ret_r200_z0"]
                < bc_h["Cluster_A1795"]["ret_r200_z0"]
            )
            and bc_h["Cluster_A1795"]["ret_r200_z0"] > 0.70
            and bc_h["Cluster_A1795"]["ret_2r200_z0"] > 0.78
        ),
        "ng164b_frozen_total_matter_overretention": bool(
            block_c["ng164b_frozen_total_matter_ngc2841_full"]["ret_r200_z0"] > 2.0 * bc_h["NGC2841_HSB_z0_full"]["ret_r200_z0"]
        ),
        "df44_rk4_3grid_ok": bool(3.8 <= block_d["p_order_rk4"] <= 4.2 and block_d["fine_rel_drift"] < 1.0e-6),
        "df44_zero_dial_regimes_ok": bool(
            block_d["outer_infall_2p4_to_3p2_r200_sigma_range_kms"][0] < 36.0
            and block_d["outer_infall_2p4_to_3p2_r200_sigma_range_kms"][1] >= 30.0
            and block_d["hysteresis_delta_sigma_kms"] > 0.5
            and block_d["true_3d_1p1_r200_sigma_kms"] < 16.5
            and block_d["deep_core_sigma_min_kms"] < 11.2
        ),
    }

    summary = {
        "job_id": BENCHMARKS["JOB_ID"],
        "status": "PASS" if all(gates.values()) else "PARTIAL_INSPECT",
        "git_commit_ref": BENCHMARKS["GIT_COMMIT_REF"],
        "gpu_model": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "total_vram_gb": round(props.total_memory / (1024**3), 3),
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 3),
        "fp_precision": "float64",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "random_seeds": {"suite_a1_triad": 11201, "suite_a2_prod": 11202, "block_c_hills_base": 11203},
        "total_wall_seconds": round(time.perf_counter() - t_all0, 2),
        "sha256_checkpoint_hashes": {"f06_qumond_nbody_checkpoints.npz": ckpt_sha256},
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "gates": gates,
        "observables": {
            "pure_bu_and_quarantined_p4": {
                "derived_spine": sp,
                **block_ab,
                "block_c_triaxial_hills_evaporation": block_c,
                "block_d_df44_coma_infall_hysteresis": block_d,
            }
        },
    }

    out_json = Path("/content/f06_qumond_nbody_summary.json")
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "gpu": summary["gpu_model"], "peak_vram_gb": summary["peak_vram_allocated_gb"], "wall_sec": summary["total_wall_seconds"], "gates": gates, "s8_vpft_star": ba["s8_vpft_star"], "s8_stitched_star": ba["s8_vpft_stitched_star"], "s8_linear_rsd_star": ba["s8_vpft_linear_rsd_star"], "s8_nogo": ba["s8_nogo_total_matter_star"], "boss_chi2": ba["fsigma8_chi2_dof"], "clust_iso_ratio": bb["clust_over_iso_median_ratio"], "clust_p90_ratio": bb["clust_p90_over_iso_p50_ratio"], "p_pm": ba["suite_a1_p_order_pm"], "ltg_chi2": bb["kids_ltg_1000_chi2_dof_marginalized"], "p_hills": block_c["p_order_verlet"], "p_df44": block_d["p_order_rk4"], "df44_hyst": block_d["hysteresis_delta_sigma_kms"]}, indent=2))


if __name__ == "__main__":
    main()
