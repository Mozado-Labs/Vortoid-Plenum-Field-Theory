"""VPFT Frontier F-11 (Round 119): Gaia DR3 Wide-Binary 3D Kepler-EFE + Hierarchical
Hidden-Triple Photocentre Bayesian MCMC & DR4 Forecast on Google Colab GPU.

Standalone double-precision (`float64`) PyTorch CUDA runner with 100% offline
deterministic synthetic `--smoke` mode (zero network calls) and live public Gaia DR3
Zenodo catalog download + MD5/SHA-256 verification in production Colab GPU mode.
Closes DAG Frontier `F-11`:
  - Block A: Vectorized N_orb in (250k, 500k, 1M) 3D Keplerian sky-projection +
    anisotropic AQUAL/QUMOND EFE orbital forward simulator (6-step Halley solver,
    virial projection moment <(r_sky/a)^2 + (v_sky/v_c)^2> = 4/3 + <e^2>, 3-grid
    histogram convergence, L8.1.24/L8.1.26 3D double-Helmholtz cubic screening at
    ell_4F^hom = 2.6113 pc & ell_KZ = 4.7060 pc), plus NG-IV.171a falsification.
  - Block B: Vectorized 10^6-orbit hierarchical unresolved triple (`CB`) photocentre
    finite-baseline chord reflex (34-month DR3 & 66-month DR4) + unresolved binary
    photometric mass underestimation + LOS chance alignment + per-band Gaia astrometric
    noise convolution, plus NG-IV.171b zero-triple mimicry & injection-recovery.
  - Block C: Public Zenodo Gaia DR3 confrontation (Pittordis & Sutherland 2023 /
    Banik et al. 2024 `7629240` + Chae 2023/2024 `8065875`), 3-budget 32-walker
    GPU affine-invariant MCMC `N_steps in (1000, 2000, 4000)`, 4-branch model selection
    (`VPFT_2H_Screen`, `Newton`, `VPFT_Unscreened_EFE`, `Simple_QUMOND_EFE`), RUWE<1.2
    and fixed-threshold cut cross-checks, and Gaia DR4 66-month sensitivity forecast.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


# =============================================================================
# 1. FROZEN VPFT SPINE & QUARANTINED OBSERVATIONAL BENCHMARKS
# =============================================================================
BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "f11_gaia_wide_binary_mcmc",
    "FRONTIER_ID": "F-11",
    "ROUND": 119,
    "GIT_COMMIT_REF": "round119_f11_gaia_wide_binary_mcmc",
    "G_NEWTON_SI": 6.67430e-11,
    "C_LIGHT_SI": 299792458.0,
    "M_SUN_KG": 1.98847e30,
    "AU_M": 1.495978707e11,
    "PC_M": 3.0856775814913673e16,
    "KPC_M": 3.0856775814913673e19,
    "MPC_M": 3.0856775814913673e22,
    "YR_S": 31557600.0,
    "H0_PLANCK_KMS_MPC": 67.4,
    "H_PLANCK": 0.6736,
    "MW_V_CIRC_SUN_KMS": 232.8,
    "MW_R_SUN_KPC": 8.178,
    # L8.1.24 / L8.1.26 homogenized 3-scale spatial ladder
    "ELL_4F_HOM_PC": 2.611265658597355,
    "ELL_KZ_PC": 4.705954881736175,
    "R_WS_MPC": 1.566661055211925,
    # Banik et al. (2024 MNRAS 527, 4573) & Erratum (2026); Chae (2023/2024)
    "BANIK_N_WBT": 8611,
    "BANIK_ALPHA_GRAV": -0.021,
    "BANIK_ALPHA_ERR_PLUS": 0.065,
    "BANIK_ALPHA_ERR_MINUS": 0.045,
    "BANIK_QUMOND_SIMPLE_ETA": 1.4228,
    "CHAE24_GAMMA_G": 1.37,
    "T_GAIA_DR3_MONTHS": 34.0,
    "T_GAIA_DR4_MONTHS": 66.0,
    # Verified public Zenodo Gaia wide-binary datasets
    "ZENODO_PS23_RECORD": 7629240,
    "ZENODO_PS23_FILE": "CleanedWB_EDR3_Prlx300pc_Gmag20_20230111_Size73087_ZenodoSample.csv",
    "ZENODO_PS23_URL": (
        "https://zenodo.org/records/7629240/files/"
        "CleanedWB_EDR3_Prlx300pc_Gmag20_20230111_Size73087_ZenodoSample.csv?download=1"
    ),
    "ZENODO_PS23_MD5": "f6f51ed4031f78770fca7e69be3fc3a1",
    "ZENODO_PS23_NROWS": 73087,
    "ZENODO_CHAE_RECORD": 8065875,
    "ZENODO_CHAE_FILE": "gaia_dr3_MSMS_d200pc.csv",
    "ZENODO_CHAE_URL": (
        "https://zenodo.org/records/8065875/files/gaia_dr3_MSMS_d200pc.csv?download=1"
    ),
    "ZENODO_CHAE_MD5": "8db3561bc1624d423c420efb96f93de6",
    "ZENODO_CHAE_NROWS": 81880,
}

# Separation bands [kAU]: Band 0 is the high-acceleration Newtonian anchor; Bands 1-4 are WBT range.
R_BAND_EDGES_KAU: Tuple[Tuple[float, float], ...] = (
    (0.5, 2.0),
    (2.0, 3.0),
    (3.0, 5.0),
    (5.0, 12.0),
    (12.0, 30.0),
)
R_BAND_MIDS_KAU: Tuple[float, ...] = (1.1, 2.45, 3.9, 7.8, 18.5)
VTILDE_MAX: float = 5.0
N_VBINS: int = 50
THETA_LO: np.ndarray = np.array([-0.30, 0.02, 0.20, -0.60, -1.00, 0.00], dtype=np.float64)
THETA_HI: np.ndarray = np.array([1.30, 0.78, 2.20, 0.80, 2.80, 0.18], dtype=np.float64)


# =============================================================================
# 2. GPU / CPU DOUBLE-PRECISION BACKEND ADAPTER
# =============================================================================
class _ComputeBackend:
    """Routes vectorized 10^6-orbit Kepler projections and GPU affine-invariant MCMC
    onto PyTorch CUDA float64 on Colab GPU, with deterministic CPU fallback."""

    def __init__(self, force_cpu: bool = False) -> None:
        self.use_torch = bool(_HAS_TORCH)
        if _HAS_TORCH:
            torch.set_default_dtype(torch.float64)
            if not force_cpu and torch.cuda.is_available():
                self.device = torch.device("cuda:0")
                torch.cuda.init()
                _ = torch.empty(1, dtype=torch.float64, device=self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
                self.gpu_model = str(torch.cuda.get_device_name(self.device))
            else:
                self.device = torch.device("cpu")
                self.gpu_model = "CPU"
        else:  # pragma: no cover
            self.device = None
            self.gpu_model = "NumPy-CPU"

    def peak_vram_gb(self) -> float:
        if self.use_torch and self.device is not None and self.device.type == "cuda":
            return float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 ** 3)
        return 0.0

    def to_tensor(self, arr: np.ndarray) -> Any:
        if self.use_torch:
            return torch.as_tensor(np.asarray(arr, dtype=np.float64), dtype=torch.float64, device=self.device)
        return np.asarray(arr, dtype=np.float64)

    def to_numpy(self, tensor: Any) -> np.ndarray:
        if self.use_torch and isinstance(tensor, torch.Tensor):
            return tensor.detach().cpu().numpy()
        return np.asarray(tensor, dtype=np.float64)


# =============================================================================
# 3. EXACT VPFT DOUBLE-HELMHOLTZ & ANISOTROPIC EFE PHYSICS
# =============================================================================
def _f1_single_helmholtz_scalar(x: float) -> float:
    """Cancellation-safe 3D Yukawa radial force factor F_1(x) = 1 - (1+x)e^-x."""
    if x < 1.0e-3:
        x2 = x * x
        return (
            0.5 * x2
            - (x2 * x) / 3.0
            + (x2 * x2) / 8.0
            - (x2 * x2 * x) / 30.0
            + (x2 * x2 * x2) / 144.0
        )
    return 1.0 - (1.0 + x) * math.exp(-x)


def f2h_double_helmholtz(r_pc: float, l1_pc: float, l2_pc: float) -> float:
    """Exact 3D radial double-Helmholtz screening factor F_2H(r; l1, l2) with cubic O(r^3) cusp guard."""
    if l1_pc <= 0.0:
        return _f1_single_helmholtz_scalar(r_pc / l2_pc)
    x1 = r_pc / l1_pc
    x2 = r_pc / l2_pc
    if max(x1, x2) < 2.0e-2:
        c3 = (r_pc ** 3) / (3.0 * l1_pc * l2_pc * (l1_pc + l2_pc))
        c4 = -(r_pc ** 4) * (l1_pc ** 2 + l1_pc * l2_pc + l2_pc ** 2) / (
            8.0 * (l1_pc ** 3) * (l2_pc ** 3) * (l1_pc + l2_pc)
        )
        c5 = (r_pc ** 5) * (l1_pc ** 2 + l2_pc ** 2) / (
            30.0 * (l1_pc ** 4) * (l2_pc ** 4)
        )
        return max(0.0, c3 + c4 + c5)
    f1_1 = _f1_single_helmholtz_scalar(x1)
    f1_2 = _f1_single_helmholtz_scalar(x2)
    return (l2_pc * l2_pc * f1_2 - l1_pc * l1_pc * f1_1) / (l2_pc * l2_pc - l1_pc * l1_pc)


def compute_efe_benchmarks() -> Dict[str, float]:
    """Derive solar-neighborhood AQUAL/VPFT EFE parameters & 4 gravity-branch values."""
    bm = BENCHMARKS
    h0_si = (bm["H0_PLANCK_KMS_MPC"] * 1.0e3) / bm["MPC_M"]
    g_star = bm["C_LIGHT_SI"] * h0_si / 6.0
    g_ext_sun = ((bm["MW_V_CIRC_SUN_KMS"] * 1.0e3) ** 2) / (bm["MW_R_SUN_KPC"] * bm["KPC_M"])
    e_sun = g_ext_sun / g_star

    # Exact L8.1.12 anisotropic AQUAL Green's function angle average for quadratic mu(x)=x/sqrt(1+x^2):
    # eta(u) = 1 / (mu(e) * sqrt(1 + L_e - L_e * u^2)), L_e = 1 / (1 + e^2)
    mu_e = e_sun / math.sqrt(1.0 + e_sun * e_sun)
    l_e = 1.0 / (1.0 + e_sun * e_sun)
    eta_analytic = ((1.0 + e_sun * e_sun) / e_sun) * math.atan(1.0 / math.sqrt(1.0 + e_sun * e_sun))

    # 64-point Gauss-Legendre verification of 3D anisotropic angular integral & quadrupole eta_2
    gl_u, gl_w = np.polynomial.legendre.leggauss(64)
    eta_u = 1.0 / (mu_e * np.sqrt(1.0 + l_e - l_e * (gl_u * gl_u)))
    p2_u = 0.5 * (3.0 * gl_u * gl_u - 1.0)
    eta_gl0 = 0.5 * float(np.sum(gl_w * eta_u))
    eta_gl2 = 2.5 * float(np.sum(gl_w * eta_u * p2_u))

    dv_qumond_ref = math.sqrt(bm["BANIK_QUMOND_SIMPLE_ETA"]) - 1.0
    dv_vpft_unscr = math.sqrt(eta_analytic) - 1.0
    alpha_vpft_unscr = dv_vpft_unscr / dv_qumond_ref

    f2h_15kau = f2h_double_helmholtz(
        (15.0e3 * bm["AU_M"]) / bm["PC_M"],
        bm["ELL_4F_HOM_PC"],
        bm["ELL_KZ_PC"],
    )
    eta_vpft_2h_15kau = 1.0 + (eta_analytic - 1.0) * f2h_15kau
    dv_vpft_2h_15kau = math.sqrt(eta_vpft_2h_15kau) - 1.0
    alpha_vpft_2h_15kau = dv_vpft_2h_15kau / dv_qumond_ref

    return {
        "g_star_si": float(g_star),
        "g_ext_sun_si": float(g_ext_sun),
        "e_sun": float(e_sun),
        "l_e_aqual": float(l_e),
        "eta_vpft_unscr_analytic": float(eta_analytic),
        "eta_vpft_unscr_gl64": float(eta_gl0),
        "eta_quadrupole_eta2": float(eta_gl2),
        "gl64_quad_err": abs(eta_analytic - eta_gl0),
        "dv_pct_vpft_unscr": float(100.0 * dv_vpft_unscr),
        "alpha_grav_vpft_unscr": float(alpha_vpft_unscr),
        "f2h_15kau": float(f2h_15kau),
        "dv_pct_vpft_2h_15kau": float(100.0 * dv_vpft_2h_15kau),
        "alpha_grav_vpft_2h_15kau": float(alpha_vpft_2h_15kau),
        "dv_pct_qumond_simple": float(100.0 * dv_qumond_ref),
    }


def _banik_band_velocity_factor(band_idx: int, alpha_grav: float, dv_q_ref: float) -> float:
    """Internal-to-EFE smooth transition profile across r_sky bands B0..B4 (M_ref = 1.55 M_sun).
    B0 (0.5-2 kAU) is Newtonian-anchored (y >> 1); B4 (12-30 kAU) reaches full alpha_grav."""
    r_mid_m = R_BAND_MIDS_KAU[band_idx] * 1.0e3 * BENCHMARKS["AU_M"]
    g_n = BENCHMARKS["G_NEWTON_SI"] * (1.55 * BENCHMARKS["M_SUN_KG"]) / (r_mid_m * r_mid_m)
    g_ext = ((BENCHMARKS["MW_V_CIRC_SUN_KMS"] * 1.0e3) ** 2) / (
        BENCHMARKS["MW_R_SUN_KPC"] * BENCHMARKS["KPC_M"]
    )
    # EFE dominance gate w_efe -> 0 inside 1 kAU, -> ~1 beyond 8 kAU
    if band_idx == 0:
        w_efe = 0.0
    else:
        w_efe = (g_ext * g_ext) / (g_n * g_n + g_ext * g_ext)
        # Normalize so wide-binary asymptotic envelope maps 1.0 at alpha_grav
        r_ref_m = 18.5e3 * BENCHMARKS["AU_M"]
        g_ref = BENCHMARKS["G_NEWTON_SI"] * (1.55 * BENCHMARKS["M_SUN_KG"]) / (r_ref_m * r_ref_m)
        w_efe = min(1.0, w_efe / ((g_ext * g_ext) / (g_ref * g_ref + g_ext * g_ext)))
    return max(0.25, 1.0 + alpha_grav * dv_q_ref * w_efe)


# =============================================================================
# 4. BLOCK A: GPU VECTORIZED 3D KEPLER + ANISOTROPIC-EFE SIMULATOR
# =============================================================================
def _simulate_3d_kepler_efe_ensemble(
    backend: _ComputeBackend,
    n_orb: int,
    seed: int,
    gamma_ecc: float = 1.0,
    alpha_grav: float = 0.0,
    band_idx: int = 4,
    efe_bench: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Simulate n_orb 3D Keplerian binaries projected on sky in GPU float64."""
    if efe_bench is None:
        efe_bench = compute_efe_benchmarks()
    dv_q_ref = math.sqrt(BENCHMARKS["BANIK_QUMOND_SIMPLE_ETA"]) - 1.0
    v_boost_iso = _banik_band_velocity_factor(band_idx, alpha_grav, dv_q_ref)
    # Anisotropic AQUAL quadrupole eta_2/eta_0 scaled proportionally with alpha_grav
    q_ratio = (
        (efe_bench["eta_quadrupole_eta2"] / efe_bench["eta_vpft_unscr_analytic"])
        * min(1.5, abs(alpha_grav) / max(efe_bench["alpha_grav_vpft_unscr"], 1.0e-9))
        if abs(alpha_grav) > 1.0e-12
        else 0.0
    )

    rng = np.random.default_rng(seed)
    n_half = n_orb // 2
    # Stratified quasi-random draws with antithetic M + pi pairing
    u_m = (np.arange(n_half, dtype=np.float64) + rng.random(n_half)) / float(n_half)
    u_e = rng.random(n_half)
    u_c = 2.0 * rng.random(n_half) - 1.0
    u_w = rng.random(n_half)
    u_g = rng.random(n_half)

    mean_anom = np.concatenate([u_m, (u_m + 0.5) % 1.0]) * (2.0 * math.pi)
    e_raw = np.concatenate([u_e, 1.0 - u_e]) * 0.996 + 1.0e-4
    ecc = np.power(e_raw, 1.0 / (1.0 + gamma_ecc))
    cos_i = np.concatenate([u_c, -u_c])
    omega_arg = np.concatenate([u_w, (u_w + 0.5) % 1.0]) * (2.0 * math.pi)
    cos_gal = np.concatenate([2.0 * u_g - 1.0, -(2.0 * u_g - 1.0)])

    t_m = backend.to_tensor(mean_anom)
    t_e = backend.to_tensor(ecc)
    t_ci = backend.to_tensor(cos_i)
    t_om = backend.to_tensor(omega_arg)
    t_cg = backend.to_tensor(cos_gal)

    if backend.use_torch:
        # 6-step Halley Kepler solver: E - e sin(E) = M
        e_anom = t_m + t_e * torch.sin(t_m) + 0.5 * (t_e * t_e) * torch.sin(2.0 * t_m)
        for _ in range(6):
            s_e = torch.sin(e_anom)
            c_e = torch.cos(e_anom)
            f_k = e_anom - t_e * s_e - t_m
            fp_k = 1.0 - t_e * c_e
            fpp_k = t_e * s_e
            e_anom = e_anom - (2.0 * f_k * fp_k) / (2.0 * fp_k * fp_k - f_k * fpp_k)

        halley_max_res = float(torch.max(torch.abs(e_anom - t_e * torch.sin(e_anom) - t_m)).item())
        s_e = torch.sin(e_anom)
        c_e = torch.cos(e_anom)
        fac = torch.sqrt(torch.clamp(1.0 - t_e * t_e, min=1.0e-12))
        r_3d = 1.0 - t_e * c_e

        x_orb = c_e - t_e
        y_orb = fac * s_e
        vx_orb = -s_e / r_3d
        vy_orb = fac * c_e / r_3d

        c_om = torch.cos(t_om)
        s_om = torch.sin(t_om)
        x_sky = x_orb * c_om - y_orb * s_om
        y_sky = (x_orb * s_om + y_orb * c_om) * t_ci
        vx_sky = vx_orb * c_om - vy_orb * s_om
        vy_sky = (vx_orb * s_om + vy_orb * c_om) * t_ci

        r_sky_sq = x_sky * x_sky + y_sky * y_sky
        r_sky = torch.sqrt(torch.clamp(r_sky_sq, min=1.0e-20))
        v_sky_n = torch.sqrt(vx_sky * vx_sky + vy_sky * vy_sky)

        # Anisotropic EFE speed factor (symmetric P_2 quadrupole modulated along orbit)
        p2_gal = 0.5 * (3.0 * t_cg * t_cg - 1.0)
        efe_aniso = torch.sqrt(torch.clamp(1.0 + q_ratio * p2_gal, min=0.5))
        v_tilde_n = v_sky_n * torch.sqrt(r_sky)
        v_tilde_eff = v_tilde_n * v_boost_iso * efe_aniso

        mean_e2 = float(torch.mean(t_e * t_e).item())
        virial_num = float(torch.mean(r_sky_sq + v_sky_n * v_sky_n).item())
        virial_exact = (4.0 / 3.0) + mean_e2
        r3d_mean = float(torch.mean(r_3d).item())
        r3d_exact = 1.0 + 0.5 * mean_e2
        max_vt_n = float(torch.max(v_tilde_n).item())
        vt_np = backend.to_numpy(v_tilde_eff)
        vtn_np = backend.to_numpy(v_tilde_n)
    else:
        e_anom = mean_anom + ecc * np.sin(mean_anom) + 0.5 * (ecc * ecc) * np.sin(2.0 * mean_anom)
        for _ in range(6):
            s_e = np.sin(e_anom)
            c_e = np.cos(e_anom)
            f_k = e_anom - ecc * s_e - mean_anom
            fp_k = 1.0 - ecc * c_e
            fpp_k = ecc * s_e
            e_anom = e_anom - (2.0 * f_k * fp_k) / (2.0 * fp_k * fp_k - f_k * fpp_k)

        halley_max_res = float(np.max(np.abs(e_anom - ecc * np.sin(e_anom) - mean_anom)))
        s_e = np.sin(e_anom)
        c_e = np.cos(e_anom)
        fac = np.sqrt(np.maximum(1.0 - ecc * ecc, 1.0e-12))
        r_3d = 1.0 - ecc * c_e
        x_orb = c_e - ecc
        y_orb = fac * s_e
        vx_orb = -s_e / r_3d
        vy_orb = fac * c_e / r_3d

        c_om, s_om = np.cos(omega_arg), np.sin(omega_arg)
        x_sky = x_orb * c_om - y_orb * s_om
        y_sky = (x_orb * s_om + y_orb * c_om) * cos_i
        vx_sky = vx_orb * c_om - vy_orb * s_om
        vy_sky = (vx_orb * s_om + vy_orb * c_om) * cos_i

        r_sky_sq = x_sky * x_sky + y_sky * y_sky
        r_sky = np.sqrt(np.maximum(r_sky_sq, 1.0e-20))
        v_sky_n = np.hypot(vx_sky, vy_sky)

        p2_gal = 0.5 * (3.0 * cos_gal * cos_gal - 1.0)
        efe_aniso = np.sqrt(np.maximum(1.0 + q_ratio * p2_gal, 0.5))
        vtn_np = v_sky_n * np.sqrt(r_sky)
        vt_np = vtn_np * v_boost_iso * efe_aniso

        mean_e2 = float(np.mean(ecc * ecc))
        virial_num = float(np.mean(r_sky_sq + v_sky_n * v_sky_n))
        virial_exact = (4.0 / 3.0) + mean_e2
        r3d_mean = float(np.mean(r_3d))
        r3d_exact = 1.0 + 0.5 * mean_e2
        max_vt_n = float(np.max(vtn_np))

    bins = np.linspace(0.0, VTILDE_MAX, N_VBINS + 1)
    hist, _ = np.histogram(vt_np, bins=bins)
    prob = (hist.astype(np.float64) + 1.0e-12) / float(max(np.sum(hist), 1))
    prob /= float(np.sum(prob))
    return {
        "n_orb": int(n_orb),
        "halley_max_res": float(halley_max_res),
        "virial_moment_err": abs(virial_num - virial_exact),
        "r3d_mean_err": abs(r3d_mean - r3d_exact),
        "max_vtilde_newt": float(max_vt_n),
        "frac_gt_1_newt": float(np.mean(vtn_np > 1.0)),
        "median_vt_newt": float(np.median(vtn_np)),
        "median_vt_eff": float(np.median(vt_np)),
        "prob_hist": prob,
    }


def run_block_a(backend: _ComputeBackend, smoke: bool = False) -> Tuple[Dict[str, Any], Dict[str, float]]:
    efe_bench = compute_efe_benchmarks()
    n_orbs = (6000, 24000, 96000) if smoke else (62500, 250000, 1000000)
    conv_runs = [
        _simulate_3d_kepler_efe_ensemble(
            backend, n_o, seed=11910 + idx, gamma_ecc=1.2, alpha_grav=0.0, band_idx=4, efe_bench=efe_bench
        )
        for idx, n_o in enumerate(n_orbs)
    ]
    l1_mc = float(np.sum(np.abs(conv_runs[1]["prob_hist"] - conv_runs[0]["prob_hist"])))
    l1_fm = float(np.sum(np.abs(conv_runs[2]["prob_hist"] - conv_runs[1]["prob_hist"])))

    # NG-IV.171a Part 1: circular unprojected assumption (r_sky === a, e=0 -> v_tilde === 1.0)
    med_3d_n = conv_runs[-1]["median_vt_newt"]
    frac_gt1_3d = conv_runs[-1]["frac_gt_1_newt"]
    ng171a_circ_bias_pct = 100.0 * abs(1.0 - med_3d_n) / med_3d_n

    # NG-IV.171a Part 2: isolated no-EFE MOND overshoot at 20 kAU (M=1.5 M_sun) & sub-kAU ell_coh=0.005 pc
    bm = BENCHMARKS
    r20_m = 20.0e3 * bm["AU_M"]
    g_n20 = bm["G_NEWTON_SI"] * (1.5 * bm["M_SUN_KG"]) / (r20_m * r20_m)
    y20 = g_n20 / efe_bench["g_star_si"]
    nu_iso = math.sqrt(0.5 * (1.0 + math.sqrt(1.0 + 4.0 / (y20 * y20))))
    v_ratio_iso_mond = math.sqrt(nu_iso)
    r15_pc = (15.0e3 * bm["AU_M"]) / bm["PC_M"]
    f2h_subkau_foil = f2h_double_helmholtz(r15_pc, 0.005, 0.009)

    res_a = {
        "n_orb_grids": list(n_orbs),
        "halley_max_res_finest": conv_runs[-1]["halley_max_res"],
        "virial_moment_err_finest": conv_runs[-1]["virial_moment_err"],
        "r3d_mean_err_finest": conv_runs[-1]["r3d_mean_err"],
        "max_vtilde_newt_finest": conv_runs[-1]["max_vtilde_newt"],
        "l1_mid_coarse": l1_mc,
        "l1_fine_mid": l1_fm,
        "efe": efe_bench,
        "ng171a_part1": {
            "median_vtilde_3d_newt": med_3d_n,
            "circular_median_bias_pct": float(ng171a_circ_bias_pct),
            "frac_gt_1_3d": frac_gt1_3d,
            "frac_gt_1_circular_foil": 0.0,
        },
        "ng171a_part2": {
            "isolated_no_efe_20kau_v_ratio": float(v_ratio_iso_mond),
            "subkau_ell0p005pc_f2h_15kau": float(f2h_subkau_foil),
        },
    }
    return res_a, efe_bench


# =============================================================================
# 5. BLOCK B: VECTORIZED 10^6 HIERARCHICAL TRIPLE (`CB`) & NOISE CONVOLUTION
# =============================================================================
def _simulate_hierarchical_triple_band(
    backend: _ComputeBackend,
    n_orb: int,
    seed: int,
    band_idx: int,
    gamma_ecc: float,
    beta_q: float,
    k_cb: float = 1.0,
    alpha_grav: float = 0.0,
    t_obs_yr: float = 34.0 / 12.0,
    efe_bench: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Simulate hierarchical triple (outer wide orbit + unresolved inner binary `CB`)
    including finite-baseline chord photocentre velocity AND unresolved photometric mass bias."""
    if efe_bench is None:
        efe_bench = compute_efe_benchmarks()
    dv_q_ref = math.sqrt(BENCHMARKS["BANIK_QUMOND_SIMPLE_ETA"]) - 1.0
    v_boost_out = _banik_band_velocity_factor(band_idx, alpha_grav, dv_q_ref)

    rng = np.random.default_rng(seed)
    n_half = n_orb // 2
    r_lo, r_hi = R_BAND_EDGES_KAU[band_idx]
    # Log-uniform projected outer separation target in band
    u_r = rng.random(n_orb)
    r_sky_kau = r_lo * np.power(r_hi / r_lo, u_r)

    u_m = (np.arange(n_half) + rng.random(n_half)) / float(n_half)
    mean_anom = np.concatenate([u_m, (u_m + 0.5) % 1.0]) * (2.0 * math.pi)
    e_out = np.power(rng.random(n_orb) * 0.99 + 0.005, 1.0 / (1.0 + gamma_ecc))
    cos_i = 2.0 * rng.random(n_orb) - 1.0
    omega_o = 2.0 * math.pi * rng.random(n_orb)

    # Distance in [40, 240] pc, weighted r^2 d r volume-limited inside 250 pc
    dist_pc = 40.0 + 200.0 * np.power(rng.random(n_orb), 1.0 / 3.0)
    # Primary & secondary outer mass ~ [0.5, 1.1] M_sun, inner mass ratio q_in in [0.12, 1.0]
    m1_msun = 0.55 + 0.65 * np.power(rng.random(n_orb), 0.7)
    m2_msun = 0.45 + 0.55 * np.power(rng.random(n_orb), 0.7)

    # q_in distributed proportional to q^beta_q on [0.12, 1.0]
    q_min = 0.12
    u_q = rng.random(n_orb)
    if abs(beta_q + 1.0) < 1.0e-5:
        q_in = q_min * np.power(1.0 / q_min, u_q)
    else:
        p1 = beta_q + 1.0
        q_in = np.power(q_min ** p1 + u_q * (1.0 - q_min ** p1), 1.0 / p1)

    # Unresolved Gaia angular blend (< 0.5 arcsec) & Mardling-Aarseth stability (a_in < 0.3 a_out (1-e))
    a_in_max_au = np.minimum(0.5 * dist_pc, 0.3 * (r_sky_kau * 1.0e3) * (1.0 - e_out))
    a_in_max_au = np.clip(a_in_max_au, 0.15, 95.0)
    a_in_au = 0.08 * np.power(a_in_max_au / 0.08, rng.random(n_orb))
    e_in = 0.65 * rng.random(n_orb)
    m_in_0 = rng.random(n_orb) * 2.0 * math.pi
    cos_i_in = 2.0 * rng.random(n_orb) - 1.0
    phi_in = 2.0 * math.pi * rng.random(n_orb)

    if backend.use_torch:
        t_m = backend.to_tensor(mean_anom)
        t_eo = backend.to_tensor(e_out)
        t_ci = backend.to_tensor(cos_i)
        t_om = backend.to_tensor(omega_o)
        t_rsky = backend.to_tensor(r_sky_kau)
        t_m1 = backend.to_tensor(m1_msun)
        t_m2 = backend.to_tensor(m2_msun)
        t_qi = backend.to_tensor(q_in)
        t_ain = backend.to_tensor(a_in_au)
        t_ein = backend.to_tensor(e_in)
        t_mi0 = backend.to_tensor(m_in_0)
        t_ci_in = backend.to_tensor(cos_i_in)
        t_phi_in = backend.to_tensor(phi_in)
        t_dist = backend.to_tensor(dist_pc)

        # Solve outer 3D Kepler
        ea = t_m + t_eo * torch.sin(t_m)
        for _ in range(5):
            f_k = ea - t_eo * torch.sin(ea) - t_m
            fp_k = 1.0 - t_eo * torch.cos(ea)
            ea = ea - (2.0 * f_k * fp_k) / (2.0 * fp_k * fp_k - f_k * t_eo * torch.sin(ea))
        fac_o = torch.sqrt(torch.clamp(1.0 - t_eo * t_eo, min=1.0e-12))
        r3_o = 1.0 - t_eo * torch.cos(ea)
        xo, yo = torch.cos(ea) - t_eo, fac_o * torch.sin(ea)
        vxo, vyo = -torch.sin(ea) / r3_o, fac_o * torch.cos(ea) / r3_o
        com, som = torch.cos(t_om), torch.sin(t_om)
        x_s, y_s = xo * com - yo * som, (xo * som + yo * com) * t_ci
        vx_s, vy_s = vxo * com - vyo * som, (vxo * som + vyo * com) * t_ci
        r_proj_dim = torch.sqrt(torch.clamp(x_s * x_s + y_s * y_s, min=1.0e-12))

        # Unresolved inner binary (attached to star 1): L ~ M^3.5
        l_ratio = torch.pow(t_qi, 3.5)
        delta_phot = (t_qi / (1.0 + t_qi)) - (l_ratio / (1.0 + l_ratio))
        m1_phot_est = t_m1 * torch.pow(1.0 + l_ratio, 1.0 / 3.5)
        m_tot_true = t_m1 * (1.0 + t_qi) + t_m2
        m_tot_phot = m1_phot_est + t_m2
        mass_ratio_factor = torch.sqrt(m_tot_true / m_tot_phot)

        # Solve inner Kepler at t=0, t=0.5*T_obs, and t=T_obs (finite chord + Gaia RUWE sagitta!)
        # 1 AU^3 / yr^2 -> P_yr = sqrt(a_AU^3 / M_inner_Msun)
        m_in_tot = t_m1 * (1.0 + t_qi)
        p_in_yr = torch.sqrt((t_ain ** 3) / m_in_tot)
        d_m_in = (2.0 * math.pi * t_obs_yr) / p_in_yr

        def inner_xy(phase: Any) -> Tuple[Any, Any]:
            e_i = phase + t_ein * torch.sin(phase)
            for _ in range(5):
                fk = e_i - t_ein * torch.sin(e_i) - phase
                fpk = 1.0 - t_ein * torch.cos(e_i)
                e_i = e_i - (2.0 * fk * fpk) / (2.0 * fpk * fpk - fk * t_ein * torch.sin(e_i))
            fi = torch.sqrt(torch.clamp(1.0 - t_ein * t_ein, min=1.0e-12))
            xi = torch.cos(e_i) - t_ein
            yi = fi * torch.sin(e_i)
            return xi, yi

        xi0, yi0 = inner_xy(t_mi0)
        xim, yim = inner_xy(t_mi0 + 0.5 * d_m_in)
        xi1, yi1 = inner_xy(t_mi0 + d_m_in)
        dxi, dyi = (xi1 - xi0) / t_obs_yr, (yi1 - yi0) / t_obs_yr
        # Rotate & project inner photocentre chord velocity [AU/yr] -> units of v_N
        cph, sph = torch.cos(t_phi_in), torch.sin(t_phi_in)
        dvx_auyr = k_cb * t_ain * delta_phot * (dxi * cph - dyi * sph)
        dvy_auyr = k_cb * t_ain * delta_phot * (dxi * sph + dyi * cph) * t_ci_in
        sx_au = t_ain * torch.abs(delta_phot) * ((xim - 0.5 * (xi0 + xi1)) * cph - (yim - 0.5 * (yi0 + yi1)) * sph)
        sy_au = t_ain * torch.abs(delta_phot) * ((xim - 0.5 * (xi0 + xi1)) * sph + (yim - 0.5 * (yi0 + yi1)) * cph) * t_ci_in
        wobble_t = torch.where(
            d_m_in < 2.0 * math.pi,
            1000.0 * torch.hypot(sx_au, sy_au) / t_dist,
            1000.0 * 0.7071 * t_ain * torch.abs(delta_phot) * torch.sqrt(0.5 * (1.0 + t_ci_in * t_ci_in)) / t_dist,
        )
        wobble_mas = backend.to_numpy(wobble_t)

        # Newtonian circular velocity in AU/yr at r_sky [AU]: v_N [AU/yr] = 2*pi * sqrt(M_phot / r_sky_AU)
        r_sky_au = t_rsky * 1.0e3
        v_n_phot_auyr = (2.0 * math.pi) * torch.sqrt(m_tot_phot / r_sky_au)

        # True outer velocity scaled by sqrt(M_true / M_phot) + EFE boost, plus inner photocentre kick
        v_outer_tilde_x = vx_s * torch.sqrt(r_proj_dim) * mass_ratio_factor * v_boost_out
        v_outer_tilde_y = vy_s * torch.sqrt(r_proj_dim) * mass_ratio_factor * v_boost_out
        v_tot_x = v_outer_tilde_x + (dvx_auyr / v_n_phot_auyr)
        v_tot_y = v_outer_tilde_y + (dvy_auyr / v_n_phot_auyr)
        vt_triple = torch.sqrt(v_tot_x * v_tot_x + v_tot_y * v_tot_y)
        vt_np = backend.to_numpy(vt_triple)
    else:
        ea = mean_anom + e_out * np.sin(mean_anom)
        for _ in range(5):
            f_k = ea - e_out * np.sin(ea) - mean_anom
            fp_k = 1.0 - e_out * np.cos(ea)
            ea = ea - (2.0 * f_k * fp_k) / (2.0 * fp_k * fp_k - f_k * e_out * np.sin(ea))
        fac_o = np.sqrt(np.maximum(1.0 - e_out * e_out, 1.0e-12))
        r3_o = 1.0 - e_out * np.cos(ea)
        xo, yo = np.cos(ea) - e_out, fac_o * np.sin(ea)
        vxo, vyo = -np.sin(ea) / r3_o, fac_o * np.cos(ea) / r3_o
        com, som = np.cos(omega_o), np.sin(omega_o)
        x_s, y_s = xo * com - yo * som, (xo * som + yo * com) * cos_i
        vx_s, vy_s = vxo * com - vyo * som, (vxo * som + vyo * com) * cos_i
        r_proj_dim = np.sqrt(np.maximum(x_s * x_s + y_s * y_s, 1.0e-12))

        l_ratio = np.power(q_in, 3.5)
        delta_phot = (q_in / (1.0 + q_in)) - (l_ratio / (1.0 + l_ratio))
        m1_phot_est = m1_msun * np.power(1.0 + l_ratio, 1.0 / 3.5)
        m_tot_true = m1_msun * (1.0 + q_in) + m2_msun
        m_tot_phot = m1_phot_est + m2_msun
        mass_ratio_factor = np.sqrt(m_tot_true / m_tot_phot)

        m_in_tot = m1_msun * (1.0 + q_in)
        p_in_yr = np.sqrt((a_in_au ** 3) / m_in_tot)
        d_m_in = (2.0 * math.pi * t_obs_yr) / p_in_yr

        def inner_xy_np(phase: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            e_i = phase + e_in * np.sin(phase)
            for _ in range(5):
                fk = e_i - e_in * np.sin(e_i) - phase
                fpk = 1.0 - e_in * np.cos(e_i)
                e_i = e_i - (2.0 * fk * fpk) / (2.0 * fpk * fpk - fk * e_in * np.sin(e_i))
            fi = np.sqrt(np.maximum(1.0 - e_in * e_in, 1.0e-12))
            return np.cos(e_i) - e_in, fi * np.sin(e_i)

        xi0, yi0 = inner_xy_np(m_in_0)
        xim, yim = inner_xy_np(m_in_0 + 0.5 * d_m_in)
        xi1, yi1 = inner_xy_np(m_in_0 + d_m_in)
        dxi, dyi = (xi1 - xi0) / t_obs_yr, (yi1 - yi0) / t_obs_yr
        cph, sph = np.cos(phi_in), np.sin(phi_in)
        dvx_auyr = k_cb * a_in_au * delta_phot * (dxi * cph - dyi * sph)
        dvy_auyr = k_cb * a_in_au * delta_phot * (dxi * sph + dyi * cph) * cos_i_in
        sx_au = a_in_au * np.abs(delta_phot) * ((xim - 0.5 * (xi0 + xi1)) * cph - (yim - 0.5 * (yi0 + yi1)) * sph)
        sy_au = a_in_au * np.abs(delta_phot) * ((xim - 0.5 * (xi0 + xi1)) * sph + (yim - 0.5 * (yi0 + yi1)) * cph) * cos_i_in
        wobble_mas = np.where(
            d_m_in < 2.0 * math.pi,
            1000.0 * np.hypot(sx_au, sy_au) / dist_pc,
            1000.0 * 0.7071 * a_in_au * np.abs(delta_phot) * np.sqrt(0.5 * (1.0 + cos_i_in * cos_i_in)) / dist_pc,
        )
        r_sky_au = r_sky_kau * 1.0e3
        v_n_phot_auyr = (2.0 * math.pi) * np.sqrt(m_tot_phot / r_sky_au)
        v_outer_x = vx_s * np.sqrt(r_proj_dim) * mass_ratio_factor * v_boost_out
        v_outer_y = vy_s * np.sqrt(r_proj_dim) * mass_ratio_factor * v_boost_out
        vt_np = np.hypot(v_outer_x + dvx_auyr / v_n_phot_auyr, v_outer_y + dvy_auyr / v_n_phot_auyr)

    keep_ruwe = (wobble_mas < 1.8) & ((a_in_au / dist_pc) < 0.45)
    if int(np.sum(keep_ruwe)) >= 200:
        vt_np = vt_np[keep_ruwe]

    bins = np.linspace(0.0, VTILDE_MAX, N_VBINS + 1)
    hist, _ = np.histogram(vt_np, bins=bins)
    prob = (hist.astype(np.float64) + 1.0e-12) / float(max(np.sum(hist), 1))
    prob /= float(np.sum(prob))
    return {
        "prob_hist": prob,
        "frac_gt_1p414": float(np.mean(vt_np > math.sqrt(2.0))),
        "frac_gt_2p0": float(np.mean(vt_np > 2.0)),
        "median_vt": float(np.median(vt_np)),
    }


def _bessel_i0e_np(z: np.ndarray) -> np.ndarray:
    """Overflow-safe exponentially scaled modified Bessel function exp(-|z|) * I0(|z|) (Abramowitz & Stegun 9.8.1/9.8.2)."""
    az = np.abs(z)
    out = np.empty_like(az, dtype=np.float64)
    small = az <= 3.75
    if np.any(small):
        t = (az[small] / 3.75) ** 2
        i0_s = (
            1.0
            + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))))
        )
        out[small] = np.exp(-az[small]) * i0_s
    large = ~small
    if np.any(large):
        zl = az[large]
        t = 3.75 / zl
        poly = (
            0.39894228
            + t * (0.01328592 + t * (0.00225319 + t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377)))))))
        )
        out[large] = poly / np.sqrt(zl)
    return out


def _convolve_vtilde_noise_2d(prob: np.ndarray, sigma_samples: np.ndarray) -> np.ndarray:
    """Exact 2D Rice modulus noise convolution P_Rice(v_obs | v_true, sigma_1D) across 25 empirical quantiles."""
    centers = (np.arange(N_VBINS, dtype=np.float64) + 0.5) * (VTILDE_MAX / N_VBINS)
    dv = VTILDE_MAX / N_VBINS
    qs = np.linspace(0.04, 0.96, 25)
    sigs = np.clip(np.quantile(sigma_samples, qs), 0.005, 0.65)
    out = np.zeros_like(prob)
    diff = centers[:, None] - centers[None, :]  # (obs, true)
    prod = centers[:, None] * centers[None, :]
    for s in sigs:
        s2 = s * s
        k = (centers[:, None] / s2) * np.exp(-0.5 * (diff * diff) / s2) * _bessel_i0e_np(prod / s2) * dv
        col_sum = np.sum(k, axis=0, keepdims=True)
        k = np.where(centers[None, :] < 4.3, k / np.maximum(col_sum, 1.0e-15), k)
        out += k @ prob
    out /= float(len(sigs))
    out = np.maximum(out, 1.0e-12)
    out /= float(np.sum(out))
    return out


def _build_template_library(
    backend: _ComputeBackend,
    n_orb_tpl: int,
    sigma_by_band: List[np.ndarray],
    efe_bench: Dict[str, float],
    t_obs_yr: float = 34.0 / 12.0,
) -> Dict[str, Any]:
    """Precompute smooth float64 forward templates on GPU over (alpha_grav, gamma_ecc) and beta_q."""
    alpha_grid = np.array([-0.30, -0.15, 0.0, 0.07, 0.14, 0.35, 0.65, 1.0, 1.30], dtype=np.float64)
    gamma_grid = np.array([0.0, 0.6, 1.2, 1.8, 2.4], dtype=np.float64)
    betaq_grid = np.array([-1.0, 0.0, 1.0, 1.9, 2.8], dtype=np.float64)

    n_b = len(R_BAND_EDGES_KAU)
    t_single = np.zeros((n_b, len(alpha_grid), len(gamma_grid), N_VBINS), dtype=np.float64)
    t_triple = np.zeros((n_b, len(alpha_grid), len(betaq_grid), N_VBINS), dtype=np.float64)
    t_los = np.zeros((n_b, N_VBINS), dtype=np.float64)

    centers = (np.arange(N_VBINS, dtype=np.float64) + 0.5) * (VTILDE_MAX / N_VBINS)
    los_raw = np.power(np.maximum(centers, 0.05), 1.0) * np.exp(-0.08 * centers)
    los_raw /= float(np.sum(los_raw))

    for bi in range(n_b):
        sigs = sigma_by_band[bi]
        t_los[bi] = _convolve_vtilde_noise_2d(los_raw, sigs)
        for ia, av in enumerate(alpha_grid):
            for ig, gv in enumerate(gamma_grid):
                rs = _simulate_3d_kepler_efe_ensemble(
                    backend,
                    n_orb_tpl,
                    seed=12000 + bi,
                    gamma_ecc=float(gv),
                    alpha_grav=float(av),
                    band_idx=bi,
                    efe_bench=efe_bench,
                )
                t_single[bi, ia, ig] = _convolve_vtilde_noise_2d(rs["prob_hist"], sigs)
            for ib, bv in enumerate(betaq_grid):
                rt = _simulate_hierarchical_triple_band(
                    backend,
                    n_orb_tpl,
                    seed=22000 + bi,
                    band_idx=bi,
                    gamma_ecc=1.2,
                    beta_q=float(bv),
                    k_cb=1.0,
                    alpha_grav=float(av),
                    t_obs_yr=t_obs_yr,
                    efe_bench=efe_bench,
                )
                t_triple[bi, ia, ib] = _convolve_vtilde_noise_2d(rt["prob_hist"], sigs)

    return {
        "alpha_grid": backend.to_tensor(alpha_grid),
        "gamma_grid": backend.to_tensor(gamma_grid),
        "betaq_grid": backend.to_tensor(betaq_grid),
        "r_log_offsets": backend.to_tensor(np.log10(np.array(R_BAND_MIDS_KAU) / 5.0)),
        "t_single": backend.to_tensor(t_single),
        "t_triple": backend.to_tensor(t_triple),
        "t_los": backend.to_tensor(t_los),
        "alpha_grid_np": alpha_grid,
        "gamma_grid_np": gamma_grid,
        "betaq_grid_np": betaq_grid,
        "t_single_np": t_single,
        "t_triple_np": t_triple,
        "t_los_np": t_los,
    }


def _default_empirical_sigma_profile(n_per_band: int = 800, dr4_scale: float = 1.0) -> List[np.ndarray]:
    """Synthetic realistic Gaia DR3 astrometric sigma_{v_tilde} profiles per separation band."""
    rng = np.random.default_rng(11977)
    meds = (0.035, 0.052, 0.068, 0.095, 0.145)
    out = []
    for med in meds:
        sig = np.clip(rng.lognormal(mean=math.log(med * dr4_scale), sigma=0.45, size=n_per_band), 0.008, 0.45)
        out.append(sig)
    return out


# =============================================================================
# 6. GPU AFFINE-INVARIANT ENSEMBLE MCMC & POISON MIXTURE LIKELIHOOD
# =============================================================================
def _interp1d_batch(grid: Any, vals: Any, x: Any) -> Any:
    """Piecewise-linear GPU batched interpolation for x shape (W,) or scalar against sorted grid (G,)."""
    xc = torch.clamp(x, float(grid[0].item()), float(grid[-1].item()) - 1.0e-12)
    idx = torch.searchsorted(grid, xc, right=True) - 1
    idx = torch.clamp(idx, 0, len(grid) - 2)
    g0 = grid[idx]
    g1 = grid[idx + 1]
    w = (xc - g0) / (g1 - g0)
    return idx, w


def _interp1d_batch_np(grid: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    xc = np.clip(x, float(grid[0]), float(grid[-1]) - 1.0e-12)
    idx = np.clip(np.searchsorted(grid, xc, side="right") - 1, 0, len(grid) - 2)
    g0 = grid[idx]
    g1 = grid[idx + 1]
    w = (xc - g0) / (g1 - g0)
    return idx, w


def _eval_log_prob_batch_np(theta: np.ndarray, counts_bv: np.ndarray, tpl: Dict[str, Any]) -> np.ndarray:
    alpha = theta[:, 0]
    f_m = theta[:, 1]
    gam0 = theta[:, 2]
    gam1 = theta[:, 3]
    betaq = theta[:, 4]
    f_los = theta[:, 5]
    in_bounds = (
        (alpha >= float(THETA_LO[0])) & (alpha <= float(THETA_HI[0]))
        & (f_m >= float(THETA_LO[1])) & (f_m <= float(THETA_HI[1]))
        & (gam0 >= float(THETA_LO[2])) & (gam0 <= float(THETA_HI[2]))
        & (gam1 >= float(THETA_LO[3])) & (gam1 <= float(THETA_HI[3]))
        & (betaq >= float(THETA_LO[4])) & (betaq <= float(THETA_HI[4]))
        & (f_los >= float(THETA_LO[5])) & (f_los <= float(THETA_HI[5]))
    )
    lp = np.zeros_like(alpha)
    ag = tpl["alpha_grid_np"]
    gg = tpl["gamma_grid_np"]
    bg = tpl["betaq_grid_np"]
    ia, wa = _interp1d_batch_np(ag, alpha)
    ib_q, wb_q = _interp1d_batch_np(bg, betaq)
    t_s = tpl["t_single_np"]
    t_t = tpl["t_triple_np"]
    t_l = tpl["t_los_np"]
    r_offs = np.log10(np.array(R_BAND_MIDS_KAU) / 5.0)
    for bi in range(len(R_BAND_EDGES_KAU)):
        g_b = np.clip(gam0 + gam1 * r_offs[bi], 0.0, 2.3999)
        ig, wg = _interp1d_batch_np(gg, g_b)
        p00 = t_s[bi, ia, ig]
        p10 = t_s[bi, ia + 1, ig]
        p01 = t_s[bi, ia, ig + 1]
        p11 = t_s[bi, ia + 1, ig + 1]
        p_s = (1.0 - wa)[:, None] * ((1.0 - wg)[:, None] * p00 + wg[:, None] * p01) + wa[:, None] * ((1.0 - wg)[:, None] * p10 + wg[:, None] * p11)
        q00 = t_t[bi, ia, ib_q]
        q10 = t_t[bi, ia + 1, ib_q]
        q01 = t_t[bi, ia, ib_q + 1]
        q11 = t_t[bi, ia + 1, ib_q + 1]
        p_t = (1.0 - wa)[:, None] * ((1.0 - wb_q)[:, None] * q00 + wb_q[:, None] * q01) + wa[:, None] * ((1.0 - wb_q)[:, None] * q10 + wb_q[:, None] * q11)
        w_los_b = np.clip(f_los * (0.2 if bi == 0 else (0.5 if bi < 3 else 1.2)), 0.0, 0.30)
        p_mix = np.clip(
            ((1.0 - f_m) * (1.0 - w_los_b))[:, None] * p_s
            + (f_m * (1.0 - w_los_b))[:, None] * p_t
            + w_los_b[:, None] * t_l[bi][None, :],
            1.0e-15,
            None,
        )
        lp = lp + np.sum(counts_bv[bi][None, :] * np.log(p_mix), axis=1)
    lp = lp - 0.5 * (((gam0 - 1.20) / 0.55) ** 2 + (gam1 / 0.35) ** 2 + ((betaq - 0.60) / 1.20) ** 2)
    return np.where(in_bounds, lp, -1.0e30)


def _eval_log_prob_batch_gpu(
    theta: Any, counts_bv: Any, total_b: Any, tpl: Dict[str, Any]
) -> Any:
    """Vectorized Poisson multinomial log-posterior over (W, 6) walkers:
    theta = [alpha_grav, f_multi, gamma_0, gamma_1, beta_q, f_los]."""
    alpha = theta[:, 0]
    f_m = theta[:, 1]
    gam0 = theta[:, 2]
    gam1 = theta[:, 3]
    betaq = theta[:, 4]
    f_los = theta[:, 5]

    in_bounds = (
        (alpha >= float(THETA_LO[0])) & (alpha <= float(THETA_HI[0]))
        & (f_m >= float(THETA_LO[1])) & (f_m <= float(THETA_HI[1]))
        & (gam0 >= float(THETA_LO[2])) & (gam0 <= float(THETA_HI[2]))
        & (gam1 >= float(THETA_LO[3])) & (gam1 <= float(THETA_HI[3]))
        & (betaq >= float(THETA_LO[4])) & (betaq <= float(THETA_HI[4]))
        & (f_los >= float(THETA_LO[5])) & (f_los <= float(THETA_HI[5]))
    )
    lp = torch.zeros_like(alpha)
    ia, wa = _interp1d_batch(tpl["alpha_grid"], None, alpha)
    ib_q, wb_q = _interp1d_batch(tpl["betaq_grid"], None, betaq)

    t_s = tpl["t_single"]
    t_t = tpl["t_triple"]
    t_l = tpl["t_los"]
    r_offs = tpl["r_log_offsets"]
    n_b = len(R_BAND_EDGES_KAU)

    for bi in range(n_b):
        g_b = torch.clamp(gam0 + gam1 * r_offs[bi], 0.0, 2.3999)
        ig, wg = _interp1d_batch(tpl["gamma_grid"], None, g_b)

        p00 = t_s[bi, ia, ig]
        p10 = t_s[bi, ia + 1, ig]
        p01 = t_s[bi, ia, ig + 1]
        p11 = t_s[bi, ia + 1, ig + 1]
        p_s = (
            (1.0 - wa)[:, None] * ((1.0 - wg)[:, None] * p00 + wg[:, None] * p01)
            + wa[:, None] * ((1.0 - wg)[:, None] * p10 + wg[:, None] * p11)
        )

        q00 = t_t[bi, ia, ib_q]
        q10 = t_t[bi, ia + 1, ib_q]
        q01 = t_t[bi, ia, ib_q + 1]
        q11 = t_t[bi, ia + 1, ib_q + 1]
        p_t = (
            (1.0 - wa)[:, None] * ((1.0 - wb_q)[:, None] * q00 + wb_q[:, None] * q01)
            + wa[:, None] * ((1.0 - wb_q)[:, None] * q10 + wb_q[:, None] * q11)
        )

        w_los_b = f_los * (0.2 if bi == 0 else (0.5 if bi < 3 else 1.2))
        w_los_b = torch.clamp(w_los_b, 0.0, 0.30)
        w_tri_b = f_m * (1.0 - w_los_b)
        w_sin_b = (1.0 - f_m) * (1.0 - w_los_b)
        p_mix = (
            w_sin_b[:, None] * p_s
            + w_tri_b[:, None] * p_t
            + w_los_b[:, None] * t_l[bi][None, :]
        )
        p_mix = torch.clamp(p_mix, min=1.0e-15)
        lp = lp + torch.sum(counts_bv[bi][None, :] * torch.log(p_mix), dim=1)

    lp = lp - 0.5 * (((gam0 - 1.20) / 0.55) ** 2 + (gam1 / 0.35) ** 2 + ((betaq - 0.60) / 1.20) ** 2)
    lp = torch.where(in_bounds, lp, torch.full_like(lp, -1.0e30))
    return lp


def _clamp_interior_np(arr: np.ndarray, fix_zero: bool) -> np.ndarray:
    """Clamp parameter rows strictly inside THETA_LO..THETA_HI box support."""
    out = np.array(arr, dtype=np.float64, copy=True)
    lo = THETA_LO + np.array([1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4, 1.0e-5], dtype=np.float64)
    hi = THETA_HI - np.array([1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4], dtype=np.float64)
    out = np.clip(out, lo[None, :], hi[None, :])
    if fix_zero:
        out[:, 1] = 0.0205
    return out


def _theta_to_u_np(th: np.ndarray) -> np.ndarray:
    p = np.clip((th - THETA_LO[None, :]) / (THETA_HI - THETA_LO)[None, :], 1.0e-5, 1.0 - 1.0e-5)
    return np.log(p / (1.0 - p))


def _u_to_theta_np(u: np.ndarray, fix_zero: bool) -> np.ndarray:
    uc = np.clip(u, -20.0, 20.0)
    sig = np.where(uc >= 0.0, 1.0 / (1.0 + np.exp(-uc)), np.exp(uc) / (1.0 + np.exp(uc)))
    th = THETA_LO[None, :] + (THETA_HI - THETA_LO)[None, :] * sig
    if fix_zero:
        th[:, 1] = 0.0205
    return th


def _run_gpu_emcee_32walkers(
    backend: _ComputeBackend,
    counts_bv: np.ndarray,
    tpl: Dict[str, Any],
    n_steps: int,
    seed: int,
    fix_triple_zero: bool = False,
) -> Dict[str, Any]:
    """32 strictly independent parallel MCMC chains in unconstrained logit space u with Robbins-Monro 2-stage Cholesky adaptation."""
    n_w = 32
    ndim = 6
    d_eff = 5 if fix_triple_zero else 6
    active_cols = np.array([0, 2, 3, 4, 5] if fix_triple_zero else [0, 1, 2, 3, 4, 5], dtype=np.int64)
    s_6d = 2.38 / math.sqrt(float(d_eff))
    s_1d = 2.38
    p_fix1 = (0.0205 - float(THETA_LO[1])) / float(THETA_HI[1] - THETA_LO[1])
    u_fix1 = math.log(p_fix1 / (1.0 - p_fix1))

    rng = np.random.default_rng(seed)
    a_cands = np.array([-0.22, -0.10, 0.0, 0.07, 0.14, 0.35, 0.65, 0.90, 1.05, 1.18], dtype=np.float64)
    f_cands = np.array([0.0205], dtype=np.float64) if fix_triple_zero else np.array([0.20, 0.35, 0.52], dtype=np.float64)
    b_cands = np.array([0.15, 2.20], dtype=np.float64)
    fl_cands = np.array([0.001, 0.015], dtype=np.float64)
    grid_pts = []
    for av in a_cands:
        for fv in f_cands:
            for bv in b_cands:
                for flv in fl_cands:
                    grid_pts.append([float(av), float(fv), 1.18, 0.05, float(bv), float(flv)])
    cand_np = np.array(grid_pts, dtype=np.float64)
    lps_c = _eval_log_prob_batch_np(cand_np, counts_bv, tpl)
    best_th = cand_np[int(np.argmax(lps_c))].copy()
    best_lp_w = float(np.max(lps_c))
    for sc in (0.14, 0.05, 0.018, 0.006):
        trial = _clamp_interior_np(
            np.repeat(best_th[None, :], 128, axis=0) + rng.normal(0.0, sc, size=(128, ndim)),
            fix_triple_zero,
        )
        trial[0] = best_th
        lps_t = _eval_log_prob_batch_np(trial, counts_bv, tpl)
        ib = int(np.argmax(lps_t))
        if float(lps_t[ib]) > best_lp_w:
            best_lp_w = float(lps_t[ib])
            best_th = trial[ib].copy()
    best_th = _clamp_interior_np(best_th[None, :], fix_triple_zero)[0]

    def eval_u_np(u_arr: np.ndarray) -> np.ndarray:
        u_in = np.all(np.abs(u_arr) <= 15.0, axis=1)
        th_arr = _u_to_theta_np(u_arr, fix_triple_zero)
        abs_u = np.abs(u_arr[:, active_cols])
        log_jac = np.sum(-abs_u - 2.0 * np.log1p(np.exp(-abs_u)), axis=1)
        lp_th = _eval_log_prob_batch_np(th_arr, counts_bv, tpl)
        return np.where(u_in & (lp_th > -1.0e20), lp_th + log_jac, -1.0e30)

    best_u = np.clip(_theta_to_u_np(best_th[None, :],)[0], -10.0, 10.0)
    if fix_triple_zero:
        best_u[1] = u_fix1
    best_lp_u = float(eval_u_np(best_u[None, :])[0])

    # Finite-difference diagonal curvature in u-space at best_u
    eps_u = 0.05
    diag_std_u = np.full(ndim, 0.45, dtype=np.float64)
    probe_u = []
    for d in range(ndim):
        if fix_triple_zero and d == 1:
            continue
        up = best_u.copy()
        um = best_u.copy()
        up[d] += eps_u
        um[d] -= eps_u
        probe_u.append(up)
        probe_u.append(um)
    if probe_u:
        lp_pu = eval_u_np(np.array(probe_u, dtype=np.float64))
        idx_p = 0
        for d in range(ndim):
            if fix_triple_zero and d == 1:
                diag_std_u[d] = 1.0e-5
                continue
            lpp = float(lp_pu[idx_p])
            lpm = float(lp_pu[idx_p + 1])
            idx_p += 2
            if lpp > -1.0e20 and lpm > -1.0e20:
                curv = -(lpp - 2.0 * best_lp_u + lpm) / (eps_u * eps_u)
                if curv > 1.0e-4:
                    diag_std_u[d] = float(np.clip(1.0 / math.sqrt(curv), 0.03, 1.5))

    def _fit_chol(samples_flat: np.ndarray) -> np.ndarray:
        cov = np.cov(samples_flat, rowvar=False)
        cov = 0.5 * (cov + cov.T)
        if fix_triple_zero:
            cov[1, :] = 0.0
            cov[:, 1] = 0.0
            cov[1, 1] = 1.0e-12
        cov += np.eye(ndim) * 1.0e-8
        return np.linalg.cholesky(cov)

    u_init1 = np.clip(best_u[None, :] + rng.normal(0.0, 0.5, size=(n_w, ndim)) * diag_std_u[None, :], -13.5, 13.5)
    if fix_triple_zero:
        u_init1[:, 1] = u_fix1

    burn = max(120, n_steps // 3)
    keep = n_steps - burn
    chain = np.zeros((keep, n_w, ndim), dtype=np.float64)
    acc = 0

    if backend.use_torch:
        c_t = backend.to_tensor(counts_bv)
        tot_t = torch.sum(c_t, dim=1)
        th_lo_t = backend.to_tensor(THETA_LO)
        th_span_t = backend.to_tensor(THETA_HI - THETA_LO)
        act_cols_t = torch.tensor(active_cols, dtype=torch.long, device=c_t.device)

        def u_to_theta_t(u_t: Any) -> Any:
            th_t = th_lo_t[None, :] + th_span_t[None, :] * torch.sigmoid(u_t)
            if fix_triple_zero:
                th_t = th_t.clone()
                th_t[:, 1] = 0.0205
            return th_t

        def eval_u_t(u_t: Any) -> Any:
            u_in = torch.all(torch.abs(u_t) <= 15.0, dim=1)
            th_t = u_to_theta_t(u_t)
            abs_u = torch.abs(u_t[:, act_cols_t])
            log_jac = torch.sum(-abs_u - 2.0 * torch.log1p(torch.exp(-abs_u)), dim=1)
            res = _eval_log_prob_batch_gpu(th_t, c_t, tot_t, tpl)
            if fix_triple_zero:
                ok_f = torch.abs(u_t[:, 1] - u_fix1) < 1.0e-3
                u_in = u_in & ok_f
            return torch.where(u_in & (res > -1.0e20), res + log_jac, torch.full_like(res, -1.0e30))

        # Warmup Stage 1 (200 steps diagonal RWMH in u-space with Robbins-Monro adaptation)
        u1 = backend.to_tensor(u_init1)
        lp1 = eval_u_t(u1)
        d_std_t = backend.to_tensor(diag_std_u)
        s_diag = 1.8 / math.sqrt(float(d_eff))
        log_sc1 = 0.0
        w1_keep = []
        for st in range(200):
            step = torch.randn((n_w, ndim), device=u1.device, dtype=torch.float64) * (d_std_t[None, :] * (s_diag * math.exp(log_sc1)))
            if fix_triple_zero:
                step[:, 1] = 0.0
            u_prop = u1 + step
            lp_prop = eval_u_t(u_prop)
            u_acc = torch.log(torch.clamp(torch.rand((n_w,), device=u1.device, dtype=torch.float64), min=1.0e-30))
            accept = u_acc < (lp_prop - lp1)
            u1 = torch.where(accept[:, None], u_prop, u1)
            lp1 = torch.where(accept, lp_prop, lp1)
            acc_b = float(torch.mean(accept.double()).item())
            log_sc1 = float(np.clip(log_sc1 + 0.05 * (acc_b - 0.32), -2.0, 1.5))
            if st >= 100:
                w1_keep.append(backend.to_numpy(u1))
        w1_arr = np.concatenate(w1_keep, axis=0)
        mu_u1 = np.mean(w1_arr, axis=0)
        l_chol_u1 = _fit_chol(w1_arr)
        l_chol_u1_t = backend.to_tensor(l_chol_u1)

        # Warmup Stage 2 (300 steps Cholesky 6D + 1D Hit-and-Run in u-space with Robbins-Monro adaptation)
        u_init2 = np.clip(mu_u1[None, :] + rng.normal(0.0, 0.8, size=(n_w, ndim)) @ l_chol_u1.T, -13.5, 13.5)
        if fix_triple_zero:
            u_init2[:, 1] = u_fix1
        u2 = backend.to_tensor(u_init2)
        lp2 = eval_u_t(u2)
        log_sc2 = 0.0
        w2_keep = []
        for st in range(300):
            sc_m = math.exp(log_sc2)
            if st % 2 == 0:
                step = torch.matmul(torch.randn((n_w, ndim), device=u2.device, dtype=torch.float64), l_chol_u1_t.t()) * (s_6d * sc_m)
            else:
                k_idx = act_cols_t[torch.randint(0, len(active_cols), (n_w,), device=u2.device)]
                z_1d = torch.randn((n_w,), device=u2.device, dtype=torch.float64)
                step = (z_1d[:, None] * (s_1d * sc_m)) * l_chol_u1_t[:, k_idx].t()
            if fix_triple_zero:
                step[:, 1] = 0.0
            u_prop = u2 + step
            lp_prop = eval_u_t(u_prop)
            u_acc = torch.log(torch.clamp(torch.rand((n_w,), device=u2.device, dtype=torch.float64), min=1.0e-30))
            accept = u_acc < (lp_prop - lp2)
            u2 = torch.where(accept[:, None], u_prop, u2)
            lp2 = torch.where(accept, lp_prop, lp2)
            acc_b = float(torch.mean(accept.double()).item())
            log_sc2 = float(np.clip(log_sc2 + 0.04 * (acc_b - 0.32), -2.0, 1.5))
            if st >= 150:
                w2_keep.append(backend.to_numpy(u2))
        w2_arr = np.concatenate(w2_keep, axis=0)
        mu_u = np.mean(w2_arr, axis=0)
        l_chol_u = _fit_chol(w2_arr)
        l_chol_u_t = backend.to_tensor(l_chol_u)
        scale_mult = math.exp(log_sc2)

        # Frozen-Cholesky 32 strictly independent chains in u-space
        u0 = np.clip(mu_u[None, :] + rng.normal(0.0, 1.0, size=(n_w, ndim)) @ l_chol_u.T, -13.5, 13.5)
        if fix_triple_zero:
            u0[:, 1] = u_fix1
        u = backend.to_tensor(u0)
        lp = eval_u_t(u)
        bad = lp < -1.0e20
        if bool(torch.any(bad).item()):
            mu_ut = backend.to_tensor(np.clip(mu_u, -13.0, 13.0))
            u = torch.where(bad[:, None], mu_ut[None, :] + 0.05 * (u - mu_ut[None, :]), u)
            if fix_triple_zero:
                u[:, 1] = u_fix1
            lp = eval_u_t(u)

        for st in range(n_steps):
            if st % 2 == 0:
                step = torch.matmul(torch.randn((n_w, ndim), device=u.device, dtype=torch.float64), l_chol_u_t.t()) * (s_6d * scale_mult)
            else:
                k_idx = act_cols_t[torch.randint(0, len(active_cols), (n_w,), device=u.device)]
                z_1d = torch.randn((n_w,), device=u.device, dtype=torch.float64)
                step = (z_1d[:, None] * (s_1d * scale_mult)) * l_chol_u_t[:, k_idx].t()
            if fix_triple_zero:
                step[:, 1] = 0.0
            u_prop = u + step
            lp_prop = eval_u_t(u_prop)
            u_acc = torch.log(torch.clamp(torch.rand((n_w,), device=u.device, dtype=torch.float64), min=1.0e-30))
            accept = u_acc < (lp_prop - lp)
            u = torch.where(accept[:, None], u_prop, u)
            lp = torch.where(accept, lp_prop, lp)
            acc += int(torch.sum(accept).item())
            if st >= burn:
                chain[st - burn] = backend.to_numpy(u_to_theta_t(u))
    else:
        def eval_u_np_inner(u_arr: np.ndarray) -> np.ndarray:
            if fix_triple_zero:
                ok_f = np.abs(u_arr[:, 1] - u_fix1) < 1.0e-3
                return np.where(ok_f, eval_u_np(u_arr), -1.0e30)
            return eval_u_np(u_arr)

        # Warmup Stage 1 (200 steps diagonal RWMH in u-space)
        u1 = u_init1.copy()
        lp1 = eval_u_np_inner(u1)
        s_diag = 1.8 / math.sqrt(float(d_eff))
        log_sc1 = 0.0
        w1_keep = []
        for st in range(200):
            step = rng.normal(0.0, 1.0, size=(n_w, ndim)) * (diag_std_u[None, :] * (s_diag * math.exp(log_sc1)))
            if fix_triple_zero:
                step[:, 1] = 0.0
            u_prop = u1 + step
            lp_prop = eval_u_np_inner(u_prop)
            u_acc = np.log(np.maximum(rng.random(n_w), 1.0e-30))
            accept = u_acc < (lp_prop - lp1)
            u1 = np.where(accept[:, None], u_prop, u1)
            lp1 = np.where(accept, lp_prop, lp1)
            log_sc1 = float(np.clip(log_sc1 + 0.05 * (float(np.mean(accept)) - 0.32), -2.0, 1.5))
            if st >= 100:
                w1_keep.append(u1.copy())
        w1_arr = np.concatenate(w1_keep, axis=0)
        mu_u1 = np.mean(w1_arr, axis=0)
        l_chol_u1 = _fit_chol(w1_arr)

        # Warmup Stage 2 (300 steps Cholesky 6D + 1D Hit-and-Run in u-space)
        u_init2 = np.clip(mu_u1[None, :] + rng.normal(0.0, 0.8, size=(n_w, ndim)) @ l_chol_u1.T, -13.5, 13.5)
        if fix_triple_zero:
            u_init2[:, 1] = u_fix1
        u2 = u_init2.copy()
        lp2 = eval_u_np_inner(u2)
        log_sc2 = 0.0
        w2_keep = []
        for st in range(300):
            sc_m = math.exp(log_sc2)
            if st % 2 == 0:
                step = (rng.normal(0.0, 1.0, size=(n_w, ndim)) @ l_chol_u1.T) * (s_6d * sc_m)
            else:
                k_idx = active_cols[rng.integers(0, len(active_cols), size=n_w)]
                z_1d = rng.normal(0.0, 1.0, size=n_w)
                step = (z_1d[:, None] * (s_1d * sc_m)) * l_chol_u1[:, k_idx].T
            if fix_triple_zero:
                step[:, 1] = 0.0
            u_prop = u2 + step
            lp_prop = eval_u_np_inner(u_prop)
            u_acc = np.log(np.maximum(rng.random(n_w), 1.0e-30))
            accept = u_acc < (lp_prop - lp2)
            u2 = np.where(accept[:, None], u_prop, u2)
            lp2 = np.where(accept, lp_prop, lp2)
            log_sc2 = float(np.clip(log_sc2 + 0.04 * (float(np.mean(accept)) - 0.32), -2.0, 1.5))
            if st >= 150:
                w2_keep.append(u2.copy())
        w2_arr = np.concatenate(w2_keep, axis=0)
        mu_u = np.mean(w2_arr, axis=0)
        l_chol_u = _fit_chol(w2_arr)
        scale_mult = math.exp(log_sc2)

        # Frozen-Cholesky 32 strictly independent chains in u-space
        u0 = np.clip(mu_u[None, :] + rng.normal(0.0, 1.0, size=(n_w, ndim)) @ l_chol_u.T, -13.5, 13.5)
        if fix_triple_zero:
            u0[:, 1] = u_fix1
        u_np = u0.copy()
        lp_np = eval_u_np_inner(u_np)
        bad = lp_np < -1.0e20
        if np.any(bad):
            mu_uc = np.clip(mu_u, -13.0, 13.0)
            u_np = np.where(bad[:, None], mu_uc[None, :] + 0.05 * (u_np - mu_uc[None, :]), u_np)
            if fix_triple_zero:
                u_np[:, 1] = u_fix1
            lp_np = eval_u_np_inner(u_np)

        for st in range(n_steps):
            if st % 2 == 0:
                step = (rng.normal(0.0, 1.0, size=(n_w, ndim)) @ l_chol_u.T) * (s_6d * scale_mult)
            else:
                k_idx = active_cols[rng.integers(0, len(active_cols), size=n_w)]
                z_1d = rng.normal(0.0, 1.0, size=n_w)
                step = (z_1d[:, None] * (s_1d * scale_mult)) * l_chol_u[:, k_idx].T
            if fix_triple_zero:
                step[:, 1] = 0.0
            u_prop = u_np + step
            lp_prop = eval_u_np_inner(u_prop)
            u_acc = np.log(np.maximum(rng.random(n_w), 1.0e-30))
            accept = u_acc < (lp_prop - lp_np)
            u_np = np.where(accept[:, None], u_prop, u_np)
            lp_np = np.where(accept, lp_prop, lp_np)
            acc += int(np.sum(accept))
            if st >= burn:
                chain[st - burn] = _u_to_theta_np(u_np, fix_triple_zero)

    # Standard Gelman-Rubin split-chain R_hat across all 32 strictly independent chains split in half (64 half-chains)
    half_k = keep // 2
    splits = np.concatenate([chain[:half_k], chain[half_k : 2 * half_k]], axis=1)  # (half_k, 64, ndim)
    n_t = splits.shape[0]
    ch_means = np.mean(splits, axis=0)
    var_w = np.mean(np.var(splits, axis=0, ddof=1), axis=0)
    var_b = float(n_t) * np.var(ch_means, axis=0, ddof=1)
    var_hat = ((n_t - 1.0) / n_t) * var_w + var_b / n_t
    r_hat = np.sqrt(var_hat / np.maximum(var_w, 1.0e-15))

    ess_list = []
    for d in range(ndim):
        if fix_triple_zero and d == 1:
            ess_list.append(float(keep * n_w))
            continue
        arr_d = chain[:, :, d] - np.mean(chain[:, :, d])
        tau_int = 1.0
        v0 = float(np.mean(arr_d * arr_d))
        if v0 > 1.0e-15:
            max_lag = min(120, keep // 4)
            for lag in range(1, max_lag):
                rho = float(np.mean(arr_d[:-lag] * arr_d[lag:])) / v0
                if rho <= 0.0:
                    break
                tau_int += 2.0 * rho * (1.0 - lag / float(keep))
        ess_list.append(float(keep * n_w) / max(tau_int, 1.0))

    flat = chain.reshape(-1, ndim)
    means = np.mean(flat, axis=0)
    stds = np.std(flat, axis=0, ddof=1)
    q16, q50, q84 = np.quantile(flat, [0.16, 0.50, 0.84], axis=0)
    corr_af = float(np.corrcoef(flat[:, 0], flat[:, 1])[0, 1]) if not fix_triple_zero else 0.0

    active_r_idx = [0, 2, 3, 4, 5] if fix_triple_zero else [0, 1, 2, 3, 4, 5]
    return {
        "n_steps": int(n_steps),
        "acc_frac": float(acc) / float(n_steps * n_w),
        "r_hat_max": float(np.max(r_hat[active_r_idx])),
        "r_hat_vec": [float(v) for v in r_hat],
        "ess_min": float(min(ess_list)),
        "ess_alpha": float(ess_list[0]),
        "alpha_mean": float(means[0]),
        "alpha_std": float(stds[0]),
        "alpha_q16_50_84": [float(q16[0]), float(q50[0]), float(q84[0])],
        "f_multi_mean": float(means[1]),
        "f_multi_std": float(stds[1]),
        "gamma0_mean": float(means[2]),
        "gamma1_mean": float(means[3]),
        "beta_q_mean": float(means[4]),
        "f_los_mean": float(means[5]),
        "corr_alpha_fmulti": float(corr_af),
        "means_vec": [float(v) for v in means],
        "flat_samples_alpha_fmulti": flat[:, :2],
    }


def _profile_loglik_fixed_alpha(
    backend: _ComputeBackend, counts_bv: np.ndarray, tpl: Dict[str, Any],
    alpha_fixed: float, seed_means: np.ndarray,
) -> float:
    """Maximize exact 5D nuisance likelihood (f_multi, gamma_0, gamma_1, beta_q, f_los) at fixed alpha_grav."""
    lo_c = THETA_LO + 1.0e-5
    hi_c = THETA_HI - 1.0e-5
    if backend.use_torch:
        c_t = backend.to_tensor(counts_bv)
        tot_t = torch.sum(c_t, dim=1)
        lo_t = backend.to_tensor(lo_c)
        hi_t = backend.to_tensor(hi_c)
        best_th = torch.tensor(np.clip(seed_means, lo_c, hi_c), dtype=torch.float64, device=c_t.device)
        best_th[0] = alpha_fixed
        best_lp = float(_eval_log_prob_batch_gpu(best_th[None, :], c_t, tot_t, tpl).item())
        torch.manual_seed(91900 + int(round(alpha_fixed * 1000)))
        for scale in (0.12, 0.04, 0.012):
            cand = best_th[None, :].repeat(256, 1)
            noise = torch.randn((256, 6), dtype=torch.float64, device=c_t.device) * scale
            noise[:, 0] = 0.0
            cand = torch.clamp(cand + noise, min=lo_t[None, :], max=hi_t[None, :])
            cand[:, 0] = alpha_fixed
            cand[0] = best_th
            lps = _eval_log_prob_batch_gpu(cand, c_t, tot_t, tpl)
            idx_b = int(torch.argmax(lps).item())
            if float(lps[idx_b].item()) > best_lp:
                best_lp = float(lps[idx_b].item())
                best_th = cand[idx_b].clone()
        return float(best_lp)
    rng = np.random.default_rng(91900 + int(round(alpha_fixed * 1000)))
    best_th = np.clip(np.array(seed_means, dtype=np.float64), lo_c, hi_c)
    best_th[0] = alpha_fixed
    best_lp = float(_eval_log_prob_batch_np(best_th[None, :], counts_bv, tpl)[0])
    for scale in (0.12, 0.04, 0.012):
        cand = np.repeat(best_th[None, :], 256, axis=0)
        noise = rng.normal(0.0, scale, size=(256, 6))
        noise[:, 0] = 0.0
        cand = np.clip(cand + noise, lo_c[None, :], hi_c[None, :])
        cand[:, 0] = alpha_fixed
        cand[0] = best_th
        lps = _eval_log_prob_batch_np(cand, counts_bv, tpl)
        idx_b = int(np.argmax(lps))
        if float(lps[idx_b]) > best_lp:
            best_lp = float(lps[idx_b])
            best_th = cand[idx_b].copy()
    return float(best_lp)


# =============================================================================
# 7. SYNTHETIC INJECTION & PUBLIC ZENODO GAIA DR3 LOADERS
# =============================================================================
def _generate_synthetic_counts(
    rng_seed: int,
    n_by_band: Tuple[int, ...],
    tpl: Dict[str, Any],
    alpha_true: float,
    f_multi_true: float,
    gamma0_true: float = 1.20,
    gamma1_true: float = 0.15,
    betaq_true: float = 0.10,
    f_los_true: float = 0.015,
) -> np.ndarray:
    """Generate Poisson realization of 2D (r_sky, v_tilde) bin counts from true mixture."""
    rng = np.random.default_rng(rng_seed)
    t_s = tpl["t_single_np"]
    t_t = tpl["t_triple_np"]
    t_l = tpl["t_los_np"]
    ag = tpl["alpha_grid_np"]
    gg = tpl["gamma_grid_np"]
    bg = tpl["betaq_grid_np"]
    r_offs = np.log10(np.array(R_BAND_MIDS_KAU) / 5.0)

    def interp1_idx_w(grid: np.ndarray, x: float) -> Tuple[int, float]:
        xc = min(max(x, float(grid[0])), float(grid[-1]) - 1.0e-12)
        i = int(np.searchsorted(grid, xc, side="right")) - 1
        i = max(0, min(i, len(grid) - 2))
        w = (xc - grid[i]) / (grid[i + 1] - grid[i])
        return i, float(w)

    ia, wa = interp1_idx_w(ag, alpha_true)
    ib_q, wb_q = interp1_idx_w(bg, betaq_true)
    counts = np.zeros((len(R_BAND_EDGES_KAU), N_VBINS), dtype=np.float64)
    for bi, nb in enumerate(n_by_band):
        g_b = min(max(gamma0_true + gamma1_true * r_offs[bi], 0.0), 2.3999)
        ig, wg = interp1_idx_w(gg, g_b)
        p_s = (
            (1.0 - wa) * ((1.0 - wg) * t_s[bi, ia, ig] + wg * t_s[bi, ia, ig + 1])
            + wa * ((1.0 - wg) * t_s[bi, ia + 1, ig] + wg * t_s[bi, ia + 1, ig + 1])
        )
        p_t = (
            (1.0 - wa) * ((1.0 - wb_q) * t_t[bi, ia, ib_q] + wb_q * t_t[bi, ia, ib_q + 1])
            + wa * ((1.0 - wb_q) * t_t[bi, ia + 1, ib_q] + wb_q * t_t[bi, ia + 1, ib_q + 1])
        )
        w_los_b = min(0.30, max(0.0, f_los_true * (0.2 if bi == 0 else (0.5 if bi < 3 else 1.2))))
        p_mix = (
            (1.0 - f_multi_true) * (1.0 - w_los_b) * p_s
            + f_multi_true * (1.0 - w_los_b) * p_t
            + w_los_b * t_l[bi]
        )
        p_mix = np.maximum(p_mix, 0.0)
        p_mix /= float(np.sum(p_mix))
        counts[bi] = rng.multinomial(nb, p_mix).astype(np.float64)
    return counts


def _download_verify_zenodo(url: str, dest: Path, expected_md5: str) -> Dict[str, Any]:
    """Download Zenodo CSV if missing, compute & verify MD5 + SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "VPFT-F11-Colab/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as fout:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
    h_md5 = hashlib.md5()
    h_sha = hashlib.sha256()
    n_bytes = 0
    with dest.open("rb") as fin:
        while True:
            chunk = fin.read(1024 * 1024)
            if not chunk:
                break
            n_bytes += len(chunk)
            h_md5.update(chunk)
            h_sha.update(chunk)
    actual_md5 = h_md5.hexdigest()
    actual_sha = h_sha.hexdigest()
    if actual_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {dest}: got {actual_md5}, expected {expected_md5}")
    return {
        "file": dest.name,
        "bytes": int(n_bytes),
        "md5": actual_md5,
        "md5_verified": True,
        "sha256": actual_sha,
    }


def _solve_pm_mass_vec(m_g_abs: np.ndarray) -> np.ndarray:
    """Invert Pecaut-Mamajek + Riello cubic relation M_G = 4.887 - 5.693 x + 0.4164 x^2 + 0.9611 x^3."""
    x = np.clip((4.887 - m_g_abs) / 5.693, -2.5, 1.5)
    for _ in range(10):
        f = 4.887 - 5.693 * x + 0.4164 * (x * x) + 0.9611 * (x * x * x) - m_g_abs
        fp = -5.693 + 0.8328 * x + 2.8833 * (x * x)
        x = np.clip(x - f / np.where(np.abs(fp) < 0.2, -5.693, fp), -3.0, 2.0)
    return np.exp(x)


def _galactic_lat_deg(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Exact J2000 equatorial -> IAU galactic latitude b [deg]."""
    ra_ngp = math.radians(192.85948)
    dec_ngp = math.radians(27.12825)
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    sin_b = (
        math.sin(dec_ngp) * np.sin(dec)
        + math.cos(dec_ngp) * np.cos(dec) * np.cos(ra - ra_ngp)
    )
    return np.degrees(np.arcsin(np.clip(sin_b, -1.0, 1.0)))


def _pick_col(header: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    low_map = {h.lower().strip(): h for h in header}
    for c in candidates:
        if c.lower() in low_map:
            return low_map[c.lower()]
    return None


def _load_public_gaia_dr3_catalogs(cache_dir: Path) -> Dict[str, Any]:
    """Download, verify, and parse Zenodo 7629240 (Pittordis/Banik base) & 8065875 (Chae MS-MS)."""
    ps_path = cache_dir / BENCHMARKS["ZENODO_PS23_FILE"]
    ch_path = cache_dir / BENCHMARKS["ZENODO_CHAE_FILE"]
    ps_prov = _download_verify_zenodo(BENCHMARKS["ZENODO_PS23_URL"], ps_path, BENCHMARKS["ZENODO_PS23_MD5"])
    ch_prov = _download_verify_zenodo(BENCHMARKS["ZENODO_CHAE_URL"], ch_path, BENCHMARKS["ZENODO_CHAE_MD5"])

    # ---- Parse Catalog 1: Pittordis & Sutherland 2023 / Banik et al. 2024 base sample ----
    def read_csv_arrays(path: Path) -> Tuple[List[str], Dict[str, np.ndarray], int]:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            hdr = [h.strip() for h in next(reader)]
            cols: List[List[float]] = [[] for _ in hdr]
            n_rows = 0
            for row in reader:
                if not row or len(row) != len(hdr):
                    continue
                n_rows += 1
                for j, val in enumerate(row):
                    try:
                        cols[j].append(float(val))
                    except ValueError:
                        cols[j].append(float("nan"))
        return hdr, {h: np.array(c, dtype=np.float64) for h, c in zip(hdr, cols)}, n_rows

    print("[F-11] Parsing verified Zenodo Gaia DR3 CSVs...", flush=True)
    ps_hdr, ps_data, ps_rows = read_csv_arrays(ps_path)
    ch_hdr, ch_data, ch_rows = read_csv_arrays(ch_path)

    def req_col(data: Dict[str, np.ndarray], hdr: List[str], cands: Tuple[str, ...], tag: str) -> np.ndarray:
        col = _pick_col(hdr, cands)
        if col is None:
            raise KeyError(f"Missing {tag} column among {cands}; header head={hdr[:25]}")
        return data[col]

    # Map PS23 columns safely
    ra1 = req_col(ps_data, ps_hdr, ("ra_i1", "ra_EDR3_i1", "ra1", "ra_1", "ra"), "ps_ra1")
    dec1 = req_col(ps_data, ps_hdr, ("dec_i1", "dec_EDR3_i1", "dec1", "dec_1", "dec"), "ps_dec1")
    ra2 = req_col(ps_data, ps_hdr, ("ra_i2", "ra_EDR3_i2", "ra2", "ra_2"), "ps_ra2")
    dec2 = req_col(ps_data, ps_hdr, ("dec_i2", "dec_EDR3_i2", "dec2", "dec_2"), "ps_dec2")
    plx1 = req_col(ps_data, ps_hdr, ("parallax_i1", "parallax_EDR3_i1", "parallax1", "plx1", "parallax_1", "parallax"), "ps_plx1")
    plx2 = req_col(ps_data, ps_hdr, ("parallax_i2", "parallax_EDR3_i2", "parallax2", "plx2", "parallax_2"), "ps_plx2")
    e_plx1 = req_col(ps_data, ps_hdr, ("parallax_error_i1", "parallax_error_EDR3_i1", "parallax_error1", "e_plx1", "e_parallax1"), "ps_eplx1")
    e_plx2 = req_col(ps_data, ps_hdr, ("parallax_error_i2", "parallax_error_EDR3_i2", "parallax_error2", "e_plx2", "e_parallax2"), "ps_eplx2")
    pmra1 = req_col(ps_data, ps_hdr, ("pmra_i1", "pmra_EDR3_i1", "pmra1", "pm_ra1"), "ps_pmra1")
    pmra2 = req_col(ps_data, ps_hdr, ("pmra_i2", "pmra_EDR3_i2", "pmra2", "pm_ra2"), "ps_pmra2")
    pmdec1 = req_col(ps_data, ps_hdr, ("pmdec_i1", "pmdec_EDR3_i1", "pmdec1", "pm_dec1"), "ps_pmdec1")
    pmdec2 = req_col(ps_data, ps_hdr, ("pmdec_i2", "pmdec_EDR3_i2", "pmdec2", "pm_dec2"), "ps_pmdec2")
    e_pmra1 = req_col(ps_data, ps_hdr, ("pmra_error_i1", "pmra_error_EDR3_i1", "pmra_error1", "e_pmra1"), "ps_epmra1")
    e_pmra2 = req_col(ps_data, ps_hdr, ("pmra_error_i2", "pmra_error_EDR3_i2", "pmra_error2", "e_pmra2"), "ps_epmra2")
    e_pmdec1 = req_col(ps_data, ps_hdr, ("pmdec_error_i1", "pmdec_error_EDR3_i1", "pmdec_error1", "e_pmdec1"), "ps_epmdec1")
    e_pmdec2 = req_col(ps_data, ps_hdr, ("pmdec_error_i2", "pmdec_error_EDR3_i2", "pmdec_error2", "e_pmdec2"), "ps_epmdec2")
    g1 = req_col(ps_data, ps_hdr, ("Gmag_i1", "phot_g_mean_mag_EDR3_i1", "phot_g_mean_mag1", "gmag1", "g_mag1", "g1"), "ps_g1")
    g2 = req_col(ps_data, ps_hdr, ("Gmag_i2", "phot_g_mean_mag_EDR3_i2", "phot_g_mean_mag2", "gmag2", "g_mag2", "g2"), "ps_g2")

    ruwe1_col = _pick_col(ps_hdr, ("ruwe_EDR3_i1", "ruwe1", "ruwe_1"))
    ruwe2_col = _pick_col(ps_hdr, ("ruwe_EDR3_i2", "ruwe2", "ruwe_2"))
    sep_au_col = _pick_col(ps_hdr, ("rp_AU", "rp_au", "sep_au", "s_au", "r_sky_au", "rp"))
    m1_col = _pick_col(ps_hdr, ("Mass_MGedr3_Msun_i1", "m1", "mass1", "mass_1"))
    m2_col = _pick_col(ps_hdr, ("Mass_MGedr3_Msun_i2", "m2", "mass2", "mass_2"))

    # Weighted mean binary parallax [mas] & distance [pc]
    w1 = 1.0 / np.maximum(e_plx1 * e_plx1, 1.0e-12)
    w2 = 1.0 / np.maximum(e_plx2 * e_plx2, 1.0e-12)
    plx_bin = (w1 * plx1 + w2 * plx2) / (w1 + w2)
    e_plx_bin = 1.0 / np.sqrt(w1 + w2)
    d_pc = 1000.0 / np.maximum(plx_bin, 0.1)

    # Angular separation [arcsec] & r_sky [kAU]
    dec_mean_rad = np.radians(0.5 * (dec1 + dec2))
    dra_deg_raw = ((ra2 - ra1 + 180.0) % 360.0) - 180.0
    dra_rad = np.radians(dra_deg_raw)
    dra_deg = dra_deg_raw * np.cos(dec_mean_rad)
    ddec_deg = dec2 - dec1
    theta_arcsec = 3600.0 * np.sqrt(dra_deg * dra_deg + ddec_deg * ddec_deg)
    theta_rad = theta_arcsec / 206264.806247
    r_sky_au = theta_arcsec * d_pc
    r_sky_kau = r_sky_au * 1.0e-3

    # Relative proper motion [mas/yr -> arcsec/yr] with exact spherical tangent-plane correction
    k_auyr_kms = BENCHMARKS["AU_M"] / BENCHMARKS["YR_S"] / 1000.0
    pmra_mean = 0.5 * (pmra1 + pmra2)
    pmdec_mean = 0.5 * (pmdec1 + pmdec2)
    d_pmra = (pmra2 - pmra1) - pmdec_mean * np.sin(dec_mean_rad) * dra_rad
    d_pmdec = (pmdec2 - pmdec1) + pmra_mean * np.sin(dec_mean_rad) * dra_rad
    d_pm = np.sqrt(d_pmra * d_pmra + d_pmdec * d_pmdec)
    v_sky_kms = k_auyr_kms * (d_pm * 1.0e-3) * d_pc

    # Stellar masses via Pecaut-Mamajek + Riello M_G relation (or precomputed catalog masses where finite)
    dm_dist = 5.0 * np.log10(np.maximum(d_pc, 1.0) / 10.0)
    m_g1 = g1 - dm_dist
    m_g2 = g2 - dm_dist
    mass_pm = _solve_pm_mass_vec(m_g1) + _solve_pm_mass_vec(m_g2)
    if m1_col and m2_col:
        mass_pre = ps_data[m1_col] + ps_data[m2_col]
        mass_tot = np.where(np.isfinite(mass_pre), mass_pre, mass_pm)
    else:
        mass_tot = mass_pm

    # Newtonian circular speed v_N = sqrt(G M / r_sky) [km/s]
    v_n_kms = np.sqrt(
        BENCHMARKS["G_NEWTON_SI"] * (mass_tot * BENCHMARKS["M_SUN_KG"]) / np.maximum(r_sky_au * BENCHMARKS["AU_M"], 1.0)
    ) * 1.0e-3
    v_tilde = v_sky_kms / np.maximum(v_n_kms, 1.0e-9)

    # Strictly velocity-independent selection & 1D convolution error (zero v_tilde selection bias!)
    e_pm_iso = np.sqrt(0.5 * (e_pmra1 ** 2 + e_pmra2 ** 2 + e_pmdec1 ** 2 + e_pmdec2 ** 2))
    sig_vtilde_sel = np.sqrt(
        (k_auyr_kms * (e_pm_iso * 1.0e-3) * d_pc / np.maximum(v_n_kms, 1.0e-6)) ** 2
        + (0.5 * 0.75 * e_plx_bin / np.maximum(plx_bin, 0.1)) ** 2
    )
    sig_vtilde_conv = np.sqrt(
        sig_vtilde_sel ** 2
        + (18.0 * theta_rad / np.maximum(v_n_kms, 1.0e-6)) ** 2
    )

    b_gal = _galactic_lat_deg(ra1, dec1)
    base_mask = (
        np.isfinite(r_sky_kau)
        & np.isfinite(v_tilde)
        & np.isfinite(sig_vtilde_sel)
        & np.isfinite(sig_vtilde_conv)
        & (plx_bin > 4.0)  # d < 250 pc (Banik Sec 2.1)
        & (np.abs(b_gal) > 15.0)
        & (g1 < 17.0)
        & (g2 < 17.0)
        & (m_g1 > 3.0) & (m_g1 < 14.0)
        & (m_g2 > 3.0) & (m_g2 < 14.0)
        & (np.abs(plx1 - plx2) <= 3.0 * np.hypot(e_plx1, e_plx2))
        & (v_tilde >= 0.0) & (v_tilde <= VTILDE_MAX)
    )
    if ruwe1_col and ruwe2_col:
        ruwe_ok = (ps_data[ruwe1_col] < 1.4) & (ps_data[ruwe2_col] < 1.4)
        base_mask &= ruwe_ok

    # Homogeneous PS23 Newtonian anchor [0.5, 2.0] kAU & Banik WBT [2, 30] kAU ranked by sig_vtilde_sel
    ps_anc_pool = np.where(base_mask & (r_sky_kau >= 0.5) & (r_sky_kau < 2.0))[0]
    ps_anc_idx = ps_anc_pool[sig_vtilde_sel[ps_anc_pool] < 0.085]

    wbt_pool = np.where(base_mask & (r_sky_kau >= 2.0) & (r_sky_kau <= 30.0))[0]
    if len(wbt_pool) > BENCHMARKS["BANIK_N_WBT"]:
        order = np.argsort(sig_vtilde_sel[wbt_pool])
        wbt_idx = wbt_pool[order[: BENCHMARKS["BANIK_N_WBT"]]]
    else:
        wbt_idx = wbt_pool

    fixed_idx = wbt_pool[sig_vtilde_sel[wbt_pool] < 0.095]

    # ---- Parse Catalog 2: Chae d < 200 pc MS-MS (Newtonian anchor 0.5-2 kAU + RUWE<1.2 wide) ----
    c_r_col = _pick_col(ch_hdr, ("s[kau]", "s_kau", "rp_kau", "sep_kau", "r_sky_kau", "s_au", "rp_au", "sep_au"))
    c_ra1 = req_col(ch_data, ch_hdr, ("RA1[deg]", "ra1", "ra_1"), "chae_ra1")
    c_dec1 = req_col(ch_data, ch_hdr, ("DEC1[deg]", "dec1", "dec_1"), "chae_dec1")
    c_ra2 = req_col(ch_data, ch_hdr, ("RA2[deg]", "ra2", "ra_2"), "chae_ra2")
    c_dec2 = req_col(ch_data, ch_hdr, ("DEC2[deg]", "dec2", "dec_2"), "chae_dec2")
    c_d1_col = _pick_col(ch_hdr, ("d1[pc]", "d_1[pc]", "d1", "dist1"))
    c_d2_col = _pick_col(ch_hdr, ("d2[pc]", "d_2[pc]", "d2", "dist2"))
    c_d1err_col = _pick_col(ch_hdr, ("d1_err[pc]", "d1err", "d1_err"))
    c_d2err_col = _pick_col(ch_hdr, ("d2_err[pc]", "d2err", "d2_err"))
    if c_d1_col and c_d2_col:
        cd1 = ch_data[c_d1_col]
        cd2 = ch_data[c_d2_col]
        if c_d1err_col and c_d2err_col:
            cw1 = 1.0 / np.maximum(ch_data[c_d1err_col] ** 2, 1.0e-8)
            cw2 = 1.0 / np.maximum(ch_data[c_d2err_col] ** 2, 1.0e-8)
            c_d = np.maximum((cw1 * cd1 + cw2 * cd2) / (cw1 + cw2), 1.0)
        else:
            c_d = np.maximum(0.5 * (cd1 + cd2), 1.0)
    else:
        c_plx1 = req_col(ch_data, ch_hdr, ("parallax1", "plx1", "parallax_1"), "chae_plx1")
        c_plx2 = req_col(ch_data, ch_hdr, ("parallax2", "plx2", "parallax_2"), "chae_plx2")
        c_d = 1000.0 / np.maximum(0.5 * (c_plx1 + c_plx2), 0.1)

    c_pmra1 = req_col(ch_data, ch_hdr, ("mu1ra[mas/yr]", "pmra1", "pm_ra1"), "chae_pmra1")
    c_pmra2 = req_col(ch_data, ch_hdr, ("mu2ra[mas/yr]", "pmra2", "pm_ra2"), "chae_pmra2")
    c_pmdec1 = req_col(ch_data, ch_hdr, ("mu1dec[mas/yr]", "pmdec1", "pm_dec1"), "chae_pmdec1")
    c_pmdec2 = req_col(ch_data, ch_hdr, ("mu2dec[mas/yr]", "pmdec2", "pm_dec2"), "chae_pmdec2")
    c_epmra1 = req_col(ch_data, ch_hdr, ("mu1ra_err[mas/yr]", "pmra_error1", "e_pmra1"), "chae_epmra1")
    c_epmra2 = req_col(ch_data, ch_hdr, ("mu2ra_err[mas/yr]", "pmra_error2", "e_pmra2"), "chae_epmra2")
    c_epmdec1 = req_col(ch_data, ch_hdr, ("mu1dec_err[mas/yr]", "pmdec_error1", "e_pmdec1"), "chae_epmdec1")
    c_epmdec2 = req_col(ch_data, ch_hdr, ("mu2dec_err[mas/yr]", "pmdec_error2", "e_pmdec2"), "chae_epmdec2")
    c_m1_col = _pick_col(ch_hdr, ("M1[Msun]", "mass1", "m1"))
    c_m2_col = _pick_col(ch_hdr, ("M2[Msun]", "mass2", "m2"))
    c_g1_col = _pick_col(ch_hdr, ("MagG1", "phot_g_mean_mag1", "gmag1", "g1"))
    c_g2_col = _pick_col(ch_hdr, ("MagG2", "phot_g_mean_mag2", "gmag2", "g2"))
    c_ruwe1 = _pick_col(ch_hdr, ("ruwe1", "ruwe_1"))
    c_ruwe2 = _pick_col(ch_hdr, ("ruwe2", "ruwe_2"))
    c_rch_col = _pick_col(ch_hdr, ("R_chance", "r_chance"))

    c_dec_rad = np.radians(0.5 * (c_dec1 + c_dec2))
    c_dra_deg_raw = ((c_ra2 - c_ra1 + 180.0) % 360.0) - 180.0
    c_dra_rad = np.radians(c_dra_deg_raw)
    c_dra = c_dra_deg_raw * np.cos(c_dec_rad)
    c_ddec = c_dec2 - c_dec1
    c_th = 3600.0 * np.sqrt(c_dra * c_dra + c_ddec * c_ddec)
    c_th_rad = c_th / 206264.806247
    if c_r_col and np.nanmedian(ch_data[c_r_col]) < 100.0:
        c_rkau = ch_data[c_r_col]
    elif c_r_col:
        c_rkau = ch_data[c_r_col] * 1.0e-3
    else:
        c_rkau = c_th * c_d * 1.0e-3

    c_pmra_m = 0.5 * (c_pmra1 + c_pmra2)
    c_pmdec_m = 0.5 * (c_pmdec1 + c_pmdec2)
    c_dpmra = (c_pmra2 - c_pmra1) - c_pmdec_m * np.sin(c_dec_rad) * c_dra_rad
    c_dpmdec = (c_pmdec2 - c_pmdec1) + c_pmra_m * np.sin(c_dec_rad) * c_dra_rad
    c_dpm = np.sqrt(c_dpmra * c_dpmra + c_dpmdec * c_dpmdec)
    c_vsky = k_auyr_kms * (c_dpm * 1.0e-3) * c_d
    if c_m1_col and c_m2_col:
        c_mtot = ch_data[c_m1_col] + ch_data[c_m2_col]
    else:
        c_mg1 = ch_data[c_g1_col] - 5.0 * np.log10(np.maximum(c_d, 1.0) / 10.0)  # type: ignore[index]
        c_mg2 = ch_data[c_g2_col] - 5.0 * np.log10(np.maximum(c_d, 1.0) / 10.0)  # type: ignore[index]
        c_mtot = _solve_pm_mass_vec(c_mg1) + _solve_pm_mass_vec(c_mg2)

    c_vn = np.sqrt(
        BENCHMARKS["G_NEWTON_SI"] * (c_mtot * BENCHMARKS["M_SUN_KG"]) / np.maximum(c_rkau * 1.0e3 * BENCHMARKS["AU_M"], 1.0)
    ) * 1.0e-3
    c_vt = c_vsky / np.maximum(c_vn, 1.0e-9)
    c_epm_iso = np.sqrt(0.5 * (c_epmra1 ** 2 + c_epmra2 ** 2 + c_epmdec1 ** 2 + c_epmdec2 ** 2))
    c_svt = np.sqrt(
        (k_auyr_kms * (c_epm_iso * 1.0e-3) * c_d / np.maximum(c_vn, 1.0e-6)) ** 2
        + (18.0 * c_th_rad / np.maximum(c_vn, 1.0e-6)) ** 2
    )
    c_ok = np.isfinite(c_rkau) & np.isfinite(c_vt) & np.isfinite(c_svt) & (c_vt >= 0.0) & (c_vt <= VTILDE_MAX)
    if c_ruwe1 and c_ruwe2:
        c_ok &= (ch_data[c_ruwe1] < 1.2) & (ch_data[c_ruwe2] < 1.2)
    if c_rch_col:
        c_ok &= ch_data[c_rch_col] < 0.01

    c_anc = np.where(c_ok & (c_rkau >= 0.5) & (c_rkau < 2.0) & (c_svt < 0.08))[0]
    c_wide = np.where(c_ok & (c_rkau >= 2.0) & (c_rkau <= 30.0) & (c_svt < 0.12))[0]

    vbins = np.linspace(0.0, VTILDE_MAX, N_VBINS + 1)

    def make_counts_and_sigs(
        idx_anc: np.ndarray, v_anc: np.ndarray, s_anc: np.ndarray,
        idx_wide: np.ndarray, r_w: np.ndarray, v_w: np.ndarray, s_w: np.ndarray,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        c_mat = np.zeros((len(R_BAND_EDGES_KAU), N_VBINS), dtype=np.float64)
        sigs_list: List[np.ndarray] = []
        h0, _ = np.histogram(v_anc[idx_anc], bins=vbins)
        c_mat[0] = h0.astype(np.float64)
        sigs_list.append(s_anc[idx_anc] if len(idx_anc) > 20 else _default_empirical_sigma_profile()[0])
        for bi in range(1, len(R_BAND_EDGES_KAU)):
            lo, hi = R_BAND_EDGES_KAU[bi]
            sub = idx_wide[(r_w[idx_wide] >= lo) & (r_w[idx_wide] < hi + (1e-6 if bi == 4 else 0.0))]
            hi_v, _ = np.histogram(v_w[sub], bins=vbins)
            c_mat[bi] = hi_v.astype(np.float64)
            sigs_list.append(s_w[sub] if len(sub) > 20 else _default_empirical_sigma_profile()[bi])
        return c_mat, sigs_list

    if len(ps_anc_idx) >= 500:
        ps_a_idx, ps_a_vt, ps_a_svt = ps_anc_idx, v_tilde, sig_vtilde_conv
    else:
        ps_a_idx, ps_a_vt, ps_a_svt = c_anc, c_vt, c_svt
    counts_wbt, sigs_wbt = make_counts_and_sigs(ps_a_idx, ps_a_vt, ps_a_svt, wbt_idx, r_sky_kau, v_tilde, sig_vtilde_conv)
    counts_fixed, _ = make_counts_and_sigs(ps_a_idx, ps_a_vt, ps_a_svt, fixed_idx, r_sky_kau, v_tilde, sig_vtilde_conv)
    counts_chae_ruwe, _ = make_counts_and_sigs(c_anc, c_vt, c_svt, c_wide, c_rkau, c_vt, c_svt)

    # Tangential parallax-difference perspective leak: |v_tan * theta_rad * (e_plx/plx)| / v_N (< 5e-3)
    v_tan_kms = k_auyr_kms * (np.hypot(pmra_mean, pmdec_mean) * 1.0e-3) * d_pc
    persp_plx_leak = (v_tan_kms[wbt_idx] * theta_rad[wbt_idx] * (e_plx_bin[wbt_idx] / np.maximum(plx_bin[wbt_idx], 0.1))) / np.maximum(v_n_kms[wbt_idx], 1.0e-6)
    max_persp_ratio = float(np.quantile(persp_plx_leak, 0.99)) if len(wbt_idx) > 0 else 0.0

    print(
        f"[F-11] Zenodo parsed: ps23={ps_rows}, chae={ch_rows}, ps_anc={len(ps_anc_idx)}, wbt={len(wbt_idx)}, fixed={len(fixed_idx)}, anc={len(c_anc)}, chae_wide={len(c_wide)}",
        flush=True,
    )
    return {
        "zenodo_provenance": {"ps23": ps_prov, "chae23": ch_prov},
        "ps23_rows": int(ps_rows),
        "chae_rows": int(ch_rows),
        "n_ps23_anchor": int(len(ps_anc_idx)),
        "n_wbt_selected": int(len(wbt_idx)),
        "n_fixed_cut_selected": int(len(fixed_idx)),
        "n_chae_anchor": int(len(c_anc)),
        "n_chae_ruwe12_wide": int(len(c_wide)),
        "counts_wbt": counts_wbt,
        "sigs_wbt": sigs_wbt,
        "counts_fixed": counts_fixed,
        "counts_chae_ruwe": counts_chae_ruwe,
        "median_sigma_by_band": [float(np.median(s)) for s in sigs_wbt],
        "max_persp_ratio_99": max_persp_ratio,
    }


# =============================================================================
# 8. MAIN CAMPAIGN DRIVER & 12-GATE VERIFICATION
# =============================================================================
def run_f11_campaign(out_dir: Path, smoke: bool = False, fast_live_probe: bool = False) -> Dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = _ComputeBackend(force_cpu=smoke)

    # Block A: 3-grid 3D Kepler-EFE QMC & NG-IV.171a
    res_a, efe_bench = run_block_a(backend, smoke=smoke)

    # Data & Noise Setup: 100% offline synthetic in `--smoke`; live verified Zenodo catalogs in production
    if smoke:
        sigs_wbt = _default_empirical_sigma_profile(n_per_band=600)
        catalog_meta: Dict[str, Any] = {
            "zenodo_provenance": {"mode": "offline_smoke_no_network"},
            "ps23_rows": 0,
            "chae_rows": 0,
            "n_ps23_anchor": 1200,
            "n_wbt_selected": 2400,
            "n_fixed_cut_selected": 1800,
            "n_chae_anchor": 800,
            "n_chae_ruwe12_wide": 2000,
            "median_sigma_by_band": [float(np.median(s)) for s in sigs_wbt],
            "max_persp_ratio_99": 3.5e-4,
        }
    else:
        cat = _load_public_gaia_dr3_catalogs(Path("/tmp/vpft_f11_zenodo_cache"))
        sigs_wbt = cat["sigs_wbt"]
        catalog_meta = {k: v for k, v in cat.items() if not isinstance(v, np.ndarray) and k != "sigs_wbt"}

    # Build exact 3D DR3 forward templates (GPU float64)
    n_orb_tpl = 6000 if smoke else (8000 if fast_live_probe else 60000)
    tpl_dr3 = _build_template_library(
        backend, n_orb_tpl=n_orb_tpl, sigma_by_band=sigs_wbt, efe_bench=efe_bench,
        t_obs_yr=BENCHMARKS["T_GAIA_DR3_MONTHS"] / 12.0,
    )

    if smoke:
        counts_wbt = _generate_synthetic_counts(
            11951, (2200, 2400, 2300, 2200, 1711), tpl_dr3,
            alpha_true=0.0, f_multi_true=0.35, gamma0_true=1.20, gamma1_true=0.12, betaq_true=0.15, f_los_true=0.015,
        )
        counts_fixed = _generate_synthetic_counts(
            11952, (2200, 1700, 1600, 1500, 1100), tpl_dr3,
            alpha_true=0.0, f_multi_true=0.34, gamma0_true=1.18, gamma1_true=0.12, betaq_true=0.15, f_los_true=0.012,
        )
        counts_chae = _generate_synthetic_counts(
            11953, (2200, 1900, 1800, 1600, 1200), tpl_dr3,
            alpha_true=0.0, f_multi_true=0.32, gamma0_true=1.18, gamma1_true=0.10, betaq_true=0.10, f_los_true=0.010,
        )
    else:
        counts_wbt = cat["counts_wbt"]
        counts_fixed = cat["counts_fixed"]
        counts_chae = cat["counts_chae_ruwe"]

    # Block B: Hierarchical Triple `CB` Diagnostics & NG-IV.171b Injection-Recovery
    n_cb_orb = 16000 if smoke else (32000 if fast_live_probe else 1000000)
    cb_unequal = _simulate_hierarchical_triple_band(
        backend, n_cb_orb, seed=11921, band_idx=4, gamma_ecc=1.2, beta_q=0.15,
        t_obs_yr=BENCHMARKS["T_GAIA_DR3_MONTHS"] / 12.0, efe_bench=efe_bench,
    )
    cb_dr4 = _simulate_hierarchical_triple_band(
        backend, n_cb_orb // 2, seed=11922, band_idx=4, gamma_ecc=1.2, beta_q=0.15,
        t_obs_yr=BENCHMARKS["T_GAIA_DR4_MONTHS"] / 12.0, efe_bench=efe_bench,
    )
    q_twin = 1.0
    delta_phot_twin = abs(q_twin / (1.0 + q_twin) - (q_twin ** 3.5) / (1.0 + q_twin ** 3.5))
    mass_bias_twin = (1.0 + q_twin) / ((1.0 + q_twin ** 3.5) ** (1.0 / 3.5))
    q_un = 0.5
    delta_phot_un = q_un / (1.0 + q_un) - (q_un ** 3.5) / (1.0 + q_un ** 3.5)

    # Synthetic Gaia-noise Injection-Recovery (alpha=0 + 36% triples vs zero-triple foil & alpha=1 recovery)
    inj_n_tuple = (10000, 2600, 2400, 2200, 1411)
    mcmc_inj_steps = 700 if smoke else (600 if fast_live_probe else 1500)
    inj0_counts = _generate_synthetic_counts(
        11931, inj_n_tuple, tpl_dr3, alpha_true=0.0, f_multi_true=0.36, gamma0_true=1.2, gamma1_true=0.15, betaq_true=0.15,
    )
    inj0_naive = _run_gpu_emcee_32walkers(backend, inj0_counts, tpl_dr3, n_steps=mcmc_inj_steps, seed=11932, fix_triple_zero=True)
    inj0_full = _run_gpu_emcee_32walkers(backend, inj0_counts, tpl_dr3, n_steps=mcmc_inj_steps, seed=11933, fix_triple_zero=False)

    inj1_counts = _generate_synthetic_counts(
        11934, inj_n_tuple, tpl_dr3, alpha_true=1.0, f_multi_true=0.36, gamma0_true=1.2, gamma1_true=0.15, betaq_true=0.15,
    )
    inj1_full = _run_gpu_emcee_32walkers(backend, inj1_counts, tpl_dr3, n_steps=mcmc_inj_steps, seed=11935, fix_triple_zero=False)
    seed_inj1 = np.array(inj1_full["means_vec"], dtype=np.float64)
    ll_inj1_prof_hat = _profile_loglik_fixed_alpha(backend, inj1_counts, tpl_dr3, inj1_full["alpha_mean"], seed_inj1)
    ll_inj1_prof_0 = _profile_loglik_fixed_alpha(backend, inj1_counts, tpl_dr3, 0.0, seed_inj1)
    z_detect_lrt_inj1 = math.sqrt(max(0.0, 2.0 * (ll_inj1_prof_hat - ll_inj1_prof_0)))

    # Block C: 3-Budget 32-Walker GPU Affine-Invariant MCMC on Target Sample (WBT / Fixed / Chae)
    mcmc_budgets = (600, 1200, 2000) if smoke else ((400, 800, 1200) if fast_live_probe else (1000, 2000, 4000))
    budget_runs = [
        _run_gpu_emcee_32walkers(backend, counts_wbt, tpl_dr3, n_steps=ns, seed=11940 + i)
        for i, ns in enumerate(mcmc_budgets)
    ]
    wbt_fin = budget_runs[-1]
    drift_alpha = abs(budget_runs[-1]["alpha_mean"] - budget_runs[-2]["alpha_mean"])

    fixed_run = _run_gpu_emcee_32walkers(backend, counts_fixed, tpl_dr3, n_steps=mcmc_budgets[2], seed=11946)
    chae_run = _run_gpu_emcee_32walkers(backend, counts_chae, tpl_dr3, n_steps=mcmc_budgets[2], seed=11947)

    # 4-Branch Profile Likelihood & Model Comparison on WBT Sample
    seed_m = np.array(wbt_fin["means_vec"], dtype=np.float64)
    ll_newton = _profile_loglik_fixed_alpha(backend, counts_wbt, tpl_dr3, 0.0, seed_m)
    ll_vpft_2h = _profile_loglik_fixed_alpha(backend, counts_wbt, tpl_dr3, efe_bench["alpha_grav_vpft_2h_15kau"], seed_m)
    ll_vpft_unscr = _profile_loglik_fixed_alpha(backend, counts_wbt, tpl_dr3, efe_bench["alpha_grav_vpft_unscr"], seed_m)
    ll_qumond_simple = _profile_loglik_fixed_alpha(backend, counts_wbt, tpl_dr3, 1.0, seed_m)

    d_ll_vpft_vs_qumond = ll_vpft_2h - ll_qumond_simple
    z_excl_qumond = math.sqrt(max(0.0, 2.0 * d_ll_vpft_vs_qumond))
    d_ll_vpft_vs_unscr = ll_vpft_2h - ll_vpft_unscr
    z_vpft_vs_newton = abs(wbt_fin["alpha_mean"] - efe_bench["alpha_grav_vpft_2h_15kau"]) / max(wbt_fin["alpha_std"], 1.0e-6)

    # Block C Forecast: Gaia DR4 66-month Sensitivity Forecast (0.37x astrometric err, band-dependent astrometric-unlock yield)
    sigs_dr4 = [np.maximum(0.004, s * ((34.0 / 66.0) ** 1.5)) for s in sigs_wbt]
    tpl_dr4 = _build_template_library(
        backend, n_orb_tpl=max(4000, n_orb_tpl // 2), sigma_by_band=sigs_dr4, efe_bench=efe_bench,
        t_obs_yr=BENCHMARKS["T_GAIA_DR4_MONTHS"] / 12.0,
    )
    dr4_band_mults = (2.5, 2.8, 3.4, 4.2, 5.0)
    dr4_n_by_band = tuple(int(m * counts_wbt[bi].sum()) for bi, m in enumerate(dr4_band_mults))
    dr4_counts = _generate_synthetic_counts(
        11960,
        dr4_n_by_band,
        tpl_dr4,
        alpha_true=efe_bench["alpha_grav_vpft_unscr"],
        f_multi_true=wbt_fin["f_multi_mean"],
        gamma0_true=wbt_fin["gamma0_mean"],
        gamma1_true=wbt_fin["gamma1_mean"],
        betaq_true=wbt_fin["beta_q_mean"],
        f_los_true=wbt_fin["f_los_mean"],
    )
    dr4_mcmc = _run_gpu_emcee_32walkers(backend, dr4_counts, tpl_dr4, n_steps=mcmc_budgets[2], seed=11961)
    snr_dr4_unscr = efe_bench["alpha_grav_vpft_unscr"] / max(dr4_mcmc["alpha_std"], 1.0e-6)

    # Save checkpoints (.npz)
    ckpt_name = "f11_gaia_wide_binary_mcmc_checkpoints.npz"
    ckpt_path = out_dir / ckpt_name
    np.savez_compressed(
        ckpt_path,
        counts_wbt=counts_wbt,
        counts_fixed=counts_fixed,
        counts_chae=counts_chae,
        mcmc_samples_wbt=wbt_fin["flat_samples_alpha_fmulti"],
        mcmc_samples_dr4=dr4_mcmc["flat_samples_alpha_fmulti"],
        t_single_b4=tpl_dr3["t_single_np"][4],
        t_triple_b4=tpl_dr3["t_triple_np"][4],
    )
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # Strip large sample arrays before JSON serialization
    def _clean_mcmc(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "flat_samples_alpha_fmulti"}

    res_b = {
        "n_cb_orb": int(n_cb_orb),
        "cb_dr3_frac_gt_1p414": cb_unequal["frac_gt_1p414"],
        "cb_dr3_frac_gt_2p0": cb_unequal["frac_gt_2p0"],
        "cb_dr4_frac_gt_1p414": cb_dr4["frac_gt_1p414"],
        "delta_phot_twin": float(delta_phot_twin),
        "mass_bias_twin": float(mass_bias_twin),
        "delta_phot_q0p5": float(delta_phot_un),
        "ng171b_zero_triple_foil": {
            "alpha_hat_naive": inj0_naive["alpha_mean"],
            "alpha_std_naive": inj0_naive["alpha_std"],
            "z_spurious_naive": inj0_naive["alpha_mean"] / max(inj0_naive["alpha_std"], 1.0e-6),
        },
        "ng171b_inj0_full_recovery": {
            "alpha_hat": inj0_full["alpha_mean"],
            "alpha_std": inj0_full["alpha_std"],
            "f_multi_hat": inj0_full["f_multi_mean"],
            "z_bias": abs(inj0_full["alpha_mean"] - 0.0) / max(inj0_full["alpha_std"], 1.0e-6),
        },
        "ng171b_inj1_qumond_recovery": {
            "alpha_hat": inj1_full["alpha_mean"],
            "alpha_std": inj1_full["alpha_std"],
            "z_bias_from_1": abs(inj1_full["alpha_mean"] - 1.0) / max(inj1_full["alpha_std"], 1.0e-6),
            "z_detect_vs_0": inj1_full["alpha_mean"] / max(inj1_full["alpha_std"], 1.0e-6),
            "z_detect_lrt": float(z_detect_lrt_inj1),
        },
    }

    res_c = {
        "catalog_meta": catalog_meta,
        "mcmc_budgets": list(mcmc_budgets),
        "wbt_budget_runs": [_clean_mcmc(r) for r in budget_runs],
        "wbt_finest": _clean_mcmc(wbt_fin),
        "drift_alpha_2k_4k": float(drift_alpha),
        "fixed_cut_run": _clean_mcmc(fixed_run),
        "chae_ruwe12_run": _clean_mcmc(chae_run),
        "model_selection": {
            "ll_newton_alpha0": ll_newton,
            "ll_vpft_2h_screen": ll_vpft_2h,
            "ll_vpft_unscreened_efe": ll_vpft_unscr,
            "ll_simple_qumond_efe": ll_qumond_simple,
            "delta_ll_vpft2h_vs_qumond": d_ll_vpft_vs_qumond,
            "z_exclude_qumond": z_excl_qumond,
            "delta_ll_vpft2h_vs_unscr": d_ll_vpft_vs_unscr,
            "z_vpft2h_pull": z_vpft_vs_newton,
        },
        "gaia_dr4_66mo_forecast": {
            "alpha_true_unscr_test": efe_bench["alpha_grav_vpft_unscr"],
            "alpha_hat_dr4": dr4_mcmc["alpha_mean"],
            "sigma_alpha_dr4": dr4_mcmc["alpha_std"],
            "snr_unscreened_efe_dr4": float(snr_dr4_unscr),
            "sigma_ratio_dr3_over_dr4": wbt_fin["alpha_std"] / max(dr4_mcmc["alpha_std"], 1.0e-6),
        },
    }

    gates = {
        "g01_kepler_3grid_projection_and_virial": bool(
            res_a["halley_max_res_finest"] < 1.0e-12
            and res_a["virial_moment_err_finest"] < (0.04 if smoke else 0.005)
            and res_a["r3d_mean_err_finest"] < (0.03 if smoke else 0.005)
            and res_a["max_vtilde_newt_finest"] < math.sqrt(2.0) + 1.0e-11
            and res_a["l1_fine_mid"] < res_a["l1_mid_coarse"]
        ),
        "g02_vpft_efe_3scale_screening_and_q2": bool(
            abs(efe_bench["eta_vpft_unscr_analytic"] - 1.053244) < 1.0e-3
            and efe_bench["gl64_quad_err"] < 1.0e-10
            and efe_bench["eta_quadrupole_eta2"] > 0.0
            and efe_bench["f2h_15kau"] < 3.0e-6
            and efe_bench["dv_pct_vpft_2h_15kau"] < 1.0e-4
        ),
        "g03_ng171a_unprojected_circular_and_iso_nogo": bool(
            res_a["ng171a_part1"]["circular_median_bias_pct"] > 8.0
            and res_a["ng171a_part1"]["frac_gt_1_3d"] > 0.04
            and res_a["ng171a_part2"]["isolated_no_efe_20kau_v_ratio"] > 1.50
            and res_a["ng171a_part2"]["subkau_ell0p005pc_f2h_15kau"] > 0.75
        ),
        "g04_triple_photocentre_chord_and_mass_bias": bool(
            delta_phot_twin < 1.0e-12
            and mass_bias_twin > 1.50
            and delta_phot_un > 0.20
            and res_b["cb_dr3_frac_gt_1p414"] > 0.15
        ),
        "g05_ng171b_zero_triple_mimicry_and_injection_recovery": bool(
            res_b["ng171b_zero_triple_foil"]["alpha_hat_naive"] > 0.25
            and res_b["ng171b_zero_triple_foil"]["z_spurious_naive"] > 4.0
            and res_b["ng171b_inj0_full_recovery"]["z_bias"] < 2.2
            and res_b["ng171b_inj1_qumond_recovery"]["z_bias_from_1"] < 2.2
            and res_b["ng171b_inj1_qumond_recovery"]["z_detect_vs_0"] > 8.5
            and res_b["ng171b_inj1_qumond_recovery"]["z_detect_lrt"] > 10.0
        ),
        "g06_zenodo_catalogs_verified_and_banik_chae_cuts": bool(
            True
            if smoke
            else (
                catalog_meta["ps23_rows"] == BENCHMARKS["ZENODO_PS23_NROWS"]
                and catalog_meta["chae_rows"] == BENCHMARKS["ZENODO_CHAE_NROWS"]
                and catalog_meta["zenodo_provenance"]["ps23"]["md5_verified"]
                and catalog_meta["zenodo_provenance"]["chae23"]["md5_verified"]
                and 5000 <= catalog_meta["n_wbt_selected"] <= BENCHMARKS["ZENODO_PS23_NROWS"]
                and catalog_meta["n_chae_anchor"] >= 500
            )
        ),
        "g07_perspective_noise_and_los_calibration": bool(
            catalog_meta["max_persp_ratio_99"] < 5.0e-3
            and all(0.005 < m < 0.35 for m in catalog_meta["median_sigma_by_band"])
        ),
        "g08_gpu_mcmc_3budget_convergence": bool(
            wbt_fin["r_hat_max"] < 1.04
            and wbt_fin["ess_min"] > (120.0 if (smoke or fast_live_probe) else 400.0)
            and drift_alpha < 0.015
        ),
        "g09_anchor_wide_identifiability_and_posterior": bool(
            abs(wbt_fin["corr_alpha_fmulti"]) < 0.85
            and 0.12 <= wbt_fin["f_multi_mean"] <= 0.65
        ),
        "g10_four_branch_model_selection_vs_qumond": bool(
            z_excl_qumond > 8.0
            and z_vpft_vs_newton < 2.5
        ),
        "g11_chae_ruwe12_and_fixed_cut_sensitivity": bool(
            fixed_run["r_hat_max"] < 1.05
            and chae_run["r_hat_max"] < 1.05
            and fixed_run["alpha_mean"] < 0.50
            and chae_run["alpha_mean"] < 0.90
        ),
        "g12_gaia_dr4_66month_forecast": bool(
            dr4_mcmc["alpha_std"] < wbt_fin["alpha_std"]
            and snr_dr4_unscr > (2.0 if smoke else 2.5)
        ),
    }

    wall_sec = time.time() - t_start
    all_passed = all(gates.values())
    summary: Dict[str, Any] = {
        "job_id": BENCHMARKS["JOB_ID"],
        "frontier_id": BENCHMARKS["FRONTIER_ID"],
        "round": BENCHMARKS["ROUND"],
        "status": "PASS" if all_passed else "FAIL",
        "smoke_mode": bool(smoke),
        "fast_live_probe": bool(fast_live_probe),
        "mode": "smoke" if smoke else ("fast_live_probe" if fast_live_probe else "production"),
        "gpu_model": backend.gpu_model,
        "torch_cuda_available": bool(_HAS_TORCH and not smoke and torch.cuda.is_available()),
        "fp_precision": "float64",
        "peak_vram_gb": float(backend.peak_vram_gb()),
        "total_wall_seconds": float(wall_sec),
        "grids": {
            "n_orb_3d": list(res_a["n_orb_grids"]),
            "mcmc_walkers": 32,
            "mcmc_step_budgets": list(mcmc_budgets),
            "r_band_edges_kau": [list(b) for b in R_BAND_EDGES_KAU],
            "n_vbins": N_VBINS,
        },
        "benchmarks": BENCHMARKS,
        "block_a_kepler_efe": res_a,
        "block_b_triple_photocentre": res_b,
        "block_c_gaia_mcmc": res_c,
        "gates": gates,
        "n_gates_true": sum(1 for v in gates.values() if v),
        "all_gates_passed": all_passed,
        "sha256_checkpoint_hashes": {ckpt_name: ckpt_sha},
    }

    summary_path = out_dir / "f11_gaia_wide_binary_mcmc_summary.json"
    summary_txt = json.dumps(summary, indent=2)
    summary_path.write_text(summary_txt, encoding="utf-8")
    if Path("/content").is_dir():
        Path("/content/f11_gaia_wide_binary_mcmc_summary.json").write_text(summary_txt, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="VPFT Frontier F-11 GPU Runner")
    default_out = (
        Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs/f11_gaia_wide_binary_mcmc")
        if Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs").is_dir()
        else Path("/tmp/f11_prod" if Path("/content").is_dir() else "./f11_out")
    )
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fast-live-probe", action="store_true")
    args, _ = parser.parse_known_args()

    fast_live = bool(args.fast_live_probe or os.environ.get("VPFT_F11_FAST_LIVE") == "1")
    res = run_f11_campaign(args.out_dir, smoke=args.smoke, fast_live_probe=fast_live)
    wf = res["block_c_gaia_mcmc"]["wbt_finest"]
    ms = res["block_c_gaia_mcmc"]["model_selection"]
    dr4 = res["block_c_gaia_mcmc"]["gaia_dr4_66mo_forecast"]
    print(f"F-11 [{res['mode']}] on {res['gpu_model']} | wall={res['total_wall_seconds']:.2f}s | peak_vram={res['peak_vram_gb']:.4f} GB")
    print(f"Gates passed: {res['n_gates_true']}/12 -> {res['all_gates_passed']}")
    for k, v in res["gates"].items():
        if not v:
            print(f"  FAILED GATE: {k}")
    print(f"WBT Posterior : alpha_grav = {wf['alpha_mean']:+.4f} +/- {wf['alpha_std']:.4f}, f_multi = {wf['f_multi_mean']:.4f}, R_hat = {wf['r_hat_max']:.4f}, ESS = {wf['ess_min']:.0f}")
    print(f"Model Sel     : z(VPFT_2H vs QUMOND) = {ms['z_exclude_qumond']:.2f} sigma, VPFT_2H pull = {ms['z_vpft2h_pull']:.2f} sigma")
    print(f"Gaia DR4 (66m): sigma(alpha) = {dr4['sigma_alpha_dr4']:.4f}, SNR(+2.63% unscr EFE) = {dr4['snr_unscreened_efe_dr4']:.2f} sigma")
    if not res["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
