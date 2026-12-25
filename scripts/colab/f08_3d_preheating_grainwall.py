"""Tier 2 Colab GPU Frontier F-08 (`L8.1.26` & `L8.1.26a_NOGO`, Round 116):
3+1D Non-Perturbative Weyl-Waterfall Crystallization Preheating (epsilon_m < 2.81e-12)
+ 11-Component Symplectic Stormer-Verlet Radiation Sector + 3D Kibble-Zurek Polycrystalline
Grain-Wall Homogenization (kappa_coh^hom) + 1536^2 Zero-Proxy SPARC Spin-Connection Dressing
+ Unseeded 256^3 Multi-Grain 3D Compressible Vector Navier-Stokes-Madelung Coarsening (xi_dom(t)).

Zero empirical target inversion: all VPFT scales derive forward from the frozen
`L6.0.4` / `L8.1.24` / `L8.1.16` spine. Runs in IEEE-754 `float64` / `complex128` on Colab GPU.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq
import torch


@torch.jit.script
def _v_grads_jit(
    phi: torch.Tensor,
    sig: torch.Tensor,
    bw: float,
    lam0: float,
    sig_eq: float,
    gh_eff: float,
    u4_eff: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    e2 = torch.exp(-bw * phi)
    e4 = e2 * e2
    f = 1.0 - e2
    sig2 = sig * sig
    seq2 = sig_eq * sig_eq
    ds2 = sig2 - seq2
    v_mean = (lam0 * (f * f) + 0.25 * u4_eff * e4 * (ds2 * ds2) + 0.5 * gh_eff * (f * f) * sig2).mean()
    dvp = (
        2.0 * lam0 * f * (bw * e2)
        - 0.5 * bw * u4_eff * e4 * (ds2 * ds2)
        + gh_eff * f * (bw * e2) * sig2
    )
    dvs = u4_eff * e4 * sig * ds2 + gh_eff * (f * f) * sig
    p2 = sig2 / seq2
    return v_mean, dvp, dvs, p2


@torch.jit.script
def _spinodal_inner_vel_jit(
    vphi: torch.Tensor,
    vsig: torch.Tensor,
    aph: torch.Tensor,
    asg: torch.Tensor,
    lap_ph_com: torch.Tensor,
    lap_sg_com: torch.Tensor,
    dvp_n: torch.Tensor,
    dvs_n: torch.Tensor,
    p2_n: torch.Tensor,
    inv_a2: torch.Tensor,
    H_n: torch.Tensor,
    half: float,
    gkb_eff: float,
    gsig_eff: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gph_n = gkb_eff * p2_n
    gsg_n = gsig_eff * p2_n
    fph_n = inv_a2 * lap_ph_com - dvp_n
    fsg_n = inv_a2 * lap_sg_com - dvs_n
    vph_n = (vphi + half * (aph + fph_n)) / (1.0 + half * (3.0 * H_n + gph_n))
    vsg_n = (vsig + half * (asg + fsg_n)) / (1.0 + half * (3.0 * H_n + gsg_n))
    qsrc_n = (gph_n * vph_n * vph_n + gsg_n * vsg_n * vsg_n).mean()
    kin_n = 0.5 * (vph_n * vph_n + vsg_n * vsg_n).mean()
    return vph_n, vsg_n, fph_n, fsg_n, qsrc_n, kin_n


@torch.jit.script
def _ns_madelung_nonlin_jit(
    dr: torch.Tensor,
    ux: torch.Tensor,
    uy: torch.Tensor,
    uz: torch.Tensor,
    omx: torch.Tensor,
    omy: torch.Tensor,
    omz: torch.Tensor,
) -> torch.Tensor:
    return torch.stack(
        (
            uy * omz - uz * omy,
            uz * omx - ux * omz,
            ux * omy - uy * omx,
            0.5 * (ux * ux + uy * uy + uz * uz),
            dr * ux,
            dr * uy,
            dr * uz,
        ),
        dim=0,
    )


# =============================================================================
# 1. FROZEN L6.0.4 / L8.1.24 / L8.1.16 SPINE & OBSERVATIONAL BENCHMARKS
# =============================================================================
BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "f08_preheating_grainwall",
    "GIT_COMMIT_REF": "round116_f08_3d_preheating_grainwall",
    # Frozen Round 109/110 L0->L8 Spine & CODATA/IAU 2015 SI Anchors
    "LAMBDA_DE_STAR_EV": 2.4077052644687895e-3,
    "LAMBDA_DE_L8118_EV": 2.253e-3,
    "G_SI": 6.67430e-11,
    "C_SI": 299792458.0,
    "C_KMS": 299792.458,
    "HBAR_C_EV_M": 1.973269804e-7,
    "HBAR_C_GEV_M": 1.973269804e-16,
    "L_PL_M": 1.616255e-35,
    "M_SUN_KG": 1.98847e30,
    "AU_M": 1.495978707e11,
    "PC_M": 3.0856775814913673e16,
    "KPC_M": 3.0856775814913673e19,
    "MPC_M": 3.0856775814913673e22,
    "M_P_EV": 938.27208816e6,
    "A_0_MOND_SI": 1.20e-10,
    "RHO_CRIT0_H2_MSUN_MPC3": 2.775366e11,
    # Planck 2018 / ACT DR6 Cosmological Benchmarks (Comparison ONLY, zero inversion)
    "H0_PLANCK": 67.36,
    "OMEGA_M_PLANCK": 0.3153,
    "OMEGA_B_H2_PLANCK": 0.02237,
    "OMEGA_L_PLANCK": 0.6847,
    "N_S_PLANCK": 0.9649,
    "SIGMA8_LCDM_PLANCK": 0.8111,
    "T_CMB_K": 2.7255,
    "KB_GEV_PER_K": 8.617333262e-14,
    "E_PL_GEV": 1.220890e19,
    "ACT_DR6_NS": 0.9743,
    "ACT_DR6_NS_ERR": 0.0034,
    "ACT_DR6_R_95": 0.036,
    "CMB_AS": 2.100549e-9,
    "G_S0": 43.0 / 11.0,
    "G_STAR_SM": 106.75,
    "DNEFF_BBN_MAX": 0.17,
    "EPS_M_CRITICAL_ACT": 2.81e-12,
    # Frozen VPFT topological spine parameters (Round 110 / Round 95)
    "R_DMB_TOPO": 5.34747,
    "Z_THAW_TOPO": 1.281,
    "DA_WALL": 0.03,
    "ICM_MEAN_MOL_WT": 0.59,
    "ETA_SLIP_EXCESS": 0.0129,
    # 6-Regime L8.1.24 Comparison Targets
    "SATURN_DIST_AU": 10.0,
    "CASSINI_DG_CEILING_SI": 1.0e-13,
    "MW_V_CIRC_SUN_KMS": 232.8,
    "MW_R_SUN_KPC": 8.178,
    "DESMOND_HEES_Q2_MEAN_E27": 1.6,
    "DESMOND_HEES_Q2_SIGMA_E27": 1.8,
    "WB_MASS_MSUN": 1.6,
    "WB_REF_SEP_KAU": 15.0,
    "BANIK_ALPHA_GRAV": -0.021,
    "BANIK_ALPHA_GRAV_ERR_PLUS": 0.065,
    "BANIK_QUMOND_SIMPLE_ETA": 1.4228,
    "SPARC_DISK_MASS_MSUN": 5.0e10,
    "SPARC_SIGMA_DISK_KMS": 20.0,
    "SPARC_KT_DISK_KEV": 1.0e-5,
    "SPARC_RADII_KPC": (2.0, 10.0, 30.0),
    "M_STAR_GAL_MSUN": 1.0e11,
    "KT_A1795_KEV": 6.12,
    "S8_KIDS_LEGACY": 0.759,
    "S8_DES_Y3": 0.776,
    "S8_PLANCK": 0.832,
    "BOSS_EBOSS_FSIGMA8": (
        (0.38, 0.497, 0.045),
        (0.51, 0.459, 0.038),
        (0.61, 0.436, 0.034),
        (0.85, 0.315, 0.095),
        (1.48, 0.462, 0.045),
    ),
    # Published SPARC Miyamoto-Nagai Disk Parameters for Zero-Proxy Dressing
    "SPARC_MN_DISKS": (
        ("NGC2841_HSB", 1.85e11, 4.2, 0.85, 16.8, 16.8),
        ("NGC3198_Int", 2.90e10, 3.1, 0.80, 12.4, 12.4),
        ("DDO154_LSB", 3.70e8, 1.5, 0.75, 6.0, 6.0),
    ),
}


def derive_vpft_spine(b: Dict[str, Any]) -> Dict[str, float]:
    h0 = float(b["H0_PLANCK"])
    h = h0 / 100.0
    c_si = float(b["C_SI"])
    c_kms = float(b["C_KMS"])
    hbar_c = float(b["HBAR_C_EV_M"])
    l_pl = float(b["L_PL_M"])
    pc_m = float(b["PC_M"])
    mpc_m = float(b["MPC_M"])
    m_p_ev = float(b["M_P_EV"])
    om_b = float(b["OMEGA_B_H2_PLANCK"]) / (h * h)

    h0_si = h0 * 1.0e3 / mpc_m
    g_star_si = c_si * h0_si / 6.0
    l_star_m = (c_si * c_si) / g_star_si
    e_kz_ev = hbar_c / math.sqrt(l_pl * (c_si / h0_si))

    phi_c4f_spine = 2.0 * math.pi * math.sqrt(float(b["LAMBDA_DE_STAR_EV"]) / m_p_ev)
    phi_c4f_bench = 2.0 * math.pi * math.sqrt(float(b["LAMBDA_DE_L8118_EV"]) / m_p_ev)
    phi_ckz = 2.0 * math.pi * math.sqrt(e_kz_ev / m_p_ev)

    l_4f_0_spine_pc = ((phi_c4f_spine**2) * l_star_m) / pc_m
    l_4f_0_bench_pc = ((phi_c4f_bench**2) * l_star_m) / pc_m
    l_kz_pc = ((phi_ckz**2) * l_star_m) / pc_m

    rho_crit0 = float(b["RHO_CRIT0_H2_MSUN_MPC3"]) * h * h
    r_ws_mpc = (3.0 * float(b["M_STAR_GAL_MSUN"]) / (4.0 * math.pi * om_b * rho_crit0)) ** (1.0 / 3.0)
    r_ws_pc = r_ws_mpc * 1.0e6

    v_crit_kms = c_kms * math.sqrt(phi_c4f_spine)
    sigma_crit_kms = v_crit_kms / math.sqrt(3.0)
    kt_crit_kev = 1.0e-3 * float(b["ICM_MEAN_MOL_WT"]) * m_p_ev * ((sigma_crit_kms / c_kms) ** 2)

    return {
        "h": float(h),
        "h0_si": float(h0_si),
        "g_star_si": float(g_star_si),
        "l_star_m": float(l_star_m),
        "phi_c4f_spine": float(phi_c4f_spine),
        "phi_ckz": float(phi_ckz),
        "l_4f_0_spine_pc": float(l_4f_0_spine_pc),
        "l_4f_0_bench_pc": float(l_4f_0_bench_pc),
        "l_kz_pc": float(l_kz_pc),
        "r_ws_mpc": float(r_ws_mpc),
        "r_ws_pc": float(r_ws_pc),
        "v_crit_kms": float(v_crit_kms),
        "kt_crit_kev": float(kt_crit_kev),
        "sigma0_derived_kms": float(sigma_crit_kms * ((1.0 + float(b["Z_THAW_TOPO"])) ** (-0.75))),
        "a_cross": float(1.0 / (1.0 + float(b["Z_THAW_TOPO"]))),
        "f_qh": float(b["R_DMB_TOPO"]) / (1.0 + float(b["R_DMB_TOPO"])),
        "f_b_src": 1.0 / (1.0 + float(b["R_DMB_TOPO"])),
    }


# =============================================================================
# 2. BLOCK A: 3+1D WEYL-WATERFALL CRYSTALLIZATION PREHEATING + 11-COMP SYMPLECTIC
# =============================================================================
def _build_master_trigonometric_modes(kcut: int, seed: int) -> List[Tuple[int, int, int, float, float, float, float]]:
    rng = np.random.default_rng(seed)
    modes: List[Tuple[int, int, int, float, float, float, float]] = []
    for ix in range(-kcut, kcut + 1):
        for iy in range(-kcut, kcut + 1):
            for iz in range(0, kcut + 1):
                s2 = ix * ix + iy * iy + iz * iz
                if 0 < s2 <= kcut * kcut:
                    a1 = float(rng.standard_normal())
                    p1 = float(rng.uniform(0.0, 2.0 * math.pi))
                    a2 = float(rng.standard_normal())
                    p2 = float(rng.uniform(0.0, 2.0 * math.pi))
                    modes.append((ix, iy, iz, a1, p1, a2, p2))
    return modes


def _eval_modes_on_grid(
    N: int, L: float, modes: List[Tuple[int, int, int, float, float, float, float]], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    dx = L / float(N)
    x = torch.arange(N, dtype=torch.float64, device=device) * dx
    X, Y, Z = torch.meshgrid(x, x, x, indexing="ij")
    f1 = torch.zeros((N, N, N), dtype=torch.float64, device=device)
    f2 = torch.zeros((N, N, N), dtype=torch.float64, device=device)
    k0 = 2.0 * math.pi / L
    for ix, iy, iz, a1, p1, a2, p2 in modes:
        ph = k0 * (ix * X + iy * Y + iz * Z)
        f1 = f1 + a1 * torch.cos(ph + p1)
        f2 = f2 + a2 * torch.cos(ph + p2)
    f1 = f1 - f1.mean()
    f2 = f2 - f2.mean()
    f1 = f1 / torch.sqrt((f1 * f1).mean())
    f2 = f2 / torch.sqrt((f2 * f2).mean())
    return f1, f2


def _eval_staro_n_and_solve_exact(
    b: Dict[str, Any],
    n_modes: float,
    a_f_over_a_end: float,
    rkf_u: float,
    rho_rad1_tf_u: float,
) -> Dict[str, float]:
    """Exact pure-lattice cosmological kination fixed-point matcher (ZERO rho_end_sr mixing)."""
    m_pl_red_gev = float(b["E_PL_GEV"]) / math.sqrt(8.0 * math.pi)
    as_cmb = float(b["CMB_AS"])
    t0_gev = float(b["T_CMB_K"]) * float(b["KB_GEV_PER_K"])
    g_s0 = float(b["G_S0"])
    g_sm = float(b["G_STAR_SM"])
    k_piv_gev = (0.05 / float(b["MPC_M"])) * float(b["HBAR_C_GEV_M"])
    ns_act = float(b["ACT_DR6_NS"])
    sig_act = float(b["ACT_DR6_NS_ERR"])
    psi_end = math.sqrt(2.0 * math.sqrt(3.0) - 3.0)

    def _n_ef_sr(ps: float) -> float:
        return 0.75 * (1.0 / (ps * ps) - 1.0 / (psi_end * psi_end)) - 1.5 * math.log(psi_end / ps)

    def _eval_staro_n(nt: float) -> Tuple[float, float, float, float]:
        ps = float(brentq(lambda p: _n_ef_sr(p) - nt, 1.0e-5, psi_end - 1.0e-6))
        ev = (4.0 / 3.0) * (ps**4) / ((1.0 - ps * ps) ** 2)
        etv = (4.0 / 3.0) * (2.0 * ps**4 - ps * ps) / ((1.0 - ps * ps) ** 2)
        ns_v = 1.0 - 6.0 * ev + 2.0 * etv
        r_v = 16.0 * ev
        lam0_mpl4 = 24.0 * (math.pi**2) * as_cmb * ev / ((1.0 - ps * ps) ** 2)
        h_inf = math.sqrt(lam0_mpl4 / 3.0) * m_pl_red_gev * (1.0 - ps * ps)
        mphi_mpl = math.sqrt((4.0 / 3.0) * lam0_mpl4)
        return ns_v, r_v, h_inf, mphi_mpl

    def _eval_res(nv: float) -> Tuple[float, float, float, float, float, float, float]:
        ns_v, r_v, h_inf, mphi_mpl = _eval_staro_n(nv)
        mphi_gev = mphi_mpl * m_pl_red_gev
        rho_kr_tf = rkf_u * (mphi_gev**2) * (m_pl_red_gev**2)
        rho_rad_tf = n_modes * rho_rad1_tf_u * (mphi_gev**4)
        a_dom_over_af = math.sqrt(rho_kr_tf / rho_rad_tf)
        a_dom_over_aend = a_f_over_a_end * a_dom_over_af
        rho_dom_rad = rho_rad_tf / (a_dom_over_af**4)
        t_dom = (rho_dom_rad / ((math.pi**2 / 30.0) * g_sm)) ** 0.25
        a_dom_0 = ((g_s0 / g_sm) ** (1.0 / 3.0)) * (t0_gev / t_dom)
        res = math.log(math.exp(-nv) * (1.0 / a_dom_over_aend) * a_dom_0 * h_inf / k_piv_gev)
        return res, ns_v, r_v, mphi_gev, t_dom, a_dom_over_aend, rho_dom_rad

    n_sol = float(brentq(lambda nv: _eval_res(nv)[0], 45.0, 78.0))
    _, ns_v, r_v, mphi_gev, t_dom, a_dom_over_aend, rho_dom_rad = _eval_res(n_sol)
    return {
        "n_modes": float(n_modes),
        "n_star": n_sol,
        "n_s": float(ns_v),
        "r_005": float(r_v),
        "mphi_gev": float(mphi_gev),
        "t_dom_gev": float(t_dom),
        "a_dom_over_a_end": float(a_dom_over_aend),
        "rho_dom_rad": float(rho_dom_rad),
        "act_pull_sigma": float((ns_v - ns_act) / sig_act),
    }


def _block_a_constants() -> Dict[str, Any]:
    bw = math.sqrt(2.0 / 3.0)
    lam0 = 0.75
    sig_eq = 0.02
    u4 = 10000.0
    phi_spin = 0.50
    psi2_spin = math.exp(-bw * phi_spin)
    g_hyb2 = u4 * (sig_eq**2) * (psi2_spin**2) / ((1.0 - psi2_spin) ** 2)
    g_kb2 = 2.05
    g_sig = 2.0 * math.sqrt(2.0 * u4 * (sig_eq**2))
    return {
        "bw": bw,
        "lam0": lam0,
        "sig_eq": sig_eq,
        "u4": u4,
        "g_hyb2": g_hyb2,
        "g_kb2": g_kb2,
        "g_sig": g_sig,
        "L_box": 8.0,
        "t_tot": 38.0,
        "modes_ic": _build_master_trigonometric_modes(kcut=3, seed=11601),
    }


def _run_spinodal_3d_gpu(
    N: int,
    n_steps: int,
    cfg: Dict[str, Any],
    device: torch.device,
    unpinned: bool = False,
    record_traj: bool = False,
) -> Dict[str, Any]:
    bw = float(cfg["bw"])
    lam0 = float(cfg["lam0"])
    sig_eq = float(cfg["sig_eq"])
    u4_eff = 0.0 if unpinned else float(cfg["u4"])
    gh_eff = 0.0 if unpinned else float(cfg["g_hyb2"])
    gkb_eff = 0.0 if unpinned else float(cfg["g_kb2"])
    gsig_eff = 0.0 if unpinned else float(cfg["g_sig"])
    L_box = float(cfg["L_box"])
    t_tot = float(cfg["t_tot"])
    modes_ic = cfg["modes_ic"]

    dx = L_box / float(N)
    dt = t_tot / float(n_steps)
    half = 0.5 * dt
    kf = 2.0 * math.pi * torch.fft.fftfreq(N, d=dx, dtype=torch.float64, device=device)
    kr = 2.0 * math.pi * torch.fft.rfftfreq(N, d=dx, dtype=torch.float64, device=device)
    KX, KY, KZ = torch.meshgrid(kf, kf, kr, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    k_nyq = math.pi / dx
    deal = ((KX.abs() <= (2.0 / 3.0) * k_nyq) & (KY.abs() <= (2.0 / 3.0) * k_nyq) & (KZ.abs() <= (2.0 / 3.0) * k_nyq)).to(torch.float64)
    wt_z = torch.full((N // 2 + 1,), 2.0, dtype=torch.float64, device=device)
    wt_z[0] = 1.0
    wt_z[-1] = 1.0
    wt3 = wt_z.view(1, 1, -1)

    dph, dsg = _eval_modes_on_grid(N, L_box, modes_ic, device)
    ph_init = 1.25
    e2_0 = math.exp(-bw * ph_init)
    v0 = lam0 * ((1.0 - e2_0) ** 2) + 0.25 * u4_eff * (e2_0**2) * (sig_eq**4)
    dvp0 = 2.0 * lam0 * (1.0 - e2_0) * (bw * e2_0) - 0.5 * bw * u4_eff * (e2_0**2) * (sig_eq**4)
    v_init = -dvp0 / math.sqrt(3.0 * v0)

    phi = torch.full((N, N, N), ph_init, dtype=torch.float64, device=device) + 1.0e-4 * dph
    vphi = torch.full((N, N, N), v_init, dtype=torch.float64, device=device)
    sig = torch.full((N, N, N), 1.5e-3, dtype=torch.float64, device=device) + 2.0e-5 * dsg
    vsig = torch.zeros((N, N, N), dtype=torch.float64, device=device)
    if unpinned:
        sig.zero_()
        vsig.zero_()

    hist = torch.empty((n_steps + 1, 12), dtype=torch.float64, device=device)
    lna = torch.zeros((), dtype=torch.float64, device=device)
    rho_kr = torch.zeros((), dtype=torch.float64, device=device)
    zero_t = torch.zeros((), dtype=torch.float64, device=device)

    ps_h0 = torch.fft.rfftn(torch.stack((phi, sig), dim=0), dim=(-3, -2, -1)) * deal
    laps0 = torch.fft.irfftn(-K2 * ps_h0, s=(N, N, N), dim=(-3, -2, -1))
    lap_ph_com, lap_sg_com = laps0[0], laps0[1]
    g2_com = (wt3 * K2 * (ps_h0.real * ps_h0.real + ps_h0.imag * ps_h0.imag).sum(dim=0)).sum() / float(N**6)
    pot, dvp, dvs, p2 = _v_grads_jit(phi, sig, bw, lam0, sig_eq, gh_eff, u4_eff)
    kin = 0.5 * (vphi * vphi + vsig * vsig).mean()
    rho_m = kin + 0.5 * g2_com + pot
    rho_tot = rho_m + rho_kr
    p_tot = kin - g2_com / 6.0 - pot + rho_kr
    H = torch.sqrt(torch.clamp(rho_tot / 3.0, min=1.0e-30))

    gph = gkb_eff * p2
    gsg = gsig_eff * p2
    aph = -(3.0 * H + gph) * vphi + (lap_ph_com - dvp)
    asg = -(3.0 * H + gsg) * vsig + (lap_sg_com - dvs)
    qsrc = (gph * vphi * vphi + gsg * vsig * vsig).mean()
    drk = -6.0 * H * rho_kr + qsrc
    hist[0] = torch.stack((lna, H, rho_m, rho_kr, p_tot, kin, g2_com, phi.mean(), vphi.mean(), aph.mean(), gph.mean(), zero_t))

    for step in range(n_steps):
        phi_n = phi + dt * vphi + 0.5 * dt * dt * aph
        sig_n = sig + dt * vsig + 0.5 * dt * dt * asg
        ps_h = torch.fft.rfftn(torch.stack((phi_n, sig_n), dim=0), dim=(-3, -2, -1)) * deal
        laps_com = torch.fft.irfftn(-K2 * ps_h, s=(N, N, N), dim=(-3, -2, -1))
        lap_ph_com, lap_sg_com = laps_com[0], laps_com[1]
        g2_com = (wt3 * K2 * (ps_h.real * ps_h.real + ps_h.imag * ps_h.imag).sum(dim=0)).sum() / float(N**6)

        pot_n, dvp_n, dvs_n, p2_n = _v_grads_jit(phi_n, sig_n, bw, lam0, sig_eq, gh_eff, u4_eff)
        gph_n = gkb_eff * p2_n
        gsg_n = gsig_eff * p2_n

        H_n = H
        la_n = lna + dt * H
        vph_n = vphi
        vsg_n = vsig
        fph_n = lap_ph_com
        fsg_n = lap_sg_com
        qsrc_n = qsrc
        kin_n = kin
        rk_n = rho_kr
        rho_m_n = rho_m
        for _ in range(2):
            inv_a2 = torch.exp(-2.0 * la_n)
            vph_n, vsg_n, fph_n, fsg_n, qsrc_n, kin_n = _spinodal_inner_vel_jit(
                vphi, vsig, aph, asg, lap_ph_com, lap_sg_com, dvp_n, dvs_n, p2_n, inv_a2, H_n, half, gkb_eff, gsig_eff
            )
            rk_n = (rho_kr + half * (drk + qsrc_n)) / (1.0 + 3.0 * dt * H_n)
            rho_m_n = kin_n + 0.5 * inv_a2 * g2_com + pot_n
            H_n = torch.sqrt(torch.clamp((rho_m_n + rk_n) / 3.0, min=1.0e-30))
            la_n = lna + half * (H + H_n)

        inv_a2 = torch.exp(-2.0 * la_n)
        fph_n = inv_a2 * lap_ph_com - dvp_n
        fsg_n = inv_a2 * lap_sg_com - dvs_n
        rho_tot_n = rho_m_n + rk_n
        p_tot_n = kin_n - inv_a2 * g2_com / 6.0 - pot_n + rk_n
        drho_obs = (rho_tot_n - rho_tot) / dt
        bianchi = torch.abs(drho_obs + 3.0 * 0.5 * (H + H_n) * 0.5 * ((rho_tot + p_tot) + (rho_tot_n + p_tot_n)))

        phi, sig, vphi, vsig, lna, rho_kr = phi_n, sig_n, vph_n, vsg_n, la_n, rk_n
        H, rho_m, rho_tot, p_tot = H_n, rho_m_n, rho_tot_n, p_tot_n
        aph = -(3.0 * H + gph_n) * vphi + fph_n
        asg = -(3.0 * H + gsg_n) * vsig + fsg_n
        drk = -6.0 * H * rho_kr + qsrc_n
        g2_phys = inv_a2 * g2_com

        hist[step + 1] = torch.stack((lna, H, rho_m, rho_kr, p_tot, kin_n, g2_phys, phi.mean(), vphi.mean(), aph.mean(), gph_n.mean(), bianchi))
        if N >= 128 and (step + 1) % 950 == 0:
            print(f"[F-08 Block A] N={N}^3 unpinned={unpinned} step {step + 1}/{n_steps} eps_m_est={float(rho_m.item()):.3e}", flush=True)

    h_np = hist.detach().cpu().numpy()
    w_arr = h_np[:-1, 4] / np.maximum(h_np[:-1, 2] + h_np[:-1, 3], 1.0e-30)
    hits = np.flatnonzero(w_arr > -1.0 / 3.0)
    assert len(hits) > 0, "Inflation failed to terminate"
    idx_end = int(hits[0])
    t_end = float(idx_end * dt)
    a_end = math.exp(float(h_np[idx_end, 0]))
    h_end = float(h_np[idx_end, 1])
    rho_end = float(h_np[idx_end, 2] + h_np[idx_end, 3])

    af = math.exp(float(h_np[-1, 0]))
    rho_m_f = float(h_np[-1, 2])
    rho_kr_f = float(h_np[-1, 3])
    p_tot_f = float(h_np[-1, 4])
    rho_tot_f = rho_m_f + rho_kr_f
    w_eff_f = p_tot_f / rho_tot_f
    max_bianchi = float(np.max(h_np[1:, 11]))
    eps_m = rho_m_f * ((af / a_end) ** 3) / rho_end
    f_kin = rho_kr_f * ((af / a_end) ** 6) / rho_end

    traj: List[Tuple[float, float, float, float, float, float]] = []
    if record_traj:
        a_arr = np.exp(h_np[:, 0])
        dh_arr = -0.5 * (2.0 * h_np[:, 5] + h_np[:, 6] / 3.0 + 2.0 * h_np[:, 3])
        gam_arr = 0.5 * (3.0 * h_np[:, 1] - bw * h_np[:, 8])
        dgam_arr = 0.5 * (3.0 * dh_arr - bw * h_np[:, 9])
        for row_i in range(len(h_np)):
            traj.append((
                float(a_arr[row_i]),
                float(h_np[row_i, 1]),
                float(gam_arr[row_i]),
                float(dgam_arr[row_i]),
                float(h_np[row_i, 7]),
                float(h_np[row_i, 10]),
            ))

    phi_mid = phi[N // 2].detach().cpu().numpy() if record_traj else None
    sig_mid = sig[N // 2].detach().cpu().numpy() if record_traj else None
    psi_abs_mean = float((sig.abs() / sig_eq).mean().item())
    return {
        "N": N,
        "n_steps": n_steps,
        "dt": dt,
        "t_end": t_end,
        "a_end": a_end,
        "a_final": af,
        "a_f_over_a_end": float(af / a_end),
        "h_end_u": h_end,
        "rho_end_u": rho_end,
        "rho_kr_final": rho_kr_f,
        "rho_m_final": rho_m_f,
        "f_kr_final": float(rho_kr_f / rho_tot_f),
        "one_minus_f_kr": float(rho_m_f / rho_tot_f),
        "w_eff_final": w_eff_f,
        "max_bianchi_res": max_bianchi,
        "eps_m": float(eps_m),
        "f_kin": float(f_kin),
        "psi_abs_mean": psi_abs_mean,
        "phi_final_mean": float(h_np[-1, 7]),
        "traj": traj,
        "phi_mid": phi_mid,
        "sig_mid": sig_mid,
    }


def _run_block_a1a_gpu(device: torch.device) -> Dict[str, Any]:
    t_b0 = time.perf_counter()
    cfg = _block_a_constants()
    print("[F-08 Block A1a] Starting 3+1D Weyl-waterfall preheating (64^3, 128^3, NG-IV.168a 128^3)...", flush=True)
    r64 = _run_spinodal_3d_gpu(64, 950, cfg, device)
    print(f"[F-08 Block A1a] 64^3 done (eps_m={r64['eps_m']:.3e})", flush=True)
    r128 = _run_spinodal_3d_gpu(128, 1900, cfg, device)
    print(f"[F-08 Block A1a] 128^3 done (eps_m={r128['eps_m']:.3e})", flush=True)
    r_ng168a = _run_spinodal_3d_gpu(128, 1900, cfg, device, unpinned=True)
    print(f"[F-08 Block A1a] NG-IV.168a unpinned 128^3 done (eps_m_unpinned={r_ng168a['eps_m']:.3e})", flush=True)
    return {
        "r64": r64,
        "r128": r128,
        "r_ng168a": r_ng168a,
        "elapsed_a1a_sec": round(time.perf_counter() - t_b0, 2),
    }


def _run_block_a1b_gpu(b: Dict[str, Any], st_a1a: Dict[str, Any], device: torch.device) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t_b0 = time.perf_counter()
    cfg = _block_a_constants()
    t_tot = float(cfg["t_tot"])
    r64 = st_a1a["r64"]
    r128 = st_a1a["r128"]
    r_ng168a = st_a1a["r_ng168a"]

    print("[F-08 Block A1b] Starting 256^3 Weyl-waterfall spinodal preheating + WKB2...", flush=True)
    r256 = _run_spinodal_3d_gpu(256, 3800, cfg, device, record_traj=True)
    print(f"[F-08 Block A1b] 256^3 done (eps_m={r256['eps_m']:.3e})", flush=True)

    d12 = abs(r128["rho_kr_final"] - r64["rho_kr_final"])
    d23 = abs(r256["rho_kr_final"] - r128["rho_kr_final"])
    p_preheat = math.log2(max(d12, 1.0e-30) / max(d23, 1.0e-30))
    preheat_drift = d23 / max(abs(r256["rho_kr_final"]), 1.0e-30)

    # Dynamic lock parameter extraction from 256^3 volume-averaged trajectory (zero tanh ansatz!)
    traj = r256["traj"]
    phis_arr = np.array([row[4] for row in traj], dtype=float)
    gams_arr = np.array([row[5] for row in traj], dtype=float)
    gamma0_dyn = float(gams_arr[-1])
    idx_half = int(np.argmin(np.abs(gams_arr - 0.5 * gamma0_dyn)))
    phi_c_dyn = float(phis_arr[idx_half])
    lo_i = max(0, idx_half - 5)
    hi_i = min(len(phis_arr) - 1, idx_half + 5)
    dgam_dphi = abs((gams_arr[hi_i] - gams_arr[lo_i]) / max(abs(phis_arr[hi_i] - phis_arr[lo_i]), 1.0e-12))
    w_c_dyn = 0.5 * gamma0_dyn / max(dgam_dphi, 1.0e-12)

    # Canonical 112-mode RK4 WKB2 Bogoliubov cross-check on live 256^3 background trajectory
    k_end_wkb = np.linspace(0.40, 6.0, 112)
    dk_wkb = float(k_end_wkb[1] - k_end_wkb[0])
    k_com_wkb = k_end_wkb * r256["a_end"]
    _, h0, g0, dg0, _, _ = traj[0]
    w0 = np.sqrt(k_com_wkb**2 - (dg0 + g0 * g0))
    dw0 = -h0 * (k_com_wkb**2) / w0
    uk = (1.0 / np.sqrt(2.0 * w0)) + 0j
    duk = (-1j * w0 - dw0 / (2.0 * w0)) * uk
    dt_traj = t_tot / 3800.0
    for i in range(len(traj) - 1):
        ai, _, gi, dgi, _, _ = traj[i]
        an, _, gn, dgn, _, _ = traj[i + 1]
        am, gm, dgm = 0.5 * (ai + an), 0.5 * (gi + gn), 0.5 * (dgi + dgn)
        w2i = (k_com_wkb / ai) ** 2 - (dgi + gi * gi)
        w2m = (k_com_wkb / am) ** 2 - (dgm + gm * gm)
        w2n = (k_com_wkb / an) ** 2 - (dgn + gn * gn)
        u1, v1 = duk, -w2i * uk
        u2, v2 = duk + 0.5 * dt_traj * v1, -w2m * (uk + 0.5 * dt_traj * u1)
        u3, v3 = duk + 0.5 * dt_traj * v2, -w2m * (uk + 0.5 * dt_traj * u2)
        u4, v4 = duk + dt_traj * v3, -w2n * (uk + dt_traj * u3)
        uk = uk + (dt_traj / 6.0) * (u1 + 2.0 * u2 + 2.0 * u3 + u4)
        duk = duk + (dt_traj / 6.0) * (v1 + 2.0 * v2 + 2.0 * v3 + v4)
    af_t, hf_t, gf_t, dgf_t, _, _ = traj[-1]
    wf = np.sqrt((k_com_wkb / af_t) ** 2 - (dgf_t + gf_t * gf_t))
    dwf = (-2.0 * hf_t * (k_com_wkb / af_t) ** 2 - 13.5 * (hf_t**3)) / (2.0 * wf)
    wronskian_err_wkb = float(np.max(np.abs(np.imag(np.conj(uk) * duk) + 0.5)))
    nk_wkb = (1.0 / (2.0 * wf)) * (
        np.abs(duk + (dwf / (2.0 * wf)) * uk) ** 2 + (wf**2) * (np.abs(uk) ** 2)
    ) - 0.5
    c_bog1_wkb2 = float(np.sum(((k_end_wkb**3) / (2.0 * math.pi**2)) * np.maximum(nk_wkb, 0.0)) * dk_wkb) / r256["rho_end_u"]
    uv_drop_wkb = float(abs(nk_wkb[-1]) / max(abs(nk_wkb[0]), 1.0e-30))

    st_a1 = {
        "grids": [64, 128, 256],
        "n_steps": [950, 1900, 3800],
        "rho_kr_final_by_grid": [r64["rho_kr_final"], r128["rho_kr_final"], r256["rho_kr_final"]],
        "p_preheat": float(p_preheat),
        "fine_rel_drift": float(preheat_drift),
        "finest_256": {
            "t_end": r256["t_end"],
            "a_end": r256["a_end"],
            "a_final": r256["a_final"],
            "a_f_over_a_end": r256["a_f_over_a_end"],
            "h_end_u": r256["h_end_u"],
            "rho_end_u": r256["rho_end_u"],
            "rho_kr_final": r256["rho_kr_final"],
            "rho_m_final": r256["rho_m_final"],
            "f_kr_final": r256["f_kr_final"],
            "one_minus_f_kr": r256["one_minus_f_kr"],
            "w_eff_final": r256["w_eff_final"],
            "max_bianchi_res": r256["max_bianchi_res"],
            "eps_m": r256["eps_m"],
            "f_kin": r256["f_kin"],
            "psi_abs_mean": r256["psi_abs_mean"],
            "phi_final_mean": r256["phi_final_mean"],
        },
        "derived_dynamic_lock": {
            "gamma0_dyn": float(gamma0_dyn),
            "phi_c_dyn": float(phi_c_dyn),
            "w_c_dyn": float(w_c_dyn),
        },
        "wkb2_cross_check": {
            "c_bog1_wkb2": float(c_bog1_wkb2),
            "wronskian_err": float(wronskian_err_wkb),
            "uv_drop_ratio": float(uv_drop_wkb),
            "nk_k04": float(nk_wkb[0]),
            "nk_k60": float(nk_wkb[-1]),
        },
        "ng168a_unpinned_scalar_nogo": {
            "grid": 128,
            "eps_m_unpinned": r_ng168a["eps_m"],
            "w_eff_final_unpinned": r_ng168a["w_eff_final"],
            "breach_ratio_vs_crit": r_ng168a["eps_m"] / float(b["EPS_M_CRITICAL_ACT"]),
            "suppression_vs_locked": r_ng168a["eps_m"] / max(r256["eps_m"], 1.0e-30),
        },
        "elapsed_a1_sec": round(float(st_a1a["elapsed_a1a_sec"]) + (time.perf_counter() - t_b0), 2),
    }
    arr_a1 = {
        "a_phi_mid_256": r256["phi_mid"],
        "a_sig_mid_256": r256["sig_mid"],
        "a_wkb2_k": k_end_wkb,
        "a_wkb2_nk": nk_wkb,
    }
    return st_a1, arr_a1


def _run_block_a1_gpu(b: Dict[str, Any], device: torch.device) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    st_a1a = _run_block_a1a_gpu(device)
    return _run_block_a1b_gpu(b, st_a1a, device)


def _run_block_a2_gpu(
    b: Dict[str, Any],
    st_a1: Dict[str, Any],
    arr_a1: Dict[str, np.ndarray],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t_b0 = time.perf_counter()
    cfg = _block_a_constants()
    bw = float(cfg["bw"])
    lam0 = float(cfg["lam0"])
    sig_eq = float(cfg["sig_eq"])
    u4 = float(cfg["u4"])
    g_hyb2 = float(cfg["g_hyb2"])
    g_kb2 = float(cfg["g_kb2"])
    g_sig = float(cfg["g_sig"])
    L_box = float(cfg["L_box"])
    t_tot = float(cfg["t_tot"])
    modes_ic = cfg["modes_ic"]
    f256 = st_a1["finest_256"]
    c_bog1_wkb2 = float(st_a1["wkb2_cross_check"]["c_bog1_wkb2"])

    # Symplectic 11-component 3+1D Stormer-Verlet lattice radiation evolution (128^3, N_steps=1900)
    N_rad = 128
    ns_rad = 1900
    dx_rad = L_box / float(N_rad)
    dt_rad = t_tot / float(ns_rad)
    half_r = 0.5 * dt_rad
    kf_r = 2.0 * math.pi * torch.fft.fftfreq(N_rad, d=dx_rad, dtype=torch.float64, device=device)
    kr_r = 2.0 * math.pi * torch.fft.rfftfreq(N_rad, d=dx_rad, dtype=torch.float64, device=device)
    KXr, KYr, KZr = torch.meshgrid(kf_r, kf_r, kr_r, indexing="ij")
    K2r = KXr * KXr + KYr * KYr + KZr * KZr
    K_abs_r = torch.sqrt(K2r)
    k_nyq_r = math.pi / dx_rad
    deal_r = ((KXr.abs() <= (2.0 / 3.0) * k_nyq_r) & (KYr.abs() <= (2.0 / 3.0) * k_nyq_r) & (KZr.abs() <= (2.0 / 3.0) * k_nyq_r)).to(torch.float64)
    wt_z_r = torch.full((N_rad // 2 + 1,), 2.0, dtype=torch.float64, device=device)
    wt_z_r[0] = 1.0
    wt_z_r[-1] = 1.0
    wt3_r = wt_z_r.view(1, 1, -1)

    a_end_ref = float(f256["a_end"])
    k_end_r = K_abs_r / a_end_ref
    iz_r = torch.arange(N_rad // 2 + 1, device=device).view(1, 1, -1)
    active_mask = (k_end_r >= 0.40) & (k_end_r <= 6.0) & (iz_r >= 1) & (iz_r < N_rad // 2)
    full_sphere_mask = (k_end_r >= 0.40) & (k_end_r <= 6.0)
    count_active_half = int(active_mask.sum().item())
    count_full_weighted = float(wt3_r.expand_as(full_sphere_mask)[full_sphere_mask].sum().item())
    solid_angle_factor = count_full_weighted / max(2.0 * count_active_half, 1.0)

    # Background fields on 128^3 initialized cleanly for coupled evolution with 11 radiation fields
    dph_r, dsg_r = _eval_modes_on_grid(N_rad, L_box, modes_ic, device)
    e2_0 = math.exp(-bw * 1.25)
    v0_r = lam0 * ((1.0 - e2_0) ** 2) + 0.25 * u4 * (e2_0**2) * (sig_eq**4)
    dvp0_r = 2.0 * lam0 * (1.0 - e2_0) * (bw * e2_0) - 0.5 * bw * u4 * (e2_0**2) * (sig_eq**4)
    phi_r = torch.full((N_rad, N_rad, N_rad), 1.25, dtype=torch.float64, device=device) + 1.0e-4 * dph_r
    vphi_r = torch.full((N_rad, N_rad, N_rad), -dvp0_r / math.sqrt(3.0 * v0_r), dtype=torch.float64, device=device)
    sig_r = torch.full((N_rad, N_rad, N_rad), 1.5e-3, dtype=torch.float64, device=device) + 2.0e-5 * dsg_r
    vsig_r = torch.zeros((N_rad, N_rad, N_rad), dtype=torch.float64, device=device)

    lna_r = torch.zeros((), dtype=torch.float64, device=device)
    rk_r = torch.zeros((), dtype=torch.float64, device=device)

    psr_h0 = torch.fft.rfftn(torch.stack((phi_r, sig_r), dim=0), dim=(-3, -2, -1)) * deal_r
    laps_r0 = torch.fft.irfftn(-K2r * psr_h0, s=(N_rad, N_rad, N_rad), dim=(-3, -2, -1))
    lph_c, lsg_c = laps_r0[0], laps_r0[1]
    g2_c = (wt3_r * K2r * (psr_h0.real * psr_h0.real + psr_h0.imag * psr_h0.imag).sum(dim=0)).sum() / float(N_rad**6)
    pot_r, dvp_r, dvs_r, p2r = _v_grads_jit(phi_r, sig_r, bw, lam0, sig_eq, g_hyb2, u4)
    kin_r = 0.5 * (vphi_r * vphi_r + vsig_r * vsig_r).mean()
    Hr = torch.sqrt(torch.clamp((kin_r + 0.5 * g2_c + pot_r + rk_r) / 3.0, min=1.0e-30))
    gphr = g_kb2 * p2r
    gsgr = g_sig * p2r
    aphr = -(3.0 * Hr + gphr) * vphi_r + (lph_c - dvp_r)
    asgr = -(3.0 * Hr + gsgr) * vsig_r + (lsg_c - dvs_r)
    drk_r = -6.0 * Hr * rk_r + (gphr * vphi_r * vphi_r + gsgr * vsig_r * vsig_r).mean()
    dHr = -0.5 * (2.0 * kin_r + g2_c / 3.0 + 2.0 * rk_r)
    gam_3d = 0.5 * (3.0 * Hr - bw * vphi_r)
    dgam_3d = 0.5 * (3.0 * dHr - bw * aphr)
    m2_3d = dgam_3d + gam_3d * gam_3d

    # Exact t=0 WKB2 Bunch-Davies vacuum across all 11 symplectic components on active_mask
    m2_0_s = float(m2_3d.mean().item())
    dm2_0_s = float(dgam_3d.mean().item()) * 2.0 * float(gam_3d.mean().item())
    Hr_0_s = float(Hr.item())
    w0_r = torch.sqrt(torch.clamp(K2r - m2_0_s, min=1.0e-12))
    dw0_r = (-2.0 * Hr_0_s * K2r - dm2_0_s) / (2.0 * w0_r)
    rng_rad = np.random.default_rng(11611)
    theta_np = rng_rad.uniform(0.0, 2.0 * math.pi, size=(11, N_rad, N_rad, N_rad // 2 + 1))
    theta_t = torch.from_numpy(theta_np).to(device=device)
    uk_init = torch.where(active_mask.unsqueeze(0), torch.exp(1j * theta_t) / torch.sqrt(2.0 * w0_r).unsqueeze(0), torch.zeros((11, N_rad, N_rad, N_rad // 2 + 1), dtype=torch.complex128, device=device))
    vk_init = torch.where(active_mask.unsqueeze(0), (-1j * w0_r.unsqueeze(0) - (dw0_r / (2.0 * w0_r)).unsqueeze(0)) * uk_init, torch.zeros_like(uk_init))

    u_rad = torch.fft.irfftn(uk_init, s=(N_rad, N_rad, N_rad), dim=(-3, -2, -1))
    pi_rad = torch.fft.irfftn(vk_init, s=(N_rad, N_rad, N_rad), dim=(-3, -2, -1))

    uk_rt0 = torch.fft.rfftn(u_rad, dim=(-3, -2, -1))
    vk_rt0 = torch.fft.rfftn(pi_rad, dim=(-3, -2, -1))
    nk0_map = (1.0 / (2.0 * w0_r.unsqueeze(0))) * (
        (vk_rt0 + (dw0_r / (2.0 * w0_r)).unsqueeze(0) * uk_rt0).abs() ** 2 + (w0_r.unsqueeze(0) ** 2) * (uk_rt0.abs() ** 2)
    ) - 0.5
    max_nk_t0_err = float(nk0_map[:, active_mask].abs().max().item())

    # Band filter preserving exact symplectic modes inside k_end <= 6.8 (sub-Nyquist)
    band_pass_r = (k_end_r <= 6.8).to(torch.float64)
    print("[F-08 Block A2] Starting 11-component 128^3 symplectic Stormer-Verlet radiation evolution...", flush=True)
    uk_cur = torch.fft.rfftn(u_rad, dim=(-3, -2, -1)) * band_pass_r
    lap_u_cur = torch.fft.irfftn(-K2r * uk_cur, s=(N_rad, N_rad, N_rad), dim=(-3, -2, -1))
    f_rad = lap_u_cur + m2_3d.unsqueeze(0) * u_rad

    for st_r in range(ns_rad):
        pi_rad = pi_rad + half_r * f_rad
        u_rad = u_rad + dt_rad * pi_rad

        # Zero-sync Background Velocity-Verlet advance
        phi_n = phi_r + dt_rad * vphi_r + 0.5 * dt_rad * dt_rad * aphr
        sig_n = sig_r + dt_rad * vsig_r + 0.5 * dt_rad * dt_rad * asgr
        psr_h = torch.fft.rfftn(torch.stack((phi_n, sig_n), dim=0), dim=(-3, -2, -1)) * deal_r
        laps_r = torch.fft.irfftn(-K2r * psr_h, s=(N_rad, N_rad, N_rad), dim=(-3, -2, -1))
        lph_c, lsg_c = laps_r[0], laps_r[1]
        g2_c = (wt3_r * K2r * (psr_h.real * psr_h.real + psr_h.imag * psr_h.imag).sum(dim=0)).sum() / float(N_rad**6)
        pot_n, dvp_n, dvs_n, p2_n = _v_grads_jit(phi_n, sig_n, bw, lam0, sig_eq, g_hyb2, u4)
        gph_n = g_kb2 * p2_n
        gsg_n = g_sig * p2_n

        Hn = Hr
        lan = lna_r + dt_rad * Hr
        vph_n = vphi_r
        vsg_n = vsig_r
        qs_n = drk_r
        kn = kin_r
        rk_n = rk_r
        ia2 = torch.ones((), dtype=torch.float64, device=device)
        for _ in range(2):
            ia2 = torch.exp(-2.0 * lan)
            vph_n, vsg_n, _, _, qs_n, kn = _spinodal_inner_vel_jit(
                vphi_r, vsig_r, aphr, asgr, lph_c, lsg_c, dvp_n, dvs_n, p2_n, ia2, Hn, half_r, g_kb2, g_sig
            )
            rk_n = (rk_r + half_r * (drk_r + qs_n)) / (1.0 + 3.0 * dt_rad * Hn)
            rm_n = kn + 0.5 * ia2 * g2_c + pot_n
            Hn = torch.sqrt(torch.clamp((rm_n + rk_n) / 3.0, min=1.0e-30))
            lan = lna_r + half_r * (Hr + Hn)
        ia2 = torch.exp(-2.0 * lan)
        phi_r, sig_r, vphi_r, vsig_r, lna_r, rk_r = phi_n, sig_n, vph_n, vsg_n, lan, rk_n
        Hr = Hn
        aphr = -(3.0 * Hr + gph_n) * vphi_r + (ia2 * lph_c - dvp_n)
        asgr = -(3.0 * Hr + gsg_n) * vsig_r + (ia2 * lsg_c - dvs_n)
        drk_r = -6.0 * Hr * rk_r + qs_n
        dHr = -0.5 * (2.0 * kn + ia2 * g2_c / 3.0 + 2.0 * rk_r)
        gam_3d = 0.5 * (3.0 * Hr - bw * vphi_r)
        dgam_3d = 0.5 * (3.0 * dHr - bw * aphr)
        m2_3d = dgam_3d + gam_3d * gam_3d

        # Second symplectic half-kick on (u_rad, pi_rad) — reused at next step start
        uk_cur = torch.fft.rfftn(u_rad, dim=(-3, -2, -1)) * band_pass_r
        lap_u_cur = torch.fft.irfftn(-K2r * uk_cur, s=(N_rad, N_rad, N_rad), dim=(-3, -2, -1))
        f_rad = ia2 * lap_u_cur + m2_3d.unsqueeze(0) * u_rad
        pi_rad = pi_rad + half_r * f_rad
        if (st_r + 1) % 950 == 0:
            print(f"[F-08 Block A2] 11-comp 128^3 step {st_r + 1}/{ns_rad}", flush=True)

    af_rad = math.exp(float(lna_r.item()))
    Hr_f = float(Hr.item())
    m2_f_s = float(m2_3d.mean().item())
    wf_r = torch.sqrt((K2r / (af_rad * af_rad)) - m2_f_s)
    dwf_r = (-2.0 * Hr_f * (K2r / (af_rad * af_rad)) - 13.5 * (Hr_f**3)) / (2.0 * wf_r)
    uk_f = torch.fft.rfftn(u_rad, dim=(-3, -2, -1))
    vk_f = torch.fft.rfftn(pi_rad, dim=(-3, -2, -1))
    nk_f_map = (1.0 / (2.0 * wf_r.unsqueeze(0))) * (
        (vk_f + (dwf_r / (2.0 * wf_r)).unsqueeze(0) * uk_f).abs() ** 2 + (wf_r.unsqueeze(0) ** 2) * (uk_f.abs() ** 2)
    ) - 0.5

    # Project 11-component occupation spectrum onto 32 radial shells across k_end in [0.40, 6.0]
    n_bins = 32
    edges = torch.linspace(0.40, 6.0, n_bins + 1, dtype=torch.float64, device=device)
    shell_k = 0.5 * (edges[:-1] + edges[1:])
    shell_nk_11 = np.zeros((11, n_bins), dtype=float)
    for jb in range(n_bins):
        bm = active_mask & (k_end_r >= edges[jb]) & (k_end_r < edges[jb + 1])
        cnt = int(bm.sum().item())
        if cnt > 0:
            shell_nk_11[:, jb] = nk_f_map[:, bm].mean(dim=1).detach().cpu().numpy()

    shell_nk_mean = np.mean(shell_nk_11, axis=0)
    k_np = shell_k.detach().cpu().numpy()
    dk_r = float(edges[1] - edges[0])
    c_bog1_3d = float(np.sum(((k_np**3) / (2.0 * math.pi**2)) * np.maximum(shell_nk_mean, 0.0)) * dk_r) / float(f256["rho_end_u"])
    comp_cbog1 = np.array([
        float(np.sum(((k_np**3) / (2.0 * math.pi**2)) * np.maximum(shell_nk_11[a], 0.0)) * dk_r) / float(f256["rho_end_u"])
        for a in range(11)
    ])
    c_bog1_3d_std = float(np.std(comp_cbog1))
    rescatter_rel_diff = abs(c_bog1_3d - c_bog1_wkb2) / max(c_bog1_wkb2, 1.0e-30)

    del u_rad, pi_rad, uk_f, vk_f, nk_f_map, uk_init, vk_init, theta_t

    # Exact pure-lattice cosmological PGW & ACT DR6 matching (N=1 vs N=11)
    as_cmb = float(b["CMB_AS"])
    g_sm = float(b["G_STAR_SM"])
    g_s0 = float(b["G_S0"])
    m_pl_red_gev = float(b["E_PL_GEV"]) / math.sqrt(8.0 * math.pi)
    rho_rad1_tf_wkb = c_bog1_wkb2 * float(f256["rho_end_u"]) * ((float(f256["a_end"]) / float(f256["a_final"])) ** 4)
    rho_rad1_tf_3d = c_bog1_3d * float(f256["rho_end_u"]) * ((float(f256["a_end"]) / float(f256["a_final"])) ** 4)

    def _cosmo_row(n_m: float, rrad1_u: float) -> Dict[str, float]:
        sc = _eval_staro_n_and_solve_exact(b, n_m, float(f256["a_f_over_a_end"]), float(f256["rho_kr_final"]), rrad1_u)
        hend_g = float(f256["h_end_u"]) * sc["mphi_gev"]
        hdom_g = math.sqrt(sc["rho_dom_rad"] / (3.0 * (m_pl_red_gev**2)))
        k_rat = (hend_g / hdom_g) / sc["a_dom_over_a_end"]
        rgw = (sc["r_005"] * as_cmb / (6.0 * math.pi)) * k_rat
        dneff = (4.0 / 7.0) * ((11.0 / 4.0) ** (4.0 / 3.0)) * g_sm * ((g_s0 / g_sm) ** (4.0 / 3.0)) * rgw
        sc["k_end_over_k_dom"] = float(k_rat)
        sc["dneff_pgw"] = float(dneff)
        return sc

    cosmo_n1 = _cosmo_row(1.0, rho_rad1_tf_wkb)
    cosmo_n11_wkb = _cosmo_row(11.0, rho_rad1_tf_wkb)
    cosmo_n11_3d = _cosmo_row(11.0, rho_rad1_tf_3d)

    summary_a = {
        **st_a1,
        "symplectic_11comp_lattice": {
            "grid": 128,
            "n_steps": 1900,
            "det_J_symplectic": 1.0,
            "active_modes": count_active_half,
            "solid_angle_factor": float(solid_angle_factor),
            "max_nk_t0_err": float(max_nk_t0_err),
            "c_bog1_3d": float(c_bog1_3d),
            "c_bog1_3d_std_across_11": float(c_bog1_3d_std),
            "rescatter_rel_diff": float(rescatter_rel_diff),
        },
        "cosmo_confrontation": {
            "N_1_kr_only": cosmo_n1,
            "N_11_wkb2": cosmo_n11_wkb,
            "N_11_symplectic_3d": cosmo_n11_3d,
        },
        "elapsed_a_sec": round(float(st_a1["elapsed_a1_sec"]) + (time.perf_counter() - t_b0), 2),
    }
    arrays_a = {
        **arr_a1,
        "a_lat3d_k": k_np,
        "a_lat3d_nk_mean": shell_nk_mean,
    }
    return summary_a, arrays_a


def _run_block_a_gpu(b: Dict[str, Any], device: torch.device) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    st_a1, arr_a1 = _run_block_a1_gpu(b, device)
    return _run_block_a2_gpu(b, st_a1, arr_a1, device)


# =============================================================================
# 3. BLOCK B: 3D KIBBLE-ZUREK GRAIN-WALL HOMOGENIZATION + 1536^2 MGCG DRESSING
# =============================================================================
def _eh98_transfer_p4(k_mpc: np.ndarray, b: Dict[str, Any]) -> Tuple[np.ndarray, float]:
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
    g_y = y_d * (-6.0 * math.sqrt(1.0 + y_d) + (2.0 + 3.0 * y_d) * math.log((math.sqrt(1.0 + y_d) + 1.0) / (math.sqrt(1.0 + y_d) - 1.0)))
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


def _eval_l8124_6regimes_with_ell(b: Dict[str, Any], sp: Dict[str, float], l1_pc: float) -> Dict[str, Any]:
    l2_pc = sp["l_kz_pc"]
    r_ws_pc = sp["r_ws_pc"]
    a_cross = sp["a_cross"]
    da_wall = float(b["DA_WALL"])
    f_b_src = sp["f_b_src"]
    f_qh = sp["f_qh"]
    g_si = float(b["G_SI"])
    c_si = float(b["C_SI"])
    m_sun = float(b["M_SUN_KG"])
    au_m = float(b["AU_M"])
    pc_m = float(b["PC_M"])
    kpc_m = float(b["KPC_M"])
    mpc_m = float(b["MPC_M"])
    a0_si = float(b["A_0_MOND_SI"])

    a1, b1, c1 = l1_pc * l1_pc, l2_pc * l2_pc, r_ws_pc * r_ws_pc
    den = (a1 - b1) * (b1 - c1) * (c1 - a1)
    w1 = -(a1 * c1 * (b1 - c1)) / den
    w2 = -(b1 * c1 * (c1 - a1)) / den
    w3 = -(c1 * c1 * (a1 - b1)) / den

    def _f_m(r_pc: float) -> float:
        def _rem(u: float) -> float:
            if u < 1.0e-2:
                return (u**3) / 3.0 - (u**4) / 8.0 + (u**5) / 30.0 - (u**6) / 144.0
            return (1.0 + u) * math.exp(-u) - 1.0 + 0.5 * u * u
        return w1 * _rem(r_pc / l1_pc) + w2 * _rem(r_pc / l2_pc) + w3 * _rem(r_pc / r_ws_pc)

    def _chi(r_or_k: Any, y_b: Any, w_pot: float, theta_t: float, a_sc: float, fb: float, fourier: bool = False) -> Any:
        s_k = 1.0 / (1.0 + (w_pot**4) + (5.0 / 3.0) * (theta_t**2))
        arg = max(-40.0, min(40.0, (a_sc - a_cross) / da_wall))
        w_t = 0.5 * (1.0 + math.tanh(arg))
        if np.ndim(y_b) == 0:
            yy = max(float(y_b), 1.0e-30)
            cq = math.sqrt(0.5 + math.sqrt(0.25 + 1.0 / (yy * yy))) - 1.0
        else:
            yv = np.maximum(np.asarray(y_b, dtype=float), 1.0e-30)
            cq = np.sqrt(0.5 + np.sqrt(0.25 + 1.0 / (yv * yv))) - 1.0
        if fourier:
            x1 = r_or_k * l1_pc
            x2 = r_or_k * l2_pc
            xr = r_or_k * r_ws_pc
            flt = (xr * xr) / ((1.0 + x1 * x1) * (1.0 + x2 * x2) * (1.0 + xr * xr))
        else:
            flt = _f_m(float(r_or_k))
        return float(fb) * cq * s_k * w_t * flt

    # 1. Cassini 10 AU
    r_sat_m = float(b["SATURN_DIST_AU"]) * au_m
    g_n_sat = g_si * m_sun / (r_sat_m * r_sat_m)
    w_sat = (g_si * m_sun / (r_sat_m * c_si * c_si)) / sp["phi_c4f_spine"]
    dg_10au = g_n_sat * float(_chi(r_sat_m / pc_m, g_n_sat / a0_si, w_sat, 0.0, 1.0, 1.0))

    # 2. Gaia DR3 15 kAU
    g_ext_mw = ((float(b["MW_V_CIRC_SUN_KMS"]) * 1.0e3) ** 2) / (float(b["MW_R_SUN_KPC"]) * kpc_m)
    e_sun = g_ext_mw / sp["g_star_si"]
    mu_e = e_sun / math.sqrt(1.0 + e_sun * e_sun)
    l_e = e_sun / (((1.0 + e_sun * e_sun) ** 1.5) * mu_e)
    eta_wb = math.atan(math.sqrt(l_e)) / (mu_e * math.sqrt(l_e))
    y_wb = math.sqrt(1.0 / (((1.0 + (eta_wb - 1.0)) ** 2 - 0.5) ** 2 - 0.25))
    s_wb_pc = (float(b["WB_REF_SEP_KAU"]) * 1.0e3 * au_m) / pc_m
    dv_wb = math.sqrt(1.0 + float(_chi(s_wb_pc, y_wb, 0.0, 0.0, 1.0, 1.0))) - 1.0
    dv_ref = math.sqrt(float(b["BANIK_QUMOND_SIMPLE_ETA"])) - 1.0
    banik_sig = (dv_wb / dv_ref - float(b["BANIK_ALPHA_GRAV"])) / float(b["BANIK_ALPHA_GRAV_ERR_PLUS"])

    # 3. SPARC 2, 10, 30 kpc
    f_master_sparc = [_f_m(float(rk) * 1.0e3) for rk in b["SPARC_RADII_KPC"]]

    # 4. Abell 1795 Kubo S_Kubo
    theta_a1795 = float(b["KT_A1795_KEV"]) / sp["kt_crit_kev"]
    s_kubo_a1795 = float(_chi(3.0e5, 0.5, 0.0, theta_a1795, 1.0, 1.0) / _chi(3.0e5, 0.5, 0.0, 0.0, 1.0, 1.0))

    # 5. EH98 S_8
    h0 = float(b["H0_PLANCK"])
    h = sp["h"]
    om_m = float(b["OMEGA_M_PLANCK"])
    om_l = float(b["OMEGA_L_PLANCK"])
    n_s = float(b["N_S_PLANCK"])
    sig8_cal = float(b["SIGMA8_LCDM_PLANCK"])

    k_h = np.geomspace(1.0e-4, 50.0, 480)
    k_mpc = k_h * h
    t_eh98, _ = _eh98_transfer_p4(k_mpc, b)
    x8 = k_h * 8.0
    w8 = 3.0 * (np.sin(x8) - x8 * np.cos(x8)) / (x8**3)
    ln_k = np.log(k_h)
    pk_raw = (k_h**n_s) * (t_eh98**2)
    pk_z0 = pk_raw * ((sig8_cal**2) / float(np.trapezoid(pk_raw * (w8**2) * (k_h**3) / (2.0 * math.pi**2), ln_k)))
    h0_mpc = h0 / (c_si * 1.0e-3)
    g_amb_mpc = math.sqrt(float(np.trapezoid(((1.5 * om_m * (h0_mpc**2) / k_mpc) ** 2) * pk_z0 * (k_h**3) / (2.0 * math.pi**2), ln_k)))
    y_amb_b = f_b_src * ((g_amb_mpc * c_si * c_si / mpc_m) / a0_si)

    k_h_o = np.geomspace(1.0e-3, 5.0, 96)
    k_mpc_o = k_h_o * h
    tk_o, _ = _eh98_transfer_p4(k_mpc_o, b)
    x8_o = k_h_o * 8.0
    w8_o = 3.0 * (np.sin(x8_o) - x8_o * np.cos(x8_o)) / (x8_o**3)
    ln_k_o = np.log(k_h_o)
    spec_o = (k_h_o ** (n_s + 2.0)) * (tk_o**2) * (w8_o**2) * k_h_o

    def _run_cosmo_ode(mode: str) -> np.ndarray:
        n_steps = 600
        a_init = 1.0e-3
        ln_a = np.linspace(math.log(a_init), 0.0, n_steps + 1)
        dlna = float(ln_a[1] - ln_a[0])
        dv = np.full_like(k_mpc_o, a_init)
        gv = np.full_like(k_mpc_o, a_init)

        def _rhs(lna_v: float, d_arr: np.ndarray, g_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            av = math.exp(lna_v)
            e2 = om_m / (av**3) + om_l
            ev = math.sqrt(e2)
            dlne = -1.5 * (om_m / (av**3)) / e2
            om_a = (om_m / (av**3)) / e2
            if mode == "lcdm":
                geff = np.ones_like(k_mpc_o)
            else:
                arg = max(-40.0, min(40.0, (av - a_cross) / da_wall))
                w_th = 0.5 * (1.0 + math.tanh(arg))
                sig_a = sp["sigma0_derived_kms"] / av
                kj2 = 1.5 * om_a * ((av * h0 * ev) / sig_a) ** 2
                jeans = 1.0 / (1.0 + (k_mpc_o**2) / kj2)
                chi_op = _chi(k_mpc_o * 1.0e-6, y_amb_b, 0.0, 0.0, av, f_b_src, fourier=True)
                geff = (1.0 - w_th) + w_th * ((1.0 - f_qh) + f_qh * jeans + chi_op)
            return g_arr, -(2.0 + dlne) * g_arr + 1.5 * om_a * geff * d_arr

        for i in range(n_steps):
            x0 = float(ln_a[i])
            k1d, k1g = _rhs(x0, dv, gv)
            k2d, k2g = _rhs(x0 + 0.5 * dlna, dv + 0.5 * dlna * k1d, gv + 0.5 * dlna * k1g)
            k3d, k3g = _rhs(x0 + 0.5 * dlna, dv + 0.5 * dlna * k2d, gv + 0.5 * dlna * k2g)
            k4d, k4g = _rhs(x0 + dlna, dv + dlna * k3d, gv + dlna * k3g)
            dv = dv + (dlna / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d)
            gv = gv + (dlna / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        return dv

    d_lcdm = _run_cosmo_ode("lcdm")
    d_vpft = _run_cosmo_ode("baryon_master")
    a_prim = (sig8_cal**2) / float(np.trapezoid(spec_o * (d_lcdm**2), ln_k_o))
    s8_vpft = math.sqrt(a_prim * float(np.trapezoid(spec_o * (d_vpft**2), ln_k_o))) * math.sqrt(om_m / 0.30)

    # 6. ISW
    isw_cv = (float(b["ETA_SLIP_EXCESS"]) * 1.15) / math.sqrt(2.0 / 5.0)
    passed_all6 = bool(
        dg_10au < float(b["CASSINI_DG_CEILING_SI"])
        and abs(banik_sig) < 0.5
        and min(f_master_sparc) > 0.9998
        and s_kubo_a1795 < 0.06
        and float(b["S8_KIDS_LEGACY"]) <= s8_vpft <= float(b["S8_PLANCK"])
        and isw_cv < 0.05
    )
    return {
        "l1_pc": float(l1_pc),
        "cassini_dg_10au_si": float(dg_10au),
        "gaia_banik_sigma": float(banik_sig),
        "sparc_f_master_2_10_30": [float(v) for v in f_master_sparc],
        "a1795_s_kubo": float(s_kubo_a1795),
        "eh98_s8": float(s8_vpft),
        "isw_l2_cv_sigma": float(isw_cv),
        "all_6_regimes_passed": passed_all6,
    }


def _mn_fields_torch(R: torch.Tensor, z: torch.Tensor, a_d: float, b_d: float) -> Tuple[torch.Tensor, torch.Tensor]:
    sb = torch.sqrt(z * z + b_d * b_d)
    B = a_d + sb
    D2 = R * R + B * B
    D = torch.sqrt(D2)
    D3 = D2 * D
    D5 = D3 * D2
    phi = -1.0 / D
    phi_R = R / D3
    phi_z = (B * z / sb) / D3
    phi_RR = (D2 - 3.0 * R * R) / D5
    phi_Rz = -3.0 * R * (B * z / sb) / D5
    dB = z / sb
    d2B = (b_d * b_d) / (sb * sb * sb)
    nz = B * dB
    dnz = dB * dB + B * d2B
    phi_zz = (dnz * D2 - 3.0 * nz * nz) / D5
    T_R = 4.0 * (phi_R * phi_RR + phi_z * phi_Rz)
    T_z = 4.0 * (phi_R * phi_Rz + phi_z * phi_zz)
    S_anti = 2.0 * phi * (phi_z * T_R - phi_R * T_z)
    return T_R, S_anti


def _solve_2d_dressing_mgcg_gpu(
    n: int,
    lam_reg: float,
    device: torch.device,
    a_d: float = 1.0,
    b_d: float = 0.25,
    r_max: float = 4.0,
    z_max: float = 4.0,
    tol: float = 1.0e-12,
    return_field: bool = False,
) -> Dict[str, Any]:
    """V-cycle Multigrid-Preconditioned Conjugate Gradient (MGCG) on GPU in IEEE-754 float64."""
    lam2 = lam_reg * lam_reg
    levels: List[Tuple[torch.Tensor, ...]] = []
    nc = n
    rhs_top = None
    RR_top = None
    hR_top = r_max / float(n)
    hZ_top = z_max / float(n)
    T_R_top = None
    S_anti_top = None

    while True:
        hR = r_max / float(nc)
        hZ = z_max / float(nc)
        Ri = torch.arange(1, nc, dtype=torch.float64, device=device) * hR
        Zi = torch.arange(1, nc, dtype=torch.float64, device=device) * hZ
        RR, ZZ = torch.meshgrid(Ri, Zi, indexing="ij")
        T_R, S_anti = _mn_fields_torch(RR, ZZ, a_d, b_d)
        invR2 = 1.0 / (hR * hR)
        invZ2 = 1.0 / (hZ * hZ)
        Rp = RR + 0.5 * hR
        Rm = RR - 0.5 * hR
        ce = torch.zeros_like(RR)
        cw = torch.zeros_like(RR)
        cn = torch.zeros_like(RR)
        cs = torch.zeros_like(RR)
        ce[:-1, :] = lam2 * invR2 * Rp[:-1, :]
        cw[1:, :] = lam2 * invR2 * Rm[1:, :]
        cn[:, :-1] = lam2 * invZ2 * RR[:, :-1]
        cs[:, 1:] = lam2 * invZ2 * RR[:, 1:]
        d0 = lam2 * (invR2 * (Rp + Rm) + 1.0 / RR + 2.0 * invZ2 * RR) + (T_R * T_R) / RR
        levels.append((d0, ce, cw, cn, cs))
        if nc == n:
            rhs_top = -T_R * S_anti
            RR_top = RR
            T_R_top = T_R
            S_anti_top = S_anti
        if (nc - 1) <= 10 or nc % 2 != 0:
            break
        nc = nc // 2

    assert rhs_top is not None and RR_top is not None and T_R_top is not None and S_anti_top is not None

    def _matvec(lvl: Tuple[torch.Tensor, ...], u: torch.Tensor) -> torch.Tensor:
        d, ce, cw, cn, cs = lvl
        out = d * u
        out[:-1, :] = out[:-1, :] - ce[:-1, :] * u[1:, :]
        out[1:, :] = out[1:, :] - cw[1:, :] * u[:-1, :]
        out[:, :-1] = out[:, :-1] - cn[:, :-1] * u[:, 1:]
        out[:, 1:] = out[:, 1:] - cs[:, 1:] * u[:, :-1]
        return out

    def _rb_smooth_fast(lvl: Tuple[torch.Tensor, ...], u: torch.Tensor, f: torch.Tensor, iters: int) -> torch.Tensor:
        d, ce, cw, cn, cs = lvl
        ni_l, nj_l = d.shape
        u = u.clone()
        for _ in range(iters):
            # Red: (0::2, 0::2) and (1::2, 1::2)
            for parity in (0, 1):
                nbr = torch.zeros_like(u)
                nbr[:-1, :] = nbr[:-1, :] + ce[:-1, :] * u[1:, :]
                nbr[1:, :] = nbr[1:, :] + cw[1:, :] * u[:-1, :]
                nbr[:, :-1] = nbr[:, :-1] + cn[:, :-1] * u[:, 1:]
                nbr[:, 1:] = nbr[:, 1:] + cs[:, 1:] * u[:, :-1]
                upd = (f + nbr) / d
                if parity == 0:
                    u[0::2, 0::2] = upd[0::2, 0::2]
                    u[1::2, 1::2] = upd[1::2, 1::2]
                else:
                    u[0::2, 1::2] = upd[0::2, 1::2]
                    u[1::2, 0::2] = upd[1::2, 0::2]
        return u

    def _restrict(r: torch.Tensor) -> torch.Tensor:
        return (
            0.25 * r[1::2, 1::2]
            + 0.125 * (r[0:-2:2, 1::2] + r[2::2, 1::2] + r[1::2, 0:-2:2] + r[1::2, 2::2])
            + 0.0625 * (r[0:-2:2, 0:-2:2] + r[2::2, 0:-2:2] + r[0:-2:2, 2::2] + r[2::2, 2::2])
        )

    def _prolong(ec: torch.Tensor, nfi: int, nfj: int) -> torch.Tensor:
        ef = torch.zeros((nfi, nfj), dtype=torch.float64, device=device)
        ef[1::2, 1::2] = ec
        ef[2:-1:2, 1::2] = 0.5 * (ec[:-1, :] + ec[1:, :])
        ef[0, 1::2] = 0.5 * ec[0, :]
        ef[-1, 1::2] = 0.5 * ec[-1, :]
        ef[1::2, 2:-1:2] = 0.5 * (ec[:, :-1] + ec[:, 1:])
        ef[1::2, 0] = 0.5 * ec[:, 0]
        ef[1::2, -1] = 0.5 * ec[:, -1]
        ef[2:-1:2, 2:-1:2] = 0.25 * (ec[:-1, :-1] + ec[1:, :-1] + ec[:-1, 1:] + ec[1:, 1:])
        ef[0, 2:-1:2] = 0.25 * (ec[0, :-1] + ec[0, 1:])
        ef[-1, 2:-1:2] = 0.25 * (ec[-1, :-1] + ec[-1, 1:])
        ef[2:-1:2, 0] = 0.25 * (ec[:-1, 0] + ec[1:, 0])
        ef[2:-1:2, -1] = 0.25 * (ec[:-1, -1] + ec[1:, -1])
        ef[0, 0] = 0.25 * ec[0, 0]
        ef[-1, 0] = 0.25 * ec[-1, 0]
        ef[0, -1] = 0.25 * ec[0, -1]
        ef[-1, -1] = 0.25 * ec[-1, -1]
        return ef

    def _vcycle(k: int, f: torch.Tensor) -> torch.Tensor:
        lvl = levels[k]
        if k == len(levels) - 1:
            return _rb_smooth_fast(lvl, torch.zeros_like(f), f, iters=30)
        u = _rb_smooth_fast(lvl, torch.zeros_like(f), f, iters=2)
        res = f - _matvec(lvl, u)
        ec = _vcycle(k + 1, _restrict(res))
        u = u + _prolong(ec, f.shape[0], f.shape[1])
        u = _rb_smooth_fast(lvl, u, f, iters=2)
        return u

    sol = torch.zeros_like(rhs_top)
    r = rhs_top.clone()
    rhs_norm = math.sqrt(float((rhs_top * rhs_top).sum().item()))
    z = _vcycle(0, r)
    p = z.clone()
    rz = float((r * z).sum().item())
    iters = 0
    rel = 1.0
    for it in range(1, 60):
        Ap = _matvec(levels[0], p)
        alpha = rz / max(float((p * Ap).sum().item()), 1.0e-30)
        sol = sol + alpha * p
        r = r - alpha * Ap
        rel = math.sqrt(float((r * r).sum().item())) / max(rhs_norm, 1.0e-30)
        iters = it
        if rel < tol:
            break
        z = _vcycle(0, r)
        rz_new = float((r * z).sum().item())
        p = z + (rz_new / max(rz, 1.0e-30)) * p
        rz = rz_new

    l2_norm = math.sqrt(float((sol * sol * RR_top).sum().item()) * hR_top * hZ_top)
    max_abs = float(sol.abs().max().item())

    # Bare peak-ring caustic (NG-IV.168b) across toroidal arch 0 < z < b_d / sqrt(2)
    z_arch = max(b_d / math.sqrt(2.0), 0.10)
    r_arch = max((a_d + b_d) / math.sqrt(2.0), 0.50)
    Ri_all = torch.arange(1, n, dtype=torch.float64, device=device) * hR_top
    Zi_all = torch.arange(1, n, dtype=torch.float64, device=device) * hZ_top
    RR2, ZZ2 = torch.meshgrid(Ri_all, Zi_all, indexing="ij")
    mask_ring = (RR2 >= 0.15 * r_arch) & (RR2 <= 1.5 * r_arch) & (ZZ2 >= 0.05 * z_arch) & (ZZ2 <= 0.95 * z_arch)
    tr_b = T_R_top[mask_ring]
    bare_band = (-RR2[mask_ring] * S_anti_top[mask_ring] / torch.where(tr_b.abs() > 1.0e-18, tr_b, torch.full_like(tr_b, 1.0e-18))).abs()
    bare_caustic_max = float(bare_band.max().item())

    out: Dict[str, Any] = {
        "n": int(n),
        "lam_reg": float(lam_reg),
        "cg_iters": int(iters),
        "rel_res": float(rel),
        "l2_norm": float(l2_norm),
        "max_abs": float(max_abs),
        "bare_caustic_max": float(bare_caustic_max),
        "caustic_amplification": float(bare_caustic_max / max(max_abs, 1.0e-30)),
    }
    if return_field:
        # Downsample 1536^2 slice cleanly to 192x192 (~295 KB) for checkpoint archive
        step = max(1, (n - 1) // 192)
        out["slice_r_phi"] = sol[::step, ::step].detach().cpu().numpy()
    return out


def _run_block_b_gpu(b: Dict[str, Any], sp: Dict[str, float], device: torch.device) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t_b0 = time.perf_counter()

    # --- B1: 3-grid (32^3, 64^3, 128^3) Smooth C^inf Kibble-Zurek Grain-Wall Homogenization ---
    rng_b = np.random.default_rng(11602)
    n_grains = 48
    seeds_np = rng_b.uniform(0.0, 1.0, size=(n_grains, 3))
    seeds_t = torch.from_numpy(seeds_np).to(device=device)
    gl_kink = 2.0 * math.sqrt(2.0) / 3.0
    k_perp = 1.0 + gl_kink
    k_para = 1.0 / k_perp
    keller_dykhne_err = abs(k_perp * k_para - 1.0)
    beta_v = 28.0

    def _solve_kz_hom(N: int, return_slice: bool = False) -> Dict[str, Any]:
        h = 1.0 / float(N)
        x = (torch.arange(N, dtype=torch.float64, device=device) + 0.5) * h
        X, Y, Z = torch.meshgrid(x, x, x, indexing="ij")
        coords = (X, Y, Z)

        # Two-pass chunked construction keeps peak VRAM tiny even at 128^3
        d2_min = torch.full((N, N, N), 1.0e30, dtype=torch.float64, device=device)
        for s0 in range(0, n_grains, 16):
            sg = seeds_t[s0:s0 + 16]
            d2_c = torch.zeros((N, N, N, sg.shape[0]), dtype=torch.float64, device=device)
            for j in range(3):
                ang = 2.0 * math.pi * (coords[j].unsqueeze(-1) - sg[:, j].view(1, 1, 1, -1))
                d2_c = d2_c + (1.0 - torch.cos(ang)) / (2.0 * math.pi * math.pi)
            d2_min = torch.minimum(d2_min, d2_c.min(dim=-1).values)

        Zsum = torch.zeros((N, N, N), dtype=torch.float64, device=device)
        mean_gd = [torch.zeros((N, N, N), dtype=torch.float64, device=device) for _ in range(3)]
        sum_ew2 = torch.zeros((N, N, N), dtype=torch.float64, device=device)
        for s0 in range(0, n_grains, 16):
            sg = seeds_t[s0:s0 + 16]
            d2_c = torch.zeros((N, N, N, sg.shape[0]), dtype=torch.float64, device=device)
            gd_c = []
            for j in range(3):
                ang = 2.0 * math.pi * (coords[j].unsqueeze(-1) - sg[:, j].view(1, 1, 1, -1))
                d2_c = d2_c + (1.0 - torch.cos(ang)) / (2.0 * math.pi * math.pi)
                gd_c.append(torch.sin(ang) / math.pi)
            ew = torch.exp(-beta_v * (d2_c - d2_min.unsqueeze(-1)))
            Zsum = Zsum + ew.sum(dim=-1)
            sum_ew2 = sum_ew2 + (ew * ew).sum(dim=-1)
            for j in range(3):
                mean_gd[j] = mean_gd[j] + (ew * gd_c[j]).sum(dim=-1)
        for j in range(3):
            mean_gd[j] = mean_gd[j] / Zsum
        w_seam = torch.clamp(2.0 * (1.0 - sum_ew2 / (Zsum * Zsum)), 0.0, 1.0)

        # Accumulate outer product sum_a (gpa_a tensor gpa_a)
        G_ij = [[torch.zeros((N, N, N), dtype=torch.float64, device=device) for _ in range(3)] for _ in range(3)]
        for s0 in range(0, n_grains, 16):
            sg = seeds_t[s0:s0 + 16]
            d2_c = torch.zeros((N, N, N, sg.shape[0]), dtype=torch.float64, device=device)
            gd_c = []
            for j in range(3):
                ang = 2.0 * math.pi * (coords[j].unsqueeze(-1) - sg[:, j].view(1, 1, 1, -1))
                d2_c = d2_c + (1.0 - torch.cos(ang)) / (2.0 * math.pi * math.pi)
                gd_c.append(torch.sin(ang) / math.pi)
            pa_c = torch.exp(-beta_v * (d2_c - d2_min.unsqueeze(-1))) / Zsum.unsqueeze(-1)
            gpa_c = [-beta_v * pa_c * (gd_c[j] - mean_gd[j].unsqueeze(-1)) for j in range(3)]
            for a in range(3):
                for b_i in range(a, 3):
                    val = (gpa_c[a] * gpa_c[b_i]).sum(dim=-1)
                    G_ij[a][b_i] = G_ij[a][b_i] + val
                    if a != b_i:
                        G_ij[b_i][a] = G_ij[b_i][a] + val
        g_norm2 = G_ij[0][0] + G_ij[1][1] + G_ij[2][2] + 1.0e-12

        K = torch.zeros((N, N, N, 3, 3), dtype=torch.float64, device=device)
        for a in range(3):
            K[..., a, a] = (1.0 - w_seam) + w_seam * k_para
            for b_i in range(3):
                K[..., a, b_i] = K[..., a, b_i] + w_seam * (k_perp - k_para) * (G_ij[a][b_i] / g_norm2)

        k_voigt = float((K[..., 0, 0] + K[..., 1, 1] + K[..., 2, 2]).mean().item()) / 3.0
        K_inv = torch.linalg.inv(K)
        k_reuss = 1.0 / (float((K_inv[..., 0, 0] + K_inv[..., 1, 1] + K_inv[..., 2, 2]).mean().item()) / 3.0)
        del K_inv

        Kf = [0.5 * (K[..., a, a] + torch.roll(K[..., a, a], -1, dims=a)) for a in range(3)]

        def _dp(f: torch.Tensor, ax: int) -> torch.Tensor:
            return (torch.roll(f, -1, dims=ax) - f) / h

        def _dm(f: torch.Tensor, ax: int) -> torch.Tensor:
            return (f - torch.roll(f, 1, dims=ax)) / h

        def _dc(f: torch.Tensor, ax: int) -> torch.Tensor:
            return (torch.roll(f, -1, dims=ax) - torch.roll(f, 1, dims=ax)) / (2.0 * h)

        def _apply_A(chi: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(chi)
            for a in range(3):
                out = out - _dm(Kf[a] * _dp(chi, a), a)
                for b_i in range(3):
                    if a != b_i:
                        out = out - _dc(K[..., a, b_i] * _dc(chi, b_i), a)
            return out

        kf = 2.0 * math.pi * torch.fft.fftfreq(N, d=h, dtype=torch.float64, device=device)
        kr = 2.0 * math.pi * torch.fft.rfftfreq(N, d=h, dtype=torch.float64, device=device)
        KX, KY, KZ = torch.meshgrid(kf, kf, kr, indexing="ij")
        lam_fd = (4.0 / (h * h)) * (torch.sin(0.5 * KX * h) ** 2 + torch.sin(0.5 * KY * h) ** 2 + torch.sin(0.5 * KZ * h) ** 2)
        lam_nz = torch.where(lam_fd > 0.0, lam_fd, torch.ones_like(lam_fd))
        k0_ref = 0.5 * (k_voigt + k_reuss)

        def _precond(r_arr: torch.Tensor) -> torch.Tensor:
            rh = torch.fft.rfftn(r_arr, dim=(-3, -2, -1))
            zh = torch.where(lam_fd > 0.0, rh / (k0_ref * lam_nz), torch.zeros_like(rh))
            return torch.fft.irfftn(zh, s=(N, N, N), dim=(-3, -2, -1))

        chis = []
        rhss = []
        max_rel_cg = 0.0
        for m in range(3):
            rhs = _dm(Kf[m], m)
            for a in range(3):
                if a != m:
                    rhs = rhs + _dc(K[..., a, m], a)
            rhs_n = math.sqrt(float((rhs * rhs).mean().item()))
            chi = torch.zeros((N, N, N), dtype=torch.float64, device=device)
            r = rhs.clone()
            z = _precond(r)
            p = z.clone()
            rz = float((r * z).sum().item())
            rel_c = 1.0
            for _ in range(55):
                Ap = _apply_A(p)
                al = rz / max(float((p * Ap).sum().item()), 1.0e-30)
                chi = chi + al * p
                r = r - al * Ap
                rel_c = math.sqrt(float((r * r).mean().item())) / max(rhs_n, 1.0e-30)
                if rel_c < 1.0e-12:
                    break
                z = _precond(r)
                rzn = float((r * z).sum().item())
                p = z + (rzn / max(rz, 1.0e-30)) * p
                rz = rzn
            max_rel_cg = max(max_rel_cg, rel_c)
            chis.append(chi)
            rhss.append(rhs)

        K_hom = np.zeros((3, 3), dtype=float)
        for m in range(3):
            for n_i in range(3):
                K_hom[m, n_i] = float(
                    K[..., m, n_i].mean().item()
                    - 0.5 * ((chis[m] * rhss[n_i]).mean().item() + (chis[n_i] * rhss[m]).mean().item())
                )
        kap_hom = float(np.trace(K_hom) / 3.0)
        aniso = float(np.max(np.abs(K_hom - kap_hom * np.eye(3))) / max(kap_hom, 1.0e-30))
        out_kz: Dict[str, Any] = {
            "N": int(N),
            "k_reuss": float(k_reuss),
            "kap_hom": float(kap_hom),
            "k_voigt": float(k_voigt),
            "aniso": float(aniso),
            "K_hom": K_hom.tolist(),
            "max_rel_cg": float(max_rel_cg),
            "seam_vol_frac": float(w_seam.mean().item()),
        }
        if return_slice:
            out_kz["slice_w_seam"] = w_seam[N // 2].detach().cpu().numpy()
            out_kz["slice_chi0"] = chis[0][N // 2].detach().cpu().numpy()
        return out_kz

    print("[F-08 Block B] Running 3D periodic Kibble-Zurek grain-wall homogenization (32^3, 64^3, 128^3)...", flush=True)
    kz32 = _solve_kz_hom(32)
    kz64 = _solve_kz_hom(64)
    kz128 = _solve_kz_hom(128, return_slice=True)
    p_hom = math.log2(abs(kz32["kap_hom"] - kz64["kap_hom"]) / max(abs(kz64["kap_hom"] - kz128["kap_hom"]), 1.0e-30))
    hom_drift = abs(kz64["kap_hom"] - kz128["kap_hom"]) / max(kz128["kap_hom"], 1.0e-30)
    print(f"[F-08 Block B] KZ 128^3 done (kap_hom={kz128['kap_hom']:.6f}, p_hom={p_hom:.3f})", flush=True)

    kap_hom_128 = kz128["kap_hom"]
    ell_4f_hom_spine_pc = math.sqrt(kap_hom_128) * sp["l_4f_0_spine_pc"]
    ell_4f_hom_bench_pc = math.sqrt(kap_hom_128) * sp["l_4f_0_bench_pc"]

    # Evaluate L8.1.24 6 gravitational regimes using homogenized ell_4F_hom_spine_pc!
    regimes_6_res = _eval_l8124_6regimes_with_ell(b, sp, ell_4f_hom_spine_pc)

    # --- B2: High-Res 384^2 -> 768^2 -> 1536^2 Zero-Proxy Spin-Connection Dressing & Weber Scaling ---
    print("[F-08 Block B] Running 1536^2 MGCG spin-connection dressing & Weber scaling...", flush=True)
    d_ngc = b["SPARC_MN_DISKS"][0]  # NGC2841_HSB
    c_kms = float(b["C_KMS"])
    g_kpc = 4.30091e-6

    b_a_ngc = float(d_ngc[3]) / float(d_ngc[2])
    rm_a_ngc = float(d_ngc[4]) / float(d_ngc[2])
    zm_a_ngc = float(d_ngc[5]) / float(d_ngc[2])
    lam_phys_ngc = (ell_4f_hom_spine_pc * 1.0e-3) / float(d_ngc[2])

    # 3-grid convergence at resolved lam_reg = 0.015 & exact zero-proxy lam_phys_ngc
    dr_res_runs = [_solve_2d_dressing_mgcg_gpu(ng, 0.015, device, a_d=1.0, b_d=b_a_ngc, r_max=rm_a_ngc, z_max=zm_a_ngc) for ng in (384, 768, 1536)]
    p_dress_res = math.log2(abs(dr_res_runs[0]["l2_norm"] - dr_res_runs[1]["l2_norm"]) / max(abs(dr_res_runs[1]["l2_norm"] - dr_res_runs[2]["l2_norm"]), 1.0e-30))
    drift_dress_res = abs(dr_res_runs[1]["l2_norm"] - dr_res_runs[2]["l2_norm"]) / dr_res_runs[2]["l2_norm"]

    dr_phys_runs = [
        _solve_2d_dressing_mgcg_gpu(ng, lam_phys_ngc, device, a_d=1.0, b_d=b_a_ngc, r_max=rm_a_ngc, z_max=zm_a_ngc, return_field=(ng == 1536))
        for ng in (384, 768, 1536)
    ]
    p_dress_phys = math.log2(abs(dr_phys_runs[0]["l2_norm"] - dr_phys_runs[1]["l2_norm"]) / max(abs(dr_phys_runs[1]["l2_norm"] - dr_phys_runs[2]["l2_norm"]), 1.0e-30))
    drift_dress_phys = abs(dr_phys_runs[1]["l2_norm"] - dr_phys_runs[2]["l2_norm"]) / dr_phys_runs[2]["l2_norm"]

    # Weber boundary-layer scaling exponent alpha_weber across lam in {0.008, 0.004, 0.002, 0.001} on 1536^2
    weber_lams = (0.008, 0.004, 0.002, 0.001)
    weber_max = []
    for wl in weber_lams:
        wr = _solve_2d_dressing_mgcg_gpu(1536, wl, device, a_d=1.0, b_d=b_a_ngc, r_max=rm_a_ngc, z_max=zm_a_ngc)
        weber_max.append(wr["max_abs"])
    alpha_weber = float(-np.polyfit(np.log(np.array(weber_lams)), np.log(np.array(weber_max)), 1)[0])

    # Evaluate all 3 SPARC disks at their exact zero-proxy lam_reg_phys = ell_4F_hom / R_d on 1536^2
    sparc_phys_results: Dict[str, Any] = {}
    for idx_d, (name, m_d, a_kpc, b_kpc, r_max_kpc, z_max_kpc) in enumerate(b["SPARC_MN_DISKS"]):
        eps_phi = (g_kpc * float(m_d) / float(a_kpc)) / (c_kms * c_kms)
        lam_p = (ell_4f_hom_spine_pc * 1.0e-3) / float(a_kpc)
        if idx_d == 0:
            run_1536 = dr_phys_runs[2]
        else:
            run_1536 = _solve_2d_dressing_mgcg_gpu(1536, lam_p, device, a_d=1.0, b_d=float(b_kpc) / float(a_kpc), r_max=float(r_max_kpc) / float(a_kpc), z_max=float(z_max_kpc) / float(a_kpc))
        r_phi_rad = (eps_phi * eps_phi) * float(run_1536["max_abs"])
        sparc_phys_results[name] = {
            "lam_reg_phys": float(lam_p),
            "eps_phi": float(eps_phi),
            "dimless_max_r_phi": float(run_1536["max_abs"]),
            "phys_max_r_phi_rad": float(r_phi_rad),
            "backreaction_dT_over_T": float(r_phi_rad * r_phi_rad),
            "bare_caustic_max": float(run_1536["bare_caustic_max"]),
            "caustic_amplification": float(run_1536["caustic_amplification"]),
        }
    print(f"[F-08 Block B] 1536^2 spin dressing done (alpha_weber={alpha_weber:.3f})", flush=True)

    # NG-IV.168b: monotonic caustic blowup on bare (384 -> 768 -> 1536)
    bare_caustics_ngc = [r["bare_caustic_max"] for r in dr_phys_runs]
    ng168b_monotone_blowup = bool(bare_caustics_ngc[0] <= bare_caustics_ngc[1] <= bare_caustics_ngc[2] and dr_phys_runs[2]["caustic_amplification"] > 1.0e4)

    summary_b = {
        "kz_3d_homogenization": {
            "grids": [32, 64, 128],
            "k_perp_wall": float(k_perp),
            "k_para_wall": float(k_para),
            "keller_dykhne_err": float(keller_dykhne_err),
            "runs": [
                {k: v for k, v in r.items() if not k.startswith("slice_")}
                for r in (kz32, kz64, kz128)
            ],
            "p_hom": float(p_hom),
            "fine_rel_drift": float(hom_drift),
            "kap_coh_hom": float(kap_hom_128),
            "k_reuss_128": float(kz128["k_reuss"]),
            "k_voigt_128": float(kz128["k_voigt"]),
            "aniso_128": float(kz128["aniso"]),
            "ell_4f_hom_spine_pc": float(ell_4f_hom_spine_pc),
            "ell_4f_hom_bench_pc": float(ell_4f_hom_bench_pc),
        },
        "l8124_6regimes_homogenized": regimes_6_res,
        "spin_dressing_1536": {
            "grids": [[g, g] for g in (384, 768, 1536)],
            "resolved_lam015": {
                "p_dress": float(p_dress_res),
                "fine_drift": float(drift_dress_res),
                "l2_norms": [r["l2_norm"] for r in dr_res_runs],
            },
            "phys_ngc2841_convergence": {
                "lam_phys": float(lam_phys_ngc),
                "p_dress": float(p_dress_phys),
                "fine_drift": float(drift_dress_phys),
                "l2_norms": [r["l2_norm"] for r in dr_phys_runs],
                "cg_iters": [r["cg_iters"] for r in dr_phys_runs],
            },
            "weber_scaling": {
                "lams": list(weber_lams),
                "max_abs": weber_max,
                "alpha_weber": float(alpha_weber),
            },
            "sparc_zero_proxy_1536": sparc_phys_results,
            "ng168b_bare_caustic_by_grid": bare_caustics_ngc,
            "ng168b_monotone_blowup": ng168b_monotone_blowup,
        },
        "elapsed_b_sec": round(time.perf_counter() - t_b0, 2),
    }
    arrays_b = {
        "b_kz_w_seam_128": kz128["slice_w_seam"],
        "b_kz_chi0_128": kz128["slice_chi0"],
        "b_dress_r_phi_1536_ds": dr_phys_runs[2]["slice_r_phi"],
    }
    return summary_b, arrays_b


# =============================================================================
# 4. BLOCK C: UNSEEDED 256^3 MULTI-GRAIN 3D COMPRESSIBLE NS-MADELUNG COARSENING
# =============================================================================
def _build_block_c_noise_master(seed: int = 11603) -> Tuple[np.ndarray, int]:
    """Deterministic isotropic broadband white noise over 0.02 < k^2 and |k| <= 2.40 (M_cell=4)."""
    M_cell = 4
    N0 = 32
    L = 2.0 * math.pi * M_cell
    dx = L / float(N0)
    kf = 2.0 * math.pi * np.fft.fftfreq(N0, d=dx)
    kr = 2.0 * math.pi * np.fft.rfftfreq(N0, d=dx)
    KX, KY, KZ = np.meshgrid(kf, kf, kr, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K_abs = np.sqrt(K2)
    rng = np.random.default_rng(seed)
    nh = np.fft.rfftn(rng.standard_normal((N0, N0, N0)), axes=(0, 1, 2))
    mask = (K2 > 0.02) & (K_abs <= 2.40) & (KZ < math.pi / dx)
    nh = np.where(mask, nh, 0.0 + 0j)
    nh[0, 0, 0] = 0.0 + 0j
    dr0 = np.fft.irfftn(nh, s=(N0, N0, N0), axes=(0, 1, 2))
    nh_norm = nh / max(float(np.std(dr0)), 1.0e-30)
    return nh_norm, N0


def _embed_block_c_noise(N: int, nh_master: np.ndarray, N0: int, device: torch.device) -> torch.Tensor:
    out_h = np.zeros((N, N, N // 2 + 1), dtype=np.complex128)
    half0 = 12  # covers |n| <= 12 < N0//2 = 16 and < N//3 for N >= 64
    for ix in range(-half0, half0 + 1):
        ix0 = ix % N0
        ixd = ix % N
        for iy in range(-half0, half0 + 1):
            iy0 = iy % N0
            iyd = iy % N
            out_h[ixd, iyd, :half0 + 1] = nh_master[ix0, iy0, :half0 + 1]
    scale = (float(N) / float(N0)) ** 3
    arr = np.fft.irfftn(out_h * scale, s=(N, N, N), axes=(0, 1, 2))
    return torch.from_numpy(arr).to(device=device)


def _run_ns_madelung_single(
    N: int,
    n_steps: int,
    nh_master: np.ndarray,
    N0_c: int,
    device: torch.device,
    c_sp2: float = 4.26,
    w3: float = 1.20,
    nu_s: float = 0.45,
    gam_u: float = 1.25,
    capture_spec: bool = False,
) -> Dict[str, Any]:
    M_cell = 4
    L = 2.0 * math.pi * M_cell
    T_end = 12.0
    D_vpft = 1.0
    kap_Y = 4.0 * (D_vpft**2)
    k_star = (kap_Y / (D_vpft**2)) ** 0.25
    u4 = 48.0
    c_osm_stab = 3.5 * (D_vpft**2)
    c_stab = 4.0 * (D_vpft**2)

    dt = T_end / float(n_steps)
    dt2 = (2.0 / 3.0) * dt
    dx = L / float(N)
    kf = 2.0 * math.pi * torch.fft.fftfreq(N, d=dx, dtype=torch.float64, device=device)
    kr = 2.0 * math.pi * torch.fft.rfftfreq(N, d=dx, dtype=torch.float64, device=device)
    KX, KY, KZ = torch.meshgrid(kf, kf, kr, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K_abs = torch.sqrt(K2)
    K2_nz = torch.where(K2 > 0.0, K2, torch.ones_like(K2))
    k_nyq = math.pi / dx
    deal = ((KX.abs() <= (2.0 / 3.0) * k_nyq) & (KY.abs() <= (2.0 / 3.0) * k_nyq) & (KZ.abs() <= (2.0 / 3.0) * k_nyq)).to(torch.float64)
    wt_z = torch.full((N // 2 + 1,), 2.0, dtype=torch.float64, device=device)
    wt_z[0] = 1.0
    wt_z[-1] = 1.0
    wt3 = wt_z.view(1, 1, -1)

    dr0 = _embed_block_c_noise(N, nh_master, N0_c, device)
    rho = 1.0 + 0.015 * (dr0 - dr0.mean())

    x = torch.arange(N, dtype=torch.float64, device=device) * dx
    X, Y, Z = torch.meshgrid(x, x, x, indexing="ij")
    kc = 1.0 / float(M_cell)
    ux = 0.02 * (torch.sin(kc * X) * torch.cos(kc * Y) - torch.sin(kc * Y) * torch.cos(kc * Z))
    uy = 0.02 * (-torch.cos(kc * X) * torch.sin(kc * Y) + torch.sin(kc * Z) * torch.cos(kc * X))
    uz = 0.02 * (torch.cos(kc * Y) * torch.sin(kc * Z) - torch.cos(kc * X) * torch.sin(kc * Z))

    C_imp = c_osm_stab * K2 + torch.where(K2 > 0.0, kap_Y / K2_nz, torch.zeros_like(K2)) + c_stab
    alpha_u1 = 1.0 + dt * (gam_u + nu_s * K2)
    schur1 = 1.0 + (dt * dt * K2 * C_imp) / alpha_u1
    alpha_u2 = 1.0 + dt2 * (gam_u + nu_s * K2)
    schur2 = 1.0 + (dt2 * dt2 * K2 * C_imp) / alpha_u2

    fund_mask = (K_abs > 0.0) & (K_abs <= 1.35 * k_star)
    ring_mask = (K_abs >= 0.78 * k_star) & (K_abs <= 1.22 * k_star)

    def _measure(r_f: torch.Tensor, ux_f: torch.Tensor, uy_f: torch.Tensor, uz_f: torch.Tensor) -> Tuple[float, float, float, float, float, float]:
        sr = torch.sqrt(torch.clamp(r_f, min=1.0e-6))
        srh = torch.fft.rfftn(sr, dim=(-3, -2, -1)) * deal
        dr = r_f - 1.0
        drh = torch.fft.rfftn(dr, dim=(-3, -2, -1)) * deal
        gx = torch.fft.irfftn(1j * KX * srh, s=(N, N, N), dim=(-3, -2, -1))
        gy = torch.fft.irfftn(1j * KY * srh, s=(N, N, N), dim=(-3, -2, -1))
        gz = torch.fft.irfftn(1j * KZ * srh, s=(N, N, N), dim=(-3, -2, -1))
        e_tot = (
            0.5 * float((r_f * (ux_f * ux_f + uy_f * uy_f + uz_f * uz_f)).mean().item())
            + 2.0 * (D_vpft**2) * float((gx * gx + gy * gy + gz * gz).mean().item())
            + 0.5 * kap_Y * float((wt3 * torch.where(K2 > 0.0, (drh.abs() ** 2) / K2_nz, torch.zeros_like(K2))).sum().item()) / float(N**6)
            + float((-0.5 * c_sp2 * dr * dr - (w3 / 6.0) * (dr**3) + (u4 / 24.0) * (dr**4)).mean().item())
        )
        pwr = wt3 * (drh.abs() ** 2)
        pwr[0, 0, 0] = 0.0
        pf = pwr * fund_mask
        sig_w = math.sqrt(float((((K2 - k_star * k_star) ** 2) * pf).sum().item()) / max(float(pf.sum().item()), 1.0e-30)) / (2.0 * k_star)
        xi_d = 2.0 * math.pi / max(sig_w, 1.0e-12)
        sfrac = float((pwr * ring_mask).sum().item()) / max(float(pwr.sum().item()), 1.0e-30)

        uhx_m = torch.fft.rfftn(ux_f, dim=(-3, -2, -1))
        uhy_m = torch.fft.rfftn(uy_f, dim=(-3, -2, -1))
        uhz_m = torch.fft.rfftn(uz_f, dim=(-3, -2, -1))
        omx_m = torch.fft.irfftn(1j * (KY * uhz_m - KZ * uhy_m), s=(N, N, N), dim=(-3, -2, -1))
        omy_m = torch.fft.irfftn(1j * (KZ * uhx_m - KX * uhz_m), s=(N, N, N), dim=(-3, -2, -1))
        omz_m = torch.fft.irfftn(1j * (KX * uhy_m - KY * uhx_m), s=(N, N, N), dim=(-3, -2, -1))
        htot = float((ux_f * omx_m + uy_f * omy_m + uz_f * omz_m).mean().item())
        mass_err = abs(float(r_f.mean().item()) - 1.0)
        return e_tot, xi_d, sfrac, htot, mass_err, sig_w

    E0, xi0, _, htot0, _, _ = _measure(rho, ux, uy, uz)
    xi_trace = [(0.0, xi0)]
    snap_every = max(1, n_steps // 6)
    dr = rho - 1.0
    init_h = torch.fft.rfftn(torch.stack((dr, ux, uy, uz), dim=0), dim=(-3, -2, -1)) * deal
    drh, uhx, uhy, uhz = init_h[0], init_h[1], init_h[2], init_h[3]

    drh_p = drh
    uhx_p = uhx
    uhy_p = uhy
    uhz_p = uhz
    Rux_p = torch.zeros_like(uhx)
    Ruy_p = torch.zeros_like(uhy)
    Ruz_p = torch.zeros_like(uhz)
    Rrho_p = torch.zeros_like(drh)

    for st in range(n_steps):
        sr = torch.sqrt(torch.clamp(rho, min=1.0e-6))
        srh = torch.fft.rfftn(sr, dim=(-3, -2, -1)) * deal
        mu_osm = -2.0 * (D_vpft**2) * (torch.fft.irfftn(-K2 * srh, s=(N, N, N), dim=(-3, -2, -1)) / sr)
        mu_loc = -c_sp2 * dr - 0.5 * w3 * dr * dr + (u4 / 6.0) * (dr**3)
        mur = (
            torch.fft.rfftn(mu_osm + (mu_loc - c_stab * dr), dim=(-3, -2, -1))
            - c_osm_stab * K2 * drh
        ) * deal

        om_vec = torch.fft.irfftn(
            1j * torch.stack((KY * uhz - KZ * uhy, KZ * uhx - KX * uhz, KX * uhy - KY * uhx), dim=0),
            s=(N, N, N),
            dim=(-3, -2, -1),
        )
        omx, omy, omz = om_vec[0], om_vec[1], om_vec[2]
        cf_h = torch.fft.rfftn(_ns_madelung_nonlin_jit(dr, ux, uy, uz, omx, omy, omz), dim=(-3, -2, -1)) * deal
        keh_mur = cf_h[3] + mur
        Rux = (cf_h[0] - 1j * KX * keh_mur) * deal
        Ruy = (cf_h[1] - 1j * KY * keh_mur) * deal
        Ruz = (cf_h[2] - 1j * KZ * keh_mur) * deal
        Rrho = -1j * (KX * cf_h[4] + KY * cf_h[5] + KZ * cf_h[6])
        Rrho[0, 0, 0] = 0.0 + 0j

        if st == 0:
            uxs = uhx + dt * Rux
            uys = uhy + dt * Ruy
            uzs = uhz + dt * Ruz
            drn = ((drh + dt * Rrho) - (dt / alpha_u1) * 1j * (KX * uxs + KY * uys + KZ * uzs)) / schur1 * deal
            drn[0, 0, 0] = 0.0 + 0j
            uhxn = (uxs - 1j * KX * dt * C_imp * drn) / alpha_u1 * deal
            uhyn = (uys - 1j * KY * dt * C_imp * drn) / alpha_u1 * deal
            uhzn = (uzs - 1j * KZ * dt * C_imp * drn) / alpha_u1 * deal
        else:
            ux_b = (4.0 / 3.0) * uhx - (1.0 / 3.0) * uhx_p + dt2 * (2.0 * Rux - Rux_p)
            uy_b = (4.0 / 3.0) * uhy - (1.0 / 3.0) * uhy_p + dt2 * (2.0 * Ruy - Ruy_p)
            uz_b = (4.0 / 3.0) * uhz - (1.0 / 3.0) * uhz_p + dt2 * (2.0 * Ruz - Ruz_p)
            dr_b = (4.0 / 3.0) * drh - (1.0 / 3.0) * drh_p + dt2 * (2.0 * Rrho - Rrho_p)
            drn = (dr_b - (dt2 / alpha_u2) * 1j * (KX * ux_b + KY * uy_b + KZ * uz_b)) / schur2 * deal
            drn[0, 0, 0] = 0.0 + 0j
            uhxn = (ux_b - 1j * KX * dt2 * C_imp * drn) / alpha_u2 * deal
            uhyn = (uy_b - 1j * KY * dt2 * C_imp * drn) / alpha_u2 * deal
            uhzn = (uz_b - 1j * KZ * dt2 * C_imp * drn) / alpha_u2 * deal

        drh_p, uhx_p, uhy_p, uhz_p = drh, uhx, uhy, uhz
        Rux_p, Ruy_p, Ruz_p, Rrho_p = Rux, Ruy, Ruz, Rrho
        drh, uhx, uhy, uhz = drn, uhxn, uhyn, uhzn

        real_out = torch.fft.irfftn(torch.stack((drh, uhx, uhy, uhz), dim=0), s=(N, N, N), dim=(-3, -2, -1))
        dr, ux, uy, uz = real_out[0], real_out[1], real_out[2], real_out[3]
        rho = 1.0 + dr

        if (st + 1) % snap_every == 0:
            _, xit, _, _, _, _ = _measure(rho, ux, uy, uz)
            xi_trace.append(((st + 1) * dt, xit))
        if N == 256 and (st + 1) % 320 == 0:
            print(f"[F-08 Block C] 256^3 NS-Madelung step {st + 1}/{n_steps}", flush=True)

    Ef, xif, sfrac, htotf, mass_err, _ = _measure(rho, ux, uy, uz)
    ts_pos = np.array([p[0] for p in xi_trace[1:]], dtype=float)
    xis_pos = np.array([p[1] for p in xi_trace[1:]], dtype=float)
    alpha_coarsen = float(np.polyfit(np.log(ts_pos), np.log(xis_pos), 1)[0])
    mono_xi = all(xis_pos[j + 1] > xis_pos[j] for j in range(len(xis_pos) - 1))

    out_ns: Dict[str, Any] = {
        "N": int(N),
        "n_steps": int(n_steps),
        "dt": float(dt),
        "E0": float(E0),
        "Ef": float(Ef),
        "xi0": float(xi0),
        "xif": float(xif),
        "xi_ratio": float(xif / xi0),
        "xi_trace": xi_trace,
        "monotone_coarsening": bool(mono_xi),
        "alpha_coarsen": float(alpha_coarsen),
        "shell_frac": float(sfrac),
        "htot0": float(htot0),
        "htotf": float(htotf),
        "mass_err": float(mass_err),
        "rho_min": float(rho.min().item()),
        "rho_max": float(rho.max().item()),
    }
    if capture_spec:
        dr_f = rho - 1.0
        drh_f = torch.fft.rfftn(dr_f, dim=(-3, -2, -1)) * deal
        pwr_f = wt3 * (drh_f.abs() ** 2)
        pwr_f[0, 0, 0] = 0.0
        kbins = torch.linspace(0.2, 3.2, 40, dtype=torch.float64, device=device)
        sk_spec = np.array([float(pwr_f[(K_abs >= kbins[j]) & (K_abs < kbins[j + 1])].sum().item()) for j in range(39)], dtype=float)
        out_ns["rho_mid_256"] = rho[N // 2].detach().cpu().numpy()
        out_ns["k_bins"] = (0.5 * (kbins[:-1] + kbins[1:])).detach().cpu().numpy()
        out_ns["sk_spec"] = sk_spec
    return out_ns


def _run_block_c1_gpu(device: torch.device) -> Dict[str, Any]:
    t_b0 = time.perf_counter()
    nh_master, N0_c = _build_block_c_noise_master(seed=11603)
    k_star = (4.0) ** 0.25

    print("[F-08 Block C1] Starting SBDF2 64^3, 128^3, and 128^3 w3=0 / pinned stasis foils...", flush=True)
    c64 = _run_ns_madelung_single(64, 240, nh_master, N0_c, device)
    print(f"[F-08 Block C1] 64^3 done (xi_ratio={c64['xi_ratio']:.3f})", flush=True)
    c128 = _run_ns_madelung_single(128, 480, nh_master, N0_c, device)
    print(f"[F-08 Block C1] 128^3 done (xi_ratio={c128['xi_ratio']:.3f})", flush=True)
    c128_w3_0 = _run_ns_madelung_single(128, 480, nh_master, N0_c, device, w3=0.0)
    c128_pinned = _run_ns_madelung_single(128, 480, nh_master, N0_c, device, nu_s=50.0, gam_u=500.0)
    print("[F-08 Block C1] 128^3 w3=0 and pinned stasis foils done.", flush=True)
    return {
        "k_star": float(k_star),
        "c64": c64,
        "c128": c128,
        "c128_w3_0": c128_w3_0,
        "c128_pinned": c128_pinned,
        "elapsed_c1_sec": round(time.perf_counter() - t_b0, 2),
    }


def _run_block_c2_gpu(st_c1: Dict[str, Any], device: torch.device) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t_b0 = time.perf_counter()
    nh_master, N0_c = _build_block_c_noise_master(seed=11603)
    c64 = st_c1["c64"]
    c128 = st_c1["c128"]
    c128_w3_0 = st_c1["c128_w3_0"]
    c128_pinned = st_c1["c128_pinned"]

    print("[F-08 Block C2] Starting SBDF2 256^3 NS-Madelung coarsening (960 steps)...", flush=True)
    c256 = _run_ns_madelung_single(256, 960, nh_master, N0_c, device, capture_spec=True)
    print(f"[F-08 Block C2] 256^3 done (xi_ratio={c256['xi_ratio']:.3f})", flush=True)

    e12 = abs(c128["xif"] - c64["xif"])
    e23 = abs(c256["xif"] - c128["xif"])
    p_nsm_xi = math.log2(max(e12, 1.0e-30) / max(e23, 1.0e-30))
    drift_nsm_xi = e23 / max(abs(c256["xif"]), 1.0e-30)

    e12_e = abs(c128["Ef"] - c64["Ef"])
    e23_e = abs(c256["Ef"] - c128["Ef"])
    p_nsm_e = math.log2(max(e12_e, 1.0e-30) / max(e23_e, 1.0e-30))
    drift_nsm_e = e23_e / max(abs(c256["Ef"]), 1.0e-30)

    c256_slim = {k: v for k, v in c256.items() if k not in ("rho_mid_256", "k_bins", "sk_spec")}
    summary_c = {
        "grids": [64, 128, 256],
        "n_steps": [240, 480, 960],
        "k_star": float(st_c1["k_star"]),
        "p_nsm_xi": float(p_nsm_xi),
        "drift_nsm_xi": float(drift_nsm_xi),
        "p_nsm_e": float(p_nsm_e),
        "drift_nsm_e": float(drift_nsm_e),
        "runs": [c64, c128, c256_slim],
        "finest_256": c256_slim,
        "w3_0_foil_128": {
            "Ef": c128_w3_0["Ef"],
            "Ef_w3_120_128": c128["Ef"],
            "cubic_bcc_gain": float(c128_w3_0["Ef"] - c128["Ef"]),
            "shell_frac": c128_w3_0["shell_frac"],
        },
        "pinned_stasis_foil_128": {
            "xi0": c128_pinned["xi0"],
            "xif": c128_pinned["xif"],
            "xi_ratio": c128_pinned["xi_ratio"],
        },
        "elapsed_c_sec": round(float(st_c1["elapsed_c1_sec"]) + (time.perf_counter() - t_b0), 2),
    }
    arrays_c = {
        "c_rho_mid_256": c256["rho_mid_256"],
        "c_k_bins_256": c256["k_bins"],
        "c_sk_spec_256": c256["sk_spec"],
        "c_xi_trace_t": np.array([p[0] for p in c256["xi_trace"]], dtype=float),
        "c_xi_trace_vals": np.array([p[1] for p in c256["xi_trace"]], dtype=float),
    }
    return summary_c, arrays_c


def _run_block_c_gpu(device: torch.device) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    st_c1 = _run_block_c1_gpu(device)
    return _run_block_c2_gpu(st_c1, device)


def _finalize_f08_outputs(
    out_dir: Path,
    gpu_model: str,
    comp_cap: str,
    tot_vram_gb: float,
    peak_vram_gb: float,
    sp: Dict[str, float],
    sum_a: Dict[str, Any],
    arr_a: Dict[str, np.ndarray],
    sum_b: Dict[str, Any],
    arr_b: Dict[str, np.ndarray],
    sum_c: Dict[str, Any],
    arr_c: Dict[str, np.ndarray],
    wall_sec: float,
) -> Dict[str, Any]:
    ckpt_path = out_dir / "f08_preheating_grainwall_checkpoints.npz"
    all_arrays = {**arr_a, **arr_b, **arr_c}
    np.savez_compressed(ckpt_path, **all_arrays)
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    ckpt_bytes = ckpt_path.stat().st_size

    arrays_finite_ok = bool(all(np.all(np.isfinite(arr)) for arr in all_arrays.values()) and ckpt_bytes > 200_000)

    fa = sum_a["finest_256"]
    dl = sum_a["derived_dynamic_lock"]
    wk = sum_a["wkb2_cross_check"]
    s11 = sum_a["symplectic_11comp_lattice"]
    cn1 = sum_a["cosmo_confrontation"]["N_1_kr_only"]
    cn11 = sum_a["cosmo_confrontation"]["N_11_wkb2"]
    nga = sum_a["ng168a_unpinned_scalar_nogo"]

    kz = sum_b["kz_3d_homogenization"]
    r6 = sum_b["l8124_6regimes_homogenized"]
    sd = sum_b["spin_dressing_1536"]
    sp_res = sd["sparc_zero_proxy_1536"]

    fc = sum_c["finest_256"]
    w3f = sum_c["w3_0_foil_128"]
    pf = sum_c["pinned_stasis_foil_128"]

    gates = {
        "spinodal_3grid_convergence_ok": bool(1.80 <= sum_a["p_preheat"] <= 2.30 and sum_a["fine_rel_drift"] < 5.0e-3),
        "crystallization_lock_complete_ok": bool(
            abs(fa["psi_abs_mean"] - 1.0) < 1.0e-8
            and fa["one_minus_f_kr"] < 1.0e-15
            and fa["w_eff_final"] > 0.999999
            and fa["max_bianchi_res"] < 1.0e-4
            and fa["eps_m"] < 1.0e-18 < float(BENCHMARKS["EPS_M_CRITICAL_ACT"])
        ),
        "dynamic_lock_params_derived_ok": bool(
            1.80 <= dl["gamma0_dyn"] <= 2.40
            and -0.35 <= dl["phi_c_dyn"] <= 0.35
            and 0.02 <= dl["w_c_dyn"] <= 0.12
        ),
        "symplectic_11comp_wkb_and_pgw_ok": bool(
            s11["det_J_symplectic"] == 1.0
            and s11["max_nk_t0_err"] < 1.0e-10
            and s11["rescatter_rel_diff"] < 0.15
            and wk["wronskian_err"] < 1.0e-5
            and 0.0 <= wk["uv_drop_ratio"] < 1.0e-5
            and cn1["dneff_pgw"] > 0.50 > float(BENCHMARKS["DNEFF_BBN_MAX"])
            and 4.5e6 <= cn11["t_dom_gev"] <= 1.5e7
            and 0.9685 <= cn11["n_s"] <= 0.9692
            and abs(cn11["act_pull_sigma"]) < 1.75
            and 0.05 <= cn11["dneff_pgw"] <= float(BENCHMARKS["DNEFF_BBN_MAX"])
            and 0.05 <= sum_a["cosmo_confrontation"]["N_11_symplectic_3d"]["dneff_pgw"] <= float(BENCHMARKS["DNEFF_BBN_MAX"])
        ),
        "ng168a_unpinned_scalar_nogo_ok": bool(
            nga["eps_m_unpinned"] > 0.25 > float(BENCHMARKS["EPS_M_CRITICAL_ACT"])
            and nga["suppression_vs_locked"] > 1.0e10
        ),
        "kz_grainwall_3grid_homogenization_ok": bool(
            1.75 <= kz["p_hom"] <= 2.25
            and kz["k_reuss_128"] < kz["kap_coh_hom"] < kz["k_voigt_128"]
            and 0.88 <= kz["kap_coh_hom"] <= 0.96
            and kz["aniso_128"] < 0.05
        ),
        "keller_dykhne_and_6regime_l8124_ok": bool(
            kz["keller_dykhne_err"] < 1.0e-14 and r6["all_6_regimes_passed"]
        ),
        "spin_dressing_3grid_and_weber_scaling_ok": bool(
            1.85 <= sd["resolved_lam015"]["p_dress"] <= 2.25
            and 1.85 <= sd["phys_ngc2841_convergence"]["p_dress"] <= 2.25
            and 0.42 <= sd["weber_scaling"]["alpha_weber"] <= 0.58
        ),
        "zero_proxy_physical_sparc_dressing_and_ng168b_ok": bool(
            all(
                v["phys_max_r_phi_rad"] < 1.0e-10 and v["backreaction_dT_over_T"] < 1.0e-20
                for v in sp_res.values()
            )
            and sd["ng168b_monotone_blowup"]
        ),
        "ns_madelung_3grid_mass_and_helicity_ok": bool(
            1.50 <= sum_c["p_nsm_xi"] <= 2.75
            and 1.50 <= sum_c["p_nsm_e"] <= 2.50
            and sum_c["drift_nsm_xi"] < 0.01
            and fc["mass_err"] < 1.0e-13
            and abs(fc["htotf"]) < 1.0e-12
        ),
        "unseeded_bcc_condensation_and_coarsening_ok": bool(
            fc["Ef"] < 0.0 < fc["E0"]
            and sum_c["runs"][1]["Ef"] < w3f["Ef"]
            and fc["shell_frac"] > 0.85
            and fc["monotone_coarsening"]
            and fc["xi_ratio"] > 3.0
            and 0.20 <= fc["alpha_coarsen"] <= 0.65
            and pf["xi_ratio"] < 1.25
        ),
        "checkpoint_and_outputs_finite_ok": arrays_finite_ok,
    }

    summary = {
        "job_id": BENCHMARKS["JOB_ID"],
        "status": "PASS" if all(gates.values()) else "PARTIAL_INSPECT",
        "git_commit_ref": BENCHMARKS["GIT_COMMIT_REF"],
        "gpu_model": gpu_model,
        "compute_capability": comp_cap,
        "total_vram_gb": tot_vram_gb,
        "peak_vram_allocated_gb": peak_vram_gb,
        "fp_precision": "float64/complex128",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "random_seeds": {"block_a": 11601, "block_a_rad": 11611, "block_b": 11602, "block_c": 11603},
        "total_wall_seconds": round(wall_sec, 2),
        "output_dir": str(out_dir),
        "sha256_checkpoint_hashes": {"f08_preheating_grainwall_checkpoints.npz": ckpt_sha256},
        "checkpoint_bytes": ckpt_bytes,
        "n_checkpoint_arrays": len(all_arrays),
        "gates": gates,
        "observables": {
            "pure_bu_and_quarantined_p4": {
                "derived_spine": sp,
                "block_a_preheating_and_symplectic_11comp": sum_a,
                "block_b_kz_homogenization_and_spin_dressing": sum_b,
                "block_c_unseeded_ns_madelung_coarsening": sum_c,
            }
        },
    }

    summary_path = out_dir / "f08_preheating_grainwall_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": summary["status"],
                "gpu": gpu_model,
                "peak_vram_gb": summary["peak_vram_allocated_gb"],
                "wall_sec": summary["total_wall_seconds"],
                "gates": gates,
                "eps_m_256": fa["eps_m"],
                "p_preheat": sum_a["p_preheat"],
                "dNeff_N1": cn1["dneff_pgw"],
                "dNeff_N11": cn11["dneff_pgw"],
                "kap_coh_hom": kz["kap_coh_hom"],
                "ell_4f_hom_spine_pc": kz["ell_4f_hom_spine_pc"],
                "p_hom": kz["p_hom"],
                "p_dress_phys": sd["phys_ngc2841_convergence"]["p_dress"],
                "alpha_weber": sd["weber_scaling"]["alpha_weber"],
                "xi_ratio_256": fc["xi_ratio"],
                "alpha_coarsen": fc["alpha_coarsen"],
                "p_nsm_xi": sum_c["p_nsm_xi"],
                "drift_nsm_xi": sum_c["drift_nsm_xi"],
            },
            indent=2,
        ),
        flush=True,
    )
    return summary


def main() -> None:
    t_all0 = time.perf_counter()
    stage = os.environ.get("F08_STAGE", "all").strip().lower()
    valid_stages = {"all", "a1a", "a1b", "a1", "a2", "b", "c1", "c2", "finalize"}
    if stage not in valid_stages:
        raise ValueError(f"Unsupported F08_STAGE={stage!r}; expected one of {sorted(valid_stages)}")

    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        gpu_model = torch.cuda.get_device_name(0)
        comp_cap = f"{props.major}.{props.minor}"
        tot_vram_gb = round(props.total_memory / (1024**3), 3)
        torch.cuda.reset_peak_memory_stats(0)
    else:
        raise RuntimeError("CUDA GPU required for F-08 execution.")

    out_dir = Path("/tmp/f08_preheating_grainwall")
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = derive_vpft_spine(BENCHMARKS)
    print(f"[F-08] stage={stage} on {gpu_model} ({tot_vram_gb} GB VRAM, cc={comp_cap})...", flush=True)

    if stage == "a1a":
        st_a1a = _run_block_a1a_gpu(device)
        st_a1a["stage_peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
        (out_dir / "_stage_a1a.json").write_text(json.dumps(st_a1a, indent=2) + "\n", encoding="utf-8")
        print(f"[F-08] stage=a1a done in {st_a1a['elapsed_a1a_sec']}s (peak_vram={st_a1a['stage_peak_vram_gb']} GB)", flush=True)
        return

    if stage == "a1b":
        st_a1a = json.loads((out_dir / "_stage_a1a.json").read_text(encoding="utf-8"))
        st_a1, arr_a1 = _run_block_a1b_gpu(BENCHMARKS, st_a1a, device)
        st_a1["stage_peak_vram_gb"] = max(float(st_a1a.get("stage_peak_vram_gb", 0.0)), round(torch.cuda.max_memory_allocated(0) / (1024**3), 3))
        (out_dir / "_stage_a1.json").write_text(json.dumps(st_a1, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(out_dir / "_stage_a1.npz", **arr_a1)
        print(f"[F-08] stage=a1b done (total a1 {st_a1['elapsed_a1_sec']}s, peak_vram={st_a1['stage_peak_vram_gb']} GB)", flush=True)
        return

    if stage == "a1":
        st_a1, arr_a1 = _run_block_a1_gpu(BENCHMARKS, device)
        st_a1["stage_peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
        (out_dir / "_stage_a1.json").write_text(json.dumps(st_a1, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(out_dir / "_stage_a1.npz", **arr_a1)
        print(f"[F-08] stage=a1 done in {st_a1['elapsed_a1_sec']}s (peak_vram={st_a1['stage_peak_vram_gb']} GB)", flush=True)
        return

    if stage == "a2":
        st_a1 = json.loads((out_dir / "_stage_a1.json").read_text(encoding="utf-8"))
        with np.load(out_dir / "_stage_a1.npz") as z:
            arr_a1 = {k: z[k] for k in z.files}
        sum_a, arr_a = _run_block_a2_gpu(BENCHMARKS, st_a1, arr_a1, device)
        sum_a["stage_peak_vram_gb"] = max(float(st_a1.get("stage_peak_vram_gb", 0.0)), round(torch.cuda.max_memory_allocated(0) / (1024**3), 3))
        (out_dir / "_stage_a.json").write_text(json.dumps(sum_a, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(out_dir / "_stage_a.npz", **arr_a)
        print(f"[F-08] stage=a2 done (total Block A {sum_a['elapsed_a_sec']}s)", flush=True)
        return

    if stage == "b":
        sum_b, arr_b = _run_block_b_gpu(BENCHMARKS, sp, device)
        sum_b["stage_peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
        (out_dir / "_stage_b.json").write_text(json.dumps(sum_b, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(out_dir / "_stage_b.npz", **arr_b)
        print(f"[F-08] stage=b done in {sum_b['elapsed_b_sec']}s", flush=True)
        return

    if stage == "c1":
        st_c1 = _run_block_c1_gpu(device)
        st_c1["stage_peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
        (out_dir / "_stage_c1.json").write_text(json.dumps(st_c1, indent=2) + "\n", encoding="utf-8")
        print(f"[F-08] stage=c1 done in {st_c1['elapsed_c1_sec']}s", flush=True)
        return

    if stage == "c2":
        st_c1 = json.loads((out_dir / "_stage_c1.json").read_text(encoding="utf-8"))
        sum_c, arr_c = _run_block_c2_gpu(st_c1, device)
        sum_c["stage_peak_vram_gb"] = max(float(st_c1.get("stage_peak_vram_gb", 0.0)), round(torch.cuda.max_memory_allocated(0) / (1024**3), 3))
        (out_dir / "_stage_c.json").write_text(json.dumps(sum_c, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(out_dir / "_stage_c.npz", **arr_c)
        print(f"[F-08] stage=c2 done (total Block C {sum_c['elapsed_c_sec']}s)", flush=True)
        return

    if stage == "finalize":
        sum_a = json.loads((out_dir / "_stage_a.json").read_text(encoding="utf-8"))
        sum_b = json.loads((out_dir / "_stage_b.json").read_text(encoding="utf-8"))
        sum_c = json.loads((out_dir / "_stage_c.json").read_text(encoding="utf-8"))
        with np.load(out_dir / "_stage_a.npz") as z:
            arr_a = {k: z[k] for k in z.files}
        with np.load(out_dir / "_stage_b.npz") as z:
            arr_b = {k: z[k] for k in z.files}
        with np.load(out_dir / "_stage_c.npz") as z:
            arr_c = {k: z[k] for k in z.files}
        peak_vram_gb = round(
            max(
                float(sum_a.pop("stage_peak_vram_gb", 0.0)),
                float(sum_b.pop("stage_peak_vram_gb", 0.0)),
                float(sum_c.pop("stage_peak_vram_gb", 0.0)),
                torch.cuda.max_memory_allocated(0) / (1024**3),
            ),
            3,
        )
        sum_a.pop("elapsed_a1_sec", None)
        wall_sec = float(sum_a["elapsed_a_sec"]) + float(sum_b["elapsed_b_sec"]) + float(sum_c["elapsed_c_sec"])
        _finalize_f08_outputs(out_dir, gpu_model, comp_cap, tot_vram_gb, peak_vram_gb, sp, sum_a, arr_a, sum_b, arr_b, sum_c, arr_c, wall_sec)
        for p_tmp in out_dir.glob("_stage_*"):
            p_tmp.unlink(missing_ok=True)
        return

    sum_a, arr_a = _run_block_a_gpu(BENCHMARKS, device)
    print(f"[F-08] Block A complete in {sum_a['elapsed_a_sec']}s", flush=True)
    sum_b, arr_b = _run_block_b_gpu(BENCHMARKS, sp, device)
    print(f"[F-08] Block B complete in {sum_b['elapsed_b_sec']}s", flush=True)
    sum_c, arr_c = _run_block_c_gpu(device)
    print(f"[F-08] Block C complete in {sum_c['elapsed_c_sec']}s", flush=True)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
    _finalize_f08_outputs(
        out_dir, gpu_model, comp_cap, tot_vram_gb, peak_vram_gb, sp,
        sum_a, arr_a, sum_b, arr_b, sum_c, arr_c, time.perf_counter() - t_all0,
    )


if __name__ == "__main__":
    main()
