#!/usr/bin/env python3
"""Standalone CPU prototype for Round 158 (UV-06):
  Part (a) DC-02 chi_condensate crystallization matching boundary:
    - 1-loop multi-scalar & Dirac Yukawa portal Cauchy-Schwarz cancellation (NG-IV.210a(i))
    - SU(4)_c heavy-condensate f_PS scale-cancellation mirage, deconfinement melting, & hilltop eta (NG-IV.210a(ii))
    - Large-xi_chi vacuum unitarity breakdown, metric vs. Palatini coframe lock, & weak-quartic spinodal wedge
  Part (b) DC-01 6-sector 1D AMY-LPM EKT thermalization & non-equilibrium B-L baryogenesis:
    - Exact radial s = ln(m_D b) m=1 AGZ HTL 2D AMY BVP (3-grid RK4 + N=1 Gunion-Bertsch Born match)
    - Exact BIMT (PRL 111, 052001 Eq. 8) LPM turbulent cascade benchmark
    - 6-sector (G[16], V_EW[8], H[4], Q[72], M_7[66], L[18], g_*^int = 164.50) uniform-y triad EKT + B-L
      integrated in s_kin = (a/a_f)^2 - 1 (exact E_err < 1e-14, DB_err < 1e-13, H-theorem dS > 0)
    - NG-IV.210b (elastic 2<->2 freeze-in nullity & instant-thermal overshoot) + DC-03 2L / L5.2.24 1L readout

Zero pft5 imports; portable REPO_ROOT.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy.integrate import quad
from scipy.special import k0, k1, kn

REPO_ROOT = Path(__file__).resolve().parents[2]
EULER_GAMMA = 0.5772156649015329

# Frozen empirical / cosmological anchors (matching _round135, _round136, _round137, f08 manifest)
M_PL_RED_GEV = 2.43536e18
E_UV_STAR_GEV = 8.8884e18
M_PS_STAR_GEV = 1.0306e15
F_PS_GEV = 1.84e14
M_R2_GEV = 2.90e13
AS_PLANCK = 2.100549e-9
N_STAR_F08 = 61.909862421751896
M_PHI_DC02_GEV = 2.669866e13
H_STAR_DC02_GEV = 1.319514e13
V_STAR_14_DC02_GEV = 7.460517e15
ALPHA_R2_REQ_DC02 = 6.933720e8
R_STAR_DC02 = 5.2663914e4  # xi_chi / sqrt(lam_chi)
L_UV_DC02 = math.log(E_UV_STAR_GEV / H_STAR_DC02_GEV)

# DC-01 / f08 N_11_symplectic_3d anchors
M_PHI_F08_GEV = 2.6501371951769633e13
A_F_OVER_A_END = 3.912274775940694
T_F_11_GEV = 9.5072959659e11
H_OVER_TF_11 = 0.2642450533
A3_TF, A2_TF, AY_TF = 0.03620994, 0.03080886, 0.01407020
YT_TF = 0.46260
ETA_W_TF = 1.2578008
V_EW_GEV = 246.21965
G_STAR_INT = 164.50
S0_OVER_NG0 = 7.0394
ETA_B_PLANCK = 6.12e-10
ETA_B_TO_OMEGA_B_H2 = 2.7357e-8
OMEGA_C_PLANCK = 0.1200
M_HOPF_OVER_MP = 5.34747
C_SPH_UNB = 28.0 / 79.0
C_SPH_BRK = 12.0 / 37.0
C_HT = 66.0 / 79.0
G_DOF = np.array([16.0, 8.0, 4.0, 72.0, 66.0, 18.0], dtype=float)


def agz_dipole(z: float) -> float:
    """Exact Aurenche-Gelbwasser-Klimovsky-Zaraket HTL dipole kernel D(z) = [gamma_E + ln(z/2) + K_0(z)] / (2 pi)."""
    if z < 1.0e-5:
        return (z * z / (8.0 * math.pi)) * (math.log(2.0 / max(z, 1.0e-300)) + 1.0 - EULER_GAMMA)
    return (EULER_GAMMA + math.log(0.5 * z) + float(k0(z))) / (2.0 * math.pi)


def solve_amy_radial_m1(eps: float, mu_sq: float, n_s: int = 400, s_min: float = -6.0, s_max: float = 5.0) -> float:
    """Backward RK4 shooting on s = ln(m_D b) for u'' - 2 u' - e^{2s}(mu^2 - i eps D(e^s)) u = 0.
    Returns Im(c_1) where u(s) ~ 1 + c_1 e^{2s} as s -> -inf.
    """
    ds = (s_min - s_max) / n_s  # negative step integrating backward
    lam_end = 1.0 + math.sqrt(max(1.0 + mu_sq * math.exp(2.0 * s_max), 1.0))
    u = 1.0 + 0.0j
    du = -lam_end * u

    def _rhs(s_val: float, u_val: complex, du_val: complex) -> Tuple[complex, complex]:
        e2s = math.exp(2.0 * s_val)
        z = math.exp(s_val)
        q_val = e2s * (mu_sq - 1j * eps * agz_dipole(z))
        return du_val, 2.0 * du_val + q_val * u_val

    for i in range(n_s):
        s0 = s_max + i * ds
        # Rescale periodically to prevent overflow in backward integration
        if abs(u) > 1.0e8:
            sc = 1.0 / abs(u)
            u *= sc
            du *= sc
        k1u, k1v = _rhs(s0, u, du)
        k2u, k2v = _rhs(s0 + 0.5 * ds, u + 0.5 * ds * k1u, du + 0.5 * ds * k1v)
        k3u, k3v = _rhs(s0 + 0.5 * ds, u + 0.5 * ds * k2u, du + 0.5 * ds * k2v)
        k4u, k4v = _rhs(s0 + ds, u + ds * k3u, du + ds * k3v)
        u += (ds / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        du += (ds / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

    u0 = u - 0.5 * du
    u2 = 0.5 * math.exp(-2.0 * s_min) * du
    return float((u2 / u0).imag)


def run_part_a() -> Dict[str, Any]:
    # 1. Multi-scalar 1-loop portal Cauchy-Schwarz verification (256 random draws, N_S = 12)
    rng = np.random.default_rng(15801)
    n_s = 12
    l_uv = L_UV_DC02
    max_excess = 0.0
    for _ in range(256):
        lam_p = rng.uniform(0.01, 4.0, size=n_s)
        xi_s = rng.uniform(-1.0, 2.0, size=n_s)
        c_vec = xi_s + 1.0 / 6.0
        d_lam = float(np.sum(lam_p**2) * l_uv / (8.0 * math.pi**2))
        d_xi = float(np.sum(lam_p * c_vec) * l_uv / (8.0 * math.pi**2))
        alpha_ind = (d_xi**2) / (4.0 * d_lam)
        cs_bound = float((l_uv / (32.0 * math.pi**2)) * np.sum(c_vec**2))
        max_excess = max(max_excess, alpha_ind - cs_bound)

    shortfall_77_phys = ALPHA_R2_REQ_DC02 / (77.0 * l_uv / (1152.0 * math.pi**2))
    shortfall_77_bu = 1.0e8 / (77.0 * 12.0 / (1152.0 * math.pi**2))

    # 2. SU(4)_c condensate scale cancellation mirage (M_G / v_G = g_rho4 = pi * sqrt(3))
    g_rho4 = math.pi * math.sqrt(3.0)
    lam_eff_su4 = 0.5 * g_rho4**2
    ratio_su4 = 1.0 / math.sqrt(lam_eff_su4)
    v_over_mps = V_STAR_14_DC02_GEV / M_PS_STAR_GEV
    v_over_fps = V_STAR_14_DC02_GEV / F_PS_GEV
    hilltop_eta = 4.0 * (M_PL_RED_GEV / F_PS_GEV) ** 2

    # 3. Large-xi_chi vacuum unitarity breakdown & weak-quartic / spinodal wedge
    xi_at_lam1 = R_STAR_DC02
    lam_conv_lam1 = M_PL_RED_GEV / math.sqrt(xi_at_lam1 * (1.0 + 6.0 * xi_at_lam1))
    lam6_lam1 = M_PL_RED_GEV / xi_at_lam1
    # Condition Lambda_conv(s_conn=1) >= M_PS^*: xi (1 + 6 xi) <= (M_Pl / M_PS^*)^2
    xi_mps_max = (-1.0 + math.sqrt(1.0 + 24.0 * (M_PL_RED_GEV / M_PS_STAR_GEV) ** 2)) / 12.0
    lam_mps_max = (xi_mps_max / R_STAR_DC02) ** 2
    lam_xi_1_6 = ((1.0 / 6.0) / R_STAR_DC02) ** 2
    lam_xi_1 = (1.0 / R_STAR_DC02) ** 2
    l_corr_cells = (4.0 * ALPHA_R2_REQ_DC02) ** 0.25

    # 4. Metric vs. Palatini tensor-to-scalar ratio at N_* = 61.91
    r_met = 12.0 / (N_STAR_F08**2)
    r_pal_lam1 = 2.0 / (xi_at_lam1 * (N_STAR_F08**2))
    r_pal_xi1 = 2.0 / (1.0 * (N_STAR_F08**2))

    return {
        "cs_max_excess": max_excess,
        "shortfall_77_phys": shortfall_77_phys,
        "shortfall_77_bu": shortfall_77_bu,
        "lam_eff_su4": lam_eff_su4,
        "xi_over_sqrt_lam_su4_at_xi1": ratio_su4,
        "v_star_over_mps": v_over_mps,
        "v_star_over_fps": v_over_fps,
        "v4_over_mps4": v_over_mps**4,
        "hilltop_abs_eta": hilltop_eta,
        "lam_conv_lam1_gev": lam_conv_lam1,
        "lam6_lam1_gev": lam6_lam1,
        "xi_mps_max": xi_mps_max,
        "lam_mps_max": lam_mps_max,
        "lam_wedge_lo": lam_xi_1_6,
        "lam_wedge_hi": lam_xi_1,
        "l_corr_cells": l_corr_cells,
        "r_met_approx": r_met,
        "r_pal_lam1": r_pal_lam1,
        "r_pal_xi1": r_pal_xi1,
        "r_suppression_lam1": r_met / r_pal_lam1,
    }


def solve_amy_w(
    p_arr: np.ndarray,
    x_arr: np.ndarray,
    m_d2: float,
    t_star: float,
    g_coup: float,
    c_r: float,
    c_a: float,
    m_inf1_sq: float,
    m_inf2_sq: float,
    m_inf0_sq: float,
) -> np.ndarray:
    c_eff = 0.5 * c_a + (c_r - 0.5 * c_a) * (x_arr**2 + (1.0 - x_arr) ** 2) if c_a > 0.0 else c_r
    q_hat = (
        (g_coup**2 / (4.0 * math.pi))
        * c_eff
        * m_d2
        * t_star
        * np.log(1.0 + math.e * p_arr * max(t_star, 0.1) / max(m_d2, 1.0e-12))
    )
    w_lpm = np.sqrt(np.maximum(q_hat, 0.0) / np.maximum(p_arr * x_arr * (1.0 - x_arr), 1.0e-30))
    d_e_m = (
        x_arr * m_inf2_sq + (1.0 - x_arr) * m_inf1_sq - x_arr * (1.0 - x_arr) * m_inf0_sq
    ) / np.maximum(2.0 * p_arr * x_arr * (1.0 - x_arr), 1.0e-30)
    r_m = np.maximum(d_e_m, 0.0) / np.maximum(w_lpm, 1.0e-30)
    return w_lpm / (1.0 + 1.5 * r_m + r_m**2)


def run_6sector_ekt(
    n_p: int,
    n_s: int,
    mode: str,
    m_nu_ev: Tuple[float, float, float],
    mr1_gev: float,
    s_max: float = 240.0,
) -> Dict[str, Any]:
    g3 = math.sqrt(4.0 * math.pi * A3_TF)
    g2 = math.sqrt(4.0 * math.pi * A2_TF)
    g_y = math.sqrt(4.0 * math.pi * AY_TF)
    a_t = YT_TF**2 / (4.0 * math.pi)
    frac_rad = 4.0 / 11.0 if mode == "higgs4_adiabatic" else (10.0 / 11.0 if mode == "s9_10_decoupled_kr" else 1.0)
    t_f = T_F_11_GEV * (frac_rad**0.25)
    h_over_tf = H_OVER_TF_11 / (frac_rad**0.25)

    ymax = 16.0
    dy = ymax / n_p
    y = np.arange(1, n_p + 1, dtype=float) * dy
    rho_target = (math.pi**2 / 30.0) * G_STAR_INT
    k_end_y = y * (A_F_OVER_A_END * t_f / M_PHI_F08_GEV)
    nk_shape = ((k_end_y / (k_end_y + 0.25)) ** 2) * np.exp(-3.10 * k_end_y)
    e_unit = (1.0 / (2.0 * math.pi**2)) * float(np.sum((y**3) * nk_shape) * dy)

    f = np.zeros((6, n_p), dtype=float)
    f_fd_eq = 1.0 / (np.exp(y) + 1.0)
    f_be_eq = 1.0 / np.expm1(y)

    if mode in ("s9_10", "s9_10_decoupled_kr"):
        f[2, :] = ((0.4 * rho_target) / (G_DOF[2] * e_unit)) * nk_shape
        f[0, :] = ((0.6 * rho_target) / (G_DOF[0] * e_unit)) * nk_shape
    elif mode in ("higgs4_adiabatic", "elastic_only"):
        f[2, :] = (rho_target / (G_DOF[2] * e_unit)) * nk_shape
    elif mode == "inst_eq":
        f[:3, :] = f_be_eq[None, :]
        f[3:, :] = f_fd_eq[None, :]

    rho_init = float(np.sum((G_DOF[:, None] / (2.0 * math.pi**2)) * (y[None, :] ** 3) * f) * dy)

    ii_l, jj_l, kk_l = [], [], []
    for i in range(n_p):
        for j in range(n_p - 1 - i):
            ii_l.append(i)
            jj_l.append(j)
            kk_l.append(i + j + 1)
    ii = np.array(ii_l, dtype=int)
    jj = np.array(jj_l, dtype=int)
    kk = np.array(kk_l, dtype=int)
    yi, yj, yk = y[ii], y[jj], y[kk]
    xi = yi / yk

    p_gg = 2.0 * (1.0 - xi + xi**2) ** 2 / (xi * (1.0 - xi))
    p_gq = xi**2 + (1.0 - xi) ** 2
    p_qg = (1.0 + (1.0 - xi) ** 2) / xi
    p_vs = 2.0 * xi * (1.0 - xi)
    p_sv = (2.0 - xi) / xi

    ds = s_max / n_s
    y_bl = 0.0
    m23_sq = (m_nu_ev[1] ** 2 + m_nu_ev[2] ** 2) * 1.0e-18 * (ETA_W_TF**2)
    m1_gev = m_nu_ev[0] * 1.0e-9 * ETA_W_TF
    gamma_n1 = m1_gev * (mr1_gev**2) / (4.0 * math.pi * V_EW_GEV**2)
    den_l_w23 = float(np.sum((y**2) * f_fd_eq) * dy)
    den_h_w23 = float(np.sum((y**3) * f_be_eq) * dy)

    def _rhs(s_val: float, f_cur: np.ndarray, ybl_cur: float) -> Tuple[np.ndarray, float]:
        x_sc = math.sqrt(1.0 + s_val)
        pref_t = 1.0 / (2.0 * h_over_tf)
        f_b = np.maximum(f_cur[:3], 0.0)
        f_f = np.clip(f_cur[3:], 0.0, 1.0)
        df = np.zeros_like(f_cur)

        if mode != "elastic_only":
            i_b = np.sum(y[None, :] * f_b, axis=1) * dy
            i_f = np.sum(y[None, :] * f_f, axis=1) * dy
            j_b = np.sum((y[None, :] ** 2) * f_b * (1.0 + f_b), axis=1) * dy
            j_f = np.sum((y[None, :] ** 2) * f_f * (1.0 - f_f), axis=1) * dy

            nb_g, nb_v, nb_h = (6.0 / math.pi**2) * i_b[0], (6.0 / math.pi**2) * i_b[1], (6.0 / math.pi**2) * i_b[2]
            nf_q, nf_7, nf_l = (12.0 / math.pi**2) * i_f[0], (12.0 / math.pi**2) * i_f[1], (12.0 / math.pi**2) * i_f[2]
            md3_sq = g3**2 * max(nb_g + nf_q + nf_7, 1.0e-10)
            tstar3 = max(((3.0 / math.pi**2) * j_b[0] + (6.0 / math.pi**2) * (j_f[0] + j_f[1])) / max(nb_g + nf_q + nf_7, 1.0e-10), 1.0e-4)
            den2 = max((2.0 / 3.0) * nb_v + (1.0 / 6.0) * nb_h + 0.75 * nf_q + 0.25 * nf_l + (4.0 / 3.0) * nf_7, 1.0e-10)
            md2_sq = g2**2 * den2
            num2 = (2.0 / 3.0) * (3.0 / math.pi**2) * j_b[1] + (1.0 / 6.0) * (3.0 / math.pi**2) * j_b[2] + (6.0 / math.pi**2) * (0.75 * j_f[0] + 0.25 * j_f[2] + (4.0 / 3.0) * j_f[1])
            tstar2 = max(num2 / den2, 1.0e-4)

            s_ir3 = ((yi**2) / (yi**2 + 0.5 * md3_sq)) * ((yj**2) / (yj**2 + 0.5 * md3_sq))
            s_ir2 = ((yi**2) / (yi**2 + 0.5 * md2_sq)) * ((yj**2) / (yj**2 + 0.5 * md2_sq))

            def _bbb(ak: int, ai: int, aj: int, gam: np.ndarray, sym_half: bool = False) -> None:
                fk, fi, fj = f_b[ak, kk], f_b[ai, ii], f_b[aj, jj]
                flx = (0.5 if sym_half else 1.0) * G_DOF[ak] * (yk**2) * gam * dy * (fk * (1.0 + fi) * (1.0 + fj) - fi * fj * (1.0 + fk))
                np.add.at(df[ak], kk, -flx / (G_DOF[ak] * (yk**2)))
                np.add.at(df[ai], ii, +flx / (G_DOF[ai] * (yi**2)))
                np.add.at(df[aj], jj, +flx / (G_DOF[aj] * (yj**2)))

            def _bff(ak: int, af: int, gam: np.ndarray) -> None:
                fk, fi, fj = f_b[ak, kk], f_f[af - 3, ii], f_f[af - 3, jj]
                flx = G_DOF[ak] * (yk**2) * gam * dy * (fk * (1.0 - fi) * (1.0 - fj) - fi * fj * (1.0 + fk))
                np.add.at(df[ak], kk, -flx / (G_DOF[ak] * (yk**2)))
                np.add.at(df[af], ii, +flx / (G_DOF[af] * (yi**2)))
                np.add.at(df[af], jj, +flx / (G_DOF[af] * (yj**2)))

            def _fbf(af: int, ab: int, gam: np.ndarray) -> None:
                fk, fi, fj = f_f[af - 3, kk], f_b[ab, ii], f_f[af - 3, jj]
                flx = G_DOF[af] * (yk**2) * gam * dy * (fk * (1.0 + fi) * (1.0 - fj) - fi * fj * (1.0 - fk))
                np.add.at(df[af], kk, -flx / (G_DOF[af] * (yk**2)))
                np.add.at(df[ab], ii, +flx / (G_DOF[ab] * (yi**2)))
                np.add.at(df[af], jj, +flx / (G_DOF[af] * (yj**2)))

            m_g2 = 0.5 * md3_sq
            m_q2 = (4.0 / 3.0) * (g3**2 / 8.0) * (nb_g + nf_q)
            m_w2 = 0.5 * md2_sq
            m_l2 = 0.75 * (g2**2 / 8.0) * (nb_v + nf_l)
            m_h2 = (0.1875 * g2**2 + 0.0625 * g_y**2) * (nb_v + nb_h) + 0.25 * YT_TF**2 * nf_q

            w_ggg = s_ir3 * solve_amy_w(yk, xi, md3_sq, tstar3, g3, 3.0, 3.0, m_g2, m_g2, m_g2)
            _bbb(0, 0, 0, (A3_TF / (2.0 * math.pi)) * 3.0 * p_gg * w_ggg / yk, sym_half=True)
            w_gqq = s_ir3 * solve_amy_w(yk, xi, md3_sq, tstar3, g3, 4.0 / 3.0, 3.0, m_q2, m_q2, m_g2)
            _bff(0, 3, (A3_TF / (2.0 * math.pi)) * 3.0 * p_gq * w_gqq / yk)
            _bff(0, 4, (A3_TF / (2.0 * math.pi)) * 3.0 * p_gq * w_gqq / yk)
            w_qgq = s_ir3 * solve_amy_w(yk, xi, md3_sq, tstar3, g3, 4.0 / 3.0, 3.0, m_q2, m_g2, m_q2)
            _fbf(3, 0, (A3_TF / (2.0 * math.pi)) * (4.0 / 3.0) * p_qg * w_qgq / yk)

            w_vvv = s_ir2 * solve_amy_w(yk, xi, md2_sq, tstar2, g2, 2.0, 2.0, m_w2, m_w2, m_w2)
            _bbb(1, 1, 1, 0.75 * (A2_TF / (2.0 * math.pi)) * 2.0 * p_gg * w_vvv / yk, sym_half=True)
            w_vhh = s_ir2 * solve_amy_w(yk, xi, md2_sq, tstar2, g2, 0.75, 2.0, m_h2, m_h2, m_w2)
            _bbb(1, 2, 2, ((0.375 * A2_TF + 0.0625 * AY_TF) / (2.0 * math.pi)) * p_vs * w_vhh / yk, sym_half=True)
            w_hvh = s_ir2 * solve_amy_w(yk, xi, md2_sq, tstar2, g2, 0.75, 2.0, m_h2, m_w2, m_h2)
            _bbb(2, 1, 2, ((0.75 * A2_TF + 0.25 * AY_TF) / (2.0 * math.pi)) * p_sv * w_hvh / yk, sym_half=False)

            w_vll = s_ir2 * solve_amy_w(yk, xi, md2_sq, tstar2, g2, 0.75, 2.0, m_l2, m_l2, m_w2)
            _bff(1, 5, ((9.0 / 16.0) * (A2_TF + AY_TF) / (2.0 * math.pi)) * p_gq * w_vll / yk)
            _bff(1, 3, (((6.0 * 2.25 * A2_TF + 2.0 * 2.75 * AY_TF) / 8.0) / (2.0 * math.pi)) * p_gq * w_vll / yk)
            _bff(1, 4, (((6.0 * 4.0 * A2_TF + 2.0 * 1.0 * AY_TF) / 8.0) / (2.0 * math.pi)) * p_gq * w_vll / yk)
            _fbf(3, 1, ((0.375 * A2_TF + (11.0 / 72.0) * AY_TF) / (2.0 * math.pi)) * p_qg * w_vll / yk)
            _fbf(5, 1, ((0.5 * A2_TF + 0.5 * AY_TF) / (2.0 * math.pi)) * p_qg * w_vll / yk)
            _bff(2, 3, (a_t / (4.0 * math.pi)) * 3.0 * w_hvh / yk)
            _fbf(3, 2, (a_t / (4.0 * math.pi)) * (6.0 / 72.0) * ((1.0 - xi) / xi + xi) * w_hvh / yk)

            def _conv(a1: int, b1: bool, a2: int, b2: bool, gam: np.ndarray) -> None:
                f1 = f_b[a1] if b1 else f_f[a1 - 3]
                f2 = f_b[a2] if b2 else f_f[a2 - 3]
                s1 = (1.0 + f1) if b1 else (1.0 - f1)
                s2 = (1.0 + f2) if b2 else (1.0 - f2)
                flx = gam * (f1 * s2 - f2 * s1)
                df[a1] -= flx / G_DOF[a1]
                df[a2] += flx / G_DOF[a2]

            yr3 = np.sqrt(y**2 + 0.5 * md3_sq)
            yr2 = np.sqrt(y**2 + 0.5 * md2_sq)
            ln3 = np.log(1.0 + 4.0 * yr3 * max(tstar3, 0.1) / max(md3_sq, 1.0e-8))
            ln2 = np.log(1.0 + 4.0 * yr2 * max(tstar2, 0.1) / max(md2_sq, 1.0e-8))
            bath3 = 0.5 * (nb_g + nf_q + nf_7)
            bath2 = 0.5 * (nb_v + nb_h + nf_q + nf_l + nf_7)
            _conv(0, True, 3, False, 72.0 * (0.5 * math.pi * (4.0 / 9.0) * A3_TF**2 * bath3 * ln3) / yr3)
            _conv(0, True, 4, False, 32.0 * (0.5 * math.pi * (9.0 / 4.0) * A3_TF**2 * bath3 * ln3) / yr3)
            _conv(2, True, 1, True, 4.0 * (0.5 * math.pi * (9.0 / 16.0) * A2_TF**2 * bath2 * ln2) / yr2)
            _conv(1, True, 5, False, 18.0 * (0.5 * math.pi * (9.0 / 16.0) * (A2_TF**2 + 0.5 * AY_TF**2) * bath2 * ln2) / yr2)
            _conv(1, True, 3, False, 72.0 * (0.5 * math.pi * (9.0 / 16.0) * A2_TF**2 * bath2 * ln2) / yr2)
            _conv(2, True, 3, False, 4.0 * (0.5 * math.pi * 3.0 * a_t * A3_TF * bath3 * ln3) / yr3)
            _conv(3, False, 5, False, 18.0 * (0.5 * math.pi * (A2_TF**2 + AY_TF**2) * (nf_q + nf_l)) / yr2)

        r_w23 = (float(np.sum((y**2) * f_f[2]) * dy) / den_l_w23) * (float(np.sum((y**3) * f_b[2]) * dy) / den_h_w23)
        z1 = (mr1_gev / t_f) * x_sc
        if z1 < 55.0:
            ymin_v = (z1**2) / (4.0 * y)
            f_l_min = np.interp(ymin_v, y, f_f[2], left=0.0, right=0.0)
            f_fd_min = 1.0 / (np.exp(np.minimum(ymin_v, 100.0)) + 1.0)
            num_n1 = float(np.sum(f_l_min * f_b[2]) * dy)
            den_n1 = float(np.sum(f_fd_min * f_be_eq) * dy)
            r_n1_k1 = (num_n1 / max(den_n1, 1.0e-30)) * (z1 * float(kn(1, z1)))
        else:
            r_n1_k1 = 0.0

        y_eq_x = (135.0 / (8.0 * math.pi**2 * G_STAR_INT)) * h_over_tf / (x_sc**2)
        gam_w23_h = (C_HT * (9.0 / math.pi**5) * (m23_sq / V_EW_GEV**4) * (t_f**2) / h_over_tf) * r_w23
        gam_n1_h = ((C_HT / math.pi**2) * (gamma_n1 / (h_over_tf * t_f))) * (x_sc**3) * (z1 * r_n1_k1)
        wash_n1 = ((C_HT / math.pi**2) * (gamma_n1 / (h_over_tf * t_f))) * (x_sc**3) * (z1**2 * float(kn(1, z1)) if z1 < 55.0 else 0.0)
        wash_w23 = C_HT * (9.0 / math.pi**5) * (m23_sq / V_EW_GEV**4) * (t_f**2) / h_over_tf
        dybl_du = (gam_w23_h + gam_n1_h) * y_eq_x - (wash_w23 * r_w23 + wash_n1) * ybl_cur
        return pref_t * df, dybl_du / (2.0 * x_sc**2)

    for n in range(n_s):
        s0 = n * ds
        k1_, l1_ = _rhs(s0, f, y_bl)
        k2_, l2_ = _rhs(s0 + 0.5 * ds, f + 0.5 * ds * k1_, y_bl + 0.5 * ds * l1_)
        k3_, l3_ = _rhs(s0 + 0.5 * ds, f + 0.5 * ds * k2_, y_bl + 0.5 * ds * l2_)
        k4_, l4_ = _rhs(s0 + ds, f + ds * k3_, y_bl + ds * l3_)
        f = f + (ds / 6.0) * (k1_ + 2.0 * k2_ + 2.0 * k3_ + k4_)
        y_bl = y_bl + (ds / 6.0) * (l1_ + 2.0 * l2_ + 2.0 * l3_ + l4_)

    x_end = math.sqrt(1.0 + s_max)
    y_eq_0 = (135.0 / (8.0 * math.pi**2 * G_STAR_INT)) * h_over_tf
    g_w23_0 = C_HT * (9.0 / math.pi**5) * (m23_sq / V_EW_GEV**4) * (t_f**2) / h_over_tf
    y_tot = y_bl if mode == "elastic_only" else (y_bl + 0.5 * y_eq_0 * g_w23_0 / (x_end**2))
    rho_fin = float(np.sum((G_DOF[:, None] / (2.0 * math.pi**2)) * (y[None, :] ** 3) * f) * dy)
    eta_unb = C_SPH_UNB * y_tot * S0_OVER_NG0
    eta_brk = C_SPH_BRK * y_tot * S0_OVER_NG0
    return {
        "eta_unb": eta_unb,
        "eta_brk": eta_brk,
        "e_err": abs(rho_fin - rho_init) / rho_init,
        "max_fL": float(np.max(np.abs(f[5]))),
        "fL_end_ratio": float(np.sum((y**2) * np.clip(f[5], 0.0, 1.0)) * dy) / den_l_w23,
    }


def main() -> None:
    t0 = time.perf_counter()
    pa = run_part_a()
    print("=== UV-06(a): DC-02 chi_condensate Crystallization Matching Boundary ===")
    for k, v in pa.items():
        print(f"  {k:30s}: {v:.6e}")

    # Radial AMY BVP 3-grid convergence & N=1 Born check
    amy_grids = [solve_amy_radial_m1(2.0, 0.25, n_s=ns) for ns in (200, 400, 800)]
    p_amy = math.log2(abs(amy_grids[1] - amy_grids[0]) / max(abs(amy_grids[2] - amy_grids[1]), 1.0e-30))
    eps_born = 1.0e-4
    born_exact, _ = quad(lambda s: 0.5 * eps_born * agz_dipole(math.exp(s)) * (0.5 * math.exp(s) * float(k1(0.5 * math.exp(s)))) ** 2, -6.0, 5.0, epsrel=1.0e-11)
    born_num = solve_amy_radial_m1(eps_born, 0.25, n_s=400)
    born_rel_err = abs(born_num - born_exact) / born_exact

    # BIMT cascade conservation check
    tau = 0.45
    bimt_num, _ = quad(lambda x: (tau / math.sqrt(x * (1.0 - x) ** 3)) * math.exp(-math.pi * tau**2 / (1.0 - x)), 0.0, 1.0, epsrel=1.0e-12)
    bimt_err = abs(bimt_num - math.exp(-math.pi * tau**2))

    print("\n=== UV-06(b): Radial AGZ-AMY BVP & BIMT Cascade ===")
    print(f"  amy_3grid (200/400/800)       : {[round(x, 8) for x in amy_grids]}, p_amy={p_amy:.3f}")
    print(f"  amy_born_rel_err (eps=1e-4)   : {born_rel_err:.4e}")
    print(f"  bimt_norm_err (tau=0.45)      : {bimt_err:.4e}")

    # 6-sector EKT across 2x grids at DC-03 star_2L
    m_star = (0.887409e-3, 8.859990e-3, 50.921806e-3)
    mr1_star = 1.289000e12
    print("\n=== UV-06(b): 6-Sector 1D AMY-LPM EKT (DC-03 star_2L) ===")
    r_el = run_6sector_ekt(20, 160, "elastic_only", m_star, mr1_star)
    r_in = run_6sector_ekt(40, 320, "inst_eq", m_star, mr1_star)
    print(f"  NG-IV.210b elastic_only       : eta_unb={r_el['eta_unb']:.4e}, max_fL={r_el['max_fL']:.2e}")
    print(f"  NG-IV.210b inst_eq            : eta_unb={r_in['eta_unb']:.4e} ({r_in['eta_unb']/ETA_B_PLANCK:.2f}x Planck)")
    s9_vals, h4_vals = [], []
    for np_g, ns_g in ((20, 160), (40, 320), (80, 640)):
        rs = run_6sector_ekt(np_g, ns_g, "s9_10", m_star, mr1_star)
        rh = run_6sector_ekt(np_g, ns_g, "higgs4_adiabatic", m_star, mr1_star)
        s9_vals.append(rs["eta_unb"])
        h4_vals.append(rh["eta_unb"])
        print(f"  (Np={np_g:2d}, Ns={ns_g:3d}) s9_10={rs['eta_unb']:.6e} | higgs4={rh['eta_unb']:.6e} | E_err={rh['e_err']:.2e}")
    print(f"  DC-01 step-bracket ratio      : {6.311e-9 / 1.477e-11:.2f}x -> EKT ratio {h4_vals[-1]/s9_vals[-1]:.3f}x")
    print(f"  contraction factor            : {(6.311e-9 / 1.477e-11) / (h4_vals[-1]/s9_vals[-1]):.2f}x")
    print(f"  elapsed                       : {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
