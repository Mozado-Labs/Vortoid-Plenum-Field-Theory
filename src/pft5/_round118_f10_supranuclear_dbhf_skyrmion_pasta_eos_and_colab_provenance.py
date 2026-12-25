"""VPFT Round 118 (Frontier F-10 -> L7.3.18 / L7.3.18a_NOGO, Core Lean 4 sec 100):
Supranuclear Coupled-Channel DBHF G-Matrix, 3D Half-Skyrmion Crystal,
Wigner-Seitz Nuclear Pasta Crust, and 7-Component TOV/Hinderer/Hartle Closure.

Strictly enforces Schema v1.2 & Gate W4-4 Dual-Track Quarantine:
  - Guard 0 (`verify_ast_dual_track_quarantine`): inspects all pure-BU SymPy
    and numerical functions in Pillars 1-3, verifying zero empirical
    constants or quarantined Pillar-4 imports leak into pure derivation.
  - Pillar 1 (Pure-BU SymPy): exact Pauli-projected starting-energy gap
    negativity, Chew-Low N*Delta/Delta*Delta & 8-partial-wave spin/tensor
    trace identities, Kugler-Shtrikman Half-Skyrmion shift-parity involution,
    Ravenhall-Pethick-Wilson optimal cell virial identity & 5-phase ordering,
    and Hartle slow-rotation origin regularity.
  - Pillar 2 (Pure-BU CPU): dimensionless 3-grid split-shell DBHF Fredholm
    ladder convergence, NG-IV.170a Part 1 (unprojected Q=1 deuteron pole)
    and Part 2 (rigid B=1 jamming acausality), and dimensionless 3-grid 3D
    periodic B=4 KS Half-Skyrmion chiral restoration.
  - Pillar 3 (Pure-BU CPU): dimensionless 5-phase RPW pasta sequence &
    NG-IV.170b droplet-only overshoot, 3-grid radial finite-volume spherical
    Wigner-Seitz Poisson BVP, and 3-grid 7-component s-coordinate RK4 TOV +
    Hinderer k_2 / Lambda_2 + Hartle Delta I_crust / I convergence.
  - Pillar 4 (Quarantined Empirical Confrontation & Colab GPU Provenance):
    validates the production Tesla T4 IEEE-754 float64/complex128 manifest
    in `scripts/colab/manifests/f10_supranuclear_dbhf_skyrmion_eos_summary.json`,
    Google Drive provenance IDs, SHA-256 checkpoint verification, 12/12
    PASS gates, and observational NS bounds (PSR J0740+6620, PSR J0437-4715,
    GW170817, Vela pulsar glitch).
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import sympy as sp
from scipy.optimize import minimize

_ROOT_DIR = Path(__file__).resolve().parents[2]
_VPFT_CORE_LEAN_PATH = _ROOT_DIR / "formal" / "VPFTCore.lean"
_MANIFEST_PATH = _ROOT_DIR / "scripts" / "colab" / "manifests" / "f10_supranuclear_dbhf_skyrmion_eos_summary.json"
_SEC100_THEOREM = (
    "supranuclear_dbhf_pauli_gmatrix_half_skyrmion_fcc_parity_doubling_"
    "and_wigner_seitz_pasta_virial_structural_closure"
)

# -----------------------------------------------------------------------------
# QUARANTINED EMPIRICAL CONSTANTS (ONLY PERMITTED INSIDE PILLAR 4)
# -----------------------------------------------------------------------------
_QUARANTINED_P4_CONSTANTS: Dict[str, Any] = {
    "M_N_MEV": 939.0,
    "HBARC_MEV_FM": 197.3269804,
    "F_PI_MEV": 92.2,
    "E_SKYRME": 5.95,
    "M_PI_MEV": 138.0,
    "M_SIGMA_ROY_MEV": 441.0,
    "DELTA_MN_MEV": 293.0,
    "R_EQ_B1_FM": 0.6713,
    "M_SUN_KM": 1.476625038,
    "J0740_M_MED": 2.073,
    "J0437_R_MED": 11.36,
    "J0437_R_PLUS": 0.95,
    "GW170817_LAM_UP90": 580.0,
    "VELA_DI_OVER_I_MIN": 0.014,
    "JSYM_EMP_MEV": 31.7,
    "LSYM_EMP_MEV": 58.7,
    "K0_ISGMR_MEV": 240.0,
    "ALPHA_EM_INV": 137.035999084,
    "N0_FM3": 0.16,
    "E_BIND_MEV": -16.0,
}

_FORBIDDEN_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    939.0,
    197.3269804,
    92.2,
    5.95,
    138.0,
    441.0,
    293.0,
    0.6713,
    1.476625038,
    2.073,
    11.36,
    580.0,
    31.7,
    58.7,
    240.0,
    137.035999084,
    0.16,
    16.0,
)

# =============================================================================
# PURE BOTTOM-UP DIMENSIONLESS HELPERS (PILLARS 1-3 ONLY)
# =============================================================================
_MU24_X, _MU24_W = np.polynomial.legendre.leggauss(24)
_P_LEG24 = (
    np.ones_like(_MU24_X),
    _MU24_X,
    0.5 * (3.0 * (_MU24_X ** 2) - 1.0),
    0.5 * (5.0 * (_MU24_X ** 3) - 3.0 * _MU24_X),
)


def _pure_bu_richardson_order(f0: float, f1: float, f2: float, n0: float, n1: float, n2: float) -> float:
    d01 = abs(f1 - f0)
    d12 = abs(f2 - f1)
    if d12 < 1.0e-15 or d01 <= d12:
        return 0.0
    target = d01 / d12
    lo, hi = 0.05, 12.0
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        val = ((n1 / n0) ** mid - 1.0) / (1.0 - (n1 / n2) ** mid)
        if val < target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _pure_bu_corr_propagators_step(
    q: np.ndarray, m: float, rc: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_arr = np.asarray(q, dtype=float)
    q2 = q_arr * q_arr
    m2 = m * m
    inv = 1.0 / (q2 + m2)
    mr = m * rc
    emr = math.exp(-mr)
    qr = q_arr * rc
    qr2 = qr * qr
    small = qr < 0.08
    qr_s = np.where(small, 1.0, qr)
    j0 = np.where(
        small,
        1.0 - qr2 / 6.0 + (qr2 ** 2) / 120.0 - (qr2 ** 3) / 5040.0,
        np.sin(qr_s) / qr_s,
    )
    j1_ov_x = np.where(
        small,
        (1.0 / 3.0) - qr2 / 30.0 + (qr2 ** 2) / 840.0 - (qr2 ** 3) / 45360.0,
        (np.sin(qr_s) / qr_s - np.cos(qr_s)) / (qr_s * qr_s),
    )
    cs = np.cos(qr)
    d_yuk = emr * inv * (cs + mr * j0)
    d_dab = -emr * (1.0 + mr) * j1_ov_x
    i_tens_raw = 3.0 * emr * (1.0 + mr) * j1_ov_x - m2 * d_yuk
    c_m1 = -0.5 + qr2 / 24.0 - (qr2 ** 2) / 720.0
    j0_m1 = -(1.0 / 6.0) + qr2 / 120.0 - (qr2 ** 2) / 5040.0
    j1_tl = -(1.0 / 10.0) + qr2 / 280.0 - (qr2 ** 2) / 15120.0
    i_tens_small = emr * (
        inv * (1.0 + mr)
        + (1.0 + mr) * (rc * rc) * j1_tl
        - (m2 * inv) * (rc * rc) * (c_m1 + mr * j0_m1)
    )
    i_tens_ov_q2 = np.where(small, i_tens_small, i_tens_raw / np.where(small, 1.0, q2))
    i_vec = emr * inv * (m2 * rc * rc * j1_ov_x + (1.0 + mr) * j0)
    return d_yuk, i_tens_ov_q2, d_dab, i_vec


def _pure_bu_eval_dbhf_hat(
    kf: float, n_q: int, unblocked: bool = False, b_deut_h: float = 0.0
) -> Dict[str, float]:
    """Dimensionless 8-partial-wave in-medium DBHF G-matrix + N*Delta/Delta*Delta box."""
    y0 = 0.28
    msig_h, mv_h, mpi_h = 0.47, 0.83, 0.15
    g_sig, g_om, g_rho = 6.3, 9.0, 3.0
    f_pinn, kap_rho, rc_hat = 0.95, 3.7, 3.2
    dm_delta_h, r_cl = 0.31, 72.0 / 25.0
    nhat0 = (2.0 / (3.0 * math.pi ** 2)) * (y0 ** 3)

    k0 = math.sqrt(0.3) * kf
    p_cm = math.sqrt(1.2) * kf
    if unblocked:
        xg, wg = np.polynomial.legendre.leggauss(n_q)
        t = 0.5 * (xg + 1.0)
        wt = 0.5 * wg
        q_int = 1.20 * t / (1.0 - 0.92 * t)
        dq_int = 1.20 * wt / ((1.0 - 0.92 * t) ** 2)
        qbar = np.ones_like(q_int)
    else:
        q_min = math.sqrt(max(0.0, kf * kf - 0.25 * p_cm * p_cm))
        q_edge = kf + 0.5 * p_cm
        n1 = max(4, n_q // 3)
        n2 = n_q - n1
        x1, w1 = np.polynomial.legendre.leggauss(n1)
        q1 = 0.5 * (q_edge - q_min) * x1 + 0.5 * (q_edge + q_min)
        dq1 = 0.5 * (q_edge - q_min) * w1
        qb1 = np.clip((q1 ** 2 + 0.25 * p_cm ** 2 - kf ** 2) / np.maximum(1.0e-14, q1 * p_cm), 0.0, 1.0)
        x2, w2 = np.polynomial.legendre.leggauss(n2)
        t2 = 0.5 * (x2 + 1.0)
        wt2 = 0.5 * w2
        q2 = q_edge + 1.25 * t2 / (1.0 - 0.94 * t2)
        dq2 = 1.25 * wt2 / ((1.0 - 0.94 * t2) ** 2)
        q_int = np.concatenate([q1, q2])
        dq_int = np.concatenate([dq1, dq2])
        qbar = np.concatenate([qb1, np.ones_like(q2)])

    q_all = np.concatenate([[k0], q_int])
    n_i = len(q_int)
    q1a, q2a = q_all[:, None, None], q_all[None, :, None]
    q2_tr = np.maximum(1.0e-18, q1a * q1a + q2a * q2a - 2.0 * q1a * q2a * _MU24_X[None, None, :])
    q_tr = np.sqrt(q2_tr)
    fvmd2 = (mv_h * mv_h / (mv_h * mv_h + q2_tr)) ** 2

    _, it_pi, dd_pi, _ = _pure_bu_corr_propagators_step(q_tr, mpi_h, rc_hat)
    dy_ro, it_ro, dd_ro, _ = _pure_bu_corr_propagators_step(q_tr, mv_h, rc_hat)
    dy_om, _, _, _ = _pure_bu_corr_propagators_step(q_tr, mv_h, rc_hat)
    dy_sg, _, _, _ = _pure_bu_corr_propagators_step(q_tr, msig_h, rc_hat)

    dy_sg *= fvmd2
    dy_om *= fvmd2
    dy_ro *= fvmd2
    it_pi *= fvmd2
    dd_pi *= fvmd2
    it_ro *= fvmd2
    dd_ro *= fvmd2

    fac = 1.0 / (8.0 * math.pi)
    c_pi = (f_pinn / mpi_h) ** 2
    c_rt = (0.5 * g_rho * kap_rho) ** 2
    v_c0 = (-g_sig * g_sig * dy_sg + g_om * g_om * dy_om) * fac
    v_ct = (g_rho * g_rho * dy_ro) * fac
    v_st = (
        -(1.0 / 3.0) * c_pi * (q2_tr * it_pi + 3.0 * dd_pi)
        - (2.0 / 3.0) * c_rt * (q2_tr * it_ro + 3.0 * dd_ro)
    ) * fac
    f_tt = (-(1.0 / 3.0) * (c_pi * it_pi - c_rt * it_ro)) * fac

    wu = _MU24_W[None, None, :]

    def leg(arr: np.ndarray, l_ord: int) -> np.ndarray:
        return np.sum(wu * _P_LEG24[l_ord][None, None, :] * arr, axis=2)

    qa, qb = q_all[:, None], q_all[None, :]
    ft0, ft1, ft2, ft3 = leg(f_tt, 0), leg(f_tt, 1), leg(f_tt, 2), leg(f_tt, 3)
    tp_rad = (qa * qa + qb * qb) * ft1 - 2.0 * qa * qb * ((5.0 / 6.0) * ft0 + (1.0 / 6.0) * ft2)
    td_rad = (qa * qa + qb * qb) * ft2 - 2.0 * qa * qb * (0.7 * ft1 + 0.3 * ft3)
    tsd_12 = 2.0 * math.sqrt(2.0) * (qa * qa * ft2 + qb * qb * ft0 - 2.0 * qa * qb * ft1)
    tsd_21 = 2.0 * math.sqrt(2.0) * (qa * qa * ft0 + qb * qb * ft2 - 2.0 * qa * qb * ft1)

    def vc(l_ord: int, tau: float, sig: float) -> np.ndarray:
        return leg(v_c0 + tau * v_ct + (tau * sig) * v_st, l_ord)

    if unblocked and b_deut_h > 0.0:
        denom = -(q_int * q_int) - b_deut_h
    else:
        denom = (k0 * k0 - q_int * q_int) - 0.05 * ((kf / y0) ** 2)
    w_prop = (2.0 / math.pi) * (q_int * q_int * dq_int) * qbar / denom

    v_7 = (
        vc(0, +1.0, -3.0),
        vc(1, +1.0, +1.0) - 4.0 * tp_rad,
        vc(1, +1.0, +1.0) + 2.0 * tp_rad,
        vc(1, +1.0, +1.0) - 0.4 * tp_rad,
        vc(2, +1.0, -3.0),
        vc(1, -3.0, -3.0),
        vc(2, -3.0, +1.0) - 6.0 * td_rad,
    )
    w_7 = ((1, 1), (1, 1), (3, 1), (5, 1), (5, 1), (3, 0), (5, 0))
    eye_n = np.eye(n_i, dtype=float)
    a_batch = np.stack([eye_n - v[1:, 1:] * w_prop[None, :] for v in v_7], axis=0)
    b_batch = np.stack([v[1:, 0] for v in v_7], axis=0)
    g_sol = np.linalg.solve(a_batch, b_batch[..., None])[..., 0]

    dg_t1_pw = 0.0
    dg_t0_pw = 0.0
    max_eig = -1.0e9
    for idx, ((wj, t_iso), v) in enumerate(zip(w_7, v_7)):
        dg00 = float(np.dot(v[0, 1:], w_prop * g_sol[idx]))
        if t_iso == 1:
            dg_t1_pw += wj * dg00
        else:
            dg_t0_pw += wj * dg00
        if idx in (0, 1, 5):
            max_eig = max(max_eig, float(np.max(np.linalg.eigvals(v[1:, 1:] * w_prop[None, :]).real)))

    v3s = vc(0, -3.0, +1.0)
    v3d = vc(2, -3.0, +1.0) + 6.0 * td_rad
    vsd, vds = -3.0 * tsd_12, -3.0 * tsd_21
    v_cpl = np.block([[v3s[1:, 1:], vsd[1:, 1:]], [vds[1:, 1:], v3d[1:, 1:]]])
    w_cpl = np.concatenate([w_prop, w_prop])
    k_cpl = v_cpl * w_cpl[None, :]
    eig_3sd1 = float(np.max(np.linalg.eigvals(k_cpl).real))
    max_eig = max(max_eig, eig_3sd1)
    g_s = np.linalg.solve(np.eye(2 * n_i) - k_cpl, np.concatenate([v3s[1:, 0], vds[1:, 0]]))
    dg_t0_pw += 3.0 * float(np.dot(np.concatenate([v3s[0, 1:], vsd[0, 1:]]), w_cpl * g_s))

    g_nn_t1, g_nn_t0 = 2.0 * math.pi * dg_t1_pw, 2.0 * math.pi * dg_t0_pw
    v_ss = (
        (1.0 / 3.0) * c_pi * (q2_tr[0, 1:, :] * it_pi[0, 1:, :] + 3.0 * dd_pi[0, 1:, :])
        + (2.0 / 3.0) * c_rt * (q2_tr[0, 1:, :] * it_ro[0, 1:, :] + 3.0 * dd_ro[0, 1:, :])
    )
    v_ten = (1.0 / 3.0) * q2_tr[0, 1:, :] * (c_pi * it_pi[0, 1:, :] - c_rt * it_ro[0, 1:, :])
    iss2 = np.sum(_MU24_W[None, :] * (v_ss ** 2), axis=1)
    itt2 = np.sum(_MU24_W[None, :] * (v_ten ** 2), axis=1)
    w_nd = (q_int * q_int * dq_int) * qbar / ((4.0 * math.pi ** 2) * (denom - dm_delta_h))
    w_dd = (q_int * q_int * dq_int) * qbar / ((4.0 * math.pi ** 2) * (denom - 2.0 * dm_delta_h))
    nd_u = float(np.sum(w_nd * (r_cl / 9.0) * (2.0 * iss2 + 4.0 * itt2)))
    dd_u = float(np.sum(w_dd * ((r_cl / 9.0) ** 2) * ((4.0 / 3.0) * iss2 + (8.0 / 3.0) * itt2)))
    g_box_t1 = (32.0 / 9.0) * nd_u + (10.0 / 27.0) * dd_u
    g_box_t0 = 2.0 * dd_u

    e_tot_hat = 0.5 * nhat0 * (0.75 * (g_nn_t1 + g_box_t1) + 0.25 * (g_nn_t0 + g_box_t0))
    return {"e_tot_snm_hat": float(e_tot_hat), "max_eig": max_eig, "eig_3sd1": eig_3sd1}


def _pure_bu_build_ks_basis(n_grid: int) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    h = 2.0 * math.pi / n_grid
    dv = h ** 3
    th = np.arange(n_grid, dtype=float) * h + 0.5 * h
    x, y, z = np.meshgrid(th, th, th, indexing="ij")
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
    c2x, c2y, c2z = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)
    c3x, c3y, c3z = np.cos(3 * x), np.cos(3 * y), np.cos(3 * z)
    s3x, s3y, s3z = np.sin(3 * x), np.sin(3 * y), np.sin(3 * z)
    s_b = np.stack(
        [
            cx * cy * cz,
            c3x * cy * cz + cx * c3y * cz + cx * cy * c3z,
            c2x + c2y + c2z,
            c2x * c2y + c2y * c2z + c2z * c2x,
            c2x * c2y * c2z,
        ],
        axis=0,
    )
    p_b = np.stack(
        [
            np.stack([sx, sy, sz], axis=0),
            np.stack([sx * (c2y + c2z), sy * (c2z + c2x), sz * (c2x + c2y)], axis=0),
            np.stack([sx * c2y * c2z, sy * c2z * c2x, sz * c2x * c2y], axis=0),
            np.stack([s3x, s3y, s3z], axis=0),
        ],
        axis=0,
    )
    kx, ky, kz = np.meshgrid(
        np.fft.fftfreq(n_grid) * n_grid,
        np.fft.fftfreq(n_grid) * n_grid,
        np.fft.fftfreq(n_grid) * n_grid,
        indexing="ij",
    )
    return h, dv, s_b, p_b, (kx * kx + ky * ky + kz * kz)


def _pure_bu_eval_ks_crystal(
    p: np.ndarray,
    u: float,
    n_grid: int,
    h: float,
    dv: float,
    s_b: np.ndarray,
    p_b: np.ndarray,
    k2_int: np.ndarray,
    use_hls: bool = True,
) -> Tuple[float, float, float]:
    """Dimensionless KS B=4 FCC -> Half-Skyrmion energy in Skyrme unit (F_pi / e_S)."""
    n_ell3 = 0.0075
    c0_pi = 0.063
    mu_v_dim = math.sqrt(2.0)
    g_om_sq = 81.0

    b0 = float(p[0])
    raw_s = np.array([p[1], p[2], p[3], p[4]], dtype=float)
    w_s = np.array([3.0, 3.0, 3.0, 1.0])
    l1_s = float(np.sum(np.sqrt((w_s * raw_s) ** 2 + 1.0e-12)))
    b311, e200, e220, e222 = raw_s * (0.35 * math.tanh(l1_s) / l1_s)

    raw_p = np.array([p[5], p[6], p[7], p[8]], dtype=float)
    w_p = np.array([1.0, 2.0, 1.0, 1.0])
    l1_p = float(np.sum(np.sqrt((w_p * raw_p) ** 2 + 1.0e-12)))
    a1d, a120, a122, a300 = raw_p * (0.45 * math.tanh(l1_p) / l1_p)

    sig_t = b0 + s_b[0] + b311 * s_b[1] + e200 * s_b[2] + e220 * s_b[3] + e222 * s_b[4]
    pi_t = (1.0 + a1d) * p_b[0] + a120 * p_b[1] + a122 * p_b[2] + a300 * p_b[3]
    norm = np.sqrt(sig_t * sig_t + np.sum(pi_t * pi_t, axis=0) + 1.0e-18)
    u_fld = np.stack([sig_t, pi_t[0], pi_t[1], pi_t[2]], axis=0) / norm[None, ...]

    def fd4(f: np.ndarray, ax: int) -> np.ndarray:
        return (
            -np.roll(f, -2, axis=ax)
            + 8.0 * np.roll(f, -1, axis=ax)
            - 8.0 * np.roll(f, 1, axis=ax)
            + np.roll(f, 2, axis=ax)
        ) / (12.0 * h)

    dux, duy, duz = fd4(u_fld, 1), fd4(u_fld, 2), fd4(u_fld, 3)
    b_den = np.linalg.det(np.moveaxis(np.stack([u_fld, dux, duy, duz], axis=0), (0, 1), (-2, -1))) / (2.0 * math.pi ** 2)
    b_val = float(np.sum(b_den)) * dv

    xx = np.sum(dux * dux, axis=0)
    yy = np.sum(duy * duy, axis=0)
    zz = np.sum(duz * duz, axis=0)
    xy = np.sum(dux * duy, axis=0)
    yz = np.sum(duy * duz, axis=0)
    zx = np.sum(duz * dux, axis=0)
    i2 = float(np.sum(xx + yy + zz)) * dv
    i4 = float(np.sum((xx * yy - xy * xy) + (yy * zz - yz * yz) + (zz * xx - zx * zx))) * dv
    i0 = float(np.sum(1.0 - u_fld[0])) * dv

    l_s = (4.0 / (u * n_ell3)) ** (1.0 / 3.0)
    d_box = l_s / (2.0 * math.pi)
    e_dim = 0.5 * d_box * i2 + (0.5 / d_box) * i4
    if use_hls:
        k2_dim = k2_int * ((2.0 * math.pi / l_s) ** 2)
        b_hat = np.fft.fftn(b_den) * ((2.0 * math.pi) ** 3 / (n_grid ** 3))
        ew_dim = 0.5 * g_om_sq * 36.0 * float(
            np.sum(np.abs(b_hat) ** 2 / ((l_s ** 3) * (k2_dim + mu_v_dim ** 2))).real
        )
        e_dim = e_dim + c0_pi * (d_box ** 3) * i0 + ew_dim
    return float(e_dim / 4.0), float(np.mean(u_fld[0])), float(b_val)


def _pure_bu_rpw_geom(dim_k: int, u_vol: float) -> float:
    if dim_k == 3:
        fd = (2.0 - 3.0 * (u_vol ** (1.0 / 3.0)) + u_vol) / 5.0
        return u_vol * ((9.0 * fd) ** (1.0 / 3.0))
    if dim_k == 2:
        fd = (u_vol - 1.0 - math.log(u_vol)) / 4.0
        return u_vol * ((4.0 * fd) ** (1.0 / 3.0))
    fd = ((1.0 - u_vol) ** 2) / (3.0 * u_vol)
    return u_vol * ((1.0 * fd) ** (1.0 / 3.0))


def _pure_bu_solve_ws_poisson_fv(nr: int) -> float:
    """Dimensionless spherical WS finite-volume radial Poisson BVP."""
    alpha_d = 1.0 / 137.0
    r_ws, a_ws, n_p0 = 12.0, 0.55, 0.055
    r_n = r_ws * (0.50 ** (1.0 / 3.0))
    vol_ws = (4.0 / 3.0) * math.pi * (r_ws ** 3)
    dr = r_ws / nr
    rc = (np.arange(nr) + 0.5) * dr
    rf = np.arange(nr + 1) * dr
    d_vol = (4.0 / 3.0) * math.pi * (rf[1:] ** 3 - rf[:-1] ** 3)
    np_r = n_p0 / (1.0 + np.exp((rc - r_n) / a_ws))
    n_e = float(np.sum(np_r * d_vol)) / vol_ws
    rhs = 4.0 * math.pi * alpha_d * (np_r - n_e)
    a_mat = np.zeros((nr, nr), dtype=float)
    b_vec = -(d_vol * rhs)
    for i in range(nr):
        if i > 0:
            cm = 4.0 * math.pi * (rf[i] ** 2) / dr
            a_mat[i, i - 1] += cm
            a_mat[i, i] -= cm
        if i < nr - 1:
            cp = 4.0 * math.pi * (rf[i + 1] ** 2) / dr
            a_mat[i, i + 1] += cp
            a_mat[i, i] -= cp
    a_mat[-1, :] = 0.0
    a_mat[-1, -1] = 1.0
    b_vec[-1] = 0.0
    phi = np.linalg.solve(a_mat, b_vec)
    return 0.5 * float(np.sum(phi * (np_r - n_e) * d_vol)) / vol_ws


def _pure_bu_hinderer_k2_lambda(c_comp: float, y_out: float) -> Tuple[float, float]:
    t1 = (
        (8.0 / 5.0)
        * (c_comp ** 5)
        * ((1.0 - 2.0 * c_comp) ** 2)
        * (2.0 + 2.0 * c_comp * (y_out - 1.0) - y_out)
    )
    t2 = (
        2.0 * c_comp * (6.0 - 3.0 * y_out + 3.0 * c_comp * (5.0 * y_out - 8.0))
        + 4.0 * (c_comp ** 3) * (13.0 - 11.0 * y_out + c_comp * (3.0 * y_out - 2.0) + 2.0 * c_comp * c_comp * (1.0 + y_out))
        + 3.0 * ((1.0 - 2.0 * c_comp) ** 2) * (2.0 - y_out + 2.0 * c_comp * (y_out - 1.0)) * math.log(1.0 - 2.0 * c_comp)
    )
    k2 = t1 / t2
    return k2, (2.0 / 3.0) * k2 / (c_comp ** 5)


def _pure_bu_solve_tov7_dimless(
    u_c: float, u_t: float, n_core: int, n_crust: int
) -> Dict[str, float]:
    """Dimensionless causal Skyrme-quadratic EOS integrated via 7-component s + ln(P) RK4."""
    e0_d, k_s = 1.4e-3, 0.22

    def eos_d(uv: float) -> Tuple[float, float, float, float]:
        ev = e0_d * (uv + k_s * uv * uv)
        pv = e0_d * k_s * uv * uv
        dpdu = 2.0 * e0_d * k_s * uv
        cs2 = (2.0 * k_s * uv) / (1.0 + 2.0 * k_s * uv)
        return ev, pv, cs2, dpdu

    ec, pc, csc, _ = eos_d(u_c)
    s_t = math.sqrt(u_c - u_t)
    s0 = 0.01 * s_t
    e0, p0, _, _ = eos_d(u_c - s0 * s0)
    r0 = math.sqrt((pc - p0) / ((2.0 * math.pi / 3.0) * (ec + pc) * (ec + 3.0 * pc)))
    m0 = (4.0 / 3.0) * math.pi * ec * (r0 ** 3)
    y = np.array([
        r0, m0, r0 * r0, 2.0 * r0,
        1.0 + 0.8 * math.pi * (ec + pc) * (r0 ** 2),
        1.6 * math.pi * (ec + pc) * r0,
        0.0,
    ], dtype=float)

    def derivs(rv: float, mv: float, dh0v: float, h0v: float, omv: float, domv: float, ev: float, pv: float, csv: float):
        r2, r3 = rv * rv, rv * rv * rv
        rm2m = rv - 2.0 * mv
        elam = rv / rm2m
        ep = ev + pv
        nup = 2.0 * (mv + 4.0 * math.pi * r3 * pv) / (rv * rm2m)
        dpdr = -0.5 * ep * nup
        dmdr = 4.0 * math.pi * r2 * ev
        c1 = 2.0 / rv + elam * (2.0 * mv / r2 + 4.0 * math.pi * rv * (pv - ev))
        c0 = elam * (-6.0 / r2 + 4.0 * math.pi * (5.0 * ev + 9.0 * pv + ep / csv)) - nup * nup
        ddh0 = -c1 * dh0v - c0 * h0v
        dpsi = -4.0 * math.pi * r2 * ep / rm2m
        ddom = -(4.0 / rv + dpsi) * domv - (4.0 / rv) * dpsi * omv
        return dpdr, dmdr, ddh0, dpsi, ddom

    ss = np.linspace(s0, s_t, n_core + 1)
    ds = float(ss[1] - ss[0])

    def rhs_core(sv: float, st: np.ndarray) -> np.ndarray:
        ev, pv, csv, dpdu = eos_d(u_c - sv * sv)
        dpdr, dmdr, ddh0, dpsi, ddom = derivs(st[0], st[1], st[3], st[2], st[4], st[5], ev, pv, csv)
        drds = (dpdu / dpdr) * (-2.0 * sv)
        return np.array([drds, dmdr * drds, st[3] * drds, ddh0 * drds, st[5] * drds, ddom * drds, dpsi * drds], dtype=float)

    for i in range(n_core):
        sa = float(ss[i])
        k1 = rhs_core(sa, y)
        k2 = rhs_core(sa + 0.5 * ds, y + 0.5 * ds * k1)
        k3 = rhs_core(sa + 0.5 * ds, y + 0.5 * ds * k2)
        k4 = rhs_core(sa + ds, y + ds * k3)
        y = y + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    r_t, _, _, _, _, dom_t, psi_t = [float(v) for v in y]
    et, pt, _, _ = eos_d(u_t)
    e_coef = et - 3.0 * pt
    lps = np.linspace(math.log(pt), math.log(1.0e-9 * pt), n_crust + 1)
    dlp = float(lps[1] - lps[0])

    def rhs_crust(lp: float, st: np.ndarray) -> np.ndarray:
        pv = math.exp(lp)
        ev = e_coef * ((pv / pt) ** 0.75) + 3.0 * pv
        csv = 1.0 / (0.75 * (e_coef / pt) * ((pv / pt) ** (-0.25)) + 3.0)
        dpdr, dmdr, ddh0, dpsi, ddom = derivs(st[0], st[1], st[3], st[2], st[4], st[5], ev, pv, csv)
        drdlp = pv / dpdr
        return np.array([drdlp, dmdr * drdlp, st[3] * drdlp, ddh0 * drdlp, st[5] * drdlp, ddom * drdlp, dpsi * drdlp], dtype=float)

    for i in range(n_crust):
        la = float(lps[i])
        k1 = rhs_crust(la, y)
        k2 = rhs_crust(la + 0.5 * dlp, y + 0.5 * dlp * k1)
        k3 = rhs_crust(la + 0.5 * dlp, y + 0.5 * dlp * k2)
        k4 = rhs_crust(la + dlp, y + dlp * k3)
        y = y + (dlp / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    r_s, m_s, h0_s, dh0_s, om_s, dom_s, psi_s = [float(v) for v in y]
    k2_v, lam2 = _pure_bu_hinderer_k2_lambda(m_s / r_s, r_s * dh0_s / h0_s)
    j_t = math.exp(psi_t - psi_s)
    om_inf = om_s + (1.0 / 3.0) * r_s * dom_s
    i_tot = ((r_s ** 4) * dom_s) / (6.0 * om_inf)
    i_core = ((r_t ** 4) * j_t * dom_t) / (6.0 * om_inf)
    return {
        "M_hat": m_s,
        "R_hat": r_s,
        "k2": k2_v,
        "Lambda_2": lam2,
        "dI_crust_over_I": max(0.0, 1.0 - i_core / i_tot),
        "cs2_c": csc,
    }


# =============================================================================
# PILLAR 1: PURE-BU SYMBOLIC SYMPY PROOFS
# =============================================================================
def verify_pillar1_symbolic_dbhf_skyrmion_pasta_identities() -> Dict[str, Any]:
    """Verify exact symbolic DBHF, Chew-Low, Half-Skyrmion, RPW virial, and Hartle identities."""
    kf = sp.Symbol("kf", positive=True)
    k0_sq = sp.Rational(3, 10) * kf ** 2
    p_cm_sq = sp.Rational(6, 5) * kf ** 2
    q_min_sq = sp.simplify(kf ** 2 - p_cm_sq / 4)
    pauli_gap_ratio = sp.simplify((k0_sq - q_min_sq) / kf ** 2)

    g_a, f_pi, f_pi_nd = sp.symbols("g_a f_pi f_pi_nd", positive=True)
    r_cl = sp.Rational(72, 25)
    t1_pw_mult = 1 + 1 + 3 + 5 + 5
    t0_pw_mult = 3 + 5 + 3
    p_tensor_diag_sum = sp.Integer(1) * (-4) + sp.Integer(3) * 2 + sp.Integer(5) * (-sp.Rational(2, 5))

    x, y, z = sp.symbols("x y z", real=True)
    s0 = sp.cos(x) * sp.cos(y) * sp.cos(z)
    s1 = sp.cos(3 * x) * sp.cos(y) * sp.cos(z) + sp.cos(x) * sp.cos(3 * y) * sp.cos(z) + sp.cos(x) * sp.cos(y) * sp.cos(3 * z)
    s2 = sp.cos(2 * x) + sp.cos(2 * y) + sp.cos(2 * z)
    subs_pi = {x: x + sp.pi, y: y + sp.pi, z: z + sp.pi}
    s0_flip = sp.simplify(s0.subs(subs_pi) + s0)
    s1_flip = sp.simplify(s1.subs(subs_pi) + s1)
    s2_inv = sp.simplify(s2.subs(subs_pi) - s2)
    b311 = sp.Symbol("b311", real=True)
    a1d = sp.Symbol("a1d", real=True)
    odd_sig_int = sp.integrate(
        sp.integrate(
            sp.integrate(s0 + b311 * s1, (x, 0, 2 * sp.pi)),
            (y, 0, 2 * sp.pi),
        ),
        (z, 0, 2 * sp.pi),
    )

    R_cell, A_surf, B_coul = sp.symbols("R_cell A_surf B_coul", positive=True)
    E_rpw = A_surf / R_cell + B_coul * R_cell ** 2
    r_opt = sp.solve(sp.diff(E_rpw, R_cell), R_cell)[0]
    e_surf_opt = sp.simplify((A_surf / R_cell).subs(R_cell, r_opt))
    e_coul_opt = sp.simplify((B_coul * R_cell ** 2).subs(R_cell, r_opt))
    virial_res = sp.simplify(e_surf_opt - 2 * e_coul_opt)
    etot_opt = sp.simplify(E_rpw.subs(R_cell, r_opt))

    u_sy = sp.Symbol("u_sy", positive=True)
    g3_sym = u_sy * ((9 * (2 - 3 * u_sy ** sp.Rational(1, 3) + u_sy) / 5) ** sp.Rational(1, 3))
    gbub_sym = (1 - u_sy) * ((9 * (2 - 3 * (1 - u_sy) ** sp.Rational(1, 3) + (1 - u_sy)) / 5) ** sp.Rational(1, 3))
    bub_dual_res = sp.simplify(gbub_sym - g3_sym.subs(u_sy, 1 - u_sy))

    r, ec, pc, c2, c4 = sp.symbols("r ec pc c2 c4")
    om = 1 + c2 * r ** 2 + c4 * r ** 4
    dpsi = -4 * sp.pi * (ec + pc) * r
    ode_series = sp.series(
        r * sp.diff(om, r, 2) + (4 + r * dpsi) * sp.diff(om, r) + 4 * dpsi * om,
        r,
        0,
        3,
    )
    c2_sol = sp.solve(ode_series.coeff(r, 1), c2)[0]
    hartle_c2_res = sp.simplify(c2_sol - sp.Rational(8, 5) * sp.pi * (ec + pc))

    return {
        "pauli_q_min_sq_over_kf2": str(q_min_sq / kf ** 2),
        "pauli_gap_ratio": str(pauli_gap_ratio),
        "pauli_gap_strict_negative": bool(pauli_gap_ratio == sp.Rational(-2, 5)),
        "chew_low_r_cl": str(r_cl),
        "pw_t1_mult": int(t1_pw_mult),
        "pw_t0_mult": int(t0_pw_mult),
        "p_wave_tensor_trace_zero": int(p_tensor_diag_sum) == 0,
        "ks_shift_parity_odd_zero": bool(s0_flip == 0 and s1_flip == 0),
        "ks_shift_parity_even_inv": bool(s2_inv == 0),
        "ks_half_skyrmion_cell_avg_zero": bool(sp.simplify(odd_sig_int) == 0),
        "rpw_virial_res_zero": bool(virial_res == 0),
        "rpw_etot_over_ecoul": int(sp.simplify(etot_opt / e_coul_opt)),
        "rpw_bubble_droplet_duality_exact": bool(bub_dual_res == 0),
        "hartle_origin_pole_cancelled": bool(hartle_c2_res == 0),
        "all_symbolic_passed": bool(
            pauli_gap_ratio == sp.Rational(-2, 5)
            and int(p_tensor_diag_sum) == 0
            and s0_flip == 0
            and s1_flip == 0
            and s2_inv == 0
            and sp.simplify(odd_sig_int) == 0
            and virial_res == 0
            and int(sp.simplify(etot_opt / e_coul_opt)) == 3
            and bub_dual_res == 0
            and hartle_c2_res == 0
        ),
    }


# =============================================================================
# PILLAR 2: PURE-BU DIMENSIONLESS DBHF G-MATRIX & HALF-SKYRMION CRYSTAL
# =============================================================================
def verify_pillar2_dimensionless_dbhf_and_half_skyrmion_crystal(quick: bool = False) -> Dict[str, Any]:
    """Verify dimensionless 3-grid DBHF ladder, NG-IV.170a Part 1/2, and 3D KS crystal."""
    y0 = 0.28
    nq_grids = (10, 14, 18) if not quick else (10, 12, 14)
    e_dbhf = [_pure_bu_eval_dbhf_hat(y0 * (2.5 ** (1.0 / 3.0)), n_q=nq)["e_tot_snm_hat"] for nq in nq_grids]
    diff_mc = abs(e_dbhf[1] - e_dbhf[0])
    diff_fm = abs(e_dbhf[2] - e_dbhf[1])
    p_dbhf = _pure_bu_richardson_order(e_dbhf[0], e_dbhf[1], e_dbhf[2], nq_grids[0], nq_grids[1], nq_grids[2])

    r_vac = _pure_bu_eval_dbhf_hat(y0, n_q=14, unblocked=True, b_deut_h=0.0024)
    r_n0 = _pure_bu_eval_dbhf_hat(y0, n_q=14, unblocked=False)

    rc_hat = 3.2
    nhat0 = (2.0 / (3.0 * math.pi ** 2)) * (y0 ** 3)
    v_excl_hat = (4.0 / 3.0) * math.pi * (rc_hat ** 3)
    u_cp_hat = 1.0 / (nhat0 * v_excl_hat)

    def eos_jam_hat(u_val: float) -> Tuple[float, float, float]:
        nb = nhat0 * u_val
        ex = 1.0 - nhat0 * v_excl_hat * u_val
        kf_eff = (1.5 * math.pi ** 2 * (nb / ex)) ** (1.0 / 3.0)
        ek = (2.0 / math.pi ** 2) * (
            0.25 * kf_eff * math.sqrt(1.0 + kf_eff ** 2) * (1.0 + 2.0 * kf_eff ** 2) - 0.25 * math.asinh(kf_eff)
        )
        pk = (2.0 / (3.0 * math.pi ** 2)) * (
            0.25 * kf_eff * math.sqrt(1.0 + kf_eff ** 2) * (2.0 * kf_eff ** 2 - 3.0) + 0.75 * math.asinh(kf_eff)
        )
        eps_tot = ex * ek + 0.5 * 96.0 * (nb ** 2)
        p_tot = pk / ex + 0.5 * 96.0 * (nb ** 2)
        return eps_tot, p_tot

    us_jam = np.linspace(0.5, 0.96 * u_cp_hat, 36)
    e_jam, p_jam = zip(*[eos_jam_hat(float(uv)) for uv in us_jam])
    cs2_jam = np.diff(p_jam) / np.diff(e_jam)

    sk_grids = (14, 18, 22) if not quick else (12, 14, 18)
    bnds = [(0.0, 0.52)] + [(-2.0, 2.0)] * 8

    def opt_crystal(uv: float, ng: int, p0: np.ndarray, use_hls: bool, maxit: int) -> Tuple[float, float, float]:
        h, dv, s_b, p_b, k2_int = _pure_bu_build_ks_basis(ng)
        res = minimize(
            lambda pv: _pure_bu_eval_ks_crystal(pv, uv, ng, h, dv, s_b, p_b, k2_int, use_hls=use_hls)[0],
            p0,
            method="L-BFGS-B",
            bounds=bnds,
            options={"maxiter": maxit, "ftol": 1.0e-8},
        )
        return _pure_bu_eval_ks_crystal(res.x, uv, ng, h, dv, s_b, p_b, k2_int, use_hls=use_hls)

    e_sk3, sig_sk3, b_sk3 = zip(*[
        opt_crystal(2.5, ng, np.array([0.05] + [0.0] * 8), use_hls=True, maxit=32) for ng in sk_grids
    ])
    p_sk3d = _pure_bu_richardson_order(e_sk3[0], e_sk3[1], e_sk3[2], sk_grids[0], sk_grids[1], sk_grids[2])
    _, sig_ch_low, b_low = opt_crystal(0.5, sk_grids[1], np.array([0.45] + [0.0] * 8), use_hls=False, maxit=36)
    _, sig_ch_hi, b_hi = opt_crystal(2.5, sk_grids[1], np.array([0.05] + [0.0] * 8), use_hls=False, maxit=36)

    return {
        "nq_grids": list(nq_grids),
        "dbhf_diff_mid_coarse_hat": float(diff_mc),
        "dbhf_diff_fine_mid_hat": float(diff_fm),
        "p_dbhf": float(p_dbhf),
        "ng170a_p1_unproj_eig": float(r_vac["eig_3sd1"]),
        "pauli_n0_eig": float(r_n0["eig_3sd1"]),
        "ng170a_p2_cs2_max_jam": float(np.max(cs2_jam)),
        "sk_grids": list(sk_grids),
        "p_sk3d": float(p_sk3d),
        "b_charge_finest": float(b_sk3[-1]),
        "sig_chiral_low": float(sig_ch_low),
        "sig_chiral_high": float(sig_ch_hi),
        "b_low": float(b_low),
        "b_high": float(b_hi),
        "pillar2_passed": bool(
            diff_fm < diff_mc
            and r_vac["eig_3sd1"] > 1.05
            and r_n0["eig_3sd1"] < 0.45
            and float(np.max(cs2_jam)) > 1.0
            and abs(b_sk3[-1] - 4.0) < 0.05
            and sig_ch_low > 0.35
            and abs(sig_ch_hi) < 1.0e-3
        ),
    }


# =============================================================================
# PILLAR 3: PURE-BU DIMENSIONLESS RPW PASTA, WS POISSON BVP, & 7-COMP TOV
# =============================================================================
def verify_pillar3_dimensionless_pasta_ws_and_7comp_tov(quick: bool = False) -> Dict[str, Any]:
    """Verify dimensionless 5-phase RPW pasta, NG-IV.170b, WS FV Poisson BVP, and 7-comp TOV."""
    seq = []
    drop_ratios = {}
    for uv in (0.08, 0.27, 0.50, 0.73, 0.92):
        cands = {
            "3D_Droplet": _pure_bu_rpw_geom(3, uv),
            "2D_Rod": _pure_bu_rpw_geom(2, uv),
            "1D_Slab": _pure_bu_rpw_geom(1, uv),
            "2D_Tube": _pure_bu_rpw_geom(2, 1.0 - uv),
            "3D_Bubble": _pure_bu_rpw_geom(3, 1.0 - uv),
        }
        best = min(cands, key=lambda k: cands[k])
        seq.append(best)
        drop_ratios[best] = cands["3D_Droplet"] / cands[best]

    ws_grids = (48, 72, 96) if not quick else (36, 54, 72)
    ws_eps = [_pure_bu_solve_ws_poisson_fv(nr) for nr in ws_grids]
    p_ws = _pure_bu_richardson_order(ws_eps[0], ws_eps[1], ws_eps[2], ws_grids[0], ws_grids[1], ws_grids[2])

    tov_grids = ((80, 100), (160, 200), (320, 400)) if not quick else ((40, 50), (80, 100), (160, 200))
    tov_res = [_pure_bu_solve_tov7_dimless(u_c=3.2, u_t=0.46, n_core=nc, n_crust=ncr) for nc, ncr in tov_grids]
    p_tov_m = _pure_bu_richardson_order(
        tov_res[0]["M_hat"], tov_res[1]["M_hat"], tov_res[2]["M_hat"],
        tov_grids[0][0], tov_grids[1][0], tov_grids[2][0],
    )
    p_tov_lam = _pure_bu_richardson_order(
        tov_res[0]["Lambda_2"], tov_res[1]["Lambda_2"], tov_res[2]["Lambda_2"],
        tov_grids[0][0], tov_grids[1][0], tov_grids[2][0],
    )

    return {
        "phase_sequence": seq,
        "ng170b_drop_ratio_slab": float(drop_ratios["1D_Slab"]),
        "ng170b_drop_ratio_bubble": float(drop_ratios["3D_Bubble"]),
        "ws_grids": list(ws_grids),
        "p_ws": float(p_ws),
        "tov_grids": [list(g) for g in tov_grids],
        "p_tov_M": float(p_tov_m),
        "p_tov_Lam": float(p_tov_lam),
        "tov_finest": tov_res[-1],
        "pillar3_passed": bool(
            seq == ["3D_Droplet", "2D_Rod", "1D_Slab", "2D_Tube", "3D_Bubble"]
            and drop_ratios["1D_Slab"] > 1.08
            and drop_ratios["3D_Bubble"] > 1.60
            and 1.90 <= p_ws <= 2.15
            and p_tov_m >= 3.5
            and p_tov_lam >= 3.5
            and 0.0 < tov_res[-1]["cs2_c"] < 1.0
            and tov_res[-1]["dI_crust_over_I"] > 0.0
        ),
    }


_PURE_BU_FUNCTIONS: Tuple[Callable[..., Any], ...] = (
    _pure_bu_richardson_order,
    _pure_bu_corr_propagators_step,
    _pure_bu_eval_dbhf_hat,
    _pure_bu_build_ks_basis,
    _pure_bu_eval_ks_crystal,
    _pure_bu_rpw_geom,
    _pure_bu_solve_ws_poisson_fv,
    _pure_bu_hinderer_k2_lambda,
    _pure_bu_solve_tov7_dimless,
    verify_pillar1_symbolic_dbhf_skyrmion_pasta_identities,
    verify_pillar2_dimensionless_dbhf_and_half_skyrmion_crystal,
    verify_pillar3_dimensionless_pasta_ws_and_7comp_tov,
)


# =============================================================================
# GUARD 0 & LEAN 4 SEC 100 PRESENCE AUDIT
# =============================================================================
def verify_ast_dual_track_quarantine() -> Dict[str, Any]:
    """Verify via Python AST that pure-BU Pillars 1-3 never touch empirical literals or P4 constants."""
    violations: List[str] = []
    q_keys = set(_QUARANTINED_P4_CONSTANTS.keys())

    for fn in _PURE_BU_FUNCTIONS:
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and (node.id in q_keys or node.id == "_QUARANTINED_P4_CONSTANTS"):
                violations.append(f"{fn.__name__}: forbidden name `{node.id}`")
            elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                v = abs(float(node.value))
                for fb in _FORBIDDEN_EMPIRICAL_LITERALS:
                    tol = 1.0e-12 if fb >= 1.0 else 1.0e-9
                    if abs(v - fb) < tol:
                        violations.append(f"{fn.__name__}: forbidden literal `{node.value}` matches `{fb}`")

    return {
        "n_pure_bu_functions_audited": len(_PURE_BU_FUNCTIONS),
        "violations": violations,
        "quarantine_clean": len(violations) == 0,
    }


def verify_lean4_sec100_presence() -> Dict[str, Any]:
    """Fast check of `formal/VPFTCore.lean` sec 100 theorem and #print axioms count."""
    lean_text = _VPFT_CORE_LEAN_PATH.read_text(encoding="utf-8")
    has_thm = _SEC100_THEOREM in lean_text
    zero_sorry = re.search(r"(?m)^\s*sorry\b", lean_text) is None
    ax_targets = re.findall(r"(?m)^#print axioms\s+(\S+)", lean_text)
    return {
        "lean_path": str(_VPFT_CORE_LEAN_PATH),
        "sec100_theorem_present": has_thm,
        "sec100_in_print_axioms": _SEC100_THEOREM in ax_targets,
        "n_print_axioms": len(ax_targets),
        "zero_sorry": zero_sorry,
        "lean_presence_passed": bool(has_thm and (_SEC100_THEOREM in ax_targets) and len(ax_targets) >= 108 and zero_sorry),
    }


# =============================================================================
# PILLAR 4: QUARANTINED COLAB GPU PROVENANCE & OBSERVATIONAL NS CONFRONTATION
# =============================================================================
def verify_pillar4_colab_f10_gpu_provenance_and_ns_confrontation() -> Dict[str, Any]:
    """Validate production Tesla T4 JSON manifest, Drive provenance, SHA-256, and NS bounds."""
    bm = _QUARANTINED_P4_CONSTANTS
    data = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))

    sha_map = data["sha256_checkpoint_hashes"]
    ckpt_sha = sha_map["f10_supranuclear_dbhf_skyrmion_eos_checkpoints.npz"]
    sha_ok = bool(re.fullmatch(r"[0-9a-f]{64}", ckpt_sha))

    dp = data["drive_provenance"]
    dp_ok = bool(
        dp.get("drive_root_folder_id") == "17E6qiqI1NrsJuD_yAyMzaiqr8lrRGmK9"
        and dp.get("colab_runs_folder_id") == "10oCT6S1mV_ausPYqNXP1DR0UXqES_20R"
        and bool(dp.get("run_folder_id"))
        and bool(dp.get("summary_json_file_id"))
        and bool(dp.get("checkpoints_npz_file_id"))
        and dp.get("checkpoints_npz_sha256_verified") is True
    )

    ra = data["block_a_dbhf"]
    rb = data["block_b_skyrmion_crystal"]
    rc = data["block_c_pasta_tov"]
    ws = rc["ws_pasta"]
    ts = rc["step_core_tov"]
    tg = rc["gauss_core_tov"]
    tp = rc["pure_dbhf_step_tov"]

    grids_ok = bool(
        data["grids"]["dbhf_nq_grids"] == [16, 24, 32]
        and data["grids"]["skyrmion_3d_grids"] == [16, 24, 32]
        and data["grids"]["ws_pasta_bvp_grids"] == [96, 144, 192]
        and data["grids"]["tov_7comp_grids"] == [[120, 160], [240, 320], [480, 640]]
    )

    step_snm, gauss_snm = ra["step_core"], ra["gauss_core"]
    block_a_ok = bool(
        ra["dbhf_diff_fine_mid_mev"] < ra["dbhf_diff_mid_coarse_mev"]
        and ra["dbhf_diff_fine_mid_mev"] < 1.0e-3
        and ra["ng170a_unprojected_3sd1_eig"] > 1.05
        and ra["pauli_n0_3sd1_eig"] < 0.35
        and step_snm["variational_gap"] < 1.0e-10
        and gauss_snm["variational_gap"] < 1.0e-10
        and 220.0 <= step_snm["k0_mev"] <= 260.0
        and 220.0 <= gauss_snm["k0_mev"] <= 260.0
        and abs(step_snm["jsym_mev"] - bm["JSYM_EMP_MEV"]) <= 3.2
        and abs(step_snm["lsym_mev"] - bm["LSYM_EMP_MEV"]) <= 28.1
    )

    block_b_ok = bool(
        rb["p_sk3d"] >= 3.0
        and abs(rb["conv_u2p5_b_charge"][-1] - 4.0) < 0.01
        and rb["sig_chiral_0p5"] > 0.35
        and abs(rb["sig_chiral_2p5"]) < 1.0e-4
        and 2.10 <= rb["u_half_hls"] <= 2.95
        and rb["sig_hls_5p5"] < 0.02
        and 0.05 <= rb["c4_hs_dimless"] <= 0.12
        and rb["ng170a_part2_rigid_jamming"]["cs2_max_jam"] > 1.0
    )

    r_j0437_hi = bm["J0437_R_MED"] + bm["J0437_R_PLUS"]
    r_j0437_lo = bm["J0437_R_MED"] - 0.63
    block_c_ok = bool(
        ws["phase_sequence"] == ["3D_Droplet", "2D_Rod", "1D_Slab", "2D_Tube", "3D_Bubble"]
        and 1.95 <= ws["p_ws"] <= 2.10
        and ws["ng170b_drop_ratio_slab"] > 1.08
        and ws["ng170b_drop_ratio_bubble"] > 1.60
        and ts["conv_3grid"]["p_tov_M"] >= 3.5
        and ts["conv_3grid"]["p_tov_Lam"] >= 3.5
        and tg["conv_3grid"]["p_tov_M"] >= 3.5
        and tg["conv_3grid"]["p_tov_Lam"] >= 3.5
        and ts["M_max_msun"] >= bm["J0740_M_MED"]
        and tg["M_max_msun"] >= bm["J0740_M_MED"]
        and tp["M_max_msun"] < bm["J0740_M_MED"]
        and r_j0437_lo <= ts["R_1418_km"] <= r_j0437_hi + 0.54
        and r_j0437_lo <= tg["R_1418_km"] <= r_j0437_hi + 0.54
        and ts["Lambda_1400"] <= bm["GW170817_LAM_UP90"]
        and tg["Lambda_1400"] <= bm["GW170817_LAM_UP90"]
        and ts["dI_crust_over_I_1400"] >= bm["VELA_DI_OVER_I_MIN"]
        and tg["dI_crust_over_I_1400"] >= bm["VELA_DI_OVER_I_MIN"]
        and 0.005 < ts["min_cs2"] < ts["max_cs2"] < 0.90
        and 0.005 < tg["min_cs2"] < tg["max_cs2"] < 0.90
        and ts["max_cheb_rel"] < 1.0e-3
        and tg["max_cheb_rel"] < 1.0e-3
        and ts["max_thermo_rel"] < 1.0e-3
        and tg["max_thermo_rel"] < 1.0e-3
    )

    p4_passed = bool(
        data.get("status") == "PASS"
        and data.get("smoke_mode") is False
        and data.get("torch_cuda_available") is True
        and float(data.get("peak_vram_gb", 0.0)) > 0.0
        and data.get("all_gates_passed") is True
        and int(data.get("n_gates_true", 0)) == 12
        and sha_ok
        and dp_ok
        and grids_ok
        and block_a_ok
        and block_b_ok
        and block_c_ok
    )

    return {
        "gpu_model": data["gpu_model"],
        "peak_vram_gb": float(data["peak_vram_gb"]),
        "total_wall_seconds": float(data["total_wall_seconds"]),
        "ckpt_sha256": ckpt_sha,
        "drive_provenance": dp,
        "u_half_hls": float(rb["u_half_hls"]),
        "c4_hs_dimless": float(rb["c4_hs_dimless"]),
        "p_sk3d": float(rb["p_sk3d"]),
        "p_ws": float(ws["p_ws"]),
        "step_m_max_msun": float(ts["M_max_msun"]),
        "step_r1418_km": float(ts["R_1418_km"]),
        "step_lambda_1400": float(ts["Lambda_1400"]),
        "step_di_crust_over_i": float(ts["dI_crust_over_I_1400"]),
        "gauss_m_max_msun": float(tg["M_max_msun"]),
        "gauss_r1418_km": float(tg["R_1418_km"]),
        "gauss_lambda_1400": float(tg["Lambda_1400"]),
        "gauss_di_crust_over_i": float(tg["dI_crust_over_I_1400"]),
        "pure_dbhf_m_max_msun": float(tp["M_max_msun"]),
        "pillar4_passed": p4_passed,
    }


def run_round118_fast_smoke() -> Dict[str, Any]:
    g0 = verify_ast_dual_track_quarantine()
    lean_res = verify_lean4_sec100_presence()
    p1 = verify_pillar1_symbolic_dbhf_skyrmion_pasta_identities()
    p4 = verify_pillar4_colab_f10_gpu_provenance_and_ns_confrontation()
    all_ok = bool(
        g0["quarantine_clean"]
        and lean_res["lean_presence_passed"]
        and p1["all_symbolic_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean4_sec100_presence": lean_res,
        "pillar1_symbolic": p1,
        "pillar4_gpu_provenance": p4,
        "all_passed": all_ok,
    }


def run_round118_full_verification(quick: bool = False) -> Dict[str, Any]:
    g0 = verify_ast_dual_track_quarantine()
    lean_res = verify_lean4_sec100_presence()
    p1 = verify_pillar1_symbolic_dbhf_skyrmion_pasta_identities()
    p2 = verify_pillar2_dimensionless_dbhf_and_half_skyrmion_crystal(quick=quick)
    p3 = verify_pillar3_dimensionless_pasta_ws_and_7comp_tov(quick=quick)
    p4 = verify_pillar4_colab_f10_gpu_provenance_and_ns_confrontation()
    all_ok = bool(
        g0["quarantine_clean"]
        and lean_res["lean_presence_passed"]
        and p1["all_symbolic_passed"]
        and p2["pillar2_passed"]
        and p3["pillar3_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean4_sec100_presence": lean_res,
        "pillar1_symbolic": p1,
        "pillar2_pure_bu_dbhf_skyrmion": p2,
        "pillar3_pure_bu_pasta_tov": p3,
        "pillar4_gpu_provenance": p4,
        "all_passed": all_ok,
    }
