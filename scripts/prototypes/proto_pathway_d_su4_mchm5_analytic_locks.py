#!/usr/bin/env python3
"""Standalone CPU Prototype — Pathway D: Analytic & Reduced-Dimensional SU(4)_c / MCHM5 Locks.

Read-only exploratory prototype (zero pft5 imports, portable REPO_ROOT, < 20 s CPU runtime).
Covers all four Pathway D blocks:
  1. Block A — First-principles 4D chiral Dirac (16x16 Kronecker) + SU(N_c) derivation of
     the 4x4 Buras (Q_3..Q_6) Fierz-penguin 1-loop anomalous-dimension matrix, exact universal
     right-eigenvector theorem (resolving L5.2.22 caveat (ii)), and two-stage coupled 2-loop
     RK4 self-consistent M_int shift inside L5.2.22's [24.2, 31.65] PeV 3/3 enclosure window.
  2. Block B — Exact WSR1 + WSR2 two-resonance vector-axial bootstrap eliminating single-
     resonance HLS a_HLS = 2 (F_A = 0) sensitivity using F-07's 16^4 SU(4)_c r_AV and the
     3-site golden ratio, plus exact degree-1 sin^2(theta) linearity of 3-site MCHM5 gauge
     and top characteristic polynomials, exact golden-ratio WSR integral, and cutoff-free
     3-pole / 6-pole Cauchy residue Coleman-Weinberg formulas.
  3. Block C — Exact SU(4)_c Miransky-Maskawa-Fukuda critical coupling alpha_c(4) = 8*pi/45
     (NG-IV.204a subcritical / IR-free 1-gluon collapse) and kink-free composite-panel GL(4)
     1D radial confining SU(4)_c rainbow-ladder DSE solver with Pagels-Stokar Sigma(0)/f_PS.
  4. Block D — Exact SU(4)_c 3D Weyl-chamber GL(24)^3 Peter-Weyl character expansion,
     2D_4^* Symanzik (1, -1/12) Jensen variational mean-field vs F-07 16^4 GPU Monte Carlo,
     and NG-IV.204b three-part boundary (bare SC deficit & spurious MF bulk jump, SU(4)_c
     4x4 -> 10_s single-gluon MAC repulsion, and (y_L, y_R) overlap scale-invariance).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.linalg import expm
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
F07_MANIFEST = REPO_ROOT / "scripts" / "colab" / "manifests" / "f07_su4_quenched_summary.json"

# Frozen pure-BU L5.2.21 / L5.2.22 dimensionless spine parameters (no empirical units in Blocks A-D core)
_A_LO_R62 = 24.6378254
_A_HI_R62 = 25.4952040
_A_MID_R62 = 0.5 * (_A_LO_R62 + _A_HI_R62)
_X_EQ_R62 = 1.41076385
_DT_PS_R81 = 8.91024
_B1_PS = np.array([2.5, 17.0 / 6.0, 9.5], dtype=float)
_B2_PS = np.array(
    [[424.5, 4.5, 76.5], [22.5, 94.0 + 1.0 / 3.0, 6.0], [382.5, 6.0, 281.0]], dtype=float
)
_B1_INT = np.array([4.9, 13.0 / 6.0, -3.0], dtype=float)
_B2_INT = np.array(
    [[4.34, 4.5, 8.8], [1.5, 86.0 + 1.0 / 6.0, 12.0], [1.1, 4.5, 70.0]], dtype=float
)
_C_TOP_SM = np.array([1.7, 1.5, 2.0], dtype=float)

# L5.2.21 / L5.2.22 3-site top-sector witness
_YL_R80 = 1.35
_YR_R80 = 3.40
_DEL_R80 = 3.0
_M4P_R80 = 2.2
_M1P_R80 = 6.5
_M4M_R81 = 2.749
_M1M_R80 = 3.2
_GR_KSRF6 = math.pi * math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Block A: 4D chiral Dirac + SU(N_c) Buras 4x4 (Q_3..Q_6) Fierz-penguin RG
# ---------------------------------------------------------------------------
def _gamma_4d_weyl() -> Tuple[List[sp.Matrix], sp.Matrix, sp.Matrix, sp.Matrix]:
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    i2 = sp.eye(2)
    z2 = sp.zeros(2, 2)
    g0 = sp.BlockMatrix([[z2, i2], [i2, z2]]).as_explicit()
    g1 = sp.BlockMatrix([[z2, s1], [-s1, z2]]).as_explicit()
    g2 = sp.BlockMatrix([[z2, s2], [-s2, z2]]).as_explicit()
    g3 = sp.BlockMatrix([[z2, s3], [-s3, z2]]).as_explicit()
    g5 = sp.BlockMatrix([[-i2, z2], [z2, i2]]).as_explicit()
    pl = (sp.eye(4) - g5) / 2
    pr = (sp.eye(4) + g5) / 2
    return [g0, g1, g2, g3], g5, pl, pr


def _gamma_buras_4x4(nc: int, nf: int) -> np.ndarray:
    """Exact 1-loop (Q_3, Q_4, Q_5, Q_6) anomalous-dimension matrix (Buras hep-ph/9806471 Eq. 5.9)."""
    gp = np.array([-1.0 / nc, 1.0, -1.0 / nc, 1.0], dtype=float)
    mat = np.zeros((4, 4), dtype=float)
    # Current-current + Fierz part (LL block: Q_3, Q_4; LR block: Q_5, Q_6)
    mat[0, 0] = -6.0 / nc
    mat[0, 1] = 6.0
    mat[1, 0] = 6.0
    mat[1, 1] = -6.0 / nc
    mat[2, 2] = 6.0 / nc
    mat[2, 3] = -6.0
    mat[3, 2] = 0.0
    mat[3, 3] = -6.0 * (nc * nc - 1.0) / nc
    # 1-loop gluon-penguin insertion: (4/3) g_p on row Q_3; (2 n_f / 3) g_p on rows Q_4, Q_6
    mat[0, :] += (4.0 / 3.0) * gp
    mat[1, :] += (2.0 * nf / 3.0) * gp
    mat[3, :] += (2.0 * nf / 3.0) * gp
    return mat


def _integrate_cvec_2loop_rk4(
    b1: np.ndarray,
    b2: np.ndarray,
    dt: float,
    y0: np.ndarray,
    idx: int,
    gamma0_mat: np.ndarray,
    c0: np.ndarray,
    n_steps: int = 128,
    c_top: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Coupled RK4 for dy/dt = -b1/(2pi) - (b2@y^-1)/(8pi^2) (+ top), dC/dt = +(gamma0^T/(4pi y[idx])) C."""
    alpha_t = (0.90**2) / (4.0 * math.pi)
    inv2pi = 1.0 / (2.0 * math.pi)
    inv8pi2 = 1.0 / (8.0 * math.pi * math.pi)
    g_mat_4pi = gamma0_mat.T / (4.0 * math.pi)
    top = (c_top * alpha_t * inv8pi2) if c_top is not None else 0.0
    h = dt / float(n_steps)
    y = np.asarray(y0, dtype=float).copy()
    c_v = np.asarray(c0, dtype=float).copy()

    def _rhs(yv: np.ndarray, cv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        inv_y = 1.0 / yv
        dy = -b1 * inv2pi - (b2 @ inv_y) * inv8pi2 + top
        dc = (g_mat_4pi * float(inv_y[idx])) @ cv
        return dy, dc

    for _ in range(n_steps):
        k1y, k1c = _rhs(y, c_v)
        k2y, k2c = _rhs(y + 0.5 * h * k1y, c_v + 0.5 * h * k1c)
        k3y, k3c = _rhs(y + 0.5 * h * k2y, c_v + 0.5 * h * k2c)
        k4y, k4c = _rhs(y + h * k3y, c_v + h * k3c)
        y = y + (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        c_v = c_v + (h / 6.0) * (k1c + 2.0 * k2c + 2.0 * k3c + k4c)
    return y, c_v


def run_block_a() -> Dict[str, object]:
    # 1. Explicit 16x16 4D chiral Dirac spinor contractions (Feynman-gauge Lorentz average)
    gam, _, pl, pr = _gamma_4d_weyl()
    eta = [1, -1, -1, -1]
    t_lr = [sp.kronecker_product(g * pl, g * pr) for g in gam]
    # Direct LR operator O_LR = (gamma^mu P_L) (x) (gamma_mu P_R)
    o_lr = sp.zeros(16, 16)
    for m in range(4):
        o_lr += eta[m] * t_lr[m]

    # Exact leg-pair Feynman-gauge 1-loop Dirac factor D_{ij} acting on O_LL and O_LR:
    # Propagator momentum-flow orientation gives orient = +1 for opposite-charge (bar-ket) pairs
    # (1,2),(3,4),(1,4),(2,3) and orient = -1 for same-charge pairs (1,3),(2,4), yielding
    # D_LL = (+1, +1, -4, -4, +1, +1) and D_LR = (+1, +1, -1, -1, +4, +4).
    def _pair_contraction(i_leg: int, j_leg: int, a_l_mat: sp.Matrix, a_r_mat: sp.Matrix) -> sp.Matrix:
        orient = -1 if (i_leg, j_leg) in ((1, 3), (2, 4)) else 1
        s_mat = sp.zeros(16, 16)
        for mu in range(4):
            g_mu = gam[mu]
            for rho in range(4):
                g_rho = gam[rho]
                w = sp.Rational(orient, 4) * eta[mu] * eta[rho]
                lp = g_mu * g_rho if i_leg == 1 else sp.eye(4)
                lo = g_rho * g_mu if i_leg == 2 else sp.eye(4)
                rp = g_mu * g_rho if i_leg == 3 else sp.eye(4)
                ro = g_rho * g_mu if i_leg == 4 else sp.eye(4)
                if j_leg == 1:
                    lp = (g_mu * g_rho) * lp
                elif j_leg == 2:
                    lo = lo * (g_rho * g_mu)
                elif j_leg == 3:
                    rp = (g_mu * g_rho) * rp
                elif j_leg == 4:
                    ro = ro * (g_rho * g_mu)
                s_mat += w * sp.kronecker_product(lp * a_l_mat * lo, rp * a_r_mat * ro)
        return s_mat

    def _compute_dirac_ratios(p_right: sp.Matrix) -> Dict[Tuple[int, int], sp.Rational]:
        o_op = sp.zeros(16, 16)
        for m in range(4):
            o_op += eta[m] * sp.kronecker_product(gam[m] * pl, gam[m] * p_right)
        out: Dict[Tuple[int, int], sp.Rational] = {}
        for pair in ((1, 2), (3, 4), (1, 3), (2, 4), (1, 4), (2, 3)):
            acc = sp.zeros(16, 16)
            for m in range(4):
                acc += eta[m] * _pair_contraction(pair[0], pair[1], gam[m] * pl, gam[m] * p_right)
            s_val = None
            for idx in range(256):
                r_i, c_i = divmod(idx, 16)
                if o_op[r_i, c_i] != 0:
                    s_val = sp.simplify(acc[r_i, c_i] / o_op[r_i, c_i])
                    break
            assert s_val is not None and sp.simplify(acc - s_val * o_op) == sp.zeros(16, 16)
            out[pair] = s_val
        return out

    d_ll = _compute_dirac_ratios(pl)
    d_lr = _compute_dirac_ratios(pr)
    assert d_ll == {(1, 2): 1, (3, 4): 1, (1, 3): -4, (2, 4): -4, (1, 4): 1, (2, 3): 1}
    assert d_lr == {(1, 2): 1, (3, 4): 1, (1, 3): -1, (2, 4): -1, (1, 4): 4, (2, 3): 4}

    # Verify longitudinal/eikonal Ward identity: (q1+q2+q3+q4)^2 = 0 => sum_{i<j} q_i q_j + (1/2) sum q_i^2 = 0
    charges = {1: 1, 2: -1, 3: 1, 4: -1}
    eikonal_ward = sum(charges[i] * charges[j] for i, j in d_lr) + sp.Rational(1, 2) * sum(v * v for v in charges.values())
    assert eikonal_ward == 0

    # 2. First-principles SU(N_c) 6-pair Fierz color contraction deriving gamma_(3,4)^cc and gamma_(5,6)^cc
    nc_s, l_s = sp.symbols("N_c L", positive=True, real=True)
    cf_s = (nc_s**2 - 1) / (2 * nc_s)
    c_mats = {
        (1, 2): sp.Matrix([[cf_s, 0], [sp.Rational(1, 2), -1 / (2 * nc_s)]]),
        (3, 4): sp.Matrix([[cf_s, 0], [sp.Rational(1, 2), -1 / (2 * nc_s)]]),
        (1, 3): sp.Matrix([[-1 / (2 * nc_s), sp.Rational(1, 2)], [sp.Rational(1, 2), -1 / (2 * nc_s)]]),
        (2, 4): sp.Matrix([[-1 / (2 * nc_s), sp.Rational(1, 2)], [sp.Rational(1, 2), -1 / (2 * nc_s)]]),
        (1, 4): sp.Matrix([[-1 / (2 * nc_s), sp.Rational(1, 2)], [0, cf_s]]),
        (2, 3): sp.Matrix([[-1 / (2 * nc_s), sp.Rational(1, 2)], [0, cf_s]]),
    }
    g34_cc = sp.simplify(-2 * (sum((d_ll[p] * c_mats[p] for p in d_ll), sp.zeros(2, 2)) - 2 * cf_s * sp.eye(2)))
    g56 = sp.simplify(-2 * (sum((d_lr[p] * c_mats[p] for p in d_lr), sp.zeros(2, 2)) - 2 * cf_s * sp.eye(2)))
    assert sp.simplify(g34_cc - sp.Matrix([[-6 / nc_s, 6], [6, -6 / nc_s]])) == sp.zeros(2, 2)
    assert sp.simplify(g56 - sp.Matrix([[6 / nc_s, -6], [0, -6 * (nc_s**2 - 1) / nc_s]])) == sp.zeros(2, 2)

    # Exact universal SU(N_c) (Q_5, Q_6) right-eigenvector theorem in SymPy
    v_vsa = sp.Matrix([1 / nc_s, 1])
    lam_vsa = -6 * (nc_s**2 - 1) / nc_s
    eig_res = sp.simplify(g56 * v_vsa - lam_vsa * v_vsa)
    assert eig_res == sp.zeros(2, 1)
    # Tree Fierz projection: C_0 = (-1/N_c, 1)^T => C_0^T v_VSA = (N_c^2 - 1) / N_c^2
    c0_fierz = sp.Matrix([-1 / nc_s, 1])
    amp_target = sp.simplify((1 - 1 / nc_s**2) * sp.exp(6 * (nc_s**2 - 1) / nc_s * l_s))
    exp_neg_gt = (-(g56.T) * l_s).exp()
    amp_exp = sp.simplify((exp_neg_gt * c0_fierz).dot(v_vsa))
    assert sp.simplify(amp_exp - amp_target) == 0

    # Verify Buras hep-ph/9806471 Eq. (5.9) reproduction at N_c = 3
    g_buras_nc3_nf5 = _gamma_buras_4x4(3, 5)
    buras_ref = np.array(
        [
            [-22.0 / 9.0, 22.0 / 3.0, -4.0 / 9.0, 4.0 / 3.0],
            [44.0 / 9.0, 4.0 / 3.0, -10.0 / 9.0, 10.0 / 3.0],
            [0.0, 0.0, 2.0, -6.0],
            [-10.0 / 9.0, 10.0 / 3.0, -10.0 / 9.0, -38.0 / 3.0],
        ],
        dtype=float,
    )
    buras_err = float(np.max(np.abs(g_buras_nc3_nf5 - buras_ref)))
    assert buras_err < 1.0e-14

    # 3. Stage I (SU(4)_c, [M_PS, mu_UV]) + Stage II (SU(3)_c, [M_int, M_PS]) RG comparison
    # Reproduce L5.2.22 baseline:
    b4_ps = 2.5
    y4_mps_1l = _A_MID_R62 - (b4_ps / (2.0 * math.pi)) * (-_DT_PS_R81)
    l_1l = math.log(y4_mps_1l / _A_MID_R62) / (2.0 * b4_ps)  # > 0 since y4(M_PS) > y4(mu_UV)
    amp_diag_1l = math.exp(22.5 * l_1l)
    amp_nf0_1l = (15.0 / 16.0) * math.exp(22.5 * l_1l)
    g56_4_nf6 = _gamma_buras_4x4(4, 6)[2:, 2:]
    g4_4_nf6 = _gamma_buras_4x4(4, 6)
    c0_2 = np.array([-0.25, 1.0], dtype=float)
    v_2 = np.array([0.25, 1.0], dtype=float)
    c0_4 = np.array([0.0, 0.0, -0.25, 1.0], dtype=float)
    v_4_lr = np.array([0.0, 0.0, 0.25, 1.0], dtype=float)
    amp_lr_nf6_1l = float((expm(-g56_4_nf6.T * l_1l) @ c0_2) @ v_2)
    amp_4x4_nf6_1l = float((expm(-g4_4_nf6.T * l_1l) @ c0_4) @ v_4_lr)

    # Full coupled 2-loop RK4 two-stage self-consistent M_int (uses L5.2.22's tr_gopt_l12 = 0.932182)
    e_pl_gev = 1.220890e19
    mu_uv_gev = e_pl_gev / _X_EQ_R62
    g0_sq_uv = 4.0 * math.pi / _A_MID_R62
    tr_gopt_l12 = 0.932182
    c6_uv_hi_r81 = 8.0 * g0_sq_uv * (15.0 / 8.0) * (tr_gopt_l12 / 8.0)
    m_ps_gev = 1.0e15
    m_dim6_gev = (m_ps_gev**3) / (mu_uv_gev**2)
    y_uv_vec = np.array([_A_MID_R62, _A_MID_R62, _A_MID_R62], dtype=float)
    dt_ps_phys = math.log(m_ps_gev / mu_uv_gev)

    m_int_table: Dict[str, Dict[str, float]] = {}
    for mode, g_mat, c0_m, v_m in (
        ("diag_L5222", np.array([[-22.5]]), np.array([1.0]), np.array([1.0])),
        ("nf0_exact_15_16", _gamma_buras_4x4(4, 0)[2:, 2:], c0_2, v_2),
        ("nf6_LR_2x2", g56_4_nf6, c0_2, v_2),
        ("nf6_full_4x4", g4_4_nf6, c0_4, v_4_lr),
    ):
        y_mps, c_mps = _integrate_cvec_2loop_rk4(_B1_PS, _B2_PS, dt_ps_phys, y_uv_vec, 0, g_mat, c0_m, 128)
        eta_st1 = float(c_mps @ v_m)
        y_sm0 = np.array([0.6 * y_mps[2] + 0.4 * y_mps[0], y_mps[1], y_mps[0]], dtype=float)
        m_cur = 2.0e7
        eta_st2 = 1.5
        for _ in range(30):
            _, c_int = _integrate_cvec_2loop_rk4(
                _B1_INT, _B2_INT, math.log(m_cur / m_ps_gev), y_sm0, 2, np.array([[-8.0]]), np.array([1.0]), 128, _C_TOP_SM
            )
            eta_st2 = float(c_int[0])
            m_cur = c6_uv_hi_r81 * eta_st1 * eta_st2 * m_dim6_gev
        m_pev = m_cur / 1.0e6
        m_int_table[mode] = {
            "eta_st1": eta_st1,
            "eta_st2": eta_st2,
            "eta_tot": eta_st1 * eta_st2,
            "M_int_hi_PeV": m_pev,
            "in_L5222_3of3_subband": bool(24.2 <= m_pev <= 31.65),
        }

    return {
        "dirac_lr_ratios": {str(k): str(v) for k, v in d_lr.items()},
        "eikonal_ward": int(eikonal_ward),
        "buras_nc3_nf5_err": buras_err,
        "l_1l_stage1": l_1l,
        "amp_diag_1l": amp_diag_1l,
        "amp_nf0_1l": amp_nf0_1l,
        "amp_lr_nf6_1l": amp_lr_nf6_1l,
        "amp_4x4_nf6_1l": amp_4x4_nf6_1l,
        "c6_uv_hi_r81": c6_uv_hi_r81,
        "m_int_table": m_int_table,
    }


# ---------------------------------------------------------------------------
# Block B: Exact WSR1+WSR2 axial bootstrap & 3-site MCHM5 Cauchy residues
# ---------------------------------------------------------------------------
def _m7_np(theta: float, yL: float, yR: float, m4p: float, m1p: float, m4m: float, m1m: float, dv: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    r2 = math.sqrt(2.0)
    return np.array(
        [
            [0.0, yL / r2, yL / r2, 0.0, 0.0, 0.0, 0.0],
            [0.0, m4p, 0.0, 0.0, dv, 0.0, 0.0],
            [0.0, 0.0, m4p, 0.0, 0.0, dv * c, dv * s],
            [0.0, 0.0, 0.0, m1p, 0.0, -dv * s, dv * c],
            [0.0, 0.0, 0.0, 0.0, m4m, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, m4m, 0.0],
            [yR, 0.0, 0.0, 0.0, 0.0, 0.0, m1m],
        ],
        dtype=float,
    )


def run_block_b(r_av_f07: float) -> Dict[str, object]:
    # 1. Exact WSR1 + WSR2 vector-axial bootstrap
    fv2_f07 = r_av_f07**2 / (r_av_f07**2 - 1.0)
    fa2_f07 = 1.0 / (r_av_f07**2 - 1.0)
    r_3site = (1.0 + math.sqrt(5.0)) / math.sqrt(2.0)
    fv2_3site_2res = r_3site**2 / (r_3site**2 - 1.0)
    assert abs(fv2_3site_2res - (math.sqrt(5.0) - 1.0)) < 1.0e-14
    fv2_3site_full_rho_m = (5.0 + math.sqrt(5.0)) / 5.0
    fv2_3site_full_rho_p = (5.0 - math.sqrt(5.0)) / 5.0
    assert abs(fv2_3site_full_rho_m + fv2_3site_full_rho_p - 2.0) < 1.0e-14
    g_rho_4 = math.pi * math.sqrt(3.0)

    # 2. Exact degree-1 sin^2(theta) linearity of 3-site gauge & top determinants
    lam, gr, g0, f, s2, yL, yR, m4p, m1p, m4m, m1m, dv = sp.symbols(
        "lam gr g0 f s2 yL yR m4p m1p m4m m1m dv", real=True
    )
    c_s, s_s = sp.symbols("c_s s_s", real=True)
    subs_cs = {c_s**k: (1 - s2) ** (k // 2) for k in range(12, 0, -2)}
    subs_cs.update({s_s**k: s2 ** (k // 2) for k in range(12, 0, -2)})
    mg = sp.Rational(1, 4) * sp.Matrix(
        [
            [2 * g0**2 * f**2, -2 * g0 * gr * f**2, 0, 0],
            [-2 * g0 * gr * f**2, 4 * gr**2 * f**2, 0, -2 * gr**2 * f**2 * c_s],
            [0, 0, 4 * gr**2 * f**2, -2 * gr**2 * f**2 * s_s],
            [0, -2 * gr**2 * f**2 * c_s, -2 * gr**2 * f**2 * s_s, 2 * gr**2 * f**2],
        ]
    )
    pg_poly = sp.Poly(sp.expand((lam * sp.eye(4) - mg).berkowitz_det()).subs(subs_cs), s2)
    assert pg_poly.degree() == 1
    p1_coeff_res = sp.simplify(pg_poly.coeff_monomial(s2) - g0**2 * gr**6 * f**8 / 16)
    assert p1_coeff_res == 0

    # Golden-ratio WSR integral exact check
    phi_gold = 0.5 * (1.0 + math.sqrt(5.0))
    i_wsr_exact = math.log(2.0) - (2.0 / math.sqrt(5.0)) * math.log(phi_gold)
    i_wsr_num, _ = quad(lambda u: 1.0 / ((u + 1.0) * (4.0 * u * u + 6.0 * u + 1.0)), 0.0, np.inf, epsabs=1e-13, epsrel=1e-13)
    assert abs(i_wsr_exact - i_wsr_num) < 1.0e-12

    # 3-pole exact gauge Cauchy residue vs adaptive quadrature (for g0 = 0.65, gr = pi*sqrt(2), f = 1)
    g0_v = 0.65
    gr_v = _GR_KSRF6
    # det(u I + M_G^2(theta)) = P_0(-u) + c1_g * sin^2(theta), P_0(-u) = u * prod_{k=1}^3 (u + r_k) > 0 for u > 0
    p0_fn = sp.lambdify((lam, gr, g0, f), pg_poly.coeff_monomial(1), "numpy")
    c1_g = float(pg_poly.coeff_monomial(s2).subs({gr: gr_v, g0: g0_v, f: 1.0}))
    mg_pi2 = np.array(
        [
            [0.5 * g0_v**2, -0.5 * g0_v * gr_v, 0.0, 0.0],
            [-0.5 * g0_v * gr_v, gr_v**2, 0.0, 0.0],
            [0.0, 0.0, gr_v**2, -0.5 * gr_v**2],
            [0.0, 0.0, -0.5 * gr_v**2, 0.5 * gr_v**2],
        ],
        dtype=float,
    )
    assert abs(np.linalg.det(np.eye(4) + mg_pi2) - (float(p0_fn(-1.0, gr_v, g0_v, 1.0)) + c1_g)) < 1.0e-9
    assert float(p0_fn(-1.0, gr_v, g0_v, 1.0)) > 0.0
    # 3-pole gauge CW potential coeff alpha_gauge: (9 / (32 pi^2)) int_0^infty u du [c1_g / P_0(-u)]
    alpha_g_quad, _ = quad(
        lambda u: (9.0 / (32.0 * math.pi**2)) * u * c1_g / float(p0_fn(-u, gr_v, g0_v, 1.0)),
        0.0,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
        limit=200,
    )
    # Exact 3-pole Cauchy residue sum: poles at P_0(-u) = 0 (3 positive masses r_k = m_k^2 > 0, plus u=0 massless photon!)
    mg0 = np.array(
        [
            [0.5 * g0_v**2, -0.5 * g0_v * gr_v, 0.0, 0.0],
            [-0.5 * g0_v * gr_v, gr_v**2, 0.0, -0.5 * gr_v**2],
            [0.0, 0.0, gr_v**2, 0.0],
            [0.0, -0.5 * gr_v**2, 0.0, 0.5 * gr_v**2],
        ],
        dtype=float,
    )
    ev0 = np.sort(np.linalg.eigvalsh(mg0))
    r_g = ev0[1:]
    res_sum_g = 0.0
    for k in range(3):
        denom = 1.0
        for j in range(3):
            if j != k:
                denom *= (r_g[j] - r_g[k])
        res_sum_g += -math.log(r_g[k]) / denom
    alpha_g_cauchy = (9.0 / (32.0 * math.pi**2)) * c1_g * res_sum_g
    alpha_g_err = abs(alpha_g_cauchy - alpha_g_quad)

    # 3. Exact degree-1 sin^2(theta) linearity of 7x7 top squared-mass polynomial Q_0 + Q_1 sin^2(theta)
    r2 = sp.sqrt(2)
    m7_s = sp.Matrix(
        [
            [0, yL / r2, yL / r2, 0, 0, 0, 0],
            [0, m4p, 0, 0, dv, 0, 0],
            [0, 0, m4p, 0, 0, dv * c_s, dv * s_s],
            [0, 0, 0, m1p, 0, -dv * s_s, dv * c_s],
            [0, 0, 0, 0, m4m, 0, 0],
            [0, 0, 0, 0, 0, m4m, 0],
            [yR, 0, 0, 0, 0, 0, m1m],
        ]
    )
    g7_s = m7_s.T * m7_s
    q_det = sp.expand((lam * sp.eye(7) - g7_s).berkowitz_det()).subs(subs_cs)
    q_poly = sp.Poly(q_det, s2)
    assert q_poly.degree() == 1
    q0_lam = sp.Poly(sp.expand(q_poly.coeff_monomial(1)), lam)
    q1_lam = sp.Poly(sp.expand(q_poly.coeff_monomial(s2)), lam)
    assert q1_lam.degree() == 4
    expected_q1_lead = dv**2 * (m1m**2 - m4m**2) * (m1p**2 - m4p**2)
    assert sp.simplify(q1_lam.LC() - expected_q1_lead) == 0

    # Degenerate custodian factorization check (M_{1+-} = M_{4+-})
    mp_s, mm_s = sp.symbols("mp_s mm_s", real=True)
    q1_deg = sp.Poly(sp.expand(q1_lam.as_expr().subs({m4p: mp_s, m1p: mp_s, m4m: mm_s, m1m: mm_s})), lam)
    cust_quad = lam**2 - (mp_s**2 + mm_s**2 + dv**2) * lam + mp_s**2 * mm_s**2
    quo_deg, rem_deg = sp.div(q1_deg.as_expr(), cust_quad, lam)
    assert sp.simplify(rem_deg) == 0
    assert sp.Poly(quo_deg, lam).degree() == 0

    # Numerical 6-pole Cauchy residue for top CW potential coeff alpha_top vs adaptive quadrature & cutoff CW sum
    m7_0 = _m7_np(0.0, _YL_R80, _YR_R80, _M4P_R80, _M1P_R80, _M4M_R81, _M1M_R80, _DEL_R80)
    r_t = np.sort(np.linalg.eigvalsh(m7_0.T @ m7_0))[1:]  # 6 heavy poles (ev[0]=0)
    subs_num = {yL: _YL_R80, yR: _YR_R80, m4p: _M4P_R80, m1p: _M1P_R80, m4m: _M4M_R81, m1m: _M1M_R80, dv: _DEL_R80}
    q0_num = sp.lambdify(lam, q0_lam.as_expr().subs(subs_num), "numpy")
    q1_num = sp.lambdify(lam, q1_lam.as_expr().subs(subs_num), "numpy")
    # V_top(theta) = -(3 / (16 pi^2)) int_0^infty u du ln(1 + (Q_1(-u)/Q_0(-u)) sin^2 theta)
    # Leading O(sin^2 theta) coefficient: alpha_top = -(3 / (16 pi^2)) int_0^infty u du [Q_1(-u) / Q_0(-u)]
    # Because Q_0(-u) = -u * prod_{k=1}^6 (u + r_k), u / Q_0(-u) = -1 / prod_{k=1}^6 (u + r_k)
    # Exact 4D Dirac fermion factor: -2 N_c / (16 pi^2) = -3 / (8 pi^2) in int u du ln(det(u I + G)),
    # giving CW sum -(3 / (16 pi^2)) sum m^4 (ln(m^2/Lambda^2) - 1/2), matching L5.2.21!
    alpha_t_quad, _ = quad(
        lambda u: -(3.0 / (8.0 * math.pi**2)) * u * float(q1_num(-u)) / float(q0_num(-u)),
        0.0,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
        limit=200,
    )
    # Q_0(-u) = -u * prod_{k=1}^6 (u + r_k), so u * Q_1(-u) / Q_0(-u) = -Q_1(-u) / prod_{k=1}^6 (u + r_k).
    # Residue of Q_1(-u) / prod(u + r_k) at u = -r_k is Q_1(+r_k) / prod_{j!=k}(r_j - r_k).
    res_sum_t = 0.0
    for k in range(6):
        denom = 1.0
        for j in range(6):
            if j != k:
                denom *= (r_t[j] - r_t[k])
        a_k = float(q1_num(r_t[k])) / denom
        res_sum_t += -a_k * math.log(r_t[k])
    alpha_t_cauchy = (3.0 / (8.0 * math.pi**2)) * res_sum_t
    alpha_t_err = abs(alpha_t_cauchy - alpha_t_quad)

    # Exact cutoff-free V_top(theta) - V_top(0) at theta = 0.16 vs exact WSR1/2-cancelled CW eigenvalue sum
    th_test = 0.16
    s2_test = math.sin(th_test) ** 2
    m7_th = _m7_np(th_test, _YL_R80, _YR_R80, _M4P_R80, _M1P_R80, _M4M_R81, _M1M_R80, _DEL_R80)
    ev_th = np.sort(np.linalg.eigvalsh(m7_th.T @ m7_th))
    ev_0 = np.sort(np.linalg.eigvalsh(m7_0.T @ m7_0))
    lam_uv2 = 200.0**2
    v_top_exact, _ = quad(
        lambda y: -(3.0 / (8.0 * math.pi**2)) * math.exp(2.0 * y) * math.log1p(s2_test * float(q1_num(-math.exp(y))) / float(q0_num(-math.exp(y)))),
        -30.0,
        25.0,
        epsabs=1e-14,
        epsrel=1e-12,
        limit=200,
    )
    v_top_cw_exact = -(3.0 / (16.0 * math.pi**2)) * (
        sum((m2 * m2 * math.log(m2) if m2 > 1.0e-14 else 0.0) for m2 in ev_th)
        - sum((m2 * m2 * math.log(m2) if m2 > 1.0e-14 else 0.0) for m2 in ev_0)
    )
    cw_diff_ratio = v_top_exact / v_top_cw_exact
    v_top_cut, _ = quad(
        lambda y: -(3.0 / (8.0 * math.pi**2)) * math.exp(2.0 * y) * math.log1p(s2_test * float(q1_num(-math.exp(y))) / float(q0_num(-math.exp(y)))),
        -30.0,
        math.log(lam_uv2),
        epsabs=1e-14,
        epsrel=1e-12,
        limit=200,
    )
    v_top_cut_diff = abs(v_top_exact - v_top_cut)

    return {
        "r_av_f07": r_av_f07,
        "fv2_over_f2_f07": fv2_f07,
        "fa2_over_f2_f07": fa2_f07,
        "r_av_3site": r_3site,
        "fv2_over_f2_3site": fv2_3site_full_rho_m,
        "fv2_over_f2_3site_2res": fv2_3site_2res,
        "fa2_over_f2_3site": fv2_3site_full_rho_p,
        "g_rho_4": g_rho_4,
        "i_wsr_3site_exact": i_wsr_exact,
        "alpha_gauge_cauchy": alpha_g_cauchy,
        "alpha_gauge_quad": alpha_g_quad,
        "alpha_gauge_err": alpha_g_err,
        "alpha_top_cauchy": alpha_t_cauchy,
        "alpha_top_quad": alpha_t_quad,
        "alpha_top_err": alpha_t_err,
        "v_top_exact_016": v_top_exact,
        "v_top_cw_ratio": cw_diff_ratio,
        "v_top_cutoff_diff": v_top_cut_diff,
        "deg_q1_reduced_degree": 0,
        "split_q1_degree": 4,
    }


# ---------------------------------------------------------------------------
# Block C: Kink-free composite GL(4) 1D radial SU(4)_c rainbow-ladder DSE
# ---------------------------------------------------------------------------
def _solve_su4_dse_composite_gl4(alpha0: float, n_panels: int, t_min: float = -14.0, t_max: float = 12.0) -> Dict[str, float]:
    cf_4 = 15.0 / 8.0
    b0_4 = 32.0 / 3.0
    pref = 3.0 * cf_4 / (4.0 * math.pi)
    xi4, wi4 = leggauss(4)
    edges = np.linspace(t_min, t_max, n_panels + 1)
    n_tot = 4 * n_panels
    t_nodes = np.empty(n_tot, dtype=float)
    w_nodes = np.empty(n_tot, dtype=float)
    panel_of = np.empty(n_tot, dtype=int)
    for p in range(n_panels):
        a, b = edges[p], edges[p + 1]
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        sl = slice(4 * p, 4 * (p + 1))
        t_nodes[sl] = mid + half * xi4
        w_nodes[sl] = half * wi4
        panel_of[sl] = p

    x_nodes = np.exp(t_nodes)
    alpha_x = alpha0 / (1.0 + (b0_4 * alpha0 / (4.0 * math.pi)) * np.log1p(x_nodes))
    k_mat = np.empty((n_tot, n_tot), dtype=float)
    for i in range(n_tot):
        ti = t_nodes[i]
        xi = x_nodes[i]
        pi = panel_of[i]
        k_mat[i, :4 * pi] = w_nodes[:4 * pi] * pref * (alpha_x[i] / xi) * (x_nodes[:4 * pi] ** 2)
        k_mat[i, 4 * (pi + 1):] = w_nodes[4 * (pi + 1):] * pref * alpha_x[4 * (pi + 1):] * x_nodes[4 * (pi + 1):]
        a, b = edges[pi], edges[pi + 1]
        tp = t_nodes[4 * pi:4 * (pi + 1)]
        row_diag = np.zeros(4, dtype=float)
        for lo, hi in ((a, ti), (ti, b)):
            if hi <= lo:
                continue
            mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
            ts = mid + half * xi4
            ws = half * wi4
            xs = np.exp(ts)
            if hi <= ti + 1.0e-15:
                kern = pref * (alpha_x[i] / xi) * (xs**2)
            else:
                al_s = alpha0 / (1.0 + (b0_4 * alpha0 / (4.0 * math.pi)) * np.log1p(xs))
                kern = pref * al_s * xs
            for k_loc in range(4):
                lk = np.ones_like(ts)
                for m_loc in range(4):
                    if m_loc != k_loc:
                        lk *= (ts - tp[m_loc]) / (tp[k_loc] - tp[m_loc])
                row_diag[k_loc] += float(np.sum(ws * kern * lk))
        k_mat[i, 4 * pi:4 * (pi + 1)] = row_diag

    sig = 0.1 * np.exp(-x_nodes) if alpha0 > (8.0 * math.pi / 45.0) else 1.0e-2 * np.exp(-x_nodes)
    for _ in range(40):
        g = sig / (x_nodes + sig * sig)
        sig_new = k_mat @ g
        if np.max(np.abs(sig_new - sig)) < 1.0e-8:
            sig = sig_new
            break
        sig = 0.5 * sig + 0.5 * sig_new

    res_norm = 0.0
    if float(np.max(np.abs(sig))) > 1.0e-10:
        for _ in range(25):
            denom = x_nodes + sig * sig
            g = sig / denom
            f = sig - k_mat @ g
            res_norm = float(np.max(np.abs(f)))
            if res_norm < 1.0e-15:
                break
            dg = (x_nodes - sig * sig) / (denom * denom)
            jac = np.eye(n_tot) - k_mat * dg[None, :]
            sig -= np.linalg.solve(jac, f)
    else:
        res_norm = float(np.max(np.abs(sig - k_mat @ (sig / (x_nodes + sig * sig)))))

    dsig_dt = np.empty_like(sig)
    for p in range(n_panels):
        sl = slice(4 * p, 4 * (p + 1))
        tp = t_nodes[sl]
        sp_v = sig[sl]
        for k_loc in range(4):
            val = 0.0
            for j_loc in range(4):
                if j_loc == k_loc:
                    dj = sum(1.0 / (tp[k_loc] - tp[m_loc]) for m_loc in range(4) if m_loc != k_loc)
                else:
                    num = 1.0
                    den = tp[j_loc] - tp[k_loc]
                    for m_loc in range(4):
                        if m_loc != j_loc and m_loc != k_loc:
                            num *= (tp[k_loc] - tp[m_loc])
                            den *= (tp[j_loc] - tp[m_loc])
                    dj = num / den
                val += dj * sp_v[j_loc]
            dsig_dt[4 * p + k_loc] = val

    ps_integrand = (x_nodes**2) * (sig * sig - 0.5 * sig * dsig_dt) / ((x_nodes + sig * sig) ** 2)
    f_ps_sq = (4.0 / (4.0 * math.pi * math.pi)) * float(np.sum(w_nodes * ps_integrand))
    f_ps = math.sqrt(max(f_ps_sq, 0.0))
    # Exact fixed x=0 evaluation (eliminates shifting lowest node x_0(M)!)
    sig0 = float(np.sum(w_nodes * pref * alpha_x * x_nodes * (sig / (x_nodes + sig * sig))))
    return {
        "alpha0": alpha0,
        "n_panels": n_panels,
        "sigma0": sig0,
        "f_ps": f_ps,
        "ratio": (sig0 / f_ps) if f_ps > 1.0e-18 else 0.0,
        "res_norm": res_norm,
    }


def run_block_c() -> Dict[str, object]:
    alpha_c4 = 8.0 * math.pi / 45.0
    sub_tests = {str(a0): _solve_su4_dse_composite_gl4(a0, 32) for a0 in (0.041, 0.40, 0.54)}
    conv = {str(m_p): _solve_su4_dse_composite_gl4(0.95, m_p) for m_p in (16, 32, 64)}
    p_sig = math.log2(abs(conv["16"]["sigma0"] - conv["64"]["sigma0"]) / max(abs(conv["32"]["sigma0"] - conv["64"]["sigma0"]), 1e-18))
    p_fps = math.log2(abs(conv["16"]["f_ps"] - conv["64"]["f_ps"]) / max(abs(conv["32"]["f_ps"] - conv["64"]["f_ps"]), 1e-18))
    scan = {str(a0): _solve_su4_dse_composite_gl4(a0, 64)["ratio"] for a0 in (0.75, 0.95, 1.20, 1.60)}
    return {
        "alpha_c4": alpha_c4,
        "uv_subcrit_ratio_lo": alpha_c4 * 23.86,
        "uv_subcrit_ratio_hi": alpha_c4 * 25.50,
        "subcritical": sub_tests,
        "confining_conv": conv,
        "p_sigma0": p_sig,
        "p_f_ps": p_fps,
        "drift_32_64_sig": abs(conv["32"]["sigma0"] - conv["64"]["sigma0"]),
        "ratio_scan": scan,
    }


# ---------------------------------------------------------------------------
# Block D: SU(4) 3D Weyl-chamber character expansion & 2D_4^* Jensen MF
# ---------------------------------------------------------------------------
def run_block_d(f07_data: Dict[str, object]) -> Dict[str, object]:
    n_q = 24
    xi, wi = leggauss(n_q)
    th = np.pi * (xi + 1.0)
    w1 = np.pi * wi
    t1, t2, t3 = np.meshgrid(th, th, th, indexing="ij")
    t4 = -(t1 + t2 + t3)
    w3 = np.einsum("i,j,k->ijk", w1, w1, w1)
    z1, z2, z3, z4 = np.exp(1j * t1), np.exp(1j * t2), np.exp(1j * t3), np.exp(1j * t4)
    zs = [z1, z2, z3, z4]
    vand2 = np.ones_like(t1)
    for a in range(4):
        for b in range(a + 1, 4):
            vand2 *= np.abs(zs[a] - zs[b]) ** 2
    haar = w3 * vand2 / (24.0 * (2.0 * math.pi) ** 3)

    # Characters of 1, 4, 6, 10_s, 15 via elementary symmetric polynomials e_1, e_2, e_3
    e1 = z1 + z2 + z3 + z4
    e2 = z1 * z2 + z1 * z3 + z1 * z4 + z2 * z3 + z2 * z4 + z3 * z4
    e3 = np.conj(e1)  # since e_4 = 1
    chars = {
        "1": np.ones_like(e1),
        "4": e1,
        "6": e2,
        "10s": e1 * e1 - e2,
        "15": e1 * e3 - 1.0,
    }
    names = list(chars.keys())
    max_orth_err = 0.0
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            ip = float(np.abs(np.sum(haar * np.conj(chars[ni]) * chars[nj])))
            target = 1.0 if i == j else 0.0
            max_orth_err = max(max_orth_err, abs(ip - target))

    u_op = np.real(e1) / 4.0

    def _lnz_u4_du4(h: float) -> Tuple[float, float, float]:
        x = h * u_op
        xm = float(np.max(x))
        ez = haar * np.exp(x - xm)
        s = float(np.sum(ez))
        lnz = xm + math.log(s)
        u4 = float(np.sum(ez * u_op) / s)
        du4 = float(np.sum(ez * (u_op - u4) ** 2) / s)
        return lnz, u4, du4

    def _solve_mf(beta: float) -> Tuple[float, float, float, float]:
        h = max(40.0, 6.2 * beta)
        for _ in range(200):
            _, u4, du4 = _lnz_u4_du4(h)
            f = h - beta * (8.0 * u4 * u4 - (4.0 / 3.0) * (u4**3))
            df = 1.0 - beta * (16.0 * u4 - 4.0 * u4 * u4) * du4
            if abs(df) < 1.0e-12:
                break
            dh = f / df
            h -= dh
            if abs(dh) < 1.0e-14:
                break
        lnz, u4, _ = _lnz_u4_du4(h)
        phi = beta * (32.0 * (u4**3) - 4.0 * (u4**4)) - 12.0 * (h * u4 - lnz)
        return h, u4, u4**3, phi

    # Exact beta_c,MF bisection (phi_MF == 0)
    lo, hi = 8.38, 8.40
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _solve_mf(mid)[3] < 0.0:
            lo = mid
        else:
            hi = mid
    beta_c_mf = 0.5 * (lo + hi)
    _, _, p_tri_c, _ = _solve_mf(beta_c_mf)

    # Compare vs F-07 16^4 GPU weak-coupling plaquettes & bare single-plaquette u_4(beta)
    runs_16 = f07_data["observables"]["pure_bu_and_quarantined_p4"]["block_a_weak_coupling"]["volume_fits"]["16"]["runs_by_beta"]
    mf_vs_f07 = {}
    for b_str in ("16", "24", "32"):
        bv = float(b_str)
        h_v, u4_v, pt_mf, phi_v = _solve_mf(bv)
        pt_mc = float(runs_16[b_str]["pt_mean"])
        pr_mc = float(runs_16[b_str]["pr_mean"])
        mf_vs_f07[b_str] = {
            "h": h_v,
            "pt_mf": pt_mf,
            "pr_mf": u4_v**4,
            "pt_mc": pt_mc,
            "pr_mc": pr_mc,
            "pt_rel_err_pct": 100.0 * (pt_mf - pt_mc) / pt_mc,
            "phi_mf": phi_v,
        }
    u4_bare_16 = _lnz_u4_du4(16.0)[1]
    bare_16_err_pct = 100.0 * (u4_bare_16 - float(runs_16["16"]["pt_mean"])) / float(runs_16["16"]["pt_mean"])

    # MAC single-gluon Casimir algebra for SU(4)_c
    c2 = {"1": 0.0, "4": 15.0 / 8.0, "6": 2.5, "10s": 4.5, "15": 4.0}
    mac = {
        "4bar_4_to_1": c2["4"] + c2["4"] - c2["1"],
        "4_4_to_6": c2["4"] + c2["4"] - c2["6"],
        "6_6_to_1": c2["6"] + c2["6"] - c2["1"],
        "4_4_to_10s": c2["4"] + c2["4"] - c2["10s"],
    }

    return {
        "haar_norm": float(np.sum(haar)),
        "max_peter_weyl_orth_err": max_orth_err,
        "beta_c_mf": beta_c_mf,
        "p_tri_jump_at_beta_c": p_tri_c,
        "u4_bare_16": u4_bare_16,
        "bare_16_rel_err_pct": bare_16_err_pct,
        "mf_vs_f07": mf_vs_f07,
        "mac_delta_c2": mac,
    }


def main() -> None:
    t0 = time.perf_counter()
    f07_data = json.loads(F07_MANIFEST.read_text(encoding="utf-8"))
    r_av_f07 = float(f07_data["observables"]["pure_bu_and_quarantined_p4"]["block_d_quenched_spectroscopy"]["by_volume"]["16"]["R_A_over_V_chiral"])

    print("[Pathway D] Block A: 4D Dirac + SU(N_c) Buras 4x4 (Q_3..Q_6) Fierz-penguin RG...")
    ba = run_block_a()
    print(f"  Dirac LR ratios: {ba['dirac_lr_ratios']} | eikonal Ward = {ba['eikonal_ward']}")
    print(f"  Buras (N_c=3, n_f=5) exact err = {ba['buras_nc3_nf5_err']:.2e}")
    print(f"  Stage I (1L): diag={ba['amp_diag_1l']:.6f}, nf0(15/16)={ba['amp_nf0_1l']:.6f}, nf6_LR={ba['amp_lr_nf6_1l']:.6f}, nf6_4x4={ba['amp_4x4_nf6_1l']:.6f}")
    for mode, row in ba["m_int_table"].items():
        print(f"    {mode:16s}: eta1={row['eta_st1']:.6f}, eta2={row['eta_st2']:.6f}, M_int^hi={row['M_int_hi_PeV']:.4f} PeV, in_[24.2,31.65]={row['in_L5222_3of3_subband']}")

    print("[Pathway D] Block B: WSR1+WSR2 axial bootstrap & 3-site MCHM5 Cauchy residues...")
    bb = run_block_b(r_av_f07)
    print(f"  F-07 r_AV={bb['r_av_f07']:.6f} => F_V^2/f^2={bb['fv2_over_f2_f07']:.6f} (< 2), F_A^2/f^2={bb['fa2_over_f2_f07']:.6f}")
    print(f"  3-site r_AV={bb['r_av_3site']:.6f} => F_V^2/f^2={bb['fv2_over_f2_3site']:.6f}, g_rho,4={bb['g_rho_4']:.6f}")
    print(f"  I_WSR^(3-site)={bb['i_wsr_3site_exact']:.12f}")
    print(f"  alpha_gauge Cauchy={bb['alpha_gauge_cauchy']:.12e} (err vs quad = {bb['alpha_gauge_err']:.2e})")
    print(f"  alpha_top   Cauchy={bb['alpha_top_cauchy']:.12e} (err vs quad = {bb['alpha_top_err']:.2e})")
    print(f"  V_top(0.16) exact={bb['v_top_exact_016']:.12e}, ratio_to_CW_sum={bb['v_top_cw_ratio']:.6f}, cutoff_200_diff={bb['v_top_cutoff_diff']:.2e}")

    print("[Pathway D] Block C: Composite GL(4) 1D radial SU(4)_c DSE & NG-IV.204a...")
    bc = run_block_c()
    print(f"  alpha_c(SU(4)_c) = 8pi/45 = {bc['alpha_c4']:.12f}; UV subcrit factor = [{bc['uv_subcrit_ratio_lo']:.2f}x, {bc['uv_subcrit_ratio_hi']:.2f}x]")
    for k, v in bc["subcritical"].items():
        print(f"    subcrit alpha0={k}: |Sigma(0)|={abs(v['sigma0']):.2e}")
    for k, v in bc["confining_conv"].items():
        print(f"    confining M={k:>3s}: Sigma(0)={v['sigma0']:.12f}, f_PS={v['f_ps']:.12f}, ratio={v['ratio']:.10f}, res={v['res_norm']:.2e}")
    print(f"  convergence: p_Sigma0={bc['p_sigma0']:.2f}, p_fPS={bc['p_f_ps']:.2f}, |32-64|={bc['drift_32_64_sig']:.2e}")
    print(f"  Sigma(0)/f_PS scan: {bc['ratio_scan']}")

    print("[Pathway D] Block D: SU(4) 3D Weyl-chamber characters & 2D_4^* Jensen MF vs F-07...")
    bd = run_block_d(f07_data)
    print(f"  Haar norm={bd['haar_norm']:.15f}, max Peter-Weyl orth err={bd['max_peter_weyl_orth_err']:.2e}")
    print(f"  EXACT beta_c,MF={bd['beta_c_mf']:.10f}, P_tri(beta_c+)={bd['p_tri_jump_at_beta_c']:.6f}")
    print(f"  Bare 1-plaquette u_4(16)={bd['u4_bare_16']:.6f} ({bd['bare_16_rel_err_pct']:+.2f}% vs F-07)")
    for b_str, row in bd["mf_vs_f07"].items():
        print(f"    beta={b_str}: MF={row['pt_mf']:.6f}, F07_16^4={row['pt_mc']:.6f} ({row['pt_rel_err_pct']:+.2f}%), phi_MF={row['phi_mf']:+.4f}")
    print(f"  MAC Delta C_2: {bd['mac_delta_c2']}")
    print(f"[Pathway D] COMPLETE in {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
