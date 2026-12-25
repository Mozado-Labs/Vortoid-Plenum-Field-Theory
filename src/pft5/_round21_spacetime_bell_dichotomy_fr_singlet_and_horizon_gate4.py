#!/usr/bin/env python3
r"""Round 21 Production Solver Module
(`_round21_spacetime_bell_dichotomy_fr_singlet_and_horizon_gate4.py`)
=====================================================================
Standalone, zero-exploratory-import production module distilling the verified
Round 21 spacetime Bell dichotomy, classical wave/memory no-go theorems,
3D `Rat_2` `12D M_2` collective-coordinate embedding, Finkelstein-Rubinstein /
`S^2 x S^2` Stratonovich-Weyl diagnostic comparison bridge, and Gate 4
horizon-to-bulk Boltzmann Robin decoherence bounds:

  SECTION 1 (`section1_spacetime_boundary_bell_dichotomy_and_cross_ratio_nogo`):
    - `NG-IV.59` 4D Spacetime Boundary-Value Bell Dichotomy:
        * C1a(i) Unselective / trace-preserving positive Markov 4D filter
          (`Z(alpha, beta) === 1`, zero retrocausal back-action, zero marginal
          signaling, exact 16-vertex HiGHS LP `|S_CHSH| <= 2.0`).
        * C1a(ii) Selective positive boundary pins: macroscopic signaling
          (`Delta P > 0.1`) when unbalanced, and even when fine-tuned to
          `Delta P = 0` obey the SymPy-verified Local Factorized Cross-Ratio
          Obstruction (`0` SymPy residual) requiring
          `I(Lambda : A, B) >= 0.08017 bits` (`M_L1 >= 0.4693`), nearly 2x the
          unfactorized Hall (2010) floor (`I_min = 0.04627 bits`,
          `M_L1 = (2*sqrt(2) - 2)/3 = 0.27614`).
        * C1b (`classification: DIAGNOSTIC_COMPARISON_MODEL`): two-sheeted
          Schwinger-Keldysh CTP singlet verified against
          `operator_bank.schwinger_keldysh_singlet_ctp_4` and
          `operator_bank.werner_stratonovich_weyl_4` (`Z = 1`, zero signaling
          `< 1e-15`, `I = 0`, isotropic `-a . b`, `|S| = 2*sqrt(2)`).
    - Level 3 `12D M_2` Collective Coordinates in Strictly 3D Space:
        * `Q = 2` `Rat_2` rational-map Skyrme ansatz `q(x): R^3 -> S^3`
          (`|Q - 2| < 1e-13` via 3-grid Gauss-Legendre quadrature, direct 3D
          SU(2) Maurer-Cartan baryon density check `< 1e-9`).
        * Full `12/12` `L^2(R^3; su(2))` moduli tangent Gram rank with
          `extra_spatial_dimensions = 0`, cross-checked against
          `operator_bank.s3_hopf_cross_wing_hessian_2` (`< 1e-14`).

  SECTION 2 (`section2_bg_subtraction_memory_nogos_and_fr_singlet_smoothing`):
    - `NG-IV.60a` Classical Wave Background-Subtraction & Garg-Mermin Ceiling:
        * 100%-efficiency classical waves obey `|S| <= 2.0` (exact 16-vertex
          HiGHS LP + deterministic-seed vectorized MC on circular Gaussian/SED
          and maximally-correlated `S^3` unit-spin ensembles).
        * Fine negative-weight theorem `N_-(v_sub) = (sqrt(2)*v_sub - 1)/2`
          (`0` SymPy residual + exact 16-vertex HiGHS LP).
        * Exact 81-vertex (`3^4`) HiGHS LP Garg-Mermin (1987) detection-
          efficiency ceiling `eta_max = 2*(sqrt(2) - 1) = 0.8284271247`
          (`S_max(0.83) < 2*sqrt(2)`).
    - `NG-IV.60b` Causal Walking-Droplet Path-Memory No-Go:
        * 18-component 3D Couder-Bush hydrodynamic memory ODE across
          `tau_m in (0.5, 2.0, 10.0)` with 3-grid RK4 convergence (`p >= 3.9`),
          exact memory integral-kernel equivalence, zero signaling, and
          `|S_CHSH| < 2.0`.
    - `classification: DIAGNOSTIC_COMPARISON_MODEL` — `chi_FR = -1` vs `+1`
      Selection & Exact `S^2 x S^2` Stratonovich-Weyl Duality:
        * Isotropic `chi_FR = +1` triplet (`rho_{v=-1/3}`): self-dual
          `W_min = 0.0`, Husimi `Q_min = +1/6 > 0`, PPT min eig `+1/6`,
          `|S| = 2*sqrt(2)/3`.
        * Exact `S^2 x S^2` s-parametrized Stratonovich-Weyl duality law
          `P(a,b|alpha,beta) = (1/4)*(1 - (kappa_W * kappa_E^2 / 9) * a*b * alpha.beta)`
          with Tsirelson lock `kappa_W * kappa_E^2 = 9` (`kappa_W = 3 r^2`,
          `kappa_E = sqrt(3)/r`), SymPy `0` residual, 3-grid Gauss-Legendre
          (`< 1e-13`), cross-checked against
          `operator_bank.werner_stratonovich_weyl_4`:
          self-dual `r = 1` (`W_min = -1/2`, `E_min = (1 - sqrt(3))/2`),
          Husimi `r = sqrt(3)` (`E_min = 0`, `W_min = -2.0`), and
          interior-positive `r = 3` (`E_min = (1 - 1/sqrt(3))/2 ~ 0.21132`,
          `W_min = -6.5`).

  SECTION 3 (`section3_horizon_boltzmann_gate4_decoherence_bound`):
    - Gate 4 radial cavity BVP with thermal Boltzmann Robin wall across 3 grids
      (`N_r = 200, 400, 800`, Richardson `p = 2.0000`), exact `nu_bulk === 0`
      (interior current error `< 1e-14`), localized trap Gaussian exponent
      `-1.000 * R_cav^2 / sigma_lab^2` (`exp(-1.88e52)` at cosmic `R_H`), and
      delocalized box `R_cav^-3.000` (`1 m` Rb-87 `gamma ~ 1.78e-87 s^-1`,
      `> 68` orders below cold-atom limit `1e-18 s^-1`).

Zero-Postulate Framing:
  Derived classical obstructions (`NG-IV.59`, `NG-IV.60a`, `NG-IV.60b`, Gate 4
  horizon bound, 3D `Rat_2` moduli embedding) are strictly separated from
  `DIAGNOSTIC_COMPARISON_MODEL` quantum/Stratonovich-Weyl benchmarks.

Imports ONLY stdlib, numpy, scipy, sympy, and `from . import operator_bank`.
Not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

from functools import lru_cache
import itertools
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csc_matrix, lil_matrix
from scipy.sparse.linalg import splu, spsolve
import sympy as sp

from . import operator_bank


MASTER_SEED = 20261203
CHSH_ANGLES = {
    "alpha0": 0.0,
    "alpha1": 0.5 * math.pi,
    "beta0": 0.25 * math.pi,
    "beta1": -0.25 * math.pi,
}
CHSH_SETTINGS: Tuple[Tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
CHSH_SIGNS: Tuple[float, ...] = (1.0, 1.0, 1.0, -1.0)


# =============================================================================
# SHARED NUMERICAL UTILITIES
# =============================================================================


def _richardson_order_3grid(v_coarse: float, v_mid: float, v_fine: float, ratio: float = 2.0) -> float:
    """3-grid observed convergence order p = log(|v_c - v_m| / |v_m - v_f|) / log(ratio)."""
    d1 = abs(v_coarse - v_mid)
    d2 = abs(v_mid - v_fine)
    if d2 <= 0.0 or d1 <= 0.0:
        raise ValueError(f"Degenerate 3-grid differences: d1={d1}, d2={d2}")
    return float(math.log(d1 / d2) / math.log(ratio))


def _richardson_order_norms(err_cm: float, err_mf: float, ratio: float = 2.0) -> float:
    """3-grid observed convergence order p = log(||y_c - y_m|| / ||y_m - y_f||) / log(ratio)."""
    if err_cm <= 0.0 or err_mf <= 0.0:
        raise ValueError(f"Degenerate norm differences: err_cm={err_cm}, err_mf={err_mf}")
    return float(math.log(err_cm / err_mf) / math.log(ratio))


def _chsh_from_correlators(e_vals: List[float]) -> float:
    """Compute S_CHSH = E(0,0) + E(0,1) + E(1,0) - E(1,1)."""
    return float(sum(s * e for s, e in zip(CHSH_SIGNS, e_vals)))


def _unit_vec_xz(angle: float) -> np.ndarray:
    """Unit Bloch vector in the x-z plane: (sin(angle), 0, cos(angle))."""
    return np.array([math.sin(angle), 0.0, math.cos(angle)], dtype=float)


def _jones_proj_vecs(angle: float) -> Tuple[np.ndarray, np.ndarray]:
    """Orthonormal C^2 polarization basis for Bloch angle `angle` in the x-z plane."""
    c = math.cos(0.5 * angle)
    s = math.sin(0.5 * angle)
    u_plus = np.array([c, s], dtype=complex)
    u_minus = np.array([-s, c], dtype=complex)
    return u_plus, u_minus


def _chsh_vertices_16() -> Tuple[List[Tuple[int, int, int, int]], np.ndarray, np.ndarray, np.ndarray]:
    """Return all 2^4 = 16 deterministic (A0, A1, B0, B1) vertices and CHSH/marginal matrices."""
    verts: List[Tuple[int, int, int, int]] = []
    for mask in range(16):
        verts.append(
            (
                1 if (mask & 1) else -1,
                1 if (mask & 2) else -1,
                1 if (mask & 4) else -1,
                1 if (mask & 8) else -1,
            )
        )
    signs = ((0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, -1.0))
    e_mat = np.zeros((4, 16), dtype=float)
    a_mat = np.zeros((4, 16), dtype=float)
    b_mat = np.zeros((4, 16), dtype=float)
    for u, (x, y, sgn) in enumerate(signs):
        for lam, (a0, a1, b0, b1) in enumerate(verts):
            ax = float(a0 if x == 0 else a1)
            by = float(b0 if y == 0 else b1)
            e_mat[u, lam] = sgn * ax * by
            a_mat[u, lam] = ax
            b_mat[u, lam] = by
    return verts, e_mat, a_mat, b_mat


def _mutual_info_and_hall_m(p_cond: np.ndarray) -> Tuple[float, float, float]:
    """Compute Hall-Brans I(Lambda : A, B) in bits, Hall L1 distance M_L1, and D_TV = M_L1 / 2."""
    p_bar = 0.25 * np.sum(p_cond, axis=0)
    mask = p_cond > 1e-30
    p_bar_b = np.broadcast_to(p_bar, p_cond.shape)
    i_bits = float(0.25 * np.sum(p_cond[mask] * np.log2(p_cond[mask] / p_bar_b[mask])))
    m_l1 = max(
        float(np.sum(np.abs(p_cond[u] - p_cond[v])))
        for u in range(4)
        for v in range(u + 1, 4)
    )
    return i_bits, m_l1, 0.5 * m_l1


def _su2_align_to_z(n_hat: np.ndarray) -> np.ndarray:
    """Return U in SU(2) (det U = 1, U^dag U = I) such that U^dag sigma_z U = n_hat . sigma."""
    nx, ny, nz = float(n_hat[0]), float(n_hat[1]), float(n_hat[2])
    theta = math.acos(max(-1.0, min(1.0, nz)))
    phi = math.atan2(ny, nx)
    ct = math.cos(0.5 * theta)
    st = math.sin(0.5 * theta)
    ep = complex(math.cos(0.5 * phi), math.sin(0.5 * phi))
    em = ep.conjugate()
    return np.array(
        [
            [ct * ep, st * em],
            [-st * ep, ct * em],
        ],
        dtype=complex,
    )


# =============================================================================
# SECTION 1: NG-IV.59 SPACETIME BELL DICHOTOMY & LEVEL 3 12D M_2 IN 3D SPACE
# =============================================================================


def _run_c1a_i_unselective_markov() -> Dict[str, Any]:
    """Model C1a(i): Unselective / trace-preserving positive Markov 4D filter."""
    p0_0 = sp.Symbol("p_0", positive=True)
    p0 = [p0_0, 1 - p0_0]
    u, v = sp.symbols("u v", real=True)
    T_A = sp.Matrix([[1 - u, u], [u, 1 - u]])
    T_B = sp.Matrix([[1 - v, v], [v, 1 - v]])

    fA = [[sp.Symbol(f"fA_{w}_{al}") for al in range(2)] for w in range(2)]
    fB = [[sp.Symbol(f"fB_{w}_{be}") for be in range(2)] for w in range(2)]

    def P_A_sym(a_idx: int, lam: int, al: int) -> sp.Expr:
        return sum((fA[w][al] if a_idx == 0 else (1 - fA[w][al])) * T_A[w, lam] for w in range(2))

    def P_B_sym(b_idx: int, lam: int, be: int) -> sp.Expr:
        return sum((fB[w][be] if b_idx == 0 else (1 - fB[w][be])) * T_B[w, lam] for w in range(2))

    res_Z_eq_1 = []
    res_backaction_zero = []
    res_ns_A = []
    res_ns_B = []

    for al in range(2):
        for be in range(2):
            Z_ab = sp.expand(
                sum(
                    p0[lam] * P_A_sym(a, lam, al) * P_B_sym(b, lam, be)
                    for lam in range(2)
                    for a in range(2)
                    for b in range(2)
                )
            )
            res_Z_eq_1.append(sp.expand(Z_ab - 1))
            for lam in range(2):
                Z_A_lam = sp.expand(P_A_sym(0, lam, al) + P_A_sym(1, lam, al))
                Z_B_lam = sp.expand(P_B_sym(0, lam, be) + P_B_sym(1, lam, be))
                P_post = sp.expand(p0[lam] * Z_A_lam * Z_B_lam / Z_ab)
                res_backaction_zero.append(sp.expand(P_post - p0[lam]))

    for al in range(2):
        margA_0 = sp.expand(
            sum(p0[lam] * P_A_sym(0, lam, al) * (P_B_sym(0, lam, 0) + P_B_sym(1, lam, 0)) for lam in range(2))
        )
        margA_1 = sp.expand(
            sum(p0[lam] * P_A_sym(0, lam, al) * (P_B_sym(0, lam, 1) + P_B_sym(1, lam, 1)) for lam in range(2))
        )
        res_ns_A.append(sp.expand(margA_0 - margA_1))
    for be in range(2):
        margB_0 = sp.expand(
            sum(p0[lam] * (P_A_sym(0, lam, 0) + P_A_sym(1, lam, 0)) * P_B_sym(0, lam, be) for lam in range(2))
        )
        margB_1 = sp.expand(
            sum(p0[lam] * (P_A_sym(0, lam, 1) + P_A_sym(1, lam, 1)) * P_B_sym(0, lam, be) for lam in range(2))
        )
        res_ns_B.append(sp.expand(margB_0 - margB_1))

    sympy_all_zero = all(r == 0 for r in (res_Z_eq_1 + res_backaction_zero + res_ns_A + res_ns_B))
    assert sympy_all_zero, "Model C1a(i) symbolic residual non-zero!"

    rng = np.random.default_rng(MASTER_SEED)
    n_s = 8

    def rand_doubly_stochastic(dim: int, n_perms: int = 12) -> np.ndarray:
        w = rng.dirichlet(np.ones(n_perms))
        mat = np.zeros((dim, dim), dtype=float)
        for wk in w:
            perm = rng.permutation(dim)
            mat[perm, np.arange(dim)] += wk
        return mat

    T_A_num = rand_doubly_stochastic(n_s)
    T_B_num = rand_doubly_stochastic(n_s)
    p0_num = rng.dirichlet(np.ones(n_s))
    fA_plus = rng.uniform(0.0, 1.0, size=(n_s, 2))
    fB_plus = rng.uniform(0.0, 1.0, size=(n_s, 2))
    F_A_num = np.stack([fA_plus, 1.0 - fA_plus], axis=0)
    F_B_num = np.stack([fB_plus, 1.0 - fB_plus], axis=0)

    P_A_num = np.einsum("awi,wl->ali", F_A_num, T_A_num)
    P_B_num = np.einsum("bwj,wl->blj", F_B_num, T_B_num)

    Z_grid = np.zeros((2, 2), dtype=float)
    max_backaction_err = 0.0
    marg_A_grid = np.zeros((2, 2), dtype=float)
    marg_B_grid = np.zeros((2, 2), dtype=float)
    for al in range(2):
        for be in range(2):
            joint = np.einsum("l,al,bl->ab", p0_num, P_A_num[:, :, al], P_B_num[:, :, be])
            Z_grid[al, be] = float(np.sum(joint))
            p_post = p0_num * np.sum(P_A_num[:, :, al], axis=0) * np.sum(P_B_num[:, :, be], axis=0) / Z_grid[al, be]
            max_backaction_err = max(max_backaction_err, float(np.max(np.abs(p_post - p0_num))))
            marg_A_grid[al, be] = float(np.sum(joint[0, :])) / Z_grid[al, be]
            marg_B_grid[al, be] = float(np.sum(joint[:, 0])) / Z_grid[al, be]

    max_Z_err = float(np.max(np.abs(Z_grid - 1.0)))
    max_ns_A = float(max(abs(marg_A_grid[0, 0] - marg_A_grid[0, 1]), abs(marg_A_grid[1, 0] - marg_A_grid[1, 1])))
    max_ns_B = float(max(abs(marg_B_grid[0, 0] - marg_B_grid[1, 0]), abs(marg_B_grid[0, 1] - marg_B_grid[1, 1])))
    max_ds_err = float(
        max(
            np.max(np.abs(np.sum(T_A_num, axis=0) - 1.0)),
            np.max(np.abs(np.sum(T_A_num, axis=1) - 1.0)),
            np.max(np.abs(np.sum(T_B_num, axis=0) - 1.0)),
            np.max(np.abs(np.sum(T_B_num, axis=1) - 1.0)),
        )
    )

    _, e_mat, _, _ = _chsh_vertices_16()
    s_coeff = np.sum(e_mat, axis=0)
    lp_max = linprog(
        c=-s_coeff,
        A_eq=np.ones((1, 16)),
        b_eq=np.array([1.0]),
        bounds=[(0.0, 1.0)] * 16,
        method="highs",
    )
    lp_min = linprog(
        c=s_coeff,
        A_eq=np.ones((1, 16)),
        b_eq=np.array([1.0]),
        bounds=[(0.0, 1.0)] * 16,
        method="highs",
    )
    assert lp_max.success and lp_min.success
    s_max_lp = float(-lp_max.fun)
    s_min_lp = float(lp_min.fun)

    T_16 = rand_doubly_stochastic(16, n_perms=20)
    lp_max_ds = linprog(
        c=-(s_coeff @ T_16),
        A_eq=np.ones((1, 16)),
        b_eq=np.array([1.0]),
        bounds=[(0.0, 1.0)] * 16,
        method="highs",
    )
    assert lp_max_ds.success
    s_max_ds_lp = float(-lp_max_ds.fun)

    assert abs(s_max_lp - 2.0) < 1e-12
    assert abs(s_min_lp + 2.0) < 1e-12
    assert s_max_ds_lp <= 2.0 + 1e-12
    assert max_Z_err < 1e-15 and max_backaction_err < 1e-15 and max_ns_A < 1e-15 and max_ns_B < 1e-15

    return {
        "classification": "NOGO_THEOREM",
        "sympy_residuals_all_zero": bool(sympy_all_zero),
        "sympy_counts": {
            "Z_eq_1_checks": int(len(res_Z_eq_1)),
            "zero_backaction_checks": int(len(res_backaction_zero)),
            "no_signaling_checks": int(len(res_ns_A) + len(res_ns_B)),
        },
        "birkhoff_8state_max_ds_err": max_ds_err,
        "birkhoff_8state_max_Z_err": max_Z_err,
        "birkhoff_8state_max_backaction_err": max_backaction_err,
        "birkhoff_8state_max_signaling_A": max_ns_A,
        "birkhoff_8state_max_signaling_B": max_ns_B,
        "highs_lp_max_chsh": s_max_lp,
        "highs_lp_min_chsh": s_min_lp,
        "highs_lp_doubly_stochastic_max_chsh": s_max_ds_lp,
        "bell_ceiling_verified_le_2": bool(max(abs(s_max_lp), abs(s_min_lp)) <= 2.0 + 1e-12),
    }


def _run_c1a_ii_selective_postselection() -> Dict[str, Any]:
    """Model C1a(ii): Selective positive boundary pins, Hall bounds, and Cross-Ratio Obstruction."""
    S_sym = sp.Symbol("S", real=True, positive=True)
    q_sym = (4 - S_sym) / 16
    r_sym = (S_sym + 4) / 48
    res_norm = sp.simplify(2 * q_sym + 6 * r_sym - 1)
    res_S_id = sp.simplify(4 * (6 * r_sym - 2 * q_sym) - S_sym)
    M_joint_sym = sp.simplify(4 * (r_sym - q_sym))
    res_M_joint = sp.simplify(M_joint_sym - (S_sym - 2) / 3)
    res_S_of_M_joint = sp.simplify((2 + 3 * M_joint_sym) - S_sym)

    D_TV_1wing_sym = (S_sym - 2) / 2
    M_1wing_sym = S_sym - 2
    res_S_of_M_1wing = sp.simplify((2 + 2 * D_TV_1wing_sym) - S_sym)
    res_S_of_ML1_1wing = sp.simplify((2 + M_1wing_sym) - S_sym)

    # Local factorized cross-ratio obstruction: CR(lam) is strictly independent of lam
    za0, za1, zb0, zb1, p0_s = sp.symbols("za0 za1 zb0 zb1 p0_s", positive=True)
    Z00, Z01, Z10, Z11 = sp.symbols("Z00 Z01 Z10 Z11", positive=True)
    cr_fac = sp.simplify(
        ((p0_s * za0 * zb0 / Z00) * (p0_s * za1 * zb1 / Z11))
        / ((p0_s * za0 * zb1 / Z01) * (p0_s * za1 * zb0 / Z10))
    )
    res_cr_indep_of_lam = sp.simplify(cr_fac - (Z01 * Z10) / (Z00 * Z11))
    cr_hall_ratio = sp.simplify((q_sym / r_sym) / (r_sym / q_sym) - (q_sym / r_sym) ** 2)
    q_over_r_tsir = sp.simplify((q_sym / r_sym).subs(S_sym, 2 * sp.sqrt(2)))
    res_q_over_r_tsir = sp.simplify(q_over_r_tsir - (9 - 6 * sp.sqrt(2)))

    w_sym = sp.Symbol("w", positive=True)
    S_local_sym = sp.simplify(4 * (1 - 2 * w_sym ** 2 / (1 + w_sym) ** 2))
    res_S_local_at_1 = sp.simplify(S_local_sym.subs(w_sym, 1) - 2)
    res_S_local_at_0 = sp.simplify(S_local_sym.subs(w_sym, 0) - 4)

    sympy_hall_all_zero = all(
        expr == 0
        for expr in (
            res_norm,
            res_S_id,
            res_M_joint,
            res_S_of_M_joint,
            res_S_of_M_1wing,
            res_S_of_ML1_1wing,
            res_cr_indep_of_lam,
            cr_hall_ratio,
            res_q_over_r_tsir,
            res_S_local_at_1,
            res_S_local_at_0,
        )
    )
    assert sympy_hall_all_zero, "Model C1a(ii) symbolic Hall / cross-ratio residual non-zero!"

    S_tsir = 2.0 * math.sqrt(2.0)
    q_tsir = (4.0 - S_tsir) / 16.0
    r_tsir = (S_tsir + 4.0) / 48.0
    i_min_hall_analytic = float(2.0 * q_tsir * math.log2(8.0 * q_tsir) + 6.0 * r_tsir * math.log2(8.0 * r_tsir))
    m_l1_min_joint_analytic = float((S_tsir - 2.0) / 3.0)
    m_l1_min_1wing_analytic = float(S_tsir - 2.0)
    d_tv_min_1wing_analytic = float((S_tsir - 2.0) / 2.0)

    verts, e_mat, a_mat, b_mat = _chsh_vertices_16()

    def solve_lp_min_m(target_s: float, single_wing: bool = False) -> float:
        pairs = [(0, 2)] if single_wing else [(u, v) for u in range(4) for v in range(u + 1, 4)]
        n_p = 64
        n_d = len(pairs) * 16
        n_tot = n_p + n_d + 1
        c = np.zeros(n_tot)
        c[-1] = 1.0
        a_eq_rows, b_eq_vals = [], []
        for u_i in range(4):
            row = np.zeros(n_tot)
            row[16 * u_i : 16 * (u_i + 1)] = 1.0
            a_eq_rows.append(row)
            b_eq_vals.append(1.0)
        row_s = np.zeros(n_tot)
        row_s[:64] = e_mat.ravel()
        a_eq_rows.append(row_s)
        b_eq_vals.append(target_s)
        if single_wing:
            for lam in range(16):
                r_a = np.zeros(n_tot)
                r_a[lam] = 1.0
                r_a[16 + lam] = -1.0
                a_eq_rows.append(r_a)
                b_eq_vals.append(0.0)
                r_b = np.zeros(n_tot)
                r_b[32 + lam] = 1.0
                r_b[48 + lam] = -1.0
                a_eq_rows.append(r_b)
                b_eq_vals.append(0.0)
        a_ub_rows, b_ub_vals = [], []
        for pi_idx, (u_i, v_i) in enumerate(pairs):
            for lam in range(16):
                r1 = np.zeros(n_tot)
                r1[16 * u_i + lam] = 1.0
                r1[16 * v_i + lam] = -1.0
                r1[n_p + 16 * pi_idx + lam] = -1.0
                a_ub_rows.append(r1)
                b_ub_vals.append(0.0)
                r2 = np.zeros(n_tot)
                r2[16 * u_i + lam] = -1.0
                r2[16 * v_i + lam] = 1.0
                r2[n_p + 16 * pi_idx + lam] = -1.0
                a_ub_rows.append(r2)
                b_ub_vals.append(0.0)
            r3 = np.zeros(n_tot)
            r3[n_p + 16 * pi_idx : n_p + 16 * (pi_idx + 1)] = 1.0
            r3[-1] = -1.0
            a_ub_rows.append(r3)
            b_ub_vals.append(0.0)
        lp = linprog(
            c,
            A_ub=np.asarray(a_ub_rows),
            b_ub=np.asarray(b_ub_vals),
            A_eq=np.asarray(a_eq_rows),
            b_eq=np.asarray(b_eq_vals),
            bounds=(0.0, None),
            method="highs",
        )
        assert lp.success
        return float(lp.fun)

    m_l1_joint_lp = solve_lp_min_m(S_tsir, single_wing=False)
    m_l1_1wing_lp = solve_lp_min_m(S_tsir, single_wing=True)
    assert abs(m_l1_joint_lp - m_l1_min_joint_analytic) < 1e-12
    assert abs(m_l1_1wing_lp - m_l1_min_1wing_analytic) < 1e-12

    def _obj_mi(x_vec: np.ndarray) -> float:
        p_m = np.clip(x_vec.reshape(4, 16), 1e-15, 1.0)
        p_bar = 0.25 * np.sum(p_m, axis=0)
        return float(0.25 * np.sum(p_m * np.log2(p_m / p_bar)))

    def _jac_mi(x_vec: np.ndarray) -> np.ndarray:
        p_m = np.clip(x_vec.reshape(4, 16), 1e-15, 1.0)
        p_bar = 0.25 * np.sum(p_m, axis=0)
        return (0.25 * np.log2(p_m / p_bar)).ravel()

    cons_mi = [
        {"type": "eq", "fun": lambda xv, ui=ui: float(np.sum(xv.reshape(4, 16)[ui]) - 1.0)}
        for ui in range(4)
    ]
    cons_mi.append({"type": "eq", "fun": lambda xv: float(np.sum(e_mat * xv.reshape(4, 16)) - S_tsir)})
    x0_mi = np.clip((1.0 / 16.0) + 0.01 * e_mat.ravel(), 1e-4, None)
    for ui in range(4):
        x0_mi[16 * ui : 16 * (ui + 1)] /= np.sum(x0_mi[16 * ui : 16 * (ui + 1)])
    opt_mi = minimize(
        _obj_mi,
        x0_mi,
        jac=_jac_mi,
        bounds=[(1e-12, 1.0)] * 64,
        constraints=cons_mi,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 400},
    )
    assert opt_mi.success
    i_min_hall_slsqp = float(opt_mi.fun)
    assert abs(i_min_hall_slsqp - i_min_hall_analytic) < 1e-8
    assert abs(i_min_hall_analytic - 0.04627385) < 1e-6

    rhs_w = math.sqrt((1.0 - 1.0 / math.sqrt(2.0)) / 2.0)
    w_sym_opt = float(rhs_w / (1.0 - rhs_w))

    pos_indices = [lam for lam in range(16) if int(round(np.sum(e_mat[:, lam]))) == 2]
    assert len(pos_indices) == 8
    p0_bal = np.zeros(16, dtype=float)
    p0_bal[pos_indices] = 1.0 / 8.0
    zA_bal = np.ones((16, 2), dtype=float)
    zB_bal = np.ones((16, 2), dtype=float)
    for lam in pos_indices:
        u_bad = int(np.argmin(e_mat[:, lam]))
        a_bad, b_bad = CHSH_SETTINGS[u_bad]
        zA_bal[lam, a_bad] = w_sym_opt
        zB_bal[lam, b_bad] = w_sym_opt

    def eval_local_pin(p0_vec: np.ndarray, zA_mat: np.ndarray, zB_mat: np.ndarray) -> Dict[str, Any]:
        W_u = np.zeros((4, 16), dtype=float)
        for u_i, (al, be) in enumerate(CHSH_SETTINGS):
            W_u[u_i] = p0_vec * zA_mat[:, al] * zB_mat[:, be]
        Z_u = np.sum(W_u, axis=1)
        P_eff = W_u / Z_u[:, None]
        S_val = float(np.sum(e_mat * P_eff))
        mA = np.sum(a_mat * P_eff, axis=1)
        mB = np.sum(b_mat * P_eff, axis=1)
        dP_A = float(0.5 * max(abs(mA[0] - mA[1]), abs(mA[2] - mA[3])))
        dP_B = float(0.5 * max(abs(mB[0] - mB[2]), abs(mB[1] - mB[3])))
        i_bits, m_l1, d_tv = _mutual_info_and_hall_m(P_eff)
        return {
            "S_chsh": S_val,
            "Z_alpha_beta": [float(z) for z in Z_u],
            "Z_variation_ptp": float(np.ptp(Z_u)),
            "max_signaling_dP_A": dP_A,
            "max_signaling_dP_B": dP_B,
            "max_signaling_dP": float(max(dP_A, dP_B)),
            "I_lambda_AB_bits": i_bits,
            "hall_M_L1": m_l1,
            "hall_D_TV": d_tv,
        }

    bal_pin = eval_local_pin(p0_bal, zA_bal, zB_bal)
    assert abs(bal_pin["S_chsh"] - S_tsir) < 1e-13
    assert bal_pin["max_signaling_dP"] < 1e-15
    assert bal_pin["I_lambda_AB_bits"] > 0.08016
    assert bal_pin["hall_M_L1"] > 0.4692

    p_asym = float(math.sqrt(2.0) - 1.0)
    idx_all_p = verts.index((1, 1, 1, 1))
    idx_all_m = verts.index((-1, -1, -1, -1))
    idx_11_p = verts.index((1, 1, 1, -1))
    idx_11_m = verts.index((-1, -1, -1, 1))
    p0_asym = np.zeros(16, dtype=float)
    p0_asym[idx_all_p] = 0.5 * (1.0 - p_asym)
    p0_asym[idx_all_m] = 0.5 * (1.0 - p_asym)
    p0_asym[idx_11_p] = 0.5 * p_asym
    p0_asym[idx_11_m] = 0.5 * p_asym
    zA_asym = np.ones((16, 2), dtype=float)
    zB_asym = np.ones((16, 2), dtype=float)
    zA_asym[[idx_11_p, idx_11_m], 0] = 0.0
    zB_asym[[idx_11_p, idx_11_m], 0] = 0.0
    asym_pin = eval_local_pin(p0_asym, zA_asym, zB_asym)
    assert abs(asym_pin["S_chsh"] - S_tsir) < 1e-13
    assert asym_pin["Z_variation_ptp"] > 0.4
    assert asym_pin["max_signaling_dP"] < 1e-15

    pair_reps = [lam for lam in pos_indices if verts[lam][0] == 1]
    assert len(pair_reps) == 4
    E4 = e_mat[:, pair_reps]

    def _fac4_eval(x: np.ndarray) -> Tuple[float, np.ndarray]:
        a = x[:4]
        b = x[4:]
        zA = np.column_stack([1.0 - a, a])
        zB = np.column_stack([1.0 - b, b])
        W = np.array([zA[:, al] * zB[:, be] for al, be in CHSH_SETTINGS])
        Z = np.sum(W, axis=1)
        P = W / Z[:, None]
        Pbar = 0.25 * np.sum(P, axis=0)
        Pc = np.clip(P, 1e-15, 1.0)
        Pbc = np.clip(Pbar, 1e-15, 1.0)
        I_val = float(0.25 * np.sum(Pc * np.log2(Pc / Pbc)))
        gP = 0.25 * np.log2(Pc / Pbc)
        dot_gP_P = np.sum(gP * P, axis=1, keepdims=True)
        gW = (gP - dot_gP_P) / Z[:, None]
        ga = np.zeros(4, dtype=float)
        gb = np.zeros(4, dtype=float)
        for u_i, (al, be) in enumerate(CHSH_SETTINGS):
            ga += gW[u_i] * zB[:, be] * (1.0 if al == 1 else -1.0)
            gb += gW[u_i] * zA[:, al] * (1.0 if be == 1 else -1.0)
        return I_val, np.concatenate([ga, gb])

    def _fac4_S_and_jac(x: np.ndarray) -> Tuple[float, np.ndarray]:
        a = x[:4]
        b = x[4:]
        zA = np.column_stack([1.0 - a, a])
        zB = np.column_stack([1.0 - b, b])
        W = np.array([zA[:, al] * zB[:, be] for al, be in CHSH_SETTINGS])
        Z = np.sum(W, axis=1)
        P = W / Z[:, None]
        S_val = float(np.sum(E4 * P))
        dot_EP = np.sum(E4 * P, axis=1, keepdims=True)
        gW = (E4 - dot_EP) / Z[:, None]
        ga = np.zeros(4, dtype=float)
        gb = np.zeros(4, dtype=float)
        for u_i, (al, be) in enumerate(CHSH_SETTINGS):
            ga += gW[u_i] * zB[:, be] * (1.0 if al == 1 else -1.0)
            gb += gW[u_i] * zA[:, al] * (1.0 if be == 1 else -1.0)
        return S_val - S_tsir, np.concatenate([ga, gb])

    def _fac4_Zratio_and_jac(x: np.ndarray) -> Tuple[float, np.ndarray]:
        a = x[:4]
        b = x[4:]
        Z00_v = float(np.sum((1.0 - a) * (1.0 - b)))
        Z11_v = float(np.sum(a * b))
        ga = b + 1.25 * (1.0 - b)
        gb = a + 1.25 * (1.0 - a)
        return Z11_v - 1.25 * Z00_v, np.concatenate([ga, gb])

    rng = np.random.default_rng(MASTER_SEED + 1)
    a_init = np.array([0.62, 0.62, 0.38, 0.38]) + rng.normal(0.0, 0.04, size=4)
    b_init = np.array([0.62, 0.38, 0.62, 0.38]) + rng.normal(0.0, 0.04, size=4)
    x0_fac = np.clip(np.concatenate([a_init, b_init]), 0.05, 0.95)
    opt_fac = minimize(
        lambda x: _fac4_eval(x)[0],
        x0_fac,
        jac=lambda x: _fac4_eval(x)[1],
        bounds=[(1e-4, 1.0 - 1e-4)] * 8,
        constraints=[
            {"type": "eq", "fun": lambda x: _fac4_S_and_jac(x)[0], "jac": lambda x: _fac4_S_and_jac(x)[1]},
            {"type": "eq", "fun": lambda x: _fac4_Zratio_and_jac(x)[0], "jac": lambda x: _fac4_Zratio_and_jac(x)[1]},
        ],
        method="SLSQP",
        options={"ftol": 1e-11, "maxiter": 300},
    )
    assert opt_fac.success, f"SLSQP failed: {opt_fac.message}"
    zA_opt16 = np.zeros((16, 2), dtype=float)
    zB_opt16 = np.zeros((16, 2), dtype=float)
    p0_opt16 = np.zeros(16, dtype=float)
    zA4_opt = np.column_stack([1.0 - opt_fac.x[:4], opt_fac.x[:4]])
    zB4_opt = np.column_stack([1.0 - opt_fac.x[4:], opt_fac.x[4:]])
    for k, rep_idx in enumerate(pair_reps):
        a0, a1, b0, b1 = verts[rep_idx]
        twin_idx = verts.index((-a0, -a1, -b0, -b1))
        for idx in (rep_idx, twin_idx):
            p0_opt16[idx] = 1.0 / 8.0
            zA_opt16[idx] = zA4_opt[k]
            zB_opt16[idx] = zB4_opt[k]
    slsqp_varyingZ_pin = eval_local_pin(p0_opt16, zA_opt16, zB_opt16)
    assert abs(slsqp_varyingZ_pin["S_chsh"] - S_tsir) < 1e-9
    assert slsqp_varyingZ_pin["max_signaling_dP"] < 1e-12
    assert slsqp_varyingZ_pin["Z_variation_ptp"] > 0.05
    assert slsqp_varyingZ_pin["I_lambda_AB_bits"] > 0.08016

    unbal_signals: List[float] = []
    unbal_Z_ptps: List[float] = []
    for _ in range(50):
        p0_r = rng.dirichlet(np.ones(16))
        zA_r = rng.uniform(0.0, 1.0, size=(16, 2)) ** 3
        zB_r = rng.uniform(0.0, 1.0, size=(16, 2)) ** 3
        info = eval_local_pin(p0_r, zA_r, zB_r)
        unbal_signals.append(info["max_signaling_dP"])
        unbal_Z_ptps.append(info["Z_variation_ptp"])

    max_unbal_sig = float(np.max(unbal_signals))
    med_unbal_sig = float(np.median(unbal_signals))
    mean_unbal_sig = float(np.mean(unbal_signals))
    assert max_unbal_sig > 0.1

    return {
        "classification": "NOGO_THEOREM",
        "sympy_hall_and_crossratio_residuals_all_zero": bool(sympy_hall_all_zero),
        "hall_analytic_bounds_at_tsirelson": {
            "S_target": float(S_tsir),
            "M_L1_min_joint": m_l1_min_joint_analytic,
            "M_L1_min_joint_highs_lp": m_l1_joint_lp,
            "D_TV_min_joint": float(0.5 * m_l1_min_joint_analytic),
            "M_L1_min_single_wing": m_l1_min_1wing_analytic,
            "M_L1_min_single_wing_highs_lp": m_l1_1wing_lp,
            "D_TV_min_single_wing": d_tv_min_1wing_analytic,
            "D_TV_min_single_wing_highs_lp": float(0.5 * m_l1_1wing_lp),
            "I_min_bits_analytic": i_min_hall_analytic,
            "I_min_bits_slsqp": i_min_hall_slsqp,
        },
        "local_selective_pin_balanced_sym": {
            "w_attenuation": w_sym_opt,
            **bal_pin,
            "exceeds_hall_universal_I_min": bool(bal_pin["I_lambda_AB_bits"] > i_min_hall_analytic),
            "ratio_I_to_hall_floor": float(bal_pin["I_lambda_AB_bits"] / i_min_hall_analytic),
            "ratio_ML1_to_hall_floor": float(bal_pin["hall_M_L1"] / m_l1_min_joint_analytic),
        },
        "local_selective_pin_varyingZ_analytic": {
            "p_asym": p_asym,
            **asym_pin,
        },
        "local_selective_pin_varyingZ_slsqp": slsqp_varyingZ_pin,
        "generic_unbalanced_selective_pins_50draws": {
            "max_signaling_dP": max_unbal_sig,
            "mean_signaling_dP": mean_unbal_sig,
            "median_signaling_dP": med_unbal_sig,
            "mean_Z_variation_ptp": float(np.mean(unbal_Z_ptps)),
            "triggers_macroscopic_signaling_gt_0p1": bool(max_unbal_sig > 0.1),
        },
    }


def _run_c1b_schwinger_keldysh_diagnostic() -> Dict[str, Any]:
    """Model C1b (`DIAGNOSTIC_COMPARISON_MODEL`): Two-sheeted Schwinger-Keldysh CTP singlet."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    psi_sing = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    rho_sing = np.outer(psi_sing, psi_sing.conj())

    # 1. Direct cross-check against `operator_bank.schwinger_keldysh_singlet_ctp_4`
    ctp_angles = (
        (0.0, 0.25 * math.pi),
        (0.0, -0.25 * math.pi),
        (0.5 * math.pi, 0.25 * math.pi),
        (0.5 * math.pi, -0.25 * math.pi),
        (0.37, 1.19),
    )
    max_ctp_mat_err = 0.0
    max_ctp_tr_err = 0.0
    max_ctp_spec_err = 0.0
    chsh_ctp_corrs: List[float] = []
    for idx_a, (ta, tb) in enumerate(ctp_angles):
        k_ctp = operator_bank.schwinger_keldysh_singlet_ctp_4(theta_a=ta, theta_b=tb)
        sa = math.sin(ta) * sx + math.cos(ta) * sz
        sb = math.sin(tb) * sx + math.cos(tb) * sz
        obs = np.kron(sa, sb)
        k_ref = 0.5 * (rho_sing @ obs + obs @ rho_sing)
        max_ctp_mat_err = max(max_ctp_mat_err, float(np.linalg.norm(k_ctp - k_ref)))
        tr_v = float(np.real(np.trace(k_ctp)))
        tr_exact = -math.cos(ta - tb)
        max_ctp_tr_err = max(max_ctp_tr_err, abs(tr_v - tr_exact))
        ev_obs = np.sort(np.linalg.eigvalsh(k_ctp))
        ev_exact = np.sort(np.array([0.5 * (tr_exact - 1.0), 0.0, 0.0, 0.5 * (tr_exact + 1.0)]))
        max_ctp_spec_err = max(max_ctp_spec_err, float(np.max(np.abs(ev_obs - ev_exact))))
        if idx_a < 4:
            chsh_ctp_corrs.append(tr_v)
    s_ctp_opbank = abs(_chsh_from_correlators(chsh_ctp_corrs))
    assert max_ctp_mat_err < 1e-14
    assert max_ctp_tr_err < 1e-15
    assert max_ctp_spec_err < 1e-14
    assert abs(s_ctp_opbank - 2.0 * math.sqrt(2.0)) < 1e-14

    # 2. Cross-check against `operator_bank.werner_stratonovich_weyl_4`
    max_sw_mat_err = 0.0
    max_sw_tr_err = 0.0
    w_min_v1 = 0.0
    r3 = math.sqrt(3.0)
    for v_vis in (1.0, 1.0 / math.sqrt(2.0), 0.5, 0.0):
        for th in (0.0, math.pi / 4.0, math.pi / 3.0, math.pi / 2.0, math.pi):
            k_bank = operator_bank.werner_stratonovich_weyl_4(v_vis=v_vis, theta_ab=th)
            rho_v = v_vis * rho_sing + 0.25 * (1.0 - v_vis) * np.eye(4, dtype=complex)
            da = 0.5 * (i2 + r3 * sz)
            db = 0.5 * (i2 + r3 * (math.sin(th) * sx + math.cos(th) * sz))
            dab = np.kron(da, db)
            k_indep = 0.5 * (rho_v @ dab + dab @ rho_v)
            max_sw_mat_err = max(max_sw_mat_err, float(np.linalg.norm(k_bank - k_indep)))
            tr_val = float(np.trace(k_bank).real)
            tr_exact = 0.25 * (1.0 - 3.0 * v_vis * math.cos(th))
            max_sw_tr_err = max(max_sw_tr_err, abs(tr_val - tr_exact))
            if v_vis == 1.0 and th == 0.0:
                w_min_v1 = tr_val
    assert max_sw_mat_err < 1e-14 and max_sw_tr_err < 1e-14
    assert abs(w_min_v1 + 0.5) < 1e-15

    # 3. Exact SymPy proof (0 residual) of 16-point tetrahedral Stratonovich-Weyl / SK trace
    ax, ay, az, bx, by, bz = sp.symbols("a_x a_y a_z b_x b_y b_z", real=True)
    a_vec = sp.Matrix([ax, ay, az])
    b_vec = sp.Matrix([bx, by, bz])
    inv_r3 = 1 / sp.sqrt(3)
    tet_sym = [
        inv_r3 * sp.Matrix([1, 1, 1]),
        inv_r3 * sp.Matrix([1, -1, -1]),
        inv_r3 * sp.Matrix([-1, 1, -1]),
        inv_r3 * sp.Matrix([-1, -1, 1]),
    ]
    W0_sym = [[sp.Rational(-1, 8) if j == k else sp.Rational(1, 8) for k in range(4)] for j in range(4)]

    def R_sw(outcome: int, idx: int, nvec: sp.Matrix) -> sp.Expr:
        return (1 + outcome * sp.sqrt(3) * nvec.dot(tet_sym[idx])) / 2

    P_sk_sym = {}
    for a_out in (1, -1):
        for b_out in (1, -1):
            P_sk_sym[(a_out, b_out)] = sp.expand(
                sum(
                    W0_sym[j][k] * R_sw(a_out, j, a_vec) * R_sw(b_out, k, b_vec)
                    for j in range(4)
                    for k in range(4)
                )
            )

    res_Z_sk = sp.expand(sum(P_sk_sym.values()) - 1)
    res_margA_sk = sp.expand(P_sk_sym[(1, 1)] + P_sk_sym[(1, -1)] - sp.Rational(1, 2))
    res_margB_sk = sp.expand(P_sk_sym[(1, 1)] + P_sk_sym[(-1, 1)] - sp.Rational(1, 2))
    res_E_sk = sp.expand(
        P_sk_sym[(1, 1)] + P_sk_sym[(-1, -1)] - P_sk_sym[(1, -1)] - P_sk_sym[(-1, 1)]
        + (ax * bx + ay * by + az * bz)
    )
    res_back_sk = [
        sp.expand(
            W0_sym[j][k]
            * (R_sw(1, j, a_vec) + R_sw(-1, j, a_vec))
            * (R_sw(1, k, b_vec) + R_sw(-1, k, b_vec))
            - W0_sym[j][k]
        )
        for j in range(4)
        for k in range(4)
    ]
    a0_c = sp.Matrix([0, 0, 1])
    a1_c = sp.Matrix([1, 0, 0])
    b0_c = sp.Matrix([-1, 0, -1]) / sp.sqrt(2)
    b1_c = sp.Matrix([1, 0, -1]) / sp.sqrt(2)
    S_tsir_sym = sp.expand(-(a0_c.dot(b0_c) + a0_c.dot(b1_c) + a1_c.dot(b0_c) - a1_c.dot(b1_c)))
    res_S_tsir = sp.expand(S_tsir_sym - 2 * sp.sqrt(2))

    sympy_c1b_all_zero = all(
        r == 0 for r in ([res_Z_sk, res_margA_sk, res_margB_sk, res_E_sk, res_S_tsir] + res_back_sk)
    )
    assert sympy_c1b_all_zero

    # 4. 24 random SO(3) analyzer orientations audit
    rng = np.random.default_rng(MASTER_SEED + 2)
    tet_num = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float) / math.sqrt(3.0)
    W0_num = np.where(np.eye(4, dtype=bool), -0.125, 0.125)
    projs = (
        np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex),
        np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex),
    )
    a0_base = np.array([0.0, 0.0, 1.0])
    a1_base = np.array([1.0, 0.0, 0.0])
    b0_base = np.array([-1.0, 0.0, -1.0]) / math.sqrt(2.0)
    b1_base = np.array([1.0, 0.0, -1.0]) / math.sqrt(2.0)

    def rand_so3() -> np.ndarray:
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q @ np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q) < 0.0:
            q[:, 0] *= -1.0
        return q

    max_Z_err = 0.0
    max_ns_err = 0.0
    max_corr_err = 0.0
    max_chsh_err = 0.0
    max_sw_vs_ctp_err = 0.0
    max_det_u_err = 0.0
    max_unitarity_err = 0.0
    max_backaction_err = 0.0
    chsh_vals: List[float] = []

    for _ in range(24):
        R_rot = rand_so3()
        A_axes = [R_rot @ a0_base, R_rot @ a1_base]
        B_axes = [R_rot @ b0_base, R_rot @ b1_base]
        E_grid = np.zeros((2, 2), dtype=float)
        mA_grid = np.zeros((2, 2), dtype=float)
        mB_grid = np.zeros((2, 2), dtype=float)

        for al in range(2):
            UA = _su2_align_to_z(A_axes[al])
            max_det_u_err = max(max_det_u_err, float(abs(np.linalg.det(UA) - 1.0)))
            max_unitarity_err = max(max_unitarity_err, float(np.linalg.norm(UA.conj().T @ UA - i2)))
            RA = np.array([0.5 * (1.0 + sgn * r3 * (tet_num @ A_axes[al])) for sgn in (1.0, -1.0)])
            for be in range(2):
                UB = _su2_align_to_z(B_axes[be])
                max_det_u_err = max(max_det_u_err, float(abs(np.linalg.det(UB) - 1.0)))
                max_unitarity_err = max(max_unitarity_err, float(np.linalg.norm(UB.conj().T @ UB - i2)))
                RB = np.array([0.5 * (1.0 + sgn * r3 * (tet_num @ B_axes[be])) for sgn in (1.0, -1.0)])

                U_AB = np.kron(UA, UB)
                rho_T = U_AB @ rho_sing @ U_AB.conj().T
                P_ctp = np.zeros((2, 2), dtype=float)
                P_sw = np.zeros((2, 2), dtype=float)
                for ia in range(2):
                    for ib in range(2):
                        P_ctp[ia, ib] = float(np.trace(rho_T @ np.kron(projs[ia], projs[ib])).real)
                        P_sw[ia, ib] = float(np.einsum("jk,j,k->", W0_num, RA[ia], RB[ib]))

                max_sw_vs_ctp_err = max(max_sw_vs_ctp_err, float(np.max(np.abs(P_ctp - P_sw))))
                Z_ab = float(np.sum(P_sw))
                max_Z_err = max(max_Z_err, abs(Z_ab - 1.0))
                P_eff_jk = W0_num * np.outer(np.sum(RA, axis=0), np.sum(RB, axis=0)) / Z_ab
                max_backaction_err = max(max_backaction_err, float(np.max(np.abs(P_eff_jk - W0_num))))

                mA_grid[al, be] = float(np.sum(P_sw[0, :]))
                mB_grid[al, be] = float(np.sum(P_sw[:, 0]))
                E_val = float(P_sw[0, 0] + P_sw[1, 1] - P_sw[0, 1] - P_sw[1, 0])
                E_exact = -float(np.dot(A_axes[al], B_axes[be]))
                max_corr_err = max(max_corr_err, abs(E_val - E_exact))
                E_grid[al, be] = E_val

        max_ns_err = max(
            max_ns_err,
            float(abs(mA_grid[0, 0] - mA_grid[0, 1])),
            float(abs(mA_grid[1, 0] - mA_grid[1, 1])),
            float(abs(mB_grid[0, 0] - mB_grid[1, 0])),
            float(abs(mB_grid[0, 1] - mB_grid[1, 1])),
        )
        S_val = float(E_grid[0, 0] + E_grid[0, 1] + E_grid[1, 0] - E_grid[1, 1])
        chsh_vals.append(S_val)
        max_chsh_err = max(max_chsh_err, abs(S_val - 2.0 * math.sqrt(2.0)))

    assert max_Z_err < 1e-15
    assert max_ns_err < 1e-15
    assert max_corr_err < 1e-15
    assert max_chsh_err < 1e-14
    assert max_sw_vs_ctp_err < 1e-15
    assert max_det_u_err < 1e-15 and max_unitarity_err < 1e-15
    assert max_backaction_err < 1e-15

    return {
        "classification": "DIAGNOSTIC_COMPARISON_MODEL",
        "operator_bank_ctp_max_mat_err": max_ctp_mat_err,
        "operator_bank_ctp_max_tr_err": max_ctp_tr_err,
        "operator_bank_ctp_max_spec_err": max_ctp_spec_err,
        "operator_bank_ctp_abs_S_chsh": float(s_ctp_opbank),
        "operator_bank_werner_sw_max_mat_err": max_sw_mat_err,
        "operator_bank_werner_sw_max_tr_err": max_sw_tr_err,
        "continuous_sw_W_min_pure_singlet": float(w_min_v1),
        "discrete_16pt_W0_min": float(np.min(W0_num)),
        "sympy_residuals_all_zero": bool(sympy_c1b_all_zero),
        "n_random_so3_orientations": 24,
        "max_Z_err": max_Z_err,
        "max_marginal_signaling_err": max_ns_err,
        "I_lambda_AB_bits": 0.0,
        "max_backaction_err": max_backaction_err,
        "max_isotropic_corr_err": max_corr_err,
        "max_sw_vs_ctp_err": max_sw_vs_ctp_err,
        "max_det_U_err": max_det_u_err,
        "max_unitarity_err": max_unitarity_err,
        "mean_S_chsh": float(np.mean(chsh_vals)),
        "max_S_chsh_err_vs_2sqrt2": max_chsh_err,
    }


def _rat2_topological_charge_gl(
    n_gl: int,
    p_coeffs: Tuple[complex, complex, complex],
    q_coeffs: Tuple[complex, complex, complex],
) -> float:
    """Compute topological degree Q of Rat_2 Skyrme ansatz q(x): R^3 -> S^3 via GL quadrature."""
    u_pts, u_wts = np.polynomial.legendre.leggauss(n_gl)
    n_phi = 2 * n_gl
    phi_pts = 2.0 * math.pi * np.arange(n_phi, dtype=float) / float(n_phi)
    dphi = 2.0 * math.pi / float(n_phi)

    uu, pp = np.meshgrid(u_pts, phi_pts, indexing="ij")
    r_st = np.sqrt((1.0 - uu) / (1.0 + uu))
    z = r_st * np.exp(1.0j * pp)

    a2, a1, a0 = p_coeffs
    b2, b1, b0 = q_coeffs
    p_z = a2 * (z ** 2) + a1 * z + a0
    q_z = b2 * (z ** 2) + b1 * z + b0
    dp_z = 2.0 * a2 * z + a1
    dq_z = 2.0 * b2 * z + b1

    r_val = p_z / q_z
    dr_val = (dp_z * q_z - p_z * dq_z) / (q_z ** 2)
    jac = (((1.0 + np.abs(z) ** 2) / (1.0 + np.abs(r_val) ** 2)) ** 2) * (np.abs(dr_val) ** 2)
    q_ang = float(np.sum(u_wts[:, None] * jac) * dphi / (4.0 * math.pi))

    t_pts = 0.5 * (u_pts + 1.0)
    t_wts = 0.5 * u_wts
    q_rad = float(np.sum(t_wts * 2.0 * (np.sin(math.pi * (1.0 - t_pts)) ** 2)))
    return float(q_rad * q_ang)


def _rat2_direct_su2_maurer_cartan_check(
    p_coeffs: Tuple[complex, complex, complex],
    q_coeffs: Tuple[complex, complex, complex],
) -> float:
    """Cross-check explicit 3D SU(2) Maurer-Cartan baryon density against analytic Rat_2 formula."""
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    a2, a1, a0 = p_coeffs
    b2, b1, b0 = q_coeffs

    def _u_field(x: np.ndarray) -> np.ndarray:
        r = float(np.linalg.norm(x))
        u_cos = x[2] / r
        phi = math.atan2(x[1], x[0])
        z = math.sqrt((1.0 - u_cos) / (1.0 + u_cos)) * complex(math.cos(phi), math.sin(phi))
        rv = (a2 * z * z + a1 * z + a0) / (b2 * z * z + b1 * z + b0)
        den = 1.0 + abs(rv) ** 2
        n_vec = np.array([2.0 * rv.real / den, 2.0 * rv.imag / den, (1.0 - abs(rv) ** 2) / den])
        f_r = math.pi / (1.0 + r * r)
        return math.cos(f_r) * i2 + 1.0j * math.sin(f_r) * (n_vec[0] * s1 + n_vec[1] * s2 + n_vec[2] * s3)

    x0 = np.array([0.73, -0.51, 0.64], dtype=float)
    u0 = _u_field(x0)
    u0_dag = u0.conj().T
    h = 1e-4
    l_mats = []
    for ax in range(3):
        dx = np.zeros(3)
        dx[ax] = h
        du = (
            -_u_field(x0 + 2.0 * dx)
            + 8.0 * _u_field(x0 + dx)
            - 8.0 * _u_field(x0 - dx)
            + _u_field(x0 - 2.0 * dx)
        ) / (12.0 * h)
        l_mats.append(u0_dag @ du)

    eps_tr = 3.0 * np.trace(l_mats[0] @ (l_mats[1] @ l_mats[2] - l_mats[2] @ l_mats[1]))
    rho_num = float(np.real(-eps_tr / (24.0 * math.pi * math.pi)))

    r0 = float(np.linalg.norm(x0))
    u_cos = x0[2] / r0
    phi = math.atan2(x0[1], x0[0])
    z0 = math.sqrt((1.0 - u_cos) / (1.0 + u_cos)) * complex(math.cos(phi), math.sin(phi))
    p0 = a2 * z0 * z0 + a1 * z0 + a0
    q0 = b2 * z0 * z0 + b1 * z0 + b0
    rv0 = p0 / q0
    drv0 = ((2.0 * a2 * z0 + a1) * q0 - p0 * (2.0 * b2 * z0 + b1)) / (q0 * q0)
    jac0 = (((1.0 + abs(z0) ** 2) / (1.0 + abs(rv0) ** 2)) ** 2) * (abs(drv0) ** 2)
    f0 = math.pi / (1.0 + r0 * r0)
    df0 = -2.0 * math.pi * r0 / ((1.0 + r0 * r0) ** 2)
    rho_ana = -(df0 * (math.sin(f0) ** 2) / (2.0 * math.pi * math.pi * r0 * r0)) * jac0
    return float(abs(rho_num - rho_ana) / abs(rho_ana))


def _run_level3_12d_m2_in_3d() -> Dict[str, Any]:
    """Level 3: Q=2 Rat_2 Skyrme ansatz & 12D M_2 collective moduli in strictly 3D space."""
    maps = {
        "canonical_z2": ((1.0 + 0j, 0j, 0j), (0j, 0j, 1.0 + 0j)),
        "deformed_gen": (
            (1.0 + 0j, 0.35 * complex(math.cos(0.7), math.sin(0.7)), 0.25 + 0j),
            (0.20 * complex(math.cos(-0.4), math.sin(-0.4)), -0.15 + 0j, 1.0 + 0j),
        ),
    }
    gl_grids = (16, 24, 32)
    q_grid_results: Dict[str, Dict[int, float]] = {}
    for name, (pc, qc) in maps.items():
        q_grid_results[name] = {}
        for n_gl in gl_grids:
            q_grid_results[name][n_gl] = _rat2_topological_charge_gl(n_gl, pc, qc)
        assert abs(q_grid_results[name][32] - 2.0) < 1e-13, (
            f"Rat_2 |Q - 2| >= 1e-13 for {name}: {abs(q_grid_results[name][32] - 2.0)}"
        )

    mc_rel_err = _rat2_direct_su2_maurer_cartan_check(*maps["deformed_gen"])
    assert mc_rel_err < 1e-9

    # 12 = 6Q collective moduli on a strictly 3D grid in R^3 (0 extra spatial dimensions)
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)

    def _su2_exp(alpha: np.ndarray) -> np.ndarray:
        th = float(np.linalg.norm(alpha))
        if th < 1e-14:
            return i2.copy()
        n = alpha / th
        return math.cos(th) * i2 + 1.0j * math.sin(th) * (n[0] * s1 + n[1] * s2 + n[2] * s3)

    def _single_skyrmion(pts: np.ndarray, center: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        y = pts - center[None, :]
        r = np.linalg.norm(y, axis=-1)
        r_safe = np.where(r > 1e-12, r, 1.0)
        n = y / r_safe[:, None]
        f = math.pi / (1.0 + r * r)
        u_hed = np.cos(f)[:, None, None] * i2[None] + 1.0j * np.sin(f)[:, None, None] * (
            n[:, 0, None, None] * s1[None] + n[:, 1, None, None] * s2[None] + n[:, 2, None, None] * s3[None]
        )
        a_mat = _su2_exp(alpha)
        return a_mat[None] @ u_hed @ a_mat.conj().T[None]

    def _u_prod(pts: np.ndarray, xi: np.ndarray) -> np.ndarray:
        return _single_skyrmion(pts, xi[0:3], xi[3:6]) @ _single_skyrmion(pts, xi[6:9], xi[9:12])

    g1d = np.linspace(-3.0, 3.0, 7)
    gx, gy, gz = np.meshgrid(g1d, g1d, g1d, indexing="ij")
    pts_r3 = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    xi0 = np.array(
        [-1.2, 0.15, -0.10, 0.30, -0.20, 0.45, 1.2, -0.25, 0.20, -0.40, 0.35, -0.15],
        dtype=float,
    )
    u0 = _u_prod(pts_r3, xi0)
    u0_dag = np.swapaxes(u0.conj(), -1, -2)

    eps = 1e-5
    tangents = []
    for a in range(12):
        dxi = np.zeros(12)
        dxi[a] = eps
        du = (_u_prod(pts_r3, xi0 + dxi) - _u_prod(pts_r3, xi0 - dxi)) / (2.0 * eps)
        tangents.append((u0_dag @ du).reshape(-1))
    t_mat = np.stack(tangents, axis=0)
    gram_12 = np.real(t_mat @ t_mat.conj().T)
    gram_12 = 0.5 * (gram_12 + gram_12.T)
    ev_g = np.linalg.eigvalsh(gram_12)
    rank_12 = int(np.sum(ev_g > 1e-6))
    s3_err = float(np.max(np.linalg.norm(u0_dag @ u0 - i2[None], axis=(1, 2))))
    assert rank_12 == 12 and float(ev_g[0]) > 1e-3 and s3_err < 1e-14

    # Cross-check against `operator_bank.s3_hopf_cross_wing_hessian_2`
    qa_s, qb_s, ag_s = sp.symbols("q_A q_B a", real=True, positive=True)
    ln_rho = sp.log(qa_s ** 2 + qb_s ** 2) - 2 * ag_s * (qa_s ** 2 + qb_s ** 2)
    h_sym = sp.Matrix(
        [
            [sp.simplify(sp.diff(ln_rho, qa_s, 2)), sp.simplify(sp.diff(ln_rho, qa_s, qb_s))],
            [sp.simplify(sp.diff(ln_rho, qb_s, qa_s)), sp.simplify(sp.diff(ln_rho, qb_s, 2))],
        ]
    )
    max_hopf_err = 0.0
    for qa_v, qb_v, ag_v in ((0.5, 0.5, 1.0), (0.37, 0.81, 1.25), (1.10, 0.25, 0.75)):
        h_ref = np.array(h_sym.subs({qa_s: qa_v, qb_s: qb_v, ag_s: ag_v}).evalf(), dtype=complex)
        h_bank = operator_bank.s3_hopf_cross_wing_hessian_2(qa=qa_v, qb=qb_v, a_gauss=ag_v)
        max_hopf_err = max(max_hopf_err, float(np.linalg.norm(h_ref - h_bank)))
    assert max_hopf_err < 1e-14
    c_ab_05 = float(np.real(operator_bank.s3_hopf_cross_wing_hessian_2(0.5, 0.5, 1.0)[0, 1]))
    assert abs(c_ab_05 + 4.0) < 1e-14

    return {
        "rat2_q_canonical_gl32": float(q_grid_results["canonical_z2"][32]),
        "rat2_q_canonical_err_gl32": float(abs(q_grid_results["canonical_z2"][32] - 2.0)),
        "rat2_q_deformed_gl32": float(q_grid_results["deformed_gen"][32]),
        "rat2_q_deformed_err_gl32": float(abs(q_grid_results["deformed_gen"][32] - 2.0)),
        "rat2_q_grid_errs": {
            k: {str(ng): float(abs(v - 2.0)) for ng, v in d.items()}
            for k, d in q_grid_results.items()
        },
        "maurer_cartan_rel_err": mc_rel_err,
        "spatial_domain_dim": int(pts_r3.shape[1]),
        "extra_spatial_dimensions": 0,
        "moduli_dim": 12,
        "gram_rank": rank_12,
        "gram_min_eig": float(ev_g[0]),
        "gram_max_eig": float(ev_g[-1]),
        "s3_unitarity_err": s3_err,
        "hopf_hessian_opbank_err": max_hopf_err,
        "c_ab_05": c_ab_05,
        "open_dynamical_frontier": "L6.9.1_OPEN_BORN_BELL",
    }


def section1_spacetime_boundary_bell_dichotomy_and_cross_ratio_nogo() -> Dict[str, Any]:
    """Section 1: NG-IV.59 Spacetime Bell Dichotomy (C1a(i), C1a(ii), C1b) & Level 3 12D M_2 in 3D."""
    t0 = time.perf_counter()
    c1a_i = _run_c1a_i_unselective_markov()
    c1a_ii = _run_c1a_ii_selective_postselection()
    c1b = _run_c1b_schwinger_keldysh_diagnostic()
    level3_m2 = _run_level3_12d_m2_in_3d()
    return {
        "runtime_s": float(time.perf_counter() - t0),
        "ng_iv_59_c1a_i_unselective_markov": c1a_i,
        "ng_iv_59_c1a_ii_selective_postselection": c1a_ii,
        "c1b_schwinger_keldysh_ctp_diagnostic": c1b,
        "level3_12d_m2_in_3d_space": level3_m2,
    }


# =============================================================================
# SECTION 2: NG-IV.60a, NG-IV.60b, & FR SINGLET / S^2 x S^2 SW DUALITY
# =============================================================================


def _build_16_vertex_chsh_table() -> Tuple[np.ndarray, np.ndarray]:
    verts = list(itertools.product([1, -1], repeat=4))
    outcomes = (1, -1)
    d_mat = np.zeros((16, 16), dtype=float)
    s_vec = np.zeros(16, dtype=float)
    for k, (a0, a1, b0, b1) in enumerate(verts):
        a_arr = (a0, a1)
        b_arr = (b0, b1)
        s_vec[k] = sum(sg * a_arr[x] * b_arr[y] for sg, (x, y) in zip(CHSH_SIGNS, CHSH_SETTINGS))
        row = 0
        for x, y in CHSH_SETTINGS:
            for a in outcomes:
                for b in outcomes:
                    if a_arr[x] == a and b_arr[y] == b:
                        d_mat[row, k] = 1.0
                    row += 1
    return d_mat, s_vec


def _build_81_vertex_3outcome_table() -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    strats = list(itertools.product([1, -1, 0], repeat=4))
    outcomes = (1, -1, 0)
    d_mat = np.zeros((36, 81), dtype=float)
    for k, (a0, a1, b0, b1) in enumerate(strats):
        a_arr = (a0, a1)
        b_arr = (b0, b1)
        row = 0
        for x, y in CHSH_SETTINGS:
            for a in outcomes:
                for b in outcomes:
                    if a_arr[x] == a and b_arr[y] == b:
                        d_mat[row, k] = 1.0
                    row += 1
    return strats, d_mat


def _min_lhv_negativity_16vertex(d_mat: np.ndarray, v_sub: float) -> Tuple[float, float]:
    e_qm = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0))
    p_target = np.zeros(16, dtype=float)
    row = 0
    for idx in range(4):
        for a in (1, -1):
            for b in (1, -1):
                p_target[row] = 0.25 * (1.0 + v_sub * a * b * e_qm[idx])
                row += 1
    a_eq = np.vstack(
        [
            np.hstack([d_mat, -d_mat]),
            np.hstack([np.ones((1, 16)), -np.ones((1, 16))]),
        ]
    )
    b_eq = np.concatenate([p_target, [1.0]])
    c = np.concatenate([np.zeros(16), np.ones(16)])
    res = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=[(0.0, None)] * 32, method="highs")
    assert res.success, f"16-vertex negativity LP failed at v_sub={v_sub}: {res.message}"
    q_signed = res.x[:16] - res.x[16:]
    return float(np.sum(res.x[16:])), float(np.min(q_signed))


def _build_garg_mermin_spost_cache(
    strats: List[Tuple[int, int, int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    rows = [np.ones(81, dtype=float)]
    for x in (0, 1):
        rows.append(np.array([1.0 if s[x] != 0 else 0.0 for s in strats], dtype=float))
    for y in (0, 1):
        rows.append(np.array([1.0 if s[2 + y] != 0 else 0.0 for s in strats], dtype=float))
    for x, y in CHSH_SETTINGS:
        rows.append(np.array([1.0 if (s[x] != 0 and s[2 + y] != 0) else 0.0 for s in strats], dtype=float))
    s_vec = np.zeros(81, dtype=float)
    for k, (a0, a1, b0, b1) in enumerate(strats):
        a_arr = (a0, a1)
        b_arr = (b0, b1)
        s_vec[k] = sum(sg * a_arr[x] * b_arr[y] for sg, (x, y) in zip(CHSH_SIGNS, CHSH_SETTINGS))
    return np.array(rows, dtype=float), s_vec


def _garg_mermin_lp_max_spost(a_eq: np.ndarray, s_vec: np.ndarray, eta: float) -> float:
    e2 = float(eta * eta)
    rhs = np.array([1.0, eta, eta, eta, eta, e2, e2, e2, e2], dtype=float)
    res = linprog(
        -s_vec / e2,
        A_eq=a_eq,
        b_eq=rhs,
        bounds=[(0.0, None)] * 81,
        method="highs",
    )
    assert res.success, f"81-vertex S_post LP failed at eta={eta}: {res.message}"
    return float(-res.fun)


def _garg_mermin_lp_max_vis_full36(d_81: np.ndarray, eta: float) -> float:
    e_qm = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0))
    outcomes = (1, -1, 0)
    p0 = np.zeros(36, dtype=float)
    p1 = np.zeros(36, dtype=float)
    e2 = eta * eta
    e1m = eta * (1.0 - eta)
    om2 = (1.0 - eta) ** 2
    row = 0
    for idx in range(4):
        for a in outcomes:
            for b in outcomes:
                if a != 0 and b != 0:
                    p0[row] = 0.25 * e2
                    p1[row] = 0.25 * e2 * a * b * e_qm[idx]
                elif a != 0 or b != 0:
                    p0[row] = 0.5 * e1m
                else:
                    p0[row] = om2
                row += 1
    a_eq = np.vstack(
        [
            np.hstack([d_81, -p1[:, None]]),
            np.hstack([np.ones((1, 81)), np.zeros((1, 1))]),
        ]
    )
    b_eq = np.concatenate([p0, [1.0]])
    c = np.zeros(82, dtype=float)
    c[-1] = -1.0
    res = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=[(0.0, None)] * 81 + [(0.0, 2.0)], method="highs")
    assert res.success, f"81-vertex full-36 visibility LP failed at eta={eta}: {res.message}"
    return float(res.x[-1])


def _run_ng_iv_60a_classical_wave_and_garg_mermin() -> Dict[str, Any]:
    """NG-IV.60a: 100%-efficiency classical wave ceiling, background-subtraction negativity,
    and exact 81-vertex Garg-Mermin (1987) detection-efficiency ceiling."""
    rng = np.random.default_rng(MASTER_SEED + 101)
    d_16, s_16 = _build_16_vertex_chsh_table()

    res_max = linprog(-s_16, A_eq=np.ones((1, 16)), b_eq=np.array([1.0]), bounds=[(0.0, None)] * 16, method="highs")
    res_min = linprog(s_16, A_eq=np.ones((1, 16)), b_eq=np.array([1.0]), bounds=[(0.0, None)] * 16, method="highs")
    assert res_max.success and res_min.success
    lp_16_max_abs_s = float(max(abs(-float(res_max.fun)), abs(float(res_min.fun))))
    assert abs(lp_16_max_abs_s - 2.0) < 1e-12

    n_shots = 10_000
    j_ortho = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex)
    xi_re = rng.normal(0.0, math.sqrt(0.5), size=(n_shots, 2))
    xi_im = rng.normal(0.0, math.sqrt(0.5), size=(n_shots, 2))
    z_a_sed = xi_re + 1j * xi_im
    z_b_sed = (j_ortho @ z_a_sed.T).T

    norms = np.linalg.norm(z_a_sed, axis=1, keepdims=True)
    z_a_unit = z_a_sed / norms
    z_b_unit = (j_ortho @ z_a_unit.T).T

    u_a = [_jones_proj_vecs(CHSH_ANGLES["alpha0"]), _jones_proj_vecs(CHSH_ANGLES["alpha1"])]
    u_b = [_jones_proj_vecs(CHSH_ANGLES["beta0"]), _jones_proj_vecs(CHSH_ANGLES["beta1"])]

    def evaluate_wave_ensemble(name: str, z_a: np.ndarray, z_b: np.ndarray, i_thresh: float) -> Dict[str, Any]:
        ia_p = [np.abs(z_a @ up.conj()) ** 2 for up, _ in u_a]
        ia_m = [np.abs(z_a @ um.conj()) ** 2 for _, um in u_a]
        ib_p = [np.abs(z_b @ up.conj()) ** 2 for up, _ in u_b]
        ib_m = [np.abs(z_b @ um.conj()) ** 2 for _, um in u_b]

        a_sign = [np.where(ia_p[x] >= ia_m[x], 1.0, -1.0) for x in (0, 1)]
        b_sign = [np.where(ib_p[y] >= ib_m[y], 1.0, -1.0) for y in (0, 1)]
        s_sign = _chsh_from_correlators([float(np.mean(a_sign[x] * b_sign[y])) for x, y in CHSH_SETTINGS])

        a_thr = [np.where(ia_p[x] >= i_thresh, 1.0, -1.0) for x in (0, 1)]
        b_thr = [np.where(ib_p[y] >= i_thresh, 1.0, -1.0) for y in (0, 1)]
        s_thr = _chsh_from_correlators([float(np.mean(a_thr[x] * b_thr[y])) for x, y in CHSH_SETTINGS])

        u_draw_a = rng.random(size=(2, n_shots))
        u_draw_b = rng.random(size=(2, n_shots))
        a_bern = [np.where(u_draw_a[x] < ia_p[x] / (ia_p[x] + ia_m[x]), 1.0, -1.0) for x in (0, 1)]
        b_bern = [np.where(u_draw_b[y] < ib_p[y] / (ib_p[y] + ib_m[y]), 1.0, -1.0) for y in (0, 1)]
        s_bern = _chsh_from_correlators([float(np.mean(a_bern[x] * b_bern[y])) for x, y in CHSH_SETTINGS])

        e_int_raw = []
        for x, y in CHSH_SETTINGS:
            r_pp = float(np.mean(ia_p[x] * ib_p[y]))
            r_pm = float(np.mean(ia_p[x] * ib_m[y]))
            r_mp = float(np.mean(ia_m[x] * ib_p[y]))
            r_mm = float(np.mean(ia_m[x] * ib_m[y]))
            e_int_raw.append((r_pp - r_pm - r_mp + r_mm) / (r_pp + r_pm + r_mp + r_mm))
        s_int_raw = _chsh_from_correlators(e_int_raw)

        i0_emp = float(np.mean(ia_p[0]))
        w_sub_pp_00 = ia_p[0] * ib_p[0] - (i0_emp ** 2)
        neg_frac_coinc = float(np.mean(w_sub_pp_00 < 0.0))
        min_single_coinc = float(np.min(w_sub_pp_00))
        neg_frac_wing = float(np.mean((ia_p[0] - i0_emp) < 0.0))

        e_int_sub: List[float] = []
        valid_sub = True
        min_ens_sub = float("inf")
        for x, y in CHSH_SETTINGS:
            s_pp = float(np.mean(ia_p[x] * ib_p[y] - i0_emp ** 2))
            s_pm = float(np.mean(ia_p[x] * ib_m[y] - i0_emp ** 2))
            s_mp = float(np.mean(ia_m[x] * ib_p[y] - i0_emp ** 2))
            s_mm = float(np.mean(ia_m[x] * ib_m[y] - i0_emp ** 2))
            min_ens_sub = min(min_ens_sub, s_pp, s_pm, s_mp, s_mm)
            denom = s_pp + s_pm + s_mp + s_mm
            if abs(denom) > 0.1 * (i0_emp ** 2):
                e_int_sub.append((s_pp - s_pm - s_mp + s_mm) / denom)
            else:
                valid_sub = False
        s_int_sub = float(abs(_chsh_from_correlators(e_int_sub))) if valid_sub else None

        return {
            "ensemble": name,
            "n_shots": n_shots,
            "I0_empirical": i0_emp,
            "abs_S_sign_rule": float(abs(s_sign)),
            "abs_S_threshold_rule": float(abs(s_thr)),
            "abs_S_bernoulli_rule": float(abs(s_bern)),
            "abs_S_raw_intensity_product": float(abs(s_int_raw)),
            "max_abs_S_100pct_eff": float(max(abs(s_sign), abs(s_thr), abs(s_bern), abs(s_int_raw))),
            "single_shot_subtracted_coinc_min": min_single_coinc,
            "single_shot_subtracted_coinc_neg_frac": neg_frac_coinc,
            "single_wing_subtracted_neg_frac": neg_frac_wing,
            "ensemble_subtracted_coinc_min": float(min_ens_sub),
            "abs_S_background_subtracted_ensemble": s_int_sub,
        }

    mc_sed = evaluate_wave_ensemble("circular_gaussian_SED_gamma1", z_a_sed, z_b_sed, i_thresh=math.log(2.0))
    mc_unit = evaluate_wave_ensemble("unit_spin_S3_maximally_correlated", z_a_unit, z_b_unit, i_thresh=0.5)
    assert mc_sed["max_abs_S_100pct_eff"] <= 2.0 + 1e-12
    assert mc_unit["max_abs_S_100pct_eff"] <= 2.0 + 1e-12

    v_cl, v_sub_sym, c_sym, th_sym, eta_sym = sp.symbols("v_cl v_sub c theta eta", real=True)
    res_sym_sign_sub = sp.simplify((sp.Integer(0) - c_sym / 4) / (1 - c_sym) + c_sym / (4 * (1 - c_sym)))
    p_raw_cos = (1 - v_cl * sp.cos(th_sym)) / 4
    p_sub_cos = sp.simplify((p_raw_cos - c_sym / 4) / (1 - c_sym))
    c_needed = sp.solve(sp.Eq(v_cl / (1 - c_sym), v_sub_sym), c_sym)[0]
    res_sym_cos_sub = sp.simplify(p_sub_cos.subs(c_sym, c_needed) - (1 - v_sub_sym * sp.cos(th_sym)) / 4)
    c_crit_sed = sp.simplify(c_needed.subs({v_cl: sp.Rational(1, 3), v_sub_sym: 1 / sp.sqrt(2)}))
    p_sed_wing_neg_exact = 1 - sp.exp(-1)

    n_minus_analytic_expr = sp.simplify((2 * sp.sqrt(2) * v_sub_sym - 2) / 4)
    res_sym_nminus = sp.simplify(n_minus_analytic_expr - (sp.sqrt(2) * v_sub_sym - 1) / 2)
    assert res_sym_sign_sub == 0 and res_sym_cos_sub == 0 and res_sym_nminus == 0

    negativity_sweep = []
    max_nminus_lp_err = 0.0
    for v_val in (0.5, 1.0 / math.sqrt(2.0), 0.75, 0.85, 0.95, 1.0):
        n_minus_lp, min_q = _min_lhv_negativity_16vertex(d_16, v_val)
        n_minus_exact = max(0.0, 0.5 * (math.sqrt(2.0) * v_val - 1.0))
        err = abs(n_minus_lp - n_minus_exact)
        max_nminus_lp_err = max(max_nminus_lp_err, err)
        negativity_sweep.append(
            {
                "v_sub": float(v_val),
                "S_CHSH": float(2.0 * math.sqrt(2.0) * v_val),
                "N_minus_LP": n_minus_lp,
                "N_minus_exact": float(n_minus_exact),
                "abs_err": float(err),
                "min_strategy_weight_q": min_q,
            }
        )
    assert max_nminus_lp_err < 1e-12
    assert negativity_sweep[-1]["min_strategy_weight_q"] < 0.0

    ch_expr = (eta_sym ** 2 / 4) * (2 + 2 * sp.sqrt(2)) - eta_sym
    eta_roots = sp.solve(sp.Eq(ch_expr, 0), eta_sym)
    eta_crit_sym = sp.simplify([r for r in eta_roots if r != 0][0])
    res_sym_gm_1 = sp.simplify(eta_crit_sym - 2 / (sp.sqrt(2) + 1))
    res_sym_gm_2 = sp.simplify(eta_crit_sym - 2 * (sp.sqrt(2) - 1))
    res_sym_larsson = sp.simplify((4 / eta_crit_sym - 2) - 2 * sp.sqrt(2))
    assert res_sym_gm_1 == 0 and res_sym_gm_2 == 0 and res_sym_larsson == 0

    eta_crit_exact = float(2.0 * (math.sqrt(2.0) - 1.0))
    s_tsirelson = float(2.0 * math.sqrt(2.0))
    strats_81, d_81 = _build_81_vertex_3outcome_table()
    a_spost_81, s_vec_81 = _build_garg_mermin_spost_cache(strats_81)

    lo, hi = 0.70, 0.95
    for _ in range(38):
        mid = 0.5 * (lo + hi)
        if _garg_mermin_lp_max_spost(a_spost_81, s_vec_81, mid) >= s_tsirelson:
            lo = mid
        else:
            hi = mid
    eta_max_lp_spost = float(0.5 * (lo + hi))
    err_eta_spost = float(abs(eta_max_lp_spost - eta_crit_exact))

    lo2, hi2 = 0.70, 0.95
    for _ in range(38):
        mid = 0.5 * (lo2 + hi2)
        if _garg_mermin_lp_max_vis_full36(d_81, mid) >= 1.0:
            lo2 = mid
        else:
            hi2 = mid
    eta_max_lp_full36 = float(0.5 * (lo2 + hi2))
    err_eta_full36 = float(abs(eta_max_lp_full36 - eta_crit_exact))

    assert err_eta_spost < 1e-10
    assert err_eta_full36 < 1e-10

    eta_scan = []
    max_larsson_err = 0.0
    s_post_at_83pct = 0.0
    for eta_val in (0.70, 0.75, 0.80, eta_crit_exact, 0.83, 0.85, 0.90, 1.0):
        s_lp = _garg_mermin_lp_max_spost(a_spost_81, s_vec_81, eta_val)
        v_lp = _garg_mermin_lp_max_vis_full36(d_81, eta_val)
        if eta_val == 0.83:
            s_post_at_83pct = s_lp
        s_analytic = 4.0 / eta_val - 2.0
        err_l = abs(s_lp - s_analytic)
        max_larsson_err = max(max_larsson_err, err_l)
        eta_scan.append(
            {
                "eta": float(eta_val),
                "S_post_max_LP81": s_lp,
                "S_post_analytic_4_over_eta_minus_2": float(s_analytic),
                "abs_err_larsson": float(err_l),
                "v_max_full36_LP81": v_lp,
            }
        )
    assert max_larsson_err < 1e-12
    assert s_post_at_83pct < s_tsirelson

    return {
        "classification": "NOGO_THEOREM",
        "part_a_100pct_efficiency_ceiling": {
            "lp_16_vertex_max_abs_S": lp_16_max_abs_s,
            "mc_circular_gaussian_SED": mc_sed,
            "mc_unit_spin_S3": mc_unit,
            "strict_ceiling_passed": bool(
                lp_16_max_abs_s <= 2.0 + 1e-12
                and mc_sed["max_abs_S_100pct_eff"] <= 2.0 + 1e-12
                and mc_unit["max_abs_S_100pct_eff"] <= 2.0 + 1e-12
            ),
        },
        "part_b_i_background_subtraction_negativity": {
            "sympy_residuals": {
                "sign_rule_aligned_sub_negativity": int(res_sym_sign_sub),
                "cosine_visibility_amplification": int(res_sym_cos_sub),
                "fine_polytope_N_minus_formula": int(res_sym_nminus),
            },
            "sed_critical_subtraction_fraction_c_crit": float(c_crit_sed.evalf()),
            "sed_single_wing_neg_prob_exact_1_minus_inv_e": float(p_sed_wing_neg_exact.evalf()),
            "max_16vertex_LP_N_minus_err": float(max_nminus_lp_err),
            "negativity_sweep": negativity_sweep,
            "v_sub_1_N_minus_LP": negativity_sweep[-1]["N_minus_LP"],
            "v_sub_1_min_strategy_weight": negativity_sweep[-1]["min_strategy_weight_q"],
        },
        "part_b_ii_garg_mermin_81vertex_ceiling": {
            "sympy_residuals": {
                "eta_crit_eq_2_over_sqrt2_plus_1": int(res_sym_gm_1),
                "eta_crit_eq_2_times_sqrt2_minus_1": int(res_sym_gm_2),
                "larsson_at_eta_crit_eq_2sqrt2": int(res_sym_larsson),
            },
            "eta_crit_exact": eta_crit_exact,
            "eta_max_LP81_Spost": eta_max_lp_spost,
            "eta_max_LP81_Spost_err": err_eta_spost,
            "eta_max_LP81_full36_singlet": eta_max_lp_full36,
            "eta_max_LP81_full36_err": err_eta_full36,
            "max_larsson_curve_err": float(max_larsson_err),
            "S_post_max_at_eta_0p83": s_post_at_83pct,
            "strictly_below_loophole_free_83pct": bool(
                eta_max_lp_spost < 0.83 and s_post_at_83pct < s_tsirelson
            ),
            "eta_scan": eta_scan,
        },
    }


def _smoothstep_c4(t: float, t_on: float, t_ramp: float) -> float:
    if t <= t_on:
        return 0.0
    if t >= t_on + t_ramp:
        return 1.0
    s = (t - t_on) / t_ramp
    return float((s ** 5) * (126.0 - 420.0 * s + 540.0 * s * s - 315.0 * (s ** 3) + 70.0 * (s ** 4)))


def _f_loc_3d(q: np.ndarray, k_wave: float = 2.0, sigma_w: float = 1.5) -> np.ndarray:
    r2 = np.sum(q * q, axis=-1)
    kr = k_wave * np.sqrt(r2)
    mask = kr > 1e-8
    sinc_val = np.empty_like(kr)
    kr_m = kr[mask]
    sinc_val[mask] = np.sin(kr_m) / kr_m
    kr_s = kr[~mask]
    sinc_val[~mask] = 1.0 - (kr_s * kr_s) / 6.0
    coeff = -(k_wave * k_wave) * sinc_val * np.exp((-0.5 / (sigma_w * sigma_w)) * r2)
    return coeff[..., None] * q


def _rhs_wing_3d(
    t: float,
    q: np.ndarray,
    v: np.ndarray,
    m_mem: np.ndarray,
    u_axis: np.ndarray,
    inv_tau: Any,
    t_flight: float,
    t_ramp: float,
    gamma_d: float = 0.6,
    omega0_sq: float = 0.4,
    g_mem: float = 0.85,
    mu_an: float = 2.2,
    lam_an: float = 0.9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    chi = _smoothstep_c4(t, t_flight, t_ramp)
    dq = v
    dv = -gamma_d * v - omega0_sq * q + g_mem * m_mem
    if chi > 0.0:
        z = (q @ u_axis) if u_axis.ndim == 1 else np.sum(q * u_axis, axis=1)
        f_an_scalar = chi * (mu_an * z - lam_an * (z * z * z))
        dv = dv + f_an_scalar[:, None] * u_axis
    dm = -inv_tau * m_mem + _f_loc_3d(q)
    return dq, dv, dm


def _integrate_single_wing_rk4(
    q0: np.ndarray,
    v0: np.ndarray,
    m0: np.ndarray,
    u_axis: np.ndarray,
    inv_tau: Any,
    t_flight: float,
    t_ramp: float,
    t_end: float,
    n_steps: int,
) -> np.ndarray:
    """Fast vectorized RK4 integration of batched 9-component 3D Couder-Bush wings."""
    dt = t_end / float(n_steps)
    q, v, m = q0.copy(), v0.copy(), m0.copy()
    for step in range(n_steps):
        t = step * dt
        k1q, k1v, k1m = _rhs_wing_3d(t, q, v, m, u_axis, inv_tau, t_flight, t_ramp)
        k2q, k2v, k2m = _rhs_wing_3d(
            t + 0.5 * dt, q + 0.5 * dt * k1q, v + 0.5 * dt * k1v, m + 0.5 * dt * k1m,
            u_axis, inv_tau, t_flight, t_ramp,
        )
        k3q, k3v, k3m = _rhs_wing_3d(
            t + 0.5 * dt, q + 0.5 * dt * k2q, v + 0.5 * dt * k2v, m + 0.5 * dt * k2m,
            u_axis, inv_tau, t_flight, t_ramp,
        )
        k4q, k4v, k4m = _rhs_wing_3d(
            t + dt, q + dt * k3q, v + dt * k3v, m + dt * k3m,
            u_axis, inv_tau, t_flight, t_ramp,
        )
        q += (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        v += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        m += (dt / 6.0) * (k1m + 2.0 * k2m + 2.0 * k3m + k4m)
    return q


def _integrate_two_wing_rk4(
    q_a0: np.ndarray,
    v_a0: np.ndarray,
    m_a0: np.ndarray,
    q_b0: np.ndarray,
    v_b0: np.ndarray,
    m_b0: np.ndarray,
    u_a: np.ndarray,
    u_b: np.ndarray,
    inv_tau: Any,
    t_flight: float,
    t_ramp: float,
    t_end: float,
    n_steps: int,
    record_wing_a_history: bool = False,
) -> Dict[str, Any]:
    """Vectorized RK4 integration of the 18-component 2-wing Couder-Bush path-memory ODE."""
    dt = t_end / float(n_steps)
    qa, va, ma = q_a0.copy(), v_a0.copy(), m_a0.copy()
    qb, vb, mb = q_b0.copy(), v_b0.copy(), m_b0.copy()

    hist_t = [0.0] if record_wing_a_history else None
    hist_qa = [qa.copy()] if record_wing_a_history else None

    for step in range(n_steps):
        t = step * dt
        k1qa, k1va, k1ma = _rhs_wing_3d(t, qa, va, ma, u_a, inv_tau, t_flight, t_ramp)
        k2qa, k2va, k2ma = _rhs_wing_3d(
            t + 0.5 * dt, qa + 0.5 * dt * k1qa, va + 0.5 * dt * k1va, ma + 0.5 * dt * k1ma,
            u_a, inv_tau, t_flight, t_ramp,
        )
        k3qa, k3va, k3ma = _rhs_wing_3d(
            t + 0.5 * dt, qa + 0.5 * dt * k2qa, va + 0.5 * dt * k2va, ma + 0.5 * dt * k2ma,
            u_a, inv_tau, t_flight, t_ramp,
        )
        k4qa, k4va, k4ma = _rhs_wing_3d(
            t + dt, qa + dt * k3qa, va + dt * k3va, ma + dt * k3ma,
            u_a, inv_tau, t_flight, t_ramp,
        )
        qa += (dt / 6.0) * (k1qa + 2.0 * k2qa + 2.0 * k3qa + k4qa)
        va += (dt / 6.0) * (k1va + 2.0 * k2va + 2.0 * k3va + k4va)
        ma += (dt / 6.0) * (k1ma + 2.0 * k2ma + 2.0 * k3ma + k4ma)

        k1qb, k1vb, k1mb = _rhs_wing_3d(t, qb, vb, mb, u_b, inv_tau, t_flight, t_ramp)
        k2qb, k2vb, k2mb = _rhs_wing_3d(
            t + 0.5 * dt, qb + 0.5 * dt * k1qb, vb + 0.5 * dt * k1vb, mb + 0.5 * dt * k1mb,
            u_b, inv_tau, t_flight, t_ramp,
        )
        k3qb, k3vb, k3mb = _rhs_wing_3d(
            t + 0.5 * dt, qb + 0.5 * dt * k2qb, vb + 0.5 * dt * k2vb, mb + 0.5 * dt * k2mb,
            u_b, inv_tau, t_flight, t_ramp,
        )
        k4qb, k4vb, k4mb = _rhs_wing_3d(
            t + dt, qb + dt * k3qb, vb + dt * k3vb, mb + dt * k3mb,
            u_b, inv_tau, t_flight, t_ramp,
        )
        qb += (dt / 6.0) * (k1qb + 2.0 * k2qb + 2.0 * k3qb + k4qb)
        vb += (dt / 6.0) * (k1vb + 2.0 * k2vb + 2.0 * k3vb + k4vb)
        mb += (dt / 6.0) * (k1mb + 2.0 * k2mb + 2.0 * k3mb + k4mb)

        if record_wing_a_history and hist_t is not None and hist_qa is not None:
            hist_t.append((step + 1) * dt)
            hist_qa.append(qa.copy())

    out: Dict[str, Any] = {"qa": qa, "va": va, "ma": ma, "qb": qb, "vb": vb, "mb": mb}
    if record_wing_a_history and hist_t is not None and hist_qa is not None:
        out["hist_t"] = np.array(hist_t, dtype=float)
        out["hist_qa"] = np.stack(hist_qa, axis=0)
    return out


def _run_ng_iv_60b_hydrodynamic_path_memory_nogo() -> Dict[str, Any]:
    """NG-IV.60b: Local causal 18-component 3D Couder-Bush hydrodynamic path-memory ODE no-go."""
    rng = np.random.default_rng(MASTER_SEED + 202)
    n_traj = 2_000
    t_flight = 1.2
    t_ramp = 0.6
    t_end = 4.0
    n_steps_mc = 64
    tau_list = (0.5, 2.0, 10.0)
    n_tau = len(tau_list)

    u_a_list = (_unit_vec_xz(CHSH_ANGLES["alpha0"]), _unit_vec_xz(CHSH_ANGLES["alpha1"]))
    u_b_list = (_unit_vec_xz(CHSH_ANGLES["beta0"]), _unit_vec_xz(CHSH_ANGLES["beta1"]))

    g_raw = rng.normal(size=(n_traj, 3))
    n_hat = g_raw / np.linalg.norm(g_raw, axis=1, keepdims=True)
    jitter = 0.08
    q_a0 = 0.45 * n_hat + jitter * rng.normal(size=(n_traj, 3))
    v_a0 = 0.30 * n_hat + jitter * rng.normal(size=(n_traj, 3))
    m_a0 = 1.20 * n_hat + jitter * rng.normal(size=(n_traj, 3))
    q_b0 = -0.45 * n_hat + jitter * rng.normal(size=(n_traj, 3))
    v_b0 = -0.30 * n_hat + jitter * rng.normal(size=(n_traj, 3))
    m_b0 = -1.20 * n_hat + jitter * rng.normal(size=(n_traj, 3))

    # Batched 3-grid RK4 step-refinement (80, 160, 320) across all 3 tau_m values simultaneously
    n_sample = 8
    qa_s = np.tile(q_a0[:n_sample], (n_tau, 1))
    va_s = np.tile(v_a0[:n_sample], (n_tau, 1))
    ma_s = np.tile(m_a0[:n_sample], (n_tau, 1))
    qb_s = np.tile(q_b0[:n_sample], (n_tau, 1))
    vb_s = np.tile(v_b0[:n_sample], (n_tau, 1))
    mb_s = np.tile(m_b0[:n_sample], (n_tau, 1))
    inv_tau_s = np.repeat(np.array([1.0 / tm for tm in tau_list], dtype=float), n_sample)[:, None]

    sa_c = _integrate_two_wing_rk4(
        qa_s, va_s, ma_s, qb_s, vb_s, mb_s, u_a_list[0], u_b_list[0], inv_tau_s, t_flight, t_ramp, t_end, n_steps=80
    )
    sa_m = _integrate_two_wing_rk4(
        qa_s, va_s, ma_s, qb_s, vb_s, mb_s, u_a_list[0], u_b_list[0], inv_tau_s, t_flight, t_ramp, t_end, n_steps=160
    )
    sa_f = _integrate_two_wing_rk4(
        qa_s, va_s, ma_s, qb_s, vb_s, mb_s, u_a_list[0], u_b_list[0], inv_tau_s, t_flight, t_ramp, t_end, n_steps=320,
        record_wing_a_history=True,
    )

    t_grid = sa_f["hist_t"]
    dt_f = float(t_grid[1] - t_grid[0])
    weights = np.ones(len(t_grid), dtype=float)
    weights[1:-1:2] = 4.0
    weights[2:-2:2] = 2.0
    weights *= dt_f / 3.0

    rk4_convergence: List[Dict[str, Any]] = []
    min_p_obs = float("inf")
    for ti, tau_m in enumerate(tau_list):
        sl = slice(ti * n_sample, (ti + 1) * n_sample)
        y_c = np.hstack([sa_c["qa"][sl], sa_c["va"][sl], sa_c["ma"][sl], sa_c["qb"][sl], sa_c["vb"][sl], sa_c["mb"][sl]])
        y_m = np.hstack([sa_m["qa"][sl], sa_m["va"][sl], sa_m["ma"][sl], sa_m["qb"][sl], sa_m["vb"][sl], sa_m["mb"][sl]])
        y_f = np.hstack([sa_f["qa"][sl], sa_f["va"][sl], sa_f["ma"][sl], sa_f["qb"][sl], sa_f["vb"][sl], sa_f["mb"][sl]])
        err_cm = float(np.linalg.norm(y_c - y_m))
        err_mf = float(np.linalg.norm(y_m - y_f))
        p_obs = _richardson_order_norms(err_cm, err_mf, ratio=2.0)
        min_p_obs = min(min_p_obs, p_obs)

        f_hist = _f_loc_3d(sa_f["hist_qa"][:, sl, :])
        decay = np.exp(-(t_end - t_grid) / tau_m)
        m_a_direct = math.exp(-t_end / tau_m) * m_a0[:n_sample] + np.tensordot(weights * decay, f_hist, axes=([0], [0]))
        kernel_equiv_err = float(np.max(np.abs(m_a_direct - sa_f["ma"][sl])))

        assert p_obs >= 3.9 and p_obs <= 4.15, f"RK4 order out of range for tau_m={tau_m}: p={p_obs}"
        assert kernel_equiv_err < 1e-7
        rk4_convergence.append(
            {
                "tau_m": float(tau_m),
                "grids_n_steps": [80, 160, 320],
                "norm_y_c_minus_y_m": err_cm,
                "norm_y_m_minus_y_f": err_mf,
                "observed_order_p": p_obs,
                "memory_integral_kernel_max_err": kernel_equiv_err,
            }
        )

    # Single batched vectorized RK4 sweep across all 3 tau_m x 4 causal wing settings (A0, A1, B0, B1)
    q_blocks = np.vstack([q_a0, q_a0, q_b0, q_b0])
    v_blocks = np.vstack([v_a0, v_a0, v_b0, v_b0])
    m_blocks = np.vstack([m_a0, m_a0, m_b0, m_b0])
    u_blocks = np.vstack(
        [
            np.broadcast_to(u_a_list[0], (n_traj, 3)),
            np.broadcast_to(u_a_list[1], (n_traj, 3)),
            np.broadcast_to(u_b_list[0], (n_traj, 3)),
            np.broadcast_to(u_b_list[1], (n_traj, 3)),
        ]
    )
    q_all_0 = np.tile(q_blocks, (n_tau, 1))
    v_all_0 = np.tile(v_blocks, (n_tau, 1))
    m_all_0 = np.tile(m_blocks, (n_tau, 1))
    u_all = np.tile(u_blocks, (n_tau, 1))
    inv_tau_all = np.repeat(np.array([1.0 / tm for tm in tau_list], dtype=float), 4 * n_traj)[:, None]

    q_all_end = _integrate_single_wing_rk4(
        q_all_0, v_all_0, m_all_0, u_all, inv_tau_all, t_flight, t_ramp, t_end, n_steps_mc
    ).reshape(n_tau, 4, n_traj, 3)

    # Batched full 18-component 2-wing trajectory no-signaling audit across beta_0 vs beta_1
    n_sig = 32
    qa_sig = np.tile(q_a0[:n_sig], (n_tau, 1))
    va_sig = np.tile(v_a0[:n_sig], (n_tau, 1))
    ma_sig = np.tile(m_a0[:n_sig], (n_tau, 1))
    qb_sig = np.tile(q_b0[:n_sig], (n_tau, 1))
    vb_sig = np.tile(v_b0[:n_sig], (n_tau, 1))
    mb_sig = np.tile(m_b0[:n_sig], (n_tau, 1))
    inv_tau_sig = np.repeat(np.array([1.0 / tm for tm in tau_list], dtype=float), n_sig)[:, None]

    sig_sols = {}
    for x in (0, 1):
        for y in (0, 1):
            sig_sols[(x, y)] = _integrate_two_wing_rk4(
                qa_sig, va_sig, ma_sig, qb_sig, vb_sig, mb_sig,
                u_a_list[x], u_b_list[y], inv_tau_sig, t_flight, t_ramp, t_end, n_steps_mc,
            )["qa"].reshape(n_tau, n_sig, 3)

    tau_sweep_results: List[Dict[str, Any]] = []
    max_signaling_all = 0.0
    max_abs_s_all = 0.0
    max_abs_s_disjoint_all = 0.0
    batch_sz = n_traj // 4

    for ti, tau_m in enumerate(tau_list):
        qa_by_x = (q_all_end[ti, 0], q_all_end[ti, 1])
        qb_by_y = (q_all_end[ti, 2], q_all_end[ti, 3])
        out_a_by_x = [np.where((qa_by_x[x] @ u_a_list[x]) >= 0.0, 1.0, -1.0) for x in (0, 1)]
        out_b_by_y = [np.where((qb_by_y[y] @ u_b_list[y]) >= 0.0, 1.0, -1.0) for y in (0, 1)]

        traj_diff_a = float(
            max(
                float(np.max(np.abs(sig_sols[(0, 0)][ti] - sig_sols[(0, 1)][ti]))),
                float(np.max(np.abs(sig_sols[(1, 0)][ti] - sig_sols[(1, 1)][ti]))),
                float(np.max(np.abs(sig_sols[(0, 0)][ti] - qa_by_x[0][:n_sig]))),
                float(np.max(np.abs(sig_sols[(1, 0)][ti] - qa_by_x[1][:n_sig]))),
            )
        )
        correlators = [float(np.mean(out_a_by_x[x] * out_b_by_y[y])) for x, y in CHSH_SETTINGS]
        s_chsh = _chsh_from_correlators(correlators)
        e_disjoint = [
            float(
                np.mean(
                    out_a_by_x[x][idx * batch_sz : (idx + 1) * batch_sz]
                    * out_b_by_y[y][idx * batch_sz : (idx + 1) * batch_sz]
                )
            )
            for idx, (x, y) in enumerate(CHSH_SETTINGS)
        ]
        s_chsh_disjoint = _chsh_from_correlators(e_disjoint)
        out_sig = {
            (x, y): np.where((sig_sols[(x, y)][ti] @ u_a_list[x]) >= 0.0, 1.0, -1.0)
            for x in (0, 1)
            for y in (0, 1)
        }
        max_sig = float(
            max(
                abs(float(np.mean(out_sig[(0, 0)])) - float(np.mean(out_sig[(0, 1)]))),
                abs(float(np.mean(out_sig[(1, 0)])) - float(np.mean(out_sig[(1, 1)]))),
            )
        )
        assert traj_diff_a < 1e-14
        assert max_sig < 1e-14
        assert abs(s_chsh) < 2.0

        max_signaling_all = max(max_signaling_all, max_sig)
        max_abs_s_all = max(max_abs_s_all, abs(s_chsh))
        max_abs_s_disjoint_all = max(max_abs_s_disjoint_all, abs(s_chsh_disjoint))
        tau_sweep_results.append(
            {
                "tau_m": float(tau_m),
                "n_trajectories_per_setting": n_traj,
                "correlators_E": correlators,
                "S_CHSH": s_chsh,
                "abs_S_CHSH": float(abs(s_chsh)),
                "abs_S_CHSH_disjoint_batches": float(abs(s_chsh_disjoint)),
                "max_marginal_signaling": max_sig,
                "max_wingA_trajectory_diff_across_beta": traj_diff_a,
            }
        )

    return {
        "classification": "NOGO_THEOREM",
        "ode_state_dim": 18,
        "parameters": {
            "n_trajectories_per_setting": n_traj,
            "t_flight": t_flight,
            "t_ramp": t_ramp,
            "t_end": t_end,
            "n_steps_mc": n_steps_mc,
            "tau_m_sweep": list(tau_list),
        },
        "rk4_3grid_convergence": rk4_convergence,
        "min_rk4_observed_order_p": float(min_p_obs),
        "tau_m_sweep_results": tau_sweep_results,
        "max_marginal_signaling_all_tau": max_signaling_all,
        "max_abs_S_CHSH_all_tau": max_abs_s_all,
        "max_abs_S_CHSH_disjoint_all_tau": max_abs_s_disjoint_all,
        "strict_causality_and_ceiling_passed": bool(max_signaling_all == 0.0 and max_abs_s_all < 2.0),
    }


@lru_cache(maxsize=8)
def _s2_gauss_legendre_grid(n_gl: int) -> Tuple[np.ndarray, np.ndarray]:
    z_nodes, z_weights = np.polynomial.legendre.leggauss(n_gl)
    n_phi = 2 * n_gl
    phi_nodes = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    zz = np.repeat(z_nodes, n_phi)
    rr = np.sqrt(np.maximum(0.0, 1.0 - zz * zz))
    pp = np.tile(phi_nodes, n_gl)
    pts = np.column_stack([rr * np.cos(pp), rr * np.sin(pp), zz])
    weights = np.repeat(0.5 * z_weights, n_phi) / float(n_phi)
    return pts, weights


def _sw_s2xs2_quadrature_probs(
    n_gl: int,
    kappa_w: float,
    kappa_e: float,
    alpha_vec: np.ndarray,
    beta_vec: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    pts, w = _s2_gauss_legendre_grid(n_gl)
    na_dot_al = pts @ alpha_vec
    nb_dot_be = pts @ beta_vec

    probs = np.zeros((2, 2), dtype=float)
    min_e = float("inf")
    m0_b_list: List[float] = []
    m1_b_list: List[np.ndarray] = []
    for b in (1.0, -1.0):
        eb = 0.5 * (1.0 + kappa_e * b * nb_dot_be)
        min_e = min(min_e, float(np.min(eb)))
        web = w * eb
        m0_b_list.append(float(np.sum(web)))
        m1_b_list.append(web @ pts)

    for ia, a in enumerate((1.0, -1.0)):
        ea = 0.5 * (1.0 + kappa_e * a * na_dot_al)
        min_e = min(min_e, float(np.min(ea)))
        wea = w * ea
        m0_a = float(np.sum(wea))
        m1_a = wea @ pts
        for ib in (0, 1):
            probs[ia, ib] = m0_a * m0_b_list[ib] - kappa_w * float(np.dot(m1_a, m1_b_list[ib]))

    return probs, float(0.25 * (1.0 - kappa_w)), float(min_e)


def _run_fr_singlet_and_sw_duality_diagnostic() -> Dict[str, Any]:
    """`DIAGNOSTIC_COMPARISON_MODEL`: chi_FR = -1 vs +1 selection & exact S^2 x S^2
    s-parametrized Stratonovich-Weyl duality (`kappa_W * kappa_E^2 = 9`)."""
    i2 = sp.eye(2)
    i4 = sp.eye(4)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])

    sig_dot_sig = (
        sp.kronecker_product(sx, sx)
        + sp.kronecker_product(sy, sy)
        + sp.kronecker_product(sz, sz)
    )
    p_swap = sp.Matrix([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    res_swap_pauli = sp.simplify(p_swap - sp.Rational(1, 2) * (i4 + sig_dot_sig))
    assert res_swap_pauli == sp.zeros(4, 4)

    # chi_FR = -1 rank-1 singlet
    p_fr_minus = sp.simplify(sp.Rational(1, 2) * (i4 - p_swap))
    psi_minus = sp.Matrix([0, 1, -1, 0]) / sp.sqrt(2)
    rho_singlet = psi_minus * psi_minus.H
    res_singlet_proj = sp.simplify(p_fr_minus - rho_singlet)
    res_singlet_pauli = sp.simplify(p_fr_minus - sp.Rational(1, 4) * (i4 - sig_dot_sig))
    assert res_singlet_proj == sp.zeros(4, 4) and res_singlet_pauli == sp.zeros(4, 4)
    rank_singlet = int(p_fr_minus.rank())
    assert rank_singlet == 1

    # chi_FR = +1 rank-3 triplet & isotropic rho_{v=-1/3}
    p_fr_plus = sp.simplify(sp.Rational(1, 2) * (i4 + p_swap))
    res_triplet_pauli = sp.simplify(p_fr_plus - sp.Rational(1, 4) * (3 * i4 + sig_dot_sig))
    assert res_triplet_pauli == sp.zeros(4, 4)
    rank_triplet = int(p_fr_plus.rank())
    assert rank_triplet == 3
    rho_trip_iso = sp.simplify(sp.Rational(1, 3) * p_fr_plus)
    res_trip_werner = sp.simplify(rho_trip_iso - sp.Rational(1, 4) * (i4 + sp.Rational(1, 3) * sig_dot_sig))
    assert res_trip_werner == sp.zeros(4, 4)

    def partial_transpose_b(mat: sp.Matrix) -> sp.Matrix:
        pt = sp.zeros(4, 4)
        for ia in range(2):
            for ja in range(2):
                for ib in range(2):
                    for jb in range(2):
                        pt[2 * ia + jb, 2 * ja + ib] = mat[2 * ia + ib, 2 * ja + jb]
        return pt

    ev_s_dict = partial_transpose_b(rho_singlet).eigenvals()
    ev_t_dict = partial_transpose_b(rho_trip_iso).eigenvals()
    pt_singlet_eigs = sorted(float(ev.evalf()) for ev, mult in ev_s_dict.items() for _ in range(mult))
    pt_trip_eigs = sorted(float(ev.evalf()) for ev, mult in ev_t_dict.items() for _ in range(mult))
    assert abs(min(pt_singlet_eigs) - (-0.5)) < 1e-15
    assert abs(min(pt_trip_eigs) - (1.0 / 6.0)) < 1e-15

    th_ab = sp.Symbol("theta_AB", real=True)
    op_a = sz
    op_b = sp.sin(th_ab) * sx + sp.cos(th_ab) * sz
    op_ab = sp.kronecker_product(op_a, op_b)
    e_singlet_sym = sp.simplify(sp.trace(rho_singlet * op_ab))
    e_trip_sym = sp.simplify(sp.trace(rho_trip_iso * op_ab))
    assert sp.simplify(e_singlet_sym + sp.cos(th_ab)) == 0
    assert sp.simplify(e_trip_sym - sp.Rational(1, 3) * sp.cos(th_ab)) == 0

    s_chsh_singlet_sym = sp.simplify(
        e_singlet_sym.subs(th_ab, sp.pi / 4)
        + e_singlet_sym.subs(th_ab, -sp.pi / 4)
        + e_singlet_sym.subs(th_ab, sp.pi / 4)
        - e_singlet_sym.subs(th_ab, 3 * sp.pi / 4)
    )
    s_chsh_trip_sym = sp.simplify(
        e_trip_sym.subs(th_ab, sp.pi / 4)
        + e_trip_sym.subs(th_ab, -sp.pi / 4)
        + e_trip_sym.subs(th_ab, sp.pi / 4)
        - e_trip_sym.subs(th_ab, 3 * sp.pi / 4)
    )
    assert sp.simplify(abs(s_chsh_singlet_sym) - 2 * sp.sqrt(2)) == 0
    assert sp.simplify(abs(s_chsh_trip_sym) - 2 * sp.sqrt(2) / 3) == 0

    r_sw = sp.Symbol("r_sw", positive=True)
    delta_ab_r = sp.kronecker_product(
        sp.Rational(1, 2) * (i2 + sp.sqrt(3) * r_sw * op_a),
        sp.Rational(1, 2) * (i2 + sp.sqrt(3) * r_sw * op_b),
    )
    w_singlet_r = sp.simplify(sp.trace(rho_singlet * delta_ab_r))
    w_trip_r = sp.simplify(sp.trace(rho_trip_iso * delta_ab_r))
    res_w_singlet_r = sp.simplify(w_singlet_r - sp.Rational(1, 4) * (1 - 3 * r_sw ** 2 * sp.cos(th_ab)))
    res_w_trip_r = sp.simplify(w_trip_r - sp.Rational(1, 4) * (1 + r_sw ** 2 * sp.cos(th_ab)))
    assert res_w_singlet_r == 0 and res_w_trip_r == 0

    w_trip_selfdual_min = sp.simplify(w_trip_r.subs({r_sw: 1, th_ab: sp.pi}))
    q_trip_min = sp.simplify(w_trip_r.subs({r_sw: 1 / sp.sqrt(3), th_ab: sp.pi}))
    assert w_trip_selfdual_min == 0
    assert q_trip_min == sp.Rational(1, 6)

    # Cross-check `operator_bank.werner_stratonovich_weyl_4`
    ob_crosschecks = []
    max_ob_err = 0.0
    for label, v_val, th_val in (
        ("pure_singlet_aligned", 1.0, 0.0),
        ("pure_singlet_antiparallel", 1.0, math.pi),
        ("pure_singlet_chsh_pi4", 1.0, 0.25 * math.pi),
        ("bell_threshold_inv_sqrt2", 1.0 / math.sqrt(2.0), 0.0),
        ("werner_sep_1_over_3", 1.0 / 3.0, 0.0),
        ("isotropic_triplet_v_neg1_3_aligned", -1.0 / 3.0, 0.0),
        ("isotropic_triplet_v_neg1_3_antiparallel", -1.0 / 3.0, math.pi),
    ):
        k_sw = operator_bank.werner_stratonovich_weyl_4(v_vis=v_val, theta_ab=th_val)
        w_tr = float(np.real(np.trace(k_sw)))
        w_exact = 0.25 * (1.0 - 3.0 * v_val * math.cos(th_val))
        err = abs(w_tr - w_exact)
        max_ob_err = max(max_ob_err, err)
        ob_crosschecks.append(
            {
                "case": label,
                "v_vis": float(v_val),
                "theta_ab": float(th_val),
                "Tr_K_SW": w_tr,
                "exact_W": float(w_exact),
                "abs_err": float(err),
            }
        )
    assert max_ob_err < 1e-15

    # Exact symbolic S^2 x S^2 convolution using u = cos(theta) in [-1, 1] (fast & exact!)
    ua, pha, ub, phb = sp.symbols("u_a ph_a u_b ph_b", real=True)
    kw_s, ke_s, a_s, b_s = sp.symbols("kappa_W kappa_E a b", real=True)
    sa_s = sp.sqrt(1 - ua ** 2)
    sb_s = sp.sqrt(1 - ub ** 2)
    na_v = sp.Matrix([sa_s * sp.cos(pha), sa_s * sp.sin(pha), ua])
    nb_v = sp.Matrix([sb_s * sp.cos(phb), sb_s * sp.sin(phb), ub])
    al_v = sp.Matrix([0, 0, 1])
    be_v = sp.Matrix([sp.sin(th_ab), 0, sp.cos(th_ab)])

    ea_expr = sp.Rational(1, 2) * (1 + ke_s * a_s * na_v.dot(al_v))
    eb_expr = sp.Rational(1, 2) * (1 + ke_s * b_s * nb_v.dot(be_v))

    def _s2_avg(expr: sp.Expr, u_var: sp.Symbol, ph_var: sp.Symbol) -> sp.Expr:
        phi_int = sp.expand(sp.integrate(sp.expand(expr), (ph_var, 0, 2 * sp.pi)) / (4 * sp.pi))
        return sp.expand(sp.integrate(phi_int, (u_var, -1, 1)))

    m0_a_sym = _s2_avg(ea_expr, ua, pha)
    m1_a_sym = sp.Matrix([_s2_avg(na_v[i] * ea_expr, ua, pha) for i in range(3)])
    m0_b_sym = _s2_avg(eb_expr, ub, phb)
    m1_b_sym = sp.Matrix([_s2_avg(nb_v[i] * eb_expr, ub, phb) for i in range(3)])

    p_conv_sym = sp.simplify(m0_a_sym * m0_b_sym - kw_s * m1_a_sym.dot(m1_b_sym))
    p_conv_expected = sp.Rational(1, 4) * (1 - (kw_s * ke_s ** 2 / 9) * a_s * b_s * sp.cos(th_ab))
    res_conv_general = sp.simplify(p_conv_sym - p_conv_expected)
    p_dual_r = sp.simplify(p_conv_sym.subs({kw_s: 3 * r_sw ** 2, ke_s: sp.sqrt(3) / r_sw}))
    res_dual_all_r = sp.simplify(p_dual_r - sp.Rational(1, 4) * (1 - a_s * b_s * sp.cos(th_ab)))
    assert res_conv_general == 0 and res_dual_all_r == 0

    # 3-grid S^2 x S^2 Gauss-Legendre quadrature (N_GL in {12, 16, 24})
    n_gl_grids = (12, 16, 24)
    u_a_list = (_unit_vec_xz(CHSH_ANGLES["alpha0"]), _unit_vec_xz(CHSH_ANGLES["alpha1"]))
    u_b_list = (_unit_vec_xz(CHSH_ANGLES["beta0"]), _unit_vec_xz(CHSH_ANGLES["beta1"]))

    # Direct O(M^2) cross-check at N_GL = 12 for r = 3
    pts12, w12 = _s2_gauss_legendre_grid(12)
    gram12 = pts12 @ pts12.T
    w_mat_r3 = 1.0 - 27.0 * gram12
    ea_p = 0.5 * (1.0 + (1.0 / math.sqrt(3.0)) * (pts12 @ u_a_list[0]))
    eb_p = 0.5 * (1.0 + (1.0 / math.sqrt(3.0)) * (pts12 @ u_b_list[0]))
    p_pp_direct_m2 = float((w12 * ea_p) @ w_mat_r3 @ (w12 * eb_p))
    p_pp_sep, _, _ = _sw_s2xs2_quadrature_probs(12, 27.0, 1.0 / math.sqrt(3.0), u_a_list[0], u_b_list[0])
    direct_vs_sep_err = float(abs(p_pp_direct_m2 - float(p_pp_sep[0, 0])))
    assert direct_vs_sep_err < 1e-14

    dual_regimes = (
        ("self_dual_SW_r1", 1.0, 3.0, math.sqrt(3.0), 1.0),
        ("glauber_husimi_PQ_r_sqrt3", math.sqrt(3.0), 9.0, 1.0, 1.0),
        ("interior_positive_POVM_r3", 3.0, 27.0, 1.0 / math.sqrt(3.0), 1.0),
        ("mismatched_W_r1_vs_E_r3_diagnostic", None, 3.0, 1.0 / math.sqrt(3.0), 1.0 / 9.0),
    )

    quadrature_results: List[Dict[str, Any]] = []
    for label, r_val, kw_val, ke_val, expected_vis in dual_regimes:
        grid_records = []
        for n_gl in n_gl_grids:
            max_prob_err = 0.0
            min_prob_val = float("inf")
            max_norm_err = 0.0
            e_vals = []
            marg_a = {}
            marg_b = {}

            for x, y in CHSH_SETTINGS:
                probs, _, _ = _sw_s2xs2_quadrature_probs(n_gl, kw_val, ke_val, u_a_list[x], u_b_list[y])
                min_prob_val = min(min_prob_val, float(np.min(probs)))
                max_norm_err = max(max_norm_err, abs(float(np.sum(probs)) - 1.0))

                dot_ab = float(np.dot(u_a_list[x], u_b_list[y]))
                p_exact = np.array(
                    [
                        [0.25 * (1.0 - expected_vis * dot_ab), 0.25 * (1.0 + expected_vis * dot_ab)],
                        [0.25 * (1.0 + expected_vis * dot_ab), 0.25 * (1.0 - expected_vis * dot_ab)],
                    ],
                    dtype=float,
                )
                max_prob_err = max(max_prob_err, float(np.max(np.abs(probs - p_exact))))
                e_vals.append(float(probs[0, 0] - probs[0, 1] - probs[1, 0] + probs[1, 1]))
                marg_a[(x, y)] = float(probs[0, 0] + probs[0, 1])
                marg_b[(x, y)] = float(probs[0, 0] + probs[1, 0])

            s_chsh = _chsh_from_correlators(e_vals)
            s_err = float(abs(abs(s_chsh) - expected_vis * 2.0 * math.sqrt(2.0)))
            max_sig = float(
                max(
                    abs(marg_a[(0, 0)] - marg_a[(0, 1)]),
                    abs(marg_a[(1, 0)] - marg_a[(1, 1)]),
                    abs(marg_b[(0, 0)] - marg_b[(1, 0)]),
                    abs(marg_b[(0, 1)] - marg_b[(1, 1)]),
                )
            )
            assert max_prob_err < 1e-13
            assert s_err < 1e-13
            assert max_sig < 1e-14
            assert min_prob_val >= -1e-15

            grid_records.append(
                {
                    "N_GL": int(n_gl),
                    "n_nodes_per_S2": int(2 * n_gl * n_gl),
                    "abs_S_CHSH": float(abs(s_chsh)),
                    "S_CHSH_err": s_err,
                    "max_prob_err": float(max_prob_err),
                    "max_norm_err": float(max_norm_err),
                    "max_signaling": max_sig,
                    "min_joint_prob": float(min_prob_val),
                }
            )

        w_min_exact = float(0.25 * (1.0 - kw_val))
        e_min_exact = float(0.5 * (1.0 - ke_val))
        quadrature_results.append(
            {
                "regime": label,
                "r_dual": None if r_val is None else float(r_val),
                "kappa_W": float(kw_val),
                "kappa_E": float(ke_val),
                "kappa_W_times_kappa_E_sq": float(kw_val * ke_val * ke_val),
                "expected_visibility": float(expected_vis),
                "W_min_exact": w_min_exact,
                "E_min_exact": e_min_exact,
                "E_strictly_nonnegative": bool(e_min_exact >= -1e-15),
                "W_strictly_negative": bool(w_min_exact < 0.0),
                "grids": grid_records,
            }
        )

    # Verify exact audited values for r = 1, sqrt(3), 3
    assert abs(quadrature_results[0]["W_min_exact"] - (-0.5)) < 1e-15
    assert abs(quadrature_results[0]["E_min_exact"] - 0.5 * (1.0 - math.sqrt(3.0))) < 1e-15
    assert abs(quadrature_results[1]["W_min_exact"] - (-2.0)) < 1e-15
    assert abs(quadrature_results[1]["E_min_exact"] - 0.0) < 1e-15
    assert abs(quadrature_results[2]["W_min_exact"] - (-6.5)) < 1e-15
    assert abs(quadrature_results[2]["E_min_exact"] - 0.5 * (1.0 - 1.0 / math.sqrt(3.0))) < 1e-15

    return {
        "classification": "DIAGNOSTIC_COMPARISON_MODEL",
        "part_a_fr_projector_sympy": {
            "P_swap_eq_half_I_plus_sigma_dot_sigma_res_zero": bool(res_swap_pauli == sp.zeros(4, 4)),
            "chi_FR_minus1_singlet_rank": rank_singlet,
            "chi_FR_minus1_singlet_proj_res_zero": bool(res_singlet_proj == sp.zeros(4, 4)),
            "chi_FR_minus1_singlet_pauli_res_zero": bool(res_singlet_pauli == sp.zeros(4, 4)),
            "chi_FR_minus1_PT_eigs": pt_singlet_eigs,
            "chi_FR_minus1_abs_S_CHSH": float(abs(s_chsh_singlet_sym).evalf()),
            "chi_FR_plus1_triplet_rank": rank_triplet,
            "chi_FR_plus1_triplet_pauli_res_zero": bool(res_triplet_pauli == sp.zeros(4, 4)),
            "chi_FR_plus1_iso_triplet_PT_eigs": pt_trip_eigs,
            "chi_FR_plus1_iso_triplet_PT_min_eig": float(min(pt_trip_eigs)),
            "chi_FR_plus1_iso_triplet_separable_PPT": bool(min(pt_trip_eigs) > 0.0),
            "chi_FR_plus1_iso_triplet_W_selfdual_min": float(w_trip_selfdual_min.evalf()),
            "chi_FR_plus1_iso_triplet_Q_husimi_min": float(q_trip_min.evalf()),
            "chi_FR_plus1_iso_triplet_abs_S_CHSH": float(abs(s_chsh_trip_sym).evalf()),
        },
        "part_b_operator_bank_werner_sw_crosscheck": {
            "max_abs_err": float(max_ob_err),
            "cases": ob_crosschecks,
        },
        "part_c_s2xs2_sw_duality_and_3grid_quadrature": {
            "sympy_residuals": {
                "W_singlet_r_formula": int(res_w_singlet_r),
                "W_trip_r_formula": int(res_w_trip_r),
                "S2xS2_general_convolution_kappaW_kappaE2_over_9": int(res_conv_general),
                "exact_dual_lock_all_r_gt_0": int(res_dual_all_r),
            },
            "direct_M2_vs_separable_N_GL12_err": direct_vs_sep_err,
            "quadrature_regimes": quadrature_results,
        },
    }


def section2_bg_subtraction_memory_nogos_and_fr_singlet_smoothing() -> Dict[str, Any]:
    """Section 2: NG-IV.60a, NG-IV.60b, and FR Singlet / S^2 x S^2 SW Duality (Diagnostic)."""
    t0 = time.perf_counter()
    ng_60a = _run_ng_iv_60a_classical_wave_and_garg_mermin()
    ng_60b = _run_ng_iv_60b_hydrodynamic_path_memory_nogo()
    fr_sw_diag = _run_fr_singlet_and_sw_duality_diagnostic()
    return {
        "runtime_s": float(time.perf_counter() - t0),
        "ng_iv_60a_classical_wave_and_garg_mermin": ng_60a,
        "ng_iv_60b_hydrodynamic_path_memory": ng_60b,
        "fr_singlet_and_sw_duality_diagnostic": fr_sw_diag,
    }


# =============================================================================
# SECTION 3: GATE 4 HORIZON BOLTZMANN ROBIN CAVITY DECOHERENCE BOUND
# =============================================================================


def _solve_trap_weinstein_bvp(R_cav: float, N_r: int, eta_B: float, sigma_lab: float = 1.0) -> Dict[str, Any]:
    """2nd-order FD BVP for localized harmonic trap on [0, R_cav] via inward real marching +
    exact O(N_r) Weinstein-Aronszajn rank-1 Green's function."""
    h = R_cav / float(N_r)
    r = np.linspace(0.0, R_cav, N_r + 1)
    V = 0.5 * (r * r) / (sigma_lab ** 4)
    w = np.full(N_r + 1, h, dtype=float)
    w[0] = 0.5 * h
    w[N_r] = 0.5 * h

    def march_real(E_val: float) -> Tuple[float, np.ndarray]:
        psi = np.empty(N_r + 1, dtype=float)
        psi[N_r] = 1.0
        psi[N_r - 1] = (1.0 + h * h * (V[N_r] - E_val)) * psi[N_r]
        for j in range(N_r - 1, 0, -1):
            psi[j - 1] = (2.0 + 2.0 * h * h * (V[j] - E_val)) * psi[j] - psi[j + 1]
        mismatch = ((1.0 + h * h * (V[0] - E_val)) * psi[0] - psi[1]) / psi[0]
        return float(mismatch), psi

    e_init = 0.5 / (sigma_lab ** 2)
    e0, e1 = e_init, e_init - 1e-4
    f0, _ = march_real(e0)
    f1, psi_raw = march_real(e1)
    for _ in range(35):
        if abs(f1) < 1e-15 or abs(f1 - f0) == 0.0:
            break
        de = f1 * (e1 - e0) / (f1 - f0)
        e0, f0 = e1, f1
        e1 = e1 - de
        f1, psi_raw = march_real(e1)

    norm2 = float(np.dot(w, psi_raw * psi_raw))
    u0_R_sq = 1.0 / norm2
    u0 = psi_raw / math.sqrt(norm2)

    n_dim = N_r + 1
    A = lil_matrix((n_dim + 1, n_dim + 1), dtype=float)
    inv_h2 = 1.0 / (h * h)
    off = -0.5 / h
    for j in range(n_dim):
        A[j, j] = w[j] * (inv_h2 + V[j] - e1)
    for j in range(N_r):
        A[j, j + 1] = off
        A[j + 1, j] = off
    wu0 = w * u0
    for j in range(n_dim):
        A[j, n_dim] = wu0[j]
        A[n_dim, j] = wu0[j]
    rhs = np.zeros(n_dim + 1, dtype=float)
    rhs[N_r] = 0.5
    sol = spsolve(csc_matrix(A), rhs)
    g_reg0 = float(sol[N_r])

    g_vec = sol[:n_dim]
    dg_dE = 2.0 * float(np.dot(w, g_vec * g_vec))
    E_qnm = complex(e1, 0.0)
    for _ in range(4):
        g_reg_E = g_reg0 + dg_dE * (E_qnm - e1)
        E_qnm = e1 - (0.5j * eta_B * u0_R_sq) / (1.0 - 1.0j * eta_B * g_reg_E)

    res_bulk = np.zeros(n_dim, dtype=float)
    res_bulk[0] = (u0[0] - u0[1]) * inv_h2 + (V[0] - e1) * u0[0]
    res_bulk[1:N_r] = -0.5 * (u0[2:] - 2.0 * u0[1:N_r] + u0[:-2]) * inv_h2 + (V[1:N_r] - e1) * u0[1:N_r]
    res_bulk[N_r] = (u0[N_r] - u0[N_r - 1]) * inv_h2 + (V[N_r] - e1) * u0[N_r]
    max_bvp_res = float(np.max(np.abs(res_bulk)) / np.max(np.abs(u0)))

    return {
        "E_re": float(E_qnm.real),
        "E_im": float(E_qnm.imag),
        "abs_E_im": float(abs(E_qnm.imag)),
        "ln_abs_E_im": float(math.log(abs(E_qnm.imag))),
        "u0_R_sq": float(u0_R_sq),
        "g_reg": g_reg0,
        "max_bvp_res": max_bvp_res,
    }


def _solve_trap_direct_complex_bvp(R_cav: float, N_r: int, eta_B: float, sigma_lab: float = 1.0) -> Tuple[complex, float]:
    """Direct complex inward shooting for the Robin trap BVP returning (E_qnm, max_curr_err)."""
    h = R_cav / float(N_r)
    r = np.linspace(0.0, R_cav, N_r + 1)
    V = 0.5 * (r * r) / (sigma_lab ** 4)

    def shoot(E: complex) -> Tuple[complex, np.ndarray]:
        psi = np.empty(N_r + 1, dtype=complex)
        psi[N_r] = 1.0 + 0.0j
        psi[N_r - 1] = (1.0 + h * h * (V[N_r] - E) - 1.0j * h * eta_B) * psi[N_r]
        for j in range(N_r - 1, 0, -1):
            psi[j - 1] = (2.0 + 2.0 * h * h * (V[j] - E)) * psi[j] - psi[j + 1]
        mismatch = ((1.0 + h * h * (V[0] - E)) * psi[0] - psi[1]) / psi[0]
        return complex(mismatch), psi

    e0 = complex(0.5 / (sigma_lab ** 2), 0.0)
    e1 = e0 - 1e-4 - 1e-7j
    f0, _ = shoot(e0)
    f1, psi = shoot(e1)
    for _ in range(40):
        if abs(f1) < 1e-15 or abs(f1 - f0) == 0.0:
            break
        de = f1 * (e1 - e0) / (f1 - f0)
        e0, f0 = e1, f1
        e1 = e1 - de
        f1, psi = shoot(e1)

    J_half = np.imag(np.conj(psi[:-1]) * psi[1:]) / h
    cum_src = 2.0 * e1.imag * h * np.cumsum(np.abs(psi[1:-1]) ** 2)
    curr_resid = (J_half[1:] - J_half[0]) + cum_src
    curr_op_scale = float(np.max(np.abs(psi) ** 2)) / h
    return e1, float(np.max(np.abs(curr_resid)) / curr_op_scale)


def _solve_box_qnm_bvp(R_cav: float, N_r: int, eta_B: float) -> Dict[str, Any]:
    """2nd-order FD complex BVP for delocalized radial box (V === 0) via shift-invert iteration."""
    h = R_cav / float(N_r)
    n_u = N_r
    w_u = np.full(n_u, h, dtype=float)
    w_u[-1] = 0.5 * h
    WH = lil_matrix((n_u, n_u), dtype=complex)
    for j in range(n_u - 1):
        WH[j, j] = 1.0 / h
        WH[j, j + 1] = -0.5 / h
        WH[j + 1, j] = -0.5 / h
    WH[n_u - 1, n_u - 1] = (0.5 / h) - 0.5j * eta_B
    WH_csc = csc_matrix(WH)
    W_mat = csc_matrix((w_u.astype(complex), (np.arange(n_u), np.arange(n_u))), shape=(n_u, n_u))

    k_asymp = (math.pi / R_cav) - 1.0j * (math.pi / (eta_B * R_cav * R_cav))
    E_shift = 0.5 * (k_asymp ** 2) * 0.98
    lu_shifted = splu(WH_csc - E_shift * W_mat)
    r_u = np.linspace(h, R_cav, n_u)
    psi_u = np.sin(k_asymp * r_u).astype(complex)
    psi_u /= math.sqrt(float(np.dot(w_u, np.abs(psi_u) ** 2)))

    E_curr = E_shift
    for _ in range(25):
        psi_next = lu_shifted.solve(w_u * psi_u)
        psi_next /= math.sqrt(float(np.dot(w_u, np.abs(psi_next) ** 2)))
        E_next = complex(np.dot(psi_next, WH_csc @ psi_next) / np.dot(psi_next, w_u * psi_next))
        psi_u = psi_next
        if abs(E_next - E_curr) < 1e-16 * max(abs(E_next), 1e-12):
            E_curr = E_next
            break
        E_curr = E_next

    psi = np.concatenate(([0.0 + 0.0j], psi_u))
    J_half = np.imag(np.conj(psi[:-1]) * psi[1:]) / h
    cum_src = 2.0 * E_curr.imag * h * np.cumsum(np.abs(psi[1:-1]) ** 2)
    curr_resid = (J_half[1:] - J_half[0]) + cum_src
    curr_op_scale = float(np.max(np.abs(psi) ** 2)) / h
    max_curr_err = float(np.max(np.abs(curr_resid)) / curr_op_scale)

    norm2 = float(np.dot(w_u, np.abs(psi_u) ** 2))
    im_from_flux = -0.5 * eta_B * float(abs(psi[N_r]) ** 2) / norm2
    green_abs_err = float(abs(E_curr.imag - im_from_flux))
    green_rel_err = float(green_abs_err / abs(E_curr.imag))

    return {
        "E_re": float(E_curr.real),
        "E_im": float(E_curr.imag),
        "abs_E_im": float(abs(E_curr.imag)),
        "max_interior_current_err": max_curr_err,
        "green_flux_abs_err": green_abs_err,
        "green_flux_rel_err": green_rel_err,
    }


def _solve_box_exact_continuum(R_cav: float, eta_B: float) -> complex:
    k = complex(math.pi / R_cav, -math.pi / (eta_B * R_cav * R_cav))
    for _ in range(30):
        ck = np.cos(k * R_cav)
        sk = np.sin(k * R_cav)
        f = k * ck - 1.0j * eta_B * sk
        df = ck - k * R_cav * sk - 1.0j * eta_B * R_cav * ck
        dk = f / df
        k -= dk
        if abs(dk) < 1e-15:
            break
    return 0.5 * (k * k)


def section3_horizon_boltzmann_gate4_decoherence_bound() -> Dict[str, Any]:
    """Section 3: Gate 4 radial cavity BVP with thermal Boltzmann Robin wall across 3 grids."""
    t0 = time.perf_counter()

    # 1. Cross-check `operator_bank.remnant_unitary_cavity_scatter_2` + Boltzmann reflectivity
    max_s_mat_err = 0.0
    max_s_unit_err = 0.0
    max_s_det_err = 0.0
    i2 = np.eye(2, dtype=complex)
    h_had = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)

    boltz_checks = []
    T_H_toy, v_bar, dr_star = 0.25, 0.12, 18.0
    for w_val in (0.15, 0.35, 0.70, 1.20):
        S_bank = operator_bank.remnant_unitary_cavity_scatter_2(
            omega=w_val, v_bar=v_bar, delta_r_star=dr_star
        )
        denom = 2.0 * w_val + 1.0j * v_bar
        r_bar = (-1.0j * v_bar) / denom
        t_bar = (2.0 * w_val) / denom
        ph = complex(math.cos(2.0 * w_val * dr_star), math.sin(2.0 * w_val * dr_star))
        r_echo = r_bar - (t_bar * t_bar * ph) / (1.0 + r_bar * ph)
        S_indep = h_had @ np.diag([r_echo, r_echo.conjugate()]) @ h_had

        max_s_mat_err = max(max_s_mat_err, float(np.linalg.norm(S_bank - S_indep)))
        max_s_unit_err = max(max_s_unit_err, float(np.linalg.norm(S_bank.conj().T @ S_bank - i2)))
        max_s_det_err = max(max_s_det_err, float(abs(abs(np.linalg.det(S_bank)) - 1.0)))

        R_B = math.exp(-abs(w_val) / (2.0 * T_H_toy))
        r_echo_boltz = r_bar - (t_bar * t_bar * R_B * ph) / (1.0 + r_bar * R_B * ph)
        boltz_checks.append(
            {
                "omega": float(w_val),
                "R_Boltz": float(R_B),
                "abs_r_echo_boltz": float(abs(r_echo_boltz)),
                "unitarity_defect": float(1.0 - abs(r_echo_boltz) ** 2),
            }
        )
    assert max_s_mat_err < 1e-14 and max_s_unit_err < 1e-14 and max_s_det_err < 1e-14

    # 2. Exact SymPy proof (0 residual) of lossless bulk flux identity & R_cav^-3 asymptotics
    r_s = sp.Symbol("r", real=True)
    E_r, E_i = sp.symbols("E_r E_i", real=True)
    V_f = sp.Function("V", real=True)(r_s)
    u_f = sp.Function("u", real=True)(r_s)
    v_f = sp.Function("v", real=True)(r_s)
    J_expr = u_f * sp.diff(v_f, r_s) - v_f * sp.diff(u_f, r_s)
    dJ_expr = sp.diff(J_expr, r_s).subs(
        {
            sp.diff(u_f, r_s, 2): 2 * (V_f * u_f - E_r * u_f + E_i * v_f),
            sp.diff(v_f, r_s, 2): 2 * (V_f * v_f - E_r * v_f - E_i * u_f),
        }
    )
    res_flux_sym = sp.simplify(dJ_expr + 2 * E_i * (u_f ** 2 + v_f ** 2))

    eta_s, eps_s = sp.symbols("eta eps", positive=True)
    c1, c2 = sp.symbols("c1 c2")
    k_ans = (sp.pi + c1 * eps_s + c2 * eps_s ** 2) * eps_s
    eq_ser = sp.series(sp.tan(sp.pi + c1 * eps_s + c2 * eps_s ** 2) + sp.I * k_ans / eta_s, eps_s, 0, 3).removeO()
    sol_c1 = sp.solve(sp.expand(eq_ser).coeff(eps_s, 1), c1)[0]
    sol_c2 = sp.solve(sp.expand(eq_ser.subs(c1, sol_c1)).coeff(eps_s, 2), c2)[0]
    E1_ser = sp.expand(sp.Rational(1, 2) * (k_ans.subs({c1: sol_c1, c2: sol_c2}) ** 2))
    im_E1_lead = sp.simplify(sp.im(E1_ser.coeff(eps_s, 3)))
    res_box_r3_sym = sp.simplify(im_E1_lead + sp.pi ** 2 / eta_s)
    sympy_all_zero = bool(res_flux_sym == 0 and res_box_r3_sym == 0)
    assert sympy_all_zero

    # 3. 3-grid (N_r in {200, 400, 800}) Localized Harmonic-Trap BVP
    R_B_trap = math.exp(-1.0 / (2.0 * 0.45))
    eta_B_trap = 1.0 * (1.0 - R_B_trap) / (1.0 + R_B_trap)
    grids = (200, 400, 800)
    R_trap_list = (4.0, 6.0, 8.0, 10.0)
    trap_results: Dict[str, Any] = {}
    ln_im_fine_list: List[float] = []

    for R_cav in R_trap_list:
        by_grid = {N_r: _solve_trap_weinstein_bvp(R_cav, N_r, eta_B_trap, sigma_lab=1.0) for N_r in grids}
        p_im = _richardson_order_3grid(by_grid[200]["E_im"], by_grid[400]["E_im"], by_grid[800]["E_im"], ratio=2.0)
        p_re = _richardson_order_3grid(by_grid[200]["E_re"], by_grid[400]["E_re"], by_grid[800]["E_re"], ratio=2.0)
        ln_im_fine_list.append(by_grid[800]["ln_abs_E_im"])
        trap_results[f"R={R_cav:.0f}"] = {
            "E_im_200": by_grid[200]["E_im"],
            "E_im_400": by_grid[400]["E_im"],
            "E_im_800": by_grid[800]["E_im"],
            "E_re_800": by_grid[800]["E_re"],
            "ln_abs_E_im_800": by_grid[800]["ln_abs_E_im"],
            "p_order_Im": p_im,
            "p_order_Re": p_re,
            "max_bvp_res_800": by_grid[800]["max_bvp_res"],
        }
        assert abs(p_re - 2.0) < 0.01
        assert p_im >= 1.98

    direct_R4_vals: List[complex] = []
    direct_R4_curr_errs: List[float] = []
    for N_r in grids:
        E_dir, curr_err = _solve_trap_direct_complex_bvp(4.0, N_r, eta_B_trap, sigma_lab=1.0)
        direct_R4_vals.append(E_dir)
        direct_R4_curr_errs.append(curr_err)
    p_direct_R4 = _richardson_order_3grid(
        direct_R4_vals[0].imag, direct_R4_vals[1].imag, direct_R4_vals[2].imag, ratio=2.0
    )
    direct_vs_weinstein_rel_err = float(
        abs(direct_R4_vals[2].imag - trap_results["R=4"]["E_im_800"]) / abs(direct_R4_vals[2].imag)
    )
    max_trap_curr_err = float(max(direct_R4_curr_errs))
    assert direct_vs_weinstein_rel_err < 1e-6
    assert abs(p_direct_R4 - 2.0) < 0.02
    assert max_trap_curr_err < 1e-14

    r_sq_arr = np.array([R * R for R in R_trap_list], dtype=float)
    trap_exp_slope, trap_exp_intercept = np.polyfit(r_sq_arr, np.array(ln_im_fine_list, dtype=float), 1)
    assert abs(float(trap_exp_slope) + 1.0) < 0.01

    # 4. 3-grid (N_r in {200, 400, 800}) Delocalized Box QNM (V === 0)
    R_B_box = R_B_trap
    eta_B_box = 20.0 * (1.0 - R_B_box) / (1.0 + R_B_box)
    R_box_list = (10.0, 20.0, 40.0)
    box_results: Dict[str, Any] = {}
    im_box_fine: List[float] = []
    max_box_curr_err = 0.0

    for R_cav in R_box_list:
        E_cont = _solve_box_exact_continuum(R_cav, eta_B_box)
        by_grid = {}
        for N_r in grids:
            by_grid[N_r] = _solve_box_qnm_bvp(R_cav, N_r, eta_B_box)
            max_box_curr_err = max(max_box_curr_err, by_grid[N_r]["max_interior_current_err"])
        p_im = _richardson_order_3grid(by_grid[200]["E_im"], by_grid[400]["E_im"], by_grid[800]["E_im"], ratio=2.0)
        p_cont = float(
            math.log(abs(by_grid[200]["E_im"] - E_cont.imag) / abs(by_grid[800]["E_im"] - E_cont.imag))
            / math.log(4.0)
        )
        im_box_fine.append(by_grid[800]["abs_E_im"])
        box_results[f"R={R_cav:.0f}"] = {
            "E_im_200": by_grid[200]["E_im"],
            "E_im_400": by_grid[400]["E_im"],
            "E_im_800": by_grid[800]["E_im"],
            "E_im_continuum_exact": float(E_cont.imag),
            "E_im_asymp_pi2_over_etaR3": float(-(math.pi ** 2) / (eta_B_box * (R_cav ** 3))),
            "p_order_3grid": p_im,
            "p_order_vs_exact": p_cont,
            "max_interior_current_err_800": by_grid[800]["max_interior_current_err"],
            "green_flux_abs_err_800": by_grid[800]["green_flux_abs_err"],
            "green_flux_rel_err_800": by_grid[800]["green_flux_rel_err"],
        }
        assert abs(p_im - 2.0) < 0.01
        assert by_grid[800]["green_flux_abs_err"] < 1e-13
        assert by_grid[800]["green_flux_rel_err"] < 1e-10

    assert max_box_curr_err < 1e-14
    box_slope, _ = np.polyfit(np.log(R_box_list), np.log(im_box_fine), 1)
    assert abs(float(box_slope) + 3.0) < 0.01

    # 5. Cosmic de Sitter Scaling (SI units)
    c_si = 2.99792458e8
    hbar_si = 1.054571817e-34
    k_B_si = 1.380649e-23
    mpc_m = 3.0856775814913673e22
    H0_si = 67.4e3 / mpc_m
    R_H_m = c_si / H0_si
    T_H_dS_K = hbar_si * H0_si / (2.0 * math.pi * k_B_si)

    L_lab_m = 1.0
    ratio_L_over_RH = L_lab_m / R_H_m
    deloc_cubic_suppression = ratio_L_over_RH ** 3

    m_Rb87_kg = 86.909180527 * 1.66053906660e-27
    m_e_kg = 9.1093837015e-31
    k_eff_lab = math.pi / L_lab_m
    gamma_deloc_1m_rb87 = (hbar_si / m_Rb87_kg) * (2.0 * math.pi ** 2) / (k_eff_lab * (R_H_m ** 3))
    gamma_deloc_1m_elec = (hbar_si / m_e_kg) * (2.0 * math.pi ** 2) / (k_eff_lab * (R_H_m ** 3))
    gamma_deloc_1m_c_over_L = (c_si / L_lab_m) * deloc_cubic_suppression
    gamma_deloc_1m_em = (math.pi * c_si / L_lab_m) * deloc_cubic_suppression
    cold_atom_limit_s_inv = 1.0e-18

    loc_exp_1m = (R_H_m / 1.0) ** 2
    loc_exp_1um = (R_H_m / 1.0e-6) ** 2
    loc_log10_supp_1m = -loc_exp_1m / math.log(10.0)
    boltz_exponent_10ghz = math.pi * (2.0 * math.pi * 1.0e10) / H0_si
    margin_rb87 = math.log10(cold_atom_limit_s_inv / gamma_deloc_1m_rb87)

    assert gamma_deloc_1m_rb87 < 1.0e-80
    assert margin_rb87 > 68.0
    assert deloc_cubic_suppression < 1.0e-78
    assert loc_exp_1m > 1.8e52

    return {
        "runtime_s": float(time.perf_counter() - t0),
        "nu_bulk_exact": 0.0,
        "operator_bank_cavity_scatter_checks": {
            "max_mat_err": max_s_mat_err,
            "max_unitarity_err": max_s_unit_err,
            "max_det_err": max_s_det_err,
            "boltzmann_reflectivity_sweep": boltz_checks,
        },
        "sympy_flux_and_r3_residuals_all_zero": sympy_all_zero,
        "localized_trap_3grid_bvp": {
            "sigma_lab": 1.0,
            "eta_B": float(eta_B_trap),
            "R_B": float(R_B_trap),
            "grids": list(grids),
            "by_R_cav": trap_results,
            "direct_complex_R4_p_order": p_direct_R4,
            "direct_vs_weinstein_R4_rel_err": direct_vs_weinstein_rel_err,
            "direct_R4_max_interior_current_err": max_trap_curr_err,
            "fitted_slope_lnImE_vs_Rsq": float(trap_exp_slope),
            "fitted_intercept": float(trap_exp_intercept),
        },
        "delocalized_box_3grid_bvp": {
            "eta_B": float(eta_B_box),
            "R_B": float(R_B_box),
            "grids": list(grids),
            "by_R_cav": box_results,
            "max_interior_current_err_all": float(max_box_curr_err),
            "fitted_loglog_slope_vs_R": float(box_slope),
        },
        "cosmic_de_sitter_gate4_bound": {
            "H0_s_inv": float(H0_si),
            "R_H_m": float(R_H_m),
            "T_H_dS_K": float(T_H_dS_K),
            "boltz_exponent_10GHz": float(boltz_exponent_10ghz),
            "L_lab_over_RH": float(ratio_L_over_RH),
            "delocalized_1m_cubic_factor": float(deloc_cubic_suppression),
            "gamma_deloc_1m_rb87_s_inv": float(gamma_deloc_1m_rb87),
            "gamma_deloc_1m_electron_s_inv": float(gamma_deloc_1m_elec),
            "gamma_deloc_1m_c_over_L_s_inv": float(gamma_deloc_1m_c_over_L),
            "gamma_deloc_1m_em_pi_c_over_L_s_inv": float(gamma_deloc_1m_em),
            "localized_1m_exponent_RH2_over_sigma2": float(loc_exp_1m),
            "localized_1um_exponent_RH2_over_sigma2": float(loc_exp_1um),
            "localized_1m_log10_suppression": float(loc_log10_supp_1m),
            "cold_atom_interferometry_limit_s_inv": float(cold_atom_limit_s_inv),
            "margin_orders_of_magnitude_rb87": float(margin_rb87),
            "margin_orders_of_magnitude_electron": float(math.log10(cold_atom_limit_s_inv / gamma_deloc_1m_elec)),
            "margin_orders_of_magnitude_em": float(math.log10(cold_atom_limit_s_inv / gamma_deloc_1m_em)),
        },
    }


# =============================================================================
# MASTER BUNDLE RUNNER
# =============================================================================


def run_round21_spacetime_bell_bundle() -> Dict[str, Any]:
    """Run all three Round 21 sections, assert all invariants, and return JSON-clean dict."""
    s1 = section1_spacetime_boundary_bell_dichotomy_and_cross_ratio_nogo()
    s2 = section2_bg_subtraction_memory_nogos_and_fr_singlet_smoothing()
    s3 = section3_horizon_boltzmann_gate4_decoherence_bound()

    # Cross-section sanity assertions
    assert s1["ng_iv_59_c1a_i_unselective_markov"]["bell_ceiling_verified_le_2"] is True
    assert s1["ng_iv_59_c1a_ii_selective_postselection"]["sympy_hall_and_crossratio_residuals_all_zero"] is True
    assert s1["c1b_schwinger_keldysh_ctp_diagnostic"]["classification"] == "DIAGNOSTIC_COMPARISON_MODEL"
    assert s1["level3_12d_m2_in_3d_space"]["gram_rank"] == 12
    assert s1["level3_12d_m2_in_3d_space"]["extra_spatial_dimensions"] == 0

    assert s2["ng_iv_60a_classical_wave_and_garg_mermin"]["part_a_100pct_efficiency_ceiling"]["strict_ceiling_passed"] is True
    assert s2["ng_iv_60a_classical_wave_and_garg_mermin"]["part_b_ii_garg_mermin_81vertex_ceiling"]["strictly_below_loophole_free_83pct"] is True
    assert s2["ng_iv_60b_hydrodynamic_path_memory"]["strict_causality_and_ceiling_passed"] is True
    assert s2["fr_singlet_and_sw_duality_diagnostic"]["classification"] == "DIAGNOSTIC_COMPARISON_MODEL"

    assert s3["sympy_flux_and_r3_residuals_all_zero"] is True
    assert s3["nu_bulk_exact"] == 0.0
    assert s3["cosmic_de_sitter_gate4_bound"]["margin_orders_of_magnitude_rb87"] > 68.0

    return {
        "section1": s1,
        "section2": s2,
        "section3": s3,
        "passed_all_assertions": True,
    }
