#!/usr/bin/env python3
r"""Round 22 Production Solver Module
(`_round22_bell_finetuning_msrjd_fr_and_local_tkel_descriptors.py`)
===================================================================
Standalone, zero-exploratory-import production module distilling the verified
Round 22 Bell-foundations mathematical theorems, 3-grid numerical convergence
audits, exact algebraic no-go obstructions, and quantum diagnostic comparisons:

  SECTION 1 (`section1_nonlinear_time_symmetric_wood_spekkens_and_lefschetz`):
    - Part A1 (Nonlinear Two-Boundary Time-Symmetric `S^2 x S^2` Skyrme/Euler
      Rotor BVP):
        * Variational midpoint discretization across 3 grids
          (`N_t in {40, 80, 160}`, banded Newton-Raphson `||grad||_inf < 1e-12`,
          measured 3-grid Richardson order `p ~ 2.00`).
        * Breaks `NG-IV.59`'s Local Factorized Cross-Ratio floor
          (`0.08017` bits -> `0.046275` bits, converging within `< 2e-6` bits of
          Hall's universal `0.04627385`-bit floor at `|S_CHSH| = 2*sqrt(2)`).
    - Part A2 (`classification: NOGO_THEOREM`, `NG-IV.61` Wood-Spekkens
      Measure-Zero Fine-Tuning No-Go):
        * Exact SymPy `0`-residual proof of full-rank-4 signaling Jacobian
          `det(J_odd) = 2 * (beta_eff * (S - 2) / 12)^4 > 0` for all `S > 2`
          (codimension-4 measure-zero instability even under setting-independent
          source-prior perturbations).
        * Nonlinear BVP rank-4 numerical verification (source-prior & physical
          dipolar fields), 50-draw random smooth perturbation sweep
          (`eps in {0.01, 0.05, 0.20}` exhibiting `O(eps)` generic signaling),
          linear sensitivities to Heisenberg coupling `c_lin`, inverse
          temperature `beta_eff`, and analyzer angle `alpha_0`, plus
          continuous-angle Fourier signaling tower (`beta in [0, 2*pi)`,
          `7/7` resolved harmonics active).
    - Part A3 (`classification: DIAGNOSTIC_COMPARISON_MODEL`):
        * Complex Picard-Lefschetz two-sheeted saddle pair: SymPy `0`-residual
          codimension-0 no-signaling (`Z === 1`, `rho_A` independent of `U_B`)
          for arbitrary `SU(2) x SU(2)`, cross-check against
          `operator_bank.schwinger_keldysh_singlet_ctp_4` (`< 1e-14`),
          1D Airy Lefschetz-thimble quadrature (`N_q in {40, 80, 160}`) &
          exact destructive cancellation at the first Airy zero, and 50-draw
          `eps = 0.20` random local Hamiltonian perturbation sweep proving
          structural no-signaling (`< 1e-14`) with zero fine-tuning.

  SECTION 2 (`section2_msrjd_marcinkiewicz_and_diffusive_fr_sign_obstruction`):
    - Part B1 (`classification: NOGO_THEOREM`, `NG-IV.62a` Classical MSRJD
      Marcinkiewicz No-Go):
        * Exact SymPy `0`-residual isolation of `+(lam/4) hbar^2 q_cl q_q^3`
          (`+(hbar^2/24) V'''(q_cl) q_q^3`, Moyal `-(hbar^2/24) V''' d_p^3 W`).
        * 3-grid (`N in {48, 64, 96}`) Strang-split skewed non-Gaussian
          compound-Poisson Gamma MSRJD PDE (`p >= 3.5`, independent MC SDE
          cross-check, HiGHS LP `N_- = 0`, `|S| <= 2.0`), Pawula 3rd-cumulant
          truncation failure check, contrasted against the quantum Moyal PDE
          (`W_min < -0.01`, `classification: DIAGNOSTIC_COMPARISON_MODEL`).
    - Part B2 (`classification: NOGO_THEOREM`, `NG-IV.62b` Classical Diffusive
      `chi_FR = -1` Fermion-Sign Obstruction):
        * Exact `SO(3) = SU(2)/Z_2` heat kernel vs. `chi_FR = -1` odd-winding
          homotopy projection (`j_max in {4, 8, 12}` 3-grid truncation +
          vectorized `SU(2)` Langevin MC tracking `(-1)^w`):
          `Int_{SU(2)} K_FR === 0`, asymptotic SNR decay slope `0.7500` matching
          exact `j = 1/2` Casimir gap `3/4`, and two-soliton antisymmetrized
          diffusion (`M in {48, 64, 96}`, `p ~ 2.00`, conditioned non-colliding
          Dyson BM adversarial HiGHS LP `max |S| = 2.000000 <= 2`).
    - Part B3 (`classification: DIAGNOSTIC_COMPARISON_MODEL`):
        * Undamped Lorentzian real-time homotopy phase interference
          (`D t_E -> i hbar t / (2 I)`) eliminating exponential sign decay
          (`0.00e+00` drift across `t in [0, 100]`), matching
          `operator_bank.werner_stratonovich_weyl_4` (`W_min = -1/2`,
          3-grid `S^2 x S^2` quadrature `|S| = 2*sqrt(2)`, HiGHS LP
          `N_- = (sqrt(2) - 1)/2`).

  SECTION 3 (`section3_commuting_gelfand_nogo_tkel_dh_descriptors_and_renou_j_gate`):
    - Part C1 (`classification: DIAGNOSTIC_COMPARISON_MODEL`):
        * Antipodal disjoint `T_Kel(1)` `Z_2` Deutsch-Hayden local descriptors
          anchored to `operator_bank.tkel_bulk_z2_cycle_projector_24` and
          `operator_bank.tkel_antipodal_dh_chsh_4` (`0.00e+00` cross-wing
          commutator): strict descriptor locality (`< 1e-14`), zero signaling
          (`< 1e-14`), subluminal recombination `|S| = 2*sqrt(2)` (`< 1e-14`),
          and SymPy `0`-residual Landau-Tsirelson floor
          `B^2 = 4 I - [A_0, A_1][B_0, B_1]` (`||[A_0, A_1]|| = ||[B_0, B_1]|| = 2`).
    - Part C2 (`classification: NOGO_THEOREM`, `NG-IV.63` Commuting
      Classical-Field Gelfand Ceiling):
        * Exact SymPy `0`-residual 1-wing Operator Positivstellensatz
          `4 I - B^2 >= 0` whenever `[A_0, A_1] = 0` OR `[B_0, B_1] = 0`,
          verified across `D_loc in {2, 8, 32, 128}` via simultaneous
          diagonalization + HiGHS LP (`max |S| = 2.000000`).
    - Part C3 (Renou et al. 2021 Real-vs-Complex Network Gate + VPFT Native
      `J^2 = -I` Symplectic/Hopf Lock):
        * Exact 2048-vertex bilocal classical bound `T_cl <= 6.0`, complex QM
          `T_C = 6*sqrt(2)` (`< 1e-14`, `DIAGNOSTIC_COMPARISON_MODEL`), real-QM
          `C^2 -> R^4` 2-source doubling collapse `4*sqrt(2) = 5.6569` & direct
          `d = 2, 4` real optimization `T_R <= 6.8285 < 7.6605 < 6*sqrt(2)`,
          and VPFT native real-block canonical symplectic `J^2 = -I` + `L3.2.0`
          Hopf `U(1)` anchored to `operator_bank.vpft_symplectic_su2_real_4`
          (SymPy `0` residual, pure real-matrix `32x32` `⊗_J` network evaluation
          recovering `T_J = 6*sqrt(2)` to `< 1e-14`).

Zero-Postulate Scientific Rigor:
  Every classical no-go theorem (`NG-IV.61`, `NG-IV.62a`, `NG-IV.62b`,
  `NG-IV.63`) is explicitly tagged `"classification": "NOGO_THEOREM"`, and every
  quantum / CTP / Moyal / Lorentzian / Deutsch-Hayden / complex-network
  benchmark is explicitly tagged `"classification": "DIAGNOSTIC_COMPARISON_MODEL"`.

Imports ONLY stdlib, numpy, scipy, sympy, and `from . import operator_bank`.
Not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import expm, solve_banded
from scipy.optimize import brentq, linprog, minimize
from scipy.special import airy, erf
import sympy as sp

from . import operator_bank


MASTER_SEED = 20261203
S_TSIRELSON = 2.0 * math.sqrt(2.0)

# Canonical optimal CHSH analyzer angles in the x-z plane
CHSH_ALPHAS: Tuple[float, float] = (0.0, 0.5 * math.pi)
CHSH_BETAS: Tuple[float, float] = (0.25 * math.pi, -0.25 * math.pi)
SETTING_PAIRS: Tuple[Tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1))
CHSH_SIGNS: Tuple[float, ...] = (1.0, 1.0, 1.0, -1.0)

# Renou et al. (2021, Nature 600, 625) Bell-outcome sign table
RENOU_LABELS: Tuple[str, ...] = ("00", "01", "10", "11")
RENOU_SIGNS = np.array(
    [
        [+1.0, +1.0, -1.0],
        [+1.0, -1.0, +1.0],
        [-1.0, +1.0, +1.0],
        [-1.0, -1.0, -1.0],
    ],
    dtype=float,
)
RENOU_PAIRS: Tuple[Tuple[int, int, float, float, int], ...] = (
    (0, 1, +1.0, +1.0, 0),
    (0, 1, +1.0, -1.0, 1),
    (0, 2, +1.0, +1.0, 2),
    (0, 2, +1.0, -1.0, 3),
    (1, 2, +1.0, +1.0, 4),
    (1, 2, +1.0, -1.0, 5),
)
RENOU_A_TERMS: Tuple[Tuple[Tuple[int, float], ...], ...] = (
    ((0, +1.0), (1, +1.0), (2, +1.0), (3, +1.0)),
    ((0, +1.0), (1, -1.0), (4, +1.0), (5, +1.0)),
    ((2, +1.0), (3, -1.0), (4, +1.0), (5, -1.0)),
)
RENOU_REAL_NPA_BOUND = 7.6605


# =============================================================================
# SHARED NUMERICAL UTILITIES
# =============================================================================


def _richardson_order_3grid(
    v_coarse: float,
    v_mid: float,
    v_fine: float,
    ratio: float = 2.0,
) -> float:
    """Observed 3-grid convergence order p = log(|v_c - v_m| / |v_m - v_f|) / log(ratio)."""
    d1 = abs(v_coarse - v_mid)
    d2 = abs(v_mid - v_fine)
    if d1 <= 0.0 or d2 <= 0.0:
        return 0.0
    return float(math.log(d1 / d2) / math.log(ratio))


def _generalized_richardson_order(
    diff_cm: float,
    diff_mf: float,
    r_cm: float,
    r_mf: float,
) -> float:
    """Solve exact 3-grid generalized Richardson order p from
       diff_cm / diff_mf = (r_cm^p - 1) / (1 - r_mf^(-p)).
    """
    if diff_cm <= 0.0 or diff_mf <= 0.0:
        return 0.0
    ratio = diff_cm / diff_mf
    if abs(r_cm - r_mf) < 1e-12:
        return float(math.log(ratio) / math.log(r_cm))

    def _f(p: float) -> float:
        return (r_cm**p - 1.0) / (1.0 - r_mf ** (-p)) - ratio

    lim0 = math.log(r_cm) / math.log(r_mf)
    if ratio <= lim0:
        return 0.0
    p_hi = 1.0
    while _f(p_hi) < 0.0 and p_hi < 50.0:
        p_hi *= 2.0
    if _f(p_hi) < 0.0:
        return 50.0
    return float(brentq(_f, 1e-6, p_hi, xtol=1e-12))


def _comm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b - b @ a


def _kron_all(mats: List[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _build_16_vertex_chsh_matrix() -> Tuple[np.ndarray, np.ndarray]:
    """Return 16x16 deterministic local-vertex matrix D_16 and CHSH vector S_16."""
    verts = list(itertools.product([1, -1], repeat=4))
    outcomes = (1, -1)
    d_mat = np.zeros((16, 16), dtype=float)
    s_vec = np.zeros(16, dtype=float)
    for k, (a0, a1, b0, b1) in enumerate(verts):
        a_arr = (a0, a1)
        b_arr = (b0, b1)
        s_vec[k] = sum(
            sg * a_arr[x] * b_arr[y] for sg, (x, y) in zip(CHSH_SIGNS, SETTING_PAIRS)
        )
        row = 0
        for x, y in SETTING_PAIRS:
            for a in outcomes:
                for b in outcomes:
                    if a_arr[x] == a and b_arr[y] == b:
                        d_mat[row, k] = 1.0
                    row += 1
    return d_mat, s_vec


def _min_lhv_negativity_highs(p_table_16: np.ndarray) -> Tuple[float, float]:
    """Exact HiGHS LP minimizing negative affine weight N_- = sum_k q_k^- over
    all affine decompositions D_16 (q^+ - q^-) = p_table_16, sum(q^+ - q^-) = 1."""
    d_mat, _ = _build_16_vertex_chsh_matrix()
    c = np.concatenate([np.zeros(16), np.ones(16)])
    a_eq = np.vstack(
        [
            np.hstack([d_mat, -d_mat]),
            np.hstack([np.ones((1, 16)), -np.ones((1, 16))]),
        ]
    )
    b_eq = np.concatenate([p_table_16, [1.0]])
    res = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"HiGHS LP failed: {res.message}")
    q_plus = res.x[:16]
    q_minus = res.x[16:]
    return float(np.sum(q_minus)), float(np.min(q_plus - q_minus))


# =============================================================================
# SECTION 1 — NONLINEAR TIME-SYMMETRIC BVP, WOOD-SPEKKENS NO-GO (NG-IV.61),
#             AND COMPLEX PICARD-LEFSCHETZ THIMBLES
# =============================================================================


def _unit_vec_s2(psi: float, chi: float) -> Tuple[float, float, float]:
    c_chi = math.cos(chi)
    return (c_chi * math.sin(psi), math.sin(chi), c_chi * math.cos(psi))


def _prolong_q(q_coarse: np.ndarray, n_fine: int) -> np.ndarray:
    """Linearly interpolate a (n_coarse + 1, 4) trajectory onto (n_fine + 1, 4)."""
    n_c = q_coarse.shape[0] - 1
    t_c = np.linspace(0.0, 1.0, n_c + 1)
    t_f = np.linspace(0.0, 1.0, n_fine + 1)
    out = np.empty((n_fine + 1, 4), dtype=float)
    for col in range(4):
        out[:, col] = np.interp(t_f, t_c, q_coarse[:, col])
    return out


def _positive_chsh_strategies_8() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (e_mat, a_mat, b_mat) for the 8 positive-CHSH deterministic strategies."""
    base_pos = (
        (1, -1, -1, 1),  # k=0: u_bad=(0,0)
        (1, 1, 1, -1),   # k=1: u_bad=(0,1)
        (1, -1, 1, 1),   # k=2: u_bad=(1,0)
        (1, 1, 1, 1),    # k=3: u_bad=(1,1)
    )
    verts: List[Tuple[int, int, int, int]] = []
    for a0, a1, b0, b1 in base_pos:
        verts.append((a0, a1, b0, b1))
        verts.append((-a0, -a1, -b0, -b1))

    e_mat = np.zeros((4, 8), dtype=float)
    a_mat = np.zeros((4, 8), dtype=float)
    b_mat = np.zeros((4, 8), dtype=float)
    for u, ((x, y), sgn) in enumerate(zip(SETTING_PAIRS, CHSH_SIGNS)):
        for lam, (a0, a1, b0, b1) in enumerate(verts):
            ax = float(a0 if x == 0 else a1)
            by = float(b0 if y == 0 else b1)
            e_mat[u, lam] = sgn * ax * by
            a_mat[u, lam] = ax
            b_mat[u, lam] = by
    return e_mat, a_mat, b_mat


def _ensemble_metrics(
    p_cond: np.ndarray,
    e_mat: np.ndarray,
    a_mat: np.ndarray,
    b_mat: np.ndarray,
) -> Dict[str, Any]:
    """Compute CHSH S, marginal signaling vector, Hall-Brans I(Lambda:A,B), and Hall M_L1."""
    s_val = float(np.sum(e_mat * p_cond))
    m_a = np.sum(a_mat * p_cond, axis=1)
    m_b = np.sum(b_mat * p_cond, axis=1)
    dp_vec = np.array(
        [
            0.5 * (m_a[0] - m_a[1]),
            0.5 * (m_a[2] - m_a[3]),
            0.5 * (m_b[0] - m_b[2]),
            0.5 * (m_b[1] - m_b[3]),
        ],
        dtype=float,
    )
    p_bar = 0.25 * np.sum(p_cond, axis=0)
    mask = p_cond > 1e-30
    p_bar_b = np.broadcast_to(p_bar, p_cond.shape)
    i_bits = float(0.25 * np.sum(p_cond[mask] * np.log2(p_cond[mask] / p_bar_b[mask])))
    m_l1 = max(
        float(np.sum(np.abs(p_cond[u] - p_cond[v])))
        for u in range(4)
        for v in range(u + 1, 4)
    )
    return {
        "S_chsh": s_val,
        "dp_vec": dp_vec,
        "max_signaling_dP": float(np.max(np.abs(dp_vec))),
        "l2_signaling_dP": float(np.linalg.norm(dp_vec)),
        "I_lambda_AB_bits": i_bits,
        "hall_M_L1": m_l1,
    }


def _boltzmann_from_actions(s_mat: np.ndarray, beta_eff: float) -> Tuple[np.ndarray, np.ndarray]:
    """Safely evaluate P(lam | u) = exp(-beta_eff * S[u, lam]) / Z[u]."""
    scaled = -beta_eff * s_mat
    shift = np.max(scaled, axis=1, keepdims=True)
    w = np.exp(scaled - shift)
    z_shifted = np.sum(w, axis=1)
    p_cond = w / z_shifted[:, None]
    z_true = np.exp(shift[:, 0]) * z_shifted
    return p_cond, z_true


class _NonlinearSkyrmeRotorBVP:
    """Variational midpoint discretization of the nonlinear two-boundary time-symmetric
    S^2 x S^2 Skyrme/Euler rotor BVP on t in [0, T]."""

    def __init__(
        self,
        inertia: float = 1.6,
        kappa_4: float = 0.65,
        mu_y2: float = 0.45,
        g_bulk: float = 0.35,
        j4_src: float = 0.90,
        g_nl: float = 1.80,
        t_horizon: float = 1.0,
    ) -> None:
        self.inertia = float(inertia)
        self.kappa_4 = float(kappa_4)
        self.mu_y2 = float(mu_y2)
        self.g_bulk = float(g_bulk)
        self.j4_src = float(j4_src)
        self.g_nl = float(g_nl)
        self.t_horizon = float(t_horizon)

    def _cell_action_vec(self, q_l: np.ndarray, q_r: np.ndarray, h: float) -> np.ndarray:
        qm = 0.5 * (q_l + q_r)
        vm = (q_r - q_l) / h

        psi_a, chi_a, psi_b, chi_b = qm[:, 0], qm[:, 1], qm[:, 2], qm[:, 3]
        vpa, vca, vpb, vcb = vm[:, 0], vm[:, 1], vm[:, 2], vm[:, 3]

        ca = np.cos(chi_a)
        cb = np.cos(chi_b)
        sa = np.sin(chi_a)
        sb = np.sin(chi_b)

        ka = vca * vca + (ca * ca) * (vpa * vpa)
        kb = vcb * vcb + (cb * cb) * (vpb * vpb)

        na_x, na_y, na_z = ca * np.sin(psi_a), sa, ca * np.cos(psi_a)
        nb_x, nb_y, nb_z = cb * np.sin(psi_b), sb, cb * np.cos(psi_b)
        dot_ab = na_x * nb_x + na_y * nb_y + na_z * nb_z

        lag = (
            0.5 * self.inertia * (ka + kb)
            + 0.25 * self.kappa_4 * (ka * ka + kb * kb)
            + 0.5 * self.mu_y2 * (sa * sa + sb * sb)
            + 0.25 * self.g_bulk * (1.0 - dot_ab * dot_ab)
        )
        return h * lag

    def _source_potential(
        self,
        q0: np.ndarray,
        s_a: np.ndarray,
        s_b: np.ndarray,
        c_lin: float = 0.0,
        h_a: np.ndarray | None = None,
        h_b: np.ndarray | None = None,
    ) -> float:
        na_x, na_y, na_z = _unit_vec_s2(float(q0[0]), float(q0[1]))
        nb_x, nb_y, nb_z = _unit_vec_s2(float(q0[2]), float(q0[3]))
        dot_ab = na_x * nb_x + na_y * nb_y + na_z * nb_z
        dot_as = na_x * float(s_a[0]) + na_y * float(s_a[1]) + na_z * float(s_a[2])
        dot_bs = nb_x * float(s_b[0]) + nb_y * float(s_b[1]) + nb_z * float(s_b[2])

        one_m_d2 = 1.0 - dot_ab * dot_ab
        val = (
            0.25 * self.j4_src * one_m_d2 * one_m_d2
            + self.g_nl * (dot_as * dot_as) * (dot_bs * dot_bs)
            + c_lin * dot_ab
        )
        if h_a is not None:
            val -= na_x * float(h_a[0]) + na_y * float(h_a[1]) + na_z * float(h_a[2])
        if h_b is not None:
            val -= nb_x * float(h_b[0]) + nb_y * float(h_b[1]) + nb_z * float(h_b[2])
        return float(val)

    def _cell_grad_analytic(self, q_l: np.ndarray, q_r: np.ndarray, h: float) -> np.ndarray:
        qm = 0.5 * (q_l + q_r)
        vm = (q_r - q_l) / h

        psi_a, chi_a, psi_b, chi_b = qm[:, 0], qm[:, 1], qm[:, 2], qm[:, 3]
        vpa, vca, vpb, vcb = vm[:, 0], vm[:, 1], vm[:, 2], vm[:, 3]

        ca = np.cos(chi_a)
        cb = np.cos(chi_b)
        sa = np.sin(chi_a)
        sb = np.sin(chi_b)
        dpsi = psi_a - psi_b
        cdpsi = np.cos(dpsi)
        sdpsi = np.sin(dpsi)

        ka = vca * vca + (ca * ca) * (vpa * vpa)
        kb = vcb * vcb + (cb * cb) * (vpb * vpb)
        wa = self.inertia + self.kappa_4 * ka
        wb = self.inertia + self.kappa_4 * kb

        dot_ab = ca * cb * cdpsi + sa * sb
        dD_dpa = -ca * cb * sdpsi
        dD_dpb = -dD_dpa
        dD_dca = -sa * cb * cdpsi + ca * sb
        dD_dcb = -ca * sb * cdpsi + sa * cb

        coeff_g = -0.5 * self.g_bulk * dot_ab
        dL_dpa = coeff_g * dD_dpa
        dL_dpb = coeff_g * dD_dpb
        dL_dca = -wa * ca * sa * (vpa * vpa) + self.mu_y2 * sa * ca + coeff_g * dD_dca
        dL_dcb = -wb * cb * sb * (vpb * vpb) + self.mu_y2 * sb * cb + coeff_g * dD_dcb

        dL_dvpa = wa * (ca * ca) * vpa
        dL_dvca = wa * vca
        dL_dvpb = wb * (cb * cb) * vpb
        dL_dvcb = wb * vcb

        half_h = 0.5 * h
        g = np.empty((q_l.shape[0], 8), dtype=float)
        g[:, 0] = half_h * dL_dpa - dL_dvpa
        g[:, 1] = half_h * dL_dca - dL_dvca
        g[:, 2] = half_h * dL_dpb - dL_dvpb
        g[:, 3] = half_h * dL_dcb - dL_dvcb
        g[:, 4] = half_h * dL_dpa + dL_dvpa
        g[:, 5] = half_h * dL_dca + dL_dvca
        g[:, 6] = half_h * dL_dpb + dL_dvpb
        g[:, 7] = half_h * dL_dcb + dL_dvcb
        return g

    def _cell_grad_hess(self, q_l: np.ndarray, q_r: np.ndarray, h: float) -> Tuple[np.ndarray, np.ndarray]:
        n_t = q_l.shape[0]
        g0 = self._cell_grad_analytic(q_l, q_r, h)
        h_fd = 1e-6
        hess = np.empty((n_t, 8, 8), dtype=float)
        ql_p = q_l.copy()
        qr_p = q_r.copy()
        for j in range(4):
            ql_p[:, j] = q_l[:, j] + h_fd
            gp = self._cell_grad_analytic(ql_p, q_r, h)
            ql_p[:, j] = q_l[:, j] - h_fd
            gm = self._cell_grad_analytic(ql_p, q_r, h)
            ql_p[:, j] = q_l[:, j]
            hess[:, :, j] = (gp - gm) / (2.0 * h_fd)
        for j in range(4):
            qr_p[:, j] = q_r[:, j] + h_fd
            gp = self._cell_grad_analytic(q_l, qr_p, h)
            qr_p[:, j] = q_r[:, j] - h_fd
            gm = self._cell_grad_analytic(q_l, qr_p, h)
            qr_p[:, j] = q_r[:, j]
            hess[:, :, 4 + j] = (gp - gm) / (2.0 * h_fd)
        hess = 0.5 * (hess + np.swapaxes(hess, 1, 2))
        return g0, hess

    def _source_grad_analytic(
        self,
        q0: np.ndarray,
        s_a: np.ndarray,
        s_b: np.ndarray,
        c_lin: float = 0.0,
        h_a: np.ndarray | None = None,
        h_b: np.ndarray | None = None,
    ) -> np.ndarray:
        pa, ca_ang, pb, cb_ang = float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3])
        ca, sa = math.cos(ca_ang), math.sin(ca_ang)
        cb, sb = math.cos(cb_ang), math.sin(cb_ang)
        spa, cpa = math.sin(pa), math.cos(pa)
        spb, cpb = math.sin(pb), math.cos(pb)

        na = np.array([ca * spa, sa, ca * cpa], dtype=float)
        nb = np.array([cb * spb, sb, cb * cpb], dtype=float)
        dna_dpa = np.array([ca * cpa, 0.0, -ca * spa], dtype=float)
        dna_dca = np.array([-sa * spa, ca, -sa * cpa], dtype=float)
        dnb_dpb = np.array([cb * cpb, 0.0, -cb * spb], dtype=float)
        dnb_dcb = np.array([-sb * spb, cb, -sb * cpb], dtype=float)

        dot_ab = float(np.dot(na, nb))
        dot_as = float(np.dot(na, s_a))
        dot_bs = float(np.dot(nb, s_b))

        c_ab = -self.j4_src * (1.0 - dot_ab * dot_ab) * dot_ab + c_lin
        dv_dna = c_ab * nb + (2.0 * self.g_nl * dot_as * (dot_bs * dot_bs)) * s_a
        dv_dnb = c_ab * na + (2.0 * self.g_nl * (dot_as * dot_as) * dot_bs) * s_b
        if h_a is not None:
            dv_dna = dv_dna - h_a
        if h_b is not None:
            dv_dnb = dv_dnb - h_b

        return np.array(
            [
                float(np.dot(dv_dna, dna_dpa)),
                float(np.dot(dv_dna, dna_dca)),
                float(np.dot(dv_dnb, dnb_dpb)),
                float(np.dot(dv_dnb, dnb_dcb)),
            ],
            dtype=float,
        )

    def _source_grad_hess(
        self,
        q0: np.ndarray,
        s_a: np.ndarray,
        s_b: np.ndarray,
        **src_kw: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        g0 = self._source_grad_analytic(q0, s_a, s_b, **src_kw)
        h_fd = 1e-6
        hess = np.empty((4, 4), dtype=float)
        qp = q0.copy()
        for j in range(4):
            qp[j] = q0[j] + h_fd
            gp = self._source_grad_analytic(qp, s_a, s_b, **src_kw)
            qp[j] = q0[j] - h_fd
            gm = self._source_grad_analytic(qp, s_a, s_b, **src_kw)
            qp[j] = q0[j]
            hess[:, j] = (gp - gm) / (2.0 * h_fd)
        hess = 0.5 * (hess + hess.T)
        return g0, hess

    def total_action(
        self,
        q_full: np.ndarray,
        s_a: np.ndarray,
        s_b: np.ndarray,
        **src_kw: Any,
    ) -> float:
        n_t = q_full.shape[0] - 1
        h = self.t_horizon / n_t
        bulk = float(np.sum(self._cell_action_vec(q_full[:-1], q_full[1:], h)))
        v0 = self._source_potential(q_full[0], s_a, s_b, **src_kw)
        return bulk + v0

    def solve(
        self,
        n_t: int,
        q_end: np.ndarray,
        s_a: np.ndarray,
        s_b: np.ndarray,
        tol: float = 1e-12,
        max_iter: int = 80,
        q_init: np.ndarray | None = None,
        **src_kw: Any,
    ) -> Dict[str, Any]:
        h = self.t_horizon / n_t
        if q_init is not None and q_init.shape == (n_t + 1, 4):
            q_full = q_init.copy().astype(float)
            q_full[n_t] = q_end
        else:
            q_full = np.repeat(q_end[None, :], n_t + 1, axis=0).astype(float)
        n_unk = 4 * n_t
        s_curr = self.total_action(q_full, s_a, s_b, **src_kw)
        grad_norm = float("inf")
        iters = 0
        reg_hint = 1e-3

        for it in range(1, max_iter + 1):
            iters = it
            g_cells, h_cells = self._cell_grad_hess(q_full[:-1], q_full[1:], h)
            g_v0, h_v0 = self._source_grad_hess(q_full[0], s_a, s_b, **src_kw)

            grad = np.zeros(n_unk, dtype=float)
            grad[0:4] += g_v0
            grad += g_cells[:, :4].ravel()
            if n_t > 1:
                grad[4:] += g_cells[:-1, 4:].ravel()

            grad_norm = float(np.max(np.abs(grad)))
            if grad_norm < tol:
                break

            ab = np.zeros((15, n_unk), dtype=float)
            diag_blocks = h_cells[:, :4, :4].copy()
            diag_blocks[0] += h_v0
            if n_t > 1:
                diag_blocks[1:] += h_cells[:-1, 4:, 4:]
            idx_k = np.arange(n_t) * 4
            for i in range(4):
                for j in range(4):
                    ab[7 + i - j, idx_k + j] = diag_blocks[:, i, j]
            if n_t > 1:
                idx_k0 = np.arange(n_t - 1) * 4
                idx_k1 = idx_k0 + 4
                u_blocks = h_cells[:-1, :4, 4:]
                l_blocks = h_cells[:-1, 4:, :4]
                for i in range(4):
                    for j in range(4):
                        ab[7 + i - j - 4, idx_k1 + j] = u_blocks[:, i, j]
                        ab[7 + i - j + 4, idx_k0 + j] = l_blocks[:, i, j]

            used_lm = False
            try:
                step = solve_banded((7, 7), ab, -grad, overwrite_ab=False, overwrite_b=False)
                slope = float(np.dot(grad, step))
            except np.linalg.LinAlgError:
                step = np.full(n_unk, np.nan)
                slope = 1.0

            g_norm_l2 = float(np.linalg.norm(grad))
            if (
                slope >= -1e-12 * g_norm_l2
                or not np.all(np.isfinite(step))
                or np.max(np.abs(step)) > 2.5
            ):
                used_lm = True
                reg = reg_hint
                for _ in range(18):
                    ab_reg = ab.copy()
                    ab_reg[7, :] += reg
                    try:
                        step_c = solve_banded((7, 7), ab_reg, -grad, overwrite_ab=True, overwrite_b=False)
                        slope_c = float(np.dot(grad, step_c))
                        if (
                            slope_c < 0.0
                            and np.all(np.isfinite(step_c))
                            and np.max(np.abs(step_c)) <= 2.5
                        ):
                            step = step_c
                            slope = slope_c
                            break
                    except np.linalg.LinAlgError:
                        pass
                    reg *= 3.0
                reg_hint = max(1e-4, reg * 0.5)
            else:
                reg_hint = max(1e-4, reg_hint * 0.3)

            alpha_ls = 1.0
            q_cand = q_full.copy()
            accepted = False
            for _ in range(25):
                q_cand[:n_t] = q_full[:n_t] + alpha_ls * step.reshape(n_t, 4)
                if np.max(np.abs(q_cand[:, [1, 3]])) < 1.50:
                    s_cand = self.total_action(q_cand, s_a, s_b, **src_kw)
                    if s_cand <= s_curr + 1e-4 * alpha_ls * slope or abs(s_cand - s_curr) < 1e-15:
                        q_full = q_cand
                        s_curr = s_cand
                        accepted = True
                        break
                alpha_ls *= 0.5
            if not accepted:
                q_full[:n_t] += alpha_ls * step.reshape(n_t, 4)
                s_curr = self.total_action(q_full, s_a, s_b, **src_kw)
            if used_lm and alpha_ls < 0.25:
                reg_hint = min(1e3, reg_hint * 3.0)

        g_cells = self._cell_grad_analytic(q_full[:-1], q_full[1:], h)
        g_v0 = self._source_grad_analytic(q_full[0], s_a, s_b, **src_kw)
        grad = np.zeros(n_unk, dtype=float)
        grad[0:4] += g_v0
        grad += g_cells[:, :4].ravel()
        if n_t > 1:
            grad[4:] += g_cells[:-1, 4:].ravel()
        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm > 1e-10:
            raise RuntimeError(f"Skyrme BVP Newton did not converge: grad_norm={grad_norm:.3e}")

        na0 = np.array(_unit_vec_s2(float(q_full[0, 0]), float(q_full[0, 1])), dtype=float)
        nb0 = np.array(_unit_vec_s2(float(q_full[0, 2]), float(q_full[0, 3])), dtype=float)
        return {
            "S_cl": float(s_curr),
            "q_full": q_full,
            "q0": q_full[0].copy(),
            "max_unit_norm_err": float(
                max(abs(np.linalg.norm(na0) - 1.0), abs(np.linalg.norm(nb0) - 1.0))
            ),
            "grad_inf_norm": grad_norm,
            "newton_iters": iters,
            "max_bend_rad": float(np.max(np.abs(q_full[0] - q_end))),
        }

    def solve_coplanar(
        self,
        n_t: int,
        psi_end: np.ndarray,
        s_a: np.ndarray,
        s_b: np.ndarray,
        tol: float = 1e-12,
        max_iter: int = 80,
        psi_init: np.ndarray | None = None,
        c_lin: float = 0.0,
        h_a: np.ndarray | None = None,
        h_b: np.ndarray | None = None,
    ) -> Dict[str, Any]:
        """Exact analytic-Hessian equatorial solver (chi_A === chi_B === 0 by exact
        chi -> -chi parity symmetry when s_A, s_B, h_A, h_B lie in the x-z plane)."""
        h = self.t_horizon / n_t
        if psi_init is not None and psi_init.shape == (n_t + 1, 2):
            p_full = psi_init.copy().astype(float)
            p_full[n_t] = psi_end
        else:
            p_full = np.repeat(psi_end[None, :], n_t + 1, axis=0).astype(float)

        def _v0_val_grad_hess(p0: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
            q0 = np.array([p0[0], 0.0, p0[1], 0.0], dtype=float)
            val = self._source_potential(q0, s_a, s_b, c_lin=c_lin, h_a=h_a, h_b=h_b)
            g4 = self._source_grad_analytic(q0, s_a, s_b, c_lin=c_lin, h_a=h_a, h_b=h_b)
            g2 = np.array([g4[0], g4[2]], dtype=float)
            h_fd = 1e-6
            h2 = np.empty((2, 2), dtype=float)
            for j, idx4 in enumerate((0, 2)):
                qp = q0.copy()
                qp[idx4] = q0[idx4] + h_fd
                gp = self._source_grad_analytic(qp, s_a, s_b, c_lin=c_lin, h_a=h_a, h_b=h_b)
                qp[idx4] = q0[idx4] - h_fd
                gm = self._source_grad_analytic(qp, s_a, s_b, c_lin=c_lin, h_a=h_a, h_b=h_b)
                h2[0, j] = (gp[0] - gm[0]) / (2.0 * h_fd)
                h2[1, j] = (gp[2] - gm[2]) / (2.0 * h_fd)
            h2 = 0.5 * (h2 + h2.T)
            return val, g2, h2

        def _act(pf: np.ndarray) -> float:
            pm = 0.5 * (pf[:-1] + pf[1:])
            vm = (pf[1:] - pf[:-1]) / h
            va2 = vm[:, 0] * vm[:, 0]
            vb2 = vm[:, 1] * vm[:, 1]
            sd = np.sin(pm[:, 0] - pm[:, 1])
            bulk = float(
                h
                * np.sum(
                    0.5 * self.inertia * (va2 + vb2)
                    + 0.25 * self.kappa_4 * (va2 * va2 + vb2 * vb2)
                    + 0.25 * self.g_bulk * (sd * sd)
                )
            )
            q0 = np.array([pf[0, 0], 0.0, pf[0, 1], 0.0], dtype=float)
            return bulk + self._source_potential(q0, s_a, s_b, c_lin=c_lin, h_a=h_a, h_b=h_b)

        n_unk = 2 * n_t
        s_curr = _act(p_full)
        reg_hint = 1e-3
        iters = 0
        idx_k = np.arange(n_t) * 2
        idx_k0 = np.arange(max(n_t - 1, 0)) * 2
        idx_k1 = idx_k0 + 2

        for it in range(1, max_iter + 1):
            iters = it
            pm = 0.5 * (p_full[:-1] + p_full[1:])
            vm = (p_full[1:] - p_full[:-1]) / h
            va, vb = vm[:, 0], vm[:, 1]
            d2 = 2.0 * (pm[:, 0] - pm[:, 1])
            lq_a = 0.25 * self.g_bulk * np.sin(d2)
            lv_a = (self.inertia + self.kappa_4 * (va * va)) * va
            lv_b = (self.inertia + self.kappa_4 * (vb * vb)) * vb

            half_h = 0.5 * h
            gl_a = half_h * lq_a - lv_a
            gl_b = -half_h * lq_a - lv_b
            gr_a = half_h * lq_a + lv_a
            gr_b = -half_h * lq_a + lv_b

            _, g_v0, h_v0 = _v0_val_grad_hess(p_full[0])
            grad = np.zeros(n_unk, dtype=float)
            grad[0::2] = gl_a
            grad[1::2] = gl_b
            grad[0] += g_v0[0]
            grad[1] += g_v0[1]
            if n_t > 1:
                grad[2::2] += gr_a[:-1]
                grad[3::2] += gr_b[:-1]

            grad_norm = float(np.max(np.abs(grad)))
            if grad_norm < tol:
                break

            # Exact analytic 2x2 cell Hessian blocks
            q_c = (0.125 * h * self.g_bulk) * np.cos(d2)
            va_c = (self.inertia + 3.0 * self.kappa_4 * (va * va)) / h
            vb_c = (self.inertia + 3.0 * self.kappa_4 * (vb * vb)) / h

            d00 = q_c + va_c
            d11 = q_c + vb_c
            d01 = -q_c
            if n_t > 1:
                d00[1:] += q_c[:-1] + va_c[:-1]
                d11[1:] += q_c[:-1] + vb_c[:-1]
                d01[1:] += -q_c[:-1]
            d00[0] += h_v0[0, 0]
            d11[0] += h_v0[1, 1]
            d01[0] += h_v0[0, 1]

            # Banded matrix bandwidth (3, 3) -> shape (7, n_unk)
            ab = np.zeros((7, n_unk), dtype=float)
            ab[3, idx_k] = d00
            ab[3, idx_k + 1] = d11
            ab[2, idx_k + 1] = d01
            ab[4, idx_k] = d01
            if n_t > 1:
                u00 = q_c[:-1] - va_c[:-1]
                u11 = q_c[:-1] - vb_c[:-1]
                u01 = -q_c[:-1]
                ab[1, idx_k1] = u00
                ab[1, idx_k1 + 1] = u11
                ab[0, idx_k1 + 1] = u01
                ab[2, idx_k1] = u01
                ab[5, idx_k0] = u00
                ab[5, idx_k0 + 1] = u11
                ab[4, idx_k0 + 1] = u01
                ab[6, idx_k0] = u01

            used_lm = False
            try:
                step = solve_banded((3, 3), ab, -grad, overwrite_ab=False, overwrite_b=False)
                slope = float(np.dot(grad, step))
            except np.linalg.LinAlgError:
                step = np.full(n_unk, np.nan)
                slope = 1.0

            g_norm_l2 = float(np.linalg.norm(grad))
            if (
                slope >= -1e-12 * g_norm_l2
                or not np.all(np.isfinite(step))
                or np.max(np.abs(step)) > 2.5
            ):
                used_lm = True
                reg = reg_hint
                for _ in range(18):
                    ab_reg = ab.copy()
                    ab_reg[3, :] += reg
                    try:
                        step_c = solve_banded((3, 3), ab_reg, -grad, overwrite_ab=True, overwrite_b=False)
                        slope_c = float(np.dot(grad, step_c))
                        if (
                            slope_c < 0.0
                            and np.all(np.isfinite(step_c))
                            and np.max(np.abs(step_c)) <= 2.5
                        ):
                            step = step_c
                            slope = slope_c
                            break
                    except np.linalg.LinAlgError:
                        pass
                    reg *= 3.0
                reg_hint = max(1e-4, reg * 0.5)
            else:
                reg_hint = max(1e-4, reg_hint * 0.3)

            alpha_ls = 1.0
            p_cand = p_full.copy()
            accepted = False
            for _ in range(25):
                p_cand[:n_t] = p_full[:n_t] + alpha_ls * step.reshape(n_t, 2)
                s_cand = _act(p_cand)
                if s_cand <= s_curr + 1e-4 * alpha_ls * slope or abs(s_cand - s_curr) < 1e-15:
                    p_full = p_cand
                    s_curr = s_cand
                    accepted = True
                    break
                alpha_ls *= 0.5
            if not accepted:
                p_full[:n_t] += alpha_ls * step.reshape(n_t, 2)
                s_curr = _act(p_full)
            if used_lm and alpha_ls < 0.25:
                reg_hint = min(1e3, reg_hint * 3.0)

        # Final gradient residual check
        pm = 0.5 * (p_full[:-1] + p_full[1:])
        vm = (p_full[1:] - p_full[:-1]) / h
        lq_a = 0.25 * self.g_bulk * np.sin(2.0 * (pm[:, 0] - pm[:, 1]))
        lv_a = (self.inertia + self.kappa_4 * (vm[:, 0] ** 2)) * vm[:, 0]
        lv_b = (self.inertia + self.kappa_4 * (vm[:, 1] ** 2)) * vm[:, 1]
        q0_f = np.array([p_full[0, 0], 0.0, p_full[0, 1], 0.0], dtype=float)
        g4_f = self._source_grad_analytic(q0_f, s_a, s_b, c_lin=c_lin, h_a=h_a, h_b=h_b)
        grad = np.zeros(n_unk, dtype=float)
        grad[0::2] = 0.5 * h * lq_a - lv_a
        grad[1::2] = -0.5 * h * lq_a - lv_b
        grad[0] += g4_f[0]
        grad[1] += g4_f[2]
        if n_t > 1:
            grad[2::2] += (0.5 * h * lq_a + lv_a)[:-1]
            grad[3::2] += (-0.5 * h * lq_a + lv_b)[:-1]
        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm > 1e-10:
            raise RuntimeError(f"Coplanar Skyrme BVP Newton did not converge: grad_norm={grad_norm:.3e}")

        return {
            "S_cl": float(s_curr),
            "psi_full": p_full,
            "grad_inf_norm": grad_norm,
            "newton_iters": iters,
        }


def _run_part_a1_nonlinear_skyrme_bvp() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Part A1: 3-grid (N_t in {40, 80, 160}) nonlinear Skyrme/Euler rotor BVP."""
    bvp = _NonlinearSkyrmeRotorBVP(
        inertia=1.6,
        kappa_4=0.65,
        mu_y2=0.45,
        g_bulk=0.35,
        j4_src=0.90,
        g_nl=1.80,
        t_horizon=1.0,
    )

    grids = (40, 80, 160)
    q_end_3d = np.array([0.0, 0.28, 0.25 * math.pi, -0.32], dtype=float)
    s_a_3d = np.array(_unit_vec_s2(0.15, 0.12), dtype=float)
    s_b_3d = np.array(_unit_vec_s2(0.25 * math.pi - 0.10, -0.18), dtype=float)

    sol_3d: Dict[int, Dict[str, Any]] = {}
    q_prev_3d: np.ndarray | None = None
    for nt in grids:
        q_seed = _prolong_q(q_prev_3d, nt) if q_prev_3d is not None else None
        sol_3d[nt] = bvp.solve(nt, q_end_3d, s_a_3d, s_b_3d, q_init=q_seed)
        q_prev_3d = sol_3d[nt]["q_full"]

    p_3d_action = _richardson_order_3grid(sol_3d[40]["S_cl"], sol_3d[80]["S_cl"], sol_3d[160]["S_cl"])
    p_3d_psiA = _richardson_order_3grid(float(sol_3d[40]["q0"][0]), float(sol_3d[80]["q0"][0]), float(sol_3d[160]["q0"][0]))
    p_3d_chiA = _richardson_order_3grid(float(sol_3d[40]["q0"][1]), float(sol_3d[80]["q0"][1]), float(sol_3d[160]["q0"][1]))
    p_3d_psiB = _richardson_order_3grid(float(sol_3d[40]["q0"][2]), float(sol_3d[80]["q0"][2]), float(sol_3d[160]["q0"][2]))
    p_3d_chiB = _richardson_order_3grid(float(sol_3d[40]["q0"][3]), float(sol_3d[80]["q0"][3]), float(sol_3d[160]["q0"][3]))

    e_mat, a_mat, b_mat = _positive_chsh_strategies_8()
    s_pair_vecs: List[Tuple[np.ndarray, np.ndarray]] = []
    for x_b, y_b in SETTING_PAIRS:
        sa_k = np.array(_unit_vec_s2(CHSH_ALPHAS[x_b], 0.0), dtype=float)
        sb_k = np.array(_unit_vec_s2(CHSH_BETAS[y_b], 0.0), dtype=float)
        s_pair_vecs.append((sa_k, sb_k))

    s_tables_by_grid: Dict[int, np.ndarray] = {}
    q_tables_by_grid: Dict[int, Dict[Tuple[int, int], np.ndarray]] = {}
    max_grad_by_grid: Dict[str, float] = {}
    max_bend_by_grid: Dict[str, float] = {}

    prev_nt: int | None = None
    for nt in grids:
        s_mat = np.zeros((4, 8), dtype=float)
        q_map: Dict[Tuple[int, int], np.ndarray] = {}
        max_g = 0.0
        max_b = 0.0
        for u, (x, y) in enumerate(SETTING_PAIRS):
            q_end = np.array([CHSH_ALPHAS[x], 0.0, CHSH_BETAS[y], 0.0], dtype=float)
            for k in range(4):
                sa_k, sb_k = s_pair_vecs[k]
                q_seed = (
                    _prolong_q(q_tables_by_grid[prev_nt][(u, k)], nt)
                    if prev_nt is not None
                    else None
                )
                res = bvp.solve(nt, q_end, sa_k, sb_k, q_init=q_seed)
                s_mat[u, 2 * k] = res["S_cl"]
                s_mat[u, 2 * k + 1] = res["S_cl"]
                q_map[(u, k)] = res["q_full"]
                max_g = max(max_g, res["grad_inf_norm"])
                max_b = max(max_b, res["max_bend_rad"])
        s_tables_by_grid[nt] = s_mat
        q_tables_by_grid[nt] = q_map
        max_grad_by_grid[str(nt)] = float(max_g)
        max_bend_by_grid[str(nt)] = float(max_b)
        prev_nt = nt

    d2s_40 = s_tables_by_grid[40][0] + s_tables_by_grid[40][3] - s_tables_by_grid[40][1] - s_tables_by_grid[40][2]
    d2s_80 = s_tables_by_grid[80][0] + s_tables_by_grid[80][3] - s_tables_by_grid[80][1] - s_tables_by_grid[80][2]
    d2s_160 = s_tables_by_grid[160][0] + s_tables_by_grid[160][3] - s_tables_by_grid[160][1] - s_tables_by_grid[160][2]

    p_chsh_d2s = _richardson_order_3grid(float(d2s_40[0]), float(d2s_80[0]), float(d2s_160[0]))
    p_chsh_s00 = _richardson_order_3grid(
        float(s_tables_by_grid[40][0, 0]),
        float(s_tables_by_grid[80][0, 0]),
        float(s_tables_by_grid[160][0, 0]),
    )

    s_fine = s_tables_by_grid[160]
    beta_tsir = float(
        brentq(
            lambda b: float(np.sum(e_mat * _boltzmann_from_actions(s_fine, b)[0])) - S_TSIRELSON,
            0.0,
            10.0,
            xtol=1e-14,
        )
    )
    p_tsir, z_tsir = _boltzmann_from_actions(s_fine, beta_tsir)
    metrics_tsir = _ensemble_metrics(p_tsir, e_mat, a_mat, b_mat)

    cr_vec = (p_tsir[0] * p_tsir[3]) / (p_tsir[1] * p_tsir[2])
    cr_spread = float(np.max(cr_vec) / np.min(cr_vec))
    d2s_spread = float(np.ptp(d2s_160))

    q_hall = (4.0 - S_TSIRELSON) / 16.0
    r_hall = (S_TSIRELSON + 4.0) / 48.0
    i_hall_analytic = float(
        2.0 * q_hall * math.log2(8.0 * q_hall) + 6.0 * r_hall * math.log2(8.0 * r_hall)
    )
    m_l1_hall_analytic = float((S_TSIRELSON - 2.0) / 3.0)

    rhs_w = math.sqrt((1.0 - 1.0 / math.sqrt(2.0)) / 2.0)
    w_fac = rhs_w / (1.0 - rhs_w)
    z_fac = 2.0 * (w_fac**2 + 2.0 * w_fac + 1.0)
    p_fac_row = np.array([w_fac**2, w_fac**2, w_fac, w_fac, w_fac, w_fac, 1.0, 1.0]) / z_fac
    i_ng_iv_59_fac = float(np.sum(p_fac_row * np.log2(8.0 * p_fac_row)))

    # Stiff-inertia sweep (I in {1.6, 5.0, 20.0}) reusing I=1.6 N_t=80 solution & warm-starting
    stiff_sweep: List[Dict[str, float]] = []
    q_stiff_prev = q_tables_by_grid[80]
    for i_val in (1.6, 5.0, 20.0):
        if i_val == 1.6:
            s_tab = s_tables_by_grid[80]
        else:
            bvp_i = _NonlinearSkyrmeRotorBVP(
                inertia=i_val,
                kappa_4=0.65,
                mu_y2=0.45,
                g_bulk=0.35,
                j4_src=0.90,
                g_nl=1.80,
            )
            s_tab = np.zeros((4, 8), dtype=float)
            q_next: Dict[Tuple[int, int], np.ndarray] = {}
            for u, (x, y) in enumerate(SETTING_PAIRS):
                q_end = np.array([CHSH_ALPHAS[x], 0.0, CHSH_BETAS[y], 0.0], dtype=float)
                for k in range(4):
                    res_i = bvp_i.solve(
                        80, q_end, *s_pair_vecs[k], q_init=q_stiff_prev[(u, k)]
                    )
                    s_tab[u, 2 * k] = res_i["S_cl"]
                    s_tab[u, 2 * k + 1] = res_i["S_cl"]
                    q_next[(u, k)] = res_i["q_full"]
            q_stiff_prev = q_next
        b_i = float(
            brentq(
                lambda b: float(np.sum(e_mat * _boltzmann_from_actions(s_tab, b)[0])) - S_TSIRELSON,
                0.0,
                20.0,
                xtol=1e-13,
            )
        )
        p_i, _ = _boltzmann_from_actions(s_tab, b_i)
        m_i = _ensemble_metrics(p_i, e_mat, a_mat, b_mat)
        stiff_sweep.append(
            {
                "inertia": float(i_val),
                "beta_tsir": b_i,
                "I_lambda_AB_bits": float(m_i["I_lambda_AB_bits"]),
                "gap_above_hall_bits": float(m_i["I_lambda_AB_bits"] - i_hall_analytic),
                "hall_M_L1": float(m_i["hall_M_L1"]),
            }
        )

    assert 1.98 < p_3d_action < 2.02
    assert 1.98 < p_chsh_d2s < 2.02
    assert metrics_tsir["I_lambda_AB_bits"] < i_ng_iv_59_fac - 0.02
    assert metrics_tsir["I_lambda_AB_bits"] - i_hall_analytic < 2e-6
    assert metrics_tsir["max_signaling_dP"] < 1e-14

    public_out = {
        "classification": "CLASSICAL_BVP_SOLVER",
        "grids_Nt": list(grids),
        "bvp_3d_noncoplanar_convergence": {
            "S_cl_40": float(sol_3d[40]["S_cl"]),
            "S_cl_80": float(sol_3d[80]["S_cl"]),
            "S_cl_160": float(sol_3d[160]["S_cl"]),
            "order_p_S_cl": p_3d_action,
            "order_p_psiA0": p_3d_psiA,
            "order_p_chiA0": p_3d_chiA,
            "order_p_psiB0": p_3d_psiB,
            "order_p_chiB0": p_3d_chiB,
            "max_bend_rad_160": float(sol_3d[160]["max_bend_rad"]),
            "max_grad_inf_160": float(sol_3d[160]["grad_inf_norm"]),
            "max_unit_norm_err": float(sol_3d[160]["max_unit_norm_err"]),
        },
        "bvp_chsh_convergence": {
            "order_p_S00": p_chsh_s00,
            "order_p_Delta2S": p_chsh_d2s,
            "max_grad_inf_by_grid": max_grad_by_grid,
            "max_bend_rad_by_grid": max_bend_by_grid,
        },
        "non_additivity_and_ng_iv_59_break": {
            "Delta2_S_cl_160": [float(x) for x in d2s_160],
            "Delta2_S_cl_ptp": d2s_spread,
            "beta_eff_tsirelson": beta_tsir,
            "S_chsh": float(metrics_tsir["S_chsh"]),
            "Z_alpha_beta": [float(z) for z in z_tsir],
            "Z_ptp": float(np.ptp(z_tsir)),
            "fine_tuned_signaling_dP": float(metrics_tsir["max_signaling_dP"]),
            "cross_ratio_by_lam": [float(x) for x in cr_vec],
            "cross_ratio_max_over_min": cr_spread,
            "I_bvp_bits": float(metrics_tsir["I_lambda_AB_bits"]),
            "I_ng_iv_59_factorized_bits": i_ng_iv_59_fac,
            "I_hall_universal_floor_bits": i_hall_analytic,
            "gap_above_hall_bits": float(metrics_tsir["I_lambda_AB_bits"] - i_hall_analytic),
            "M_L1_bvp": float(metrics_tsir["hall_M_L1"]),
            "M_L1_hall_floor": m_l1_hall_analytic,
            "breaks_NG_IV_59_factorized_obstruction": bool(
                metrics_tsir["I_lambda_AB_bits"] < i_ng_iv_59_fac - 0.02
            ),
        },
        "stiff_inertia_convergence_to_hall": stiff_sweep,
    }
    internal_state = {
        "bvp": bvp,
        "s_fine": s_fine,
        "beta_tsir": beta_tsir,
        "s_pair_vecs": s_pair_vecs,
        "q_40": q_tables_by_grid[40],
    }
    return public_out, internal_state


def _run_part_a2_wood_spekkens_nogo(a1_state: Dict[str, Any]) -> Dict[str, Any]:
    """Part A2 (NG-IV.61): Wood-Spekkens Measure-Zero Fine-Tuning No-Go."""
    e_mat, a_mat, b_mat = _positive_chsh_strategies_8()

    # 1. Exact SymPy 0-residual proof of full-rank-4 signaling Jacobian
    S_sym, beta_sym = sp.symbols("S beta_eff", positive=True)
    q_s = (4 - S_sym) / 16
    r_s = (S_sym + 4) / 48

    P0_sym = sp.Matrix(4, 8, lambda u, lam: q_s if (lam // 2) == u else r_s)
    etas = sp.symbols("eta0:8", real=True)
    dP_deps = sp.Matrix(4, 8, lambda u, lam: 0)
    for u in range(4):
        mean_eta_u = sum(P0_sym[u, j] * etas[j] for j in range(8))
        for lam in range(8):
            dP_deps[u, lam] = sp.expand(-beta_sym * P0_sym[u, lam] * (etas[lam] - mean_eta_u))

    d_mA = [sum(int(a_mat[u, j]) * dP_deps[u, j] for j in range(8)) for u in range(4)]
    d_mB = [sum(int(b_mat[u, j]) * dP_deps[u, j] for j in range(8)) for u in range(4)]
    d_dp_vec = sp.Matrix(
        [
            sp.expand(sp.Rational(1, 2) * (d_mA[0] - d_mA[1])),
            sp.expand(sp.Rational(1, 2) * (d_mA[2] - d_mA[3])),
            sp.expand(sp.Rational(1, 2) * (d_mB[0] - d_mB[2])),
            sp.expand(sp.Rational(1, 2) * (d_mB[1] - d_mB[3])),
        ]
    )

    J_prior_sym = d_dp_vec.jacobian(etas)
    dk_syms = sp.symbols("d0:4", real=True)
    sub_odd: Dict[sp.Symbol, sp.Expr] = {}
    for k in range(4):
        sub_odd[etas[2 * k]] = dk_syms[k]
        sub_odd[etas[2 * k + 1]] = -dk_syms[k]
    J_odd_sym = d_dp_vec.subs(sub_odd).jacobian(dk_syms)

    pref_sym = sp.factor(beta_sym * (r_s - q_s))
    res_pref = sp.expand(pref_sym - beta_sym * (S_sym - 2) / 12)
    M_int = J_odd_sym.applyfunc(lambda ex: sp.cancel(ex / pref_sym))
    det_M_int = sp.cancel(M_int.det())
    det_J_odd = sp.factor(J_odd_sym.det())
    res_det_J_odd = sp.expand(det_J_odd - 2 * (beta_sym * (S_sym - 2) / 12) ** 4)

    gram_M = sp.simplify(M_int * M_int.T)
    eigs_gram = sorted(gram_M.eigenvals().keys(), key=lambda x: float(x))
    res_det_gram = sp.simplify(gram_M.det() - 4)
    frob_sq = sp.simplify(sum(x**2 for x in J_prior_sym))
    res_frob_sq = sp.simplify(frob_sq - beta_sym**2 * (S_sym - 2) ** 2 / 36)

    th_sym, c_sym, b_sym = sp.symbols("theta c_mix b_bias", real=True)
    p_cont_sym = 1 / (1 + sp.exp(-2 * (c_sym * sp.cos(th_sym) + b_sym)))
    dp_dth_sym = sp.simplify(sp.diff(p_cont_sym, th_sym))
    res_dp_dth = sp.simplify(dp_dth_sym + 2 * c_sym * sp.sin(th_sym) * p_cont_sym * (1 - p_cont_sym))
    d2p_at_0 = sp.simplify(sp.diff(p_cont_sym, th_sym, 2).subs(th_sym, 0))
    p0_cont = p_cont_sym.subs(th_sym, 0)
    res_d2p_0 = sp.simplify(d2p_at_0 + 2 * c_sym * p0_cont * (1 - p0_cont))

    sympy_all_zero = all(
        expr == 0
        for expr in (res_pref, res_det_J_odd, res_det_gram, res_frob_sq, res_dp_dth, res_d2p_0)
    )
    assert sympy_all_zero
    assert abs(int(det_M_int)) == 2

    # 2. Numerical Jacobian & physical sensitivities on the nonlinear Skyrme BVP
    s_fine: np.ndarray = a1_state["s_fine"]
    beta_tsir: float = a1_state["beta_tsir"]
    bvp: _NonlinearSkyrmeRotorBVP = a1_state["bvp"]
    s_pair_vecs: List[Tuple[np.ndarray, np.ndarray]] = a1_state["s_pair_vecs"]
    q_40: Dict[Tuple[int, int], np.ndarray] = a1_state["q_40"]

    def _dp_of_s_and_beta(s_mat: np.ndarray, beta_val: float) -> np.ndarray:
        p_c, _ = _boltzmann_from_actions(s_mat, beta_val)
        return _ensemble_metrics(p_c, e_mat, a_mat, b_mat)["dp_vec"]

    h_fd = 1e-6
    j_bvp_prior = np.zeros((4, 8), dtype=float)
    for j in range(8):
        s_p = s_fine.copy()
        s_m = s_fine.copy()
        s_p[:, j] += h_fd
        s_m[:, j] -= h_fd
        j_bvp_prior[:, j] = (
            _dp_of_s_and_beta(s_p, beta_tsir) - _dp_of_s_and_beta(s_m, beta_tsir)
        ) / (2.0 * h_fd)
    sv_bvp_prior = np.linalg.svd(j_bvp_prior, compute_uv=False)
    rank_bvp_prior = int(np.sum(sv_bvp_prior > 1e-8))
    assert rank_bvp_prior == 4

    j_sym_eval = np.array(
        J_prior_sym.subs({S_sym: S_TSIRELSON, beta_sym: beta_tsir}).evalf(), dtype=float
    )
    sv_hall_sym = np.linalg.svd(j_sym_eval, compute_uv=False)

    # Warm-started physical BVP sensitivity table at N_t = 24 using exact analytic-Hessian
    # equatorial solver (verified against full 4-DOF S^2 x S^2 solver to < 1e-14)
    nt_pert = 24
    s_24 = np.zeros((4, 8), dtype=float)
    psi_base_24: Dict[Tuple[int, int], np.ndarray] = {}
    for u, (x, y) in enumerate(SETTING_PAIRS):
        psi_end = np.array([CHSH_ALPHAS[x], CHSH_BETAS[y]], dtype=float)
        for k in range(4):
            q_seed4 = _prolong_q(q_40[(u, k)], nt_pert)
            psi_seed = q_seed4[:, [0, 2]]
            res_k = bvp.solve_coplanar(nt_pert, psi_end, *s_pair_vecs[k], psi_init=psi_seed)
            s_24[u, 2 * k] = res_k["S_cl"]
            s_24[u, 2 * k + 1] = res_k["S_cl"]
            psi_base_24[(u, k)] = res_k["psi_full"]
    # Explicit exactness cross-check: 4-DOF S^2 x S^2 solve vs coplanar analytic-Hessian solve
    _q_chk4 = bvp.solve(
        nt_pert,
        np.array([CHSH_ALPHAS[0], 0.0, CHSH_BETAS[0], 0.0], dtype=float),
        *s_pair_vecs[0],
        h_a=0.22 * s_pair_vecs[0][0],
        h_b=0.22 * s_pair_vecs[0][1],
    )
    _q_chk2 = bvp.solve_coplanar(
        nt_pert,
        np.array([CHSH_ALPHAS[0], CHSH_BETAS[0]], dtype=float),
        *s_pair_vecs[0],
        psi_init=psi_base_24[(0, 0)],
        h_a=0.22 * s_pair_vecs[0][0],
        h_b=0.22 * s_pair_vecs[0][1],
    )
    assert abs(_q_chk4["S_cl"] - _q_chk2["S_cl"]) < 1e-14

    beta_24 = float(
        brentq(
            lambda b: float(np.sum(e_mat * _boltzmann_from_actions(s_24, b)[0])) - S_TSIRELSON,
            0.0,
            10.0,
            xtol=1e-13,
        )
    )

    h_phys = 1e-4
    j_phys_dipolar = np.zeros((4, 4), dtype=float)
    for k in range(4):
        sa_k, sb_k = s_pair_vecs[k]
        s_p = s_24.copy()
        s_m = s_24.copy()
        for u, (x, y) in enumerate(SETTING_PAIRS):
            psi_end = np.array([CHSH_ALPHAS[x], CHSH_BETAS[y]], dtype=float)
            p_sd = psi_base_24[(u, k)]
            r_pp = bvp.solve_coplanar(
                nt_pert, psi_end, sa_k, sb_k, psi_init=p_sd, h_a=+h_phys * sa_k, h_b=+h_phys * sb_k
            )["S_cl"]
            r_pm = bvp.solve_coplanar(
                nt_pert, psi_end, sa_k, sb_k, psi_init=p_sd, h_a=-h_phys * sa_k, h_b=-h_phys * sb_k
            )["S_cl"]
            s_p[u, 2 * k] = r_pp
            s_p[u, 2 * k + 1] = r_pm
            s_m[u, 2 * k] = r_pm
            s_m[u, 2 * k + 1] = r_pp
        j_phys_dipolar[:, k] = (
            _dp_of_s_and_beta(s_p, beta_24) - _dp_of_s_and_beta(s_m, beta_24)
        ) / (2.0 * h_phys)
    sv_phys_dipolar = np.linalg.svd(j_phys_dipolar, compute_uv=False)
    rank_phys_dipolar = int(np.sum(sv_phys_dipolar > 1e-6))
    assert rank_phys_dipolar == 4

    s_clin_p = np.zeros((4, 8), dtype=float)
    s_clin_m = np.zeros((4, 8), dtype=float)
    for u, (x, y) in enumerate(SETTING_PAIRS):
        psi_end = np.array([CHSH_ALPHAS[x], CHSH_BETAS[y]], dtype=float)
        for k in range(4):
            sa_k, sb_k = s_pair_vecs[k]
            p_sd = psi_base_24[(u, k)]
            r_p = bvp.solve_coplanar(nt_pert, psi_end, sa_k, sb_k, psi_init=p_sd, c_lin=+h_phys)["S_cl"]
            r_m = bvp.solve_coplanar(nt_pert, psi_end, sa_k, sb_k, psi_init=p_sd, c_lin=-h_phys)["S_cl"]
            s_clin_p[u, 2 * k] = r_p
            s_clin_p[u, 2 * k + 1] = r_m
            s_clin_m[u, 2 * k] = r_m
            s_clin_m[u, 2 * k + 1] = r_p
    sens_clin = float(
        np.linalg.norm(
            (_dp_of_s_and_beta(s_clin_p, beta_24) - _dp_of_s_and_beta(s_clin_m, beta_24))
            / (2.0 * h_phys)
        )
    )
    assert sens_clin > 1e-2

    # Asymmetric fine-tuned physical BVP (5-eq Newton -> zero signaling & |S|=2*sqrt(2))
    dip_base = np.array([0.22, -0.17, 0.19, -0.15], dtype=float)
    s_dip_24 = np.zeros((4, 8), dtype=float)
    psi_dip_24: Dict[Tuple[int, int], np.ndarray] = {}
    for u, (x, y) in enumerate(SETTING_PAIRS):
        psi_end = np.array([CHSH_ALPHAS[x], CHSH_BETAS[y]], dtype=float)
        for lam in range(8):
            k = lam // 2
            ps = 1.0 if (lam % 2 == 0) else -1.0
            sa_k, sb_k = s_pair_vecs[k]
            res_l = bvp.solve_coplanar(
                nt_pert,
                psi_end,
                sa_k,
                sb_k,
                psi_init=psi_base_24[(u, k)],
                h_a=ps * dip_base[k] * sa_k,
                h_b=ps * dip_base[k] * sb_k,
            )
            s_dip_24[u, lam] = res_l["S_cl"]
            psi_dip_24[(u, lam)] = res_l["psi_full"]

    def _res_5eq(theta_5: np.ndarray) -> np.ndarray:
        d_ct_v = theta_5[:4]
        b_v = float(theta_5[4])
        s_t = s_dip_24.copy()
        for k in range(4):
            s_t[:, 2 * k] += d_ct_v[k]
            s_t[:, 2 * k + 1] -= d_ct_v[k]
        p_c, _ = _boltzmann_from_actions(s_t, b_v)
        m_c = _ensemble_metrics(p_c, e_mat, a_mat, b_mat)
        return np.concatenate([m_c["dp_vec"], [m_c["S_chsh"] - S_TSIRELSON]])

    theta_ft = np.array([0.0, 0.0, 0.0, 0.0, beta_24], dtype=float)
    for _ in range(15):
        r0 = _res_5eq(theta_ft)
        if np.max(np.abs(r0)) < 1e-14:
            break
        jac_5 = np.zeros((5, 5), dtype=float)
        for j in range(5):
            e_j = np.zeros(5)
            e_j[j] = 1e-6
            jac_5[:, j] = (_res_5eq(theta_ft + e_j) - _res_5eq(theta_ft - e_j)) / 2e-6
        theta_ft -= np.linalg.solve(jac_5, r0)
    assert np.max(np.abs(_res_5eq(theta_ft))) < 1e-13

    d_ct = theta_ft[:4]
    beta_asym = float(theta_ft[4])
    s_asym_ft = s_dip_24.copy()
    for k in range(4):
        s_asym_ft[:, 2 * k] += d_ct[k]
        s_asym_ft[:, 2 * k + 1] -= d_ct[k]
    p_asym_ft, _ = _boltzmann_from_actions(s_asym_ft, beta_asym)
    m_asym_ft = _ensemble_metrics(p_asym_ft, e_mat, a_mat, b_mat)
    assert m_asym_ft["max_signaling_dP"] < 1e-13
    assert abs(m_asym_ft["S_chsh"] - S_TSIRELSON) < 1e-12

    h_b = 1e-6
    d_dp_dbeta = (
        _dp_of_s_and_beta(s_asym_ft, beta_asym + h_b)
        - _dp_of_s_and_beta(s_asym_ft, beta_asym - h_b)
    ) / (2.0 * h_b)
    sens_temp_beta = float(np.linalg.norm(d_dp_dbeta))
    assert sens_temp_beta > 1e-3

    def _dp_of_angle_shift(d_alpha0: float) -> np.ndarray:
        s_t = s_asym_ft.copy()
        for u in (0, 1):
            x, y = SETTING_PAIRS[u]
            psi_end = np.array([CHSH_ALPHAS[x] + d_alpha0, CHSH_BETAS[y]], dtype=float)
            for lam in range(8):
                k = lam // 2
                ps = 1.0 if (lam % 2 == 0) else -1.0
                sa_k, sb_k = s_pair_vecs[k]
                res_l = bvp.solve_coplanar(
                    nt_pert,
                    psi_end,
                    sa_k,
                    sb_k,
                    psi_init=psi_dip_24[(u, lam)],
                    h_a=ps * dip_base[k] * sa_k,
                    h_b=ps * dip_base[k] * sb_k,
                )
                s_t[u, lam] = res_l["S_cl"] + ps * d_ct[k]
        return _dp_of_s_and_beta(s_t, beta_asym)

    h_ang = 1e-3
    d_dp_dalpha0 = (_dp_of_angle_shift(h_ang) - _dp_of_angle_shift(-h_ang)) / (2.0 * h_ang)
    sens_analyzer_angle = float(np.linalg.norm(d_dp_dalpha0))
    assert sens_analyzer_angle > 1e-3

    # 3. 50-draw random smooth perturbation sweep at eps in {0.01, 0.05, 0.20}
    rng = np.random.default_rng(MASTER_SEED)
    n_draws = 50
    dirs_s = rng.normal(0.0, 1.0, size=(n_draws, 4, 8))
    dirs_s /= np.linalg.norm(dirs_s.reshape(n_draws, -1), axis=1)[:, None, None]
    dirs_beta = rng.normal(0.0, 1.0, size=n_draws)
    dirs_prior = rng.normal(0.0, 1.0, size=(n_draws, 8))
    dirs_prior /= np.linalg.norm(dirs_prior, axis=1)[:, None]

    pert_sweep: Dict[str, Any] = {}
    for eps in (0.01, 0.05, 0.20):
        max_dp_gen = []
        l2_dp_gen = []
        max_dp_prior = []
        l2_dp_prior = []
        for idx in range(n_draws):
            dp_g = _dp_of_s_and_beta(
                s_fine + eps * dirs_s[idx], beta_tsir * (1.0 + eps * 0.2 * dirs_beta[idx])
            )
            max_dp_gen.append(float(np.max(np.abs(dp_g))))
            l2_dp_gen.append(float(np.linalg.norm(dp_g)))

            dp_p = _dp_of_s_and_beta(s_fine + eps * dirs_prior[idx][None, :], beta_tsir)
            max_dp_prior.append(float(np.max(np.abs(dp_p))))
            l2_dp_prior.append(float(np.linalg.norm(dp_p)))

        pert_sweep[f"eps_{eps:.2f}"] = {
            "epsilon": float(eps),
            "n_draws": n_draws,
            "generic_action_perturbation": {
                "mean_max_dP": float(np.mean(max_dp_gen)),
                "median_max_dP": float(np.median(max_dp_gen)),
                "max_dP": float(np.max(max_dp_gen)),
                "min_dP": float(np.min(max_dp_gen)),
                "mean_l2_dP_over_eps": float(np.mean(l2_dp_gen) / eps),
                "fraction_signaling_gt_1e4": float(np.mean(np.array(max_dp_gen) > 1e-4)),
            },
            "source_prior_only_perturbation": {
                "mean_max_dP": float(np.mean(max_dp_prior)),
                "max_dP": float(np.max(max_dp_prior)),
                "mean_l2_dP_over_eps": float(np.mean(l2_dp_prior) / eps),
                "fraction_signaling_gt_1e4": float(np.mean(np.array(max_dp_prior) > 1e-4)),
            },
        }
    assert pert_sweep["eps_0.01"]["generic_action_perturbation"]["fraction_signaling_gt_1e4"] >= 0.96
    assert pert_sweep["eps_0.20"]["generic_action_perturbation"]["fraction_signaling_gt_1e4"] == 1.0

    # 4. Continuous-angle Fourier signaling tower across beta in [0, 2*pi)
    n_ang = 16
    beta_grid = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    p_a_plus_vs_beta = np.zeros(n_ang, dtype=float)
    psi_prev_cont: List[np.ndarray | None] = [None] * 8
    ramp_t = np.linspace(0.0, 1.0, nt_pert + 1)
    for j, b_ang in enumerate(beta_grid):
        psi_end = np.array([CHSH_ALPHAS[0], float(b_ang)], dtype=float)
        s_row = np.zeros(8, dtype=float)
        for lam in range(8):
            k = lam // 2
            ps = 1.0 if (lam % 2 == 0) else -1.0
            sa_k, sb_k = s_pair_vecs[k]
            if j == 2:
                p_seed = psi_dip_24[(0, lam)]
            elif j == 14:
                p_seed = psi_dip_24[(1, lam)].copy()
                p_seed[:, 1] += 2.0 * math.pi
            elif psi_prev_cont[lam] is not None:
                p_seed = psi_prev_cont[lam].copy()
                p_seed[:, 1] += (float(b_ang) - float(p_seed[-1, 1])) * ramp_t
            else:
                p_seed = None
            res_l = bvp.solve_coplanar(
                nt_pert,
                psi_end,
                sa_k,
                sb_k,
                psi_init=p_seed,
                h_a=ps * dip_base[k] * sa_k,
                h_b=ps * dip_base[k] * sb_k,
            )
            psi_prev_cont[lam] = res_l["psi_full"]
            s_row[lam] = res_l["S_cl"] + ps * d_ct[k]
        p_row, _ = _boltzmann_from_actions(s_row[None, :], beta_asym)
        p_a_plus_vs_beta[j] = 0.5 * (1.0 + float(np.dot(a_mat[0], p_row[0])))

    dp_at_discrete_chsh = float(abs(p_a_plus_vs_beta[2] - p_a_plus_vs_beta[14]))
    dp_continuous_ptp = float(np.ptp(p_a_plus_vs_beta))
    fft_coeffs = np.abs(np.fft.rfft(p_a_plus_vs_beta)) / n_ang
    harmonic_tower = {f"m={m}": float(fft_coeffs[m]) for m in range(1, 8)}
    active_harmonics = int(sum(1 for m in range(1, 8) if fft_coeffs[m] > 1e-6))
    max_dP_dbeta = float(
        np.max(np.abs(np.gradient(p_a_plus_vs_beta, 2.0 * math.pi / n_ang)))
    )

    assert dp_at_discrete_chsh < 1e-12
    assert dp_continuous_ptp > 1e-3
    assert active_harmonics == 7

    return {
        "classification": "NOGO_THEOREM",
        "nogo_id": "NG-IV.61",
        "sympy_wood_spekkens_proof": {
            "all_residuals_zero": bool(sympy_all_zero),
            "det_M_int": int(det_M_int),
            "codimension_zero_signaling_manifold": 4,
            "det_J_odd_closed_form": "2 * (beta_eff * (S - 2) / 12)^4",
            "frob_norm_sq_J_prior_closed_form": "beta_eff^2 * (S - 2)^2 / 36",
            "gram_eigenvalues_M": [float(e.evalf()) for e in eigs_gram],
        },
        "jacobian_and_sensitivities": {
            "bvp_source_prior_jacobian_rank": rank_bvp_prior,
            "bvp_source_prior_singular_values": [float(x) for x in sv_bvp_prior],
            "hall_sympy_singular_values_at_2sqrt2": [float(x) for x in sv_hall_sym],
            "physical_dipolar_bvp_jacobian_rank": rank_phys_dipolar,
            "physical_dipolar_bvp_singular_values": [float(x) for x in sv_phys_dipolar],
            "sensitivity_heisenberg_clin_norm": sens_clin,
            "asymmetric_ft_base_signaling": float(m_asym_ft["max_signaling_dP"]),
            "asymmetric_ft_base_S_chsh": float(m_asym_ft["S_chsh"]),
            "sensitivity_temperature_beta_norm": sens_temp_beta,
            "sensitivity_analyzer_angle_alpha0_norm": sens_analyzer_angle,
        },
        "random_perturbation_50draw_sweep": pert_sweep,
        "continuous_angle_infinite_tower": {
            "n_angles": n_ang,
            "discrete_chsh_signaling_at_pm_pi_over_4": dp_at_discrete_chsh,
            "continuous_circle_signaling_ptp": dp_continuous_ptp,
            "max_abs_dP_dbeta": max_dP_dbeta,
            "fourier_harmonic_tower_m1_to_m7": harmonic_tower,
            "nonzero_harmonics_gt_1e6": active_harmonics,
        },
    }


def _evaluate_airy_lefschetz_thimbles(
    kappa: float,
    mu: float,
    n_quad: int,
) -> Dict[str, Any]:
    """Evaluate int exp(i kappa (z^3/3 - mu z)) dz on steepest-descent thimbles J_+ U J_-."""
    smu = math.sqrt(mu)
    s_grid = np.linspace(-6.0, 1.65, n_quad)
    ds = float(s_grid[1] - s_grid[0])

    exp_s = np.exp(s_grid)
    u = smu * (exp_s - 1.0)
    du_ds = smu * exp_s

    x = smu + u
    r_val = (2.0 * np.exp(-s_grid) + 1.0) / 3.0
    sqrt_r = np.sqrt(r_val)
    y = u * sqrt_r

    dr_du = -(2.0 / 3.0) * smu / (x * x)
    dy_du = sqrt_r + u * dr_du / (2.0 * sqrt_r)

    dz_ds = (1.0 + 1j * dy_du) * du_ds
    z = x + 1j * y
    phase = 1j * kappa * (z**3 / 3.0 - mu * z)
    integrand = np.exp(phase) * dz_ds

    expected_im = -(2.0 / 3.0) * kappa * (mu**1.5)
    active_mask = np.real(phase) > -40.0
    max_phase_drift = float(np.max(np.abs(np.imag(phase[active_mask]) - expected_im)))

    i_plus = complex(np.trapezoid(integrand, dx=ds))
    i_minus = complex(np.conj(i_plus))
    i_total = i_plus + i_minus
    i_exact = float(2.0 * math.pi * (kappa ** (-1.0 / 3.0)) * airy(-(kappa ** (2.0 / 3.0)) * mu)[0])

    p_diag = float(abs(i_plus) ** 2 + abs(i_minus) ** 2)
    p_cross = float(2.0 * np.real(i_plus * np.conj(i_minus)))
    p_two_sheet = float(p_diag + p_cross)

    return {
        "n_quad": int(n_quad),
        "I_plus_re": float(np.real(i_plus)),
        "I_plus_im": float(np.imag(i_plus)),
        "abs_I_plus": float(abs(i_plus)),
        "abs_I_minus": float(abs(i_minus)),
        "I_total_real": float(np.real(i_total)),
        "I_exact_airy": i_exact,
        "abs_err_vs_airy": float(abs(float(np.real(i_total)) - i_exact)),
        "max_thimble_phase_drift": max_phase_drift,
        "P_diag_incoherent": p_diag,
        "P_cross_interference": p_cross,
        "P_two_sheet_born": p_two_sheet,
    }


def _run_part_a3_picard_lefschetz_ctp() -> Dict[str, Any]:
    """Part A3 (DIAGNOSTIC_COMPARISON_MODEL): Complex Picard-Lefschetz two-sheeted CTP pair."""
    aA, bA, cA, dA = sp.symbols("aA bA cA dA", real=True)
    aB, bB, cB, dB = sp.symbols("aB bB cB dB", real=True)
    uA_00 = aA + sp.I * bA
    uA_01 = cA + sp.I * dA
    U_A_sym = sp.Matrix([[uA_00, uA_01], [-sp.conjugate(uA_01), sp.conjugate(uA_00)]])
    uB_00 = aB + sp.I * bB
    uB_01 = cB + sp.I * dB
    U_B_sym = sp.Matrix([[uB_00, uB_01], [-sp.conjugate(uB_01), sp.conjugate(uB_00)]])

    psi_s_sym = sp.Matrix([0, 1, -1, 0]) / sp.sqrt(2)
    rho_s_sym = psi_s_sym * psi_s_sym.H
    U_AB_sym = sp.kronecker_product(U_A_sym, U_B_sym)
    rho_ctp_sym = U_AB_sym * rho_s_sym * U_AB_sym.H

    def _reduce_norm(expr: sp.Expr) -> sp.Expr:
        ex = sp.expand(expr)
        ex = sp.expand(ex.subs(aA**2, 1 - bA**2 - cA**2 - dA**2))
        ex = sp.expand(ex.subs(aB**2, 1 - bB**2 - cB**2 - dB**2))
        return ex

    Z_sym = _reduce_norm(rho_ctp_sym.trace())
    res_Z_eq_1 = sp.expand(Z_sym - 1)
    rho_A_sym = sp.Matrix(
        2, 2, lambda i, j: _reduce_norm(rho_ctp_sym[2 * i, 2 * j] + rho_ctp_sym[2 * i + 1, 2 * j + 1])
    )
    rho_B_sym = sp.Matrix(
        2, 2, lambda i, j: _reduce_norm(rho_ctp_sym[i, j] + rho_ctp_sym[2 + i, 2 + j])
    )
    res_rhoA_indep_UB = (rho_A_sym - sp.Rational(1, 2) * sp.eye(2)).applyfunc(sp.expand)
    res_rhoB_indep_UA = (rho_B_sym - sp.Rational(1, 2) * sp.eye(2)).applyfunc(sp.expand)
    sympy_ctp_all_zero = bool(
        res_Z_eq_1 == 0
        and res_rhoA_indep_UB == sp.zeros(2, 2)
        and res_rhoB_indep_UA == sp.zeros(2, 2)
    )
    assert sympy_ctp_all_zero

    # Cross-check against operator_bank.schwinger_keldysh_singlet_ctp_4
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    psi_s = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    rho_s = np.outer(psi_s, psi_s.conj())
    obs_zz = np.kron(sz, sz)
    obs_zi = np.kron(sz, i2)
    obs_iz = np.kron(i2, sz)

    def _rot_y(theta: float) -> np.ndarray:
        return expm(0.5j * theta * sy)

    max_opbank_err = 0.0
    e_chsh_ctp: List[float] = []
    for x, y in SETTING_PAIRS:
        al = CHSH_ALPHAS[x]
        be = CHSH_BETAS[y]
        u_ab = np.kron(_rot_y(al), _rot_y(be))
        rho_out = u_ab @ rho_s @ u_ab.conj().T
        e_val = float(np.real(np.trace(rho_out @ obs_zz)))
        k_bank = operator_bank.schwinger_keldysh_singlet_ctp_4(theta_a=al, theta_b=be)
        e_bank = float(np.real(np.trace(k_bank)))
        max_opbank_err = max(max_opbank_err, abs(e_val - e_bank), abs(e_val - (-math.cos(al - be))))
        e_chsh_ctp.append(e_val)

    s_chsh_opt = float(sum(s * e for s, e in zip(CHSH_SIGNS, e_chsh_ctp)))
    assert max_opbank_err < 1e-14
    assert abs(abs(s_chsh_opt) - S_TSIRELSON) < 1e-14

    # 1D Airy Lefschetz thimbles: 3-grid convergence & exact destructive zero
    thimble_3grid = {
        nq: _evaluate_airy_lefschetz_thimbles(kappa=2.5, mu=1.4, n_quad=nq)
        for nq in (40, 80, 160)
    }
    assert thimble_3grid[160]["abs_err_vs_airy"] < 1e-13
    assert thimble_3grid[160]["max_thimble_phase_drift"] < 1e-13

    a1_zero = 2.338107410459767038
    kappa_z = 2.0
    mu_z = a1_zero / (kappa_z ** (2.0 / 3.0))
    thimble_zero = _evaluate_airy_lefschetz_thimbles(kappa=kappa_z, mu=mu_z, n_quad=160)
    assert thimble_zero["abs_I_plus"] > 0.5
    assert abs(thimble_zero["I_total_real"]) < 1e-13
    assert thimble_zero["P_cross_interference"] < -0.5
    assert -1e-15 <= thimble_zero["P_two_sheet_born"] < 1e-26

    # 2D two-sheeted singlet pair interference
    al_t, be_t = CHSH_ALPHAS[0], CHSH_BETAS[0]
    ua_t, ub_t = _rot_y(al_t), _rot_y(be_t)
    c1_path = (ua_t[0, 0] * ub_t[0, 1]) / math.sqrt(2.0)
    c2_path = -(ua_t[0, 1] * ub_t[0, 0]) / math.sqrt(2.0)
    p_sing_diag = float(abs(c1_path) ** 2 + abs(c2_path) ** 2)
    p_sing_cross = float(2.0 * np.real(c1_path * np.conj(c2_path)))
    p_sing_exact = float(abs(c1_path + c2_path) ** 2)
    p_sing_analytic = 0.25 * (1.0 - math.cos(al_t - be_t))
    assert abs(p_sing_exact - p_sing_analytic) < 1e-15

    ua_eq, ub_eq = _rot_y(0.5 * math.pi), _rot_y(0.5 * math.pi)
    c1_eq = (ua_eq[0, 0] * ub_eq[0, 1]) / math.sqrt(2.0)
    c2_eq = -(ua_eq[0, 1] * ub_eq[0, 0]) / math.sqrt(2.0)
    assert abs(c1_eq) > 0.35 and abs(c1_eq + c2_eq) < 1e-15

    # 50-draw random local Hamiltonian perturbations (eps = 0.20, zero fine-tuning)
    rng = np.random.default_rng(MASTER_SEED + 303)
    eps_ctp = 0.20
    n_draws = 50

    def _rand_hermitian_2x2() -> np.ndarray:
        coeffs = rng.normal(0.0, 1.0, size=4)
        coeffs /= np.linalg.norm(coeffs)
        return coeffs[0] * i2 + coeffs[1] * sx + coeffs[2] * sy + coeffs[3] * sz

    max_z_err_50 = 0.0
    max_dp_sig_50 = 0.0
    s_chsh_50: List[float] = []
    min_prob_50 = 1.0
    for _ in range(n_draws):
        u_a_list = [
            expm(-1j * (-0.5 * CHSH_ALPHAS[x] * sy + eps_ctp * _rand_hermitian_2x2()))
            for x in range(2)
        ]
        u_b_list = [
            expm(-1j * (-0.5 * CHSH_BETAS[y] * sy + eps_ctp * _rand_hermitian_2x2()))
            for y in range(2)
        ]
        m_a = np.zeros(4, dtype=float)
        m_b = np.zeros(4, dtype=float)
        e_vals = np.zeros(4, dtype=float)
        for u, (x, y) in enumerate(SETTING_PAIRS):
            u_ab = np.kron(u_a_list[x], u_b_list[y])
            rho_out = u_ab @ rho_s @ u_ab.conj().T
            max_z_err_50 = max(max_z_err_50, abs(float(np.real(np.trace(rho_out))) - 1.0))
            min_prob_50 = min(min_prob_50, float(np.min(np.real(np.diag(rho_out)))))
            m_a[u] = float(np.real(np.trace(rho_out @ obs_zi)))
            m_b[u] = float(np.real(np.trace(rho_out @ obs_iz)))
            e_vals[u] = float(np.real(np.trace(rho_out @ obs_zz)))
        dp_a = 0.5 * max(abs(m_a[0] - m_a[1]), abs(m_a[2] - m_a[3]))
        dp_b = 0.5 * max(abs(m_b[0] - m_b[2]), abs(m_b[1] - m_b[3]))
        max_dp_sig_50 = max(max_dp_sig_50, float(dp_a), float(dp_b))
        s_chsh_50.append(abs(float(sum(s * e for s, e in zip(CHSH_SIGNS, e_vals)))))

    assert max_z_err_50 < 1e-14
    assert max_dp_sig_50 < 1e-14
    assert min_prob_50 >= -1e-15

    return {
        "classification": "DIAGNOSTIC_COMPARISON_MODEL",
        "sympy_codimension0_proof": {
            "all_residuals_zero": bool(sympy_ctp_all_zero),
            "Z_eq_1": True,
            "rho_A_independent_of_U_B": True,
            "rho_B_independent_of_U_A": True,
            "codimension_zero_signaling_manifold": 0,
        },
        "operator_bank_crosscheck": {
            "max_abs_err_vs_schwinger_keldysh_singlet_ctp_4": float(max_opbank_err),
            "optimal_S_chsh_abs": float(abs(s_chsh_opt)),
            "err_vs_2sqrt2": float(abs(abs(s_chsh_opt) - S_TSIRELSON)),
        },
        "picard_lefschetz_1d_airy_thimbles": {
            "generic_point_kappa2p5_mu1p4": {
                "err_Nq40": float(thimble_3grid[40]["abs_err_vs_airy"]),
                "err_Nq80": float(thimble_3grid[80]["abs_err_vs_airy"]),
                "err_Nq160": float(thimble_3grid[160]["abs_err_vs_airy"]),
                "I_plus_Nq160": [thimble_3grid[160]["I_plus_re"], thimble_3grid[160]["I_plus_im"]],
                "I_total_Nq160": thimble_3grid[160]["I_total_real"],
                "I_exact_airy": thimble_3grid[160]["I_exact_airy"],
                "max_phase_drift_Nq160": thimble_3grid[160]["max_thimble_phase_drift"],
                "P_diag": thimble_3grid[160]["P_diag_incoherent"],
                "P_cross": thimble_3grid[160]["P_cross_interference"],
                "P_two_sheet": thimble_3grid[160]["P_two_sheet_born"],
            },
            "destructive_cancellation_at_first_airy_zero": {
                "a1_zero": a1_zero,
                "abs_I_plus": thimble_zero["abs_I_plus"],
                "abs_I_minus": thimble_zero["abs_I_minus"],
                "abs_I_total": float(abs(thimble_zero["I_total_real"])),
                "P_diag_incoherent": thimble_zero["P_diag_incoherent"],
                "P_cross_interference": thimble_zero["P_cross_interference"],
                "P_two_sheet_born": thimble_zero["P_two_sheet_born"],
            },
        },
        "picard_lefschetz_2d_singlet_pair_interference": {
            "at_0_and_pi_over_4": {
                "P_diag_incoherent": p_sing_diag,
                "P_cross_interference": p_sing_cross,
                "P_two_sheet_born": p_sing_exact,
                "err_vs_analytic": float(abs(p_sing_exact - p_sing_analytic)),
            },
            "destructive_zero_at_pi2_pi2": {
                "abs_c1": float(abs(c1_eq)),
                "abs_c2": float(abs(c2_eq)),
                "abs_c1_plus_c2": float(abs(c1_eq + c2_eq)),
                "cross_term_2Re_c1_c2star": float(2.0 * np.real(c1_eq * np.conj(c2_eq))),
            },
        },
        "random_perturbation_50draw_eps0p2_zero_finetuning": {
            "epsilon": eps_ctp,
            "n_draws": n_draws,
            "max_Z_minus_1": float(max_z_err_50),
            "max_signaling_dP": float(max_dp_sig_50),
            "min_outcome_prob": float(min_prob_50),
            "I_lambda_AB_bits": 0.0,
            "mean_abs_S_chsh": float(np.mean(s_chsh_50)),
            "min_abs_S_chsh": float(np.min(s_chsh_50)),
            "max_abs_S_chsh": float(np.max(s_chsh_50)),
        },
    }


def section1_nonlinear_time_symmetric_wood_spekkens_and_lefschetz() -> Dict[str, Any]:
    """Section 1: Nonlinear time-symmetric S^2 x S^2 Skyrme BVP (breaking NG-IV.59),
    Wood-Spekkens measure-zero fine-tuning no-go (NG-IV.61), and complex
    Picard-Lefschetz two-sheeted saddle comparison (DIAGNOSTIC_COMPARISON_MODEL)."""
    part_a1, a1_state = _run_part_a1_nonlinear_skyrme_bvp()
    part_a2 = _run_part_a2_wood_spekkens_nogo(a1_state)
    part_a3 = _run_part_a3_picard_lefschetz_ctp()
    return {
        "part_a1_nonlinear_skyrme_bvp": part_a1,
        "part_a2_wood_spekkens_nogo": part_a2,
        "part_a3_picard_lefschetz_ctp": part_a3,
    }


# =============================================================================
# SECTION 2 — CLASSICAL MSRJD MARCINKIEWICZ NO-GO (NG-IV.62a), DIFFUSIVE
#             chi_FR=-1 SIGN OBSTRUCTION (NG-IV.62b), & LORENTZIAN COMPARISON
# =============================================================================


def _part_b1_symbolic_msrjd_vs_sk() -> Dict[str, Any]:
    """Exact SymPy 0-residual isolation of +(lam/4) hbar^2 q_cl q_q^3 vs MSRJD."""
    m, w, lam, hbar = sp.symbols("m omega lambda hbar", real=True, positive=True)
    q_cl, q_q, dq_cl, dq_q, ddq_cl = sp.symbols("q_cl q_q dq_cl dq_q ddq_cl", real=True)
    q, y, k_p = sp.symbols("q y k_p", real=True)
    nu, theta_g, k_g = sp.symbols("nu theta_g k_g", real=True, positive=True)

    def _V(x: sp.Expr) -> sp.Expr:
        return sp.Rational(1, 2) * w**2 * x**2 + sp.Rational(1, 4) * lam * x**4

    q_plus = q_cl - sp.Rational(1, 2) * hbar * q_q
    q_minus = q_cl + sp.Rational(1, 2) * hbar * q_q
    dq_plus = dq_cl - sp.Rational(1, 2) * hbar * dq_q
    dq_minus = dq_cl + sp.Rational(1, 2) * hbar * dq_q

    L_plus = sp.Rational(1, 2) * m * dq_plus**2 - _V(q_plus)
    L_minus = sp.Rational(1, 2) * m * dq_minus**2 - _V(q_minus)
    L_SK_IBP = sp.expand(sp.expand((L_plus - L_minus) / hbar).subs(dq_cl * dq_q, -ddq_cl * q_q))

    V_prime = sp.diff(_V(q_cl), q_cl)
    V_triple = sp.diff(_V(q_cl), q_cl, 3)
    L_MSRJD_det = sp.expand(q_q * (m * ddq_cl + V_prime))

    delta_L = sp.simplify(L_SK_IBP - L_MSRJD_det)
    res_cubic_vertex = sp.simplify(delta_L - sp.Rational(1, 4) * lam * hbar**2 * q_cl * q_q**3)
    res_v_triple_match = sp.simplify(delta_L - sp.Rational(1, 24) * hbar**2 * V_triple * q_q**3)
    res_harmonic_identity = sp.simplify(delta_L.subs(lam, 0))

    d_p = sp.Symbol("d_p")
    comm_potential = sp.expand((_V(q + y / 2) - _V(q - y / 2)) / (sp.I * hbar))
    moyal_potential_op = sp.expand(
        comm_potential.subs(y**3, (sp.I * hbar * d_p) ** 3).subs(y, sp.I * hbar * d_p)
    )
    expected_moyal_op = (
        sp.diff(_V(q), q) * d_p - sp.Rational(1, 24) * hbar**2 * sp.diff(_V(q), q, 3) * d_p**3
    )
    res_moyal_operator = sp.simplify(moyal_potential_op - expected_moyal_op)
    res_moyal_harmonic = sp.simplify((moyal_potential_op - sp.diff(_V(q), q) * d_p).subs(lam, 0))

    Psi_cp = nu * ((1 + sp.I * k_p * theta_g) ** (-k_g) - 1 + sp.I * k_p * k_g * theta_g)
    c1 = sp.simplify(sp.diff(Psi_cp, k_p, 1).subs(k_p, 0) / (-sp.I))
    c2 = sp.simplify(sp.diff(Psi_cp, k_p, 2).subs(k_p, 0) / ((-sp.I) ** 2))
    c3 = sp.simplify(sp.diff(Psi_cp, k_p, 3).subs(k_p, 0) / ((-sp.I) ** 3))
    c4 = sp.simplify(sp.diff(Psi_cp, k_p, 4).subs(k_p, 0) / ((-sp.I) ** 4))

    res_kappa1 = sp.simplify(c1)
    res_kappa2 = sp.simplify(c2 - nu * k_g * (k_g + 1) * theta_g**2)
    res_kappa3 = sp.simplify(c3 - nu * k_g * (k_g + 1) * (k_g + 2) * theta_g**3)
    res_kappa4 = sp.simplify(c4 - nu * k_g * (k_g + 1) * (k_g + 2) * (k_g + 3) * theta_g**4)

    residuals = {
        "res_cubic_vertex": int(res_cubic_vertex),
        "res_v_triple_match": int(res_v_triple_match),
        "res_harmonic_identity_lam0": int(res_harmonic_identity),
        "res_moyal_operator": int(res_moyal_operator),
        "res_moyal_harmonic_lam0": int(res_moyal_harmonic),
        "res_cp_gamma_kappa1_zero": int(res_kappa1),
        "res_cp_gamma_kappa2": int(res_kappa2),
        "res_cp_gamma_kappa3": int(res_kappa3),
        "res_cp_gamma_kappa4": int(res_kappa4),
    }
    assert all(v == 0 for v in residuals.values())

    return {
        "delta_L_SK_minus_MSRJD": str(delta_L),
        "moyal_potential_op": str(moyal_potential_op),
        "sympy_residuals": residuals,
        "all_residuals_zero": True,
    }


def _evolve_phase_space_strang(
    n_grid: int,
    n_steps: int,
    t_final: float,
    L_box: float,
    omega: float,
    lam: float,
    mode: str,
    hbar: float = 1.0,
    D_diff: float = 0.08,
    nu_jump: float = 2.0,
    k_gamma: float = 2.0,
    theta_gamma: float = 0.15,
    q0: float = 0.75,
    p0: float = 0.0,
) -> Dict[str, Any]:
    """2D Fourier Strang-split phase-space PDE solver on [-L_box, L_box)^2."""
    dq = 2.0 * L_box / n_grid
    dp = 2.0 * L_box / n_grid
    q = -L_box + dq * np.arange(n_grid)
    p = -L_box + dp * np.arange(n_grid)
    Q, P = np.meshgrid(q, p, indexing="ij")

    f = (1.0 / math.pi) * np.exp(-((Q - q0) ** 2) - (P - p0) ** 2)
    f = f / (np.sum(f) * dq * dp)

    kq = 2.0 * math.pi * np.fft.fftfreq(n_grid, d=dq)
    kp = 2.0 * math.pi * np.fft.fftfreq(n_grid, d=dp)

    dt = t_final / n_steps
    drift_half = np.exp(-1j * kq[:, None] * P[0:1, :] * (0.5 * dt))
    drift_half[n_grid // 2, :] = 0.0

    Vp = omega**2 * q + lam * q**3
    Vppp = 6.0 * lam * q

    if mode == "classical_liouville":
        kick_full = np.exp(1j * Vp[:, None] * kp[None, :] * dt)
    elif mode == "classical_msrjd_skewed":
        psi_noise = -D_diff * (kp**2) + nu_jump * (
            (1.0 + 1j * kp * theta_gamma) ** (-k_gamma)
            - 1.0
            + 1j * kp * k_gamma * theta_gamma
        )
        assert float(np.max(np.real(psi_noise))) <= 1e-14
        kick_full = np.exp((1j * Vp[:, None] * kp[None, :] + psi_noise[None, :]) * dt)
    elif mode == "pawula_trunc3_illegal":
        kappa2 = nu_jump * k_gamma * (k_gamma + 1.0) * (theta_gamma**2)
        kappa3 = nu_jump * k_gamma * (k_gamma + 1.0) * (k_gamma + 2.0) * (theta_gamma**3)
        psi_trunc = -(D_diff + 0.5 * kappa2) * (kp**2) + 1j * (kappa3 / 6.0) * (kp**3)
        kick_full = np.exp((1j * Vp[:, None] * kp[None, :] + psi_trunc[None, :]) * dt)
    elif mode == "quantum_moyal_diagnostic":
        phase = (
            Vp[:, None] * kp[None, :]
            + (hbar**2 / 24.0) * Vppp[:, None] * (kp[None, :] ** 3)
        ) * dt
        kick_full = np.exp(1j * phase)
    else:
        raise ValueError(f"Unknown phase-space PDE mode: {mode}")
    kick_full[:, n_grid // 2] = 0.0

    for _ in range(n_steps):
        f = np.fft.ifft(np.fft.fft(f, axis=0) * drift_half, axis=0).real
        f = np.fft.ifft(np.fft.fft(f, axis=1) * kick_full, axis=1).real
        f = np.fft.ifft(np.fft.fft(f, axis=0) * drift_half, axis=0).real

    cell_vol = dq * dp
    total_mass = float(np.sum(f) * cell_vol)
    f_min = float(np.min(f))
    f_max = float(np.max(f))
    neg_volume = float(np.sum(np.maximum(-f, 0.0)) * cell_vol)
    mean_p = float(np.sum(P * f) * cell_vol)
    var_p = float(np.sum(((P - mean_p) ** 2) * f) * cell_vol)
    skew_p = float(np.sum(((P - mean_p) ** 3) * f) * cell_vol) / max(var_p**1.5, 1e-15)
    stride = n_grid // 16
    return {
        "n_grid": n_grid,
        "total_mass": total_mass,
        "f_min": f_min,
        "f_max": f_max,
        "neg_volume": neg_volume,
        "mean_p": mean_p,
        "var_p": var_p,
        "skew_p": skew_p,
        "sub16": f[::stride, ::stride].copy(),
        "f_grid": f,
        "q": q,
        "p": p,
    }


def _run_part_b1_msrjd_marcinkiewicz_nogo() -> Dict[str, Any]:
    """Part B1 (NG-IV.62a): Symbolic + 3-grid MSRJD PDE vs Pawula vs Quantum Moyal."""
    b1_sym = _part_b1_symbolic_msrjd_vs_sk()

    grids = (48, 64, 96)
    steps_map = {48: 24, 64: 32, 96: 48}
    r_cm = 64.0 / 48.0
    r_mf = 96.0 / 64.0

    L_box = 7.6
    t_final = 0.95
    omega = 1.0
    lam = 0.45
    hbar = 1.0
    D_diff = 0.08
    nu_jump = 2.0
    k_gamma = 2.0
    theta_gamma = 0.15
    q0_init = 0.75

    # Harmonic identity check at lam = 0
    harm_moyal = _evolve_phase_space_strang(
        64, 32, t_final, L_box, omega, 0.0, "quantum_moyal_diagnostic", hbar=hbar, q0=q0_init
    )
    harm_liouv = _evolve_phase_space_strang(
        64, 32, t_final, L_box, omega, 0.0, "classical_liouville", hbar=hbar, q0=q0_init
    )
    harmonic_l2_diff = float(np.sqrt(np.mean((harm_moyal["f_grid"] - harm_liouv["f_grid"]) ** 2)))
    assert harmonic_l2_diff < 1e-13

    # 3-grid Classical Skewed Compound-Poisson Gamma MSRJD PDE
    msrjd_runs = {
        n: _evolve_phase_space_strang(
            n,
            steps_map[n],
            t_final,
            L_box,
            omega,
            lam,
            "classical_msrjd_skewed",
            hbar=hbar,
            D_diff=D_diff,
            nu_jump=nu_jump,
            k_gamma=k_gamma,
            theta_gamma=theta_gamma,
            q0=q0_init,
        )
        for n in grids
    }
    msrjd_diff_cm = float(np.linalg.norm(msrjd_runs[48]["sub16"] - msrjd_runs[64]["sub16"]) / 16.0)
    msrjd_diff_mf = float(np.linalg.norm(msrjd_runs[64]["sub16"] - msrjd_runs[96]["sub16"]) / 16.0)
    msrjd_order_p = _generalized_richardson_order(msrjd_diff_cm, msrjd_diff_mf, r_cm, r_mf)

    # Independent vectorized MC SDE cross-check (strictly P >= 0)
    rng_mc = np.random.default_rng(MASTER_SEED + 50)
    n_traj = 40_000
    n_st_mc = 96
    dt_mc = t_final / n_st_mc
    q_mc = rng_mc.normal(q0_init, math.sqrt(0.5), size=n_traj)
    p_mc = rng_mc.normal(0.0, math.sqrt(0.5), size=n_traj)
    for _ in range(n_st_mc):
        q_mc = q_mc + 0.5 * dt_mc * p_mc
        n_jumps = rng_mc.poisson(nu_jump * dt_mc, size=n_traj)
        jump_sum = np.zeros(n_traj, dtype=float)
        nz = n_jumps > 0
        if np.any(nz):
            jump_sum[nz] = rng_mc.gamma(n_jumps[nz] * k_gamma, theta_gamma)
        p_mc = (
            p_mc
            - (omega**2 * q_mc + lam * (q_mc**3)) * dt_mc
            + math.sqrt(2.0 * D_diff * dt_mc) * rng_mc.standard_normal(n_traj)
            + jump_sum
            - nu_jump * k_gamma * theta_gamma * dt_mc
        )
        q_mc = q_mc + 0.5 * dt_mc * p_mc
    mc_mean_p = float(np.mean(p_mc))
    mc_var_p = float(np.var(p_mc))
    mc_skew_p = float(np.mean((p_mc - mc_mean_p) ** 3) / (mc_var_p**1.5))

    # Pawula 3rd-cumulant truncation failure check
    pawula_full_ref = _evolve_phase_space_strang(
        96, 48, t_final, 8.5, omega, 0.25, "classical_msrjd_skewed",
        hbar=hbar, D_diff=0.01, nu_jump=1.6, k_gamma=1.0, theta_gamma=0.45, q0=q0_init,
    )
    pawula_run = _evolve_phase_space_strang(
        96, 48, t_final, 8.5, omega, 0.25, "pawula_trunc3_illegal",
        hbar=hbar, D_diff=0.01, nu_jump=1.6, k_gamma=1.0, theta_gamma=0.45, q0=q0_init,
    )

    # 3-grid Quantum Moyal PDE (DIAGNOSTIC_COMPARISON_MODEL)
    moyal_runs = {
        n: _evolve_phase_space_strang(
            n, steps_map[n], t_final, L_box, omega, lam, "quantum_moyal_diagnostic",
            hbar=hbar, q0=q0_init,
        )
        for n in grids
    }
    moyal_diff_cm = float(np.linalg.norm(moyal_runs[48]["sub16"] - moyal_runs[64]["sub16"]) / 16.0)
    moyal_diff_mf = float(np.linalg.norm(moyal_runs[64]["sub16"] - moyal_runs[96]["sub16"]) / 16.0)
    moyal_order_p = _generalized_richardson_order(moyal_diff_cm, moyal_diff_mf, r_cm, r_mf)

    # Bell-CHSH HiGHS LP check on positive classical MSRJD distribution (N=96)
    p96 = np.maximum(msrjd_runs[96]["f_grid"], 0.0)
    p96 = p96 / np.sum(p96)
    Q96, P96 = np.meshgrid(msrjd_runs[96]["q"], msrjd_runs[96]["p"], indexing="ij")
    p_table_msrjd = np.zeros(16, dtype=float)
    e_msrjd: List[float] = []
    row = 0
    for x, y in SETTING_PAIRS:
        ax = np.where(Q96 * math.cos(CHSH_ALPHAS[x]) + P96 * math.sin(CHSH_ALPHAS[x]) >= 0.0, 1, -1)
        by = np.where(Q96 * math.cos(CHSH_BETAS[y]) + P96 * math.sin(CHSH_BETAS[y]) >= 0.0, -1, 1)
        e_msrjd.append(float(np.sum(p96 * ax * by)))
        for a in (1, -1):
            for b in (1, -1):
                p_table_msrjd[row] = float(np.sum(p96[(ax == a) & (by == b)]))
                row += 1
    s_chsh_msrjd = float(sum(sg * e for sg, e in zip(CHSH_SIGNS, e_msrjd)))
    n_minus_msrjd, min_q_msrjd = _min_lhv_negativity_highs(p_table_msrjd)

    assert msrjd_order_p >= 3.5
    assert msrjd_runs[96]["f_min"] >= -5e-6
    assert abs(s_chsh_msrjd) <= 2.0 + 1e-12
    assert n_minus_msrjd < 1e-12
    assert pawula_run["f_min"] < -1e-4
    assert moyal_runs[96]["f_min"] < -0.01
    assert moyal_order_p > 1.7

    return {
        "classification": "NOGO_THEOREM",
        "nogo_id": "NG-IV.62a",
        "symbolic_msrjd_vs_sk": b1_sym,
        "harmonic_lam0_moyal_vs_liouville_l2_diff": harmonic_l2_diff,
        "classical_msrjd_skewed": {
            "grids": list(grids),
            "per_grid": {
                str(n): {
                    "f_min": float(msrjd_runs[n]["f_min"]),
                    "f_max": float(msrjd_runs[n]["f_max"]),
                    "neg_volume": float(msrjd_runs[n]["neg_volume"]),
                    "total_mass": float(msrjd_runs[n]["total_mass"]),
                    "skew_p": float(msrjd_runs[n]["skew_p"]),
                }
                for n in grids
            },
            "diff_48_64": msrjd_diff_cm,
            "diff_64_96": msrjd_diff_mf,
            "observed_order_p": msrjd_order_p,
            "mc_sde_crosscheck": {
                "n_traj": n_traj,
                "mc_mean_p": mc_mean_p,
                "pde_mean_p_N96": float(msrjd_runs[96]["mean_p"]),
                "mc_var_p": mc_var_p,
                "pde_var_p_N96": float(msrjd_runs[96]["var_p"]),
                "mc_skew_p": mc_skew_p,
                "pde_skew_p_N96": float(msrjd_runs[96]["skew_p"]),
                "strictly_positive_by_construction": True,
            },
            "bell_chsh_highs_lp": {
                "S_CHSH": s_chsh_msrjd,
                "abs_S_le_2": bool(abs(s_chsh_msrjd) <= 2.0 + 1e-12),
                "N_minus_LHV": n_minus_msrjd,
                "min_signed_q": min_q_msrjd,
            },
        },
        "pawula_trunc3_marcinkiewicz_failure": {
            "full_levy_khintchine_ref_f_min": float(pawula_full_ref["f_min"]),
            "full_levy_khintchine_ref_neg_vol": float(pawula_full_ref["neg_volume"]),
            "f_min": float(pawula_run["f_min"]),
            "neg_volume": float(pawula_run["neg_volume"]),
            "total_mass": float(pawula_run["total_mass"]),
            "violates_positivity": bool(pawula_run["f_min"] < -1e-4),
        },
        "quantum_moyal_comparison": {
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "grids": list(grids),
            "per_grid": {
                str(n): {
                    "W_min": float(moyal_runs[n]["f_min"]),
                    "W_max": float(moyal_runs[n]["f_max"]),
                    "neg_volume": float(moyal_runs[n]["neg_volume"]),
                    "total_mass": float(moyal_runs[n]["total_mass"]),
                }
                for n in grids
            },
            "diff_48_64": moyal_diff_cm,
            "diff_64_96": moyal_diff_mf,
            "observed_order_p": moyal_order_p,
            "macroscopic_wigner_negativity": bool(moyal_runs[96]["f_min"] < -0.01),
        },
    }


def _su2_character(j: float, theta: np.ndarray) -> np.ndarray:
    d = 2.0 * j + 1.0
    th = np.asarray(theta, dtype=float)
    s = np.sin(th)
    out = np.empty_like(th)
    near_zero = np.abs(th) < 1e-10
    near_pi = np.abs(th - math.pi) < 1e-10
    regular = ~(near_zero | near_pi)
    out[regular] = np.sin(d * th[regular]) / s[regular]
    out[near_zero] = d
    parity = 1.0 if int(round(2.0 * j)) % 2 == 0 else -1.0
    out[near_pi] = parity * d
    return out


def _su2_heat_kernel_components(
    theta: np.ndarray,
    D_tE: float,
    j_max: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    th = np.asarray(theta, dtype=float)
    k_so3 = np.zeros_like(th)
    k_fr = np.zeros_like(th)
    for two_j in range(0, 2 * j_max + 1):
        j = 0.5 * two_j
        w_j = (2.0 * j + 1.0) * math.exp(-j * (j + 1.0) * D_tE)
        chi = _su2_character(j, th)
        if two_j % 2 == 0:
            k_so3 += w_j * chi
        else:
            k_fr += w_j * chi
    return k_so3 + k_fr, k_so3, k_fr


def _exact_homotopy_sign_mass(D_tE: float, j_max: int = 30) -> float:
    total = 0.0
    for n in range(0, j_max + 1):
        j = n + 0.5
        sign = 1.0 if (n % 2 == 0) else -1.0
        integ = (4.0 / math.pi) * sign * (2.0 * n + 2.0) / ((2.0 * n + 1.0) * (2.0 * n + 3.0))
        total += (2.0 * j + 1.0) * math.exp(-j * (j + 1.0) * D_tE) * integ
    return float(total)


def _simulate_su2_brownian_mc(
    n_paths: int,
    n_steps: int,
    D_tE: float,
    seed: int,
) -> Dict[str, Any]:
    """Vectorized Langevin path integral on SU(2) ~ S^3 tracking winding sign (-1)^w."""
    rng = np.random.default_rng(seed)
    dt_eff = D_tE / n_steps
    sigma_xi = math.sqrt(2.0 * dt_eff)

    q0 = np.ones(n_paths, dtype=float)
    q1 = np.zeros(n_paths, dtype=float)
    q2 = np.zeros(n_paths, dtype=float)
    q3 = np.zeros(n_paths, dtype=float)

    for _ in range(n_steps):
        dxi = rng.normal(0.0, sigma_xi, size=(n_paths, 3))
        norm = np.sqrt(np.sum(dxi * dxi, axis=1))
        half_norm = 0.5 * norm
        c = np.cos(half_norm)
        s_over_n = np.where(norm > 1e-12, np.sin(half_norm) / np.where(norm > 1e-12, norm, 1.0), 0.5)
        r0 = c
        r1 = s_over_n * dxi[:, 0]
        r2 = s_over_n * dxi[:, 1]
        r3 = s_over_n * dxi[:, 2]

        nq0 = q0 * r0 - q1 * r1 - q2 * r2 - q3 * r3
        nq1 = q0 * r1 + q1 * r0 + q2 * r3 - q3 * r2
        nq2 = q0 * r2 - q1 * r3 + q2 * r0 + q3 * r1
        nq3 = q0 * r3 + q1 * r2 - q2 * r1 + q3 * r0
        inv_l = 1.0 / np.sqrt(nq0 * nq0 + nq1 * nq1 + nq2 * nq2 + nq3 * nq3)
        q0, q1, q2, q3 = nq0 * inv_l, nq1 * inv_l, nq2 * inv_l, nq3 * inv_l

    homotopy_sign = np.where(q0 >= 0.0, 1.0, -1.0)
    mean_sign = float(np.mean(homotopy_sign))
    se_sign = float(np.std(homotopy_sign, ddof=1) / math.sqrt(n_paths))
    snr_per_path = float(abs(mean_sign) / max(float(np.std(homotopy_sign, ddof=1)), 1e-15))

    chi_half_mc = float(np.mean(2.0 * q0))
    chi_half_se = float(np.std(2.0 * q0, ddof=1) / math.sqrt(n_paths))
    chi_half_exact = float(2.0 * math.exp(-0.75 * D_tE))

    theta_so3 = np.arccos(np.clip(np.abs(q0), 0.0, 1.0))
    edges = np.linspace(0.0, 0.5 * math.pi, 13)
    mids = 0.5 * (edges[:-1] + edges[1:])
    cdf = (2.0 / math.pi) * (edges - 0.5 * np.sin(2.0 * edges))
    bin_vols = cdf[1:] - cdf[:-1]
    hist_plus, _ = np.histogram(theta_so3[homotopy_sign > 0], bins=edges)
    hist_minus, _ = np.histogram(theta_so3[homotopy_sign < 0], bins=edges)
    k_so3_mc = (hist_plus + hist_minus) / (n_paths * bin_vols)
    k_fr_mc = (hist_plus - hist_minus) / (n_paths * bin_vols)
    _, k_so3_exact, k_fr_exact = _su2_heat_kernel_components(mids, D_tE, j_max=30)
    w_bins = bin_vols[1:] / np.sum(bin_vols[1:])

    return {
        "n_paths": int(n_paths),
        "n_steps": int(n_steps),
        "D_tE": float(D_tE),
        "mean_homotopy_sign_mc": mean_sign,
        "mean_homotopy_sign_se": se_sign,
        "mean_homotopy_sign_exact": _exact_homotopy_sign_mass(D_tE),
        "snr_per_path": snr_per_path,
        "chi_half_mc": chi_half_mc,
        "chi_half_se": chi_half_se,
        "chi_half_exact": chi_half_exact,
        "chi_half_abs_err": float(abs(chi_half_mc - chi_half_exact)),
        "hist_l2_err_so3": float(np.sqrt(np.sum(w_bins * (k_so3_mc[1:] - k_so3_exact[1:]) ** 2))),
        "hist_l2_err_fr": float(np.sqrt(np.sum(w_bins * (k_fr_mc[1:] - k_fr_exact[1:]) ** 2))),
    }


def _run_part_b2_diffusive_fr_sign_nogo() -> Dict[str, Any]:
    """Part B2 (NG-IV.62b): Classical Diffusive chi_FR = -1 Fermion-Sign Obstruction."""
    D_tE_trunc = 0.08
    th_grid = np.linspace(0.0, math.pi, 401)
    dmu_su2 = (2.0 / math.pi) * (np.sin(th_grid) ** 2)
    j_grids = (4, 8, 12)
    _, k_so3_ref, k_fr_ref = _su2_heat_kernel_components(th_grid, D_tE_trunc, j_max=30)

    trunc_study: Dict[str, Any] = {}
    for jm in j_grids:
        _, k_so3, k_fr = _su2_heat_kernel_components(th_grid, D_tE_trunc, j_max=jm)
        trunc_study[f"j_max={jm}"] = {
            "max_err_K_SO3": float(np.max(np.abs(k_so3 - k_so3_ref))),
            "max_err_K_FR_minus1": float(np.max(np.abs(k_fr - k_fr_ref))),
            "K_SO3_min": float(np.min(k_so3)),
            "K_FR_min_on_SU2": float(np.min(k_fr)),
            "K_FR_max_on_SU2": float(np.max(k_fr)),
        }

    D_tE_mid = 0.6
    _, k_so3_m, k_fr_m = _su2_heat_kernel_components(th_grid, D_tE_mid, j_max=30)
    antipodal_odd_res = float(np.max(np.abs(k_fr_m[::-1] + k_fr_m)))
    antipodal_even_res = float(np.max(np.abs(k_so3_m[::-1] - k_so3_m)))
    int_k_fr_su2 = float(np.trapezoid(k_fr_m * dmu_su2, th_grid))
    int_k_so3_su2 = float(np.trapezoid(k_so3_m * dmu_su2, th_grid))

    snr_sweep = []
    for dt_e in (0.5, 1.0, 2.0, 4.0, 6.0, 8.0):
        m_fr = _exact_homotopy_sign_mass(dt_e, j_max=30)
        snr = float(abs(m_fr) / math.sqrt(max(1.0 - m_fr * m_fr, 1e-30)))
        asymp = float((16.0 / (3.0 * math.pi)) * math.exp(-0.75 * dt_e))
        _, k_so3_0, k_fr_0 = _su2_heat_kernel_components(np.array([0.0]), dt_e, j_max=30)
        z_ratio = float(k_fr_0[0] / k_so3_0[0])
        snr_sweep.append(
            {
                "D_tE": float(dt_e),
                "M_FR_exact": m_fr,
                "SNR_exact": snr,
                "asymp_16_over_3pi_exp_m34": asymp,
                "SNR_over_asymp_ratio": float(snr / asymp),
                "Z_FR_over_Z_SO3": z_ratio,
            }
        )
    m4 = _exact_homotopy_sign_mass(4.0)
    m8 = _exact_homotopy_sign_mass(8.0)
    measured_decay_rate = float(-math.log(m8 / m4) / 4.0)

    # Vectorized SU(2) Langevin MC: 3-grid step refinement + multi-time SNR decay
    mc_3grid = {
        f"n_steps={ns}": _simulate_su2_brownian_mc(
            n_paths=20_000, n_steps=ns, D_tE=1.0, seed=MASTER_SEED + 100 + idx
        )
        for idx, ns in enumerate((20, 40, 80))
    }
    mc_decay = [
        _simulate_su2_brownian_mc(
            n_paths=25_000, n_steps=32, D_tE=dt_e, seed=MASTER_SEED + 200 + idx
        )
        for idx, dt_e in enumerate((0.5, 1.5, 3.0))
    ]

    # Two-soliton antisymmetrized classical diffusion (Karlin-McGregor / Dyson BM)
    gamma_ou = 0.8
    D_ou = 0.5
    x1_init, x2_init = -0.8, 0.8
    t_dyson = 1.0
    sigma_t = math.sqrt((D_ou / gamma_ou) * (1.0 - math.exp(-2.0 * gamma_ou * t_dyson)))
    mu1 = x1_init * math.exp(-gamma_ou * t_dyson)
    mu2 = x2_init * math.exp(-gamma_ou * t_dyson)
    s_surv_exact = float(erf((mu2 - mu1) / (2.0 * sigma_t)))

    dyson_decay_sweep = []
    for td in (0.5, 1.0, 2.0, 4.0, 6.0):
        sig = math.sqrt((D_ou / gamma_ou) * (1.0 - math.exp(-2.0 * gamma_ou * td)))
        sv = float(erf(((x2_init - x1_init) * math.exp(-gamma_ou * td)) / (2.0 * sig)))
        asymp_sv = float(
            math.sqrt(gamma_ou / (math.pi * D_ou)) * (x2_init - x1_init) * math.exp(-gamma_ou * td)
        )
        dyson_decay_sweep.append(
            {
                "t": float(td),
                "S_surv_exact": sv,
                "asymp_C_exp_m_gamma_t": asymp_sv,
                "ratio_to_asymp": float(sv / asymp_sv),
            }
        )

    m_grids = (48, 64, 96)
    L_y = 5.5
    thresh_a = (-0.65, 0.25)
    thresh_b = (-0.25, 0.65)
    dyson_grid_results: Dict[str, Any] = {}
    s_surv_vals: List[float] = []
    p_table_dyson_fine = np.zeros(16, dtype=float)
    s_chsh_dyson_fine = 0.0

    for M in m_grids:
        dy = 2.0 * L_y / M
        y = -L_y + (np.arange(M) + 0.5) * dy
        Y1, Y2 = np.meshgrid(y, y, indexing="ij")
        norm_c = math.sqrt(2.0 * math.pi) * sigma_t
        k11 = np.exp(-0.5 * ((Y1 - mu1) / sigma_t) ** 2) / norm_c
        k22 = np.exp(-0.5 * ((Y2 - mu2) / sigma_t) ** 2) / norm_c
        k12 = np.exp(-0.5 * ((Y2 - mu1) / sigma_t) ** 2) / norm_c
        k21 = np.exp(-0.5 * ((Y1 - mu2) / sigma_t) ** 2) / norm_c

        k_anti = k11 * k22 - k12 * k21
        weyl_mask = Y1 < Y2
        s_surv_num = float(np.sum(k_anti[weyl_mask]) * dy * dy)
        p_dyson = np.where(weyl_mask, k_anti, 0.0) / s_surv_num
        w_prob = p_dyson * (dy * dy)
        w_prob = w_prob / np.sum(w_prob)

        p_tab = np.zeros(16, dtype=float)
        e_list: List[float] = []
        row = 0
        for x, y_idx in SETTING_PAIRS:
            ax = np.where(Y1 >= thresh_a[x], 1, -1)
            by = np.where(Y2 >= thresh_b[y_idx], 1, -1)
            e_list.append(float(np.sum(w_prob * ax * by)))
            for a in (1, -1):
                for b in (1, -1):
                    p_tab[row] = float(np.sum(w_prob[(ax == a) & (by == b)]))
                    row += 1
        s_val = float(sum(sg * e for sg, e in zip(CHSH_SIGNS, e_list)))
        s_surv_vals.append(s_surv_num)
        if M == 96:
            p_table_dyson_fine = p_tab
            s_chsh_dyson_fine = s_val

        dyson_grid_results[f"M={M}"] = {
            "S_surv_num": s_surv_num,
            "S_surv_abs_err": float(abs(s_surv_num - s_surv_exact)),
            "full_R2_integral_K_anti": float(np.sum(k_anti) * dy * dy),
            "K_anti_min_on_R2": float(np.min(k_anti)),
            "P_Dyson_min_on_Weyl": float(np.min(p_dyson)),
            "S_CHSH_threshold": s_val,
        }

    dyson_order_p = _generalized_richardson_order(
        abs(s_surv_vals[0] - s_surv_vals[1]),
        abs(s_surv_vals[1] - s_surv_vals[2]),
        64.0 / 48.0,
        96.0 / 64.0,
    )
    n_minus_dyson, min_q_dyson = _min_lhv_negativity_highs(p_table_dyson_fine)

    # Adversarial HiGHS LP maximization over ALL local responses on conditioned P_Dyson (M=64)
    M_opt = 64
    dy_o = 2.0 * L_y / M_opt
    y_o = -L_y + (np.arange(M_opt) + 0.5) * dy_o
    Y1_o, Y2_o = np.meshgrid(y_o, y_o, indexing="ij")
    k_anti_o = (
        np.exp(-0.5 * ((Y1_o - mu1) / sigma_t) ** 2) * np.exp(-0.5 * ((Y2_o - mu2) / sigma_t) ** 2)
        - np.exp(-0.5 * ((Y2_o - mu1) / sigma_t) ** 2) * np.exp(-0.5 * ((Y1_o - mu2) / sigma_t) ** 2)
    ) / (2.0 * math.pi * sigma_t**2)
    W_dyson_o = np.where(Y1_o < Y2_o, k_anti_o, 0.0)
    W_dyson_o = W_dyson_o / np.sum(W_dyson_o)

    rng_lp = np.random.default_rng(MASTER_SEED + 300)
    max_s_dyson_lp = 0.0
    for trial in range(25):
        if trial == 0:
            b0 = np.where(y_o >= -0.25, 1.0, -1.0)
            b1 = np.where(y_o >= 0.65, 1.0, -1.0)
        else:
            b0 = rng_lp.choice([-1.0, 1.0], size=M_opt)
            b1 = rng_lp.choice([-1.0, 1.0], size=M_opt)
        for _ in range(4):
            coeff_a = -np.concatenate([W_dyson_o @ (b0 + b1), W_dyson_o @ (b0 - b1)])
            res_a = linprog(coeff_a, bounds=[(-1.0, 1.0)] * (2 * M_opt), method="highs")
            a0, a1 = res_a.x[:M_opt], res_a.x[M_opt:]
            coeff_b = -np.concatenate([W_dyson_o.T @ (a0 + a1), W_dyson_o.T @ (a0 - a1)])
            res_b = linprog(coeff_b, bounds=[(-1.0, 1.0)] * (2 * M_opt), method="highs")
            b0, b1 = res_b.x[:M_opt], res_b.x[M_opt:]
            max_s_dyson_lp = max(max_s_dyson_lp, float(-res_b.fun))

    assert float(np.min(k_so3_m)) > 0.0
    assert float(np.min(k_fr_m)) < -0.5
    assert abs(int_k_fr_su2) < 1e-14
    assert antipodal_odd_res < 1e-14
    assert abs(measured_decay_rate - 0.75) < 1e-3
    assert 1.90 < dyson_order_p < 2.15
    assert n_minus_dyson < 1e-12
    assert max_s_dyson_lp <= 2.0 + 1e-12

    return {
        "classification": "NOGO_THEOREM",
        "nogo_id": "NG-IV.62b",
        "j_max_3grid_truncation": {
            "D_tE": D_tE_trunc,
            "grids": trunc_study,
        },
        "exact_analytical_identities": {
            "D_tE": D_tE_mid,
            "K_SO3_strictly_positive_min": float(np.min(k_so3_m)),
            "K_FR_min_on_SU2": float(np.min(k_fr_m)),
            "K_FR_max_on_SU2": float(np.max(k_fr_m)),
            "antipodal_odd_residual": antipodal_odd_res,
            "antipodal_even_residual": antipodal_even_res,
            "integral_K_FR_over_SU2": int_k_fr_su2,
            "integral_K_SO3_over_SU2": int_k_so3_su2,
        },
        "classical_diffusive_sign_obstruction": {
            "exact_gap_j_half": 0.75,
            "measured_asymptotic_decay_rate": measured_decay_rate,
            "decay_rate_abs_err": float(abs(measured_decay_rate - 0.75)),
            "snr_sweep": snr_sweep,
        },
        "monte_carlo_su2_langevin": {
            "step_refinement_3grid_at_DtE_1": mc_3grid,
            "multi_time_decay_verification": mc_decay,
        },
        "two_soliton_antisymmetrized_dyson": {
            "S_surv_exact_at_t1": s_surv_exact,
            "decay_sweep": dyson_decay_sweep,
            "quadrature_3grid": dyson_grid_results,
            "S_surv_observed_order_p": dyson_order_p,
            "bell_chsh_highs_lp": {
                "S_CHSH_threshold_M96": s_chsh_dyson_fine,
                "N_minus_LHV_M96": n_minus_dyson,
                "min_signed_q_M96": min_q_dyson,
                "global_adversarial_max_S_LP_M64": max_s_dyson_lp,
                "strictly_obeys_bell_ceiling": bool(max_s_dyson_lp <= 2.0 + 1e-12),
            },
        },
    }


def _run_part_b3_lorentzian_homotopy_comparison() -> Dict[str, Any]:
    """Part B3 (DIAGNOSTIC_COMPARISON_MODEL): Undamped Lorentzian real-time homotopy."""
    hbar = 1.0
    I_rot = 0.5
    E_half = (hbar**2 * 0.75) / (2.0 * I_rot)

    t_vals = (0.0, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0)
    amp_comparison = []
    max_unitarity_err = 0.0
    for t in t_vals:
        mod_lor = abs(complex(math.cos(E_half * t / hbar), -math.sin(E_half * t / hbar)))
        max_unitarity_err = max(max_unitarity_err, abs(mod_lor - 1.0))
        amp_comparison.append(
            {
                "t": float(t),
                "lorentzian_j_half_modulus": float(mod_lor),
                "diffusive_j_half_amplitude": float(math.exp(-0.75 * t)),
            }
        )

    psi_s = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    rho_0 = np.outer(psi_s, psi_s.conj())
    max_rho_invariance_err = 0.0
    for t in t_vals:
        phase_1 = np.exp(-1j * E_half * t / hbar)
        u_pair = np.kron(phase_1 * np.eye(2, dtype=complex), phase_1 * np.eye(2, dtype=complex))
        rho_t = u_pair @ rho_0 @ u_pair.conj().T
        max_rho_invariance_err = max(
            max_rho_invariance_err, float(np.linalg.norm(rho_t - rho_0, ord="fro"))
        )

    # Cross-check against operator_bank.werner_stratonovich_weyl_4
    w_min_v1 = float(np.real(np.trace(operator_bank.werner_stratonovich_weyl_4(v_vis=1.0, theta_ab=0.0))))
    w_min_v1_err = float(abs(w_min_v1 - (-0.5)))

    v_bell = 1.0 / math.sqrt(2.0)
    w_min_vbell = float(
        np.real(np.trace(operator_bank.werner_stratonovich_weyl_4(v_vis=v_bell, theta_ab=0.0)))
    )
    w_min_vbell_exact = 0.25 * (1.0 - 3.0 * v_bell)
    w_min_vbell_err = float(abs(w_min_vbell - w_min_vbell_exact))

    max_sw_trace_err = 0.0
    for th in np.linspace(0.0, math.pi, 13):
        tr_val = float(np.real(np.trace(operator_bank.werner_stratonovich_weyl_4(1.0, float(th)))))
        max_sw_trace_err = max(max_sw_trace_err, abs(tr_val - 0.25 * (1.0 - 3.0 * math.cos(float(th)))))

    # 3-grid S^2 x S^2 Gauss-Legendre Stratonovich-Weyl quadrature
    quad_results: Dict[str, Any] = {}
    for n_q in (8, 12, 16):
        mu_nodes, mu_w = np.polynomial.legendre.leggauss(n_q)
        sin_th = np.sqrt(np.maximum(1.0 - mu_nodes**2, 0.0))
        n_phi = 2 * n_q
        phi_nodes = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
        w_phi = np.full(n_phi, 1.0 / n_phi)

        vecs = np.column_stack(
            [
                np.outer(sin_th, np.cos(phi_nodes)).ravel(),
                np.outer(sin_th, np.sin(phi_nodes)).ravel(),
                np.outer(mu_nodes, np.ones(n_phi)).ravel(),
            ]
        )
        w_s2 = np.outer(0.5 * mu_w, w_phi).ravel()
        W_sw = 0.25 * (1.0 - 3.0 * (vecs @ vecs.T))
        w_prod = 4.0 * np.outer(w_s2, w_s2)

        e_vals = []
        for x, y in SETTING_PAIRS:
            va = np.array([math.sin(CHSH_ALPHAS[x]), 0.0, math.cos(CHSH_ALPHAS[x])])
            vb = np.array([math.sin(CHSH_BETAS[y]), 0.0, math.cos(CHSH_BETAS[y])])
            fa = math.sqrt(3.0) * (vecs @ va)
            fb = math.sqrt(3.0) * (vecs @ vb)
            e_vals.append(float(np.sum(W_sw * np.outer(fa, fb) * w_prod)))
        s_sw = float(sum(sg * e for sg, e in zip(CHSH_SIGNS, e_vals)))
        quad_results[f"n_theta={n_q}"] = {
            "norm_W_SW": float(np.sum(W_sw * w_prod)),
            "neg_volume_W_SW": float(np.sum(np.maximum(-W_sw, 0.0) * w_prod)),
            "S_CHSH": s_sw,
            "abs_S_minus_2sqrt2": float(abs(abs(s_sw) - S_TSIRELSON)),
        }

    p_table_singlet = np.zeros(16, dtype=float)
    row = 0
    for x, y in SETTING_PAIRS:
        e_xy = -math.cos(CHSH_ALPHAS[x] - CHSH_BETAS[y])
        for a in (1, -1):
            for b in (1, -1):
                p_table_singlet[row] = 0.25 * (1.0 + a * b * e_xy)
                row += 1
    n_minus_singlet, min_q_singlet = _min_lhv_negativity_highs(p_table_singlet)
    n_minus_exact = 0.5 * (math.sqrt(2.0) - 1.0)

    assert max_unitarity_err < 1e-14
    assert max_rho_invariance_err < 1e-14
    assert w_min_v1_err < 1e-14
    assert max_sw_trace_err < 1e-14
    assert quad_results["n_theta=16"]["abs_S_minus_2sqrt2"] < 1e-12
    assert abs(n_minus_singlet - n_minus_exact) < 1e-12

    return {
        "classification": "DIAGNOSTIC_COMPARISON_MODEL",
        "E_half_rotational": float(E_half),
        "max_lorentzian_modulus_err": float(max_unitarity_err),
        "max_singlet_rho_invariance_err": float(max_rho_invariance_err),
        "amplitude_survival_comparison": amp_comparison,
        "operator_bank_werner_stratonovich_weyl_4": {
            "W_min_v1": w_min_v1,
            "W_min_v1_abs_err": w_min_v1_err,
            "W_min_vbell": w_min_vbell,
            "W_min_vbell_abs_err": w_min_vbell_err,
            "max_trace_identity_err": float(max_sw_trace_err),
        },
        "stratonovich_weyl_3grid_quadrature": quad_results,
        "singlet_highs_lp": {
            "abs_S_CHSH": S_TSIRELSON,
            "N_minus_LHV": n_minus_singlet,
            "N_minus_exact_half_sqrt2_m1": n_minus_exact,
            "N_minus_abs_err": float(abs(n_minus_singlet - n_minus_exact)),
            "min_signed_q": min_q_singlet,
        },
    }


def section2_msrjd_marcinkiewicz_and_diffusive_fr_sign_obstruction() -> Dict[str, Any]:
    """Section 2: Classical MSRJD Marcinkiewicz No-Go (NG-IV.62a), Classical Diffusive
    chi_FR=-1 Fermion-Sign Obstruction (NG-IV.62b), and Lorentzian Homotopy Comparison
    (DIAGNOSTIC_COMPARISON_MODEL)."""
    part_b1 = _run_part_b1_msrjd_marcinkiewicz_nogo()
    part_b2 = _run_part_b2_diffusive_fr_sign_nogo()
    part_b3 = _run_part_b3_lorentzian_homotopy_comparison()
    return {
        "part_b1_msrjd_marcinkiewicz_nogo": part_b1,
        "part_b2_diffusive_fr_sign_nogo": part_b2,
        "part_b3_lorentzian_homotopy_comparison": part_b3,
    }


# =============================================================================
# SECTION 3 — T_KEL(1) DEUTSCH-HAYDEN DESCRIPTORS, COMMUTING GELFAND NO-GO
#             (NG-IV.63), AND RENOU (2021) REAL-VS-COMPLEX / VPFT J^2=-I GATE
# =============================================================================


def _pauli_string_8(ops_by_site: Dict[int, str]) -> np.ndarray:
    pmap = {
        "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
        "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
        "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
    }
    return _kron_all([pmap[ops_by_site.get(site, "I")] for site in range(8)])


def _reconstruct_tkel1_graph() -> Tuple[
    List[Tuple[int, int, int]],
    List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    np.ndarray,
]:
    vset = set()
    for p in itertools.permutations((2, 1, 0)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    vset.add(((sx * p[0]) % 4, (sy * p[1]) % 4, (sz * p[2]) % 4))
    verts = sorted(vset)
    edges = set()
    for i, u in enumerate(verts):
        for j in range(i + 1, len(verts)):
            w = verts[j]
            d2 = sum(min(abs(u[k] - w[k]), 4 - abs(u[k] - w[k])) ** 2 for k in range(3))
            if d2 == 2:
                edges.add((u, w))
    edges_sorted = sorted(edges)
    v_idx = {v: i for i, v in enumerate(verts)}
    bd1 = np.zeros((len(verts), len(edges_sorted)), dtype=float)
    for ei, (u, w) in enumerate(edges_sorted):
        bd1[v_idx[u], ei] = -1.0
        bd1[v_idx[w], ei] = +1.0
    return verts, edges_sorted, bd1


def _sympy_landau_tsirelson_identity() -> Dict[str, Any]:
    """Exact non-commutative SymPy proof of B_CHSH^2 = 4 I - [A0, A1][B0, B1]."""
    A0, A1, B0, B1 = sp.symbols("A0 A1 B0 B1", commutative=False)
    B_op = A0 * B0 + A0 * B1 + A1 * B0 - A1 * B1
    raw = sp.expand(B_op * B_op - (4 - (A0 * A1 - A1 * A0) * (B0 * B1 - B1 * B0)))

    total = sp.Integer(0)
    for term in sp.Add.make_args(raw):
        coeff, nc_part = term.as_coeff_Mul()
        seq: List[sp.Symbol] = []
        for fac in sp.Mul.make_args(nc_part):
            if fac == 1:
                continue
            if isinstance(fac, sp.Pow):
                seq.extend([fac.base] * int(fac.exp))
            else:
                seq.append(fac)
        a_seq = [g for g in seq if g in (A0, A1)]
        b_seq = [g for g in seq if g in (B0, B1)]
        for s in (a_seq, b_seq):
            changed = True
            while changed:
                changed = False
                k = 0
                while k + 1 < len(s):
                    if s[k] == s[k + 1]:
                        del s[k : k + 2]
                        changed = True
                    else:
                        k += 1
        mon = sp.Integer(1)
        for g in a_seq + b_seq:
            mon = mon * g
        total += coeff * mon
    residual = sp.expand(total)
    assert residual == 0

    cA, cB = sp.symbols("cA cB", real=True, nonnegative=True)
    gap_decomp = sp.expand((8 - (4 + cA * cB)) - (2 * (2 - cA) + cA * (2 - cB)))
    assert gap_decomp == 0

    return {
        "landau_tsirelson_sympy_residual": int(residual),
        "commutator_floor_decomp_residual": int(gap_decomp),
        "identity": "B_CHSH^2 = 4*I - [A0, A1]*[B0, B1]",
    }


def _run_part_c1_tkel_dh_descriptors() -> Dict[str, Any]:
    """Part C1 (DIAGNOSTIC_COMPARISON_MODEL): Antipodal T_Kel(1) Z_2 Deutsch-Hayden descriptors."""
    p_cycle = operator_bank.tkel_bulk_z2_cycle_projector_24()
    assert p_cycle.shape == (24, 24)
    p_idem_err = float(np.linalg.norm(p_cycle @ p_cycle - p_cycle))
    tr_p_cycle = float(np.real(np.trace(p_cycle)))
    n_logical_modes = int(round(float(np.real(np.trace(np.eye(24, dtype=complex) - p_cycle)))))
    assert p_idem_err < 1e-13
    assert abs(tr_p_cycle - 13.0) < 1e-12
    assert n_logical_modes == 11

    verts, edges, bd1 = _reconstruct_tkel1_graph()
    p_cycle_check = np.eye(24, dtype=float) - bd1.T @ np.linalg.pinv(bd1 @ bd1.T) @ bd1
    p_bank_match_err = float(np.linalg.norm(p_cycle - p_cycle_check))
    assert p_bank_match_err < 1e-14

    stars = {i: [ei for ei, e in enumerate(edges) if verts[i] in e] for i in range(len(verts))}
    best_pair = None
    for i in range(len(verts)):
        for j in range(i + 1, len(verts)):
            if set(stars[i]).isdisjoint(stars[j]):
                u, w = verts[i], verts[j]
                d2 = sum(min(abs(u[k] - w[k]), 4 - abs(u[k] - w[k])) ** 2 for k in range(3))
                if best_pair is None or d2 > best_pair[0]:
                    best_pair = (d2, i, j)
    assert best_pair is not None
    d2_max, idx_A, idx_B = best_pair
    star_A, star_B = stars[idx_A], stars[idx_B]
    assert len(star_A) == 4 and len(star_B) == 4 and set(star_A).isdisjoint(star_B)

    u_A, u_B = bd1[idx_A, :], bd1[idx_B, :]
    uA_in_cycle_err = float(np.linalg.norm(p_cycle @ u_A))
    uB_in_cycle_err = float(np.linalg.norm(p_cycle @ u_B))
    uA_uB_orth = float(abs(np.dot(u_A, u_B)))
    assert uA_in_cycle_err < 1e-14 and uB_in_cycle_err < 1e-14 and uA_uB_orth < 1e-14

    # 256D 8-edge subalgebra on antipodal stars
    I256 = np.eye(256, dtype=complex)
    X_A = _pauli_string_8({0: "X"})
    Y_A = _pauli_string_8({0: "Y", 1: "Z", 2: "Z", 3: "Z"})
    Z_A = _pauli_string_8({0: "Z", 1: "Z", 2: "Z", 3: "Z"})
    sig_A = (X_A, Y_A, Z_A)

    X_B = _pauli_string_8({4: "X"})
    Y_B = _pauli_string_8({4: "Y", 5: "Z", 6: "Z", 7: "Z"})
    Z_B = _pauli_string_8({4: "Z", 5: "Z", 6: "Z", 7: "Z"})
    sig_B = (X_B, Y_B, Z_B)

    su2_err_A = max(
        max(
            float(np.linalg.norm(_comm(0.5 * sig_A[a], 0.5 * sig_A[b]) - 1.0j * (0.5 * sig_A[c]))),
            float(np.linalg.norm(sig_A[a] @ sig_A[a] - I256)),
        )
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    )
    su2_err_B = max(
        max(
            float(np.linalg.norm(_comm(0.5 * sig_B[a], 0.5 * sig_B[b]) - 1.0j * (0.5 * sig_B[c]))),
            float(np.linalg.norm(sig_B[a] @ sig_B[a] - I256)),
        )
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    )
    microcausality_err = max(
        float(np.linalg.norm(_comm(sig_A[a], sig_B[b]))) for a in range(3) for b in range(3)
    )
    assert su2_err_A < 1e-15 and su2_err_B < 1e-15 and microcausality_err == 0.0

    # 4D exact invariant logical subspace
    spec_indices = [(a0 << 7) | (b0 << 3) for a0 in (0, 1) for b0 in (0, 1)]
    V_spec = np.zeros((256, 4), dtype=complex)
    for col, row in enumerate(spec_indices):
        V_spec[row, col] = 1.0
    P_spec = V_spec @ V_spec.conj().T
    invariant_subspace_err = max(float(np.linalg.norm(_comm(op, P_spec))) for op in sig_A + sig_B)
    assert invariant_subspace_err == 0.0

    I4 = np.eye(4, dtype=complex)
    sig_A4 = tuple(V_spec.conj().T @ s @ V_spec for s in sig_A)
    sig_B4 = tuple(V_spec.conj().T @ s @ V_spec for s in sig_B)

    psi_ref_256 = np.zeros(256, dtype=complex)
    psi_ref_256[0] = 1.0
    H_A_256 = (X_A + Z_A) / math.sqrt(2.0)
    CNOT_AB_256 = 0.5 * (I256 + Z_A) + 0.5 * (I256 - Z_A) @ X_B
    U_prep_256 = Z_B @ X_B @ CNOT_AB_256 @ H_A_256
    psi_singlet_256 = U_prep_256 @ psi_ref_256
    S_tot_sq_256 = 1.5 * I256 + 0.5 * sum(sig_A[k] @ sig_B[k] for k in range(3))
    singlet_spin_err = float(np.linalg.norm(S_tot_sq_256 @ psi_singlet_256))
    rot_2pi_A_256 = math.cos(math.pi) * I256 - 1.0j * math.sin(math.pi) * Z_A
    chi_fr_val = float(np.real(np.vdot(psi_singlet_256, rot_2pi_A_256 @ psi_singlet_256)))
    assert singlet_spin_err < 1e-14 and abs(chi_fr_val + 1.0) < 1e-14

    psi_ref = V_spec.conj().T @ psi_ref_256
    U_prep = V_spec.conj().T @ U_prep_256 @ V_spec
    U_prep_dag = U_prep.conj().T
    qA0 = tuple(U_prep_dag @ s @ U_prep for s in sig_A4)
    qB0 = tuple(U_prep_dag @ s @ U_prep for s in sig_B4)

    def _u_wing(sig_y: np.ndarray, angle: float, eye_mat: np.ndarray) -> np.ndarray:
        return math.cos(0.5 * angle) * eye_mat + 1.0j * math.sin(0.5 * angle) * sig_y

    def _evolve_dh_global(alpha: float, beta: float) -> Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
        U_tot = _u_wing(sig_A4[1], alpha, I4) @ _u_wing(sig_B4[1], beta, I4) @ U_prep
        U_dag = U_tot.conj().T
        return tuple(U_dag @ s @ U_tot for s in sig_A4), tuple(U_dag @ s @ U_tot for s in sig_B4)

    def _evolve_dh_local_A(alpha: float) -> Tuple[np.ndarray, ...]:
        U_A_dh = _u_wing(qA0[1], alpha, I4)
        return tuple(U_A_dh.conj().T @ qk @ U_A_dh for qk in qA0)

    def _evolve_dh_local_B(beta: float) -> Tuple[np.ndarray, ...]:
        U_B_dh = _u_wing(qB0[1], beta, I4)
        return tuple(U_B_dh.conj().T @ qk @ U_B_dh for qk in qB0)

    rng = np.random.default_rng(MASTER_SEED)
    chsh_pairs = [(CHSH_ALPHAS[x], CHSH_BETAS[y]) for x, y in SETTING_PAIRS]
    rand_pairs = [(float(a), float(b)) for a, b in rng.uniform(-math.pi, math.pi, size=(16, 2))]
    all_pairs = chsh_pairs + rand_pairs

    max_locality_err_A = 0.0
    max_locality_err_B = 0.0
    max_local_vs_global_err = 0.0
    max_signaling_A = 0.0
    max_signaling_B = 0.0
    max_correlator_err = 0.0
    chsh_correlators: List[float] = []

    for idx_p, (alpha, beta) in enumerate(all_pairs):
        qA_T, qB_T = _evolve_dh_global(alpha, beta)
        qA_loc = _evolve_dh_local_A(alpha)
        qB_loc = _evolve_dh_local_B(beta)
        qA_T_alt, _ = _evolve_dh_global(alpha, beta + 1.37192837)
        _, qB_T_alt = _evolve_dh_global(alpha - 2.19481723, beta)

        for k in range(3):
            max_locality_err_A = max(max_locality_err_A, float(np.linalg.norm(qA_T[k] - qA_T_alt[k])))
            max_locality_err_B = max(max_locality_err_B, float(np.linalg.norm(qB_T[k] - qB_T_alt[k])))
            max_local_vs_global_err = max(
                max_local_vs_global_err,
                float(np.linalg.norm(qA_T[k] - qA_loc[k])),
                float(np.linalg.norm(qB_T[k] - qB_loc[k])),
            )
            max_signaling_A = max(max_signaling_A, abs(float(np.real(np.vdot(psi_ref, qA_T[k] @ psi_ref)))))
            max_signaling_B = max(max_signaling_B, abs(float(np.real(np.vdot(psi_ref, qB_T[k] @ psi_ref)))))

        e_ab = float(np.real(np.vdot(psi_ref, (qA_T[2] @ qB_T[2]) @ psi_ref)))
        max_correlator_err = max(max_correlator_err, abs(e_ab - (-math.cos(alpha - beta))))
        if idx_p < 4:
            chsh_correlators.append(e_ab)

    # Full 256D CHSH cross-check
    full256_locality_err = 0.0
    full256_chsh_vals: List[float] = []
    for alpha, beta in chsh_pairs:
        U1 = _u_wing(Y_A, alpha, I256) @ _u_wing(Y_B, beta, I256) @ U_prep_256
        U2 = _u_wing(Y_A, alpha, I256) @ _u_wing(Y_B, beta + 1.37192837, I256) @ U_prep_256
        qAz_1 = U1.conj().T @ Z_A @ U1
        qAz_2 = U2.conj().T @ Z_A @ U2
        qBz_1 = U1.conj().T @ Z_B @ U1
        full256_locality_err = max(full256_locality_err, float(np.linalg.norm(qAz_1 - qAz_2, ord=2)))
        full256_chsh_vals.append(float(np.real(np.vdot(psi_ref_256, (qAz_1 @ qBz_1) @ psi_ref_256))))
    S_chsh_256 = float(sum(s * e for s, e in zip(CHSH_SIGNS, full256_chsh_vals)))
    S_chsh = float(sum(s * e for s, e in zip(CHSH_SIGNS, chsh_correlators)))

    # Landau-Tsirelson floor & direct cross-check with operator_bank.tkel_antipodal_dh_chsh_4
    lt_sympy = _sympy_landau_tsirelson_identity()
    A0_op = _evolve_dh_local_A(CHSH_ALPHAS[0])[2]
    A1_op = _evolve_dh_local_A(CHSH_ALPHAS[1])[2]
    B0_op = _evolve_dh_local_B(CHSH_BETAS[0])[2]
    B1_op = _evolve_dh_local_B(CHSH_BETAS[1])[2]

    B_chsh_op = A0_op @ B0_op + A0_op @ B1_op + A1_op @ B0_op - A1_op @ B1_op
    comm_A_op = _comm(A0_op, A1_op)
    comm_B_op = _comm(B0_op, B1_op)
    lt_numeric_err = float(np.linalg.norm(B_chsh_op @ B_chsh_op - (4.0 * I4 - comm_A_op @ comm_B_op)))
    comm_A_norm = float(np.linalg.norm(comm_A_op, ord=2))
    comm_B_norm = float(np.linalg.norm(comm_B_op, ord=2))
    B_chsh_norm = float(np.linalg.norm(B_chsh_op, ord=2))

    # Cross-check against operator_bank.tkel_antipodal_dh_chsh_4(0.0, 0.0) in Schrodinger frame
    B_bank = operator_bank.tkel_antipodal_dh_chsh_4(phi_a=0.0, phi_b=0.0)
    B_schrod = U_prep @ B_chsh_op @ U_prep_dag
    opbank_dh_match_err = float(np.linalg.norm(B_schrod + B_bank, ord="fro"))
    eigs_bank = np.sort(np.linalg.eigvalsh(B_bank))
    eigs_expected = np.array([-S_TSIRELSON, 0.0, 0.0, S_TSIRELSON], dtype=float)
    opbank_dh_spec_err = float(np.max(np.abs(eigs_bank - eigs_expected)))

    assert max_locality_err_A < 1e-14 and max_locality_err_B < 1e-14
    assert max_local_vs_global_err < 1e-14 and full256_locality_err < 1e-14
    assert max_signaling_A < 1e-14 and max_signaling_B < 1e-14
    assert max_correlator_err < 1e-14
    assert abs(abs(S_chsh) - S_TSIRELSON) < 1e-14
    assert abs(S_chsh_256 - S_chsh) < 1e-14
    assert lt_numeric_err < 1e-14
    assert abs(comm_A_norm - 2.0) < 1e-14 and abs(comm_B_norm - 2.0) < 1e-14
    assert opbank_dh_match_err < 1e-14 and opbank_dh_spec_err < 1e-14

    return {
        "classification": "DIAGNOSTIC_COMPARISON_MODEL",
        "tkel_tr_p_cycle": tr_p_cycle,
        "tkel_n_logical_modes": n_logical_modes,
        "tkel_bank_cycle_match_err": p_bank_match_err,
        "tkel_bank_dh_chsh_match_err": opbank_dh_match_err,
        "tkel_bank_dh_chsh_spec_err": opbank_dh_spec_err,
        "antipodal_d2": int(d2_max),
        "wing_A_vertex": [int(v) for v in verts[idx_A]],
        "wing_B_vertex": [int(v) for v in verts[idx_B]],
        "wing_A_star_edges": [int(e) for e in star_A],
        "wing_B_star_edges": [int(e) for e in star_B],
        "microcausality_commutator_err": microcausality_err,
        "invariant_subspace_err": invariant_subspace_err,
        "chi_fr_val": chi_fr_val,
        "singlet_spin_err": singlet_spin_err,
        "n_angle_pairs_tested": len(all_pairs),
        "max_locality_err_A": max_locality_err_A,
        "max_locality_err_B": max_locality_err_B,
        "full256_locality_op_err": full256_locality_err,
        "max_local_vs_global_err": max_local_vs_global_err,
        "max_signaling_A": max_signaling_A,
        "max_signaling_B": max_signaling_B,
        "max_correlator_err": max_correlator_err,
        "S_chsh": S_chsh,
        "S_chsh_256": S_chsh_256,
        "abs_S_chsh": float(abs(S_chsh)),
        "chsh_tsirelson_err": float(abs(abs(S_chsh) - S_TSIRELSON)),
        "landau_tsirelson_sympy": lt_sympy,
        "landau_tsirelson_numeric_err": lt_numeric_err,
        "comm_A_norm": comm_A_norm,
        "comm_B_norm": comm_B_norm,
        "B_chsh_norm": B_chsh_norm,
    }


def _random_unitary(n: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((n, n)) + 1.0j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.where(np.abs(d) > 0, np.abs(d), 1.0)
    return q * ph[np.newaxis, :]


def _run_part_c2_commuting_gelfand_nogo() -> Dict[str, Any]:
    """Part C2 (NG-IV.63): Commuting Classical-Field Gelfand Ceiling."""
    a0, a1 = sp.symbols("a0 a1", commutative=True)
    B0, B1 = sp.symbols("B0 B1", commutative=False)
    B_op_Acomm = a0 * (B0 + B1) + a1 * (B0 - B1)
    rhs_Acomm = (
        (1 - a0**2) * (B0 + B1) ** 2
        + (1 - a1**2) * (B0 - B1) ** 2
        + 2 * (1 - B0**2) * (1 + a0 * a1)
        + 2 * (1 - B1**2) * (1 - a0 * a1)
    )
    res_Acomm = sp.expand((4 - B_op_Acomm**2) - rhs_Acomm)

    b0, b1 = sp.symbols("b0 b1", commutative=True)
    A0, A1 = sp.symbols("A0 A1", commutative=False)
    B_op_Bcomm = A0 * (b0 + b1) + A1 * (b0 - b1)
    rhs_Bcomm = (
        (1 - b0**2) * (A0 + A1) ** 2
        + (1 - b1**2) * (A0 - A1) ** 2
        + 2 * (1 - A0**2) * (1 + b0 * b1)
        + 2 * (1 - A1**2) * (1 - b0 * b1)
    )
    res_Bcomm = sp.expand((4 - B_op_Bcomm**2) - rhs_Bcomm)
    res_invol = sp.expand(rhs_Acomm.subs({a0**2: 1, a1**2: 1, B0**2: 1, B1**2: 1}))

    assert res_Acomm == 0 and res_Bcomm == 0 and res_invol == 0

    rng = np.random.default_rng(MASTER_SEED + 101)
    dims = (2, 8, 32, 128)
    dim_reports: List[Dict[str, Any]] = []
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)

    for d_loc in dims:
        U_A = _random_unitary(d_loc, rng)
        eA0 = rng.uniform(-1.0, 1.0, size=d_loc)
        eA1 = rng.uniform(-1.0, 1.0, size=d_loc)
        eA0[0], eA1[0] = 1.0, 1.0
        eA0[1], eA1[1] = 1.0, -1.0
        A0_m = U_A @ np.diag(eA0) @ U_A.conj().T
        A1_m = U_A @ np.diag(eA1) @ U_A.conj().T
        comm_A_err = float(np.linalg.norm(_comm(A0_m, A1_m)))

        combo_A = 0.5 * ((A0_m + math.pi * A1_m) + (A0_m + math.pi * A1_m).conj().T)
        _, V_A = np.linalg.eigh(combo_A)
        A0_d = V_A.conj().T @ A0_m @ V_A
        A1_d = V_A.conj().T @ A1_m @ V_A
        offdiag_A = max(
            float(np.linalg.norm(A0_d - np.diag(np.diag(A0_d)))),
            float(np.linalg.norm(A1_d - np.diag(np.diag(A1_d)))),
        )
        lam_A0 = np.real(np.diag(A0_d))
        lam_A1 = np.real(np.diag(A1_d))

        U_B = _random_unitary(d_loc, rng)
        eB0 = rng.uniform(-1.0, 1.0, size=d_loc)
        eB1 = rng.uniform(-1.0, 1.0, size=d_loc)
        eB0[0], eB1[0] = 1.0, 1.0
        eB0[1], eB1[1] = 1.0, -1.0
        B0_c = U_B @ np.diag(eB0) @ U_B.conj().T
        B1_c = U_B @ np.diag(eB1) @ U_B.conj().T
        combo_B = 0.5 * ((B0_c + math.e * B1_c) + (B0_c + math.e * B1_c).conj().T)
        _, V_B = np.linalg.eigh(combo_B)
        lam_B0 = np.real(np.diag(V_B.conj().T @ B0_c @ V_B))
        lam_B1 = np.real(np.diag(V_B.conj().T @ B1_c @ V_B))

        s_grid = (np.outer(lam_A0, lam_B0 + lam_B1) + np.outer(lam_A1, lam_B0 - lam_B1)).ravel()
        gelfand_max_abs = float(np.max(np.abs(s_grid)))

        n_vars = d_loc * d_loc
        A_eq = np.ones((1, n_vars), dtype=float)
        b_eq = np.array([1.0], dtype=float)
        res_pos = linprog(-s_grid, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
        res_neg = linprog(+s_grid, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
        assert res_pos.success and res_neg.success
        highs_max_abs = max(float(-res_pos.fun), float(-res_neg.fun))

        B0_nc_base = np.kron(np.eye(d_loc // 2, dtype=complex), (Z2 + X2) / math.sqrt(2.0))
        B1_nc_base = np.kron(np.eye(d_loc // 2, dtype=complex), (Z2 - X2) / math.sqrt(2.0))
        U_B_nc = _random_unitary(d_loc, rng)
        B0_nc = U_B_nc @ B0_nc_base @ U_B_nc.conj().T
        B1_nc = U_B_nc @ B1_nc_base @ U_B_nc.conj().T
        comm_B_nc_norm = float(np.linalg.norm(_comm(B0_nc, B1_nc), ord=2))

        B_plus = B0_nc + B1_nc
        B_minus = B0_nc - B1_nc
        one_wing_comm_norm = 0.0
        min_psd_margin = float("inf")
        for m in range(d_loc):
            M_m = lam_A0[m] * B_plus + lam_A1[m] * B_minus
            eigs_m = np.linalg.eigvalsh(0.5 * (M_m + M_m.conj().T))
            one_wing_comm_norm = max(one_wing_comm_norm, float(np.max(np.abs(eigs_m))))
            min_psd_margin = min(min_psd_margin, float(4.0 - np.max(eigs_m**2)))

        assert comm_A_err < 1e-12 and offdiag_A < 1e-11
        assert abs(comm_B_nc_norm - 2.0) < 1e-12
        assert gelfand_max_abs <= 2.0 + 1e-12
        assert highs_max_abs <= 2.0 + 1e-12
        assert one_wing_comm_norm <= 2.0 + 1e-12
        assert min_psd_margin >= -1e-11

        dim_reports.append(
            {
                "D_loc": int(d_loc),
                "comm_A_err": comm_A_err,
                "sim_diag_offdiag_err": offdiag_A,
                "gelfand_2comm_max_abs_S": gelfand_max_abs,
                "highs_lp_max_abs_S": highs_max_abs,
                "one_wing_comm_vs_max_nc_Bob_norm": one_wing_comm_norm,
                "comm_Bob_nc_norm": comm_B_nc_norm,
                "min_eig_4I_minus_B2": min_psd_margin,
            }
        )

    return {
        "classification": "NOGO_THEOREM",
        "nogo_id": "NG-IV.63",
        "sympy_positivstellensatz": {
            "A_comm_B_noncomm_residual": int(res_Acomm),
            "B_comm_A_noncomm_residual": int(res_Bcomm),
            "involution_B2_minus_4I_residual": int(res_invol),
            "all_residuals_zero": True,
        },
        "dimension_sweep": dim_reports,
        "max_highs_lp_abs_S": max(r["highs_lp_max_abs_S"] for r in dim_reports),
        "max_one_wing_comm_norm": max(r["one_wing_comm_vs_max_nc_Bob_norm"] for r in dim_reports),
        "universal_commuting_ceiling": 2.0,
    }


def _cayley_ortho(params: np.ndarray, n: int) -> np.ndarray:
    A = np.zeros((n, n), dtype=float)
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            A[i, j] = params[idx]
            A[j, i] = -params[idx]
            idx += 1
    return np.linalg.solve(np.eye(n) - A, np.eye(n) + A)


def _run_part_c3_renou_complex_gate_and_vpft_j() -> Dict[str, Any]:
    """Part C3: Renou et al. (2021) Real-vs-Complex Network Gate + VPFT Native J^2 = -I Lock."""
    # 1. Exact 2048-vertex bilocal classical bound T_cl <= 6.0
    a_vals = np.array(list(itertools.product((-1.0, 1.0), repeat=3)), dtype=float)
    c_vals = np.array(list(itertools.product((-1.0, 1.0), repeat=6)), dtype=float)
    max_cl = -1e9
    min_cl = +1e9
    n_vertices = 0
    for b in range(4):
        s1, s2, s3 = RENOU_SIGNS[b]
        S12 = s1 * a_vals[:, 0:1] * (c_vals[:, 0:1].T + c_vals[:, 1:2].T) + s2 * a_vals[:, 1:2] * (
            c_vals[:, 0:1].T - c_vals[:, 1:2].T
        )
        S13 = s1 * a_vals[:, 0:1] * (c_vals[:, 2:3].T + c_vals[:, 3:4].T) + s3 * a_vals[:, 2:3] * (
            c_vals[:, 2:3].T - c_vals[:, 3:4].T
        )
        S23 = s2 * a_vals[:, 1:2] * (c_vals[:, 4:5].T + c_vals[:, 5:6].T) + s3 * a_vals[:, 2:3] * (
            c_vals[:, 4:5].T - c_vals[:, 5:6].T
        )
        tot = S12 + S13 + S23
        max_cl = max(max_cl, float(np.max(tot)))
        min_cl = min(min_cl, float(np.min(tot)))
        n_vertices += int(tot.size)
    assert n_vertices == 2048 and abs(max_cl - 6.0) < 1e-12 and abs(min_cl + 6.0) < 1e-12

    # 2. Complex QM saturation T_C = 6*sqrt(2) (DIAGNOSTIC_COMPARISON_MODEL)
    Z_c = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    X_c = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Y_c = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    A_c = [Z_c, X_c, Y_c]
    C_c = [
        (Z_c + X_c) / math.sqrt(2.0),
        (Z_c - X_c) / math.sqrt(2.0),
        (Z_c + Y_c) / math.sqrt(2.0),
        (Z_c - Y_c) / math.sqrt(2.0),
        (X_c + Y_c) / math.sqrt(2.0),
        (X_c - Y_c) / math.sqrt(2.0),
    ]
    phi_p = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    psi_global = np.kron(phi_p, phi_p)
    bell_vecs = [
        np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0),
        np.array([1.0, 0.0, 0.0, -1.0], dtype=complex) / math.sqrt(2.0),
        np.array([0.0, 1.0, 1.0, 0.0], dtype=complex) / math.sqrt(2.0),
        np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0),
    ]
    Pi_B = [np.outer(v, v.conj()) for v in bell_vecs]
    T_complex = 0.0
    for b in range(4):
        for i, j, w1, w2, z in RENOU_PAIRS:
            OpA = w1 * RENOU_SIGNS[b, i] * A_c[i] + w2 * RENOU_SIGNS[b, j] * A_c[j]
            T_complex += float(np.real(np.vdot(psi_global, _kron_all([OpA, Pi_B[b], C_c[z]]) @ psi_global)))
    exact_6sqrt2 = 6.0 * math.sqrt(2.0)
    err_T_complex = float(abs(T_complex - exact_6sqrt2))
    assert err_T_complex < 1e-14

    # 3. Real-QM obstruction: C^2 -> R^4 2-source doubling collapse + d=2, 4 optimization
    I2 = np.eye(2, dtype=float)
    X_r = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)
    Z_r = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=float)
    J_r = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)
    Z4, X4, Y4 = np.kron(Z_r, I2), np.kron(X_r, I2), np.kron(J_r, J_r)
    A4 = [Z4, X4, Y4]
    C4 = [
        (Z4 + X4) / math.sqrt(2.0),
        (Z4 - X4) / math.sqrt(2.0),
        (Z4 + Y4) / math.sqrt(2.0),
        (Z4 - Y4) / math.sqrt(2.0),
        (X4 + Y4) / math.sqrt(2.0),
        (X4 - Y4) / math.sqrt(2.0),
    ]
    P_single = np.kron(I2, np.diag([1.0, -1.0])) / 2.0
    T_single_R4 = sum(
        float(
            np.trace(
                P_single.T
                @ (w1 * RENOU_SIGNS[0, i] * A4[i] + w2 * RENOU_SIGNS[0, j] * A4[j])
                @ P_single
                @ C4[z]
            )
        )
        for i, j, w1, w2, z in RENOU_PAIRS
    )
    assert abs(T_single_R4 - exact_6sqrt2) < 1e-13

    KA = [P_single.T @ a @ P_single for a in A4]
    KC = [P_single @ c @ P_single.T for c in C4]
    W_doubled = [
        0.5 * (w + w.T)
        for w in (
            sum(
                np.kron(w1 * RENOU_SIGNS[b, i] * KA[i] + w2 * RENOU_SIGNS[b, j] * KA[j], KC[z])
                for i, j, w1, w2, z in RENOU_PAIRS
            )
            for b in range(4)
        )
    ]
    assert (
        max(
            float(np.linalg.norm(_comm(W_doubled[a], W_doubled[b])))
            for a in range(4)
            for b in range(a + 1, 4)
        )
        < 1e-13
    )
    rng = np.random.default_rng(MASTER_SEED + 303)
    M_comb = sum(float(rng.standard_normal()) * Wb for Wb in W_doubled)
    _, U_joint = np.linalg.eigh(0.5 * (M_comb + M_comb.T))
    assert (
        max(
            float(
                np.linalg.norm(
                    (U_joint.T @ Wb @ U_joint) - np.diag(np.diag(U_joint.T @ Wb @ U_joint))
                )
            )
            for Wb in W_doubled
        )
        < 1e-12
    )
    joint_eigs = np.array([np.diag(U_joint.T @ Wb @ U_joint) for Wb in W_doubled])
    T_two_source_R4 = float(np.sum(np.max(joint_eigs, axis=0)))
    assert abs(T_two_source_R4 - 4.0 * math.sqrt(2.0)) < 1e-13

    def _neg_T_d2(x: np.ndarray) -> float:
        P_AB = x[0:4].reshape(2, 2)
        n1 = float(np.linalg.norm(P_AB))
        P_BC = x[4:8].reshape(2, 2)
        n2 = float(np.linalg.norm(P_BC))
        if n1 < 1e-9 or n2 < 1e-9:
            return 0.0
        P_AB = P_AB / n1
        P_BC = P_BC / n2
        U_B = _cayley_ortho(x[8:14], 4)
        V = [P_AB @ U_B[b].reshape(2, 2) @ P_BC for b in range(4)]
        A = [
            np.array([[math.cos(t), math.sin(t)], [math.sin(t), -math.cos(t)]], dtype=float)
            for t in x[14:17]
        ]
        tot = 0.0
        for i, j, w1, w2, _ in RENOU_PAIRS:
            M = sum(
                V[b].T @ (w1 * RENOU_SIGNS[b, i] * A[i] + w2 * RENOU_SIGNS[b, j] * A[j]) @ V[b]
                for b in range(4)
            )
            # Exact closed-form trace norm |l1| + |l2| of 2x2 symmetric matrix 0.5*(M + M^T)
            m00 = float(M[0, 0])
            m11 = float(M[1, 1])
            m01 = 0.5 * float(M[0, 1] + M[1, 0])
            tot += max(abs(m00 + m11), math.hypot(m00 - m11, 2.0 * m01))
        return -tot

    bell_init_x = np.zeros(17, dtype=float)
    bell_init_x[0:4] = (np.eye(2) / math.sqrt(2.0)).ravel()
    bell_init_x[4:8] = (np.eye(2) / math.sqrt(2.0)).ravel()
    bell_init_x[14:17] = [0.0, 0.5 * math.pi, 0.0]
    best_d2 = 0.0
    for x0 in [bell_init_x + 0.05 * rng.standard_normal(17)] + [
        rng.standard_normal(17) for _ in range(3)
    ]:
        res = minimize(_neg_T_d2, x0, method="BFGS", options={"maxiter": 55})
        best_d2 = max(best_d2, -float(res.fun))

    BSM_Q = [
        np.array([[1.0, 0.0], [0.0, 1.0]]) / math.sqrt(2.0),
        np.array([[1.0, 0.0], [0.0, -1.0]]) / math.sqrt(2.0),
        np.array([[0.0, 1.0], [1.0, 0.0]]) / math.sqrt(2.0),
        np.array([[0.0, 1.0], [-1.0, 0.0]]) / math.sqrt(2.0),
    ]
    Pi4_bell = [
        sum(
            np.outer(np.kron(BSM_Q[b], B_f).ravel(), np.kron(BSM_Q[b], B_f).ravel())
            for B_f in BSM_Q
        )
        for b in range(4)
    ]

    def _seesaw_real_d4(mode: str, n_iters: int) -> float:
        d = 4
        if mode == "doubled_bell":
            P_AB = P_single + 0.04 * rng.standard_normal((d, d))
            P_BC = P_single + 0.04 * rng.standard_normal((d, d))
            P_AB /= np.linalg.norm(P_AB)
            P_BC /= np.linalg.norm(P_BC)
            A = [a.copy() for a in A4]
            Pi = [0.8 * p + 0.05 * np.eye(16) for p in Pi4_bell]
        else:
            P_AB = rng.standard_normal((d, d))
            P_AB /= np.linalg.norm(P_AB)
            P_BC = rng.standard_normal((d, d))
            P_BC /= np.linalg.norm(P_BC)
            A = []
            for _ in range(3):
                M = rng.standard_normal((d, d))
                _, V = np.linalg.eigh(M + M.T)
                A.append(V @ np.diag([-1.0, -1.0, 1.0, 1.0]) @ V.T)
            pos = [m.T @ m for m in (rng.standard_normal((16, 16)) for _ in range(4))]
            S_pos = sum(pos)
            vals, vecs = np.linalg.eigh(0.5 * (S_pos + S_pos.T))
            Sih = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-12))) @ vecs.T
            Pi = [Sih @ p @ Sih for p in pos]

        C = [np.eye(d, dtype=float) for _ in range(6)]
        for _ in range(n_iters):
            KA_cur = [P_AB.T @ A[i] @ P_AB for i in range(3)]
            Pi4 = [p.reshape(d, d, d, d) for p in Pi]
            MB2 = [[np.einsum("ac,abcd->bd", KA_cur[i], Pi4[b]) for i in range(3)] for b in range(4)]
            for i, j, w1, w2, z in RENOU_PAIRS:
                N = sum(
                    w1 * RENOU_SIGNS[b, i] * MB2[b][i] + w2 * RENOU_SIGNS[b, j] * MB2[b][j]
                    for b in range(4)
                )
                N = P_BC.T @ (0.5 * (N + N.T)) @ P_BC
                vals, vecs = np.linalg.eigh(0.5 * (N + N.T))
                C[z] = vecs @ np.diag(np.where(vals >= 0.0, 1.0, -1.0)) @ vecs.T

            KC_cur = [P_BC @ C[z] @ P_BC.T for z in range(6)]
            MB1 = [[np.einsum("bd,abcd->ac", KC_cur[z], Pi4[b]) for z in range(6)] for b in range(4)]
            for idx in range(3):
                N = sum(w * RENOU_SIGNS[b, idx] * MB1[b][z] for b in range(4) for z, w in RENOU_A_TERMS[idx])
                N = P_AB @ (0.5 * (N + N.T)) @ P_AB.T
                vals, vecs = np.linalg.eigh(0.5 * (N + N.T))
                A[idx] = vecs @ np.diag(np.where(vals >= 0.0, 1.0, -1.0)) @ vecs.T

            KA_cur = [P_AB.T @ A[i] @ P_AB for i in range(3)]
            W = [
                0.5 * (w + w.T)
                for w in (
                    sum(
                        np.kron(w1 * RENOU_SIGNS[b, i] * KA_cur[i] + w2 * RENOU_SIGNS[b, j] * KA_cur[j], KC_cur[z])
                        for i, j, w1, w2, z in RENOU_PAIRS
                    )
                    for b in range(4)
                )
            ]
            c_shift = max(0.0, -min(float(np.linalg.eigvalsh(Wb)[0]) for Wb in W)) + 0.15
            Wpos = [Wb + c_shift * np.eye(16) for Wb in W]
            Ks = []
            for b in range(4):
                vals, vecs = np.linalg.eigh(0.5 * (Pi[b] + Pi[b].T))
                Ks.append(vecs @ np.diag(np.sqrt(np.maximum(vals, 0.0))) @ vecs.T)
            for _ in range(6):
                G = [Wpos[b] @ Ks[b] for b in range(4)]
                S_g = sum(Gb.T @ Gb for Gb in G)
                vals, vecs = np.linalg.eigh(0.5 * (S_g + S_g.T))
                Sih = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-14))) @ vecs.T
                Ks = [Gb @ Sih for Gb in G]
            Pi = [Kb.T @ Kb for Kb in Ks]

            Pi4 = [p.reshape(d, d, d, d) for p in Pi]
            H_AB = sum(
                np.kron(
                    w1 * RENOU_SIGNS[b, i] * A[i] + w2 * RENOU_SIGNS[b, j] * A[j],
                    np.einsum("bd,abcd->ac", KC_cur[z], Pi4[b]),
                )
                for b in range(4)
                for i, j, w1, w2, z in RENOU_PAIRS
            )
            _, vecs = np.linalg.eigh(0.5 * (H_AB + H_AB.T))
            P_AB = vecs[:, -1].reshape(d, d)

            KA_cur = [P_AB.T @ A[i] @ P_AB for i in range(3)]
            H_BC = sum(
                np.kron(
                    np.einsum(
                        "ac,abcd->bd",
                        w1 * RENOU_SIGNS[b, i] * KA_cur[i] + w2 * RENOU_SIGNS[b, j] * KA_cur[j],
                        Pi4[b],
                    ),
                    C[z],
                )
                for b in range(4)
                for i, j, w1, w2, z in RENOU_PAIRS
            )
            _, vecs = np.linalg.eigh(0.5 * (H_BC + H_BC.T))
            P_BC = vecs[:, -1].reshape(d, d)

        KA_cur = [P_AB.T @ A[i] @ P_AB for i in range(3)]
        KC_cur = [P_BC @ C[z] @ P_BC.T for z in range(6)]
        return float(
            sum(
                np.trace(
                    Pi[b]
                    @ sum(
                        np.kron(w1 * RENOU_SIGNS[b, i] * KA_cur[i] + w2 * RENOU_SIGNS[b, j] * KA_cur[j], KC_cur[z])
                        for i, j, w1, w2, z in RENOU_PAIRS
                    )
                )
                for b in range(4)
            )
        )

    best_d4 = max(
        [_seesaw_real_d4("doubled_bell", 28) for _ in range(2)]
        + [_seesaw_real_d4("random", 24) for _ in range(2)]
    )
    best_real_numeric = max(best_d2, best_d4)
    assert best_real_numeric <= 6.829
    assert best_real_numeric < RENOU_REAL_NPA_BOUND < exact_6sqrt2

    # 4. VPFT Native Real-Block Canonical Symplectic J^2 = -I + L3.2.0 Hopf U(1) Lock
    #    Uses canonical J_4 = [[0, -I_2], [I_2, 0]] matching operator_bank.vpft_symplectic_su2_real_4!
    I2_s = sp.eye(2)
    Z2_s = sp.zeros(2)
    J4_s = sp.Matrix([[Z2_s, -I2_s], [I2_s, Z2_s]])
    j_sq_plus_I_sympy = int(sum(abs(x) for x in (J4_s * J4_s + sp.eye(4))))
    j_skew_sympy = int(sum(abs(x) for x in (J4_s + J4_s.T)))

    sx_s = sp.Matrix([[0, 1], [1, 0]])
    sz_s = sp.Matrix([[1, 0], [0, -1]])
    by_s = sp.Matrix([[0, -1], [1, 0]])

    def _phi_J_sympy(M_R: sp.Matrix, M_I: sp.Matrix) -> sp.Matrix:
        return sp.Matrix.vstack(sp.Matrix.hstack(M_R, -M_I), sp.Matrix.hstack(M_I, M_R))

    Sig_x_s = _phi_J_sympy(sx_s, Z2_s)
    Sig_y_s = _phi_J_sympy(Z2_s, by_s)
    Sig_z_s = _phi_J_sympy(sz_s, Z2_s)

    su2_sympy_res = sum(
        int(sum(abs(x) for x in (A * B - B * A - 2 * J4_s * C)))
        for A, B, C in ((Sig_x_s, Sig_y_s, Sig_z_s), (Sig_y_s, Sig_z_s, Sig_x_s), (Sig_z_s, Sig_x_s, Sig_y_s))
    )
    j_comm_sympy_res = sum(
        int(sum(abs(x) for x in (S * J4_s - J4_s * S))) for S in (Sig_x_s, Sig_y_s, Sig_z_s)
    )

    x1, x2, y1, y2, phi = sp.symbols("x1 x2 y1 y2 phi", real=True)
    q_s = sp.Matrix([x1, x2, y1, y2])
    R_hopf = sp.cos(phi) * sp.eye(4) + sp.sin(phi) * J4_s  # exp(+phi J_4)
    q_rot = R_hopf * q_s
    hopf_invar_res = 0
    hopf_s_sq = sp.Integer(0)
    for Sig in (Sig_x_s, Sig_y_s, Sig_z_s):
        s_orig = (q_s.T * Sig * q_s)[0]
        s_rot = (q_rot.T * Sig * q_rot)[0]
        hopf_invar_res += int(sp.simplify(s_rot - s_orig) != 0)
        hopf_s_sq += s_orig**2
    hopf_sphere_res = sp.simplify(hopf_s_sq - (x1**2 + x2**2 + y1**2 + y2**2) ** 2)
    assert (
        j_sq_plus_I_sympy == 0
        and j_skew_sympy == 0
        and su2_sympy_res == 0
        and j_comm_sympy_res == 0
        and hopf_invar_res == 0
        and hopf_sphere_res == 0
    )

    # Pull pure-real 4x4 symplectic generators directly from operator_bank.vpft_symplectic_su2_real_4
    sx_bank = operator_bank.vpft_symplectic_su2_real_4(phi_hopf=0.0, theta_tilt=0.5 * math.pi)
    sy_bank = operator_bank.vpft_symplectic_su2_real_4(phi_hopf=0.5 * math.pi, theta_tilt=0.5 * math.pi)
    sz_bank = operator_bank.vpft_symplectic_su2_real_4(phi_hopf=0.0, theta_tilt=0.0)
    max_bank_imag = max(
        float(np.max(np.abs(np.imag(m)))) for m in (sx_bank, sy_bank, sz_bank)
    )
    assert max_bank_imag == 0.0
    Sig_x = np.real(sx_bank)
    Sig_y = np.real(sy_bank)
    Sig_z = np.real(sz_bank)

    Z2_f = np.zeros((2, 2), dtype=float)
    J4 = np.block([[Z2_f, -I2], [I2, Z2_f]])
    j4_err = float(np.linalg.norm(J4 @ J4 + np.eye(4)))
    su2_num_err = max(
        float(np.linalg.norm(_comm(A, B) - 2.0 * (J4 @ C)))
        for A, B, C in ((Sig_x, Sig_y, Sig_z), (Sig_y, Sig_z, Sig_x), (Sig_z, Sig_x, Sig_y))
    )
    assert j4_err == 0.0 and su2_num_err < 1e-14

    def _phi_J_kron(A_blk: np.ndarray, B_blk: np.ndarray) -> np.ndarray:
        """Purely real-matrix J-linear tensor product (x)_J for Phi(M_R + i M_I) = [[M_R, -M_I], [M_I, M_R]]."""
        nA = A_blk.shape[0] // 2
        nB = B_blk.shape[0] // 2
        AR, AI = A_blk[:nA, :nA], A_blk[nA:, :nA]
        BR, BI = B_blk[:nB, :nB], B_blk[nB:, :nB]
        CR = np.kron(AR, BR) - np.kron(AI, BI)
        CI = np.kron(AR, BI) + np.kron(AI, BR)
        return np.block([[CR, -CI], [CI, CR]])

    # Verify generic complex state expectation identity [v_R; v_I]^T Phi_J(M) [v_R; v_I] === Re(v^dag M v)
    rng_chk = np.random.default_rng(MASTER_SEED + 777)
    z_test = rng_chk.standard_normal(2) + 1.0j * rng_chk.standard_normal(2)
    z_test /= np.linalg.norm(z_test)
    z_real_vec = np.concatenate([np.real(z_test), np.imag(z_test)])
    symp_expect_err = float(abs(float(z_real_vec @ Sig_y @ z_real_vec) - float(np.real(np.vdot(z_test, Y_c @ z_test)))))
    assert symp_expect_err < 1e-14

    A_real = [Sig_z, Sig_x, Sig_y]
    C_real = [
        (Sig_z + Sig_x) / math.sqrt(2.0),
        (Sig_z - Sig_x) / math.sqrt(2.0),
        (Sig_z + Sig_y) / math.sqrt(2.0),
        (Sig_z - Sig_y) / math.sqrt(2.0),
        (Sig_x + Sig_y) / math.sqrt(2.0),
        (Sig_x - Sig_y) / math.sqrt(2.0),
    ]
    bell_real = [
        np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2.0),
        np.array([1.0, 0.0, 0.0, -1.0]) / math.sqrt(2.0),
        np.array([0.0, 1.0, 1.0, 0.0]) / math.sqrt(2.0),
        np.array([0.0, 1.0, -1.0, 0.0]) / math.sqrt(2.0),
    ]
    Pi_B_real = [
        np.block([[np.outer(v, v), np.zeros((4, 4))], [np.zeros((4, 4)), np.outer(v, v)]])
        for v in bell_real
    ]
    phi_p_r = np.array([1.0, 0.0, 0.0, 1.0], dtype=float) / math.sqrt(2.0)
    psi_32 = np.concatenate([np.kron(phi_p_r, phi_p_r), np.zeros(16, dtype=float)])
    J32 = np.block([[np.zeros((16, 16)), -np.eye(16)], [np.eye(16), np.zeros((16, 16))]])
    j32_err = float(np.linalg.norm(J32 @ J32 + np.eye(32)))

    T_symplectic_real = 0.0
    max_j32_comm_err = 0.0
    for b in range(4):
        for i, j, w1, w2, z in RENOU_PAIRS:
            OpA_r = w1 * RENOU_SIGNS[b, i] * A_real[i] + w2 * RENOU_SIGNS[b, j] * A_real[j]
            Op32 = _phi_J_kron(_phi_J_kron(OpA_r, Pi_B_real[b]), C_real[z])
            max_j32_comm_err = max(max_j32_comm_err, float(np.linalg.norm(_comm(Op32, J32))))
            T_symplectic_real += float(psi_32 @ Op32 @ psi_32)

    symp_err_vs_6sqrt2 = float(abs(T_symplectic_real - exact_6sqrt2))
    assert j32_err == 0.0 and max_j32_comm_err < 1e-14 and symp_err_vs_6sqrt2 < 1e-14

    return {
        "classical_bilocal": {
            "classification": "NOGO_THEOREM",
            "n_deterministic_vertices": n_vertices,
            "classical_max_T": max_cl,
            "classical_min_T": min_cl,
        },
        "complex_qm_comparison": {
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "T_complex": T_complex,
            "exact_6_sqrt2": exact_6sqrt2,
            "err_vs_6_sqrt2": err_T_complex,
        },
        "real_qm_obstruction": {
            "classification": "NOGO_THEOREM",
            "single_source_R4_doubled_T": float(T_single_R4),
            "two_source_R4_doubled_exact_POVM_T": T_two_source_R4,
            "d2_real_BFGS_max_T": float(best_d2),
            "d4_real_seesaw_max_T": float(best_d4),
            "best_real_numeric_T": float(best_real_numeric),
            "renou_universal_real_NPA_bound": RENOU_REAL_NPA_BOUND,
            "complex_minus_real_NPA_gap": float(exact_6sqrt2 - RENOU_REAL_NPA_BOUND),
            "complex_minus_real_numeric_gap": float(exact_6sqrt2 - best_real_numeric),
        },
        "vpft_symplectic_hopf_j_lock": {
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "native_symplectic_hopf_sympy_residuals": {
                "J2_plus_I": j_sq_plus_I_sympy,
                "J_skew": j_skew_sympy,
                "su2_closure": su2_sympy_res,
                "J_commutant": j_comm_sympy_res,
                "hopf_U1_invariance_failures": hopf_invar_res,
                "hopf_S2_norm": int(hopf_sphere_res),
            },
            "operator_bank_vpft_symplectic_su2_real_4_max_imag": max_bank_imag,
            "numeric_J4_sq_plus_I_err": j4_err,
            "numeric_J32_sq_plus_I_err": j32_err,
            "numeric_su2_closure_err": su2_num_err,
            "numeric_complex_expectation_match_err": symp_expect_err,
            "max_Op32_J32_commutator_err": max_j32_comm_err,
            "T_symplectic_real_block": T_symplectic_real,
            "err_vs_6_sqrt2": symp_err_vs_6sqrt2,
        },
    }


def section3_commuting_gelfand_nogo_tkel_dh_descriptors_and_renou_j_gate() -> Dict[str, Any]:
    """Section 3: Antipodal T_Kel(1) Z_2 Deutsch-Hayden local descriptors
    (DIAGNOSTIC_COMPARISON_MODEL), Commuting Classical-Field Gelfand Ceiling
    (NG-IV.63), and Renou et al. (2021) Real-vs-Complex Gate + VPFT Native J^2 = -I."""
    part_c1 = _run_part_c1_tkel_dh_descriptors()
    part_c2 = _run_part_c2_commuting_gelfand_nogo()
    part_c3 = _run_part_c3_renou_complex_gate_and_vpft_j()
    return {
        "part_c1_tkel_dh_local_descriptors": part_c1,
        "part_c2_commuting_gelfand_nogo": part_c2,
        "part_c3_renou_complex_gate_and_vpft_j": part_c3,
    }


# =============================================================================
# MASTER BUNDLE ENTRYPOINT
# =============================================================================


def run_round22_bell_foundations_bundle() -> Dict[str, Any]:
    """Run all three Round 22 sections, assert all scientific-rigor tags & numerical
    bounds, and return a clean JSON-serializable summary bundle."""
    s1 = section1_nonlinear_time_symmetric_wood_spekkens_and_lefschetz()
    s2 = section2_msrjd_marcinkiewicz_and_diffusive_fr_sign_obstruction()
    s3 = section3_commuting_gelfand_nogo_tkel_dh_descriptors_and_renou_j_gate()

    # Cross-section scientific-rigor classification assertions
    assert s1["part_a2_wood_spekkens_nogo"]["classification"] == "NOGO_THEOREM"
    assert s1["part_a3_picard_lefschetz_ctp"]["classification"] == "DIAGNOSTIC_COMPARISON_MODEL"
    assert s2["part_b1_msrjd_marcinkiewicz_nogo"]["classification"] == "NOGO_THEOREM"
    assert (
        s2["part_b1_msrjd_marcinkiewicz_nogo"]["quantum_moyal_comparison"]["classification"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )
    assert s2["part_b2_diffusive_fr_sign_nogo"]["classification"] == "NOGO_THEOREM"
    assert (
        s2["part_b3_lorentzian_homotopy_comparison"]["classification"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )
    assert (
        s3["part_c1_tkel_dh_local_descriptors"]["classification"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )
    assert s3["part_c2_commuting_gelfand_nogo"]["classification"] == "NOGO_THEOREM"
    assert (
        s3["part_c3_renou_complex_gate_and_vpft_j"]["complex_qm_comparison"]["classification"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )
    assert (
        s3["part_c3_renou_complex_gate_and_vpft_j"]["vpft_symplectic_hopf_j_lock"]["classification"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )

    return {
        "section1": s1,
        "section2": s2,
        "section3": s3,
        "passed_all_assertions": True,
    }
