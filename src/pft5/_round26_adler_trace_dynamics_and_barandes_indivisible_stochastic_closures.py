#!/usr/bin/env python3
r"""Round 26 Production Solver Module
(`_round26_adler_trace_dynamics_and_barandes_indivisible_stochastic_closures.py`)
===============================================================================
Standalone, zero-exploratory-import production module consolidating ALL verified
symbolic (SymPy `0`-res), numerical (3-grid Stormer-Verlet, 2D Gauss-Hermite,
3-grid Nakajima-Zwanzig RK4, 64-state two-wing Vortoid bath, 16-vertex HiGHS
LPs), and `operator_bank` cross-check proofs from Round 26 (Probes A and B):

  1. `part_a_adler_trace_dynamics` (`NG-IV.70`):
     - Part A1 (`EXACT_TRACE_ALGEBRA`):
       Exact SymPy (`0` residual) derivation of cyclic-trace Hamilton equations,
       exact Adler-Millard charge conservation `dC_tilde/dt === 0`, and exact
       energy conservation `dH/dt === 0` for a nonlinear quartic unitary-invariant
       matrix Hamiltonian; 3-grid Stormer-Verlet symplectic matrix integration
       (`dt in {0.02, 0.01, 0.005}`, `T = 1.0`) on `G_V`'s 6D twin-odd `SU(3)_c`
       matrix fiber verifying `O(dt^2)` energy convergence (`p in [1.95, 2.05]`),
       `convergence_order_verified: True`, and exact `||C_tilde(t) - C_tilde(0)||_F < 1e-13`;
       cross-check of `operator_bank.adler_millard_gv_commutator_12`
       (`QM.ADLER_MILLARD_GV_12`).
     - Part A2 (`NOGO_THEOREM`):
       Exact SymPy (`0` residual) + 2D Gauss-Hermite (`< 1e-14`) Gaussian matrix
       integral and scaling Ward identity for pure bosonic `2K x 2K` Hermitian
       oscillators coupled to Kramers-paired anti-Hermitian chemical potential
       `lambda_tilde = i * mu_0 * diag(+I_K, -I_K)`: exact normalizability iff
       `|mu_0| / (tau * omega) < 1/2`, exact `<[Q, P]>` formula, frequency-dependent
       `hbar_eff(omega)` violating `L6.0.0` universality across `T_Vor`'s
       acoustic-to-optical band spectrum with pole at `omega_crit = 2|mu_0|/tau`
       and acoustic divergence at `omega -> 0+` (scoped to quadratic/Gaussian bosonic
       normal modes), contrasted symbolically (`0` res) with a Grassmann-odd fermionic
       Berezin determinant whose Ward identity `tau*<H_F> + <Tr(lambda_tilde C_F)> = -4K^2`
       cancels the bosonic UV equipartition constant `(n_B - n_F)*4K^2` at `n_B = n_F`
       (NOT a claim that `<C_B> = <C_F>`; Adler's `tau -> 0` limit additionally requires
       nonlinear bosonic stabilization).
     - Part A3 (`NOGO_THEOREM` vs. `DIAGNOSTIC_COMPARISON_MODEL`, `NG-IV.70`):
       Exhaustive audit of 2-wing matrix embeddings on `G_V / T_Kel`:
       (i)   Shared local `N x N` block (`N in {2, 3, 6}`) -> generic
             microcausality violation;
       (ii)  Block-diagonal direct sum `M_{d_A} (+) M_{d_B}` (`d in {3, 6}`) ->
             `[A(+)0, 0(+)B] === 0` yet `(A(+)0)(0(+)B) === 0` and
             `dim(su(3)+su(3))/dim(su(9)) = 16/80 = 1/5`
             (`INV.ADLER_SU3_DIRECT_OVER_TENSOR_LIE_1_5`);
       (iii) Positive Adler canonical ensemble `rho_Adler(Q, P) >= 0` + local
             deterministic trace-sign readouts -> 16-vertex HiGHS LP
             `|S_CHSH| <= 2.0` (`N_- = 0.0`) & 20,000-draw exact Gaussian Adler
             MC (`|S_CHSH| <= 2.0`, `Delta P_sig < 0.02`);
       (iv)  `DIAGNOSTIC_COMPARISON_MODEL` Kronecker-tensor operator-trace
             readout (`N = 2^{N_sites}`): 1-source CHSH hits `2*sqrt(2)`
             (`< 1e-14`), yet on Renou et al.'s 2-source network (`L6.2.8`
             `NG-IV.64`) independent uncoupled `lambda_1, lambda_2` average
             50/50 over aligned/anti-aligned `i_eff` signs and collapse to
             `T = 4*sqrt(2) = 5.656854 < 7.6605` (`< 1e-14`), requiring a
             global source-independence-breaking `lambda_glob` to reach
             `T = 6*sqrt(2)`.

  2. `part_b_barandes_indivisible_stochastic` (`NG-IV.71` / `NG-IV.55`):
     - Part B1 (`NATIVE_MORI_ZWANZIG_INDIVISIBILITY`):
       Exact SymPy (`0` res) `6 -> 3` non-lumpability & Nakajima-Zwanzig memory
       kernel proof + finite-`t` integro-differential equation check; full
       `12 -> 3` `G_V` fast-cycle Markov generator + 3-grid RK4 convergence
       study (`N_steps in {50, 100, 200}`, `p in [3.95, 4.05]`,
       `convergence_order_verified: True`, finest error `< 1e-9`), direct
       composite Simpson Volterra integral cross-check (`< 1e-8`), and strict
       Chapman-Kolmogorov indivisibility with negative formal divider entries.
     - Part B2 (`NOGO_THEOREM` + `DIAGNOSTIC_COMPARISON_MODEL`):
       Exact SymPy (`0` res) Jarlskog `3x3` unistochasticity polygon inequality
       `4*J^2(B) >= 0`, Heron factorization, and global Birkhoff maximum `1/27`
       (`INV.JARLSKOG_UNISTOCHASTIC_MAX_1_27`); Perron-Frobenius strict
       positivity on `12 -> 3` `G_V` (`0` destructive-interference zeros across
       200 time points); explicit non-unistochastic classical Birkhoff witnesses
       (`4*J^2 < -0.01`, exact `-1/16` at boundary); contrasted against
       `DIAGNOSTIC_COMPARISON_MODEL` `QM.BARANDES_TVOR_UNISTOCHASTIC_14` and
       3x3 chiral unitary quantum walk (`4*J^2 >= 0` on 50/50 draws, exact
       destructive-interference zeros `< 1e-29` at `t_* = 2*pi/3`).
     - Part B3 (`NOGO_THEOREM` + `DIAGNOSTIC_COMPARISON_MODEL`, `NG-IV.71` & `NG-IV.55`):
       Exact SymPy (`0` res) spacelike Bell factorization proof for microcausal
       indivisible fast-cycle baths; 64-state two-wing coupled Vortoid bath
       `(2_vis x 4_fast)_A x (2_vis x 4_fast)_B` (Kronecker factorization error
       `< 1e-14`, strong local CK indivisibility and negative divider entries on
       every wing, yet `|S_CHSH| <= 2.0`, `Delta P_sig <= 1e-15`, HiGHS
       `N_- = 0.0` across Tsirelson + 22 angle configs); cross-wing fast-bath
       coupling triggering macroscopic FTL signaling (`Delta P_A > 0.10`,
       `NG-IV.55`); contrasted against `DIAGNOSTIC_COMPARISON_MODEL` Barandes
       2-qubit unistochastic singlet (`|S_CHSH| = 2*sqrt(2)`, `Delta P_sig <= 1e-15`,
       HiGHS `N_- = (sqrt(2) - 1)/2`).

  3. `operator_bank_crosscheck`:
     Cross-checks all four Round 26 `operator_bank` artifacts:
       - `QM.ADLER_MILLARD_GV_12` (`EXACT_TRACE_ALGEBRA`)
       - `QM.BARANDES_TVOR_UNISTOCHASTIC_14` (`DIAGNOSTIC_COMPARISON_MODEL`)
       - `INV.ADLER_SU3_DIRECT_OVER_TENSOR_LIE_1_5` (`EXACT_LIE_ALGEBRA_INVARIANT`)
       - `INV.JARLSKOG_UNISTOCHASTIC_MAX_1_27` (`EXACT_ALGEBRAIC_INVARIANT`)

Not eagerly imported in `pft5/__init__.py` to preserve fast package startup.
Does NOT modify `pft5/core_lean4_formal_proofs.py`.
Zero `EXP.*` or `CONDITIONAL_EFT` module imports.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import sys
import time
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import expm
from scipy.optimize import linprog
import sympy as sp


def _bootstrap_dummy_pft5_package() -> None:
    """Register a lightweight `types.ModuleType('pft5')` package pointing at
    `src/pft5` when executed directly so `pft5/__init__.py` is never triggered.
    """
    if "pft5" not in sys.modules:
        pkg = types.ModuleType("pft5")
        pkg.__path__ = [str(Path(__file__).resolve().parent)]  # type: ignore[attr-defined]
        sys.modules["pft5"] = pkg


if __package__ in (None, ""):
    _bootstrap_dummy_pft5_package()
    from pft5 import operator_bank
else:
    from . import operator_bank


MASTER_SEED = 20261226

# Renou et al. (2021, Nature 600, 625) Bell-outcome sign table for (Z, X, Y)
RENOU_SIGNS = np.array(
    [
        [+1.0, +1.0, -1.0],  # 00 (Phi+)
        [+1.0, -1.0, +1.0],  # 01 (Phi-)
        [-1.0, +1.0, +1.0],  # 10 (Psi+)
        [-1.0, -1.0, -1.0],  # 11 (Psi-)
    ],
    dtype=float,
)
RENOU_PAIRS = (
    (0, 1, +1.0, +1.0, 0),  # C_0 = (Z + X)/sqrt(2)
    (0, 1, +1.0, -1.0, 1),  # C_1 = (Z - X)/sqrt(2)
    (0, 2, +1.0, +1.0, 2),  # C_2 = (Z + Y)/sqrt(2)
    (0, 2, +1.0, -1.0, 3),  # C_3 = (Z - Y)/sqrt(2)
    (1, 2, +1.0, +1.0, 4),  # C_4 = (X + Y)/sqrt(2)
    (1, 2, +1.0, -1.0, 5),  # C_5 = (X - Y)/sqrt(2)
)
RENOU_REAL_NPA_BOUND = 7.6605


# =============================================================================
# SHARED LINEAR ALGEBRA, SYMPY & FINE-POLYTOPE LP HELPERS
# =============================================================================


def _comm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b - b @ a


def _kron_all(mats: Sequence[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _sp_comm(a: sp.Matrix, b: sp.Matrix) -> sp.Matrix:
    return a * b - b * a


def _sp_matrix_all_zero(mat: sp.Matrix) -> bool:
    for entry in mat:
        if sp.expand(entry) != 0:
            return False
    return True


def _jarlskog_4j2(mat: np.ndarray) -> float:
    """Compute exact 3x3 Jarlskog unistochasticity invariant 4*J^2(B).

    For B_{ij} >= 0 with x_k = sqrt(B_{0,k} * B_{1,k}),
        4*J^2(B) = 2*(x1^2 x2^2 + x2^2 x3^2 + x3^2 x1^2) - (x1^4 + x2^4 + x3^4).
    A 3x3 bistochastic matrix B is unistochastic (B_{ij} = |U_{ij}|^2) iff 4*J^2(B) >= 0.
    """
    b = np.asarray(mat, dtype=np.float64)
    assert b.shape == (3, 3)
    x2 = b[0, :] * b[1, :]
    s1, s2, s3 = float(x2[0]), float(x2[1]), float(x2[2])
    return 2.0 * (s1 * s2 + s2 * s3 + s3 * s1) - (s1 * s1 + s2 * s2 + s3 * s3)


def _matrix_l1_norm(mat: np.ndarray) -> float:
    """Induced 1-norm (max absolute column sum) of a matrix."""
    return float(np.linalg.norm(mat, ord=1))


def _build_fine_matrix_2party() -> np.ndarray:
    """Exact 16x16 Fine deterministic vertex matrix for 2-party CHSH."""
    verts = [
        (a0, a1, b0, b1)
        for a0 in (-1, 1)
        for a1 in (-1, 1)
        for b0 in (-1, 1)
        for b1 in (-1, 1)
    ]
    rows = [
        (x, y, a, b)
        for x in (0, 1)
        for y in (0, 1)
        for a in (-1, 1)
        for b in (-1, 1)
    ]
    d_mat = np.zeros((16, 16), dtype=np.float64)
    for r, (x, y, a, b) in enumerate(rows):
        for c, (a0, a1, b0, b1) in enumerate(verts):
            if a == (a0 if x == 0 else a1) and b == (b0 if y == 0 else b1):
                d_mat[r, c] = 1.0
    return d_mat


def _highs_min_negativity(d_mat: np.ndarray, p_vec: np.ndarray) -> float:
    """Exact HiGHS LP minimum quasiprobability negativity N_- = min sum(q_-) s.t. D(q_+ - q_-) = p."""
    m = d_mat.shape[1]
    c_obj = np.concatenate([np.zeros(m), np.ones(m)])
    a_eq = np.hstack([d_mat, -d_mat])
    res = linprog(c_obj, A_eq=a_eq, b_eq=p_vec, bounds=(0.0, None), method="highs")
    assert res.success, f"HiGHS LP failed: {res.message}"
    return max(0.0, float(res.fun))


def _chsh_metrics_from_table(
    p_grid: np.ndarray, d16: np.ndarray, compute_lp: bool = True
) -> Dict[str, Any]:
    """Compute max |S_CHSH| over all 4 sign conventions, no-signaling defect, and HiGHS N_-."""
    assert p_grid.shape == (2, 2, 2, 2)
    marg_a = p_grid.sum(axis=3)  # (x, y, a)
    marg_b = p_grid.sum(axis=2)  # (x, y, b)
    sig_a = float(np.max(np.abs(marg_a[:, 0, :] - marg_a[:, 1, :])))
    sig_b = float(np.max(np.abs(marg_b[0, :, :] - marg_b[1, :, :])))
    delta_p_sig = max(sig_a, sig_b)

    e_xy = np.zeros((2, 2), dtype=np.float64)
    for x in (0, 1):
        for y in (0, 1):
            e_xy[x, y] = (
                p_grid[x, y, 0, 0]
                - p_grid[x, y, 0, 1]
                - p_grid[x, y, 1, 0]
                + p_grid[x, y, 1, 1]
            )
    s_vals = [
        e_xy[0, 0] + e_xy[0, 1] + e_xy[1, 0] - e_xy[1, 1],
        e_xy[0, 0] + e_xy[0, 1] - e_xy[1, 0] + e_xy[1, 1],
        e_xy[0, 0] - e_xy[0, 1] + e_xy[1, 0] + e_xy[1, 1],
        -e_xy[0, 0] + e_xy[0, 1] + e_xy[1, 0] + e_xy[1, 1],
    ]
    abs_s_max = float(max(abs(v) for v in s_vals))
    n_neg: Optional[float] = _highs_min_negativity(d16, p_grid.reshape(16)) if compute_lp else None
    return {
        "abs_S_CHSH_max": abs_s_max,
        "S_standard": float(s_vals[0]),
        "sig_A_from_B": sig_a,
        "sig_B_from_A": sig_b,
        "max_signaling_delta_P": delta_p_sig,
        "N_minus_highs_lp": n_neg,
    }


# =============================================================================
# PART A — ADLER TRACE DYNAMICS ON G_V / T_KEL, WARD DISPERSION & NG-IV.70
# =============================================================================


def run_part_a1_adler_trace_algebra_and_gv_conservation() -> Dict[str, Any]:
    """Part A1 (`EXACT_TRACE_ALGEBRA`):
    Exact SymPy (0-res) quartic trace Hamilton equations & Adler-Millard conservation,
    3-grid Stormer-Verlet symplectic matrix integration on G_V's 6D twin-odd SU(3)_c
    fiber, and cross-check of `QM.ADLER_MILLARD_GV_12`.
    """
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # A1.1: Exact SymPy (0-residual) proof on symbolic 2x2 Hermitian matrices
    # -------------------------------------------------------------------------
    w1, w2, g = sp.symbols("omega_1 omega_2 g", real=True)
    q1_0, q1_1, q1_2, q1_3 = sp.symbols("q1_0 q1_1 q1_2 q1_3", real=True)
    p1_0, p1_1, p1_2, p1_3 = sp.symbols("p1_0 p1_1 p1_2 p1_3", real=True)
    q2_0, q2_1, q2_2, q2_3 = sp.symbols("q2_0 q2_1 q2_2 q2_3", real=True)
    p2_0, p2_1, p2_2, p2_3 = sp.symbols("p2_0 p2_1 p2_2 p2_3", real=True)

    def _herm2(a0: sp.Symbol, a1: sp.Symbol, a2: sp.Symbol, a3: sp.Symbol) -> sp.Matrix:
        return sp.Matrix([[a0, a1 + sp.I * a2], [a1 - sp.I * a2, a3]])

    Q1 = _herm2(q1_0, q1_1, q1_2, q1_3)
    P1 = _herm2(p1_0, p1_1, p1_2, p1_3)
    Q2 = _herm2(q2_0, q2_1, q2_2, q2_3)
    P2 = _herm2(p2_0, p2_1, p2_2, p2_3)

    comm12 = _sp_comm(Q1, Q2)
    comm12_dag = comm12.H
    comm_anti_herm_ok = _sp_matrix_all_zero(comm12_dag + comm12)

    H_trace = sp.expand(
        sp.trace(
            sp.Rational(1, 2) * (P1 * P1 + P2 * P2)
            + sp.Rational(1, 2) * (w1**2 * Q1 * Q1 + w2**2 * Q2 * Q2)
            + sp.Rational(1, 4) * g * (comm12_dag * comm12)
        )
    )
    H_imag_res = sp.expand(sp.im(H_trace))

    def _trace_grad_herm2(
        expr: sp.Expr, a0: sp.Symbol, a1: sp.Symbol, a2: sp.Symbol, a3: sp.Symbol
    ) -> sp.Matrix:
        """Exact trace gradient M = delta(expr)/delta(X) defined by d(expr) = Tr(dX * M)."""
        m0 = sp.expand(sp.diff(expr, a0))
        m1 = sp.expand(sp.Rational(1, 2) * sp.diff(expr, a1))
        m2 = sp.expand(sp.Rational(1, 2) * sp.diff(expr, a2))
        m3 = sp.expand(sp.diff(expr, a3))
        return sp.Matrix([[m0, m1 + sp.I * m2], [m1 - sp.I * m2, m3]])

    dH_dP1 = _trace_grad_herm2(H_trace, p1_0, p1_1, p1_2, p1_3)
    dH_dP2 = _trace_grad_herm2(H_trace, p2_0, p2_1, p2_2, p2_3)
    dH_dQ1 = _trace_grad_herm2(H_trace, q1_0, q1_1, q1_2, q1_3)
    dH_dQ2 = _trace_grad_herm2(H_trace, q2_0, q2_1, q2_2, q2_3)

    Q1_dot = dH_dP1
    Q2_dot = dH_dP2
    P1_dot = -dH_dQ1
    P2_dot = -dH_dQ2

    Q1_dot_formula = P1
    Q2_dot_formula = P2
    P1_dot_formula = -(w1**2) * Q1 + sp.Rational(1, 2) * g * _sp_comm(Q2, _sp_comm(Q1, Q2))
    P2_dot_formula = -(w2**2) * Q2 + sp.Rational(1, 2) * g * _sp_comm(Q1, _sp_comm(Q2, Q1))

    eom_q1_zero = _sp_matrix_all_zero(Q1_dot - Q1_dot_formula)
    eom_q2_zero = _sp_matrix_all_zero(Q2_dot - Q2_dot_formula)
    eom_p1_zero = _sp_matrix_all_zero(P1_dot - P1_dot_formula)
    eom_p2_zero = _sp_matrix_all_zero(P2_dot - P2_dot_formula)

    C_tilde_dot = (
        _sp_comm(Q1, P1_dot)
        + _sp_comm(Q1_dot, P1)
        + _sp_comm(Q2, P2_dot)
        + _sp_comm(Q2_dot, P2)
    )
    c_tilde_dot_zero = _sp_matrix_all_zero(C_tilde_dot)

    H_dot_trace = sp.expand(
        sp.trace(Q1_dot * dH_dQ1 + P1_dot * dH_dP1 + Q2_dot * dH_dQ2 + P2_dot * dH_dP2)
    )
    coords_and_dots = [
        (q1_0, Q1_dot[0, 0]),
        (q1_1, sp.re(Q1_dot[0, 1])),
        (q1_2, sp.im(Q1_dot[0, 1])),
        (q1_3, Q1_dot[1, 1]),
        (p1_0, P1_dot[0, 0]),
        (p1_1, sp.re(P1_dot[0, 1])),
        (p1_2, sp.im(P1_dot[0, 1])),
        (p1_3, P1_dot[1, 1]),
        (q2_0, Q2_dot[0, 0]),
        (q2_1, sp.re(Q2_dot[0, 1])),
        (q2_2, sp.im(Q2_dot[0, 1])),
        (q2_3, Q2_dot[1, 1]),
        (p2_0, P2_dot[0, 0]),
        (p2_1, sp.re(P2_dot[0, 1])),
        (p2_2, sp.im(P2_dot[0, 1])),
        (p2_3, P2_dot[1, 1]),
    ]
    H_dot_chain = sp.expand(sum(sp.diff(H_trace, sym) * dot for sym, dot in coords_and_dots))

    assert comm_anti_herm_ok
    assert H_imag_res == 0
    assert eom_q1_zero and eom_q2_zero and eom_p1_zero and eom_p2_zero
    assert c_tilde_dot_zero
    assert H_dot_trace == 0 and H_dot_chain == 0

    # -------------------------------------------------------------------------
    # A1.2: 3-grid Stormer-Verlet symplectic matrix integration on G_V's 6D
    #       twin-odd SU(3)_c matrix fiber (`operator_bank.gv_su3_odd_generators`)
    # -------------------------------------------------------------------------
    su3_gens = operator_bank.gv_su3_odd_generators()
    gv_bundle = operator_bank._gv_kronecker_bundle()
    L_K = gv_bundle["L_chiral"].astype(complex)
    P_twin_sym = gv_bundle["P_twin_sym"].astype(complex)
    su2_gens = operator_bank.gv_su2_bip_generators()

    rng = np.random.default_rng(MASTER_SEED)
    c_q1 = rng.normal(0.0, 0.45, size=8)
    c_p1 = rng.normal(0.0, 0.45, size=8)
    c_q2 = rng.normal(0.0, 0.45, size=8)
    c_p2 = rng.normal(0.0, 0.45, size=8)

    Q1_0 = sum(float(c) * t for c, t in zip(c_q1, su3_gens))
    P1_0 = sum(float(c) * t for c, t in zip(c_p1, su3_gens))
    Q2_0 = sum(float(c) * t for c, t in zip(c_q2, su3_gens))
    P2_0 = sum(float(c) * t for c, t in zip(c_p2, su3_gens))

    omega1_num = 1.3
    omega2_num = 1.7
    g_num = 1.8
    T_final = 1.0

    def _trace_energy(q1: np.ndarray, p1: np.ndarray, q2: np.ndarray, p2: np.ndarray) -> float:
        c12 = _comm(q1, q2)
        val = (
            0.5 * np.trace(p1 @ p1 + p2 @ p2)
            + 0.5 * (omega1_num**2) * np.trace(q1 @ q1)
            + 0.5 * (omega2_num**2) * np.trace(q2 @ q2)
            + 0.25 * g_num * np.trace(c12.conj().T @ c12)
        )
        return float(np.real(val))

    def _forces(q1: np.ndarray, q2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c12 = _comm(q1, q2)
        f1 = -(omega1_num**2) * q1 + 0.5 * g_num * _comm(q2, c12)
        f2 = -(omega2_num**2) * q2 - 0.5 * g_num * _comm(q1, c12)
        return f1, f2

    def _adler_charge(q1: np.ndarray, p1: np.ndarray, q2: np.ndarray, p2: np.ndarray) -> np.ndarray:
        return _comm(q1, p1) + _comm(q2, p2)

    H0 = _trace_energy(Q1_0, P1_0, Q2_0, P2_0)
    C0 = _adler_charge(Q1_0, P1_0, Q2_0, P2_0)
    C0_norm = float(np.linalg.norm(C0, ord="fro"))
    assert C0_norm > 0.1, "Initial Adler-Millard charge must be nontrivial"

    dts = (0.02, 0.01, 0.005)
    grid_records: List[Dict[str, Any]] = []
    max_e_drifts: List[float] = []

    for dt in dts:
        n_steps = int(round(T_final / dt))
        assert abs(n_steps * dt - T_final) < 1e-12
        q1, p1, q2, p2 = Q1_0.copy(), P1_0.copy(), Q2_0.copy(), P2_0.copy()
        f1, f2 = _forces(q1, q2)
        max_h_err = 0.0
        max_c_err = 0.0
        max_herm_err = 0.0
        max_twin_leak = 0.0

        for _ in range(n_steps):
            p1 = p1 + 0.5 * dt * f1
            p2 = p2 + 0.5 * dt * f2
            q1 = q1 + dt * p1
            q2 = q2 + dt * p2
            f1, f2 = _forces(q1, q2)
            p1 = p1 + 0.5 * dt * f1
            p2 = p2 + 0.5 * dt * f2

            h_now = _trace_energy(q1, p1, q2, p2)
            c_now = _adler_charge(q1, p1, q2, p2)
            max_h_err = max(max_h_err, abs(h_now - H0))
            max_c_err = max(max_c_err, float(np.linalg.norm(c_now - C0, ord="fro")))
            max_herm_err = max(
                max_herm_err,
                float(np.linalg.norm(q1 - q1.conj().T, ord="fro")),
                float(np.linalg.norm(p1 - p1.conj().T, ord="fro")),
            )
            max_twin_leak = max(
                max_twin_leak,
                float(np.linalg.norm(P_twin_sym @ q1, ord="fro")),
                float(np.linalg.norm(P_twin_sym @ c_now, ord="fro")),
            )

        final_h_err = abs(_trace_energy(q1, p1, q2, p2) - H0)
        max_e_drifts.append(max_h_err)
        grid_records.append(
            {
                "dt": dt,
                "n_steps": n_steps,
                "max_energy_drift": max_h_err,
                "final_energy_drift": final_h_err,
                "max_adler_C_drift_fro": max_c_err,
                "max_hermiticity_err": max_herm_err,
                "max_twin_sym_leak_fro": max_twin_leak,
            }
        )
        assert max_c_err < 1e-13
        assert max_herm_err < 1e-13
        assert max_twin_leak < 1e-13

    p_order_12 = math.log2(max_e_drifts[0] / max_e_drifts[1])
    p_order_23 = math.log2(max_e_drifts[1] / max_e_drifts[2])
    assert 1.95 <= p_order_12 <= 2.05, f"p_12={p_order_12} outside [1.95, 2.05]"
    assert 1.95 <= p_order_23 <= 2.05, f"p_23={p_order_23} outside [1.95, 2.05]"

    # -------------------------------------------------------------------------
    # A1.3: Cross-check `operator_bank.adler_millard_gv_commutator_12`
    #       (`QM.ADLER_MILLARD_GV_12`)
    # -------------------------------------------------------------------------
    iC_bank = operator_bank.adler_millard_gv_commutator_12()
    bank_herm_err = float(np.linalg.norm(iC_bank - iC_bank.conj().T, ord="fro"))
    bank_trace_abs = float(abs(np.trace(iC_bank)))
    bank_twin_annih = float(np.linalg.norm(P_twin_sym @ iC_bank, ord="fro"))
    bank_lk_comm = float(np.linalg.norm(_comm(iC_bank, L_K), ord="fro"))
    bank_su2_comms = [float(np.linalg.norm(_comm(iC_bank, sb), ord="fro")) for sb in su2_gens]
    bank_su2_max_comm = max(bank_su2_comms)
    bank_frob_norm = float(np.linalg.norm(iC_bank, ord="fro"))

    assert bank_frob_norm > 0.1
    assert bank_herm_err < 1e-14
    assert bank_trace_abs < 1e-14
    assert bank_twin_annih < 1e-14
    assert bank_lk_comm < 1e-14
    assert bank_su2_max_comm < 1e-14

    return {
        "model_role": "EXACT_TRACE_ALGEBRA",
        "classification": "EXACT_TRACE_ALGEBRA",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "sympy_2x2_quartic_trace_dynamics": {
            "comm_Q1_Q2_anti_hermitian_zero_res": comm_anti_herm_ok,
            "H_trace_imag_residual": int(H_imag_res),
            "eom_Q1_dot_equals_P1_zero_res": eom_q1_zero,
            "eom_Q2_dot_equals_P2_zero_res": eom_q2_zero,
            "eom_P1_dot_quartic_zero_res": eom_p1_zero,
            "eom_P2_dot_quartic_zero_res": eom_p2_zero,
            "adler_C_tilde_dot_identically_zero_res": c_tilde_dot_zero,
            "H_dot_trace_residual": int(H_dot_trace),
            "H_dot_chain_rule_residual": int(H_dot_chain),
            "exact_force_sign": "P_r_dot = -omega_r^2 Q_r + (g/2) [Q_{r_bar}, [Q_r, Q_{r_bar}]]",
        },
        "gv_su3_odd_3grid_stormer_verlet": {
            "fiber_dim_active": 6,
            "matrix_dim": 12,
            "omega1": omega1_num,
            "omega2": omega2_num,
            "g_quartic": g_num,
            "T_final": T_final,
            "H0": H0,
            "C_tilde_0_fro_norm": C0_norm,
            "grids": grid_records,
            "energy_convergence_order_p12": p_order_12,
            "energy_convergence_order_p23": p_order_23,
            "convergence_order_verified": True,
            "max_adler_C_drift_all_grids": max(r["max_adler_C_drift_fro"] for r in grid_records),
        },
        "operator_bank_QM_ADLER_MILLARD_GV_12": {
            "model_role": "EXACT_TRACE_ALGEBRA",
            "frob_norm": bank_frob_norm,
            "hermiticity_err_fro": bank_herm_err,
            "abs_trace": bank_trace_abs,
            "P_plus_twin_annihilation_fro": bank_twin_annih,
            "commutator_L_K_fro": bank_lk_comm,
            "commutator_SU2_bip_max_fro": bank_su2_max_comm,
            "commutator_SU2_bip_per_gen": bank_su2_comms,
        },
    }


def run_part_a2_bosonic_ward_dispersion_and_acoustic_pole_nogo() -> Dict[str, Any]:
    """Part A2 (`NOGO_THEOREM`):
    Exact SymPy (0-res) + 2D Gauss-Hermite (< 1e-14) pure bosonic Gaussian matrix
    integral, scaling Ward identity, Grassmann-odd fermionic contrast, and T_Vor
    acoustic-to-optical dispersion / massless pole no-go.
    """
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # A2.1: Exact SymPy (0-res) Gaussian matrix integral, normalizability threshold,
    #       off-diagonal covariance, <[Q, P]>, and scaling Ward identity
    # -------------------------------------------------------------------------
    tau, omega, _mu0 = sp.symbols("tau omega mu_0", real=True, positive=True)
    mu_signed = sp.symbols("mu_s", real=True)
    K_sym = sp.symbols("K", integer=True, positive=True)
    x, y, u, v = sp.symbols("x y u v", real=True)

    q11, q22, p11, p22 = sp.symbols("q11 q22 p11 p22", real=True)
    Q_2 = sp.Matrix([[q11, x + sp.I * y], [x - sp.I * y, q22]])
    P_2 = sp.Matrix([[p11, u + sp.I * v], [u - sp.I * v, p22]])
    lam_2 = sp.I * mu_signed * sp.diag(1, -1)

    H_2 = sp.expand(sp.Rational(1, 2) * sp.trace(P_2 * P_2 + omega**2 * Q_2 * Q_2))
    lam_comm_2 = sp.expand(sp.trace(lam_2 * _sp_comm(Q_2, P_2)))
    exponent_2 = sp.expand(tau * H_2 + lam_comm_2)

    M_plus = sp.Matrix([[tau * omega**2, 2 * mu_signed], [2 * mu_signed, tau]])
    M_minus = sp.Matrix([[tau * omega**2, -2 * mu_signed], [-2 * mu_signed, tau]])

    quad_xv = sp.expand((sp.Matrix([x, v]).T * M_plus * sp.Matrix([x, v]))[0, 0])
    quad_yu = sp.expand((sp.Matrix([y, u]).T * M_minus * sp.Matrix([y, u]))[0, 0])
    diag_quad = sp.expand(
        sp.Rational(1, 2) * tau * (p11**2 + p22**2 + omega**2 * (q11**2 + q22**2))
    )
    exponent_decomp_res = sp.expand(exponent_2 - (diag_quad + quad_xv + quad_yu))
    assert exponent_decomp_res == 0

    det_M = sp.factor(M_plus.det())
    det_M_res = sp.expand(det_M - (tau**2 * omega**2 - 4 * mu_signed**2))
    assert det_M_res == 0
    assert sp.expand(M_minus.det() - det_M) == 0

    r_ratio = sp.symbols("r_ratio", real=True, nonnegative=True)
    det_in_ratio = sp.factor(det_M.subs(mu_signed, r_ratio * tau * omega))
    threshold_roots = sp.solve(sp.Eq(det_in_ratio, 0), r_ratio)
    assert threshold_roots == [sp.Rational(1, 2)]

    cov_xv = sp.simplify(sp.Rational(1, 2) * M_plus.inv())
    cov_yu = sp.simplify(sp.Rational(1, 2) * M_minus.inv())
    exp_xv = sp.simplify(cov_xv[0, 1])
    exp_yu = sp.simplify(cov_yu[0, 1])
    exp_u2 = sp.simplify(cov_yu[1, 1])
    exp_v2 = sp.simplify(cov_xv[1, 1])
    exp_x2 = sp.simplify(cov_xv[0, 0])
    exp_y2 = sp.simplify(cov_yu[0, 0])

    comm_2_11 = sp.expand(_sp_comm(Q_2, P_2)[0, 0])
    comm_2_11_res = sp.expand(comm_2_11 - 2 * sp.I * (y * u - x * v))
    assert comm_2_11_res == 0

    single_entry_expect = sp.simplify(2 * sp.I * (exp_yu - exp_xv))
    diag_expect_upper = sp.simplify(K_sym * single_entry_expect)
    target_upper = sp.I * 4 * K_sym * mu_signed / (tau**2 * omega**2 - 4 * mu_signed**2)
    comm_expect_res = sp.simplify(diag_expect_upper - target_upper)
    assert comm_expect_res == 0

    ln_Z_off = -K_sym**2 * sp.log(tau**2 * omega**2 - 4 * mu_signed**2)
    tr_lam_C_from_Z = sp.simplify(-mu_signed * sp.diff(ln_Z_off, mu_signed))
    tr_lam_C_direct = sp.simplify(
        -2 * K_sym * mu_signed * (4 * K_sym * mu_signed) / (tau**2 * omega**2 - 4 * mu_signed**2)
    )
    tr_lam_C_res = sp.simplify(tr_lam_C_from_Z - tr_lam_C_direct)
    assert tr_lam_C_res == 0

    tau_tr_P2 = sp.simplify(2 * K_sym**2 + 2 * K_sym**2 * tau * (exp_u2 + exp_v2))
    tau_w2_tr_Q2 = sp.simplify(2 * K_sym**2 + 2 * K_sym**2 * tau * omega**2 * (exp_x2 + exp_y2))
    tau_H_B = sp.simplify(sp.Rational(1, 2) * (tau_tr_P2 + tau_w2_tr_Q2))
    bosonic_ward_res = sp.simplify(tau_H_B + tr_lam_C_direct - 4 * K_sym**2)
    assert bosonic_ward_res == 0

    # -------------------------------------------------------------------------
    # A2.2: Exact SymPy (0-res) Grassmann-odd fermionic Berezin integral &
    #       UV equipartition-constant cancellation at n_B = n_F
    #       (<Tr(lambda_tilde C_F)> := -mu * d(ln Z_F)/d(mu), same convention as A2.1)
    # -------------------------------------------------------------------------
    omega_F = sp.symbols("omega_F", real=True, positive=True)
    M_F_off_pos = tau * omega_F + 2 * sp.I * mu_signed
    M_F_off_neg = tau * omega_F - 2 * sp.I * mu_signed
    Z_F_off_prod = sp.expand(M_F_off_pos * M_F_off_neg)
    Z_F_off_res = sp.expand(Z_F_off_prod - (tau**2 * omega_F**2 + 4 * mu_signed**2))
    assert Z_F_off_res == 0

    ln_Z_F = 2 * K_sym**2 * sp.log(tau * omega_F) + K_sym**2 * sp.log(
        tau**2 * omega_F**2 + 4 * mu_signed**2
    )
    tr_lam_CF = sp.simplify(-mu_signed * sp.diff(ln_Z_F, mu_signed))
    tau_H_F = sp.simplify(-tau * sp.diff(ln_Z_F, tau))
    fermionic_ward_res = sp.simplify(tau_H_F + tr_lam_CF + 4 * K_sym**2)
    assert fermionic_ward_res == 0
    # Sign audit: bosonic <Tr(lam C_B)> < 0 and fermionic <Tr(lam C_F)> < 0 for
    # mu != 0, so <C_B> = <C_F> does NOT hold in this Berezin model.
    sign_audit_B = sp.simplify(tr_lam_C_direct.subs({tau: 1, omega: 3, mu_signed: sp.Rational(1, 2), K_sym: 1}))
    sign_audit_F = sp.simplify(tr_lam_CF.subs({tau: 1, omega_F: 3, mu_signed: sp.Rational(1, 2), K_sym: 1}))
    assert sign_audit_B < 0 and sign_audit_F < 0
    cB_equals_cF_holds = False

    nB, nF = sp.symbols("n_B n_F", integer=True, nonnegative=True)
    combined_ward_rhs = sp.expand((nB - nF) * 4 * K_sym**2)
    balanced_rhs_at_nB_eq_nF = sp.expand(combined_ward_rhs.subs(nF, nB))
    assert balanced_rhs_at_nB_eq_nF == 0

    tr_lam_CF_tau0 = sp.limit(tr_lam_CF, tau, 0)
    assert sp.simplify(tr_lam_CF_tau0 + 2 * K_sym**2) == 0

    # -------------------------------------------------------------------------
    # A2.3: 2D Gauss-Hermite quadrature verification (< 1e-14) on coupled (x, v)
    #       and (y, u) quadratic forms
    # -------------------------------------------------------------------------
    gh_nodes, gh_weights = hermgauss(48)
    xi_grid, eta_grid = np.meshgrid(gh_nodes, gh_nodes, indexing="ij")
    w_grid = np.outer(gh_weights, gh_weights)

    quad_tests = [
        {"tau": 1.0, "omega": 1.5, "mu_0": 0.25, "K": 1},
        {"tau": 1.0, "omega": 0.692, "mu_0": 0.20, "K": 3},
        {"tau": 1.2, "omega": 2.5, "mu_0": -0.40, "K": 6},
    ]
    gh_results: List[Dict[str, Any]] = []
    max_gh_err = 0.0
    for cfg in quad_tests:
        t_v = cfg["tau"]
        w_v = cfg["omega"]
        m_v = cfg["mu_0"]
        k_v = cfg["K"]
        c_coup = 4.0 * m_v / (t_v * w_v)
        assert abs(c_coup) < 2.0

        f_plus = np.exp(-c_coup * xi_grid * eta_grid)
        z_plus = float(np.sum(w_grid * f_plus))
        xv_num = (
            float(
                np.sum(
                    w_grid
                    * (xi_grid / (math.sqrt(t_v) * w_v))
                    * (eta_grid / math.sqrt(t_v))
                    * f_plus
                )
            )
            / z_plus
        )

        f_minus = np.exp(+c_coup * xi_grid * eta_grid)
        z_minus = float(np.sum(w_grid * f_minus))
        yu_num = (
            float(
                np.sum(
                    w_grid
                    * (xi_grid / (math.sqrt(t_v) * w_v))
                    * (eta_grid / math.sqrt(t_v))
                    * f_minus
                )
            )
            / z_minus
        )

        comm_upper_im_num = 2.0 * k_v * (yu_num - xv_num)
        denom = t_v**2 * w_v**2 - 4.0 * m_v**2
        comm_upper_im_exact = 4.0 * k_v * m_v / denom
        err = abs(comm_upper_im_num - comm_upper_im_exact)
        max_gh_err = max(max_gh_err, err)
        gh_results.append(
            {
                "tau": t_v,
                "omega": w_v,
                "mu_0": m_v,
                "K": k_v,
                "exact_Im_comm_upper": comm_upper_im_exact,
                "gauss_hermite_Im_comm_upper": comm_upper_im_num,
                "abs_err": err,
            }
        )
        assert err < 1e-14, f"2D Gauss-Hermite err={err} >= 1e-14"

    # -------------------------------------------------------------------------
    # A2.4: T_Vor acoustic-to-optical band spectrum dispersion & massless pole
    # -------------------------------------------------------------------------
    tau_ref = 1.0
    mu0_ref = 0.25
    K_ref = 3  # 6D twin-odd G_V fiber = 2*K with K=3
    omega_crit = 2.0 * abs(mu0_ref) / tau_ref

    acoustic_k_list = [1e-4, 1e-2, 0.1, 0.4]
    tvor_acoustic_records: List[Dict[str, Any]] = []
    for kmag in acoustic_k_list:
        d1t = operator_bank.tvor_grade_laplacians((kmag, 0.0, 0.0), r1=2.0)[2]
        eigs = np.sort(np.real(np.linalg.eigvalsh(0.5 * (d1t + d1t.conj().T))))
        w_ac = float(math.sqrt(max(0.0, eigs[2])))
        det_val = tau_ref**2 * w_ac**2 - 4.0 * mu0_ref**2
        tvor_acoustic_records.append(
            {
                "k_mag": kmag,
                "omega_acoustic_tvor": w_ac,
                "det_M_off": det_val,
                "normalizable": bool(det_val > 0.0),
            }
        )
        assert det_val < 0.0, "Massless acoustic mode with omega < omega_crit must be non-normalizable"

    d0_g, _d1_g, d1t_g, _d2_g, d3_g = operator_bank.tvor_grade_laplacians((1e-3, 0.0, 0.0), r1=2.0)
    tvor_opt_sample = sorted(
        {
            round(float(math.sqrt(ev)), 6)
            for mat in (d0_g, d1t_g, d3_g)
            for ev in np.linalg.eigvalsh(0.5 * (mat + mat.conj().T))
            if ev > 0.1
        }
    )

    opt_freqs = [0.692, 1.5, 2.5]
    optical_records: List[Dict[str, Any]] = []
    hbar_vals: List[float] = []
    for w_opt in opt_freqs:
        denom = tau_ref**2 * w_opt**2 - 4.0 * mu0_ref**2
        hbar_eff = 4.0 * K_ref * mu0_ref / denom
        hbar_vals.append(hbar_eff)
        optical_records.append(
            {
                "omega_opt": w_opt,
                "det_M_off": denom,
                "hbar_eff_omega": hbar_eff,
                "normalizable": bool(denom > 0.0),
            }
        )

    universality_ratio_0692_over_25 = hbar_vals[0] / hbar_vals[-1]
    assert universality_ratio_0692_over_25 > 20.0

    pole_approach = []
    for eps in (1e-1, 1e-2, 1e-4):
        w_p = omega_crit + eps
        hbar_p = 4.0 * K_ref * mu0_ref / (tau_ref**2 * w_p**2 - 4.0 * mu0_ref**2)
        pole_approach.append({"omega_minus_omega_crit": eps, "hbar_eff": hbar_p})
    assert pole_approach[-1]["hbar_eff"] > 1e3 * pole_approach[0]["hbar_eff"]

    return {
        "model_role": "NOGO_THEOREM",
        "classification": "NOGO_THEOREM",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "sympy_exact_bosonic_gaussian_and_ward": {
            "exponent_block_decomposition_res": int(exponent_decomp_res),
            "det_M_formula": "tau^2 * omega^2 - 4 * mu_0^2",
            "det_M_res": int(det_M_res),
            "normalizability_threshold_abs_mu0_over_tau_omega": "1/2",
            "threshold_roots": [str(r) for r in threshold_roots],
            "comm_Q_P_2x2_entry_res": int(comm_2_11_res),
            "expect_comm_Q_P_formula": "i * diag(+I_K, -I_K) * 4*K*mu_0 / (tau^2*omega^2 - 4*mu_0^2)",
            "expect_comm_Q_P_res": int(comm_expect_res),
            "partition_fn_vs_direct_Tr_lam_C_res": int(tr_lam_C_res),
            "bosonic_scaling_ward_res": int(bosonic_ward_res),
            "bosonic_ward_identity": "tau*<H_B> + <Tr(lambda_tilde C_B)> = 4*K^2 = N^2",
        },
        "sympy_exact_fermionic_grassmann_contrast": {
            "berezin_det_factor": "tau^2 * omega_F^2 + 4 * mu_0^2 (strictly positive, no pole)",
            "berezin_offdiag_res": int(Z_F_off_res),
            "fermionic_scaling_ward_res": int(fermionic_ward_res),
            "fermionic_ward_identity": "tau*<H_F> + <Tr(lambda_tilde C_F)> = -4*K^2 = -N^2",
            "Tr_lam_C_convention": "<Tr(lambda_tilde C)> = -mu * d(ln Z)/d(mu) for both bosons and fermions",
            "combined_ward_UV_anomaly_at_nB_eq_nF": int(balanced_rhs_at_nB_eq_nF),
            "tau_to_0_fermionic_Tr_lam_CF_limit": str(tr_lam_CF_tau0),
            "C_B_equals_C_F_holds_in_this_model": cB_equals_cF_holds,
            "scope_note": (
                "Demonstrates Berezin cancellation of the UV equipartition constant (n_B - n_F)*4K^2 "
                "at n_B = n_F; does NOT establish <C_B> = <C_F> (both Tr(lambda C) expectations are "
                "negative for mu != 0). The bosonic det M < 0 pole is scoped to quadratic/Gaussian "
                "normal modes: integrating out P induces the tachyonic shift -(2 mu_0^2/tau)||Q_{+-}||_F^2, "
                "which quartic V(Q) can regulate only via non-universal mode-dependent condensates; "
                "Adler's tau -> 0 limit additionally requires nonlinear bosonic stabilization."
            ),
        },
        "gauss_hermite_2d_quadrature_verification": {
            "n_nodes_per_axis": 48,
            "max_abs_err": max_gh_err,
            "cases": gh_results,
        },
        "tvor_acoustic_to_optical_dispersion_nogo": {
            "tau_ref": tau_ref,
            "mu0_ref": mu0_ref,
            "K_ref": K_ref,
            "omega_crit": omega_crit,
            "tvor_acoustic_modes": tvor_acoustic_records,
            "prompt_optical_modes": optical_records,
            "tvor_live_optical_eigenfrequencies_sample": tvor_opt_sample,
            "universality_violation_ratio_0692_over_25": universality_ratio_0692_over_25,
            "pole_divergence_approach": pole_approach,
            "acoustic_infimum_forces_mu0_zero_hbar_zero": True,
        },
    }


def _highs_chsh_lp_audit() -> Dict[str, Any]:
    """Exact 16-vertex Bell-polytope HiGHS LP audit + singlet infeasibility & negativity."""
    vertices = list(itertools.product((-1.0, 1.0), repeat=4))
    assert len(vertices) == 16

    s_vec = np.array(
        [a0 * b0 + a0 * b1 + a1 * b0 - a1 * b1 for (a0, a1, b0, b1) in vertices],
        dtype=float,
    )
    a_eq = np.ones((1, 16), dtype=float)
    b_eq = np.array([1.0], dtype=float)
    bounds = [(0.0, None)] * 16

    res_max = linprog(-s_vec, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    res_min = linprog(+s_vec, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert res_max.success and res_min.success
    max_s = float(-res_max.fun)
    min_s = float(res_min.fun)
    n_minus_max = float(np.sum(np.maximum(0.0, -res_max.x)))
    assert abs(max_s - 2.0) < 1e-14
    assert abs(min_s + 2.0) < 1e-14
    assert n_minus_max == 0.0

    corr_mat = np.array(
        [
            [a0 * b0 for (a0, a1, b0, b1) in vertices],
            [a0 * b1 for (a0, a1, b0, b1) in vertices],
            [a1 * b0 for (a0, a1, b0, b1) in vertices],
            [a1 * b1 for (a0, a1, b0, b1) in vertices],
            [1.0] * 16,
        ],
        dtype=float,
    )
    s2 = 1.0 / math.sqrt(2.0)
    target_tsirelson = np.array([s2, s2, s2, -s2, 1.0], dtype=float)
    res_feas = linprog(
        np.zeros(16), A_eq=corr_mat, b_eq=target_tsirelson, bounds=bounds, method="highs"
    )
    tsirelson_positive_feasible = bool(res_feas.success)
    assert not tsirelson_positive_feasible

    c_neg = np.concatenate([np.zeros(16), np.ones(16)])
    a_eq_signed = np.hstack([corr_mat, -corr_mat])
    res_neg = linprog(
        c_neg, A_eq=a_eq_signed, b_eq=target_tsirelson, bounds=[(0.0, None)] * 32, method="highs"
    )
    assert res_neg.success
    n_minus_tsirelson = float(res_neg.fun)
    n_minus_exact = 0.5 * (math.sqrt(2.0) - 1.0)
    assert abs(n_minus_tsirelson - n_minus_exact) < 1e-12

    return {
        "n_vertices": 16,
        "highs_lp_max_S_CHSH": max_s,
        "highs_lp_min_S_CHSH": min_s,
        "highs_lp_N_minus_optimal_positive": n_minus_max,
        "tsirelson_singlet_feasible_on_positive_ensemble": tsirelson_positive_feasible,
        "tsirelson_singlet_min_N_minus": n_minus_tsirelson,
        "tsirelson_singlet_min_N_minus_exact": n_minus_exact,
        "tsirelson_singlet_N_minus_err": abs(n_minus_tsirelson - n_minus_exact),
    }


def _gaussian_adler_20k_mc() -> Dict[str, Any]:
    """20,000-draw exact Gaussian Adler matrix ensemble MC with local deterministic
    trace-sign readouts a(Q_A, P_A, theta_A), b(Q_B, P_B, theta_B) in {-1, +1}.
    """
    n_draws = 20_000
    tau = 1.0
    omega = 1.5
    mu0 = 0.25
    kappa_ab = 0.90

    a_q = tau * omega**2 / (1.0 - kappa_ab**2)
    b_q = tau * omega**2 * kappa_ab / (1.0 - kappa_ab**2)
    a_p = tau

    M4_plus = np.array(
        [
            [a_q, b_q, -2.0 * mu0, 0.0],
            [b_q, a_q, 0.0, -2.0 * mu0],
            [-2.0 * mu0, 0.0, a_p, 0.0],
            [0.0, -2.0 * mu0, 0.0, a_p],
        ],
        dtype=float,
    )
    M4_minus = np.array(
        [
            [a_q, b_q, +2.0 * mu0, 0.0],
            [b_q, a_q, 0.0, +2.0 * mu0],
            [+2.0 * mu0, 0.0, a_p, 0.0],
            [0.0, +2.0 * mu0, 0.0, a_p],
        ],
        dtype=float,
    )
    eigs_m4 = np.linalg.eigvalsh(M4_plus)
    assert float(np.min(eigs_m4)) > 0.0, "Coupled Adler Gaussian precision must be strictly SPD"

    cov4_plus = 0.5 * np.linalg.inv(M4_plus)
    cov4_minus = 0.5 * np.linalg.inv(M4_minus)
    chol_plus = np.linalg.cholesky(cov4_plus)
    chol_minus = np.linalg.cholesky(cov4_minus)

    rho_ab_exact = float(cov4_plus[0, 1] / math.sqrt(cov4_plus[0, 0] * cov4_plus[1, 1]))
    alphas = (0.0, 0.5 * math.pi)
    betas = (0.25 * math.pi, -0.25 * math.pi)
    sheppard_E = {}
    for ix, al in enumerate(alphas):
        for iy, be in enumerate(betas):
            sheppard_E[(ix, iy)] = (2.0 / math.pi) * math.asin(rho_ab_exact * math.cos(al - be))
    sheppard_S = abs(
        sheppard_E[(0, 0)] + sheppard_E[(0, 1)] + sheppard_E[(1, 0)] - sheppard_E[(1, 1)]
    )
    assert sheppard_S <= 2.0

    def _sample_batch(
        rng_obj: np.random.Generator, n: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z1 = rng_obj.standard_normal((n, 4)) @ chol_plus.T
        z2 = rng_obj.standard_normal((n, 4)) @ chol_minus.T
        qA = np.column_stack([z1[:, 0], z2[:, 0]])
        qB = np.column_stack([z1[:, 1], z2[:, 1]])
        pA = np.column_stack([z2[:, 2], z1[:, 2]])
        pB = np.column_stack([z2[:, 3], z1[:, 3]])
        return qA, qB, pA, pB

    rng = np.random.default_rng(MASTER_SEED + 70)

    # (a) Common-random-numbers 20,000-draw batch
    qA_c, qB_c, pA_c, _pB_c = _sample_batch(rng, n_draws)
    a_crn = [
        np.where(math.cos(al) * qA_c[:, 0] + math.sin(al) * qA_c[:, 1] >= 0.0, 1.0, -1.0)
        for al in alphas
    ]
    b_crn = [
        np.where(math.cos(be) * qB_c[:, 0] + math.sin(be) * qB_c[:, 1] >= 0.0, 1.0, -1.0)
        for be in betas
    ]
    e_crn = {
        (ix, iy): float(np.mean(a_crn[ix] * b_crn[iy]))
        for ix in (0, 1)
        for iy in (0, 1)
    }
    s_crn = abs(e_crn[(0, 0)] + e_crn[(0, 1)] + e_crn[(1, 0)] - e_crn[(1, 1)])
    adler_comm_mc = float(np.mean(qA_c[:, 0] * pA_c[:, 1] - qA_c[:, 1] * pA_c[:, 0]))
    adler_comm_exact = float(cov4_plus[0, 2] - cov4_minus[0, 2])
    assert abs(adler_comm_mc - adler_comm_exact) < 0.03
    assert s_crn <= 2.0

    # (b) Independent 20,000-draw batches per setting (ix, iy)
    e_indep: Dict[Tuple[int, int], float] = {}
    p_a_plus: Dict[Tuple[int, int], float] = {}
    p_b_plus: Dict[Tuple[int, int], float] = {}
    for ix, al in enumerate(alphas):
        for iy, be in enumerate(betas):
            qA_i, qB_i, _, _ = _sample_batch(rng, n_draws)
            a_i = np.where(math.cos(al) * qA_i[:, 0] + math.sin(al) * qA_i[:, 1] >= 0.0, 1.0, -1.0)
            b_i = np.where(math.cos(be) * qB_i[:, 0] + math.sin(be) * qB_i[:, 1] >= 0.0, 1.0, -1.0)
            e_indep[(ix, iy)] = float(np.mean(a_i * b_i))
            p_a_plus[(ix, iy)] = float(np.mean(a_i > 0.0))
            p_b_plus[(ix, iy)] = float(np.mean(b_i > 0.0))

    s_indep = abs(e_indep[(0, 0)] + e_indep[(0, 1)] + e_indep[(1, 0)] - e_indep[(1, 1)])
    delta_p_sig_mc = max(
        abs(p_a_plus[(0, 0)] - p_a_plus[(0, 1)]),
        abs(p_a_plus[(1, 0)] - p_a_plus[(1, 1)]),
        abs(p_b_plus[(0, 0)] - p_b_plus[(1, 0)]),
        abs(p_b_plus[(0, 1)] - p_b_plus[(1, 1)]),
    )
    assert s_indep <= 2.0
    assert delta_p_sig_mc < 0.02

    return {
        "n_draws": n_draws,
        "tau": tau,
        "omega": omega,
        "mu_0": mu0,
        "kappa_AB": kappa_ab,
        "precision_min_eig": float(np.min(eigs_m4)),
        "rho_AB_exact": rho_ab_exact,
        "adler_comm_q1p2_minus_q2p1_exact": adler_comm_exact,
        "adler_comm_q1p2_minus_q2p1_mc": adler_comm_mc,
        "analytic_sheppard_abs_S_CHSH": sheppard_S,
        "crn_20k_abs_S_CHSH": s_crn,
        "indep_settings_20k_abs_S_CHSH": s_indep,
        "delta_P_sig_theoretical": 0.0,
        "delta_P_sig_crn": 0.0,
        "delta_P_sig_indep_mc": delta_p_sig_mc,
    }


def _diagnostic_tensor_chsh_and_renou() -> Dict[str, Any]:
    """`DIAGNOSTIC_COMPARISON_MODEL`: Kronecker-tensor operator-trace readout (N = 2^{N_sites})
    for 1-source CHSH (|S| = 2*sqrt(2)) and Renou et al. 2-source network (`L6.2.8` `NG-IV.64`)
    with independent Adler chemical potentials lambda_1 = +/- mu_0 i_eff, lambda_2 = +/- mu_0 i_eff.
    """
    I2 = np.eye(2, dtype=complex)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

    # 1. 1-source CHSH on N = 2^2 = 4 Kronecker-tensor algebra M_2 (x) M_2
    psi_singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    rho_singlet = np.outer(psi_singlet, psi_singlet.conj())
    A_ops = [sz, sx]
    B_ops = [(sz + sx) / math.sqrt(2.0), (sz - sx) / math.sqrt(2.0)]
    chsh_E = {}
    for ix in (0, 1):
        for iy in (0, 1):
            chsh_E[(ix, iy)] = float(np.real(np.trace(rho_singlet @ np.kron(A_ops[ix], B_ops[iy]))))
    s_chsh_1src = abs(chsh_E[(0, 0)] + chsh_E[(0, 1)] + chsh_E[(1, 0)] - chsh_E[(1, 1)])
    s_chsh_err = abs(s_chsh_1src - 2.0 * math.sqrt(2.0))
    assert s_chsh_err < 1e-14

    max_sig_1src = 0.0
    for ix in (0, 1):
        pa_0 = float(np.real(np.trace(rho_singlet @ np.kron(0.5 * (I2 + A_ops[ix]), I2))))
        pa_sum_b0 = float(
            np.real(
                np.trace(rho_singlet @ np.kron(0.5 * (I2 + A_ops[ix]), 0.5 * (I2 + B_ops[0])))
                + np.trace(rho_singlet @ np.kron(0.5 * (I2 + A_ops[ix]), 0.5 * (I2 - B_ops[0])))
            )
        )
        pa_sum_b1 = float(
            np.real(
                np.trace(rho_singlet @ np.kron(0.5 * (I2 + A_ops[ix]), 0.5 * (I2 + B_ops[1])))
                + np.trace(rho_singlet @ np.kron(0.5 * (I2 + A_ops[ix]), 0.5 * (I2 - B_ops[1])))
            )
        )
        max_sig_1src = max(max_sig_1src, abs(pa_sum_b0 - pa_0), abs(pa_sum_b1 - pa_0))
    assert max_sig_1src < 1e-15

    # 2. Renou et al. 2-source network on N = 2^4 = 16 Kronecker-tensor algebra
    bell_vecs = [
        np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0),   # Phi+
        np.array([1.0, 0.0, 0.0, -1.0], dtype=complex) / math.sqrt(2.0),  # Phi-
        np.array([0.0, 1.0, 1.0, 0.0], dtype=complex) / math.sqrt(2.0),   # Psi+
        np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0),  # Psi-
    ]
    Pi_B = [np.outer(v, v.conj()) for v in bell_vecs]
    rho_src = np.outer(bell_vecs[0], bell_vecs[0].conj())
    rho_2src = np.kron(rho_src, rho_src)

    sector_T: Dict[str, float] = {}
    for s1 in (+1, -1):
        for s2 in (+1, -1):
            A_s1 = [sz, sx, float(s1) * sy]
            sy_s2 = float(s2) * sy
            C_s2 = [
                (sz + sx) / math.sqrt(2.0),
                (sz - sx) / math.sqrt(2.0),
                (sz + sy_s2) / math.sqrt(2.0),
                (sz - sy_s2) / math.sqrt(2.0),
                (sx + sy_s2) / math.sqrt(2.0),
                (sx - sy_s2) / math.sqrt(2.0),
            ]
            B_renou_16 = np.zeros((16, 16), dtype=complex)
            for b in range(4):
                for i, j, w1, w2, z in RENOU_PAIRS:
                    op_a = w1 * RENOU_SIGNS[b, i] * A_s1[i] + w2 * RENOU_SIGNS[b, j] * A_s1[j]
                    B_renou_16 += _kron_all([op_a, Pi_B[b], C_s2[z]])
            t_val = float(np.real(np.trace(rho_2src @ B_renou_16)))
            sector_T[f"s1={s1:+d},s2={s2:+d}"] = t_val

    t_aligned_pp = sector_T["s1=+1,s2=+1"]
    t_aligned_mm = sector_T["s1=-1,s2=-1"]
    t_anti_pm = sector_T["s1=+1,s2=-1"]
    t_anti_mp = sector_T["s1=-1,s2=+1"]
    t_indep_avg = 0.25 * (t_aligned_pp + t_aligned_mm + t_anti_pm + t_anti_mp)

    assert abs(t_aligned_pp - 6.0 * math.sqrt(2.0)) < 1e-14
    assert abs(t_aligned_mm - 6.0 * math.sqrt(2.0)) < 1e-14
    assert abs(t_anti_pm - 2.0 * math.sqrt(2.0)) < 1e-14
    assert abs(t_anti_mp - 2.0 * math.sqrt(2.0)) < 1e-14
    assert abs(t_indep_avg - 4.0 * math.sqrt(2.0)) < 1e-14
    assert t_indep_avg < RENOU_REAL_NPA_BOUND

    # 3. Cross-check in the 256D purely real symplectic J_4 representation (NG-IV.64)
    i2_r = np.eye(2, dtype=float)
    j2_r = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)
    J4 = np.kron(j2_r, i2_r)
    r_sz = np.real(operator_bank.vpft_symplectic_su2_real_4(phi_hopf=0.0, theta_tilt=0.0))
    r_sx = np.real(
        operator_bank.vpft_symplectic_su2_real_4(phi_hopf=0.0, theta_tilt=0.5 * math.pi)
    )
    r_sy = np.real(
        operator_bank.vpft_symplectic_su2_real_4(phi_hopf=0.5 * math.pi, theta_tilt=0.5 * math.pi)
    )
    A4 = [r_sz, r_sx, r_sy]
    C4 = [
        (r_sz + r_sx) / math.sqrt(2.0),
        (r_sz - r_sx) / math.sqrt(2.0),
        (r_sz + r_sy) / math.sqrt(2.0),
        (r_sz - r_sy) / math.sqrt(2.0),
        (r_sx + r_sy) / math.sqrt(2.0),
        (r_sx - r_sy) / math.sqrt(2.0),
    ]

    def _reorder_ri_q_mat16(m_ri: np.ndarray, m_q: np.ndarray) -> np.ndarray:
        full = np.kron(m_ri, m_q).reshape(2, 2, 2, 2, 2, 2, 2, 2)
        return np.transpose(full, (0, 2, 1, 3, 4, 6, 5, 7)).reshape(16, 16)

    def _reorder_ri_q_vec16(v_ri: np.ndarray, v_q: np.ndarray) -> np.ndarray:
        full = np.kron(v_ri, v_q).reshape(2, 2, 2, 2)
        return np.transpose(full, (0, 2, 1, 3)).reshape(16)

    bell_r = [np.real(v) for v in bell_vecs]
    Pi_B16 = [_reorder_ri_q_mat16(np.eye(4), np.outer(v, v)) for v in bell_r]
    f_R = np.array([1.0, 0.0, 0.0, -1.0], dtype=float) / math.sqrt(2.0)
    psi_src_r16 = _reorder_ri_q_vec16(f_R, bell_r[0])
    rho_src_r16 = np.outer(psi_src_r16, psi_src_r16)
    rho_2src_r256 = np.kron(rho_src_r16, rho_src_r16)

    B_renou_256 = np.zeros((256, 256), dtype=float)
    for b in range(4):
        for i, j, w1, w2, z in RENOU_PAIRS:
            op_a = w1 * RENOU_SIGNS[b, i] * A4[i] + w2 * RENOU_SIGNS[b, j] * A4[j]
            B_renou_256 += _kron_all([op_a, Pi_B16[b], C4[z]])

    t_real_256_indep = float(np.trace(rho_2src_r256 @ B_renou_256))
    I4 = np.eye(4, dtype=float)
    J_A_256 = _kron_all([J4, I4, I4, I4])
    J_C_256 = _kron_all([I4, I4, I4, J4])
    P_aligned = 0.5 * (np.eye(256) - J_A_256 @ J_C_256)
    w_aligned_256 = float(np.trace(P_aligned @ rho_2src_r256))
    rho_glob_locked = (P_aligned @ rho_2src_r256 @ P_aligned) / w_aligned_256
    t_real_256_glob = float(np.trace(rho_glob_locked @ B_renou_256))

    assert abs(w_aligned_256 - 0.5) < 1e-14
    assert abs(t_real_256_indep - 4.0 * math.sqrt(2.0)) < 1e-14
    assert abs(t_real_256_glob - 6.0 * math.sqrt(2.0)) < 1e-14

    return {
        "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "classification": "DIAGNOSTIC_COMPARISON_MODEL",
        "hilbert_scaling": "N = 2^{N_sites} (exponential Kronecker tensor product)",
        "one_source_chsh_N4": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "matrix_dim": 4,
            "abs_S_CHSH": s_chsh_1src,
            "exact_2sqrt2": 2.0 * math.sqrt(2.0),
            "abs_err_vs_2sqrt2": s_chsh_err,
            "max_signaling_err": max_sig_1src,
        },
        "renou_two_source_network_NG_IV_64": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "complex_16D_sector_T_scores": sector_T,
            "T_aligned_lambda1_eq_lambda2": t_aligned_pp,
            "T_anti_aligned_lambda1_eq_minus_lambda2": t_anti_pm,
            "T_independent_50_50_average": t_indep_avg,
            "exact_4sqrt2": 4.0 * math.sqrt(2.0),
            "abs_err_indep_vs_4sqrt2": abs(t_indep_avg - 4.0 * math.sqrt(2.0)),
            "exact_6sqrt2": 6.0 * math.sqrt(2.0),
            "abs_err_global_vs_6sqrt2": abs(t_aligned_pp - 6.0 * math.sqrt(2.0)),
            "renou_real_NPA_ceiling": RENOU_REAL_NPA_BOUND,
            "indep_below_renou_ceiling": bool(t_indep_avg < RENOU_REAL_NPA_BOUND),
            "real_256D_symplectic_J4_w_aligned": w_aligned_256,
            "real_256D_symplectic_J4_T_indep": t_real_256_indep,
            "real_256D_symplectic_J4_T_global_lambda_lock": t_real_256_glob,
            "real_256D_err_indep_vs_4sqrt2": abs(t_real_256_indep - 4.0 * math.sqrt(2.0)),
            "real_256D_err_global_vs_6sqrt2": abs(t_real_256_glob - 6.0 * math.sqrt(2.0)),
            "global_lambda_lock_breaks_source_independence_bits": 1.0,
        },
    }


def run_part_a3_wedderburn_artin_bell_and_renou_dichotomy() -> Dict[str, Any]:
    """Part A3 (`NOGO_THEOREM` vs. `DIAGNOSTIC_COMPARISON_MODEL`, `NG-IV.70`):
    Shared-block microcausality no-go, direct-sum Wedderburn-Artin Lie-dimension
    deficit (`16/80 = 1/5`), positive Adler ensemble Bell polytope LP + 20k MC,
    and `DIAGNOSTIC_COMPARISON_MODEL` Kronecker-tensor CHSH + Renou contrast.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(MASTER_SEED + 300)

    # -------------------------------------------------------------------------
    # A3(i): Shared local N x N block (N in {2, 3, 6}) -> microcausality violation
    # -------------------------------------------------------------------------
    shared_block_records: Dict[str, Any] = {}
    for n_dim in (2, 3, 6):
        comm_norms: List[float] = []
        for _ in range(50):
            za = rng.standard_normal((n_dim, n_dim)) + 1j * rng.standard_normal((n_dim, n_dim))
            zb = rng.standard_normal((n_dim, n_dim)) + 1j * rng.standard_normal((n_dim, n_dim))
            qa = 0.5 * (za + za.conj().T)
            qb = 0.5 * (zb + zb.conj().T)
            qa = qa - (np.trace(qa) / n_dim) * np.eye(n_dim)
            qb = qb - (np.trace(qb) / n_dim) * np.eye(n_dim)
            qa /= float(np.linalg.norm(qa, ord="fro"))
            qb /= float(np.linalg.norm(qb, ord="fro"))
            comm_norms.append(float(np.linalg.norm(_comm(qa, qb), ord="fro")))
        min_c = min(comm_norms)
        mean_c = float(np.mean(comm_norms))
        max_c = max(comm_norms)
        assert min_c > 0.1, f"Shared N={n_dim} block min ||[Q_A,Q_B]||_F = {min_c} <= 0.1"
        shared_block_records[f"N={n_dim}"] = {
            "n_trials": 50,
            "min_comm_fro": min_c,
            "mean_comm_fro": mean_c,
            "max_comm_fro": max_c,
            "all_violate_microcausality_gt_0p1": bool(min_c > 0.1),
        }

    # -------------------------------------------------------------------------
    # A3(ii): Block-diagonal direct sum M_{d_A} (+) M_{d_B} (d=3 and d=6)
    # -------------------------------------------------------------------------
    a_s = sp.Matrix(2, 2, sp.symbols("a0:4"))
    b_s = sp.Matrix(2, 2, sp.symbols("b0:4"))
    z2_s = sp.zeros(2, 2)
    A_ds_s = sp.BlockMatrix([[a_s, z2_s], [z2_s, z2_s]]).as_explicit()
    B_ds_s = sp.BlockMatrix([[z2_s, z2_s], [z2_s, b_s]]).as_explicit()
    ds_sympy_comm_zero = _sp_matrix_all_zero(_sp_comm(A_ds_s, B_ds_s))
    ds_sympy_prod_zero = _sp_matrix_all_zero(A_ds_s * B_ds_s)
    assert ds_sympy_comm_zero and ds_sympy_prod_zero

    direct_sum_records: Dict[str, Any] = {}
    for d in (3, 6):
        za = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        zb = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        qa = 0.5 * (za + za.conj().T)
        qb = 0.5 * (zb + zb.conj().T)
        zd = np.zeros((d, d), dtype=complex)
        A_hat = np.block([[qa, zd], [zd, zd]])
        B_hat = np.block([[zd, zd], [zd, qb]])
        comm_norm = float(np.linalg.norm(_comm(A_hat, B_hat), ord="fro"))
        prod_norm = float(np.linalg.norm(A_hat @ B_hat, ord="fro"))
        assert comm_norm == 0.0
        assert prod_norm == 0.0
        dim_direct = 2 * (d * d - 1)
        dim_tensor = (d * d) ** 2 - 1
        direct_sum_records[f"d={d}"] = {
            "comm_fro": comm_norm,
            "cross_wing_product_fro": prod_norm,
            "dim_su_d_plus_su_d": dim_direct,
            "dim_su_d2": dim_tensor,
            "lie_dim_ratio_exact": str(sp.Rational(dim_direct, dim_tensor)),
            "lie_dim_ratio_float": float(dim_direct / dim_tensor),
        }

    inv_lookup = {inv.inv_id: inv for inv in operator_bank.EXACT_INVARIANT_REGISTRY}
    inv_adler = inv_lookup["INV.ADLER_SU3_DIRECT_OVER_TENSOR_LIE_1_5"]
    su3_ratio_exact = sp.Rational(8 + 8, 9 * 9 - 1)
    assert su3_ratio_exact == sp.Rational(1, 5)
    assert abs(float(su3_ratio_exact) - inv_adler.float_val) == 0.0

    # -------------------------------------------------------------------------
    # A3(iii): Positive Adler canonical ensemble + local deterministic readouts
    # -------------------------------------------------------------------------
    lp_audit = _highs_chsh_lp_audit()
    mc_audit = _gaussian_adler_20k_mc()

    # -------------------------------------------------------------------------
    # A3(iv): DIAGNOSTIC_COMPARISON_MODEL Kronecker-tensor readout (CHSH + Renou)
    # -------------------------------------------------------------------------
    diag_tensor = _diagnostic_tensor_chsh_and_renou()

    return {
        "model_role": "NOGO_THEOREM",
        "classification": "NOGO_THEOREM",
        "nogo_id": "NG-IV.70",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "case_i_shared_local_block_microcausality_nogo": {
            "model_role": "NOGO_THEOREM",
            "classification": "NOGO_THEOREM",
            "blocks": shared_block_records,
        },
        "case_ii_direct_sum_wedderburn_artin_nogo": {
            "model_role": "NOGO_THEOREM",
            "classification": "NOGO_THEOREM",
            "sympy_direct_sum_comm_zero_res": ds_sympy_comm_zero,
            "sympy_direct_sum_product_zero_res": ds_sympy_prod_zero,
            "cases": direct_sum_records,
            "operator_bank_invariant_id": inv_adler.inv_id,
            "operator_bank_invariant_exact_expr": inv_adler.exact_expr,
            "operator_bank_invariant_match_err": abs(float(su3_ratio_exact) - inv_adler.float_val),
        },
        "case_iii_positive_adler_ensemble_bell_nogo": {
            "model_role": "NOGO_THEOREM",
            "classification": "NOGO_THEOREM",
            "highs_lp_16_vertex_polytope": lp_audit,
            "gaussian_adler_20k_mc": mc_audit,
        },
        "case_iv_kronecker_tensor_diagnostic_comparison": diag_tensor,
    }


def run_part_a_adler_trace_dynamics() -> Dict[str, Any]:
    """Run all three Adler Trace Dynamics audits (Parts A1, A2, A3)."""
    t0 = time.perf_counter()
    a1 = run_part_a1_adler_trace_algebra_and_gv_conservation()
    a2 = run_part_a2_bosonic_ward_dispersion_and_acoustic_pole_nogo()
    a3 = run_part_a3_wedderburn_artin_bell_and_renou_dichotomy()
    return {
        "passed_all_assertions": True,
        "nogo_id": "NG-IV.70",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "part_a1_exact_trace_algebra": a1,
        "part_a2_bosonic_ward_dispersion_nogo": a2,
        "part_a3_wedderburn_artin_bell_renou_dichotomy": a3,
    }


# =============================================================================
# PART B — BARANDES INDIVISIBLE STOCHASTIC PROCESSES, MORI-ZWANZIG & NG-IV.71
# =============================================================================


def _build_gv_12_fast_cycle_generator(
    gamma_fast: float = 2.8,
    gamma_rev: float = 0.04,
    gamma_slow_hi: float = 1.4,
    gamma_slow_lo: float = 0.02,
    gamma_intra_close: float = 0.15,
) -> Dict[str, Any]:
    """Construct an irreducible continuous-time column-stochastic Markov generator Q_12
    on VPFT's 12-Vortoid cell graph G_V (Kronecker order (b, a, tw)).
    """
    bank = operator_bank.get_default_bank()
    l_chiral = np.real(bank.get("GV.L_CHIRAL").eval_fn())
    gv_bundle = operator_bank._gv_kronecker_bundle()
    a_kron = gv_bundle["A_kron"]
    assert float(np.max(np.abs(l_chiral - (4.0 * np.eye(12) - a_kron)))) < 1e-14

    q12 = np.zeros((12, 12), dtype=np.float64)

    for b_src in (0, 1):
        for a_src in (0, 1, 2):
            for tw_src in (0, 1):
                col = 6 * b_src + 2 * a_src + tw_src
                for b_dst in (0, 1):
                    for a_dst in (0, 1, 2):
                        for tw_dst in (0, 1):
                            row = 6 * b_dst + 2 * a_dst + tw_dst
                            if a_kron[row, col] > 0.5:
                                if (
                                    b_src == 1
                                    and tw_src == 1
                                    and a_dst == (a_src + 1) % 3
                                    and tw_dst == 0
                                ):
                                    q12[row, col] += gamma_slow_hi
                                else:
                                    q12[row, col] += gamma_slow_lo

    for a in (0, 1, 2):
        cyc = [6 * 0 + 2 * a + 0, 6 * 0 + 2 * a + 1, 6 * 1 + 2 * a + 0, 6 * 1 + 2 * a + 1]
        for k in range(3):
            q12[cyc[k + 1], cyc[k]] += gamma_fast
            q12[cyc[k], cyc[k + 1]] += gamma_rev
        q12[cyc[0], cyc[3]] += gamma_intra_close
        q12[cyc[3], cyc[0]] += gamma_rev

    np.fill_diagonal(q12, 0.0)
    col_sums_off = q12.sum(axis=0)
    np.fill_diagonal(q12, -col_sums_off)

    pi_sum = np.zeros((3, 12), dtype=np.float64)
    for a in (0, 1, 2):
        for b in (0, 1):
            for tw in (0, 1):
                pi_sum[a, 6 * b + 2 * a + tw] = 1.0
    pi_init = 0.25 * pi_sum.T
    pi_orth = 0.5 * pi_sum
    p_proj = pi_init @ pi_sum
    q_proj = np.eye(12) - p_proj

    assert float(np.max(np.abs(q12.sum(axis=0)))) < 1e-14
    off_mask = ~np.eye(12, dtype=bool)
    assert float(np.min(q12[off_mask])) >= 0.0
    assert float(np.max(np.abs(pi_sum @ pi_init - np.eye(3)))) < 1e-15
    assert float(np.max(np.abs(pi_orth @ pi_orth.T - np.eye(3)))) < 1e-15
    assert float(np.max(np.abs(p_proj - pi_orth.T @ pi_orth))) < 1e-15

    adj_pos = (q12 > 0.0).astype(np.int64)
    reach = np.linalg.matrix_power(np.eye(12, dtype=np.int64) + adj_pos, 11)
    is_irreducible = bool(np.all(reach > 0))
    assert is_irreducible

    return {
        "Q_12": q12,
        "A_kron": a_kron,
        "L_chiral": l_chiral,
        "Pi_sum": pi_sum,
        "Pi_init": pi_init,
        "Pi_orth": pi_orth,
        "P_proj": p_proj,
        "Q_proj": q_proj,
        "is_irreducible": is_irreducible,
    }


def _rk4_nakajima_zwanzig(
    q12: np.ndarray,
    pi_sum: np.ndarray,
    pi_init: np.ndarray,
    q_proj: np.ndarray,
    t_final: float,
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the exact Nakajima-Zwanzig integro-differential master equation via RK4."""
    l_eff = pi_sum @ q12 @ pi_init
    c_mem = pi_sum @ q12 @ q_proj
    b_qp = q_proj @ q12 @ pi_init
    a_qq = q_proj @ q12 @ q_proj

    dt = t_final / float(n_steps)
    g = np.eye(3, dtype=np.float64)
    z = np.zeros((12, 3), dtype=np.float64)
    traj_g = np.zeros((n_steps + 1, 3, 3), dtype=np.float64)
    traj_g[0] = g

    def rhs(g_cur: np.ndarray, z_cur: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return l_eff @ g_cur + c_mem @ z_cur, a_qq @ z_cur + b_qp @ g_cur

    for step in range(n_steps):
        k1_g, k1_z = rhs(g, z)
        k2_g, k2_z = rhs(g + 0.5 * dt * k1_g, z + 0.5 * dt * k1_z)
        k3_g, k3_z = rhs(g + 0.5 * dt * k2_g, z + 0.5 * dt * k2_z)
        k4_g, k4_z = rhs(g + dt * k3_g, z + dt * k3_z)
        g = g + (dt / 6.0) * (k1_g + 2.0 * k2_g + 2.0 * k3_g + k4_g)
        z = z + (dt / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
        traj_g[step + 1] = g

    return g, z, traj_g


def run_part_b1_gv_mori_zwanzig_indivisibility() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Part B1 (`NATIVE_MORI_ZWANZIG_INDIVISIBILITY`):
    SymPy 6->3 proof & G_V 12->3 Nakajima-Zwanzig 3-grid RK4 convergence study.
    """
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # 1. Exact SymPy (0 residual) non-lumpability & Nakajima-Zwanzig proof on 6->3
    # -------------------------------------------------------------------------
    g1, g2, gam, t, tau = sp.symbols("g_1 g_2 gamma t tau", positive=True, real=True)
    gbar = (g1 + g2) / 2
    dg = (g1 - g2) / 2

    s3 = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    i3 = sp.eye(3)
    i2 = sp.eye(2)
    i6 = sp.eye(6)
    sx2 = sp.Matrix([[0, 1], [1, 0]])
    q6 = sp.kronecker_product(s3 - i3, sp.diag(g1, g2)) + sp.kronecker_product(
        i3, gam * (sx2 - i2)
    )

    ones6 = sp.ones(1, 6)
    res_col_sum = sp.simplify(ones6 * q6)
    assert res_col_sum == sp.zeros(1, 6)

    u_plus = sp.Matrix([1, 1]) / sp.sqrt(2)
    u_minus = sp.Matrix([1, -1]) / sp.sqrt(2)
    pi_sym = sp.kronecker_product(i3, u_plus.T)
    p_sym = pi_sym.T * pi_sym
    q_orth_sym = i6 - p_sym

    lump_defect = sp.simplify(pi_sym * q6 * q_orth_sym)
    lump_defect_expected = sp.simplify(dg * sp.kronecker_product(s3 - i3, u_minus.T))
    res_lump_formula = sp.simplify(lump_defect - lump_defect_expected)
    assert res_lump_formula == sp.zeros(3, 6)
    assert lump_defect != sp.zeros(3, 6)

    l_eff_sym = sp.simplify(pi_sym * q6 * pi_sym.T)
    res_leff = sp.simplify(l_eff_sym - gbar * (s3 - i3))
    assert res_leff == sp.zeros(3, 3)

    q_qq_sym = sp.simplify(q_orth_sym * q6 * q_orth_sym)
    a_minus_3 = gbar * (s3 - i3) - 2 * gam * i3
    res_qqq = sp.simplify(q_qq_sym - sp.kronecker_product(a_minus_3, u_minus * u_minus.T))
    assert res_qqq == sp.zeros(6, 6)

    def _exp_s3_minus_i(x_expr: sp.Expr) -> sp.Matrix:
        e_dec = sp.exp(-sp.Rational(3, 2) * x_expr)
        ang = sp.sqrt(3) * x_expr / 2
        c0 = (1 + 2 * e_dec * sp.cos(ang)) / 3
        c1 = (1 + 2 * e_dec * sp.cos(ang - 2 * sp.pi / 3)) / 3
        c2 = (1 + 2 * e_dec * sp.cos(ang + 2 * sp.pi / 3)) / 3
        return c0 * i3 + c1 * s3 + c2 * (s3 * s3)

    exp_a_minus = sp.exp(-2 * gam * tau) * _exp_s3_minus_i(gbar * tau)
    res_exp_ode = (sp.diff(exp_a_minus, tau) - a_minus_3 * exp_a_minus).applyfunc(
        lambda e: sp.expand(sp.expand_trig(e))
    )
    assert res_exp_ode == sp.zeros(3, 3)

    k_nz_sym = dg**2 * (s3 - i3) * exp_a_minus * (s3 - i3)
    k_nz_0 = sp.expand(pi_sym * q6 * q_orth_sym * q6 * pi_sym.T)
    res_knz_0 = (k_nz_sym.subs(tau, 0) - k_nz_0).applyfunc(lambda e: sp.expand(sp.expand_trig(e)))
    assert res_knz_0 == sp.zeros(3, 3)
    res_knz_0_formula = sp.expand(k_nz_0 - dg**2 * (s3 - i3) ** 2)
    assert res_knz_0_formula == sp.zeros(3, 3)

    m1 = pi_sym * q6 * pi_sym.T
    m2 = pi_sym * (q6**2) * pi_sym.T
    m3 = pi_sym * (q6**3) * pi_sym.T
    g_ser_t = i3 + t * m1 + (t**2 / 2) * m2 + (t**3 / 6) * m3
    g_ser_2t = i3 + (2 * t) * m1 + ((2 * t) ** 2 / 2) * m2 + ((2 * t) ** 3 / 6) * m3
    ck_ser = sp.expand(g_ser_2t - g_ser_t * g_ser_t)
    ck_coeff_t2 = sp.Matrix(3, 3, lambda r, c: sp.expand(sp.Poly(ck_ser[r, c], t).nth(2)))
    res_ck_t2 = sp.expand(ck_coeff_t2 - k_nz_0)
    assert res_ck_t2 == sp.zeros(3, 3)

    mu_sym = sp.Symbol("mu")
    m2_mode = sp.Matrix([[mu_sym * g1 - gam, gam], [gam, mu_sym * g2 - gam]])
    u_mat = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
    m2_pm = sp.expand(u_mat.T * m2_mode * u_mat)
    m2_num = m2_pm.subs(
        {g1: sp.Integer(3), g2: sp.Integer(1), gam: sp.Rational(3, 2), mu_sym: sp.Integer(-2)}
    )
    p_eig, d_eig = m2_num.diagonalize()
    p_eig_inv = p_eig.inv()
    exp_t_mode = p_eig * sp.diag(sp.exp(t * d_eig[0, 0]), sp.exp(t * d_eig[1, 1])) * p_eig_inv
    exp_2t_mode = (
        p_eig * sp.diag(sp.exp(2 * t * d_eig[0, 0]), sp.exp(2 * t * d_eig[1, 1])) * p_eig_inv
    )
    gamma_mode_t = sp.expand(exp_t_mode[0, 0])
    gamma_mode_2t = sp.expand(exp_2t_mode[0, 0])
    ck_mode_exact = sp.expand(gamma_mode_2t - gamma_mode_t**2)

    s_var = sp.Symbol("s", positive=True, real=True)
    l_mode = m2_num[0, 0]
    k_mode_tau = m2_num[0, 1] * sp.exp(m2_num[1, 1] * tau) * m2_num[1, 0]
    nz_conv = sp.integrate(
        sp.expand(k_mode_tau.subs(tau, t - s_var) * gamma_mode_t.subs(t, s_var)), (s_var, 0, t)
    )
    res_nz_ide_exact = sp.expand(sp.diff(gamma_mode_t, t) - l_mode * gamma_mode_t - nz_conv)
    assert res_nz_ide_exact == 0
    ck_mode_at_0p2 = float(sp.N(ck_mode_exact.subs(t, sp.Rational(1, 5))))
    assert abs(ck_mode_at_0p2) > 1e-3

    # -------------------------------------------------------------------------
    # 2. Full 12 -> 3 G_V fast-cycle generator & 3-grid RK4 convergence study
    # -------------------------------------------------------------------------
    gv_sys = _build_gv_12_fast_cycle_generator(
        gamma_fast=2.8,
        gamma_rev=0.04,
        gamma_slow_hi=1.4,
        gamma_slow_lo=0.02,
        gamma_intra_close=0.15,
    )
    q12 = gv_sys["Q_12"]
    pi_sum = gv_sys["Pi_sum"]
    pi_init = gv_sys["Pi_init"]
    pi_orth = gv_sys["Pi_orth"]
    q_proj = gv_sys["Q_proj"]

    lump_defect_12_norm = float(np.linalg.norm(pi_orth @ q12 @ q_proj, ord="fro"))
    knz_0_12 = pi_sum @ q12 @ q_proj @ q12 @ pi_init
    knz_0_12_norm = float(np.linalg.norm(knz_0_12, ord="fro"))
    assert lump_defect_12_norm > 0.1
    assert knz_0_12_norm > 0.1

    t_final = 1.0
    gamma_exact_t = pi_sum @ expm(t_final * q12) @ pi_init
    assert float(np.max(np.abs(gamma_exact_t.sum(axis=0) - 1.0))) < 1e-14
    assert float(np.min(gamma_exact_t)) > 0.0

    n_grid = (50, 100, 200)
    rk4_errors: Dict[int, float] = {}
    traj_fine: Optional[np.ndarray] = None
    z_fine: Optional[np.ndarray] = None
    for n_steps in n_grid:
        g_rk4, z_rk4, traj_g = _rk4_nakajima_zwanzig(
            q12, pi_sum, pi_init, q_proj, t_final=t_final, n_steps=n_steps
        )
        err = float(np.max(np.abs(g_rk4 - gamma_exact_t)))
        rk4_errors[n_steps] = err
        if n_steps == 200:
            traj_fine = traj_g
            z_fine = z_rk4

    p_coarse = math.log2(rk4_errors[50] / rk4_errors[100])
    p_fine = math.log2(rk4_errors[100] / rk4_errors[200])
    assert 3.95 <= p_coarse <= 4.05, f"p_coarse={p_coarse} outside [3.95, 4.05]"
    assert 3.95 <= p_fine <= 4.05, f"p_fine={p_fine} outside [3.95, 4.05]"
    assert rk4_errors[200] < 1e-9, f"Finest RK4 error {rk4_errors[200]} >= 1e-9"

    # Cross-check direct Volterra integral at t = T via composite Simpson's 1/3 rule
    assert traj_fine is not None and z_fine is not None
    dt_fine = t_final / 200.0
    a_qq = q_proj @ q12 @ q_proj
    c_mem = pi_sum @ q12 @ q_proj
    b_qp = q_proj @ q12 @ pi_init
    volterra_int = np.zeros((3, 3), dtype=np.float64)
    for k in range(201):
        w_simp = 1.0 if (k == 0 or k == 200) else (4.0 if k % 2 == 1 else 2.0)
        tau_k = t_final - k * dt_fine
        k_nz_k = c_mem @ expm(tau_k * a_qq) @ b_qp
        volterra_int += (w_simp * dt_fine / 3.0) * (k_nz_k @ traj_fine[k])
    volterra_direct_err = float(np.max(np.abs(volterra_int - c_mem @ z_fine)))
    assert volterra_direct_err < 1e-8

    # Strict Chapman-Kolmogorov indivisibility & non-existence of stochastic divider
    dt_ck = 0.85
    g_dt = pi_sum @ expm(dt_ck * q12) @ pi_init
    g_2dt = pi_sum @ expm(2.0 * dt_ck * q12) @ pi_init
    delta_ck = g_2dt - g_dt @ g_dt
    ck_l1_induced = _matrix_l1_norm(delta_ck)
    ck_l1_entrywise = float(np.sum(np.abs(delta_ck)))
    assert ck_l1_induced > 1e-3, f"CK L1 defect too small: {ck_l1_induced}"
    assert ck_l1_entrywise > 1e-3

    cond_g_dt = float(np.linalg.cond(g_dt))
    g_div = g_2dt @ np.linalg.inv(g_dt)
    div_col_sum_err = float(np.max(np.abs(g_div.sum(axis=0) - 1.0)))
    div_min_entry = float(np.min(g_div))
    assert div_col_sum_err < 1e-13
    assert div_min_entry < -1e-4, f"Divider min entry not sufficiently negative: {div_min_entry}"

    result_b1 = {
        "model_role": "NATIVE_MORI_ZWANZIG_INDIVISIBILITY",
        "classification": "NATIVE_MORI_ZWANZIG_INDIVISIBILITY",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "sympy_minimal_6_to_3": {
            "col_sum_residual": 0,
            "kemeny_snell_lumpability_defect_formula_residual": 0,
            "kemeny_snell_lumpability_violated": True,
            "L_eff_formula_residual": 0,
            "Q_proj_Q_Q_proj_formula_residual": 0,
            "exp_A_minus_ode_residual": 0,
            "K_NZ_zero_formula_residual": 0,
            "CK_t2_equals_K_NZ_0_residual": 0,
            "finite_t_mode_NZ_integro_diff_residual": 0,
            "finite_t_mode_CK_defect_at_t0p2": ck_mode_at_0p2,
        },
        "gv_12_to_3_fast_cycle": {
            "params": {
                "gamma_fast": 2.8,
                "gamma_rev": 0.04,
                "gamma_slow_hi": 1.4,
                "gamma_slow_lo": 0.02,
                "gamma_intra_close": 0.15,
            },
            "is_irreducible": gv_sys["is_irreducible"],
            "lumpability_defect_fro": lump_defect_12_norm,
            "K_NZ_0_fro": knz_0_12_norm,
            "rk4_3grid_convergence": {
                "T_final": t_final,
                "N_steps": list(n_grid),
                "max_abs_err_N50": rk4_errors[50],
                "max_abs_err_N100": rk4_errors[100],
                "max_abs_err_N200": rk4_errors[200],
                "order_p_50_100": p_coarse,
                "order_p_100_200": p_fine,
                "convergence_order_verified": True,
                "simpson_volterra_integral_err": volterra_direct_err,
            },
            "chapman_kolmogorov_indivisibility": {
                "delta_t": dt_ck,
                "norm_1_induced": ck_l1_induced,
                "norm_1_entrywise": ck_l1_entrywise,
                "cond_Gamma_dt": cond_g_dt,
                "divider_col_sum_err": div_col_sum_err,
                "divider_min_entry": div_min_entry,
                "valid_stochastic_divider_exists": False,
            },
        },
    }
    return result_b1, gv_sys


def run_part_b2_perron_frobenius_and_jarlskog_nogo(
    gv_sys: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Part B2 (`NOGO_THEOREM` + `DIAGNOSTIC_COMPARISON_MODEL`):
    Jarlskog 3x3 unistochasticity polygon inequality, Perron-Frobenius strict positivity,
    non-unistochastic Birkhoff family, T_Vor 14x14 Barandes operator, and 3x3 unitary walk.
    """
    t0 = time.perf_counter()
    if gv_sys is None:
        gv_sys = _build_gv_12_fast_cycle_generator()

    # -------------------------------------------------------------------------
    # 1. Exact SymPy (0 residual) derivation of 4*J^2(B) >= 0 & max = 1/27
    # -------------------------------------------------------------------------
    x1, x2, x3 = sp.symbols("x_1 x_2 x_3", positive=True, real=True)
    cos_dphi = (x3**2 - x1**2 - x2**2) / (2 * x1 * x2)
    four_j2_from_unitarity = sp.expand(4 * x1**2 * x2**2 * (1 - cos_dphi**2))
    four_j2_poly = 2 * (x1**2 * x2**2 + x2**2 * x3**2 + x3**2 * x1**2) - (
        x1**4 + x2**4 + x3**4
    )
    res_jarlskog_id = sp.simplify(four_j2_from_unitarity - four_j2_poly)
    assert res_jarlskog_id == 0

    heron_form = (x1 + x2 + x3) * (-x1 + x2 + x3) * (x1 - x2 + x3) * (x1 + x2 - x3)
    res_heron_id = sp.simplify(four_j2_poly - heron_form)
    assert res_heron_id == 0

    s_sym, a_sym, b_sym = sp.symbols("s a b", positive=True, real=True)
    c_sym = s_sym - a_sym - b_sym
    x1_s, x2_s, x3_s = s_sym - a_sym, s_sym - b_sym, s_sym - c_sym
    res_s_abc = sp.simplify(
        heron_form.subs({x1: x1_s, x2: x2_s, x3: x3_s}) - 16 * s_sym * a_sym * b_sym * c_sym
    )
    assert res_s_abc == 0

    val_f3 = sp.simplify(
        four_j2_poly.subs({x1: sp.Rational(1, 3), x2: sp.Rational(1, 3), x3: sp.Rational(1, 3)})
    )
    res_f3_max = sp.simplify(val_f3 - sp.Rational(1, 27))
    assert res_f3_max == 0

    inv_map = {inv.inv_id: inv for inv in operator_bank.EXACT_INVARIANT_REGISTRY}
    assert "INV.JARLSKOG_UNISTOCHASTIC_MAX_1_27" in inv_map
    inv_j_max = inv_map["INV.JARLSKOG_UNISTOCHASTIC_MAX_1_27"]
    assert abs(inv_j_max.float_val - 1.0 / 27.0) < 1e-16

    # -------------------------------------------------------------------------
    # 2. (i) Perron-Frobenius strict positivity on 12 -> 3 G_V classical chain
    # -------------------------------------------------------------------------
    q12 = gv_sys["Q_12"]
    pi_sum = gv_sys["Pi_sum"]
    pi_init = gv_sys["Pi_init"]
    t_grid_pf = np.concatenate([np.geomspace(1e-3, 0.2, 40), np.linspace(0.25, 10.0, 160)])
    min_entries = []
    zero_count_classical = 0
    gv_j2_vals = []
    gv_row_errs = []
    gv_col_errs = []
    for t_val in t_grid_pf:
        g_t = pi_sum @ expm(float(t_val) * q12) @ pi_init
        m_val = float(np.min(g_t))
        min_entries.append(m_val)
        if m_val <= 1e-15:
            zero_count_classical += 1
        gv_j2_vals.append(_jarlskog_4j2(g_t))
        gv_row_errs.append(float(np.max(np.abs(g_t.sum(axis=1) - 1.0))))
        gv_col_errs.append(float(np.max(np.abs(g_t.sum(axis=0) - 1.0))))
    global_min_classical = float(min(min_entries))
    assert global_min_classical > 0.0
    assert zero_count_classical == 0
    gv_j2_arr = np.asarray(gv_j2_vals, dtype=float)
    gv_min_j2 = float(np.min(gv_j2_arr))
    gv_min_j2_t = float(t_grid_pf[int(np.argmin(gv_j2_arr))])
    gv_frac_nonuni = float(np.mean(gv_j2_arr < 0.0))
    gv_max_row_err = float(max(gv_row_errs))
    gv_max_col_err = float(max(gv_col_errs))
    gv_is_bistochastic = bool(gv_max_row_err < 1e-12 and gv_max_col_err < 1e-12)
    assert gv_is_bistochastic
    assert gv_min_j2 < -0.01

    # -------------------------------------------------------------------------
    # 3. (ii) Explicit non-unistochastic classical bistochastic family B(p, q)
    # -------------------------------------------------------------------------
    p_sym, q_sym = sp.symbols("p q", real=True)
    r_sym = 1 - p_sym - q_sym
    s1_s, s2_s, s3_s = r_sym * p_sym, q_sym * r_sym, p_sym * q_sym
    j2_birkhoff_sym = sp.simplify(
        2 * (s1_s * s2_s + s2_s * s3_s + s3_s * s1_s) - (s1_s**2 + s2_s**2 + s3_s**2)
    )
    j2_boundary_exact = sp.simplify(
        j2_birkhoff_sym.subs({p_sym: sp.Rational(1, 2), q_sym: sp.Integer(0)})
    )
    assert sp.simplify(j2_boundary_exact - sp.Rational(-1, 16)) == 0
    j2_interior_exact = sp.simplify(
        j2_birkhoff_sym.subs({p_sym: sp.Rational(45, 100), q_sym: sp.Rational(5, 100)})
    )
    assert float(sp.N(j2_interior_exact)) < -0.01

    s3_np = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    b_boundary = 0.5 * np.eye(3) + 0.5 * s3_np
    b_interior = 0.50 * np.eye(3) + 0.45 * s3_np + 0.05 * (s3_np @ s3_np)
    b_ctmc = expm(0.4 * (s3_np - np.eye(3)))

    for b_mat in (b_boundary, b_interior, b_ctmc):
        assert float(np.max(np.abs(b_mat.sum(axis=0) - 1.0))) < 1e-14
        assert float(np.max(np.abs(b_mat.sum(axis=1) - 1.0))) < 1e-14
        assert float(np.min(b_mat)) >= -1e-15

    j2_boundary_num = _jarlskog_4j2(b_boundary)
    j2_interior_num = _jarlskog_4j2(b_interior)
    j2_ctmc_num = _jarlskog_4j2(b_ctmc)
    assert abs(j2_boundary_num - (-1.0 / 16.0)) < 1e-15
    assert j2_boundary_num < -0.01
    assert j2_interior_num < -0.01
    assert j2_ctmc_num < -0.01

    # -------------------------------------------------------------------------
    # 4. (iii) DIAGNOSTIC_COMPARISON_MODEL: T_Vor 14x14 Barandes operator
    #          & 3x3 chiral unitary quantum walk
    # -------------------------------------------------------------------------
    bank = operator_bank.get_default_bank()
    k3_def = (0.31, -0.57, 0.89)
    t_def = 0.65
    g14_bank = np.real(
        bank.get("QM.BARANDES_TVOR_UNISTOCHASTIC_14").eval_fn(k3=k3_def, t_step=t_def, r1=2.0)
    )
    g14_direct = np.real(
        operator_bank.barandes_tvor_unistochastic_14(k3=k3_def, t_step=t_def, r1=2.0)
    )
    assert float(np.max(np.abs(g14_bank - g14_direct))) < 1e-15

    g14_row_err = float(np.max(np.abs(g14_bank.sum(axis=1) - 1.0)))
    g14_col_err = float(np.max(np.abs(g14_bank.sum(axis=0) - 1.0)))
    g14_min_entry = float(np.min(g14_bank))
    eigs_14 = np.linalg.eigvals(g14_bank)
    perron_14_err = float(abs(np.max(np.abs(eigs_14)) - 1.0))
    g14_2t = np.real(
        operator_bank.barandes_tvor_unistochastic_14(k3=k3_def, t_step=2.0 * t_def, r1=2.0)
    )
    g14_ck_fro = float(np.linalg.norm(g14_2t - g14_bank @ g14_bank, ord="fro"))
    g14_ck_l1 = _matrix_l1_norm(g14_2t - g14_bank @ g14_bank)

    assert g14_row_err < 1e-14
    assert g14_col_err < 1e-14
    assert g14_min_entry >= -1e-15
    assert perron_14_err < 1e-14
    assert g14_ck_fro > 1e-3
    assert g14_ck_l1 > 1e-3

    # 3x3 chiral circulant unitary quantum walk H_3 = F_3^dag diag(5, 1, 0) F_3
    w3 = np.exp(2j * math.pi / 3.0)
    f3_mat = np.array(
        [[1.0, 1.0, 1.0], [1.0, w3, w3**2], [1.0, w3**2, w3]], dtype=np.complex128
    ) / math.sqrt(3.0)
    h3_walk = f3_mat.conj().T @ np.diag([5.0, 1.0, 0.0]) @ f3_mat
    assert float(np.max(np.abs(h3_walk - h3_walk.conj().T))) < 1e-15
    ev3, vec3 = np.linalg.eigh(h3_walk)

    rng = np.random.default_rng(20260426)
    t_rand_50 = rng.uniform(0.05, 10.0, size=50)
    j2_walk_vals: List[float] = []
    for tv in t_rand_50:
        u3 = vec3 @ np.diag(np.exp(-1j * float(tv) * ev3)) @ vec3.conj().T
        b3 = np.abs(u3) ** 2
        j2_walk_vals.append(_jarlskog_4j2(b3))
    walk_nonneg_count = sum(1 for v in j2_walk_vals if v >= -1e-15)
    assert walk_nonneg_count == 50
    walk_min_j2 = float(min(j2_walk_vals))
    walk_max_j2 = float(max(j2_walk_vals))
    assert walk_max_j2 > 0.01
    assert walk_max_j2 <= 1.0 / 27.0 + 1e-15

    t_star = 2.0 * math.pi / 3.0
    u3_star = vec3 @ np.diag(np.exp(-1j * t_star * ev3)) @ vec3.conj().T
    g3_star = np.abs(u3_star) ** 2
    diag_zero_max = float(np.max(np.diag(g3_star)))
    g3_star_max = float(np.max(g3_star))
    assert diag_zero_max < 1e-29, f"Destructive zero not exact: {diag_zero_max}"
    assert abs(g3_star_max - 1.0) < 1e-14

    return {
        "model_role": "NOGO_THEOREM",
        "classification": "NOGO_THEOREM",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "sympy_jarlskog_unistochasticity": {
            "unitarity_to_4J2_residual": 0,
            "heron_factorization_residual": 0,
            "semiperimeter_abc_residual": 0,
            "uniform_F3_4J2_minus_1_over_27_residual": 0,
            "registry_invariant_id": inv_j_max.inv_id,
            "registry_float_val": inv_j_max.float_val,
        },
        "perron_frobenius_gv_12_to_3": {
            "num_time_points_checked": int(len(t_grid_pf)),
            "t_range": [float(t_grid_pf[0]), float(t_grid_pf[-1])],
            "global_min_entry": global_min_classical,
            "destructive_interference_zeros_count": zero_count_classical,
        },
        "jarlskog_on_coarse_grained_gv_12_to_3_chain": {
            "max_row_sum_err": gv_max_row_err,
            "max_col_sum_err": gv_max_col_err,
            "is_bistochastic": gv_is_bistochastic,
            "min_4J2_over_t_grid": gv_min_j2,
            "t_at_min_4J2": gv_min_j2_t,
            "fraction_of_t_grid_with_4J2_lt_0": gv_frac_nonuni,
            "scope_note": (
                "Jarlskog evaluated directly on Gamma_GV(t). The 4J^2 test is a unistochasticity criterion "
                "only for bistochastic 3x3 matrices; in Barandes's correspondence open/coarse-grained "
                "subsystem matrices need not be unistochastic, so Part B2 shows only that Mori-Zwanzig "
                "coarse-graining does not automatically generate same-dimension unistochasticity or "
                "destructive-interference zeros. The universal dimension-independent Bell no-go is Part B3."
            ),
        },
        "non_unistochastic_birkhoff_witnesses": {
            "scope": "Standalone 3x3 circulant Birkhoff/CTMC witnesses (separate from the G_V chain above)",
            "B_boundary_p0p5_q0_exact": str(j2_boundary_exact),
            "B_boundary_4J2": j2_boundary_num,
            "B_interior_p0p45_q0p05_exact": str(j2_interior_exact),
            "B_interior_4J2": j2_interior_num,
            "CTMC_cyclic_t0p4_4J2": j2_ctmc_num,
            "strictly_impossible_for_any_U3": True,
        },
        "tvor_barandes_14x14_crosscheck": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "operator_id": "QM.BARANDES_TVOR_UNISTOCHASTIC_14",
            "k3": list(k3_def),
            "t_step": t_def,
            "row_sum_err": g14_row_err,
            "col_sum_err": g14_col_err,
            "min_entry": g14_min_entry,
            "perron_eig_err": perron_14_err,
            "ck_indivisibility_fro": g14_ck_fro,
            "ck_indivisibility_l1": g14_ck_l1,
        },
        "quantum_walk_3x3_contrast": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "hamiltonian": "chiral_circulant_F3dag_diag_5_1_0_F3",
            "n_random_t_samples": 50,
            "fraction_4J2_ge_0": walk_nonneg_count / 50.0,
            "min_4J2": walk_min_j2,
            "max_4J2": walk_max_j2,
            "exact_t_star": t_star,
            "destructive_zero_max_diag_at_t_star": diag_zero_max,
            "max_transition_entry_at_t_star": g3_star_max,
        },
    }


def _build_wing_8_generator(
    theta: float,
    gamma_cycle: float = 3.2,
    gamma_rev: float = 0.08,
    bias_amp: float = 0.45,
) -> np.ndarray:
    """Build an 8-state local classical Markov generator Q_wing(theta) on (2_vis x 4_fast)."""
    q8 = np.zeros((8, 8), dtype=np.float64)
    c_th = math.cos(theta)
    s_th = math.sin(theta)
    for k in range(8):
        nxt = (k + 1) % 8
        prv = (k - 1) % 8
        if k == 3:
            rate_fwd = gamma_cycle * (1.0 + bias_amp * c_th)
        elif k == 7:
            rate_fwd = gamma_cycle * (1.0 - bias_amp * c_th)
        elif k in (0, 1, 2):
            rate_fwd = gamma_cycle * (1.0 + 0.15 * bias_amp * s_th)
        else:
            rate_fwd = gamma_cycle * (1.0 - 0.15 * bias_amp * s_th)
        q8[nxt, k] += rate_fwd
        q8[prv, k] += gamma_rev

    np.fill_diagonal(q8, 0.0)
    np.fill_diagonal(q8, -q8.sum(axis=0))
    return q8


def _wing_marginal_indivisibility(theta: float, dt: float = 0.56) -> Dict[str, float]:
    """Compute local 2x2 coarse-grained marginal Gamma_wing(t; theta) and its CK / divider metrics."""
    q8 = _build_wing_8_generator(theta)
    pi_sum_2 = np.array(
        [[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    pi_init_2 = 0.25 * pi_sum_2.T
    g1 = pi_sum_2 @ expm(dt * q8) @ pi_init_2
    g2 = pi_sum_2 @ expm(2.0 * dt * q8) @ pi_init_2
    delta_ck = g2 - g1 @ g1
    ck_l1 = _matrix_l1_norm(delta_ck)
    g_div = g2 @ np.linalg.inv(g1)
    return {
        "ck_l1_induced": ck_l1,
        "ck_l1_entrywise": float(np.sum(np.abs(delta_ck))),
        "divider_min_entry": float(np.min(g_div)),
    }


def _build_cross_wing_coupling_64(g_cross: float) -> np.ndarray:
    """Build a 64x64 column-stochastic cross-wing fast-bath coupling generator (`NG-IV.55`)."""
    q_cross = np.zeros((64, 64), dtype=np.float64)
    for a_vis in (0, 1):
        for f_a in range(4):
            i_a = 4 * a_vis + f_a
            for b_vis in (0, 1):
                for f_b in range(4):
                    i_b = 4 * b_vis + f_b
                    src = 8 * i_a + i_b
                    if b_vis == 1 and a_vis == 0:
                        dst_a = 4 * 1 + f_a
                        dst = 8 * dst_a + i_b
                        q_cross[dst, src] += g_cross
                    elif b_vis == 0 and a_vis == 1:
                        dst_a = 4 * 0 + f_a
                        dst = 8 * dst_a + i_b
                        q_cross[dst, src] += g_cross
    np.fill_diagonal(q_cross, 0.0)
    np.fill_diagonal(q_cross, -q_cross.sum(axis=0))
    return q_cross


def run_part_b3_spacelike_bell_factorization_and_singlet() -> Dict[str, Any]:
    """Part B3 (`NOGO_THEOREM` vs. `DIAGNOSTIC_COMPARISON_MODEL`):
    Spacelike Bell factorization of indivisible fast-cycle baths (`NG-IV.71`),
    64-state coupled Vortoid bath + FTL signaling check (`NG-IV.55`), and
    2-qubit Barandes unistochastic singlet contrast.
    """
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # 1. Exact SymPy (0 residual) proof of spacelike Bell factorization (NG-IV.71)
    # -------------------------------------------------------------------------
    p0 = sp.symbols("P0_0 P0_1", nonnegative=True)
    t_a = {
        (a, ea, lam): sp.Symbol(f"TA_{a}_{ea}_{lam}", nonnegative=True)
        for a in (0, 1)
        for ea in (0, 1)
        for lam in (0, 1)
    }
    t_b = {
        (b, eb, lam): sp.Symbol(f"TB_{b}_{eb}_{lam}", nonnegative=True)
        for b in (0, 1)
        for eb in (0, 1)
        for lam in (0, 1)
    }
    factor_residuals = []
    for a in (0, 1):
        for b in (0, 1):
            lhs = sum(
                p0[lam] * t_a[(a, ea, lam)] * t_b[(b, eb, lam)]
                for ea in (0, 1)
                for eb in (0, 1)
                for lam in (0, 1)
            )
            rhs = sum(
                p0[lam]
                * sum(t_a[(a, ea, lam)] for ea in (0, 1))
                * sum(t_b[(b, eb, lam)] for eb in (0, 1))
                for lam in (0, 1)
            )
            factor_residuals.append(sp.simplify(lhs - rhs))
    assert all(r == 0 for r in factor_residuals)

    ra, rb, t_s = sp.symbols("r_A r_B t", positive=True, real=True)
    qa_2 = sp.Matrix([[-ra, ra], [ra, -ra]])
    qb_2 = sp.Matrix([[-rb, rb], [rb, -rb]])
    i2_s = sp.eye(2)
    q_a_ext = sp.kronecker_product(qa_2, i2_s)
    q_b_ext = sp.kronecker_product(i2_s, qb_2)
    comm_ab = sp.expand(q_a_ext * q_b_ext - q_b_ext * q_a_ext)
    assert comm_ab == sp.zeros(4, 4)

    exp_qa = sp.Rational(1, 2) * sp.Matrix(
        [
            [1 + sp.exp(-2 * ra * t_s), 1 - sp.exp(-2 * ra * t_s)],
            [1 - sp.exp(-2 * ra * t_s), 1 + sp.exp(-2 * ra * t_s)],
        ]
    )
    exp_qb = sp.Rational(1, 2) * sp.Matrix(
        [
            [1 + sp.exp(-2 * rb * t_s), 1 - sp.exp(-2 * rb * t_s)],
            [1 - sp.exp(-2 * rb * t_s), 1 + sp.exp(-2 * rb * t_s)],
        ]
    )
    exp_ab_rhs = sp.kronecker_product(exp_qa, exp_qb)
    res_kron_ode = sp.expand(sp.diff(exp_ab_rhs, t_s) - (q_a_ext + q_b_ext) * exp_ab_rhs)
    res_kron_ic = sp.expand(exp_ab_rhs.subs(t_s, 0) - sp.eye(4))
    assert res_kron_ode == sp.zeros(4, 4)
    assert res_kron_ic == sp.zeros(4, 4)

    a0_s, a1_s, b0_s, b1_s = sp.symbols("a0 a1 b0 b1", real=True)
    res_chsh_poly = sp.simplify(
        sp.expand(((a0_s + a1_s) * b0_s + (a0_s - a1_s) * b1_s) ** 2 - 4).subs(
            {a0_s**2: 1, a1_s**2: 1, b0_s**2: 1, b1_s**2: 1}
        )
    )
    assert res_chsh_poly == 0

    # SymPy no-signaling check for DIAGNOSTIC_COMPARISON_MODEL 2-qubit unistochastic singlet
    th_a_s, th_b_s = sp.symbols("theta_A theta_B", real=True)
    ua_sym = sp.Matrix(
        [[sp.cos(th_a_s / 2), sp.sin(th_a_s / 2)], [-sp.sin(th_a_s / 2), sp.cos(th_a_s / 2)]]
    )
    ub_sym = sp.Matrix(
        [[sp.cos(th_b_s / 2), sp.sin(th_b_s / 2)], [-sp.sin(th_b_s / 2), sp.cos(th_b_s / 2)]]
    )
    res_ub_unitary = sp.simplify(ub_sym.T * ub_sym - i2_s)
    assert res_ub_unitary == sp.zeros(2, 2)
    psi_singlet_sym = sp.Matrix([0, 1, -1, 0]) / sp.sqrt(2)
    psi_rot_sym = sp.kronecker_product(ua_sym, ub_sym) * psi_singlet_sym
    p_a0_singlet = sp.trigsimp(sp.simplify(psi_rot_sym[0] ** 2 + psi_rot_sym[1] ** 2))
    res_singlet_ns = sp.simplify(sp.diff(p_a0_singlet, th_b_s))
    assert res_singlet_ns == 0
    assert sp.simplify(p_a0_singlet - sp.Rational(1, 2)) == 0

    # -------------------------------------------------------------------------
    # 2. 64-state two-wing coupled Vortoid bath (2_vis x 4_fast)_A x (2_vis x 4_fast)_B
    # -------------------------------------------------------------------------
    d16 = _build_fine_matrix_2party()
    pi_sum_wing = np.array(
        [[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    pi_sum_64_to_4 = np.kron(pi_sum_wing, pi_sum_wing)

    p0_64 = np.zeros(64, dtype=np.float64)
    for a_vis in (0, 1):
        for f in range(4):
            ia = 4 * a_vis + f
            ib = 4 * (1 - a_vis) + f
            p0_64[8 * ia + ib] = 1.0 / 8.0
    assert abs(float(np.sum(p0_64)) - 1.0) < 1e-15

    t_meas = 0.56
    i8 = np.eye(8, dtype=np.float64)

    tsirelson_angles = ((0.0, 0.5 * math.pi), (0.25 * math.pi, 0.75 * math.pi))
    wing_checks: Dict[str, Dict[str, float]] = {}
    for label, ang in (
        ("A0", tsirelson_angles[0][0]),
        ("A1", tsirelson_angles[0][1]),
        ("B0", tsirelson_angles[1][0]),
        ("B1", tsirelson_angles[1][1]),
    ):
        chk = _wing_marginal_indivisibility(ang, dt=t_meas)
        assert chk["ck_l1_induced"] > 0.05, f"Wing {label} CK L1 too small: {chk['ck_l1_induced']}"
        assert (
            chk["divider_min_entry"] < -0.02
        ), f"Wing {label} divider not negative: {chk['divider_min_entry']}"
        wing_checks[label] = chk

    def eval_64_chsh(
        a_angs: Tuple[float, float],
        b_angs: Tuple[float, float],
        q_cross_64: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        p_grid = np.zeros((2, 2, 2, 2), dtype=np.float64)
        for x, ta in enumerate(a_angs):
            qa = _build_wing_8_generator(ta)
            for y, tb in enumerate(b_angs):
                qb = _build_wing_8_generator(tb)
                if q_cross_64 is None:
                    p_fin = np.kron(expm(t_meas * qa), expm(t_meas * qb)) @ p0_64
                else:
                    q64 = np.kron(qa, i8) + np.kron(i8, qb) + q_cross_64
                    p_fin = expm(t_meas * q64) @ p0_64
                p4 = pi_sum_64_to_4 @ p_fin
                p_grid[x, y, :, :] = p4.reshape(2, 2)
        return _chsh_metrics_from_table(p_grid, d16, compute_lp=(q_cross_64 is None))

    qa0 = _build_wing_8_generator(tsirelson_angles[0][0])
    qb0 = _build_wing_8_generator(tsirelson_angles[1][0])
    u64_full = expm(t_meas * (np.kron(qa0, i8) + np.kron(i8, qb0)))
    u64_fact = np.kron(expm(t_meas * qa0), expm(t_meas * qb0))
    kron_64_err = float(np.max(np.abs(u64_full - u64_fact)))
    assert kron_64_err < 1e-14

    rng_ang = np.random.default_rng(20260471)
    angle_sets: List[Tuple[Tuple[float, float], Tuple[float, float]]] = [
        tsirelson_angles,
        ((0.0, math.pi), (0.0, math.pi)),
        ((0.0, 0.5 * math.pi), (0.0, 0.5 * math.pi)),
    ]
    for _ in range(20):
        a_pair = (float(rng_ang.uniform(0.0, 2.0 * math.pi)), float(rng_ang.uniform(0.0, 2.0 * math.pi)))
        b_pair = (float(rng_ang.uniform(0.0, 2.0 * math.pi)), float(rng_ang.uniform(0.0, 2.0 * math.pi)))
        angle_sets.append((a_pair, b_pair))

    max_s_local = 0.0
    max_sig_local = 0.0
    max_n_neg_local = 0.0
    tsirelson_local_res: Optional[Dict[str, Any]] = None
    for idx_ang, (a_pair, b_pair) in enumerate(angle_sets):
        res_m = eval_64_chsh(a_pair, b_pair, q_cross_64=None)
        if idx_ang == 0:
            tsirelson_local_res = res_m
        max_s_local = max(max_s_local, float(res_m["abs_S_CHSH_max"]))
        max_sig_local = max(max_sig_local, float(res_m["max_signaling_delta_P"]))
        assert res_m["N_minus_highs_lp"] is not None
        max_n_neg_local = max(max_n_neg_local, float(res_m["N_minus_highs_lp"]))
        assert res_m["abs_S_CHSH_max"] <= 2.0 + 1e-12
        assert res_m["max_signaling_delta_P"] <= 1e-15
        assert res_m["N_minus_highs_lp"] <= 1e-12

    # -------------------------------------------------------------------------
    # 3. Cross-wing fast-bath coupling triggers macroscopic FTL signaling (NG-IV.55)
    # -------------------------------------------------------------------------
    q_cross = _build_cross_wing_coupling_64(g_cross=6.0)
    assert float(np.max(np.abs(q_cross.sum(axis=0)))) < 1e-14
    ftl_res = eval_64_chsh((0.0, 0.5 * math.pi), (0.0, math.pi), q_cross_64=q_cross)
    assert ftl_res["sig_A_from_B"] > 0.10, f"FTL signaling too small: {ftl_res['sig_A_from_B']}"

    # -------------------------------------------------------------------------
    # 4. DIAGNOSTIC_COMPARISON_MODEL: Barandes 2-qubit unistochastic singlet
    # -------------------------------------------------------------------------
    s2 = 1.0 / math.sqrt(2.0)
    u_ent = np.array(
        [
            [0.0, s2, 0.0, s2],
            [s2, 0.0, s2, 0.0],
            [-s2, 0.0, s2, 0.0],
            [0.0, s2, 0.0, -s2],
        ],
        dtype=np.complex128,
    )
    assert float(np.max(np.abs(u_ent.conj().T @ u_ent - np.eye(4)))) < 1e-15

    def u_rot_y(theta: float) -> np.ndarray:
        c = math.cos(0.5 * theta)
        s = math.sin(0.5 * theta)
        return np.array([[c, s], [-s, c]], dtype=np.complex128)

    p_uni_grid = np.zeros((2, 2, 2, 2), dtype=np.float64)
    bistoch_errs: List[float] = []
    for x, ta in enumerate(tsirelson_angles[0]):
        ua = u_rot_y(ta)
        for y, tb in enumerate(tsirelson_angles[1]):
            ub = u_rot_y(tb)
            u_tot = np.kron(ua, ub) @ u_ent
            gamma_4 = np.abs(u_tot) ** 2
            bistoch_errs.append(float(np.max(np.abs(gamma_4.sum(axis=0) - 1.0))))
            bistoch_errs.append(float(np.max(np.abs(gamma_4.sum(axis=1) - 1.0))))
            p_uni_grid[x, y, :, :] = gamma_4[:, 0].reshape(2, 2)

    uni_res = _chsh_metrics_from_table(p_uni_grid, d16)
    s_tsirelson_exact = 2.0 * math.sqrt(2.0)
    n_neg_exact = 0.5 * (math.sqrt(2.0) - 1.0)
    s_uni_err = abs(float(uni_res["abs_S_CHSH_max"]) - s_tsirelson_exact)
    assert uni_res["N_minus_highs_lp"] is not None
    n_neg_uni_err = abs(float(uni_res["N_minus_highs_lp"]) - n_neg_exact)

    assert max(bistoch_errs) < 1e-15
    assert s_uni_err < 1e-14
    assert uni_res["max_signaling_delta_P"] <= 1e-15
    assert n_neg_uni_err < 1e-13

    return {
        "model_role": "NOGO_THEOREM",
        "classification": "NOGO_THEOREM",
        "nogo_ids": ["NG-IV.71", "NG-IV.55"],
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "sympy_bell_factorization_proof": {
            "marginal_factorization_residuals_all_zero": True,
            "kronecker_commutator_residual": 0,
            "kronecker_semigroup_exp_residual": 0,
            "chsh_binary_vertex_residual": 0,
        },
        "classical_64state_indivisible_bath": {
            "model_role": "NOGO_THEOREM",
            "state_space_dim": 64,
            "structure": "(2_vis x 4_fast)_A x (2_vis x 4_fast)_B",
            "t_measurement": t_meas,
            "kronecker_64_expm_err": kron_64_err,
            "local_wing_indivisibility": wing_checks,
            "num_angle_configs_tested": len(angle_sets),
            "tsirelson_angles_result": tsirelson_local_res,
            "max_abs_S_CHSH_across_all_angles": max_s_local,
            "max_signaling_delta_P_across_all_angles": max_sig_local,
            "max_N_minus_highs_lp_across_all_angles": max_n_neg_local,
        },
        "cross_wing_fast_bath_coupling_nogo_NG_IV_55": {
            "model_role": "NOGO_THEOREM",
            "g_cross": 6.0,
            "delta_P_A_ftl_signaling": ftl_res["sig_A_from_B"],
            "delta_P_B_ftl_signaling": ftl_res["sig_B_from_A"],
            "abs_S_CHSH_max": ftl_res["abs_S_CHSH_max"],
            "macroscopic_ftl_signaling_triggered": bool(ftl_res["sig_A_from_B"] > 0.10),
        },
        "barandes_2qubit_unistochastic_singlet_contrast": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "sympy_singlet_UB_unitarity_residual": 0,
            "sympy_singlet_no_signaling_dP_dthetaB_residual": 0,
            "max_bistochastic_err": max(bistoch_errs),
            "abs_S_CHSH": uni_res["abs_S_CHSH_max"],
            "err_vs_2sqrt2": s_uni_err,
            "max_signaling_delta_P": uni_res["max_signaling_delta_P"],
            "N_minus_highs_lp": uni_res["N_minus_highs_lp"],
            "N_minus_exact": n_neg_exact,
            "N_minus_err": n_neg_uni_err,
        },
    }


def run_part_b_barandes_indivisible_stochastic() -> Dict[str, Any]:
    """Run all three Barandes Indivisible Stochastic audits (Parts B1, B2, B3)."""
    t0 = time.perf_counter()
    b1, gv_sys = run_part_b1_gv_mori_zwanzig_indivisibility()
    b2 = run_part_b2_perron_frobenius_and_jarlskog_nogo(gv_sys=gv_sys)
    b3 = run_part_b3_spacelike_bell_factorization_and_singlet()
    return {
        "passed_all_assertions": True,
        "nogo_ids": ["NG-IV.71", "NG-IV.55"],
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "part_b1_native_mori_zwanzig_indivisibility": b1,
        "part_b2_perron_frobenius_jarlskog_nogo": b2,
        "part_b3_spacelike_bell_factorization_and_singlet": b3,
    }


# =============================================================================
# OPERATOR BANK CROSS-CHECK (ALL 4 ROUND 26 OPERATORS & EXACT INVARIANTS)
# =============================================================================


def run_operator_bank_round26_crosscheck() -> Dict[str, Any]:
    """Cross-check all four Round 26 `operator_bank` registrations:
      - `QM.ADLER_MILLARD_GV_12`
      - `QM.BARANDES_TVOR_UNISTOCHASTIC_14` (`DIAGNOSTIC_COMPARISON_MODEL`)
      - `INV.ADLER_SU3_DIRECT_OVER_TENSOR_LIE_1_5`
      - `INV.JARLSKOG_UNISTOCHASTIC_MAX_1_27`
    """
    t0 = time.perf_counter()
    bank = operator_bank.get_default_bank()
    inv_map = {inv.inv_id: inv for inv in operator_bank.EXACT_INVARIANT_REGISTRY}
    gv_bundle = operator_bank._gv_kronecker_bundle()
    L_K = gv_bundle["L_chiral"].astype(complex)
    P_twin_sym = gv_bundle["P_twin_sym"].astype(complex)
    su2_gens = operator_bank.gv_su2_bip_generators()

    expected_dag_node = "L6.2.10_ADLER_TRACE_DYNAMICS_AND_BARANDES_INDIVISIBLE_STOCHASTIC_AUDIT"

    # 1. QM.ADLER_MILLARD_GV_12
    spec_adler = bank.get("QM.ADLER_MILLARD_GV_12")
    assert spec_adler.hilbert_dim == 12
    assert spec_adler.sector == "L6_Quantum_QED"
    assert spec_adler.dag_node == expected_dag_node

    adler_sweep: List[Dict[str, Any]] = []
    for alpha, beta in ((0.73, -0.41), (0.35, 0.62), (-1.10, 0.85)):
        m_spec = spec_adler.eval_fn(alpha=alpha, beta=beta)
        m_fn = operator_bank.adler_millard_gv_commutator_12(alpha=alpha, beta=beta)
        diff_err = float(np.linalg.norm(m_spec - m_fn, ord="fro"))
        herm_err = float(np.linalg.norm(m_spec - m_spec.conj().T, ord="fro"))
        tr_abs = float(abs(np.trace(m_spec)))
        twin_err = float(np.linalg.norm(P_twin_sym @ m_spec, ord="fro"))
        lk_err = float(np.linalg.norm(_comm(m_spec, L_K), ord="fro"))
        su2_err = max(float(np.linalg.norm(_comm(m_spec, sb), ord="fro")) for sb in su2_gens)
        frob = float(np.linalg.norm(m_spec, ord="fro"))

        assert diff_err < 1e-15
        assert frob > 0.1
        assert herm_err < 1e-14
        assert tr_abs < 1e-14
        assert twin_err < 1e-14
        assert lk_err < 1e-14
        assert su2_err < 1e-14
        adler_sweep.append(
            {
                "alpha": alpha,
                "beta": beta,
                "frob_norm": frob,
                "spec_vs_fn_err": diff_err,
                "hermiticity_err": herm_err,
                "abs_trace": tr_abs,
                "P_plus_twin_annihilation_err": twin_err,
                "commutator_L_K_err": lk_err,
                "commutator_SU2_bip_max_err": su2_err,
            }
        )

    # 2. QM.BARANDES_TVOR_UNISTOCHASTIC_14 (DIAGNOSTIC_COMPARISON_MODEL)
    spec_barandes = bank.get("QM.BARANDES_TVOR_UNISTOCHASTIC_14")
    assert spec_barandes.hilbert_dim == 14
    assert spec_barandes.sector == "L6_Quantum_QED"
    assert spec_barandes.dag_node == expected_dag_node

    barandes_sweep: List[Dict[str, Any]] = []
    for k3, t_step, r1 in (
        ((0.31, -0.57, 0.89), 0.65, 2.0),
        ((0.42, 0.25, -0.71), 0.50, 2.0),
    ):
        g_spec = spec_barandes.eval_fn(k3=k3, t_step=t_step, r1=r1)
        g_fn = operator_bank.barandes_tvor_unistochastic_14(k3=k3, t_step=t_step, r1=r1)
        diff_err = float(np.max(np.abs(g_spec - g_fn)))
        imag_err = float(np.max(np.abs(np.imag(g_spec))))
        g_real = np.real(g_spec)
        row_err = float(np.max(np.abs(g_real.sum(axis=1) - 1.0)))
        col_err = float(np.max(np.abs(g_real.sum(axis=0) - 1.0)))
        min_entry = float(np.min(g_real))
        perron_err = float(abs(np.max(np.abs(np.linalg.eigvals(g_real))) - 1.0))
        g_2t = np.real(operator_bank.barandes_tvor_unistochastic_14(k3=k3, t_step=2.0 * t_step, r1=r1))
        ck_fro = float(np.linalg.norm(g_2t - g_real @ g_real, ord="fro"))

        assert diff_err < 1e-15
        assert imag_err < 1e-15
        assert row_err < 1e-14
        assert col_err < 1e-14
        assert min_entry >= -1e-15
        assert perron_err < 1e-14
        assert ck_fro > 1e-3
        barandes_sweep.append(
            {
                "k3": list(k3),
                "t_step": t_step,
                "r1": r1,
                "spec_vs_fn_err": diff_err,
                "max_imag_err": imag_err,
                "row_sum_err": row_err,
                "col_sum_err": col_err,
                "min_entry": min_entry,
                "perron_eig_err": perron_err,
                "ck_indivisibility_fro": ck_fro,
            }
        )

    # 3. INV.ADLER_SU3_DIRECT_OVER_TENSOR_LIE_1_5
    inv_adler = inv_map["INV.ADLER_SU3_DIRECT_OVER_TENSOR_LIE_1_5"]
    adler_ratio_exact = sp.Rational(2 * (3**2 - 1), (3**2) ** 2 - 1)
    assert inv_adler.exact_expr == "1/5"
    assert inv_adler.dag_node == expected_dag_node
    assert sp.simplify(adler_ratio_exact - sp.Rational(1, 5)) == 0
    adler_inv_err = abs(inv_adler.float_val - float(adler_ratio_exact))
    assert adler_inv_err < 1e-16

    # 4. INV.JARLSKOG_UNISTOCHASTIC_MAX_1_27
    inv_jarlskog = inv_map["INV.JARLSKOG_UNISTOCHASTIC_MAX_1_27"]
    x_u = sp.Rational(1, 3)
    jarlskog_max_exact = sp.simplify(2 * (3 * x_u**4) - 3 * x_u**4)
    assert inv_jarlskog.exact_expr == "1/27"
    assert inv_jarlskog.dag_node == expected_dag_node
    assert sp.simplify(jarlskog_max_exact - sp.Rational(1, 27)) == 0
    jarlskog_inv_err = abs(inv_jarlskog.float_val - float(jarlskog_max_exact))
    assert jarlskog_inv_err < 1e-16

    return {
        "passed_all_assertions": True,
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "QM.ADLER_MILLARD_GV_12": {
            "model_role": "EXACT_TRACE_ALGEBRA",
            "op_id": spec_adler.op_id,
            "dag_node": spec_adler.dag_node,
            "hilbert_dim": spec_adler.hilbert_dim,
            "sector": spec_adler.sector,
            "parameter_sweep": adler_sweep,
        },
        "QM.BARANDES_TVOR_UNISTOCHASTIC_14": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "op_id": spec_barandes.op_id,
            "dag_node": spec_barandes.dag_node,
            "hilbert_dim": spec_barandes.hilbert_dim,
            "sector": spec_barandes.sector,
            "parameter_sweep": barandes_sweep,
        },
        "INV.ADLER_SU3_DIRECT_OVER_TENSOR_LIE_1_5": {
            "model_role": "EXACT_LIE_ALGEBRA_INVARIANT",
            "inv_id": inv_adler.inv_id,
            "dag_node": inv_adler.dag_node,
            "exact_expr": inv_adler.exact_expr,
            "float_val": inv_adler.float_val,
            "sympy_exact_residual": 0,
            "float_match_err": adler_inv_err,
        },
        "INV.JARLSKOG_UNISTOCHASTIC_MAX_1_27": {
            "model_role": "EXACT_ALGEBRAIC_INVARIANT",
            "inv_id": inv_jarlskog.inv_id,
            "dag_node": inv_jarlskog.dag_node,
            "exact_expr": inv_jarlskog.exact_expr,
            "float_val": inv_jarlskog.float_val,
            "sympy_exact_residual": 0,
            "float_match_err": jarlskog_inv_err,
        },
    }


# =============================================================================
# MASTER CONSOLIDATED SUITE ENTRYPOINT
# =============================================================================


def run_adler_trace_dynamics_and_barandes_indivisible_stochastic_suite() -> Dict[str, Any]:
    """Run the complete consolidated Round 26 solver suite and return a 100%
    JSON-serializable summary dict (`passed_all_assertions: True`).
    """
    t_total0 = time.perf_counter()

    part_a = run_part_a_adler_trace_dynamics()
    part_b = run_part_b_barandes_indivisible_stochastic()
    op_bank = run_operator_bank_round26_crosscheck()

    total_s = time.perf_counter() - t_total0
    result: Dict[str, Any] = {
        "suite_name": "adler_trace_dynamics_and_barandes_indivisible_stochastic_closures",
        "passed_all_assertions": True,
        "nogo_ids_closed": ["NG-IV.70", "NG-IV.71"],
        "timings_seconds": {
            "total_s": round(total_s, 4),
            "per_section_s": {
                "part_a_adler_trace_dynamics": part_a["elapsed_s"],
                "part_b_barandes_indivisible_stochastic": part_b["elapsed_s"],
                "operator_bank_crosscheck": op_bank["elapsed_s"],
            },
        },
        "part_a_adler_trace_dynamics": part_a,
        "part_b_barandes_indivisible_stochastic": part_b,
        "operator_bank_crosscheck": op_bank,
    }
    return result


if __name__ == "__main__":
    _bootstrap_dummy_pft5_package()
    summary = run_adler_trace_dynamics_and_barandes_indivisible_stochastic_suite()
    payload = json.dumps(summary, indent=2, allow_nan=False)
    print(payload)
    assert summary["passed_all_assertions"] is True
    raise SystemExit(0)
