#!/usr/bin/env python3
r"""Round 23 Production Solver Module
(`_round23_plenum_j_lock_gauge_bksf_dh_and_lie_poisson_gvh.py`)
===============================================================
Standalone, zero-exploratory-import production module distilling the verified
Round 23 Bell-foundations, gauge-invariant BKSF Deutsch-Hayden, and classical
Lie-Poisson / Groenewold-van Hove theorems, exact F_2 topological verifications,
3-grid numerical convergence audits, and quantum diagnostic comparisons:

  SECTION 1 (`section1_shared_plenum_j_lock_and_renou_superselection`):
    - Part A1 (`classification: NOGO_THEOREM`, `NG-IV.64` Real-Space
      Conjugation-Symmetry No-Go for Independent Real Sources):
        * Exact SymPy `0`-residual proofs: `J_4^2 + I_4 = 0`,
          `charpoly(J_4) = (lam^2 + 1)^2` (zero real eigenvalues),
          `C_4 J_4 C_4 = -J_4`, universal `Tr(J * rho) === 0` for every real
          symmetric `rho` and real skew `J`, single-source `K_{12} = J_4 (x)_R J_4`
          aligned subspace `V_{lock,1} = ker(J_A - J_{B1})` (`dim = 8 ~ C^4`)
          hitting `T = 6*sqrt(2)`, two strictly independent real sources
          `rho_1 (x)_R rho_2` locked to exact 50/50 split between aligned
          (`J_1 = J_2`) and anti-aligned (`J_1 = -J_2`) sectors across arbitrary
          classical shared background ensembles (`20` randomized ensembles +
          global `O(4)` rotated `J_4`) and global real Clebsch clocks
          `U(t) = exp(Omega_0 t sum J_i)` (`max |w_al - 1/2| < 1e-14`, canonical
          doubled `T = 4*sqrt(2)`).
        * Cross-checks `operator_bank.vpft_symplectic_su2_real_4` and
          `operator_bank.plenum_j_ferromag_lock_16`.
    - Part A2 (`classification: DIAGNOSTIC_COMPARISON_MODEL`):
        * Purely real symmetric `256x256` inter-site `J`-ferromagnetic alignment
          Hamiltonian `H_lock = (Lambda_J/2) sum_{i<j}(I + J_i J_j)`
          (`spec {0^32, 3*Lambda_J^128, 4*Lambda_J^96}`) and 4-cycle ring
          variant `H_ring` (`spec {0^32, 2*Lambda_J^192, 4*Lambda_J^32}`).
        * Exact 32D real superselection quotient `V_lock === C^{16}`, exact
          analytic Boltzmann curve `T(x) = 4*sqrt(2) + 2*sqrt(2)*tanh(4x)`
          (`<= 1e-13`), critical threshold `(beta_pl * Lambda_J)_crit = 0.2209890589`
          crossing Renou's `7.6605` ceiling, convergence to `6*sqrt(2)` (`< 1e-13`)
          with exact zero signaling (`< 1e-14`), and explicit 1-ebit
          (`S(rho_1) = 1.0`, `I_flag = 1.0 bit`, vector Schmidt rank `1 -> 2`)
          non-factorizability disclosure.

  SECTION 2 (`section2_gauge_invariant_wf1_tkel_and_bicrystal_bksf_dh`):
    - Part B1 (`classification: EXACT_ALGEBRAIC_TOPOLOGY`):
        * Exact symplectic `F_2` BKSF algebra on full 24-edge `T_Kel(1)`
          (`V=12, E=24, F=14, C=2`), cross-checked against
          `operator_bank.tkel_bulk_z2_cycle_projector_24`: `0` CAR violations,
          `0/168` `[B_v, W_f]`, `0/336` `[A_e, W_f]`, `0/196` `[W_f, W_{f'}]`,
          `2/2` 3-cell Bianchi `+I`, `11` logical modes (`dim = 2,048`), plus
          explicit contrast showing bare `X_e` violates `3..7/14` plaquettes on
          `21/24` edges (and bare `Z_e` violates `3/14` on `24/24` edges).
    - Part B2 (`classification: DIAGNOSTIC_COMPARISON_MODEL`):
        * Strictly gauge-invariant (`W_f = +1` for all `14/14` faces & `3/3`
          `H_1(T^3)` loops, `0/84` & `0/18` violations) antipodal disjoint-dimer
          generators `Z^phys = B_u, X^phys = A_e` (`wt <= 7`) on exact
          `2,048`-dim `H_phys` (`W_f = +1` eig err `0.0`, `4D` & `2048D` strict
          DH descriptor locality `< 1e-14`, zero signaling `< 1e-14`,
          recombination `|S_CHSH| = 2*sqrt(2)` `< 1e-14`, cross-checked against
          `operator_bank.tkel_antipodal_dh_chsh_4`).
    - Part B3 (`EXACT_ALGEBRAIC_TOPOLOGY` + `DIAGNOSTIC_COMPARISON_MODEL`):
        * Exact survival across BOTH (a) canonical 7-face pentagonal-prism seam
          cell (`V=10, E=15, F=7`, `operator_bank.seam_pentagonal_prism_cycle_projector_15`,
          `512D` `H_phys`, `0/42` face violations) AND (b) genuine 218-edge
          (`N_c = 16, theta = 0.65 rad`, `68.8%` irregular 14-to-19-face seam
          polyhedra with 3-to-9-gon faces) 3D periodic rotated BCC Voronoi
          bicrystal (`0` CAR violations, `0/40,875` `[B_v/A_e, W_f]`, `16/16`
          3-cell Bianchi `+I`, pure-grain cross-seam dimers `0/750` face
          violations, `0/9` cross-wing commutators, strict DH locality `< 1e-14`,
          `|S_CHSH| = 2*sqrt(2)` `< 1e-14`).

  SECTION 3 (`section3_fluid_lie_poisson_disturbance_and_groenewold_vanhove`):
    - Part C1 (`classification: NOGO_THEOREM`, `NG-IV.65a` Classical Fluid
      Lie-Poisson vs. Bell Ceiling):
        * SymPy `0`-res `so(3)*` Lie-Poisson bracket (cross-checked against
          `operator_bank.so3_lie_poisson_adjoint_3` `< 1e-14`) & 3D Euler
          `sdiff(T^3)` Fourier vorticity bracket + Jacobi (`0` res), contrasted
          with 16-vertex HiGHS LP (`max |S| = 2.0`, `N_- = 0.0`) & vectorized
          20k-shot antiparallel Euler-rotor MC (`|S| <= 2.0`).
    - Part C2 (`classification: NOGO_THEOREM`, `NG-IV.65b` Finite-`d_K`
      Classical Measurement-Disturbance Temporal-vs-Spacelike Dichotomy):
        * SymPy `0`-res `S^2`-preserving cavity ODE & spacelike trace-out;
          3-grid RK4 convergence (`N_steps in {40, 80, 160}`, `p ~ 4.0`,
          `||L|-1| < 1e-13`); vectorized contiguous-1D RK4 MC driving single-wing
          temporal Leggett-Garg to `K_3 = +3.0000 >> 1.0` while spacelike
          two-wing Bell stays locked at `|S_Bell| <= 2.000000` (`N_- = 0.0`,
          signaling `< 1e-14`) across `kappa_kick in {0.0, 0.5, 1.5, 4.0}`.
    - Part C3 (`NG-IV.65c` Groenewold-van Hove `-3 hbar^2` Star-Bracket
      Unification [`NOGO_THEOREM`] + `S^2` SW Star-Product Unlock
      [`DIAGNOSTIC_COMPARISON_MODEL`]):
        * SymPy `0`-res degree `<= 2` exact match, degree-3 Groenewold-van Hove
          anomaly `[q^3, p^3]_M - 3[q^2 p, q p^2]_M === -3 hbar^2` unified with
          `NG-IV.62a`'s `+(lam/4) hbar^2 q_cl q_r^3`, and `S^2`
          Stratonovich-Weyl star-product unlock (`operator_bank.werner_stratonovich_weyl_4`,
          `N_-^SW(1) = 1/3`, 36-pt octahedral 3-design `<B_CHSH>_SW = 2*sqrt(2)`
          `< 1e-14`, `<B *_2 B>_SW = 8` `< 1e-13`).

Imports ONLY stdlib, numpy, scipy, sympy, and `from . import operator_bank`.
"""

from __future__ import annotations

from collections import Counter, deque
import itertools
from itertools import permutations
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, linprog
from scipy.spatial import Delaunay
import sympy as sp

from . import operator_bank


# =============================================================================
# SHARED CONSTANTS
# =============================================================================

MASTER_SEED = 20261203

# Renou et al. (2021, Nature 600, 625) Bell-outcome sign table for
# (A_1, A_2, A_3) <-> (Z, X, Y) across b in {00, 01, 10, 11}:
RENOU_LABELS = ("00", "01", "10", "11")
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
    (0, 1, +1.0, +1.0, 0),  # C_1 = (Z + X)/sqrt(2)
    (0, 1, +1.0, -1.0, 1),  # C_2 = (Z - X)/sqrt(2)
    (0, 2, +1.0, +1.0, 2),  # C_3 = (Z + Y)/sqrt(2)
    (0, 2, +1.0, -1.0, 3),  # C_4 = (Z - Y)/sqrt(2)
    (1, 2, +1.0, +1.0, 4),  # C_5 = (X + Y)/sqrt(2)
    (1, 2, +1.0, -1.0, 5),  # C_6 = (X - Y)/sqrt(2)
)
RENOU_REAL_NPA_BOUND = 7.6605
BETA_LAMBDA_SWEEP = (0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)

CHSH_ANGLES = {
    "alpha0": 0.0,
    "alpha1": 0.5 * math.pi,
    "beta0": 0.25 * math.pi,
    "beta1": -0.25 * math.pi,
}
CHSH_SETTINGS = [(0, 0), (0, 1), (1, 0), (1, 1)]
CHSH_SIGNS = (1.0, 1.0, 1.0, -1.0)


# =============================================================================
# SECTION 1 — SHARED PLENUM J-LOCK, NG-IV.64 CONJUGATION-SYMMETRY NO-GO,
#             AND 32D QUOTIENT SUPERSELECTION SECTOR V_lock === C^{16}
# =============================================================================


def _kron_all(mats: Sequence[np.ndarray]) -> np.ndarray:
    """Iterative Kronecker product of a non-empty sequence of 2D arrays."""
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _comm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b - b @ a


def _binary_entropy_bits(p: float) -> float:
    """Shannon binary entropy H_2(p) in bits with safe 0 log 0 = 0 handling."""
    p_c = min(max(float(p), 0.0), 1.0)
    h = 0.0
    if p_c > 1e-15:
        h -= p_c * math.log2(p_c)
    if (1.0 - p_c) > 1e-15:
        h -= (1.0 - p_c) * math.log2(1.0 - p_c)
    return h


def _vn_entropy_bits(eigs: np.ndarray) -> float:
    """Von Neumann entropy -sum lam log2(lam) in bits from real eigenvalues."""
    pos = eigs[eigs > 1e-14]
    val = float(-np.sum(pos * np.log2(pos)))
    return 0.0 if abs(val) < 1e-15 else val


def _site_lift_256(op4: np.ndarray, site_idx: int) -> np.ndarray:
    """Lift a 4x4 real operator on site_idx in {0:A, 1:B1, 2:B2, 3:C} to R^{256}."""
    i4 = np.eye(4, dtype=float)
    factors = [op4 if k == site_idx else i4 for k in range(4)]
    return _kron_all(factors)


def _reorder_ri_q_to_site_basis_16(m_ri: np.ndarray, m_q: np.ndarray) -> np.ndarray:
    """Map (RI_1 x RI_2) (x) (Q_1 x Q_2) operator into (RI_1 x Q_1) (x) (RI_2 x Q_2) = R^{16}."""
    full = np.kron(m_ri, m_q).reshape(2, 2, 2, 2, 2, 2, 2, 2)
    perm = np.transpose(full, (0, 2, 1, 3, 4, 6, 5, 7))
    return perm.reshape(16, 16)


def _reorder_ri_q_vec_16(v_ri: np.ndarray, v_q: np.ndarray) -> np.ndarray:
    """Map (RI_1 x RI_2) (x) (Q_1 x Q_2) vector into (RI_1 x Q_1) (x) (RI_2 x Q_2) = R^{16}."""
    full = np.kron(v_ri, v_q).reshape(2, 2, 2, 2)
    return np.transpose(full, (0, 2, 1, 3)).reshape(16)


def _reorder_ri_q_vec_256(v_ri: np.ndarray, v_q: np.ndarray) -> np.ndarray:
    """Map (RI_A x RI_B1 x RI_B2 x RI_C) (x) (Q_A x Q_B1 x Q_B2 x Q_C) vector into
    (RI_A x Q_A) (x) (RI_B1 x Q_B1) (x) (RI_B2 x Q_B2) (x) (RI_C x Q_C) = R^{256}.
    """
    full = np.kron(v_ri, v_q).reshape(2, 2, 2, 2, 2, 2, 2, 2)
    return np.transpose(full, (0, 4, 1, 5, 2, 6, 3, 7)).reshape(256)


def _random_real_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-distributed random real orthogonal matrix in O(n) via QR decomposition."""
    z = rng.standard_normal((n, n))
    q, r = np.linalg.qr(z)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[np.newaxis, :]


def _build_canonical_real_primitives() -> Dict[str, Any]:
    """Build purely real canonical symplectic operators anchored to
    `operator_bank.vpft_symplectic_su2_real_4` and `operator_bank.plenum_j_ferromag_lock_16`.
    """
    i2 = np.eye(2, dtype=float)
    j2 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)
    c2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=float)

    J4 = np.kron(j2, i2)  # [[0, -I_2], [I_2, 0]], J4^2 = -I_4, J4^T = -J4
    C4 = np.kron(c2, i2)  # [[I_2, 0], [0, -I_2]], C4 J4 C4 = -J4

    # Cross-check exact match with operator_bank.vpft_symplectic_su2_real_4
    bank_sz = operator_bank.vpft_symplectic_su2_real_4(phi_hopf=0.0, theta_tilt=0.0)
    bank_sx = operator_bank.vpft_symplectic_su2_real_4(phi_hopf=0.0, theta_tilt=0.5 * math.pi)
    bank_sy = operator_bank.vpft_symplectic_su2_real_4(phi_hopf=0.5 * math.pi, theta_tilt=0.5 * math.pi)
    max_su2_bank_imag = max(
        float(np.max(np.abs(np.imag(m)))) for m in (bank_sz, bank_sx, bank_sy)
    )
    assert max_su2_bank_imag == 0.0

    r_sz = np.real(bank_sz).astype(float)
    r_sx = np.real(bank_sx).astype(float)
    r_sy = np.real(bank_sy).astype(float)

    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=float)
    by = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)
    assert float(np.linalg.norm(r_sx - np.kron(i2, sx))) < 1e-15
    assert float(np.linalg.norm(r_sz - np.kron(i2, sz))) < 1e-15
    assert float(np.linalg.norm(r_sy - np.kron(j2, by))) < 1e-15

    assert float(np.linalg.norm(J4 @ J4 + np.eye(4))) == 0.0
    assert float(np.linalg.norm(J4 + J4.T)) == 0.0
    assert float(np.linalg.norm(C4 @ J4 @ C4 + J4)) == 0.0
    su2_err = max(
        float(np.linalg.norm(_comm(a, b) - 2.0 * (J4 @ c)))
        for a, b, c in ((r_sx, r_sy, r_sz), (r_sy, r_sz, r_sx), (r_sz, r_sx, r_sy))
    )
    j_comm_err = max(float(np.linalg.norm(_comm(s, J4))) for s in (r_sx, r_sy, r_sz))
    assert su2_err < 1e-15
    assert j_comm_err < 1e-15

    A4 = [r_sz, r_sx, r_sy]
    C4_ops = [
        (r_sz + r_sx) / math.sqrt(2.0),
        (r_sz - r_sx) / math.sqrt(2.0),
        (r_sz + r_sy) / math.sqrt(2.0),
        (r_sz - r_sy) / math.sqrt(2.0),
        (r_sx + r_sy) / math.sqrt(2.0),
        (r_sx - r_sy) / math.sqrt(2.0),
    ]
    charlie_angles = (
        (0.0, 0.25 * math.pi),
        (math.pi, 0.25 * math.pi),
        (0.5 * math.pi, 0.25 * math.pi),
        (-0.5 * math.pi, 0.25 * math.pi),
        (0.25 * math.pi, 0.5 * math.pi),
        (-0.25 * math.pi, 0.5 * math.pi),
    )
    charlie_bank_err = max(
        float(
            np.linalg.norm(
                C4_ops[k]
                - np.real(operator_bank.vpft_symplectic_su2_real_4(phi_hopf=ph, theta_tilt=th))
            )
        )
        for k, (ph, th) in enumerate(charlie_angles)
    )
    assert charlie_bank_err < 1e-14

    bell_q = [
        np.array([1.0, 0.0, 0.0, 1.0], dtype=float) / math.sqrt(2.0),
        np.array([1.0, 0.0, 0.0, -1.0], dtype=float) / math.sqrt(2.0),
        np.array([0.0, 1.0, 1.0, 0.0], dtype=float) / math.sqrt(2.0),
        np.array([0.0, 1.0, -1.0, 0.0], dtype=float) / math.sqrt(2.0),
    ]
    Pi_B16 = [
        _reorder_ri_q_to_site_basis_16(np.eye(4, dtype=float), np.outer(v, v))
        for v in bell_q
    ]
    assert float(np.linalg.norm(sum(Pi_B16) - np.eye(16, dtype=float))) < 1e-14
    for b in range(4):
        assert float(np.linalg.norm(Pi_B16[b] @ Pi_B16[b] - Pi_B16[b])) < 1e-14
        assert float(np.linalg.norm(Pi_B16[b] - Pi_B16[b].T)) < 1e-15

    f_R = np.array([1.0, 0.0, 0.0, -1.0], dtype=float) / math.sqrt(2.0)
    f_I = np.array([0.0, 1.0, 1.0, 0.0], dtype=float) / math.sqrt(2.0)
    psi_src1 = _reorder_ri_q_vec_16(f_R, bell_q[0])
    rho_src1 = np.outer(psi_src1, psi_src1)

    # Cross-check operator_bank.plenum_j_ferromag_lock_16 against K_12 = J_4 (x)_R J_4
    K12 = np.kron(J4, J4)
    h16_local = 0.5 * (np.eye(16, dtype=float) + K12)
    h16_bank_1 = operator_bank.plenum_j_ferromag_lock_16(lambda_j=1.0)
    h16_bank_25 = operator_bank.plenum_j_ferromag_lock_16(lambda_j=2.5)
    h16_bank_imag = max(
        float(np.max(np.abs(np.imag(h16_bank_1)))),
        float(np.max(np.abs(np.imag(h16_bank_25)))),
    )
    h16_bank_err = max(
        float(np.linalg.norm(np.real(h16_bank_1) - h16_local)),
        float(np.linalg.norm(np.real(h16_bank_25) - 2.5 * h16_local)),
    )
    h16_bank_eigs = np.linalg.eigvalsh(np.real(h16_bank_1))
    h16_bank_n0 = int(np.sum(np.isclose(h16_bank_eigs, 0.0, atol=1e-12)))
    h16_bank_n1 = int(np.sum(np.isclose(h16_bank_eigs, 1.0, atol=1e-12)))
    h16_bank_gs_err = float(np.linalg.norm(np.real(h16_bank_1) @ psi_src1))
    assert h16_bank_imag == 0.0
    assert h16_bank_err < 1e-15
    assert h16_bank_n0 == 8 and h16_bank_n1 == 8
    assert h16_bank_gs_err < 1e-14

    J_sites = [_site_lift_256(J4, k) for k in range(4)]

    B_renou_256 = np.zeros((256, 256), dtype=float)
    for b in range(4):
        for i, j, w1, w2, z in RENOU_PAIRS:
            OpA = w1 * RENOU_SIGNS[b, i] * A4[i] + w2 * RENOU_SIGNS[b, j] * A4[j]
            B_renou_256 += _kron_all([OpA, Pi_B16[b], C4_ops[z]])
    B_renou_256 = 0.5 * (B_renou_256 + B_renou_256.T)

    return {
        "J4": J4,
        "C4": C4,
        "A4": A4,
        "C4_ops": C4_ops,
        "Pi_B16": Pi_B16,
        "f_R": f_R,
        "f_I": f_I,
        "bell_q": bell_q,
        "psi_src1": psi_src1,
        "rho_src1": rho_src1,
        "J_sites": J_sites,
        "B_renou_256": B_renou_256,
        "su2_err": su2_err,
        "j_comm_err": j_comm_err,
        "charlie_bank_err": charlie_bank_err,
        "su2_bank_max_imag": max_su2_bank_imag,
        "ferromag_bank_max_imag": h16_bank_imag,
        "ferromag_bank_match_err": h16_bank_err,
        "ferromag_bank_dim0": h16_bank_n0,
        "ferromag_bank_dim1": h16_bank_n1,
        "ferromag_bank_gs_err": h16_bank_gs_err,
    }


def _sympy_part_a1_proofs() -> Dict[str, Any]:
    """Exact SymPy proofs (0 residuals) for NG-IV.64 Part A1."""
    from sympy.physics.quantum import TensorProduct

    lam, theta = sp.symbols("lam theta", real=True)
    I2_s = sp.eye(2)
    Z2_s = sp.zeros(2)
    J4_s = sp.Matrix([[Z2_s, -I2_s], [I2_s, Z2_s]])
    C4_s = sp.Matrix([[I2_s, Z2_s], [Z2_s, -I2_s]])

    j4_sq_res = int(sum(abs(x) for x in (J4_s * J4_s + sp.eye(4))))
    charpoly_expr = sp.factor(J4_s.charpoly().as_expr(lam))
    charpoly_res = sp.expand(charpoly_expr - (lam**2 + 1) ** 2)
    real_eigs = sp.solve(sp.Eq(charpoly_expr, 0), lam)
    c4_flip_res = int(sum(abs(x) for x in (C4_s * J4_s * C4_s + J4_s)))
    c4_invol_res = int(sum(abs(x) for x in (C4_s * C4_s - sp.eye(4))))

    r_syms = sp.symbols("r0:10", real=True)
    rho_gen = sp.Matrix(
        [
            [r_syms[0], r_syms[1], r_syms[2], r_syms[3]],
            [r_syms[1], r_syms[4], r_syms[5], r_syms[6]],
            [r_syms[2], r_syms[5], r_syms[7], r_syms[8]],
            [r_syms[3], r_syms[6], r_syms[8], r_syms[9]],
        ]
    )
    a_syms = sp.symbols("a0:6", real=True)
    J_gen = sp.Matrix(
        [
            [0, a_syms[0], a_syms[1], a_syms[2]],
            [-a_syms[0], 0, a_syms[3], a_syms[4]],
            [-a_syms[1], -a_syms[3], 0, a_syms[5]],
            [-a_syms[2], -a_syms[4], -a_syms[5], 0],
        ]
    )
    tr_Jgen_rhogen = sp.expand(sp.trace(J_gen * rho_gen))
    tr_J4_rhogen = sp.expand(sp.trace(J4_s * rho_gen))

    v0, v1, v2, v3 = sp.symbols("v0 v1 v2 v3", real=True)
    v_s = sp.Matrix([v0, v1, v2, v3])
    v_J4_v = sp.expand((v_s.T * J4_s * v_s)[0])
    P_plus_i = sp.Rational(1, 2) * (sp.eye(4) - sp.I * J4_s)
    P_minus_i = sp.Rational(1, 2) * (sp.eye(4) + sp.I * J4_s)
    norm_sq = v0**2 + v1**2 + v2**2 + v3**2
    split_plus_res = sp.expand((v_s.T * P_plus_i * v_s)[0] - sp.Rational(1, 2) * norm_sq)
    split_minus_res = sp.expand((v_s.T * P_minus_i * v_s)[0] - sp.Rational(1, 2) * norm_sq)

    assert j4_sq_res == 0
    assert charpoly_res == 0
    assert len(real_eigs) == 0
    assert c4_flip_res == 0
    assert c4_invol_res == 0
    assert tr_Jgen_rhogen == 0
    assert tr_J4_rhogen == 0
    assert v_J4_v == 0
    assert split_plus_res == 0
    assert split_minus_res == 0

    K12_s = TensorProduct(J4_s, J4_s)
    JA_16 = TensorProduct(J4_s, sp.eye(4))
    JB_16 = TensorProduct(sp.eye(4), J4_s)
    k12_sym_res = int(sum(abs(x) for x in (K12_s - K12_s.T)))
    k12_sq_res = int(sum(abs(x) for x in (K12_s * K12_s - sp.eye(16))))
    k12_tr = int(sp.trace(K12_s))
    ker_identity_res = int(
        sum(abs(x) for x in ((JA_16 - JB_16) * (JA_16 - JB_16) + 2 * (sp.eye(16) + K12_s)))
    )
    ker_dim_align = len((JA_16 - JB_16).nullspace())
    P_lock1_s = sp.Rational(1, 2) * (sp.eye(16) - K12_s)
    P_lock1_rank = int(sp.trace(P_lock1_s))

    assert k12_sym_res == 0
    assert k12_sq_res == 0
    assert k12_tr == 0
    assert ker_identity_res == 0
    assert ker_dim_align == 8
    assert P_lock1_rank == 8

    s_syms = sp.symbols("s0:10", real=True)
    rho_gen_2 = sp.Matrix(
        [
            [s_syms[0], s_syms[1], s_syms[2], s_syms[3]],
            [s_syms[1], s_syms[4], s_syms[5], s_syms[6]],
            [s_syms[2], s_syms[5], s_syms[7], s_syms[8]],
            [s_syms[3], s_syms[6], s_syms[8], s_syms[9]],
        ]
    )
    tr_K_B1B2_product = sp.expand(sp.trace(J_gen * rho_gen) * sp.trace(J_gen * rho_gen_2))
    p_aligned_exact = sp.Rational(1, 2) - sp.Rational(1, 2) * tr_K_B1B2_product
    p_antialigned_exact = sp.Rational(1, 2) + sp.Rational(1, 2) * tr_K_B1B2_product
    assert tr_K_B1B2_product == 0
    assert p_aligned_exact == sp.Rational(1, 2)
    assert p_antialigned_exact == sp.Rational(1, 2)

    U4_s = sp.cos(theta) * sp.eye(4) + sp.sin(theta) * J4_s
    u4_ortho_res = sum(int(sp.simplify(x) != 0) for x in (U4_s.T * U4_s - sp.eye(4)))
    u4_comm_J4_res = sum(int(sp.simplify(x) != 0) for x in (U4_s * J4_s - J4_s * U4_s))
    U16_s = TensorProduct(U4_s, U4_s)
    u16_comm_K_res = sum(int(sp.simplify(x) != 0) for x in (U16_s * K12_s - K12_s * U16_s))
    assert u4_ortho_res == 0
    assert u4_comm_J4_res == 0
    assert u16_comm_K_res == 0

    return {
        "j4_sq_plus_I_residual": j4_sq_res,
        "j4_charpoly": str(charpoly_expr),
        "j4_charpoly_residual": int(charpoly_res),
        "j4_n_real_eigenvalues": len(real_eigs),
        "c4_flips_j4_residual": c4_flip_res,
        "c4_involution_residual": c4_invol_res,
        "general_Tr_J_rho_residual": int(tr_Jgen_rhogen),
        "Tr_J4_rho_residual": int(tr_J4_rhogen),
        "v_J4_v_residual": int(v_J4_v),
        "real_vec_complex_eigenspace_50_50_residuals": [int(split_plus_res), int(split_minus_res)],
        "K12_sym_residual": k12_sym_res,
        "K12_involution_residual": k12_sq_res,
        "K12_trace": k12_tr,
        "ker_JA_minus_JB1_identity_residual": ker_identity_res,
        "V_lock1_real_dim": ker_dim_align,
        "P_lock1_trace_rank": P_lock1_rank,
        "two_source_Tr_KB1B2_residual": int(tr_K_B1B2_product),
        "two_source_exact_aligned_weight": str(p_aligned_exact),
        "two_source_exact_antialigned_weight": str(p_antialigned_exact),
        "clock_U4_ortho_failures": u4_ortho_res,
        "clock_U4_comm_J4_failures": u4_comm_J4_res,
        "clock_U16_comm_K12_failures": u16_comm_K_res,
    }


def _run_part_a1(prim: Dict[str, Any]) -> Dict[str, Any]:
    """Part A1 (NG-IV.64): Exact SymPy & Numeric Real-Space Conjugation-Symmetry No-Go."""
    sympy_res = _sympy_part_a1_proofs()
    J4 = prim["J4"]
    C4 = prim["C4"]
    A4 = prim["A4"]
    C4_ops = prim["C4_ops"]
    psi_src1 = prim["psi_src1"]
    rho_src1 = prim["rho_src1"]
    J_A, J_B1, J_B2, J_C = prim["J_sites"]
    B_renou_256 = prim["B_renou_256"]

    K12 = np.kron(J4, J4)
    k12_eigs = np.linalg.eigvalsh(K12)
    n_minus1 = int(np.sum(np.isclose(k12_eigs, -1.0, atol=1e-12)))
    n_plus1 = int(np.sum(np.isclose(k12_eigs, +1.0, atol=1e-12)))
    assert n_minus1 == 8 and n_plus1 == 8

    src1_lock_err = float(np.linalg.norm(K12 @ psi_src1 + psi_src1))
    assert src1_lock_err < 1e-14

    T_single_source = 0.0
    for i, j, w1, w2, z in RENOU_PAIRS:
        OpA = w1 * RENOU_SIGNS[0, i] * A4[i] + w2 * RENOU_SIGNS[0, j] * A4[j]
        T_single_source += float(psi_src1 @ np.kron(OpA, C4_ops[z]) @ psi_src1)
    single_source_err = abs(T_single_source - 6.0 * math.sqrt(2.0))
    assert single_source_err < 1e-14

    I256 = np.eye(256, dtype=float)
    K_B1_B2 = J_B1 @ J_B2
    P_aligned = 0.5 * (I256 - K_B1_B2)
    P_antialigned = 0.5 * (I256 + K_B1_B2)
    assert float(np.linalg.norm(P_aligned @ P_aligned - P_aligned)) < 1e-14
    assert float(np.linalg.norm(P_antialigned @ P_antialigned - P_antialigned)) < 1e-14
    assert float(np.linalg.norm(P_aligned @ P_antialigned)) < 1e-14

    rho_12 = np.kron(rho_src1, rho_src1)
    w_aligned_canon = float(np.trace(P_aligned @ rho_12))
    w_antialigned_canon = float(np.trace(P_antialigned @ rho_12))
    assert abs(w_aligned_canon - 0.5) < 1e-15
    assert abs(w_antialigned_canon - 0.5) < 1e-15

    T_two_source_canon = float(np.trace(B_renou_256 @ rho_12))
    T_two_source_err = abs(T_two_source_canon - 4.0 * math.sqrt(2.0))
    assert T_two_source_err < 1e-14

    rng = np.random.default_rng(MASTER_SEED)
    P_lock1_16 = 0.5 * (np.eye(16, dtype=float) - K12)
    max_bg_aligned_err = 0.0
    max_bg_antialigned_err = 0.0
    max_bg_rotated_J_err = 0.0

    for trial in range(20):
        probs = rng.dirichlet(np.ones(4))
        rho_mix = np.zeros((256, 256), dtype=float)
        for m in range(4):
            g1 = P_lock1_16 @ rng.standard_normal((16, 4))
            r1 = g1 @ g1.T
            r1 /= float(np.trace(r1))
            g2 = P_lock1_16 @ rng.standard_normal((16, 4))
            r2 = g2 @ g2.T
            r2 /= float(np.trace(r2))

            phi_bg = float(rng.uniform(-math.pi, math.pi))
            R_hopf = math.cos(phi_bg) * np.eye(4) + math.sin(phi_bg) * J4
            if trial % 2 == 1:
                R_hopf = C4 @ R_hopf
            R_16 = np.kron(R_hopf, R_hopf)
            r1 = R_16 @ r1 @ R_16.T
            r2 = R_16 @ r2 @ R_16.T
            rho_mix += probs[m] * np.kron(r1, r2)

        wa = float(np.trace(P_aligned @ rho_mix))
        wu = float(np.trace(P_antialigned @ rho_mix))
        max_bg_aligned_err = max(max_bg_aligned_err, abs(wa - 0.5))
        max_bg_antialigned_err = max(max_bg_antialigned_err, abs(wu - 0.5))

        O_glob = _random_real_orthogonal(4, rng)
        J4_rot = O_glob @ J4 @ O_glob.T
        K_B1B2_rot = _site_lift_256(J4_rot, 1) @ _site_lift_256(J4_rot, 2)
        P_al_rot = 0.5 * (I256 - K_B1B2_rot)
        wa_rot = float(np.trace(P_al_rot @ rho_mix))
        max_bg_rotated_J_err = max(max_bg_rotated_J_err, abs(wa_rot - 0.5))

    assert max_bg_aligned_err < 1e-14
    assert max_bg_antialigned_err < 1e-14
    assert max_bg_rotated_J_err < 1e-14

    Omega_0 = 1.37
    t_grid = np.linspace(0.0, 2.0 * math.pi, 25)
    max_clock_ortho_err = 0.0
    max_clock_comm_err = 0.0
    max_clock_weight_drift = 0.0
    max_clock_T_drift = 0.0
    expm_rel_fro_err = 0.0
    expm_max_entry_err = 0.0
    J_sum = J_A + J_B1 + J_B2 + J_C

    for idx_t, t_val in enumerate(t_grid):
        th = Omega_0 * float(t_val)
        U4_t = math.cos(th) * np.eye(4) + math.sin(th) * J4
        U_t = _kron_all([U4_t, U4_t, U4_t, U4_t])
        if idx_t == 5:
            U_expm = expm(th * J_sum)
            expm_rel_fro_err = float(np.linalg.norm(U_t - U_expm) / np.linalg.norm(U_t))
            expm_max_entry_err = float(np.max(np.abs(U_t - U_expm)))
            assert expm_rel_fro_err < 1e-13
            assert expm_max_entry_err < 1e-14
        max_clock_ortho_err = max(max_clock_ortho_err, float(np.linalg.norm(U_t.T @ U_t - I256)))
        max_clock_comm_err = max(max_clock_comm_err, float(np.linalg.norm(_comm(U_t, K_B1_B2))))

        rho_t = U_t @ rho_12 @ U_t.T
        wa_t = float(np.trace(P_aligned @ rho_t))
        wu_t = float(np.trace(P_antialigned @ rho_t))
        max_clock_weight_drift = max(max_clock_weight_drift, abs(wa_t - 0.5), abs(wu_t - 0.5))
        T_t = float(np.trace(B_renou_256 @ rho_t))
        max_clock_T_drift = max(max_clock_T_drift, abs(T_t - 4.0 * math.sqrt(2.0)))

    assert max_clock_ortho_err < 1e-13
    assert max_clock_comm_err < 1e-13
    assert max_clock_weight_drift < 1e-15
    assert max_clock_T_drift < 1e-13

    return {
        "classification": "NOGO_THEOREM",
        "nogo_id": "NG-IV.64",
        "operator_bank_crosscheck": {
            "vpft_symplectic_su2_real_4_max_imag": prim["su2_bank_max_imag"],
            "su2_closure_err": prim["su2_err"],
            "J4_commutant_err": prim["j_comm_err"],
            "charlie_6_ops_bank_match_err": prim["charlie_bank_err"],
            "plenum_j_ferromag_lock_16_max_imag": prim["ferromag_bank_max_imag"],
            "plenum_j_ferromag_lock_16_match_err": prim["ferromag_bank_match_err"],
            "plenum_j_ferromag_lock_16_dim0": prim["ferromag_bank_dim0"],
            "plenum_j_ferromag_lock_16_dim1": prim["ferromag_bank_dim1"],
            "plenum_j_ferromag_lock_16_gs_err": prim["ferromag_bank_gs_err"],
        },
        "sympy_proofs": sympy_res,
        "single_source_R16": {
            "K12_dim_minus1": n_minus1,
            "K12_dim_plus1": n_plus1,
            "psi_src1_lock_err": src1_lock_err,
            "T_single_source": T_single_source,
            "err_vs_6sqrt2": single_source_err,
        },
        "two_independent_sources_R256": {
            "w_aligned_canonical": w_aligned_canon,
            "w_antialigned_canonical": w_antialigned_canon,
            "T_canonical": T_two_source_canon,
            "err_vs_4sqrt2": T_two_source_err,
            "shared_bg_20_trials_max_aligned_err": max_bg_aligned_err,
            "shared_bg_20_trials_max_antialigned_err": max_bg_antialigned_err,
            "shared_bg_rotated_J_max_err": max_bg_rotated_J_err,
        },
        "global_real_clock_U_t": {
            "Omega_0": Omega_0,
            "n_time_points": int(len(t_grid)),
            "expm_rel_fro_err": expm_rel_fro_err,
            "expm_max_entry_err": expm_max_entry_err,
            "max_ortho_err": max_clock_ortho_err,
            "max_comm_KB1B2_err": max_clock_comm_err,
            "max_50_50_weight_drift": max_clock_weight_drift,
            "max_T_drift_vs_4sqrt2": max_clock_T_drift,
        },
    }


def _build_v32_superselection_isometry() -> Tuple[np.ndarray, np.ndarray]:
    """Construct exact orthonormal basis V_32 in R^{256 x 32} of
    V_lock = ker(H_lock) = {v in R^{256} : J_A v = J_B1 v = J_B2 v = J_C v}.
    """
    g_R = np.zeros(16, dtype=float)
    g_I = np.zeros(16, dtype=float)
    for bits in range(16):
        wt = bin(bits).count("1")
        if wt == 0:
            g_R[bits] = +1.0
        elif wt == 1:
            g_I[bits] = +1.0
        elif wt == 2:
            g_R[bits] = -1.0
        elif wt == 3:
            g_I[bits] = -1.0
        elif wt == 4:
            g_R[bits] = +1.0
    g_R /= math.sqrt(8.0)
    g_I /= math.sqrt(8.0)

    V32 = np.zeros((256, 32), dtype=float)
    for q_idx in range(16):
        eq = np.zeros(16, dtype=float)
        eq[q_idx] = 1.0
        V32[:, q_idx] = _reorder_ri_q_vec_256(g_R, eq)
        V32[:, 16 + q_idx] = _reorder_ri_q_vec_256(g_I, eq)

    J32 = np.block(
        [
            [np.zeros((16, 16), dtype=float), -np.eye(16, dtype=float)],
            [np.eye(16, dtype=float), np.zeros((16, 16), dtype=float)],
        ]
    )
    return V32, J32


def _compute_full_prob_table_and_nosignaling(
    rho_256: np.ndarray,
    A4: Sequence[np.ndarray],
    Pi_B16: Sequence[np.ndarray],
    C4_ops: Sequence[np.ndarray],
) -> Dict[str, float]:
    """Compute the full 3 x 6 x 2 x 4 x 2 tripartite probability tensor P(a,b,c | x,z)
    from purely real 256x256 matrices and verify exact zero signaling across all bipartitions.
    """
    I4 = np.eye(4, dtype=float)
    P_A = [[0.5 * (I4 + a_sgn * A4[x]) for a_sgn in (+1.0, -1.0)] for x in range(3)]
    P_C = [[0.5 * (I4 + c_sgn * C4_ops[z]) for c_sgn in (+1.0, -1.0)] for z in range(6)]

    rho_t = rho_256.reshape(4, 16, 4, 4, 16, 4)
    R_b = np.einsum("bmj,ijklmn->bikln", np.array(Pi_B16), rho_t)

    probs = np.zeros((3, 6, 2, 4, 2), dtype=float)
    for x in range(3):
        for a_idx in range(2):
            M_ab = np.einsum("li,bikln->bkn", P_A[x][a_idx], R_b)
            for z in range(6):
                for c_idx in range(2):
                    probs[x, z, a_idx, :, c_idx] = np.einsum("nk,bkn->b", P_C[z][c_idx], M_ab)

    min_prob = float(np.min(probs))
    max_norm_err = float(np.max(np.abs(np.sum(probs, axis=(2, 3, 4)) - 1.0)))

    P_ab = np.sum(probs, axis=4)
    ns_C_to_AB = float(np.max(np.abs(P_ab - P_ab[:, 0:1, :, :])))

    P_bc = np.sum(probs, axis=2)
    ns_A_to_BC = float(np.max(np.abs(P_bc - P_bc[0:1, :, :, :])))

    P_b = np.sum(probs, axis=(2, 4))
    ns_AC_to_B = float(np.max(np.abs(P_b - 0.25)))

    P_ac = np.sum(probs, axis=3)
    max_ac_uncorr_err = float(np.max(np.abs(P_ac - 0.25)))

    a_sgn_vec = np.array([+1.0, -1.0])
    c_sgn_vec = np.array([+1.0, -1.0])
    E_ab_c = np.einsum("xzabc,a,c->xzb", probs, a_sgn_vec, c_sgn_vec)
    T_from_probs = 0.0
    for b in range(4):
        for i, j, w1, w2, z in RENOU_PAIRS:
            T_from_probs += (
                w1 * RENOU_SIGNS[b, i] * E_ab_c[i, z, b]
                + w2 * RENOU_SIGNS[b, j] * E_ab_c[j, z, b]
            )

    max_ns = max(ns_C_to_AB, ns_A_to_BC, ns_AC_to_B, max_ac_uncorr_err)
    return {
        "min_prob": min_prob,
        "max_norm_err": max_norm_err,
        "ns_C_to_AB": ns_C_to_AB,
        "ns_A_to_BC": ns_A_to_BC,
        "ns_AC_to_B": ns_AC_to_B,
        "max_AC_preswap_uncorr_err": max_ac_uncorr_err,
        "max_nosignaling_err": max_ns,
        "T_from_probs": float(T_from_probs),
    }


def _bipartite_cut_diagnostics(
    psi_256: np.ndarray, rho_256: np.ndarray, w_aligned: float
) -> Dict[str, Any]:
    """Compute exact entanglement / correlation diagnostics across the (A, B1) | (B2, C) cut."""
    M_cut = psi_256.reshape(16, 16)
    svals = np.linalg.svd(M_cut, compute_uv=False)
    svals_nz = svals[svals > 1e-12]
    vec_schmidt_rank = int(len(svals_nz))

    rho_ab1 = np.einsum("ikjk->ij", rho_256.reshape(16, 16, 16, 16))
    rho_ab1 = 0.5 * (rho_ab1 + rho_ab1.T)
    eigs_ab1 = np.linalg.eigvalsh(rho_ab1)
    eigs_ab1_desc = np.sort(eigs_ab1)[::-1]
    S_ebits = _vn_entropy_bits(eigs_ab1)
    I_pure_bits = 2.0 * S_ebits

    R_op = np.transpose(rho_256.reshape(16, 16, 16, 16), (0, 2, 1, 3)).reshape(256, 256)
    op_svals = np.linalg.svd(R_op, compute_uv=False)
    op_schmidt_rank = int(np.sum(op_svals > 1e-12))

    I_flag_bits = 1.0 - _binary_entropy_bits(w_aligned)

    return {
        "vec_schmidt_rank": vec_schmidt_rank,
        "op_schmidt_rank": op_schmidt_rank,
        "top2_schmidt_svals": [float(svals[0]), float(svals[1])],
        "top2_rho_ab1_eigs": [float(eigs_ab1_desc[0]), float(eigs_ab1_desc[1])],
        "entanglement_entropy_ebits": S_ebits,
        "pure_mutual_info_bits": I_pure_bits,
        "dephased_J_flag_mutual_info_bits": I_flag_bits,
    }


def _run_part_a2(prim: Dict[str, Any]) -> Dict[str, Any]:
    """Part A2 (DIAGNOSTIC_COMPARISON_MODEL): Real-symmetric 256x256 H_lock -> 32D quotient C^{16}."""
    I256 = np.eye(256, dtype=float)
    J_A, J_B1, J_B2, J_C = prim["J_sites"]
    A4 = prim["A4"]
    C4_ops = prim["C4_ops"]
    Pi_B16 = prim["Pi_B16"]
    B_renou_256 = prim["B_renou_256"]
    psi_src1 = prim["psi_src1"]
    rho_src1 = prim["rho_src1"]

    psi_12 = np.kron(psi_src1, psi_src1)
    rho_12 = np.kron(rho_src1, rho_src1)
    K_B1_B2 = J_B1 @ J_B2
    P_aligned = 0.5 * (I256 - K_B1_B2)
    P_antialigned = 0.5 * (I256 + K_B1_B2)

    J_list = [J_A, J_B1, J_B2, J_C]
    H_lock_unit = np.zeros((256, 256), dtype=float)
    for i in range(4):
        for j in range(i + 1, 4):
            H_lock_unit += 0.5 * (I256 + J_list[i] @ J_list[j])
    H_lock_unit = 0.5 * (H_lock_unit + H_lock_unit.T)

    H_ring_unit = 0.5 * (
        (I256 + J_A @ J_B1)
        + (I256 + J_B1 @ J_B2)
        + (I256 + J_B2 @ J_C)
        + (I256 + J_C @ J_A)
    )
    H_ring_unit = 0.5 * (H_ring_unit + H_ring_unit.T)

    def _spectrum_table(H: np.ndarray) -> List[Dict[str, Any]]:
        eigs = np.linalg.eigvalsh(H)
        rounded = np.round(eigs, 9)
        uniq, counts = np.unique(rounded, return_counts=True)
        return [{"eigenvalue_over_Lambda_J": float(u), "real_dim": int(c)} for u, c in zip(uniq, counts)]

    spec_all_pairs = _spectrum_table(H_lock_unit)
    spec_ring = _spectrum_table(H_ring_unit)
    assert spec_all_pairs == [
        {"eigenvalue_over_Lambda_J": 0.0, "real_dim": 32},
        {"eigenvalue_over_Lambda_J": 3.0, "real_dim": 128},
        {"eigenvalue_over_Lambda_J": 4.0, "real_dim": 96},
    ]
    assert spec_ring == [
        {"eigenvalue_over_Lambda_J": 0.0, "real_dim": 32},
        {"eigenvalue_over_Lambda_J": 2.0, "real_dim": 192},
        {"eigenvalue_over_Lambda_J": 4.0, "real_dim": 32},
    ]

    v_al = math.sqrt(2.0) * (P_aligned @ psi_12)
    v_anti = math.sqrt(2.0) * (P_antialigned @ psi_12)
    E_al_all = float(v_al @ H_lock_unit @ v_al)
    E_anti_all = float(v_anti @ H_lock_unit @ v_anti)
    E_al_ring = float(v_al @ H_ring_unit @ v_al)
    E_anti_ring = float(v_anti @ H_ring_unit @ v_anti)
    assert abs(E_al_all - 0.0) < 1e-14 and abs(E_anti_all - 4.0) < 1e-14
    assert abs(E_al_ring - 0.0) < 1e-14 and abs(E_anti_ring - 2.0) < 1e-14

    V32, J32 = _build_v32_superselection_isometry()
    v32_ortho_err = float(np.linalg.norm(V32.T @ V32 - np.eye(32)))
    P_lock_32 = V32 @ V32.T
    P_lock_formula = (
        0.125
        * (I256 - J_A @ J_B1)
        @ (I256 - J_B1 @ J_B2)
        @ (I256 - J_B2 @ J_C)
    )
    p_lock_match_err = float(np.linalg.norm(P_lock_32 - P_lock_formula))
    h_lock_ground_err = float(np.linalg.norm(H_lock_unit @ V32))
    h_ring_ground_err = float(np.linalg.norm(H_ring_unit @ V32))
    j_sites_to_j32_err = max(float(np.linalg.norm(V32.T @ J_k @ V32 - J32)) for J_k in J_list)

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
    Pi_B_c = [np.outer(v.astype(complex), v.astype(complex)) for v in prim["bell_q"]]
    B_renou_C16 = np.zeros((16, 16), dtype=complex)
    for b in range(4):
        for i, j, w1, w2, z in RENOU_PAIRS:
            OpA_c = w1 * RENOU_SIGNS[b, i] * A_c[i] + w2 * RENOU_SIGNS[b, j] * A_c[j]
            B_renou_C16 += np.kron(np.kron(OpA_c, Pi_B_c[b]), C_c[z])
    B_renou_Phi32 = np.block(
        [
            [np.real(B_renou_C16), -np.imag(B_renou_C16)],
            [np.imag(B_renou_C16), np.real(B_renou_C16)],
        ]
    )
    B_renou_proj32 = V32.T @ B_renou_256 @ V32
    iso_renou_err = float(np.linalg.norm(B_renou_proj32 - B_renou_Phi32))

    assert float(np.linalg.norm(v_al - math.sqrt(2.0) * (P_lock_32 @ psi_12))) < 1e-14
    psi_32_ground = V32.T @ v_al
    T_ground_32D = float(psi_32_ground @ B_renou_proj32 @ psi_32_ground)
    T_ground_err = abs(T_ground_32D - 6.0 * math.sqrt(2.0))
    rho_ground_256 = np.outer(v_al, v_al)
    cut_ground = _bipartite_cut_diagnostics(v_al, rho_ground_256, w_aligned=1.0)
    ns_ground = _compute_full_prob_table_and_nosignaling(rho_ground_256, A4, Pi_B16, C4_ops)

    assert v32_ortho_err < 1e-14
    assert p_lock_match_err < 1e-14
    assert h_lock_ground_err < 1e-14
    assert h_ring_ground_err < 1e-14
    assert j_sites_to_j32_err < 1e-14
    assert iso_renou_err < 1e-13
    assert T_ground_err < 1e-13
    assert abs(cut_ground["entanglement_entropy_ebits"] - 1.0) < 1e-14
    assert abs(cut_ground["dephased_J_flag_mutual_info_bits"] - 1.0) < 1e-14
    assert cut_ground["vec_schmidt_rank"] == 2
    assert cut_ground["op_schmidt_rank"] == 4
    assert ns_ground["max_nosignaling_err"] < 1e-14

    P_H0 = ((H_lock_unit - 3.0 * I256) @ (H_lock_unit - 4.0 * I256)) / 12.0
    P_H3 = -(H_lock_unit @ (H_lock_unit - 4.0 * I256)) / 3.0
    P_H4 = (H_lock_unit @ (H_lock_unit - 3.0 * I256)) / 4.0
    assert float(np.linalg.norm(P_H0 + P_H3 + P_H4 - I256)) < 1e-14
    assert float(np.linalg.norm(3.0 * P_H3 + 4.0 * P_H4 - H_lock_unit)) < 1e-14
    assert float(np.linalg.norm(P_H0 - P_lock_32)) < 1e-14

    P_R0 = ((H_ring_unit - 2.0 * I256) @ (H_ring_unit - 4.0 * I256)) / 8.0
    P_R2 = -(H_ring_unit @ (H_ring_unit - 4.0 * I256)) / 4.0
    P_R4 = (H_ring_unit @ (H_ring_unit - 2.0 * I256)) / 8.0
    assert float(np.linalg.norm(P_R0 + P_R2 + P_R4 - I256)) < 1e-14
    assert float(np.linalg.norm(2.0 * P_R2 + 4.0 * P_R4 - H_ring_unit)) < 1e-14

    K_check = P_H0 + math.exp(-3.0) * P_H3 + math.exp(-4.0) * P_H4
    K_expm_check = expm(-1.0 * H_lock_unit)
    lagrange_expm_err = float(np.linalg.norm(K_check - K_expm_check))
    assert lagrange_expm_err < 1e-13

    def _eval_state_at_x(
        x_val: float,
        spec_terms: Sequence[Tuple[float, np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
        K_boltz = sum(math.exp(-float(x_val) * lam_k) * P_k for lam_k, P_k in spec_terms)
        psi_unnorm = K_boltz @ psi_12
        Z_val = float(np.dot(psi_unnorm, psi_unnorm))
        psi_x = psi_unnorm / math.sqrt(Z_val)
        rho_x = (K_boltz @ rho_12 @ K_boltz) / Z_val
        rho_x = 0.5 * (rho_x + rho_x.T)
        assert float(np.linalg.norm(rho_x - np.outer(psi_x, psi_x))) < 1e-13
        T_x = float(np.trace(B_renou_256 @ rho_x))
        return psi_x, rho_x, T_x, Z_val, K_boltz

    H_spec_terms = [(0.0, P_H0), (3.0, P_H3), (4.0, P_H4)]
    R_spec_terms = [(0.0, P_R0), (2.0, P_R2), (4.0, P_R4)]

    sweep_records: List[Dict[str, Any]] = []
    max_analytic_T_err = 0.0
    max_sweep_nosignaling_err = 0.0

    P_lock1_16 = 0.5 * (np.eye(16, dtype=float) - np.kron(prim["J4"], prim["J4"]))
    P_v1v2 = np.kron(P_lock1_16, P_lock1_16)

    for x_val in BETA_LAMBDA_SWEEP:
        psi_x, rho_x, T_x, Z_val, K_boltz = _eval_state_at_x(x_val, H_spec_terms)
        w_al = float(np.trace(P_aligned @ rho_x))
        w_anti = float(np.trace(P_antialigned @ rho_x))
        T_analytic = 4.0 * math.sqrt(2.0) + 2.0 * math.sqrt(2.0) * math.tanh(4.0 * x_val)
        err_analytic = abs(T_x - T_analytic)
        max_analytic_T_err = max(max_analytic_T_err, err_analytic)

        cut = _bipartite_cut_diagnostics(psi_x, rho_x, w_al)
        ns = _compute_full_prob_table_and_nosignaling(rho_x, A4, Pi_B16, C4_ops)
        max_sweep_nosignaling_err = max(max_sweep_nosignaling_err, ns["max_nosignaling_err"])
        assert abs(ns["T_from_probs"] - T_x) < 1e-13
        assert ns["min_prob"] >= -1e-15
        assert ns["max_norm_err"] < 1e-14
        assert ns["max_nosignaling_err"] < 1e-14
        assert err_analytic <= 1e-13

        K_v1v2 = P_v1v2 @ K_boltz @ P_v1v2
        K_re = np.transpose(K_v1v2.reshape(16, 16, 16, 16), (0, 2, 1, 3)).reshape(256, 256)
        kraus_svals = np.linalg.svd(K_re, compute_uv=False)
        kraus_op_rank = int(np.sum(kraus_svals > 1e-12 * kraus_svals[0]))

        sweep_records.append(
            {
                "beta_pl_Lambda_J": float(x_val),
                "Z": Z_val,
                "w_aligned": w_al,
                "w_antialigned": w_anti,
                "T_numeric_256": T_x,
                "T_analytic": T_analytic,
                "T_analytic_err": err_analytic,
                "passes_renou_real_bound": bool(T_x > RENOU_REAL_NPA_BOUND),
                "vec_schmidt_rank": cut["vec_schmidt_rank"],
                "rho_op_schmidt_rank": cut["op_schmidt_rank"],
                "kraus_V1V2_op_schmidt_rank": kraus_op_rank,
                "entanglement_entropy_ebits": cut["entanglement_entropy_ebits"],
                "pure_mutual_info_bits": cut["pure_mutual_info_bits"],
                "dephased_J_flag_mutual_info_bits": cut["dephased_J_flag_mutual_info_bits"],
                "max_nosignaling_err": ns["max_nosignaling_err"],
            }
        )

    assert abs(sweep_records[0]["T_numeric_256"] - 4.0 * math.sqrt(2.0)) < 1e-14
    assert sweep_records[0]["vec_schmidt_rank"] == 1
    assert abs(sweep_records[0]["entanglement_entropy_ebits"]) < 1e-14
    assert abs(sweep_records[-1]["T_numeric_256"] - 6.0 * math.sqrt(2.0)) < 1e-13
    assert abs(sweep_records[-1]["entanglement_entropy_ebits"] - 1.0) < 1e-14

    def _T_minus_bound_all(x_val: float) -> float:
        _, _, T_x, _, _ = _eval_state_at_x(x_val, H_spec_terms)
        return T_x - RENOU_REAL_NPA_BOUND

    x_crit_all = float(brentq(_T_minus_bound_all, 0.0, 2.0, xtol=1e-13, rtol=1e-13))
    x_crit_all_analytic = math.atanh(RENOU_REAL_NPA_BOUND / (2.0 * math.sqrt(2.0)) - 2.0) / 4.0
    x_crit_all_err = abs(x_crit_all - x_crit_all_analytic)
    psi_crit, rho_crit, T_crit, _, _ = _eval_state_at_x(x_crit_all, H_spec_terms)
    w_al_crit = float(np.trace(P_aligned @ rho_crit))
    cut_crit = _bipartite_cut_diagnostics(psi_crit, rho_crit, w_al_crit)
    assert x_crit_all_err < 1e-12
    assert abs(T_crit - RENOU_REAL_NPA_BOUND) < 1e-12

    def _T_minus_bound_ring(x_val: float) -> float:
        _, _, T_x, _, _ = _eval_state_at_x(x_val, R_spec_terms)
        return T_x - RENOU_REAL_NPA_BOUND

    x_crit_ring = float(brentq(_T_minus_bound_ring, 0.0, 2.0, xtol=1e-13, rtol=1e-13))
    x_crit_ring_analytic = math.atanh(RENOU_REAL_NPA_BOUND / (2.0 * math.sqrt(2.0)) - 2.0) / 2.0
    assert abs(x_crit_ring - x_crit_ring_analytic) < 1e-12
    assert abs(x_crit_ring - 2.0 * x_crit_all) < 1e-12

    return {
        "classification": "DIAGNOSTIC_COMPARISON_MODEL",
        "H_lock_all_pairs_spectrum": spec_all_pairs,
        "H_ring_4cycle_spectrum": spec_ring,
        "two_source_gap_all_pairs_over_Lambda_J": E_anti_all,
        "two_source_gap_ring_over_Lambda_J": E_anti_ring,
        "lagrange_expm_err": lagrange_expm_err,
        "quotient_32D_isomorphism": {
            "v32_ortho_err": v32_ortho_err,
            "P_lock_formula_match_err": p_lock_match_err,
            "H_lock_ground_err": h_lock_ground_err,
            "H_ring_ground_err": h_ring_ground_err,
            "J_sites_to_J32_err": j_sites_to_j32_err,
            "Renou_operator_Phi32_iso_err": iso_renou_err,
            "T_ground_32D": T_ground_32D,
            "T_ground_err_vs_6sqrt2": T_ground_err,
            "bipartite_cut": cut_ground,
            "nosignaling": ns_ground,
        },
        "boltzmann_sweep": sweep_records,
        "max_analytic_T_err": max_analytic_T_err,
        "max_sweep_nosignaling_err": max_sweep_nosignaling_err,
        "critical_threshold": {
            "renou_real_bound": RENOU_REAL_NPA_BOUND,
            "all_pairs_x_crit": x_crit_all,
            "all_pairs_x_crit_analytic": x_crit_all_analytic,
            "all_pairs_x_crit_err": x_crit_all_err,
            "ring_x_crit": x_crit_ring,
            "ring_x_crit_analytic": x_crit_ring_analytic,
            "w_aligned_at_crit": w_al_crit,
            "T_at_crit": T_crit,
            "S_ebits_at_crit": cut_crit["entanglement_entropy_ebits"],
            "I_pure_bits_at_crit": cut_crit["pure_mutual_info_bits"],
            "I_flag_bits_at_crit": cut_crit["dephased_J_flag_mutual_info_bits"],
        },
    }


def section1_shared_plenum_j_lock_and_renou_superselection() -> Dict[str, Any]:
    """Section 1: Real-Space Conjugation-Symmetry No-Go (NG-IV.64) and
    Global Plenum Real-Symmetric J-Alignment Hamiltonian -> 32D Quotient C^{16}.
    """
    prim = _build_canonical_real_primitives()
    part_a1 = _run_part_a1(prim)
    part_a2 = _run_part_a2(prim)
    return {
        "part_a1_conjugation_symmetry_nogo": part_a1,
        "part_a2_plenum_j_ferromag_superselection": part_a2,
    }


# =============================================================================
# SECTION 2 — GAUGE-INVARIANT (W_f = +1) BKSF DEUTSCH-HAYDEN DESCRIPTORS
#             ON T_KEL(1), PENTAGONAL-PRISM SEAM, AND 218-EDGE BICRYSTAL
# =============================================================================

Pauli = Tuple[int, int, int]
PAULI_ID: Pauli = (0, 0, 0)


def _pauli_mul(p1: Pauli, p2: Pauli) -> Pauli:
    x1, z1, q1 = p1
    x2, z2, q2 = p2
    ph1 = q1 + (x1 & z1).bit_count()
    ph2 = q2 + (x2 & z2).bit_count()
    x = x1 ^ x2
    z = z1 ^ z2
    ph = ph1 + ph2 + 2 * (z1 & x2).bit_count()
    q = (ph - (x & z).bit_count()) & 3
    return (x, z, q)


def _pauli_scale(p: Pauli, add_i_pow: int) -> Pauli:
    return (p[0], p[1], (p[2] + add_i_pow) & 3)


def _pauli_weight(p: Pauli) -> int:
    return (p[0] | p[1]).bit_count()


def _pauli_symp_inner(p1: Pauli, p2: Pauli) -> int:
    return ((p1[0] & p2[1]).bit_count() + (p1[1] & p2[0]).bit_count()) & 1


def _pauli_commutes(p1: Pauli, p2: Pauli) -> bool:
    return _pauli_symp_inner(p1, p2) == 0


def _pauli_is_hermitian_involutory(p: Pauli) -> bool:
    return (p[2] in (0, 2)) and (_pauli_mul(p, p) == PAULI_ID)


def _pauli_to_symp_int(p: Pauli, n_qubits: int) -> int:
    return p[0] | (p[1] << n_qubits)


def _symp_dot_int(v1: int, v2: int, n_qubits: int) -> int:
    mask = (1 << n_qubits) - 1
    x1, z1 = v1 & mask, v1 >> n_qubits
    x2, z2 = v2 & mask, v2 >> n_qubits
    return ((x1 & z2).bit_count() + (z1 & x2).bit_count()) & 1


def _gf2_rank_bitmasks(rows: Sequence[int]) -> Tuple[int, List[int]]:
    pivots: Dict[int, int] = {}
    indep_idx: List[int] = []
    for idx, r in enumerate(rows):
        v = r
        while v:
            msb = v.bit_length() - 1
            if msb in pivots:
                v ^= pivots[msb]
            else:
                pivots[msb] = v
                indep_idx.append(idx)
                break
    return len(pivots), indep_idx


def _pauli_list_to_u8_xz(ops: Sequence[Pauli], n_qubits: int) -> Tuple[np.ndarray, np.ndarray]:
    m = len(ops)
    n_bytes = (n_qubits + 7) // 8
    x_arr = np.zeros((m, n_qubits), dtype=np.uint8)
    z_arr = np.zeros((m, n_qubits), dtype=np.uint8)
    for i, (xb, zb, _) in enumerate(ops):
        if xb:
            raw_x = np.frombuffer(xb.to_bytes(n_bytes, "little"), dtype=np.uint8)
            x_arr[i] = np.unpackbits(raw_x, bitorder="little")[:n_qubits]
        if zb:
            raw_z = np.frombuffer(zb.to_bytes(n_bytes, "little"), dtype=np.uint8)
            z_arr[i] = np.unpackbits(raw_z, bitorder="little")[:n_qubits]
    return x_arr, z_arr


def _verify_syzygies_all_plus_i(
    W_ops: Sequence[Pauli],
    n_qubits: int,
) -> Tuple[int, List[int], int]:
    symp_vecs = [_pauli_to_symp_int(w, n_qubits) for w in W_ops]
    piv_map: Dict[int, Tuple[int, int]] = {}
    indep_idx: List[int] = []
    for fi, sv in enumerate(symp_vecs):
        v = sv
        cm = 1 << len(indep_idx)
        while v:
            msb = v.bit_length() - 1
            if msb in piv_map:
                pv, pcm = piv_map[msb]
                v ^= pv
                cm ^= pcm
            else:
                piv_map[msb] = (v, cm)
                indep_idx.append(fi)
                break

    indep_set = set(indep_idx)
    syz_plus_i = 0
    for fi, sv in enumerate(symp_vecs):
        if fi in indep_set:
            continue
        v = sv
        cm = 0
        while v:
            msb = v.bit_length() - 1
            pv, pcm = piv_map[msb]
            v ^= pv
            cm ^= pcm
        assert v == 0
        prod = W_ops[fi]
        for k, fj in enumerate(indep_idx):
            if (cm >> k) & 1:
                prod = _pauli_mul(prod, W_ops[fj])
        assert prod == PAULI_ID
        syz_plus_i += 1
    assert syz_plus_i == len(W_ops) - len(indep_idx)
    return len(indep_idx), indep_idx, syz_plus_i


def _exact_bksf_on_complex(
    V: int,
    edges: Sequence[Tuple[int, int]],
    face_cycles: Sequence[Tuple[int, ...]],
    cell_face_lists: Sequence[Sequence[int]],
    torus_cycles: Sequence[Sequence[int]] = (),
    expected_deg: Optional[int] = None,
) -> Dict[str, Any]:
    """Construct and exhaustively verify the exact Z_2 BKSF algebra on a 3D cellular complex."""
    E = len(edges)
    F = len(face_cycles)
    C = len(cell_face_lists)
    e_idx = {e: i for i, e in enumerate(edges)}
    assert len(e_idx) == E

    inc: List[List[int]] = [[] for _ in range(V)]
    for ei, (u, v) in enumerate(edges):
        assert 0 <= u < v < V
        inc[u].append(ei)
        inc[v].append(ei)
    degs = [len(lst) for lst in inc]
    if expected_deg is not None:
        assert all(d == expected_deg for d in degs)
    local_ord = [sorted(inc[v]) for v in range(V)]

    B_ops: List[Pauli] = []
    for v in range(V):
        zb = 0
        for ei in local_ord[v]:
            zb |= 1 << ei
        B_ops.append((0, zb, 0))

    A_ops: List[Pauli] = []
    for ei, (u, v) in enumerate(edges):
        xb = 1 << ei
        zb = 0
        for ep in local_ord[u]:
            if ep < ei:
                zb ^= 1 << ep
        for ep in local_ord[v]:
            if ep < ei:
                zb ^= 1 << ep
        assert (xb & zb) == 0
        A_ops.append((xb, zb, 0))

    wt_B = [_pauli_weight(op) for op in B_ops]
    wt_A = [_pauli_weight(op) for op in A_ops]
    assert all(_pauli_is_hermitian_involutory(op) for op in B_ops)
    assert all(_pauli_is_hermitian_involutory(op) for op in A_ops)

    prod_B = PAULI_ID
    for op in B_ops:
        prod_B = _pauli_mul(prod_B, op)
    assert prod_B == PAULI_ID

    xB, zB = _pauli_list_to_u8_xz(B_ops, E)
    xA, zA = _pauli_list_to_u8_xz(A_ops, E)
    assert np.all(xB == 0)

    symp_AB = (xA.astype(np.int32) @ zB.astype(np.int32).T) & 1
    expected_AB = np.zeros((E, V), dtype=np.int32)
    for ei, (u, v) in enumerate(edges):
        expected_AB[ei, u] = 1
        expected_AB[ei, v] = 1
    car_AB_viol = int(np.count_nonzero(symp_AB != expected_AB))
    assert car_AB_viol == 0

    symp_AA = (
        xA.astype(np.int32) @ zA.astype(np.int32).T
        + zA.astype(np.int32) @ xA.astype(np.int32).T
    ) & 1
    expected_AA = np.zeros((E, E), dtype=np.int32)
    for v in range(V):
        iv = local_ord[v]
        dv = len(iv)
        for i1 in range(dv):
            for i2 in range(i1 + 1, dv):
                expected_AA[iv[i1], iv[i2]] = 1
                expected_AA[iv[i2], iv[i1]] = 1
    car_AA_viol = int(np.count_nonzero(symp_AA != expected_AA))
    assert car_AA_viol == 0

    def _directed_A(u: int, v: int) -> Pauli:
        if u < v:
            return A_ops[e_idx[(u, v)]]
        return _pauli_scale(A_ops[e_idx[(v, u)]], 2)

    def _cycle_stabilizer(cyc: Sequence[int]) -> Pauli:
        m = len(cyc)
        acc: Pauli = (0, 0, m & 3)
        for k in range(m):
            acc = _pauli_mul(acc, _directed_A(cyc[k], cyc[(k + 1) % m]))
        assert _pauli_is_hermitian_involutory(acc)
        return acc

    W_faces = [_cycle_stabilizer(cyc) for cyc in face_cycles]
    W_torus = [_cycle_stabilizer(cyc) for cyc in torus_cycles]

    xWf, zWf = _pauli_list_to_u8_xz(W_faces, E)
    comm_BWf = (zB.astype(np.int32) @ xWf.astype(np.int32).T) & 1
    comm_AWf = (
        xA.astype(np.int32) @ zWf.astype(np.int32).T
        + zA.astype(np.int32) @ xWf.astype(np.int32).T
    ) & 1
    comm_WfWf = (
        xWf.astype(np.int32) @ zWf.astype(np.int32).T
        + zWf.astype(np.int32) @ xWf.astype(np.int32).T
    ) & 1

    viol_BWf = int(np.count_nonzero(comm_BWf))
    viol_AWf = int(np.count_nonzero(comm_AWf))
    viol_WfWf = int(np.count_nonzero(comm_WfWf))
    assert viol_BWf == 0 and viol_AWf == 0 and viol_WfWf == 0

    viol_BWt = 0
    viol_AWt = 0
    viol_WtWall = 0
    if W_torus:
        xWt, zWt = _pauli_list_to_u8_xz(W_torus, E)
        viol_BWt = int(np.count_nonzero((zB.astype(np.int32) @ xWt.astype(np.int32).T) & 1))
        viol_AWt = int(
            np.count_nonzero(
                (
                    xA.astype(np.int32) @ zWt.astype(np.int32).T
                    + zA.astype(np.int32) @ xWt.astype(np.int32).T
                )
                & 1
            )
        )
        xWall = np.vstack([xWf, xWt])
        zWall = np.vstack([zWf, zWt])
        viol_WtWall = int(
            np.count_nonzero(
                (
                    xWt.astype(np.int32) @ zWall.astype(np.int32).T
                    + zWt.astype(np.int32) @ xWall.astype(np.int32).T
                )
                & 1
            )
        )
        assert viol_BWt == 0 and viol_AWt == 0 and viol_WtWall == 0

    bianchi_ok = 0
    for flist in cell_face_lists:
        prod_cell = PAULI_ID
        for fi in flist:
            prod_cell = _pauli_mul(prod_cell, W_faces[fi])
        assert prod_cell == PAULI_ID
        bianchi_ok += 1

    rank_plaq, indep_plaq_idx, syzygy_plus_i = _verify_syzygies_all_plus_i(W_faces, E)
    all_stabs = W_faces + W_torus
    rank_full, indep_full_idx, full_syzygy_plus_i = _verify_syzygies_all_plus_i(all_stabs, E)

    return {
        "V": V,
        "E": E,
        "F": F,
        "C": C,
        "edges": list(edges),
        "e_idx": e_idx,
        "local_ord": local_ord,
        "B_ops": B_ops,
        "A_ops": A_ops,
        "W_faces": W_faces,
        "W_torus": W_torus,
        "wt_B_min": min(wt_B),
        "wt_B_max": max(wt_B),
        "wt_A_min": min(wt_A),
        "wt_A_max": max(wt_A),
        "wt_W_min": min(_pauli_weight(w) for w in W_faces),
        "wt_W_max": max(_pauli_weight(w) for w in W_faces),
        "car_AB_viol": car_AB_viol,
        "car_AA_viol": car_AA_viol,
        "viol_BWf": viol_BWf,
        "viol_AWf": viol_AWf,
        "viol_WfWf": viol_WfWf,
        "viol_BWt": viol_BWt,
        "viol_AWt": viol_AWt,
        "viol_WtWall": viol_WtWall,
        "bianchi_verified": bianchi_ok,
        "rank_plaq": rank_plaq,
        "syzygy_dim": F - rank_plaq,
        "syzygy_plus_i": syzygy_plus_i,
        "indep_plaq_idx": indep_plaq_idx,
        "rank_full": rank_full,
        "full_syzygy_plus_i": full_syzygy_plus_i,
        "indep_full_idx": indep_full_idx,
        "n_logical_qubits": E - rank_full,
    }


def _build_physical_dimer_pair(
    bksf: Dict[str, Any],
    e_A_idx: int,
    e_B_idx: int,
    u_A: int,
    u_B: int,
) -> Dict[str, Any]:
    """Construct 100% gauge-invariant physical su(2)_A (x) su(2)_B dimer generators
    inside the physical W_f = +1 sector: Z^phys = B_u, X^phys = A_e, Y^phys = -i Z X.
    """
    E = bksf["E"]
    edges = bksf["edges"]
    B_ops = bksf["B_ops"]
    A_ops = bksf["A_ops"]
    W_faces = bksf["W_faces"]
    W_torus = bksf["W_torus"]

    vA_pair = edges[e_A_idx]
    vB_pair = edges[e_B_idx]
    assert u_A in vA_pair and u_B in vB_pair
    assert set(vA_pair).isdisjoint(vB_pair)

    Z_A = B_ops[u_A]
    X_A = A_ops[e_A_idx]
    Y_A = _pauli_scale(_pauli_mul(Z_A, X_A), 3)

    Z_B = B_ops[u_B]
    X_B = A_ops[e_B_idx]
    Y_B = _pauli_scale(_pauli_mul(Z_B, X_B), 3)

    sig_A = (X_A, Y_A, Z_A)
    sig_B = (X_B, Y_B, Z_B)

    su2_viol = 0
    for wing in (sig_A, sig_B):
        for op in wing:
            if not _pauli_is_hermitian_involutory(op):
                su2_viol += 1
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            if _pauli_mul(wing[a], wing[b]) != _pauli_scale(wing[c], 1):
                su2_viol += 1
            if _pauli_mul(wing[b], wing[a]) != _pauli_scale(wing[c], 3):
                su2_viol += 1
    assert su2_viol == 0

    micro_viol = sum(0 if _pauli_commutes(oa, ob) else 1 for oa in sig_A for ob in sig_B)
    assert micro_viol == 0

    plaq_viol = sum(0 if _pauli_commutes(op, wf) else 1 for op in sig_A + sig_B for wf in W_faces)
    torus_viol = sum(0 if _pauli_commutes(op, wt) else 1 for op in sig_A + sig_B for wt in W_torus)
    assert plaq_viol == 0 and torus_viol == 0

    all_stabs = W_faces + W_torus
    indep_stabs = [all_stabs[i] for i in bksf["indep_full_idx"]]
    stab_vecs = [_pauli_to_symp_int(s, E) for s in indep_stabs]
    dimer_vecs = [_pauli_to_symp_int(op, E) for op in (X_A, Z_A, X_B, Z_B)]
    rk_combined, _ = _gf2_rank_bitmasks(stab_vecs + dimer_vecs)
    assert rk_combined == len(indep_stabs) + 4

    return {
        "e_A_idx": e_A_idx,
        "e_B_idx": e_B_idx,
        "e_A_verts": vA_pair,
        "e_B_verts": vB_pair,
        "u_A": u_A,
        "u_B": u_B,
        "sig_A": sig_A,
        "sig_B": sig_B,
        "weights_A": tuple(_pauli_weight(op) for op in sig_A),
        "weights_B": tuple(_pauli_weight(op) for op in sig_B),
        "su2_symplectic_viol": su2_viol,
        "microcausality_symplectic_viol": micro_viol,
        "plaquette_gauge_viol": plaq_viol,
        "torus_gauge_viol": torus_viol,
        "rank_stabs_plus_dimers": rk_combined,
        "expected_rank_stabs_plus_dimers": len(indep_stabs) + 4,
    }


def _exact_stabilizer_reduction_with_dimers(
    n_qubits: int,
    indep_stabs: Sequence[Pauli],
    dimer_pair: Dict[str, Any],
    extra_check_ops: Sequence[Pauli] = (),
) -> Dict[str, Any]:
    """Exact F_2 symplectic Clifford reduction locking physical dimers to logical qubits 0 and 1."""
    k = len(indep_stabs)
    n_log = n_qubits - k
    dim_symp = 2 * n_qubits
    mask_q = (1 << n_qubits) - 1

    X_A, _, Z_A = dimer_pair["sig_A"]
    X_B, _, Z_B = dimer_pair["sig_B"]

    stab_vecs = [_pauli_to_symp_int(s, n_qubits) for s in indep_stabs]
    m_rows: List[int] = []
    for sv in stab_vecs:
        x_s, z_s = sv & mask_q, sv >> n_qubits
        m_rows.append(z_s | (x_s << n_qubits))

    rref = list(m_rows)
    piv_cols: List[int] = []
    row_i = 0
    for col in range(dim_symp):
        piv = None
        for r in range(row_i, k):
            if (rref[r] >> col) & 1:
                piv = r
                break
        if piv is None:
            continue
        rref[row_i], rref[piv] = rref[piv], rref[row_i]
        for r in range(k):
            if r != row_i and ((rref[r] >> col) & 1):
                rref[r] ^= rref[row_i]
        piv_cols.append(col)
        row_i += 1
    assert len(piv_cols) == k

    piv_set = set(piv_cols)
    free_cols = [c for c in range(dim_symp) if c not in piv_set]
    cent_basis: List[int] = []
    for fc in free_cols:
        vec = 1 << fc
        for r_idx, pc in enumerate(piv_cols):
            if (rref[r_idx] >> fc) & 1:
                vec |= 1 << pc
        cent_basis.append(vec)
    assert len(cent_basis) == dim_symp - k

    def _vec_to_herm_pauli(sv: int) -> Pauli:
        return (sv & mask_q, sv >> n_qubits, 0)

    log_X: List[Pauli] = [X_A, X_B]
    log_Z: List[Pauli] = [Z_A, Z_B]
    log_X_vec: List[int] = [_pauli_to_symp_int(X_A, n_qubits), _pauli_to_symp_int(X_B, n_qubits)]
    log_Z_vec: List[int] = [_pauli_to_symp_int(Z_A, n_qubits), _pauli_to_symp_int(Z_B, n_qubits)]

    pool: List[int] = []
    for v in cent_basis:
        for lx, lz in zip(log_X_vec, log_Z_vec):
            if _symp_dot_int(v, lz, n_qubits):
                v ^= lx
            if _symp_dot_int(v, lx, n_qubits):
                v ^= lz
        if v:
            pool.append(v)

    while len(log_X_vec) < n_log:
        found = None
        for i in range(len(pool)):
            vi = pool[i]
            if vi == 0:
                continue
            for j in range(i + 1, len(pool)):
                vj = pool[j]
                if vj != 0 and _symp_dot_int(vi, vj, n_qubits) == 1:
                    found = (vi, vj)
                    break
            if found is not None:
                break
        assert found is not None
        lx, lz = found
        log_X_vec.append(lx)
        log_Z_vec.append(lz)
        log_X.append(_vec_to_herm_pauli(lx))
        log_Z.append(_vec_to_herm_pauli(lz))
        new_pool: List[int] = []
        for v in pool:
            if _symp_dot_int(v, lz, n_qubits):
                v ^= lx
            if _symp_dot_int(v, lx, n_qubits):
                v ^= lz
            if v:
                new_pool.append(v)
        pool = new_pool

    for a in range(n_log):
        assert _pauli_is_hermitian_involutory(log_X[a])
        assert _pauli_is_hermitian_involutory(log_Z[a])
        for b in range(n_log):
            assert _pauli_symp_inner(log_X[a], log_X[b]) == 0
            assert _pauli_symp_inner(log_Z[a], log_Z[b]) == 0
            assert _pauli_symp_inner(log_X[a], log_Z[b]) == (1 if a == b else 0)
        for s in indep_stabs:
            assert _pauli_commutes(log_X[a], s) and _pauli_commutes(log_Z[a], s)

    stab_piv: Dict[int, Tuple[int, int]] = {}
    for j, sv in enumerate(stab_vecs):
        v = sv
        cm = 1 << j
        while v:
            msb = v.bit_length() - 1
            if msb in stab_piv:
                pv, pcm = stab_piv[msb]
                v ^= pv
                cm ^= pcm
            else:
                stab_piv[msb] = (v, cm)
                break

    def _reduce_op(op: Pauli) -> Tuple[Pauli, int]:
        sv = _pauli_to_symp_int(op, n_qubits)
        lx_bits = 0
        lz_bits = 0
        recon = PAULI_ID
        for a in range(n_log):
            xa = _symp_dot_int(sv, log_Z_vec[a], n_qubits)
            za = _symp_dot_int(sv, log_X_vec[a], n_qubits)
            if xa:
                lx_bits |= 1 << a
                recon = _pauli_mul(recon, log_X[a])
            if za:
                lz_bits |= 1 << a
                recon = _pauli_mul(recon, log_Z[a])
            if xa and za:
                recon = _pauli_scale(recon, 1)
        rem_vec = sv ^ _pauli_to_symp_int(recon, n_qubits)
        stab_mask = 0
        v = rem_vec
        while v:
            msb = v.bit_length() - 1
            assert msb in stab_piv
            pv, pcm = stab_piv[msb]
            v ^= pv
            stab_mask ^= pcm
        for j in range(k):
            if (stab_mask >> j) & 1:
                recon = _pauli_mul(recon, indep_stabs[j])
        assert recon[0] == op[0] and recon[1] == op[1]
        q_diff = (op[2] - recon[2]) & 3
        assert _pauli_scale(recon, q_diff) == op
        return (lx_bits, lz_bits, q_diff), stab_mask

    reduced_extra = [_reduce_op(op) for op in extra_check_ops]
    return {
        "n_qubits": n_qubits,
        "k_stabs": k,
        "n_log": n_log,
        "log_X": log_X,
        "log_Z": log_Z,
        "reduce_op": _reduce_op,
        "reduced_extra": reduced_extra,
    }


def _apply_pauli_statevec(p: Pauli, psi: np.ndarray) -> np.ndarray:
    x_bits, z_bits, q_pow = p
    dim = len(psi)
    idx = np.arange(dim, dtype=np.int64)
    src = idx ^ x_bits
    if z_bits:
        masked = src & z_bits
        parity = np.zeros(dim, dtype=np.int64)
        m_tmp = z_bits
        while m_tmp:
            lsb = m_tmp & -m_tmp
            parity ^= (masked & lsb) != 0
            m_tmp ^= lsb
        signs: Any = np.where(parity == 0, 1.0, -1.0)
    else:
        signs = 1.0
    total_i = (q_pow + (x_bits & z_bits).bit_count()) & 3
    phase = (1.0, 1.0j, -1.0, -1.0j)[total_i]
    return (phase * signs) * psi[src]


def _run_deutsch_hayden_benchmark(
    label: str,
    n_log_for_full_vec: Optional[int] = None,
    reduced_W_faces: Sequence[Pauli] = (),
    reduced_W_torus: Sequence[Pauli] = (),
    cross_check_opbank_chsh: bool = False,
) -> Dict[str, Any]:
    """Exact Deutsch-Hayden Heisenberg descriptor benchmark on the 4D physical W_f = +1
    2-qubit factor C^2_A (x) C^2_B (and optionally full 2^{n_log}-dim H_phys).
    """
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    I4 = np.eye(4, dtype=complex)

    sig_A4 = (np.kron(X2, I2), np.kron(Y2, I2), np.kron(Z2, I2))
    sig_B4 = (np.kron(I2, X2), np.kron(I2, Y2), np.kron(I2, Z2))

    su2_err_A = max(
        max(
            float(np.linalg.norm(sig_A4[a] @ sig_A4[b] - sig_A4[b] @ sig_A4[a] - 2.0j * sig_A4[c])),
            float(np.linalg.norm(sig_A4[a] @ sig_A4[a] - I4)),
        )
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    )
    su2_err_B = max(
        max(
            float(np.linalg.norm(sig_B4[a] @ sig_B4[b] - sig_B4[b] @ sig_B4[a] - 2.0j * sig_B4[c])),
            float(np.linalg.norm(sig_B4[a] @ sig_B4[a] - I4)),
        )
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    )
    micro_err_4 = max(
        float(np.linalg.norm(sig_A4[a] @ sig_B4[b] - sig_B4[b] @ sig_A4[a]))
        for a in range(3)
        for b in range(3)
    )
    assert su2_err_A == 0.0 and su2_err_B == 0.0 and micro_err_4 == 0.0

    psi_ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    H_A = (sig_A4[0] + sig_A4[2]) / math.sqrt(2.0)
    CNOT_AB = 0.5 * (I4 + sig_A4[2]) + 0.5 * (I4 - sig_A4[2]) @ sig_B4[0]
    U_prep = sig_B4[2] @ sig_B4[0] @ CNOT_AB @ H_A
    U_prep_dag = U_prep.conj().T
    assert float(np.linalg.norm(U_prep_dag @ U_prep - I4)) < 1e-15

    psi_sing = U_prep @ psi_ref
    S_tot_sq = 1.5 * I4 + 0.5 * sum(sig_A4[k] @ sig_B4[k] for k in range(3))
    singlet_spin_err = float(np.linalg.norm(S_tot_sq @ psi_sing))
    assert singlet_spin_err < 1e-14

    qA0 = tuple(U_prep_dag @ s @ U_prep for s in sig_A4)
    qB0 = tuple(U_prep_dag @ s @ U_prep for s in sig_B4)

    def _u_wing(sig_y: np.ndarray, angle: float) -> np.ndarray:
        return math.cos(0.5 * angle) * I4 + 1.0j * math.sin(0.5 * angle) * sig_y

    def _evolve_global(alpha: float, beta: float) -> Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
        U_tot = _u_wing(sig_A4[1], alpha) @ _u_wing(sig_B4[1], beta) @ U_prep
        U_dag = U_tot.conj().T
        return tuple(U_dag @ s @ U_tot for s in sig_A4), tuple(U_dag @ s @ U_tot for s in sig_B4)

    def _evolve_local_A(alpha: float) -> Tuple[np.ndarray, ...]:
        UA = _u_wing(qA0[1], alpha)
        return tuple(UA.conj().T @ qk @ UA for qk in qA0)

    def _evolve_local_B(beta: float) -> Tuple[np.ndarray, ...]:
        UB = _u_wing(qB0[1], beta)
        return tuple(UB.conj().T @ qk @ UB for qk in qB0)

    rng = np.random.default_rng(MASTER_SEED)
    chsh_pairs = [
        (CHSH_ANGLES["alpha0"], CHSH_ANGLES["beta0"]),
        (CHSH_ANGLES["alpha0"], CHSH_ANGLES["beta1"]),
        (CHSH_ANGLES["alpha1"], CHSH_ANGLES["beta0"]),
        (CHSH_ANGLES["alpha1"], CHSH_ANGLES["beta1"]),
    ]
    rand_pairs = [(float(a), float(b)) for a, b in rng.uniform(-math.pi, math.pi, size=(16, 2))]
    all_pairs = chsh_pairs + rand_pairs

    max_loc_A = 0.0
    max_loc_B = 0.0
    max_loc_vs_glob = 0.0
    max_sig_A = 0.0
    max_sig_B = 0.0
    max_corr_err = 0.0
    max_t_micro_err = 0.0
    chsh_corrs: List[float] = []

    for idx_p, (alpha, beta) in enumerate(all_pairs):
        qA_T, qB_T = _evolve_global(alpha, beta)
        qA_loc = _evolve_local_A(alpha)
        qB_loc = _evolve_local_B(beta)

        qA_T_alt, _ = _evolve_global(alpha, beta + 1.37192837)
        _, qB_T_alt = _evolve_global(alpha - 2.19481723, beta)

        for k in range(3):
            max_loc_A = max(max_loc_A, float(np.linalg.norm(qA_T[k] - qA_T_alt[k])))
            max_loc_B = max(max_loc_B, float(np.linalg.norm(qB_T[k] - qB_T_alt[k])))
            max_loc_vs_glob = max(
                max_loc_vs_glob,
                float(np.linalg.norm(qA_T[k] - qA_loc[k])),
                float(np.linalg.norm(qB_T[k] - qB_loc[k])),
            )
            max_sig_A = max(max_sig_A, abs(float(np.real(np.vdot(psi_ref, qA_T[k] @ psi_ref)))))
            max_sig_B = max(max_sig_B, abs(float(np.real(np.vdot(psi_ref, qB_T[k] @ psi_ref)))))

        max_t_micro_err = max(
            max_t_micro_err,
            float(np.linalg.norm(qA_T[2] @ qB_T[2] - qB_T[2] @ qA_T[2])),
        )
        e_ab = float(np.real(np.vdot(psi_ref, (qA_T[2] @ qB_T[2]) @ psi_ref)))
        max_corr_err = max(max_corr_err, abs(e_ab - (-math.cos(alpha - beta))))
        if idx_p < 4:
            chsh_corrs.append(e_ab)

    S_chsh = sum(s * e for s, e in zip(CHSH_SIGNS, chsh_corrs))
    tsirelson_err = abs(abs(S_chsh) - 2.0 * math.sqrt(2.0))

    assert max_loc_A < 1e-14
    assert max_loc_B < 1e-14
    assert max_loc_vs_glob < 1e-14
    assert max_sig_A < 1e-14
    assert max_sig_B < 1e-14
    assert max_corr_err < 1e-14
    assert max_t_micro_err < 1e-14
    assert tsirelson_err < 1e-14

    opbank_chsh_fro_err: Optional[float] = None
    opbank_chsh_spec_err: Optional[float] = None
    if cross_check_opbank_chsh:
        A0_op = _evolve_local_A(CHSH_ANGLES["alpha0"])[2]
        A1_op = _evolve_local_A(CHSH_ANGLES["alpha1"])[2]
        B0_op = _evolve_local_B(CHSH_ANGLES["beta0"])[2]
        B1_op = _evolve_local_B(CHSH_ANGLES["beta1"])[2]
        B_dh = A0_op @ (B0_op + B1_op) + A1_op @ (B0_op - B1_op)
        B_schrod_aligned = U_prep @ (-B_dh) @ U_prep_dag
        B_bank = operator_bank.tkel_antipodal_dh_chsh_4(0.0, 0.0)
        opbank_chsh_fro_err = float(np.linalg.norm(B_schrod_aligned - B_bank))
        ev_dh = np.sort(np.linalg.eigvalsh(0.5 * (B_dh + B_dh.conj().T)))
        ev_bk = np.sort(np.linalg.eigvalsh(0.5 * (B_bank + B_bank.conj().T)))
        opbank_chsh_spec_err = float(np.max(np.abs(ev_dh - ev_bk)))
        assert opbank_chsh_fro_err < 1e-14
        assert opbank_chsh_spec_err < 1e-14

    full_vec_report: Optional[Dict[str, Any]] = None
    if n_log_for_full_vec is not None:
        dim_full = 1 << n_log_for_full_vec
        psi0_full = np.zeros(dim_full, dtype=complex)
        psi0_full[0] = 1.0

        pXA: Pauli = (1 << 0, 0, 0)
        pYA: Pauli = (1 << 0, 1 << 0, 0)
        pZA: Pauli = (0, 1 << 0, 0)
        pXB: Pauli = (1 << 1, 0, 0)
        pYB: Pauli = (1 << 1, 1 << 1, 0)
        pZB: Pauli = (0, 1 << 1, 0)

        def _apply_u_prep(vec: np.ndarray) -> np.ndarray:
            v1 = (_apply_pauli_statevec(pXA, vec) + _apply_pauli_statevec(pZA, vec)) / math.sqrt(2.0)
            zv1 = _apply_pauli_statevec(pZA, v1)
            v2 = 0.5 * (v1 + zv1) + _apply_pauli_statevec(pXB, 0.5 * (v1 - zv1))
            return _apply_pauli_statevec(pZB, _apply_pauli_statevec(pXB, v2))

        def _apply_u_prep_dag(vec: np.ndarray) -> np.ndarray:
            v1 = _apply_pauli_statevec(pXB, _apply_pauli_statevec(pZB, vec))
            zv1 = _apply_pauli_statevec(pZA, v1)
            v2 = 0.5 * (v1 + zv1) + _apply_pauli_statevec(pXB, 0.5 * (v1 - zv1))
            return (_apply_pauli_statevec(pXA, v2) + _apply_pauli_statevec(pZA, v2)) / math.sqrt(2.0)

        def _apply_rot_y(pY: Pauli, angle: float, vec: np.ndarray) -> np.ndarray:
            return math.cos(0.5 * angle) * vec + 1.0j * math.sin(0.5 * angle) * _apply_pauli_statevec(pY, vec)

        def _apply_q_heis(alpha: float, beta: float, op_p: Pauli, vec: np.ndarray) -> np.ndarray:
            w = _apply_rot_y(pYA, alpha, _apply_rot_y(pYB, beta, _apply_u_prep(vec)))
            w = _apply_pauli_statevec(op_p, w)
            return _apply_u_prep_dag(_apply_rot_y(pYB, -beta, _apply_rot_y(pYA, -alpha, w)))

        psi_phys_sing = _apply_u_prep(psi0_full)
        wf_eig_err = 0.0
        for wf_red in reduced_W_faces:
            wf_eig_err = max(
                wf_eig_err,
                float(np.linalg.norm(_apply_pauli_statevec(wf_red, psi_phys_sing) - psi_phys_sing)),
            )
        wt_eig_err = 0.0
        for wt_red in reduced_W_torus:
            wt_eig_err = max(
                wt_eig_err,
                float(np.linalg.norm(_apply_pauli_statevec(wt_red, psi_phys_sing) - psi_phys_sing)),
            )
        assert wf_eig_err == 0.0 and wt_eig_err == 0.0

        full_loc_err = 0.0
        full_sig_err = 0.0
        full_corr_err = 0.0
        full_chsh_corrs: List[float] = []
        for idx_p, (alpha, beta) in enumerate(all_pairs):
            qAz_v1 = _apply_q_heis(alpha, beta, pZA, psi0_full)
            qAz_v2 = _apply_q_heis(alpha, beta + 1.37192837, pZA, psi0_full)
            qBz_v1 = _apply_q_heis(alpha, beta, pZB, psi0_full)
            full_loc_err = max(full_loc_err, float(np.linalg.norm(qAz_v1 - qAz_v2)))
            full_sig_err = max(
                full_sig_err,
                abs(float(np.real(np.vdot(psi0_full, qAz_v1)))),
                abs(float(np.real(np.vdot(psi0_full, qBz_v1)))),
            )
            e_full = float(np.real(np.vdot(qAz_v1, qBz_v1)))
            full_corr_err = max(full_corr_err, abs(e_full - (-math.cos(alpha - beta))))
            if idx_p < 4:
                full_chsh_corrs.append(e_full)
        S_full = sum(s * e for s, e in zip(CHSH_SIGNS, full_chsh_corrs))
        assert full_loc_err < 1e-14
        assert full_sig_err < 1e-14
        assert full_corr_err < 1e-14
        assert abs(S_full - S_chsh) < 1e-14
        full_vec_report = {
            "dim_H_phys": dim_full,
            "wf_plus1_eig_err": wf_eig_err,
            "wt_plus1_eig_err": wt_eig_err,
            "full_locality_err": full_loc_err,
            "full_signaling_err": full_sig_err,
            "full_recomb_err": full_corr_err,
            "S_chsh_full": float(S_full),
            "S_chsh_4D_vs_full_diff": float(abs(S_full - S_chsh)),
        }

    return {
        "label": label,
        "classification": "DIAGNOSTIC_COMPARISON_MODEL",
        "su2_4d_err_A": su2_err_A,
        "su2_4d_err_B": su2_err_B,
        "microcausality_4d_err": micro_err_4,
        "singlet_spin_err": singlet_spin_err,
        "n_angle_pairs": len(all_pairs),
        "max_locality_err_A": max_loc_A,
        "max_locality_err_B": max_loc_B,
        "max_local_vs_global_err": max_loc_vs_glob,
        "max_signaling_A": max_sig_A,
        "max_signaling_B": max_sig_B,
        "max_t_microcausality_err": max_t_micro_err,
        "max_correlator_err": max_corr_err,
        "S_chsh": float(S_chsh),
        "abs_S_chsh": float(abs(S_chsh)),
        "tsirelson_err": float(tsirelson_err),
        "opbank_chsh_fro_err": opbank_chsh_fro_err,
        "opbank_chsh_spec_err": opbank_chsh_spec_err,
        "full_H_phys_check": full_vec_report,
    }


def _build_tkel1_complex() -> Dict[str, Any]:
    """Reconstruct exact periodic [0,4)^3 dual-Kelvin complex T_Kel(1) = (12, 24, 14, 2)."""
    N = 4
    cell_centers = [(0, 0, 0), (2, 2, 2)]
    to_offsets = sorted(
        {
            (sx * p[0], sy * p[1], sz * p[2])
            for p in permutations((2, 1, 0))
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        }
    )
    assert len(to_offsets) == 24

    vset = {
        ((cx + dx) % N, (cy + dy) % N, (cz + dz) % N)
        for cx, cy, cz in cell_centers
        for dx, dy, dz in to_offsets
    }
    verts = sorted(vset)
    v_idx = {v: i for i, v in enumerate(verts)}
    assert len(verts) == 12

    edges_set = set()
    for i, u in enumerate(verts):
        for j in range(i + 1, len(verts)):
            w = verts[j]
            d2 = sum(min(abs(u[k] - w[k]), N - abs(u[k] - w[k])) ** 2 for k in range(3))
            if d2 == 2:
                edges_set.add((i, j))
    edges = sorted(edges_set)
    e_idx = {e: i for i, e in enumerate(edges)}
    assert len(edges) == 24

    bd1 = np.zeros((12, 24), dtype=float)
    for ei, (u, v) in enumerate(edges):
        bd1[u, ei] = -1.0
        bd1[v, ei] = +1.0

    std_faces: List[Tuple[str, Tuple[int, int, int], List[Tuple[int, int, int]]]] = []
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3
        for sgn in (1, -1):
            center_off = [0, 0, 0]
            center_off[ax] = 2 * sgn
            loop_2d = (
                [(1, 0), (0, 1), (-1, 0), (0, -1)]
                if sgn == 1
                else [(1, 0), (0, -1), (-1, 0), (0, 1)]
            )
            f_verts = []
            for db, dc in loop_2d:
                pt = [0, 0, 0]
                pt[ax], pt[b], pt[c] = 2 * sgn, db, dc
                f_verts.append(tuple(pt))
            std_faces.append(("sq", tuple(center_off), f_verts))

    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                f_verts = [
                    (2 * sx, sy, 0),
                    (sx, 2 * sy, 0),
                    (0, 2 * sy, sz),
                    (0, sy, 2 * sz),
                    (sx, 0, 2 * sz),
                    (2 * sx, 0, sz),
                ]
                if sx * sy * sz < 0:
                    f_verts.reverse()
                std_faces.append(("hex", (sx, sy, sz), f_verts))
    assert len(std_faces) == 14

    def _canon_cyc(cyc: List[int]) -> Tuple[Tuple[int, ...], int]:
        m = len(cyc)
        mp = min(range(m), key=lambda k: cyc[k])
        rot = cyc[mp:] + cyc[:mp]
        if rot[1] < rot[-1]:
            return tuple(rot), +1
        return tuple([rot[0]] + list(reversed(rot[1:]))), -1

    face_map: Dict[Tuple[int, int, int], int] = {}
    face_types: List[str] = []
    face_cycles: List[Tuple[int, ...]] = []
    cell_face_lists: List[List[int]] = []
    cell_face_ori: List[List[Tuple[int, int]]] = []

    for cx, cy, cz in cell_centers:
        c_list: List[int] = []
        c_ori: List[Tuple[int, int]] = []
        for ftype, (ox, oy, oz), f_offs in std_faces:
            fc = ((cx + ox) % N, (cy + oy) % N, (cz + oz) % N)
            cyc = [v_idx[((cx + dx) % N, (cy + dy) % N, (cz + dz) % N)] for dx, dy, dz in f_offs]
            ccyc, ori = _canon_cyc(cyc)
            if fc not in face_map:
                face_map[fc] = len(face_cycles)
                face_types.append(ftype)
                face_cycles.append(ccyc)
            else:
                assert face_cycles[face_map[fc]] == ccyc
            fi = face_map[fc]
            c_list.append(fi)
            c_ori.append((fi, ori))
        cell_face_lists.append(c_list)
        cell_face_ori.append(c_ori)

    assert len(face_cycles) == 14
    assert sum(1 for ft in face_types if ft == "sq") == 6
    assert sum(1 for ft in face_types if ft == "hex") == 8

    bd3 = np.zeros((14, 2), dtype=int)
    for ci, c_ori in enumerate(cell_face_ori):
        for fi, ori in c_ori:
            bd3[fi, ci] += ori

    base_pts = [(0, 2, 1), (1, 2, 0), (2, 1, 0), (3, 2, 0)]
    torus_loops: List[Tuple[int, ...]] = []
    for axis in range(3):
        cyc = []
        for x, y, z in base_pts:
            p = (x, y, z) if axis == 0 else ((z, x, y) if axis == 1 else (y, z, x))
            cyc.append(v_idx[p])
        torus_loops.append(tuple(cyc))

    return {
        "V": 12,
        "E": 24,
        "F": 14,
        "C": 2,
        "verts": verts,
        "v_idx": v_idx,
        "edges": edges,
        "e_idx": e_idx,
        "bd1": bd1,
        "bd3": bd3,
        "face_types": face_types,
        "face_cycles": face_cycles,
        "cell_face_lists": cell_face_lists,
        "torus_loops": torus_loops,
    }


def _run_part_b1_and_b2() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Part B1 (T_Kel(1) 24-edge BKSF algebra) and Part B2 (gauge-invariant W_f=+1 DH)."""
    tkel = _build_tkel1_complex()
    bd1 = tkel["bd1"]
    p_cyc_local = np.eye(24, dtype=float) - bd1.T @ np.linalg.pinv(bd1 @ bd1.T) @ bd1
    p_cyc_bank = operator_bank.tkel_bulk_z2_cycle_projector_24()
    tr_p_cyc = float(np.real(np.trace(p_cyc_bank)))
    bank_err = float(np.linalg.norm(p_cyc_local - p_cyc_bank))
    assert abs(tr_p_cyc - 13.0) < 1e-13
    assert bank_err < 1e-14

    bksf = _exact_bksf_on_complex(
        V=12,
        edges=tkel["edges"],
        face_cycles=tkel["face_cycles"],
        cell_face_lists=tkel["cell_face_lists"],
        torus_cycles=tkel["torus_loops"],
        expected_deg=4,
    )
    assert bksf["wt_B_min"] == 4 and bksf["wt_B_max"] == 4
    assert bksf["wt_A_max"] <= 7
    assert bksf["rank_plaq"] == 10 and bksf["syzygy_dim"] == 4 and bksf["syzygy_plus_i"] == 4
    assert bksf["rank_full"] == 13 and bksf["n_logical_qubits"] == 11

    bd3 = tkel["bd3"]
    for ci in range(2):
        prod_hex = PAULI_ID
        for fi in range(14):
            if bd3[fi, ci] % 2 != 0:
                prod_hex = _pauli_mul(prod_hex, bksf["W_faces"][fi])
        assert prod_hex == PAULI_ID

    edge_touching_faces: List[int] = [0] * 24
    for cyc in tkel["face_cycles"]:
        m = len(cyc)
        for k in range(m):
            u, v = cyc[k], cyc[(k + 1) % m]
            ek = (min(u, v), max(u, v))
            edge_touching_faces[tkel["e_idx"][ek]] += 1
    assert all(c == 3 for c in edge_touching_faces)

    bare_X_wf_viol_per_edge: List[int] = []
    bare_Z_wf_viol_per_edge: List[int] = []
    for ei in range(24):
        bare_Xe: Pauli = (1 << ei, 0, 0)
        bare_Ze: Pauli = (0, 1 << ei, 0)
        bare_X_wf_viol_per_edge.append(
            sum(0 if _pauli_commutes(bare_Xe, wf) else 1 for wf in bksf["W_faces"])
        )
        bare_Z_wf_viol_per_edge.append(
            sum(0 if _pauli_commutes(bare_Ze, wf) else 1 for wf in bksf["W_faces"])
        )
    assert all(v == 3 for v in bare_Z_wf_viol_per_edge)
    n_bare_X_viol_edges = sum(1 for v in bare_X_wf_viol_per_edge if v > 0)
    nonzero_bare_X_viols = [v for v in bare_X_wf_viol_per_edge if v > 0]
    assert n_bare_X_viol_edges == 21
    assert min(nonzero_bare_X_viols) == 3 and max(nonzero_bare_X_viols) == 7

    report_b1 = {
        "classification": "EXACT_ALGEBRAIC_TOPOLOGY",
        "V": 12,
        "E": 24,
        "F": 14,
        "C": 2,
        "tr_p_cycle_bank": tr_p_cyc,
        "p_cycle_bank_err": bank_err,
        "wt_B_range": [bksf["wt_B_min"], bksf["wt_B_max"]],
        "wt_A_range": [bksf["wt_A_min"], bksf["wt_A_max"]],
        "wt_W_range": [bksf["wt_W_min"], bksf["wt_W_max"]],
        "car_AB_viol": bksf["car_AB_viol"],
        "car_AA_viol": bksf["car_AA_viol"],
        "viol_BWf": bksf["viol_BWf"],
        "viol_AWf": bksf["viol_AWf"],
        "viol_WfWf": bksf["viol_WfWf"],
        "viol_BWt": bksf["viol_BWt"],
        "viol_AWt": bksf["viol_AWt"],
        "bianchi_verified": bksf["bianchi_verified"],
        "rank_plaq": bksf["rank_plaq"],
        "syzygy_dim": bksf["syzygy_dim"],
        "syzygy_plus_i": bksf["syzygy_plus_i"],
        "rank_full": bksf["rank_full"],
        "n_logical_qubits": bksf["n_logical_qubits"],
        "bare_Z_wf_viol_all_edges": 3,
        "bare_X_violating_edge_count": n_bare_X_viol_edges,
        "bare_X_wf_viol_nonzero_range": [min(nonzero_bare_X_viols), max(nonzero_bare_X_viols)],
    }

    verts = tkel["verts"]
    edges = tkel["edges"]

    def _pdist2(p: Tuple[int, int, int], q: Tuple[int, int, int]) -> int:
        return sum(min(abs(p[k] - q[k]), 4 - abs(p[k] - q[k])) ** 2 for k in range(3))

    best_dimer = None
    for ea, (ua, va) in enumerate(edges):
        for eb in range(ea + 1, 24):
            ub, vb = edges[eb]
            if not {ua, va}.isdisjoint({ub, vb}):
                continue
            min_d2 = min(_pdist2(verts[x], verts[y]) for x in (ua, va) for y in (ub, vb))
            sum_d2 = sum(_pdist2(verts[x], verts[y]) for x in (ua, va) for y in (ub, vb))
            star_disj = set(bksf["local_ord"][ua]).isdisjoint(bksf["local_ord"][ub])
            both_bare_viol = (bare_X_wf_viol_per_edge[ea] >= 3) and (bare_X_wf_viol_per_edge[eb] >= 3)
            key = (1 if star_disj else 0, 1 if both_bare_viol else 0, min_d2, sum_d2)
            if best_dimer is None or key > best_dimer[0]:
                best_dimer = (key, ea, eb, ua, ub)
    assert best_dimer is not None
    (star_disj_flag, both_bare_flag, min_d2, sum_d2), e_A_idx, e_B_idx, u_A, u_B = best_dimer
    assert star_disj_flag == 1 and both_bare_flag == 1

    dimer = _build_physical_dimer_pair(bksf, e_A_idx, e_B_idx, u_A, u_B)
    bare_viol_eA = bare_X_wf_viol_per_edge[e_A_idx]
    bare_viol_eB = bare_X_wf_viol_per_edge[e_B_idx]

    all_stabs = bksf["W_faces"] + bksf["W_torus"]
    indep_stabs = [all_stabs[i] for i in bksf["indep_full_idx"]]
    red = _exact_stabilizer_reduction_with_dimers(
        n_qubits=24,
        indep_stabs=indep_stabs,
        dimer_pair=dimer,
        extra_check_ops=bksf["W_faces"] + bksf["W_torus"],
    )
    reduced_Wf = [op for op, _ in red["reduced_extra"][:14]]
    reduced_Wt = [op for op, _ in red["reduced_extra"][14:]]
    assert all(op == PAULI_ID for op in reduced_Wf)
    assert all(op == PAULI_ID for op in reduced_Wt)

    red_sigA = [red["reduce_op"](op)[0] for op in dimer["sig_A"]]
    red_sigB = [red["reduce_op"](op)[0] for op in dimer["sig_B"]]
    assert red_sigA == [(1, 0, 0), (1, 1, 0), (0, 1, 0)]
    assert red_sigB == [(2, 0, 0), (2, 2, 0), (0, 2, 0)]

    dh = _run_deutsch_hayden_benchmark(
        label="T_Kel(1) 24-edge gauge-invariant W_f=+1 dimers",
        n_log_for_full_vec=11,
        reduced_W_faces=reduced_Wf,
        reduced_W_torus=reduced_Wt,
        cross_check_opbank_chsh=True,
    )

    report_b2 = {
        "classification": "DIAGNOSTIC_COMPARISON_MODEL",
        "dimer_e_A": list(dimer["e_A_verts"]),
        "dimer_e_B": list(dimer["e_B_verts"]),
        "u_A": int(u_A),
        "u_B": int(u_B),
        "min_vertex_d2": int(min_d2),
        "sum_vertex_d2": int(sum_d2),
        "weights_A": list(dimer["weights_A"]),
        "weights_B": list(dimer["weights_B"]),
        "bare_X_wf_viol_eA": int(bare_viol_eA),
        "bare_X_wf_viol_eB": int(bare_viol_eB),
        "plaquette_gauge_viol": int(dimer["plaquette_gauge_viol"]),
        "torus_gauge_viol": int(dimer["torus_gauge_viol"]),
        "commuting_plaquettes": 14,
        "commuting_torus_loops": 3,
        "su2_symplectic_viol": int(dimer["su2_symplectic_viol"]),
        "microcausality_symplectic_viol": int(dimer["microcausality_symplectic_viol"]),
        "dh_benchmark": dh,
    }
    return report_b1, report_b2


def _rot_axis_angle(axis: Sequence[float], theta: float) -> np.ndarray:
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    ux, uy, uz = u
    c, s = math.cos(theta), math.sin(theta)
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=float)
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(u, u)


def _periodic_min_dist(pts: np.ndarray, box_l: float, periodic_z: bool) -> float:
    if len(pts) < 2:
        return box_l
    diff = pts[:, None, :] - pts[None, :, :]
    diff[:, :, 0] -= box_l * np.round(diff[:, :, 0] / box_l)
    diff[:, :, 1] -= box_l * np.round(diff[:, :, 1] / box_l)
    if periodic_z:
        diff[:, :, 2] -= box_l * np.round(diff[:, :, 2] / box_l)
    d2 = np.sum(diff * diff, axis=2)
    np.fill_diagonal(d2, np.inf)
    return float(math.sqrt(float(np.min(d2))))


def _generate_bicrystal_seeds_nc16(
    theta_grain: float = 0.65,
    n_cells: int = 16,
    seed: int = 20260421,
    eps_perturb: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, float]:
    grid = np.arange(-5, 6, dtype=float)
    gx, gy, gz = np.meshgrid(grid, grid, grid, indexing="ij")
    c0 = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    raw_bcc = np.vstack([c0, c0 + 0.5])

    box_l = (n_cells / 2.0) ** (1.0 / 3.0)
    n_half = n_cells // 2
    scales = [1.0, 0.99, 1.01, 0.975, 1.025, 0.96, 1.04, 0.94, 1.06, 0.91, 1.09, 0.88, 1.12]
    t_vals = np.linspace(0.03, 0.97, 8)

    def _select_slab(z_low: float, z_high: float, rot: np.ndarray) -> np.ndarray:
        pts_rot = raw_bcc @ rot.T
        best_pts = None
        best_score = -1.0
        z_margin = 0.05
        for sc in scales:
            scaled = sc * pts_rot
            for tz in t_vals:
                z_sh = scaled[:, 2] + tz * sc + 0.5 * (z_low + z_high)
                zm = (z_sh >= z_low + z_margin) & (z_sh < z_high - z_margin)
                if not np.any(zm):
                    continue
                cz, zc = scaled[zm], z_sh[zm]
                for tx in t_vals:
                    x_sh = cz[:, 0] + tx * sc
                    xm = (x_sh >= 0.0) & (x_sh < box_l)
                    if int(np.sum(xm)) < n_half:
                        continue
                    cxz, xc, zc2 = cz[xm], x_sh[xm], zc[xm]
                    for ty in t_vals:
                        y_sh = cxz[:, 1] + ty * sc
                        ym = (y_sh >= 0.0) & (y_sh < box_l)
                        if int(np.sum(ym)) != n_half:
                            continue
                        cand = np.column_stack([xc[ym], y_sh[ym], zc2[ym]])
                        dmin = _periodic_min_dist(cand, box_l, periodic_z=False)
                        score = dmin - 0.15 * abs(sc - 1.0)
                        if score > best_score:
                            best_score = score
                            best_pts = cand
            if best_pts is not None and best_score > 0.52:
                break
        assert best_pts is not None
        return best_pts

    rot_a = _rot_axis_angle([0.12, -0.08, 1.0], -0.5 * theta_grain)
    rot_b = _rot_axis_angle([0.12, -0.08, 1.0], +0.5 * theta_grain)
    pts_a = _select_slab(0.0, 0.5 * box_l, rot_a)
    pts_b0 = _select_slab(0.5 * box_l, box_l, rot_b)

    best_b = pts_b0
    best_dmin = -1.0
    for dx in np.linspace(0.0, box_l, 8, endpoint=False):
        for dy in np.linspace(0.0, box_l, 8, endpoint=False):
            cb = pts_b0.copy()
            cb[:, 0] = (cb[:, 0] + dx) % box_l
            cb[:, 1] = (cb[:, 1] + dy) % box_l
            dmin = _periodic_min_dist(np.vstack([pts_a, cb]), box_l, periodic_z=True)
            if dmin > best_dmin:
                best_dmin = dmin
                best_b = cb

    pts = np.vstack([pts_a, best_b])
    rng = np.random.default_rng(seed + int(round(theta_grain * 1000)) + 17 * n_cells)
    pts = (pts + rng.uniform(-eps_perturb, eps_perturb, size=pts.shape)) % box_l
    grain_id = np.array([0] * n_half + [1] * n_half, dtype=int)
    return pts, grain_id, float(box_l)


def _tet_circumcenter_and_vol(coords: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
    p0 = coords[0]
    a, b, c = coords[1] - p0, coords[2] - p0, coords[3] - p0
    mat = np.vstack([a, b, c])
    det = float(np.linalg.det(mat))
    if abs(det) < 1e-12:
        return None, 0.0
    rhs = 0.5 * np.array([np.dot(a, a), np.dot(b, b), np.dot(c, c)], dtype=float)
    return p0 + np.linalg.solve(mat, rhs), det / 6.0


def _canon_simplex(
    verts: Sequence[Tuple[int, Tuple[int, int, int]]],
) -> Tuple[Tuple[Tuple[int, Tuple[int, int, int]], ...], Tuple[int, int, int]]:
    arr = sorted(verts, key=lambda x: x[0])
    m0 = arr[0][1]
    canon = tuple((s, (m[0] - m0[0], m[1] - m0[1], m[2] - m0[2])) for s, m in arr)
    return canon, m0


def _build_periodic_bicrystal_voronoi(
    n_cells: int = 16,
    theta_grain: float = 0.65,
) -> Dict[str, Any]:
    """Build exact 3D periodic Voronoi dual 3-complex for the rotated BCC bicrystal."""
    pts, grain_id, box_l = _generate_bicrystal_seeds_nc16(theta_grain=theta_grain, n_cells=n_cells)
    n_sites = len(pts)

    shifts = [(mx, my, mz) for mx in (-1, 0, 1) for my in (-1, 0, 1) for mz in (-1, 0, 1)]
    tiled_pts = []
    tiled_meta: List[Tuple[int, Tuple[int, int, int]]] = []
    for mx, my, mz in shifts:
        tiled_pts.append(pts + np.array([mx, my, mz], dtype=float) * box_l)
        for s in range(n_sites):
            tiled_meta.append((s, (mx, my, mz)))
    tiled_arr = np.vstack(tiled_pts)

    tri = Delaunay(tiled_arr)
    bary = np.mean(tiled_arr[tri.simplices], axis=1)
    cand = tri.simplices[np.all((bary >= -0.6 * box_l) & (bary <= 1.6 * box_l), axis=1)]

    canon_tets: Dict[Tuple[Tuple[int, Tuple[int, int, int]], ...], Dict[str, Any]] = {}
    for simplex in cand:
        cc, _ = _tet_circumcenter_and_vol(tiled_arr[simplex])
        if cc is None:
            continue
        if not (0.0 <= cc[0] < box_l and 0.0 <= cc[1] < box_l and 0.0 <= cc[2] < box_l):
            continue
        verts = [tiled_meta[int(idx)] for idx in simplex]
        assert len({v[0] for v in verts}) == 4
        ct, _ = _canon_simplex(verts)
        if ct in canon_tets:
            continue
        c_coords = np.array([pts[s] + np.array(m, dtype=float) * box_l for s, m in ct], dtype=float)
        cc_c, svol_c = _tet_circumcenter_and_vol(c_coords)
        assert cc_c is not None
        canon_tets[ct] = {
            "cc_mod": cc_c % box_l,
            "vol": abs(svol_c),
            "orient": 1 if svol_c > 0.0 else -1,
            "sites": tuple(s for s, _ in ct),
        }

    tets_list = sorted(canon_tets.keys())
    V = len(tets_list)
    vol_err = abs(sum(canon_tets[t]["vol"] for t in tets_list) - box_l**3) / (box_l**3)
    assert vol_err < 1e-10

    tris_set = set()
    edges_set = set()
    for t in tets_list:
        for j in range(4):
            c_tri, _ = _canon_simplex(tuple(t[k] for k in range(4) if k != j))
            tris_set.add(c_tri)
        for a in range(4):
            for b in range(a + 1, 4):
                c_ed, _ = _canon_simplex((t[a], t[b]))
                edges_set.add(c_ed)

    tris_list = sorted(tris_set)
    edges_list = sorted(edges_set)
    tri_idx = {tr: i for i, tr in enumerate(tris_list)}
    edge_idx = {ed: i for i, ed in enumerate(edges_list)}

    E = len(tris_list)
    F = len(edges_list)
    C = n_sites
    assert V - E + F - C == 0

    d0 = np.zeros((E, V), dtype=int)
    for ti, t in enumerate(tets_list):
        ori = canon_tets[t]["orient"]
        for j in range(4):
            c_tri, _ = _canon_simplex(tuple(t[k] for k in range(4) if k != j))
            d0[tri_idx[c_tri], ti] += ori * (1 if (j % 2 == 0) else -1)

    d1 = np.zeros((F, E), dtype=int)
    for fi, tr in enumerate(tris_list):
        for j in range(3):
            c_ed, _ = _canon_simplex(tuple(tr[k] for k in range(3) if k != j))
            d1[edge_idx[c_ed], fi] += 1 if (j % 2 == 0) else -1

    d2 = np.zeros((C, F), dtype=int)
    for fi, ed in enumerate(edges_list):
        d2[ed[1][0], fi] += 1
        d2[ed[0][0], fi] -= 1

    assert int(np.max(np.abs(d1 @ d0))) == 0
    assert int(np.max(np.abs(d2 @ d1))) == 0

    raw_edge_ends: List[Tuple[int, int]] = []
    vor_edges: List[Tuple[int, int]] = []
    for ei in range(E):
        u = int(np.where(d0[ei] == -1)[0][0])
        v = int(np.where(d0[ei] == 1)[0][0])
        assert u != v
        raw_edge_ends.append((u, v))
        vor_edges.append((min(u, v), max(u, v)))
    assert len(set(vor_edges)) == E

    edge_perm = sorted(range(E), key=lambda ei: vor_edges[ei])
    vor_edges_sorted = [vor_edges[ei] for ei in edge_perm]
    old_to_new_e = {old_i: new_i for new_i, old_i in enumerate(edge_perm)}

    face_cycles: List[Tuple[int, ...]] = []
    for fi in range(F):
        nz = np.flatnonzero(d1[fi])
        nxt: Dict[int, int] = {}
        for ei in nz:
            u, v = raw_edge_ends[int(ei)]
            if int(d1[fi, ei]) == -1:
                u, v = v, u
            assert u not in nxt
            nxt[u] = v
        start = min(nxt.keys())
        cyc = [start]
        cur = nxt[start]
        while cur != start:
            cyc.append(cur)
            cur = nxt[cur]
        assert len(cyc) == len(nz)
        face_cycles.append(tuple(cyc))

    cell_face_lists = [[int(fi) for fi in np.flatnonzero(d2[ci])] for ci in range(C)]

    adj: List[List[Tuple[int, int]]] = [[] for _ in range(V)]
    for ei, (u, v) in enumerate(vor_edges_sorted):
        adj[u].append((v, ei))
        adj[v].append((u, ei))

    parent = [-1] * V
    depth = [-1] * V
    depth[0] = 0
    q_bfs: deque[int] = deque([0])
    tree_edges = set()
    while q_bfs:
        u = q_bfs.popleft()
        for w, ei in adj[u]:
            if depth[w] == -1:
                depth[w] = depth[u] + 1
                parent[w] = u
                tree_edges.add(ei)
                q_bfs.append(w)
    assert len(tree_edges) == V - 1

    face_edge_masks: List[int] = []
    for fi in range(F):
        mask = 0
        for old_ei in np.flatnonzero(d1[fi]):
            mask |= 1 << old_to_new_e[int(old_ei)]
        face_edge_masks.append(mask)
    piv_b1: Dict[int, int] = {}
    for fm in face_edge_masks:
        v = fm
        while v:
            msb = v.bit_length() - 1
            if msb in piv_b1:
                v ^= piv_b1[msb]
            else:
                piv_b1[msb] = v
                break

    e_lut = {ed: idx for idx, ed in enumerate(vor_edges_sorted)}
    torus_cycles: List[Tuple[int, ...]] = []
    for ei, (u, v) in enumerate(vor_edges_sorted):
        if ei in tree_edges:
            continue
        path_u: List[int] = []
        path_v: List[int] = []
        a, b = u, v
        while depth[a] > depth[b]:
            path_u.append(a)
            a = parent[a]
        while depth[b] > depth[a]:
            path_v.append(b)
            b = parent[b]
        while a != b:
            path_u.append(a)
            path_v.append(b)
            a = parent[a]
            b = parent[b]
        cyc = tuple(path_u + [a] + list(reversed(path_v)))
        cmask = 0
        for k in range(len(cyc)):
            p_v, q_v = cyc[k], cyc[(k + 1) % len(cyc)]
            cmask |= 1 << e_lut[(min(p_v, q_v), max(p_v, q_v))]
        rem = cmask
        while rem:
            msb = rem.bit_length() - 1
            if msb in piv_b1:
                rem ^= piv_b1[msb]
            else:
                piv_b1[msb] = rem
                torus_cycles.append(cyc)
                break
        if len(torus_cycles) == 3:
            break
    assert len(torus_cycles) == 3

    vert_coords = np.array([canon_tets[t]["cc_mod"] for t in tets_list], dtype=float)
    vert_grain_frac = np.array(
        [float(np.mean([grain_id[s] for s in canon_tets[t]["sites"]])) for t in tets_list],
        dtype=float,
    )
    return {
        "V": V,
        "E": E,
        "F": F,
        "C": C,
        "box_l": box_l,
        "grain_id": grain_id,
        "edges": vor_edges_sorted,
        "face_cycles": face_cycles,
        "cell_face_lists": cell_face_lists,
        "torus_cycles": torus_cycles,
        "vert_coords": vert_coords,
        "vert_grain_frac": vert_grain_frac,
        "vol_rel_err": vol_err,
    }


def _graph_distances(V: int, edges: Sequence[Tuple[int, int]], src: int) -> List[int]:
    adj: List[List[int]] = [[] for _ in range(V)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    dist = [-1] * V
    dist[src] = 0
    q: deque[int] = deque([src])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if dist[w] == -1:
                dist[w] = dist[u] + 1
                q.append(w)
    return dist


def _run_part_b3() -> Dict[str, Any]:
    """Part B3: Survival of gauge-invariant W_f = +1 BKSF local descriptors across
    (a) canonical 7-face pentagonal-prism seam cell & (b) genuine 218-edge rotated
    BCC Voronoi bicrystal (N_c = 16, theta = 0.65 rad).
    """
    # --- B3(a): Canonical Irregular 7-Face Pentagonal-Prism Seam Cell ---
    raw_edges_prism = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
        (5, 6), (6, 7), (7, 8), (8, 9), (9, 5),
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
    ]
    d0_prism = np.zeros((15, 10), dtype=float)
    for ei, (u, v) in enumerate(raw_edges_prism):
        d0_prism[ei, u] = -1.0
        d0_prism[ei, v] = +1.0
    p_cyc_prism = np.eye(15, dtype=float) - d0_prism @ np.linalg.pinv(d0_prism.T @ d0_prism) @ d0_prism.T
    p_cyc_prism_bank = operator_bank.seam_pentagonal_prism_cycle_projector_15()
    prism_bank_err = float(np.linalg.norm(p_cyc_prism - p_cyc_prism_bank))
    prism_tr = float(np.real(np.trace(p_cyc_prism_bank)))
    assert abs(prism_tr - 6.0) < 1e-13
    assert prism_bank_err < 1e-14

    edges_prism = sorted((min(u, v), max(u, v)) for u, v in raw_edges_prism)
    faces_prism = [
        (0, 1, 2, 3, 4),
        (5, 6, 7, 8, 9),
        (0, 1, 6, 5),
        (1, 2, 7, 6),
        (2, 3, 8, 7),
        (3, 4, 9, 8),
        (4, 0, 5, 9),
    ]
    bksf_prism = _exact_bksf_on_complex(
        V=10,
        edges=edges_prism,
        face_cycles=faces_prism,
        cell_face_lists=[list(range(7))],
        expected_deg=3,
    )
    assert bksf_prism["rank_plaq"] == 6 and bksf_prism["syzygy_dim"] == 1
    assert bksf_prism["bianchi_verified"] == 1 and bksf_prism["n_logical_qubits"] == 9

    eA_p = bksf_prism["e_idx"][(0, 1)]
    eB_p = bksf_prism["e_idx"][(7, 8)]
    dimer_prism = _build_physical_dimer_pair(bksf_prism, eA_p, eB_p, u_A=0, u_B=7)
    indep_stabs_p = [bksf_prism["W_faces"][i] for i in bksf_prism["indep_plaq_idx"]]
    red_p = _exact_stabilizer_reduction_with_dimers(
        n_qubits=15,
        indep_stabs=indep_stabs_p,
        dimer_pair=dimer_prism,
        extra_check_ops=bksf_prism["W_faces"],
    )
    reduced_Wf_p = [op for op, _ in red_p["reduced_extra"]]
    assert all(op == PAULI_ID for op in reduced_Wf_p)

    dh_prism = _run_deutsch_hayden_benchmark(
        label="Pentagonal-prism 15-edge gauge-invariant W_f=+1 dimers",
        n_log_for_full_vec=9,
        reduced_W_faces=reduced_Wf_p,
    )

    # --- B3(b): Genuine 3D Periodic Rotated BCC Voronoi Bicrystal (N_c=16, theta=0.65) ---
    bic = _build_periodic_bicrystal_voronoi(n_cells=16, theta_grain=0.65)
    V_b, E_b, F_b, C_b = bic["V"], bic["E"], bic["F"], bic["C"]
    face_len_dist = {
        str(k): int(v) for k, v in sorted(Counter(len(c) for c in bic["face_cycles"]).items())
    }
    cell_face_counts = sorted(int(len(fl)) for fl in bic["cell_face_lists"])
    n_irreg_cells = sum(1 for cf in cell_face_counts if cf != 14)
    irreg_frac = float(n_irreg_cells / C_b)
    assert irreg_frac > 0.50

    bksf_bic = _exact_bksf_on_complex(
        V=V_b,
        edges=bic["edges"],
        face_cycles=bic["face_cycles"],
        cell_face_lists=bic["cell_face_lists"],
        torus_cycles=bic["torus_cycles"],
        expected_deg=4,
    )
    assert bksf_bic["bianchi_verified"] == C_b
    assert bksf_bic["rank_plaq"] == E_b - (V_b - 1) - 3
    assert bksf_bic["rank_full"] == E_b - (V_b - 1)
    assert bksf_bic["n_logical_qubits"] == V_b - 1

    vgf = bic["vert_grain_frac"]
    vc = bic["vert_coords"]
    box_l = bic["box_l"]
    edges_b = bic["edges"]

    cand_A = [ei for ei, (u, v) in enumerate(edges_b) if vgf[u] == 0.0 and vgf[v] == 0.0]
    cand_B = [ei for ei, (u, v) in enumerate(edges_b) if vgf[u] == 1.0 and vgf[v] == 1.0]
    purity_label = "100% pure-grain interior dimers (4/4 grain-0 sites vs 4/4 grain-1 sites)"
    if not cand_A or not cand_B:
        cand_A = [ei for ei, (u, v) in enumerate(edges_b) if vgf[u] <= 0.25 and vgf[v] <= 0.25]
        cand_B = [ei for ei, (u, v) in enumerate(edges_b) if vgf[u] >= 0.75 and vgf[v] >= 0.75]
        purity_label = "grain-interior dimers (<=25% vs >=75% cross-grain sites)"
    assert cand_A and cand_B

    def _pdist_cont(p: np.ndarray, q: np.ndarray) -> float:
        d = p - q
        d -= box_l * np.round(d / box_l)
        return float(np.linalg.norm(d))

    best_seam_pair = None
    for ea in cand_A:
        ua, va = edges_b[ea]
        dists_ua = _graph_distances(V_b, edges_b, ua)
        for eb in cand_B:
            ub, vb = edges_b[eb]
            if not {ua, va}.isdisjoint({ub, vb}):
                continue
            hop_d = min(dists_ua[ub], dists_ua[vb])
            geom_d = min(_pdist_cont(vc[x], vc[y]) for x in (ua, va) for y in (ub, vb))
            dz = abs(0.5 * (vc[ua, 2] + vc[va, 2]) - 0.5 * (vc[ub, 2] + vc[vb, 2]))
            dz_per = min(dz, box_l - dz)
            score = (hop_d, geom_d, dz_per)
            if best_seam_pair is None or score > best_seam_pair[0]:
                best_seam_pair = (score, ea, eb, ua, ub)
    assert best_seam_pair is not None
    (hop_sep, geom_sep, dz_sep), eA_b, eB_b, uA_b, uB_b = best_seam_pair

    dimer_bic = _build_physical_dimer_pair(bksf_bic, eA_b, eB_b, u_A=uA_b, u_B=uB_b)
    all_stabs_b = bksf_bic["W_faces"] + bksf_bic["W_torus"]
    indep_stabs_b = [all_stabs_b[i] for i in bksf_bic["indep_full_idx"]]
    red_bic = _exact_stabilizer_reduction_with_dimers(
        n_qubits=E_b,
        indep_stabs=indep_stabs_b,
        dimer_pair=dimer_bic,
        extra_check_ops=bksf_bic["W_faces"] + bksf_bic["W_torus"],
    )
    reduced_Wf_b = [op for op, _ in red_bic["reduced_extra"][:F_b]]
    reduced_Wt_b = [op for op, _ in red_bic["reduced_extra"][F_b:]]
    assert all(op == PAULI_ID for op in reduced_Wf_b)
    assert all(op == PAULI_ID for op in reduced_Wt_b)
    assert [red_bic["reduce_op"](op)[0] for op in dimer_bic["sig_A"]] == [(1, 0, 0), (1, 1, 0), (0, 1, 0)]
    assert [red_bic["reduce_op"](op)[0] for op in dimer_bic["sig_B"]] == [(2, 0, 0), (2, 2, 0), (0, 2, 0)]

    dh_bic = _run_deutsch_hayden_benchmark(
        label="Rotated BCC Voronoi bicrystal (N_c=16, theta=0.65) 218-edge W_f=+1 dimers",
        n_log_for_full_vec=None,
    )

    return {
        "pentagonal_prism": {
            "classification_algebra": "EXACT_ALGEBRAIC_TOPOLOGY",
            "classification_dh": "DIAGNOSTIC_COMPARISON_MODEL",
            "V": 10,
            "E": 15,
            "F": 7,
            "C": 1,
            "tr_p_cyc_bank": prism_tr,
            "p_cyc_bank_err": prism_bank_err,
            "car_AB_viol": int(bksf_prism["car_AB_viol"]),
            "car_AA_viol": int(bksf_prism["car_AA_viol"]),
            "viol_BWf": int(bksf_prism["viol_BWf"]),
            "viol_AWf": int(bksf_prism["viol_AWf"]),
            "viol_WfWf": int(bksf_prism["viol_WfWf"]),
            "bianchi_verified": int(bksf_prism["bianchi_verified"]),
            "rank_plaq": int(bksf_prism["rank_plaq"]),
            "n_logical_qubits": int(bksf_prism["n_logical_qubits"]),
            "dimer_plaq_viol": int(dimer_prism["plaquette_gauge_viol"]),
            "dimer_micro_viol": int(dimer_prism["microcausality_symplectic_viol"]),
            "dh_benchmark": dh_prism,
        },
        "bicrystal_nc16_theta065": {
            "classification_algebra": "EXACT_ALGEBRAIC_TOPOLOGY",
            "classification_dh": "DIAGNOSTIC_COMPARISON_MODEL",
            "V": int(V_b),
            "E": int(E_b),
            "F": int(F_b),
            "C": int(C_b),
            "vol_rel_err": float(bic["vol_rel_err"]),
            "irregular_cells": int(n_irreg_cells),
            "irregular_fraction": irreg_frac,
            "cell_face_counts": cell_face_counts,
            "face_len_dist": face_len_dist,
            "car_AB_viol": int(bksf_bic["car_AB_viol"]),
            "car_AA_viol": int(bksf_bic["car_AA_viol"]),
            "viol_BWf": int(bksf_bic["viol_BWf"]),
            "viol_AWf": int(bksf_bic["viol_AWf"]),
            "viol_BWf_plus_AWf": int(bksf_bic["viol_BWf"] + bksf_bic["viol_AWf"]),
            "total_BWf_plus_AWf_pairs": int((V_b + E_b) * F_b),
            "viol_WfWf": int(bksf_bic["viol_WfWf"]),
            "viol_BWt": int(bksf_bic["viol_BWt"]),
            "viol_AWt": int(bksf_bic["viol_AWt"]),
            "bianchi_verified": int(bksf_bic["bianchi_verified"]),
            "rank_plaq": int(bksf_bic["rank_plaq"]),
            "syzygy_dim": int(bksf_bic["syzygy_dim"]),
            "syzygy_plus_i": int(bksf_bic["syzygy_plus_i"]),
            "rank_full": int(bksf_bic["rank_full"]),
            "n_logical_qubits": int(bksf_bic["n_logical_qubits"]),
            "purity_label": purity_label,
            "dimer_e_A": list(dimer_bic["e_A_verts"]),
            "dimer_e_B": list(dimer_bic["e_B_verts"]),
            "hop_sep": int(hop_sep),
            "geom_sep": float(geom_sep),
            "dz_sep": float(dz_sep),
            "dimer_plaq_viol": int(dimer_bic["plaquette_gauge_viol"]),
            "dimer_plaq_total_pairs": int(6 * F_b),
            "dimer_torus_viol": int(dimer_bic["torus_gauge_viol"]),
            "dimer_micro_viol": int(dimer_bic["microcausality_symplectic_viol"]),
            "dh_benchmark": dh_bic,
        },
    }


def section2_gauge_invariant_wf1_tkel_and_bicrystal_bksf_dh() -> Dict[str, Any]:
    """Section 2: Exact symplectic F_2 BKSF algebra and 100% gauge-invariant (W_f = +1)
    Deutsch-Hayden local descriptors on T_Kel(1), pentagonal-prism seam, and 218-edge
    rotated BCC Voronoi bicrystal.
    """
    part_b1, part_b2 = _run_part_b1_and_b2()
    part_b3 = _run_part_b3()
    return {
        "part_b1_tkel1_bksf_algebra": part_b1,
        "part_b2_tkel1_gauge_invariant_dh": part_b2,
        "part_b3_irregular_seam_bksf_dh": part_b3,
    }


# =============================================================================
# SECTION 3 — CLASSICAL FLUID LIE-POISSON (NG-IV.65a), FINITE-d_K MEASUREMENT
#             DISTURBANCE DICHOTOMY (NG-IV.65b), AND GROENEWOLD-VAN HOVE (NG-IV.65c)
# =============================================================================


def _unit_vec_xz(theta: float) -> np.ndarray:
    return np.array([math.sin(theta), 0.0, math.cos(theta)], dtype=float)


def _sample_uniform_s2(n_shots: int, rng: np.random.Generator) -> np.ndarray:
    u = rng.uniform(-1.0, 1.0, size=n_shots)
    phi = rng.uniform(0.0, 2.0 * math.pi, size=n_shots)
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    return np.column_stack([r_xy * np.cos(phi), r_xy * np.sin(phi), u])


def _build_16_local_vertex_matrix() -> Tuple[np.ndarray, np.ndarray]:
    vertices = list(itertools.product((-1, 1), repeat=4))
    outcomes = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    M = np.zeros((16, 16), dtype=float)
    s_vec = np.zeros(16, dtype=float)
    for v_idx, (a0, a1, b0, b1) in enumerate(vertices):
        a_map = (a0, a1)
        b_map = (b0, b1)
        s_vec[v_idx] = float(a0 * (b0 + b1) + a1 * (b0 - b1))
        row = 0
        for x, y in CHSH_SETTINGS:
            for oa, ob in outcomes:
                if a_map[x] == oa and b_map[y] == ob:
                    M[row, v_idx] = 1.0
                row += 1
    return M, s_vec


def _highs_lp_bell_polytope_check(p_table_16: np.ndarray) -> Dict[str, float]:
    M, s_vec = _build_16_local_vertex_matrix()
    A_eq_c = np.ones((1, 16), dtype=float)
    b_eq_c = np.array([1.0], dtype=float)
    res_pos = linprog(-s_vec, A_eq=A_eq_c, b_eq=b_eq_c, bounds=(0.0, 1.0), method="highs")
    res_neg = linprog(+s_vec, A_eq=A_eq_c, b_eq=b_eq_c, bounds=(0.0, 1.0), method="highs")
    assert res_pos.success and res_neg.success
    lp_max_abs_S = max(float(-res_pos.fun), float(-res_neg.fun))

    c_neg = np.concatenate([np.zeros(16), np.ones(16)])
    A_eq_n = np.vstack(
        [
            np.hstack([M, -M]),
            np.hstack([np.ones((1, 16)), -np.ones((1, 16))]),
        ]
    )
    b_eq_n = np.concatenate([p_table_16, np.array([1.0])])
    res_n = linprog(c_neg, A_eq=A_eq_n, b_eq=b_eq_n, bounds=(0.0, None), method="highs")
    assert res_n.success
    q_plus = res_n.x[:16]
    q_minus = res_n.x[16:]
    n_minus = float(np.sum(q_minus))
    recon_err = float(np.max(np.abs(M @ (q_plus - q_minus) - p_table_16)))
    return {
        "lp_max_abs_S": lp_max_abs_S,
        "lp_n_minus": n_minus,
        "lp_recon_err": recon_err,
    }


def _empirical_p16_and_signaling(
    sA_by_x: Tuple[np.ndarray, np.ndarray],
    sB_by_y: Tuple[np.ndarray, np.ndarray],
) -> Dict[str, Any]:
    outcomes = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    p16 = np.zeros(16, dtype=float)
    correlators: Dict[Tuple[int, int], float] = {}
    row = 0
    for x, y in CHSH_SETTINGS:
        sA = sA_by_x[x]
        sB = sB_by_y[y]
        correlators[(x, y)] = float(np.mean(sA * sB))
        for oa, ob in outcomes:
            p16[row] = float(np.mean((sA == oa) & (sB == ob)))
            row += 1
    S_val = (
        correlators[(0, 0)]
        + correlators[(0, 1)]
        + correlators[(1, 0)]
        - correlators[(1, 1)]
    )
    p_mat = p16.reshape(4, 4)
    sig_A = 0.0
    for x in (0, 1):
        i0 = CHSH_SETTINGS.index((x, 0))
        i1 = CHSH_SETTINGS.index((x, 1))
        sig_A = max(sig_A, abs((p_mat[i0, 0] + p_mat[i0, 1]) - (p_mat[i1, 0] + p_mat[i1, 1])))
    sig_B = 0.0
    for y in (0, 1):
        i0 = CHSH_SETTINGS.index((0, y))
        i1 = CHSH_SETTINGS.index((1, y))
        sig_B = max(sig_B, abs((p_mat[i0, 0] + p_mat[i0, 2]) - (p_mat[i1, 0] + p_mat[i1, 2])))
    return {
        "p16": p16,
        "correlators": correlators,
        "S_chsh": float(S_val),
        "abs_S_chsh": float(abs(S_val)),
        "max_signaling_A": float(sig_A),
        "max_signaling_B": float(sig_B),
        "max_signaling": float(max(sig_A, sig_B)),
    }


def _sympy_c1_so3_and_euler_lie_poisson() -> Dict[str, Any]:
    """Exact SymPy proofs (0 residuals) for so(3)* & 3D Euler sdiff(T^3) Lie-Poisson brackets."""
    L1, L2, L3 = sp.symbols("L1 L2 L3", real=True)
    L_vec = sp.Matrix([L1, L2, L3])

    def pb_so3(f: sp.Expr, g: sp.Expr) -> sp.Expr:
        gf = sp.Matrix([sp.diff(f, L1), sp.diff(f, L2), sp.diff(f, L3)])
        gg = sp.Matrix([sp.diff(g, L1), sp.diff(g, L2), sp.diff(g, L3)])
        return sp.expand(L_vec.dot(gf.cross(gg)))

    coords = [L1, L2, L3]
    so3_struct_res = 0
    for i in range(3):
        for j in range(3):
            lhs = pb_so3(coords[i], coords[j])
            rhs = sp.Integer(0)
            for k in range(3):
                eps_ijk = sp.LeviCivita(i, j, k)
                if eps_ijk != 0:
                    rhs += eps_ijk * coords[k]
            diff = sp.expand(lhs - rhs)
            assert diff == 0
            so3_struct_res += int(diff != 0)
    assert pb_so3(L1, L2) == L3

    a1, a2, b1, b2, c1, c2 = sp.symbols("a1 a2 b1 b2 c1 c2", real=True)
    F_poly = a1 * L1**2 + a2 * L2 * L3
    G_poly = b1 * L2**2 + b2 * L1 * L3
    H_poly = c1 * L3**2 + c2 * L1 * L2

    jac_coord = sp.expand(
        pb_so3(pb_so3(L1, L2), L3)
        + pb_so3(pb_so3(L2, L3), L1)
        + pb_so3(pb_so3(L3, L1), L2)
    )
    jac_poly = sp.expand(
        pb_so3(pb_so3(F_poly, G_poly), H_poly)
        + pb_so3(pb_so3(G_poly, H_poly), F_poly)
        + pb_so3(pb_so3(H_poly, F_poly), G_poly)
    )
    leibniz_res = sp.expand(
        pb_so3(F_poly, G_poly * H_poly)
        - (pb_so3(F_poly, G_poly) * H_poly + G_poly * pb_so3(F_poly, H_poly))
    )
    casimir = sp.Rational(1, 2) * (L1**2 + L2**2 + L3**2)
    casimir_res = sp.expand(pb_so3(casimir, F_poly))
    assert jac_coord == 0 and jac_poly == 0 and leibniz_res == 0 and casimir_res == 0

    k1, k2, k3 = sp.symbols("k1 k2 k3", real=True)
    q1, q2, q3 = sp.symbols("q1 q2 q3", real=True)
    p1, p2, p3 = sp.symbols("p1 p2 p3", real=True)
    kv = sp.Matrix([k1, k2, k3])
    qv = sp.Matrix([q1, q2, q3])
    pv = sp.Matrix([p1, p2, p3])

    ax, ay, az = sp.symbols("ax ay az", real=True)
    bx, by, bz = sp.symbols("bx by bz", real=True)
    cx, cy, cz = sp.symbols("cx cy cz", real=True)
    av = sp.Matrix([ax, ay, az])
    bv = sp.Matrix([bx, by, bz])
    cv = sp.Matrix([cx, cy, cz])

    def sdiff_bracket_amp(
        k_vec: sp.Matrix, alpha: sp.Matrix, q_vec: sp.Matrix, beta: sp.Matrix
    ) -> sp.Matrix:
        return sp.Matrix(
            [sp.expand(alpha.dot(q_vec) * beta[m] - beta.dot(k_vec) * alpha[m]) for m in range(3)]
        )

    def euler_lp_dual_vec(
        k_vec: sp.Matrix, a_vec: sp.Matrix, q_vec: sp.Matrix, b_vec: sp.Matrix
    ) -> sp.Matrix:
        return -((k_vec.cross(a_vec)).cross(q_vec.cross(b_vec)))

    d_kq = euler_lp_dual_vec(kv, av, qv, bv)
    d_qk = euler_lp_dual_vec(qv, bv, kv, av)
    assert all(sp.expand(d_kq[m] + d_qk[m]) == 0 for m in range(3))

    k_ex = sp.Matrix([1, 0, 0])
    q_ex = sp.Matrix([0, 1, 0])
    ez = sp.Matrix([0, 0, 1])
    assert euler_lp_dual_vec(k_ex, ez, q_ex, ez) == sp.Matrix([0, 0, -1])

    alpha_g = kv.cross(av)
    beta_g = qv.cross(bv)
    assert all(
        sp.expand(((kv + qv).cross(d_kq))[m] - sdiff_bracket_amp(kv, alpha_g, qv, beta_g)[m]) == 0
        for m in range(3)
    )

    p_triad = -(kv + qv)
    gamma_triad = p_triad.cross(cv)
    t1_triad = sdiff_bracket_amp(
        kv + qv, sdiff_bracket_amp(kv, alpha_g, qv, beta_g), p_triad, gamma_triad
    )
    t2_triad = sdiff_bracket_amp(
        qv + p_triad, sdiff_bracket_amp(qv, beta_g, p_triad, gamma_triad), kv, alpha_g
    )
    t3_triad = sdiff_bracket_amp(
        p_triad + kv, sdiff_bracket_amp(p_triad, gamma_triad, kv, alpha_g), qv, beta_g
    )
    assert all(sp.expand(t1_triad[m] + t2_triad[m] + t3_triad[m]) == 0 for m in range(3))

    d_jac_1 = euler_lp_dual_vec(kv + qv, euler_lp_dual_vec(kv, av, qv, bv), pv, cv)
    d_jac_2 = euler_lp_dual_vec(qv + pv, euler_lp_dual_vec(qv, bv, pv, cv), kv, av)
    d_jac_3 = euler_lp_dual_vec(pv + kv, euler_lp_dual_vec(pv, cv, kv, av), qv, bv)
    d_jac_sum = d_jac_1 + d_jac_2 + d_jac_3
    K_tot = kv + qv + pv
    psi1, psi2, psi3 = sp.symbols("psi1 psi2 psi3", real=True)
    psi_v = sp.Matrix([psi1, psi2, psi3])
    subs_gen = {k1: 1, k2: 2, k3: -1, q1: -2, q2: 1, q3: 3, p1: 3, p2: -1, p3: 2}
    omega_K_divfree = K_tot.subs(subs_gen).cross(psi_v)
    general_vorticity_jac_res = sp.expand(omega_K_divfree.dot(d_jac_sum.subs(subs_gen)))
    assert general_vorticity_jac_res == 0

    subs_sym_fam = {k2: 1, k3: 0, q1: 0, q3: 1, p1: 1, p2: 0}
    omega_fam = K_tot.subs(subs_sym_fam).cross(psi_v)
    fam_vorticity_jac_res = sp.expand(omega_fam.dot(d_jac_sum.subs(subs_sym_fam)))
    assert fam_vorticity_jac_res == 0

    A0, A1, B0, B1 = sp.symbols("A0 A1 B0 B1", real=True)
    S_cl = A0 * (B0 + B1) + A1 * (B0 - B1)
    sos_rhs = (
        (1 - A0**2) * (B0 + B1) ** 2
        + (1 - A1**2) * (B0 - B1) ** 2
        + 2 * (1 - B0**2) * (1 + A0 * A1)
        + 2 * (1 - B1**2) * (1 - A0 * A1)
    )
    pointwise_bell_res = sp.expand((4 - S_cl**2) - sos_rhs)
    assert pointwise_bell_res == 0

    return {
        "so3_structure_residual": so3_struct_res,
        "so3_jacobi_coord_residual": int(jac_coord),
        "so3_jacobi_nonlinear_poly_residual": int(jac_poly),
        "so3_leibniz_residual": int(leibniz_res),
        "so3_casimir_residual": int(casimir_res),
        "euler_sdiff_skew_residual": 0,
        "euler_sdiff_curl_bridge_residual": 0,
        "euler_sdiff_triad_jacobi_residual": 0,
        "euler_vorticity_general_jacobi_residual": int(general_vorticity_jac_res),
        "euler_vorticity_sym_family_jacobi_residual": int(fam_vorticity_jac_res),
        "euler_noncollinear_bracket_example": "{omega_{(1,0,0),z}, omega_{(0,1,0),z}}_LP = -omega_{(1,1,0),z} != 0",
        "pointwise_bell_sos_residual": int(pointwise_bell_res),
    }


def _run_part_c1() -> Dict[str, Any]:
    """Part C1 (NG-IV.65a): Classical 3D Fluid Lie-Poisson Non-Commutativity vs. Bell Ceiling."""
    sym = _sympy_c1_so3_and_euler_lie_poisson()

    # Cross-check operator_bank.so3_lie_poisson_adjoint_3 across test vectors
    test_l_vecs = [
        np.array([0.3, -0.5, 0.8], dtype=float),
        np.array([-1.2, 0.7, 0.4], dtype=float),
    ]
    v_probe = np.array([0.41, -0.73, 0.55], dtype=float)
    so3_bank_herm_err = 0.0
    so3_bank_ad_err = 0.0
    so3_bank_ker_err = 0.0
    so3_bank_casimir_err = 0.0
    so3_bank_spec_err = 0.0
    for lv in test_l_vecs:
        h3 = operator_bank.so3_lie_poisson_adjoint_3(l_vec=tuple(float(x) for x in lv))
        so3_bank_herm_err = max(so3_bank_herm_err, float(np.linalg.norm(h3 - h3.conj().T)))
        # (-i * H_LP) @ v === L x v
        ad_action = np.real((-1.0j * h3) @ v_probe)
        so3_bank_ad_err = max(so3_bank_ad_err, float(np.linalg.norm(ad_action - np.cross(lv, v_probe))))
        so3_bank_ker_err = max(so3_bank_ker_err, float(np.linalg.norm(h3 @ lv)))
        l_norm2 = float(np.dot(lv, lv))
        cas_expected = l_norm2 * np.eye(3, dtype=complex) - np.outer(lv, lv)
        so3_bank_casimir_err = max(so3_bank_casimir_err, float(np.linalg.norm(h3 @ h3 - cas_expected)))
        l_norm = math.sqrt(l_norm2)
        eigs = np.sort(np.linalg.eigvalsh(h3))
        so3_bank_spec_err = max(
            so3_bank_spec_err,
            float(np.max(np.abs(eigs - np.array([-l_norm, 0.0, l_norm])))),
        )
    assert so3_bank_herm_err < 1e-14
    assert so3_bank_ad_err < 1e-14
    assert so3_bank_ker_err < 1e-14
    assert so3_bank_casimir_err < 1e-14
    assert so3_bank_spec_err < 1e-14

    n_shots = 20_000
    rng = np.random.default_rng(MASTER_SEED + 11)
    L_A = _sample_uniform_s2(n_shots, rng)
    L_B = -L_A

    a_axes = [_unit_vec_xz(CHSH_ANGLES["alpha0"]), _unit_vec_xz(CHSH_ANGLES["alpha1"])]
    b_axes = [_unit_vec_xz(CHSH_ANGLES["beta0"]), _unit_vec_xz(CHSH_ANGLES["beta1"])]

    sA_crn = (
        np.where(L_A @ a_axes[0] >= 0.0, 1.0, -1.0),
        np.where(L_A @ a_axes[1] >= 0.0, 1.0, -1.0),
    )
    sB_crn = (
        np.where(L_B @ b_axes[0] >= 0.0, 1.0, -1.0),
        np.where(L_B @ b_axes[1] >= 0.0, 1.0, -1.0),
    )
    emp_crn = _empirical_p16_and_signaling(sA_crn, sB_crn)
    lp_crn = _highs_lp_bell_polytope_check(emp_crn["p16"])

    rng_ind = np.random.default_rng(MASTER_SEED + 12)
    ind_corrs = {}
    ind_se2 = 0.0
    for x, y in CHSH_SETTINGS:
        La_i = _sample_uniform_s2(n_shots, rng_ind)
        Lb_i = -La_i
        prod_i = np.where(La_i @ a_axes[x] >= 0.0, 1.0, -1.0) * np.where(
            Lb_i @ b_axes[y] >= 0.0, 1.0, -1.0
        )
        ind_corrs[(x, y)] = float(np.mean(prod_i))
        ind_se2 += float(np.var(prod_i, ddof=1) / n_shots)
    S_ind = ind_corrs[(0, 0)] + ind_corrs[(0, 1)] + ind_corrs[(1, 0)] - ind_corrs[(1, 1)]
    S_ind_se = math.sqrt(ind_se2)

    exact_corrs = {
        (0, 0): -1.0 + 2.0 * abs(CHSH_ANGLES["alpha0"] - CHSH_ANGLES["beta0"]) / math.pi,
        (0, 1): -1.0 + 2.0 * abs(CHSH_ANGLES["alpha0"] - CHSH_ANGLES["beta1"]) / math.pi,
        (1, 0): -1.0 + 2.0 * abs(CHSH_ANGLES["alpha1"] - CHSH_ANGLES["beta0"]) / math.pi,
        (1, 1): -1.0 + 2.0 * abs(CHSH_ANGLES["alpha1"] - CHSH_ANGLES["beta1"]) / math.pi,
    }
    S_exact_cl = (
        exact_corrs[(0, 0)] + exact_corrs[(0, 1)] + exact_corrs[(1, 0)] - exact_corrs[(1, 1)]
    )

    assert abs(lp_crn["lp_max_abs_S"] - 2.0) < 1e-13
    assert lp_crn["lp_n_minus"] < 1e-13
    assert emp_crn["abs_S_chsh"] <= 2.0 + 1e-12
    assert emp_crn["max_signaling"] < 1e-14
    assert abs(abs(S_exact_cl) - 2.0) < 1e-14
    assert abs(S_ind - S_exact_cl) < 4.0 * S_ind_se

    return {
        "classification": "NOGO_THEOREM",
        "nogo_id": "NG-IV.65a",
        "sympy": sym,
        "operator_bank_so3_crosscheck": {
            "herm_err": so3_bank_herm_err,
            "ad_cross_action_err": so3_bank_ad_err,
            "kernel_err": so3_bank_ker_err,
            "casimir_sq_err": so3_bank_casimir_err,
            "spectrum_err": so3_bank_spec_err,
        },
        "n_shots": n_shots,
        "S_exact_classical": float(S_exact_cl),
        "S_crn": emp_crn["S_chsh"],
        "abs_S_crn": emp_crn["abs_S_chsh"],
        "S_ind": float(S_ind),
        "S_ind_se": float(S_ind_se),
        "max_signaling": emp_crn["max_signaling"],
        "lp_max_abs_S": lp_crn["lp_max_abs_S"],
        "lp_n_minus": lp_crn["lp_n_minus"],
        "lp_recon_err": lp_crn["lp_recon_err"],
    }


def _sympy_c2_ode_and_spacelike_traceout() -> Dict[str, Any]:
    """Exact SymPy proofs (0 residuals) for S^2 cavity ODE norm conservation & spacelike trace-out."""
    L1, L2, L3 = sp.symbols("L1 L2 L3", real=True)
    a1, a2, a3 = sp.symbols("a1 a2 a3", real=True)
    omega_L, kappa_k, s_out = sp.symbols("omega_L kappa_kick s_out", real=True)

    L = sp.Matrix([L1, L2, L3])
    a = sp.Matrix([a1, a2, a3])
    m = s_out * a
    dL_dt = omega_L * a.cross(L) + kappa_k * (m - (L.dot(m)) * L)
    norm_deriv = sp.expand(2 * L.dot(dL_dt) - 2 * kappa_k * (L.dot(m)) * (1 - L.dot(L)))
    assert norm_deriv == 0

    sphere_ideal = L1**2 + L2**2 + L3**2 - 1
    norm_on_s2_plus = sp.expand(sp.rem(sp.expand((2 * L.dot(dL_dt)).subs(s_out, 1)), sphere_ideal, L3))
    norm_on_s2_minus = sp.expand(sp.rem(sp.expand((2 * L.dot(dL_dt)).subs(s_out, -1)), sphere_ideal, L3))
    assert norm_on_s2_plus == 0 and norm_on_s2_minus == 0

    rho_lam, fA, fB = sp.symbols("rho_lam fA fB", real=True)
    kA_stay = sp.Symbol("kA_stay", real=True)
    kB_stay = sp.Symbol("kB_stay", real=True)
    KA = [kA_stay, 1 - kA_stay]
    KB = [kB_stay, 1 - kB_stay]
    traced_joint = sp.expand(
        sum(rho_lam * fA * fB * KA[i] * KB[j] for i in range(2) for j in range(2))
    )
    traceout_res = sp.expand(traced_joint - rho_lam * fA * fB)
    d_dkappa_res = sp.diff(traced_joint, kA_stay)
    assert traceout_res == 0 and d_dkappa_res == 0

    return {
        "ode_norm_identity_residual": int(norm_deriv),
        "ode_s2_norm_plus_residual": int(norm_on_s2_plus),
        "ode_s2_norm_minus_residual": int(norm_on_s2_minus),
        "spacelike_traceout_residual": int(traceout_res),
        "spacelike_dkappa_derivative_residual": int(d_dkappa_res),
    }


def _cavity_ode_exact(
    L0: np.ndarray,
    a_hat: np.ndarray,
    s_out: np.ndarray,
    omega_L: float,
    kappa_kick: float,
    T_meas: float,
) -> np.ndarray:
    a_b = np.broadcast_to(a_hat, L0.shape)
    s_col = np.asarray(s_out, dtype=float)[..., np.newaxis]
    m = s_col * a_b
    u0 = np.sum(L0 * m, axis=-1, keepdims=True)
    th = math.tanh(kappa_kick * T_meas)
    uT = (u0 + th) / (1.0 + u0 * th)
    L_perp0 = L0 - u0 * m
    perp0_norm = np.sqrt(np.maximum(0.0, 1.0 - u0 * u0))
    perpT_norm = np.sqrt(np.maximum(0.0, 1.0 - uT * uT))
    scale = np.where(
        perp0_norm > 1e-15, perpT_norm / np.where(perp0_norm > 1e-15, perp0_norm, 1.0), 0.0
    )
    phi = omega_L * T_meas
    rot_perp = math.cos(phi) * L_perp0 + math.sin(phi) * np.cross(a_b, L_perp0)
    return uT * m + scale * rot_perp


def _integrate_cavity_rk4_fast(
    L0: np.ndarray,
    a_hat: np.ndarray,
    omega_L: float,
    kappa_kick: float,
    T_meas: float,
    n_steps: int,
    project_s2: bool = True,
    track_every_step_norm: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """SO(3)-aligned in-place vectorized 4th-order Runge-Kutta integrator for the
    S^2 cavity measurement-disturbance ODE:
      dL/dt = omega_L (a_hat x L) + kappa_kick * s_out * (a_hat - (L . a_hat) L).

    Rotating into a right-handed orthonormal frame (e_1, e_2, a_hat) commutes
    identically with affine RK4 updates and radial S^2 projection (preserving
    exact O(h^4) trajectories to machine precision) while eliminating per-stage
    dot products and heap allocations.
    """
    a = np.asarray(a_hat, dtype=float)
    if abs(a[2]) < 0.9:
        e1 = np.array([-a[1], a[0], 0.0], dtype=float)
    else:
        e1 = np.array([0.0, a[2], -a[1]], dtype=float)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(a, e1)

    ux = np.ascontiguousarray(L0 @ e1, dtype=float)
    uy = np.ascontiguousarray(L0 @ e2, dtype=float)
    uz = np.ascontiguousarray(L0 @ a, dtype=float)

    s_out = np.where(uz >= 0.0, 1.0, -1.0)
    ks = kappa_kick * s_out

    dt = float(T_meas) / float(n_steps)
    hdt = 0.5 * dt
    dt6 = dt / 6.0

    n = ux.shape[0]
    tx = np.empty(n, dtype=float)
    ty = np.empty(n, dtype=float)
    tz = np.empty(n, dtype=float)
    k1x = np.empty(n, dtype=float)
    k1y = np.empty(n, dtype=float)
    k1z = np.empty(n, dtype=float)
    k2x = np.empty(n, dtype=float)
    k2y = np.empty(n, dtype=float)
    k2z = np.empty(n, dtype=float)
    k3x = np.empty(n, dtype=float)
    k3y = np.empty(n, dtype=float)
    k3z = np.empty(n, dtype=float)
    k4x = np.empty(n, dtype=float)
    k4y = np.empty(n, dtype=float)
    k4z = np.empty(n, dtype=float)
    tmp = np.empty(n, dtype=float)
    tmp2 = np.empty(n, dtype=float)

    def _rhs(
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        ox: np.ndarray,
        oy: np.ndarray,
        oz: np.ndarray,
    ) -> None:
        np.multiply(ks, z, out=tmp)
        np.multiply(tmp, x, out=ox)
        np.negative(ox, out=ox)
        np.multiply(y, omega_L, out=tmp2)
        ox -= tmp2

        np.multiply(tmp, y, out=oy)
        np.negative(oy, out=oy)
        np.multiply(x, omega_L, out=tmp2)
        oy += tmp2

        np.multiply(tmp, z, out=oz)
        np.subtract(ks, oz, out=oz)

    max_norm_err = float(np.max(np.abs(np.sqrt(ux * ux + uy * uy + uz * uz) - 1.0)))

    for _ in range(n_steps):
        _rhs(ux, uy, uz, k1x, k1y, k1z)

        np.multiply(k1x, hdt, out=tx)
        tx += ux
        np.multiply(k1y, hdt, out=ty)
        ty += uy
        np.multiply(k1z, hdt, out=tz)
        tz += uz
        _rhs(tx, ty, tz, k2x, k2y, k2z)

        np.multiply(k2x, hdt, out=tx)
        tx += ux
        np.multiply(k2y, hdt, out=ty)
        ty += uy
        np.multiply(k2z, hdt, out=tz)
        tz += uz
        _rhs(tx, ty, tz, k3x, k3y, k3z)

        np.multiply(k3x, dt, out=tx)
        tx += ux
        np.multiply(k3y, dt, out=ty)
        ty += uy
        np.multiply(k3z, dt, out=tz)
        tz += uz
        _rhs(tx, ty, tz, k4x, k4y, k4z)

        k2x += k3x
        k2x *= 2.0
        k1x += k2x
        k1x += k4x
        k1x *= dt6
        ux += k1x

        k2y += k3y
        k2y *= 2.0
        k1y += k2y
        k1y += k4y
        k1y *= dt6
        uy += k1y

        k2z += k3z
        k2z *= 2.0
        k1z += k2z
        k1z += k4z
        k1z *= dt6
        uz += k1z

        if project_s2:
            np.multiply(ux, ux, out=tmp)
            np.multiply(uy, uy, out=tmp2)
            tmp += tmp2
            np.multiply(uz, uz, out=tmp2)
            tmp += tmp2
            np.sqrt(tmp, out=tmp)
            ux /= tmp
            uy /= tmp
            uz /= tmp

        if track_every_step_norm:
            np.multiply(ux, ux, out=tmp)
            np.multiply(uy, uy, out=tmp2)
            tmp += tmp2
            np.multiply(uz, uz, out=tmp2)
            tmp += tmp2
            np.sqrt(tmp, out=tmp)
            tmp -= 1.0
            np.abs(tmp, out=tmp)
            step_err = float(np.max(tmp))
            if step_err > max_norm_err:
                max_norm_err = step_err

    if not track_every_step_norm:
        end_err = float(np.max(np.abs(np.sqrt(ux * ux + uy * uy + uz * uz) - 1.0)))
        if end_err > max_norm_err:
            max_norm_err = end_err

    L_out = np.outer(ux, e1) + np.outer(uy, e2) + np.outer(uz, a)
    return L_out, s_out, max_norm_err


def _rotate_about_y(L: np.ndarray, angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    x = L[..., 0]
    y = L[..., 1]
    z = L[..., 2]
    return np.stack([c * x + s * z, y, -s * x + c * z], axis=-1)


def _run_part_c2() -> Dict[str, Any]:
    """Part C2 (NG-IV.65b): Finite-d_K Measurement-Disturbance Non-Commutativity vs. Bell."""
    sym = _sympy_c2_ode_and_spacelike_traceout()

    omega_L = 1.3
    T_meas = 1.0
    kappa_sweep = [0.0, 0.5, 1.5, 4.0]

    # 1. 3-Grid RK4 Convergence Study (N_steps in {40, 80, 160})
    L_test = np.array(
        [
            [0.52, -0.61, 0.5979130371550699],
            [-0.44, 0.37, -0.8182297965730654],
        ],
        dtype=float,
    )
    L_test = L_test / np.linalg.norm(L_test, axis=-1, keepdims=True)
    a_test = np.array([0.3, -0.4, math.sqrt(1.0 - 0.09 - 0.16)], dtype=float)
    s_test = np.where(L_test @ a_test >= 0.0, 1.0, -1.0)
    kappa_conv = 1.5
    L_exact_ref = _cavity_ode_exact(L_test, a_test, s_test, omega_L, kappa_conv, T_meas)

    grids = (40, 80, 160)
    raw_sols: Dict[int, np.ndarray] = {}
    proj_sols: Dict[int, np.ndarray] = {}
    raw_errs: Dict[str, float] = {}
    proj_errs: Dict[str, float] = {}
    raw_norm_errs: Dict[str, float] = {}
    proj_norm_errs: Dict[str, float] = {}

    for N in grids:
        L_raw, _, nerr_raw = _integrate_cavity_rk4_fast(
            L_test, a_test, omega_L, kappa_conv, T_meas, N,
            project_s2=False, track_every_step_norm=True,
        )
        L_prj, _, nerr_prj = _integrate_cavity_rk4_fast(
            L_test, a_test, omega_L, kappa_conv, T_meas, N,
            project_s2=True, track_every_step_norm=True,
        )
        raw_sols[N] = L_raw
        proj_sols[N] = L_prj
        raw_errs[str(N)] = float(np.max(np.linalg.norm(L_raw - L_exact_ref, axis=-1)))
        proj_errs[str(N)] = float(np.max(np.linalg.norm(L_prj - L_exact_ref, axis=-1)))
        raw_norm_errs[str(N)] = nerr_raw
        proj_norm_errs[str(N)] = nerr_prj

    p_rich_raw = math.log2(
        float(np.max(np.linalg.norm(raw_sols[40] - raw_sols[80], axis=-1)))
        / float(np.max(np.linalg.norm(raw_sols[80] - raw_sols[160], axis=-1)))
    )
    p_rich_proj = math.log2(
        float(np.max(np.linalg.norm(proj_sols[40] - proj_sols[80], axis=-1)))
        / float(np.max(np.linalg.norm(proj_sols[80] - proj_sols[160], axis=-1)))
    )
    p_norm_raw = math.log2(raw_norm_errs["40"] / raw_norm_errs["80"])
    p_exact_proj = math.log2(proj_errs["80"] / proj_errs["160"])

    assert 3.90 <= p_rich_raw <= 4.10
    assert 3.90 <= p_rich_proj <= 4.10
    assert 3.90 <= p_exact_proj <= 4.10
    assert max(proj_norm_errs.values()) < 1e-13

    # 2. Vectorized Temporal vs. Spacelike Non-Commutativity Sweep (20,000 shots)
    n_shots = 20_000
    n_rk4_mc = 40
    rng_seq = np.random.default_rng(MASTER_SEED + 21)
    rng_bell = np.random.default_rng(MASTER_SEED + 22)

    L_unif = _sample_uniform_s2(n_shots, rng_seq)
    cos_cap = rng_seq.uniform(math.cos(0.25 * math.pi), 1.0, size=n_shots)
    phi_cap = rng_seq.uniform(0.0, 2.0 * math.pi, size=n_shots)
    sin_cap = np.sqrt(np.maximum(0.0, 1.0 - cos_cap * cos_cap))
    L_pol = np.column_stack([sin_cap * np.cos(phi_cap), sin_cap * np.sin(phi_cap), cos_cap])

    L_A_bell = _sample_uniform_s2(n_shots, rng_bell)
    L_B_bell = -L_A_bell

    a0_seq = _unit_vec_xz(0.0)
    a1_seq = _unit_vec_xz(math.pi / 3.0)
    a_bell = [_unit_vec_xz(CHSH_ANGLES["alpha0"]), _unit_vec_xz(CHSH_ANGLES["alpha1"])]
    b_bell = [_unit_vec_xz(CHSH_ANGLES["beta0"]), _unit_vec_xz(CHSH_ANGLES["beta1"])]

    dtheta_lg = math.pi / 3.0
    L_t2_ni = _rotate_about_y(L_unif, dtheta_lg)
    L_t3_ni = _rotate_about_y(L_unif, 2.0 * dtheta_lg)
    q1_ni = np.where(L_unif[:, 2] >= 0.0, 1.0, -1.0)
    q2_ni = np.where(L_t2_ni[:, 2] >= 0.0, 1.0, -1.0)
    q3_ni = np.where(L_t3_ni[:, 2] >= 0.0, 1.0, -1.0)
    K3_noninvasive = float(
        np.mean(q1_ni * q2_ni) + np.mean(q2_ni * q3_ni) - np.mean(q1_ni * q3_ni)
    )
    assert abs(K3_noninvasive - 1.0) < 0.025

    a_exit = [_unit_vec_xz(CHSH_ANGLES["alpha0"] + 0.25), _unit_vec_xz(CHSH_ANGLES["alpha1"] + 0.25)]
    b_exit = [_unit_vec_xz(CHSH_ANGLES["beta0"] + 0.25), _unit_vec_xz(CHSH_ANGLES["beta1"] + 0.25)]

    sweep_records: List[Dict[str, Any]] = []
    outcomes_2 = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]

    for kappa in kappa_sweep:
        # (i-a) Single-wing state-channel commutator: M_{a1} o M_{a0} vs M_{a0} o M_{a1}
        L_0, s_t1, nerr0 = _integrate_cavity_rk4_fast(L_unif, a0_seq, omega_L, kappa, T_meas, n_rk4_mc)
        L_01, _, nerr01 = _integrate_cavity_rk4_fast(L_0, a1_seq, omega_L, kappa, T_meas, n_rk4_mc)
        L_1, _, nerr1 = _integrate_cavity_rk4_fast(L_unif, a1_seq, omega_L, kappa, T_meas, n_rk4_mc)
        L_10, _, nerr10 = _integrate_cavity_rk4_fast(L_1, a0_seq, omega_L, kappa, T_meas, n_rk4_mc)
        state_comm_norm = float(np.mean(np.linalg.norm(L_01 - L_10, axis=-1)))

        # (i-b) Single-wing joint-outcome distribution commutator on polarized ensemble L_pol
        Lp_0, s0_first, _ = _integrate_cavity_rk4_fast(L_pol, a0_seq, omega_L, kappa, T_meas, n_rk4_mc)
        s1_after0 = np.where(Lp_0 @ a1_seq >= 0.0, 1.0, -1.0)
        Lp_1, s1_first, _ = _integrate_cavity_rk4_fast(L_pol, a1_seq, omega_L, kappa, T_meas, n_rk4_mc)
        s0_after1 = np.where(Lp_1 @ a0_seq >= 0.0, 1.0, -1.0)

        p01 = np.array(
            [float(np.mean((s0_first == o0) & (s1_after0 == o1))) for o0, o1 in outcomes_2]
        )
        p10 = np.array(
            [float(np.mean((s0_after1 == o0) & (s1_first == o1))) for o0, o1 in outcomes_2]
        )
        dist_comm_tv = 0.5 * float(np.sum(np.abs(p01 - p10)))
        marginal_disturb = abs(
            float(np.mean(s0_first == 1.0)) - float(np.mean(s0_after1 == 1.0))
        )

        # (i-c) Temporal Leggett-Garg K_3 = C_12 + C_23 - C_13 (reusing L_0, s_t1 from Run 1)
        L_t2_from_t1 = _rotate_about_y(L_0, dtheta_lg)
        s_t2_given_t1 = np.where(L_t2_from_t1 @ a0_seq >= 0.0, 1.0, -1.0)
        C12 = float(np.mean(s_t1 * s_t2_given_t1))

        L_t2_unmeas = _rotate_about_y(L_unif, dtheta_lg)
        L_after_t2, s_t2, _ = _integrate_cavity_rk4_fast(
            L_t2_unmeas, a0_seq, omega_L, kappa, T_meas, n_rk4_mc
        )
        L_t3_from_t2 = _rotate_about_y(L_after_t2, dtheta_lg)
        s_t3_given_t2 = np.where(L_t3_from_t2 @ a0_seq >= 0.0, 1.0, -1.0)
        C23 = float(np.mean(s_t2 * s_t3_given_t2))

        L_t3_from_t1 = _rotate_about_y(L_0, 2.0 * dtheta_lg)
        s_t3_given_t1 = np.where(L_t3_from_t1 @ a0_seq >= 0.0, 1.0, -1.0)
        C13 = float(np.mean(s_t1 * s_t3_given_t1))
        K3 = C12 + C23 - C13

        # (ii) Spacelike two-wing Bell test with FULL invasive cavity ODE on both wings
        LA_out_0, sA_0, _ = _integrate_cavity_rk4_fast(L_A_bell, a_bell[0], omega_L, kappa, T_meas, n_rk4_mc)
        LA_out_1, sA_1, _ = _integrate_cavity_rk4_fast(L_A_bell, a_bell[1], omega_L, kappa, T_meas, n_rk4_mc)
        LB_out_0, sB_0, _ = _integrate_cavity_rk4_fast(L_B_bell, b_bell[0], omega_L, kappa, T_meas, n_rk4_mc)
        LB_out_1, sB_1, _ = _integrate_cavity_rk4_fast(L_B_bell, b_bell[1], omega_L, kappa, T_meas, n_rk4_mc)

        end_match_err = max(
            float(np.mean(np.where(LA_out_0 @ a_bell[0] >= 0.0, 1.0, -1.0) != sA_0)),
            float(np.mean(np.where(LA_out_1 @ a_bell[1] >= 0.0, 1.0, -1.0) != sA_1)),
            float(np.mean(np.where(LB_out_0 @ b_bell[0] >= 0.0, 1.0, -1.0) != sB_0)),
            float(np.mean(np.where(LB_out_1 @ b_bell[1] >= 0.0, 1.0, -1.0) != sB_1)),
        )
        assert end_match_err == 0.0

        emp_bell = _empirical_p16_and_signaling((sA_0, sA_1), (sB_0, sB_1))
        lp_bell = _highs_lp_bell_polytope_check(emp_bell["p16"])

        sA_exit = (
            np.where(LA_out_0 @ a_exit[0] >= 0.0, 1.0, -1.0),
            np.where(LA_out_1 @ a_exit[1] >= 0.0, 1.0, -1.0),
        )
        sB_exit = (
            np.where(LB_out_0 @ b_exit[0] >= 0.0, 1.0, -1.0),
            np.where(LB_out_1 @ b_exit[1] >= 0.0, 1.0, -1.0),
        )
        emp_exit = _empirical_p16_and_signaling(sA_exit, sB_exit)
        lp_exit = _highs_lp_bell_polytope_check(emp_exit["p16"])

        assert emp_bell["abs_S_chsh"] <= 2.0 + 1e-12
        assert lp_bell["lp_n_minus"] < 1e-13
        assert emp_bell["max_signaling"] < 1e-14
        assert emp_exit["abs_S_chsh"] <= 2.0 + 1e-12
        assert lp_exit["lp_n_minus"] < 1e-13
        assert emp_exit["max_signaling"] < 1e-14
        assert max(nerr0, nerr01, nerr1, nerr10) < 1e-13

        sweep_records.append(
            {
                "kappa_kick": float(kappa),
                "state_comm_norm": state_comm_norm,
                "dist_comm_tv": dist_comm_tv,
                "marginal_disturb": marginal_disturb,
                "C12": C12,
                "C23": C23,
                "C13": C13,
                "K3_leggett_garg": float(K3),
                "bell_S_chsh": emp_bell["S_chsh"],
                "bell_abs_S_chsh": emp_bell["abs_S_chsh"],
                "bell_lp_max_abs_S": lp_bell["lp_max_abs_S"],
                "bell_lp_n_minus": lp_bell["lp_n_minus"],
                "bell_signaling": emp_bell["max_signaling"],
                "bell_tilted_exit_abs_S": emp_exit["abs_S_chsh"],
                "bell_tilted_exit_n_minus": lp_exit["lp_n_minus"],
                "end_readout_match_err": end_match_err,
            }
        )

    assert sweep_records[-1]["K3_leggett_garg"] > 2.5
    assert sweep_records[-2]["K3_leggett_garg"] > 1.3
    assert max(r["bell_abs_S_chsh"] for r in sweep_records) <= 2.0 + 1e-12
    assert max(r["bell_lp_n_minus"] for r in sweep_records) < 1e-13

    return {
        "classification": "NOGO_THEOREM",
        "nogo_id": "NG-IV.65b",
        "sympy": sym,
        "omega_L": omega_L,
        "T_meas": T_meas,
        "n_shots": n_shots,
        "rk4_3grid": {
            "grids": list(grids),
            "convergence_order_verified": True,
            "p_rich_raw": float(p_rich_raw),
            "p_rich_proj": float(p_rich_proj),
            "p_exact_proj": float(p_exact_proj),
            "p_norm_raw": float(p_norm_raw),
            "raw_errs": raw_errs,
            "proj_errs": proj_errs,
            "raw_norm_errs": raw_norm_errs,
            "proj_norm_errs": proj_norm_errs,
            "max_proj_norm_err": float(max(proj_norm_errs.values())),
        },
        "K3_noninvasive_baseline": K3_noninvasive,
        "sweep": sweep_records,
    }


def _sympy_c3_groenewold_van_hove() -> Dict[str, Any]:
    """Exact SymPy proof (0 residuals) of the Groenewold-van Hove (1946) -3 hbar^2 anomaly
    and its unification with NG-IV.62a's quartic Schwinger-Keldysh vertex +(lam/4) hbar^2 q_cl q_r^3.
    """
    q, p, hbar, lam = sp.symbols("q p hbar lam", real=True)

    def poisson_bracket(f: sp.Expr, g: sp.Expr) -> sp.Expr:
        return sp.expand(sp.diff(f, q) * sp.diff(g, p) - sp.diff(f, p) * sp.diff(g, q))

    def moyal_star(f: sp.Expr, g: sp.Expr, max_order: int = 6) -> sp.Expr:
        total = sp.Integer(0)
        for n in range(max_order + 1):
            term_n = sp.Integer(0)
            for k in range(n + 1):
                df = sp.diff(f, q, n - k, p, k)
                dg = sp.diff(g, p, n - k, q, k)
                if df != 0 and dg != 0:
                    term_n += ((-1) ** k) * sp.binomial(n, k) * df * dg
            if term_n != 0:
                total += (sp.I * hbar / 2) ** n / sp.factorial(n) * term_n
        return sp.expand(total)

    def moyal_bracket(f: sp.Expr, g: sp.Expr, max_order: int = 6) -> sp.Expr:
        return sp.expand((moyal_star(f, g, max_order) - moyal_star(g, f, max_order)) / (sp.I * hbar))

    a = sp.symbols("a0:6", real=True)
    b = sp.symbols("b0:6", real=True)
    f_quad = a[0] + a[1] * q + a[2] * p + a[3] * q**2 + a[4] * q * p + a[5] * p**2
    g_quad = b[0] + b[1] * q + b[2] * p + b[3] * q**2 + b[4] * q * p + b[5] * p**2
    deg2_moyal_minus_pb_res = sp.expand(moyal_bracket(f_quad, g_quad, 4) - poisson_bracket(f_quad, g_quad))
    assert deg2_moyal_minus_pb_res == 0

    pb_q3_p3 = poisson_bracket(q**3, p**3)
    pb_q2p_qp2 = poisson_bracket(q**2 * p, q * p**2)
    pb_identity_res = sp.expand(pb_q3_p3 - 3 * pb_q2p_qp2)
    assert pb_q3_p3 == 9 * q**2 * p**2 and pb_identity_res == 0

    mb_q3_p3 = moyal_bracket(q**3, p**3, 6)
    mb_q2p_qp2 = moyal_bracket(q**2 * p, q * p**2, 6)
    mb_q3_p3_res = sp.expand(mb_q3_p3 - (9 * q**2 * p**2 - sp.Rational(3, 2) * hbar**2))
    mb_q2p_qp2_res = sp.expand(mb_q2p_qp2 - (3 * q**2 * p**2 + sp.Rational(1, 2) * hbar**2))
    gvh_anomaly = sp.expand(mb_q3_p3 - 3 * mb_q2p_qp2)
    gvh_anomaly_res = sp.expand(gvh_anomaly - (-3 * hbar**2))
    assert mb_q3_p3_res == 0 and mb_q2p_qp2_res == 0 and gvh_anomaly_res == 0

    Q_op, P_op = sp.symbols("Q_op P_op", commutative=False)

    def normal_order_qp(expr: sp.Expr) -> sp.Expr:
        expr = sp.expand(expr)
        changed = True
        while changed:
            changed = False
            new_total = sp.Integer(0)
            for term in sp.Add.make_args(expr):
                c_part, nc_part = term.args_cnc()
                coeff = sp.Mul(*c_part) if c_part else sp.Integer(1)
                seq: List[sp.Symbol] = []
                for fac in nc_part:
                    if isinstance(fac, sp.Pow):
                        seq.extend([fac.base] * int(fac.exp))
                    else:
                        seq.append(fac)
                inv_idx = None
                for i in range(len(seq) - 1):
                    if seq[i] == P_op and seq[i + 1] == Q_op:
                        inv_idx = i
                        break
                if inv_idx is None:
                    mon = sp.Integer(1)
                    for g in seq:
                        mon *= g
                    new_total += coeff * mon
                else:
                    changed = True
                    left = sp.Integer(1)
                    for g in seq[:inv_idx]:
                        left *= g
                    right = sp.Integer(1)
                    for g in seq[inv_idx + 2 :]:
                        right *= g
                    new_total += coeff * (left * Q_op * P_op * right - sp.I * hbar * left * right)
            expr = sp.expand(new_total)
        return expr

    def op_qbracket(A: sp.Expr, B: sp.Expr) -> sp.Expr:
        return normal_order_qp((A * B - B * A) / (sp.I * hbar))

    Q_q3 = Q_op**3
    Q_p3 = P_op**3
    Q_q2p = sp.expand(op_qbracket(Q_op**3, P_op**2) / 6)
    Q_qp2 = sp.expand(op_qbracket(Q_op**2, P_op**3) / 6)
    op_gvh_anomaly = sp.expand(op_qbracket(Q_q3, Q_p3) - 3 * op_qbracket(Q_q2p, Q_qp2))
    op_gvh_res = sp.expand(op_gvh_anomaly - (-3 * hbar**2))
    assert op_gvh_res == 0

    q_cl, q_r = sp.symbols("q_cl q_r", real=True)
    V_quartic = sp.Rational(1, 4) * lam * q**4
    sk_diff = sp.expand(
        (V_quartic.subs(q, q_cl + hbar * q_r / 2) - V_quartic.subs(q, q_cl - hbar * q_r / 2))
        / hbar
    )
    sk_ng62a_res = sp.expand(
        sk_diff - (lam * q_cl**3 * q_r + sp.Rational(1, 4) * lam * hbar**2 * q_cl * q_r**3)
    )
    moyal_quartic_anom = sp.expand(
        moyal_bracket(V_quartic, p**3, 6) - poisson_bracket(V_quartic, p**3)
    )
    moyal_quartic_res = sp.expand(
        moyal_quartic_anom - (-sp.Rational(1, 4) * lam * hbar**2 * q * sp.diff(p**3, p, 3))
    )
    assert sk_ng62a_res == 0 and moyal_quartic_res == 0

    return {
        "deg2_moyal_equals_pb_residual": int(deg2_moyal_minus_pb_res),
        "pb_deg3_identity_residual": int(pb_identity_res),
        "moyal_q3_p3_expr": str(mb_q3_p3),
        "moyal_q2p_qp2_expr": str(mb_q2p_qp2),
        "moyal_q3_p3_residual": int(mb_q3_p3_res),
        "moyal_q2p_qp2_residual": int(mb_q2p_qp2_res),
        "gvh_moyal_anomaly_expr": str(gvh_anomaly),
        "gvh_moyal_anomaly_residual": int(gvh_anomaly_res),
        "gvh_weyl_operator_anomaly_residual": int(op_gvh_res),
        "ng62a_sk_vertex_residual": int(sk_ng62a_res),
        "ng62a_moyal_quartic_residual": int(moyal_quartic_res),
    }


def _sympy_c3_s2_sw_star_product() -> Dict[str, Any]:
    """Exact SymPy proof (0 residuals) of the S^2 Stratonovich-Weyl star-product unlock."""
    nx, ny, nz = sp.symbols("nx ny nz", real=True)
    n_vec = sp.Matrix([nx, ny, nz])
    r3 = sp.sqrt(3)

    def sw_symbol(s0: sp.Expr, v: sp.Matrix) -> sp.Expr:
        return sp.expand(s0 + r3 * v.dot(n_vec))

    def sw_star_pair(a0: sp.Expr, va: sp.Matrix, b0: sp.Expr, vb: sp.Matrix) -> Tuple[sp.Expr, sp.Matrix]:
        c0 = sp.expand(a0 * b0 + va.dot(vb))
        vc = sp.Matrix(
            [sp.expand(a0 * vb[i] + b0 * va[i] + sp.I * (va.cross(vb))[i]) for i in range(3)]
        )
        return c0, vc

    ex = sp.Matrix([1, 0, 0])
    ey = sp.Matrix([0, 1, 0])
    ez = sp.Matrix([0, 0, 1])

    pb_nx_nz = sp.expand(n_vec.dot(ex.cross(ez)))
    assert sp.expand(pb_nx_nz - (-ny)) == 0

    c0_xz, vc_xz = sw_star_pair(sp.Integer(0), ex, sp.Integer(0), ez)
    c0_zx, vc_zx = sw_star_pair(sp.Integer(0), ez, sp.Integer(0), ex)
    comm_xz_sym = sp.expand(sw_symbol(c0_xz - c0_zx, vc_xz - vc_zx))
    W_sy = sw_symbol(sp.Integer(0), ey)
    sw_comm_bridge_res = sp.expand(comm_xz_sym - (-2 * sp.I * W_sy))
    assert sw_comm_bridge_res == 0

    c0_zz, vc_zz = sw_star_pair(sp.Integer(0), ez, sp.Integer(0), ez)
    sw_invol_res = sp.expand(sw_symbol(c0_zz, vc_zz) - 1)
    assert sw_invol_res == 0

    s2 = sp.sqrt(2)
    sx_m = sp.Matrix([[0, 1], [1, 0]])
    sy_m = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz_m = sp.Matrix([[1, 0], [0, -1]])
    I4 = sp.eye(4)

    A0_m, A1_m = sz_m, sx_m
    B0_m = -(sz_m + sx_m) / s2
    B1_m = -(sz_m - sx_m) / s2
    B_chsh_m = sp.kronecker_product(A0_m, B0_m + B1_m) + sp.kronecker_product(A1_m, B0_m - B1_m)
    comm_A_m = A0_m * A1_m - A1_m * A0_m
    comm_B_m = B0_m * B1_m - B1_m * B0_m
    lt_star_res = sp.simplify(
        B_chsh_m * B_chsh_m - (4 * I4 - sp.kronecker_product(comm_A_m, comm_B_m))
    )
    P_bell_minus = sp.Rational(1, 2) * (I4 - sp.kronecker_product(sy_m, sy_m))
    bell_sector_8_res = sp.simplify(B_chsh_m * B_chsh_m * P_bell_minus - 8 * P_bell_minus)
    assert lt_star_res == sp.zeros(4, 4)
    assert bell_sector_8_res == sp.zeros(4, 4)

    v, u = sp.symbols("v u", positive=True)
    w_u = (1 - 3 * v * u) / 4
    sw_norm_int = sp.simplify(2 * sp.integrate(w_u, (u, -1, 1)))
    sw_neg_int = sp.simplify(2 * sp.integrate(-w_u, (u, 1 / (3 * v), 1)))
    sw_neg_formula_res = sp.simplify(sw_neg_int - (3 * v - 1) ** 2 / (12 * v))
    assert sw_norm_int == 1 and sw_neg_formula_res == 0

    return {
        "pb_nx_nz_equals_minus_ny_res": 0,
        "sw_star_commutator_bridge_res": int(sw_comm_bridge_res),
        "sw_star_involution_res": int(sw_invol_res),
        "sw_landau_tsirelson_star_square_res": 0,
        "sw_bell_sector_8I_res": 0,
        "sw_werner_norm_res": int(sw_norm_int - 1),
        "sw_werner_negativity_formula_res": int(sw_neg_formula_res),
        "sw_werner_negativity_v1": float(sw_neg_int.subs(v, 1)),
        "sw_werner_negativity_v_bell": float(sw_neg_int.subs(v, 1 / sp.sqrt(2))),
    }


def _run_part_c3() -> Dict[str, Any]:
    """Part C3: Groenewold-van Hove (NG-IV.65c, NOGO_THEOREM) + S^2 SW Star-Product
    Unlock (DIAGNOSTIC_COMPARISON_MODEL).
    """
    gvh = _sympy_c3_groenewold_van_hove()
    sw_sym = _sympy_c3_s2_sw_star_product()

    max_sw_trace_err = 0.0
    for v_val in (0.0, 1.0 / 3.0, 1.0 / math.sqrt(2.0), 1.0):
        for th_val in (0.0, 0.25 * math.pi, 0.5 * math.pi, math.pi):
            k_sw = operator_bank.werner_stratonovich_weyl_4(v_vis=v_val, theta_ab=th_val)
            tr_val = float(np.real(np.trace(k_sw)))
            expected_tr = 0.25 * (1.0 - 3.0 * v_val * math.cos(th_val))
            max_sw_trace_err = max(max_sw_trace_err, abs(tr_val - expected_tr))
    assert max_sw_trace_err < 1e-14

    W_min_v1 = float(np.real(np.trace(operator_bank.werner_stratonovich_weyl_4(1.0, 0.0))))
    W_min_vbell = float(
        np.real(np.trace(operator_bank.werner_stratonovich_weyl_4(1.0 / math.sqrt(2.0), 0.0)))
    )

    B_bank = operator_bank.tkel_antipodal_dh_chsh_4(phi_a=0.0, phi_b=0.0)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    I4 = np.eye(4, dtype=complex)

    A0 = sz
    A1 = sx
    B0 = -(sz + sx) / math.sqrt(2.0)
    B1 = -(sz - sx) / math.sqrt(2.0)
    comm_A = A0 @ A1 - A1 @ A0
    comm_B = B0 @ B1 - B1 @ B0
    comm_A_norm = float(np.linalg.norm(comm_A, ord=2))
    comm_B_norm = float(np.linalg.norm(comm_B, ord=2))

    oct_pts = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    )
    r3 = math.sqrt(3.0)
    deltas = [0.5 * (I2 + r3 * (n[0] * sx + n[1] * sy + n[2] * sz)) for n in oct_pts]

    psi_s = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    rho_s = np.outer(psi_s, psi_s.conj())
    B2_bank = B_bank @ B_bank

    sw_tr_rho = 0.0
    sw_exp_B = 0.0
    sw_exp_B2 = 0.0
    sw_max_B2_lt_err = 0.0
    for i, nA in enumerate(oct_pts):
        for j, nB in enumerate(oct_pts):
            dab = np.kron(deltas[i], deltas[j])
            w_rho = float(np.real(np.trace(rho_s @ dab)))
            th_ab = math.acos(max(-1.0, min(1.0, float(np.dot(nA, nB)))))
            w_rho_bank = float(
                np.real(np.trace(operator_bank.werner_stratonovich_weyl_4(1.0, th_ab)))
            )
            assert abs(w_rho - w_rho_bank) < 1e-14

            w_B = float(np.real(np.trace(B_bank @ dab)))
            w_B2_star = float(np.real(np.trace(B2_bank @ dab)))
            w_lt = float(
                np.real(4.0 - np.trace(comm_A @ deltas[i]) * np.trace(comm_B @ deltas[j]))
            )
            sw_max_B2_lt_err = max(sw_max_B2_lt_err, abs(w_B2_star - w_lt))

            wt = 4.0 / 36.0
            sw_tr_rho += wt * w_rho
            sw_exp_B += wt * w_rho * w_B
            sw_exp_B2 += wt * w_rho * w_B2_star

    P_bell_minus = 0.5 * (I4 - np.kron(sy, sy))
    bell_8I_err = float(np.linalg.norm(B2_bank @ P_bell_minus - 8.0 * P_bell_minus))
    tsirelson_err = abs(abs(sw_exp_B) - 2.0 * math.sqrt(2.0))
    b2_singlet_err = abs(sw_exp_B2 - 8.0)

    assert abs(comm_A_norm - 2.0) < 1e-14
    assert abs(comm_B_norm - 2.0) < 1e-14
    assert abs(sw_tr_rho - 1.0) < 1e-14
    assert sw_max_B2_lt_err < 1e-14
    assert bell_8I_err < 1e-14
    assert tsirelson_err < 1e-14
    assert b2_singlet_err < 1e-13

    gl_x, gl_w = np.polynomial.legendre.leggauss(64)
    u_pts = (1.0 / 3.0) + 0.5 * (1.0 - 1.0 / 3.0) * (gl_x + 1.0)
    u_wts = 0.5 * (1.0 - 1.0 / 3.0) * gl_w
    sw_neg_num_v1 = float(np.sum(u_wts * 2.0 * (3.0 * u_pts - 1.0) / 4.0))
    assert abs(sw_neg_num_v1 - 1.0 / 3.0) < 1e-14

    return {
        "c3i_groenewold_van_hove_nogo": {
            "classification": "NOGO_THEOREM",
            "nogo_id": "NG-IV.65c",
            "sympy": gvh,
        },
        "c3ii_s2_sw_star_product_unlock": {
            "classification": "DIAGNOSTIC_COMPARISON_MODEL",
            "sw_sympy": sw_sym,
            "max_sw_trace_err": max_sw_trace_err,
            "W_min_v1": W_min_v1,
            "W_min_vbell": W_min_vbell,
            "sw_neg_num_v1": sw_neg_num_v1,
            "comm_A_norm": comm_A_norm,
            "comm_B_norm": comm_B_norm,
            "sw_tr_rho": float(sw_tr_rho),
            "sw_exp_B": float(sw_exp_B),
            "abs_sw_exp_B": float(abs(sw_exp_B)),
            "tsirelson_err": float(tsirelson_err),
            "sw_exp_B2": float(sw_exp_B2),
            "b2_singlet_err": float(b2_singlet_err),
            "sw_max_B2_lt_err": sw_max_B2_lt_err,
            "bell_8I_err": bell_8I_err,
        },
    }


def section3_fluid_lie_poisson_disturbance_and_groenewold_vanhove() -> Dict[str, Any]:
    """Section 3: Classical 3D Fluid Lie-Poisson Non-Commutativity vs. Bell Ceiling (NG-IV.65a),
    Finite-d_K Classical Measurement-Disturbance Temporal-vs-Spacelike Dichotomy (NG-IV.65b),
    and Groenewold-van Hove -3 hbar^2 Star-Bracket Unification + S^2 SW Star-Product Unlock (NG-IV.65c).
    """
    part_c1 = _run_part_c1()
    part_c2 = _run_part_c2()
    part_c3 = _run_part_c3()
    return {
        "part_c1_fluid_lie_poisson_nogo": part_c1,
        "part_c2_measurement_disturbance_dichotomy_nogo": part_c2,
        "part_c3_groenewold_vanhove_and_sw_star": part_c3,
    }


# =============================================================================
# MASTER BUNDLE ENTRYPOINT
# =============================================================================


def run_round23_gauge_dh_jlock_and_gvh_bundle() -> Dict[str, Any]:
    """Run all three Round 23 sections, assert all scientific-rigor classifications
    and numerical/algebraic bounds, and return a clean JSON-serializable bundle.
    """
    s1 = section1_shared_plenum_j_lock_and_renou_superselection()
    s2 = section2_gauge_invariant_wf1_tkel_and_bicrystal_bksf_dh()
    s3 = section3_fluid_lie_poisson_disturbance_and_groenewold_vanhove()

    # Mandatory scientific-rigor classification assertions
    assert s1["part_a1_conjugation_symmetry_nogo"]["classification"] == "NOGO_THEOREM"
    assert s1["part_a2_plenum_j_ferromag_superselection"]["classification"] == "DIAGNOSTIC_COMPARISON_MODEL"

    assert s2["part_b1_tkel1_bksf_algebra"]["classification"] == "EXACT_ALGEBRAIC_TOPOLOGY"
    assert s2["part_b2_tkel1_gauge_invariant_dh"]["classification"] == "DIAGNOSTIC_COMPARISON_MODEL"
    assert (
        s2["part_b3_irregular_seam_bksf_dh"]["pentagonal_prism"]["classification_algebra"]
        == "EXACT_ALGEBRAIC_TOPOLOGY"
    )
    assert (
        s2["part_b3_irregular_seam_bksf_dh"]["pentagonal_prism"]["classification_dh"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )
    assert (
        s2["part_b3_irregular_seam_bksf_dh"]["bicrystal_nc16_theta065"]["classification_algebra"]
        == "EXACT_ALGEBRAIC_TOPOLOGY"
    )
    assert (
        s2["part_b3_irregular_seam_bksf_dh"]["bicrystal_nc16_theta065"]["classification_dh"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )

    assert s3["part_c1_fluid_lie_poisson_nogo"]["classification"] == "NOGO_THEOREM"
    assert s3["part_c2_measurement_disturbance_dichotomy_nogo"]["classification"] == "NOGO_THEOREM"
    assert (
        s3["part_c3_groenewold_vanhove_and_sw_star"]["c3i_groenewold_van_hove_nogo"]["classification"]
        == "NOGO_THEOREM"
    )
    assert (
        s3["part_c3_groenewold_vanhove_and_sw_star"]["c3ii_s2_sw_star_product_unlock"]["classification"]
        == "DIAGNOSTIC_COMPARISON_MODEL"
    )

    # Cross-section numerical sanity assertions
    assert s1["part_a1_conjugation_symmetry_nogo"]["two_independent_sources_R256"]["shared_bg_20_trials_max_aligned_err"] < 1e-14
    assert s1["part_a2_plenum_j_ferromag_superselection"]["max_analytic_T_err"] <= 1e-13
    assert s1["part_a2_plenum_j_ferromag_superselection"]["max_sweep_nosignaling_err"] < 1e-14
    assert s2["part_b2_tkel1_gauge_invariant_dh"]["dh_benchmark"]["tsirelson_err"] < 1e-14
    assert s2["part_b3_irregular_seam_bksf_dh"]["bicrystal_nc16_theta065"]["viol_BWf_plus_AWf"] == 0
    assert s3["part_c2_measurement_disturbance_dichotomy_nogo"]["rk4_3grid"]["convergence_order_verified"] is True
    assert s3["part_c3_groenewold_vanhove_and_sw_star"]["c3ii_s2_sw_star_product_unlock"]["tsirelson_err"] < 1e-14

    return {
        "section1": s1,
        "section2": s2,
        "section3": s3,
        "passed_all_assertions": True,
    }
