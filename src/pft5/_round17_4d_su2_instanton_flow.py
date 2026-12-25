#!/usr/bin/env python
r"""Round 17 Track 17B Deep Drill (`L5.3.7_FOUR_DIM_LATTICE_SU2_INSTANTON_LOOP_AND_REALSPACE_PFAFFIAN_FLOW`)
===========================================================================================================
Standalone, zero-exploratory-import real-space 4D lattice SU(2)_L instanton,
Neuberger overlap index, and non-contractible pi_4(SU(2)) = Z_2 spectral-flow
/ real-bundle Pfaffian holonomy verification on finite 4-tori T^4.

Closes `@vpft-hostile-referee`'s scope note on Round 16's algebraic Bloch model
(`L5.3.6`) by performing genuine real-space 4D lattice SU(2)_L calculations:

  Section 1: Exact 4D Euclidean Spin(4) x SU(2)_L real structure Theta^2 = +I_8
             on real-space periodic 4^4 (256 sites, 1,024 SU(2) links, 2,048 x 2,048
             sparse Wilson-Dirac H_W[U; m_0] -> strictly real symmetric H_W^real).
  Section 2: Genuine real-space 4^4 lattice SU(2) Q=1 BPST instanton with exact
             single real eigenvalue zero-crossing (Delta n_- = -1), exact Neuberger
             overlap topological index Q_ov = -(1/2) Tr sgn(H_W(m_0=1.0)) = -1
             (contrasted with Q_ov = 0 for random pure-gauge Q=0 vacuum), and exact
             full-spectrum local SU(2) gauge invariance (< 1e-13).
  Section 3: Genuine real-space 4D lattice SU(2) non-contractible pi_4(SU(2)) = Z_2
             loop (Bar-Campos / Witten instanton-anti-instanton 2*pi relative
             isospin-rotation loop on 3x3x3x6 4-torus, Q_ov === 0 everywhere) with
             exact SVD Polar/Procrustes parallel transport of the real overlap bundle:
               - det(W_hol) = -1 for N_d = 1 single-taste Weyl SU(2)_L doublet
                 (unperturbed, perturbed eps=0.05, and non-trivial gauge endpoint
                 U(1) = U(0)^h verified isospectral to < 1e-13);
               - det(M_Weyl(1)) / det(M_Weyl(0)) = -1 (odd 4D overlap Weyl zero
                 crossings along tau in [0, 1]);
               - det(W_hol) = +1 for contractible Vac + Vac control loop;
               - (-1)^{N_d} anomaly lock: anomalous for N_d = 1, 3; anomaly-free
                 for N_d = 2 (2-taste Psi_D) and N_d = N_c + 1 = 4 (VPFT 3 quarks + 1 lepton).

Imports ONLY stdlib, numpy, scipy, sympy, and pft5.operator_bank via dummy-package
bypass (ZERO exploratory imports).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import time
import types
from typing import Dict, List, Optional, Sequence, Tuple

# Avoid OpenBLAS thread oversubscription on dense LAPACK symmetric eigensolvers
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh as sp_eigvalsh

from . import operator_bank  # noqa: E402


# =============================================================================
# 1. EUCLIDEAN SPIN(4) x SU(2)_L ALGEBRA & FAST REAL-SPACE WILSON-DIRAC BUILDERS
# =============================================================================

S1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
S2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
S3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
I2 = np.eye(2, dtype=complex)
I4 = np.eye(4, dtype=complex)

GAMMAS: Tuple[np.ndarray, ...] = (
    np.kron(S1, S1),  # gamma_1
    np.kron(S1, S2),  # gamma_2
    np.kron(S1, S3),  # gamma_3
    np.kron(S2, I2),  # gamma_4
)
GAMMA5: np.ndarray = np.kron(S3, I2)
C4: np.ndarray = 1.0j * np.kron(S3, S2)
S_LOC: np.ndarray = np.kron(C4, 1.0j * S2)  # C_4 (x) (i tau_2)

# Unitary U_R satisfying U_R @ U_R.T == S_LOC (maps S_LOC-real Hermitian ops to real symmetric)
_EV_S, _Q_S = np.linalg.eigh(S_LOC.real)
U_R: np.ndarray = _Q_S @ np.diag([1.0 if ev > 0.0 else 1.0j for ev in _EV_S])

# Precomputed local 8x8 real blocks for fast vectorized H_W^real assembly
_SU2_BASIS = (I2, 1.0j * S1, 1.0j * S2, 1.0j * S3)
_P_MINUS = tuple(GAMMA5 @ (I4 - GAMMAS[mu]) for mu in range(4))
_B_REAL = np.zeros((4, 4, 8, 8), dtype=float)
for _mu in range(4):
    for _a in range(4):
        _blk = U_R.conj().T @ np.kron(_P_MINUS[_mu], _SU2_BASIS[_a]) @ U_R
        assert np.max(np.abs(_blk.imag)) < 1e-14
        _B_REAL[_mu, _a] = -0.5 * _blk.real

_G5_REAL_LOC = (U_R.conj().T @ np.kron(GAMMA5, I2) @ U_R).real
_G_SU2_REAL = np.array(
    [(U_R.conj().T @ np.kron(I4, _SU2_BASIS[a]) @ U_R).real for a in range(4)],
    dtype=float,
)
_EV5, _VEC5 = np.linalg.eigh(_G5_REAL_LOC)
_W_PLUS_LOC = _VEC5[:, _EV5 > 0.0]  # 8 x 4 real orthonormal basis of gamma_5 = +1


def u_to_coeffs(U: np.ndarray) -> np.ndarray:
    """Decompose SU(2) matrices U (..., 2, 2) into real coords [c0, c1, c2, c3] for [I, i s1, i s2, i s3]."""
    c0 = 0.5 * (U[..., 0, 0] + U[..., 1, 1]).real
    c1 = 0.5 * (U[..., 0, 1] + U[..., 1, 0]).imag
    c2 = 0.5 * (U[..., 0, 1] - U[..., 1, 0]).real
    c3 = 0.5 * (U[..., 0, 0] - U[..., 1, 1]).imag
    return np.stack([c0, c1, c2, c3], axis=-1)


def su2_exp_vec(a: np.ndarray) -> np.ndarray:
    """Exact closed-form vectorized exp(i a_k tau_k) for real vectors a (..., 3)."""
    anorm = np.linalg.norm(a, axis=-1)
    c0 = np.cos(anorm)
    safe = np.where(anorm > 1e-12, anorm, 1.0)
    sc = np.where(anorm > 1e-12, np.sin(anorm) / safe, 1.0 - (anorm ** 2) / 6.0)
    v = a * sc[..., None]
    U = np.zeros(a.shape[:-1] + (2, 2), dtype=complex)
    U[..., 0, 0] = c0 + 1.0j * v[..., 2]
    U[..., 1, 1] = c0 - 1.0j * v[..., 2]
    U[..., 0, 1] = v[..., 1] + 1.0j * v[..., 0]
    U[..., 1, 0] = -v[..., 1] + 1.0j * v[..., 0]
    return U


def su2_exp_ah(X: np.ndarray) -> np.ndarray:
    """Exact closed-form exp(X) for a single 2x2 traceless anti-Hermitian matrix X = i (a . tau)."""
    a = np.array([X[0, 1].imag, X[0, 1].real, X[0, 0].imag], dtype=float)
    an = float(np.linalg.norm(a))
    if an < 1e-12:
        return I2 + X + 0.5 * (X @ X)
    return math.cos(an) * I2 + (math.sin(an) / an) * X


def random_su2(shape: Tuple[int, ...], rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Generate Haar-like (scale >= pi) or small-angle (scale << 1) SU(2) matrices."""
    if scale >= 2.5:
        q = rng.normal(size=shape + (4,))
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        U = np.zeros(shape + (2, 2), dtype=complex)
        U[..., 0, 0] = q[..., 0] + 1.0j * q[..., 3]
        U[..., 1, 1] = q[..., 0] - 1.0j * q[..., 3]
        U[..., 0, 1] = q[..., 2] + 1.0j * q[..., 1]
        U[..., 1, 0] = -q[..., 2] + 1.0j * q[..., 1]
        return U
    return su2_exp_vec(scale * rng.normal(size=shape + (3,)))


def gauge_transform_links(U: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Apply local SU(2) gauge transformation U^g_mu(x) = g(x) U_mu(x) g(x + e_mu)^dag."""
    Ug = np.zeros_like(U)
    for mu in range(4):
        g_shift = np.roll(g, -1, axis=mu)
        Ug[..., mu, :, :] = np.matmul(
            np.matmul(g, U[..., mu, :, :]),
            np.swapaxes(g_shift.conj(), -1, -2),
        )
    return Ug


def build_HW_complex_sparse(
    U: np.ndarray, dims: Tuple[int, int, int, int], m0: float, r_w: float = 1.0
) -> sparse.csr_matrix:
    """Build exact complex sparse 8*V x 8*V Hermitian Wilson-Dirac operator H_W = gamma_5 (D_W - m_0)."""
    L0, L1, L2, L3 = dims
    Nsite = L0 * L1 * L2 * L3
    rows, cols, vals = [], [], []
    ii = np.arange(Nsite)
    rl, cl = np.indices((8, 8))

    diag_blk = np.kron((4.0 * r_w - m0) * GAMMA5, I2)
    rows.append((8 * ii[:, None, None] + rl[None, :, :]).ravel())
    cols.append((8 * ii[:, None, None] + cl[None, :, :]).ravel())
    vals.append(np.broadcast_to(diag_blk, (Nsite, 8, 8)).ravel())

    grid = np.indices(dims)
    src = (((grid[0] * L1 + grid[1]) * L2 + grid[2]) * L3 + grid[3]).ravel()
    for mu in range(4):
        ng = grid.copy()
        ng[mu] = (ng[mu] + 1) % dims[mu]
        dst = (((ng[0] * L1 + ng[1]) * L2 + ng[2]) * L3 + ng[3]).ravel()
        pm = -0.5 * (GAMMA5 @ (r_w * I4 - GAMMAS[mu]))
        u_flat = U[..., mu, :, :].reshape(Nsite, 2, 2)
        blks = np.einsum("ab,ncd->nacbd", pm, u_flat).reshape(Nsite, 8, 8)
        rows.append((8 * src[:, None, None] + rl[None, :, :]).ravel())
        cols.append((8 * dst[:, None, None] + cl[None, :, :]).ravel())
        vals.append(blks.ravel())
        rows.append((8 * dst[:, None, None] + rl[None, :, :]).ravel())
        cols.append((8 * src[:, None, None] + cl[None, :, :]).ravel())
        vals.append(np.swapaxes(blks.conj(), 1, 2).ravel())

    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(8 * Nsite, 8 * Nsite),
    )


def build_HW_real_sparse(
    U: np.ndarray, dims: Tuple[int, int, int, int], m0: float
) -> sparse.csr_matrix:
    """Build exact real symmetric sparse 8*V x 8*V operator H_W^real = U_R^dag H_W U_R (r_w = 1)."""
    L0, L1, L2, L3 = dims
    Nsite = L0 * L1 * L2 * L3
    rows, cols, vals = [], [], []
    ii = np.arange(Nsite)
    rl, cl = np.indices((8, 8))

    rows.append((8 * ii[:, None, None] + rl[None, :, :]).ravel())
    cols.append((8 * ii[:, None, None] + cl[None, :, :]).ravel())
    vals.append(np.broadcast_to((4.0 - m0) * _G5_REAL_LOC, (Nsite, 8, 8)).ravel())

    C = u_to_coeffs(U)
    grid = np.indices(dims)
    src = (((grid[0] * L1 + grid[1]) * L2 + grid[2]) * L3 + grid[3]).ravel()
    for mu in range(4):
        ng = grid.copy()
        ng[mu] = (ng[mu] + 1) % dims[mu]
        dst = (((ng[0] * L1 + ng[1]) * L2 + ng[2]) * L3 + ng[3]).ravel()
        c_mu = C[..., mu, :].reshape(Nsite, 4)
        blks = np.einsum("na,aij->nij", c_mu, _B_REAL[mu])
        rows.append((8 * src[:, None, None] + rl[None, :, :]).ravel())
        cols.append((8 * dst[:, None, None] + cl[None, :, :]).ravel())
        vals.append(blks.ravel())
        rows.append((8 * dst[:, None, None] + rl[None, :, :]).ravel())
        cols.append((8 * src[:, None, None] + cl[None, :, :]).ravel())
        vals.append(np.swapaxes(blks, 1, 2).ravel())

    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(8 * Nsite, 8 * Nsite),
    )


def build_HW_real_dense(
    U: np.ndarray, dims: Tuple[int, int, int, int], m0: float
) -> np.ndarray:
    """Build exact real symmetric dense 8*V x 8*V operator H_W^real (r_w = 1, periodic BCs)."""
    L0, L1, L2, L3 = dims
    Nsite = L0 * L1 * L2 * L3
    H = np.zeros((Nsite, 8, Nsite, 8), dtype=float)
    ii = np.arange(Nsite)
    H[ii, :, ii, :] = (4.0 - m0) * _G5_REAL_LOC
    C = u_to_coeffs(U)
    grid = np.indices(dims)
    src = (((grid[0] * L1 + grid[1]) * L2 + grid[2]) * L3 + grid[3]).ravel()
    for mu in range(4):
        ng = grid.copy()
        ng[mu] = (ng[mu] + 1) % dims[mu]
        dst = (((ng[0] * L1 + ng[1]) * L2 + ng[2]) * L3 + ng[3]).ravel()
        c_mu = C[..., mu, :].reshape(Nsite, 4)
        blks = np.einsum("na,aij->nij", c_mu, _B_REAL[mu])
        H[src, :, dst, :] += blks
        H[dst, :, src, :] += np.swapaxes(blks, 1, 2)
    return H.reshape(8 * Nsite, 8 * Nsite)


def wilson_action_and_avg_plaq(U: np.ndarray, dims: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """Compute SU(2) Wilson plaquette action S_W = sum_{x, mu<nu} (1 - 1/2 Re Tr P_{mu nu}) and avg plaquette."""
    n_plaq = int(np.prod(dims)) * 6
    s_w = 0.0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            U_mu = U[..., mu, :, :]
            U_nu_shift_mu = np.roll(U[..., nu, :, :], -1, axis=mu)
            U_mu_shift_nu_dag = np.swapaxes(np.roll(U[..., mu, :, :], -1, axis=nu).conj(), -1, -2)
            U_nu_dag = np.swapaxes(U[..., nu, :, :].conj(), -1, -2)
            P = np.matmul(np.matmul(U_mu, U_nu_shift_mu), np.matmul(U_mu_shift_nu_dag, U_nu_dag))
            tr_half = 0.5 * (P[..., 0, 0] + P[..., 1, 1]).real
            s_w += float(np.sum(1.0 - tr_half))
    return s_w, 1.0 - s_w / n_plaq


# =============================================================================
# 2. PERIODIC SINGULAR-GAUGE BPST SU(2) INSTANTON / ANTI-INSTANTON BUILDER
# =============================================================================


def make_bpst_instanton(
    dims: Tuple[int, int, int, int],
    R_cut: float,
    anti: bool = False,
    center: Optional[Sequence[float]] = None,
    n_sub: int = 6,
) -> np.ndarray:
    """Construct a smooth strictly periodic Q=+1 (anti=False) or Q=-1 (anti=True) SU(2) BPST instanton.

    Uses smooth radial profile f(r) = sin^2((pi/2) min(1, r / R_cut)) in regular gauge
    A_mu^{reg}(y) = (f(r)/r^2) * Im_traceless(q(y)^dag d_mu q(y)), path-ordered integrated
    along each link and transformed to singular gauge U_mu^{sing}(x) = g(x) V_mu^{reg}(x) g(x+e_mu)^dag
    so all boundary-wrapping links are identically I_2.
    """
    L0, L1, L2, L3 = dims
    x0_c = (
        np.array([0.5 * (L0 - 1), 0.5 * (L1 - 1), 0.5 * (L2 - 1), 0.5 * (L3 - 1)], dtype=float)
        if center is None
        else np.asarray(center, dtype=float)
    )
    U = np.zeros(dims + (4, 2, 2), dtype=complex)
    sgn_q = -1.0 if anti else 1.0
    dq = (sgn_q * 1.0j * S1, sgn_q * 1.0j * S2, sgn_q * 1.0j * S3, I2)

    def q_quat(y: np.ndarray) -> np.ndarray:
        return y[3] * I2 + sgn_q * 1.0j * (y[0] * S1 + y[1] * S2 + y[2] * S3)

    def g_b(y: np.ndarray) -> np.ndarray:
        return q_quat(y) / float(np.linalg.norm(y))

    def A_reg_mu(y: np.ndarray, mu: int) -> np.ndarray:
        r2 = float(np.dot(y, y))
        r = math.sqrt(r2)
        f = 1.0 if r >= R_cut else math.sin(0.5 * math.pi * r / R_cut) ** 2
        M = q_quat(y).conj().T @ dq[mu]
        return (f / max(r2, 1e-12)) * 0.5 * (M - M.conj().T)

    # Precompute g_b on all lattice sites
    g_site = np.zeros(dims + (2, 2), dtype=complex)
    for x0 in range(L0):
        for x1 in range(L1):
            for x2 in range(L2):
                for x3 in range(L3):
                    g_site[x0, x1, x2, x3] = g_b(np.array([x0, x1, x2, x3], float) - x0_c)

    for x0 in range(L0):
        for x1 in range(L1):
            for x2 in range(L2):
                for x3 in range(L3):
                    c = (x0, x1, x2, x3)
                    y0 = np.array(c, float) - x0_c
                    g0 = g_site[c]
                    for mu in range(4):
                        if c[mu] == dims[mu] - 1:
                            U[c + (mu,)] = I2
                            continue
                        e_mu = np.zeros(4, dtype=float)
                        e_mu[mu] = 1.0
                        V = I2.copy()
                        for k in range(n_sub):
                            ym = y0 + ((k + 0.5) / n_sub) * e_mu
                            V = V @ su2_exp_ah((1.0 / n_sub) * A_reg_mu(ym, mu))
                        nc = list(c)
                        nc[mu] += 1
                        U[c + (mu,)] = g0 @ V @ g_site[tuple(nc)].conj().T
    return U


# =============================================================================
# SECTION 1: EXACT 4D EUCLIDEAN Spin(4) x SU(2)_L REAL STRUCTURE ON 4^4
# =============================================================================


def run_section_1() -> Dict[str, float]:
    t0 = time.perf_counter()
    print("=" * 88)
    print("SECTION 1: Exact 4D Euclidean Spin(4) x SU(2)_L Real Structure Theta^2 = +I_8 on 4^4")
    print("=" * 88)

    # 1.1 Cross-check operator_bank.su2_real_structure_theta_8()
    S_bank = operator_bank.su2_real_structure_theta_8()
    err_bank = float(np.max(np.abs(S_bank - S_LOC)))
    err_theta2 = float(np.max(np.abs(S_LOC @ S_LOC.conj() - np.eye(8))))
    err_ur = float(np.max(np.abs(U_R @ U_R.T - S_LOC)))
    err_ur_unit = float(np.max(np.abs(U_R.conj().T @ U_R - np.eye(8))))
    assert err_bank < 1e-15
    assert err_theta2 < 1e-15
    assert err_ur < 1e-15
    assert err_ur_unit < 1e-15

    # Check all 5 Euclidean gammas obey C_4 gamma_mu^* C_4^dag = +gamma_mu
    gamma_real_errs = [
        float(np.max(np.abs(C4 @ gm.conj() @ C4.conj().T - gm)))
        for gm in (*GAMMAS, GAMMA5)
    ]
    assert max(gamma_real_errs) < 1e-15

    # 1.2 Real-space 4^4 random SU(2) gauge configuration (256 sites, 1,024 links, 2,048 dim)
    dims = (4, 4, 4, 4)
    Nsite = 256
    N = 2048
    rng = np.random.default_rng(1701)
    U_rand = random_su2(dims + (4,), rng, scale=4.0)
    g_rand = random_su2(dims, rng, scale=4.0)
    U_rand_g = gauge_transform_links(U_rand, g_rand)

    # Verify SU(2) unitarity & det=+1 of all 1,024 random links
    su2_unit_err = float(
        np.max(np.abs(np.matmul(U_rand, np.swapaxes(U_rand.conj(), -1, -2)) - I2))
    )
    su2_det_err = float(np.max(np.abs(np.linalg.det(U_rand) - 1.0)))
    assert su2_unit_err < 1e-14 and su2_det_err < 1e-14

    m0 = 1.0
    H_W = build_HW_complex_sparse(U_rand, dims, m0)
    H_W_g = build_HW_complex_sparse(U_rand_g, dims, m0)

    # Exact Hermiticity
    herm_err = float(np.max(np.abs((H_W - H_W.conj().T).data))) if (H_W - H_W.conj().T).nnz else 0.0
    assert herm_err < 1e-15

    # Exact local SU(2) gauge covariance: G H_W[U] G^dag == H_W[U^g]
    G_blks = [sparse.csr_matrix(np.kron(I4, g_rand.reshape(Nsite, 2, 2)[i])) for i in range(Nsite)]
    G_sp = sparse.block_diag(G_blks, format="csr")
    diff_g = G_sp @ H_W @ G_sp.conj().T - H_W_g
    gauge_cov_err = float(np.max(np.abs(diff_g.data))) if diff_g.nnz else 0.0
    assert gauge_cov_err < 1e-14

    # Exact antiunitary reality S_full H_W^* S_full^dag = +H_W
    S_full = sparse.kron(sparse.eye(Nsite, format="csr"), sparse.csr_matrix(S_LOC), format="csr")
    diff_real = S_full @ H_W.conj() @ S_full.conj().T - H_W
    theta_comm_err = float(np.max(np.abs(diff_real.data))) if diff_real.nnz else 0.0
    assert theta_comm_err < 1e-15

    # Exact unitary rotation to strictly REAL SYMMETRIC 2,048 x 2,048 matrix H_W^real
    UR_full = sparse.kron(sparse.eye(Nsite, format="csr"), sparse.csr_matrix(U_R), format="csr")
    H_rot = UR_full.conj().T @ H_W @ UR_full
    max_imag = float(np.max(np.abs(H_rot.imag.data))) if H_rot.imag.nnz else 0.0
    diff_sym = H_rot.real - H_rot.real.T
    max_asym = float(np.max(np.abs(diff_sym.data))) if diff_sym.nnz else 0.0
    assert max_imag < 1e-14
    assert max_asym < 1e-14

    # Cross-check fast real builder against explicit U_R^dag H_W U_R
    H_fast = build_HW_real_sparse(U_rand, dims, m0)
    diff_fast = H_rot.real - H_fast
    fast_err = float(np.max(np.abs(diff_fast.data))) if diff_fast.nnz else 0.0
    assert fast_err < 1e-14

    print(f"  Lattice: 4^4 periodic ({Nsite} sites, {Nsite*4} SU(2) links, dim = {N}, nnz = {H_W.nnz})")
    print(f"  ||S_bank - S_loc||_max                      = {err_bank:.2e}")
    print(f"  ||S_loc S_loc^* - I_8||_max (Theta^2=+I_8)  = {err_theta2:.2e}")
    print(f"  max_mu ||C_4 gamma_mu^* C_4^dag - gamma_mu||= {max(gamma_real_errs):.2e}")
    print(f"  ||U_R U_R^T - S_loc||_max                   = {err_ur:.2e}")
    print(f"  ||H_W - H_W^dag||_max (Hermiticity)         = {herm_err:.2e}")
    print(f"  ||G H_W[U] G^dag - H_W[U^g]||_max           = {gauge_cov_err:.2e}")
    print(f"  ||S_full H_W^* S_full^dag - H_W||_max       = {theta_comm_err:.2e}")
    print(f"  max|Im(U_R^dag H_W U_R)| (real symmetric!)  = {max_imag:.2e}")
    print(f"  max|H_W^real - (H_W^real)^T|                = {max_asym:.2e}")
    print(f"  ||H_W^real(fast) - Re(U_R^dag H_W U_R)||    = {fast_err:.2e}")
    return {
        "err_bank": err_bank,
        "err_theta2": err_theta2,
        "max_gamma_real_err": max(gamma_real_errs),
        "err_ur": err_ur,
        "herm_err": herm_err,
        "gauge_cov_err": gauge_cov_err,
        "theta_comm_err": theta_comm_err,
        "max_imag": max_imag,
        "max_asym": max_asym,
        "fast_err": fast_err,
    }


# =============================================================================
# SECTION 2: GENUINE REAL-SPACE 4^4 LATTICE SU(2) Q=1 INSTANTON & Q_ov = -1
# =============================================================================


def run_section_2() -> Dict[str, float]:
    t0 = time.perf_counter()
    print("\n" + "=" * 88)
    print("SECTION 2: Genuine Real-Space 4^4 Lattice SU(2) Q=1 Instanton & Neuberger Q_ov = -1")
    print("=" * 88)

    dims = (4, 4, 4, 4)
    U_inst = make_bpst_instanton(dims, R_cut=2.35, anti=False)
    s_w, avg_plaq = wilson_action_and_avg_plaq(U_inst, dims)
    bpst_cont = 2.0 * (math.pi ** 2)

    # Verify all 1,024 links of U_inst are exact SU(2)
    inst_unit_err = float(
        np.max(np.abs(np.matmul(U_inst, np.swapaxes(U_inst.conj(), -1, -2)) - I2))
    )
    inst_det_err = float(np.max(np.abs(np.linalg.det(U_inst) - 1.0)))
    assert inst_unit_err < 1e-13 and inst_det_err < 1e-13

    print(f"  4^4 BPST Q=1 instanton (R_cut=2.35): avg_plaq = {avg_plaq:.6f}, S_W = {s_w:.4f} (2*pi^2 = {bpst_cont:.4f})")

    # 2.1 Exact full-spectrum sweep m_0 in [0.0, 1.4] via fast in-place LAPACK evd
    def _full_spec_m0(m0_val: float) -> Tuple[np.ndarray, int, float, float]:
        H_m = build_HW_real_dense(U_inst, dims, m0_val)
        ev = sp_eigvalsh(H_m, driver="evd", check_finite=False, overwrite_a=True)
        n_neg = int(np.sum(ev < 0.0))
        q_ov = -0.5 * float(np.sum(np.sign(ev)))
        closest = float(ev[int(np.argmin(np.abs(ev)))])
        return ev, n_neg, q_ov, closest

    ev_inst_m0, n_neg_m0, Q_ov_m0, c_00 = _full_spec_m0(0.0)
    ev_inst_m086, n_neg_m086, Q_ov_m086, c_086 = _full_spec_m0(0.86)
    ev_inst_m1, n_neg_m1, Q_ov_m1, c_10 = _full_spec_m0(1.0)
    ev_inst_m14, n_neg_m14, Q_ov_m14, c_14 = _full_spec_m0(1.4)

    # Verify isolated non-degenerate J=0 singlet upward zero crossing in (0.86, 1.0)
    assert c_086 < 0.0 < c_10, f"Expected upward crossing in (0.86, 1.0), got {c_086}, {c_10}"
    abs_086 = np.sort(np.abs(ev_inst_m086))
    assert abs_086[0] < 5e-3 and abs_086[1] > 0.60, f"Spurious Kramers doubling near crossing! {abs_086[:4]}"
    m_c = 1.0 - c_10 * (1.0 - 0.86) / (c_10 - c_086)

    print("\n  Exact 2,048-eigenvalue spectral flow of H_W^real[U^(Q=1); m_0] across [0.0, 1.4]:")
    print(f"  {'m_0':>8s} | {'n_-':>5s} | {'Q_ov':>5s} | {'closest_to_0':>13s} | {'2nd_closest':>12s}")
    print("  " + "-" * 56)
    for m_val, ev_arr, nn, qv, cl in [
        (0.0, ev_inst_m0, n_neg_m0, Q_ov_m0, c_00),
        (0.86, ev_inst_m086, n_neg_m086, Q_ov_m086, c_086),
        (1.0, ev_inst_m1, n_neg_m1, Q_ov_m1, c_10),
        (1.4, ev_inst_m14, n_neg_m14, Q_ov_m14, c_14),
    ]:
        s_abs = np.sort(np.abs(ev_arr))
        print(f"  {m_val:8.5f} | {nn:5d} | {qv:+5.1f} | {cl:+13.6f} | {s_abs[1]:12.5f}")

    # 2.2 Verify exact Neuberger overlap topological index Q_ov and single-mode jump Delta n_- = -1
    delta_n_minus = n_neg_m1 - n_neg_m0
    assert abs(Q_ov_m0) < 1e-12, f"Expected Q_ov(m0=0.0)=0, got {Q_ov_m0}"
    assert abs(Q_ov_m086) < 1e-12, f"Expected Q_ov(m0=0.86)=0, got {Q_ov_m086}"
    assert abs(Q_ov_m1 - (-1.0)) < 1e-12, f"Expected Q_ov(m0=1.0)=-1, got {Q_ov_m1}"
    assert abs(Q_ov_m14 - (-1.0)) < 1e-12, f"Expected Q_ov(m0=1.4)=-1, got {Q_ov_m14}"
    assert delta_n_minus == -1, f"Expected Delta n_- == -1, got {delta_n_minus}"

    # 2.3 Random pure-gauge Q=0 vacuum control
    rng = np.random.default_rng(1702)
    g_vac = random_su2(dims, rng, scale=4.0)
    U_vac_triv = np.broadcast_to(I2, dims + (4, 2, 2)).copy()
    U_vac_pure_gauge = gauge_transform_links(U_vac_triv, g_vac)
    ev_vac_m1 = sp_eigvalsh(
        build_HW_real_dense(U_vac_pure_gauge, dims, 1.0),
        driver="evd",
        check_finite=False,
        overwrite_a=True,
    )
    Q_ov_vac = -0.5 * float(np.sum(np.sign(ev_vac_m1)))
    assert abs(Q_ov_vac) < 1e-12, f"Expected Q_ov(pure-gauge Q=0)=0, got {Q_ov_vac}"

    # 2.4 Exact local SU(2) gauge invariance of full 2,048-eigenvalue spectrum & Q_ov
    g_inst = random_su2(dims, rng, scale=4.0)
    U_inst_g = gauge_transform_links(U_inst, g_inst)
    ev_inst_m1_g = sp_eigvalsh(
        build_HW_real_dense(U_inst_g, dims, 1.0),
        driver="evd",
        check_finite=False,
        overwrite_a=True,
    )
    Q_ov_m1_g = -0.5 * float(np.sum(np.sign(ev_inst_m1_g)))
    spec_gauge_err = float(np.max(np.abs(ev_inst_m1 - ev_inst_m1_g)))
    rel_gauge_err = spec_gauge_err / float(np.max(np.abs(ev_inst_m1)))
    assert abs(Q_ov_m1_g - Q_ov_m1) < 1e-12
    assert spec_gauge_err < 5e-13 and rel_gauge_err < 5e-14, f"spec_gauge_err = {spec_gauge_err:.3e}"

    print(f"\n  Exact single real zero crossing at m_c ~= {m_c:.6f} (bracketed by m_0 = 0.86 -> 1.00):")
    print(f"    At m_0=0.86: |lambda_0| = {abs_086[0]:.2e}, next closest |lambda_1| = {abs_086[1]:.5f} (NON-KRAMERS SINGLE MODE!)")
    print(f"  Full 2,048-eigenvalue Neuberger overlap index Q_ov = -(1/2) Tr sgn(H_W):")
    print(f"    U^(Q=1), m_0 = 0.0 : n_- = {n_neg_m0:4d}, Q_ov = {Q_ov_m0:+4.1f}, min|lambda| = {np.min(np.abs(ev_inst_m0)):.5f}")
    print(f"    U^(Q=1), m_0 = 1.0 : n_- = {n_neg_m1:4d}, Q_ov = {Q_ov_m1:+4.1f}, min|lambda| = {np.min(np.abs(ev_inst_m1)):.5f}  (Delta n_- = {delta_n_minus:+d})")
    print(f"    U^(Q=1)^g, m_0=1.0 : Q_ov = {Q_ov_m1_g:+4.1f}, max|lambda(U)-lambda(U^g)| = {spec_gauge_err:.2e} (rel {rel_gauge_err:.2e})")
    print(f"    U^(Q=0) pure gauge : Q_ov = {Q_ov_vac:+4.1f}, min|lambda| = {np.min(np.abs(ev_vac_m1)):.5f}")
    return {
        "s_w": float(s_w),
        "avg_plaq": float(avg_plaq),
        "m_c": float(m_c),
        "closest_086": float(abs_086[0]),
        "second_086": float(abs_086[1]),
        "q_ov_m0": float(Q_ov_m0),
        "q_ov_m1": float(Q_ov_m1),
        "delta_n_minus": int(delta_n_minus),
        "q_ov_vac": float(Q_ov_vac),
        "spec_gauge_err": float(spec_gauge_err),
        "rel_gauge_err": float(rel_gauge_err),
    }


# =============================================================================
# SECTION 3: GENUINE REAL-SPACE 4D LATTICE SU(2) pi_4(SU(2)) = Z_2 SPECTRAL FLOW
# =============================================================================


def run_section_3() -> Dict[str, float]:
    t0 = time.perf_counter()
    print("\n" + "=" * 88)
    print("SECTION 3: Genuine Real-Space 4D Lattice SU(2) pi_4(SU(2)) = Z_2 Real-Bundle Holonomy")
    print("=" * 88)

    # Construct 3^4 BPST Q=-1 instanton and Q=+1 anti-instanton building blocks (verified individually!)
    U_inst3 = make_bpst_instanton((3, 3, 3, 3), R_cut=2.0, anti=False, center=(1.5, 1.5, 1.5, 1.5))
    U_anti3 = make_bpst_instanton((3, 3, 3, 3), R_cut=2.0, anti=True, center=(1.5, 1.5, 1.5, 1.5))
    m0_loop = 1.5
    ev_i3 = np.linalg.eigvalsh(build_HW_real_dense(U_inst3, (3, 3, 3, 3), m0_loop))
    ev_a3 = np.linalg.eigvalsh(build_HW_real_dense(U_anti3, (3, 3, 3, 3), m0_loop))
    q_i3 = -0.5 * float(np.sum(np.sign(ev_i3)))
    q_a3 = -0.5 * float(np.sum(np.sign(ev_a3)))
    assert abs(q_i3 - (-1.0)) < 1e-12 and abs(q_a3 - (+1.0)) < 1e-12
    print(
        f"  3^4 building blocks at m_0={m0_loop:.1f}: "
        f"Q_ov(I) = {q_i3:+.1f} (gap {np.min(np.abs(ev_i3)):.4f}), "
        f"Q_ov(I_bar) = {q_a3:+.1f} (gap {np.min(np.abs(ev_a3)):.4f})"
    )

    # Assemble 4D periodic torus T^4 = 3 x 3 x 3 x 6 (162 sites, 648 SU(2) links, dim = 1,296)
    # Witten (1982) / Bar-Campos (2001) non-contractible pi_4(SU(2)) = Z_2 loop in Q_ov = 0 sector:
    #   - Left half (x_4 in {0,1,2}): Q=-1 instanton rotated by g_L(tau) = exp(i pi tau tau_3)
    #   - Right half (x_4 in {3,4,5}): Q=+1 anti-instanton held fixed
    #   - Connecting wall links U_4(x_4=2), U_4(x_4=5) held fixed (so at tau=1, g_L(1)=-I_2 is in Z_2
    #     center and U(1) === U(0) up to optional smooth local SU(2) gauge transformation h(x)!)
    dims = (3, 3, 3, 6)
    Nsite = 3 * 3 * 3 * 6
    N = 8 * Nsite

    # Fixed real orthonormal basis W_+ (1296 x 648) for gamma_5 = +1
    W_plus = np.zeros((N, N // 2), dtype=float)
    for i in range(Nsite):
        W_plus[8 * i : 8 * i + 8, 4 * i : 4 * i + 4] = _W_PLUS_LOC

    def make_loop_U(
        U_L: np.ndarray,
        U_R: np.ndarray,
        tau: float,
        pert: Optional[np.ndarray] = None,
        h_log: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        U = np.zeros(dims + (4, 2, 2), dtype=complex)
        gL = math.cos(math.pi * tau) * I2 + 1.0j * math.sin(math.pi * tau) * S3
        gLd = gL.conj().T
        for x3 in range(3):
            for mu in range(4):
                if mu == 3 and x3 == 2:
                    U[:, :, :, 2, 3] = I2 if pert is None else pert[:, :, :, 2, 3]
                    U[:, :, :, 5, 3] = I2 if pert is None else pert[:, :, :, 5, 3]
                else:
                    uL = U_L[:, :, :, x3, mu] if pert is None else (U_L[:, :, :, x3, mu] @ pert[:, :, :, x3, mu])
                    uR = U_R[:, :, :, x3, mu] if pert is None else (U_R[:, :, :, x3, mu] @ pert[:, :, :, x3 + 3, mu])
                    U[:, :, :, x3, mu] = gL @ uL @ gLd
                    U[:, :, :, x3 + 3, mu] = uR
        if h_log is not None:
            h_tau = su2_exp_vec(tau * h_log)
            U = gauge_transform_links(U, h_tau)
        return U

    def compute_real_bundle_holonomy(
        label: str,
        U_L: np.ndarray,
        U_R: np.ndarray,
        n_steps: int,
        pert: Optional[np.ndarray] = None,
        h_log: Optional[np.ndarray] = None,
        verbose_table: bool = False,
        also_check_half_stride: bool = False,
    ) -> Dict[str, float]:
        t1 = time.perf_counter()
        U0 = make_loop_U(U_L, U_R, 0.0, pert=pert, h_log=h_log)
        U1 = make_loop_U(U_L, U_R, 1.0, pert=pert, h_log=h_log)
        H0 = build_HW_real_dense(U0, dims, m0_loop)
        H1 = build_HW_real_dense(U1, dims, m0_loop)

        # Build endpoint real orthogonal gauge matrix G_h (N x N) such that G_h H0 G_h^T == H1
        if h_log is not None:
            h1 = su2_exp_vec(h_log)
            Ch = u_to_coeffs(h1).reshape(Nsite, 4)
            G_blks = np.einsum("na,aij->nij", Ch, _G_SU2_REAL)  # (Nsite, 8, 8)
            link_diff = float(np.max(np.abs(U1 - U0)))
        else:
            G_blks = np.broadcast_to(np.eye(8, dtype=float), (Nsite, 8, 8)).copy()
            link_diff = float(np.max(np.abs(U1 - U0)))

        # Verify exact gauge covariance H1 == G_h H0 G_h^T to < 1e-13 (two-step contraction: O(V^2 * 8^3))
        if h_log is not None:
            H0_4d = H0.reshape(Nsite, 8, Nsite, 8)
            tmp_g = np.einsum("nij,njmk->nimk", G_blks, H0_4d)
            H0_g = np.einsum("nimk,mlk->niml", tmp_g, G_blks).reshape(N, N)
            end_gauge_err = float(np.max(np.abs(H0_g - H1)))
        else:
            end_gauge_err = float(np.max(np.abs(H0 - H1)))
        assert end_gauge_err < 1e-13, f"Endpoint gauge covariance failed: {end_gauge_err}"

        # Collect V_raw along k = 0..n_steps (closing k=n_steps via exact V_raw = G_h V0)
        V_raw_list: List[np.ndarray] = []
        gap_list: List[float] = []
        q_list: List[float] = []
        for k in range(n_steps + 1):
            tau = k / n_steps
            if k == 0:
                ev, vec = np.linalg.eigh(H0)
                V_raw = vec[:, ev > 0.0]
                gap_k = float(np.min(np.abs(ev)))
                q_k = -0.5 * float(np.sum(np.sign(ev)))
            elif k == n_steps:
                V_raw = np.einsum("nij,njk->nik", G_blks, V_raw_list[0].reshape(Nsite, 8, N // 2)).reshape(N, N // 2)
                gap_k = gap_list[0]
                q_k = q_list[0]
            else:
                Hk = build_HW_real_dense(make_loop_U(U_L, U_R, tau, pert=pert, h_log=h_log), dims, m0_loop)
                ev, vec = np.linalg.eigh(Hk)
                V_raw = vec[:, ev > 0.0]
                gap_k = float(np.min(np.abs(ev)))
                q_k = -0.5 * float(np.sum(np.sign(ev)))

            assert abs(q_k) < 1e-12, f"Left Q_ov=0 sector at tau={tau}: Q_ov={q_k}"
            V_raw_list.append(V_raw)
            gap_list.append(gap_k)
            q_list.append(q_k)

        def _transport_stride(stride: int, record_table: bool) -> Dict[str, object]:
            idxs = list(range(0, n_steps + 1, stride))
            eff_steps = len(idxs) - 1
            V0 = V_raw_list[0]
            V_prev = V0.copy()
            V_raw_prev = V0
            min_sv_step = 1e9
            cum_slogdet_sgn = 1.0
            trace_rows: List[Tuple[float, float, float, float, float]] = []
            for pos, k in enumerate(idxs):
                tau = k / n_steps
                V_raw = V_raw_list[k]
                if pos > 0:
                    O_ov = V_prev.T @ V_raw
                    u_s, s_s, vt_s = np.linalg.svd(O_ov, full_matrices=False)
                    min_sv_step = min(min_sv_step, float(np.min(s_s)))
                    V_aligned = V_raw @ (vt_s.T @ u_s.T)
                    sv_floor = 0.88 if eff_steps >= 8 else (0.65 if eff_steps >= 4 else 0.45)
                    assert float(np.min(s_s)) > sv_floor, (
                        f"Step overlap singular value too small ({eff_steps} steps): {np.min(s_s)}"
                    )
                    V_prev = V_aligned
                    s_raw, _ = np.linalg.slogdet(V_raw_prev.T @ V_raw)
                    cum_slogdet_sgn *= float(s_raw)
                    V_raw_prev = V_raw
                if record_table or pert is not None:
                    s_m, ld_m = np.linalg.slogdet(W_plus.T @ V_prev)
                    trace_rows.append((tau, q_list[k], gap_list[k], float(s_m), float(ld_m)))
                else:
                    trace_rows.append((tau, q_list[k], gap_list[k], 0.0, -999.0))
            G_T_V1 = np.einsum(
                "nij,njk->nik",
                np.swapaxes(G_blks, 1, 2),
                V_prev.reshape(Nsite, 8, N // 2),
            ).reshape(N, N // 2)
            W_hol = V0.T @ G_T_V1
            orth_err = float(np.max(np.abs(W_hol.T @ W_hol - np.eye(N // 2))))
            det_hol, logabs_hol = np.linalg.slogdet(W_hol)
            assert orth_err < 1e-13
            assert abs(logabs_hol) < 1e-12
            assert abs(det_hol - cum_slogdet_sgn) < 1e-12
            if trace_rows[0][4] > -120.0:
                ratio_sgn = trace_rows[-1][3] / trace_rows[0][3]
                mag_diff = abs(trace_rows[-1][4] - trace_rows[0][4])
                assert abs(ratio_sgn - det_hol) < 1e-12
                assert mag_diff < 1e-11
            return {
                "det_hol": float(det_hol),
                "cum_slogdet_sgn": float(cum_slogdet_sgn),
                "min_sv": min_sv_step,
                "orth_err": orth_err,
                "trace_rows": trace_rows,
            }

        fine = _transport_stride(1, verbose_table)
        coarse = _transport_stride(2, False) if (also_check_half_stride and n_steps % 2 == 0) else None
        if coarse is not None:
            assert coarse["det_hol"] == fine["det_hol"], (
                f"Step-refinement holonomy mismatch: n={n_steps//2} -> {coarse['det_hol']} vs n={n_steps} -> {fine['det_hol']}"
            )

        min_gap = float(min(gap_list))
        dt = time.perf_counter() - t1
        print(
            f"\n  [{label}] ({dt:.2f} s, n_steps={n_steps}):\n"
            f"    ||U(1)-U(0)||_max = {link_diff:.3f}, ||G_h H0 G_h^T - H1|| = {end_gauge_err:.2e}\n"
            f"    min_gap(|H_W|)    = {min_gap:.4f}, min_sv(n={n_steps}) = {fine['min_sv']:.4f}, orth_err = {fine['orth_err']:.2e}\n"
            f"    det(W_hol)        = {fine['det_hol']:+.1f}  (slogdet cross-check: {fine['cum_slogdet_sgn']:+.1f})"
        )
        if coarse is not None:
            print(
                f"    Step-refinement   : n={n_steps//2} det={coarse['det_hol']:+.1f} (min_sv={coarse['min_sv']:.4f})"
                f" -> n={n_steps} det={fine['det_hol']:+.1f} (min_sv={fine['min_sv']:.4f})  [INVARIANT]"
            )
        trace_rows = fine["trace_rows"]
        if verbose_table:
            print(f"    {'tau':>6s} | {'Q_ov':>5s} | {'gap(|H_W|)':>10s} | {'sgn(det M_Weyl)':>15s} | {'log|det M_Weyl|':>15s}")
            print("    " + "-" * 64)
            for tau, q_k, gap_k, s_m, ld_m in trace_rows:
                print(f"    {tau:6.3f} | {q_k:+5.1f} | {gap_k:10.5f} | {s_m:+15.0f} | {ld_m:+15.5f}")

        out: Dict[str, float] = {
            "det_hol": float(fine["det_hol"]),
            "min_gap": min_gap,
            "min_sv": float(fine["min_sv"]),
            "orth_err": float(fine["orth_err"]),
            "end_gauge_err": end_gauge_err,
            "sgn_m0": float(trace_rows[0][3]),
            "sgn_m1": float(trace_rows[-1][3]),
            "ld_m0": float(trace_rows[0][4]),
            "ld_m1": float(trace_rows[-1][4]),
        }
        if coarse is not None:
            out["det_hol_coarse"] = float(coarse["det_hol"])
            out["min_sv_coarse"] = float(coarse["min_sv"])
        return out

    # Build generic small SU(2) background perturbation (eps=0.05) and non-trivial smooth endpoint gauge h(x)
    rng = np.random.default_rng(2026)
    pert = random_su2(dims + (4,), rng, scale=0.05)
    h_log = 0.15 * rng.normal(size=dims + (3,))  # non-trivial smooth endpoint gauge h(x) in SU(2)
    U_vac3 = np.broadcast_to(I2, (3, 3, 3, 3, 4, 2, 2)).copy()

    # Loop A: Perturbed NON-CONTRACTIBLE pi_4(SU(2))=Z_2 loop with non-trivial gauge endpoint U(1) = U(0)^h
    # Verified on BOTH n_steps=4 (coarse stride-2) and n_steps=8 (fine stride-1) sharing eigenspaces!
    res_nonc_pert = compute_real_bundle_holonomy(
        "NON-CONTRACTIBLE pi_4(SU(2))=Z_2 (I + I_bar, eps=0.05, U(1)=U(0)^h)",
        U_inst3,
        U_anti3,
        n_steps=8,
        pert=pert,
        h_log=h_log,
        verbose_table=True,
        also_check_half_stride=True,
    )
    assert res_nonc_pert["det_hol"] == -1.0
    assert res_nonc_pert["det_hol_coarse"] == -1.0
    assert res_nonc_pert["sgn_m1"] == -res_nonc_pert["sgn_m0"]

    # Loop B: Unperturbed NON-CONTRACTIBLE pure closed loop U(1) === U(0) (n_steps=4, perturbation invariance!)
    res_nonc_clean = compute_real_bundle_holonomy(
        "NON-CONTRACTIBLE pi_4(SU(2))=Z_2 (I + I_bar, clean closed loop U(1)=U(0))",
        U_inst3,
        U_anti3,
        n_steps=4,
        pert=None,
        h_log=None,
        verbose_table=False,
    )
    assert res_nonc_clean["det_hol"] == -1.0

    # Loop C: Perturbed CONTRACTIBLE control loop (Vac + Vac, same eps=0.05 & same h(x))
    res_contr = compute_real_bundle_holonomy(
        "CONTRACTIBLE CONTROL (Vac + Vac, eps=0.05, U(1)=U(0)^h)",
        U_vac3,
        U_vac3,
        n_steps=2,
        pert=pert,
        h_log=h_log,
        verbose_table=True,
    )
    assert res_contr["det_hol"] == +1.0
    assert res_contr["sgn_m1"] == res_contr["sgn_m0"]

    # Multi-doublet Witten Z_2 anomaly table: det(W_hol^{(N_d)}) = (det W_hol^{(1)})^{N_d} = (-1)^{N_d}
    det1 = int(round(res_nonc_pert["det_hol"]))
    print("\n  Exact 4D Lattice Witten SU(2)_L Global Anomaly Table (from real-space det(W_hol) = -1):")
    print(f"  {'Sector':42s} | {'N_d':>4s} | {'det(W_hol)^(N_d)':>16s} | {'Status':>14s}")
    print("  " + "-" * 84)
    cases = [
        ("Single-taste Weyl SU(2)_L doublet", 1),
        ("2-taste Kahler-Dirac Psi_D (doubled)", 2),
        ("Quarks only (N_c = 3, no lepton)", 3),
        ("VPFT generation (N_c = 3 quarks + 1 lepton)", 4),
    ]
    for desc, nd in cases:
        sgn_nd = det1 ** nd
        status = "ANOMALY-FREE" if sgn_nd == 1 else "ANOMALOUS (Z_2)"
        print(f"  {desc:42s} | {nd:4d} | {sgn_nd:+16d} | {status:>14s}")
    assert (det1 ** 1) == -1
    assert (det1 ** 2) == +1
    assert (det1 ** 3) == -1
    assert (det1 ** 4) == +1

    return {
        "q_i3": float(q_i3),
        "q_a3": float(q_a3),
        "det_hol_pert_n8": float(res_nonc_pert["det_hol"]),
        "det_hol_pert_n4": float(res_nonc_pert["det_hol_coarse"]),
        "min_sv_pert_n8": float(res_nonc_pert["min_sv"]),
        "min_sv_pert_n4": float(res_nonc_pert["min_sv_coarse"]),
        "min_gap_pert": float(res_nonc_pert["min_gap"]),
        "end_gauge_err_pert": float(res_nonc_pert["end_gauge_err"]),
        "orth_err_pert": float(res_nonc_pert["orth_err"]),
        "sgn_m_ratio_pert": float(res_nonc_pert["sgn_m1"] / res_nonc_pert["sgn_m0"]),
        "det_hol_clean_n4": float(res_nonc_clean["det_hol"]),
        "det_hol_contr": float(res_contr["det_hol"]),
        "sgn_m_ratio_contr": float(res_contr["sgn_m1"] / res_contr["sgn_m0"]),
        "witten_parity_nd4": int(det1 ** 4),
    }
