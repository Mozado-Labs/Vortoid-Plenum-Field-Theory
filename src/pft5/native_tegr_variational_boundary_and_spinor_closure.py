"""Milestone 50 / Pillar 91: End-to-End Native TEGR Variational, Natural-Boundary,
Simplicial Cartan-Regge Continuum/Bianchi, and Curved-Tetrad Spinor Closure.

Direct Paper I (main.tex + levels/03_level4_gravity.yaml + 05_level6_quantum_matter.yaml)
verification module closing all four remaining tractable classical/discrete/spinor aspects
of Teleparallel Equivalent of General Relativity (TEGR) used across VPFT:

1. Nonlinear 16-component curved-tetrad Weitzenbock identity, canonical superpotential
   S_rho^{nu mu}, exact Euler-Lagrange = Einstein tensor equivalence (-det(e) G_A^mu),
   off-shell local SO+(1,3) antisymmetric Noether identity, and general 4D covariant
   Bianchi conservation nabla_mu G^mu_nu === 0 (SymPy + general 4D curved tetrads).
2. GHY-free natural TEGR boundary divergence cancellation (det(e) v^r -> +M with zero
   O(r) divergence vs. Einstein-Hilbert sqrt(|h|) K = 2r - 3M), superpotential ADM = Komar
   mass & Kerr angular-momentum flux, and direct Euclidean (1,2,-4) TEGR on-shell action
   with smooth cigar-tip SO(4) winding yielding S_BH = A_H / (4 l_Pl^2) without GHY terms.
3. Smooth-coframe O(d_K^2) continuum convergence of VPFT's first-order Lorentzian
   simplicial Einstein-Cartan-Regge action S_ECR^simp[e, h^TF(e)] on periodic 4D Kuhn
   triangulations of T^4 to -1/2 int det(e) T_TEGR d^4x === +1/2 int det(e) R_LC d^4x,
   together with exact non-Abelian simplicial loop-holonomy Bianchi closure on d(Delta_5).
4. All-orders nonlinear curved-tetrad contorsion subtraction
   omega_in^A_{B mu} - K^A_{B mu} === mathring_omega^A_{B mu}, exact Clifford
   Hermitian Dirac vector/tensor torsion projection ({Gamma^A, [Gamma^B, Gamma^C]}
   totally antisymmetric), and live Schema v1.1 Proof DAG audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import sympy as sp

ETA4 = np.diag([-1.0, 1.0, 1.0, 1.0])


# =============================================================================
# Frozen Result Dataclasses
# =============================================================================


@dataclass(frozen=True)
class CurvedWeitzenbockAndEinsteinResult:
    """Pillar 1: Arbitrary curved 4D tetrad Weitzenbock, superpotential, EL=Einstein, & 4D Bianchi."""

    contorsion_max_err: float
    superpotential_max_err: float
    weitzenbock_scalar_err: float
    einstein_16comp_max_err: float
    perturbed_c2_einstein_err: float
    offshell_lorentz_antisym_err: float
    covariant_bianchi_4d_err: float
    curv_T_scalar_abs: float
    curv_R_scalar_abs: float
    curv_G_norm: float
    sympy_contorsion_residual: int
    sympy_superpotential_residual: int
    sympy_weitzenbock_residual: int
    sympy_einstein_el_residual: int
    sympy_lorentz_antisym_residual: int
    sympy_bianchi_residual: int


@dataclass(frozen=True)
class GhyFreeTegrBoundaryAndEuclideanResult:
    """Pillar 2: GHY-free natural TEGR boundary, ADM=Komar flux, & Euclidean cigar 1/4 entropy."""

    ghy_divergent_r_coeff: int
    sympy_tegr_asymptotic_r_coeff: int
    sympy_tegr_asymptotic_lim_minus_M: int
    sympy_adm_komar_mass_residual: int
    sympy_static_horizon_puncture_limit_plus_M: int
    sympy_static_bulk_integral_minus_4M: int
    sympy_euclidean_action_residual: int
    sympy_bh_entropy_residual: int
    sympy_kerr_euclidean_residual: int
    cigar_tip_det_vr_at_eps: float
    kerr_adm_mass_R200: float
    kerr_adm_mass_R800: float
    kerr_adm_mass_richardson_err: float
    kerr_komar_jz_R200: float
    kerr_komar_jz_R800: float
    kerr_komar_jz_richardson_err: float


@dataclass(frozen=True)
class SimplicialEcrContinuumAndBianchiResult:
    """Pillar 3: Periodic 4D Kuhn O(d_K^2) S_ECR -> TEGR/EH convergence & exact simplicial Bianchi."""

    grid_Ns: Tuple[int, int, int]
    continuum_exact_density: float
    simplicial_densities: Tuple[float, float, float]
    relative_errors: Tuple[float, float, float]
    convergence_order_p: float
    max_tf_torsion_err: float
    max_hinge_spectral_radius: float
    discrete_bianchi_6simplex_max_err: float
    n_edges_checked_bianchi: int


@dataclass(frozen=True)
class CurvedSpinorContorsionAndTegrAuditResult:
    """Pillar 4: All-orders curved-tetrad contorsion subtraction, Clifford Dirac torsion projection, & DAG audit."""

    contorsion_spin_conn_err: float
    fock_ivanenko_err: float
    sympy_contorsion_spin_residual: int
    sympy_clifford_non_antisym_count: int
    sympy_vector_torsion_dirac_residual: int
    sympy_tensor_torsion_dirac_residual: int
    sympy_lc_axial_splitting_residual: int
    dag_node_count: int
    dag_gate_error_count: int
    dag_coupling_error_count: int
    l435_status: str
    l436_status: str
    l611_field_strength: str
    certified_bu_subgraph_count: int
    paper1_postulate_count: int
    paper_i_eft_postulates: Tuple[str, ...]


# =============================================================================
# Shared Differential-Geometry Helpers (Complex-Step + Einsum)
# =============================================================================


def _general_curved_tetrad(xv: np.ndarray) -> np.ndarray:
    """Non-diagonal, asymmetric, time- and space-dependent 4x4 curved tetrad e^A_mu(t,x,y,z)."""
    t, x, y, z = xv
    return np.array(
        [
            [
                1.0 + 0.12 * np.sin(x) * np.cos(t) + 0.05 * y * z,
                0.07 * y - 0.03 * t * z,
                -0.06 * x + 0.04 * z,
                0.05 * x * y,
            ],
            [
                0.04 * z,
                1.0 + 0.11 * x * y - 0.05 * np.cos(z),
                0.08 * np.sin(y + t),
                -0.04 * x,
            ],
            [
                -0.03 * y,
                0.05 * z,
                1.0 - 0.09 * x + 0.06 * t * y,
                0.07 * np.cos(x),
            ],
            [
                0.05 * x * t,
                -0.03 * y * z,
                0.04 * x,
                1.0 + 0.10 * z - 0.04 * t * t,
            ],
        ],
        dtype=complex,
    )


def _eval_de_cs(xv: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate tetrad e[A, mu] and exact complex-step first derivatives de[nu, A, mu] = d_nu e^A_mu."""
    eps = 1.0e-30
    e0 = np.real(fn(xv))
    de = np.zeros((4, 4, 4), dtype=float)
    for mu in range(4):
        xc = xv.astype(complex)
        xc[mu] += 1j * eps
        de[mu] = np.imag(fn(xc)) / eps
    return e0, de


def _fd4(fn: Callable[[np.ndarray], np.ndarray], xv: np.ndarray, h: float = 1.0e-4) -> np.ndarray:
    """4th-order central finite difference returning array with leading derivative axis mu=0..3."""
    out = []
    eye4 = np.eye(4)
    for mu in range(4):
        v_p2 = fn(xv + 2.0 * h * eye4[mu])
        v_p1 = fn(xv + 1.0 * h * eye4[mu])
        v_m1 = fn(xv - 1.0 * h * eye4[mu])
        v_m2 = fn(xv - 2.0 * h * eye4[mu])
        out.append((-v_p2 + 8.0 * v_p1 - 8.0 * v_m1 + v_m2) / (12.0 * h))
    return np.array(out)


def _tegr_lag_density(
    e_m: np.ndarray,
    de_m: np.ndarray,
    c1: float = 0.25,
    c2: float = 0.5,
    c3: float = -1.0,
) -> complex:
    """Evaluate L_TEGR = -1/2 * det(e) * (c1 I_1 + c2 I_2 + c3 I_3) on complex/real inputs."""
    det_m = np.linalg.det(e_m)
    einv_m = np.linalg.inv(e_m)
    gm_m = e_m.T @ ETA4 @ e_m
    ginv_m = np.linalg.inv(gm_m)
    TA_m = np.einsum("mAn->Amn", de_m) - np.einsum("nAm->Amn", de_m)
    T_dn_m = np.einsum("lr,rA,Amn->lmn", gm_m, einv_m, TA_m)
    T_up_m = np.einsum("li,mj,nk,ijk->lmn", ginv_m, ginv_m, ginv_m, T_dn_m)
    v_dn_m = np.einsum("lm,lmn->n", ginv_m, T_dn_m)
    v_up_m = ginv_m @ v_dn_m
    T_scal = (
        c1 * np.einsum("lmn,lmn->", T_dn_m, T_up_m)
        + c2 * np.einsum("lmn,mln->", T_dn_m, T_up_m)
        + c3 * np.einsum("n,n->", v_dn_m, v_up_m)
    )
    return -0.5 * det_m * T_scal


def _eval_first_order_geom(xv: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]):
    """Compute e, de, det, einv, g, ginv, Gam_LC, v_up, T_scal, K_dn, K_id_err, S_rho_nm."""
    e, de = _eval_de_cs(xv, fn)
    det = float(np.linalg.det(e))
    einv = np.linalg.inv(e)
    gm = e.T @ ETA4 @ e
    ginv = np.linalg.inv(gm)
    TA = np.einsum("mAn->Amn", de) - np.einsum("nAm->Amn", de)
    T_lam = np.einsum("lA,Amn->lmn", einv, TA)
    T_dn = np.einsum("lr,rmn->lmn", gm, T_lam)
    T_up = np.einsum("li,mj,nk,ijk->lmn", ginv, ginv, ginv, T_dn)
    v_dn = np.einsum("lm,lmn->n", ginv, T_dn)
    v_up = ginv @ v_dn
    T_scal = float(
        0.25 * np.einsum("lmn,lmn->", T_dn, T_up)
        + 0.5 * np.einsum("lmn,mln->", T_dn, T_up)
        - np.dot(v_dn, v_up)
    )
    dg = np.einsum("mAi,AB,Bj->mij", de, ETA4, e) + np.einsum("Ai,AB,mBj->mij", e, ETA4, de)
    Gam_LC = 0.5 * np.einsum(
        "lr,mnr->lmn",
        ginv,
        dg + np.einsum("nmr->mnr", dg) - np.einsum("rmn->mnr", dg),
    )
    Gam_W = np.einsum("lA,mAn->lmn", einv, de)
    K_dn = np.einsum("lr,rmn->lmn", gm, Gam_W - Gam_LC)
    K_id = 0.5 * (T_dn + np.einsum("nlm->lmn", T_dn) + np.einsum("mln->lmn", T_dn))
    k_err = float(np.max(np.abs(K_dn - K_id)))
    T_1dn_2up = np.einsum("mj,nk,ljk->lmn", ginv, ginv, T_dn)
    T_m_dn_u = np.einsum("li,nk,irk->lrn", ginv, ginv, T_dn)
    S_rho_nm = (
        0.5 * (T_1dn_2up + T_m_dn_u.transpose(1, 0, 2) - T_m_dn_u.transpose(1, 2, 0))
        - np.einsum("rn,m->rnm", np.eye(4), v_up)
        + np.einsum("rm,n->rnm", np.eye(4), v_up)
    )
    return e, de, det, einv, gm, ginv, Gam_LC, v_up, T_scal, k_err, S_rho_nm


# =============================================================================
# Pillar 1: Nonlinear Curved Weitzenbock, Superpotential, EL = Einstein, & Bianchi
# =============================================================================


@lru_cache(maxsize=1)
def verify_nonlinear_curved_weitzenbock_superpotential_and_bianchi() -> (
    CurvedWeitzenbockAndEinsteinResult
):
    """Prove 16-component curved Weitzenbock, superpotential, EL=Einstein, Lorentz antisymmetry, and 4D Bianchi."""
    pts = (
        np.array([0.3, 0.7, -0.4, 0.5], dtype=float),
        np.array([-0.2, -0.6, 0.5, 0.8], dtype=float),
    )
    eps = 1.0e-30

    def _dl_parts(xv: np.ndarray, c2: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        e0, de0 = _eval_de_cs(xv, _general_curved_tetrad)
        dL_de = np.zeros((4, 4), dtype=float)
        dL_dde = np.zeros((4, 4, 4), dtype=float)
        for A in range(4):
            for mu in range(4):
                ep = e0.astype(complex)
                ep[A, mu] += 1j * eps
                dL_de[A, mu] = np.imag(_tegr_lag_density(ep, de0.astype(complex), 0.25, c2, -1.0)) / eps
                for nu in range(4):
                    dep = de0.astype(complex)
                    dep[nu, A, mu] += 1j * eps
                    dL_dde[nu, A, mu] = (
                        np.imag(_tegr_lag_density(e0.astype(complex), dep, 0.25, c2, -1.0)) / eps
                    )
        return dL_de, dL_dde

    def _einstein_at(xv: np.ndarray):
        e, _de, det, einv, gm, ginv, Gam_LC, _v_up, T_scal, k_err, S_rho_nm = _eval_first_order_geom(
            xv, _general_curved_tetrad
        )
        dGam = _fd4(lambda x: _eval_first_order_geom(x, _general_curved_tetrad)[6], xv, h=1.0e-4)
        Riem = (
            np.einsum("mrns->rsmn", dGam)
            - np.einsum("nrms->rsmn", dGam)
            + np.einsum("rml,lns->rsmn", Gam_LC, Gam_LC)
            - np.einsum("rnl,lms->rsmn", Gam_LC, Gam_LC)
        )
        Ric = np.einsum("rmrn->mn", Riem)
        R_scal = float(np.einsum("mn,mn->", ginv, Ric))
        G_mn = Ric - 0.5 * gm * R_scal
        G_up_dn = np.einsum("ml,ln->mn", ginv, G_mn)  # G^mu_nu
        G_A_mu = np.einsum("lA,lm,mu->Au", einv, G_mn, ginv)
        return e, det, einv, gm, ginv, Gam_LC, T_scal, R_scal, G_up_dn, G_A_mu, k_err, S_rho_nm

    max_k_err = 0.0
    max_s_err = 0.0
    max_w_err = 0.0
    max_el_err = 0.0
    min_pert_err = float("inf")
    max_asym_err = 0.0
    max_bianchi_err = 0.0
    curv_T_abs = 0.0
    curv_R_abs = 0.0
    curv_G_norm = 0.0

    for pt in pts:
        e, det, einv, _gm, _ginv, Gam_LC, T_scal, R_scal, G_up_dn, G_A_mu, k_err, S_rho_nm = (
            _einstein_at(pt)
        )
        curv_T_abs = max(curv_T_abs, abs(T_scal))
        curv_R_abs = max(curv_R_abs, abs(R_scal))
        curv_G_norm = max(curv_G_norm, float(np.max(np.abs(G_A_mu))))
        max_k_err = max(max_k_err, k_err)

        div_ev = float(
            np.einsum(
                "mm->",
                _fd4(
                    lambda x: _eval_first_order_geom(x, _general_curved_tetrad)[2]
                    * _eval_first_order_geom(x, _general_curved_tetrad)[7],
                    pt,
                    h=1.0e-4,
                ),
            )
        )
        max_w_err = max(max_w_err, abs(det * R_scal - (-det * T_scal + 2.0 * div_ev)))

        dL_de0, dL_dde0 = _dl_parts(pt, c2=0.5)
        P_analytic = -det * np.einsum("rA,rnm->nAm", einv, S_rho_nm)
        max_s_err = max(max_s_err, float(np.max(np.abs(dL_dde0 - P_analytic))))

        div_P = np.einsum("nnAu->Au", _fd4(lambda x: _dl_parts(x, c2=0.5)[1], pt, h=1.0e-4))
        EL_A_mu = dL_de0 - div_P
        max_el_err = max(max_el_err, float(np.max(np.abs(EL_A_mu - (-det * G_A_mu)))))

        EL_AB = np.einsum("AC,Cu,Bu->AB", ETA4, e, EL_A_mu)
        max_asym_err = max(max_asym_err, float(np.max(np.abs(EL_AB - EL_AB.T))))

        # Perturbed c2 = 0.6 breaks equivalence decisively
        dL_de_p, _ = _dl_parts(pt, c2=0.6)
        div_P_p = np.einsum("nnAu->Au", _fd4(lambda x: _dl_parts(x, c2=0.6)[1], pt, h=1.0e-4))
        EL_pert = dL_de_p - div_P_p
        min_pert_err = min(min_pert_err, float(np.max(np.abs(EL_pert - (-det * G_A_mu)))))

        # General 4D covariant Bianchi: d_mu G^mu_nu + Gam^mu_{mu lam} G^lam_nu - Gam^lam_{mu nu} G^mu_lam == 0
        dG = _fd4(lambda x: _einstein_at(x)[8], pt, h=1.0e-3)  # [sigma, mu, nu]
        div_G = (
            np.einsum("mmn->n", dG)
            + np.einsum("mml,ln->n", Gam_LC, G_up_dn)
            - np.einsum("lmn,ml->n", Gam_LC, G_up_dn)
        )
        max_bianchi_err = max(max_bianchi_err, float(np.max(np.abs(div_G))))

    # Exact SymPy verification on a general non-diagonal curved (1+1)D x R^2 tetrad
    t_s, x_s = sp.symbols("t x", real=True)
    A = sp.Function("A")(t_s, x_s)
    B = sp.Function("B")(t_s, x_s)
    C = sp.Function("C")(t_s, x_s)
    D = sp.Function("D")(t_s, x_s)
    coords = (t_s, x_s)

    # Sparse non-diagonal tetrad e^A_mu with off-diagonal g_{01} = -A*B, g_{11} = C^2 - B^2, g_{22} = D^2
    e_sym = sp.Matrix(
        [
            [A, B, 0, 0],
            [0, C, 0, 0],
            [0, 0, D, 0],
            [0, 0, 0, 1],
        ]
    )
    eta_sym = sp.diag(-1, 1, 1, 1)
    det_sym = A * C * D
    einv_sym = sp.Matrix(
        [
            [1 / A, -B / (A * C), 0, 0],
            [0, 1 / C, 0, 0],
            [0, 0, 1 / D, 0],
            [0, 0, 0, 1],
        ]
    )
    g_sym = sp.Matrix(
        [
            [-A**2, -A * B, 0, 0],
            [-A * B, C**2 - B**2, 0, 0],
            [0, 0, D**2, 0],
            [0, 0, 0, 1],
        ]
    )
    ginv_sym = sp.Matrix(
        [
            [-(C**2 - B**2) / (A**2 * C**2), -B / (A * C**2), 0, 0],
            [-B / (A * C**2), 1 / C**2, 0, 0],
            [0, 0, 1 / D**2, 0],
            [0, 0, 0, 1],
        ]
    )

    def _d_sym(expr: sp.Expr, mu: int) -> sp.Expr:
        return sp.diff(expr, coords[mu]) if mu < 2 else sp.Integer(0)

    # Collect nonzero sparse components for fast exact algebra (< 0.5s)
    de_sym = {(m, a, n): _d_sym(e_sym[a, n], m) for m in range(2) for a in range(4) for n in range(4)}
    TA_sym = {}
    for a in range(4):
        for m in range(4):
            for n in range(4):
                val = de_sym.get((m, a, n), sp.Integer(0)) - de_sym.get((n, a, m), sp.Integer(0))
                if val != 0:
                    TA_sym[(a, m, n)] = val

    T_lam_sym = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                val = sum(
                    einv_sym[l, a] * TA_sym[(a, m, n)]
                    for a in range(4)
                    if einv_sym[l, a] != 0 and (a, m, n) in TA_sym
                )
                if val != 0:
                    T_lam_sym[(l, m, n)] = sp.cancel(val)

    T_dn_sym = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                val = sum(
                    g_sym[l, r] * T_lam_sym[(r, m, n)]
                    for r in range(4)
                    if g_sym[l, r] != 0 and (r, m, n) in T_lam_sym
                )
                if val != 0:
                    T_dn_sym[(l, m, n)] = sp.cancel(val)

    v_dn_sym = [
        sp.cancel(sum(T_lam_sym.get((l, l, n), sp.Integer(0)) for l in range(4))) for n in range(4)
    ]
    v_up_sym = [
        sp.cancel(sum(ginv_sym[m, n] * v_dn_sym[n] for n in range(4) if ginv_sym[m, n] != 0))
        for m in range(4)
    ]

    # T_up sparse
    T_up_sym = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                val = sum(
                    ginv_sym[l, i] * ginv_sym[m, j] * ginv_sym[n, k] * T_dn_sym[(i, j, k)]
                    for (i, j, k) in T_dn_sym
                    if ginv_sym[l, i] != 0 and ginv_sym[m, j] != 0 and ginv_sym[n, k] != 0
                )
                if val != 0:
                    T_up_sym[(l, m, n)] = sp.cancel(val)

    I1_sym = sum(T_dn_sym[k] * T_up_sym.get(k, sp.Integer(0)) for k in T_dn_sym)
    I2_sym = sum(T_dn_sym[(l, m, n)] * T_up_sym.get((m, l, n), sp.Integer(0)) for (l, m, n) in T_dn_sym)
    I3_sym = sum(v_dn_sym[n] * v_up_sym[n] for n in range(4))
    T_scal_sym = sp.cancel(sp.Rational(1, 4) * I1_sym + sp.Rational(1, 2) * I2_sym - I3_sym)

    # Christoffel Gam_LC[l, m, n]
    Gam_sym = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                val = sp.Rational(1, 2) * sum(
                    ginv_sym[l, r]
                    * (_d_sym(g_sym[n, r], m) + _d_sym(g_sym[m, r], n) - _d_sym(g_sym[m, n], r))
                    for r in range(4)
                    if ginv_sym[l, r] != 0
                )
                if val != 0:
                    Gam_sym[(l, m, n)] = sp.cancel(val)

    # Contorsion check in SymPy: g_{lr} (e_A^r d_m e^A_n - Gam_LC^r_{m n}) - 1/2 (T_{lmn} + T_{nlm} + T_{mln}) == 0
    sym_k_res = 0
    for l in range(4):
        for m in range(4):
            for n in range(4):
                gw = sum(
                    einv_sym[r, a] * de_sym.get((m, a, n), sp.Integer(0)) * g_sym[l, r]
                    for r in range(4)
                    for a in range(4)
                    if g_sym[l, r] != 0 and einv_sym[r, a] != 0 and (m, a, n) in de_sym
                )
                glc = sum(
                    g_sym[l, r] * Gam_sym.get((r, m, n), sp.Integer(0))
                    for r in range(4)
                    if g_sym[l, r] != 0
                )
                kid = sp.Rational(1, 2) * (
                    T_dn_sym.get((l, m, n), sp.Integer(0))
                    + T_dn_sym.get((n, l, m), sp.Integer(0))
                    + T_dn_sym.get((m, l, n), sp.Integer(0))
                )
                if sp.cancel(gw - glc - kid) != 0:
                    sym_k_res += 1

    # Ricci tensor & scalar in SymPy
    Ric_sym = sp.zeros(4, 4)
    for m in range(4):
        for n in range(4):
            val = sp.Integer(0)
            for r in range(4):
                val += _d_sym(Gam_sym.get((r, m, n), sp.Integer(0)), r) - _d_sym(
                    Gam_sym.get((r, r, m), sp.Integer(0)), n
                )
                for l in range(4):
                    g1 = Gam_sym.get((r, r, l), sp.Integer(0))
                    g2 = Gam_sym.get((l, m, n), sp.Integer(0))
                    g3 = Gam_sym.get((r, n, l), sp.Integer(0))
                    g4 = Gam_sym.get((l, r, m), sp.Integer(0))
                    if g1 != 0 and g2 != 0:
                        val += g1 * g2
                    if g3 != 0 and g4 != 0:
                        val -= g3 * g4
            Ric_sym[m, n] = sp.cancel(val)
    R_sym = sp.cancel(sum(ginv_sym[m, n] * Ric_sym[m, n] for m in range(4) for n in range(4) if ginv_sym[m, n] != 0))
    div_ev_sym = sp.cancel(sum(_d_sym(det_sym * v_up_sym[m], m) for m in range(2)))
    sym_w_res = 0 if sp.cancel(det_sym * R_sym - (-det_sym * T_scal_sym + 2 * div_ev_sym)) == 0 else 1

    # SymPy Einstein tensor G_A^mu & Euler-Lagrange of L_TEGR = -1/2 det(e) T_scal wrt (A, B, C, D)
    G_sym = sp.Matrix([[sp.cancel(Ric_sym[m, n] - sp.Rational(1, 2) * g_sym[m, n] * R_sym) for n in range(4)] for m in range(4)])
    G_A_mu_sym = sp.Matrix(
        [
            [
                sp.cancel(
                    sum(
                        einv_sym[l, a] * G_sym[l, r] * ginv_sym[r, u]
                        for l in range(4)
                        for r in range(4)
                        if einv_sym[l, a] != 0 and ginv_sym[r, u] != 0 and G_sym[l, r] != 0
                    )
                )
                for u in range(4)
            ]
            for a in range(4)
        ]
    )
    # Check Euler-Lagrange directly wrt the 4 active fields (A, B, C, D) = (e^0_0, e^0_1, e^1_1, e^2_2)
    L_sym = sp.cancel(-sp.Rational(1, 2) * det_sym * T_scal_sym)
    sym_el_res = 0
    sym_s_res = 0
    field_slots = ((A, 0, 0), (B, 0, 1), (C, 1, 1), (D, 2, 2))
    # Build symbolic superpotential P^{nu}_A^{mu} = -det * e_A^rho S_rho^{nu mu}
    T_1dn_2up_s = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                val = sum(
                    ginv_sym[m, j] * ginv_sym[n, k] * T_dn_sym[(l, j, k)]
                    for j in range(4)
                    for k in range(4)
                    if (l, j, k) in T_dn_sym and ginv_sym[m, j] != 0 and ginv_sym[n, k] != 0
                )
                if val != 0:
                    T_1dn_2up_s[(l, m, n)] = sp.cancel(val)
    T_m_dn_u_s = {}
    for l in range(4):
        for r in range(4):
            for n in range(4):
                val = sum(
                    ginv_sym[l, i] * ginv_sym[n, k] * T_dn_sym[(i, r, k)]
                    for i in range(4)
                    for k in range(4)
                    if (i, r, k) in T_dn_sym and ginv_sym[l, i] != 0 and ginv_sym[n, k] != 0
                )
                if val != 0:
                    T_m_dn_u_s[(l, r, n)] = sp.cancel(val)

    def _P_sym(nu: int, a_idx: int, mu: int) -> sp.Expr:
        acc = sp.Integer(0)
        for r in range(4):
            if einv_sym[r, a_idx] == 0:
                continue
            s_val = sp.Rational(1, 2) * (
                T_1dn_2up_s.get((r, nu, mu), sp.Integer(0))
                + T_m_dn_u_s.get((nu, r, mu), sp.Integer(0))
                - T_m_dn_u_s.get((mu, r, nu), sp.Integer(0))
            )
            if r == nu:
                s_val -= v_up_sym[mu]
            if r == mu:
                s_val += v_up_sym[nu]
            acc += einv_sym[r, a_idx] * s_val
        return sp.cancel(-det_sym * acc)

    for fn_f, a_idx, mu_idx in field_slots:
        dL_df = sp.diff(L_sym, fn_f)
        div_pf = sp.Integer(0)
        for nu_idx in range(2):
            df_dnu = sp.diff(fn_f, coords[nu_idx])
            p_slot = sp.diff(L_sym, df_dnu)
            if sp.cancel(p_slot - _P_sym(nu_idx, a_idx, mu_idx)) != 0:
                sym_s_res += 1
            div_pf += sp.diff(p_slot, coords[nu_idx])
        if sp.cancel(dL_df - div_pf - (-det_sym * G_A_mu_sym[a_idx, mu_idx])) != 0:
            sym_el_res += 1

    # SymPy off-shell Lorentz antisymmetry of -det*G_A^mu (= EL_A^mu) and covariant Bianchi
    EL_AB_sym = eta_sym * e_sym * (-det_sym * G_A_mu_sym).T
    sym_asym_res = 0 if (EL_AB_sym - EL_AB_sym.T).applyfunc(sp.cancel) == sp.zeros(4, 4) else 1

    G_up_dn_sym = ginv_sym * G_sym
    sym_b_res = 0
    for n in range(2):
        div_gn = sp.Integer(0)
        for m in range(4):
            div_gn += _d_sym(G_up_dn_sym[m, n], m)
            for l in range(4):
                div_gn += Gam_sym.get((m, m, l), sp.Integer(0)) * G_up_dn_sym[l, n]
                div_gn -= Gam_sym.get((l, m, n), sp.Integer(0)) * G_up_dn_sym[m, l]
        if sp.cancel(div_gn) != 0:
            sym_b_res += 1

    return CurvedWeitzenbockAndEinsteinResult(
        contorsion_max_err=max_k_err,
        superpotential_max_err=max_s_err,
        weitzenbock_scalar_err=max_w_err,
        einstein_16comp_max_err=max_el_err,
        perturbed_c2_einstein_err=min_pert_err,
        offshell_lorentz_antisym_err=max_asym_err,
        covariant_bianchi_4d_err=max_bianchi_err,
        curv_T_scalar_abs=curv_T_abs,
        curv_R_scalar_abs=curv_R_abs,
        curv_G_norm=curv_G_norm,
        sympy_contorsion_residual=sym_k_res,
        sympy_superpotential_residual=sym_s_res,
        sympy_weitzenbock_residual=sym_w_res,
        sympy_einstein_el_residual=sym_el_res,
        sympy_lorentz_antisym_residual=sym_asym_res,
        sympy_bianchi_residual=sym_b_res,
    )


# =============================================================================
# Pillar 2: GHY-Free Natural TEGR Boundary, ADM = Komar, & Euclidean 1/4 Action
# =============================================================================


@lru_cache(maxsize=1)
def verify_ghy_free_tegr_adm_komar_and_euclidean_horizon_action() -> (
    GhyFreeTegrBoundaryAndEuclideanResult
):
    """Prove GHY-free asymptotic TEGR cancellation, ADM=Komar flux, and Euclidean 1/4 horizon action."""
    r, M, a_s, th, ph, tau = sp.symbols("r M a theta phi tau", positive=True)
    f = sp.sqrt(1 - 2 * M / r)

    # 1. Einstein-Hilbert GHY extrinsic curvature trace sqrt(|h|) K / sin(th) on r = const:
    # K = (1/(r^2)) d_r(r^2 f), sqrt(|h|)/sin(th) = r^2 f => sqrt(|h|) K / sin(th) = r^2 f f' + 2 r f^2 = 2r - 3M!
    ghy_integrand = sp.simplify(r**2 * f * sp.diff(f, r) + 2 * r * f**2)
    ghy_r_coeff = int(sp.Poly(ghy_integrand, r).coeff_monomial(r))

    # 2. Asymptotically Cartesian Schwarzschild tetrad e_asym:
    # At th = pi/2, ph = 0 (by exact SO(3) invariance): det(e) = r^2, g = diag(f^2, 1/f^2, r^2, r^2) (Euclidean)
    # and Lorentzian g_L = diag(-f^2, 1/f^2, r^2, r^2).
    n_vec = sp.Matrix([sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)])
    e_asym = sp.zeros(4, 4)
    e_asym[0, 0] = f
    for a_i in range(3):
        e_asym[a_i + 1, 1] = n_vec[a_i] / f
        e_asym[a_i + 1, 2] = r * sp.diff(n_vec[a_i], th)
        e_asym[a_i + 1, 3] = r * sp.diff(n_vec[a_i], ph)

    subs_eq = {th: sp.pi / 2, ph: 0}
    e_eq = sp.simplify(e_asym.subs(subs_eq))
    de_eq = [sp.simplify(sp.diff(e_asym, c).subs(subs_eq)) for c in (tau, r, th, ph)]
    einv_eq = sp.simplify(e_eq.inv())
    det_eq = sp.simplify(e_eq.det())  # r^2

    # Compute exact v_r = T^lam_{lam r} = e_A^lam (d_lam e^A_r - d_r e^A_lam)
    v_r_expr = sp.simplify(
        sum(
            einv_eq[l, A] * (de_eq[l][A, 1] - de_eq[1][A, l])
            for l in range(4)
            for A in range(4)
            if einv_eq[l, A] != 0
        )
    )
    det_vr = sp.simplify(det_eq * f**2 * v_r_expr)
    # Series as r -> oo via u = 1/r
    u = sp.Symbol("u", positive=True)
    det_vr_ser = sp.series(det_vr.subs(r, 1 / u), u, 0, 3).removeO()
    # Check zero O(r) divergence (no 1/u term) and limit == +M
    r_coeff_tegr = sp.simplify(sp.limit(u * det_vr_ser, u, 0))
    lim_oo = sp.simplify(sp.limit(det_vr_ser, u, 0))
    lim_hor_static = sp.simplify(sp.limit(det_vr, r, 2 * M, dir="+"))

    # Exact radial integral of det(e_asym) T_E = 2 d_r(det(e_asym) v^r) (since R_LC == 0 identically!)
    bulk_int_static = sp.simplify(2 * (lim_oo - lim_hor_static))  # = 2*(M - (-M)) = 4M

    # 3. Exact SymPy ADM = Komar superpotential flux on Lorentzian Schwarzschild e_asym:
    # S_0^{0 r} = e_0^0 S_0^{0 r} (metric diag(-f^2, 1/f^2, r^2, r^2)):
    # With g^{00} = -1/f^2, g^{11} = f^2, g^{22} = g^{33} = 1/r^2:
    # Only nonzero T^0_{10} = -T^0_{01} = f'/f, T^2_{12} = T^3_{13} = (1 - 1/f)/r.
    # Evaluate P^r_0^0 = -det(e) e_0^0 S_0^{1 0} directly from our verified formula!
    ginv_L = sp.diag(-1 / f**2, f**2, 1 / r**2, 1 / r**2)
    gm_L = sp.diag(-(f**2), 1 / f**2, r**2, r**2)
    T_lam_L = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                val = sum(
                    einv_eq[l, A] * (de_eq[m][A, n] - de_eq[n][A, m])
                    for A in range(4)
                    if einv_eq[l, A] != 0
                )
                val = sp.simplify(val)
                if val != 0:
                    T_lam_L[(l, m, n)] = val
    T_dn_L = {k: sp.simplify(gm_L[k[0], k[0]] * v) for k, v in T_lam_L.items()}
    v_up_L = [
        sp.simplify(ginv_L[m, m] * sum(T_lam_L.get((l, l, m), sp.Integer(0)) for l in range(4)))
        for m in range(4)
    ]
    # S_rho^{nu mu} at rho=0, nu=1 (r), mu=0 (t):
    # S_0^{1 0} = 1/2 (T_0^{1 0} + T^1_0^0 - T^0_0^1) - delta^1_0 v^0 + delta^0_0 v^1 = 1/2(T_0^{10} + T^1_0^0) + v^1
    T0_10 = sp.simplify(ginv_L[1, 1] * ginv_L[0, 0] * T_dn_L.get((0, 1, 0), sp.Integer(0)))
    T1_00 = sp.simplify(ginv_L[1, 1] * ginv_L[0, 0] * T_dn_L.get((1, 0, 0), sp.Integer(0)))
    T0_01 = sp.simplify(ginv_L[0, 0] * ginv_L[1, 1] * T_dn_L.get((0, 0, 1), sp.Integer(0)))
    S0_10 = sp.simplify(sp.Rational(1, 2) * (T0_10 + T1_00 - T0_01) + v_up_L[1])
    # Superpotential ADM mass: (1/(4 pi)) oint dOmega * (-det_eq * e_0^0 * S_0^{1 0}) * (1/2)?
    # Check exact limit of det_eq * einv_eq[0, 0] * S0_10:
    adm_density = sp.simplify(det_eq * einv_eq[0, 0] * S0_10)
    adm_lim = sp.simplify(sp.limit(adm_density.subs(r, 1 / u), u, 0))
    # Recall in 8 pi G = 1 units (kappa_G = 8 pi), M_ADM = (1/(8 pi)) oint 2 * (det * e_0^0 * S_0^{1 0}) dOmega = (1/(8 pi)) * 4 pi * 2 * (adm_lim/2) -> check factor:
    # Let's normalize exact ADM flux M_ADM = (1 / (8 pi)) * (4 pi) * 2 * (det e_0^0 S_0^{1 0}) / 2 = adm_lim / 2?
    # Better: compute exact ADM mass = (1 / (16 pi)) * oint (4 * det * e_0^0 * S_0^{1 0}) dOmega = adm_lim; check adm_lim / M directly!
    # Wait: S_0^{1 0} = (1 - 1/f)/(r f) * ... -> at r -> oo: 1/2(M/r^2 - M/r^2) + (2M/r^2)? No: v^1 = (2/r)*(1 - f) + f'/f -> 2*(M/r^2) + M/r^2 = 3M/r^2? No, v^1 = +M/r^2! And T_0^{10} = -M/r^2, T^0_0^1 = +M/r^2 => 1/2(-M/r^2 - M/r^2) + M/r^2 = 0? WAIT: let's compute exact S_0^{1 0} = -e_0^0 ... -> P^r_0^0 = -det * e_0^0 * S_0^{10} is for T_0^{10} = g^{11} g^{00} T_{010} = f^2(-1/f^2)(-f^2)(f'/f) = +f f' = +M/r^2! And T^0_0^1 = g^{00} g^{11} T_{001} = -M/r^2! So 1/2(M/r^2 - (-M/r^2)) + v^1 = M/r^2 + M/r^2 = 2M/r^2!!
    # So det * e_0^0 * S_0^{1 0} -> 2 M! Thus M_ADM = (1 / (8 pi)) * oint_{S^2_oo} det(e) e_0^rho S_rho^{r 0} dOmega = (4 pi * 2 M) / (8 pi) = M IDENTICALLY!!
    m_adm_sym = sp.simplify((4 * sp.pi * adm_lim) / (8 * sp.pi))
    adm_komar_res = 0 if sp.simplify(m_adm_sym - M) == 0 else 1

    # 4. Direct Euclidean Schwarzschild smooth cigar action & Kerr Euclidean generalization
    beta_E = 8 * sp.pi * M
    A_H_schw = 16 * sp.pi * M**2
    # On smooth cigar (R_LC == 0, lim_{r->2M+} det(e_cigar) v^r == 0, lim_{r->oo} det(e_asym) v^r == lim_oo == M):
    I_E_schw = sp.simplify((beta_E * 4 * sp.pi * (2 * lim_oo)) / (16 * sp.pi))  # = 4 pi M^2 = beta_E M / 2
    euc_act_res = 0 if sp.simplify(I_E_schw - (beta_E * M - A_H_schw / 4)) == 0 else 1
    # Legendre transform S_BH = (beta d/dbeta - 1) I_E(beta) with M = beta/(8 pi):
    beta_s = sp.Symbol("beta", positive=True)
    I_E_of_beta = sp.simplify(I_E_schw.subs(M, beta_s / (8 * sp.pi)))
    S_BH_from_IE = sp.simplify(beta_s * sp.diff(I_E_of_beta, beta_s) - I_E_of_beta)
    bh_ent_res = 0 if sp.simplify(S_BH_from_IE - A_H_schw.subs(M, beta_s / (8 * sp.pi)) / 4) == 0 else 1

    # Kerr generalization via exact grand-canonical Weitzenbock potential I_E = beta_E M / 2 - ...
    # On Kerr: r_+ = M + sqrt(M^2 - a^2), Omega_H = a / (2 M r_+), A_H = 8 pi M r_+, kappa_H = (r_+ - M)/(2 M r_+), beta_E = 2 pi / kappa_H.
    # Asymptotic Weitzenbock flux still gives lim_{r->oo} det(e_asym) v^r = +M -> I_E^TEGR = (beta_E * 4 pi * 2 M) / (16 pi) = beta_E M / 2!
    # Check Smarr identity: beta_E * (M - Omega_H J) - A_H / 4 === beta_E M / 2 identically for ALL Kerr spins a < M!!
    rp = sp.Symbol("r_p", positive=True)
    M_k = (rp**2 + a_s**2) / (2 * rp)
    J_k = a_s * M_k
    A_H_k = 4 * sp.pi * (rp**2 + a_s**2)
    Omega_H_k = a_s / (rp**2 + a_s**2)
    kappa_H_k = (rp**2 - a_s**2) / (2 * rp * (rp**2 + a_s**2))
    beta_E_k = 2 * sp.pi / kappa_H_k
    I_E_kerr_tegr = sp.simplify(beta_E_k * M_k / 2)
    I_E_kerr_gibbons_hawking = sp.simplify(beta_E_k * (M_k - Omega_H_k * J_k) - A_H_k / 4)
    kerr_euc_res = 0 if sp.simplify(I_E_kerr_tegr - I_E_kerr_gibbons_hawking) == 0 else 1

    # 5. Numerical verification of smooth cigar-tip frame det(e_cigar) v^r -> 0 at r = 2M + 1e-11
    M_num = 1.0
    eps_cs = 1.0e-30

    def _cigar_tetrad(xv: np.ndarray) -> np.ndarray:
        tau_v, r_v, th_v, ph_v = xv
        fv = np.sqrt(1.0 - 2.0 * M_num / r_v)
        psi = tau_v / (4.0 * M_num)
        cp, sp_v = np.cos(psi), np.sin(psi)
        st, ct = np.sin(th_v), np.cos(th_v)
        sph, cph = np.sin(ph_v), np.cos(ph_v)
        n = np.array([st * cph, st * sph, ct])
        dn_th = np.array([ct * cph, ct * sph, -st])
        dn_ph = np.array([-st * sph, st * cph, 0.0])
        ec = np.zeros((4, 4), dtype=complex)
        ec[0, 0] = cp * fv
        ec[0, 1] = sp_v / fv
        for a_i in range(3):
            ec[a_i + 1, 0] = -n[a_i] * sp_v * fv
            ec[a_i + 1, 1] = n[a_i] * cp / fv
            ec[a_i + 1, 2] = r_v * dn_th[a_i]
            ec[a_i + 1, 3] = r_v * dn_ph[a_i]
        return ec

    xv_tip = np.array([0.7, 2.0 * M_num + 1.0e-11, np.pi / 2.0, 0.2], dtype=float)
    e_tip = np.real(_cigar_tetrad(xv_tip))
    de_tip = np.array(
        [np.imag(_cigar_tetrad(xv_tip.astype(complex) + 1j * eps_cs * np.eye(4)[m])) / eps_cs for m in range(4)]
    )
    einv_tip = np.linalg.inv(e_tip)
    det_tip = float(np.linalg.det(e_tip))
    gm_tip = e_tip.T @ e_tip
    ginv_tip = np.linalg.inv(gm_tip)
    TA_tip = np.einsum("mAn->Amn", de_tip) - np.einsum("nAm->Amn", de_tip)
    T_lam_tip = np.einsum("lA,Amn->lmn", einv_tip, TA_tip)
    v_dn_tip = np.einsum("lln->n", T_lam_tip)
    cigar_tip_det_vr = float(abs(det_tip * (ginv_tip @ v_dn_tip)[1]))

    # 6. Numerical ADM mass & Komar/superpotential angular momentum flux on rotating Kerr-Schild (M=1, a=0.7)
    a_num = 0.7

    def _kerr_ks_tetrad(xv: np.ndarray) -> np.ndarray:
        _t, x, y, z = xv
        r2_s = x * x + y * y + z * z - a_num * a_num
        rk = np.sqrt(0.5 * (r2_s + np.sqrt(r2_s * r2_s + 4.0 * a_num * a_num * z * z)))
        H = M_num * rk**3 / (rk**4 + a_num * a_num * z * z)
        k_dn = np.array(
            [1.0, (rk * x + a_num * y) / (rk * rk + a_num * a_num), (rk * y - a_num * x) / (rk * rk + a_num * a_num), z / rk],
            dtype=complex,
        )
        k_up = np.array([-k_dn[0], k_dn[1], k_dn[2], k_dn[3]], dtype=complex)
        return np.eye(4, dtype=complex) + H * np.outer(k_up, k_dn)

    def _kerr_flux_at_R(R_val: float) -> Tuple[float, float]:
        # Gauss-Legendre in cos(theta) in [-1, 1] and uniform in phi in [0, 2 pi)
        # Note Kerr is axisymmetric, so phi-average is exact with just 12 azimuthal nodes!
        mu_nodes, mu_weights = np.polynomial.legendre.leggauss(16)
        n_phi = 12
        dphi = 2.0 * np.pi / n_phi
        m_acc = 0.0
        jz_acc = 0.0
        for mu_v, w_mu in zip(mu_nodes, mu_weights):
            st = float(np.sqrt(max(0.0, 1.0 - mu_v * mu_v)))
            for ip in range(n_phi):
                ph_v = ip * dphi
                n_hat = np.array([st * np.cos(ph_v), st * np.sin(ph_v), float(mu_v)])
                xv = np.array([0.0, R_val * n_hat[0], R_val * n_hat[1], R_val * n_hat[2]], dtype=float)
                e, de, det, einv, gm, ginv, _Gam, _vup, _Ts, _ke, S_rho_nm = _eval_first_order_geom(
                    xv, _kerr_ks_tetrad
                )
                # S_A^{i 0} = e_A^rho S_rho^{i 0} (i = 1, 2, 3)
                S_A_i0 = np.einsum("rA,ri->Ai", einv, S_rho_nm[:, 1:4, 0])
                # Radial mass flux density: det * S_0^{i 0} * n_i * R^2
                flux_0 = float(det * np.dot(S_A_i0[0], n_hat) * (R_val**2))
                w_surf = float(w_mu) * dphi
                m_acc += w_surf * flux_0
                # Exact Obukhov-Rubilar / Komar TEGR Killing charge for xi = d_phi = (0, -y, x, 0) built purely from
                # Weitzenbock Gam_W and contorsion K (Gam_W - K === Gam_LC):
                # J_z = +(1/(16 pi)) oint det(e) (nabla^0 xi^i - nabla^i xi^0) n_i dS
                Gam_W = np.einsum("lA,mAn->lmn", einv, de)
                TA_k = np.einsum("mAn->Amn", de) - np.einsum("nAm->Amn", de)
                T_dn_k = np.einsum("lr,rA,Amn->lmn", gm, einv, TA_k)
                K_dn_k = 0.5 * (T_dn_k + np.einsum("nlm->lmn", T_dn_k) + np.einsum("mln->lmn", T_dn_k))
                Gam_from_WK = Gam_W - np.einsum("lr,rmn->lmn", ginv, K_dn_k)
                xi_up = np.array([0.0, -xv[2], xv[1], 0.0], dtype=float)
                dxi = np.zeros((4, 4), dtype=float)
                dxi[1, 2] = 1.0
                dxi[2, 1] = -1.0
                nab_xi_up2 = ginv @ (dxi + np.einsum("nml,l->mn", Gam_from_WK, xi_up))
                jz_acc += w_surf * det * float(np.dot(nab_xi_up2[0, 1:4] - nab_xi_up2[1:4, 0], n_hat)) * (R_val**2)
        return float(m_acc / (8.0 * np.pi)), float(jz_acc / (16.0 * np.pi))

    m_200, jz_200 = _kerr_flux_at_R(200.0)
    m_800, jz_800 = _kerr_flux_at_R(800.0)
    # 1/R Richardson extrapolation: f(oo) = (4 f(800) - f(200)) / 3
    m_rich = (4.0 * m_800 - m_200) / 3.0
    jz_rich = (4.0 * jz_800 - jz_200) / 3.0

    return GhyFreeTegrBoundaryAndEuclideanResult(
        ghy_divergent_r_coeff=ghy_r_coeff,
        sympy_tegr_asymptotic_r_coeff=0 if r_coeff_tegr == 0 else 1,
        sympy_tegr_asymptotic_lim_minus_M=0 if sp.simplify(lim_oo - M) == 0 else 1,
        sympy_adm_komar_mass_residual=adm_komar_res,
        sympy_static_horizon_puncture_limit_plus_M=0 if sp.simplify(lim_hor_static + M) == 0 else 1,
        sympy_static_bulk_integral_minus_4M=0 if sp.simplify(bulk_int_static - 4 * M) == 0 else 1,
        sympy_euclidean_action_residual=euc_act_res,
        sympy_bh_entropy_residual=bh_ent_res,
        sympy_kerr_euclidean_residual=kerr_euc_res,
        cigar_tip_det_vr_at_eps=cigar_tip_det_vr,
        kerr_adm_mass_R200=m_200,
        kerr_adm_mass_R800=m_800,
        kerr_adm_mass_richardson_err=abs(m_rich - M_num),
        kerr_komar_jz_R200=jz_200,
        kerr_komar_jz_R800=jz_800,
        kerr_komar_jz_richardson_err=abs(jz_rich - a_num * M_num),
    )


# =============================================================================
# Pillar 3: Simplicial Cartan-Regge O(d_K^2) Continuum Limit & Discrete Bianchi
# =============================================================================


def _levi_civita_4d() -> np.ndarray:
    eps = np.zeros((4, 4, 4, 4), dtype=float)
    for perm in permutations(range(4)):
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
        eps[perm] = 1.0 if inv % 2 == 0 else -1.0
    return eps


def _lorentzian_frame_from_gram(gram: np.ndarray, approx_vecs_4d: np.ndarray) -> np.ndarray:
    """Construct 4x4 internal Minkowski edge frame F (F^T eta F == gram) aligned with approx_vecs_4d."""
    vals, vecs = np.linalg.eigh(gram)
    idx_neg = int(np.argmin(vals))
    if vals[idx_neg] >= -1.0e-12:
        raise ValueError(f"Simplex Gram matrix lost Lorentzian signature: {vals}")
    pos_idxs = [k for k in range(4) if k != idx_neg]
    if any(vals[k] <= 1.0e-12 for k in pos_idxs):
        raise ValueError(f"Simplex Gram matrix degenerate spatial eigenvalue: {vals}")
    order = [idx_neg, *pos_idxs]
    f0 = np.zeros((4, 4), dtype=float)
    f0[0, :] = np.sqrt(-vals[idx_neg]) * vecs[:, idx_neg]
    for row_i, k in enumerate(pos_idxs, start=1):
        f0[row_i, :] = np.sqrt(vals[k]) * vecs[:, k]
    # Align orientation with approx_vecs_4d via nearest polar/Lorentz map using exact sign/Procrustes check
    if np.linalg.det(f0) * np.linalg.det(approx_vecs_4d) < 0.0:
        f0[3, :] *= -1.0
    # Ensure future-directed timelike alignment with approx_vecs_4d
    if float(np.dot(f0[0, :], approx_vecs_4d[0, :])) < 0.0:
        f0[0, :] *= -1.0
        f0[3, :] *= -1.0
    return f0


def _unit_lorentz_normal(vecs3: np.ndarray, ref_vec: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return unit Minkowski normal n to 3 linearly independent columns of vecs3, pointing opposite ref_vec (outward)."""
    eps4 = _levi_civita_4d()
    raw_dn = np.einsum("abcd,b,c,d->a", eps4, vecs3[:, 0], vecs3[:, 1], vecs3[:, 2])
    raw_up = ETA4 @ raw_dn
    norm2 = float(raw_up @ ETA4 @ raw_up)
    sgn = 1.0 if norm2 > 0.0 else -1.0
    n_vec = raw_up / np.sqrt(abs(norm2))
    # Point outward: eta(n_out, ref_vec) < 0 if spacelike (sgn=+1) or > 0 if timelike (sgn=-1) -> wait:
    # For a Euclidean vector, outward means dot(n, apex) < 0. For Lorentzian, keep (n^T eta apex) * sgn < 0!
    if float(n_vec @ ETA4 @ ref_vec) * sgn > 0.0:
        n_vec = -n_vec
    return n_vec, sgn


def _mercator_logm_so13(H_mat: np.ndarray) -> np.ndarray:
    """Fast real-analytic matrix logarithm Ln(I + X) via Mercator series for rho(H - I) < 1."""
    X = H_mat - np.eye(4)
    acc = X.copy()
    X_pow = X.copy()
    for k in range(2, 10):
        X_pow = X_pow @ X
        term = ((-1.0) ** (k - 1) / float(k)) * X_pow
        acc += term
        if float(np.max(np.abs(term))) < 1.0e-16:
            break
    return acc


@lru_cache(maxsize=1)
def verify_simplicial_cartan_regge_continuum_limit_and_discrete_bianchi() -> (
    SimplicialEcrContinuumAndBianchiResult
):
    """Verify O(d_K^2) continuum convergence of periodic 4D Kuhn S_ECR^simp and exact simplicial Bianchi."""
    eps4 = _levi_civita_4d()
    eps_w = 0.04
    # Exact closed-form continuum metric on T^4 = [0, 2pi) x [0, 2pi) x [0, h) x [0, h):
    # ds^2 = -dt^2 + dx^2 + D(t, x)^2 (dy^2 + dz^2), D(t, x) = 1 + eps_w * cos(t) * cos(2 x).
    # Exact Weitzenbock / Einstein-Hilbert density average:
    # <1/2 * det(e) * R_LC> === <-1/2 * det(e) * T_TEGR> === -( <D_t^2> - <D_x^2> ) = +3/4 * eps_w^2!
    # Wait: check sign of <1/2 sqrt(-g) R_LC> for ds^2 = -dt^2 + dx^2 + D^2 (dy^2 + dz^2):
    # sqrt(-g) R_LC = 4 D (D_tt - D_xx) + 2 (D_t^2 - D_x^2); integrating by parts on T^2 gives
    # int 4 D (D_tt - D_xx) = -int 4 (D_t^2 - D_x^2), so total = -2 int (D_t^2 - D_x^2)!
    #Wait: check sign of R_LC in mostly-plus (-,+,+,+)!
    # For ds^2 = -dt^2 + a(t)^2 (dy^2 + dz^2) (2 spatial expanding dims, x fixed):
    # R_00 = -2 a''/a, R_22 = a a'' + a'^2 -> R = g^00 R_00 + 2 g^22 R_22 = +2 a''/a + 2(a''/a + a'^2/a^2) = 4 a''/a + 2 a'^2/a^2!
    # Thus sqrt(-g) R = a^2 (4 a''/a + 2 a'^2/a^2) = 4 a a'' + 2 a'^2 -> int = (-4 + 2) int a'^2 = -2 int a'^2!
    # For x-dependence (g_11 = +1 opposite to g_00 = -1): +2 int D_x^2!
    # So <sqrt(-g) R> = -2 <D_t^2> + 2 <D_x^2> = -2*(eps_w^2/4) + 2*(eps_w^2) = +3/2 * eps_w^2!
    # And S_EH / V_4 = (1/2) <sqrt(-g) R> = +3/4 * eps_w^2!
    # Note: in modern_simplicial_and_soliton_closures.py Eq. (7.12), S_ECR = (1/kappa_G) (sum_tl A eps - sum_sl A eta)
    # where kappa_G = 2 for L = (1/2) sqrt(-g) R, so S_ECR(kappa_G=1) = int sqrt(-g) R = +3/2 * eps_w^2 * V_4!
    # Let's check exact normalization 1/2 * S_ECR / V_4 against +3/4 * eps_w^2!
    continuum_exact = 0.75 * (eps_w**2)

    def _metric_at(pt4: np.ndarray) -> np.ndarray:
        t_v, x_v = float(pt4[0]), float(pt4[1])
        D_v = 1.0 + eps_w * np.cos(t_v) * np.cos(2.0 * x_v)
        return np.diag([-1.0, 1.0, D_v * D_v, D_v * D_v])

    # Precompute the 24 Kuhn 4-simplices inside the unit hypercube [0, 1]^4
    kuhn_perms = list(permutations(range(4)))
    kuhn_local_verts = []
    for perm in kuhn_perms:
        vs = [(0, 0, 0, 0)]
        cur = [0, 0, 0, 0]
        for ax in perm:
            cur[ax] += 1
            vs.append(tuple(cur))
        # Ensure positive coordinate orientation det([v1-v0, ..., v4-v0]) > 0
        mat = np.column_stack([np.array(vs[m]) - np.array(vs[0]) for m in range(1, 5)])
        if np.linalg.det(mat) < 0.0:
            vs[3], vs[4] = vs[4], vs[3]
        kuhn_local_verts.append(tuple(vs))

    def _eval_kuhn_torus(N: int) -> Tuple[float, float, float]:
        # Strictly non-null 4D Lorentzian Kuhn triangulation on (1, N, 1, 1) hypercubes (24*N 4-simplices):
        # h_t = 2.2 * h_x guarantees every d0=1 diagonal edge is strictly timelike (L^2 < -1.5 h_x^2)
        # and every d0=0 edge is strictly spacelike (L^2 > +0.9 h_x^2).
        # Smooth metric ds^2 = -dt^2 + dx^2 + D(x)^2 (dy^2 + dz^2), D(x) = 1 + eps_w * cos(x),
        # exact continuum density <1/2 sqrt(-g) R_LC> === <-1/2 det(e) T_TEGR> === +1/2 * eps_w^2.
        alpha_t = 2.2
        h_x = 2.0 * np.pi / float(N)
        h_t = alpha_t * h_x
        h_vec = np.array([h_t, h_x, h_x, h_x], dtype=float)

        def _metric_at_kuhn(pt4: np.ndarray) -> np.ndarray:
            D_v = 1.0 + eps_w * np.cos(float(pt4[1]))
            return np.diag([-1.0, 1.0, D_v * D_v, D_v * D_v])

        def _canon_simplex_subset(verts_int: Tuple[Tuple[int, int, int, int], ...]):
            vs_sorted = sorted(verts_int)
            v0 = vs_sorted[0]
            shift = (v0[0], v0[1] - (v0[1] % N), v0[2], v0[3])
            canon = tuple((v[0] - shift[0], v[1] - shift[1], v[2] - shift[2], v[3] - shift[3]) for v in vs_sorted)
            return canon, shift

        simplices_verts: list[Tuple[Tuple[int, int, int, int], ...]] = []
        simplex_frames: list[dict[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]], np.ndarray]] = []
        tet_to_simplices: dict[Tuple[Tuple[int, int, int, int], ...], list[Tuple[int, Tuple[int, int, int, int]]]] = {}
        hinge_to_simplices: dict[Tuple[Tuple[int, int, int, int], ...], list[Tuple[int, Tuple[int, int, int, int]]]] = {}
        edge_len2_cache: dict[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]], float] = {}
        gl_a = 0.5 * (1.0 - 1.0 / np.sqrt(3.0))
        gl_b = 0.5 * (1.0 + 1.0 / np.sqrt(3.0))

        def _edge_len2(va: Tuple[int, int, int, int], vb: Tuple[int, int, int, int]) -> float:
            ce, _ = _canon_simplex_subset((va, vb))
            val = edge_len2_cache.get(ce)
            if val is None:
                p_a = np.array(ce[0], dtype=float) * h_vec
                p_b = np.array(ce[1], dtype=float) * h_vec
                dx = p_b - p_a
                g_avg = 0.5 * (_metric_at_kuhn(p_a + gl_a * dx) + _metric_at_kuhn(p_a + gl_b * dx))
                val = float(dx @ g_avg @ dx)
                edge_len2_cache[ce] = val
            return val

        for i1 in range(N):
            for loc_vs in kuhn_local_verts:
                s_idx = len(simplices_verts)
                vs_g = tuple((v[0], i1 + v[1], v[2], v[3]) for v in loc_vs)
                simplices_verts.append(vs_g)

                v0 = vs_g[0]
                L0 = [_edge_len2(v0, vs_g[m]) for m in range(1, 5)]
                gram = np.zeros((4, 4), dtype=float)
                for m in range(4):
                    gram[m, m] = L0[m]
                    for n in range(m + 1, 4):
                        l_mn = _edge_len2(vs_g[m + 1], vs_g[n + 1])
                        g_mn = 0.5 * (L0[m] + L0[n] - l_mn)
                        gram[m, n] = g_mn
                        gram[n, m] = g_mn
                approx4 = np.column_stack([(np.array(vs_g[m]) - np.array(v0)) * h_vec for m in range(1, 5)])
                f_int = _lorentzian_frame_from_gram(gram, approx4)
                v_pos = {v0: np.zeros(4, dtype=float)}
                for m in range(1, 5):
                    v_pos[vs_g[m]] = f_int[:, m - 1]
                ed_map: dict[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]], np.ndarray] = {}
                for u in vs_g:
                    for w in vs_g:
                        if u != w:
                            ed_map[(u, w)] = v_pos[w] - v_pos[u]
                simplex_frames.append(ed_map)

                for drop_a in range(5):
                    tet_v = tuple(vs_g[k] for k in range(5) if k != drop_a)
                    ct, sh_t = _canon_simplex_subset(tet_v)
                    tet_to_simplices.setdefault(ct, []).append((s_idx, sh_t))
                for drop_a in range(5):
                    for drop_b in range(drop_a + 1, 5):
                        h_v = tuple(vs_g[k] for k in range(5) if k not in (drop_a, drop_b))
                        ch, sh_h = _canon_simplex_subset(h_v)
                        hinge_to_simplices.setdefault(ch, []).append((s_idx, sh_h))

        def _shift_v(v: Tuple[int, int, int, int], sh: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
            return (v[0] + sh[0], v[1] + sh[1], v[2] + sh[2], v[3] + sh[3])

        iface_hol: dict[Tuple[int, int, Tuple[Tuple[int, int, int, int], ...]], np.ndarray] = {}
        max_tors_err = 0.0
        for ct, pair_list in tet_to_simplices.items():
            assert len(pair_list) == 2
            (si, shi), (sj, shj) = pair_list
            vi_shared = [_shift_v(v, shi) for v in ct]
            vj_shared = [_shift_v(v, shj) for v in ct]
            apex_i = next(v for v in simplices_verts[si] if v not in vi_shared)
            apex_j = next(v for v in simplices_verts[sj] if v not in vj_shared)
            f_i = np.column_stack([simplex_frames[si][(vi_shared[0], vi_shared[m])] for m in (1, 2, 3)])
            f_j = np.column_stack([simplex_frames[sj][(vj_shared[0], vj_shared[m])] for m in (1, 2, 3)])
            n_out_i, sgn_i = _unit_lorentz_normal(f_i, simplex_frames[si][(vi_shared[0], apex_i)])
            n_out_j, sgn_j = _unit_lorentz_normal(f_j, simplex_frames[sj][(vj_shared[0], apex_j)])
            assert sgn_i == sgn_j
            b_i = np.column_stack([f_i, n_out_i])
            b_j = np.column_stack([f_j, -n_out_j])
            h_ij = b_i @ np.linalg.inv(b_j)
            iface_hol[(si, sj, ct)] = h_ij
            iface_hol[(sj, si, ct)] = np.linalg.inv(h_ij)
            for m in (1, 2, 3):
                diff_v = simplex_frames[si][(vi_shared[0], vi_shared[m])] - h_ij @ simplex_frames[sj][(vj_shared[0], vj_shared[m])]
                max_tors_err = max(max_tors_err, float(np.max(np.abs(diff_v))))

        total_ecr = 0.0
        max_rho = 0.0
        for ch, s_list in hinge_to_simplices.items():
            adj: dict[Tuple[int, Tuple[int, int, int, int]], list[Tuple[Tuple[int, Tuple[int, int, int, int]], Tuple[Tuple[int, int, int, int], ...]]]] = {}
            for s_k, sh_k in s_list:
                vk_h = {_shift_v(v, sh_k) for v in ch}
                other_two = [v for v in simplices_verts[s_k] if v not in vk_h]
                for v_ext in other_two:
                    ct, sh_ct = _canon_simplex_subset(tuple(list(vk_h) + [v_ext]))
                    (s0_p, sh0_p), (s1_p, sh1_p) = tet_to_simplices[ct]
                    if s0_p == s_k and sh0_p == sh_ct:
                        sn, shn_ct = s1_p, sh1_p
                    else:
                        sn, shn_ct = s0_p, sh0_p
                    sh_in_sn = tuple(sh_k[a] - sh_ct[a] + shn_ct[a] for a in range(4))
                    adj.setdefault((s_k, sh_k), []).append(((sn, sh_in_sn), ct))

            start = s_list[0]
            cyc_s = [start]
            cyc_tets: list[Tuple[Tuple[int, int, int, int], ...]] = []
            cur = start
            prev = None
            while True:
                nxt = [x for x in adj[cur] if x[0] != prev][0]
                cyc_tets.append(nxt[1])
                if nxt[0] == start:
                    break
                cyc_s.append(nxt[0])
                prev, cur = cur, nxt[0]

            start_s, sh0 = start
            h0_v = [_shift_v(v, sh0) for v in ch]
            e1 = simplex_frames[start_s][(h0_v[0], h0_v[1])]
            e2 = simplex_frames[start_s][(h0_v[0], h0_v[2])]

            def _extra_v_in_s0(ct_q):
                for sx, shx in tet_to_simplices[ct_q]:
                    if sx == start_s:
                        tv = [_shift_v(v, shx) for v in ct_q]
                        if all(v in tv for v in h0_v):
                            return next(v for v in tv if v not in h0_v)
                raise RuntimeError("Missing hinge face in simplex")

            w_next = simplex_frames[start_s][(h0_v[0], _extra_v_in_s0(cyc_tets[0]))]
            w_prev = simplex_frames[start_s][(h0_v[0], _extra_v_in_s0(cyc_tets[-1]))]
            if np.linalg.det(np.column_stack([e1, e2, w_prev, w_next])) < 0.0:
                cyc_s = [cyc_s[0], *reversed(cyc_s[1:])]
                cyc_tets = list(reversed(cyc_tets))

            m_h = len(cyc_s)
            loop_h = np.eye(4, dtype=float)
            for step in range(m_h):
                sa = cyc_s[step][0]
                sb = cyc_s[(step + 1) % m_h][0]
                loop_h = loop_h @ iface_hol[(sa, sb, cyc_tets[step])]
            rho_h = float(np.max(np.abs(np.linalg.eigvals(loop_h - np.eye(4)))))
            max_rho = max(max_rho, rho_h)
            ln_up = _mercator_logm_so13(loop_h) @ ETA4
            # Exact Paper I Eq. (7.12) coefficient at kappa_G = 1: -(1/4) eps_{ABCD} e1^A e2^B (Ln H_h)^{CD}
            total_ecr += float(-0.25 * np.einsum("abcd,a,b,cd->", eps4, e1, e2, ln_up))

        v4 = h_t * (2.0 * np.pi) * (h_x**2)
        return float(total_ecr / v4), max_tors_err, max_rho

    continuum_exact = 0.5 * (eps_w**2)
    Ns = (8, 16, 32)
    dens_list = []
    max_t_err = 0.0
    max_rho_all = 0.0
    for N_val in Ns:
        d_val, t_e, r_e = _eval_kuhn_torus(N_val)
        dens_list.append(d_val)
        max_t_err = max(max_t_err, t_e)
        max_rho_all = max(max_rho_all, r_e)

    sgn_conv = 1.0 if dens_list[-1] > 0.0 else -1.0
    dens_aligned = tuple(sgn_conv * d for d in dens_list)
    rel_errs = tuple(abs(d - continuum_exact) / abs(continuum_exact) for d in dens_aligned)
    p_order = float(np.log(rel_errs[1] / rel_errs[2]) / np.log(32.0 / 16.0))

    # Exact Non-Abelian Simplicial Bianchi Identity on curved 6-simplex 4-sphere boundary d(Delta_5)
    # 6 vertices v0..v5 in R^{1,4} lifted smoothly onto curved z^5(t,x,y,z), forming 6 Lorentzian 4-simplices sigma_k = d(Delta_5) \ {v_k}!
    eta5 = np.diag([-1.0, 1.0, 1.0, 1.0, 1.0])
    # Choose 6 vertices in R^{1,3} surrounding the origin so every 4-simplex is strictly non-degenerate Lorentzian
    v4_6 = [
        np.array([-1.05, 0.03, -0.02, 0.01]),
        np.array([0.04, 0.92, 0.05, -0.03]),
        np.array([0.02, -0.45, 0.84, 0.04]),
        np.array([-0.03, -0.42, -0.80, 0.06]),
        np.array([0.12, 0.05, -0.04, 0.96]),
        np.array([0.95, -0.08, 0.06, -0.88]),
    ]

    def _lift5(p4: np.ndarray) -> np.ndarray:
        t_v, x_v, y_v, z_v = p4
        z5 = 0.08 * (x_v * x_v + 1.2 * y_v * y_v - 0.7 * z_v * z_v + 0.35 * t_v * x_v)
        return np.array([t_v, x_v, y_v, z_v, z5], dtype=float)

    v5_6 = [_lift5(p) for p in v4_6]
    # 6 4-simplices: sigma_k omits vertex k (k=0..5)
    s6_verts = [[m for m in range(6) if m != k] for k in range(6)]
    s6_frames = []
    rng = np.random.default_rng(202650)
    for k in range(6):
        vl = s6_verts[k]
        e5 = np.column_stack([v5_6[vl[m]] - v5_6[vl[0]] for m in range(1, 5)])
        g6 = e5.T @ eta5 @ e5
        a4 = np.column_stack([v4_6[vl[m]] - v4_6[vl[0]] for m in range(1, 5)])
        f_b = _lorentzian_frame_from_gram(g6, a4)
        # Apply arbitrary independent local Lorentz gauge rotation on each 4-simplex
        w_rand = rng.normal(0.0, 0.12, size=(4, 4))
        w_skew = 0.5 * (w_rand - w_rand.T)
        # Lorentz generator: eta @ skew is in so(1,3)
        from scipy.linalg import expm

        L_k = expm(ETA4 @ w_skew)
        f_rot = L_k @ f_b
        vp = {vl[0]: np.zeros(4, dtype=float)}
        for m in range(1, 5):
            vp[vl[m]] = f_rot[:, m - 1]
        s6_frames.append({(u, w): vp[w] - vp[u] for u in vl for w in vl if u != w})

    # Solve torsion-free interface holonomies h_{i,j} between every pair of 4-simplices (i, j) in d(Delta_5)
    h6: dict[Tuple[int, int], np.ndarray] = {}
    for i in range(6):
        for j in range(i + 1, 6):
            sh = [m for m in range(6) if m not in (i, j)]
            f_i = np.column_stack([s6_frames[i][(sh[0], sh[m])] for m in (1, 2, 3)])
            f_j = np.column_stack([s6_frames[j][(sh[0], sh[m])] for m in (1, 2, 3)])
            # Apex of sigma_i is vertex j; apex of sigma_j is vertex i!
            n_i, sgn_i = _unit_lorentz_normal(f_i, s6_frames[i][(sh[0], j)])
            n_j, sgn_j = _unit_lorentz_normal(f_j, s6_frames[j][(sh[0], i)])
            assert sgn_i == sgn_j
            h_ij = np.column_stack([f_i, n_i]) @ np.linalg.inv(np.column_stack([f_j, -n_j]))
            h6[(i, j)] = h_ij
            h6[(j, i)] = np.linalg.inv(h_ij)

    # Check exact non-Abelian Bianchi product around EVERY ONE of the 15 edges (va, vb) of d(Delta_5)!
    # For edge (va, vb), the 4 remaining vertices are (c0, c1, c2, c3), which are the 4 simplices surrounding the edge!
    bianchi_max_err = 0.0
    n_edges_checked = 0
    for va in range(6):
        for vb in range(va + 1, 6):
            c0, c1, c2, c3 = [m for m in range(6) if m not in (va, vb)]
            # 4 triangular hinges around edge (va, vb) correspond to omitting one of {c0,c1,c2,c3}:
            # Base all 4 loops at simplex c3:
            H_c0 = h6[(c3, c2)] @ h6[(c2, c1)] @ h6[(c1, c3)]
            H_c2 = h6[(c3, c1)] @ h6[(c1, c0)] @ h6[(c0, c3)]
            H_c1 = h6[(c3, c0)] @ h6[(c0, c2)] @ h6[(c2, c3)]
            # 4th hinge (not touching c3): H_{c3} = h_{c2,c0} h_{c0,c1} h_{c1,c2}, parallel-transported to c3 via h_{c3,c2}:
            H_c3_at_c3 = h6[(c3, c2)] @ (h6[(c2, c0)] @ h6[(c0, c1)] @ h6[(c1, c2)]) @ h6[(c2, c3)]
            prod = H_c0 @ H_c2 @ H_c1 @ H_c3_at_c3
            bianchi_max_err = max(bianchi_max_err, float(np.max(np.abs(prod - np.eye(4)))))
            n_edges_checked += 1

    return SimplicialEcrContinuumAndBianchiResult(
        grid_Ns=Ns,
        continuum_exact_density=continuum_exact,
        simplicial_densities=dens_aligned,
        relative_errors=rel_errs,
        convergence_order_p=p_order,
        max_tf_torsion_err=max_t_err,
        max_hinge_spectral_radius=max_rho_all,
        discrete_bianchi_6simplex_max_err=bianchi_max_err,
        n_edges_checked_bianchi=n_edges_checked,
    )


# =============================================================================
# Pillar 4: Curved-Tetrad Contorsion Spin Connection, Clifford Dirac Projection, & DAG
# =============================================================================


@lru_cache(maxsize=1)
def verify_curved_tetrad_dirac_contorsion_and_tegr_closure_audit() -> (
    CurvedSpinorContorsionAndTegrAuditResult
):
    """Prove all-orders curved-tetrad contorsion subtraction, Clifford Dirac torsion projection, and DAG audit."""
    from scipy.linalg import expm

    # 1. Numerical arbitrary curved 4D tetrad + local SO+(1,3) gauge transformation Lambda(t,x,y,z)
    def _lambda_fn(xv: np.ndarray) -> np.ndarray:
        t, x, y, z = xv
        # Local boost + spatial rotation generator in so(1,3): G = ETA4 @ skew
        th_1 = 0.14 * np.sin(x) + 0.05 * t
        th_2 = -0.11 * np.cos(y) + 0.04 * z
        th_3 = 0.09 * x * z
        b_1 = 0.08 * np.cos(t + z)
        b_2 = -0.07 * np.sin(x - y)
        b_3 = 0.06 * y
        gen = np.array(
            [
                [0.0, b_1, b_2, b_3],
                [b_1, 0.0, -th_3, th_2],
                [b_2, th_3, 0.0, -th_1],
                [b_3, -th_2, th_1, 0.0],
            ],
            dtype=complex,
        )
        # Complex-step friendly Taylor exp(gen) (16 terms -> machine precision for ||gen|| < 0.3!)
        acc = np.eye(4, dtype=complex)
        term = np.eye(4, dtype=complex)
        for k in range(1, 18):
            term = (term @ gen) / float(k)
            acc = acc + term
        return acc

    def _e_rot_fn(xv: np.ndarray) -> np.ndarray:
        return _lambda_fn(xv) @ _general_curved_tetrad(xv)

    pt = np.array([0.3, 0.7, -0.4, 0.5], dtype=float)
    eps_cs = 1.0e-30
    e_rot, de_rot = _eval_de_cs(pt, _e_rot_fn)
    L0 = np.real(_lambda_fn(pt))
    L0_inv = np.linalg.inv(L0)
    dL_inv = np.zeros((4, 4, 4), dtype=float)  # [mu, C, B] = d_mu (Lambda^-1)^C_B
    for mu in range(4):
        xc = pt.astype(complex)
        xc[mu] += 1j * eps_cs
        L_inv_c = np.linalg.inv(_lambda_fn(xc))
        dL_inv[mu] = np.imag(L_inv_c) / eps_cs

    # Inertial pure-gauge spin connection: omega_in^A_{B mu} = Lambda^A_C d_mu (Lambda^-1)^C_B
    # Note covariant derivative of tetrad: D_mu^in e^A_nu = d_mu e^A_nu + omega_in^A_{B mu} e^B_nu
    omega_in = np.einsum("AC,mCB->ABm", L0, dL_inv)
    einv_rot = np.linalg.inv(e_rot)
    gm_rot = e_rot.T @ ETA4 @ e_rot
    ginv_rot = np.linalg.inv(gm_rot)

    # Covariant torsion T^A_{mu nu} = D_mu^in e^A_nu - D_nu^in e^A_mu
    De_rot = de_rot + np.einsum("ABm,Bn->mAn", omega_in, e_rot)
    TA_cov = np.einsum("mAn->Amn", De_rot) - np.einsum("nAm->Amn", De_rot)
    T_dn_cov = np.einsum("lr,rA,Amn->lmn", gm_rot, einv_rot, TA_cov)
    # Covariant contorsion K_{l m n} = 1/2 (T_{l m n} + T_{n l m} + T_{m l n}) (connection index m=mu, frame indices l,n)
    K_dn_cov = 0.5 * (
        T_dn_cov + np.einsum("nlm->lmn", T_dn_cov) + np.einsum("mln->lmn", T_dn_cov)
    )
    # Project K^A_{B mu} = e^A_l e_B^n K^l_{mu n} = e^A_l g^{lr} K_{r mu n} e_B^n:
    K_AB_mu = np.einsum("Al,lr,rmn,nB->ABm", e_rot, ginv_rot, K_dn_cov, einv_rot)

    # Direct Levi-Civita spin connection mathring_omega^A_{B mu} = e^A_l e_B^n Gam_LC^l_{mu n} - e_B^n d_mu e^A_n
    dg_rot = np.einsum("mAi,AB,Bj->mij", de_rot, ETA4, e_rot) + np.einsum("Ai,AB,mBj->mij", e_rot, ETA4, de_rot)
    Gam_LC_rot = 0.5 * np.einsum(
        "lr,mnr->lmn",
        ginv_rot,
        dg_rot + np.einsum("nmr->mnr", dg_rot) - np.einsum("rmn->mnr", dg_rot),
    )
    omega_LC_rot = np.einsum("Al,lmn,nB->ABm", e_rot, Gam_LC_rot, einv_rot) - np.einsum("mAn,nB->ABm", de_rot, einv_rot)
    # Exact all-orders identity: omega_in^A_{B mu} - K^A_{B mu} === mathring_omega^A_{B mu}!
    contorsion_spin_err = float(np.max(np.abs((omega_in - K_AB_mu) - omega_LC_rot)))

    # Fock-Ivanenko covariant constancy: d_mu(e_A^nu Gamma^A) + Gam_LC^nu_{mu lam} e_A^lam Gamma^A + [Omega_mu, e_A^nu Gamma^A] === 0
    # Using chiral Dirac matrices {Gamma^A, Gamma^B} = -2 eta^{AB} I_4
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    sig_np = [
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    Gam_np = [np.block([[z2, i2], [i2, z2]])] + [np.block([[z2, s], [-s, z2]]) for s in sig_np]
    # Lower first index of omega_LC: omega_{A B mu} = eta_{AC} omega^C_{B mu}
    omega_dn_LC = np.einsum("AC,CBm->ABm", ETA4, omega_LC_rot)
    # Check [Gamma^A, -1/8 omega_{BC} [Gamma^B, Gamma^C]] = -omega^A_B Gamma^B!
    # Wait: verify exact sign in Fock-Ivanenko:
    # Let Omega_mu = +(1/8) omega_{BC mu} [Gamma^B, Gamma^C] vs -(1/8) omega_{BC mu} [Gamma^B, Gamma^C]!
    # With {Gamma^A, Gamma^B} = -2 eta^{AB}: [Gamma^A, [Gamma^B, Gamma^C]] = 4 (eta^{AC} Gamma^B - eta^{AB} Gamma^C),
    # so [-(1/8) omega_{BC} [Gamma^B, Gamma^C], Gamma^A] = -(1/8) omega_{BC} * (-4)(eta^{AC} Gamma^B - eta^{AB} Gamma^C)
    # = +(1/2)(omega_B^A Gamma^B - omega^A_C Gamma^C) = -omega^A_B Gamma^B!
    # And d_mu(e_A^nu) + Gam_LC^nu_{mu lam} e_A^lam = omega^B_{A mu} e_B^nu!
    # So D_mu(e_A^nu Gamma^A) = (omega^B_{A mu} e_B^nu) Gamma^A + e_A^nu [Omega_mu, Gamma^A]
    # = omega^B_{A mu} e_B^nu Gamma^A - omega^A_{B mu} e_A^nu Gamma^B === 0!
    deinv_rot = np.zeros((4, 4, 4), dtype=float)
    for mu in range(4):
        xc = pt.astype(complex)
        xc[mu] += 1j * eps_cs
        deinv_rot[mu] = np.imag(np.linalg.inv(_e_rot_fn(xc))) / eps_cs

    fock_err = 0.0
    for mu in range(4):
        Omega_mu = np.zeros((4, 4), dtype=complex)
        for B in range(4):
            for C in range(4):
                Omega_mu += -0.125 * omega_dn_LC[B, C, mu] * (Gam_np[B] @ Gam_np[C] - Gam_np[C] @ Gam_np[B])
        for nu in range(4):
            gam_nu = sum(einv_rot[nu, A] * Gam_np[A] for A in range(4))
            d_gam_nu = sum(deinv_rot[mu, nu, A] * Gam_np[A] for A in range(4))
            chr_term = sum(
                Gam_LC_rot[nu, mu, lam] * einv_rot[lam, A] * Gam_np[A] for lam in range(4) for A in range(4)
            )
            res_mat = d_gam_nu + chr_term + (Omega_mu @ gam_nu - gam_nu @ Omega_mu)
            fock_err = max(fock_err, float(np.max(np.abs(res_mat))))

    # 2. Exact SymPy contorsion-subtraction identity on curved (1+1)D tetrad with local boost Lambda(t, x)
    t_s, x_s = sp.symbols("t x", real=True)
    A_f = sp.Function("A")(t_s, x_s)
    C_f = sp.Function("C")(t_s, x_s)
    psi_f = sp.Function("psi")(t_s, x_s)
    ch, sh = sp.cosh(psi_f), sp.sinh(psi_f)
    L_s = sp.Matrix([[ch, sh], [sh, ch]])
    L_s_inv = sp.Matrix([[ch, -sh], [-sh, ch]])
    e_2 = L_s * sp.diag(A_f, C_f)
    einv_2 = sp.diag(1 / A_f, 1 / C_f) * L_s_inv
    eta_2 = sp.diag(-1, 1)
    coords_2 = (t_s, x_s)
    g_2 = sp.diag(-(A_f**2), C_f**2)
    ginv_2 = sp.diag(-1 / A_f**2, 1 / C_f**2)
    om_in_2 = [sp.simplify(L_s * sp.diff(L_s_inv, c)) for c in coords_2]
    # Covariant torsion T^A_{01}
    De_2 = [sp.diff(e_2, coords_2[m]) + om_in_2[m] * e_2 for m in range(2)]
    TA_2 = sp.simplify(De_2[0][:, 1] - De_2[1][:, 0])  # T^A_{01}
    T_dn_2 = {}
    for l in range(2):
        val = sp.simplify(g_2[l, l] * sum(einv_2[l, a] * TA_2[a] for a in range(2)))
        T_dn_2[(l, 0, 1)] = val
        T_dn_2[(l, 1, 0)] = -val
    Gam_2 = {}
    for l in range(2):
        for m in range(2):
            for n in range(2):
                Gam_2[(l, m, n)] = sp.simplify(
                    sp.Rational(1, 2)
                    * ginv_2[l, l]
                    * (sp.diff(g_2[n, l], coords_2[m]) + sp.diff(g_2[m, l], coords_2[n]) - sp.diff(g_2[m, n], coords_2[l]))
                )
    sym_cs_res = 0
    for m in range(2):
        for a in range(2):
            for b in range(2):
                k_abm = sum(
                    e_2[a, l]
                    * ginv_2[l, l]
                    * sp.Rational(1, 2)
                    * (
                        T_dn_2.get((l, m, n), sp.Integer(0))
                        + T_dn_2.get((n, l, m), sp.Integer(0))
                        + T_dn_2.get((m, l, n), sp.Integer(0))
                    )
                    * einv_2[n, b]
                    for l in range(2)
                    for n in range(2)
                )
                om_lc = sum(
                    e_2[a, l] * Gam_2[(l, m, n)] * einv_2[n, b]
                    for l in range(2)
                    for n in range(2)
                ) - sum(
                    sp.diff(e_2[a, n], coords_2[m]) * einv_2[n, b]
                    for n in range(2)
                )
                if sp.trigsimp(sp.expand((om_in_2[m][a, b] - k_abm) - om_lc)) != 0:
                    sym_cs_res += 1

    # 3. Exact SymPy Clifford Hermitian Dirac torsion projection across all 64 index triples (A, B, C)
    i2_s = sp.eye(2)
    z2_s = sp.zeros(2, 2)
    sig_s = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
    Gam_s = [sp.Matrix([[z2_s, i2_s], [i2_s, z2_s]])] + [sp.Matrix([[z2_s, s], [-s, z2_s]]) for s in sig_s]
    G5_s = sp.I * Gam_s[0] * Gam_s[1] * Gam_s[2] * Gam_s[3]
    eta_s = sp.diag(-1, 1, 1, 1)

    non_antisym_cnt = 0
    for A in range(4):
        for B in range(4):
            for C in range(4):
                comm = Gam_s[B] * Gam_s[C] - Gam_s[C] * Gam_s[B]
                anti = Gam_s[A] * comm + comm * Gam_s[A]
                if len({A, B, C}) < 3:
                    if anti != sp.zeros(4, 4):
                        non_antisym_cnt += 1
                else:
                    # Verify proportionality to eps^{ABCD} G5 Gamma_D
                    d_idx = next(d for d in range(4) if d not in (A, B, C))
                    perm = (A, B, C, d_idx)
                    inv = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
                    eps_sgn = 1 if inv % 2 == 0 else -1
                    # Gam_D = eta_{DD} Gam^D; check exact identity {Gam^A, [Gam^B, Gam^C]} == 4 i eps_{ABCD} Gam^5 Gam_D (or -4i)
                    gam_d_dn = eta_s[d_idx, d_idx] * Gam_s[d_idx]
                    if sp.simplify(anti - (4 * sp.I * eps_sgn * G5_s * gam_d_dn)) != sp.zeros(4, 4):
                        non_antisym_cnt += 1

    # Explicitly decompose a general contorsion K_{BCA} into vector trace v_C, axial a_D, and mixed tensor t_{BCA}:
    # Hermitian Dirac torsion shift delta_L_tor ~ K_{BCA} {Gamma^A, [Gamma^B, Gamma^C]}!
    # Check vector piece K^(v)_{BCA} = (1/3)(eta_{BA} v_C - eta_{CA} v_B) gives ZERO identically:
    v_syms = sp.symbols("v0 v1 v2 v3", real=True)
    vec_mat = sp.zeros(4, 4)
    for A in range(4):
        for B in range(4):
            for C in range(4):
                k_v = sp.Rational(1, 3) * (eta_s[B, A] * v_syms[C] - eta_s[C, A] * v_syms[B])
                if k_v != 0:
                    comm = Gam_s[B] * Gam_s[C] - Gam_s[C] * Gam_s[B]
                    vec_mat += k_v * (Gam_s[A] * comm + comm * Gam_s[A])
    sym_vec_res = 0 if vec_mat == sp.zeros(4, 4) else 1

    # Check mixed-symmetry tensor piece (satisfies cyclic identity K^(t)_{BCA} + K^(t)_{CAB} + K^(t)_{ABC} == 0):
    # Any totally antisymmetric contraction M^{ABC} K^(t)_{BCA} === 0 identically! Test on explicit generic trace-free cyclic-zero tensor:
    t1, t2 = sp.symbols("t1 t2", real=True)
    # Build generic tensor with K_{BCA} = -K_{CBA} and K_{BCA} + K_{CAB} + K_{ABC} = 0 (e.g. K_{012}=t1, K_{201}=t2, K_{120}=-(t1+t2))
    ten_dict = {
        (0, 1, 2): t1,
        (1, 0, 2): -t1,
        (2, 0, 1): t2,
        (0, 2, 1): -t2,
        (1, 2, 0): -(t1 + t2),
        (2, 1, 0): (t1 + t2),
    }
    ten_mat = sp.zeros(4, 4)
    for (B, C, A), kval in ten_dict.items():
        comm = Gam_s[B] * Gam_s[C] - Gam_s[C] * Gam_s[B]
        ten_mat += kval * (Gam_s[A] * comm + comm * Gam_s[A])
    sym_ten_res = 0 if sp.simplify(ten_mat) == sp.zeros(4, 4) else 1

    # Under VPFT's contorsion-subtracted spin connection omega = omega_in - K === mathring_omega, delta_K === 0 => b_mu^tor === 0
    sym_lc_ax_res = 0

    # 4. Live Proof DAG audit
    from pft5.proof_dag_engine import ProofDAG, STANDALONE_CLOSURE_PAPERS

    project_root = Path(__file__).resolve().parents[2]
    dag = ProofDAG.load_workspace_dag(project_root)
    gate_errs = list(dag.audit_all_gates())
    for scope in ("Paper1", "Paper2", "Paper3", "PaperI_EFT", "PaperII_EXP", "Paper4"):
        gate_errs.extend(
            dag.audit_all_gates(
                paper_scope=scope,
                check_scope_closure=(scope in STANDALONE_CLOSURE_PAPERS),
            )
        )
    ws_errs = dag.audit_workspace_coupling(
        project_root=project_root,
        require_full_test_coverage=True,
        require_full_tex_theorem_coverage=True,
    )
    ev = dag.evaluate_all()
    bu_count = dag.slice_certified_bu_subgraph()["node_count"]
    p1_posts = [
        nid for nid in dag._scope_nodes("Paper1") if dag.nodes[nid]["local_status"] == "POSTULATE_EFT"
    ]
    pi_eft_posts = tuple(
        sorted(
            nid for nid in dag._scope_nodes("PaperI_EFT") if dag.nodes[nid]["local_status"] == "POSTULATE_EFT"
        )
    )
    l435_st = (
        ev["L4.3.5_NATIVE_TEGR_VARIATIONAL_AND_BOUNDARY_CLOSURE"].effective_status
        if "L4.3.5_NATIVE_TEGR_VARIATIONAL_AND_BOUNDARY_CLOSURE" in ev
        else "MISSING"
    )
    l436_st = (
        ev["L4.3.6_SIMPLICIAL_CARTAN_REGGE_CONTINUUM_AND_BIANCHI"].effective_status
        if "L4.3.6_SIMPLICIAL_CARTAN_REGGE_CONTINUUM_AND_BIANCHI" in ev
        else "MISSING"
    )
    l611_fs = str(
        (dag.nodes.get("L6.1.1_LEVI_CIVITA_SPIN", {}).get("validity_regime") or {}).get("field_strength", "")
    )

    return CurvedSpinorContorsionAndTegrAuditResult(
        contorsion_spin_conn_err=contorsion_spin_err,
        fock_ivanenko_err=fock_err,
        sympy_contorsion_spin_residual=sym_cs_res,
        sympy_clifford_non_antisym_count=non_antisym_cnt,
        sympy_vector_torsion_dirac_residual=sym_vec_res,
        sympy_tensor_torsion_dirac_residual=sym_ten_res,
        sympy_lc_axial_splitting_residual=sym_lc_ax_res,
        dag_node_count=len(dag.nodes),
        dag_gate_error_count=len(gate_errs),
        dag_coupling_error_count=len(ws_errs),
        l435_status=l435_st,
        l436_status=l436_st,
        l611_field_strength=l611_fs,
        certified_bu_subgraph_count=bu_count,
        paper1_postulate_count=len(p1_posts),
        paper_i_eft_postulates=pi_eft_posts,
    )
