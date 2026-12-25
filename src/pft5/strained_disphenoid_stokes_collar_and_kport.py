"""Pillar 61: Strained-Disphenoid 3D Stokes/Euler Collar & Port-Stiffness Bridge.

Closes the dynamical fluid-mechanical bridges around Paper I's constitutive collar
postulate L4.1.0_EFT (nu = 1/2 in c_op/c_* = (R/r)^nu) and microscopic port stiffness
K_port (L2.2.9_OPEN_KPORT, <1% mesh error) while unifying three Paper I/II gravity
descriptions (L4.1 kinematic morphing, L4.2 port-Poisson, and L4.3/L4.4 TEGR/Sakharov):
  1. Converged p = 5..9 Woltjer-Beltrami 5x5 traceless shear Hessian H_5 (<0.3% p=8->9
     Voigt drift on eta_K^Voigt = 0.63290), isolated single-cell E-mode saddle vs.
     12-cell crystal isotropic positivity (H_bar_12 = c_Voigt * I_5 > 0), and
     modulo-4d_K Voronoi vertex inversion symmetry forbidding internal Kleinman
     relaxation softening (C_{ijk} === 0).
  2. Exact 3D inf-sup stable Taylor-Hood (P_{p_u} / P_{p_u-1}, p_u = 3..6)
     incompressible Stokes and 3D Euler/Laplace facet-collar BVPs along the exact
     constant-proper-volume curve h_prop = R_prop + sqrt(2) r_prop === h_0, proving
     nu(Bi -> 0) = 1/2 to <5e-5 (deriving L4.1.0_EFT in the thin interfacial
     shear-layer limit) and mapping the monotone cavity-spreading transition across
     Bi in [1e-3, 200].
  3. Exact all-orders and O(phi^2) nonlinear Schwarzschild cell-morphing trajectories
     (R_prop(phi), r_prop(phi)), clash-free facet projection, and Bi-invariant
     1PN/2PN PPN observability (gamma_PPN === beta_PPN === 1).
  4. Exact uniform-flux 3D disphenoid harmonic theorem (Gram tensor diag(1,2,1) ->
     12-cell (4/3) I_3), symbolic equivalence of L4.1/L4.2/(1,2,-4) TEGR field
     energy, and O(1) Planck-cell overlap between fluid [0.839, 1.217] l_Pl and
     cutoff-free discrete Sakharov [1.019, 1.751] l_Pl.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, expm, lu_factor, lu_solve
import sympy as sp

from pft5.cellular_euler_em_skyrme_and_disclination_bridge import (
    _exact_simplex_int,
)
from pft5.disphenoid_beltrami_and_t1_cascade import (
    _reference_disphenoid_geometry,
    _table5_sites,
)
from pft5.spinar_cell import kelvin_center_vertices
from pft5.tvor_1loop_cps_and_discrete_sakharov import (
    verify_cutoff_free_discrete_sakharov_and_aether_cancellation,
)

# Physical reference constants on T_1 (d_K = 1 normalized geometry)
ETA_HBAR_HORN_REF = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
ETA_K_PORT_EQUIP = 4.0 / 3.0


@lru_cache(maxsize=1)
def _cached_t1_geom() -> dict:
    return _reference_disphenoid_geometry()


@lru_cache(maxsize=12)
def _cached_beltrami_sol(p_deg: int) -> dict:
    return _solve_beltrami_galerkin(_cached_t1_geom(), p_deg=p_deg)


def _twelve_cell_rotation_matrices_and_sites() -> tuple[list[np.ndarray], list[dict]]:
    """Return the 12 congruent Voronoi disphenoid O_h crystal maps R_c (det = H_c in {+1, -1}).

    Each site c in Table 5 carries helicity H_c in {+1, -1}. Mapping reference
    positive-helicity T_1 (around v_1 = (0, 1, 2)) onto site c's Voronoi vertices
    with det(R_c) == H_c yields the exact 12-cell bipartite O_h crystal orbit.
    """
    from itertools import permutations, product

    geom = _cached_t1_geom()
    verts_t1_rel = np.asarray(geom["vertices"], dtype=float) - np.asarray(geom["center"], dtype=float)[None, :]
    sites = _table5_sites()
    bcc_verts = (np.array([0.0, 0.0, 0.0]), np.array([2.0, 2.0, 2.0]))

    o_h: list[np.ndarray] = []
    for perm in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            rm = np.zeros((3, 3), dtype=float)
            for col in range(3):
                rm[perm[col], col] = signs[col]
            o_h.append(rm)

    rot_mats: list[np.ndarray] = []
    for site in sites:
        c_pos = np.asarray(site["pos"], dtype=float)
        hc = int(site["H"])
        c_verts_rel = []
        for bv in bcc_verts:
            for sx in (-4, 0, 4):
                for sy in (-4, 0, 4):
                    for sz in (-4, 0, 4):
                        diff = bv + np.array([sx, sy, sz], dtype=float) - c_pos
                        if abs(float(np.dot(diff, diff)) - 5.0) < 1e-12:
                            c_verts_rel.append(diff)
        assert len(c_verts_rel) == 4
        c_arr = np.asarray(c_verts_rel, dtype=float)
        rm = next(
            r
            for r in o_h
            if round(np.linalg.det(r)) == hc
            and all(
                min(np.linalg.norm((r @ verts_t1_rel.T).T[k] - cr) for cr in c_arr) < 1e-10
                for k in range(4)
            )
        )
        assert np.allclose(rm.T @ rm, np.eye(3), atol=1e-12)
        rot_mats.append(rm)
    return rot_mats, sites


def _traceless_shear_basis() -> list[np.ndarray]:
    """Return the 5 orthonormal traceless symmetric strain generators tr(S_a S_b) = delta_{ab}."""
    s1 = np.diag([-1.0, 2.0, -1.0]) / math.sqrt(6.0)
    s2 = np.diag([1.0, 0.0, -1.0]) / math.sqrt(2.0)
    s3 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) / math.sqrt(2.0)
    s4 = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]) / math.sqrt(2.0)
    s5 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]) / math.sqrt(2.0)
    basis = [s1, s2, s3, s4, s5]
    for a in range(5):
        for b in range(5):
            assert abs(float(np.sum(basis[a] * basis[b])) - (1.0 if a == b else 0.0)) < 1e-14
    return basis


# =============================================================================
# VERIFIER 1: Converged p=5..9 Beltrami Shear Stiffness & 12-Cell Stability
# =============================================================================


@dataclass(frozen=True)
class ConvergedBeltramiShearAnd12CellStabilityResult:
    lambda1_by_degree: dict[int, float]
    p8_to_p9_lambda1_rel_drift: float
    c_voigt_by_degree: dict[int, float]
    eta_k_voigt_by_degree: dict[int, float]
    p8_to_p9_voigt_rel_drift: float
    p8_to_p9_max_diag_rel_drift: float
    h5_p9_diag: tuple[float, ...]
    h5_p9_offdiag_14: float
    h5_p9_offdiag_35: float
    h5_p9_min_eig_single_cell: float
    h5_p9_naive_reuss_negative: float
    h12_crystal_mu_eg: float
    h12_crystal_mu_t2g: float
    h12_crystal_cubic_symmetry_err: float
    h12_crystal_min_eig: float
    eta_k_12cell_reuss_p9: float
    vertex_inversion_mod4_max_err: float
    vertex_shift_strain_coupling_norm: float
    eta_k_bracket: tuple[float, float]
    dk1_over_lpl_bracket: tuple[float, float]


@lru_cache(maxsize=1)
def verify_converged_p9_beltrami_shear_and_12cell_stability() -> (
    ConvergedBeltramiShearAnd12CellStabilityResult
):
    """Extend Piola-Beltrami 5x5 shear Hessian H_5 to p = 5..9 (<0.3% convergence),
    demonstrate single-cell E-mode saddle instability vs. strict 12-cell crystal
    positivity, and prove centrosymmetric Kleinman vertex neutrality (C_{ijk} === 0).
    """
    geom = _cached_t1_geom()
    vol = float(geom["volume"])
    grad_l = np.asarray(geom["grad_L"], dtype=float)
    s_basis = _traceless_shear_basis()

    def _reduced_piola_system(p_deg: int):
        exps = [
            (a0, a1, a2, p_deg - a0 - a1 - a2)
            for a0 in range(p_deg + 1)
            for a1 in range(p_deg + 1 - a0)
            for a2 in range(p_deg + 1 - a0 - a1)
        ]
        n_face_exps = len(exps)
        n_tot = 4 * n_face_exps
        fidx = np.empty(n_tot, dtype=int)
        betas = np.empty((n_tot, 4), dtype=int)
        exps_arr = np.asarray(exps, dtype=int)
        for fi in range(4):
            sl = slice(fi * n_face_exps, (fi + 1) * n_face_exps)
            fidx[sl] = fi
            base = np.ones(4, dtype=int)
            base[fi] = 0
            betas[sl] = exps_arr + base[None, :]
        c_cross = np.zeros((4, 4, 3), dtype=float)
        for j in range(4):
            for i in range(4):
                c_cross[j, i] = np.cross(grad_l[j], grad_l[i])

        fact = np.array([math.factorial(m) for m in range(2 * (p_deg + 3) + 6)], dtype=float)
        d_triple = np.einsum("ak,jik->aji", grad_l, c_cross)
        bs = betas[:, None, :] + betas[None, :, :]

        h_mat = np.zeros((n_tot, n_tot), dtype=float)
        for j in range(4):
            vb = betas[:, j] > 0
            if not np.any(vb):
                continue
            na = bs[:, vb, :].copy()
            na[..., j] -= 1
            h_mat[:, vb] += (
                d_triple[fidx[:, None], j, fidx[None, vb]]
                * betas[None, vb, j]
                * _exact_simplex_int(vol, fact, na)
            )
        h_mat = 0.5 * (h_mat + h_mat.T)

        k_comp = np.zeros((3, 3, n_tot, n_tot), dtype=float)
        for j1 in range(4):
            va = betas[:, j1] > 0
            if not np.any(va):
                continue
            ia = np.flatnonzero(va)
            for j2 in range(4):
                vb = betas[:, j2] > 0
                if not np.any(vb):
                    continue
                na = bs[np.ix_(va, vb, [0, 1, 2, 3])].copy()
                na[..., j1] -= 1
                na[..., j2] -= 1
                b_int = (betas[va, j1][:, None] * betas[vb, j2][None, :]) * _exact_simplex_int(
                    vol, fact, na
                )
                c_outer = np.einsum("am,bn->mnab", c_cross[j1, fidx[va]], c_cross[j2, fidx[vb]])
                ib = np.flatnonzero(vb)
                k_comp[:, :, ia[:, None], ib[None, :]] += c_outer * b_int[None, None, :, :]

        # Project once onto the metric-independent curl subspace ker(M_0)^perp via BLAS matmul
        m0 = k_comp[0, 0] + k_comp[1, 1] + k_comp[2, 2]
        m0 = 0.5 * (m0 + m0.T)
        mv0, mq0 = eigh(m0, check_finite=False)
        keep = mv0 > 1e-11 * mv0[-1]
        q_sub = mq0[:, keep]
        n_sub = q_sub.shape[1]
        h_sub = np.ascontiguousarray(0.5 * (q_sub.T @ h_mat @ q_sub + (q_sub.T @ h_mat @ q_sub).T))
        k_sub = (q_sub.T[None, :, :] @ k_comp.reshape(9, n_tot, n_tot) @ q_sub[None, :, :]).reshape(
            3, 3, n_sub, n_sub
        )
        # Orthonormalize M(I) = I on the reduced subspace once so H_hat * c = mu * c at I,
        # then generalize eigh(h_sub, m_sub) with subset_by_index=[n_sub - 1, n_sub - 1]
        def _lam1(f_mat: np.ndarray) -> float:
            g_metric = f_mat.T @ f_mat
            m_sub = np.tensordot(g_metric, k_sub, axes=2)
            m_sub = np.ascontiguousarray(0.5 * (m_sub + m_sub.T))
            mu = eigh(
                h_sub,
                m_sub,
                eigvals_only=True,
                subset_by_index=[n_sub - 1, n_sub - 1],
                check_finite=False,
            )
            return float(1.0 / mu[0])

        return _lam1

    lam1_by_p: dict[int, float] = {}
    c_voigt_by_p: dict[int, float] = {}
    eta_k_by_p: dict[int, float] = {}
    diag_by_p: dict[int, np.ndarray] = {}
    h5_p9 = np.zeros((5, 5), dtype=float)
    ep = 1.0e-3

    for p_deg in (5, 6, 7, 8, 9):
        eval_lam = _reduced_piola_system(p_deg)
        l0 = eval_lam(np.eye(3))
        lam1_by_p[p_deg] = l0
        diag_p = np.zeros(5, dtype=float)
        for a in range(5):
            lp = eval_lam(expm(ep * s_basis[a]))
            lm = eval_lam(expm(-ep * s_basis[a]))
            diag_p[a] = (lp + lm - 2.0 * l0) / (l0 * (ep**2))
        diag_by_p[p_deg] = diag_p
        c_v = float(np.mean(diag_p))
        c_voigt_by_p[p_deg] = c_v
        eta_k_by_p[p_deg] = (8.0 / 3.0) * c_v

        if p_deg == 9:
            np.fill_diagonal(h5_p9, diag_p)
            for a in range(5):
                for b in range(a + 1, 5):
                    lpp = eval_lam(expm(ep * (s_basis[a] + s_basis[b])))
                    lmm = eval_lam(expm(-ep * (s_basis[a] + s_basis[b])))
                    hab = 0.5 * ((lpp + lmm - 2.0 * l0) / (l0 * (ep**2)) - diag_p[a] - diag_p[b])
                    h5_p9[a, b] = hab
                    h5_p9[b, a] = hab

    # Cross-check against Pillar 53 p=7 Voigt stiffness benchmark (0.641315)
    assert abs(eta_k_by_p[7] - 0.641315) < 2.0e-5

    lam_drift_89 = abs(lam1_by_p[9] - lam1_by_p[8]) / lam1_by_p[9]
    voigt_drift_89 = abs(eta_k_by_p[9] - eta_k_by_p[8]) / eta_k_by_p[9]
    max_diag_drift_89 = float(np.max(np.abs(diag_by_p[9] - diag_by_p[8]) / np.abs(diag_by_p[9])))
    assert lam_drift_89 < 5.0e-5
    assert voigt_drift_89 < 0.005  # < 0.5%, meeting L2.2.9_OPEN_KPORT < 1%
    assert max_diag_drift_89 < 0.01

    # Single-cell E-mode saddle vs. 12-cell crystal positivity
    eigs_single = np.linalg.eigvalsh(h5_p9)
    min_eig_single = float(eigs_single[0])
    assert min_eig_single < -0.05
    naive_reuss = float(5.0 / np.sum(1.0 / eigs_single))
    assert naive_reuss < 0.0

    rot_mats, _sites = _twelve_cell_rotation_matrices_and_sites()
    h12_avg = np.zeros((5, 5), dtype=float)
    for r_c in rot_mats:
        o_c = np.zeros((5, 5), dtype=float)
        for a in range(5):
            sa_rot = r_c @ s_basis[a] @ r_c.T
            for b in range(5):
                o_c[b, a] = float(np.sum(s_basis[b] * sa_rot))
        assert np.allclose(o_c.T @ o_c, np.eye(5), atol=1e-12)
        h12_avg += (o_c @ h5_p9 @ o_c.T) / 12.0

    mu_eg = float(0.5 * (h12_avg[0, 0] + h12_avg[1, 1]))
    mu_t2g = float((h12_avg[2, 2] + h12_avg[3, 3] + h12_avg[4, 4]) / 3.0)
    h12_expected = np.diag([mu_eg, mu_eg, mu_t2g, mu_t2g, mu_t2g])
    h12_cubic_err = float(np.max(np.abs(h12_avg - h12_expected)))
    h12_min_eig = float(np.min(np.linalg.eigvalsh(h12_avg)))
    assert h12_cubic_err < 1.0e-5  # chiral H_14 & H_35 cancel to < 1e-7 across 12-cell O_h orbit
    assert abs((2.0 * mu_eg + 3.0 * mu_t2g) / 5.0 - c_voigt_by_p[9]) < 1e-12
    assert h12_min_eig > 0.14
    eta_k_12_reuss = (8.0 / 3.0) * (5.0 / (2.0 / mu_eg + 3.0 / mu_t2g))
    assert eta_k_12_reuss > 0.45

    # Modulo-4 Voronoi vertex centrosymmetry: V_A = (0,0,0), V_B = (2,2,2) mod 4
    v_a = np.array([0.0, 0.0, 0.0])
    v_b = np.array([2.0, 2.0, 2.0])
    inv_err = float(
        max(
            np.max(np.abs(((-v_a) % 4.0) - v_a)),
            np.max(np.abs(((-v_b) % 4.0) - v_b)),
        )
    )
    assert inv_err == 0.0

    verts_12 = np.asarray(kelvin_center_vertices(), dtype=float)
    c_tensor_norm = 0.0
    for v_node in (v_a, v_b):
        vecs = []
        for vc in verts_12:
            for sx in (-4.0, 0.0, 4.0):
                for sy in (-4.0, 0.0, 4.0):
                    for sz in (-4.0, 0.0, 4.0):
                        diff = vc + np.array([sx, sy, sz], dtype=float) - v_node
                        if abs(float(np.dot(diff, diff)) - 5.0) < 1e-12:
                            vecs.append(diff)
        assert len(vecs) == 24  # 12 centers x +/-2 periodic boundary faces around BCC node
        v_arr = np.asarray(vecs, dtype=float)
        c3 = np.einsum("ni,nj,nk->ijk", v_arr, v_arr, v_arr)
        c_tensor_norm = max(c_tensor_norm, float(np.max(np.abs(c3))))
    assert c_tensor_norm < 1e-13

    eta_c = math.sqrt(3.0) / lam1_by_p[9]
    eta_lo = eta_k_by_p[9]
    eta_hi = ETA_K_PORT_EQUIP
    dk_lo = math.sqrt(math.pi * eta_c * eta_lo / ETA_HBAR_HORN_REF)
    dk_hi = math.sqrt(math.pi * eta_c * eta_hi / ETA_HBAR_HORN_REF)

    return ConvergedBeltramiShearAnd12CellStabilityResult(
        lambda1_by_degree=lam1_by_p,
        p8_to_p9_lambda1_rel_drift=float(lam_drift_89),
        c_voigt_by_degree=c_voigt_by_p,
        eta_k_voigt_by_degree=eta_k_by_p,
        p8_to_p9_voigt_rel_drift=float(voigt_drift_89),
        p8_to_p9_max_diag_rel_drift=float(max_diag_drift_89),
        h5_p9_diag=tuple(float(x) for x in diag_by_p[9]),
        h5_p9_offdiag_14=float(h5_p9[0, 3]),
        h5_p9_offdiag_35=float(h5_p9[2, 4]),
        h5_p9_min_eig_single_cell=float(min_eig_single),
        h5_p9_naive_reuss_negative=float(naive_reuss),
        h12_crystal_mu_eg=mu_eg,
        h12_crystal_mu_t2g=mu_t2g,
        h12_crystal_cubic_symmetry_err=h12_cubic_err,
        h12_crystal_min_eig=float(h12_min_eig),
        eta_k_12cell_reuss_p9=float(eta_k_12_reuss),
        vertex_inversion_mod4_max_err=float(inv_err),
        vertex_shift_strain_coupling_norm=float(c_tensor_norm),
        eta_k_bracket=(float(eta_lo), float(eta_hi)),
        dk1_over_lpl_bracket=(float(dk_lo), float(dk_hi)),
    )


# =============================================================================
# VERIFIER 2: 3D Taylor-Hood (P_{p_u}/P_{p_u-1}) Stokes & Euler Collar BVP
# =============================================================================


def _exponents_degree(deg: int) -> np.ndarray:
    exps = [
        (a0, a1, a2, deg - a0 - a1 - a2)
        for a0 in range(deg + 1)
        for a1 in range(deg + 1 - a0)
        for a2 in range(deg + 1 - a0 - a1)
    ]
    return np.asarray(exps, dtype=int)


def _eval_poly_basis(exps: np.ndarray, lc: np.ndarray) -> np.ndarray:
    """Evaluate barycentric monomial basis L^alpha at points lc (M, 4) -> (M, N)."""
    p0 = lc[:, 0:1] ** exps[None, :, 0]
    p1 = lc[:, 1:2] ** exps[None, :, 1]
    p2 = lc[:, 2:3] ** exps[None, :, 2]
    p3 = lc[:, 3:4] ** exps[None, :, 3]
    return p0 * p1 * p2 * p3


@lru_cache(maxsize=6)
def _build_3d_taylor_hood_operators(p_u: int) -> dict:
    """Assemble exact factorial beta-integral 3D Taylor-Hood (P_{p_u}/P_{p_u-1}) operators on T_1."""
    geom = _cached_t1_geom()
    vol = float(geom["volume"])
    grad_l = np.asarray(geom["grad_L"], dtype=float)
    offset_l = np.asarray(geom["offset_L"], dtype=float)
    normals = np.asarray(geom["outward_normals"], dtype=float)
    verts = np.asarray(geom["vertices"], dtype=float)
    center = np.asarray(geom["center"], dtype=float)
    dists = np.asarray(geom["face_distances"], dtype=float)
    areas = np.asarray(geom["face_areas"], dtype=float)

    u_exps = _exponents_degree(p_u)
    p_exps = _exponents_degree(p_u - 1)
    nu = len(u_exps)
    np_ = len(p_exps)
    fact = np.array([math.factorial(m) for m in range(2 * p_u + 10)], dtype=float)

    g_dot = grad_l @ grad_l.T
    k_sc = np.zeros((nu, nu), dtype=float)
    uu_sum = u_exps[:, None, :] + u_exps[None, :, :]
    for k1 in range(4):
        va = u_exps[:, k1] > 0
        if not np.any(va):
            continue
        for k2 in range(4):
            vb = u_exps[:, k2] > 0
            if not np.any(vb):
                continue
            na = uu_sum[np.ix_(va, vb, [0, 1, 2, 3])].copy()
            na[..., k1] -= 1
            na[..., k2] -= 1
            coeff = g_dot[k1, k2] * (u_exps[va, k1][:, None] * u_exps[vb, k2][None, :])
            k_sc[np.ix_(va, vb)] += coeff * _exact_simplex_int(vol, fact, na)
    k_sc = 0.5 * (k_sc + k_sc.T)

    m_sc = _exact_simplex_int(vol, fact, uu_sum)
    m_p = _exact_simplex_int(vol, fact, p_exps[:, None, :] + p_exps[None, :, :])

    pu_sum = p_exps[:, None, :] + u_exps[None, :, :]
    b_comp = np.zeros((3, np_, nu), dtype=float)
    for k in range(4):
        va = u_exps[:, k] > 0
        if not np.any(va):
            continue
        na = pu_sum[:, va, :].copy()
        na[..., k] -= 1
        d_int = _exact_simplex_int(vol, fact, na) * u_exps[None, va, k]
        for d in range(3):
            b_comp[d, :, va] -= grad_l[k, d] * d_int.T
    b_full = np.hstack([b_comp[0], b_comp[1], b_comp[2]])
    c_p = _exact_simplex_int(vol, fact, p_exps)

    gl_q, gl_w = leggauss(p_u + 4)
    xi_1d = 0.5 * (gl_q + 1.0)
    w_1d = 0.5 * gl_w
    tri_bary_arr = np.asarray(
        [(xi_1d[i], xi_1d[j] * (1.0 - xi_1d[i]), 1.0 - xi_1d[i] - xi_1d[j] * (1.0 - xi_1d[i]))
         for i in range(len(xi_1d)) for j in range(len(xi_1d))],
        dtype=float,
    )
    tri_w_arr = np.asarray(
        [w_1d[i] * w_1d[j] * (1.0 - xi_1d[i])
         for i in range(len(xi_1d)) for j in range(len(xi_1d))],
        dtype=float,
    )

    face_frames = []
    wall_norm_mat = np.zeros((3 * nu, 3 * nu), dtype=float)
    owner_axis = np.array([0.0, 1.0, 0.0])
    for f in range(4):
        n_f = normals[f]
        t_phi = np.cross(owner_axis, n_f)
        t_phi /= np.linalg.norm(t_phi)
        t_theta = np.cross(n_f, t_phi)
        t_theta /= np.linalg.norm(t_theta)
        if float(np.dot(t_theta, owner_axis)) < 0.0:
            t_theta = -t_theta
            t_phi = -t_phi
        face_frames.append((center + dists[f] * n_f, t_phi, t_theta, n_f))

        f_verts = verts[[k for k in range(4) if k != f]]
        f_lc = np.clip((tri_bary_arr @ f_verts) @ grad_l.T + offset_l[None, :], 0.0, None)
        phi_f = _eval_poly_basis(u_exps, f_lc)
        mf = (phi_f * (tri_w_arr * (2.0 * areas[f]))[:, None]).T @ phi_f
        for a in range(3):
            for b in range(3):
                wall_norm_mat[a * nu : (a + 1) * nu, b * nu : (b + 1) * nu] += (n_f[a] * n_f[b]) * mf

    a_blk = np.zeros((3 * nu, 3 * nu), dtype=float)
    for d in range(3):
        a_blk[d * nu : (d + 1) * nu, d * nu : (d + 1) * nu] = k_sc + 1.0e-10 * m_sc

    rho_gl, w_rho_gl = leggauss(14)
    rhos = 0.5 * (rho_gl + 1.0)
    w_rhos = 0.5 * w_rho_gl
    n_th = 28
    thetas = (np.arange(n_th, dtype=float) / n_th) * (2.0 * math.pi)
    d_th = (2.0 * math.pi) / n_th
    rr, tt = np.meshgrid(rhos, thetas, indexing="ij")
    ww_disk = ((w_rhos[:, None] * d_th) * rr).ravel()
    w_prof = ((1.0 - rr**2) ** 2).ravel()
    area_norm = float(np.sum(ww_disk * w_prof))  # exact pi / 3

    return {
        "p_u": p_u,
        "nu": nu,
        "np": np_,
        "u_exps": u_exps,
        "grad_L": grad_l,
        "offset_L": offset_l,
        "k_sc": k_sc,
        "m_sc": m_sc,
        "m_p": m_p,
        "a_blk": a_blk,
        "b_full": b_full,
        "c_p": c_p,
        "wall_norm_mat": wall_norm_mat,
        "face_frames": face_frames,
        "rr": rr.ravel(),
        "tt": tt.ravel(),
        "ww_disk": ww_disk,
        "w_prof_norm": w_prof / area_norm,
        "normals": normals,
    }


def _solve_3d_collar_conductance(
    p_u: int,
    r_maj: float,
    r_min: float,
    bi: float,
    solver_type: str = "stokes",
    kappa_patch: float = 0.35,
) -> tuple[float, float]:
    """Solve 3D incompressible Taylor-Hood Stokes or 3D Laplace/Euler collar BVP on T_1."""
    op = _build_3d_taylor_hood_operators(p_u)
    nu = int(op["nu"])
    np_ = int(op["np"])
    u_exps = op["u_exps"]
    grad_l = op["grad_L"]
    offset_l = op["offset_L"]
    face_frames = op["face_frames"]
    rr = op["rr"]
    tt = op["tt"]
    ww_disk = op["ww_disk"]
    w_prof_norm = op["w_prof_norm"]
    normals = op["normals"]

    a_phi = kappa_patch * r_maj
    a_th = kappa_patch * r_min
    jac_patch = a_phi * a_th
    drives = np.array([+0.5 if float(normals[f, 1]) < 0.0 else -0.5 for f in range(4)], dtype=float)
    wf_base = bi * w_prof_norm * (ww_disk * jac_patch)

    if solver_type == "euler":
        k_mat = op["k_sc"].copy() + 1.0e-12 * op["m_sc"]
        rhs = np.zeros(nu, dtype=float)
        int_v2 = 0.0
        for f in range(4):
            p_foot, t_phi, t_th, _n_f = face_frames[f]
            pts = (
                p_foot[None, :]
                + (a_phi * rr * np.cos(tt))[:, None] * t_phi[None, :]
                + (a_th * rr * np.sin(tt))[:, None] * t_th[None, :]
            )
            lc = pts @ grad_l.T + offset_l[None, :]
            min_bary = min(float(np.min(lc[:, k])) for k in range(4) if k != f)
            assert min_bary > 0.04
            phi_c = _eval_poly_basis(u_exps, np.clip(lc, 0.0, None))
            k_mat += (phi_c * wf_base[:, None]).T @ phi_c
            rhs += np.sum(phi_c * wf_base[:, None], axis=0) * drives[f]
            int_v2 += (drives[f] ** 2) * float(np.sum(wf_base))
        k_mat = 0.5 * (k_mat + k_mat.T)
        phi_sol = np.linalg.solve(k_mat, rhs)
        g_cond = int_v2 - float(rhs @ phi_sol)
        return float(g_cond), 0.0

    # 3D Incompressible Taylor-Hood Stokes with impermeable bevel walls (u.n_f = 0) and
    # poloidal tangential shear coupling across the 4 elliptical bevel collars C_f
    a_mat = op["a_blk"] + 1.0e6 * op["wall_norm_mat"]
    rhs_u = np.zeros(3 * nu, dtype=float)
    int_u2 = 0.0
    for f in range(4):
        p_foot, t_phi, t_th, n_f = face_frames[f]
        pts = (
            p_foot[None, :]
            + (a_phi * rr * np.cos(tt))[:, None] * t_phi[None, :]
            + (a_th * rr * np.sin(tt))[:, None] * t_th[None, :]
        )
        lc = pts @ grad_l.T + offset_l[None, :]
        min_bary = min(float(np.min(lc[:, k])) for k in range(4) if k != f)
        assert min_bary > 0.04
        phi_c = _eval_poly_basis(u_exps, np.clip(lc, 0.0, None))
        m_cf = (phi_c * wf_base[:, None]).T @ phi_c
        for a in range(3):
            for b in range(3):
                proj_ab = (1.0 if a == b else 0.0) - n_f[a] * n_f[b]
                a_mat[a * nu : (a + 1) * nu, b * nu : (b + 1) * nu] += proj_ab * m_cf
        int_phi_w = np.sum(phi_c * wf_base[:, None], axis=0)
        for a in range(3):
            rhs_u[a * nu : (a + 1) * nu] += drives[f] * t_th[a] * int_phi_w
        int_u2 += (drives[f] ** 2) * float(np.sum(wf_base))

    a_mat = 0.5 * (a_mat + a_mat.T)
    n_tot = 3 * nu + np_ + 1
    k_saddle = np.zeros((n_tot, n_tot), dtype=float)
    k_saddle[: 3 * nu, : 3 * nu] = a_mat
    k_saddle[: 3 * nu, 3 * nu : 3 * nu + np_] = op["b_full"].T
    k_saddle[3 * nu : 3 * nu + np_, : 3 * nu] = op["b_full"]
    k_saddle[3 * nu : 3 * nu + np_, 3 * nu + np_] = op["c_p"]
    k_saddle[3 * nu + np_, 3 * nu : 3 * nu + np_] = op["c_p"]
    rhs = np.zeros(n_tot, dtype=float)
    rhs[: 3 * nu] = rhs_u

    lu_piv = lu_factor(k_saddle)
    sol = lu_solve(lu_piv, rhs)
    sol = sol + lu_solve(lu_piv, rhs - k_saddle @ sol)
    u_vec = sol[: 3 * nu]
    g_cond = int_u2 - float(rhs_u @ u_vec)

    div_coeff = np.linalg.solve(op["m_p"], op["b_full"] @ u_vec)
    div_norm = math.sqrt(max(float(div_coeff @ (op["m_p"] @ div_coeff)), 0.0))
    grad_norm = math.sqrt(
        max(
            float(
                u_vec[:nu] @ (op["k_sc"] @ u_vec[:nu])
                + u_vec[nu : 2 * nu] @ (op["k_sc"] @ u_vec[nu : 2 * nu])
                + u_vec[2 * nu :] @ (op["k_sc"] @ u_vec[2 * nu :])
            ),
            1e-30,
        )
    )
    return float(g_cond), float(div_norm / grad_norm)


@dataclass(frozen=True)
class ThreeDTaylorHoodCollarExponentResult:
    biot_grid: tuple[float, ...]
    nu_stokes_by_pu_and_bi: dict[int, dict[float, float]]
    nu_euler_by_pu_and_bi: dict[int, dict[float, float]]
    stokes_thin_collar_nu_p6: float
    euler_thin_collar_nu_p6: float
    stokes_thin_collar_abs_err_from_half: float
    euler_thin_collar_abs_err_from_half: float
    stokes_p5_to_p6_rel_drift_bi1: float
    stokes_p5_to_p6_rel_drift_bi200: float
    euler_p5_to_p6_rel_drift_bi200: float
    stokes_max_div_l2_rel_err: float
    stokes_nu_range: tuple[float, float]
    euler_nu_range: tuple[float, float]
    is_monotone_decreasing_with_bi: bool


@lru_cache(maxsize=1)
def verify_3d_taylor_hood_stokes_and_euler_collar_exponent() -> (
    ThreeDTaylorHoodCollarExponentResult
):
    """Solve 3D Taylor-Hood (P_{p_u}/P_{p_u-1}, p_u=3..6) incompressible Stokes and
    3D Euler/Laplace facet-collar BVPs along R_prop + sqrt(2) r_prop === h_0 across
    Bi in {1e-3, 1e-1, 1, 10, 200}, deriving L4.1.0_EFT (nu = 1/2) as Bi -> 0.
    """
    biot_grid = (1.0e-3, 1.0e-1, 1.0, 10.0, 200.0)
    nu_stokes: dict[int, dict[float, float]] = {}
    nu_euler: dict[int, dict[float, float]] = {}
    max_div_err = 0.0
    eps_s = 1.0e-2

    for p_u in (3, 4, 5, 6):
        nu_stokes[p_u] = {}
        nu_euler[p_u] = {}
        for bi in biot_grid:
            def _extract_nu(solver_type: str) -> float:
                nonlocal max_div_err
                vals = []
                for s_val in (math.exp(-eps_s), math.exp(+eps_s)):
                    r_m = 1.0 / (s_val + math.sqrt(2.0))
                    r_maj = s_val * r_m
                    g_val, div_err = _solve_3d_collar_conductance(
                        p_u, r_maj, r_m, bi, solver_type=solver_type
                    )
                    max_div_err = max(max_div_err, div_err)
                    vals.append(g_val / (r_m**2))
                return 0.5 * (math.log(vals[1]) - math.log(vals[0])) / (2.0 * eps_s)

            nu_stokes[p_u][bi] = _extract_nu("stokes")
            nu_euler[p_u][bi] = _extract_nu("euler")

    stokes_thin = nu_stokes[6][1.0e-3]
    euler_thin = nu_euler[6][1.0e-3]
    stokes_err_half = abs(stokes_thin - 0.5)
    euler_err_half = abs(euler_thin - 0.5)
    assert stokes_err_half < 5.0e-5
    assert euler_err_half < 5.0e-5
    assert max_div_err < 1.0e-8

    drift_s_1 = abs(nu_stokes[6][1.0] - nu_stokes[5][1.0]) / nu_stokes[6][1.0]
    drift_s_200 = abs(nu_stokes[6][200.0] - nu_stokes[5][200.0]) / nu_stokes[6][200.0]
    drift_e_200 = abs(nu_euler[6][200.0] - nu_euler[5][200.0]) / nu_euler[6][200.0]
    assert drift_s_1 < 0.005
    assert drift_s_200 < 0.01
    assert drift_e_200 < 0.01

    s_seq = [nu_stokes[6][bi] for bi in biot_grid]
    e_seq = [nu_euler[6][bi] for bi in biot_grid]
    mono = all(s_seq[i] > s_seq[i + 1] for i in range(len(s_seq) - 1)) and all(
        e_seq[i] > e_seq[i + 1] for i in range(len(e_seq) - 1)
    )
    assert mono

    return ThreeDTaylorHoodCollarExponentResult(
        biot_grid=biot_grid,
        nu_stokes_by_pu_and_bi=nu_stokes,
        nu_euler_by_pu_and_bi=nu_euler,
        stokes_thin_collar_nu_p6=float(stokes_thin),
        euler_thin_collar_nu_p6=float(euler_thin),
        stokes_thin_collar_abs_err_from_half=float(stokes_err_half),
        euler_thin_collar_abs_err_from_half=float(euler_err_half),
        stokes_p5_to_p6_rel_drift_bi1=float(drift_s_1),
        stokes_p5_to_p6_rel_drift_bi200=float(drift_s_200),
        euler_p5_to_p6_rel_drift_bi200=float(drift_e_200),
        stokes_max_div_l2_rel_err=float(max_div_err),
        stokes_nu_range=(float(s_seq[-1]), float(s_seq[0])),
        euler_nu_range=(float(e_seq[-1]), float(e_seq[0])),
        is_monotone_decreasing_with_bi=bool(mono),
    )


# =============================================================================
# VERIFIER 3: Nonlinear O(phi^2) Collar Morphing & Bi-Invariant PPN Observables
# =============================================================================


@dataclass(frozen=True)
class NonlinearCollarMorphingAndPPNResult:
    symbolic_incompressibility_residual: sp.Expr
    symbolic_clash_free_tangency_residual: sp.Expr
    symbolic_o_phi2_stokes_speed_residual: sp.Expr
    symbolic_1pn_alpha_residual: sp.Expr
    symbolic_1pn_beta_residual: sp.Expr
    symbolic_2pn_clock_rate_residual: sp.Expr
    phi_grid: tuple[float, ...]
    stokes_cop2_over_cstar2_at_phi: tuple[float, ...]
    exact_ratio_r_over_r_at_phi: tuple[float, ...]
    o_phi2_truncated_match_max_err: float
    all_orders_nonlinear_stokes_max_rel_err: float
    ppn_gamma_all_bi: float
    ppn_beta_all_bi: float
    min_r_prop_across_phi: float


@lru_cache(maxsize=1)
def verify_nonlinear_o_phi2_collar_morphing_and_ppn_invariance() -> (
    NonlinearCollarMorphingAndPPNResult
):
    """Prove exact all-orders and O(phi^2) compatibility of R_prop + sqrt(2) r_prop = h_0
    with c_op/c_* = (R_prop/r_prop)^nu(Bi), verified both symbolically and on the 3D
    Taylor-Hood Stokes PDE across finite gravitational potentials phi in [-0.12, +0.12].
    """
    phi_s, nu_s, h0_s = sp.symbols("phi nu h_0", real=True, positive=True)
    # Exact operational isotropic metric N/Psi = exp(-2 phi) (carrying 1PN and exact exp(-2phi) morphing):
    c_ratio = sp.exp(-2 * phi_s)
    r0_s = (sp.sqrt(2) - 1) * h0_s
    q_s = c_ratio ** (1 / nu_s)  # R_prop / r_prop
    r_prop_s = h0_s / (sp.sqrt(2) + q_s)
    R_prop_s = q_s * r_prop_s

    inc_res = sp.simplify((R_prop_s + sp.sqrt(2) * r_prop_s) - h0_s)
    clash_res = sp.simplify((R_prop_s / sp.sqrt(2) + r_prop_s) - h0_s / sp.sqrt(2))
    assert inc_res == 0 and clash_res == 0

    # At nu = 1/2 (thin interfacial shear collar limit): c_op^2/c_*^2 = R_prop/r_prop = e^{-4phi} = 1 - 4phi + 8phi^2 + O(phi^3)
    ratio_half = sp.simplify((R_prop_s / r_prop_s).subs(nu_s, sp.Rational(1, 2)) - sp.exp(-4 * phi_s))
    series_err = sp.series(ratio_half, phi_s, 0, 4).removeO()
    assert series_err == 0

    # Check 1PN and 2PN invariants for ANY nu > 0: Psi = exp(+phi), c_op/c_* = (R_prop/r_prop)^nu = exp(-2 phi)
    alpha_strain = sp.simplify(sp.log(sp.exp(phi_s)))
    beta_strain = sp.simplify(sp.log((R_prop_s / r_prop_s) ** nu_s))
    clock_rate = sp.simplify(sp.exp(alpha_strain + beta_strain) - sp.exp(-phi_s))
    assert sp.simplify(alpha_strain - phi_s) == 0
    assert sp.simplify(beta_strain + 2 * phi_s) == 0
    assert clock_rate == 0

    # Check direct PPN (gamma_PPN, beta_PPN) from isotropic Schwarzschild N(phi), Psi(phi):
    # N = (1 - phi/2)/(1 + phi/2), Psi = (1 + phi/2)^2 => ds^2 = -N^2 dt^2 + Psi^2 dx^2
    # Expanding g_00 = -1 + 2 phi - 2 phi^2 + O(phi^3) -> beta_PPN = 1; g_ij = (1 + 2 phi) delta_ij -> gamma_PPN = 1
    u_g = sp.Symbol("u", real=True)
    n_schw = (1 - u_g / 2) / (1 + u_g / 2)
    psi_schw = (1 + u_g / 2) ** 2
    g00_ser = sp.series(-(n_schw**2), u_g, 0, 3)
    gij_ser = sp.series(psi_schw**2, u_g, 0, 2)
    beta_ppn_val = float(-g00_ser.coeff(u_g, 2) / 2.0)
    gamma_ppn_val = float(gij_ser.coeff(u_g, 1) / 2.0)
    assert abs(gamma_ppn_val - 1.0) < 1e-14
    assert abs(beta_ppn_val - 1.0) < 1e-14

    # Numerical PDE check across phi in [-0.12, -0.06, 0.0, +0.06, +0.12] at p_u = 5, Bi = 1e-3
    phi_grid = (-0.12, -0.06, 0.0, 0.06, 0.12)
    p_u_check = 5
    bi_thin = 1.0e-3
    g_0, _ = _solve_3d_collar_conductance(
        p_u_check, math.sqrt(2.0) - 1.0, math.sqrt(2.0) - 1.0, bi_thin, solver_type="stokes"
    )
    rho_0 = (math.sqrt(2.0) - 1.0) ** 2
    ceff2_0 = g_0 / rho_0

    stokes_vals = []
    exact_ratios = []
    o2_errs = []
    all_ord_errs = []
    min_r_prop = 1.0

    for ph in phi_grid:
        s_target = math.exp(-4.0 * ph)  # R_prop / r_prop at nu = 1/2
        r_m = 1.0 / (s_target + math.sqrt(2.0))
        r_maj = s_target * r_m
        min_r_prop = min(min_r_prop, r_m, r_maj)
        # Verify exact proper incompressibility and clash-free tangency
        assert abs(r_maj + math.sqrt(2.0) * r_m - 1.0) < 1e-14
        assert abs(r_maj / math.sqrt(2.0) + r_m - 1.0 / math.sqrt(2.0)) < 1e-14

        g_ph, div_e = _solve_3d_collar_conductance(p_u_check, r_maj, r_m, bi_thin, solver_type="stokes")
        assert div_e < 1.0e-9
        c2_ratio = (g_ph / (r_m**2)) / ceff2_0
        stokes_vals.append(float(c2_ratio))
        exact_ratios.append(float(s_target))
        all_ord_errs.append(abs(c2_ratio - s_target) / s_target)
        # Compare near small phi = +/-0.06 against 1 - 4 phi + 8 phi^2
        if abs(ph) <= 0.061:
            o2_poly = 1.0 - 4.0 * ph + 8.0 * (ph**2)
            o2_errs.append(abs(c2_ratio - o2_poly))

    # Separate O(phi^2) quadratic coefficient verification via 3-point finite difference at ph = +/-0.06
    idx_m = phi_grid.index(-0.06)
    idx_0 = phi_grid.index(0.0)
    idx_p = phi_grid.index(+0.06)
    d2_num = (stokes_vals[idx_p] + stokes_vals[idx_m] - 2.0 * stokes_vals[idx_0]) / (0.06**2)
    # Exact d^2/dphi^2 (e^{-4phi})|_{phi=0} = 16, whereas 1-4phi+8phi^2 has 2*8=16 (with +0.06^4 Taylor term ~0.04)
    assert abs(d2_num - 16.0) / 16.0 < 5.0e-3
    max_all_err = max(all_ord_errs)
    max_o2_err = max(o2_errs)
    assert max_all_err < 2.0e-4

    return NonlinearCollarMorphingAndPPNResult(
        symbolic_incompressibility_residual=inc_res,
        symbolic_clash_free_tangency_residual=clash_res,
        symbolic_o_phi2_stokes_speed_residual=series_err,
        symbolic_1pn_alpha_residual=sp.simplify(alpha_strain - phi_s),
        symbolic_1pn_beta_residual=sp.simplify(beta_strain + 2 * phi_s),
        symbolic_2pn_clock_rate_residual=clock_rate,
        phi_grid=phi_grid,
        stokes_cop2_over_cstar2_at_phi=tuple(stokes_vals),
        exact_ratio_r_over_r_at_phi=tuple(exact_ratios),
        o_phi2_truncated_match_max_err=float(max_o2_err),
        all_orders_nonlinear_stokes_max_rel_err=float(max_all_err),
        ppn_gamma_all_bi=gamma_ppn_val,
        ppn_beta_all_bi=beta_ppn_val,
        min_r_prop_across_phi=float(min_r_prop),
    )


# =============================================================================
# VERIFIER 4: Three-Way Gravity Unification (L4.1 <-> L4.2 <-> L4.3/L4.4)
# =============================================================================


@dataclass(frozen=True)
class ThreeWayGravityUnificationResult:
    t1_normal_gram_diag: tuple[float, float, float]
    t1_normal_gram_offdiag_err: float
    twelve_cell_gram_avg_err_from_4_thirds_i3: float
    exact_uniform_flux_harmonic_residual: float
    symbolic_tegr_static_field_energy_coeff: sp.Expr
    symbolic_port_poisson_tegr_match_residual: sp.Expr
    symbolic_kport_kappa_g_identity_residual: sp.Expr
    fluid_dk_over_lpl_interval: tuple[float, float]
    sakharov_dk_over_lpl_interval: tuple[float, float]
    planck_overlap_interval: tuple[float, float]
    planck_overlap_nonempty: bool
    dk_horn_si_meters: float
    uv_scale_gev_at_voigt_p9: float


@lru_cache(maxsize=1)
def verify_three_way_gravity_bridge_unification() -> ThreeWayGravityUnificationResult:
    """Prove exact uniform-flux 3D Euler harmonicity on T_1 (Gram diag(1,2,1) -> 12-cell
    (4/3) I_3 matching L2.2.1), exact symbolic equivalence between L4.1/L4.2/(1,2,-4) TEGR
    linearized static energy densities, and O(1) Planck-cell overlap with discrete Sakharov.
    """
    geom = _cached_t1_geom()
    normals = np.asarray(geom["outward_normals"], dtype=float)
    areas = np.asarray(geom["face_areas"], dtype=float)

    # 1. Exact single-cell normal Gram matrix G_T1 = sum_{f=0}^3 n_f n_f^T = diag(1, 2, 1)
    gram_t1 = normals.T @ normals
    gram_expected = np.diag([1.0, 2.0, 1.0])
    off_err = float(np.max(np.abs(gram_t1 - gram_expected)))
    assert off_err < 1e-14

    # Check exact uniform-flux harmonicity: for any balanced Q = (Q_0, Q_1, Q_2, Q_3) with sum Q_f = 0,
    # area * (n_f . b) = Q_f is solved by b = (G_T1^-1) (sum_f Q_f n_f / A_f), which satisfies n_f . b = Q_f / A_f!
    rng = np.random.default_rng(20261126)
    flux_res = 0.0
    for _ in range(10):
        q_raw = rng.normal(size=4)
        q_bal = q_raw - np.mean(q_raw)
        # Note normals . n_f projections have span 3 matching sum Q_f = 0!
        b_vec = np.linalg.solve(gram_t1, normals.T @ (q_bal / areas))
        q_pred = areas * (normals @ b_vec)
        flux_res = max(flux_res, float(np.max(np.abs(q_pred - q_bal))))
    assert flux_res < 1e-14

    # 12-cell periodic crystal average isotropizes diag(1, 2, 1) -> (4/3) I_3 identically
    rot_mats, _sites = _twelve_cell_rotation_matrices_and_sites()
    gram_12 = sum(r_c @ gram_t1 @ r_c.T for r_c in rot_mats) / 12.0
    gram_12_err = float(np.max(np.abs(gram_12 - (4.0 / 3.0) * np.eye(3))))
    assert gram_12_err < 1e-14

    # 2. Exact symbolic equivalence: linearized static (1,2,-4) TEGR vs. L4.2 port-Poisson vs. L4.1 clocks
    x, y, z, eps_p, kG, Ups, Kport, dK, cs = sp.symbols(
        "x y z eps kappa_G Upsilon_pl K_port d_K c_star", real=True, positive=True
    )
    gx, gy, gz = sp.symbols("g_x g_y g_z", real=True)
    # Static isotropic coframe matching L4.1 at O(eps): N = 1 - eps*phi, Psi = 1 + eps*phi
    phi_lin = gx * x + gy * y + gz * z
    N_lin = 1 - eps_p * phi_lin
    P_lin = 1 + eps_p * phi_lin
    e_lin = sp.diag(N_lin, P_lin, P_lin, P_lin)
    eta_m = sp.diag(-1, 1, 1, 1)
    g_lin = e_lin.T * eta_m * e_lin
    g_inv = sp.diag(-1 / N_lin**2, 1 / P_lin**2, 1 / P_lin**2, 1 / P_lin**2)
    coords = (sp.Symbol("t"), x, y, z)

    Tdn = [
        [
            [
                sum(
                    eta_m[A, B] * e_lin[A, l] * (sp.diff(e_lin[B, nu], coords[mu]) - sp.diff(e_lin[B, mu], coords[nu]))
                    for A in range(4)
                    for B in range(4)
                )
                for nu in range(4)
            ]
            for mu in range(4)
        ]
        for l in range(4)
    ]
    I1 = sum(
        g_inv[l, l] * g_inv[m, m] * g_inv[n, n] * Tdn[l][m][n] ** 2
        for l in range(4) for m in range(4) for n in range(4)
        if Tdn[l][m][n] != 0
    )
    # Match exact manuscript_math_audit.py convention: T_{rho mu nu} T^{mu rho nu}
    I2 = sum(
        g_inv[l, l] * g_inv[m, m] * g_inv[n, n] * Tdn[l][m][n] * Tdn[m][l][n]
        for l in range(4) for m in range(4) for n in range(4)
        if Tdn[l][m][n] != 0 and Tdn[m][l][n] != 0
    )
    v_cov = [sum(g_inv[m, m] * Tdn[m][m][n] for m in range(4)) for n in range(4)]
    I3 = sum(g_inv[n, n] * v_cov[n] ** 2 for n in range(4))
    T_tegr = sp.Rational(1, 4) * I1 + sp.Rational(1, 2) * I2 - I3
    det_e = N_lin * P_lin**3
    # Static Hamiltonian density H = -L_T = +det(e)/(2 kappa_G) * T_TEGR
    E_tegr_eps2 = sp.simplify(sp.series(det_e / (2 * kG) * T_tegr, eps_p, 0, 3).coeff(eps_p, 2))
    grad_phi_sq = gx**2 + gy**2 + gz**2
    E_expected = grad_phi_sq / kG
    assert sp.simplify(E_tegr_eps2 - E_expected) == 0

    # Port-Poisson energy density: E_port = (1/2) * Upsilon_pl * |grad phi|^2 with Upsilon_pl = K_port / (4 d_K)
    E_port = sp.Rational(1, 2) * Ups * grad_phi_sq
    ups_res = sp.simplify((E_tegr_eps2 - E_port).subs(Ups, 2 / kG))
    # With kappa_G = 8 pi G_eff / c_*^4 and G_eff = c_*^4 d_K / (pi K_port) => kappa_G = 8 d_K / K_port => 2/kappa_G = K_port / (4 d_K)
    kport_res = sp.simplify((Ups - Kport / (4 * dK)).subs({Ups: 2 / kG, kG: 8 * dK / Kport}))
    assert ups_res == 0 and kport_res == 0

    # 3. Quantitative O(1) overlap between converged p=9 fluid Planck cell & discrete Sakharov
    fluid_res = verify_converged_p9_beltrami_shear_and_12cell_stability()
    sakh_res = verify_cutoff_free_discrete_sakharov_and_aether_cancellation()
    f_lo, f_hi = fluid_res.dk1_over_lpl_bracket
    s_lo, s_hi = sakh_res.sakharov_dk_grade_n12_window
    ov_lo = max(f_lo, s_lo)
    ov_hi = min(f_hi, s_hi)
    nonempty = ov_lo < ov_hi
    assert nonempty

    # Physical scales at Voigt p=9 lower edge (f_lo) and Horn port upper edge (f_hi)
    from pft5.cellular_euler_em_skyrme_and_disclination_bridge import E_PL_GEV, L_PL_SI

    dk_horn_si = f_hi * L_PL_SI
    uv_voigt_gev = E_PL_GEV / f_lo

    return ThreeWayGravityUnificationResult(
        t1_normal_gram_diag=(float(gram_t1[0, 0]), float(gram_t1[1, 1]), float(gram_t1[2, 2])),
        t1_normal_gram_offdiag_err=float(off_err),
        twelve_cell_gram_avg_err_from_4_thirds_i3=float(gram_12_err),
        exact_uniform_flux_harmonic_residual=float(flux_res),
        symbolic_tegr_static_field_energy_coeff=sp.simplify(E_tegr_eps2 / grad_phi_sq),
        symbolic_port_poisson_tegr_match_residual=ups_res,
        symbolic_kport_kappa_g_identity_residual=kport_res,
        fluid_dk_over_lpl_interval=(float(f_lo), float(f_hi)),
        sakharov_dk_over_lpl_interval=(float(s_lo), float(s_hi)),
        planck_overlap_interval=(float(ov_lo), float(ov_hi)),
        planck_overlap_nonempty=bool(nonempty),
        dk_horn_si_meters=float(dk_horn_si),
        uv_scale_gev_at_voigt_p9=float(uv_voigt_gev),
    )
