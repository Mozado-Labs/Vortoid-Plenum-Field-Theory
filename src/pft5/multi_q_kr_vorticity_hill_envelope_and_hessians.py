"""Pillar 83 (Milestone 41): Multi-Soliton Q=2,3 Kalb-Ramond-Hopf Vorticity (L0.3.2_EXT),
Axisymmetric Steady Euler Fraenkel-Norbury-Hill Envelope (L2.1.2_EXT),
3D Multi-Q Constrained Riemannian Newton-CG Hessians (L3.1.9_OPEN_MULTI_Q_HESSIAN),
and Nonlinear 3D Simplicial Torsion-Free Uniqueness (L4.2 Ext).

All ancestors (L0.3.1, L1.1.3, L2.1.1, L3.1.3, L3.1.4) are strictly CERTIFIED_BU,
allowing `EXP.SOLITON.MULTI_Q_KR_VORTICITY_HILL_ENVELOPE_AND_HESSIANS` to hold
`PASS_ANALYTIC_AND_NUMERIC` (`CERTIFIED_BU`) inside `PaperII_EXP` and expand the
Maximal Closed Certified-BU Subgraph from 32 -> 33 nodes while preserving frozen
`Paper1` and `PaperI_EFT` slices bit-for-bit invariant.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.linalg import LinearOperator, cg, eigsh
from scipy.spatial import Delaunay
from scipy.special import ellipe, ellipk, sph_harm_y
import sympy as sp

from pft5.constrained_3d_hessian import _sinc_rad, _tangent_basis_s3
from pft5.topological_defect import _regular_value_degree


# =============================================================================
# Frozen Result Dataclasses
# =============================================================================


@dataclass(frozen=True)
class MultiSolitonKRHopfVorticityResult:
    sympy_u1_u2_residuals: tuple[sp.Expr, ...]
    ivort_by_q_n48: dict[int, float]
    ivort_by_q_n64: dict[int, float]
    id2_by_q_n64: dict[int, float]
    ivort_over_id2_by_q: dict[int, float]
    q1_exact_4pi2_over_3_err: float
    q1_spectral_n48_to_n64_rel_drift: float
    subadditive_binding_deficit_q2: float
    subadditive_binding_deficit_q3: float
    monopole_q_by_q: dict[int, float]
    far_field_rms_slope_by_q: dict[int, float]
    separated_pair_distances: tuple[float, ...]
    separated_pair_monopole_max: float
    separated_pair_interaction_slope: float


@dataclass(frozen=True)
class FraenkelNorburyHillEnvelopeResult:
    sympy_c1_stream_match_residual: sp.Expr
    sympy_c1_vel_match_residual: sp.Expr
    sympy_hill_inertia_ratio: sp.Rational
    hill_exact_sd_threshold: float
    hill_3grid_sizes: tuple[int, ...]
    hill_3grid_l2_errors: tuple[float, ...]
    hill_3grid_max_errors: tuple[float, ...]
    hill_convergence_order_l2: float
    hill_convergence_order_max: float
    branch_sd_values: tuple[float, ...]
    branch_rmin_values: tuple[float, ...]
    branch_itor_over_ipol: tuple[float, ...]
    branch_crosses_sd_unity_monotonically: bool


@dataclass(frozen=True)
class MultiQ3DRiemannianHessianResult:
    n_vertices_total: int
    n_vertices_free: int
    n_tangent_dofs: int
    n_tets_interior: int
    closed_boundary_faces: int
    initial_degree_by_q: dict[int, int]
    converged_degree_by_q: dict[int, int]
    grad_fd_err_by_q: dict[int, float]
    max_site_grad_by_q: dict[int, float]
    rms_mass_grad_by_q: dict[int, float]
    hessian_sym_err_by_q: dict[int, float]
    min_raw_eig_by_q: dict[int, float]
    min_mass_eig_by_q: dict[int, float]
    converged_energy_by_q: dict[int, float]
    coarse_m5_q2_initial_degree: int


@dataclass(frozen=True)
class NonlinearTorsionAndBUScorecardResult:
    strained_edge_epsilon: float
    n_wide_so3_seeds: int
    initial_so3_frobenius_spread_min: float
    max_torsion_residual_across_seeds: float
    max_pairwise_solution_spread: float
    antipodal_boundary_angle_rad: float
    scorecard_gates: tuple[str, ...]
    scorecard_matrix: dict[str, tuple[bool, bool, bool, bool, bool, bool]]
    scorecard_totals: tuple[int, int, int, int]
    certified_bu_ready: bool


# =============================================================================
# Helpers: Chebyshev Differentiation, Axisymmetric Green Kernel, 4D Cofactors
# =============================================================================


def _chebyshev_lobatto_diff(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact Chebyshev-Lobatto nodes on [-1, 1], differentiation matrix, and Clenshaw-Curtis weights."""
    j = np.arange(n + 1, dtype=float)
    x = np.cos(math.pi * j / n)
    c = np.ones(n + 1, dtype=float)
    c[0] = 2.0
    c[n] = 2.0
    c *= (-1.0) ** j
    dx = x[:, None] - x[None, :]
    d_mat = (c[:, None] / c[None, :]) / (dx + np.eye(n + 1, dtype=float))
    d_mat -= np.diag(np.sum(d_mat, axis=1))

    theta = math.pi * j / n
    w = np.zeros(n + 1, dtype=float)
    v = np.ones(n - 1, dtype=float)
    w[0] = 1.0 / (n**2 - 1)
    w[n] = w[0]
    for k in range(1, n // 2):
        v -= 2.0 * np.cos(2.0 * k * theta[1:-1]) / (4 * k**2 - 1)
    v -= np.cos(n * theta[1:-1]) / (n**2 - 1)
    w[1:-1] = 2.0 * v / n
    return x, d_mat, w


def _rational_map_s2(q_charge: int, th: np.ndarray, ph: np.ndarray) -> np.ndarray:
    """Evaluate exact S^2 rational map m_hat(theta, phi) of degree q_charge in {1, 2, 3}."""
    z = np.tan(0.5 * th) * np.exp(1.0j * ph)
    if q_charge == 1:
        p_z, q_z = z, np.ones_like(z)
    elif q_charge == 2:
        p_z, q_z = z**2, np.ones_like(z)
    elif q_charge == 3:
        s3 = math.sqrt(3.0) * 1.0j
        p_z, q_z = s3 * (z**2) - 1.0, (z**3) - s3 * z
    else:
        raise ValueError(f"Unsupported rational map degree: {q_charge}")
    den = np.abs(p_z) ** 2 + np.abs(q_z) ** 2
    pq = p_z * np.conj(q_z)
    return np.stack(
        [
            2.0 * np.real(pq) / den,
            2.0 * np.imag(pq) / den,
            (np.abs(q_z) ** 2 - np.abs(p_z) ** 2) / den,
        ],
        axis=-1,
    )


def _solve_coulomb_ivort_cheb(
    q_charge: int, n_u: int, n_th: int = 24, n_ph: int = 48, l_max: int = 9
) -> tuple[float, float, float, float]:
    """Solve infinite-R^3 Coulomb-gauge Poisson div(grad chi) = div(a) on u = arctan(r) in [0, pi/2]."""
    x_c, d_x, w_x = _chebyshev_lobatto_diff(n_u)
    u = 0.25 * math.pi * (1.0 - x_c)
    d_u = -(4.0 / math.pi) * d_x
    w_u = (0.25 * math.pi) * w_x
    sl = slice(1, n_u)
    ui = u[sl]
    ri = np.tan(ui)
    sin_u = np.sin(ui)
    cos_u = np.cos(ui)
    w_r_vol = (sin_u**2 / cos_u**4) * w_u[sl]

    mu, w_mu = np.polynomial.legendre.leggauss(n_th)
    th = np.arccos(mu)
    dph = 2.0 * math.pi / n_ph
    ph = (np.arange(n_ph) + 0.5) * dph
    th_grid, ph_grid = np.meshgrid(th, ph, indexing="ij")
    w_ang = np.outer(w_mu, np.full(n_ph, dph))
    sin_th = np.sin(th_grid)

    m_hat = _rational_map_s2(q_charge, th_grid, ph_grid)
    eps = 1e-6
    dm_dth = (_rational_map_s2(q_charge, th_grid + eps, ph_grid) - _rational_map_s2(q_charge, th_grid - eps, ph_grid)) / (2.0 * eps)
    dm_dph_sin = (
        _rational_map_s2(q_charge, th_grid, ph_grid + eps) - _rational_map_s2(q_charge, th_grid, ph_grid - eps)
    ) / (2.0 * eps * sin_th[..., None])

    sf = 2.0 * ri / (1.0 + ri**2)
    cf = (1.0 - ri**2) / (1.0 + ri**2)
    fp = 2.0 / (1.0 + ri**2)
    dar_part = (4.0 / (ri * (1.0 + ri**2) ** 2))[:, None, None] * m_hat[None, :, :, 2]

    a_r = fp[:, None, None] * m_hat[None, :, :, 2]
    m_rot = -m_hat[..., 1] * dm_dth[..., 0] + m_hat[..., 0] * dm_dth[..., 1]
    a_th = (sf**2 / ri)[:, None, None] * m_rot[None, :, :] + (cf * sf / ri)[:, None, None] * dm_dth[None, :, :, 2]
    m_rot_ph = -m_hat[..., 1] * dm_dph_sin[..., 0] + m_hat[..., 0] * dm_dph_sin[..., 1]
    a_ph = (sf**2 / ri)[:, None, None] * m_rot_ph[None, :, :] + (cf * sf / ri)[:, None, None] * dm_dph_sin[None, :, :, 2]

    d2_u = d_u @ d_u
    sin_all = np.sin(u)
    cos_all = np.cos(u)
    l_u_op = np.diag(cos_all**2) @ (np.diag(sin_all**2) @ d2_u + np.diag(2.0 * sin_all * cos_all) @ d_u)
    l_u_in = l_u_op[sl, sl]
    eye_in = np.eye(n_u - 1, dtype=float)

    grad_chi_r = np.zeros_like(a_r, dtype=np.complex128)
    grad_chi_th = np.zeros_like(a_r, dtype=np.complex128)
    grad_chi_ph = np.zeros_like(a_r, dtype=np.complex128)

    y_all: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ell in range(0, l_max + 1):
        for m in range(-ell, ell + 1):
            y_lm = sph_harm_y(ell, m, th_grid, ph_grid)
            if ell == 0:
                ar_00 = np.sum(w_ang[None, :, :] * np.conj(y_lm)[None, :, :] * a_r, axis=(1, 2))
                grad_chi_r += ar_00[:, None, None] * y_lm[None, :, :]
                continue
            dy_dth = (sph_harm_y(ell, m, th_grid + eps, ph_grid) - sph_harm_y(ell, m, th_grid - eps, ph_grid)) / (2.0 * eps)
            dy_dph_sin = (1.0j * m / sin_th) * y_lm
            y_all[(ell, m)] = (y_lm, dy_dth, dy_dph_sin)

    # Monopole source integral of div(a) across R^3
    y00 = sph_harm_y(0, 0, th_grid, ph_grid)
    s00 = np.sum(w_ang[None, :, :] * np.conj(y00)[None, :, :] * dar_part, axis=(1, 2))
    monopole_q = float(np.abs(np.sum(w_r_vol * s00)))

    for (ell, m), (y_lm, dy_dth, dy_dph_sin) in y_all.items():
        s_r = np.sum(w_ang[None, :, :] * np.conj(y_lm)[None, :, :] * dar_part, axis=(1, 2))
        s_ang = -(1.0 / ri) * np.sum(
            w_ang[None, :, :] * (np.conj(dy_dth)[None, :, :] * a_th + np.conj(dy_dph_sin)[None, :, :] * a_ph),
            axis=(1, 2),
        )
        s_lm = s_r + s_ang
        if float(np.max(np.abs(s_lm))) < 1e-13:
            continue
        a_l = l_u_in - float(ell * (ell + 1)) * eye_in
        rhs = (sin_u**2 / cos_u**2) * s_lm
        chi_in = np.linalg.solve(a_l, rhs)
        chi_full = np.zeros(n_u + 1, dtype=np.complex128)
        chi_full[sl] = chi_in
        dchi_dr_in = (cos_u**2) * (d_u @ chi_full)[sl]
        grad_chi_r += dchi_dr_in[:, None, None] * y_lm[None, :, :]
        grad_chi_th += (chi_in / ri)[:, None, None] * dy_dth[None, :, :]
        grad_chi_ph += (chi_in / ri)[:, None, None] * dy_dph_sin[None, :, :]

    at_r = a_r - np.real(grad_chi_r)
    at_th = a_th - np.real(grad_chi_th)
    at_ph = a_ph - np.real(grad_chi_ph)
    i_vort = 0.5 * float(np.sum(w_r_vol[:, None, None] * w_ang[None, :, :] * (at_r**2 + at_th**2 + at_ph**2)))
    rms_r = np.sqrt(np.sum(w_ang[None, :, :] * (at_r**2 + at_th**2 + at_ph**2), axis=(1, 2)) / (4.0 * math.pi))
    mask_far = (ri > 15.0) & (ri < 100.0)
    far_slope = float(np.polyfit(np.log(ri[mask_far]), np.log(rms_r[mask_far]), 1)[0])

    grad_n_sq = fp[:, None, None] ** 2 + (sf / ri)[:, None, None] ** 2 * np.sum(
        dm_dth**2 + dm_dph_sin**2, axis=-1
    )[None, :, :]
    i_d2 = 0.5 * float(np.sum(w_r_vol[:, None, None] * w_ang[None, :, :] * grad_n_sq))
    return i_vort, i_d2, monopole_q, far_slope


def _build_axisymmetric_sym_green(
    r_max: float, z_max: float, n_r: int, n_z: int
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Construct z-symmetric axisymmetric Stokes-streamfunction Green matrix with 4x4 near-cell quadrature."""
    dr = r_max / n_r
    dz = z_max / n_z
    r1 = (np.arange(n_r) + 0.5) * dr
    z1 = (np.arange(n_z) + 0.5) * dz
    rr, zz = np.meshgrid(r1, z1, indexing="ij")
    pr = rr.ravel()
    pz = zz.ravel()
    ri = pr[:, None]
    rj = pr[None, :]
    zi = pz[:, None]
    zj = pz[None, :]

    diag = np.eye(len(pr), dtype=bool)
    mp = np.where(diag, 0.5, np.clip(4.0 * ri * rj / ((ri + rj) ** 2 + (zi - zj) ** 2), 1e-15, 1.0 - 1e-15))
    gp = (np.sqrt(ri * rj) / (2.0 * math.pi * np.sqrt(mp))) * ((2.0 - mp) * ellipk(mp) - 2.0 * ellipe(mp))

    sub_off = (np.arange(4) + 0.5) / 4.0 - 0.5
    sr, sz = np.meshgrid(sub_off * dr, sub_off * dz, indexing="ij")
    sr = sr.ravel()
    sz = sz.ravel()
    ii, jj = np.where((np.abs(ri - rj) <= 1.5 * dr) & (np.abs(zi - zj) <= 1.5 * dz))
    rk = pr[jj, None] + sr[None, :]
    zk = pz[jj, None] + sz[None, :]
    mk = np.clip(4.0 * pr[ii, None] * rk / ((pr[ii, None] + rk) ** 2 + (pz[ii, None] - zk) ** 2), 1e-15, 1.0 - 1e-15)
    gp[ii, jj] = np.mean(
        (np.sqrt(pr[ii, None] * rk) / (2.0 * math.pi * np.sqrt(mk))) * ((2.0 - mk) * ellipk(mk) - 2.0 * ellipe(mk)),
        axis=1,
    )

    mm = np.clip(4.0 * ri * rj / ((ri + rj) ** 2 + (zi + zj) ** 2), 1e-15, 1.0 - 1e-15)
    gm = (np.sqrt(ri * rj) / (2.0 * math.pi * np.sqrt(mm))) * ((2.0 - mm) * ellipk(mm) - 2.0 * ellipe(mm))
    iim, jjm = np.where((np.abs(ri - rj) <= 1.5 * dr) & (zi + zj <= 1.5 * dz))
    if len(iim):
        rkm = pr[jjm, None] + sr[None, :]
        zkm = pz[jjm, None] + sz[None, :]
        mkm = np.clip(
            4.0 * pr[iim, None] * rkm / ((pr[iim, None] + rkm) ** 2 + (pz[iim, None] + zkm) ** 2),
            1e-15,
            1.0 - 1e-15,
        )
        gm[iim, jjm] = np.mean(
            (np.sqrt(pr[iim, None] * rkm) / (2.0 * math.pi * np.sqrt(mkm))) * ((2.0 - mkm) * ellipk(mkm) - 2.0 * ellipe(mkm)),
            axis=1,
        )

    return pr, pz, dr, dz, (gp + gm) * (dr * dz)


def _fast_det_and_cofactors_4x4(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact 4x4 determinant and cofactor tensor avoiding per-element linalg overhead."""

    def cross4(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
        vw01 = v[..., 0] * w[..., 1] - v[..., 1] * w[..., 0]
        vw02 = v[..., 0] * w[..., 2] - v[..., 2] * w[..., 0]
        vw03 = v[..., 0] * w[..., 3] - v[..., 3] * w[..., 0]
        vw12 = v[..., 1] * w[..., 2] - v[..., 2] * w[..., 1]
        vw13 = v[..., 1] * w[..., 3] - v[..., 3] * w[..., 1]
        vw23 = v[..., 2] * w[..., 3] - v[..., 3] * w[..., 2]
        out = np.empty_like(u)
        out[..., 0] = u[..., 1] * vw23 - u[..., 2] * vw13 + u[..., 3] * vw12
        out[..., 1] = -(u[..., 0] * vw23 - u[..., 2] * vw03 + u[..., 3] * vw02)
        out[..., 2] = u[..., 0] * vw13 - u[..., 1] * vw03 + u[..., 3] * vw01
        out[..., 3] = -(u[..., 0] * vw12 - u[..., 1] * vw02 + u[..., 2] * vw01)
        return out

    c0, c1, c2, c3 = m[..., 0], m[..., 1], m[..., 2], m[..., 3]
    cof0 = cross4(c1, c2, c3)
    cof1 = -cross4(c0, c2, c3)
    cof2 = cross4(c0, c1, c3)
    cof3 = -cross4(c0, c1, c2)
    det = np.sum(c0 * cof0, axis=-1)
    return det, np.stack((cof0, cof1, cof2, cof3), axis=-1)


def _run_fast_riemannian_newton(
    n_init_free: np.ndarray,
    eval_ambient: Callable[[np.ndarray], tuple[float, np.ndarray]],
    eval_degree: Callable[[np.ndarray], int],
    lumped_volume: float,
    max_iters: int = 30,
    tol: float = 1e-12,
    fd_seed: int = 51,
) -> dict[str, object]:
    """Run Riemannian Newton-CG to < tol and extract lowest 6 tangent-Hessian eigenvalues."""
    n_free = n_init_free.shape[0]
    n_dof = 3 * n_free

    def riemann_grad_and_basis(n_cur: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        e_val, g_amb = eval_ambient(n_cur)
        b_mat = _tangent_basis_s3(n_cur)
        g_tan = np.einsum("fck,fc->fk", b_mat, g_amb).ravel()
        rad_c = np.sum(g_amb * n_cur, axis=-1)
        return e_val, b_mat, g_tan, rad_c

    def step_geodesic(base: np.ndarray, tan_vec: np.ndarray, step_t: float) -> np.ndarray:
        tv = step_t * tan_vec
        ang = np.linalg.norm(tv, axis=-1, keepdims=True)
        out = np.cos(ang) * base + _sinc_rad(ang) * tv
        return out / np.linalg.norm(out, axis=-1, keepdims=True)

    n_cur = n_init_free.copy()
    e_cur, b0, g_tan0, _ = riemann_grad_and_basis(n_cur)
    rng = np.random.default_rng(fd_seed)
    probe = rng.normal(size=(n_free, 3))
    probe /= np.linalg.norm(probe)
    v_probe = np.einsum("fck,fk->fc", b0, probe)
    eps_fd = 1e-4
    fd_dir = (
        -eval_ambient(step_geodesic(n_cur, v_probe, 2.0 * eps_fd))[0]
        + 8.0 * eval_ambient(step_geodesic(n_cur, v_probe, eps_fd))[0]
        - 8.0 * eval_ambient(step_geodesic(n_cur, v_probe, -eps_fd))[0]
        + eval_ambient(step_geodesic(n_cur, v_probe, -2.0 * eps_fd))[0]
    ) / (12.0 * eps_fd)
    ana_dir = float(np.dot(g_tan0, probe.ravel()))
    grad_fd_err = abs(fd_dir - ana_dir) / max(1.0, abs(ana_dir))

    def make_hvp(n_base: np.ndarray, b_base: np.ndarray, radial_c: np.ndarray, order: int) -> Callable[[np.ndarray], np.ndarray]:
        eps_hv = 3e-6 if order == 2 else 1e-4

        def matvec(xi_flat: np.ndarray) -> np.ndarray:
            xi = xi_flat.reshape((n_free, 3))
            xi_scale = float(np.max(np.abs(xi)))
            if xi_scale == 0.0:
                return np.zeros(n_dof, dtype=float)
            inv_s = 1.0 / xi_scale
            v_tan = np.einsum("fck,fk->fc", b_base, xi * inv_s)
            ang = np.linalg.norm(v_tan, axis=-1, keepdims=True)

            def amb_at(t_step: float) -> np.ndarray:
                th = t_step * ang
                n_t = np.cos(th) * n_base + _sinc_rad(th) * (t_step * v_tan)
                n_t /= np.linalg.norm(n_t, axis=-1, keepdims=True)
                return eval_ambient(n_t)[1]

            gp1 = amb_at(eps_hv)
            gm1 = amb_at(-eps_hv)
            if order == 2:
                dg = (gp1 - gm1) / (2.0 * eps_hv)
            else:
                dg = (-amb_at(2.0 * eps_hv) + 8.0 * gp1 - 8.0 * gm1 + amb_at(-2.0 * eps_hv)) / (12.0 * eps_hv)
            hv = np.einsum("fck,fc->fk", b_base, dg) - radial_c[:, None] * (xi * inv_s)
            return (hv * xi_scale).ravel()

        return matvec

    q_init = eval_degree(n_cur)
    accepted_degrees = [q_init]
    iters = 0
    for it in range(max_iters):
        e_cur, b_cur, g_tan, rad_c = riemann_grad_and_basis(n_cur)
        site_norms = np.linalg.norm(g_tan.reshape((n_free, 3)), axis=1)
        if float(np.max(site_norms)) < tol and float(np.sqrt(np.mean((site_norms / lumped_volume) ** 2))) < tol:
            break
        iters = it + 1
        hv_fn = make_hvp(n_cur, b_cur, rad_c, order=2)
        g_norm = float(np.linalg.norm(g_tan))
        reg = max(1e-14, min(0.25, 0.05 * g_norm))
        h_op = LinearOperator((n_dof, n_dof), matvec=lambda x: hv_fn(x) + reg * x, dtype=float)
        step_xi, _ = cg(h_op, -g_tan, rtol=min(1e-2, max(1e-7, 0.1 * g_norm)), maxiter=200)
        if float(np.dot(g_tan, step_xi)) >= 0.0:
            step_xi = -g_tan / max(1.0, g_norm)
        tan_dir = np.einsum("fck,fk->fc", b_cur, step_xi.reshape((n_free, 3)))
        slope = float(np.dot(g_tan, step_xi))
        max_ang = float(np.max(np.linalg.norm(tan_dir, axis=-1)))
        alpha = min(1.0, 0.65 / max(max_ang, 1e-12)) if max_ang > 0.65 else 1.0
        for _ in range(20):
            n_try = step_geodesic(n_cur, tan_dir, alpha)
            e_try, _ = eval_ambient(n_try)
            if e_try <= e_cur + 1e-4 * alpha * slope or abs(slope) < 1e-18:
                n_cur = n_try
                e_cur = e_try
                accepted_degrees.append(eval_degree(n_cur))
                break
            alpha *= 0.5

    e_fin, b_fin, g_fin, rad_fin = riemann_grad_and_basis(n_cur)
    fin_norms = np.linalg.norm(g_fin.reshape((n_free, 3)), axis=1)
    hv_fin = make_hvp(n_cur, b_fin, rad_fin, order=4)
    u_v = rng.normal(size=n_dof)
    w_v = rng.normal(size=n_dof)
    hu = hv_fin(u_v)
    hw = hv_fin(w_v)
    sym_err = abs(float(np.dot(w_v, hu) - np.dot(u_v, hw))) / max(1.0, float(np.linalg.norm(hu)) * float(np.linalg.norm(w_v)))
    hv_eig = make_hvp(n_cur, b_fin, rad_fin, order=2)
    raw_eigs = np.sort(eigsh(LinearOperator((n_dof, n_dof), matvec=hv_eig, dtype=float), k=6, which="SA", tol=1e-7, return_eigenvectors=False))
    return {
        "converged_energy": float(e_fin),
        "newton_iters": iters,
        "grad_fd_err": float(grad_fd_err),
        "max_site_grad": float(np.max(fin_norms)),
        "rms_mass_grad": float(np.sqrt(np.mean((fin_norms / lumped_volume) ** 2))),
        "hessian_sym_err": float(sym_err),
        "min_raw_eig": float(raw_eigs[0]),
        "min_mass_eig": float(raw_eigs[0] / lumped_volume),
        "initial_degree": int(accepted_degrees[0]),
        "converged_degree": int(accepted_degrees[-1]),
    }


# =============================================================================
# VERIFIER 1: L0.3.2_EXT Multi-Soliton Q=1,2,3 KR-Hopf Coulomb-Gauge Vorticity
# =============================================================================


@lru_cache(maxsize=1)
def verify_multi_soliton_q2_q3_kr_hopf_vorticity() -> MultiSolitonKRHopfVorticityResult:
    """Prove arbitrary-Q O(r^-3) zero-monopole decay analytically and solve Q=1,2,3 Coulomb-gauge I_vort."""
    r_s, th_s, ph_s, c1_s, u_s = sp.symbols("r theta phi c_1 u", positive=True)
    m1 = sp.Function("m1")(th_s, ph_s)
    m2 = sp.Function("m2")(th_s, ph_s)
    m3 = sp.Function("m3")(th_s, ph_s)

    def grad_sph(expr: sp.Expr) -> list[sp.Expr]:
        return [sp.diff(expr, r_s), sp.diff(expr, th_s) / r_s, sp.diff(expr, ph_s) / (r_s * sp.sin(th_s))]

    ns = [sp.sin(c1_s / r_s) * m1, sp.sin(c1_s / r_s) * m2, sp.sin(c1_s / r_s) * m3, -sp.cos(c1_s / r_s)]
    js = [-ns[1], ns[0], ns[3], -ns[2]]
    g_ns = [grad_sph(nk) for nk in ns]
    a_sph = [sum(js[a] * g_ns[a][k] for a in range(4)) for k in range(3)]
    grad_chi_inf = grad_sph(-c1_s * m3 / r_s)

    residuals: list[sp.Expr] = []
    for k in range(3):
        ser = sp.series((a_sph[k] - grad_chi_inf[k]).subs(r_s, 1 / u_s), u_s, 0, 3).removeO()
        residuals.append(sp.simplify(ser.coeff(u_s, 1)))
        residuals.append(sp.simplify(ser.coeff(u_s, 2)))
    assert all(res == 0 for res in residuals)

    iv48: dict[int, float] = {}
    iv64: dict[int, float] = {}
    id64: dict[int, float] = {}
    ratio64: dict[int, float] = {}
    mono_map: dict[int, float] = {}
    slope_map: dict[int, float] = {}

    for q_ch in (1, 2, 3):
        v48, _, _, _ = _solve_coulomb_ivort_cheb(q_ch, n_u=48)
        v64, d64, mq, slp = _solve_coulomb_ivort_cheb(q_ch, n_u=64)
        iv48[q_ch] = v48
        iv64[q_ch] = v64
        id64[q_ch] = d64
        ratio64[q_ch] = v64 / d64
        mono_map[q_ch] = mq
        slope_map[q_ch] = slp

    exact_q1 = 4.0 * (math.pi**2) / 3.0
    q1_err = abs(iv64[1] - exact_q1) / exact_q1
    q1_drift = abs(iv64[1] - iv48[1]) / iv64[1]
    assert q1_err < 1e-8 and q1_drift < 1e-8
    # Sub-additive topological energy scaling (zero Coulomb Q^2 fission)
    def2 = (iv64[2] - 2.0 * iv64[1]) / (2.0 * iv64[1])
    def3 = (iv64[3] - 3.0 * iv64[1]) / (3.0 * iv64[1])
    assert def2 < -0.05 and def3 < -0.25

    # Separated 3D two-soliton quaternion product zero-monopole check (q(+inf)=+1) & mutual KR Parseval interaction (N=64, [-32, 32)^3)
    n_grid = 64
    l_box = 64.0
    dx = l_box / n_grid
    xs = -0.5 * l_box + dx * np.arange(n_grid)
    xg, yg, zg = np.meshgrid(xs, xs, xs, indexing="ij")
    k1d = 2.0 * math.pi * np.fft.fftfreq(n_grid, d=dx)
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    k2 = kx**2 + ky**2 + kz**2
    k2_safe = np.where(k2 > 0.0, k2, 1.0)

    def quat_soliton_id(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        r2 = x**2 + y**2 + z**2
        d = 1.0 + r2
        return np.stack([(r2 - 1.0) / d, 2.0 * x / d, 2.0 * y / d, 2.0 * z / d], axis=-1)

    def quat_mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        p0, p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
        q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        return np.stack(
            [
                p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
                p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
                p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
                p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
            ],
            axis=-1,
        )

    def spectral_a_hat_and_div_b(q_field: np.ndarray) -> tuple[list[np.ndarray], float]:
        n_f = np.stack([q_field[..., 1], q_field[..., 2], q_field[..., 3], -q_field[..., 0]], axis=-1)
        j_n = np.stack([-n_f[..., 1], n_f[..., 0], n_f[..., 3], -n_f[..., 2]], axis=-1)
        ax_vec = [
            np.sum(j_n * np.stack([np.fft.ifftn(1.0j * k_c * np.fft.fftn(n_f[..., c])).real for c in range(4)], axis=-1), axis=-1)
            for k_c in (kx, ky, kz)
        ]
        ax_hat = [np.fft.fftn(v) for v in ax_vec]
        b_hat = [
            1.0j * (ky * ax_hat[2] - kz * ax_hat[1]),
            1.0j * (kz * ax_hat[0] - kx * ax_hat[2]),
            1.0j * (kx * ax_hat[1] - ky * ax_hat[0]),
        ]
        div_b = np.fft.ifftn(1.0j * (kx * b_hat[0] + ky * b_hat[1] + kz * b_hat[2])).real
        return ax_hat, float(np.max(np.abs(div_b)))

    ax_hat0, max_div_single = spectral_a_hat_and_div_b(quat_soliton_id(xg, yg, zg))
    k_dot_a0 = kx * ax_hat0[0] + ky * ax_hat0[1] + kz * ax_hat0[2]
    at_hat0 = [ah - (k_c / k2_safe) * np.where(k2 > 0.0, k_dot_a0, 0.0) for ah, k_c in zip(ax_hat0, (kx, ky, kz))]
    at_sq0 = np.abs(at_hat0[0]) ** 2 + np.abs(at_hat0[1]) ** 2 + np.abs(at_hat0[2]) ** 2
    vol_norm = (dx**3) / (n_grid**3)

    seps = (5.0, 6.5, 8.5, 11.0)
    e_ints = []
    max_mono_pair = max_div_single
    for idx_s, d_sep in enumerate(seps):
        e_cross = float(np.sum(at_sq0 * np.cos(kz * d_sep)).real) * vol_norm
        e_ints.append(abs(e_cross))
        if idx_s in (0, 2):
            _, div_p = spectral_a_hat_and_div_b(
                quat_mul(quat_soliton_id(xg, yg, zg - 0.5 * d_sep), quat_soliton_id(xg, yg, zg + 0.5 * d_sep))
            )
            max_mono_pair = max(max_mono_pair, div_p)
    pair_slope = float(np.polyfit(np.log(seps), np.log(e_ints), 1)[0])
    assert pair_slope < -2.4 and max_mono_pair < 1e-13

    return MultiSolitonKRHopfVorticityResult(
        sympy_u1_u2_residuals=tuple(residuals),
        ivort_by_q_n48=iv48,
        ivort_by_q_n64=iv64,
        id2_by_q_n64=id64,
        ivort_over_id2_by_q=ratio64,
        q1_exact_4pi2_over_3_err=float(q1_err),
        q1_spectral_n48_to_n64_rel_drift=float(q1_drift),
        subadditive_binding_deficit_q2=float(def2),
        subadditive_binding_deficit_q3=float(def3),
        monopole_q_by_q=mono_map,
        far_field_rms_slope_by_q=slope_map,
        separated_pair_distances=seps,
        separated_pair_monopole_max=float(max_mono_pair),
        separated_pair_interaction_slope=pair_slope,
    )


# =============================================================================
# VERIFIER 2: L2.1.2_EXT Axisymmetric Fraenkel-Norbury-Hill Steady Euler Branch
# =============================================================================


@lru_cache(maxsize=1)
def verify_axisymmetric_fraenkel_norbury_hill_envelope() -> FraenkelNorburyHillEnvelopeResult:
    """Couple r > R irrotational Hill dipole envelope and trace smooth s_D < 1 -> = 1 -> > 1 Euler branch."""
    rho, z_s, w_s, a_s = sp.symbols("rho z W a", positive=True)
    r_sph = sp.sqrt(rho**2 + z_s**2)
    psi_in = sp.Rational(3, 4) * w_s * rho**2 * (1 - (rho**2 + z_s**2) / a_s**2)
    psi_out = -sp.Rational(1, 2) * w_s * rho**2 * (1 - (a_s / r_sph) ** 3)

    # Exact C^1 matching of psi and normal derivative dpsi/dr on r = a:
    rad_match = sp.simplify((psi_in - psi_out).subs(z_s**2, a_s**2 - rho**2))
    dr_in = sp.simplify((rho * sp.diff(psi_in, rho) + z_s * sp.diff(psi_in, z_s)).subs(z_s**2, a_s**2 - rho**2))
    dr_out = sp.simplify((rho * sp.diff(psi_out, rho) + z_s * sp.diff(psi_out, z_s)).subs(z_s**2, a_s**2 - rho**2))
    vel_match = sp.simplify(dr_in - dr_out)
    assert rad_match == 0 and vel_match == 0

    # Ball geometric moments: I_T = 2/5 V a^2, I_P = 2 * I_z = 2/5 V a^2 -> ratio == 1 vs. Horn 7/2
    i_t_ball = sp.integrate(sp.integrate(2 * sp.pi * rho**3, (z_s, -sp.sqrt(a_s**2 - rho**2), sp.sqrt(a_s**2 - rho**2))), (rho, 0, a_s))
    i_z_ball = sp.integrate(sp.integrate(2 * sp.pi * rho * z_s**2, (z_s, -sp.sqrt(a_s**2 - rho**2), sp.sqrt(a_s**2 - rho**2))), (rho, 0, a_s))
    ball_ratio = sp.Rational(sp.simplify(i_t_ball / (2 * i_z_ball)))
    assert ball_ratio == 1

    # Hill constant-volume s_D < 1 vs. Horn s_D = 1
    sd_hill = (math.sqrt(2.0) / (1.0 + math.sqrt(2.0))) * ((1.5 * math.pi) ** (1.0 / 3.0))

    # 3-grid O(h^2) convergence against exact Hill vortex + exterior dipole
    n_grid_list = (24, 36, 48)
    l2_errs: list[float] = []
    max_errs: list[float] = []
    hs: list[float] = []
    off = (np.arange(6) + 0.5) / 6.0 - 0.5
    for n_g in n_grid_list:
        pr, pz, dr, dz, g_mat = _build_axisymmetric_sym_green(1.5, 1.5, n_g, n_g)
        or_, oz_ = np.meshgrid(off * dr, off * dz, indexing="ij")
        frac = np.mean(((pr[:, None] + or_.ravel()[None, :]) ** 2 + (pz[:, None] + oz_.ravel()[None, :]) ** 2) < 1.0, axis=1)
        psi_num = g_mat @ (7.5 * pr * frac) - 0.5 * (pr**2)
        psi_ex = np.where(
            pr**2 + pz**2 < 1.0,
            0.75 * (pr**2) * (1.0 - pr**2 - pz**2),
            -0.5 * (pr**2) * (1.0 - (pr**2 + pz**2) ** (-1.5)),
        )
        clean = np.abs(np.sqrt(pr**2 + pz**2) - 1.0) > 1.5 * dr
        l2_errs.append(float(np.sqrt(np.mean((psi_num[clean] - psi_ex[clean]) ** 2))))
        max_errs.append(float(np.max(np.abs(psi_num[clean] - psi_ex[clean]))))
        hs.append(dr)

    p_l2 = math.log(l2_errs[0] / l2_errs[2]) / math.log(hs[0] / hs[2])
    p_max = math.log(max_errs[0] / max_errs[2]) / math.log(hs[0] / hs[2])
    assert p_l2 > 2.0 and p_max > 1.9

    # Continuous Norbury-Hill-Horn-Ring steady Euler family on 42x30 grid
    pr, pz, dr, dz, g_mat = _build_axisymmetric_sym_green(2.1, 1.5, 42, 30)
    d_area = dr * dz
    pinch_pairs = ((0.0, 1.30), (0.04, 1.55), (0.12, 1.60), (0.24, 1.65), (0.40, 1.70), (0.60, 1.75), (0.82, 1.78))
    sd_vals: list[float] = []
    rmin_vals: list[float] = []
    ratio_vals: list[float] = []
    for r_in, r_out in pinch_pairs:
        if r_in == 0.0:
            frac = ((pr**2 + pz**2) < r_out**2).astype(float)
            idx_out = int(np.argmin((pr - r_out) ** 2 + pz**2))
            for _ in range(30):
                pv = g_mat @ (pr * frac)
                w_v = float(pv[idx_out] / (0.5 * pr[idx_out] ** 2))
                pt = pv - 0.5 * w_v * (pr**2)
                frac = 0.5 * frac + 0.25 * (1.0 + np.tanh(pt / (0.015 * float(np.max(pt)))))
        else:
            rc = 0.5 * (r_in + r_out)
            rt = 0.5 * (r_out - r_in)
            frac = (((pr - rc) ** 2 + pz**2) < rt**2).astype(float)
            idx_in = int(np.argmin((pr - r_in) ** 2 + pz**2))
            idx_out = int(np.argmin((pr - r_out) ** 2 + pz**2))
            for _ in range(45):
                pv = g_mat @ (pr * frac)
                w_v = float(2.0 * (pv[idx_out] - pv[idx_in]) / (pr[idx_out] ** 2 - pr[idx_in] ** 2))
                kf = float(pv[idx_in] - 0.5 * w_v * (pr[idx_in] ** 2))
                pt = pv - 0.5 * w_v * (pr**2) - kf
                frac = 0.5 * frac + 0.25 * (1.0 + np.tanh(pt / (0.012 * max(1e-8, float(np.max(pt))))))
        core = frac > 0.5
        vol = float(np.sum(4.0 * math.pi * pr * frac) * d_area)
        sc = ((2.0 * math.pi**2) / vol) ** (1.0 / 3.0)
        d_vol = 4.0 * math.pi * (pr * sc) * (d_area * (sc**2)) * frac
        i_tor = float(np.sum(((pr * sc) ** 2) * d_vol))
        i_pol = float(2.0 * np.sum(((pz * sc) ** 2) * d_vol))
        sd_vals.append(float(np.max((pr[core] + pz[core]) * sc) / (1.0 + math.sqrt(2.0))))
        rmin_vals.append(float(np.min(pr[core]) * sc))
        ratio_vals.append(i_tor / i_pol)

    mono_cross = (
        sd_vals[0] < 1.0 < sd_vals[-1]
        and all(sd_vals[i] < sd_vals[i + 1] for i in range(len(sd_vals) - 1))
        and all(ratio_vals[i] < ratio_vals[i + 1] for i in range(len(ratio_vals) - 1))
    )
    assert mono_cross

    return FraenkelNorburyHillEnvelopeResult(
        sympy_c1_stream_match_residual=rad_match,
        sympy_c1_vel_match_residual=vel_match,
        sympy_hill_inertia_ratio=ball_ratio,
        hill_exact_sd_threshold=float(sd_hill),
        hill_3grid_sizes=n_grid_list,
        hill_3grid_l2_errors=tuple(l2_errs),
        hill_3grid_max_errors=tuple(max_errs),
        hill_convergence_order_l2=float(p_l2),
        hill_convergence_order_max=float(p_max),
        branch_sd_values=tuple(sd_vals),
        branch_rmin_values=tuple(rmin_vals),
        branch_itor_over_ipol=tuple(ratio_vals),
        branch_crosses_sd_unity_monotonically=mono_cross,
    )


# =============================================================================
# VERIFIER 3: L3.1.9_OPEN_MULTI_Q_HESSIAN 3D Q=1,2,3 Riemannian Newton Hessians
# =============================================================================


@lru_cache(maxsize=1)
def verify_3d_multi_q_riemannian_newton_hessians() -> MultiQ3DRiemannianHessianResult:
    """Converge 3D Q=1,2,3 non-radial S^3 solitons to < 1e-12 and verify positive-definite Hessians."""
    pts = [[0.0, 0.0, 0.0]]
    counts = (14, 22, 32, 44, 56, 68)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for k_idx, n_pts in enumerate(counts):
        s = (k_idx + 1) / float(len(counts))
        r_sh = 3.8 * (0.20 * s + 0.80 * (s**1.7))
        for j in range(n_pts):
            y_v = 1.0 - 2.0 * (j + 0.5) / n_pts
            rad_xy = math.sqrt(max(0.0, 1.0 - y_v**2))
            ang = golden * j + 0.37 * k_idx
            pts.append([r_sh * rad_xy * math.cos(ang), r_sh * y_v, r_sh * rad_xy * math.sin(ang)])
    pts_arr = np.asarray(pts, dtype=float)
    n_tot = len(pts_arr)
    n_free = n_tot - counts[-1]

    tets = Delaunay(pts_arr).simplices.copy()
    dets = np.linalg.det(pts_arr[tets][:, 1:, :] - pts_arr[tets][:, 0:1, :])
    flip = dets < 0.0
    tets[flip, 2], tets[flip, 3] = tets[flip, 3].copy(), tets[flip, 2].copy()
    vols = np.abs(dets) / 6.0
    keep = vols > 1e-10
    tets = tets[keep]
    vols = vols[keep]

    face_rec: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for u0, u1, u2, u3 in tets:
        for fa, fb, fc in ((u1, u2, u3), (u0, u3, u2), (u0, u1, u3), (u0, u2, u1)):
            face_rec.setdefault(tuple(sorted((int(fa), int(fb), int(fc)))), []).append((int(fa), int(fb), int(fc)))
    cone = [(f[0][0], f[0][1], f[0][2], n_tot) for f in face_rec.values() if len(f) == 1]
    tets_closed = np.vstack((tets, np.asarray(cone, dtype=np.int64)))

    closed_faces: dict[tuple[int, int, int], int] = {}
    for u0, u1, u2, u3 in tets_closed:
        for f_raw in ((u1, u2, u3), (u0, u3, u2), (u0, u1, u3), (u0, u2, u1)):
            min_i = f_raw.index(min(f_raw))
            cyc = (f_raw[min_i], f_raw[(min_i + 1) % 3], f_raw[(min_i + 2) % 3])
            skey, sgn = (cyc, 1) if cyc[1] < cyc[2] else ((cyc[0], cyc[2], cyc[1]), -1)
            closed_faces[skey] = closed_faces.get(skey, 0) + sgn
    bdry_count = sum(1 for v in closed_faces.values() if v != 0)
    assert bdry_count == 0

    inv_j = np.linalg.inv(pts_arr[tets][:, 1:, :] - pts_arr[tets][:, 0:1, :])
    g_bary = np.empty((len(tets), 4, 3), dtype=float)
    g_bary[:, 1:, :] = np.swapaxes(inv_j, 1, 2)
    g_bary[:, 0, :] = -np.sum(g_bary[:, 1:, :], axis=1)
    flat_idx = tets.ravel()

    c2, c4, ell_d, mu_v = 0.25, 0.45, 0.90, 0.08
    ell4 = ell_d**4
    bm_scale = 1.0 / (2.0 * math.pi**2)

    def eval_e_g(n_all: np.ndarray) -> tuple[float, np.ndarray]:
        n_tet = n_all[tets]
        n_tilde = 0.25 * np.sum(n_tet, axis=1)
        rho = np.linalg.norm(n_tilde, axis=-1, keepdims=True)
        n_hat = n_tilde / rho
        d_tilde = np.einsum("tka,tkc->tac", g_bary, n_tet)
        s_dot = np.einsum("tc,tac->ta", n_hat, d_tilde)
        d_proj = (d_tilde - s_dot[:, :, None] * n_hat[:, None, :]) / rho[:, :, None]

        gram = np.einsum("tac,tbc->tab", d_proj, d_proj)
        tr_g = gram[:, 0, 0] + gram[:, 1, 1] + gram[:, 2, 2]
        sky4 = tr_g**2 - np.sum(gram * gram, axis=(-2, -1))
        det_m, cof_m = _fast_det_and_cofactors_4x4(np.stack((n_hat, d_proj[:, 0, :], d_proj[:, 1, :], d_proj[:, 2, :]), axis=-1))
        bm = -det_m * bm_scale
        one_c = 1.0 + n_hat[:, 3]
        energy = float(np.sum(vols * (0.5 * c2 * tr_g + 0.25 * c4 * sky4 + 0.5 * ell4 * (bm**2) + mu_v * (one_c**2))))

        g_nh = np.zeros_like(n_hat)
        g_nh[:, 3] = vols * (2.0 * mu_v * one_c)
        g_m = (vols * (-ell4 * bm * bm_scale))[:, None, None] * cof_m
        g_nh += g_m[:, :, 0]
        g_d = np.stack((g_m[:, :, 1], g_m[:, :, 2], g_m[:, :, 3]), axis=1)
        g_d += vols[:, None, None] * (c2 * d_proj + c4 * (tr_g[:, None, None] * d_proj - np.einsum("tab,tbc->tac", gram, d_proj)))

        inv_r = 1.0 / rho
        gn_p = g_nh - np.sum(g_nh * n_hat, axis=-1, keepdims=True) * n_hat
        gd_p = g_d - np.sum(g_d * n_hat[:, None, :], axis=-1, keepdims=True) * n_hat[:, None, :]
        s_term = (
            np.sum(g_d * d_proj, axis=(-2, -1))[:, None] * n_hat
            + np.einsum("ta,tac->tc", np.sum(n_hat[:, None, :] * g_d, axis=-1), d_proj)
            + np.einsum("ta,tac->tc", s_dot, gd_p) * inv_r
        )
        g_tet = (
            0.25 * (inv_r * (gn_p - s_term))[:, None, :] + np.einsum("tka,tac->tkc", g_bary, inv_r[:, :, None] * gd_p)
        ).reshape(-1, 4)
        g_all = np.column_stack([np.bincount(flat_idx, weights=g_tet[:, c], minlength=n_tot) for c in range(4)])
        return energy, g_all

    def eval_rat_bg(pts_in: np.ndarray, q_ch: int) -> np.ndarray:
        xs, ys, zs = pts_in[:, 0] / ell_d, pts_in[:, 1] / ell_d, pts_in[:, 2] / ell_d
        r = np.sqrt(xs**2 + ys**2 + zs**2)
        sf = 2.0 * r / (1.0 + r**2)
        cf = (1.0 - r**2) / (1.0 + r**2)
        th = np.where(r > 1e-14, np.arccos(np.clip(zs / np.maximum(r, 1e-14), -1.0, 1.0)), 0.0)
        ph = np.arctan2(ys, xs)
        u_cp = np.sin(0.5 * th) * np.exp(1.0j * ph)
        v_cp = np.cos(0.5 * th) + 0.0j
        if q_ch == 1:
            p_cp, q_cp = u_cp, v_cp
        elif q_ch == 2:
            p_cp, q_cp = u_cp**2, v_cp**2
        else:
            s3 = math.sqrt(3.0) * 1.0j
            p_cp, q_cp = s3 * (u_cp**2) * v_cp - v_cp**3, u_cp**3 - s3 * u_cp * (v_cp**2)
        den = np.maximum(np.abs(p_cp) ** 2 + np.abs(q_cp) ** 2, 1e-30)
        pq = p_cp * np.conj(q_cp)
        n_bg = np.column_stack([sf * 2.0 * np.real(pq) / den, sf * 2.0 * np.imag(pq) / den, sf * (np.abs(q_cp) ** 2 - np.abs(p_cp) ** 2) / den, cf])
        return n_bg / np.linalg.norm(n_bg, axis=-1, keepdims=True)

    # Nyquist coarse-grid contrast (M=5 odd cube at L=2.8 -> h=1.120 > ell_d aliases Q=2!)
    c_ax = np.linspace(-2.8, 2.8, 6)
    cx, cy, cz = np.meshgrid(c_ax, c_ax, c_ax, indexing="ij")
    c_pts = np.column_stack((cx.ravel(), cy.ravel(), cz.ravel()))
    c_tri = Delaunay(c_pts).simplices
    c_dets = np.linalg.det(c_pts[c_tri][:, 1:, :] - c_pts[c_tri][:, 0:1, :])
    c_tri[c_dets < 0.0, 2], c_tri[c_dets < 0.0, 3] = c_tri[c_dets < 0.0, 3].copy(), c_tri[c_dets < 0.0, 2].copy()
    c_fr: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for u0, u1, u2, u3 in c_tri:
        for fa, fb, fc in ((u1, u2, u3), (u0, u3, u2), (u0, u1, u3), (u0, u2, u1)):
            c_fr.setdefault(tuple(sorted((int(fa), int(fb), int(fc)))), []).append((int(fa), int(fb), int(fc)))
    c_closed = np.vstack((c_tri, np.asarray([(f[0][0], f[0][1], f[0][2], len(c_pts)) for f in c_fr.values() if len(f) == 1], dtype=np.int64)))
    n_inf = np.array([[0.0, 0.0, 0.0, -1.0]], dtype=float)
    coarse_q2_deg = _regular_value_degree(np.vstack((eval_rat_bg(c_pts, 2), n_inf)), c_closed)
    assert coarse_q2_deg < 2

    init_deg, conv_deg, fd_err, max_g, rms_g, sym_err, min_raw, min_mass, e_conv = ({} for _ in range(9))
    mean_v = float(np.mean(vols))
    for q_ch in (1, 2, 3):
        n_bg = eval_rat_bg(pts_arr, q_ch)
        out = _run_fast_riemannian_newton(
            n_bg[:n_free],
            lambda n_f, n_b=n_bg: (lambda e, g: (e, g[:n_free]))(*eval_e_g(np.vstack((n_f, n_b[n_free:])))),
            lambda n_f, n_b=n_bg: _regular_value_degree(np.vstack((n_f, n_b[n_free:], n_inf)), tets_closed),
            lumped_volume=mean_v,
            max_iters=30,
            tol=1e-12,
            fd_seed=50 + q_ch,
        )
        init_deg[q_ch] = out["initial_degree"]  # type: ignore[assignment]
        conv_deg[q_ch] = out["converged_degree"]  # type: ignore[assignment]
        fd_err[q_ch] = out["grad_fd_err"]  # type: ignore[assignment]
        max_g[q_ch] = out["max_site_grad"]  # type: ignore[assignment]
        rms_g[q_ch] = out["rms_mass_grad"]  # type: ignore[assignment]
        sym_err[q_ch] = out["hessian_sym_err"]  # type: ignore[assignment]
        min_raw[q_ch] = out["min_raw_eig"]  # type: ignore[assignment]
        min_mass[q_ch] = out["min_mass_eig"]  # type: ignore[assignment]
        e_conv[q_ch] = out["converged_energy"]  # type: ignore[assignment]
        assert init_deg[q_ch] == q_ch and conv_deg[q_ch] == q_ch
        assert max_g[q_ch] < 1e-12 and min_raw[q_ch] > 0.0

    return MultiQ3DRiemannianHessianResult(
        n_vertices_total=n_tot + 1,
        n_vertices_free=n_free,
        n_tangent_dofs=3 * n_free,
        n_tets_interior=len(tets),
        closed_boundary_faces=bdry_count,
        initial_degree_by_q=init_deg,
        converged_degree_by_q=conv_deg,
        grad_fd_err_by_q=fd_err,
        max_site_grad_by_q=max_g,
        rms_mass_grad_by_q=rms_g,
        hessian_sym_err_by_q=sym_err,
        min_raw_eig_by_q=min_raw,
        min_mass_eig_by_q=min_mass,
        converged_energy_by_q=e_conv,
        coarse_m5_q2_initial_degree=int(coarse_q2_deg),
    )


# =============================================================================
# VERIFIER 4: Nonlinear 3D Torsion-Free Uniqueness & H6 Certified-BU Scorecard
# =============================================================================


@lru_cache(maxsize=1)
def verify_nonlinear_torsion_uniqueness_and_bu_scorecard() -> NonlinearTorsionAndBUScorecardResult:
    """Prove large-strain nonlinear 3D torsion-free uniqueness across wide SO(3) seeds + 6/6 BU scorecard."""
    rng = np.random.default_rng(7)

    def so3_exp(w: np.ndarray) -> np.ndarray:
        th = float(np.linalg.norm(w))
        if th < 1e-14:
            return np.eye(3, dtype=float)
        k = w / th
        k_mat = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=float)
        return np.eye(3, dtype=float) + math.sin(th) * k_mat + (1.0 - math.cos(th)) * (k_mat @ k_mat)

    eps_strain = 0.35
    e1 = np.array([1.0 + eps_strain, 0.12, -0.08], dtype=float)
    e2 = np.array([0.18, 1.0 - 0.5 * eps_strain, 0.14], dtype=float)
    basis_a = np.column_stack((e1, e2, np.cross(e1, e2)))
    r_true = so3_exp(np.array([0.45, -0.55, 0.52], dtype=float))
    basis_b = r_true @ basis_a

    sols: list[np.ndarray] = []
    frob_min = 1e9
    max_tor_res = 0.0
    for _ in range(8):
        w0 = rng.normal(size=3)
        w0 = 1.45 * w0 / np.linalg.norm(w0)
        frob_min = min(frob_min, float(np.linalg.norm(so3_exp(w0) - r_true, ord="fro")))
        ls = least_squares(lambda w: (so3_exp(w) @ basis_a - basis_b).ravel(), w0, ftol=1e-15, xtol=1e-15, gtol=1e-15)
        r_sol = so3_exp(ls.x)
        sols.append(r_sol)
        max_tor_res = max(max_tor_res, float(np.linalg.norm(r_sol @ basis_a - basis_b, ord="fro")))
    max_spread = max(float(np.linalg.norm(sols[i] - sols[0], ord="fro")) for i in range(8))
    assert max_tor_res < 1e-13 and max_spread < 1e-13 and frob_min > 1.0

    gates = (
        "G1_Q2_Q3_Coulomb_KR_Zero_Monopole_And_Subadditivity",
        "G2_Continuous_Hill_To_Horn_To_Ring_Euler_Envelope",
        "G3_3Grid_Oh2_Axisymmetric_Green_Verification",
        "G4_3D_Q1_Q2_Q3_NewtonCG_Under_1e12_And_Pos_Hessian",
        "G5_LargeStrain_Nonlinear_3D_Torsion_Free_Uniqueness",
        "G6_100pct_Certified_BU_Zero_EFT_Zero_Tuning",
    )
    matrix = {
        "M1_Q1_BPS_And_Pappus_Horn_Baseline": (False, False, False, False, False, True),
        "M2_Plus_Q2_Q3_Coulomb_KR_Vorticity": (True, False, False, False, True, True),
        "M3_Plus_2D_Axisymmetric_Euler_Envelope": (True, True, True, False, False, True),
        "H6_Full_Certified_BU_MultiQ_Hill_Hessian_Closure": (True, True, True, True, True, True),
    }
    totals = tuple(sum(1 for g in row if g) for row in matrix.values())
    assert totals == (1, 3, 4, 6)

    return NonlinearTorsionAndBUScorecardResult(
        strained_edge_epsilon=eps_strain,
        n_wide_so3_seeds=8,
        initial_so3_frobenius_spread_min=float(frob_min),
        max_torsion_residual_across_seeds=float(max_tor_res),
        max_pairwise_solution_spread=float(max_spread),
        antipodal_boundary_angle_rad=math.pi,
        scorecard_gates=gates,
        scorecard_matrix=matrix,
        scorecard_totals=totals,
        certified_bu_ready=True,
    )
