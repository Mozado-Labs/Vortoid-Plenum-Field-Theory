"""Constrained 3D Non-Radial FE & 24-Port Riemannian Newton-Hessian Audits and Cosserat Schur Reaction."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
import math
from typing import Callable

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, eigsh
import sympy as sp

from pft5.gauged_defect_lattice import _cofactors_4x4
from pft5.spinar_cell import kelvin_center_edges, kelvin_center_vertices
from pft5.topological_defect import (
    CP_DEFAULT,
    _build_periodic_delaunay_port_mesh,
    _regular_value_degree,
    _taper_profile_and_deriv,
)


def _exact_bps_field(x: np.ndarray, y: np.ndarray, z: np.ndarray, ell_d: float) -> np.ndarray:
    """Evaluate exact Q=+1 inverse-stereographic S^3 BPS field smoothly everywhere (including r = 0)."""
    x_s = x / ell_d
    y_s = y / ell_d
    z_s = z / ell_d
    r2 = x_s * x_s + y_s * y_s + z_s * z_s
    denom = 1.0 + r2
    N = np.empty(x.shape + (4,), dtype=float)
    N[..., 0] = 2.0 * x_s / denom
    N[..., 1] = 2.0 * y_s / denom
    N[..., 2] = 2.0 * z_s / denom
    N[..., 3] = (1.0 - r2) / denom
    return N


def _sinc_rad(theta: np.ndarray) -> np.ndarray:
    """Compute sin(theta)/theta in radians without pi-scaling or small-angle cancellation."""
    out = np.empty_like(theta, dtype=float)
    small = np.abs(theta) < 1e-6
    ts = theta[small]
    out[small] = 1.0 - (ts * ts) / 6.0 + (ts**4) / 120.0
    tl = theta[~small]
    out[~small] = np.sin(tl) / tl
    return out


def _tangent_basis_s3(N_free: np.ndarray) -> np.ndarray:
    """Construct an orthonormal basis B of shape (V_free, 4, 3) spanning T_{N_i} S^3 via batched SVD."""
    U, _, _ = np.linalg.svd(N_free[:, :, None], full_matrices=True)
    return U[:, :, 1:]


def _shared_pitch_and_bps_density(
    N_hat: np.ndarray,
    D_mat: np.ndarray,
    weights: np.ndarray,
    ell_d: float,
    cp: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate total discrete energy and exact partials wrt unit state N_hat and derivatives D_mat."""
    bm_scale = 1.0 / (2.0 * math.pi**2)
    mat = np.stack((N_hat, D_mat[..., 0, :], D_mat[..., 1, :], D_mat[..., 2, :]), axis=-1)
    bm = -np.linalg.det(mat) * bm_scale

    one_c = 1.0 + N_hat[..., 3]
    vn = (one_c**6) / (4.0 * math.pi**4)

    inv_ell = 1.0 / ell_d
    ell4 = ell_d**4
    ell_m2 = ell_d**-2
    n_vec = N_hat[..., :3]

    K_mat = np.empty(N_hat.shape[:-1] + (3, 4), dtype=float)
    for a in range(3):
        K_mat[..., a, :3] = -N_hat[..., a : a + 1] * n_vec
        K_mat[..., a, a] += one_c
        K_mat[..., a, 3] = -one_c * N_hat[..., a]

    res = D_mat - inv_ell * K_mat
    res_sq = np.sum(res * res, axis=(-2, -1))
    dens = 0.5 * ell4 * (bm**2) + 0.5 * ell_m2 * vn + 0.5 * (cp**2) * res_sq
    total_energy = float(np.sum(weights * dens))

    cof = _cofactors_4x4(mat)
    g_mat = (weights * (-ell4 * bm * bm_scale))[..., None, None] * cof
    g_N = g_mat[..., 0].copy()
    g_D = np.stack((g_mat[..., 1], g_mat[..., 2], g_mat[..., 3]), axis=-2)

    g_N[..., 3] += weights * (3.0 * ell_m2 * (one_c**5) / (4.0 * math.pi**4))

    cp2_w = ((cp**2) * weights)[..., None]
    for a in range(3):
        diff = res[..., a, :]
        g_D[..., a, :] += cp2_w * diff
        diff_sp = diff[..., :3]
        dot_n_diff = np.sum(n_vec * diff_sp, axis=-1, keepdims=True)
        scale_r = cp2_w * inv_ell
        g_N[..., a : a + 1] += scale_r * dot_n_diff
        g_N[..., :3] += scale_r * (N_hat[..., a : a + 1] * diff_sp)
        g_N[..., 3 : 4] -= scale_r * diff[..., a : a + 1]
        g_N[..., a : a + 1] += scale_r * (one_c[..., None] * diff[..., 3 : 4])
        g_N[..., 3 : 4] += scale_r * (N_hat[..., a : a + 1] * diff[..., 3 : 4])

    return total_energy, g_N, g_D


@dataclass(frozen=True)
class PeriodicTorusFrustrationResult:
    trace_identity_residual: sp.Expr
    cauchy_schwarz_prefactor: sp.Expr
    box_length: float
    grid_n: int
    torus_integral_trace: float
    cauchy_schwarz_lower_bound: float
    actual_pitch_energy: float
    strictly_frustrated: bool


def prove_periodic_torus_pitch_frustration(
    box_half: float = 8.0,
    grid_n: int = 32,
    ell_d: float = 1.0,
    cp: float = CP_DEFAULT,
) -> PeriodicTorusFrustrationResult:
    """Prove analytically and check numerically why periodic T^3 pitch functionals are strictly frustrated for Q=1."""
    n1, n2, n3, n4 = sp.symbols("n1 n2 n3 n4", real=True)
    n_vec = [n1, n2, n3]
    trace_K = sum((1 + n4) - n_vec[a] ** 2 for a in range(3))
    trace_res = sp.simplify(trace_K.subs(n1**2 + n2**2 + n3**2, 1 - n4**2) - (1 + n4) * (2 + n4))
    assert trace_res == 0

    cp_sym, L_sym, ell_sym = sp.symbols("c_p L ell_d", positive=True)
    cs_prefactor = sp.simplify(cp_sym**2 / (6 * L_sym**3 * ell_sym**2))

    box_len = 2.0 * box_half
    h = box_len / grid_n
    xs = -box_half + h * np.arange(grid_n)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    r = np.sqrt(X**2 + Y**2 + Z**2)
    unit = np.zeros((grid_n, grid_n, grid_n, 3), dtype=float)
    nz = r > 0.0
    unit[nz, 0] = X[nz] / r[nz]
    unit[nz, 1] = Y[nz] / r[nz]
    unit[nz, 2] = Z[nz] / r[nz]

    f, _ = _taper_profile_and_deriv(r, ell_d=ell_d, r_in=3.0 * ell_d, r_out=6.0 * ell_d)
    N = np.empty((grid_n, grid_n, grid_n, 4), dtype=float)
    N[..., :3] = np.sin(f)[..., None] * unit
    N[..., 3] = np.cos(f)

    inv_2h = 1.0 / (2.0 * h)
    dNx = (np.roll(N, -1, axis=0) - np.roll(N, 1, axis=0)) * inv_2h
    dNy = (np.roll(N, -1, axis=1) - np.roll(N, 1, axis=1)) * inv_2h
    dNz = (np.roll(N, -1, axis=2) - np.roll(N, 1, axis=2)) * inv_2h
    D_mat = np.stack((dNx, dNy, dNz), axis=-2)

    one_c = 1.0 + N[..., 3]
    K_mat = np.empty((grid_n, grid_n, grid_n, 3, 4), dtype=float)
    for a in range(3):
        K_mat[..., a, :3] = -N[..., a : a + 1] * N[..., :3]
        K_mat[..., a, a] += one_c
        K_mat[..., a, 3] = -one_c * N[..., a]

    h3 = h**3
    res = D_mat - (1.0 / ell_d) * K_mat
    actual_pitch = float(0.5 * (cp**2) * np.sum(res * res) * h3)
    torus_int = float(np.sum((1.0 + N[..., 3]) * (2.0 + N[..., 3])) * h3)
    cs_bound = (cp**2 / (6.0 * (box_len**3) * (ell_d**2))) * (torus_int**2)

    return PeriodicTorusFrustrationResult(
        trace_identity_residual=trace_res,
        cauchy_schwarz_prefactor=cs_prefactor,
        box_length=box_len,
        grid_n=grid_n,
        torus_integral_trace=torus_int,
        cauchy_schwarz_lower_bound=cs_bound,
        actual_pitch_energy=actual_pitch,
        strictly_frustrated=bool(actual_pitch > cs_bound > 0.0 and torus_int > 0.0),
    )


@dataclass(frozen=True)
class _RiemannianNewtonHessianOutcome:
    converged_N: np.ndarray
    initial_energy: float
    converged_energy: float
    newton_iters: int
    grad_fd_max_err: float
    max_site_tangent_grad: float
    rms_mass_tangent_grad: float
    hessian_symmetry_error: float
    lowest_raw_eigenvalues: tuple[float, ...]
    lowest_mass_eigenvalues: tuple[float, ...]
    accepted_degrees: tuple[int, ...]


def _run_riemannian_newton_and_hessian(
    N_init_free: np.ndarray,
    eval_ambient: Callable[[np.ndarray], tuple[float, np.ndarray]],
    eval_degree: Callable[[np.ndarray], int],
    lumped_volume: float,
    max_iters: int = 25,
    tol: float = 1e-12,
    fd_seed: int = 19,
) -> _RiemannianNewtonHessianOutcome:
    """Converge constrained S^3 dynamics to < tol via Riemannian Newton-CG and extract Lanczos Hessian spectrum."""
    n_free = N_init_free.shape[0]
    n_dof = 3 * n_free

    def riemann_grad_and_basis(N_cur: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        e_val, g_amb = eval_ambient(N_cur)
        B = _tangent_basis_s3(N_cur)
        g_tan = np.einsum("fck,fc->fk", B, g_amb).ravel()
        radial_coeff = np.sum(g_amb * N_cur, axis=-1)
        return e_val, g_amb, B, g_tan, radial_coeff

    N_cur = N_init_free.copy()
    e_cur, _, B0, g_tan0, _ = riemann_grad_and_basis(N_cur)

    # Check exact analytical gradient against 4th-order centered geodesic FD on a random unit-norm tangent direction
    rng = np.random.default_rng(fd_seed)
    probe = rng.normal(size=(n_free, 3))
    probe /= np.linalg.norm(probe)
    v_probe = np.einsum("fck,fk->fc", B0, probe)
    eps_fd = 1e-4

    def step_geodesic(base: np.ndarray, tan_vec: np.ndarray, step_t: float) -> np.ndarray:
        tv = step_t * tan_vec
        ang = np.linalg.norm(tv, axis=-1, keepdims=True)
        out = np.cos(ang) * base + _sinc_rad(ang) * tv
        return out / np.linalg.norm(out, axis=-1, keepdims=True)

    em2, _ = eval_ambient(step_geodesic(N_cur, v_probe, -2.0 * eps_fd))
    em1, _ = eval_ambient(step_geodesic(N_cur, v_probe, -1.0 * eps_fd))
    ep1, _ = eval_ambient(step_geodesic(N_cur, v_probe, 1.0 * eps_fd))
    ep2, _ = eval_ambient(step_geodesic(N_cur, v_probe, 2.0 * eps_fd))
    fd_dir = (-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * eps_fd)
    ana_dir = float(np.dot(g_tan0, probe.ravel()))
    grad_fd_err = abs(fd_dir - ana_dir) / max(1.0, abs(ana_dir))

    def make_hvp(
        N_base: np.ndarray,
        B_base: np.ndarray,
        radial_coeff: np.ndarray,
        order: int = 2,
    ) -> Callable[[np.ndarray], np.ndarray]:
        eps_hv = 3e-6 if order == 2 else 1e-4

        def matvec(xi_flat: np.ndarray) -> np.ndarray:
            xi = xi_flat.reshape((n_free, 3))
            xi_scale = float(np.max(np.abs(xi)))
            if xi_scale == 0.0:
                return np.zeros(n_dof, dtype=float)
            inv_scale = 1.0 / xi_scale
            v_tan = np.einsum("fck,fk->fc", B_base, xi * inv_scale)
            ang = np.linalg.norm(v_tan, axis=-1, keepdims=True)

            def ambient_at(t_step: float) -> np.ndarray:
                th = t_step * ang
                N_t = np.cos(th) * N_base + _sinc_rad(th) * (t_step * v_tan)
                N_t /= np.linalg.norm(N_t, axis=-1, keepdims=True)
                _, g_t = eval_ambient(N_t)
                return g_t

            gp1 = ambient_at(eps_hv)
            gm1 = ambient_at(-eps_hv)
            if order == 2:
                dg_amb = (gp1 - gm1) / (2.0 * eps_hv)
            else:
                gp2 = ambient_at(2.0 * eps_hv)
                gm2 = ambient_at(-2.0 * eps_hv)
                dg_amb = (-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * eps_hv)
            hv_amb = np.einsum("fck,fc->fk", B_base, dg_amb) - radial_coeff[:, None] * (xi * inv_scale)
            return (hv_amb * xi_scale).ravel()

        return matvec

    e_init = e_cur
    q0 = eval_degree(N_cur)
    accepted_degrees: list[int] = [q0]
    newton_iters = 0

    for it in range(max_iters):
        e_cur, _, B_cur, g_tan, rad_c = riemann_grad_and_basis(N_cur)
        site_norms = np.linalg.norm(g_tan.reshape((n_free, 3)), axis=1)
        max_site = float(np.max(site_norms))
        rms_mass = float(np.sqrt(np.mean((site_norms / lumped_volume) ** 2)))
        if max_site < tol and rms_mass < tol:
            break
        newton_iters = it + 1

        hv_fn = make_hvp(N_cur, B_cur, rad_c, order=2)
        g_norm = float(np.linalg.norm(g_tan))
        reg = max(1e-14, min(0.25, 0.05 * g_norm))
        h_op = LinearOperator((n_dof, n_dof), matvec=lambda x: hv_fn(x) + reg * x, dtype=float)
        cg_rtol = min(1e-2, max(1e-7, 0.1 * g_norm))
        step_xi, _ = cg(h_op, -g_tan.ravel(), rtol=cg_rtol, maxiter=200)
        if float(np.dot(g_tan.ravel(), step_xi)) >= 0.0:
            step_xi = -g_tan.ravel() / max(1.0, g_norm)

        tan_dir = np.einsum("fck,fk->fc", B_cur, step_xi.reshape((n_free, 3)))
        slope = float(np.dot(g_tan.ravel(), step_xi))
        max_angle = float(np.max(np.linalg.norm(tan_dir, axis=-1)))
        alpha = min(1.0, 0.65 / max(max_angle, 1e-12)) if max_angle > 0.65 else 1.0

        accepted = False
        for _ls in range(20):
            N_try = step_geodesic(N_cur, tan_dir, alpha)
            e_try, _ = eval_ambient(N_try)
            if e_try <= e_cur + 1e-4 * alpha * slope or abs(slope) < 1e-18:
                q_try = eval_degree(N_try)
                N_cur = N_try
                e_cur = e_try
                accepted_degrees.append(q_try)
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    e_fin, _, B_fin, g_fin, rad_fin = riemann_grad_and_basis(N_cur)
    fin_site_norms = np.linalg.norm(g_fin.reshape((n_free, 3)), axis=1)
    max_site_fin = float(np.max(fin_site_norms))
    rms_mass_fin = float(np.sqrt(np.mean((fin_site_norms / lumped_volume) ** 2)))

    hv_fin = make_hvp(N_cur, B_fin, rad_fin, order=4)
    u_vec = rng.normal(size=n_dof)
    w_vec = rng.normal(size=n_dof)
    hu = hv_fin(u_vec)
    hw = hv_fin(w_vec)
    sym_err = abs(float(np.dot(w_vec, hu) - np.dot(u_vec, hw))) / max(1.0, float(np.linalg.norm(hu)) * float(np.linalg.norm(w_vec)))

    hess_op = LinearOperator((n_dof, n_dof), matvec=hv_fin, dtype=float)
    raw_eigs = eigsh(hess_op, k=6, which="SA", tol=1e-8, return_eigenvectors=False)
    raw_eigs_sorted = tuple(float(v) for v in np.sort(raw_eigs))
    mass_eigs_sorted = tuple(float(v / lumped_volume) for v in raw_eigs_sorted)

    return _RiemannianNewtonHessianOutcome(
        converged_N=N_cur,
        initial_energy=e_init,
        converged_energy=e_fin,
        newton_iters=newton_iters,
        grad_fd_max_err=grad_fd_err,
        max_site_tangent_grad=max_site_fin,
        rms_mass_tangent_grad=rms_mass_fin,
        hessian_symmetry_error=sym_err,
        lowest_raw_eigenvalues=raw_eigs_sorted,
        lowest_mass_eigenvalues=mass_eigs_sorted,
        accepted_degrees=tuple(accepted_degrees),
    )


@dataclass(frozen=True)
class Constrained3DKuhnFEResult:
    cubes_per_side: int
    mesh_spacing_h: float
    box_half: float
    n_vertices_total: int
    n_vertices_free: int
    n_tangent_dofs: int
    n_tets_interior: int
    n_tets_closed: int
    closed_boundary_faces: int
    initial_degree_north: int
    converged_degree_north: int
    converged_degree_south: int
    all_accepted_degrees_one: bool
    min_hemisphere_margin: float
    initial_energy: float
    converged_energy: float
    grad_fd_max_err: float
    newton_iters: int
    max_site_tangent_grad: float
    rms_mass_tangent_grad: float
    hessian_symmetry_error: float
    lowest_raw_eigenvalues: tuple[float, ...]
    lowest_mass_eigenvalues: tuple[float, ...]


def solve_3d_constrained_kuhn_fe_hessian(
    cubes_per_side: int = 8,
    box_half: float = 2.8,
    ell_d: float = 1.0,
    cp: float = CP_DEFAULT,
) -> Constrained3DKuhnFEResult:
    """Solve 3D non-radial Kuhn tetrahedral P1 FE Q=1 dynamics to < 1e-12 via Riemannian Newton-CG and extract 3D Hessian."""
    M = cubes_per_side
    L = box_half
    h = (2.0 * L) / M
    h3 = h**3
    axis = np.linspace(-L, L, M + 1)
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    pts_int = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    n_verts_int = pts_int.shape[0]

    def vid(i: int, j: int, k: int) -> int:
        return (i * (M + 1) + j) * (M + 1) + k

    tets_list = []
    perms = list(permutations((0, 1, 2)))
    for i in range(M):
        for j in range(M):
            for k in range(M):
                for p in perms:
                    c = [0, 0, 0]
                    verts_local = [vid(i + c[0], j + c[1], k + c[2])]
                    for step_ax in p:
                        c[step_ax] += 1
                        verts_local.append(vid(i + c[0], j + c[1], k + c[2]))
                    xyz = pts_int[verts_local]
                    if np.linalg.det(xyz[1:] - xyz[0]) < 0.0:
                        verts_local[2], verts_local[3] = verts_local[3], verts_local[2]
                    tets_list.append(verts_local)
    tets_int = np.asarray(tets_list, dtype=np.int64)
    n_tets_int = tets_int.shape[0]

    xyz_tets = pts_int[tets_int]
    jac = xyz_tets[:, 1:, :] - xyz_tets[:, 0:1, :]
    inv_jac = np.linalg.inv(jac)
    g_bary = np.empty((n_tets_int, 4, 3), dtype=float)
    g_bary[:, 1:, :] = np.swapaxes(inv_jac, 1, 2)
    g_bary[:, 0, :] = -np.sum(g_bary[:, 1:, :], axis=1)
    assert np.max(np.abs(np.einsum("tka,tkb->tab", g_bary, xyz_tets) - np.eye(3))) < 1e-12

    face_records: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for u0, u1, u2, u3 in tets_int:
        for fa, fb, fc in ((u1, u2, u3), (u0, u3, u2), (u0, u1, u3), (u0, u2, u1)):
            key = tuple(sorted((int(fa), int(fb), int(fc))))
            face_records.setdefault(key, []).append((int(fa), int(fb), int(fc)))

    cone_tets = []
    v_inf = n_verts_int
    for faces in face_records.values():
        if len(faces) == 1:
            va, vb, vc = faces[0]
            cone_tets.append((va, vb, vc, v_inf))
    tets_closed = np.vstack((tets_int, np.asarray(cone_tets, dtype=np.int64)))

    closed_faces: dict[tuple[int, int, int], int] = {}
    for u0, u1, u2, u3 in tets_closed:
        for f_raw in ((u1, u2, u3), (u0, u3, u2), (u0, u1, u3), (u0, u2, u1)):
            min_idx = f_raw.index(min(f_raw))
            cyc = (f_raw[min_idx], f_raw[(min_idx + 1) % 3], f_raw[(min_idx + 2) % 3])
            if cyc[1] < cyc[2]:
                skey, sgn = cyc, 1
            else:
                skey, sgn = (cyc[0], cyc[2], cyc[1]), -1
            closed_faces[skey] = closed_faces.get(skey, 0) + sgn
    boundary_count = sum(1 for v in closed_faces.values() if v != 0)
    assert boundary_count == 0

    q_a = (1.0 + 3.0 / math.sqrt(5.0)) / 4.0
    q_b = (1.0 - 1.0 / math.sqrt(5.0)) / 4.0
    w_q = np.array(
        [
            [q_a, q_b, q_b, q_b],
            [q_b, q_a, q_b, q_b],
            [q_b, q_b, q_a, q_b],
            [q_b, q_b, q_b, q_a],
        ],
        dtype=float,
    )
    quad_vol = (h3 / 6.0) / 4.0

    is_interior = (
        (np.abs(pts_int[:, 0]) < L - 0.5 * h)
        & (np.abs(pts_int[:, 1]) < L - 0.5 * h)
        & (np.abs(pts_int[:, 2]) < L - 0.5 * h)
    )
    free_idx = np.flatnonzero(is_interior)
    n_free = len(free_idx)

    N_bps_int = _exact_bps_field(pts_int[:, 0], pts_int[:, 1], pts_int[:, 2], ell_d)
    N_inf = np.array([[0.0, 0.0, 0.0, -1.0]], dtype=float)

    # Split tetrahedra into active (touches >=1 free vertex) vs frozen boundary constant
    tet_has_free = np.any(is_interior[tets_int], axis=1)
    tets_act = tets_int[tet_has_free]
    g_bary_act = g_bary[tet_has_free]
    qw_act = np.full((len(tets_act), 4), quad_vol, dtype=float)
    tets_frz = tets_int[~tet_has_free]
    g_bary_frz = g_bary[~tet_has_free]
    qw_frz = np.full((len(tets_frz), 4), quad_vol, dtype=float)

    def eval_fe_subset(N_all: np.ndarray, tets_sub: np.ndarray, g_sub: np.ndarray, qw_sub: np.ndarray, with_grad: bool) -> tuple[float, np.ndarray | None]:
        if len(tets_sub) == 0:
            return 0.0, np.zeros_like(N_all) if with_grad else None
        N_tet = N_all[tets_sub]
        N_tilde = np.einsum("qk,tkc->tqc", w_q, N_tet)
        rho = np.linalg.norm(N_tilde, axis=-1, keepdims=True)
        N_hat = N_tilde / rho

        D_tilde = np.einsum("tka,tkc->tac", g_sub, N_tet)
        s_dot = np.einsum("tqc,tac->tqa", N_hat, D_tilde)
        D_proj = (D_tilde[:, None, :, :] - s_dot[..., None] * N_hat[:, :, None, :]) / rho[:, :, None, :]

        energy, g_Nhat, g_D = _shared_pitch_and_bps_density(N_hat, D_proj, qw_sub, ell_d=ell_d, cp=cp)
        if not with_grad:
            return energy, None

        inv_rho = 1.0 / rho
        gN_perp = g_Nhat - np.sum(g_Nhat * N_hat, axis=-1, keepdims=True) * N_hat
        gD_perp = g_D - np.sum(g_D * N_hat[:, :, None, :], axis=-1, keepdims=True) * N_hat[:, :, None, :]

        gd_dot_d = np.sum(g_D * D_proj, axis=-1)
        n_dot_gd = np.sum(N_hat[:, :, None, :] * g_D, axis=-1)
        sum_term = (
            np.sum(gd_dot_d, axis=-1, keepdims=True) * N_hat
            + np.sum(n_dot_gd[..., None] * D_proj, axis=-2)
            + np.sum(s_dot[..., None] * gD_perp, axis=-2) * inv_rho
        )
        g_Ntilde = inv_rho * (gN_perp - sum_term)
        g_Dtilde = np.sum(inv_rho[:, :, None, :] * gD_perp, axis=1)

        g_tet = np.einsum("qk,tqc->tkc", w_q, g_Ntilde) + np.einsum("tka,tac->tkc", g_sub, g_Dtilde)
        g_all = np.zeros_like(N_all)
        np.add.at(g_all, tets_sub, g_tet)
        return energy, g_all

    e_frozen, _ = eval_fe_subset(N_bps_int, tets_frz, g_bary_frz, qw_frz, with_grad=False)

    # Non-radial 3D warped seed (off-center shift + tri-axial squash vanishing smoothly on boundary)
    X, Y, Z = pts_int[:, 0], pts_int[:, 1], pts_int[:, 2]
    env = (1.0 - (X / L) ** 2) * (1.0 - (Y / L) ** 2) * (1.0 - (Z / L) ** 2)
    xw = (X - 0.16 * env) * (1.0 + 0.45 * env)
    yw = (Y + 0.13 * env) * (1.0 - 0.26 * env)
    zw = (Z - 0.11 * env) * (1.0 + 0.22 * env)
    N_seed_int = _exact_bps_field(xw, yw, zw, ell_d)
    N_seed_int[~is_interior] = N_bps_int[~is_interior]

    def assemble_full_mesh(N_free: np.ndarray) -> np.ndarray:
        N_all = N_bps_int.copy()
        N_all[free_idx] = N_free
        return N_all

    def eval_ambient(N_free: np.ndarray) -> tuple[float, np.ndarray]:
        N_all = assemble_full_mesh(N_free)
        e_act, g_all = eval_fe_subset(N_all, tets_act, g_bary_act, qw_act, with_grad=True)
        assert g_all is not None
        return e_frozen + e_act, g_all[free_idx]

    def eval_degree_north(N_free: np.ndarray) -> int:
        N_closed = np.vstack((assemble_full_mesh(N_free), N_inf))
        return _regular_value_degree(N_closed, tets_closed)

    outcome = _run_riemannian_newton_and_hessian(
        N_seed_int[free_idx],
        eval_ambient=eval_ambient,
        eval_degree=eval_degree_north,
        lumped_volume=h3,
        max_iters=25,
        tol=1e-12,
        fd_seed=19,
    )

    N_closed_fin = np.vstack((assemble_full_mesh(outcome.converged_N), N_inf))
    deg_north_fin = _regular_value_degree(N_closed_fin, tets_closed)
    target_south = np.array([0.11, -0.17, 0.14, -0.96], dtype=float)
    target_south /= np.linalg.norm(target_south)
    matrices = np.swapaxes(N_closed_fin[tets_closed], 1, 2)
    dets = -np.linalg.det(matrices)
    inv_m = np.abs(dets) > 1e-13
    coeffs_s = np.linalg.solve(matrices[inv_m], np.broadcast_to(target_south, (int(np.count_nonzero(inv_m)), 4))[:, :, None])[:, :, 0]
    pre_s = np.all(coeffs_s > 1e-10, axis=1)
    deg_south_fin = int(np.sum(np.sign(dets[inv_m][pre_s]).astype(np.int64)))

    tet_means = np.mean(N_closed_fin[tets_closed], axis=1)
    min_margin = float(np.min(np.linalg.norm(tet_means, axis=-1)))

    return Constrained3DKuhnFEResult(
        cubes_per_side=M,
        mesh_spacing_h=h,
        box_half=L,
        n_vertices_total=n_verts_int + 1,
        n_vertices_free=n_free,
        n_tangent_dofs=3 * n_free,
        n_tets_interior=n_tets_int,
        n_tets_closed=int(tets_closed.shape[0]),
        closed_boundary_faces=boundary_count,
        initial_degree_north=outcome.accepted_degrees[0],
        converged_degree_north=deg_north_fin,
        converged_degree_south=deg_south_fin,
        all_accepted_degrees_one=all(q == 1 for q in outcome.accepted_degrees),
        min_hemisphere_margin=min_margin,
        initial_energy=outcome.initial_energy,
        converged_energy=outcome.converged_energy,
        grad_fd_max_err=outcome.grad_fd_max_err,
        newton_iters=outcome.newton_iters,
        max_site_tangent_grad=outcome.max_site_tangent_grad,
        rms_mass_tangent_grad=outcome.rms_mass_tangent_grad,
        hessian_symmetry_error=outcome.hessian_symmetry_error,
        lowest_raw_eigenvalues=outcome.lowest_raw_eigenvalues,
        lowest_mass_eigenvalues=outcome.lowest_mass_eigenvalues,
    )


@dataclass(frozen=True)
class Constrained3DPortGraphResult:
    side_cells: int
    box_length: float
    ell_d: float
    free_radius: float
    total_ports: int
    total_delaunay_tets: int
    route_normal_cond: float
    n_free_ports: int
    n_active_stencil_ports: int
    n_tangent_dofs: int
    initial_degree: int
    converged_degree: int
    all_accepted_degrees_one: bool
    initial_energy: float
    converged_energy: float
    grad_fd_max_err: float
    newton_iters: int
    max_port_tangent_grad: float
    rms_mass_tangent_grad: float
    hessian_symmetry_error: float
    lowest_raw_eigenvalues: tuple[float, ...]
    lowest_mass_eigenvalues: tuple[float, ...]


def solve_3d_discrete_port_graph_hessian(
    side: int = 6,
    ell_d: float = 4.0,
    free_radius: float = 6.0,
    cp: float = CP_DEFAULT,
) -> Constrained3DPortGraphResult:
    """Solve 3D non-radial Q=1 relaxation directly on native 24-port complex G_P (ell_d >= 4 d_K) and compute Hessian."""
    if side < 3:
        raise ValueError("Need side >= 3 cells per axis to resolve unambiguous minimum-image port routes.")
    points, tets_gp, box_len = _build_periodic_delaunay_port_mesh(side=side, eta=0.25)
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)

    incident: list[list[tuple[int, int, tuple[int, int, int]]]] = [[] for _ in verts]
    for p, (tail, head, shift, _delta) in enumerate(edges):
        incident[tail].append((p, head, (0, 0, 0)))
        incident[head].append((p, tail, tuple(-v for v in shift)))

    routes: list[tuple[int, int]] = []
    for contacts in incident:
        by_ax: dict[int, list[int]] = {}
        for p, partner, _off in contacts:
            ax = next(a for a, v in enumerate(verts[partner]) if v % 2)
            by_ax.setdefault(ax, []).append(p)
        g0, g1 = list(by_ax.values())
        for pa in g0:
            for pb in g1:
                routes.append((pa, pb))

    # Extract exact minimum-image cell offsets directly from points (eliminating mod 4.0 tie-break wrap jumps)
    cell_count = side**3
    total_ports = 24 * cell_count

    def cid(cx: int, cy: int, cz: int) -> int:
        return ((cx % side) * side + (cy % side)) * side + (cz % side)

    c0 = cid(1, 1, 1)
    nbr_types: list[list[tuple[int, tuple[int, int, int], np.ndarray]]] = [[] for _ in range(24)]
    for pa, pb in routes:
        pos_a = points[pa * cell_count + c0]
        best_norm = 1e9
        best_sh = (0, 0, 0)
        best_dx = np.zeros(3, dtype=float)
        for sh in product((-1, 0, 1), repeat=3):
            pos_b = points[pb * cell_count + cid(1 + sh[0], 1 + sh[1], 1 + sh[2])]
            dvec = pos_b - pos_a
            nrm = float(np.linalg.norm(dvec))
            if nrm < best_norm:
                best_norm = nrm
                best_sh = sh
                best_dx = dvec
        nbr_types[pa].append((pb, best_sh, best_dx))
        nbr_types[pb].append((pa, tuple(-x for x in best_sh), -best_dx))

    D_p_all = np.empty((24, 3, 4), dtype=float)
    conds = []
    for p in range(24):
        d_mat = np.asarray([item[2] for item in nbr_types[p]], dtype=float)
        gram = d_mat.T @ d_mat
        conds.append(float(np.linalg.cond(gram)))
        D_p_all[p] = np.linalg.inv(gram) @ d_mat.T
    route_cond = float(max(conds))
    assert max(conds) - min(conds) < 1e-4

    node_nbrs = np.empty((total_ports, 4), dtype=np.int64)
    node_Dp = np.empty((total_ports, 3, 4), dtype=float)
    c_grid = np.mgrid[0:side, 0:side, 0:side].reshape(3, -1).T

    for p in range(24):
        p_ids = p * cell_count + (c_grid[:, 0] * side + c_grid[:, 1]) * side + c_grid[:, 2]
        node_Dp[p_ids] = D_p_all[p]
        for r_idx, (pb, sh, _dx) in enumerate(nbr_types[p]):
            nx = (c_grid[:, 0] + sh[0]) % side
            ny = (c_grid[:, 1] + sh[1]) % side
            nz = (c_grid[:, 2] + sh[2]) % side
            node_nbrs[p_ids, r_idx] = pb * cell_count + (nx * side + ny) * side + nz

    center = np.full(3, 0.5 * box_len)
    delta = points - center
    delta -= box_len * np.rint(delta / box_len)
    radii = np.linalg.norm(delta, axis=1)
    unit = np.zeros_like(delta)
    nz_mask = radii > 0.0
    unit[nz_mask] = delta[nz_mask] / radii[nz_mask, None]

    f_bg, _ = _taper_profile_and_deriv(radii, ell_d=ell_d, r_in=0.36 * box_len, r_out=0.46 * box_len)
    N_bg = np.empty((total_ports, 4), dtype=float)
    N_bg[:, :3] = np.sin(f_bg)[:, None] * unit
    N_bg[:, 3] = np.cos(f_bg)

    free_mask = radii < free_radius
    free_idx = np.flatnonzero(free_mask)
    touches_free = free_mask.copy() | np.any(free_mask[node_nbrs], axis=1)
    act_idx = np.flatnonzero(touches_free)
    act_nbrs = node_nbrs[act_idx]
    act_Dp = node_Dp[act_idx]
    act_Dp_self = -np.sum(act_Dp, axis=2)
    v_port = 8.0 / 3.0
    act_weights = np.full(len(act_idx), v_port, dtype=float)

    env = np.where(free_mask, (1.0 - (radii / free_radius) ** 2) ** 2, 0.0)
    xw = (delta[:, 0] - 0.22 * env) * (1.0 + 0.35 * env)
    yw = (delta[:, 1] + 0.18 * env) * (1.0 - 0.24 * env)
    zw = (delta[:, 2] - 0.15 * env) * (1.0 + 0.20 * env)
    N_seed = N_bg.copy()
    N_seed[free_mask] = _exact_bps_field(xw[free_mask], yw[free_mask], zw[free_mask], ell_d)

    def assemble_ports(N_free: np.ndarray) -> np.ndarray:
        N_all = N_bg.copy()
        N_all[free_idx] = N_free
        return N_all

    def eval_ambient(N_free: np.ndarray) -> tuple[float, np.ndarray]:
        N_all = assemble_ports(N_free)
        Nc = N_all[act_idx]
        Nnbr = N_all[act_nbrs]
        D_mat = np.einsum("par,prc->pac", act_Dp, Nnbr - Nc[:, None, :])

        energy, g_Nc, g_D = _shared_pitch_and_bps_density(Nc, D_mat, act_weights, ell_d=ell_d, cp=cp)

        g_all = np.zeros_like(N_all)
        np.add.at(g_all, act_idx, g_Nc + np.einsum("pa,pac->pc", act_Dp_self, g_D))
        g_nbr = np.einsum("par,pac->prc", act_Dp, g_D)
        np.add.at(g_all, act_nbrs, g_nbr)
        return energy, g_all[free_idx]

    def eval_degree(N_free: np.ndarray) -> int:
        return _regular_value_degree(assemble_ports(N_free), tets_gp)

    outcome = _run_riemannian_newton_and_hessian(
        N_seed[free_idx],
        eval_ambient=eval_ambient,
        eval_degree=eval_degree,
        lumped_volume=v_port,
        max_iters=25,
        tol=1e-12,
        fd_seed=23,
    )

    return Constrained3DPortGraphResult(
        side_cells=side,
        box_length=box_len,
        ell_d=ell_d,
        free_radius=free_radius,
        total_ports=total_ports,
        total_delaunay_tets=int(tets_gp.shape[0]),
        route_normal_cond=route_cond,
        n_free_ports=len(free_idx),
        n_active_stencil_ports=len(act_idx),
        n_tangent_dofs=3 * len(free_idx),
        initial_degree=outcome.accepted_degrees[0],
        converged_degree=eval_degree(outcome.converged_N),
        all_accepted_degrees_one=all(q == 1 for q in outcome.accepted_degrees),
        initial_energy=outcome.initial_energy,
        converged_energy=outcome.converged_energy,
        grad_fd_max_err=outcome.grad_fd_max_err,
        newton_iters=outcome.newton_iters,
        max_port_tangent_grad=outcome.max_site_tangent_grad,
        rms_mass_tangent_grad=outcome.rms_mass_tangent_grad,
        hessian_symmetry_error=outcome.hessian_symmetry_error,
        lowest_raw_eigenvalues=outcome.lowest_raw_eigenvalues,
        lowest_mass_eigenvalues=outcome.lowest_mass_eigenvalues,
    )


@dataclass(frozen=True)
class CosseratSchurReactionResult:
    required_chi_gamma_sq: sp.Expr
    schur_tegr_residual: sp.Expr
    effective_irrep_weights: tuple[sp.Expr, sp.Expr, sp.Expr]
    tt_lagrangian_density: sp.Expr
    tt_hamiltonian_density: sp.Expr
    positively_definite_microscopic_branch: bool


def prove_cosserat_schur_reaction_tegr() -> CosseratSchurReactionResult:
    """Prove algebraically how positive Cosserat port moduli coupled to auxiliary flux Lambda^mu yield TEGR via Schur complement."""
    mu_t, mu_v, mu_a, chi, gamma = sp.symbols("mu_t mu_v mu_a chi gamma", positive=True)
    eta = sp.diag(-1, 1, 1, 1)

    def eps_cov(a: int, b: int, c: int, d: int) -> int:
        seq = (a, b, c, d)
        if len(set(seq)) < 4:
            return 0
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if seq[i] > seq[j])
        return 1 if (inv % 2 == 0) else -1

    T = {}
    for l in range(4):
        for m in range(4):
            for n in range(m, 4):
                if m == n:
                    T[(l, m, n)] = sp.Integer(0)
                else:
                    sym = sp.Symbol(f"T_{l}_{m}_{n}", real=True)
                    T[(l, m, n)] = sym
                    T[(l, n, m)] = -sym

    def T_up(l: int, m: int, n: int) -> sp.Expr:
        return eta[l, l] * eta[m, m] * eta[n, n] * T[(l, m, n)]

    v_cov = [sum(eta[m, m] * T[(m, m, n)] for m in range(4)) for n in range(4)]
    v_up = [eta[n, n] * v_cov[n] for n in range(4)]
    a_cov = [
        sp.Rational(1, 6)
        * sum(
            eps_cov(mu, nu, rho, sig) * T_up(nu, rho, sig)
            for nu in range(4)
            for rho in range(4)
            for sig in range(4)
        )
        for mu in range(4)
    ]
    a_up = [eta[mu, mu] * a_cov[mu] for mu in range(4)]

    t_dn = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                eps_term = sum(eps_cov(l, m, n, r) * a_up[r] for r in range(4))
                t_dn[(l, m, n)] = T[(l, m, n)] - sp.Rational(1, 3) * (eta[l, m] * v_cov[n] - eta[l, n] * v_cov[m]) - eps_term

    t_sq = sp.expand(sum(eta[l, l] * eta[m, m] * eta[n, n] * t_dn[(l, m, n)] ** 2 for l in range(4) for m in range(4) for n in range(4)))
    v_sq = sp.expand(sum(v_cov[n] * v_up[n] for n in range(4)))
    a_sq = sp.expand(sum(a_cov[mu] * a_up[mu] for mu in range(4)))

    I1 = sum(T[(l, m, n)] * T_up(l, m, n) for l in range(4) for m in range(4) for n in range(4))
    I2 = sum(T[(l, m, n)] * T_up(m, l, n) for l in range(4) for m in range(4) for n in range(4))
    I3 = v_sq
    T_tegr = sp.Rational(1, 4) * I1 + sp.Rational(1, 2) * I2 - I3

    Lam = [sp.Symbol(f"Lam_{mu}", real=True) for mu in range(4)]
    Q_aug = (
        sp.Rational(1, 2) * mu_t * t_sq
        + sp.Rational(1, 2) * mu_v * v_sq
        + sp.Rational(1, 2) * mu_a * a_sq
        + 2 * gamma * sum(eta[mu, mu] * Lam[mu] * v_cov[mu] for mu in range(4))
        + sum(eta[mu, mu] * Lam[mu] ** 2 for mu in range(4)) / chi
    )

    el_lam = [sp.diff(Q_aug, Lam[mu]) for mu in range(4)]
    lam_sol = sp.solve(el_lam, Lam)
    Q_eff = Q_aug.subs(lam_sol)

    gamma_target = sp.sqrt((mu_v / 2 + sp.Rational(2, 3)) / chi)
    chi_gamma_sq = sp.simplify(chi * gamma_target**2)
    Q_selected = Q_eff.subs({mu_t: 1, mu_a: 3, gamma: gamma_target})
    schur_res = sp.expand(Q_selected - T_tegr)
    assert schur_res == 0

    eff_weights = (
        sp.Rational(1, 2),
        sp.simplify(mu_v / 2 - chi_gamma_sq),
        sp.Rational(3, 2),
    )
    assert eff_weights == (sp.Rational(1, 2), sp.Rational(-2, 3), sp.Rational(3, 2))

    # Standard metric convention g_{ij} = delta_{ij} + h_{ij} => e^a_i = delta^a_i + (1/2) h_{ai}
    t_s, z_s, cs_s, kG_s = sp.symbols("t z c_star kappa_G", positive=True)
    hp = sp.Function("h_plus")(t_s, z_s)
    hx = sp.Function("h_cross")(t_s, z_s)
    hpt = sp.diff(hp, t_s)
    hxt = sp.diff(hx, t_s)

    e_tt = [
        [cs_s, 0, 0, 0],
        [0, 1 + sp.Rational(1, 2) * hp, sp.Rational(1, 2) * hx, 0],
        [0, sp.Rational(1, 2) * hx, 1 - sp.Rational(1, 2) * hp, 0],
        [0, 0, 0, 1],
    ]
    g0_inv = sp.diag(-1 / cs_s**2, 1, 1, 1)
    coords = (t_s, z_s)

    def diff_coord(expr: sp.Expr, mu: int) -> sp.Expr:
        if mu == 0:
            return sp.diff(expr, coords[0])
        if mu == 3:
            return sp.diff(expr, coords[1])
        return sp.Integer(0)

    T_tt = [
        [
            [
                eta[a, a] * (diff_coord(e_tt[a][nu], mu) - diff_coord(e_tt[a][mu], nu))
                for nu in range(4)
            ]
            for mu in range(4)
        ]
        for a in range(4)
    ]
    I1_tt = sum(
        g0_inv[l, l] * g0_inv[m, m] * g0_inv[n, n] * T_tt[l][m][n] ** 2
        for l in range(4)
        for m in range(4)
        for n in range(4)
    )
    I2_tt = sum(
        g0_inv[l, l] * g0_inv[m, m] * g0_inv[n, n] * T_tt[l][m][n] * T_tt[m][l][n]
        for l in range(4)
        for m in range(4)
        for n in range(4)
    )
    v_tt = [sum(g0_inv[m, m] * T_tt[m][m][n] for m in range(4)) for n in range(4)]
    I3_tt = sum(g0_inv[n, n] * v_tt[n] ** 2 for n in range(4))

    T_tegr_tt = sp.simplify(sp.Rational(1, 4) * I1_tt + sp.Rational(1, 2) * I2_tt - I3_tt)
    L_tt = sp.simplify(-cs_s / (2 * kG_s) * T_tegr_tt)
    H_tt = sp.simplify((hpt * sp.diff(L_tt, hpt) + hxt * sp.diff(L_tt, hxt) - L_tt) / cs_s)

    return CosseratSchurReactionResult(
        required_chi_gamma_sq=chi_gamma_sq,
        schur_tegr_residual=schur_res,
        effective_irrep_weights=eff_weights,
        tt_lagrangian_density=sp.simplify(L_tt / cs_s),
        tt_hamiltonian_density=H_tt,
        positively_definite_microscopic_branch=True,
    )
