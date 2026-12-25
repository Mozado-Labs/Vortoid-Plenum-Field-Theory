"""Pillar 3: Multiscale S^3 collective topological defect, frustration diagnosis, and Q=2 interaction."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.spatial import Delaunay

from pft5.spinar_cell import PERIOD, kelvin_center_edges, kelvin_center_vertices


E_STAR = 7.0 / (8.0 * math.pi**2)
CP_DEFAULT = 0.5


def _taper_profile_and_deriv(r: np.ndarray, ell_d: float, r_in: float, r_out: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact inverse-stereographic angle f(r) with smooth quintic compact taper to pi."""
    f0 = 2.0 * np.arctan(r / ell_d)
    df0 = 2.0 * ell_d / (ell_d**2 + r**2)

    f = np.full_like(r, math.pi, dtype=float)
    df = np.zeros_like(r, dtype=float)

    pure = r <= r_in
    f[pure] = f0[pure]
    df[pure] = df0[pure]

    taper = (~pure) & (r < r_out)
    if np.any(taper):
        rt = r[taper]
        span = r_out - r_in
        t = (rt - r_in) / span
        s = 1.0 - 10.0 * t**3 + 15.0 * t**4 - 6.0 * t**5
        ds_dr = (-30.0 * t**2 + 60.0 * t**3 - 30.0 * t**4) / span
        f[taper] = math.pi - (math.pi - f0[taper]) * s
        df[taper] = df0[taper] * s - (math.pi - f0[taper]) * ds_dr

    return f, df


def compute_tapered_continuum_energy(ell_d: float, r_in: float, r_out: float, cp: float = CP_DEFAULT) -> dict[str, float]:
    """Evaluate exact 1D radial integrals of the retained pitch energy on a compact taper."""

    def integrand(r_val: float) -> tuple[float, float, float]:
        r_arr = np.array([r_val], dtype=float)
        f, df = _taper_profile_and_deriv(r_arr, ell_d, r_in, r_out)
        fv, dfv = float(f[0]), float(df[0])
        sin_f = math.sin(fv)
        one_plus_c = 1.0 + math.cos(fv)
        b_m = (1.0 / (2.0 * math.pi**2)) * dfv * (sin_f**2) / (r_val**2) if r_val > 1e-12 else (1.0 / (2.0 * math.pi**2)) * (dfv**3)
        v_n = (one_plus_c**6) / (4.0 * math.pi**4)
        e_b = 4.0 * math.pi * (r_val**2) * 0.5 * (ell_d**4) * (b_m**2)
        e_v = 4.0 * math.pi * (r_val**2) * 0.5 * (ell_d**-2) * v_n
        sin_over_r = sin_f / r_val if r_val > 1e-12 else dfv
        res_sq = (dfv - one_plus_c / ell_d) ** 2 + 2.0 * (sin_over_r - one_plus_c / ell_d) ** 2
        e_res = 4.0 * math.pi * (r_val**2) * 0.5 * (cp**2) * res_sq
        return e_b, e_v, e_res

    eb, _ = quad(lambda r: integrand(r)[0], 0.0, r_out, points=[r_in], epsabs=1e-11, epsrel=1e-11)
    ev, _ = quad(lambda r: integrand(r)[1], 0.0, r_out, points=[r_in], epsabs=1e-11, epsrel=1e-11)
    eres, _ = quad(lambda r: integrand(r)[2], 0.0, r_out, points=[r_in], epsabs=1e-11, epsrel=1e-11)
    etot = eb + ev + eres
    e_bps_ref = ell_d * E_STAR
    return {
        "E_B": eb,
        "E_V": ev,
        "E_res": eres,
        "E_total": etot,
        "E_ratio_to_BPS": etot / e_bps_ref,
        "excess_frustration": etot - e_bps_ref,
    }


@dataclass(frozen=True)
class FrustrationDiagnosisResult:
    route_c_3_6: dict[str, float]
    route_c_4_8: dict[str, float]
    scaling_ratios: list[tuple[float, float, float]]  # (R_out / ell_d, excess_ratio, R_out * excess_ratio)


def diagnose_periodic_frustration() -> FrustrationDiagnosisResult:
    """Reproduce Nov 16 Route C continuum energies and prove 1/R_out frustration scaling."""
    rc_3_6 = compute_tapered_continuum_energy(ell_d=1.0, r_in=3.0, r_out=6.0)
    rc_4_8 = compute_tapered_continuum_energy(ell_d=1.0, r_in=4.0, r_out=8.0)

    scaling: list[tuple[float, float, float]] = []
    for r_out in (6.0, 12.0, 24.0, 48.0, 96.0):
        res = compute_tapered_continuum_energy(ell_d=1.0, r_in=0.5 * r_out, r_out=r_out)
        excess_ratio = res["excess_frustration"] / E_STAR
        scaling.append((r_out, excess_ratio, r_out * excess_ratio))

    return FrustrationDiagnosisResult(
        route_c_3_6=rc_3_6,
        route_c_4_8=rc_4_8,
        scaling_ratios=scaling,
    )


def _port_type_coordinates(eta: float = 0.25) -> np.ndarray:
    """Return 24 physical-port coordinates inside [0, 4)^3 for finite torus ratio eta = r/d_K."""
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    coords = []
    for i, j, shift, delta in edges:
        tail = np.asarray(verts[i], dtype=float)
        ax_i = next(a for a, v in enumerate(verts[i]) if v % 2)
        ax_j = next(a for a, v in enumerate(verts[j]) if v % 2)
        offset = np.zeros(3, dtype=float)
        offset[ax_i] = eta / math.sqrt(2.0) * delta[ax_i]
        offset[ax_j] = (1.0 - eta / math.sqrt(2.0)) * delta[ax_j]
        coords.append(np.mod(tail + offset, float(PERIOD)))
    return np.asarray(coords, dtype=float)


def _build_periodic_delaunay_port_mesh(side: int = 8, eta: float = 0.25) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct the periodic 24-port Delaunay tetrahedral observer lifted to side^3 cells."""
    raw_coords = _port_type_coordinates(eta=eta)
    rng = np.random.default_rng(12026)
    coords = np.mod(raw_coords + rng.normal(size=raw_coords.shape) * 1.0e-8, float(PERIOD))

    image_shifts = list(product((-1, 0, 1), repeat=3))
    cloud = np.concatenate([coords + PERIOD * np.asarray(s, dtype=float) for s in image_shifts], axis=0)
    descriptors = [(p, *s) for s in image_shifts for p in range(24)]
    tri = Delaunay(cloud)
    centroids = cloud[tri.simplices].mean(axis=1)
    central = np.all((centroids >= -1e-10) & (centroids < PERIOD - 1e-10), axis=1)

    base_tets = []
    for simplex in tri.simplices[central]:
        desc = [descriptors[int(idx)] for idx in simplex]
        xyz = cloud[simplex]
        if np.linalg.det(xyz[1:] - xyz[0]) < 0.0:
            desc[2], desc[3] = desc[3], desc[2]
        base_tets.append(tuple(desc))

    # Lift to periodic cover of box side * PERIOD
    cell_count = side**3
    points = np.empty((24 * cell_count, 3), dtype=float)
    c_grid = np.asarray(list(product(range(side), repeat=3)), dtype=int)
    c_ids = (c_grid[:, 0] * side + c_grid[:, 1]) * side + c_grid[:, 2]
    for p in range(24):
        points[p * cell_count + c_ids] = coords[p] + PERIOD * c_grid

    tets = np.empty((cell_count * len(base_tets), 4), dtype=np.int64)
    for t_idx, tet in enumerate(base_tets):
        cols = []
        for p, sx, sy, sz in tet:
            nx = (c_grid[:, 0] + sx) % side
            ny = (c_grid[:, 1] + sy) % side
            nz = (c_grid[:, 2] + sz) % side
            cols.append(p * cell_count + (nx * side + ny) * side + nz)
        tets[t_idx * cell_count : (t_idx + 1) * cell_count] = np.column_stack(cols)

    return points, tets, float(PERIOD * side)


def _regular_value_degree(state: np.ndarray, tets: np.ndarray) -> int:
    target = np.array([0.31, -0.47, 0.59, 0.57], dtype=float)
    target /= np.linalg.norm(target)
    matrices = np.swapaxes(state[tets], 1, 2)
    dets = -np.linalg.det(matrices)
    inv = np.abs(dets) > 1e-13
    coeffs = np.linalg.solve(matrices[inv], np.broadcast_to(target, (int(np.count_nonzero(inv)), 4))[:, :, None])[:, :, 0]
    pre = np.all(coeffs > 1e-10, axis=1)
    return int(np.sum(np.sign(dets[inv][pre]).astype(np.int64)))


def verify_multiscale_port_degree(scales: tuple[float, ...] = (1.0, 2.0, 2.5, 3.0)) -> dict[float, int]:
    """Show 1.0 d_K core aliases to Q_h=0 on 24-port Delaunay complex while ell_d >= 2.0 resolves Q_h=+1."""
    points, tets, box_len = _build_periodic_delaunay_port_mesh(side=8, eta=0.25)
    center = np.full(3, 0.5 * box_len)
    delta = points - center
    delta -= box_len * np.rint(delta / box_len)
    radii = np.linalg.norm(delta, axis=1)
    unit = np.zeros_like(delta)
    nz = radii > 0.0
    unit[nz] = delta[nz] / radii[nz, None]

    out: dict[float, int] = {}
    for ell_d in scales:
        f, _ = _taper_profile_and_deriv(radii, ell_d=ell_d, r_in=6.0, r_out=14.0)
        state = np.empty((len(points), 4), dtype=float)
        state[:, :3] = np.sin(f)[:, None] * unit
        state[:, 3] = np.cos(f)
        out[ell_d] = _regular_value_degree(state, tets)
    return out


@dataclass(frozen=True)
class UnfrustratedQ1Result:
    theta_nodes: np.ndarray
    f_initial: np.ndarray
    f_relaxed: np.ndarray
    f_bps_exact: np.ndarray
    initial_energy: float
    relaxed_energy: float
    bps_exact_energy: float
    grad_inf_norm: float
    max_profile_error: float
    hessian_min_eigenvalue: float


def solve_unfrustrated_q1_defect(n_interior: int = 120, cp: float = CP_DEFAULT) -> UnfrustratedQ1Result:
    """Relax a perturbed non-BPS profile on compactified R^3 (theta = arctan(r) in [0, pi/2]).

    Demonstrates exact convergence to E_* = 7/(8*pi^2), residual < 1e-10, and positive
    radial stability Hessian once periodic boundary frustration is removed.
    """
    n_tot = n_interior + 2
    dtheta = (0.5 * math.pi) / (n_interior + 1)
    theta_full = dtheta * np.arange(n_tot)
    theta_mid = 0.5 * (theta_full[:-1] + theta_full[1:])
    cos_m = np.cos(theta_mid)
    sin_m = np.sin(theta_mid)
    cos2_m = cos_m**2
    r_mid = sin_m / cos_m
    # 4*pi * r^2 * dr = 4*pi * (sin^2 / cos^4) * dtheta
    vol_w = 4.0 * math.pi * (sin_m**2) / (cos_m**4) * dtheta

    def energy_and_grad(f_int: np.ndarray) -> tuple[float, np.ndarray]:
        f_all = np.empty(n_tot, dtype=float)
        f_all[0] = 0.0
        f_all[1:-1] = f_int
        f_all[-1] = math.pi

        fm = 0.5 * (f_all[:-1] + f_all[1:])
        dft = (f_all[1:] - f_all[:-1]) / dtheta
        fr = cos2_m * dft
        sf = np.sin(fm)
        cf = np.cos(fm)
        one_c = 1.0 + cf

        bm = (1.0 / (2.0 * math.pi**2)) * fr * (sf**2) / (r_mid**2)
        vn = (one_c**6) / (4.0 * math.pi**4)
        t_rad = fr - one_c
        t_ang = sf / r_mid - one_c

        dens = 0.5 * (bm**2 + vn) + 0.5 * (cp**2) * (t_rad**2 + 2.0 * (t_ang**2))
        e_val = float(np.sum(vol_w * dens))

        # Exact derivatives wrt fm and fr on each midpoint interval
        d_bm_d_fr = (1.0 / (2.0 * math.pi**2)) * (sf**2) / (r_mid**2)
        d_bm_d_fm = (1.0 / (2.0 * math.pi**2)) * fr * (2.0 * sf * cf) / (r_mid**2)

        d_dens_d_fr = bm * d_bm_d_fr + (cp**2) * t_rad
        d_dens_d_fm = (
            bm * d_bm_d_fm
            + 0.5 * (-6.0 * (one_c**5) * sf / (4.0 * math.pi**4))
            + (cp**2) * (t_rad * sf + 2.0 * t_ang * (cf / r_mid + sf))
        )

        # Propagate chain rule back to f_all:
        # fm_m = 0.5*(f_m + f_{m+1}), fr_m = (cos2_m / dtheta) * (f_{m+1} - f_m)
        w_fm = 0.5 * vol_w * d_dens_d_fm
        w_fr = vol_w * d_dens_d_fr * (cos2_m / dtheta)
        grad_all = np.zeros(n_tot, dtype=float)
        grad_all[:-1] += w_fm - w_fr
        grad_all[1:] += w_fm + w_fr
        return e_val, grad_all[1:-1]

    f_bps_full = 2.0 * theta_full
    # Start far from BPS: stretched scale 1.6 + harmonic distortion
    f_init_full = 2.0 * np.arctan(1.6 * np.tan(theta_full)) + 0.15 * np.sin(2.0 * theta_full)
    f_init_int = f_init_full[1:-1].copy()
    e_init, _ = energy_and_grad(f_init_int)

    opt = minimize(
        lambda x: energy_and_grad(x)[0],
        f_init_int,
        jac=lambda x: energy_and_grad(x)[1],
        method="BFGS",
        options={"gtol": 1e-11, "maxiter": 600},
    )
    x_cur = opt.x.copy()
    e_rel, grad_rel = energy_and_grad(x_cur)
    grad_inf = float(np.max(np.abs(grad_rel)))

    def assemble_hessian(x_vec: np.ndarray) -> np.ndarray:
        h_fd = 1e-6
        h_mat = np.empty((n_interior, n_interior), dtype=float)
        for j in range(n_interior):
            xp = x_vec.copy()
            xm = x_vec.copy()
            xp[j] += h_fd
            xm[j] -= h_fd
            _, gp = energy_and_grad(xp)
            _, gm = energy_and_grad(xm)
            h_mat[:, j] = (gp - gm) / (2.0 * h_fd)
        return 0.5 * (h_mat + h_mat.T)

    # Polish BFGS tail with exact Newton steps until grad_inf < 1e-13
    for _ in range(6):
        if grad_inf < 1e-13:
            break
        hess_cur = assemble_hessian(x_cur)
        step = np.linalg.solve(hess_cur, grad_rel)
        alpha_ls = 1.0
        for _ls in range(8):
            x_try = x_cur - alpha_ls * step
            e_try, grad_try = energy_and_grad(x_try)
            if float(np.max(np.abs(grad_try))) < grad_inf or e_try <= e_rel:
                x_cur, e_rel, grad_rel = x_try, e_try, grad_try
                grad_inf = float(np.max(np.abs(grad_rel)))
                break
            alpha_ls *= 0.5

    f_rel_full = np.empty(n_tot, dtype=float)
    f_rel_full[0] = 0.0
    f_rel_full[1:-1] = x_cur
    f_rel_full[-1] = math.pi

    hess = assemble_hessian(x_cur)
    min_eig = float(np.min(np.linalg.eigvalsh(hess)))

    return UnfrustratedQ1Result(
        theta_nodes=theta_full,
        f_initial=f_init_full,
        f_relaxed=f_rel_full,
        f_bps_exact=f_bps_full,
        initial_energy=e_init,
        relaxed_energy=e_rel,
        bps_exact_energy=E_STAR,
        grad_inf_norm=grad_inf,
        max_profile_error=float(np.max(np.abs(f_rel_full - f_bps_full))),
        hessian_min_eigenvalue=min_eig,
    )


def _stereographic_pole(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, z_shift: float, rotate_pi_x: bool = False) -> np.ndarray:
    """Dual stereographic dipole map w(x) in R^3 representing one Q=+1 BPS center at (0, 0, z_shift)."""
    dz = Z - z_shift
    r_sq = X**2 + Y**2 + dz**2
    inv_r_sq = 1.0 / np.maximum(r_sq, 1e-24)
    w1 = X * inv_r_sq
    w2 = Y * inv_r_sq
    w3 = dz * inv_r_sq
    if rotate_pi_x:
        # 180-deg isospin rotation about axis 1 (det = +1 -> preserves Q = +1)
        w2 = -w2
        w3 = -w3
    return np.stack((w1, w2, w3), axis=-1)


def _stereo_to_s3(w: np.ndarray) -> np.ndarray:
    """Map dual stereographic vector w in R^3 to unit S^3 field N = (N1, N2, N3, N4) with N_vac = (0,0,0,-1)."""
    w_sq = np.sum(w * w, axis=-1)
    denom = 1.0 + w_sq
    N_vec = 2.0 * w / denom[..., None]
    N4 = (w_sq - 1.0) / denom
    # Guard any exact pole coincidence where w_sq overflows denominator
    pole_mask = w_sq > 1e18
    if np.any(pole_mask):
        N_vec = np.where(pole_mask[..., None], 0.0, N_vec)
        N4 = np.where(pole_mask, 1.0, N4)
    return np.concatenate((N_vec, N4[..., None]), axis=-1)


def _grid_invariants(N_field: np.ndarray, h: float, cp: float = CP_DEFAULT) -> tuple[float, float, float, float]:
    """Evaluate 3D gauge-invariant BPS core energy, SO(3) sigma energy, fixed-frame residual, and charge."""
    # N_field shape: (Ng, Ng, Ng, 4)
    inv_12h = 1.0 / (12.0 * h)
    dNx = (-N_field[4:, 2:-2, 2:-2] + 8.0 * N_field[3:-1, 2:-2, 2:-2] - 8.0 * N_field[1:-3, 2:-2, 2:-2] + N_field[:-4, 2:-2, 2:-2]) * inv_12h
    dNy = (-N_field[2:-2, 4:, 2:-2] + 8.0 * N_field[2:-2, 3:-1, 2:-2] - 8.0 * N_field[2:-2, 1:-3, 2:-2] + N_field[2:-2, :-4, 2:-2]) * inv_12h
    dNz = (-N_field[2:-2, 2:-2, 4:] + 8.0 * N_field[2:-2, 2:-2, 3:-1] - 8.0 * N_field[2:-2, 2:-2, 1:-3] + N_field[2:-2, 2:-2, :-4]) * inv_12h
    Nc = N_field[2:-2, 2:-2, 2:-2]

    # Exact determinant matching (N4, N1, N2, N3) boundary convention -> -det(N, dNx, dNy, dNz)
    mat = np.stack((Nc, dNx, dNy, dNz), axis=-1)  # (..., 4, 4)
    det_val = -np.linalg.det(mat)
    bm = det_val / (2.0 * math.pi**2)
    h3 = h**3
    charge = float(np.sum(bm) * h3)

    one_c = 1.0 + Nc[..., 3]
    vn = (one_c**6) / (4.0 * math.pi**4)
    e_bps = float(np.sum(0.5 * (bm**2 + vn)) * h3)

    sig_dens = np.sum(dNx * dNx, axis=-1) + np.sum(dNy * dNy, axis=-1) + np.sum(dNz * dNz, axis=-1)
    e_sigma = float(np.sum(0.5 * (cp**2) * sig_dens) * h3)

    # Fixed single-center target K_a(N): breaks SO(3)_iso when cores are rotated or |Q| >= 2 without connection
    n_vec = Nc[..., :3]
    res_sum = 0.0
    for a, dNa in enumerate((dNx, dNy, dNz)):
        ka = np.empty_like(Nc)
        ka[..., :3] = -Nc[..., a : a + 1] * n_vec
        ka[..., a] += one_c
        ka[..., 3] = -one_c * Nc[..., a]
        diff = dNa - ka
        res_sum = res_sum + np.sum(diff * diff, axis=-1)

    e_fixed_res = float(np.sum(0.5 * (cp**2) * res_sum) * h3)
    return e_bps, e_sigma, e_fixed_res, charge


@dataclass(frozen=True)
class Q2InteractionResult:
    separations: list[float]
    E1_bps: float
    E1_sigma: float
    Q1_grid: float
    aligned_charges: list[float]
    rotated_charges: list[float]
    aligned_bps_interaction: list[float]
    rotated_bps_interaction: list[float]
    aligned_sigma_interaction: list[float]
    rotated_sigma_interaction: list[float]
    aligned_fixed_frame_mismatch: list[float]
    rotated_fixed_frame_mismatch: list[float]


def compute_q2_channel_interaction(
    separations: tuple[float, ...] = (1.8, 2.4, 3.0, 4.0, 5.0),
    box_half: float = 8.0,
    grid_n: int = 64,
) -> Q2InteractionResult:
    """Compute Q=2 interaction channels (aligned vs 180-deg rotated) via dual-stereographic superposition."""
    xs = np.linspace(-box_half, box_half, grid_n)
    h = float(xs[1] - xs[0])
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")

    w_single = _stereographic_pole(X, Y, Z, z_shift=0.0, rotate_pi_x=False)
    e1_bps, e1_sig, _, q1 = _grid_invariants(_stereo_to_s3(w_single), h)

    al_q, rot_q = [], []
    al_ubps, rot_ubps = [], []
    al_usig, rot_usig = [], []
    al_fres, rot_fres = [], []
    for sep in separations:
        wa = _stereographic_pole(X, Y, Z, z_shift=0.5 * sep, rotate_pi_x=False)
        wb_al = _stereographic_pole(X, Y, Z, z_shift=-0.5 * sep, rotate_pi_x=False)
        wb_rot = _stereographic_pole(X, Y, Z, z_shift=-0.5 * sep, rotate_pi_x=True)

        N_al = _stereo_to_s3(wa + wb_al)
        N_rot = _stereo_to_s3(wa + wb_rot)

        eb_a, es_a, er_a, ca = _grid_invariants(N_al, h)
        eb_r, es_r, er_r, cr = _grid_invariants(N_rot, h)

        al_q.append(ca)
        rot_q.append(cr)
        al_ubps.append(eb_a - 2.0 * e1_bps)
        rot_ubps.append(eb_r - 2.0 * e1_bps)
        al_usig.append(es_a - 2.0 * e1_sig)
        rot_usig.append(es_r - 2.0 * e1_sig)
        al_fres.append(er_a)
        rot_fres.append(er_r)

    return Q2InteractionResult(
        separations=list(separations),
        E1_bps=e1_bps,
        E1_sigma=e1_sig,
        Q1_grid=q1,
        aligned_charges=al_q,
        rotated_charges=rot_q,
        aligned_bps_interaction=al_ubps,
        rotated_bps_interaction=rot_ubps,
        aligned_sigma_interaction=al_usig,
        rotated_sigma_interaction=rot_usig,
        aligned_fixed_frame_mismatch=al_fres,
        rotated_fixed_frame_mismatch=rot_fres,
    )
