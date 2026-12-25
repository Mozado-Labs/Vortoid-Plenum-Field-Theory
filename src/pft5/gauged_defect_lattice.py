"""Pillar 3 Next Phase: SO(3)-Gauged Covariant Pitch, 3D L-BFGS Q=1 Relaxation, and Periodic Neutral Dipole."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize
import sympy as sp

from pft5.topological_defect import CP_DEFAULT, E_STAR, _stereo_to_s3, _stereographic_pole


@dataclass(frozen=True)
class SO3GaugeTheoremResult:
    orthonormality_residuals: sp.Matrix
    unrotated_single_e_res: float
    rotated_single_ungauged_e_res: float
    rotated_single_gauged_e_res: float
    rot_det_min: float
    rot_ortho_max_err: float


def prove_so3_pitch_orthonormality_and_gauge(
    box_half: float = 6.0,
    grid_n: int = 44,
    cp: float = CP_DEFAULT,
) -> SO3GaugeTheoremResult:
    """Prove K_I(N).K_J(N) = (1+N4)^2 delta_IJ on S^3 and SO(3)-Procrustes invariance.

    Shows why promoting d_a N - K_a(N) to d_a N - R_{aI}(x) K_I(N) with R in SO(3)
    eliminates the artificial ~42 rotated-core energy penalty completely.
    """
    n1, n2, n3, n4 = sp.symbols("n1 n2 n3 n4", real=True)
    n_vec = [n1, n2, n3]
    K_vecs = []
    for i in range(3):
        comp = [-n_vec[i] * n_vec[j] + ((1 + n4) if i == j else 0) for j in range(3)]
        comp.append(-(1 + n4) * n_vec[i])
        K_vecs.append(sp.Matrix(comp))

    sphere_sub = {n4**2: 1 - n1**2 - n2**2 - n3**2}
    gram = sp.zeros(3, 3)
    for i in range(3):
        for j in range(3):
            dot_ij = sp.expand((K_vecs[i].T * K_vecs[j])[0, 0] - (1 + n4) ** 2 * (1 if i == j else 0))
            gram[i, j] = sp.simplify(dot_ij.subs(sphere_sub))
    assert gram == sp.zeros(3, 3)

    # Numeric 3D check on unrotated vs 180-deg rotated Q=+1 stereographic BPS field
    xs = np.linspace(-box_half, box_half, grid_n)
    h = float(xs[1] - xs[0])
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")

    N_unrot = _stereo_to_s3(_stereographic_pole(X, Y, Z, z_shift=0.0, rotate_pi_x=False))
    N_rot = _stereo_to_s3(_stereographic_pole(X, Y, Z, z_shift=0.0, rotate_pi_x=True))

    e_unrot_fixed, _, _, _ = _eval_covariant_pitch_3d(N_unrot, h, cp=cp)
    e_rot_fixed, e_rot_gauged, rot_det_min, rot_ortho_err = _eval_covariant_pitch_3d(N_rot, h, cp=cp)

    return SO3GaugeTheoremResult(
        orthonormality_residuals=gram,
        unrotated_single_e_res=e_unrot_fixed,
        rotated_single_ungauged_e_res=e_rot_fixed,
        rotated_single_gauged_e_res=e_rot_gauged,
        rot_det_min=rot_det_min,
        rot_ortho_max_err=rot_ortho_err,
    )


def _eval_covariant_pitch_3d(N_field: np.ndarray, h: float, cp: float = CP_DEFAULT) -> tuple[float, float, float, float]:
    """Compute fixed-frame pitch energy and exact pointwise SO(3)-Procrustes minimal pitch energy."""
    inv_12h = 1.0 / (12.0 * h)
    dNx = (-N_field[4:, 2:-2, 2:-2] + 8.0 * N_field[3:-1, 2:-2, 2:-2] - 8.0 * N_field[1:-3, 2:-2, 2:-2] + N_field[:-4, 2:-2, 2:-2]) * inv_12h
    dNy = (-N_field[2:-2, 4:, 2:-2] + 8.0 * N_field[2:-2, 3:-1, 2:-2] - 8.0 * N_field[2:-2, 1:-3, 2:-2] + N_field[2:-2, :-4, 2:-2]) * inv_12h
    dNz = (-N_field[2:-2, 2:-2, 4:] + 8.0 * N_field[2:-2, 2:-2, 3:-1] - 8.0 * N_field[2:-2, 2:-2, 1:-3] + N_field[2:-2, 2:-2, :-4]) * inv_12h
    Nc = N_field[2:-2, 2:-2, 2:-2]

    one_c = 1.0 + Nc[..., 3]
    n_vec = Nc[..., :3]
    # Assemble K_I(N) of shape (..., 3_I, 4_comp) and dNa of shape (..., 3_a, 4_comp)
    K_mat = np.empty(Nc.shape[:-1] + (3, 4), dtype=float)
    for I in range(3):
        K_mat[..., I, :3] = -Nc[..., I : I + 1] * n_vec
        K_mat[..., I, I] += one_c
        K_mat[..., I, 3] = -one_c * Nc[..., I]

    dN_mat = np.stack((dNx, dNy, dNz), axis=-2)  # (..., 3_a, 4_comp)
    fixed_diff = dN_mat - K_mat
    e_fixed = float(np.sum(0.5 * (cp**2) * np.sum(fixed_diff * fixed_diff, axis=(-2, -1))) * (h**3))

    # Overlap matrix W_{aI} = sum_comp dN_{a,comp} * K_{I,comp}
    W = np.einsum("...ac,...Ic->...aI", dN_mat, K_mat)
    # Regularize exact vacuum points where W == 0 so SVD gives identity smoothly
    vac_mask = np.max(np.abs(W), axis=(-2, -1)) < 1e-14
    W_reg = W.copy()
    W_reg[vac_mask] = np.eye(3)

    U, S, Vt = np.linalg.svd(W_reg)
    det_uv = np.linalg.det(U) * np.linalg.det(Vt)
    sign_det = np.where(det_uv >= 0.0, 1.0, -1.0)
    # Optimal R = U * diag(1, 1, sign_det) * Vt in SO(3)
    U_signed = U.copy()
    U_signed[..., :, 2] *= sign_det[..., None]
    R_opt = np.einsum("...ik,...kj->...ij", U_signed, Vt)
    det_R = np.linalg.det(R_opt)
    ortho_err = float(np.max(np.abs(np.einsum("...ki,...kj->...ij", R_opt, R_opt) - np.eye(3))))
    det_min = float(np.min(det_R))

    # Minimal trace max_{R in SO(3)} tr(R^T W) = s0 + s1 + sign_det * s2
    max_tr = np.where(vac_mask, 0.0, S[..., 0] + S[..., 1] + sign_det * S[..., 2])
    sig_sq = np.sum(dN_mat * dN_mat, axis=(-2, -1))
    cov_dens = np.maximum(0.0, sig_sq + 3.0 * (one_c**2) - 2.0 * max_tr)
    e_gauged = float(np.sum(0.5 * (cp**2) * cov_dens) * (h**3))

    return e_fixed, e_gauged, det_min, ortho_err


@dataclass(frozen=True)
class Q2GaugedComparisonResult:
    separations: list[float]
    ungauged_rotated_mismatch: list[float]
    gauged_rotated_pitch_energy: list[float]
    gauged_bps_interaction: list[float]


def compute_gauged_q2_rotated_channel(
    separations: tuple[float, ...] = (2.0, 3.0, 4.5, 6.0),
    box_half: float = 8.0,
    grid_n: int = 56,
    cp: float = CP_DEFAULT,
) -> Q2GaugedComparisonResult:
    """Compare fixed-frame mismatch vs SO(3)-Procrustes gauged pitch on 180-deg rotated Q=2 pairs."""
    xs = np.linspace(-box_half, box_half, grid_n)
    h = float(xs[1] - xs[0])
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")

    N_1 = _stereo_to_s3(_stereographic_pole(X, Y, Z, z_shift=0.0, rotate_pi_x=False))
    e1_bps, e1_cov = _eval_bps_and_cov_pitch(N_1, h, cp=cp)

    ungauged, gauged_pitch, bps_int = [], [], []
    for sep in separations:
        wa = _stereographic_pole(X, Y, Z, z_shift=0.5 * sep, rotate_pi_x=False)
        wb = _stereographic_pole(X, Y, Z, z_shift=-0.5 * sep, rotate_pi_x=True)
        N_rot = _stereo_to_s3(wa + wb)
        e_fix, e_cov, _, _ = _eval_covariant_pitch_3d(N_rot, h, cp=cp)
        eb, _ = _eval_bps_and_cov_pitch(N_rot, h, cp=cp)
        ungauged.append(e_fix)
        gauged_pitch.append(e_cov - 2.0 * e1_cov)
        bps_int.append(eb - 2.0 * e1_bps)

    return Q2GaugedComparisonResult(
        separations=list(separations),
        ungauged_rotated_mismatch=ungauged,
        gauged_rotated_pitch_energy=gauged_pitch,
        gauged_bps_interaction=bps_int,
    )


def _eval_bps_and_cov_pitch(N_field: np.ndarray, h: float, cp: float = CP_DEFAULT) -> tuple[float, float]:
    inv_12h = 1.0 / (12.0 * h)
    dNx = (-N_field[4:, 2:-2, 2:-2] + 8.0 * N_field[3:-1, 2:-2, 2:-2] - 8.0 * N_field[1:-3, 2:-2, 2:-2] + N_field[:-4, 2:-2, 2:-2]) * inv_12h
    dNy = (-N_field[2:-2, 4:, 2:-2] + 8.0 * N_field[2:-2, 3:-1, 2:-2] - 8.0 * N_field[2:-2, 1:-3, 2:-2] + N_field[2:-2, :-4, 2:-2]) * inv_12h
    dNz = (-N_field[2:-2, 2:-2, 4:] + 8.0 * N_field[2:-2, 2:-2, 3:-1] - 8.0 * N_field[2:-2, 2:-2, 1:-3] + N_field[2:-2, 2:-2, :-4]) * inv_12h
    Nc = N_field[2:-2, 2:-2, 2:-2]
    mat = np.stack((Nc, dNx, dNy, dNz), axis=-1)
    bm = -np.linalg.det(mat) / (2.0 * math.pi**2)
    one_c = 1.0 + Nc[..., 3]
    vn = (one_c**6) / (4.0 * math.pi**4)
    eb = float(np.sum(0.5 * (bm**2 + vn)) * (h**3))
    _, e_cov, _, _ = _eval_covariant_pitch_3d(N_field, h, cp=cp)
    return eb, e_cov


def _cofactors_4x4(M: np.ndarray) -> np.ndarray:
    """Exact matrix of signed 3x3 cofactors C such that d(det M)/d(M[..., a, j]) = C[..., a, j]."""
    C = np.empty_like(M)
    for a in range(4):
        rows = [r for r in range(4) if r != a]
        for j in range(4):
            cols = [c for c in range(4) if c != j]
            sub = M[..., rows, :][..., :, cols]
            sign = 1.0 if ((a + j) % 2 == 0) else -1.0
            C[..., a, j] = sign * np.linalg.det(sub)
    return C


@dataclass(frozen=True)
class Relaxation3DQ1Result:
    grid_n: int
    box_half: float
    initial_energy: float
    relaxed_energy: float
    bps_reference_energy: float
    energy_history: list[float]
    initial_charge: float
    relaxed_charge: float
    bps_reference_charge: float
    relaxed_charge_4th_order: float
    max_gradient_norm: float
    max_analytic_vs_fd_grad_err: float


def solve_3d_unfrustrated_q1_relaxation(
    box_half: float = 5.0,
    grid_n: int = 24,
    cp: float = CP_DEFAULT,
) -> Relaxation3DQ1Result:
    """Perform true 3D unconstrained L-BFGS relaxation of a distorted Q=+1 defect on [-L, L]^3.

    Outer 1-voxel boundary layer stays anchored to the unfrustrated stereographic Q=+1 BPS field;
    interior (grid_n-2)^3 nodes relax dynamically via exact adjoint S^3 gradient.
    """
    xs = np.linspace(-box_half, box_half, grid_n)
    h = float(xs[1] - xs[0])
    h3 = h**3
    inv_2h = 1.0 / (2.0 * h)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")

    # Exact BPS field gives boundary anchor
    N_bps = _stereo_to_s3(_stereographic_pole(X, Y, Z, z_shift=0.0, rotate_pi_x=False))

    # Distort only interior radii via smooth core compression & non-radial warp vanishing on boundary
    r = np.sqrt(X**2 + Y**2 + Z**2)
    envelope = (1.0 - (X / box_half) ** 2) * (1.0 - (Y / box_half) ** 2) * (1.0 - (Z / box_half) ** 2)
    scale_x = 1.0 + 0.55 * envelope * np.exp(-0.18 * (r**2))
    scale_y = 1.0 - 0.30 * envelope * np.exp(-0.18 * (r**2))
    r2 = np.maximum(X**2 + Y**2 + Z**2, 1e-24)
    w_init = np.stack((scale_x * X / r2, scale_y * Y / r2, scale_x * Z / r2), axis=-1)
    N_init = _stereo_to_s3(w_init)
    N_init[0, :, :] = N_bps[0, :, :]
    N_init[-1, :, :] = N_bps[-1, :, :]
    N_init[:, 0, :] = N_bps[:, 0, :]
    N_init[:, -1, :] = N_bps[:, -1, :]
    N_init[:, :, 0] = N_bps[:, :, 0]
    N_init[:, :, -1] = N_bps[:, :, -1]

    ni = grid_n - 2
    n_vars = ni * ni * ni * 4

    def pack_field(u_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_int = u_flat.reshape((ni, ni, ni, 4))
        norms = np.sqrt(np.maximum(np.sum(u_int * u_int, axis=-1), 1e-24))
        N_hat = u_int / norms[..., None]
        N_full = N_bps.copy()
        N_full[1:-1, 1:-1, 1:-1] = N_hat
        return N_full, u_int, norms

    def energy_and_grad(u_flat: np.ndarray) -> tuple[float, np.ndarray, float]:
        N_full, u_int, norms = pack_field(u_flat)
        dNx = (N_full[2:, 1:-1, 1:-1] - N_full[:-2, 1:-1, 1:-1]) * inv_2h
        dNy = (N_full[1:-1, 2:, 1:-1] - N_full[1:-1, :-2, 1:-1]) * inv_2h
        dNz = (N_full[1:-1, 1:-1, 2:] - N_full[1:-1, 1:-1, :-2]) * inv_2h
        Nc = N_full[1:-1, 1:-1, 1:-1]

        mat = np.stack((Nc, dNx, dNy, dNz), axis=-1)  # (ni, ni, ni, 4, 4)
        det_val = -np.linalg.det(mat)
        bm = det_val / (2.0 * math.pi**2)
        charge = float(np.sum(bm) * h3)

        one_c = 1.0 + Nc[..., 3]
        vn = (one_c**6) / (4.0 * math.pi**4)

        n_vec = Nc[..., :3]
        dN_tuple = (dNx, dNy, dNz)
        res_vecs = []
        res_sq = np.zeros_like(bm)
        for a, dNa in enumerate(dN_tuple):
            ka = np.empty_like(Nc)
            ka[..., :3] = -Nc[..., a : a + 1] * n_vec
            ka[..., a] += one_c
            ka[..., 3] = -one_c * Nc[..., a]
            diff = dNa - ka
            res_vecs.append(diff)
            res_sq = res_sq + np.sum(diff * diff, axis=-1)

        energy = float(np.sum(0.5 * (bm**2 + vn) + 0.5 * (cp**2) * res_sq) * h3)

        # Adjoint derivatives wrt mat[..., A, col] scaled by h^3
        cof = _cofactors_4x4(mat)
        g_mat = (-bm[..., None, None] / (2.0 * math.pi**2)) * cof * h3
        g_Nc = g_mat[..., 0].copy()
        g_dx = g_mat[..., 1].copy()
        g_dy = g_mat[..., 2].copy()
        g_dz = g_mat[..., 3].copy()

        # V_N derivative wrt Nc[..., 3]
        g_Nc[..., 3] += (3.0 * (one_c**5) / (4.0 * math.pi**4)) * h3

        # Residual derivatives wrt dNa and Nc
        cp2_h3 = (cp**2) * h3
        for a, (diff, g_da) in enumerate(zip(res_vecs, (g_dx, g_dy, g_dz))):
            g_da += cp2_h3 * diff
            # -d(K_a^b)/dN_c * diff_b
            diff_spatial = diff[..., :3]
            dot_n_diff = np.sum(n_vec * diff_spatial, axis=-1)
            g_Nc[..., a] += cp2_h3 * dot_n_diff
            g_Nc[..., :3] += cp2_h3 * (Nc[..., a : a + 1] * diff_spatial)
            g_Nc[..., 3] -= cp2_h3 * diff[..., a]
            # -d(K_a^4)/dN_c * diff_4
            g_Nc[..., a] += cp2_h3 * one_c * diff[..., 3]
            g_Nc[..., 3] += cp2_h3 * Nc[..., a] * diff[..., 3]

        # Backpropagate central-difference stencil onto full grid then slice interior
        grad_full = np.zeros_like(N_full)
        grad_full[1:-1, 1:-1, 1:-1] += g_Nc
        grad_full[2:, 1:-1, 1:-1] += g_dx * inv_2h
        grad_full[:-2, 1:-1, 1:-1] -= g_dx * inv_2h
        grad_full[1:-1, 2:, 1:-1] += g_dy * inv_2h
        grad_full[1:-1, :-2, 1:-1] -= g_dy * inv_2h
        grad_full[1:-1, 1:-1, 2:] += g_dz * inv_2h
        grad_full[1:-1, 1:-1, :-2] -= g_dz * inv_2h

        g_hat = grad_full[1:-1, 1:-1, 1:-1]
        # Pull back through unit-sphere projection N_hat = u / |u|
        radial_dot = np.sum(g_hat * Nc, axis=-1, keepdims=True)
        g_u = (g_hat - radial_dot * Nc) / norms[..., None]
        return energy, g_u.ravel(), charge

    # Verify analytic adjoint gradient against finite differences on 6 interior coordinates
    u0 = N_init[1:-1, 1:-1, 1:-1].ravel().copy()
    e0, g0, q0 = energy_and_grad(u0)
    rng = np.random.default_rng(7)
    probe_idx = rng.choice(n_vars, size=6, replace=False)
    fd_eps = 1e-6
    max_fd_err = 0.0
    for pid in probe_idx:
        up = u0.copy()
        um = u0.copy()
        up[pid] += fd_eps
        um[pid] -= fd_eps
        ep, _, _ = energy_and_grad(up)
        em, _, _ = energy_and_grad(um)
        fd_g = (ep - em) / (2.0 * fd_eps)
        max_fd_err = max(max_fd_err, abs(fd_g - float(g0[pid])))

    # Reference energy & charge of exact discretized BPS grid field on the same stencil
    e_bps_grid, _, q_bps_grid = energy_and_grad(N_bps[1:-1, 1:-1, 1:-1].ravel())

    history: list[float] = [e0]

    def cb(xk: np.ndarray) -> None:
        ek, _, _ = energy_and_grad(xk)
        history.append(ek)

    opt = minimize(
        lambda x: energy_and_grad(x)[:2],
        u0,
        jac=True,
        method="L-BFGS-B",
        callback=cb,
        options={"maxiter": 35, "ftol": 1e-11, "gtol": 1e-8},
    )
    e_rel, g_rel, q_rel = energy_and_grad(opt.x)
    N_rel_full, _, _ = pack_field(opt.x)
    inv_12h = 1.0 / (12.0 * h)
    dNx4 = (-N_rel_full[4:, 2:-2, 2:-2] + 8.0 * N_rel_full[3:-1, 2:-2, 2:-2] - 8.0 * N_rel_full[1:-3, 2:-2, 2:-2] + N_rel_full[:-4, 2:-2, 2:-2]) * inv_12h
    dNy4 = (-N_rel_full[2:-2, 4:, 2:-2] + 8.0 * N_rel_full[2:-2, 3:-1, 2:-2] - 8.0 * N_rel_full[2:-2, 1:-3, 2:-2] + N_rel_full[2:-2, :-4, 2:-2]) * inv_12h
    dNz4 = (-N_rel_full[2:-2, 2:-2, 4:] + 8.0 * N_rel_full[2:-2, 2:-2, 3:-1] - 8.0 * N_rel_full[2:-2, 2:-2, 1:-3] + N_rel_full[2:-2, 2:-2, :-4]) * inv_12h
    Nc4 = N_rel_full[2:-2, 2:-2, 2:-2]
    q_rel_4th = float(np.sum(-np.linalg.det(np.stack((Nc4, dNx4, dNy4, dNz4), axis=-1)) / (2.0 * math.pi**2)) * h3)

    return Relaxation3DQ1Result(
        grid_n=grid_n,
        box_half=box_half,
        initial_energy=e0,
        relaxed_energy=e_rel,
        bps_reference_energy=e_bps_grid,
        energy_history=history,
        initial_charge=q0,
        relaxed_charge=q_rel,
        bps_reference_charge=q_bps_grid,
        relaxed_charge_4th_order=q_rel_4th,
        max_gradient_norm=float(np.max(np.abs(g_rel))),
        max_analytic_vs_fd_grad_err=max_fd_err,
    )


@dataclass(frozen=True)
class PeriodicNeutralDipoleResult:
    box_half: float
    grid_n: int
    separation: float
    total_charge: float
    positive_half_charge: float
    negative_half_charge: float
    e_bps_total: float
    e_bps_ratio_to_2_estar: float
    y_coords: np.ndarray
    z_coords: np.ndarray
    charge_density_slice_x0: np.ndarray


def compute_periodic_neutral_dipole(
    box_half: float = 5.5,
    grid_n: int = 56,
    separation: float = 4.4,
) -> PeriodicNeutralDipoleResult:
    """Verify frustration-free C^inf periodic Q = (+1)+(-1) = 0 dipole on T^3 (Phase 3.1(b))."""
    xs = np.linspace(-box_half, box_half, grid_n, endpoint=False)
    h = float(xs[1] - xs[0])
    L = box_half
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")

    def periodic_pole(z_center: float) -> np.ndarray:
        dz = Z - z_center
        sx = (L / math.pi) * np.sin(math.pi * X / L)
        sy = (L / math.pi) * np.sin(math.pi * Y / L)
        sz = (L / math.pi) * np.sin(math.pi * dz / L)
        coeff = (2.0 * L / math.pi) ** 2
        D = coeff * (
            np.sin(0.5 * math.pi * X / L) ** 2
            + np.sin(0.5 * math.pi * Y / L) ** 2
            + np.sin(0.5 * math.pi * dz / L) ** 2
        )
        inv_D = 1.0 / np.maximum(D, 1e-24)
        return np.stack((sx * inv_D, sy * inv_D, sz * inv_D), axis=-1)

    w_plus = periodic_pole(0.5 * separation)
    w_minus = periodic_pole(-0.5 * separation)
    # Subtracting reverses orientation det(-I_3) = -1 (Q = -1) & cancels 1/r far tail cleanly on T^3
    N_pair = _stereo_to_s3(w_plus - w_minus)

    # Periodic 4th-order differences via np.roll along axes 0, 1, 2
    inv_12h = 1.0 / (12.0 * h)
    dNx = (-np.roll(N_pair, -2, axis=0) + 8.0 * np.roll(N_pair, -1, axis=0) - 8.0 * np.roll(N_pair, 1, axis=0) + np.roll(N_pair, 2, axis=0)) * inv_12h
    dNy = (-np.roll(N_pair, -2, axis=1) + 8.0 * np.roll(N_pair, -1, axis=1) - 8.0 * np.roll(N_pair, 1, axis=1) + np.roll(N_pair, 2, axis=1)) * inv_12h
    dNz = (-np.roll(N_pair, -2, axis=2) + 8.0 * np.roll(N_pair, -1, axis=2) - 8.0 * np.roll(N_pair, 1, axis=2) + np.roll(N_pair, 2, axis=2)) * inv_12h

    mat = np.stack((N_pair, dNx, dNy, dNz), axis=-1)
    bm = -np.linalg.det(mat) / (2.0 * math.pi**2)
    h3 = h**3
    q_tot = float(np.sum(bm) * h3)
    pos_mask = Z > 0.0
    neg_mask = Z < 0.0
    q_pos = float(np.sum(bm[pos_mask]) * h3)
    q_neg = float(np.sum(bm[neg_mask]) * h3)

    one_c = 1.0 + N_pair[..., 3]
    vn = (one_c**6) / (4.0 * math.pi**4)
    e_bps = float(np.sum(0.5 * (bm**2 + vn)) * h3)

    x_mid = grid_n // 2
    return PeriodicNeutralDipoleResult(
        box_half=box_half,
        grid_n=grid_n,
        separation=separation,
        total_charge=q_tot,
        positive_half_charge=q_pos,
        negative_half_charge=q_neg,
        e_bps_total=e_bps,
        e_bps_ratio_to_2_estar=e_bps / (2.0 * E_STAR),
        y_coords=xs,
        z_coords=xs,
        charge_density_slice_x0=bm[x_mid, :, :],
    )
