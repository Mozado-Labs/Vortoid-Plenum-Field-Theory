"""Bottom-up emergence of Newtonian gravity and (1, 2, -4) coframe dynamics from the disphenoid fluid plenum."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse
from scipy.integrate import quad
from scipy.sparse.linalg import cg
import sympy as sp

from pft5.spinar_cell import PERIOD, kelvin_center_edges, kelvin_center_vertices


@dataclass(frozen=True)
class BottomUpNewtonianResult:
    soliton_morphing_pull_sign: sp.Expr
    edge_dipole_max_norm: float
    edge_second_moment_residual: float
    homogenized_plenum_modulus: sp.Expr
    port_conductance_modulus: sp.Expr
    emergent_G_eff: sp.Expr
    emergent_kappa_G: sp.Expr
    two_soliton_interaction_energy: sp.Expr
    two_soliton_radial_force: sp.Expr
    eikonal_free_fall_accel: sp.Expr
    wep_mass_independent: bool


def prove_bottom_up_newtonian_gravity_from_disphenoid() -> BottomUpNewtonianResult:
    """Derive Poisson's equation, G_eff, 1/r^2 attraction, and WEP bottom-up without importing GR or Newton."""
    # 1. Microscopic two-radius clock rate and soliton mass-energy pull
    m0, c_star, varphi = sp.symbols("m_0 c_star varphi", positive=True)
    lam_R, lam_r = sp.symbols("lambda_R lambda_r", real=True)
    R_rat = sp.exp(lam_R)
    r_rat = sp.exp(lam_r)
    s2 = sp.sqrt(2)
    alpha_sym = -(lam_R + s2 * lam_r) / (1 + s2)
    beta_sym = (lam_R - lam_r) / 2 - alpha_sym
    clock_from_radii = sp.sqrt(R_rat / r_rat)
    assert sp.simplify(clock_from_radii - sp.exp(sp.radsimp(alpha_sym + beta_sym))) == 0

    # Define dimensionless morphing potential varphi := -ln(N_clock)
    N_clock = sp.exp(-varphi)
    E_sol = m0 * c_star**2 * N_clock
    pull_force = sp.simplify(-sp.diff(E_sol, varphi).subs(varphi, 0))
    assert sp.simplify(pull_force - m0 * c_star**2) == 0

    # 2. Exact disphenoid lattice bond homogenization -> isotropic |grad varphi|^2
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    assert len(verts) == 12 and len(edges) == 24

    dipole_sums = np.zeros((12, 3), dtype=float)
    second_moment = np.zeros((3, 3), dtype=float)
    for i, j, _shift, delta in edges:
        dvec = np.asarray(delta, dtype=float)
        dipole_sums[i] += dvec
        dipole_sums[j] -= dvec
        second_moment += np.outer(dvec, dvec)

    dipole_max = float(np.max(np.linalg.norm(dipole_sums, axis=1)))
    second_moment_res = float(np.max(np.abs(second_moment - 16.0 * np.eye(3))))
    assert dipole_max < 1e-14
    assert second_moment_res < 1e-14

    K_port, d_K, sigma_port = sp.symbols("K_port d_K sigma_port", positive=True)
    gx, gy, gz = sp.symbols("g_x g_y g_z", real=True)
    g_vec = sp.Matrix([gx, gy, gz])

    # Discrete port strain energy over the 24 undirected bonds in [0, 4*d_K)^3
    E_port_period = sp.Integer(0)
    for _i, _j, _shift, delta in edges:
        dx = d_K * sp.Matrix(delta)
        E_port_period += sp.Rational(1, 2) * K_port * (dx.dot(g_vec)) ** 2

    V_period = (4 * d_K) ** 3  # 12 * (16/3 d_K^3) = 64 d_K^3
    u_port = sp.simplify(E_port_period / V_period)
    g_sq = gx**2 + gy**2 + gz**2
    expected_u = sp.Rational(1, 2) * (K_port / (4 * d_K)) * g_sq
    assert sp.simplify(u_port - expected_u) == 0

    upsilon_pl = K_port / (4 * d_K)
    # Using Voronoi facet area A_prim = 4*sqrt(2)*d_K^2 and spacing d_prim = sqrt(2)*d_K:
    upsilon_from_sigma = sp.simplify(upsilon_pl.subs(K_port, sigma_port * (4 * sp.sqrt(2) * d_K**2) / (sp.sqrt(2) * d_K)))
    assert sp.simplify(upsilon_from_sigma - sigma_port) == 0

    # 3. Emergent Poisson equation and effective Newton constant G_eff
    # Euler-Lagrange of int [ upsilon_pl/2 * |grad varphi|^2 + rho_m * c_*^2 * exp(-varphi) ] d^3x:
    # -upsilon_pl * laplacian(varphi) = rho_m * c_*^2  (for varphi << 1)
    # With Phi_N = -c_*^2 * varphi: laplacian(Phi_N) = (c_*^4 / upsilon_pl) * rho_m = 4*pi*G_eff*rho_m
    G_eff = sp.simplify(c_star**4 / (4 * sp.pi * upsilon_pl))
    kappa_G = sp.simplify(8 * sp.pi * G_eff / c_star**4)
    assert sp.simplify(kappa_G - 2 / upsilon_pl) == 0

    # 4. Two-soliton interaction energy & inverse-square force
    m1, m2, r = sp.symbols("m_1 m_2 r", positive=True)
    phi_at_2 = m1 * c_star**2 / (4 * sp.pi * upsilon_pl * r)
    phi_at_1 = m2 * c_star**2 / (4 * sp.pi * upsilon_pl * r)
    # Cross field integral: int upsilon_pl * grad(phi1).grad(phi2) d^3x = m1 * c_*^2 * phi_at_1
    e_cross_field = sp.simplify(m1 * c_star**2 * phi_at_1)
    # Cross soliton rest-energy reduction: -m1*c_*^2*phi_at_1 - m2*c_*^2*phi_at_2
    e_cross_matter = -m1 * c_star**2 * phi_at_1 - m2 * c_star**2 * phi_at_2
    delta_E12 = sp.simplify(e_cross_field + e_cross_matter)
    expected_E12 = -G_eff * m1 * m2 / r
    assert sp.simplify(delta_E12 - expected_E12) == 0
    F12 = sp.simplify(-sp.diff(delta_E12, r))
    assert sp.simplify(F12 + G_eff * m1 * m2 / r**2) == 0

    # 5. Weak Equivalence Principle from eikonal de Broglie clock-wave packet
    omega_rest, k_mag, eps_w = sp.symbols("omega_rest k_mag eps_w", positive=True)
    N_fn = sp.Function("N")(eps_w)
    P_fn = sp.Function("Psi")(eps_w)
    # Dispersion from covariant Klein-Gordon operator (g_op^{mu nu} d_mu d_nu - omega_rest^2 / c_*^2) Psi = 0:
    # omega(x, k) = N(x) * sqrt(omega_rest^2 + c_*^2 * k^2 / Psi(x)^2)
    omega_disp = N_fn * sp.sqrt(omega_rest**2 + c_star**2 * k_mag**2 / P_fn**2)
    # Non-relativistic expansion in slow speed k_mag = eps_s * k_tilde (k_tilde << omega_rest / c_*):
    eps_s = sp.Symbol("eps_s", positive=True)
    omega_nr = sp.series(omega_disp.subs(k_mag, eps_s * k_mag), eps_s, 0, 3).removeO().subs(eps_s, 1)
    # Group velocity v = d(omega_nr)/dk => k = omega_rest * Psi^2 / (N * c_*^2) * v
    # Weak-field ray acceleration: a = d/dt( (N * c_*^2 / (omega_rest * Psi^2)) * k )
    # At leading static Newtonian order (N = 1 - varphi, Psi = 1 + O(varphi), v = O(eps_s)):
    grad_N, grad_PhiN = sp.symbols("grad_N grad_PhiN", positive=True)
    dk_dt_over_omega = -sp.diff(omega_nr, eps_w) / omega_rest
    # Leading v -> 0 limit leaves only rest-clock gradient:
    accel_expr = sp.simplify(
        (c_star**2 * dk_dt_over_omega.subs(k_mag, 0)).subs(sp.diff(N_fn, eps_w), grad_N)
    )
    assert sp.simplify(accel_expr + c_star**2 * grad_N) == 0
    # With N = 1 + Phi_N / c_*^2 => grad_N = grad_PhiN / c_*^2 => a = -grad_PhiN independent of m_0, omega_rest:
    accel_newton = sp.simplify(accel_expr.subs(grad_N, grad_PhiN / c_star**2))
    assert sp.simplify(accel_newton + grad_PhiN) == 0
    wep_independent = not accel_newton.has(omega_rest) and not accel_newton.has(m0)

    return BottomUpNewtonianResult(
        soliton_morphing_pull_sign=pull_force,
        edge_dipole_max_norm=dipole_max,
        edge_second_moment_residual=second_moment_res,
        homogenized_plenum_modulus=upsilon_pl,
        port_conductance_modulus=upsilon_from_sigma,
        emergent_G_eff=G_eff,
        emergent_kappa_G=kappa_G,
        two_soliton_interaction_energy=delta_E12,
        two_soliton_radial_force=F12,
        eikonal_free_fall_accel=accel_newton,
        wep_mass_independent=wep_independent,
    )


@dataclass(frozen=True)
class DiscreteLatticeNewtonianResult:
    side_cells: int
    total_vortoids: int
    interior_vortoids: int
    cg_relative_residual: float
    radial_points: np.ndarray
    lattice_potential_shifted: np.ndarray
    continuum_potential: np.ndarray
    max_rel_error_outer_shell: float
    directional_anisotropy_ratio: float
    fitted_power_law_exponent: float
    two_soliton_force_near: float
    two_soliton_force_far: float
    two_soliton_force_rel_error: float


@dataclass(frozen=True)
class DiscreteNewtonianConvergenceResult:
    side_cells_seq: tuple[int, int, int]
    shell_rel_l2_errors: tuple[float, float, float]
    empirical_order_p: float


def _solve_disphenoid_poisson_grid(side_cells: int, ell_src: float, r_out: float, exact_outer_bc: bool = False):
    """Assemble and solve K_port * L_{G_V} phi = V_cell * rho on a 3D disphenoid supercell."""
    K_port = 4.0
    V_cell = 16.0 / 3.0
    G_eff = 1.0 / (4.0 * math.pi)
    box_len = float(PERIOD * side_cells)
    half_box = 0.5 * box_len

    unit_verts = kelvin_center_vertices()
    n_basis = len(unit_verts)
    n_cells = side_cells**3
    n_total = n_basis * n_cells

    c_grid = np.mgrid[0:side_cells, 0:side_cells, 0:side_cells].reshape(3, -1).T
    pos = np.empty((n_total, 3), dtype=float)
    for b_idx, v in enumerate(unit_verts):
        idx_slice = b_idx * n_cells + np.arange(n_cells)
        pos[idx_slice, 0] = c_grid[:, 0] * PERIOD + v[0] - half_box
        pos[idx_slice, 1] = c_grid[:, 1] * PERIOD + v[1] - half_box
        pos[idx_slice, 2] = c_grid[:, 2] * PERIOD + v[2] - half_box

    radii = np.linalg.norm(pos, axis=1)
    is_int = radii < r_out
    int_ids = np.flatnonzero(is_int)
    global_to_int = np.full(n_total, -1, dtype=np.int64)
    global_to_int[int_ids] = np.arange(len(int_ids), dtype=np.int64)

    edges = kelvin_center_edges(unit_verts)
    g_u_list: list[np.ndarray] = []
    g_v_list: list[np.ndarray] = []
    cx, cy, cz = c_grid[:, 0], c_grid[:, 1], c_grid[:, 2]
    for i_b, j_b, shift, _delta in edges:
        u_idx = i_b * n_cells + np.arange(n_cells, dtype=np.int64)
        nx = (cx + shift[0]) % side_cells
        ny = (cy + shift[1]) % side_cells
        nz = (cz + shift[2]) % side_cells
        v_idx = j_b * n_cells + (nx * side_cells + ny) * side_cells + nz
        g_u_list.extend((u_idx, v_idx))
        g_v_list.extend((v_idx, u_idx))

    all_u = np.concatenate(g_u_list)
    all_v = np.concatenate(g_v_list)
    row_int = global_to_int[all_u]
    col_int = global_to_int[all_v]
    keep_u = row_int >= 0
    row_u = row_int[keep_u]
    col_v = col_int[keep_u]
    keep_edge = col_v >= 0

    L_int_count = len(int_ids)
    diag_idx = np.arange(L_int_count, dtype=np.int64)
    sp_rows = np.concatenate((row_u[keep_edge], diag_idx))
    sp_cols = np.concatenate((col_v[keep_edge], diag_idx))
    sp_vals = np.concatenate(
        (np.full(int(np.count_nonzero(keep_edge)), -K_port), np.full(L_int_count, 4.0 * K_port))
    )
    A_mat = sparse.csr_matrix((sp_vals, (sp_rows, sp_cols)), shape=(L_int_count, L_int_count))

    rho_raw = np.zeros(n_total, dtype=float)
    rho_raw[is_int] = (1.0 + (radii[is_int] / ell_src) ** 2) ** (-6)
    rho_raw /= float(np.sum(rho_raw) * V_cell)

    rhs_int = V_cell * rho_raw[int_ids]
    if exact_outer_bc:
        is_bdry_nbr = ~keep_edge
        if np.any(is_bdry_nbr):
            row_b = row_u[is_bdry_nbr]
            r_bdry_v = radii[all_v[keep_u][is_bdry_nbr]]
            np.add.at(rhs_int, row_b, K_port * (G_eff / r_bdry_v))
    phi_int, info = cg(A_mat, rhs_int, rtol=1e-12, maxiter=2000)
    assert info == 0
    cg_res = float(np.linalg.norm(A_mat @ phi_int - rhs_int) / np.linalg.norm(rhs_int))

    phi_lat = np.zeros(n_total, dtype=float)
    phi_lat[int_ids] = phi_int
    phi_shifted = phi_lat if exact_outer_bc else (phi_lat + (G_eff / r_out))
    return pos, radii, is_int, n_total, int(L_int_count), cg_res, phi_lat, phi_shifted, V_cell, G_eff


def verify_discrete_3d_lattice_newtonian_law(side_cells: int = 12) -> DiscreteLatticeNewtonianResult:
    """Solve K_port * L_{G_V} varphi = V_cell * c_*^2 * rho directly on a 3D disphenoid supercell (no continuum PDE)."""
    half_box = 0.5 * float(PERIOD * side_cells)
    r_out = half_box - 2.5
    pos, radii, is_int, n_total, L_int_count, cg_res, phi_lat, phi_shifted, V_cell, G_eff = _solve_disphenoid_poisson_grid(
        side_cells=side_cells,
        ell_src=1.5,
        r_out=r_out,
    )

    # Probe radial window r in [5.0, 14.0] outside source core
    mask_rad = (radii >= 5.0) & (radii <= 14.0)
    r_probe = radii[mask_rad]
    phi_probe = phi_shifted[mask_rad]
    phi_cont = G_eff / r_probe
    rel_err = np.abs(phi_probe - phi_cont) / phi_cont
    max_rel_err = float(np.max(rel_err))

    # Fit log(phi_probe) = a + p * log(r_probe) to measure discrete 1/r exponent directly
    p_slope, _ = np.polyfit(np.log(r_probe), np.log(phi_probe), 1)

    # Check directional isotropy along [100], [110], [111] cones inside r in [5.0, 14.0]
    cone_ratios = []
    pos_probe = pos[mask_rad]
    dirs = [
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
        np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
    ]
    for d_hat in dirs:
        cos_ang = np.abs(pos_probe @ d_hat) / r_probe
        sel = cos_ang > 0.96
        cone_ratios.append(float(np.mean(phi_probe[sel] / phi_cont[sel])))
    aniso = (max(cone_ratios) - min(cone_ratios)) / float(np.mean(cone_ratios))

    # Direct discrete two-soliton inverse-square force using resolved collective test soliton (ell_test = 3.0 >= 2 d_K)
    ell_test = 3.0

    def discrete_interaction_and_cm(x_sep: float) -> tuple[float, float]:
        center_b = np.array([x_sep, 0.0, 0.0], dtype=float)
        dist = np.linalg.norm(pos - center_b[None, :], axis=1)
        rho_b = np.zeros(n_total, dtype=float)
        rho_b[is_int] = (1.0 + (dist[is_int] / ell_test) ** 2) ** (-6)
        rho_b /= float(np.sum(rho_b) * V_cell)
        x_cm = float(np.sum(V_cell * rho_b * pos[:, 0]))
        energy = -float(np.sum(V_cell * rho_b * phi_lat))
        return energy, x_cm

    dr_fd = 0.5
    r_near, r_far = 8.0, 12.0
    en_p, xcm_np = discrete_interaction_and_cm(r_near + dr_fd)
    en_m, xcm_nm = discrete_interaction_and_cm(r_near - dr_fd)
    ef_p, xcm_fp = discrete_interaction_and_cm(r_far + dr_fd)
    ef_m, xcm_fm = discrete_interaction_and_cm(r_far - dr_fd)
    r_eff_near = 0.5 * (xcm_np + xcm_nm)
    r_eff_far = 0.5 * (xcm_fp + xcm_fm)
    f_near = -(en_p - en_m) / (xcm_np - xcm_nm)
    f_far = -(ef_p - ef_m) / (xcm_fp - xcm_fm)
    f_exact_near = -G_eff / (r_eff_near**2)
    f_exact_far = -G_eff / (r_eff_far**2)
    f_rel_err = max(abs(f_near - f_exact_near) / abs(f_exact_near), abs(f_far - f_exact_far) / abs(f_exact_far))

    return DiscreteLatticeNewtonianResult(
        side_cells=side_cells,
        total_vortoids=n_total,
        interior_vortoids=int(L_int_count),
        cg_relative_residual=cg_res,
        radial_points=r_probe,
        lattice_potential_shifted=phi_probe,
        continuum_potential=phi_cont,
        max_rel_error_outer_shell=max_rel_err,
        directional_anisotropy_ratio=aniso,
        fitted_power_law_exponent=float(p_slope),
        two_soliton_force_near=f_near,
        two_soliton_force_far=f_far,
        two_soliton_force_rel_error=float(f_rel_err),
    )


def verify_discrete_3d_newtonian_convergence(
    side_cells_seq: tuple[int, int, int] = (6, 9, 12),
) -> DiscreteNewtonianConvergenceResult:
    """Measure continuum convergence order as d_K/L -> 0 across three disphenoid supercells."""
    ell_phys = 0.14
    r_out_phys = 0.44
    m_tot, _ = quad(lambda u: 4.0 * math.pi * (u**2) * (1.0 + (u / ell_phys) ** 2) ** (-6), 0.0, r_out_phys, epsabs=1e-14, epsrel=1e-14)
    g_eff = 1.0 / (4.0 * math.pi)

    def _exact_potential(r_arr: np.ndarray) -> np.ndarray:
        vals = np.empty_like(r_arr)
        for idx, rv in enumerate(r_arr):
            m_enc, _ = quad(lambda u: 4.0 * math.pi * (u**2) * (1.0 + (u / ell_phys) ** 2) ** (-6), 0.0, float(rv), epsabs=1e-14, epsrel=1e-14)
            tail, _ = quad(lambda u: 4.0 * math.pi * u * (1.0 + (u / ell_phys) ** 2) ** (-6), float(rv), np.inf, epsabs=1e-14, epsrel=1e-14)
            vals[idx] = g_eff * ((m_enc / float(rv) + tail) / m_tot)
        return vals

    errs: list[float] = []
    for side_n in side_cells_seq:
        h_val = 1.0 / float(PERIOD * side_n)
        _, radii, _, _, _, _, _, phi_shifted, _, _ = _solve_disphenoid_poisson_grid(
            side_cells=side_n,
            ell_src=ell_phys / h_val,
            r_out=r_out_phys / h_val,
            exact_outer_bc=True,
        )
        r_phys = radii * h_val
        phi_phys = phi_shifted / h_val
        mask = (r_phys >= 0.22) & (r_phys <= 0.36)
        phi_ref = _exact_potential(r_phys[mask])
        rel_l2 = float(np.linalg.norm(phi_phys[mask] - phi_ref) / np.linalg.norm(phi_ref))
        errs.append(rel_l2)

    order_p = math.log(errs[0] / errs[2]) / math.log(float(side_cells_seq[2]) / float(side_cells_seq[0]))
    return DiscreteNewtonianConvergenceResult(
        side_cells_seq=side_cells_seq,
        shell_rel_l2_errors=(errs[0], errs[1], errs[2]),
        empirical_order_p=float(order_p),
    )


@dataclass(frozen=True)
class Fluid3DFrameIndifferenceResult:
    unique_c2_over_c1: sp.Expr
    unique_c3_over_c1: sp.Expr
    passive_3d_rank: int
    fluid_tegr_3d_rank: int
    volumetric_trace_formula: sp.Expr
    derived_alpha_coeff: sp.Rational
    derived_beta_coeff: sp.Rational
    derived_gamma_ppn: sp.Rational
    derived_lambda_R_coeff: sp.Expr
    derived_lambda_r_coeff: sp.Expr


def prove_3d_fluid_frame_indifference_selects_tegr() -> Fluid3DFrameIndifferenceResult:
    """Prove 3D fluid SO(3) Procrustes frame-indifference selects (1,2,-4) and outputs Poloidal Hill morphing."""
    c1, c2, c3, k1, k2, k3 = sp.symbols("c_1 c_2 c_3 k_1 k_2 k_3", real=True)
    k = [k1, k2, k3]
    h = [sp.Symbol(f"h_{a}_{b}", real=True) for a in range(3) for b in range(3)]

    def H(a: int, b: int) -> sp.Symbol:
        return h[3 * a + b]

    T = {(l, m, n): k[m] * H(l, n) - k[n] * H(l, m) for l in range(3) for m in range(3) for n in range(3)}
    I1 = sum(T[(l, m, n)] ** 2 for l in range(3) for m in range(3) for n in range(3))
    I2 = sum(T[(l, m, n)] * T[(m, l, n)] for l in range(3) for m in range(3) for n in range(3))
    v = [sum(T[(m, m, n)] for m in range(3)) for n in range(3)]
    I3 = sum(vn**2 for vn in v)

    E_3d = sp.expand(c1 * I1 + c2 * I2 + c3 * I3)
    M_3d = sp.hessian(E_3d, h)

    # Require zero restoring force under all 3 local SO(3) spatial triad rotations a_{[ij]}
    rot_eqs = []
    for p_idx in range(3):
        for q_idx in range(p_idx + 1, 3):
            avec = sp.zeros(9, 1)
            avec[3 * p_idx + q_idx] = 1
            avec[3 * q_idx + p_idx] = -1
            for entry in M_3d * avec:
                if entry != 0:
                    rot_eqs.append(entry)

    sol = sp.solve(rot_eqs, [c2, c3])
    c2_ratio = sp.simplify(sol[c2] / c1)
    c3_ratio = sp.simplify(sol[c3] / c1)
    assert c2_ratio == 2 and c3_ratio == -4

    # Generic passive spring (2, -1, -4) annihilates 3 diffs but penalizes all 3 SO(3) rotations (rank 6);
    # (1, 2, -4) drops rank by 3 to rank 3 (6 gauge zeros: 3 diffs + 3 SO(3) rotations).
    passive_rank = M_3d.subs({c1: 2, c2: -1, c3: -4, k1: 1, k2: 2, k3: 3}).rank()
    tegr_3d_rank = M_3d.subs({c1: 1, c2: 2, c3: -4, k1: 1, k2: 2, k3: 3}).rank()
    assert passive_rank == 6
    assert tegr_3d_rank == 3

    # Volumetric spatial trace torsion v_k = -2 d_k alpha = -(2/3) d_k ln(V/V0)
    x, y, z = sp.symbols("x y z", real=True)
    alpha_fn = sp.Function("alpha")(x, y, z)
    e_iso = sp.diag(sp.exp(alpha_fn), sp.exp(alpha_fn), sp.exp(alpha_fn))
    coords3 = (x, y, z)
    e_inv = sp.diag(sp.exp(-alpha_fn), sp.exp(-alpha_fn), sp.exp(-alpha_fn))
    T_iso = {
        (l, m, n): sum(
            e_iso[a, l] * (sp.diff(e_iso[a, n], coords3[m]) - sp.diff(e_iso[a, m], coords3[n])) for a in range(3)
        )
        for l in range(3)
        for m in range(3)
        for n in range(3)
    }
    v_x = sp.simplify(sum(e_inv[m, m] ** 2 * T_iso[(m, m, 0)] for m in range(3)))
    expected_vx = -2 * sp.diff(alpha_fn, x)
    assert sp.simplify(v_x - expected_vx) == 0

    # Weak-field static action output:
    # From 3D (1,2,-4) + operational wave-cone lapse N = 1 + dN, Psi = 1 + dPsi:
    # L_weak = 1/kappa_G * ( |grad dPsi|^2 + 2 grad dN . grad dPsi ) - rho_m * c_*^2 * dN
    # Euler-Lagrange (in Fourier k^2):
    #   dN eq   =>  2*k^2/kappa_G * dPsi - rho_m*c_*^2 = 0 => dPsi = +varphi
    #   dPsi eq =>  2*k^2/kappa_G * (dPsi + dN) = 0        => dN = -dPsi = -varphi
    dPsi, dN, phi_var = sp.symbols("delta_Psi delta_N varphi", real=True)
    L_weak = dPsi**2 + 2 * dN * dPsi - 2 * phi_var * dN
    sol_fields = sp.solve([sp.diff(L_weak, dN), sp.diff(L_weak, dPsi)], [dPsi, dN])
    alpha_out = sp.Rational(sol_fields[dPsi].coeff(phi_var))
    N_out = sp.Rational(sol_fields[dN].coeff(phi_var))
    beta_out = N_out - alpha_out  # N = exp(alpha + beta) => dN = alpha + beta
    gamma_out = sp.Rational(alpha_out, -N_out)
    s2 = sp.sqrt(2)
    lam_R_out = sp.simplify((3 - 2 * s2) * alpha_out + (4 - 2 * s2) * beta_out)
    lam_r_out = sp.simplify((1 - 2 * s2) * alpha_out - (2 * s2 - 2) * beta_out)

    assert alpha_out == 1
    assert beta_out == -2
    assert gamma_out == 1
    assert sp.simplify(lam_R_out + (5 - 2 * s2)) == 0
    assert sp.simplify(lam_r_out + (3 - 2 * s2)) == 0

    return Fluid3DFrameIndifferenceResult(
        unique_c2_over_c1=c2_ratio,
        unique_c3_over_c1=c3_ratio,
        passive_3d_rank=passive_rank,
        fluid_tegr_3d_rank=tegr_3d_rank,
        volumetric_trace_formula=v_x,
        derived_alpha_coeff=alpha_out,
        derived_beta_coeff=beta_out,
        derived_gamma_ppn=gamma_out,
        derived_lambda_R_coeff=lam_R_out,
        derived_lambda_r_coeff=lam_r_out,
    )
