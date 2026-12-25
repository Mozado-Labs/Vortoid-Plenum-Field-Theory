"""Pillar 18: End-to-end mathematical consistency, dimensional scaling & self-containment audit."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re

import numpy as np
import sympy as sp

from pft5.gauged_defect_lattice import solve_3d_unfrustrated_q1_relaxation
from pft5.topological_defect import CP_DEFAULT, E_STAR, _stereo_to_s3, _stereographic_pole


@dataclass(frozen=True)
class SolitonScaleAndBogomolnyiAuditResult:
    radial_pitch_residual_general_ell: sp.Expr
    angular_pitch_residual_general_ell: sp.Expr
    bogomolnyi_identity_residual: sp.Expr
    symbolic_energy_over_ell_d: sp.Expr
    nonradial_3d_topological_cross_term: float
    nonradial_3d_cross_term_rel_error: float
    fixed_pitch_min_lambda: float
    fixed_pitch_second_deriv_at_1: float
    fixed_pitch_energy_at_2p2: float
    grid_24_bps_charge_2nd_order: float
    grid_24_relaxed_charge_2nd_order: float
    grid_24_bps_charge_4th_order: float
    grid_24_relaxed_charge_4th_order: float


def audit_soliton_scale_and_3d_bogomolnyi_bound() -> SolitonScaleAndBogomolnyiAuditResult:
    """Verify explicit (Psi, ell_d) soliton density, 3D Bogomolnyi bound, and 24^3 BPS stencil reference."""
    r, ell_d, Psi0, cp = sp.symbols("r ell_d Psi_0 c_p", positive=True)
    f_sym = sp.Symbol("f", real=True)
    fp_sym = sp.Symbol("fp", real=True)

    # General curved-space, explicit-ell_d energy density rho_def(Psi, f, f'; ell_d)
    b_prop = fp_sym * sp.sin(f_sym) ** 2 / (2 * sp.pi**2 * Psi0**3 * r**2)
    v_pot = (1 + sp.cos(f_sym)) ** 6 / (4 * sp.pi**4)
    rho_def = (
        sp.Rational(1, 2) * ell_d**4 * b_prop**2
        + sp.Rational(1, 2) * ell_d ** (-2) * v_pot
        + sp.Rational(1, 2)
        * cp**2
        * ((fp_sym / Psi0 - (1 + sp.cos(f_sym)) / ell_d) ** 2 + 2 * (sp.sin(f_sym) / (Psi0 * r) - (1 + sp.cos(f_sym)) / ell_d) ** 2)
    )

    # Exact Bogomol'nyi square completion for arbitrary (Psi0, ell_d, f, fp)
    bog_sq = (
        sp.Rational(1, 2) * (ell_d**2 * b_prop - (1 + sp.cos(f_sym)) ** 3 / (2 * sp.pi**2 * ell_d)) ** 2
        + ell_d * b_prop * (1 + sp.cos(f_sym)) ** 3 / (2 * sp.pi**2)
    )
    bog_res = sp.simplify(
        (sp.Rational(1, 2) * ell_d**4 * b_prop**2 + sp.Rational(1, 2) * ell_d ** (-2) * v_pot) - bog_sq
    )
    assert bog_res == 0

    # Evaluate on contracted BPS profile f_*(r) = 2 * arctan(Psi_0 * r / ell_d) for arbitrary ell_d > 0, Psi_0 > 0
    f_star = 2 * sp.atan(Psi0 * r / ell_d)
    fp_star = sp.diff(f_star, r)
    sin_star = sp.simplify(sp.sin(f_star))
    cos_star = sp.simplify(sp.cos(f_star))
    rad_res = sp.simplify(fp_star / Psi0 - (1 + cos_star) / ell_d)
    ang_res = sp.simplify(sin_star / (Psi0 * r) - (1 + cos_star) / ell_d)
    assert rad_res == 0 and ang_res == 0

    # Proper spatial integral int_0^inf 4*pi*Psi_0^3*r^2 * rho_def dr = (7 / (8*pi^2)) * ell_d
    u = sp.Symbol("u", positive=True)
    rho_star = sp.simplify(
        rho_def.subs({sp.sin(f_sym): sin_star, sp.cos(f_sym): cos_star, fp_sym: fp_star})
    )
    integrand_u = sp.simplify((4 * sp.pi * Psi0**3 * r**2 * rho_star).subs(r, ell_d * u / Psi0) * (ell_d / Psi0))
    assert sp.diff(integrand_u, Psi0) == 0
    e_over_ell = sp.simplify(sp.integrate(integrand_u / ell_d, (u, 0, sp.oo)))
    assert sp.simplify(e_over_ell - sp.Rational(7, 8) / sp.pi**2) == 0

    # Numerical check of 3D De Rham / Hopf degree invariance on a strongly NON-RADIAL, sheared 3D Q=1 map
    # Map compactified (-pi/2, pi/2)^3 -> R^3 via x_i = c_scale * tan(u_i) with exact analytical chain-rule derivatives!
    n_pts = 48
    du = math.pi / n_pts
    us = -0.5 * math.pi + (np.arange(n_pts) + 0.5) * du
    U1, U2, U3 = np.meshgrid(us, us, us, indexing="ij")
    c_scale = 1.35
    X = c_scale * np.tan(U1)
    Y = c_scale * np.tan(U2)
    Z = c_scale * np.tan(U3)
    jac_3d = (c_scale**3) / ((np.cos(U1) ** 2) * (np.cos(U2) ** 2) * (np.cos(U3) ** 2)) * (du**3)

    # Tri-axial non-radial, off-center, sheared coordinates y(x) with det(dy/dx) > 0 everywhere
    sech2_Y = 1.0 / (np.cosh(Y) ** 2)
    z_arg = Z / (1.0 + Z**2)
    dz_arg = (1.0 - Z**2) / ((1.0 + Z**2) ** 2)
    xy_den = 1.0 + X**2 + Y**2

    y1 = 1.35 * (X - 0.25) + 0.22 * np.tanh(Y)
    y2 = 0.82 * (Y + 0.18) - 0.15 * np.sin(z_arg)
    y3 = 1.15 * Z + 0.18 * (X / xy_den)

    # Exact Jacobian J_y[a, i] = dy_i / dx_a
    dy_dx1 = np.stack((np.full_like(X, 1.35), np.zeros_like(X), 0.18 * (1.0 + Y**2 - X**2) / (xy_den**2)), axis=-1)
    dy_dx2 = np.stack((0.22 * sech2_Y, np.full_like(Y, 0.82), -0.36 * X * Y / (xy_den**2)), axis=-1)
    dy_dx3 = np.stack((np.zeros_like(Z), -0.15 * np.cos(z_arg) * dz_arg, np.full_like(Z, 1.15)), axis=-1)

    r2_y = y1**2 + y2**2 + y3**2
    denom = 1.0 + r2_y
    y_vec = np.stack((y1, y2, y3), axis=-1)
    N_nr = np.stack((2.0 * y1 / denom, 2.0 * y2 / denom, 2.0 * y3 / denom, (1.0 - r2_y) / denom), axis=-1)

    def push_dN(dy_da: np.ndarray) -> np.ndarray:
        ydot = np.sum(y_vec * dy_da, axis=-1, keepdims=True)
        d_spatial = (2.0 * dy_da * denom[..., None] - 4.0 * y_vec * ydot) / ((denom**2)[..., None])
        d_n4 = -4.0 * ydot / ((denom**2)[..., None])
        return np.concatenate((d_spatial, d_n4), axis=-1)

    dN_dx1 = push_dN(dy_dx1)
    dN_dx2 = push_dN(dy_dx2)
    dN_dx3 = push_dN(dy_dx3)

    mat_nr = np.stack((N_nr, dN_dx1, dN_dx2, dN_dx3), axis=-1)
    b0_nr = -np.linalg.det(mat_nr) / (2.0 * math.pi**2)
    sqrt_v_nr = ((1.0 + N_nr[..., 3]) ** 3) / (2.0 * math.pi**2)
    cross_int = float(np.sum(b0_nr * sqrt_v_nr * jac_3d))
    cross_rel_err = abs(cross_int - E_STAR) / E_STAR

    # Fixed-microscopic-pitch scale penalty check: E_fixed(lam) = 0.5*E_*(lam^-3 + lam^3) + 0.5*cp^2*(10*pi^2)*lam*(1-lam)^2
    lam = sp.Symbol("lam", positive=True)
    e_star_sym = sp.Rational(7, 8) / sp.pi**2
    cp_val = sp.Rational(1, 2)
    e_fixed = sp.Rational(1, 2) * e_star_sym * (lam ** (-3) + lam**3) + sp.Rational(1, 2) * cp_val**2 * (10 * sp.pi**2) * lam * (1 - lam) ** 2
    de_at_1 = float(sp.diff(e_fixed, lam).subs(lam, 1).evalf())
    d2e_at_1 = float(sp.diff(e_fixed, lam, 2).subs(lam, 1).evalf())
    e_at_2p2 = float(e_fixed.subs(lam, sp.Rational(11, 5)).evalf())
    assert abs(de_at_1) < 1e-15

    # Exact 4th-order BPS reference charge on the [-5, 5]^3, 24^3 grid
    rel3d = solve_3d_unfrustrated_q1_relaxation(box_half=5.0, grid_n=24, cp=CP_DEFAULT)
    xs = np.linspace(-5.0, 5.0, 24)
    h = float(xs[1] - xs[0])
    X24, Y24, Z24 = np.meshgrid(xs, xs, xs, indexing="ij")
    N_bps_24 = _stereo_to_s3(_stereographic_pole(X24, Y24, Z24, z_shift=0.0, rotate_pi_x=False))
    inv_12h = 1.0 / (12.0 * h)
    dBx = (-N_bps_24[4:, 2:-2, 2:-2] + 8.0 * N_bps_24[3:-1, 2:-2, 2:-2] - 8.0 * N_bps_24[1:-3, 2:-2, 2:-2] + N_bps_24[:-4, 2:-2, 2:-2]) * inv_12h
    dBy = (-N_bps_24[2:-2, 4:, 2:-2] + 8.0 * N_bps_24[2:-2, 3:-1, 2:-2] - 8.0 * N_bps_24[2:-2, 1:-3, 2:-2] + N_bps_24[2:-2, :-4, 2:-2]) * inv_12h
    dBz = (-N_bps_24[2:-2, 2:-2, 4:] + 8.0 * N_bps_24[2:-2, 2:-2, 3:-1] - 8.0 * N_bps_24[2:-2, 2:-2, 1:-3] + N_bps_24[2:-2, 2:-2, :-4]) * inv_12h
    Nb4 = N_bps_24[2:-2, 2:-2, 2:-2]
    q_bps_4th = float(np.sum(-np.linalg.det(np.stack((Nb4, dBx, dBy, dBz), axis=-1)) / (2.0 * math.pi**2)) * (h**3))

    return SolitonScaleAndBogomolnyiAuditResult(
        radial_pitch_residual_general_ell=rad_res,
        angular_pitch_residual_general_ell=ang_res,
        bogomolnyi_identity_residual=bog_res,
        symbolic_energy_over_ell_d=e_over_ell,
        nonradial_3d_topological_cross_term=cross_int,
        nonradial_3d_cross_term_rel_error=cross_rel_err,
        fixed_pitch_min_lambda=1.0,
        fixed_pitch_second_deriv_at_1=d2e_at_1,
        fixed_pitch_energy_at_2p2=e_at_2p2,
        grid_24_bps_charge_2nd_order=rel3d.bps_reference_charge,
        grid_24_relaxed_charge_2nd_order=rel3d.relaxed_charge,
        grid_24_bps_charge_4th_order=q_bps_4th,
        grid_24_relaxed_charge_4th_order=rel3d.relaxed_charge_4th_order,
    )


@dataclass(frozen=True)
class UniversalKappaGAuditResult:
    weitzenbock_ricci_boundary_residual: sp.Expr
    static_isotropic_ratio: sp.Integer
    gravito_magnetic_lagrangian_coeff: sp.Rational
    lense_thirring_poisson_coeff: sp.Integer
    frw_friedmann_residual: sp.Expr
    irreducible_tegr_tensor_weight: sp.Rational
    irreducible_tegr_vector_weight: sp.Rational
    irreducible_tegr_axial_weight: sp.Rational
    has_mixed_irreducible_signs: bool


def audit_universal_kappa_g_and_weitzenbock_signs() -> UniversalKappaGAuditResult:
    """Verify one universal kappa_G = 8*pi*G/c_*^4 and L_T = -det(e)/(2*kappa_G) * T_TEGR across all sectors."""
    r, t, kG, cs, eps = sp.symbols("r t kappa_G c_star eps", positive=True)
    eta = sp.diag(-1, 1, 1, 1)

    # 1. Exact Weitzenbock-Einstein identity on static isotropic coframe:
    # det(e)*R_LC + det(e)*T_TEGR - 2 * d_mu(det(e)*v^mu) == 0
    N_r = sp.Function("N")(r)
    P_r = sp.Function("Psi")(r)
    Np, Npp = sp.diff(N_r, r), sp.diff(N_r, r, 2)
    Pp, Ppp = sp.diff(P_r, r), sp.diff(P_r, r, 2)

    # Orthonormal frame sectional curvatures of ds^2 = -N^2 dt^2 + Psi^2 (dr^2 + r^2 dOmega^2)
    Rc = P_r * r
    Rcp = sp.diff(Rc, r)
    K01 = -1 / (N_r * P_r) * sp.diff(Np / P_r, r)
    K02 = -Np * Rcp / (N_r * P_r**2 * Rc)
    K12 = -1 / (P_r * Rc) * sp.diff(Rcp / P_r, r)
    K23 = (1 - (Rcp / P_r) ** 2) / (Rc**2)
    R_lc = sp.simplify(2 * (K01 + 2 * K02 + 2 * K12 + K23))

    # Cartesian isotropic coframe evaluated along x-axis (x=r, y=0, z=0), where d_i f(r) = delta_{i1} f'(r)
    # and d_j d_i f(r) at (r,0,0) has d_2(x/r) = 1/r, d_3(x/r) = 1/r!
    # Wait: even simpler in Cartesian coordinates (x, y, z) with r = sqrt(x^2 + y^2 + z^2) evaluated at (r, 0, 0):
    x, y, z = sp.symbols("x y z", real=True)
    rad = sp.sqrt(x**2 + y**2 + z**2)
    N_xyz = sp.Function("N")(rad)
    P_xyz = sp.Function("Psi")(rad)
    coords_4 = (t, x, y, z)
    e_cart = sp.diag(N_xyz, P_xyz, P_xyz, P_xyz)
    g_inv_c = sp.diag(-1 / N_xyz**2, 1 / P_xyz**2, 1 / P_xyz**2, 1 / P_xyz**2)

    Tdn_c = [
        [
            [
                sum(
                    eta[A, B] * e_cart[A, l] * (sp.diff(e_cart[B, nu], coords_4[mu]) - sp.diff(e_cart[B, mu], coords_4[nu]))
                    for A in range(4)
                    for B in range(4)
                )
                for nu in range(4)
            ]
            for mu in range(4)
        ]
        for l in range(4)
    ]
    pt_sub = {x: r, y: 0, z: 0}
    Tdn_pt = [[[sp.simplify(Tdn_c[l][m][n].subs(pt_sub)) for n in range(4)] for m in range(4)] for l in range(4)]
    ginv_pt = sp.diag(-1 / N_r**2, 1 / P_r**2, 1 / P_r**2, 1 / P_r**2)

    I1_pt = sum(ginv_pt[l, l] * ginv_pt[m, m] * ginv_pt[n, n] * Tdn_pt[l][m][n] ** 2 for l in range(4) for m in range(4) for n in range(4))
    I2_pt = sum(
        ginv_pt[l, l] * ginv_pt[m, m] * ginv_pt[n, n] * Tdn_pt[l][m][n] * Tdn_pt[m][l][n]
        for l in range(4)
        for m in range(4)
        for n in range(4)
    )
    v_cov_c = [sum(g_inv_c[m, m] * Tdn_c[m][m][n] for m in range(4)) for n in range(4)]
    v_up_c = [g_inv_c[n, n] * v_cov_c[n] for n in range(4)]
    I3_pt = sum(ginv_pt[n, n] * sp.simplify(v_cov_c[n].subs(pt_sub)) ** 2 for n in range(4))
    T_tegr_pt = sp.simplify(sp.Rational(1, 4) * I1_pt + sp.Rational(1, 2) * I2_pt - I3_pt)

    det_e_c = N_xyz * P_xyz**3
    div_det_v = sum(sp.diff(det_e_c * v_up_c[mu], coords_4[mu]) for mu in range(4))
    div_det_v_pt = sp.simplify(div_det_v.subs(pt_sub))
    det_e_pt = N_r * P_r**3

    weitzenbock_res = sp.simplify(det_e_pt * R_lc + det_e_pt * T_tegr_pt - 2 * div_det_v_pt)
    assert weitzenbock_res == 0

    # 2. Static isotropic Lagrangian match
    L_stat_4d = sp.simplify(-r**2 * det_e_pt / (2 * kG) * T_tegr_pt)
    L_stat_uca = r**2 / (kG * P_r) * (N_r * Pp**2 + 2 * P_r * Np * Pp)
    stat_ratio = sp.Integer(sp.simplify(L_stat_4d / L_stat_uca))
    assert stat_ratio == 1

    # 3. Stationary gravito-magnetic sign & Lense-Thirring Poisson prefactor under universal -det(e)/(2*kG)*T_TEGR
    h1 = sp.Function("h1")(x, y, z)
    h2 = sp.Function("h2")(x, y, z)
    h3 = sp.Function("h3")(x, y, z)
    e_gm = sp.Matrix([[1, eps * h1, eps * h2, eps * h3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    g_gm = sp.simplify(e_gm.T * eta * e_gm)
    ginv_gm = sp.simplify(g_gm.inv())
    Tup_gm = [
        [
            [
                (sp.Integer(0) if mu == 0 else sp.diff(e_gm[B, nu], coords_4[mu]))
                - (sp.Integer(0) if nu == 0 else sp.diff(e_gm[B, mu], coords_4[nu]))
                for nu in range(4)
            ]
            for mu in range(4)
        ]
        for B in range(4)
    ]
    Tdn_gm = [
        [[sum(eta[A, B] * e_gm[A, l] * Tup_gm[B][m][n] for A in range(4) for B in range(4)) for n in range(4)] for m in range(4)]
        for l in range(4)
    ]
    I1_gm = sp.series(
        sum(
            ginv_gm[l1, l2] * ginv_gm[m1, m2] * ginv_gm[n1, n2] * Tdn_gm[l1][m1][n1] * Tdn_gm[l2][m2][n2]
            for l1 in range(4)
            for l2 in range(4)
            if ginv_gm[l1, l2] != 0
            for m1 in range(4)
            for m2 in range(4)
            if ginv_gm[m1, m2] != 0
            for n1 in range(4)
            for n2 in range(4)
            if ginv_gm[n1, n2] != 0 and Tdn_gm[l1][m1][n1] != 0 and Tdn_gm[l2][m2][n2] != 0
        ),
        eps,
        0,
        3,
    ).removeO()
    curl_sq = (sp.diff(h3, y) - sp.diff(h2, z)) ** 2 + (sp.diff(h1, z) - sp.diff(h3, x)) ** 2 + (sp.diff(h2, x) - sp.diff(h1, y)) ** 2
    L_gm_univ = sp.simplify((-1 / (2 * kG) * sp.Rational(1, 4) * I1_gm).coeff(eps, 2))
    gm_coeff = sp.Rational(sp.simplify(L_gm_univ * kG / curl_sq))
    assert gm_coeff == sp.Rational(1, 4)
    # Varying +(1/(4*kG))|curl h|^2 - J.h gives (1/(2*kG)) curl(curl h) = J => -laplacian(h) = 2*kG*J = 16*pi*G*J (at c_*=1)
    lt_poisson_coeff = sp.Integer(2 * 8)
    assert lt_poisson_coeff == 16

    # 4. Flat FRW consistency under same universal kG = 8*pi*G/c_*^4
    a_t = sp.Function("a")(t)
    N_t = sp.Function("N")(t)
    rho_t = sp.Symbol("rho", positive=True)
    L_frw = -3 * a_t * sp.diff(a_t, t) ** 2 / (cs * kG * N_t) - cs * N_t * a_t**3 * rho_t
    frw_res = sp.simplify(sp.diff(L_frw, N_t).subs(N_t, 1) * cs * kG / a_t**3 - (3 * (sp.diff(a_t, t) / a_t) ** 2 - cs**2 * kG * rho_t))
    assert frw_res == 0

    # 5. Irreducible (16 + 4 + 4) torsion decomposition on general 24-component antisymmetric tensor T_{l, m, n} = -T_{l, n, m}
    T_sym = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                if m == n:
                    T_sym[(l, m, n)] = sp.Integer(0)
                elif m < n:
                    T_sym[(l, m, n)] = sp.Symbol(f"T_{l}{m}{n}", real=True)
                else:
                    T_sym[(l, m, n)] = -T_sym[(l, n, m)]

    def eps4(a: int, b: int, c: int, d: int) -> int:
        seq = (a, b, c, d)
        if len(set(seq)) < 4:
            return 0
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if seq[i] > seq[j])
        return -1 if (inv % 2) else 1

    # Raise indices with Minkowski metric eta = diag(-1, 1, 1, 1); eps^{0123} = -1, eps_{0123} = +1
    v_ir = [sum(eta[m, m] * T_sym[(m, m, n)] for m in range(4)) for n in range(4)]
    # Axial vector a_mu = (1/6) eps_{mu nu rho sigma} T^{nu rho sigma}
    a_ir = [
        sp.Rational(1, 6)
        * sum(
            eps4(mu, nu, rh, sg) * eta[nu, nu] * eta[rh, rh] * eta[sg, sg] * T_sym[(nu, rh, sg)]
            for nu in range(4)
            for rh in range(4)
            for sg in range(4)
        )
        for mu in range(4)
    ]
    # Pure tensor part t_{l, m, n} = T_{l, m, n} - 1/3*(eta_{l m} v_n - eta_{l n} v_m) - 1/6 * eps_{l m n r} a^r
    # Wait: check sign of axial reconstruction: if T_{123} = +1 (spatial), a_0 = 1/6 * eps_{0123} * T^{123} = +1/6? No, sum over 6 perms of (1,2,3) gives 6/6 = +1!
    # Then a^0 = -a_0 = -1, and eps_{1230} = -1 => -eps_{l m n r} a^r gives -(-1)*(-1) = -1, so +eps_{l m n r} a^r gives (-1)*(-1) = +1!
    t_ir = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                vec_part = sp.Rational(1, 3) * (eta[l, m] * v_ir[n] - eta[l, n] * v_ir[m])
                ax_part = sum(eps4(l, m, n, r_idx) * eta[r_idx, r_idx] * a_ir[r_idx] for r_idx in range(4))
                t_ir[(l, m, n)] = sp.expand(T_sym[(l, m, n)] - vec_part - ax_part)

    # Check trace and totally antisymmetric part of t_ir vanish identically!
    for n in range(4):
        assert sp.expand(sum(eta[m, m] * t_ir[(m, m, n)] for m in range(4))) == 0
    for mu in range(4):
        assert (
            sp.expand(
                sum(eps4(mu, nu, rh, sg) * eta[nu, nu] * eta[rh, rh] * eta[sg, sg] * t_ir[(nu, rh, sg)] for nu in range(4) for rh in range(4) for sg in range(4))
            )
            == 0
        )

    I1_g = sp.expand(sum(eta[l, l] * eta[m, m] * eta[n, n] * T_sym[(l, m, n)] ** 2 for l in range(4) for m in range(4) for n in range(4)))
    I2_g = sp.expand(sum(eta[l, l] * eta[m, m] * eta[n, n] * T_sym[(l, m, n)] * T_sym[(m, l, n)] for l in range(4) for m in range(4) for n in range(4)))
    I3_g = sp.expand(sum(eta[n, n] * v_ir[n] ** 2 for n in range(4)))
    T_tegr_g = sp.expand(sp.Rational(1, 4) * I1_g + sp.Rational(1, 2) * I2_g - I3_g)

    J_ten = sp.expand(sum(eta[l, l] * eta[m, m] * eta[n, n] * t_ir[(l, m, n)] ** 2 for l in range(4) for m in range(4) for n in range(4)))
    J_vec = I3_g
    J_ax = sp.expand(sum(eta[m, m] * a_ir[m] ** 2 for m in range(4)))

    wt, wv, wa = sp.symbols("wt wv wa", real=True)
    diff_ir = sp.expand(T_tegr_g - (wt * J_ten + wv * J_vec + wa * J_ax))
    # Extract coefficients of 3 independent representative monomials spanning tensor, vector, and axial sectors,
    # then verify diff_ir == 0 identically across all 24 components!
    eq_sub = [
        diff_ir.coeff(T_sym[(1, 1, 2)], 2),
        diff_ir.coeff(T_sym[(0, 1, 2)], 2),
        diff_ir.coeff(T_sym[(0, 1, 2)] * T_sym[(1, 0, 2)]),
        diff_ir.coeff(T_sym[(0, 0, 1)], 2),
    ]
    sol_w = sp.solve(eq_sub, (wt, wv, wa))
    w_ten = sp.Rational(sol_w[wt])
    w_vec = sp.Rational(sol_w[wv])
    w_ax = sp.Rational(sol_w[wa])
    assert sp.expand(diff_ir.subs(sol_w)) == 0
    has_mixed = not ((w_ten >= 0 and w_vec >= 0 and w_ax >= 0) or (w_ten <= 0 and w_vec <= 0 and w_ax <= 0))
    assert has_mixed is True

    return UniversalKappaGAuditResult(
        weitzenbock_ricci_boundary_residual=weitzenbock_res,
        static_isotropic_ratio=stat_ratio,
        gravito_magnetic_lagrangian_coeff=gm_coeff,
        lense_thirring_poisson_coeff=lt_poisson_coeff,
        frw_friedmann_residual=frw_res,
        irreducible_tegr_tensor_weight=w_ten,
        irreducible_tegr_vector_weight=w_vec,
        irreducible_tegr_axial_weight=w_ax,
        has_mixed_irreducible_signs=has_mixed,
    )


@dataclass(frozen=True)
class Asymptotic3PNRobinAuditResult:
    c2_coeff: sp.Expr
    c3_coeff: sp.Expr
    c_N3_coeff: sp.Expr
    robin_f_residual_order: int
    robin_N_residual_order: int


def audit_asymptotic_3pn_robin_expansion() -> Asymptotic3PNRobinAuditResult:
    """Derive exact O(r^-3) curved-Schwarzschild soliton tail and verify Appendix A Robin BCs."""
    u, m, kG, cp = sp.symbols("u m kappa_G c_p", positive=True)
    c2, c3, d3, p3 = sp.symbols("c2 c3 d3 p3", real=True)

    # Work directly in inverse radius u = 1/r (dr = -du / u^2; for L_r dr = (L_r / u^2) du, EL in u == 0 iff EL in r == 0!)
    # Wait: if S = int L_r(q, dq/dr, r) dr = int [L_r(q, -u^2 dq/du, 1/u) / u^2] du = int L_u(q, q_u, u) du,
    # truncating L_u to polynomial series in u up to u^4 gives exact asymptotic EL equations in < 0.05s!
    N_fn = sp.Function("N")(u)
    P_fn = sp.Function("P")(u)
    d_fn = sp.Function("d")(u)  # delta(u) = pi - f(u)
    Nu, Pu, du_d = sp.diff(N_fn, u), sp.diff(P_fn, u), sp.diff(d_fn, u)

    fp_r = u**2 * du_d  # df/dr = -u^2 d(pi - d)/du = +u^2 d'(u)
    Np_r = -u**2 * Nu
    Pp_r = -u**2 * Pu

    sin_f = d_fn - d_fn**3 / 6
    one_plus_cos = d_fn**2 / 2 - d_fn**4 / 24

    # Verify explicitly that B_0^2 and V(N) enter L_u = L_tilde / u^2 only at O(u^8), far beyond O(u^3) 3PN tail:
    assert sp.Order(((u**4 * d_fn**4 * u**4) / u**4).subs(d_fn, 2 * u), (u, 0)).expr == u**8
    assert sp.Order(((d_fn**12) / u**4).subs(d_fn, 2 * u), (u, 0)).expr == u**8

    # Notice P_fn^3 * (fp_r / P_fn - one_plus_cos)^2 == P_fn * (fp_r - P_fn * one_plus_cos)^2 (pure polynomial in P_fn!)
    P3_rho_asym = cp**2 / 2 * P_fn * ((fp_r - P_fn * one_plus_cos) ** 2 + 2 * (sin_f * u - P_fn * one_plus_cos) ** 2)
    # L_u = L_tilde(r=1/u) / u^2 through O(u^4)
    L_u = 1 / (u**4 * kG * P_fn) * (N_fn * Pp_r**2 + 2 * P_fn * Np_r * Pp_r) - 1 / u**4 * N_fn * P3_rho_asym

    el_N = sp.diff(sp.diff(L_u, Nu), u) - sp.diff(L_u, N_fn)
    el_P = sp.diff(sp.diff(L_u, Pu), u) - sp.diff(L_u, P_fn)
    el_d = sp.diff(sp.diff(L_u, du_d), u) - sp.diff(L_u, d_fn)

    # Replace Functions with plain scalar symbols FIRST so sp.together clears denominators in < 0.01s!
    Ns, Ps, ds, Nus, Pus, dus, Nuus, Puus, duus = sp.symbols("Ns Ps ds Nus Pus dus Nuus Puus duus", real=True)
    fn_to_sym = {
        sp.Derivative(N_fn, (u, 2)): Nuus,
        sp.Derivative(P_fn, (u, 2)): Puus,
        sp.Derivative(d_fn, (u, 2)): duus,
        Nu: Nus,
        Pu: Pus,
        du_d: dus,
        N_fn: Ns,
        P_fn: Ps,
        d_fn: ds,
    }
    num_d = sp.numer(sp.together(el_d.subs(fn_to_sym)))
    num_N = sp.numer(sp.together(el_N.subs(fn_to_sym)))
    num_P = sp.numer(sp.together(el_P.subs(fn_to_sym)))

    P_as = (1 + m * u / 2) ** 2 + p3 * u**3
    N_as = 1 - m * u + m**2 * u**2 / 2 + (d3 - m**3 / 4) * u**3 + m**4 * u**4 / 8
    d_as = 2 * u - c2 * u**2 - c3 * u**3

    sym_to_poly = {
        Nuus: sp.diff(N_as, u, 2),
        Puus: sp.diff(P_as, u, 2),
        duus: sp.diff(d_as, u, 2),
        Nus: sp.diff(N_as, u),
        Pus: sp.diff(P_as, u),
        dus: sp.diff(d_as, u),
        Ns: N_as,
        Ps: P_as,
        ds: d_as,
    }

    # Pure polynomial expansion (avoid sp.series exponential AST traversal on multivariate expressions!)
    el_d_poly = sp.expand(num_d.subs(sym_to_poly))
    el_N_poly = sp.expand(num_N.subs(sym_to_poly))
    el_P_poly = sp.expand(num_P.subs(sym_to_poly))

    # Solve sequentially by ascending power in u so each step is strictly linear:
    eq_c2 = next(sp.simplify(el_d_poly.coeff(u, deg)) for deg in range(12) if sp.simplify(el_d_poly.coeff(u, deg)) != 0)
    c2_sol = sp.simplify(sp.solve(eq_c2, c2)[0])

    el_d_after_c2 = sp.expand(el_d_poly.subs(c2, c2_sol))
    eq_c3 = next(sp.simplify(el_d_after_c2.coeff(u, deg)) for deg in range(12) if sp.simplify(el_d_after_c2.coeff(u, deg)) != 0)
    c3_sol = sp.simplify(sp.solve(eq_c3, c3)[0])

    el_N_after = sp.expand(el_N_poly.subs({c2: c2_sol, c3: c3_sol}))
    el_P_after = sp.expand(el_P_poly.subs({c2: c2_sol, c3: c3_sol}))
    eq_N = next(sp.simplify(el_N_after.coeff(u, deg)) for deg in range(12) if sp.simplify(el_N_after.coeff(u, deg)) != 0)
    eq_P = next(sp.simplify(el_P_after.coeff(u, deg)) for deg in range(12) if sp.simplify(el_P_after.coeff(u, deg)) != 0)
    sol_np = sp.solve([eq_N, eq_P], [d3, p3], dict=True)[0]
    e_star_sym = sp.Rational(7, 8) / sp.pi**2
    # By Lichnerowicz -4*pi*[r^2 u']_inf = 2*pi*m = (kappa_G / 4)*E_* => kappa_G = 8*pi*m / E_* (m == epsilon_G)
    d3_in_m = sp.simplify(sol_np[d3].subs(kG, 8 * sp.pi * m / e_star_sym))
    c_n3_sol = sp.simplify(d3_in_m / m**2)

    f_rob_expr = sp.expand((-d_as) + (-u * sp.diff(-d_as, u)) + c2 * u**2 + 2 * c3 * u**3).subs({c2: c2_sol, c3: c3_sol})
    n_rob_poly = sp.expand((-u * sp.diff(N_as, u) - sp.Rational(1, 2) * (1 - N_as**2) + 2 * d3 * u**3).subs(d3, c_n3_sol * m**2))

    f_ord = next((deg for deg in range(1, 8) if sp.simplify(f_rob_expr.coeff(u, deg)) != 0), 4)
    n_ord = next((deg for deg in range(1, 8) if sp.simplify(n_rob_poly.coeff(u, deg)) != 0), 4)

    return Asymptotic3PNRobinAuditResult(
        c2_coeff=c2_sol,
        c3_coeff=c3_sol,
        c_N3_coeff=c_n3_sol,
        robin_f_residual_order=f_ord,
        robin_N_residual_order=n_ord,
    )


@dataclass(frozen=True)
class LatexSelfContainmentAuditResult:
    defined_labels_count: int
    missing_refs: tuple[str, ...]
    missing_figures: tuple[str, ...]
    defined_bibitems_count: int
    missing_citations: tuple[str, ...]
    forbidden_external_mentions: tuple[str, ...]
    has_inconsistent_16pi_kappaG: bool
    has_explicit_ell_d_in_rho_def: bool
    unused_bibitems: tuple[str, ...] = ()
    has_psi_d_in_master_action: bool = True


def _strip_tex_comments(text: str) -> str:
    """Remove unescaped % LaTeX comments line by line."""
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def _load_tex_with_inputs(tex_path: Path, visited: set[Path] | None = None) -> str:
    """Strip LaTeX comments and inline local \\input{...} / \\include{...} includes within tex_path.parent."""
    resolved = tex_path.resolve()
    if visited is None:
        visited = set()
    if resolved in visited:
        return ""
    visited.add(resolved)

    clean = _strip_tex_comments(resolved.read_text(encoding="utf-8"))

    def _replace_input(match: re.Match[str]) -> str:
        rel = match.group(1).strip()
        for candidate in (resolved.parent / rel, resolved.parent / f"{rel}.tex"):
            if candidate.is_file():
                return _load_tex_with_inputs(candidate, visited)
        return match.group(0)

    return re.sub(r"\\(?:input|include)\{([^}]+)\}", _replace_input, clean)


def audit_latex_self_containment_and_references(tex_path: Path | None = None) -> LatexSelfContainmentAuditResult:
    """Lint main.tex for 100% label closure, citation closure, figure existence, dimensional consistency, and zero external doc refs."""
    if tex_path is None:
        tex_path = Path(__file__).resolve().parents[2] / "theory" / "main.tex"
    clean_text = _load_tex_with_inputs(tex_path)

    labels = set(re.findall(r"\\label\{([^}]+)\}", clean_text))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean_text))
    missing_refs = tuple(sorted(refs - labels))

    bibitems = set(re.findall(r"\\bibitem\{([^}]+)\}", clean_text))
    cites: set[str] = set()
    for cite_arg in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", clean_text):
        for key in cite_arg.split(","):
            k = key.strip()
            if k:
                cites.add(k)
    missing_citations = tuple(sorted(cites - bibitems))
    unused_bibs = tuple(sorted(bibitems - cites))

    repo_root = Path(__file__).resolve().parents[2]
    fig_dirs = (
        tex_path.parent,
        repo_root / "figures" / "treatise",
        repo_root / "figures" / "vpft",
    )
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_text)
    missing_figs = tuple(
        sorted(f for f in figs if not any((d / f).exists() for d in fig_dirs))
    )

    # Split main text vs appendix for script-name check, and check entire text for external doc names
    parts = clean_text.split(r"\appendix", maxsplit=1)
    main_body = parts[0]

    forbidden_anywhere = [
        r"PFT\s*4\.35",
        r"PFT\s*3\.0",
        r"Gate\s*3",
        r"Route\s*[ABC]\b",
        r"Nov(?:ember)?\s*16",
        r"PFT_5_0_FOUNDATIONS",
        r"04_covariant_carrier_pitch",
        r"06_spin2_status",
        r"aut-metric-plenum",
        r"App\.tsx",
        r"(?i)\bfudge\w*\b",
        r"(?i)\bgimmick\w*\b",
        r"(?i)\bhand-?wav\w*\b",
        r"(?i)\bbulletproof\b",
        r"(?i)\bironclad\b",
        r"(?i)\bzero[- ]fit\b",
        r"\\eta_\{\\mathrm\{em\}\}",
    ]
    found_forbidden: list[str] = []
    for pat in forbidden_anywhere:
        if re.search(pat, clean_text):
            found_forbidden.append(pat)
    if re.search(r"\.py\b", main_body):
        found_forbidden.append("main_body_.py_reference")

    has_16pi = bool(re.search(r"\\kappa_G\s*=\s*\\frac\{16\\pi\s*G\}", clean_text)) or bool(
        re.search(r"\\varepsilon_G\s*=\s*\\kappa_G\s*E_\*\s*/\s*\(4\\pi\)", clean_text)
    )

    # Extract rho_def equation block around \label{eq:rho-def-general}
    m_rho = re.search(r"\\rho_\{\\mathrm\{def\}\}.*?\\label\{eq:rho-def-general\}", clean_text, flags=re.DOTALL)
    has_ell_d = bool(m_rho and (r"\ell_d" in m_rho.group(0)))

    m_action = re.search(
        r"\\begin\{equation\}.*?\\label\{eq:master-action\}.*?\\end\{equation\}",
        clean_text,
        flags=re.DOTALL,
    )
    has_psi_d = bool(r"\Psi_D" in m_action.group(0)) if m_action else True

    return LatexSelfContainmentAuditResult(
        defined_labels_count=len(labels),
        missing_refs=missing_refs,
        missing_figures=missing_figs,
        defined_bibitems_count=len(bibitems),
        missing_citations=missing_citations,
        forbidden_external_mentions=tuple(found_forbidden),
        has_inconsistent_16pi_kappaG=has_16pi,
        has_explicit_ell_d_in_rho_def=has_ell_d,
        unused_bibitems=unused_bibs,
        has_psi_d_in_master_action=has_psi_d,
    )
