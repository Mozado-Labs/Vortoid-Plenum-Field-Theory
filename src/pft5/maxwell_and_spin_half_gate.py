"""Pillar 12: (3+1)D Maxwell lightcone & Lorentz force + Finkelstein-Rubinstein spin-1/2 dipole."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class MaxwellDynamicsResult:
    conformal_alpha_derivative: sp.Expr
    c_em_over_c_op: sp.Expr
    c_em_over_c_gw: sp.Expr
    gauge_null_residual: sp.Matrix
    offshell_rank: int
    onshell_rank: int
    transverse_eigenvalue: sp.Expr
    div_B_residual: sp.Expr
    faraday_residual: sp.Matrix
    lorentz_force_residuals: sp.Matrix
    w_sweep: np.ndarray
    photon_transverse_band: np.ndarray


def prove_3plus1_maxwell_lightcone_and_lorentz_force() -> MaxwellDynamicsResult:
    """Prove 4D conformal alpha-invariance, c_EM = c_GW = c_op, U(1) rank, Bianchi, and Lorentz force."""
    alpha, beta, c_star, w, k = sp.symbols("alpha beta c_star w k", positive=True)
    e1, e2, e3, b1, b2, b3 = sp.symbols("E1 E2 E3 B1 B2 B3", real=True)

    # 1. Operational metric g_op = exp(2*alpha) * diag(-c_*^2*exp(2*beta), 1, 1, 1)
    g_inv = sp.exp(-2 * alpha) * sp.diag(-1 / (c_star**2 * sp.exp(2 * beta)), 1, 1, 1)
    sqrt_minus_g = c_star * sp.exp(4 * alpha + beta)

    F_sym = sp.Matrix(
        [
            [0, -e1, -e2, -e3],
            [e1, 0, b3, -b2],
            [e2, -b3, 0, b1],
            [e3, b2, -b1, 0],
        ]
    )
    L_em = -sp.Rational(1, 4) * sqrt_minus_g * sum(
        g_inv[mu, rho] * g_inv[nu, sig] * F_sym[mu, nu] * F_sym[rho, sig]
        for mu in range(4)
        for nu in range(4)
        for rho in range(4)
        for sig in range(4)
    )
    L_em_simp = sp.simplify(L_em)
    c_op = c_star * sp.exp(beta)
    expected_L = (e1**2 + e2**2 + e3**2) / (2 * c_op) - c_op * (b1**2 + b2**2 + b3**2) / 2
    assert sp.simplify(L_em_simp - expected_L) == 0

    dL_dalpha = sp.simplify(sp.diff(L_em_simp, alpha))
    assert dL_dalpha == 0

    # 2. 4x4 Fourier Maxwell wave operator for plane wave along z: omega = w * c_op * k
    a0, a1, a2, a3 = sp.symbols("a0 a1 a2 a3", real=True)
    a_vec = [a0, a1, a2, a3]
    k_cov = [-w * c_op * k, sp.Integer(0), sp.Integer(0), k]
    F_fourier = sp.Matrix([[k_cov[mu] * a_vec[nu] - k_cov[nu] * a_vec[mu] for nu in range(4)] for mu in range(4)])
    E_f = [-F_fourier[0, i] for i in range(1, 4)]
    B_f = [F_fourier[2, 3], F_fourier[3, 1], F_fourier[1, 2]]
    L_quad = (sum(ei**2 for ei in E_f) / (2 * c_op) - c_op * sum(bi**2 for bi in B_f) / 2) / (c_op * k**2)
    # Potential-minus-kinetic Hessian matches positive-restoring convention (+1 - w^2) of TEGR (2 - 2*w^2)
    M_em = sp.Matrix([[-sp.simplify(sp.diff(L_quad, a_vec[i], a_vec[j])) for j in range(4)] for i in range(4)])

    k_col = sp.Matrix(k_cov)
    gauge_res = sp.simplify(M_em * k_col)
    assert gauge_res == sp.zeros(4, 1)

    M_unit = M_em.subs(c_op, 1)
    offshell_rank = M_unit.subs(w, 2).rank()
    onshell_rank = M_unit.subs(w, 1).rank()
    assert offshell_rank == 3 and onshell_rank == 1

    # Transverse photon eigenmodes a = e_x, e_y give eigenvalue 1 - w^2 -> c_EM == c_op == c_GW
    e_x = sp.Matrix([0, 1, 0, 0])
    trans_eig = sp.simplify((M_unit * e_x)[1])
    assert sp.simplify(trans_eig - (1 - w**2)) == 0
    w_root = sp.solve(trans_eig, w**2)[0]
    assert sp.simplify(w_root - 1) == 0

    # 3. Exact (3+1)D Bianchi identities and Lorentz force density conservation -d_mu T^mu_i == rho*E_i + (J x B)_i
    t, x, y, z = sp.symbols("t x y z", real=True)
    coords = (t, x, y, z)
    A0 = sp.Function("A0")(*coords)
    A1 = sp.Function("A1")(*coords)
    A2 = sp.Function("A2")(*coords)
    A3 = sp.Function("A3")(*coords)
    A_fields = (A0, A1, A2, A3)

    F_down = [[sp.diff(A_fields[nu], coords[mu]) - sp.diff(A_fields[mu], coords[nu]) for nu in range(4)] for mu in range(4)]
    eta = sp.diag(-1, 1, 1, 1)
    F_up = [
        [
            sum(eta[mu, a] * eta[nu, b] * F_down[a][b] for a in range(4) for b in range(4))
            for nu in range(4)
        ]
        for mu in range(4)
    ]
    E_vec = sp.Matrix([-F_down[0][1], -F_down[0][2], -F_down[0][3]])
    B_vec = sp.Matrix([F_down[2][3], F_down[3][1], F_down[1][2]])

    div_B = sp.simplify(sp.diff(B_vec[0], x) + sp.diff(B_vec[1], y) + sp.diff(B_vec[2], z))
    faraday = sp.Matrix(
        [
            sp.simplify(sp.diff(B_vec[0], t) + sp.diff(E_vec[2], y) - sp.diff(E_vec[1], z)),
            sp.simplify(sp.diff(B_vec[1], t) + sp.diff(E_vec[0], z) - sp.diff(E_vec[2], x)),
            sp.simplify(sp.diff(B_vec[2], t) + sp.diff(E_vec[1], x) - sp.diff(E_vec[0], y)),
        ]
    )
    assert div_B == 0 and faraday == sp.zeros(3, 1)

    # Current density from inhomogeneous Maxwell d_mu F^{mu nu} = -J^nu
    J_up = [-sum(sp.diff(F_up[mu][nu], coords[mu]) for mu in range(4)) for nu in range(4)]
    rho_e = J_up[0]
    J_spatial = sp.Matrix(J_up[1:4])

    F_sq = sum(F_up[a][b] * F_down[a][b] for a in range(4) for b in range(4))
    T_mixed = [
        [
            sum(F_up[mu][a] * F_down[nu][a] for a in range(4)) - (sp.Rational(1, 4) * F_sq if mu == nu else 0)
            for nu in range(4)
        ]
        for mu in range(4)
    ]
    J_cross_B = J_spatial.cross(B_vec)
    lorentz_res = sp.Matrix(
        [
            sp.simplify(
                -sum(sp.diff(T_mixed[mu][i], coords[mu]) for mu in range(4)) - (rho_e * E_vec[i - 1] + J_cross_B[i - 1])
            )
            for i in range(1, 4)
        ]
    )
    assert lorentz_res == sp.zeros(3, 1)

    w_grid = np.linspace(0.0, 2.0, 101)
    return MaxwellDynamicsResult(
        conformal_alpha_derivative=dL_dalpha,
        c_em_over_c_op=sp.sqrt(w_root),
        c_em_over_c_gw=sp.sqrt(w_root),
        gauge_null_residual=gauge_res,
        offshell_rank=offshell_rank,
        onshell_rank=onshell_rank,
        transverse_eigenvalue=trans_eig,
        div_B_residual=div_B,
        faraday_residual=faraday,
        lorentz_force_residuals=lorentz_res,
        w_sweep=w_grid,
        photon_transverse_band=1.0 - w_grid**2,
    )


@dataclass(frozen=True)
class SpinHalfDipoleResult:
    hedgehog_equivariance_residual: sp.Matrix
    half_trace_0: sp.Expr
    half_trace_2pi: sp.Expr
    half_trace_4pi: sp.Expr
    baryon_inertia_I_B: sp.Integer
    a_mag_expr: sp.Expr
    ode_residual: sp.Expr
    core_a_mag_0: sp.Expr
    far_field_r3_a_mag: sp.Expr
    phi_loop: np.ndarray
    su2_half_trace: np.ndarray
    r_grid: np.ndarray
    a_mag_grid: np.ndarray
    a_mag_singular: np.ndarray
    r3_norm_dipole: np.ndarray


def prove_finkelstein_rubinstein_spin_half_and_dipole() -> SpinHalfDipoleResult:
    """Prove SU(2) spin-1/2 Finkelstein-Rubinstein 2pi sign flip & nonsingular Q=1 magnetic dipole."""
    x, y, z, r, f_sym, phi = sp.symbols("x y z r f_sym phi", real=True)
    I2 = sp.eye(2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])

    # 1. Exact SU(2) <-> SO(3) hedgehog equivariance under 2*pi / 4*pi rotation around z
    Sigma = sp.cos(f_sym) * I2 + sp.I * sp.sin(f_sym) * (x * s1 + y * s2 + z * s3) / r
    x_rot = x * sp.cos(phi) + y * sp.sin(phi)
    y_rot = -x * sp.sin(phi) + y * sp.cos(phi)
    Sigma_rot = sp.cos(f_sym) * I2 + sp.I * sp.sin(f_sym) * (x_rot * s1 + y_rot * s2 + z * s3) / r
    U_phi = sp.cos(phi / 2) * I2 - sp.I * sp.sin(phi / 2) * s3
    U_dag = sp.cos(phi / 2) * I2 + sp.I * sp.sin(phi / 2) * s3

    eq_res = sp.simplify(sp.expand(U_phi * Sigma_rot * U_dag) - Sigma)
    assert eq_res == sp.zeros(2, 2)

    ht_fn = sp.simplify(sp.Rational(1, 2) * sp.trace(U_phi))
    assert sp.simplify(ht_fn - sp.cos(phi / 2)) == 0
    ht0 = ht_fn.subs(phi, 0)
    ht2pi = ht_fn.subs(phi, 2 * sp.pi)
    ht4pi = ht_fn.subs(phi, 4 * sp.pi)
    assert ht0 == 1 and ht2pi == -1 and ht4pi == 1

    # 2. Nonsingular spinning Q=1 soliton magnetic dipole vector potential A_phi = a_mag(r) * r * sin(th)
    rp, t = sp.symbols("rp t", positive=True)
    rho_B = 4 / (sp.pi**2 * (1 + rp**2) ** 3)
    I_B = sp.integrate(4 * sp.pi * rp**2 * sp.Rational(2, 3) * (rp**2) * rho_B, (rp, 0, sp.oo))
    assert I_B == 2

    a_mag = ((1 + rp**2) * sp.atan(rp) - rp) / (2 * sp.pi**2 * (rp**3) * (1 + rp**2))
    ode_res = sp.simplify(-(1 / rp**4) * sp.diff((rp**4) * sp.diff(a_mag, rp), rp) - rho_B)
    a0 = sp.limit(a_mag, rp, 0)
    far = sp.limit((rp**3) * a_mag, rp, sp.oo)
    assert ode_res == 0
    assert sp.simplify(a0 - 1 / (3 * sp.pi**2)) == 0
    assert sp.simplify(far - 1 / (4 * sp.pi)) == 0

    phi_arr = np.linspace(0.0, 4.0 * math.pi, 200)
    r_arr = np.geomspace(1e-2, 40.0, 220)
    a_arr = ((1.0 + r_arr**2) * np.arctan(r_arr) - r_arr) / (2.0 * (math.pi**2) * (r_arr**3) * (1.0 + r_arr**2))
    a_sing = 1.0 / (4.0 * math.pi * (r_arr**3))

    return SpinHalfDipoleResult(
        hedgehog_equivariance_residual=eq_res,
        half_trace_0=ht0,
        half_trace_2pi=ht2pi,
        half_trace_4pi=ht4pi,
        baryon_inertia_I_B=sp.Integer(I_B),
        a_mag_expr=a_mag,
        ode_residual=ode_res,
        core_a_mag_0=a0,
        far_field_r3_a_mag=far,
        phi_loop=phi_arr,
        su2_half_trace=np.cos(0.5 * phi_arr),
        r_grid=r_arr,
        a_mag_grid=a_arr,
        a_mag_singular=a_sing,
        r3_norm_dipole=4.0 * math.pi * (r_arr**3) * a_arr,
    )
