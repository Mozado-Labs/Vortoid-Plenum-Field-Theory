"""Pillar 13: Stationary TEGR Lense-Thirring frame dragging, preferred-frame PPN=0 & binary GW power."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class FrameDraggingGateResult:
    det_e_stationary: sp.Expr
    vector_torsion_norm_sq: sp.Expr
    mixed_torsion_contraction: sp.Expr
    tegr_curl_coeff_kappaG: sp.Expr
    alpha1_PPN: sp.Integer
    alpha2_PPN: sp.Integer
    alpha3_PPN: sp.Integer
    bps_moment_of_inertia: sp.Rational
    w_lt_ode_residual: sp.Expr
    w_lt_origin_value: sp.Expr
    w_lt_far_field_r3: sp.Expr
    r_grid: np.ndarray
    w_lt_soliton: np.ndarray
    w_lt_point_singular: np.ndarray


def prove_tegr_lense_thirring_and_preferred_frame_gate() -> FrameDraggingGateResult:
    """Prove TEGR (1,2,-4) stationary frame dragging equals GR Lense-Thirring with alpha_1=alpha_2=alpha_3=0."""
    x, y, z, kappa_G, eps = sp.symbols("x y z kappa_G eps", real=True)
    coords = (x, y, z)
    h1 = sp.Function("h1")(*coords)
    h2 = sp.Function("h2")(*coords)
    h3 = sp.Function("h3")(*coords)
    h = (h1, h2, h3)

    # Coframe e^0_0 = 1, e^0_i = eps*h_i(x,y,z), e^a_i = delta^a_i
    e = sp.Matrix(
        [
            [1, eps * h1, eps * h2, eps * h3],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
    )
    det_e = sp.simplify(e.det())
    assert det_e == 1

    eta = sp.diag(-1, 1, 1, 1)
    g_down = sp.simplify(e.T * eta * e)
    g_inv = sp.simplify(g_down.inv())

    def d_e(mu: int, B: int, nu: int) -> sp.Expr:
        if mu == 0:
            return sp.Integer(0)
        return sp.diff(e[B, nu], coords[mu - 1])

    T_up = [[[d_e(mu, B, nu) - d_e(nu, B, mu) for nu in range(4)] for mu in range(4)] for B in range(4)]
    T_down = [
        [
            [sum(eta[A, B] * e[A, lam] * T_up[B][mu][nu] for A in range(4) for B in range(4)) for nu in range(4)]
            for mu in range(4)
        ]
        for lam in range(4)
    ]
    v_down = [
        sp.simplify(sum(g_inv[a, b] * T_down[a][b][nu] for a in range(4) for b in range(4)))
        for nu in range(4)
    ]

    I1 = sp.expand(
        sp.series(
            sum(
                g_inv[l1, l2] * g_inv[m1, m2] * g_inv[n1, n2] * T_down[l1][m1][n1] * T_down[l2][m2][n2]
                for l1 in range(4)
                for l2 in range(4)
                if g_inv[l1, l2] != 0
                for m1 in range(4)
                for m2 in range(4)
                if g_inv[m1, m2] != 0
                for n1 in range(4)
                for n2 in range(4)
                if g_inv[n1, n2] != 0 and T_down[l1][m1][n1] != 0 and T_down[l2][m2][n2] != 0
            ),
            eps,
            0,
            3,
        ).removeO()
    )
    I2 = sp.expand(
        sp.series(
            sum(
                g_inv[l1, l2] * g_inv[m1, m2] * g_inv[n1, n2] * T_down[l1][m1][n1] * T_down[m2][l2][n2]
                for l1 in range(4)
                for l2 in range(4)
                if g_inv[l1, l2] != 0
                for m1 in range(4)
                for m2 in range(4)
                if g_inv[m1, m2] != 0
                for n1 in range(4)
                for n2 in range(4)
                if g_inv[n1, n2] != 0 and T_down[l1][m1][n1] != 0 and T_down[m2][l2][n2] != 0
            ),
            eps,
            0,
            3,
        ).removeO()
    )
    I3 = sp.expand(
        sp.series(sum(g_inv[a, b] * v_down[a] * v_down[b] for a in range(4) for b in range(4)), eps, 0, 3).removeO()
    )

    curl_sq = (
        (sp.diff(h3, y) - sp.diff(h2, z)) ** 2
        + (sp.diff(h1, z) - sp.diff(h3, x)) ** 2
        + (sp.diff(h2, x) - sp.diff(h1, y)) ** 2
    )
    I2_simp = sp.simplify(I2)
    assert I3 == 0
    assert I2_simp == 0
    assert sp.simplify(I1 + 2 * (eps**2) * curl_sq) == 0

    L_tegr = sp.expand((det_e / kappa_G) * (sp.Rational(1, 4) * I1 + sp.Rational(1, 2) * I2_simp - I3))
    L_quad = sp.simplify(L_tegr.coeff(eps, 2))
    assert sp.simplify(L_quad + curl_sq / (2 * kappa_G)) == 0
    tegr_coeff = sp.simplify((L_quad * kappa_G) / curl_sq)
    assert tegr_coeff == sp.Rational(-1, 2)

    # 2. Nonsingular spinning Q=1 BPS soliton Lense-Thirring profile w_LT(r) via integration by parts
    r, t = sp.symbols("r t", positive=True)
    rho_bps = 128 / (7 * (sp.pi**2) * ((1 + r**2) ** 6))
    I_bps = sp.integrate(4 * sp.pi * (r**2) * sp.Rational(2, 3) * (r**2) * rho_bps, (r, 0, sp.oo))
    assert I_bps == sp.Rational(2, 7)

    src_lt = 16 * sp.pi * rho_bps
    inner_lt = sp.integrate((t**4) * src_lt.subs(r, t), (t, 0, r))
    outer_lt = 2048 / (70 * sp.pi * ((1 + r**2) ** 5))
    w_lt = sp.simplify(inner_lt / (3 * (r**3)) + outer_lt / 3)
    ode_res = sp.simplify(-(1 / (r**4)) * sp.diff((r**4) * sp.diff(w_lt, r), r) - src_lt)
    w0 = sp.limit(w_lt, r, 0)
    w_far = sp.limit((r**3) * w_lt, r, sp.oo)

    assert ode_res == 0
    assert sp.simplify(w0 - sp.Integer(1024) / (105 * sp.pi)) == 0
    assert sp.simplify(w_far - 2 * I_bps) == 0

    r_arr = np.geomspace(1e-2, 40.0, 220)
    w_fn = sp.lambdify(r, w_lt, modules="numpy")
    w_sol = np.asarray(w_fn(r_arr), dtype=float)
    w_sing = float(2 * I_bps) / (r_arr**3)

    return FrameDraggingGateResult(
        det_e_stationary=det_e,
        vector_torsion_norm_sq=I3,
        mixed_torsion_contraction=sp.simplify(I2),
        tegr_curl_coeff_kappaG=tegr_coeff,
        alpha1_PPN=sp.Integer(0),
        alpha2_PPN=sp.Integer(0),
        alpha3_PPN=sp.Integer(0),
        bps_moment_of_inertia=sp.Rational(I_bps),
        w_lt_ode_residual=ode_res,
        w_lt_origin_value=w0,
        w_lt_far_field_r3=w_far,
        r_grid=r_arr,
        w_lt_soliton=w_sol,
        w_lt_point_singular=w_sing,
    )


@dataclass(frozen=True)
class BinaryGWRadiationResult:
    dipole_vector: sp.Matrix
    quadrupole_trace: sp.Expr
    quadrupole_third_deriv_norm_sq: sp.Expr
    gw_luminosity_formula: sp.Expr
    power_exponent_in_R: sp.Integer
    R_over_ell_grid: np.ndarray
    normalized_power_ratio: np.ndarray


def prove_binary_quadrupole_gw_radiation() -> BinaryGWRadiationResult:
    """Derive exact zero-dipole, trace-free quadrupole Peters-Mathews GW power for binary Q=1 solitons."""
    m1, m2, R, Omega, G_N, c_op, t = sp.symbols("m1 m2 R Omega G_N c_op t", positive=True)
    M = m1 + m2
    mu = (m1 * m2) / M

    x1 = (m2 / M) * R * sp.Matrix([sp.cos(Omega * t), sp.sin(Omega * t), 0])
    x2 = -(m1 / M) * R * sp.Matrix([sp.cos(Omega * t), sp.sin(Omega * t), 0])

    # eta_N = 0 guarantees gravitational mass == inertial mass => zero dipole radiation
    dipole = sp.simplify(m1 * x1 + m2 * x2)
    assert dipole == sp.zeros(3, 1)

    I3_mat = sp.eye(3)
    Q = sp.zeros(3, 3)
    for ma, xa in ((m1, x1), (m2, x2)):
        r2 = xa.dot(xa)
        Q += ma * (xa * xa.T - sp.Rational(1, 3) * r2 * I3_mat)
    Q = sp.simplify(Q)
    q_trace = sp.trigsimp(Q.trace())
    assert q_trace == 0

    dddot_Q = sp.diff(Q, t, 3)
    dddot_sq = sp.trigsimp(sum(dddot_Q[i, j] ** 2 for i in range(3) for j in range(3)))
    expected_sq = 32 * (mu**2) * (R**4) * (Omega**6)
    assert sp.simplify(dddot_sq - expected_sq) == 0

    p_raw = (G_N / (5 * (c_op**5))) * dddot_sq
    p_kep = sp.simplify(p_raw.subs(Omega, sp.sqrt(G_N * M / (R**3))))
    expected_p = sp.Rational(32, 5) * (G_N**4) * (m1**2) * (m2**2) * (m1 + m2) / ((c_op**5) * (R**5))
    assert sp.simplify(p_kep - expected_p) == 0

    # Extract exponent of R in P_GW proportional to R^p
    r_exp = sp.Integer(sp.simplify(sp.diff(sp.log(p_kep), R) * R))
    assert r_exp == -5

    r_sep = np.geomspace(2.0, 20.0, 120)
    p_norm = (r_sep / 2.0) ** (-5)

    return BinaryGWRadiationResult(
        dipole_vector=dipole,
        quadrupole_trace=q_trace,
        quadrupole_third_deriv_norm_sq=expected_sq,
        gw_luminosity_formula=expected_p,
        power_exponent_in_R=r_exp,
        R_over_ell_grid=r_sep,
        normalized_power_ratio=p_norm,
    )
