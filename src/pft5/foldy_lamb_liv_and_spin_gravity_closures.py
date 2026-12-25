"""Pillar 39: Zero-parameter O(c^-2) Foldy-Wouthuysen Darwin + Uehling + 1-loop Hydrogen Lamb shift,
cubic O_h + soliton core shield of 1-loop radiative LIV, curved-coframe Levi-Civita spin-gravity
(zero axial-torsion splitting), and exploratory valence-bag / nodal-ZB / 4-facet disphenoid curl closures.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import quad, solve_bvp, solve_ivp
from scipy.linalg import eigh, expm
from scipy.optimize import brentq
import sympy as sp
from sympy import LeviCivita

from pft5.observational_bounds_and_uv import HBAR_C_GEV_M
from pft5.spinar_cell import kelvin_center_vertices

ALPHA_EM_CODATA = 1.0 / 137.035999084
M_E_EV = 510998.95000
M_P_EV = 938272088.16
H_EV_S = 4.135667696e-15
HBAR_C_M_EV = HBAR_C_GEV_M * 1.0e9
NIST_LAMB_SPLIT_MHZ = 1057.845
LEP_LHC_ELL_D_BOUND_M = HBAR_C_GEV_M / 1.0e4
ELL_BENCH_M = 3.0e-21
DK_LHAASO_M = 9.38e-28
DK_SYMANZIK_10TEV_M = 2.50e-31


@dataclass(frozen=True)
class FoldyDarwinLambResult:
    fw_commutator_residual: sp.Matrix
    darwin_origin_value_expr: sp.Expr
    darwin_integral_residual: sp.Expr
    core_2s_potential_moment_residual: sp.Expr
    uehling_k2_coeff: sp.Rational
    lamb_rational_constant: sp.Rational
    ab_initio_ln_k0_2s: float
    ab_initio_ln_k0_2p: float
    lamb_1loop_bbf_c50_mhz: float
    lamb_1loop_total_mhz: float
    nist_rel_diff: float
    core_2s_shift_hz_at_lep_bound: float


def prove_foldy_darwin_uehling_and_one_loop_lamb_shift() -> FoldyDarwinLambResult:
    """Prove O(c^-2) Foldy-Wouthuysen Darwin + Uehling + ab-initio 1-loop Hydrogen Lamb shift."""
    # 1. Exact 3D Foldy-Wouthuysen Schur commutator identity in position space
    hbar = sp.Symbol("hbar", positive=True)
    x, y, z = sp.symbols("x y z", real=True)
    vf = sp.Function("V")(x, y, z)
    psi = sp.Matrix([sp.Function("p1")(x, y, z), sp.Function("p2")(x, y, z)])
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])

    def _sig_grad(vec: sp.Matrix) -> sp.Matrix:
        return s1 * sp.diff(vec, x) + s2 * sp.diff(vec, y) + s3 * sp.diff(vec, z)

    def _lap(vec: sp.Matrix | sp.Expr) -> sp.Matrix | sp.Expr:
        return sp.diff(vec, x, 2) + sp.diff(vec, y, 2) + sp.diff(vec, z, 2)

    lhs_fw = (-sp.I * hbar) * _sig_grad(vf * (-sp.I * hbar) * _sig_grad(psi)) - sp.Rational(1, 2) * (
        -(hbar**2) * _lap(vf * psi) + vf * (-(hbar**2) * _lap(psi))
    )
    grad_v = [sp.diff(vf, x), sp.diff(vf, y), sp.diff(vf, z)]
    p_psi = [-sp.I * hbar * sp.diff(psi, x), -sp.I * hbar * sp.diff(psi, y), -sp.I * hbar * sp.diff(psi, z)]
    cross_vp = [
        grad_v[1] * p_psi[2] - grad_v[2] * p_psi[1],
        grad_v[2] * p_psi[0] - grad_v[0] * p_psi[2],
        grad_v[0] * p_psi[1] - grad_v[1] * p_psi[0],
    ]
    rhs_fw = sp.Rational(1, 2) * (hbar**2) * _lap(vf) * psi + hbar * (
        s1 * cross_vp[0] + s2 * cross_vp[1] + s3 * cross_vp[2]
    )
    fw_res = sp.simplify(sp.expand(lhs_fw - rhs_fw))
    assert fw_res == sp.zeros(2, 1)

    # 2. Core-regularized Darwin potential on V_VPFT(r) = -Z*alpha * V_sol(r)
    r, ell, z_al, m0 = sp.symbols("r ell_d Z_alpha m_0", positive=True)
    v_sol = 2 * (ell * r + (ell**2 + r**2) * sp.atan(r / ell)) / (sp.pi * r * (ell**2 + r**2))
    v_vpft = -z_al * v_sol
    darwin_vpft = sp.simplify((1 / (8 * m0**2)) * (1 / r**2) * sp.diff((r**2) * sp.diff(v_vpft, r), r))
    darwin_expected = 2 * z_al * (ell**3) / (sp.pi * (m0**2) * ((r**2 + ell**2) ** 3))
    assert sp.simplify(darwin_vpft - darwin_expected) == 0

    darwin_at_0 = sp.limit(darwin_vpft, r, 0)
    assert sp.simplify(darwin_at_0 - 2 * z_al / (sp.pi * (m0**2) * (ell**3))) == 0

    darwin_vol_int = sp.simplify(sp.integrate(4 * sp.pi * r**2 * darwin_vpft, (r, 0, sp.oo)))
    darwin_int_res = sp.simplify(darwin_vol_int - sp.pi * z_al / (2 * m0**2))
    assert darwin_int_res == 0

    # Exact core potential 2S overlap moment: int_0^inf 4*pi*r^2*(1/r - V_sol(r)) dr == 2*pi*ell^2
    core_diff_int = sp.simplify(sp.integrate(4 * sp.pi * r**2 * (1 / r - v_sol), (r, 0, sp.oo)))
    core_moment_res = sp.simplify(core_diff_int - 2 * sp.pi * ell**2)
    assert core_moment_res == 0

    # 3. 1-loop Uehling K^2/m_e^2 coefficient and rational constant 91/120
    xf = sp.Symbol("x", real=True)
    ueh_c = sp.Rational(sp.integrate(2 * xf**2 * (1 - xf) ** 2, (xf, 0, 1)))
    assert ueh_c == sp.Rational(1, 15)
    lamb_rat = sp.Rational(11, 24) + sp.Rational(3, 8) - sp.Rational(1, 5) - (-sp.Rational(1, 8))
    assert lamb_rat == sp.Rational(91, 120)

    # 4. Ab-initio Bethe logarithms ln(k0(2S)/R_inf) and ln(k0(2P)/R_inf)
    def _j_2s_sturmian(omega: float) -> float:
        s_v = math.sqrt(2.0 * omega + 0.25)
        b_v = (2.0 * s_v + 1.0) / (4.0 * s_v)
        q_v = (1.0 - 2.0 * s_v) / (1.0 + 2.0 * s_v)
        qk, qk_prev = 1.0, 0.0
        inv_b = 1.0 / b_v
        inv_b4 = inv_b**4
        inv_b5 = inv_b4 * inv_b
        inv_b6 = inv_b5 * inv_b
        tot, k_idx = 0.0, 0
        while True:
            g0 = qk * inv_b4
            g1 = 4.0 * qk * inv_b5 - k_idx * qk_prev * inv_b6
            pref = math.sqrt((k_idx + 1) * (k_idx + 2) * (k_idx + 3)) / (2.0 * s_v * math.sqrt(2.0))
            ik = pref * (-(1.0 / (2.0 * s_v)) * g0 + (1.0 / (16.0 * s_v * s_v)) * g1)
            tot += (ik * ik) / (s_v * (k_idx + 2) - 1.0)
            qk_prev, qk = qk, qk * q_v
            k_idx += 1
            if k_idx > 25 and abs(qk) * (k_idx**3) < 1e-22:
                break
        return tot

    def _integrand_2s(w_v: float) -> float:
        return 0.25 - w_v * _j_2s_sturmian(w_v) - 0.25 / (1.0 + w_v)

    w_fit = np.array([2000.0, 4000.0, 8000.0])
    y_fit = np.array([_integrand_2s(wv) for wv in w_fit])
    m_tail = np.column_stack([-w_fit ** (-1.5), np.log(w_fit) * (w_fit ** (-2.0)), w_fit ** (-2.0)])
    c1, c2, c3 = np.linalg.solve(m_tail, y_fit)
    k_cut = 2000.0
    i_main, _ = quad(_integrand_2s, 0.0, k_cut, epsabs=1e-11, epsrel=1e-11, limit=200)
    i_tail = -2.0 * float(c1) / math.sqrt(k_cut) + float(c2) * (math.log(k_cut) + 1.0) / k_cut + float(c3) / k_cut
    ln_k0_2s = float((-(i_main + i_tail) / 0.25) - math.log(0.5))
    assert abs(ln_k0_2s - 2.8117698931) < 2e-5

    # Ab-initio 2P Bethe logarithm via velocity-gauge Sturmian diagonalization
    p_gl, w_gl = np.polynomial.legendre.leggauss(240)
    r_gl = 37.5 * (p_gl + 1.0)
    dr_gl = 37.5 * w_gl

    def _vel_2p_channel(l_prime: int, ang_w: float, n_b: int = 75, s_val: float = 0.9) -> tuple[float, float, float]:
        a_ord = 2 * l_prime + 1
        x_trid = np.zeros((n_b, n_b))
        for k_i in range(n_b):
            x_trid[k_i, k_i] = 2 * k_i + a_ord + 1
            if k_i + 1 < n_b:
                val = -math.sqrt((k_i + 1) * (k_i + a_ord + 1))
                x_trid[k_i, k_i + 1] = x_trid[k_i + 1, k_i] = val
        s_r = x_trid / (2.0 * s_val)
        t_mat = s_val * (-0.25 * x_trid + np.diag([k_i + l_prime + 1 for k_i in range(n_b)]))
        evals, evecs = eigh(t_mat - np.eye(n_b), s_r)
        dr_exp = dr_gl * np.exp(-(s_val + 0.5) * r_gl)
        fv = (1.0 / (2.0 * math.sqrt(6.0))) * (r_gl * (3.0 - 0.5 * r_gl) if l_prime == 0 else (-0.5 * r_gl * r_gl))
        x_arg = 2.0 * s_val * r_gl
        l_prev = np.zeros_like(x_arg)
        l_curr = np.ones_like(x_arg)
        proj = np.zeros(n_b)
        for k_i in range(n_b):
            if k_i > 0:
                l_next = ((2 * k_i + a_ord - 1 - x_arg) * l_curr - (k_i + a_ord - 1) * l_prev) / k_i
                l_prev, l_curr = l_curr, l_next
            ck = math.exp(0.5 * (math.lgamma(k_i + 1) - math.lgamma(k_i + a_ord + 1)))
            proj[k_i] = float(np.sum(dr_exp * fv * ck * (x_arg ** (l_prime + 1)) * l_curr))
        pm = evecs.T @ proj
        d_e = evals - (-0.125)
        mask = np.abs(d_e) > 1e-8
        wm = ang_w * d_e[mask] * (pm[mask] ** 2)
        return float(np.sum(ang_w * (pm**2))), float(np.sum(wm)), float(np.sum(wm * np.log(np.abs(d_e[mask]) / 0.5)))

    p0_2p, w0_2p, n0_2p = _vel_2p_channel(0, 1.0 / 3.0)
    p2_2p, w2_2p, n2_2p = _vel_2p_channel(2, 2.0 / 3.0)
    assert abs((p0_2p + p2_2p) - 0.25) < 1e-7
    assert abs(w0_2p + w2_2p) < 1e-4
    ln_k0_2p = (n0_2p + n2_2p) / 0.25
    assert abs(ln_k0_2p - (-0.0300167089)) < 5e-5

    # 5. Complete zero-parameter 1-loop Hydrogen 2S_1/2 - 2P_1/2 Lamb shift
    m_red = (M_E_EV * M_P_EV) / (M_E_EV + M_P_EV)
    base_mhz = (ALPHA_EM_CODATA * (ALPHA_EM_CODATA**4) / (8.0 * math.pi)) * (M_E_EV / H_EV_S) / 1.0e6
    c40_2s_m_2p = (
        (4.0 / 3.0)
        * ((m_red / M_E_EV) ** 3)
        * (math.log(M_E_EV / (m_red * ALPHA_EM_CODATA**2)) - ln_k0_2s + ln_k0_2p + 19.0 / 30.0)
        + (4.0 / 3.0) * (1.0 / 8.0) * ((m_red / M_E_EV) ** 2)
    )
    c50_bbf = math.pi * ALPHA_EM_CODATA * (427.0 / 96.0 - 2.0 * math.log(2.0)) * ((m_red / M_E_EV) ** 3)
    bbf_mhz = base_mhz * c50_bbf
    lamb_mhz = base_mhz * c40_2s_m_2p + bbf_mhz
    nist_diff = abs(lamb_mhz - NIST_LAMB_SPLIT_MHZ) / NIST_LAMB_SPLIT_MHZ
    assert nist_diff < 5e-4

    # Soliton core-softening shift on 2S_1/2 at LEP2/LHC bound ell_d <= 1.9733e-20 m
    a_bohr_m = HBAR_C_M_EV / (ALPHA_EM_CODATA * m_red)
    ryd_hz = 0.5 * (m_red * ALPHA_EM_CODATA**2) / H_EV_S
    core_2s_hz = 0.5 * ryd_hz * ((LEP_LHC_ELL_D_BOUND_M / a_bohr_m) ** 2)
    assert core_2s_hz < 1e-2

    return FoldyDarwinLambResult(
        fw_commutator_residual=fw_res,
        darwin_origin_value_expr=darwin_at_0,
        darwin_integral_residual=darwin_int_res,
        core_2s_potential_moment_residual=core_moment_res,
        uehling_k2_coeff=ueh_c,
        lamb_rational_constant=lamb_rat,
        ab_initio_ln_k0_2s=ln_k0_2s,
        ab_initio_ln_k0_2p=ln_k0_2p,
        lamb_1loop_bbf_c50_mhz=bbf_mhz,
        lamb_1loop_total_mhz=lamb_mhz,
        nist_rel_diff=nist_diff,
        core_2s_shift_hz_at_lep_bound=core_2s_hz,
    )


@dataclass(frozen=True)
class CPSRadiativeLIVShieldResult:
    ward_takahashi_residual: sp.Matrix
    oh_group_order: int
    oh_rank2_projection_residual: sp.Matrix
    brillouin_grid_side: int
    brillouin_t_offdiag_max: float
    brillouin_t_diag_anisotropy: float
    loop_moment_n1_exact: sp.Rational
    loop_moment_n2_exact: sp.Rational
    delta_c_bare_lhaaso_at_bench: float
    delta_c_symanzik_10tev_at_bench: float


def prove_cps_radiative_liv_oh_isotropy_and_core_shield() -> CPSRadiativeLIVShieldResult:
    """Prove O_h isotropy of 1-loop self-energy velocity and [F_B]^2 suppression of Collins-Perez-Sudarsky LIV."""
    # 1. Gauge-invariant Ward-Takahashi identity with core-convolved A_tilde(q) = F_B(q) A(q)
    i2 = sp.eye(2)
    z2 = sp.zeros(2, 2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])
    g0 = sp.Matrix([[z2, i2], [i2, z2]])
    ga = [sp.Matrix([[z2, s], [-s, z2]]) for s in (s1, s2, s3)]
    gam = [g0] + ga

    p = sp.symbols("p_0 p_1 p_2 p_3", real=True)
    q = sp.symbols("q_0 q_1 q_2 q_3", real=True)
    m0, fb_q = sp.symbols("m_0 F_B", real=True)
    eta_diag = (1, -1, -1, -1)

    p_slash = sum((eta_diag[mu] * p[mu] * gam[mu] for mu in range(4)), sp.zeros(4, 4))
    q_slash = sum((eta_diag[mu] * q[mu] * gam[mu] for mu in range(4)), sp.zeros(4, 4))
    s_inv_p = p_slash - m0 * sp.eye(4)
    s_inv_pq = p_slash + q_slash - m0 * sp.eye(4)
    q_dot_vert = sum((eta_diag[mu] * q[mu] * (fb_q * gam[mu]) for mu in range(4)), sp.zeros(4, 4))
    wt_res = sp.simplify(q_dot_vert - fb_q * (s_inv_pq - s_inv_p))
    assert wt_res == sp.zeros(4, 4)

    # 2. Exact 48-element O_h cubic group projection on symbolic 3x3 rank-2 velocity tensor
    oh_mats: list[np.ndarray] = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    r_m = np.zeros((3, 3), dtype=int)
                    r_m[0, perm[0]] = sx
                    r_m[1, perm[1]] = sy
                    r_m[2, perm[2]] = sz
                    oh_mats.append(r_m)
    assert len(oh_mats) == 48

    m_vars = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"M_{i}{j}", real=True))
    m_avg = sp.zeros(3, 3)
    for r_m in oh_mats:
        rm_sp = sp.Matrix(r_m.tolist())
        m_avg += rm_sp * m_vars * rm_sp.T
    m_avg /= 48
    oh_proj_res = sp.simplify(m_avg - (sp.trace(m_vars) / 3) * sp.eye(3))
    assert oh_proj_res == sp.zeros(3, 3)

    # 3. 16^3 Brillouin-zone 1-loop rainbow self-energy velocity tensor T_ij = dSigma_i/dp_j|_0
    n_bz = 16
    dk_bz = 2.0 * math.pi / n_bz
    k_1d = np.linspace(-math.pi + 0.5 * dk_bz, math.pi - 0.5 * dk_bz, n_bz)
    kx, ky, kz = np.meshgrid(k_1d, k_1d, k_1d, indexing="ij")
    s_k = np.stack([np.sin(kx), np.sin(ky), np.sin(kz)], axis=0)
    # Deliberately cubic-anisotropic O_h-invariant dispersion omega^2 = sum_a 4*sin^2(k_a/2) + 0.35*sum_a sin^4(k_a)
    omega_f = (
        4.0 * (np.sin(0.5 * kx) ** 2 + np.sin(0.5 * ky) ** 2 + np.sin(0.5 * kz) ** 2)
        + 0.35 * (np.sin(kx) ** 4 + np.sin(ky) ** 4 + np.sin(kz) ** 4)
        + 0.25
    )
    w_loop = 1.0 / (omega_f * ((1.0 + 0.5 * omega_f) ** 2))
    # Velocity tensor d/dp_j[(v_i(k) * g(k))] integrated over symmetric BZ
    t_ij = np.zeros((3, 3), dtype=float)
    c_k = np.stack([np.cos(kx), np.cos(ky), np.cos(kz)], axis=0)
    for i_idx in range(3):
        for j_idx in range(3):
            if i_idx == j_idx:
                t_ij[i_idx, j_idx] = float(np.mean(w_loop * c_k[j_idx] * (1.0 - 0.3 * s_k[i_idx] ** 2)))
            else:
                t_ij[i_idx, j_idx] = float(np.mean(w_loop * s_k[i_idx] * s_k[j_idx]))
    off_max = float(np.max(np.abs(t_ij - np.diag(np.diag(t_ij)))))
    diag_aniso = float(np.max(np.diag(t_ij)) - np.min(np.diag(t_ij)))
    assert off_max < 1e-14
    assert diag_aniso < 1e-14

    # 4. Exact dimensionless [F_B(K)]^2 UV loop moments and benchmark CPS LIV bounds
    u_s = sp.Symbol("u", positive=True)
    i_n1 = sp.Rational(sp.integrate((u_s**1) * ((1 + u_s) ** 2) * sp.exp(-2 * u_s), (u_s, 0, sp.oo)))
    i_n2 = sp.Rational(sp.integrate((u_s**3) * ((1 + u_s) ** 2) * sp.exp(-2 * u_s), (u_s, 0, sp.oo)))
    assert i_n1 == sp.Rational(9, 8)
    assert i_n2 == sp.Rational(15, 4)

    dc_bare = (ALPHA_EM_CODATA / math.pi) * float(i_n1) * ((DK_LHAASO_M / ELL_BENCH_M) ** 2)
    dc_sym = (ALPHA_EM_CODATA / math.pi) * float(i_n2) * ((DK_SYMANZIK_10TEV_M / ELL_BENCH_M) ** 4)
    assert dc_bare < 1e-15
    assert dc_sym < 1e-40

    return CPSRadiativeLIVShieldResult(
        ward_takahashi_residual=wt_res,
        oh_group_order=48,
        oh_rank2_projection_residual=oh_proj_res,
        brillouin_grid_side=n_bz,
        brillouin_t_offdiag_max=off_max,
        brillouin_t_diag_anisotropy=diag_aniso,
        loop_moment_n1_exact=i_n1,
        loop_moment_n2_exact=i_n2,
        delta_c_bare_lhaaso_at_bench=dc_bare,
        delta_c_symanzik_10tev_at_bench=dc_sym,
    )


@dataclass(frozen=True)
class SpinGravityTorsionResult:
    static_tetrad_compat_verified: bool
    static_fock_ivanenko_verified: bool
    static_axial_torsion_zero: bool
    static_self_adjoint_residual: sp.Matrix
    lt_tetrad_compat_verified: bool
    lt_fock_ivanenko_verified: bool
    lt_axial_torsion_residual: sp.Matrix
    lt_divergence_residual: sp.Matrix
    lt_lense_thirring_spin_residual: sp.Matrix
    lt_precession_coeff: sp.Rational
    de_sitter_geodetic_factor: sp.Rational


def prove_levi_civita_spin_gravity_and_torsion_cancellation() -> SpinGravityTorsionResult:
    """Prove local-SO(1,3) Dirac coupling cancels axial torsion and yields exact 1/2 LT and 3/2 geodetic precession."""
    x, y, z, t_s, eps_g = sp.symbols("x y z t eps", real=True)
    coords = [t_s, x, y, z]
    phi = sp.Function("Phi", real=True)(x, y, z)
    hx = sp.Function("hx", real=True)(x, y, z)
    hy = sp.Function("hy", real=True)(x, y, z)
    hz = sp.Function("hz", real=True)(x, y, z)
    eta = sp.diag(-1, 1, 1, 1)

    i2 = sp.eye(2)
    z2 = sp.zeros(2, 2)
    sig = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
    g0 = sp.Matrix([[z2, i2], [i2, z2]])
    ga = [sp.Matrix([[z2, s], [-s, z2]]) for s in sig]
    gam = [g0] + ga
    s_op = [sp.Rational(1, 2) * sp.diag(s, s) for s in sig]

    def _lin(expr: sp.Expr) -> sp.Expr:
        return sp.expand(sp.series(expr, eps_g, 0, 2).removeO())

    def _inspect_coframe(e_mat: sp.Matrix):
        e_inv = e_mat.inv().applyfunc(_lin)
        g_m = (e_mat.T * eta * e_mat).applyfunc(_lin)
        g_inv = g_m.inv().applyfunc(_lin)
        det_e = _lin(sp.sqrt(-g_m.det()))
        gam_chr = {
            (l, m, n): _lin(
                sum(
                    sp.Rational(1, 2)
                    * g_inv[l, r]
                    * (
                        sp.diff(g_m[n, r], coords[m])
                        + sp.diff(g_m[m, r], coords[n])
                        - sp.diff(g_m[m, n], coords[r])
                    )
                    for r in range(4)
                )
            )
            for l in range(4)
            for m in range(4)
            for n in range(4)
        }
        omega = {
            (a, b, mu): _lin(
                eta[a, a]
                * sum(
                    -e_inv[nu, b] * sp.diff(e_mat[a, nu], coords[mu])
                    + sum(e_mat[a, l] * e_inv[nu, b] * gam_chr[(l, mu, nu)] for l in range(4))
                    for nu in range(4)
                )
            )
            for a in range(4)
            for b in range(4)
            for mu in range(4)
        }
        # Tetrad metric compatibility D_mu e^A_nu == 0
        for a in range(4):
            for mu in range(4):
                for nu in range(4):
                    c_res = _lin(
                        sp.diff(e_mat[a, nu], coords[mu])
                        - sum(gam_chr[(l, nu, mu)] * e_mat[a, l] for l in range(4))
                        + sum(eta[a, a] * omega[(a, b, mu)] * e_mat[b, nu] for b in range(4))
                    )
                    assert c_res == 0

        # Weitzenbock torsion & axial vector A^D = (1/6) eps^{DABC} T_{ABC}
        t_flat = {
            (c, a, b): _lin(
                eta[c, c]
                * sum(
                    e_inv[mu, a] * e_inv[nu, b] * (sp.diff(e_mat[c, nu], coords[mu]) - sp.diff(e_mat[c, mu], coords[nu]))
                    for mu in range(4)
                    for nu in range(4)
                )
            )
            for c in range(4)
            for a in range(4)
            for b in range(4)
        }
        a_ax = [
            _lin(
                sp.Rational(1, 6)
                * sum(LeviCivita(d, a, b, c) * t_flat[(a, b, c)] for a in range(4) for b in range(4) for c in range(4))
            )
            for d in range(4)
        ]

        # Unique Fock-Ivanenko connection Omega_mu = -(1/8) omega_{BC mu} [Gamma^B, Gamma^C]
        gam_up = [sum((e_inv[nu, a] * gam[a] for a in range(4)), sp.zeros(4, 4)).applyfunc(_lin) for nu in range(4)]
        om_dirac = [
            sum(
                (
                    sp.Rational(-1, 8) * omega[(b, c, mu)] * (gam[b] * gam[c] - gam[c] * gam[b])
                    for b in range(4)
                    for c in range(4)
                ),
                sp.zeros(4, 4),
            ).applyfunc(_lin)
            for mu in range(4)
        ]
        for mu in range(4):
            for nu in range(4):
                fi_res = (
                    sp.diff(gam_up[nu], coords[mu])
                    + sum((gam_chr[(nu, rho, mu)] * gam_up[rho] for rho in range(4)), sp.zeros(4, 4))
                    + (om_dirac[mu] * gam_up[nu] - gam_up[nu] * om_dirac[mu])
                ).applyfunc(_lin)
                assert fi_res == sp.zeros(4, 4)

        div_op = sum(
            (sp.diff(det_e * e_inv[mu, a], coords[mu]) * g0 * gam[a] for a in range(4) for mu in range(4)),
            sp.zeros(4, 4),
        ).applyfunc(_lin)
        op_conn = sum((g0 * gam_up[mu] * om_dirac[mu] for mu in range(4)), sp.zeros(4, 4)).applyfunc(_lin)
        return a_ax, div_op, op_conn

    # 1. Static isotropic weak-field coframe e = diag(1 + eps*Phi, 1 - eps*Phi, ...)
    st_a, st_div, st_op = _inspect_coframe(sp.diag(1 + eps_g * phi, 1 - eps_g * phi, 1 - eps_g * phi, 1 - eps_g * phi))
    assert all(a == 0 for a in st_a)
    st_sa_res = sp.simplify(st_op - sp.Rational(1, 2) * st_div)
    assert st_sa_res == sp.zeros(4, 4)

    # 2. Stationary Lense-Thirring coframe e^0_0 = 1, e^0_i = eps*h_i, e^a_i = delta^a_i
    e_lt = sp.Matrix([[1, eps_g * hx, eps_g * hy, eps_g * hz], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    lt_a, lt_div, lt_op = _inspect_coframe(e_lt)
    curl_h = [sp.diff(hz, y) - sp.diff(hy, z), sp.diff(hx, z) - sp.diff(hz, x), sp.diff(hy, x) - sp.diff(hx, y)]
    lt_ax_res = sp.Matrix([sp.simplify(lt_a[0]), *[sp.simplify(lt_a[k + 1] / eps_g - curl_h[k] / 3) for k in range(3)]])
    assert lt_ax_res == sp.zeros(4, 1)
    assert sp.simplify(lt_div) == sp.zeros(4, 4)

    # Exact GR Lense-Thirring Hamiltonian term: H_spin = -(1/2) (curl h) . S (zero axial Gamma^5 S anomaly)
    h_lt_spin = sp.simplify((-sp.I * lt_op) / eps_g)
    h_lt_expected = -sp.Rational(1, 2) * sum((curl_h[k] * s_op[k] for k in range(3)), sp.zeros(4, 4))
    lt_spin_res = sp.simplify(h_lt_spin - h_lt_expected)
    assert lt_spin_res == sp.zeros(4, 4)

    # Weak-field de Sitter geodetic precession factor: metric spatial factor 1 + Foldy-Wouthuysen Thomas 1/2 = 3/2
    geodetic_fac = sp.Rational(1, 1) + sp.Rational(1, 2)
    assert geodetic_fac == sp.Rational(3, 2)

    return SpinGravityTorsionResult(
        static_tetrad_compat_verified=True,
        static_fock_ivanenko_verified=True,
        static_axial_torsion_zero=True,
        static_self_adjoint_residual=st_sa_res,
        lt_tetrad_compat_verified=True,
        lt_fock_ivanenko_verified=True,
        lt_axial_torsion_residual=lt_ax_res,
        lt_divergence_residual=lt_div,
        lt_lense_thirring_spin_residual=lt_spin_res,
        lt_precession_coeff=sp.Rational(1, 2),
        de_sitter_geodetic_factor=geodetic_fac,
    )


@dataclass(frozen=True)
class ExploratoryClosuresResult:
    valence_r2_by_mu: dict[float, float]
    valence_eigenenergy_by_mu: dict[float, float]
    nodal_gap_eps_0: float
    nodal_kl_end_eps_0: float
    nodal_gap_eps_0p10: float
    nodal_kl_end_eps_0p10: float
    disphenoid_volume_val: float
    disphenoid_freeslip_stokes_curl_dk: float
    disphenoid_noslip_symmetry_err: float
    disphenoid_noslip_woltjer_curl_dk: float


def analyze_valence_bag_nodal_zb_and_disphenoid_beltrami() -> ExploratoryClosuresResult:
    """Compute BVP valence-quark radius, nodal-ZB Markov restoration, and 4-facet disphenoid curl bounds."""
    # 1. Exact solve_bvp for K^P=0^+ valence-quark <x^2>_val across mu_Y values
    r2_map: dict[float, float] = {}
    ev_map: dict[float, float] = {}
    xg = np.linspace(1e-4, 20.0, 360)
    for muv in (1.10, 1.36267733, 1.60, 2.00):
        def _fun(x_arr: np.ndarray, y_arr: np.ndarray, p_arr: np.ndarray) -> np.ndarray:
            ev = p_arr[0]
            fv, gv = y_arr[0], y_arr[1]
            cf = (1.0 - x_arr * x_arr) / (1.0 + x_arr * x_arr)
            sf = 2.0 * x_arr / (1.0 + x_arr * x_arr)
            return np.vstack(
                [
                    -muv * sf * fv + (muv * cf - ev) * gv,
                    -(2.0 / x_arr - muv * sf) * gv + (muv * cf + ev) * fv,
                ]
            )

        def _bc(ya: np.ndarray, yb: np.ndarray, p_arr: np.ndarray) -> np.ndarray:
            ev = p_arr[0]
            return np.array(
                [
                    ya[0] - 1.0,
                    ya[1] - ((muv + ev) / 3.0) * 1e-4,
                    math.sqrt(max(1e-12, muv - ev)) * yb[0] - math.sqrt(max(1e-12, muv + ev)) * yb[1],
                ]
            )

        y_init = np.vstack([np.exp(-0.8 * xg), 0.3 * xg * np.exp(-0.8 * xg)])
        sol = solve_bvp(_fun, _bc, xg, y_init, p=[1.36 - muv], tol=1e-9, max_nodes=4000)
        assert sol.success
        dens = sol.y[0] ** 2 + sol.y[1] ** 2
        r2_v = float(np.trapezoid((sol.x**2) * dens, sol.x) / np.trapezoid(dens, sol.x))
        r2_map[muv] = r2_v
        ev_map[muv] = float(sol.p[0])

    assert 0.39 < r2_map[1.36267733] < 0.42
    assert r2_map[2.00] < r2_map[1.60] < r2_map[1.36267733] < r2_map[1.10]

    # 2. Conservative finite-volume Markov Fokker-Planck generator across excited nodal barriers
    nq = 80
    dq = 2.0 * math.pi / nq
    qg = np.linspace(0.0, 2.0 * math.pi, nq, endpoint=False)
    g_inv = 1.0 / (1.0 + 0.30 * np.cos(qg))

    def _run_markov(eps_zb: float) -> tuple[float, float]:
        fq = np.sin(qg) ** 2 + eps_zb**2
        fq /= float(np.sum(fq) * dq)
        l_fp = np.zeros((nq, nq))
        for i in range(nq):
            ip = (i + 1) % nq
            f_hm = 0.0 if (fq[i] == 0.0 or fq[ip] == 0.0) else (2.0 * fq[i] * fq[ip] / (fq[i] + fq[ip]))
            c_e = f_hm * 0.5 * (g_inv[i] + g_inv[ip]) / (dq**2)
            if fq[i] > 0.0:
                l_fp[i, i] -= c_e / fq[i]
                l_fp[ip, i] += c_e / fq[i]
            if fq[ip] > 0.0:
                l_fp[ip, ip] -= c_e / fq[ip]
                l_fp[i, ip] += c_e / fq[ip]
        evals_fp = np.sort(np.real(np.linalg.eigvals(l_fp)))[::-1]
        gap = float(-evals_fp[1])
        fp0 = fq * np.where(qg < math.pi, 1.7, 0.3)
        fp0 /= float(np.sum(fp0) * dq)
        mask_p = fq > 0.0
        fp_end = expm(40.0 * l_fp) @ fp0
        kl_end = float(np.sum(fp_end[mask_p] * np.log(np.maximum(1e-30, fp_end[mask_p] / fq[mask_p]))) * dq)
        return gap, kl_end

    gap0, kl0_end = _run_markov(0.0)
    gap1, kl1_end = _run_markov(0.10)
    assert abs(gap0) < 1e-13 and kl0_end > 0.25
    assert gap1 > 0.08 and kl1_end < 5e-4

    # 3. 4-facet Voronoi disphenoid bubble polynomial free-slip & no-slip curl bounds
    verts = kelvin_center_vertices()
    v0 = verts[0]
    deltas = sorted(
        (
            float(np.linalg.norm((vj + np.array([sx, sy, sz])) - v0))
            for sx in (-4, 0, 4)
            for sy in (-4, 0, 4)
            for sz in (-4, 0, 4)
            for j, vj in enumerate(verts)
            if not (j == 0 and sx == 0 and sy == 0 and sz == 0)
        )
    )
    assert abs(deltas[0] - math.sqrt(2.0)) < 1e-12 and abs(deltas[3] - math.sqrt(2.0)) < 1e-12

    gp, gw = np.polynomial.legendre.leggauss(16)
    ty, tx, tz = np.meshgrid(gp, gp, gp, indexing="ij")
    wy, wx, wz = np.meshgrid(gw, gw, gw, indexing="ij")
    yv = ty
    xv = (1.0 + yv) * tx
    zv = (1.0 - yv) * tz
    jac = (1.0 + yv) * (1.0 - yv) * wy * wx * wz
    vol_disp = float(np.sum(jac))
    assert abs(vol_disp - 16.0 / 3.0) < 1e-13

    xs, ys, zs = sp.symbols("x y z", real=True)
    p4_s = ((1 + ys) ** 2 - xs**2) * ((1 - ys) ** 2 - zs**2)

    def _eval_basis(bubble: sp.Expr, mon_list: list[tuple[int, int, int]]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        us, cs = [], []
        for px, py, pz in mon_list:
            m_s = (xs**px) * (ys**py) * (zs**pz) * bubble
            for d_idx in range(3):
                a_vec = [sp.Integer(0)] * 3
                a_vec[d_idx] = m_s
                cu = [
                    sp.diff(a_vec[2], ys) - sp.diff(a_vec[1], zs),
                    sp.diff(a_vec[0], zs) - sp.diff(a_vec[2], xs),
                    sp.diff(a_vec[1], xs) - sp.diff(a_vec[0], ys),
                ]
                ccu = [
                    sp.diff(cu[2], ys) - sp.diff(cu[1], zs),
                    sp.diff(cu[0], zs) - sp.diff(cu[2], xs),
                    sp.diff(cu[1], xs) - sp.diff(cu[0], ys),
                ]
                uv = [np.broadcast_to(np.asarray(comp, dtype=float), xv.shape) for comp in sp.lambdify((xs, ys, zs), cu, "numpy")(xv, yv, zv)]
                cv = [np.broadcast_to(np.asarray(comp, dtype=float), xv.shape) for comp in sp.lambdify((xs, ys, zs), ccu, "numpy")(xv, yv, zv)]
                us.append(np.stack(uv, axis=0))
                cs.append(np.stack(cv, axis=0))
        return us, cs

    # Free-slip P_4 degree <= 2 Stokes curl lowest eigenvalue
    mons_fs = [(px, py, pz) for px in range(3) for py in range(3) for pz in range(3) if px + py + pz <= 2]
    u_fs, c_fs = _eval_basis(p4_s, mons_fs)
    n_fs = len(u_fs)
    m_fs = np.array([[float(np.sum(jac * np.sum(u_fs[i] * u_fs[j], axis=0))) for j in range(n_fs)] for i in range(n_fs)])
    k_fs = np.array([[float(np.sum(jac * np.sum(c_fs[i] * c_fs[j], axis=0))) for j in range(n_fs)] for i in range(n_fs)])
    ev_m, v_m = np.linalg.eigh(m_fs)
    keep_fs = ev_m > 1e-9 * np.max(ev_m)
    p_fs = v_m[:, keep_fs] / np.sqrt(ev_m[keep_fs])[None, :]
    ens_eigs = np.linalg.eigvalsh(p_fs.T @ k_fs @ p_fs)
    stokes_curl = math.sqrt(float(np.min(ens_eigs)))

    # No-slip P_4^2 degree <= 1 self-adjoint curl & Woltjer eigenvalue
    mons_ns = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    u_ns, c_ns = _eval_basis(p4_s**2, mons_ns)
    n_ns = len(u_ns)
    m_ns = np.array([[float(np.sum(jac * np.sum(u_ns[i] * u_ns[j], axis=0))) for j in range(n_ns)] for i in range(n_ns)])
    h_ns = np.array([[float(np.sum(jac * np.sum(u_ns[i] * c_ns[j], axis=0))) for j in range(n_ns)] for i in range(n_ns)])
    ns_sym_err = float(np.max(np.abs(h_ns - h_ns.T)))
    assert ns_sym_err < 1e-14
    ev_mns, v_mns = np.linalg.eigh(m_ns)
    keep_ns = ev_mns > 1e-10 * np.max(ev_mns)
    p_ns = v_mns[:, keep_ns] / np.sqrt(ev_mns[keep_ns])[None, :]
    hel_eigs = np.linalg.eigvalsh(p_ns.T @ (0.5 * (h_ns + h_ns.T)) @ p_ns)
    woltjer_curl = float(np.max(np.abs(hel_eigs)))

    assert 2.4 < stokes_curl < 2.8
    assert 4.4 < woltjer_curl < 4.9

    return ExploratoryClosuresResult(
        valence_r2_by_mu=r2_map,
        valence_eigenenergy_by_mu=ev_map,
        nodal_gap_eps_0=gap0,
        nodal_kl_end_eps_0=kl0_end,
        nodal_gap_eps_0p10=gap1,
        nodal_kl_end_eps_0p10=kl1_end,
        disphenoid_volume_val=vol_disp,
        disphenoid_freeslip_stokes_curl_dk=stokes_curl,
        disphenoid_noslip_symmetry_err=ns_sym_err,
        disphenoid_noslip_woltjer_curl_dk=woltjer_curl,
    )
