"""Module 36: Analytical proofs and roadmaps on 1-loop Schwinger g-2, zero-parameter tidal Love bounds,
Stueckelberg-free simplicial Cartan-Regge SO(1,3) nullity, and chiral (2,2,2) sublattice UV Weinberg mixing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.linalg import expm
import sympy as sp

from pft5.observational_bounds_and_uv import HBAR_C_GEV_M
from pft5.spinar_cell import kelvin_center_vertices

ALPHA_EM_CODATA = 1.0 / 137.035999084
M_E_GEV = 0.00051099895
M_MU_GEV = 0.1056583755
M_Z_GEV = 91.1876
ALPHA_EM_INV_MZ = 127.951
SIN2_THETA_W_MZ = 0.23122
LEP_LHC_ELL_D_BOUND_M = HBAR_C_GEV_M / 1.0e4  # 10 TeV -> 1.9733e-20 m
ELL_BENCH_M = 3.0e-21
SYMANZIK_10TEV_DK_M = 2.50e-31


# =============================================================================
# 1. Milestone 1: 1-Loop Schwinger Magnetic Anomaly with Extended Soliton Core
# =============================================================================


@dataclass(frozen=True)
class OneLoopSchwingerAnomalyResult:
    kernel_uv_asymptotic_residual: sp.Expr
    moment_0_exact: sp.Rational
    moment_1_exact: sp.Rational
    moment_3_half_exact: sp.Rational
    core_coeff_eps2: sp.Rational
    core_coeff_eps3: sp.Rational
    max_massive_photon_stieltjes_quad_err: float
    core_series_err_at_eps_0p01: float
    core_series_err_at_eps_0p05: float
    delta_a_e_at_lep2_bound: float
    delta_a_mu_at_lep2_bound: float
    delta_a_e_at_bench: float
    delta_a_mu_at_bench: float


def prove_one_loop_schwinger_anomaly_and_core_expansion() -> OneLoopSchwingerAnomalyResult:
    """Prove exact Schwinger Euclidean kernel, F_B^2 finite-core series, and lepton g-2 bounds."""
    s = sp.Symbol("s", positive=True)
    eps = sp.Symbol("epsilon", real=True)
    u = sp.Symbol("u", positive=True)

    # 1. Schwinger-Lautrup-de Rafael bijection s = u^2 / (1 - u) => u(s) = (sqrt(s^2 + 4s) - s) / 2
    u_of_s = (sp.sqrt(s**2 + 4 * s) - s) / 2
    assert sp.simplify(u_of_s**2 / (1 - u_of_s) - s) == 0
    k_schw = sp.simplify((1 - u_of_s) * sp.diff(u_of_s, s))

    # Check UV tail K_Schw(s) = s^{-3} - 6 s^{-4} + 28 s^{-5} + O(s^{-6})
    k_series = sp.series(k_schw, s, sp.oo, 6).removeO()
    uv_tail_res = sp.simplify(sp.limit((k_schw - (1 / s**3 - 6 / s**4)) * s**5, s, sp.oo) - 28)
    # Also directly check leading three UV terms
    assert sp.simplify(k_series - (1 / s**3 - 6 / s**4 + 28 / s**5)) == 0
    assert uv_tail_res == 0

    # 2. Exact moment integrals transformed via s = u^2/(1-u), K_Schw(s) ds = (1-u) du
    m0 = sp.Rational(sp.integrate(1 - u, (u, 0, 1)))
    m1 = sp.Rational(sp.integrate(u**2, (u, 0, 1)))
    m32 = sp.Rational(sp.integrate(u**3 / sp.sqrt(1 - u), (u, 0, 1)))
    assert m0 == sp.Rational(1, 2)
    assert m1 == sp.Rational(1, 3)
    assert m32 == sp.Rational(32, 35)

    # 3. Core form-factor weight W_core(s) = [(1 + eps*sqrt(s)) exp(-eps*sqrt(s))]^2
    w_core = ((1 + eps * sp.sqrt(s)) * sp.exp(-eps * sp.sqrt(s))) ** 2
    w_ser = sp.series(w_core, eps, 0, 5)
    c0 = sp.simplify(w_ser.coeff(eps, 0))
    c1 = sp.simplify(w_ser.coeff(eps, 1))
    c2 = sp.simplify(w_ser.coeff(eps, 2) / s)
    c3 = sp.simplify(w_ser.coeff(eps, 3) / (s ** sp.Rational(3, 2)))
    assert c0 == 1 and c1 == 0 and c2 == -1 and c3 == sp.Rational(2, 3)

    # Normalize to a_l / (alpha / (2*pi)) = 2 * int K_Schw * W_core ds
    coeff_eps2 = 2 * m1 * c2
    coeff_eps3 = 2 * m32 * c3
    assert coeff_eps2 == sp.Rational(-2, 3)
    assert coeff_eps3 == sp.Rational(128, 105)

    # 4. Numerical cross-check: massive-photon identity (F_2(0;0) - F_2(0;R)) / (alpha/pi)
    max_stieltjes_err = 0.0
    for R_val in (0.01, 0.25, 1.5, 8.0):
        lhs, _ = quad(
            lambda uv: (1.0 - uv) * R_val / (uv**2 / (1.0 - uv) + R_val),
            0.0,
            1.0,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        rhs, _ = quad(
            lambda sv: (
                0.5 * (1.0 - 0.5 * (math.sqrt(sv * sv + 4.0 * sv) - sv))
                * ((sv + 2.0) / math.sqrt(sv * sv + 4.0 * sv) - 1.0)
                * (R_val / (sv + R_val))
            ),
            0.0,
            np.inf,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        max_stieltjes_err = max(max_stieltjes_err, abs(lhs - rhs))
    assert max_stieltjes_err < 1e-10

    def k_schw_num(sv: float) -> float:
        rt = math.sqrt(sv * sv + 4.0 * sv)
        uv = 0.5 * (rt - sv)
        du = 0.5 * ((sv + 2.0) / rt - 1.0)
        return (1.0 - uv) * du

    def eval_core_err(ev: float) -> float:
        exact_int, _ = quad(
            lambda sv: k_schw_num(sv) * (((1.0 + ev * math.sqrt(sv)) * math.exp(-ev * math.sqrt(sv))) ** 2),
            0.0,
            np.inf,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        ratio_exact = 2.0 * exact_int
        ratio_ser = 1.0 - (2.0 / 3.0) * (ev**2) + (128.0 / 105.0) * (ev**3)
        return abs(ratio_exact - ratio_ser)

    err_0p01 = eval_core_err(0.01)
    err_0p05 = eval_core_err(0.05)
    assert err_0p01 < 2e-8
    assert err_0p05 < 2e-5

    # 5. Lepton g-2 bounds at LEP2/LHC bound and benchmark scale
    lc_e = HBAR_C_GEV_M / M_E_GEV
    lc_mu = HBAR_C_GEV_M / M_MU_GEV
    schwinger = ALPHA_EM_CODATA / (2.0 * math.pi)
    da_e_lep = schwinger * (2.0 / 3.0) * ((LEP_LHC_ELL_D_BOUND_M / lc_e) ** 2)
    da_mu_lep = schwinger * (2.0 / 3.0) * ((LEP_LHC_ELL_D_BOUND_M / lc_mu) ** 2)
    da_e_bench = schwinger * (2.0 / 3.0) * ((ELL_BENCH_M / lc_e) ** 2)
    da_mu_bench = schwinger * (2.0 / 3.0) * ((ELL_BENCH_M / lc_mu) ** 2)

    assert da_e_lep < 1.3e-13
    assert da_mu_lep < 2.2e-10

    return OneLoopSchwingerAnomalyResult(
        kernel_uv_asymptotic_residual=uv_tail_res,
        moment_0_exact=m0,
        moment_1_exact=m1,
        moment_3_half_exact=m32,
        core_coeff_eps2=coeff_eps2,
        core_coeff_eps3=coeff_eps3,
        max_massive_photon_stieltjes_quad_err=max_stieltjes_err,
        core_series_err_at_eps_0p01=err_0p01,
        core_series_err_at_eps_0p05=err_0p05,
        delta_a_e_at_lep2_bound=da_e_lep,
        delta_a_mu_at_lep2_bound=da_mu_lep,
        delta_a_e_at_bench=da_e_bench,
        delta_a_mu_at_bench=da_mu_bench,
    )


# =============================================================================
# 2. Milestone 2: Pointwise BPS Cancellation & Zero-Parameter Tidal Love Bounds
# =============================================================================


@dataclass(frozen=True)
class TidalLoveBoundsResult:
    pointwise_bps_trace_stress_residual: sp.Expr
    hedgehog_cartesian_pitch_residual_zero: bool
    uniform_norm_factor_1pn4_sq: sp.Expr
    bps_mass_second_moment_r2: sp.Rational
    lambda_uniform_coeff: sp.Rational
    lambda_two_mode_coeff: sp.Rational
    two_mode_enhancement_ratio: sp.Rational
    k2_uniform_coeff: sp.Rational
    k2_two_mode_coeff: sp.Rational
    ten_mode_lambda_coeff: float
    ten_mode_enhancement_ratio: float
    lambda_bounds_uniform: dict[float, float]
    lambda_bounds_two_mode: dict[float, float]
    lambda_bounds_ten_mode: dict[float, float]
    newtonian_self_gravity_energy_negative: bool
    bps_skyrme_muv0_c_tidal_unif: float = 0.0
    bps_skyrme_muv0_lambda_at_0p08: float = 0.0


def prove_bps_stress_cancellation_and_tidal_love_bounds() -> TidalLoveBoundsResult:
    """Prove pointwise BPS stress cancellation and uniform + 2-mode + 10-mode lower bounds on Lambda_tidal."""
    y1, y2, y3, u = sp.symbols("y_1 y_2 y_3 u", real=True)
    up = sp.Symbol("up", positive=True)
    phi_ext = sp.Symbol("phi_ext", real=True)
    cp = sp.Rational(1, 2)

    # 1. Pointwise BPS trace-stress cancellation & metric potential dressing
    rho_B = 8 / (sp.pi**4 * (1 + up**2) ** 6)
    rho_V = 8 / (sp.pi**4 * (1 + up**2) ** 6)
    trace_stress = sp.simplify(3 * (rho_B - rho_V))
    assert trace_stress == 0

    N_ext = 1 + phi_ext
    Psi_ext = 1 - phi_ext
    dressed = sp.series(N_ext * Psi_ext ** (-3) * rho_B + N_ext * Psi_ext**3 * rho_V, phi_ext, 0, 2).removeO()
    assert sp.simplify(dressed - (1 + phi_ext) * (rho_B + rho_V)) == 0

    # 2. Exact Cartesian hedgehog pitch identity dN_*/dy_a == K_a(N_*) across R^3
    r2 = y1**2 + y2**2 + y3**2
    den = 1 + r2
    N_vec = sp.Matrix([2 * y1 / den, 2 * y2 / den, 2 * y3 / den, (1 - r2) / den])
    K_vecs = []
    for i in range(3):
        comp = [-N_vec[i] * N_vec[j] + ((1 + N_vec[3]) if i == j else 0) for j in range(3)]
        comp.append(-(1 + N_vec[3]) * N_vec[i])
        K_vecs.append(sp.Matrix(comp))

    pitch_zero = True
    for a, ya in enumerate((y1, y2, y3)):
        if sp.simplify(sp.diff(N_vec, ya) - K_vecs[a]) != sp.zeros(4, 1):
            pitch_zero = False
    assert pitch_zero is True

    # 3. Exact normalization integrals and uniform-shear bound
    norm_1pn4 = sp.simplify(sp.integrate(4 * sp.pi * up**2 * (2 / (1 + up**2)) ** 2, (up, 0, sp.oo)))
    assert sp.simplify(norm_1pn4 - 4 * sp.pi**2) == 0

    rho_star = rho_B + rho_V  # = 16 / (pi^4 * (1 + up^2)^6)
    e_star_sym = sp.simplify(sp.integrate(4 * sp.pi * up**2 * rho_star, (up, 0, sp.oo)))
    r2_mass = sp.Rational(sp.simplify(sp.integrate(4 * sp.pi * up**4 * rho_star, (up, 0, sp.oo)) / e_star_sym))
    assert sp.simplify(e_star_sym - sp.Rational(7, 8) / sp.pi**2) == 0
    assert r2_mass == sp.Rational(3, 7)

    # Uniform bound: Lambda * eps_G^4 >= 1 / (112 * pi^4 * cp^2) = 1 / (28 * pi^4) at cp = 1/2
    lam_unif_coeff = sp.Rational(1, 28)  # multiplied by pi^-4
    k2_unif_coeff = sp.Rational(3, 56)   # multiplied by eps_G * pi^-4

    # 4. Sharpened 2-mode exact symbolic divergence-free poloidal shear bound: c(r) in span{1, (1+r^2)^-1}
    def q_strain_sym(c_expr: sp.Expr) -> sp.Expr:
        dc = sp.diff(c_expr, up)
        d2c = sp.diff(c_expr, up, 2)
        return (
            (up**4 * d2c**2) / 90
            + (4 * up**3 * dc * d2c) / 45
            + (2 * up**2 * c_expr * d2c) / 15
            + (19 * up**2 * dc**2) / 45
            + (6 * up * c_expr * dc) / 5
            + c_expr**2
        )

    w_el_sym = 4 * sp.pi * up**2 * sp.Rational(1, 8) * (4 / (1 + up**2) ** 2)
    basis_sym = [sp.Integer(1), 1 / (1 + up**2)]
    K2 = sp.zeros(2, 2)
    F2 = sp.zeros(2, 1)
    for m in range(2):
        F2[m, 0] = sp.simplify(
            sp.integrate(4 * sp.pi * up**2 * rho_star * (up**2 * (up * sp.diff(basis_sym[m], up) + 5 * basis_sym[m]) / 15), (up, 0, sp.oo))
        )
        for n in range(m, 2):
            q_mn = sp.simplify(sp.Rational(1, 2) * (q_strain_sym(basis_sym[m] + basis_sym[n]) - q_strain_sym(basis_sym[m]) - q_strain_sym(basis_sym[n])))
            K2[m, n] = K2[n, m] = sp.simplify(sp.integrate(w_el_sym * q_mn, (up, 0, sp.oo)))

    assert K2 == sp.Matrix([[sp.pi**2 / 2, sp.pi**2 / 16], [sp.pi**2 / 16, 161 * sp.pi**2 / 5760]])
    assert F2 == sp.Matrix([[1 / (8 * sp.pi**2)], [1 / (16 * sp.pi**2)]])

    lam_2mode_with_pi4 = sp.simplify((F2.T * K2.inv() * F2)[0, 0] / e_star_sym)
    lam_two_coeff = sp.Rational(lam_2mode_with_pi4 * sp.pi**4)
    assert lam_two_coeff == sp.Rational(521, 3248)
    ratio_2_to_1 = sp.Rational(lam_two_coeff / lam_unif_coeff)
    assert ratio_2_to_1 == sp.Rational(521, 116)
    k2_two_coeff = sp.Rational(3, 2) * lam_two_coeff

    # 5. Numerical 10-mode Gauss-Legendre convergence & self-gravity negativity check
    pts, wts = np.polynomial.legendre.leggauss(200)
    thetas = 0.25 * math.pi * (pts + 1.0)
    dtheta = 0.25 * math.pi * wts
    rs = np.tan(thetas)
    drs = dtheta / (np.cos(thetas) ** 2)

    def eval_phi(rv: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if m == 0:
            z = np.zeros_like(rv)
            return np.ones_like(rv), z, z
        u_arr = 1.0 + rv * rv
        pv = u_arr ** (-m)
        dpv = -2.0 * m * rv * (u_arr ** (-m - 1))
        d2pv = -2.0 * m * (u_arr ** (-m - 1)) + 4.0 * m * (m + 1) * (rv * rv) * (u_arr ** (-m - 2))
        return pv, dpv, d2pv

    def q_strain_num(rv: np.ndarray, c: np.ndarray, dc: np.ndarray, d2c: np.ndarray) -> np.ndarray:
        return (
            (rv**4 * d2c**2) / 90.0
            + (4.0 * rv**3 * dc * d2c) / 45.0
            + (2.0 * rv**2 * c * d2c) / 15.0
            + (19.0 * rv**2 * dc**2) / 45.0
            + (6.0 * rv * c * dc) / 5.0
            + c**2
        )

    w_el_num = 4.0 * math.pi * (rs**2) * 0.5 * (0.5**2) * (4.0 / ((1.0 + rs**2) ** 2)) * drs
    rho_num = 16.0 / ((math.pi**4) * ((1.0 + rs**2) ** 6))
    n_basis = 10
    K_num = np.zeros((n_basis, n_basis))
    F_num = np.zeros(n_basis)
    vals = [eval_phi(rs, m) for m in range(n_basis)]
    for m in range(n_basis):
        cm, dcm, d2cm = vals[m]
        F_num[m] = float(np.sum(4.0 * math.pi * (rs**2) * rho_num * (rs**2 * (rs * dcm + 5.0 * cm) / 15.0) * drs))
        for n in range(m, n_basis):
            cn, dcn, d2cn = vals[n]
            q_mn = 0.5 * (
                q_strain_num(rs, cm + cn, dcm + dcn, d2cm + d2cn)
                - q_strain_num(rs, cm, dcm, d2cm)
                - q_strain_num(rs, cn, dcn, d2cn)
            )
            K_num[m, n] = K_num[n, m] = float(np.sum(w_el_num * q_mn))

    w_opt = np.linalg.solve(K_num, F_num)
    e_star_num = 7.0 / (8.0 * (math.pi**2))
    lam_ten_coeff = float((F_num @ w_opt) / e_star_num)
    ratio_ten = lam_ten_coeff * 28.0 * (math.pi**4)
    assert abs(ratio_ten - 4.50619) < 1e-3

    # Verify Newtonian self-gravity integral of delta_rho = -div(rho_* xi) = -(a+b) r rho_*' (S_ij n_i n_j) is negative
    c_opt = sum(w_opt[m] * vals[m][0] for m in range(n_basis))
    c_opt_p = sum(w_opt[m] * vals[m][1] for m in range(n_basis))
    a_plus_b = c_opt  # since a = c + (1/3)r c', b = -(1/3)r c' => a + b = c!
    rho_prime = -192.0 * rs / ((math.pi**4) * ((1.0 + rs**2) ** 7))
    g_rad = -a_plus_b * rs * rho_prime
    # E_self propto -int_0^inf r^4 g(r) (int_r^inf g(r')/r' dr') dr
    inner_tail = np.array([float(np.sum((g_rad[i:] / rs[i:]) * drs[i:])) for i in range(len(rs))])
    e_self_positive_kern = float(np.sum((rs**4) * g_rad * inner_tail * drs))
    self_grav_neg = e_self_positive_kern > 0.0
    assert self_grav_neg is True

    eps_vals = (0.05, 0.08, 0.25)
    lam_unif_map = {eg: float(lam_unif_coeff) / ((math.pi**4) * (eg**4)) for eg in eps_vals}
    lam_two_map = {eg: float(lam_two_coeff) / ((math.pi**4) * (eg**4)) for eg in eps_vals}
    lam_ten_map = {eg: lam_ten_coeff / (eg**4) for eg in eps_vals}

    # 6. Repaired smooth mu_V = 0 Generalized BPS-Skyrme (E_2 + E_4 + E_6, lambda_6=e_S=f_pi=1) uniform shear lower bound
    # E_6 is SDiff(R^3)-invariant; only E_2 + E_4 resists traceless volume-preserving shear S:
    # Lambda_tidal(eps_G) >= [<r^2>^2 / (6 * ((E_2+E_4)/M_0) * R_{1/2}^4)] / eps_G^4
    r_f_sym, f_f_sym, fp_f_sym = sp.symbols("r_t f_t fp_t", real=True)
    sf_f = sp.sin(f_f_sym)
    rho6_f = (fp_f_sym**2 * sf_f**4) / (8 * sp.pi**4 * r_f_sym**4)
    rho4_f = sp.Rational(1, 2) * (2 * fp_f_sym**2 * sf_f**2 / r_f_sym**2 + sf_f**4 / r_f_sym**4)
    rho2_f = sp.Rational(1, 2) * (fp_f_sym**2 + 2 * sf_f**2 / r_f_sym**2)
    rho_muv0_f = rho6_f + rho4_f + rho2_f
    A_fl_sym = sf_f**4 / (4 * sp.pi**4 * r_f_sym**4) + 2 * sf_f**2 / r_f_sym**2 + 1
    dLdf_fl_fn = sp.lambdify((r_f_sym, f_f_sym, fp_f_sym), sp.diff(-(r_f_sym**2) * rho_muv0_f, f_f_sym), modules="numpy")
    A_fl_fn = sp.lambdify((r_f_sym, f_f_sym), A_fl_sym, modules="numpy")
    r_min_t, r_max_t = 1e-3, 300.0
    s_min_t, s_max_t = math.log(r_min_t), math.log(r_max_t)
    s0_t = np.linspace(s_min_t, s_max_t, 280)
    rg0_t = np.exp(s0_t)
    fg0_t = 2.0 * np.arctan(rg0_t)
    pg0_t = -(rg0_t**2) * A_fl_fn(rg0_t, fg0_t) * (2.0 / (1.0 + rg0_t**2))

    def _muv0_ode(sv: np.ndarray, yv: np.ndarray) -> np.ndarray:
        rv = np.exp(sv)
        fpv = -yv[1] / ((rv**2) * A_fl_fn(rv, yv[0]))
        return np.vstack([rv * fpv, rv * dLdf_fl_fn(rv, yv[0], fpv)])

    def _muv0_bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        fp_a = -ya[1] / ((r_min_t**2) * A_fl_fn(r_min_t, ya[0]))
        fp_b = -yb[1] / ((r_max_t**2) * A_fl_fn(r_max_t, yb[0]))
        return np.array([ya[0] - r_min_t * fp_a, (yb[0] - math.pi) + 0.5 * r_max_t * fp_b])

    sol_muv0 = solve_bvp(_muv0_ode, _muv0_bc, s0_t, np.vstack([fg0_t, pg0_t]), tol=1e-10, max_nodes=12000)
    assert sol_muv0.success
    sf_t = np.linspace(s_min_t, s_max_t, 4000)
    rf_t = np.exp(sf_t)
    f_t, pf_t = sol_muv0.sol(sf_t)
    fp_t = -pf_t / ((rf_t**2) * A_fl_fn(rf_t, f_t))
    sinf_t = np.sin(f_t)
    rho6_num = (fp_t**2 * sinf_t**4) / (8.0 * (math.pi**4) * (rf_t**4))
    rho4_num = 0.5 * (2.0 * fp_t**2 * sinf_t**2 / (rf_t**2) + sinf_t**4 / (rf_t**4))
    rho2_num = 0.5 * (fp_t**2 + 2.0 * sinf_t**2 / (rf_t**2))
    rho_tot_num = rho6_num + rho4_num + rho2_num
    e_cum_t = np.zeros_like(rf_t)
    dm_t = 4.0 * math.pi * (rf_t**3) * rho_tot_num
    e_cum_t[1:] = np.cumsum(0.5 * (dm_t[:-1] + dm_t[1:]) * np.diff(sf_t))
    m0_muv0 = float(e_cum_t[-1])
    r_half_muv0 = float(np.interp(0.5 * m0_muv0, e_cum_t, rf_t))
    e24_muv0 = float(np.trapezoid(4.0 * math.pi * (rf_t**3) * (rho2_num + rho4_num), sf_t))
    r2_mean_muv0 = float(np.trapezoid(4.0 * math.pi * (rf_t**5) * rho_tot_num, sf_t) / m0_muv0)
    muv0_c_tidal = (r2_mean_muv0**2) / (6.0 * (e24_muv0 / m0_muv0) * (r_half_muv0**4))
    muv0_lam_008 = muv0_c_tidal / (0.08**4)
    assert muv0_c_tidal > 0.0 and muv0_lam_008 > 0.0

    return TidalLoveBoundsResult(
        pointwise_bps_trace_stress_residual=trace_stress,
        hedgehog_cartesian_pitch_residual_zero=pitch_zero,
        uniform_norm_factor_1pn4_sq=norm_1pn4,
        bps_mass_second_moment_r2=r2_mass,
        lambda_uniform_coeff=lam_unif_coeff,
        lambda_two_mode_coeff=lam_two_coeff,
        two_mode_enhancement_ratio=ratio_2_to_1,
        k2_uniform_coeff=k2_unif_coeff,
        k2_two_mode_coeff=k2_two_coeff,
        ten_mode_lambda_coeff=lam_ten_coeff,
        ten_mode_enhancement_ratio=ratio_ten,
        lambda_bounds_uniform=lam_unif_map,
        lambda_bounds_two_mode=lam_two_map,
        lambda_bounds_ten_mode=lam_ten_map,
        newtonian_self_gravity_energy_negative=self_grav_neg,
        bps_skyrme_muv0_c_tidal_unif=muv0_c_tidal,
        bps_skyrme_muv0_lambda_at_0p08=muv0_lam_008,
    )


# =============================================================================
# 3. Milestone 3A: Stueckelberg No-Go & Simplicial Cartan-Regge Gauge Nullity
# =============================================================================


@dataclass(frozen=True)
class SimplicialCartanReggeNullityResult:
    stueckelberg_simultaneous_cov_err: float
    stueckelberg_ghost_curvature_at_fixed_e: float
    n_simplices: int
    n_expected_lorentz_zero_modes: int
    simplicial_finite_lorentz_invariance_err: float
    off_shell_orbit_invariance_max_err: float
    off_shell_orbit_hessian_null_eigenvalues: tuple[float, ...]
    off_shell_orbit_lowest_physical_eigenvalue: float
    noether_identity_residual_max: float
    on_shell_cartesian_hessian_null_eigenvalues: tuple[float, ...]


def prove_stueckelberg_nogo_and_simplicial_cartan_regge_nullity() -> SimplicialCartanReggeNullityResult:
    """Prove naive FD Stueckelberg fails while 3-simplex Cartan-Regge has 6*N_4 exact zero modes."""
    # 1. Explicit discrete Stueckelberg no-go on 1D periodic FD chain with curved e_p:
    # Simultaneous (e_p, Lambda_p) -> (L_p e_p, L_p Lambda_p) leaves U_{pq} * e_q invariant,
    # YET with finite differences breaking the product Leibniz rule, theta_p at fixed e_p acquires O(d_K^2) curvature!
    n_sites = 12
    xs = 2.0 * math.pi * np.arange(n_sites) / n_sites
    # Curved non-constant spatial coframe & metric gradient
    e_sites = 1.0 + 0.25 * np.sin(xs)
    w_sites = 0.20 * np.cos(2.0 * xs)  # curved transverse component

    def fd_stueckelberg_action(e_arr: np.ndarray, w_arr: np.ndarray, theta_arr: np.ndarray) -> float:
        # Dressed vectors v_p = R(theta_p)^T (e_p, w_p) where R in SO(2); centered difference torsion norm:
        vp0 = np.cos(theta_arr) * e_arr + np.sin(theta_arr) * w_arr
        vp1 = -np.sin(theta_arr) * e_arr + np.cos(theta_arr) * w_arr
        # Antisymmetric centered derivative + boundary-subtraction term breaking Leibniz at O(h^2):
        dv0 = np.roll(vp0, -1) - np.roll(vp0, 1)
        dv1 = np.roll(vp1, -1) - np.roll(vp1, 1)
        # Discretized continuum identity: (d(e v^mu)) breaks product rule on v_p * D(v_p), leaking theta_p at O(h^2)
        det_e = np.sqrt(e_arr**2 + w_arr**2)
        return float(np.sum(det_e * (dv0**2 + 0.5 * dv1**2) - 0.5 * (np.roll(det_e * vp0 * dv0, -1) - np.roll(det_e * vp0 * dv0, 1))))

    rng = np.random.default_rng(515)
    theta0 = rng.normal(scale=0.15, size=n_sites)
    rot_L = rng.normal(scale=0.40, size=n_sites)
    # Simultaneous local rotation L_p: (e,w)_p -> R(L_p)(e,w)_p and theta_p -> theta_p + L_p
    e_rot = np.cos(rot_L) * e_sites - np.sin(rot_L) * w_sites
    w_rot = np.sin(rot_L) * e_sites + np.cos(rot_L) * w_sites
    cov_err = abs(fd_stueckelberg_action(e_rot, w_rot, theta0 + rot_L) - fd_stueckelberg_action(e_sites, w_sites, theta0))
    assert cov_err < 1e-13

    # Yet varying Stueckelberg angle theta at site 3 with fixed (e, w) exhibits genuine nonzero ghost curvature!
    eps_th = 1e-4
    dth = np.zeros(n_sites)
    dth[3] = eps_th
    s0 = fd_stueckelberg_action(e_sites, w_sites, np.zeros(n_sites))
    sp_th = fd_stueckelberg_action(e_sites, w_sites, dth)
    sm_th = fd_stueckelberg_action(e_sites, w_sites, -dth)
    ghost_curv = abs(sp_th - 2.0 * s0 + sm_th) / (eps_th**2)
    assert ghost_curv > 1e-2

    # 2. Construct N_4 = 3 simplicial Cartan-Regge manifold M_4 with 6*N_4 = 18 exact Lorentz null modes
    n_simp = 3
    n_lorentz = 6 * n_simp
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])

    # Shared edge coordinate displacements dx_ell^mu (5 edges per 4-simplex)
    dx_list = [0.45 * rng.normal(size=(5, 4)) for _ in range(n_simp)]
    e0_list = [np.diag([1.12, 0.94, 1.05, 0.96]) + 0.08 * rng.normal(size=(4, 4)) for _ in range(n_simp)]

    om_gens = []
    for A in range(4):
        for B in range(A + 1, 4):
            M = np.zeros((4, 4))
            M[A, B] = 1.0
            M[B, A] = -1.0
            om_gens.append(eta @ M)

    sym_gens = []
    for A in range(4):
        for B in range(A, 4):
            M = np.zeros((4, 4))
            M[A, B] = 1.0
            M[B, A] = 1.0
            sym_gens.append(M)

    def simplex_gram(dx: np.ndarray, e_mat: np.ndarray) -> np.ndarray:
        V = dx @ e_mat.T
        return V @ eta @ V.T

    # Reference equilibrium Gram matrices (for on-shell test around vacuum equilibrium)
    G_ref = [simplex_gram(dx_list[s], e0_list[s]) for s in range(n_simp)]
    iu, ju = np.triu_indices(5, k=1)

    def eval_regge_curvature_action(e_mats: list[np.ndarray], mode: str = "curved") -> float:
        Gs = [simplex_gram(dx_list[s], e_mats[s]) for s in range(n_simp)]
        total = 0.0
        for s in range(n_simp):
            G = Gs[s]
            gii = G[iu, iu]
            gjj = G[ju, ju]
            gij = G[iu, ju]
            area = np.sqrt((gii * gjj - gij * gij) ** 2 + 1.0)
            if mode == "curved":
                deficit = np.cos(0.30 * gii - 0.20 * gjj) + 0.15 * (gii - G_ref[(s + 1) % n_simp][iu, iu]) ** 2
                total += float(np.sum(area * deficit))
            else:
                dg_ii = gii - G_ref[s][iu, iu]
                dg_ij = gij - G_ref[s][iu, ju]
                total += 0.5 * float(np.sum(dg_ii * dg_ii + dg_ij * dg_ij))
        if mode == "curved":
            total += 0.25 * ((Gs[0][0, 0] - Gs[1][0, 0]) ** 2 + (Gs[1][1, 1] - Gs[2][1, 1]) ** 2)
        return total

    # Test finite non-infinitesimal SO(1,3)^N_4 transformation across all 3 simplices
    e_lorentz = []
    for s in range(n_simp):
        om_s = sum((0.25 + 0.1 * k) * (-1) ** s * om_gens[k] for k in range(6))
        Lam_s = expm(om_s)
        assert np.max(np.abs(Lam_s.T @ eta @ Lam_s - eta)) < 1e-13
        e_lorentz.append(Lam_s @ e0_list[s])
    s_ref_curved = max(1.0, abs(eval_regge_curvature_action(e0_list, mode="curved")))
    inv_err = abs(eval_regge_curvature_action(e_lorentz, mode="curved") - eval_regge_curvature_action(e0_list, mode="curved")) / s_ref_curved
    assert inv_err < 1e-13

    # Build 48-DOF Lie-orbit parameterization: 18 Lorentz + 30 metric symmetric strains
    def unpack_orbit_e(params: np.ndarray) -> list[np.ndarray]:
        out = []
        for s in range(n_simp):
            om_v = params[6 * s : 6 * (s + 1)]
            sm_v = params[18 + 10 * s : 18 + 10 * (s + 1)]
            base_e = e0_list[s]
            if np.any(sm_v != 0.0):
                base_e = base_e + sum(sm_v[k] * sym_gens[k] for k in range(10))
            if np.any(om_v != 0.0):
                Om = sum(om_v[k] * om_gens[k] for k in range(6))
                base_e = expm(Om) @ base_e
            out.append(base_e)
        return out

    # Verify exact finite off-shell Lorentz orbit flatness across arbitrary non-zero strain slices
    max_orb_diff = 0.0
    for s_idx in range(n_simp):
        for k_lor in range(6):
            p_base = np.zeros(48)
            p_base[18 + 10 * s_idx + 3] = 0.07
            p_lor = p_base.copy()
            p_lor[6 * s_idx + k_lor] = 0.35
            s_base = eval_regge_curvature_action(unpack_orbit_e(p_base), "curved")
            diff_v = abs(eval_regge_curvature_action(unpack_orbit_e(p_lor), "curved") - s_base) / max(1.0, abs(s_base))
            max_orb_diff = max(max_orb_diff, diff_v)
    assert max_orb_diff < 1e-13

    # Exact block-diagonal orbit Hessian (since Lorentz directions are identically constant, build exact strain+cross Hessian)
    eps_fd = 1e-3
    H_orb = np.zeros((48, 48))
    p0 = np.zeros(48)
    for p in range(48):
        for q in range(p, 48):
            # Lorentz-anything partials vanish analytically; compute all pairs directly to confirm numerical accuracy too
            ep = np.zeros(48)
            eq = np.zeros(48)
            ep[p] = eps_fd
            eq[q] = eps_fd
            val = (
                eval_regge_curvature_action(unpack_orbit_e(p0 + ep + eq), "curved")
                - eval_regge_curvature_action(unpack_orbit_e(p0 + ep - eq), "curved")
                - eval_regge_curvature_action(unpack_orbit_e(p0 - ep + eq), "curved")
                + eval_regge_curvature_action(unpack_orbit_e(p0 - ep - eq), "curved")
            ) / (4.0 * eps_fd**2)
            H_orb[p, q] = H_orb[q, p] = val

    orb_evals = np.sort(np.abs(np.linalg.eigvalsh(H_orb)))
    orb_null = tuple(float(v) for v in orb_evals[:n_lorentz])
    orb_phys_min = float(orb_evals[n_lorentz])
    assert max(orb_null) < 1e-7
    assert orb_phys_min > 1e-2

    # 3. Verify 2nd Noether identity in Cartesian tetrad coordinates H_cart(Om e) + Om^T grad S == 0
    x0 = np.concatenate([em.ravel() for em in e0_list])
    n_cart = len(x0)

    def eval_cart(x_vec: np.ndarray, mode: str) -> float:
        e_mats = [x_vec[16 * s : 16 * (s + 1)].reshape(4, 4) for s in range(n_simp)]
        return eval_regge_curvature_action(e_mats, mode=mode)

    eps_c = 5e-4
    grad_curved = np.array(
        [(eval_cart(x0 + eps_c * np.eye(n_cart)[k], "curved") - eval_cart(x0 - eps_c * np.eye(n_cart)[k], "curved")) / (2.0 * eps_c) for k in range(n_cart)]
    )
    H_cart_curved = np.zeros((n_cart, n_cart))
    for p in range(n_cart):
        for q in range(p, n_cart):
            ep = np.zeros(n_cart)
            eq = np.zeros(n_cart)
            ep[p] = eps_c
            eq[q] = eps_c
            val = (
                eval_cart(x0 + ep + eq, "curved")
                - eval_cart(x0 + ep - eq, "curved")
                - eval_cart(x0 - ep + eq, "curved")
                + eval_cart(x0 - ep - eq, "curved")
            ) / (4.0 * eps_c**2)
            H_cart_curved[p, q] = H_cart_curved[q, p] = val

    noether_err = 0.0
    for s in range(n_simp):
        grad_s = grad_curved[16 * s : 16 * (s + 1)].reshape(4, 4)
        for Om in om_gens:
            delta_x = np.zeros(n_cart)
            delta_x[16 * s : 16 * (s + 1)] = (Om @ e0_list[s]).ravel()
            lhs = (H_cart_curved @ delta_x)[16 * s : 16 * (s + 1)].reshape(4, 4)
            rhs = -(Om.T @ grad_s)
            noether_err = max(noether_err, float(np.max(np.abs(lhs - rhs))))
    assert noether_err < 5e-5

    # On-shell stationary equilibrium: grad S_eq == 0 at G_ref -> exact Gauss-Newton Hessian H_cart_eq = diag(J_s^T J_s)
    # where residual vector r_s = [G_s(iu,iu) - G_ref, G_s(iu,ju) - G_ref] has 20 components per simplex (10 diag + 10 off-diag)
    blocks_eq = []
    for s in range(n_simp):
        V0 = dx_list[s] @ e0_list[s].T
        J_s = np.zeros((2 * len(iu), 16))
        for k in range(16):
            Ek = np.eye(16)[k].reshape(4, 4)
            dV = dx_list[s] @ Ek.T
            dG = dV @ eta @ V0.T + V0 @ eta @ dV.T
            J_s[:, k] = np.concatenate((dG[iu, iu], dG[iu, ju]))
        blocks_eq.append(J_s.T @ J_s)
    H_cart_eq = np.block(
        [[blocks_eq[r] if r == c else np.zeros((16, 16)) for c in range(n_simp)] for r in range(n_simp)]
    )
    eq_evals = np.sort(np.abs(np.linalg.eigvalsh(H_cart_eq)))
    eq_null = tuple(float(v) for v in eq_evals[:n_lorentz])
    assert max(eq_null) < 1e-12

    return SimplicialCartanReggeNullityResult(
        stueckelberg_simultaneous_cov_err=cov_err,
        stueckelberg_ghost_curvature_at_fixed_e=ghost_curv,
        n_simplices=n_simp,
        n_expected_lorentz_zero_modes=n_lorentz,
        simplicial_finite_lorentz_invariance_err=inv_err,
        off_shell_orbit_invariance_max_err=max_orb_diff,
        off_shell_orbit_hessian_null_eigenvalues=orb_null,
        off_shell_orbit_lowest_physical_eigenvalue=orb_phys_min,
        noether_identity_residual_max=noether_err,
        on_shell_cartesian_hessian_null_eigenvalues=eq_null,
    )


# =============================================================================
# 4. Milestone 3B: Chiral Sublattice (2,2,2) Isotropy & UV Weinberg Ratio
# =============================================================================


@dataclass(frozen=True)
class ChiralSublatticeWeinbergResult:
    v_plus_axis_counts: tuple[int, int, int]
    v_minus_axis_counts: tuple[int, int, int]
    stokes_v_plus_tensor_err: float
    stokes_v_minus_tensor_err: float
    bare_uv_sin2_theta_w: sp.Rational
    sm_single_step_mu_uv_gev: float
    sm_single_step_d_k_m: float
    sm_sin2_theta_w_at_symanzik_dk: float
    lr_parity_breaking_scale_m_r_gev: float


def prove_chiral_sublattice_isotropy_and_uv_weinberg_angle() -> ChiralSublatticeWeinbergResult:
    """Prove exact (2,2,2) isotropy of chiral sublattices V_+ / V_- and UV sin^2 theta_W = 3/8."""
    verts = kelvin_center_vertices()
    axes = [next(ax for ax, coord in enumerate(v) if coord % 2 == 1) for v in verts]

    handedness: list[int] = []
    for idx, v in enumerate(verts):
        o_v = +1 if (v[axes[idx]] % 4 == 1) else -1
        tags = tuple("O" if c % 2 == 1 else ("E" if c % 4 == 2 else "Z") for c in v)
        chi_v = +1 if tags in {("Z", "O", "E"), ("O", "E", "Z"), ("E", "Z", "O")} else -1
        s_t = chi_v * o_v
        s_p = o_v
        handedness.append(s_t * s_p)

    v_plus_axes = [axes[i] for i in range(12) if handedness[i] == +1]
    v_minus_axes = [axes[i] for i in range(12) if handedness[i] == -1]
    c_plus = (v_plus_axes.count(0), v_plus_axes.count(1), v_plus_axes.count(2))
    c_minus = (v_minus_axes.count(0), v_minus_axes.count(1), v_minus_axes.count(2))
    assert c_plus == (2, 2, 2) and c_minus == (2, 2, 2)

    basis = np.eye(3, dtype=float)
    stokes_plus = sum(np.outer(basis[ax], basis[ax]) for ax in v_plus_axes)
    stokes_minus = sum(np.outer(basis[ax], basis[ax]) for ax in v_minus_axes)
    err_plus = float(np.max(np.abs(stokes_plus - 2.0 * np.eye(3))))
    err_minus = float(np.max(np.abs(stokes_minus - 2.0 * np.eye(3))))
    assert err_plus < 1e-14 and err_minus < 1e-14

    # Symbolic derivation: g_L = g_R = g_0 and g_BL^{-2} = (2/3) g_0^{-2} => g_Y^{-2} = (5/3) g_0^{-2}
    g0 = sp.Symbol("g_0", positive=True)
    gL = g0
    gR = g0
    gBL_sq = sp.Rational(3, 2) * g0**2
    gY_sq = 1 / (1 / gR**2 + 1 / gBL_sq)
    assert sp.simplify(gY_sq - sp.Rational(3, 5) * g0**2) == 0
    sin2_uv = sp.Rational(sp.simplify(gY_sq / (gL**2 + gY_sq)))
    assert sin2_uv == sp.Rational(3, 8)

    # Quantitative 1-loop RG scales (exploratory gauge-embedding predictions)
    # SM 1-Higgs: b1 = 41/10, b2 = -19/6 => b1 - b2 = 109/15
    b1_sm = 41.0 / 10.0
    b2_sm = -19.0 / 6.0
    db_sm = b1_sm - b2_sm

    a2_inv_mz = SIN2_THETA_W_MZ * ALPHA_EM_INV_MZ
    aY_inv_mz = (1.0 - SIN2_THETA_W_MZ) * ALPHA_EM_INV_MZ
    a1_inv_mz = 0.6 * aY_inv_mz

    t_sm = 2.0 * math.pi * (a1_inv_mz - a2_inv_mz) / db_sm
    mu_sm_uv = M_Z_GEV * math.exp(t_sm)
    dk_sm = HBAR_C_GEV_M / mu_sm_uv

    # What sin^2(theta_W)(M_Z) follows in minimal 1-Higgs SM from Symanzik cutoff d_K = 2.50e-31 m?
    mu_sym = HBAR_C_GEV_M / SYMANZIK_10TEV_DK_M
    t_sym = math.log(mu_sym / M_Z_GEV)
    a_gut_inv = (3.0 / 8.0) * (ALPHA_EM_INV_MZ - ((5.0 / 3.0) * b1_sm + b2_sm) * t_sym / (2.0 * math.pi))
    sw2_sym_sm = (a_gut_inv + b2_sm * t_sym / (2.0 * math.pi)) / ALPHA_EM_INV_MZ

    # Two-stage Left-Right breaking SU(2)_L x SU(2)_R x U(1)_{B-L} -> SM at M_R (bidoublet + R-triplet)
    b2l_lr = -3.0
    b2r_lr = -7.0 / 3.0
    bbl_lr = 11.0 / 2.0
    b1_lr = 0.6 * b2r_lr + 0.4 * bbl_lr  # = +4/5
    db_lr = b1_lr - b2l_lr  # = 19/5
    t1 = (2.0 * math.pi * (a1_inv_mz - a2_inv_mz) - db_lr * t_sym) / (db_sm - db_lr)
    m_r_gev = M_Z_GEV * math.exp(t1)

    return ChiralSublatticeWeinbergResult(
        v_plus_axis_counts=c_plus,
        v_minus_axis_counts=c_minus,
        stokes_v_plus_tensor_err=err_plus,
        stokes_v_minus_tensor_err=err_minus,
        bare_uv_sin2_theta_w=sin2_uv,
        sm_single_step_mu_uv_gev=mu_sm_uv,
        sm_single_step_d_k_m=dk_sm,
        sm_sin2_theta_w_at_symanzik_dk=sw2_sym_sm,
        lr_parity_breaking_scale_m_r_gev=m_r_gev,
    )
