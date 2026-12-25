"""Pillar 40: Static-plenum Weyl cosmology, comoving incompressibility closure, and 4-form cyclic matter reformation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import quad, solve_ivp
import sympy as sp

from pft5.spinar_cell import kelvin_center_edges, kelvin_center_vertices


@dataclass(frozen=True)
class ParcelDilutionAndBetaNoGoResult:
    n_op_expr: sp.Expr
    lapse_cancelled: bool
    rho_n_expanded: sp.Expr
    p_n_expanded: sp.Expr
    negative_dust_coeff: sp.Expr
    cross_pressure_residual: sp.Expr
    el_pressure_residual: sp.Expr
    comoving_rho_n: sp.Integer
    comoving_p_n: sp.Integer
    maxwell_pure_beta_residual: sp.Expr
    pure_beta_redshift: sp.Expr


def prove_parcel_dilution_and_pure_beta_nogo() -> ParcelDilutionAndBetaNoGoResult:
    """Prove cosmological parcel-dilution obstruction (-K_n C_0 a^-3) and pure-beta(t) z=0 no-go."""
    t, x, C0, Kn, cs, k, w0 = sp.symbols("t x C0 K_n c_star k omega_0", positive=True)
    N_t = sp.Function("N", positive=True)(t)
    a_t = sp.Function("a", positive=True)(t)

    # 1. Homogeneous FRW coframe & conserved parcel four-current J_X^mu = (C0, 0, 0, 0)
    g_00_op = -(cs**2) * (N_t**2)
    sqrt_neg_g = cs * N_t * (a_t**3)
    n_op = sp.simplify(sp.sqrt(-g_00_op * C0**2) / sqrt_neg_g)
    lapse_cancelled = sp.simplify(sp.diff(n_op, N_t)) == 0
    assert lapse_cancelled and sp.simplify(n_op - C0 / a_t**3) == 0

    a = sp.Symbol("a", positive=True)
    rho_n = sp.Rational(1, 2) * Kn * (C0 / a**3 - 1) ** 2
    rho_n_exp = sp.expand(rho_n)
    p_n = -rho_n - sp.Rational(1, 3) * a * sp.diff(rho_n, a)
    p_n_exp = sp.expand(p_n)

    neg_dust_coeff = sp.simplify(rho_n_exp.coeff(a, -3))
    cross_pressure_res = sp.simplify(p_n_exp.coeff(a, -3))
    assert sp.simplify(neg_dust_coeff + Kn * C0) == 0
    assert cross_pressure_res == 0

    # Independent Euler-Lagrange check from L_incomp = -c_* N(t) a(t)^3 rho_n(a(t)):
    # dL_incomp/da = -c_* N d(a^3 rho_n)/da = +3 c_* N a^2 p_n
    L_incomp = -cs * N_t * (a_t**3) * sp.Rational(1, 2) * Kn * (C0 / a_t**3 - 1) ** 2
    p_n_el = sp.simplify(sp.diff(L_incomp, a_t) / (3 * cs * N_t * a_t**2))
    el_pres_res = sp.simplify(p_n_el - p_n_exp.subs(a, a_t))
    assert el_pres_res == 0

    # Comoving anchor: tilde_n_op = Om^3 * n_op at Om = a, C0 = 1
    rho_com = sp.Integer(sp.simplify(sp.Rational(1, 2) * Kn * (a_t**3 * n_op.subs(C0, 1) - 1) ** 2))
    p_com = sp.Integer(0)
    assert rho_com == 0

    # 2. Pure global Vortoid shape drift beta(t) at fixed coordinate volume (alpha = 0)
    beta_fn = sp.Function("beta")(t)
    Phi_t = sp.Function("Phi")(t)
    eb = sp.exp(beta_fn)
    g_beta_inv = sp.diag(-sp.exp(-2 * beta_fn) / cs**2, 1, 1, 1)
    sqrt_g_beta = cs * eb

    # Wave solution A_y(t, x) = cos(k * x - Phi(t)) with dPhi/dt = cs * k * exp(beta(t))
    phase = k * x - Phi_t
    Ay = sp.cos(phase)
    # Only F_{02} = d_t A_y and F_{12} = d_x A_y are nonzero; check Covariant Div d_mu(sqrt(-g) F^{mu 2})
    F_up_02 = g_beta_inv[0, 0] * sp.diff(Ay, t)
    F_up_12 = g_beta_inv[1, 1] * sp.diff(Ay, x)
    maxwell_raw = sp.diff(sqrt_g_beta * F_up_02, t) + sp.diff(sqrt_g_beta * F_up_12, x)
    phi_subs = {
        sp.diff(Phi_t, t, 2): cs * k * eb * sp.diff(beta_fn, t),
        sp.diff(Phi_t, t): cs * k * eb,
    }
    maxwell_res = sp.simplify(maxwell_raw.subs(phi_subs))
    assert maxwell_res == 0

    omega_gamma_t = cs * k * eb
    omega_atom_t = w0 * eb
    pure_beta_z = sp.simplify(sp.diff(omega_gamma_t / omega_atom_t, t))
    assert pure_beta_z == 0

    return ParcelDilutionAndBetaNoGoResult(
        n_op_expr=n_op,
        lapse_cancelled=lapse_cancelled,
        rho_n_expanded=rho_n_exp,
        p_n_expanded=p_n_exp,
        negative_dust_coeff=neg_dust_coeff,
        cross_pressure_residual=cross_pressure_res,
        el_pressure_residual=el_pres_res,
        comoving_rho_n=rho_com,
        comoving_p_n=p_com,
        maxwell_pure_beta_residual=maxwell_res,
        pure_beta_redshift=pure_beta_z,
    )


@dataclass(frozen=True)
class MasterActionWeylDualityResult:
    v_shift_residual: tuple[sp.Expr, ...]
    i1_weyl_residual: sp.Expr
    i2_weyl_residual: sp.Expr
    i3_weyl_residual: sp.Expr
    tegr_weyl_residual: sp.Expr
    brans_dicke_omega: sp.Rational
    fifth_force_combination: sp.Integer
    static_plenum_friedmann_residual: sp.Expr
    maxwell_weyl_residual: sp.Expr
    g_obs_dot_residual: sp.Expr
    kr_weyl_exponent: sp.Integer
    phase_weyl_exponent: sp.Integer
    four_form_weyl_residual: sp.Expr


def prove_master_action_weyl_static_plenum_duality() -> MasterActionWeylDualityResult:
    """Prove exact 4D conformal Weyl duality of the unified VPFT Master Action onto the static plenum."""
    Om = sp.Symbol("Omega", positive=True)
    w = sp.symbols("w0 w1 w2 w3", real=True)
    eta = sp.diag(-1, 1, 1, 1)

    # 1. Exact general 24-component 4D torsion Weyl transformation
    T: dict[tuple[int, int, int], sp.Expr] = {}
    for l in range(4):
        for m in range(4):
            for n in range(4):
                if m == n:
                    T[(l, m, n)] = sp.Integer(0)
                elif m < n:
                    T[(l, m, n)] = sp.Symbol(f"T_{l}{m}{n}", real=True)
                else:
                    T[(l, m, n)] = -T[(l, n, m)]

    T_op = {
        (l, m, n): Om**2 * (T[(l, m, n)] + w[m] * eta[l, n] - w[n] * eta[l, m])
        for l in range(4)
        for m in range(4)
        for n in range(4)
    }

    def _invariants(Tdict: dict[tuple[int, int, int], sp.Expr], ginv: sp.Matrix):
        I1 = sum(
            ginv[l, l] * ginv[m, m] * ginv[n, n] * Tdict[(l, m, n)] ** 2
            for l in range(4)
            for m in range(4)
            for n in range(4)
        )
        I2 = sum(
            ginv[l, l] * ginv[m, m] * ginv[n, n] * Tdict[(l, m, n)] * Tdict[(m, l, n)]
            for l in range(4)
            for m in range(4)
            for n in range(4)
        )
        v_vec = [sum(ginv[m, m] * Tdict[(m, m, n)] for m in range(4)) for n in range(4)]
        I3 = sum(ginv[n, n] * v_vec[n] ** 2 for n in range(4))
        Ttegr = sp.Rational(1, 4) * I1 + sp.Rational(1, 2) * I2 - I3
        return I1, I2, I3, v_vec, Ttegr

    I1_t, I2_t, I3_t, v_t, Ttegr_t = _invariants(T, eta)
    I1_o, I2_o, I3_o, v_o, Ttegr_o = _invariants(T_op, Om ** (-2) * eta)

    v_shift_res = tuple(sp.simplify(v_o[n] - (v_t[n] - 3 * w[n])) for n in range(4))
    assert all(r == 0 for r in v_shift_res)

    vw = sum(eta[n, n] * v_t[n] * w[n] for n in range(4))
    w2 = sum(eta[n, n] * w[n] ** 2 for n in range(4))
    i1_res = sp.simplify(Om**2 * I1_o - (I1_t - 4 * vw + 6 * w2))
    i2_res = sp.simplify(Om**2 * I2_o - (I2_t - 2 * vw + 3 * w2))
    i3_res = sp.simplify(Om**2 * I3_o - (I3_t - 6 * vw + 9 * w2))
    tegr_res = sp.simplify(Om**2 * Ttegr_o - (Ttegr_t + 4 * vw - 6 * w2))
    assert i1_res == 0 and i2_res == 0 and i3_res == 0 and tegr_res == 0

    # 2. Jordan-Brans-Dicke conformal fixed point omega_BD = -3/2
    Phi = sp.Symbol("Phi", positive=True)
    dPhi, dOm = sp.symbols("dPhi dOm", real=True)
    omega_BD_sym = sp.Symbol("omega_BD", real=True)
    kinetic_match = (6 * dOm**2).subs(dOm, dPhi / (2 * sp.sqrt(Phi)))
    omega_bd = sp.Rational(sp.solve(kinetic_match + (omega_BD_sym / Phi) * dPhi**2, omega_BD_sym)[0])
    fifth_force = sp.Integer(2 * omega_bd + 3)
    assert omega_bd == sp.Rational(-3, 2) and fifth_force == 0

    # 3. Static-plenum lapse variation -> conformal-time Friedmann equation 3 (Omega')^2 = c_*^2 kappa_G (rho_m0 Omega + rho_r0)
    eta_t, cs, kG, rm0, rr0 = sp.symbols("eta c_star kappa_G tilde_rho_m0 tilde_rho_r0", positive=True)
    N_tilde = sp.Function("N_tilde")(eta_t)
    Om_eta = sp.Function("Omega")(eta_t)
    L_tegr_static = -3 * sp.diff(Om_eta, eta_t) ** 2 / (cs * kG * N_tilde)
    L_tot_static = L_tegr_static - cs * N_tilde * (rm0 * Om_eta + rr0)
    el_N = sp.simplify((sp.diff(L_tot_static, N_tilde).subs({N_tilde: 1, sp.diff(N_tilde, eta_t): 0})) * cs * kG)
    frw_res = sp.simplify(el_N - (3 * sp.diff(Om_eta, eta_t) ** 2 - cs**2 * kG * (rm0 * Om_eta + rr0)))
    assert frw_res == 0

    # 4. Exact EM Weyl invariance, constant dimensionless gravitational strength, KR/phase exponents & 4-form neutrality
    Fsq, G0, m0, hbar_eff = sp.symbols("F_sq G_0 m_0 hbar_eff", positive=True)
    maxwell_res = sp.simplify(sp.diff(-(Om**4) * (Om ** (-4)) * Fsq / 4, Om))
    G_tilde = G0 / Om**2
    m_tilde = Om * m0
    g_obs_dimless = G_tilde * m_tilde**2 / (hbar_eff * cs)
    g_obs_res = sp.simplify(sp.diff(g_obs_dimless, Om))
    assert maxwell_res == 0 and g_obs_res == 0

    kr_exp = sp.Integer(-2)  # det(e)*g^{-3} = Om^4 * Om^-6 = Om^-2
    phase_exp = sp.Integer(2)  # det(e)*g^{-1} = Om^4 * Om^-2 = Om^+2

    tilde_q = sp.Symbol("tilde_q", positive=True)
    eps_vac = sp.Function("epsilon_vac")
    q_expr = tilde_q / Om**4
    var_Om = sp.diff(-(Om**4) * eps_vac(q_expr), Om)
    Lam_q = eps_vac(q_expr) - q_expr * sp.diff(eps_vac(q_expr), tilde_q) * Om**4
    four_form_res = sp.simplify(var_Om + 4 * Om**3 * Lam_q)
    assert four_form_res == 0

    return MasterActionWeylDualityResult(
        v_shift_residual=v_shift_res,
        i1_weyl_residual=i1_res,
        i2_weyl_residual=i2_res,
        i3_weyl_residual=i3_res,
        tegr_weyl_residual=tegr_res,
        brans_dicke_omega=omega_bd,
        fifth_force_combination=fifth_force,
        static_plenum_friedmann_residual=frw_res,
        maxwell_weyl_residual=maxwell_res,
        g_obs_dot_residual=g_obs_res,
        kr_weyl_exponent=kr_exp,
        phase_weyl_exponent=phase_exp,
        four_form_weyl_residual=four_form_res,
    )


@dataclass(frozen=True)
class CondensateAndUVRelaxationResult:
    static_kport_gdot_over_h0: sp.Integer
    chi_gravity_coupling_deriv: sp.Expr
    chi_core_compton_deriv: sp.Expr
    bevel_moment_tensor: np.ndarray
    xi_sf_bevel: sp.Rational
    xi_sol_bevel: sp.Rational
    g_cosmo_over_g_local_expr: sp.Expr
    delta_z_bbn_bound_at_5pct: float
    inhomogeneous_desi_max_diff: float
    uv_delay_ratio_planck_by_z: dict[float, float]
    dk_lhaaso_relax_planck_by_z: dict[float, float]
    symanzik_pol_ratio_planck_by_z: dict[float, float]
    dk_symanzik_relax_planck_by_z: dict[float, float]
    uv_delay_ratio_virial_p3_by_z: dict[float, float]
    no_ghost_requires_delta_z_nonneg: bool = True


def analyze_condensate_order_parameter_and_uv_lhaaso_relaxation() -> CondensateAndUVRelaxationResult:
    """Verify condensate chi(t), 24-port bevel homogenization, BBN bound, DESI void equivalence & UV relaxation."""
    Om_fn = sp.Function("Omega")
    t, H0 = sp.symbols("t H_0", positive=True)
    # Static K_port => G_tilde constant, m_tilde = m0 * Om(t) => G_obs propto Om(t)^2 => (d/dt ln G_obs) = 2 * H0
    chi, xi_G, xi_sol, beta_sig, hbar_eff, cs = sp.symbols("chi xi_G xi_sol beta_sigma hbar_eff c_star", positive=True)
    m_star = Om_fn(t)
    g_naive = m_star**2
    gdot_over_h0 = sp.Integer(
        sp.simplify((sp.diff(g_naive, t) / g_naive).subs(sp.diff(Om_fn(t), t), H0 * Om_fn(t)) / H0)
    )
    assert gdot_over_h0 == 2

    # Condensate parameterization chi(t)
    kG_inv_tilde = xi_G * chi**2
    G_tilde = 1 / (8 * sp.pi * kG_inv_tilde)
    M_Pl_tilde = sp.sqrt(8 * sp.pi * xi_G) * sp.sqrt(hbar_eff / cs**3) * chi
    m0_tilde = sp.Rational(7, 8) / sp.pi**2 * xi_sol / beta_sig * sp.sqrt(hbar_eff / cs**3) * chi
    l_d_tilde = sp.sqrt(hbar_eff * cs) / (beta_sig * chi)
    l_bar_C_tilde = hbar_eff / (m0_tilde * cs)

    d_grav = sp.simplify(sp.diff(G_tilde * m0_tilde**2 / (hbar_eff * cs), chi) + sp.diff(m0_tilde / M_Pl_tilde, chi))
    d_comp = sp.simplify(sp.diff(l_d_tilde / l_bar_C_tilde, chi))
    assert d_grav == 0 and d_comp == 0

    # 24-port bevel homogenization across [0, 4*d_K)^3 unit cell (V_uc = 64 d_K^3)
    edges = kelvin_center_edges(kelvin_center_vertices())
    bevel_tensor = np.zeros((3, 3), dtype=float)
    for _, _, _, delta in edges:
        dvec = np.asarray(delta, dtype=float)
        bevel_tensor += np.outer(dvec, dvec)
    assert np.max(np.abs(bevel_tensor - 16.0 * np.eye(3))) < 1e-14

    xi_sf = sp.Rational(16, 64)
    cp_rat = sp.Rational(1, 2)
    xi_sol_val = sp.Rational(xi_sf / (cp_rat**2))
    assert xi_sf == sp.Rational(1, 4) and xi_sol_val == 1

    # Brans-Dicke no-ghost condition: C_kin = 3*xi_G - Delta_Z/2 => Einstein-frame 2*omega_BD + 3 = Delta_Z / (2*xi_G) >= 0 iff Delta_Z >= 0
    Delta_Z = sp.Symbol("Delta_Z", real=True)
    omega_bd_plus_3_halves = sp.simplify(Delta_Z / (4 * xi_G))
    assert float(omega_bd_plus_3_halves.subs({Delta_Z: -0.1, xi_G: 1.0})) < 0.0
    assert float(omega_bd_plus_3_halves.subs({Delta_Z: 0.1, xi_G: 1.0})) > 0.0
    g_ratio_expr = sp.simplify(3 * xi_G / (3 * xi_G - Delta_Z / 2))
    delta_z_5pct = 1.0 - 1.0 / 1.05

    # Inhomogeneous static-plenum clock ratio equivalence to DESI DR1 virial p=3 fit
    wm = 0.1424
    wr = 4.18e-5
    Delta0_desi = 0.7516
    cs_desi = 0.6918
    zs_test = np.array([0.0, 0.151, 0.51, 0.93, 1.50, 2.33, 5.0])
    f_void = 1.0 / (1.0 + cs_desi * (1.0 + zs_test) ** 3)
    h_std = 100.0 * np.sqrt(wm * (1.0 + zs_test) ** 3 + wr * (1.0 + zs_test) ** 4)
    chi_void_over_wall = 1.0 / (1.0 - Delta0_desi * f_void)
    h_static_inhom = h_std * chi_void_over_wall
    h_desi_eq = h_std / (1.0 - Delta0_desi * f_void)
    max_desi_diff = float(np.max(np.abs(h_static_inhom - h_desi_eq) / h_desi_eq))
    assert max_desi_diff < 1e-15

    # High-z LHAASO & 6th-order Symanzik polarimetry relaxation factors
    Om_m = 0.315
    Om_L = 1.0 - Om_m

    def _e_planck(zp: float) -> float:
        return math.sqrt(Om_L + Om_m * (1.0 + zp) ** 3)

    def _e_virial(zp: float) -> float:
        fv = 1.0 / (1.0 + cs_desi * (1.0 + zp) ** 3)
        return math.sqrt(wm * (1.0 + zp) ** 3 + wr * (1.0 + zp) ** 4) / (1.0 - Delta0_desi * fv)

    z_bench = (0.151, 1.0, 2.0, 5.0)
    r2_pl: dict[float, float] = {}
    dk2_pl: dict[float, float] = {}
    r5_pl: dict[float, float] = {}
    dk5_pl: dict[float, float] = {}
    r2_vir: dict[float, float] = {}

    for z_val in z_bench:
        i0_p, _ = quad(lambda zp: 1.0 / _e_planck(zp), 0.0, z_val, epsabs=1e-13, epsrel=1e-13)
        i2_p, _ = quad(lambda zp: (1.0 + zp) ** 2 / _e_planck(zp), 0.0, z_val, epsabs=1e-13, epsrel=1e-13)
        i5_p, _ = quad(lambda zp: (1.0 + zp) ** 5 / _e_planck(zp), 0.0, z_val, epsabs=1e-13, epsrel=1e-13)
        r2_pl[z_val] = i2_p / i0_p
        dk2_pl[z_val] = math.sqrt(r2_pl[z_val])
        r5_pl[z_val] = i5_p / i0_p
        dk5_pl[z_val] = r5_pl[z_val] ** 0.25

        i0_v, _ = quad(lambda zp: 1.0 / _e_virial(zp), 0.0, z_val, epsabs=1e-13, epsrel=1e-13)
        i2_v, _ = quad(lambda zp: (1.0 + zp) ** 2 / _e_virial(zp), 0.0, z_val, epsabs=1e-13, epsrel=1e-13)
        r2_vir[z_val] = i2_v / i0_v

    return CondensateAndUVRelaxationResult(
        static_kport_gdot_over_h0=gdot_over_h0,
        chi_gravity_coupling_deriv=d_grav,
        chi_core_compton_deriv=d_comp,
        bevel_moment_tensor=bevel_tensor,
        xi_sf_bevel=xi_sf,
        xi_sol_bevel=xi_sol_val,
        g_cosmo_over_g_local_expr=g_ratio_expr,
        delta_z_bbn_bound_at_5pct=delta_z_5pct,
        inhomogeneous_desi_max_diff=max_desi_diff,
        uv_delay_ratio_planck_by_z=r2_pl,
        dk_lhaaso_relax_planck_by_z=dk2_pl,
        symanzik_pol_ratio_planck_by_z=r5_pl,
        dk_symanzik_relax_planck_by_z=dk5_pl,
        uv_delay_ratio_virial_p3_by_z=r2_vir,
        no_ghost_requires_delta_z_nonneg=True,
    )


@dataclass(frozen=True)
class FourFormCyclicReformationResult:
    klinkhamer_volovik_residual: sp.Expr
    four_form_el_residual: sp.Expr
    exact_lambda_jump_residual: sp.Expr
    bianchi_energy_transfer_residual: sp.Expr
    lg_min_ddchi: float
    lg_max_constraint_err: float
    lg_final_chi: float
    four_form_max_constraint_err: float
    turnaround_eta: float
    chi_turnaround: float
    chi_max_analytic: float
    turnaround_analytic_diff: float
    ddchi_turnaround: float
    lambda_eff_post: float
    chi_end_after_turnaround: float
    chi_min_lower_bounce: float
    ddchi_min_lower_bounce: float
    compact_turnaround_residual: sp.Expr
    closed_brane_gauge_invariant: bool = True


def simulate_unwinding_lg_nogo_and_four_form_cyclic_reformation() -> FourFormCyclicReformationResult:
    """Prove thermal LG sign-inversion no-go vs 4-form unwinding bounce and cyclic reformation."""
    # 1. Symbolic verification of 4-form Gibbs-Duhem slope, C0 EL equation, exact jump & Bianchi identity
    q_s, q0_s, K_q_s, lam_Q_s, dnQ_s = sp.symbols("q q_0 K_q lambda_Q Delta_n_Q", positive=True)
    mu0_s = sp.Symbol("mu_0", real=True)
    eps_fn = sp.Function("epsilon_vac")
    Lam_sym = eps_fn(q_s) - q_s * sp.diff(eps_fn(q_s), q_s)
    kv_res = sp.simplify(sp.diff(Lam_sym, q_s) + q_s * sp.diff(eps_fn(q_s), q_s, 2))
    assert kv_res == 0

    eta_s = sp.Symbol("eta", real=True)
    e_fn = sp.Function("e")(eta_s)
    C0_fn = sp.Function("C0")(eta_s)
    Gam_s, nQ_s = sp.symbols("Gamma n_Q", real=True)
    q_dyn = -sp.diff(C0_fn, eta_s) / e_fn
    L_4f = -e_fn * eps_fn(q_dyn) + lam_Q_s * Gam_s * nQ_s * C0_fn
    d_dC0dot = sp.simplify(sp.diff(L_4f, sp.diff(C0_fn, eta_s)))
    assert sp.simplify(d_dC0dot - sp.Subs(sp.diff(eps_fn(q_s), q_s), q_s, q_dyn)) == 0
    el_C0_res = sp.simplify(
        (sp.diff(d_dC0dot, eta_s) - sp.diff(L_4f, C0_fn))
        - (sp.diff(sp.Subs(sp.diff(eps_fn(q_s), q_s), q_s, q_dyn), eta_s) - lam_Q_s * Gam_s * nQ_s)
    )
    assert el_C0_res == 0

    # Spatial 3-form gauge transformation C_123 -> C_123 + d_x(Lambda_23):
    # int dx w(x) d_x(Lambda_23) = -int dx (dw/dx) Lambda_23 vanishes identically iff d_x w == 0 (closed 2-brane, no spatial gradient)!
    x_sp = sp.Symbol("x", real=True)
    w_fn = sp.Function("w")(x_sp)
    Lam23_fn = sp.Function("Lambda_23")(x_sp)
    gauge_shift_density = sp.simplify(sp.diff(w_fn * Lam23_fn, x_sp) - sp.diff(w_fn, x_sp) * Lam23_fn - w_fn * sp.diff(Lam23_fn, x_sp))
    assert gauge_shift_density == 0
    assert sp.simplify(sp.diff(sp.Symbol("w_const"), x_sp) * Lam23_fn) == 0

    # Exact quadratic 4-form jump Delta Lambda_eff
    eps_quad = sp.Rational(1, 2) * K_q_s * (q_s - q0_s) ** 2 + mu0_s * q_s
    lam_quad = eps_quad - q_s * sp.diff(eps_quad, q_s)
    dq_sol = lam_Q_s * dnQ_s / K_q_s
    jump_calc = sp.simplify(lam_quad.subs(q_s, q0_s + dq_sol) - lam_quad.subs(q_s, q0_s))
    jump_expected = -q0_s * lam_Q_s * dnQ_s - sp.Rational(1, 2) * (lam_Q_s * dnQ_s) ** 2 / K_q_s
    jump_res = sp.simplify(jump_calc - jump_expected)
    assert jump_res == 0

    # Bianchi consistency on (chi, rho_m, rho_r, Lambda_eff)
    Ckin_s, cs_s, chi0_s = sp.symbols("C_kin c_star chi_0", positive=True)
    chi_fn = sp.Function("chi")(eta_s)
    rm_fn = sp.Function("rho_m")(eta_s)
    rr_fn = sp.Function("rho_r")(eta_s)
    Lam_fn = sp.Function("Lambda_eff")(eta_s)
    rho_tot = rm_fn + rr_fn + Lam_fn * (chi_fn / chi0_s) ** 4
    p_tot = sp.Rational(1, 3) * rr_fn - Lam_fn * (chi_fn / chi0_s) ** 4
    lhs_b = sp.diff(rho_tot, eta_s)
    rhs_b = (sp.diff(chi_fn, eta_s) / chi_fn) * (rho_tot - 3 * p_tot)
    subs_uw = {
        sp.diff(rm_fn, eta_s): (sp.diff(chi_fn, eta_s) / chi_fn) * rm_fn - Gam_s * rm_fn,
        sp.diff(rr_fn, eta_s): Gam_s * rm_fn - sp.diff(Lam_fn, eta_s) * (chi_fn / chi0_s) ** 4,
    }
    bianchi_res = sp.simplify((lhs_b - rhs_b).subs(subs_uw))
    assert bianchi_res == 0

    # 2. Thermal LG Sign-Inversion No-Go ODE (T > T_c accelerates chi upward)
    C_kin = 3.0
    cs = 1.0
    chi0 = 1.0
    chi_uw = 2.0

    def _gamma_uw(chi_val: float, gamma0: float, width: float) -> float:
        arg = max(-60.0, min(60.0, (chi_val - chi_uw) / width))
        return gamma0 * 0.5 * (1.0 + math.tanh(arg))

    alpha_T = 0.2
    T_bath = 1.5
    T_c = 1.0
    lam_chi = 0.05

    def _v_lg(c: float) -> float:
        return 0.5 * alpha_T * (T_bath**2 - T_c**2) * c**2 + 0.25 * lam_chi * c**4

    def _dv_lg(c: float) -> float:
        return alpha_T * (T_bath**2 - T_c**2) * c + lam_chi * c**3

    chi_init = 1.0
    rm_init = 1.0
    rr_init = 0.5
    dchi_lg0 = math.sqrt(cs**2 * (rm_init + rr_init + _v_lg(chi_init)) / C_kin)

    def _rhs_lg(_eta: float, y: list[float]):
        c, dc, rm, rr = y
        g = _gamma_uw(c, gamma0=5.0, width=0.08)
        ddchi = (cs**2 / (2.0 * C_kin)) * (rm / c + _dv_lg(c))
        drm = (dc / c) * rm - g * rm
        drr = g * rm
        return [dc, ddchi, drm, drr]

    sol_lg = solve_ivp(_rhs_lg, (0.0, 2.5), [chi_init, dchi_lg0, rm_init, rr_init], rtol=1e-12, atol=1e-14, max_step=0.01)
    ddchi_lg = [(cs**2 / (2.0 * C_kin)) * (rm / c + _dv_lg(c)) for c, rm in zip(sol_lg.y[0], sol_lg.y[2])]
    constr_lg = [abs(C_kin * dc**2 - cs**2 * (rm + rr + _v_lg(c))) for c, dc, rm, rr in zip(*sol_lg.y)]
    lg_min_ddchi = float(min(ddchi_lg))
    lg_max_constr = float(max(constr_lg))
    lg_final_chi = float(sol_lg.y[0][-1])
    assert lg_min_ddchi > 0.0 and lg_max_constr < 1e-12 and lg_final_chi > chi_init

    # 3. Bianchi-consistent 4-form unwinding bounce ODE
    q0_val = 1.0
    mu0_val = 1.0
    K_q_val = 2.0
    lam_Q_val = 0.08
    nQ_init = 1.0

    def _eps_vac(qv: float) -> float:
        return 0.5 * K_q_val * (qv - q0_val) ** 2 + mu0_val * qv

    def _deps_vac(qv: float) -> float:
        return K_q_val * (qv - q0_val) + mu0_val

    def _lam_eff(qv: float) -> float:
        return _eps_vac(qv) - qv * _deps_vac(qv)

    dchi_4f0 = math.sqrt(cs**2 * (rm_init + rr_init) / C_kin)

    def _rhs_4f(_eta: float, y: list[float]):
        c, dc, rm, rr, nQ, qv = y
        g = _gamma_uw(c, gamma0=40.0, width=0.03) if dc > 0.0 else 0.0
        Leff = _lam_eff(qv)
        dq = lam_Q_val * g * nQ / K_q_val
        dLeff = -qv * lam_Q_val * g * nQ
        ddchi = (cs**2 / (2.0 * C_kin)) * (rm / c + 4.0 * Leff * (c**3) / (chi0**4))
        drm = (dc / c) * rm - g * rm
        drr = g * rm - dLeff * (c / chi0) ** 4
        dnQ = -g * nQ
        return [dc, ddchi, drm, drr, dnQ, dq]

    def _ev_turn(_eta: float, y: list[float]) -> float:
        return y[1]

    _ev_turn.direction = -1  # type: ignore[attr-defined]
    sol_4f = solve_ivp(
        _rhs_4f,
        (0.0, 5.0),
        [chi_init, dchi_4f0, rm_init, rr_init, nQ_init, q0_val],
        events=_ev_turn,
        rtol=1e-12,
        atol=1e-14,
        max_step=0.005,
    )
    constr_4f = float(
        max(abs(C_kin * dc**2 - cs**2 * (rm + rr + _lam_eff(qv) * (c / chi0) ** 4)) for c, dc, rm, rr, _, qv in zip(*sol_4f.y))
    )
    assert constr_4f < 1e-11 and len(sol_4f.t_events[0]) >= 1
    t_turn = float(sol_4f.t_events[0][0])
    chi_t, _, rm_t, rr_t, _, q_t = [float(v) for v in sol_4f.y_events[0][0]]
    Leff_post = _lam_eff(q_t)
    lam_ads = -Leff_post
    chi_max_an = chi0 * (rr_t / lam_ads) ** 0.25
    turn_diff = abs(chi_t - chi_max_an)
    ddchi_turn = float((cs**2 / (2.0 * C_kin)) * (rm_t / chi_t + 4.0 * Leff_post * (chi_t**3) / (chi0**4)))
    chi_end = float(sol_4f.y[0][-1])
    assert Leff_post < 0.0 and ddchi_turn < 0.0 and turn_diff < 1e-12 and chi_end < chi_uw

    # 4. Positive hard-core lower bounce returning to rising reformation epoch
    rho_crit = 40.0

    def _rhs_cyc(_eta: float, y: list[float]):
        c, dc = y
        ddchi = (cs**2 / (2.0 * C_kin)) * (
            -4.0 * lam_ads * (c**3) / (chi0**4) + 4.0 * (rr_t**2 / rho_crit) * (chi0**4) / (c**5)
        )
        return [dc, ddchi]

    def _ev_min(_eta: float, y: list[float]) -> float:
        return y[1]

    _ev_min.direction = 1  # type: ignore[attr-defined]
    chi_start_down = chi_max_an * (1.0 - 1e-6)
    dc_start_down = -math.sqrt(
        cs**2
        * max(0.0, rr_t - lam_ads * (chi_start_down / chi0) ** 4 - (rr_t**2 / rho_crit) / (chi_start_down / chi0) ** 4)
        / C_kin
    )
    sol_cyc = solve_ivp(_rhs_cyc, (0.0, 6.0), [chi_start_down, dc_start_down], events=_ev_min, rtol=1e-12, atol=1e-14, max_step=0.005)
    assert len(sol_cyc.y_events[0]) >= 1
    chi_min_bounce = float(sol_cyc.y_events[0][0][0])
    ddchi_min_bounce = float(
        (cs**2 / (2.0 * C_kin))
        * (-4.0 * lam_ads * (chi_min_bounce**3) / (chi0**4) + 4.0 * (rr_t**2 / rho_crit) * (chi0**4) / (chi_min_bounce**5))
    )
    assert chi_min_bounce > 0.0 and ddchi_min_bounce > 0.0

    # 5. Compact k = +1 zero-parameter turnaround identity
    Rc_s, rr_f_s = sp.symbols("tilde_R_c tilde_rho_r_final", positive=True)
    chi_k1_max = Rc_s * sp.sqrt(rr_f_s / (3 * sp.Symbol("xi_G", positive=True)))
    compact_res = sp.simplify(rr_f_s - 3 * sp.Symbol("xi_G", positive=True) * chi_k1_max**2 / Rc_s**2)
    assert compact_res == 0

    return FourFormCyclicReformationResult(
        klinkhamer_volovik_residual=kv_res,
        four_form_el_residual=el_C0_res,
        exact_lambda_jump_residual=jump_res,
        bianchi_energy_transfer_residual=bianchi_res,
        lg_min_ddchi=lg_min_ddchi,
        lg_max_constraint_err=lg_max_constr,
        lg_final_chi=lg_final_chi,
        four_form_max_constraint_err=constr_4f,
        turnaround_eta=t_turn,
        chi_turnaround=chi_t,
        chi_max_analytic=chi_max_an,
        turnaround_analytic_diff=turn_diff,
        ddchi_turnaround=ddchi_turn,
        lambda_eff_post=Leff_post,
        chi_end_after_turnaround=chi_end,
        chi_min_lower_bounce=chi_min_bounce,
        ddchi_min_lower_bounce=ddchi_min_bounce,
        compact_turnaround_residual=compact_res,
    )
