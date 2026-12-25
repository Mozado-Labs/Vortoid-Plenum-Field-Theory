"""Pillar 17: Cosmological FRW closure, vacuum neutrality, stiff dilution & BAO/chronometer test."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class FRWCosmologyTheoremResult:
    static_tegr_action_sign_ratio: sp.Integer
    frw_tegr_lagrangian: sp.Expr
    frw_i1: sp.Expr
    frw_i2: sp.Expr
    frw_i3: sp.Expr
    friedmann_constraint_residual: sp.Expr
    friedmann_acceleration_residual: sp.Expr
    relaxed_vacuum_rho: sp.Integer
    relaxed_vacuum_p: sp.Integer
    stiff_rho_scaling_exponent: sp.Integer
    stiff_eos_w: sp.Integer


def prove_frw_tegr_friedmann_and_vacuum_neutrality() -> FRWCosmologyTheoremResult:
    """Prove universal (1,2,-4) TEGR -> exact FRW Friedmann eqs, rho_vac=0, and a^-6 stiff dilution."""
    t, r, kG, cs = sp.symbols("t r kappa_G c_star", positive=True)
    eta = sp.diag(-1, 1, 1, 1)

    # 1. Verify universal 4D Lagrangian L_TEGR = -det(e)/(2*kappa_G) * T_TEGR matches static L_tilde identically
    N_r = sp.Function("N_r")(r)
    P_r = sp.Function("P_r")(r)
    e_s = sp.diag(N_r, P_r, P_r, P_r)
    g_inv_s = sp.diag(-1 / N_r**2, 1 / P_r**2, 1 / P_r**2, 1 / P_r**2)

    def de_s(mu: int, B: int, nu: int) -> sp.Expr:
        return sp.diff(e_s[B, nu], r) if mu == 3 else sp.Integer(0)

    Tdn_s = [
        [
            [sum(eta[A, B] * e_s[A, l] * (de_s(mu, B, nu) - de_s(nu, B, mu)) for A in range(4) for B in range(4)) for nu in range(4)]
            for mu in range(4)
        ]
        for l in range(4)
    ]
    I1_s = sum(g_inv_s[l, l] * g_inv_s[m, m] * g_inv_s[n, n] * Tdn_s[l][m][n] ** 2 for l in range(4) for m in range(4) for n in range(4))
    I2_s = sum(
        g_inv_s[l, l] * g_inv_s[m, m] * g_inv_s[n, n] * Tdn_s[l][m][n] * Tdn_s[m][l][n]
        for l in range(4)
        for m in range(4)
        for n in range(4)
    )
    v_s = [sum(g_inv_s[m, m] * Tdn_s[m][m][n] for m in range(4)) for n in range(4)]
    I3_s = sum(g_inv_s[n, n] * v_s[n] ** 2 for n in range(4))
    T_tegr_s = sp.simplify(sp.Rational(1, 4) * I1_s + sp.Rational(1, 2) * I2_s - I3_s)
    L_stat_4d = sp.simplify(-r**2 * e_s.det() / (2 * kG) * T_tegr_s)
    L_stat_uca = r**2 / (kG * P_r) * (N_r * sp.diff(P_r, r) ** 2 + 2 * P_r * sp.diff(N_r, r) * sp.diff(P_r, r))
    sign_ratio = sp.Integer(sp.simplify(L_stat_4d / L_stat_uca))
    assert sign_ratio == 1

    # 2. Spatially flat FRW coframe e^0_0 = c_* N(t), e^a_i = a(t) delta^a_i in the SAME 4D action
    N_t = sp.Function("N")(t)
    a_t = sp.Function("a")(t)
    e_f = sp.diag(cs * N_t, a_t, a_t, a_t)
    g_inv_f = sp.diag(-1 / (cs**2 * N_t**2), 1 / a_t**2, 1 / a_t**2, 1 / a_t**2)

    def de_f(mu: int, B: int, nu: int) -> sp.Expr:
        return sp.diff(e_f[B, nu], t) if mu == 0 else sp.Integer(0)

    Tdn_f = [
        [
            [sum(eta[A, B] * e_f[A, l] * (de_f(mu, B, nu) - de_f(nu, B, mu)) for A in range(4) for B in range(4)) for nu in range(4)]
            for mu in range(4)
        ]
        for l in range(4)
    ]
    I1_f = sp.simplify(
        sum(g_inv_f[l, l] * g_inv_f[m, m] * g_inv_f[n, n] * Tdn_f[l][m][n] ** 2 for l in range(4) for m in range(4) for n in range(4))
    )
    I2_f = sp.simplify(
        sum(
            g_inv_f[l, l] * g_inv_f[m, m] * g_inv_f[n, n] * Tdn_f[l][m][n] * Tdn_f[m][l][n]
            for l in range(4)
            for m in range(4)
            for n in range(4)
        )
    )
    v_f = [sp.simplify(sum(g_inv_f[m, m] * Tdn_f[m][m][n] for m in range(4))) for n in range(4)]
    I3_f = sp.simplify(sum(g_inv_f[n, n] * v_f[n] ** 2 for n in range(4)))
    T_tegr_f = sp.simplify(sp.Rational(1, 4) * I1_f + sp.Rational(1, 2) * I2_f - I3_f)

    L_tegr_frw = sp.simplify(-e_f.det() / (2 * kG) * T_tegr_f)
    adot = sp.diff(a_t, t)
    addot = sp.diff(a_t, t, 2)
    assert sp.simplify(L_tegr_frw + 3 * a_t * adot**2 / (cs * kG * N_t)) == 0

    # 3. Exact Friedmann equations from lapse variation & scale-factor Euler-Lagrange equation
    rho_fn = sp.Function("rho")(a_t)
    p_fn = sp.Function("p")(a_t)
    L_tot = L_tegr_frw - cs * N_t * (a_t**3) * rho_fn

    gauge_N1 = {sp.diff(N_t, t): 0, N_t: 1}
    el_N = sp.simplify((sp.diff(L_tot, N_t).subs(gauge_N1)) * cs * kG / (a_t**3))
    expected_friedmann1 = 3 * (adot / a_t) ** 2 - cs**2 * kG * rho_fn
    res_f1 = sp.simplify(el_N - expected_friedmann1)
    assert res_f1 == 0

    el_a_raw = (sp.diff(sp.diff(L_tot, adot), t) - sp.diff(L_tot, a_t)).subs(sp.Derivative(rho_fn, a_t), -3 * (rho_fn + p_fn) / a_t)
    el_a = sp.simplify(el_a_raw.subs(gauge_N1) * (-cs * kG / (3 * a_t**2)))
    expected_friedmann2 = 2 * (addot / a_t - (adot / a_t) ** 2) + 3 * (adot / a_t) ** 2 + cs**2 * kG * p_fn
    res_f2 = sp.simplify(el_a - expected_friedmann2)
    assert res_f2 == 0

    # 4. Zero-enthalpy SDiff(R^3) fluid + homogeneous phase psi(t)
    K_n, f_sf, n_op, P_psi = sp.symbols("K_n f_sf n_op P_psi", positive=True)
    psi_t = sp.Function("psi")(t)
    psi_dot = sp.diff(psi_t, t)
    L_fluid_frw = -cs * N_t * (a_t**3) * (
        sp.Rational(1, 2) * K_n * (n_op - 1) ** 2 - sp.Rational(1, 2) * (f_sf**2) * (psi_dot**2) / (cs**2 * N_t**2)
    )
    # Energy density rho_fl = -(N/det(e) * dL/dN)? Wait: T^0_0 / Hamiltonian H = psi_dot * dL/d(psi_dot) - L
    rho_fl = sp.simplify((psi_dot * sp.diff(L_fluid_frw, psi_dot) - L_fluid_frw) / (cs * N_t * a_t**3))
    # Pressure from isotropic spatial variation p_fl = L_fluid_frw / (cs * N * a^3)
    p_fl = sp.simplify(L_fluid_frw / (cs * N_t * a_t**3))
    vac_rho = sp.Integer(rho_fl.subs({n_op: 1, psi_dot: 0}))
    vac_p = sp.Integer(p_fl.subs({n_op: 1, psi_dot: 0}))
    assert vac_rho == 0 and vac_p == 0

    # Conserved conjugate momentum of homogeneous phase psi(t): d/dt(a^3 * f_sf^2 * psi_dot / (cs*N)) = 0
    pi_psi = sp.diff(L_fluid_frw, psi_dot)
    psi_dot_sol = sp.solve(pi_psi - P_psi * cs, psi_dot)[0]
    rho_stiff = sp.simplify(rho_fl.subs({n_op: 1, psi_dot: psi_dot_sol, N_t: 1}))
    p_stiff = sp.simplify(p_fl.subs({n_op: 1, psi_dot: psi_dot_sol, N_t: 1}))
    stiff_exp = sp.Integer(sp.simplify(sp.diff(sp.log(rho_stiff), a_t) * a_t))
    w_stiff = sp.Integer(sp.simplify(p_stiff / rho_stiff))
    assert stiff_exp == -6
    assert w_stiff == 1

    return FRWCosmologyTheoremResult(
        static_tegr_action_sign_ratio=sign_ratio,
        frw_tegr_lagrangian=L_tegr_frw,
        frw_i1=I1_f,
        frw_i2=I2_f,
        frw_i3=I3_f,
        friedmann_constraint_residual=res_f1,
        friedmann_acceleration_residual=res_f2,
        relaxed_vacuum_rho=vac_rho,
        relaxed_vacuum_p=vac_p,
        stiff_rho_scaling_exponent=stiff_exp,
        stiff_eos_w=w_stiff,
    )


@dataclass(frozen=True)
class HubbleDataPoint:
    z: float
    h_obs: float
    h_err: float
    h_pred: float
    pull_sigma: float
    source: str


@dataclass(frozen=True)
class FRWObservationalTestResult:
    H0_km_s_Mpc: float
    Omega_m0: float
    Omega_r0: float
    Omega_Lambda: float
    data_points: tuple[HubbleDataPoint, ...]
    chi2_total: float
    reduced_chi2: float
    bbn_omega_psi0_upper_bound: float
    z_grid: np.ndarray
    H_vpft_grid: np.ndarray
    a_grid: np.ndarray
    omega_matter_norm: np.ndarray
    omega_rad_norm: np.ndarray
    omega_stiff_norm: np.ndarray


def evaluate_frw_expansion_against_cosmic_chronometers_and_bao() -> FRWObservationalTestResult:
    """Test VPFT flat FRW H(z) against published BOSS/eBOSS BAO and cosmic-chronometer data."""
    # Planck 2018 baseline cosmological parameters (A&A 641, A6, 2020)
    H0 = 67.4
    Omega_m0 = 0.315
    Omega_r0 = 9.21e-5
    Omega_L = 1.0 - Omega_m0 - Omega_r0

    def H_model(z: float, omega_psi0: float = 0.0) -> float:
        zp1 = 1.0 + z
        return H0 * math.sqrt(Omega_L + Omega_m0 * (zp1**3) + Omega_r0 * (zp1**4) + omega_psi0 * (zp1**6))

    # Published H(z) dataset [km s^-1 Mpc^-1]
    # eBOSS DR16 Ly-alpha D_H(2.334)/r_d = 8.99 +/- 0.19 => H = c / (147.09 * 8.99) = 226.71 +/- 4.79
    c_km_s = 299792.458
    r_d_planck = 147.09
    dh_rd = 8.99
    dh_rd_err = 0.19
    h_eboss = c_km_s / (r_d_planck * dh_rd)
    h_eboss_err = h_eboss * (dh_rd_err / dh_rd)

    raw_data = (
        (0.070, 69.0, 19.6, "Zhang et al. 2014 (CC)"),
        (0.380, 81.5, 1.9, "Alam et al. 2017 BOSS DR12 BAO"),
        (0.4004, 77.0, 10.2, "Moresco et al. 2016 (CC)"),
        (0.4783, 80.9, 9.0, "Moresco et al. 2016 (CC)"),
        (0.510, 90.4, 1.9, "Alam et al. 2017 BOSS DR12 BAO"),
        (0.610, 97.3, 2.1, "Alam et al. 2017 BOSS DR12 BAO"),
        (1.363, 160.0, 33.6, "Moresco 2015 (CC)"),
        (2.334, h_eboss, h_eboss_err, "du Mas des Bourboux 2020 eBOSS Lya"),
    )

    points: list[HubbleDataPoint] = []
    chi2 = 0.0
    for z, h_obs, h_err, src in raw_data:
        h_pred = H_model(z)
        pull = (h_obs - h_pred) / h_err
        chi2 += pull**2
        points.append(HubbleDataPoint(z=z, h_obs=h_obs, h_err=h_err, h_pred=h_pred, pull_sigma=pull, source=src))

    reduced_chi2 = chi2 / len(points)

    # BBN bound on stiff plenum kinetic fraction: at z_BBN = 4e8, Delta N_eff <= 0.3 restricts
    # rho_psi(z_BBN) / rho_rad(z_BBN) = (Omega_psi0 / Omega_r0) * (1 + z_BBN)^2 <= Delta N_eff * 7/8*(4/11)^(4/3) / 1.681
    z_bbn = 4.0e8
    delta_neff_max = 0.3
    rad_frac_bound = delta_neff_max * 0.2271 / 1.6813
    omega_psi0_max = Omega_r0 * rad_frac_bound / ((1.0 + z_bbn) ** 2)

    z_arr = np.linspace(0.0, 2.6, 200)
    H_arr = np.array([H_model(float(z)) for z in z_arr], dtype=float)

    a_arr = np.geomspace(1e-4, 1.0, 200)
    om_m = Omega_m0 * (a_arr**-3)
    om_r = Omega_r0 * (a_arr**-4)
    om_stiff = 1e-12 * (a_arr**-6)  # Illustrative primordial stiff seed Omega_psi0 = 1e-12 diluting below rad & matter

    return FRWObservationalTestResult(
        H0_km_s_Mpc=H0,
        Omega_m0=Omega_m0,
        Omega_r0=Omega_r0,
        Omega_Lambda=Omega_L,
        data_points=tuple(points),
        chi2_total=chi2,
        reduced_chi2=reduced_chi2,
        bbn_omega_psi0_upper_bound=omega_psi0_max,
        z_grid=z_arr,
        H_vpft_grid=H_arr,
        a_grid=a_arr,
        omega_matter_norm=om_m,
        omega_rad_norm=om_r,
        omega_stiff_norm=om_stiff,
    )


@dataclass(frozen=True)
class SelfBoundCellularCirculationResult:
    pressure_formula_residual: int
    bulk_modulus_closed_form_residual: int
    samples_checked: int
    all_unique_positive_cubic_root: bool
    max_lambda_eff_err: float
    max_k_bulk_formula_err: float
    min_k_bulk_value: float


def verify_self_bound_cellular_circulation_gibbs_duhem() -> SelfBoundCellularCirculationResult:
    """Verify the self-bound q-dependent cellular circulation EOS rho_circ(q) = alpha_circ * q^(2/3) (R2)."""
    q, q_star, K_q, mu0, e_uv, alpha_c = sp.symbols("q q_star K_q mu0 e_uv alpha_c", positive=True)
    eps_tot = e_uv + q_star * mu0 + mu0 * (q - q_star) + sp.Rational(1, 2) * K_q * (q - q_star) ** 2 + alpha_c * q ** sp.Rational(2, 3)
    p_grav = sp.simplify(q * sp.diff(eps_tot, q) - eps_tot)
    p_expected = sp.Rational(1, 2) * K_q * (q**2 - q_star**2) - e_uv - sp.Rational(1, 3) * alpha_c * q ** sp.Rational(2, 3)
    p_res = 0 if sp.simplify(p_grav - p_expected) == 0 else 1

    k_bulk = sp.expand(q**2 * sp.diff(eps_tot, q, 2))
    # On equilibrium p_grav(q_eq) = 0 => K_bulk(q_eq) = K_bulk - 2*p_grav = K_q*q_*^2 + 2*e_uv + (4/9)*alpha_c*q^(2/3)
    k_bulk_expected = K_q * q_star**2 + 2 * e_uv + sp.Rational(4, 9) * alpha_c * q ** sp.Rational(2, 3)
    kb_res = 0 if sp.simplify((k_bulk - 2 * p_grav) - k_bulk_expected) == 0 else 1

    rng = np.random.default_rng(20261130)
    n_samples = 25
    all_unique = True
    max_lam_err = 0.0
    max_kb_err = 0.0
    min_kb = float("inf")
    for _ in range(n_samples):
        kq_v = float(rng.uniform(0.2, 5.0))
        qs_v = float(rng.uniform(0.3, 4.0))
        eu_v = float(rng.uniform(0.05, 6.0))
        ac_v = float(rng.uniform(0.0, 5.0))
        # Depressed cubic in x = q^(2/3) > 0: x^3 - (2*alpha_c / (3*K_q))*x - (q_*^2 + 2*e_uv / K_q) = 0
        c1 = (2.0 * ac_v) / (3.0 * kq_v)
        c0 = qs_v**2 + 2.0 * eu_v / kq_v
        roots = np.roots([1.0, 0.0, -c1, -c0])
        pos_real = [float(np.real(r)) for r in roots if abs(np.imag(r)) < 1e-11 and np.real(r) > 0.0]
        if len(pos_real) != 1:
            all_unique = False
            continue
        x_eq = pos_real[0]
        # One Newton polish step to eliminate companion-matrix eigensolver rounding
        x_eq -= (x_eq**3 - c1 * x_eq - c0) / (3.0 * x_eq**2 - c1)
        q_eq = x_eq**1.5
        lam_eff = eu_v - 0.5 * kq_v * (q_eq**2 - qs_v**2) + (1.0 / 3.0) * ac_v * (q_eq ** (2.0 / 3.0))
        k_num = kq_v * (q_eq**2) - (2.0 / 9.0) * ac_v * (q_eq ** (2.0 / 3.0))
        k_exp = kq_v * (qs_v**2) + 2.0 * eu_v + (4.0 / 9.0) * ac_v * (q_eq ** (2.0 / 3.0))
        max_lam_err = max(max_lam_err, abs(lam_eff))
        max_kb_err = max(max_kb_err, abs(k_num - k_exp))
        min_kb = min(min_kb, k_num)

    return SelfBoundCellularCirculationResult(
        pressure_formula_residual=p_res,
        bulk_modulus_closed_form_residual=kb_res,
        samples_checked=n_samples,
        all_unique_positive_cubic_root=all_unique,
        max_lambda_eff_err=max_lam_err,
        max_k_bulk_formula_err=max_kb_err,
        min_k_bulk_value=min_kb,
    )
