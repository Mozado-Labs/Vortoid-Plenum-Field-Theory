"""Pillar 16: Semiclassical quantum bridge -- de Broglie matter waves & SU(2) spin-1/2 quantization."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class DeBroglieKinematicsResult:
    omega_expr: sp.Expr
    k_expr: sp.Expr
    klein_gordon_residual: sp.Expr
    covariant_wave_residual: sp.Expr
    de_broglie_wavelength: sp.Expr
    group_velocity: sp.Expr
    phase_times_group_velocity: sp.Expr
    v_over_c_grid: np.ndarray
    omega_over_omega0: np.ndarray
    k_over_k_compton: np.ndarray
    lambda_db_over_lambda_c: np.ndarray
    v_group_over_c: np.ndarray
    wep_kg_mass_invariance_residual: sp.Expr = sp.Integer(0)


def prove_de_broglie_and_klein_gordon_soliton_kinematics() -> DeBroglieKinematicsResult:
    """Prove exact de Broglie wavelength, WEP-invariant Klein-Gordon dispersion, and v_g = v on g_op."""
    t, x, v = sp.symbols("t x v", real=True)
    alpha0, beta0 = sp.symbols("alpha_0 beta_0", real=True)
    c_star, m0, hbar_eff = sp.symbols("c_star m_0 hbar_eff", positive=True)

    c_op = c_star * sp.exp(beta0)
    gamma_op = 1 / sp.sqrt(1 - v**2 / c_op**2)
    # Proper rest-frame time tau_prop = e^{alpha_0 + beta_0} gamma_op (t - v x / c_op^2)
    # with proper Compton frequency Omega_0 = m_0 c_*^2 / hbar_eff and redshifted coordinate frequency
    # omega_0 = e^{alpha_0 + beta_0} Omega_0 = (m_0 c_*^2 / hbar_eff) e^{alpha_0 + beta_0}.
    Omega0 = m0 * c_star**2 / hbar_eff
    omega0 = sp.exp(alpha0 + beta0) * Omega0
    tau_prop = sp.exp(alpha0 + beta0) * gamma_op * (t - v * x / c_op**2)

    # Rest-frame clock oscillation boosted along +x
    psi_clk = sp.exp(-sp.I * Omega0 * tau_prop)

    omega_obs = sp.simplify(sp.I * sp.diff(psi_clk, t) / psi_clk)
    k_obs = sp.simplify(-sp.I * sp.diff(psi_clk, x) / psi_clk)
    assert sp.simplify(omega_obs - gamma_op * omega0) == 0
    assert sp.simplify(k_obs - gamma_op * omega0 * v / c_op**2) == 0

    kg_res = sp.simplify(omega_obs**2 - c_op**2 * k_obs**2 - omega0**2)
    assert kg_res == 0

    # Exact WEP-invariant covariant Klein-Gordon identity:
    # e^{-2 alpha_0} omega_0^2 / c_op^2 === m_0^2 c_*^2 / hbar_eff^2 (independent of alpha_0, beta_0!)
    wep_kg_res = sp.simplify(sp.exp(-2 * alpha0) * (omega0**2 / c_op**2) - (m0**2 * c_star**2 / hbar_eff**2))
    assert wep_kg_res == 0
    g_inv_tt = -sp.exp(-2 * alpha0) / c_op**2
    g_inv_xx = sp.exp(-2 * alpha0)
    box_psi = g_inv_tt * sp.diff(psi_clk, t, 2) + g_inv_xx * sp.diff(psi_clk, x, 2)
    cov_wave_res = sp.simplify((box_psi - (m0**2 * c_star**2 / hbar_eff**2) * psi_clk) / psi_clk)
    assert cov_wave_res == 0

    # Covariant canonical spatial momentum p_x = m_0 g_xx dx/dtau_prop = gamma_op m_0 e^{alpha_0 - beta_0} v = hbar_eff k
    p_cov_x = sp.simplify(m0 * sp.exp(2 * alpha0) * (gamma_op * v / sp.exp(alpha0 + beta0)))
    lambda_db = sp.simplify(2 * sp.pi / k_obs)
    lambda_from_p = sp.simplify(2 * sp.pi * hbar_eff / p_cov_x)
    assert sp.simplify(lambda_db - lambda_from_p) == 0

    # Group velocity v_g = d(omega)/dk from dispersion omega(k) = sqrt(omega_0^2 + c_op^2 * k^2)
    k_sym = sp.Symbol("k_sym", positive=True)
    omega_disp = sp.sqrt(omega0**2 + c_op**2 * k_sym**2)
    vg_k = sp.diff(omega_disp, k_sym)
    vg_sub = sp.simplify(vg_k.subs(k_sym, sp.Abs(k_obs)))
    # For v > 0 assumed symbolically:
    vp_pos = sp.Symbol("vp", positive=True)
    gamma_p = 1 / sp.sqrt(1 - vp_pos**2 / c_op**2)
    vg_exact = sp.simplify(
        vg_k.subs(k_sym, gamma_p * omega0 * vp_pos / c_op**2).subs(omega0**2 + vp_pos**2 * gamma_p**2 * omega0**2 / c_op**2, gamma_p**2 * omega0**2)
    )
    # Direct algebraic check: c_op^2 * k_obs / omega_obs == v unconditionally!
    vg_direct = sp.simplify(c_op**2 * k_obs / omega_obs)
    vp_phase = sp.simplify(omega_obs / k_obs)
    vp_vg = sp.simplify(vp_phase * vg_direct)
    assert sp.simplify(vg_direct - v) == 0
    assert sp.simplify(vp_vg - c_op**2) == 0

    v_grid = np.linspace(0.05, 0.96, 120)
    gamma_g = 1.0 / np.sqrt(1.0 - v_grid**2)
    k_comp = gamma_g * v_grid
    return DeBroglieKinematicsResult(
        omega_expr=omega_obs,
        k_expr=k_obs,
        klein_gordon_residual=kg_res,
        covariant_wave_residual=cov_wave_res,
        de_broglie_wavelength=lambda_db,
        group_velocity=vg_direct,
        phase_times_group_velocity=vp_vg,
        v_over_c_grid=v_grid,
        omega_over_omega0=gamma_g,
        k_over_k_compton=k_comp,
        lambda_db_over_lambda_c=2.0 * math.pi / k_comp,
        v_group_over_c=k_comp / gamma_g,
        wep_kg_mass_invariance_residual=wep_kg_res,
    )


@dataclass(frozen=True)
class CollectiveCoordinateSpinResult:
    su2_kinetic_trace_residual: sp.Expr
    s2_angular_average_coeff: sp.Rational
    ground_spin_J: sp.Rational
    ground_multiplicity: int
    allowed_fermion_spins: tuple[sp.Rational, ...]
    excluded_integer_spins: tuple[sp.Integer, ...]
    ground_rotational_shift_coeff: sp.Rational
    first_excitation_gap_coeff: sp.Rational
    second_over_first_gap_ratio: sp.Rational
    dipole_z_expectation_plus_half: sp.Expr
    j_values_numeric: np.ndarray
    casimir_energies_norm: np.ndarray
    is_allowed_fermion: np.ndarray


def prove_su2_collective_coordinate_spin_quantization() -> CollectiveCoordinateSpinResult:
    """Derive Adkins-Nappi-Witten SU(2) collective rotor Hamiltonian and J=1/2 selection."""
    x, y, z, r, f_sym = sp.symbols("x y z r f_sym", real=True)
    O1, O2, O3 = sp.symbols("Omega_1 Omega_2 Omega_3", real=True)
    th, ph = sp.symbols("theta phi", real=True)

    I2 = sp.eye(2)
    s1 = sp.Matrix([[0, 1], [1, 0]])
    s2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    s3 = sp.Matrix([[1, 0], [0, -1]])

    # Body angular velocity generator W = (i/2) * (Omega . sigma)
    W = sp.I * sp.Rational(1, 2) * (O1 * s1 + O2 * s2 + O3 * s3)
    Sigma0 = sp.cos(f_sym) * I2 + sp.I * sp.sin(f_sym) * (x * s1 + y * s2 + z * s3) / r

    # In body frame, d_t Sigma = U * [W, Sigma_0] * U^dagger => 1/2 tr(d_t Sigma d_t Sigma^dagger) = -1/2 tr([W, Sigma0]^2)
    comm = W * Sigma0 - Sigma0 * W
    trace_kin = sp.simplify(sp.Rational(1, 2) * sp.trace(comm * comm.H))
    r_vec = sp.Matrix([x, y, z]) / r
    O_vec = sp.Matrix([O1, O2, O3])
    cross_sq = (O_vec.cross(r_vec)).dot(O_vec.cross(r_vec))
    expected_kin = sp.sin(f_sym) ** 2 * cross_sq
    trace_res = sp.simplify(trace_kin - expected_kin)
    assert trace_res == 0

    # Spherical S^2 average of |(O x r_hat)|^2
    r_hat = sp.Matrix([sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)])
    ang_sq = (O_vec.cross(r_hat)).dot(O_vec.cross(r_hat))
    ang_avg = sp.simplify(
        sp.integrate(sp.integrate(ang_sq * sp.sin(th), (ph, 0, 2 * sp.pi)), (th, 0, sp.pi)) / (4 * sp.pi)
    )
    o_sq = O1**2 + O2**2 + O3**2
    avg_coeff = sp.Rational(sp.simplify(ang_avg / o_sq))
    assert avg_coeff == sp.Rational(2, 3)

    # Quantized SU(2) Casimir eigenvalues E_J - E_0 = hbar^2 / (2 Lambda_rot) * J*(J+1)
    # Coefficients here are J*(J+1)/2 (units of hbar_eff^2 / Lambda_rot)
    all_spins = [sp.Rational(k, 2) for k in range(6)]
    allowed = tuple(J for J in all_spins if ((-1) ** (2 * J)) == -1)
    excluded = tuple(sp.Integer(J) for J in all_spins if ((-1) ** (2 * J)) == 1)
    assert allowed == (sp.Rational(1, 2), sp.Rational(3, 2), sp.Rational(5, 2))
    assert excluded == (sp.Integer(0), sp.Integer(1), sp.Integer(2))

    ground_J = allowed[0]
    ground_mult = int(2 * ground_J + 1)
    e_half = sp.Rational(ground_J * (ground_J + 1), 2)  # 3/8
    e_3half = sp.Rational(allowed[1] * (allowed[1] + 1), 2)  # 15/8
    e_5half = sp.Rational(allowed[2] * (allowed[2] + 1), 2)  # 35/8
    first_gap = e_3half - e_half  # 3/2
    gap_ratio = sp.Rational(e_5half - e_half, first_gap)  # (32/8)/(12/8) = 8/3
    assert e_half == sp.Rational(3, 8)
    assert first_gap == sp.Rational(3, 2)
    assert gap_ratio == sp.Rational(8, 3)

    hbar_eff, gamma_mag = sp.symbols("hbar_eff gamma_mag", positive=True)
    dipole_plus_half = sp.Rational(1, 2) * hbar_eff * gamma_mag

    j_num = np.array([float(J) for J in all_spins], dtype=float)
    e_num = 0.5 * j_num * (j_num + 1.0)
    mask_fermion = np.array([((-1) ** int(round(2 * j))) == -1 for j in j_num], dtype=bool)

    return CollectiveCoordinateSpinResult(
        su2_kinetic_trace_residual=trace_res,
        s2_angular_average_coeff=avg_coeff,
        ground_spin_J=ground_J,
        ground_multiplicity=ground_mult,
        allowed_fermion_spins=allowed,
        excluded_integer_spins=excluded,
        ground_rotational_shift_coeff=e_half,
        first_excitation_gap_coeff=first_gap,
        second_over_first_gap_ratio=gap_ratio,
        dipole_z_expectation_plus_half=dipole_plus_half,
        j_values_numeric=j_num,
        casimir_energies_norm=e_num,
        is_allowed_fermion=mask_fermion,
    )
