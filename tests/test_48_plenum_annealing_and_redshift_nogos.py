"""Tests for Pillar 48: Cosmological Plenum Annealing (Tweaks B & C) and Static-Lattice Shrinking-Soliton No-Gos (#15-#19)."""

from __future__ import annotations

import sympy as sp

from pft5.plenum_annealing_and_redshift_nogos import (
    verify_static_annealing_and_shrinking_soliton_nogos,
    verify_tweak_b_starobinsky_crystallization_and_reheating,
    verify_tweak_c_voigt_reuss_cmb_damping_and_thorium_clock,
    verify_universal_coframe_annealing_and_cassini_decoupling,
)


def test_universal_coframe_annealing_and_cassini_decoupling() -> None:
    res = verify_universal_coframe_annealing_and_cassini_decoupling()
    assert res.weyl_flrw_kinetic_residual == 0
    assert res.starobinsky_potential_residual == 0
    assert res.eps_v_identity_residual == 0
    assert res.eta_v_identity_residual == 0
    assert res.derrick_virial_all_psi_residual == 0
    assert res.gamma_ppn_universal == 1
    assert res.beta_ppn_universal == 1
    assert res.eta_wep_universal == 0
    omega_bd = sp.Symbol("omega_BD", real=True)
    assert sp.simplify(res.static_friedmann_kinetic_coeff - (3 + 2 * omega_bd)) == 0
    assert abs(res.bbn_5pct_alpha_max - (1.0 / 21.0)) < 1e-12


def test_tweak_b_starobinsky_crystallization_and_reheating() -> None:
    res = verify_tweak_b_starobinsky_crystallization_and_reheating()
    assert abs(res.psi_end_exact - (2.0 * 3.0**0.5 - 3.0) ** 0.5) < 1e-12
    assert 0.111 < res.psi_star_n55 < 0.114
    assert 75.0 < res.stiffness_jump_n55 < 82.0
    assert 0.964 < res.ns_n55 < 0.966
    assert 0.003 < res.r_n55 < 0.004
    assert 7.8e15 < res.lambda0_fourth_root_gev_n55 < 8.0e15
    assert 1.35e13 < res.h_inf_gev_n55 < 1.55e13
    assert 2.8e13 < res.m_phi_gev_n55 < 3.1e13
    assert 4.0e9 < res.t_reh_gev_n55 < 5.5e9
    assert 50.5 < res.n_sc_k005 < 51.8
    assert 0.960 < res.ns_sc_k005 < 0.966
    assert 0.0035 < res.r_sc_k005 < 0.0045
    assert 53.8 < res.n_sc_k0002 < 54.8
    assert res.ode_psi_n55_rel_err < 2e-2
    assert res.ode_second_order_eps_h_rel_err < 5e-4


def test_tweak_c_voigt_reuss_cmb_damping_and_thorium_clock() -> None:
    res = verify_tweak_c_voigt_reuss_cmb_damping_and_thorium_clock()
    assert res.rank2_bond_isotropy_max_err < 1e-14
    assert abs(res.c11_over_c12_over_c44_ratio[0] - 2.0) < 1e-13
    assert abs(res.c11_over_c12_over_c44_ratio[1] - 1.0) < 1e-13
    assert abs(res.zener_anisotropy_ratio - 2.0) < 1e-13
    assert res.mu_reuss_exact == sp.Rational(5, 7)
    assert res.mu_hs_minus_exact == sp.Rational(47, 64)
    assert res.mu_hill_exact == sp.Rational(53, 70)
    assert res.mu_hs_plus_exact == sp.Rational(13, 17)
    assert res.mu_voigt_exact == sp.Rational(4, 5)
    assert res.voigt_over_reuss_ratio == sp.Rational(28, 25)
    assert res.hs_plus_over_hs_minus_ratio == sp.Rational(832, 799)
    assert res.hs_plus_over_reuss_ratio == sp.Rational(91, 85)
    assert res.const_dg_theta_star_delta_h0 < 1e-4
    assert 67.5 < res.baseline_h0 < 69.0
    assert res.h0_at_dg_0p015 > 69.9
    assert res.dchi2_at_dg_0p015 < 1.5
    assert 1.75 < res.amplified_h0_slope_over_dg < 1.92
    assert 0.018 < res.two_sigma_dg_ceiling < 0.024
    assert 70.3 < res.two_sigma_h0_ceiling < 71.2
    assert res.thorium229_eps_ann_reach < 5e-9


def test_static_annealing_and_shrinking_soliton_nogos() -> None:
    res = verify_static_annealing_and_shrinking_soliton_nogos()
    assert res.nogo15_static_fluid_k_emit_derivs == (0, 0)
    assert res.nogo16_soliton_min_first_deriv == 0
    assert res.nogo16_soliton_second_deriv_positive is True
    assert res.nogo17_core_bohr_sq_shift_ratio < 1e-18
    assert res.nogo18_brown_rho_wep_over_microscope > 1000.0
    assert res.b_em_pure_qed == sp.Rational(4, 3)
    assert res.b_em_standard_model == sp.Rational(11, 3)
    assert res.b_em_mssm_susy == 12
    assert res.tweak_a_optical_1e17_overshoot > 2.5e4
    assert res.tweak_a_filzinger_2023_overshoot > 1.5e5
