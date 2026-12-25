"""Tests for Pillar 45: Exact analytical closures for Paper II across canonical & U(1)-gauged T_Vor SUSY, [1/1] Pade void/lensing wall, quantum-Fierz Einstein-Cartan bounce, Horn S_port=d_K^2 / RG unification, and Kramers-Cheeger nodal gap."""

from __future__ import annotations

import math

import sympy as sp

from pft5.paper2_analytical_closures import (
    verify_einstein_cartan_fierz_bounce,
    verify_horn_port_area_cell_bracket_and_rg_unification,
    verify_kramers_nodal_spectral_gap_and_born_timescale,
    verify_pade_void_parameters_and_lensing_nogo,
    verify_second_order_and_u1_gauged_tvor_susy,
)


def test_second_order_and_u1_gauged_tvor_susy() -> None:
    res = verify_second_order_and_u1_gauged_tvor_susy()
    assert res.tvor_cochain_counts == (2, 14, 24, 12)
    assert res.wm_symmetry_err < 1e-14
    assert res.wm_square_hodge_err < 1e-13
    assert res.wm_trace_err < 1e-13
    assert res.curved_vacuum_energy_err < 1e-13
    assert res.naive_a1_gauge_violation_on_curved_metric > 1e-3
    assert res.canonical_atilde_u1_gauge_invariance_err < 1e-13
    assert res.real_x_gradient_factor_err < 1e-10
    assert res.curved_wm_nabla_square_pauli_err < 1e-13
    assert res.cross_term_d2_d1_orthogonality_err < 1e-14
    assert res.q_qed_hessian_symmetry_err < 1e-10
    assert res.ward_ident_full_tvor_max_err < 1e-8
    assert res.fock_operator_q_sq_err < 1e-13
    assert res.fock_operator_q_gauss_comm_err < 1e-13
    assert res.fock_operator_omitted_fermion_comm_err > 1.0


def test_pade_void_parameters_and_lensing_nogo() -> None:
    res = verify_pade_void_parameters_and_lensing_nogo()
    assert res.symbolic_matching_residual == (0, 0)
    assert abs(res.delta0_at_planck_om - 0.735572) < 1e-4
    assert abs(res.cs_at_planck_om - 0.676511) < 1e-4
    assert abs(res.w0_eff - (-0.921024)) < 1e-4
    assert abs(res.w_eff_at_z1 - (-1.011431)) < 1e-4
    assert 16.5 < res.unfitted_boss_chi2 < 18.5
    assert 21.5 < res.unfitted_desi_chi2 < 23.5
    assert res.buchert_max_lapse_defect == sp.Rational(1, 3)
    assert abs(res.halo_refractive_index_wall - 1.7817) < 1e-3
    assert res.halo_lensing_obstruction_rad > 1.0


def test_einstein_cartan_fierz_bounce() -> None:
    res = verify_einstein_cartan_fierz_bounce()
    assert res.ricci_ec_axial_coeff == sp.Rational(3, 2)
    assert res.dirac_axial_coupling_coeff == sp.Rational(3, 4)
    assert res.eff_action_j5_sq_coeff == sp.Rational(-3, 16)
    assert res.adm_rho_j5_sq_coeff == sp.Rational(3, 16)
    assert res.classical_aligned_j5_sq == 1
    assert res.quantum_polarized_j5_sq == 0
    assert res.quantum_unpolarized_fierz_j5_sq == sp.Rational(-3, 2)
    assert sp.simplify(res.bounce_rho_crit_prefactor - sp.Rational(4, 9) / sp.pi) == 0
    assert 8.0e-40 < res.proton_bounce_over_planck < 8.6e-40
    assert 4.0e57 < res.proton_bounce_mass_density_kg_m3 < 4.6e57
    assert res.polarized_iron_axial_shift_ev < 1e-45


def test_horn_port_area_cell_bracket_and_rg_unification() -> None:
    res = verify_horn_port_area_cell_bracket_and_rg_unification()
    assert res.horn_sport_over_dk2_residual == 0
    assert abs(res.eta_hbar_horn - 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))) < 1e-13
    assert abs(res.eta_K_equipartition - 4.0 / 3.0) < 1e-14
    assert abs(res.dk1_bracket_by_mode["Beltrami_110"] - 1.7406) < 1e-3
    assert abs(res.dk1_bracket_by_mode["Free_slip_P4"] - 1.6007) < 1e-3
    assert abs(res.dk1_bracket_by_mode["No_slip_P4_sq"] - 1.2034) < 1e-3
    assert res.straddles_sakharov_baseline is True
    assert abs(res.i_req_sin2tw - 184.9448) < 1e-2
    assert abs(res.mu_uv_ngamma_1e6_gev - 7.1518e15) / 7.1518e15 < 1e-3
    assert abs(res.susy_threshold_ms_tev - 2.9294) < 0.02
    assert max(abs(x - y) for x, y in zip(res.alpha_inv_uv_123, (26.794, 26.794, 25.966))) < 0.02
    assert abs(res.bare_alpha_em_inv_uv - 71.45) < 0.1
    assert res.soft_breaking_ms_over_mu_sq < 1e-24
    assert abs(res.nonsusy_sakharov_mr_gev - 3.402e6) / 3.402e6 < 1e-2


def test_kramers_nodal_spectral_gap_and_born_timescale() -> None:
    res = verify_kramers_nodal_spectral_gap_and_born_timescale()
    assert res.symbolic_throat_integral_residual == 0
    assert abs(res.kramers_gap_by_eps[0.10] - 0.087763) < 1e-4
    assert abs(res.numerical_gap_n80_by_eps[0.10] - 0.092511) < 1e-4
    assert res.rel_err_n640_at_0p10 < 0.06
    assert res.rel_err_n640_at_0p03 < 0.02
    assert res.rel_err_n640_at_0p01 < 0.003
    assert 1.0e-14 < res.tau_born_atom_s < 2.0e-14
    assert 1.5e-22 < res.tau_born_nuclear_s < 3.0e-22
