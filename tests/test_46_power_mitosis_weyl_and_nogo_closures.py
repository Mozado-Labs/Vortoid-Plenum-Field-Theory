"""Tests for Pillar 46: Plastic Laguerre-Voronoi Power-diagram mitosis, universal grain-wall DEC homogenization, multi-sector fluid-triple Weyl & stereographic S^3 closure, primary evanescent 4-form vs. void-clock ISW separation, and complete 10-item No-Go ledger."""

from __future__ import annotations

import math

import sympy as sp

from pft5.power_mitosis_weyl_and_nogo_closures import (
    verify_complete_cosmological_and_uv_nogo_ledger,
    verify_coxeter_mitosis_bevel_gliding_and_grain_wall_dec,
    verify_evanescent_four_form_vs_void_clock_and_isw,
    verify_laguerre_power_birth_and_susy_casimir,
    verify_multisector_fluid_triple_weyl_and_penrose_s3,
)


def test_laguerre_power_birth_spectrum_and_uv_decoupling() -> None:
    res = verify_laguerre_power_birth_and_susy_casimir()
    assert res.baseline_tvor_counts == (2, 14, 24, 12)
    assert res.subthreshold_new_volume == 0.0
    for eps, cnts in res.birth_counts_by_eps.items():
        assert cnts == (15, 50, 48, 13)
        assert res.birth_euler_char_by_eps[eps] == 0
        assert res.new_cell_volume_exact_rel_err_by_eps[eps] < 1e-8
        assert res.new_cell_inradius_exact_rel_err_by_eps[eps] < 1e-8
        assert res.dual_vertex_volume_sum_err_by_eps[eps] < 1e-8
        assert all(s > 0.0 for s in res.min_hodge_stars_by_eps[eps])
        r_min, r_max = res.tetrakis_hexahedron_vertex_norms_by_eps[eps]
        assert abs(r_min - eps / 4.0) < 1e-8 * eps
        assert abs(r_max - eps * math.sqrt(3.0) / 6.0) < 1e-8 * eps
        c1_sq, c2_sq = res.acoustic_photon_c_sq_by_eps[eps]
        assert abs(c1_sq - 1.0) < 1e-3 and abs(c2_sq - 1.0) < 1e-3

    assert res.zero_flat_band_rank_k0_verified is True
    assert res.zero_flat_band_rank_kneq0_verified is True
    assert abs(res.nascent_max_omega_sq_times_eps_by_eps[1e-4] - 80.0) < 0.02
    assert abs(res.nascent_max_omega_sq_times_eps_by_eps[1e-3] - 80.0) < 0.05
    assert res.d_full_nilpotency_max_err < 1e-13
    assert res.susy_boson_uv_zp_sum_at_eps_1e3 > 6000.0
    assert res.susy_vacuum_energy_abs_max_err < 1e-11
    assert res.susy_mode_pair_max_err < 1e-11


def test_local_octasection_coxeter_trisection_and_polycrystal_grain_wall() -> None:
    res = verify_coxeter_mitosis_bevel_gliding_and_grain_wall_dec()
    assert abs(res.horn_core_volume_fraction - 0.263029) < 1e-5
    assert abs(res.interstitial_fluid_fraction - 0.736971) < 1e-5
    assert abs(res.cavity_radius_dk - 1.460545) < 1e-5
    assert 1.75 < res.cavity_to_torus_diameter_ratio < 1.78
    assert res.min_neighbor_surface_distance_err < 1e-13
    assert res.unequal_bevel_tangency_residual == sp.zeros(3, 1)
    assert res.unequal_bevel_zero_slip_residual == 0

    assert len(res.octasection_child_volumes) == 8
    assert all(abs(v - 2.0 / 3.0) < 1e-12 for v in res.octasection_child_volumes)
    assert res.octasection_child_chiralities.count(1) == 4
    assert res.octasection_child_chiralities.count(-1) == 4
    assert res.octasection_19seed_counts == (78, 183, 124, 19)
    assert res.octasection_19seed_chi == 0
    for c1, c2 in res.octasection_19seed_c_sq_by_dir.values():
        assert abs(c1 - 1.0) < 1e-5 and abs(c2 - 1.0) < 1e-5

    assert res.trisection_new_site_count == 312
    assert res.trisection_all_12_parents_preserved is True
    assert res.trisection_new_rh_lh_counts == (156, 156)
    assert abs(res.trisection_lambda_clear_exact - (1.0 + math.sqrt(2.0)) / 3.0) < 1e-12

    assert res.grain_wall_chi == 0
    assert res.grain_wall_elec_hodge_err < 1e-12
    assert res.grain_wall_mag_hodge_err < 1e-12
    assert res.grain_wall_minkowski_coclosed_err < 1e-10
    for c1, c2 in res.grain_wall_c_sq_by_dir.values():
        assert abs(c1 - 1.0) < 1e-5 and abs(c2 - 1.0) < 1e-5


def test_evanescent_four_form_vs_void_clock_multiprobe_and_isw() -> None:
    res = verify_evanescent_four_form_vs_void_clock_and_isw()
    assert 0.25 < res.kaloper_bubble_radius_r1_mm < 0.27
    assert 0.63 < res.kaloper_bubble_radius_r0p4_mm < 0.66
    assert res.israel_bound_margin_ratio > 1e59
    assert res.evanescent_3aii_desi_chi2_total < 20.0
    assert res.evanescent_3aii_covariant_conservation_err < 1e-4
    assert -1.02 < res.evanescent_3aii_w0_eff <= -0.95
    assert 67.0 < res.evanescent_3aii_h0 < 69.0
    assert 0.95 < res.isw_ratio_3aii_over_lcdm < 1.08
    assert res.isw_amplitude_3aii > 0.05
    assert abs(res.isw_amplitude_flat_eds) < 1e-3


def test_multisector_fluid_triple_weyl_and_stereographic_penrose() -> None:
    res = verify_multisector_fluid_triple_weyl_and_penrose_s3()
    assert res.c_star_exponent == 0
    assert res.hbar_eff_exponent == 0
    assert res.k_port_exponent == 1
    assert res.g_eff_exponent == -2
    assert res.l_pl_over_dk_exponent == 0
    assert res.f_pi_sq_exponent == 2
    assert res.e_s_inv_sq_exponent == 0
    assert res.lambda6_sq_exponent == -2
    assert res.mu_v_sq_exponent == 4
    assert res.baryon_ld_over_dk_exponents == (0, 0, 0)
    assert res.e_vort_exponent == 1
    assert res.kr_kinetic_action_exponent == 0
    assert res.kr_hopf_topological_exponent == 0
    assert res.cell_action_exponent == 0
    assert res.alpha_em_exponent == 0
    assert res.dirac_mass_term_exponent == 0
    assert res.stereographic_s3_metric_residual == 0
    assert res.poisson_mitosis_recoil_499e28 < 1e-53
    assert res.poisson_mitosis_recoil_lpl < 1e-60


def test_cosmological_and_uv_nogo_ledger() -> None:
    res = verify_complete_cosmological_and_uv_nogo_ledger()
    assert res.nogo1_static_shape_ratio_const_residual == 0
    assert res.nogo2_ruler_drift_over_atomic_clock_bound > 1e6
    assert res.nogo3_boundary_addition_div_v_equals_minus_3H is True
    assert res.nogo4_viscoelastic_lag_overshoot_ratio > 1e60
    assert res.nogo5_q_tegr_legendre_linear_coeff == 0
    al, k_q, t_tegr = sp.symbols("alpha K_q T_TEGR", real=True)
    assert sp.simplify(res.nogo5_q_tegr_legendre_quadratic_expr - (al**2) * (t_tegr**2) / (2 * k_q)) == 0
    assert res.nogo6_uv_slip_israel_over_lambda_obs > 1e106
    assert res.nogo7_stueckelberg_hopf_annihilation_coeff != 0
    assert res.nogo8_void_harmonic_braking_delta_sq < 1e-112
    assert res.nogo9_quintessence_superplanck_excursion is True
    assert res.nogo10_qed_rg_suppression_insufficient is True
    assert 4.0e-30 < res.cps_susy_10tev_dk_max_m < 4.2e-30
    assert 1.4e-33 < res.cps_susy_planck_10tev_drift < 1.7e-33
