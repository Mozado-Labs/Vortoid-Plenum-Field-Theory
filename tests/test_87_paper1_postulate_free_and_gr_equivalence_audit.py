"""Tests for Pillar 87 / Milestone 46: Paper 1 (17-Node) Postulate-Free Promotion & Classical/Strong-Field GR Equivalence."""

from __future__ import annotations

import pytest

from pft5.paper1_postulate_free_and_gr_equivalence_audit import (
    verify_cassini_gp_b_pulsar_and_euclidean_bh_thermodynamics,
    verify_e2_gw_polarizations_and_kerr_coframe_equivalence,
    verify_inviscid_collar_aperture_and_nu_invariant_paper1_closure,
    verify_solar_tov_tidal_and_cauchy_crofton_bevel_entropy,
)

pytestmark = pytest.mark.slow


def test_inviscid_collar_aperture_and_nu_invariant_paper1_closure() -> None:
    res = verify_inviscid_collar_aperture_and_nu_invariant_paper1_closure()
    assert res.sympy_thin_collar_half_residual == 0
    assert res.sympy_incompressibility_all_orders_residual == 0
    assert res.sympy_nu_invariance_cop_residual == 0
    assert res.sympy_nu_invariance_clock_residual == 0
    assert res.sympy_ppn_gamma_all_nu == 1
    assert res.sympy_ppn_beta_all_nu == 1
    assert res.euler_thin_collar_abs_err_from_half < 5.0e-5
    assert min(res.euler_nu_range) > 0.43
    assert res.euler_p5_to_p6_rel_drift_bi200 < 0.01
    assert res.nu_invariance_max_cop_rel_err < 1.0e-14
    assert res.nu_invariance_max_clock_rel_err < 1.0e-14
    assert res.nu_invariance_min_r_prop > 0.15
    assert res.paper1_node_count >= 17
    assert res.paper1_postulate_eft_count == 0
    assert res.paper1_conditional_eft_count == 0
    assert res.paper1_certified_bu_slice_count == res.paper1_node_count
    assert res.corpus_certified_bu_slice_count >= 36


def test_e2_gw_polarizations_and_kerr_coframe_equivalence() -> None:
    res = verify_e2_gw_polarizations_and_kerr_coframe_equivalence()
    assert res.sympy_antisym_lorentz_block_norm == 0
    assert res.sympy_tegr_kerr_schild_T_scalar_at_test == 0
    assert res.n_lorentz_zero_modes == 6
    assert res.kinetic_rank_on_lightcone_v1 == 4
    assert res.e2_class == "N_2"
    assert res.n_propagating_polarizations == 2
    assert res.h_breathing_residual == 0
    assert res.h_longitudinal_residual == 0
    assert res.h_vector_x_residual == 0
    assert res.h_vector_y_residual == 0
    assert abs(res.v_gw_over_c_op - 1.0) < 1.0e-15
    assert res.perturbed_antisym_block_nonzero is True
    assert res.kerr_ks_max_det_err < 1.0e-14
    assert res.kerr_ks_max_T_scalar < 1.0e-13
    assert max(res.kerr_ks_max_eom_err_by_spin) < 1.0e-12
    assert res.kerr_rot_max_eom_err_all_spins < 1.0e-11
    assert res.kerr_rot_nonzero_T_scalar > 1.0e-5
    assert min(res.kerr_pert_c2_max_eom_err_by_spin) > 1.0e-4


def test_cassini_gp_b_pulsar_and_euclidean_bh_thermodynamics() -> None:
    res = verify_cassini_gp_b_pulsar_and_euclidean_bh_thermodynamics()
    assert res.sympy_shapiro_gamma_coeff == 2
    assert res.sympy_kerr_first_law_residual == 0
    assert res.sympy_kerr_smarr_residual == 0
    assert res.sympy_bh_quarter_area_residual == 0
    assert abs(res.cassini_gamma_minus_1) < res.cassini_bound
    assert res.bd_omega_min_cassini > 4.3e4
    assert res.higgs_yukawa_log10_suppression_sun < -1.0e20
    assert abs(res.gpb_geodetic_sigma) < 1.0
    assert abs(res.gpb_lt_sigma) < 1.0
    assert res.pulsar_dipole_eta_n == 0.0
    assert abs(res.pulsar_pdot_ratio_minus_1) < res.pulsar_gr_precision_bound


def test_solar_tov_tidal_and_cauchy_crofton_bevel_entropy() -> None:
    res = verify_solar_tov_tidal_and_cauchy_crofton_bevel_entropy()
    assert res.sympy_cauchy_crofton_density_residual == 0
    assert 240.0 <= res.sympy_vmd_k0_mev <= 330.0
    assert res.tov_rtol_convergence_mmax_drift < 1.0e-8
    assert 0.0 < res.tov_canonical_max_cs2 < 1.0
    assert res.tov_canonical_m_max > 2.08
    assert 11.4 <= res.tov_canonical_r14_km <= 13.1
    assert 70.0 <= res.tov_canonical_lambda14 <= 580.0
    assert res.counterfactual_no_l6_fermi_m_max < 0.80
    assert res.bps_saturation_m_max_benchmark > 2.40
    assert res.cauchy_crofton_finest_rel_err < 0.01
    assert 0.74 <= res.bevel_entropy_dk_over_lpl_by_dport[2] <= 1.22
    assert 1.24 <= res.bevel_entropy_dk_over_lpl_by_dport[6] <= 1.54
    assert res.scorecard_totals == (0, 2, 2, 4, 5, 4)
    assert res.r5_vpft_passes_g1_to_g5_only_g6_open is True
