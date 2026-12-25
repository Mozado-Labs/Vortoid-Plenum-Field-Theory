"""Pillar 64 (Milestone 22): Pytest verification suite for Consolidated Zero-New-Bulk-Field
Cosmic Chain, Sachs Curved-Void vs. <=1.5% Perturbative Check, and Standing-Vortex NEC Virial.
"""

from __future__ import annotations

import pytest

from pft5.cosmological_single_chain_and_curved_void_nec import (
    verify_cosmological_track_consolidation_scorecard,
    verify_curved_void_buchert_and_coarsening_perturbative_regime,
    verify_single_cell_standing_vortex_virial_and_self_tuning,
    verify_single_chain_cosmic_chronology_and_zero_bulk_fields,
)


def test_single_chain_cosmic_chronology_and_zero_bulk_fields() -> None:
    res = verify_single_chain_cosmic_chronology_and_zero_bulk_fields()
    assert res.extra_bulk_fields_added == 0
    assert res.bianchi_shear_over_kr_const_residual == 0
    assert res.kasner_no_kr_limit_one == 1
    assert 50.5 < res.n_efolds_sc_k005 < 52.0
    assert 0.960 < res.starobinsky_ns < 0.966
    assert 0.003 < res.starobinsky_r < 0.005
    assert res.post_reh_kr_omega_at_bbn_ceiling < 1.0e-22
    assert res.bbn_expansion_shift_ceiling < 1.0e-22
    assert res.crystallon_bbn_h_over_m_sq < 1.0e-60
    assert res.chi2_18probes_single_chain < 20.0
    assert 0.98 < res.isw_ratio_over_lcdm < 1.03
    assert res.covariant_continuity_max_err < 1.0e-6
    assert 67.2 < res.h0_single_chain < 68.5


@pytest.mark.slow
def test_curved_void_buchert_and_coarsening_perturbative_regime() -> None:
    res = verify_curved_void_buchert_and_coarsening_perturbative_regime()
    assert res.wiltshire_budget_sum_residual == 0
    assert res.wiltshire_buchert_integrability_residual == 0
    assert res.wiltshire_matter_conservation_residual == 0
    assert res.buchert_ehlers_divergence_residual == 0
    assert res.sachs_flrw_sinh_rel_err_z1 < 1.0e-9
    assert res.sachs_flrw_sinh_rel_err_zstar < 1.0e-9
    assert res.curved_void_wall_n_refractive == 1.0
    assert res.curved_void_fixed_wm_chi2 > 1.0e4
    assert res.curved_void_fixed_wm_dm_curv_over_flat > 1.05
    assert res.curved_void_free_wm_chi2 > 100.0
    assert res.curved_void_free_wm_shift_pct > 20.0
    assert res.pert_omega_q_domain < 1.5e-3
    assert res.pert_omega_r_rel_domain < 1.0e-5
    assert res.pert_delta_h0_over_h0_void < 0.015
    assert res.max_perturbative_correction_pct <= 1.500001


@pytest.mark.slow
def test_single_cell_standing_vortex_virial_and_self_tuning() -> None:
    res = verify_single_cell_standing_vortex_virial_and_self_tuning()
    assert res.isohedral_inradius_exact_3v_over_a_err < 1.0e-14
    assert res.symbolic_euler_laue_virial_residual == 0
    assert res.beltrami_virial_err_p8 < 2.0e-3
    assert res.beltrami_virial_err_p9 < 2.0e-3
    assert res.beltrami_virial_err_p89_avg < 3.0e-4
    assert res.twelve_cell_prestress_norm < 1.0e-14
    assert res.stretching_fixed_ncell_nec_coeff_gamma > 0
    assert res.stretching_fixed_ncell_nec_coeff_hbar > 0
    assert res.grand_canonical_ground_nec_residual == 0
    assert res.gibbs_duhem_self_tuned_rho_vac_grav == 0
    assert res.gibbs_duhem_self_tuned_p_vac_grav == 0
    assert res.gibbs_duhem_self_tuned_nec_residual == 0
    assert res.weinberg_dynamic_step_requires_membranes is True


@pytest.mark.slow
def test_cosmological_track_consolidation_scorecard() -> None:
    res = verify_cosmological_track_consolidation_scorecard()
    assert res.single_chain_passed == 6
    assert res.single_chain_total == 6
    assert res.track_gate_counts["Consolidated_Single_Chain_plus_Perturbative"] == 6
    assert res.track_gate_counts["Standalone_Curved_Void_Wiltshire"] == 5
    assert res.track_gate_counts["Flat_Refractive_Void_Braking_p3"] == 4
    assert res.track_gate_counts["Homogeneous_EdS_OmegaL0"] == 4
    assert res.track_gate_counts["Static_100pct_Annealing_TweakA_Stretch"] == 2
