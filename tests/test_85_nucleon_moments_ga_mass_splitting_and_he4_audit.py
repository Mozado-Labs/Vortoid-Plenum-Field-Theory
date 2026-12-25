"""Tests for Pillar 85 (Milestone 44): Nucleon Magnetic Moments, Axial Charge g_A &
Goldberger-Treiman g_{pi NN}, Relativistic Cottingham + QCD Neutron-Proton Mass
Splitting & Wilkinson Neutron Lifetime, and Cubic O_h B=4 Alpha-Particle Binding.
"""

from __future__ import annotations

import math

import pytest

from pft5.nucleon_moments_ga_mass_splitting_and_he4_audit import (
    ALPHA4_BINDING_EXP_MEV,
    GA_PDG,
    MU_N_PDG_NM,
    MU_P_PDG_NM,
    MU_RATIO_PDG,
    NEUTRON_TAU_PDG_S,
    NP_MASS_SPLITTING_EXP_MEV,
    verify_axial_charge_ga_and_goldberger_treiman,
    verify_b4_alpha_particle_binding_and_hadronic_scorecard,
    verify_cottingham_np_mass_splitting_and_neutron_lifetime,
    verify_nucleon_magnetic_moments_skyrme_and_pion_cloud,
)

pytestmark = pytest.mark.slow


def test_nucleon_magnetic_moments_skyrme_and_pion_cloud() -> None:
    res = verify_nucleon_magnetic_moments_skyrme_and_pion_cloud()
    assert res.sympy_anw_product_residual == 0
    assert res.sympy_su6_ratio_residual == 0
    assert res.three_grid_lam_rot_rel_drift < 1.0e-5
    assert res.pion_loop_quad_drift < 1.0e-10
    assert 0.50 < res.bare_skyrme_mu_p_nm < 1.10
    assert -0.50 < res.bare_skyrme_mu_n_nm < -0.10
    assert 2.20 < res.nqm_constituent_mu_p_nm < 2.90
    assert -2.00 < res.nqm_constituent_mu_n_nm < -1.40
    assert abs(res.dressed_skyrme_mu_p_nm - MU_P_PDG_NM) / MU_P_PDG_NM < 0.05
    assert abs(res.dressed_skyrme_mu_n_nm - MU_N_PDG_NM) / abs(MU_N_PDG_NM) < 0.05
    assert res.dressed_skyrme_ratio_rel_err_vs_pdg < 0.01
    assert 1.80 < res.cloudy_bag_nqm_mu_p_nm < 2.60


def test_axial_charge_ga_and_goldberger_treiman() -> None:
    res = verify_axial_charge_ga_and_goldberger_treiman()
    assert res.sympy_goldberger_treiman_residual == 0
    assert res.sympy_dirac_bag_norm_identity == 0
    assert res.ga_anw_3grid_drift < 1.0e-5
    assert res.dirac_quad_convergence_drift < 1.0e-9
    assert 1.05 < res.massless_bag_ga < 1.12
    assert 0.55 < res.ga_anw_by_grid[640] < 0.72
    assert 0.95 < res.ga_skyrme_nc_5_over_3 < 1.15
    assert res.dirac_ga_pdg_bracketed is True
    assert res.dirac_core_ga < GA_PDG < res.dirac_dressed_ga
    assert res.dirac_ga_midpoint_rel_err < 0.015
    assert res.g_pinn_rel_err_vs_emp < 0.05
    assert 0.01 < res.gt_form_factor_discrepancy < 0.08


def test_cottingham_np_mass_splitting_and_neutron_lifetime() -> None:
    res = verify_cottingham_np_mass_splitting_and_neutron_lifetime()
    assert res.sympy_cottingham_static_limit_residual == 0
    assert res.cottingham_quad_drift < 1.0e-9
    assert res.coulomb_only_mn_minus_mp_mev < -0.5
    assert -1.0 < res.born_elastic_mn_minus_mp_mev < -0.5
    assert -1.10 < res.total_em_mn_minus_mp_mev < -0.60
    assert 0.75 < res.scalar_charge_gs_2gev_range[0] < res.scalar_charge_gs_2gev_range[1] < 1.25
    assert res.net_mn_minus_mp_range_mev[0] < NP_MASS_SPLITTING_EXP_MEV < res.net_mn_minus_mp_range_mev[1]
    assert res.net_mn_minus_mp_midpoint_mev > 0.0
    assert res.wilkinson_phase_space_drift < 1.0e-11
    assert 1.68 < res.wilkinson_fr_exp < 1.76
    assert 870.0 < res.tau_n_sm_ref_s < 890.0
    assert res.tau_n_pdg_bracketed is True
    assert res.tau_n_vpft_range_s[0] < NEUTRON_TAU_PDG_S < res.tau_n_vpft_range_s[1]
    assert res.tau_n_vpft_midpoint_rel_err < 0.03
    assert 6.0 < res.beta_decay_delta_m_scaling_exp < 7.2


def test_b4_alpha_particle_binding_and_hadronic_scorecard() -> None:
    res = verify_b4_alpha_particle_binding_and_hadronic_scorecard()
    assert abs(res.b4_degree_computed - 4.0) < 1.0e-12
    assert res.b4_oh_cubic_symmetry_err < 1.0e-12
    assert res.b4_i4_quad_drift < 1.0e-11
    assert res.b4_magic_shell_dip_verified is True
    assert res.i4_over_b2_by_b[4] < res.i4_over_b2_by_b[2] < res.i4_over_b2_by_b[3]
    assert res.b4_over_2d_fission_stable_at_eps1 is True
    assert 0.002 < res.holo_he4_eps24_star < 0.02
    assert 50.0 < res.holo_he4_binding_at_deuteron_eps24_mev < 300.0
    assert 0.5 < res.he4_coulomb_repulsion_mev < 1.2
    assert res.scorecard_totals == (0, 2, 1, 3, 5, 5)
    assert res.n5_vpft_passes_g1_to_g5_only_g6_open is True
