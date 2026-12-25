"""Tests for Pillar 74 (Milestone 32): Dual-Kelvin T_Kel Strong-Coupling SU(3)_c
String Tension, Y-Junction vs. Delta-Law 3-Quark Confinement, & B=1,2 Hadronic Binding Audit.
"""

from __future__ import annotations

import math

import pytest

from pft5.dual_kelvin_strong_confinement_and_baryon_binding import (
    verify_b1_b2_skyrme_multibaryon_binding_audit,
    verify_dual_kelvin_strong_coupling_wilson_area_law,
    verify_hadronic_confinement_bridge_and_l329_scorecard,
    verify_three_quark_y_junction_vs_delta_law_on_tkel,
)


def test_dual_kelvin_strong_coupling_wilson_area_law() -> None:
    res = verify_dual_kelvin_strong_coupling_wilson_area_law()
    assert res.spatial_plaquette_iso_err < 1e-13
    assert res.temporal_link_iso_err < 1e-14
    assert abs(res.temporal_hodge_weight_wt - 4.0) < 1e-14
    assert res.o4_spacetime_plaquette_iso_err < 1e-13

    assert res.haar_norm_err < 1e-11
    assert res.haar_open_u_err < 1e-13
    assert res.haar_u_tensor2_err < 1e-13
    assert res.haar_meson_uu_dag_err < 1e-11
    assert res.haar_baryon_eps_uuu_err < 1e-11
    assert res.weyl_character_ortho_err < 1e-14

    assert res.strong_beta02_u3_slope_rel_err < 0.02
    assert 1.95 < res.adjoint_over_fund_ratio_strong < 2.02
    assert 2.23 < res.adjoint_over_fund_ratio_weak < 2.26
    assert res.tkel_wulff_anisotropy_frac < 0.35 * res.cubic_z3_wulff_anisotropy_frac


def test_three_quark_y_junction_vs_delta_law_on_tkel() -> None:
    res = verify_three_quark_y_junction_vs_delta_law_on_tkel()
    assert res.singlet_generator_nullity_err < 1e-15
    assert abs(res.qq_singlet_casimir_pair + 2.0 / 3.0) < 1e-14
    assert abs(res.qqbar_singlet_casimir + 4.0 / 3.0) < 1e-14
    assert abs(res.qq_over_qqbar_coulomb_ratio - 0.5) < 1e-14

    assert abs(res.symbolic_equilateral_y_over_delta - 2.0 / math.sqrt(3.0)) < 1e-14
    assert res.continuum_bracket_min_ratio >= 1.0 - 1e-10
    assert abs(res.continuum_bracket_max_ratio - 2.0 / math.sqrt(3.0)) < 1e-8
    assert res.continuum_fermat_force_balance_max_err < 1e-7

    assert res.cubic_z3_median_y_over_delta_max < 1e-14
    assert res.tkel_hex_bond_angle_cos_err < 1e-14
    assert abs(res.tkel_single_hex_y_over_delta - 4.0 / 3.0) < 1e-14
    assert res.tkel_multicell_random_y_over_delta_max >= 1.15


@pytest.mark.slow
def test_b1_b2_skyrme_multibaryon_binding_audit() -> None:
    res = verify_b1_b2_skyrme_multibaryon_binding_audit()
    assert res.symbolic_bps_saturation_residual == 0
    assert res.symbolic_hms_i4_holomorphic_err == 0
    assert 0.015 < res.b2_holo_binding_frac_by_eps24[1.0] < 0.025
    assert 0.022 < res.b2_vpd_binding_frac_by_eps24[1.0] < 0.032
    assert res.bare_skyrme_overbinding_factor > 15.0
    assert 0.01 < res.holo_near_bps_deuteron_eps24_star < 0.05

    assert res.opep_grid_convergence_rel_err < 0.01
    assert 0.25 < res.opep_c_omega_star < 0.95
    assert abs(res.opep_deuteron_e0_mev + 2.22457) < 0.03
    assert 0.025 < res.opep_deuteron_d_prob < 0.055
    assert 1.65 < res.opep_deuteron_rms_fm < 2.25


@pytest.mark.slow
def test_hadronic_confinement_bridge_and_l329_scorecard() -> None:
    res = verify_hadronic_confinement_bridge_and_l329_scorecard()
    assert res.symbolic_flux_tube_virial_err == 0
    assert res.planck_vs_regge_ratio > 1.0e18
    assert 160.0 < res.gmor_pion_sqrt_sigma_mev < 200.0
    sig_lo, sig_hi = res.transmuted_sqrt_sigma_range_mev
    assert sig_lo < res.regge_sqrt_sigma_mev < sig_hi
    assert res.regge_midpoint_rel_err < 0.06
    assert res.architecture_stage_totals == (1, 1, 2, 2, 5, 6)
    assert res.c5_gates_passed_or_bounded == 5
    assert res.c5_gate_statuses[-1].startswith("OPEN_FRONTIER")
