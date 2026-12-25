"""Pillar 100 (Milestone 59-DAG): Pytest verification of Round 8-9 DAG-staged CERTIFIED_BU closures."""

from __future__ import annotations

import pytest

from pft5.dag_round8_9_postulate_and_port_closures import (
    verify_b4_hyperoctahedral_aether_nullity_and_cps_lock,
    verify_curved_flrw_eos_hierarchy_and_knds_thermal_horizon,
    verify_disphenoid_rt0_inviscid_port_impedance,
    verify_universal_hbar_and_soliton_action_helicity_lock,
)

pytestmark = pytest.mark.slow


def test_disphenoid_rt0_inviscid_port_impedance() -> None:
    res = verify_disphenoid_rt0_inviscid_port_impedance()
    assert res.local_rt0_block_err < 1e-15
    assert res.global_diag_dec_match_err < 1e-14
    assert res.macro_uniform_flow_err < 1e-12
    assert res.spectrum_6_12_6_err < 1e-14
    assert res.cubic_minpoly_err < 1e-15
    assert res.smooth_logdet_err < 1e-12
    assert res.bloch_sound_c2_err < 5e-5


def test_b4_hyperoctahedral_aether_nullity_and_cps_lock() -> None:
    res = verify_b4_hyperoctahedral_aether_nullity_and_cps_lock()
    assert res.b4_ranks_1_2_3_4sym == (0, 1, 0, 2)
    assert res.ohz2_rank2_splitting == 2
    assert res.b4_ward_symbolic_res == 0
    assert res.so4_haar_s3_res == 0
    assert res.iso_ze_zb_n6_err < 1e-10
    assert res.iso_zpsi_n6_err < 1e-11
    assert res.aniso_ze_zb_n6_split > 1e-3
    assert res.aniso_zpsi_n6_split > 5e-3
    assert res.pi00_monotone_decay_ok is True
    assert res.t4_witten_8x8_iso_err < 1e-13
    assert res.t4_cw_supertrace_err < 1e-13
    assert res.t4_ray_singer_err < 1e-12


def test_universal_hbar_and_soliton_action_helicity_lock() -> None:
    res = verify_universal_hbar_and_soliton_action_helicity_lock()
    assert res.cross_species_hbar_res == 0
    assert res.hydrogen_cm_gauge_nogo_verified is True
    assert res.barotropic_action_helicity_res == 0
    assert res.barotropic_l2_norm_res == 0
    assert res.optical_44band_boltz_occ < 1e-298
    assert res.optical_44band_lz_exponent > 1e12
    assert res.optical_44band_delta_neff_bound < 1e-285


def test_curved_flrw_eos_hierarchy_and_knds_thermal_horizon() -> None:
    res = verify_curved_flrw_eos_hierarchy_and_knds_thermal_horizon()
    assert res.derrick_von_laue_res == 0
    assert res.flrw_4comp_conservation_res == 0
    assert res.kr_stiff_eom_res == 0
    assert res.kr_timelike_so3_nogo_ok is True
    assert res.maxwell_4d_trace_err < 1e-14
    assert res.knds_euclidean_cigar_res == 0
    assert res.knds_universal_stretched_rho_res == 0
