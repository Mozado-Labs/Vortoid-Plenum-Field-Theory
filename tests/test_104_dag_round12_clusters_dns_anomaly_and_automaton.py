"""Pillar 104 (Milestone 63-DAG v5.30.0): Round 12 CERTIFIED_BU Closures."""

from __future__ import annotations

import pytest

from pft5.dag_round12_clusters_dns_anomaly_and_automaton import (
    verify_alpha_cluster_nuclei_7li_8be_and_12c_hoyle_rotor,
    verify_causal_unitary_tvor_szegedy_and_trotter_dirac_automaton,
    verify_four_form_step_relaxation_cdl_quenching_and_horizon_ice_entropy,
    verify_nonlinear_3d_pseudospectral_ns_saturation_and_wake_impedance,
    verify_tvor_abj_chiral_anomaly_spectral_flow_and_gyraton_berry_phase,
)

pytestmark = pytest.mark.slow


def test_four_form_step_relaxation_cdl_quenching_and_horizon_ice_entropy() -> None:
    res = verify_four_form_step_relaxation_cdl_quenching_and_horizon_ice_entropy()
    assert res.cdl_flat_limit_res == 0
    assert res.cdl_stationary_radius_res == 0
    assert res.cdl_critical_tension_res == 0
    assert res.cdl_bounce_action_res == 0
    assert 1.20 < res.horizon_dk_ice_chiral < 1.30
    assert res.inside_sakharov_window is True


def test_nonlinear_3d_pseudospectral_ns_saturation_and_wake_impedance() -> None:
    res = verify_nonlinear_3d_pseudospectral_ns_saturation_and_wake_impedance()
    assert res.max_lamb_orthogonality_err < 1e-14
    assert res.z_dns_re20_n16 > res.z_dns_re10_n16 > 1.5
    assert res.z_dns_re20_n24 > 3.5
    assert res.mesh_drift_16_to_24 < 0.02
    assert res.dt_drift_n24 < 0.01
    assert res.max_energy_ratio < 1.05


def test_alpha_cluster_nuclei_7li_8be_and_12c_hoyle_rotor() -> None:
    res = verify_alpha_cluster_nuclei_7li_8be_and_12c_hoyle_rotor()
    assert res.b7_c3_unlocks_wildermuth_quartet is True
    assert res.b8_d4h_even_spin_band_exact is True
    assert res.b12_d3h_triangle_band_exact is True
    assert res.hoyle_chain_to_triangle_inertia_23_8 is True
    assert res.product_ansatz_additivity_err < 1e-12
    assert abs(res.b7_richardson_val - 7.0) < 0.05
    assert res.b8_iso_aligned_delta_e2 < -4.0
    assert res.b8_iso_antialigned_delta_e2 > +4.0


def test_causal_unitary_tvor_szegedy_and_trotter_dirac_automaton() -> None:
    res = verify_causal_unitary_tvor_szegedy_and_trotter_dirac_automaton()
    assert res.szegedy_unitarity_err < 1e-14
    assert res.szegedy_cone_speed_max_err < 1e-4
    assert res.trotter_max_cell_active_dofs <= 15
    assert res.trotter_spec_err < 1e-13
    assert res.trotter_unitarity_err < 1e-14
    assert abs(res.trotter_global_order_p - 2.0) < 0.02


def test_tvor_abj_chiral_anomaly_spectral_flow_and_gyraton_berry_phase() -> None:
    res = verify_tvor_abj_chiral_anomaly_spectral_flow_and_gyraton_berry_phase()
    assert res.abj_chiral_lll_counts == (4, 8, 12)
    assert abs(res.abj_vz_nf1 - 1.0) < 0.03
    assert res.abj_ky_invariance_nf1 < 1e-10
    assert res.abj_n1_gap_nf1 > 0.70
    assert res.gyraton_dirac_factorization_exact is True
    assert res.gyraton_nilpotent_and_commuting_zero is True
    assert res.gyraton_berry_eigenvalues_exact is True
