"""Tests for Milestone 52 / Pillar 93: Native Gauged 52 -> 8 T_Vor Bundle-DEC Kahler-Dirac Minimal
Coupling & O(d_K^2 |qB|) Relativistic Landau g = 2 Zero-Mode Convergence, Native Curved-Tetrad
Belinfante-Rosenfeld Dirac Stress-Energy & Covariant Lorentz-Force Closure, and Native S^3
Laplace-Beltrami Collective Rotor & Finkelstein-Rubinstein Spin-1/2 Quantization (Paper I).
"""

from __future__ import annotations

import pytest

from pft5.native_gauged_kd_belinfante_stress_and_s3_rotor_closure import (
    verify_native_curved_tetrad_belinfante_dirac_stress_and_conservation,
    verify_native_gauged_tvor_kd_landau_and_minimal_coupling,
    verify_native_s3_laplace_beltrami_collective_rotor_and_fr_spin,
    verify_paper_i_level6_conversion_and_dag_audit,
)

pytestmark = pytest.mark.slow


def test_native_gauged_tvor_kd_landau_and_minimal_coupling() -> None:
    res = verify_native_gauged_tvor_kd_landau_and_minimal_coupling()
    assert res.tvor_counts == (2, 14, 24, 12)
    assert res.tvor_euler_characteristic == 0
    assert res.gp_incomplete_euler_characteristic == -12
    assert res.kd_square_vs_hodge_err < 1.0e-13
    assert res.chiral_anticommutator_err < 1.0e-14
    assert res.massive_lichnerowicz_bloch_err < 1.0e-13
    assert res.mckean_singer_euler_index_err < 1.0e-13
    assert res.simplicial_bloch_nilpotency_err < 1.0e-14
    assert res.peierls_minimal_shift_52x52_err < 1.0e-14
    assert res.gauged_su2_taste_commutator_err < 1.0e-14
    assert res.gauged_minimal_coupling_conv_order_p > 1.98
    assert res.massive_lichnerowicz_magnetic_err < 1.0e-13
    assert res.nx_values == (8, 12, 16, 24)
    assert res.g_eff_by_nx[8] < res.g_eff_by_nx[12] < res.g_eff_by_nx[16] < res.g_eff_by_nx[24] < 2.0
    assert 1.95 < res.landau_dk_convergence_order_p < 2.08
    assert abs(res.g_richardson_2pt - 2.0) < 1.0e-3
    assert abs(res.g_richardson_3pt - 2.0) < 1.0e-4
    assert abs(res.scalar_zero_mode_3pt_extrap - 1.0) < 1.0e-3
    assert abs(res.landau_n1_3pt_extrap - 1.0) < 5.0e-3
    assert res.lab_10t_g_shift < 1.0e-50
    assert res.lab_10t_taste_split_ev < 1.0e-25


def test_native_curved_tetrad_belinfante_dirac_stress_and_conservation() -> None:
    res = verify_native_curved_tetrad_belinfante_dirac_stress_and_conservation()
    assert res.curved_4d_offshell_rosenfeld_16comp_err < 1.0e-11
    assert res.curved_4d_belinfante_sym_16comp_err < 1.0e-11
    assert res.curved_4d_lorentz_noether_antisym_err < 1.0e-11
    assert res.curved_4d_offshell_diffeo_lorentz_err < 1.0e-7
    assert res.curved_4d_current_identity_err < 1.0e-11
    assert res.sympy_curved_el_belinfante_residual == 0
    assert res.sympy_curved_offshell_conservation_residual == 0
    assert res.sympy_onshell_coupled_em_dirac_conservation_residual == 0
    assert res.sympy_conformal_weyl_trace_residual == 0


def test_native_s3_laplace_beltrami_collective_rotor_and_fr_spin() -> None:
    res = verify_native_s3_laplace_beltrami_collective_rotor_and_fr_spin()
    assert res.sympy_omega_sq_4dq_sq_residual == 0
    assert res.sympy_lambda2_integrand_residual == 0
    assert res.sympy_lambda4_integrand_residual == 0
    assert res.sympy_lambda6_integrand_residual == 0
    assert res.sympy_su2_left_right_casimir_residual == 0
    assert res.sympy_hyperspherical_laplace_beltrami_residual == 0
    assert res.sympy_harmonic_spectrum_residual == 0
    assert res.allowed_fermion_j_tower == (0.5, 1.5, 2.5)
    assert res.fermion_spin_isospin_multiplicities == (4, 16, 36)
    assert res.bps_analytic_lambda6_err < 1.0e-9
    assert res.bvp_canonical_lambda2 > 0.0
    assert res.bvp_canonical_lambda4 > 0.0
    assert res.bvp_canonical_lambda6 > 0.0
    assert res.bvp_canonical_lambda_tot > res.bvp_canonical_lambda2
    assert res.bvp_3grid_rel_drift < 1.0e-7


def test_paper_i_level6_conversion_and_dag_audit() -> None:
    res = verify_paper_i_level6_conversion_and_dag_audit()
    assert res.dag_node_count >= 141
    assert res.dag_gate_error_count == 0
    assert res.dag_coupling_error_count == 0
    assert res.l614_status == "CERTIFIED_BU"
    assert res.l615_status == "CERTIFIED_BU"
    assert res.certified_bu_subgraph_count >= 50
    assert res.paper1_node_count >= 18
    assert res.paper1_postulate_count == 0
    assert res.paper_i_eft_node_count >= 70
    assert res.paper_i_eft_postulates == (
        "L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE",
        "L6.0.1_EFT",
    )
    assert len(res.paper_i_imported_nodes) == 6
    assert len(res.paper_i_natively_converted_imports) >= 5
    assert "IMP.DEC.CATTERALL_BRAUNE_KD" in res.paper_i_natively_converted_imports
    assert set(res.paper_i_natively_converted_imports) | set(res.paper_i_remaining_queued_imports) == set(
        res.paper_i_imported_nodes
    )
