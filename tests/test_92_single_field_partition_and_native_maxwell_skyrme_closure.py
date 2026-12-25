"""Tests for Milestone 51 / Pillar 92: Clebsch-Hodge-DEC Single-Field-to-6-Sector Partition Theorem,
Native Disphenoid T_Vor DEC Maxwell O(d_K^2) & Curved Stress/Lorentz Conversion,
Native Curved-Coframe Generalized BPS-Skyrme Stress/Noether/D-Term Derivation, and
Paper I Non-Native Equation Inventory Audit.
"""

from __future__ import annotations

import math

import pytest

from pft5.single_field_partition_and_native_maxwell_skyrme_closure import (
    verify_native_curved_skyrme_stress_noether_and_dterm,
    verify_native_tvor_dec_maxwell_variational_and_stress_closure,
    verify_paper_i_non_native_equation_inventory_and_dag_audit,
    verify_single_field_clebsch_hodge_dec_partition,
)

pytestmark = pytest.mark.slow


def test_single_field_clebsch_hodge_dec_partition() -> None:
    res = verify_single_field_clebsch_hodge_dec_partition()
    assert res.sympy_parcel_pullback_closed_residual == 0
    assert res.sympy_parcel_current_div_residual == 0
    assert res.sympy_hopf_vorticity_bianchi_residual == 0
    assert res.sympy_kr_hopf_gauge_invariance_residual == 0
    assert res.sympy_kr_poincare_1dof_residual == 0
    assert res.sympy_4form_gibbs_duhem_residual == 0
    assert res.tvor_counts == (2, 14, 24, 12)
    assert res.tvor_total_cochains == 52
    assert res.tvor_euler_characteristic == 0
    assert res.hodge_c1_split_dims == (2, 0, 12)
    assert res.hodge_c1_projector_idempotency_err < 1.0e-14
    assert res.hodge_c1_mutual_orthogonality_err < 1.0e-14
    assert res.hodge_c1_completeness_err < 1.0e-14
    assert abs(res.tvor_c1_optical_gap_sq - 4.0 / 3.0) < 1.0e-12
    assert res.kd_betti_k0 == (1, 3, 3, 1)
    assert res.kd_dirac_doublet_dim == 8
    assert res.kd_optical_mode_count == 44
    assert abs(res.kd_optical_gap_k0 - 0.5 * math.sqrt(3.0)) < 1.0e-12
    assert res.total_bosonic_propagating_dofs == 8
    assert res.total_dirac_spinor_dofs_per_species == 4


def test_native_tvor_dec_maxwell_variational_and_stress_closure() -> None:
    res = verify_native_tvor_dec_maxwell_variational_and_stress_closure()
    assert res.sparse_n4_nilpotency_err == 0.0
    assert res.sparse_n4_charge_continuity_err < 1.0e-13
    assert res.sparse_vs_bloch_n4_rel_err < 1.0e-13
    assert abs(res.strained_aspect_R_over_r - 1.44) < 1.0e-15
    assert res.grid_Ns == (8, 16, 32)
    assert res.energy_rel_errors[2] < res.energy_rel_errors[1] < res.energy_rel_errors[0]
    assert res.energy_rel_errors[2] < 2.0e-3
    assert 1.95 < res.energy_convergence_order_p < 2.05
    assert res.field_E_rel_errors[2] < res.field_E_rel_errors[1] < res.field_E_rel_errors[0]
    assert res.field_B_rel_errors[2] < res.field_B_rel_errors[1] < res.field_B_rel_errors[0]
    assert 1.95 < res.field_E_convergence_order_p < 2.05
    assert 1.95 < res.field_B_convergence_order_p < 2.05
    assert res.sympy_lc_torsion_free_F_residual == 0
    assert res.sympy_weitzenbock_F_gauge_breaking_nonzero is True
    assert res.sympy_em_stress_16comp_residual == 0
    assert res.sympy_em_weyl_trace_residual == 0
    assert res.sympy_em_lorentz_antisym_residual == 0
    assert res.sympy_em_lorentz_force_residual == 0
    assert res.curved_4d_em_stress_16comp_err < 1.0e-15
    assert res.curved_4d_em_weyl_trace_err < 1.0e-15
    assert res.curved_4d_em_lorentz_antisym_err < 1.0e-15
    assert res.curved_4d_em_lorentz_force_err < 1.0e-11


def test_native_curved_skyrme_stress_noether_and_dterm() -> None:
    res = verify_native_curved_skyrme_stress_noether_and_dterm()
    assert res.curved_4d_skyrme_stress_16comp_err < 1.0e-14
    assert res.curved_4d_skyrme_lorentz_antisym_err < 1.0e-14
    assert res.curved_4d_skyrme_diffeo_noether_err < 1.0e-10
    assert res.sympy_static_coframe_stress_residuals == (0, 0, 0, 0)
    assert res.sympy_radial_noether_divergence_residual == 0
    assert res.sympy_rotating_coframe_kinetic_residuals == (0, 0, 0, 0)
    assert res.sympy_universal_dterm_algebraic_residual == 0
    assert res.sympy_curved_1p1_covariant_conservation_residual == 0
    assert res.bvp_canonical_mass_M > 80.0
    assert res.bvp_canonical_derrick_rel_err < 1.0e-10
    assert res.bvp_canonical_laue_rel_err < 1.0e-10
    assert res.bvp_canonical_noether_max_err_n0_to_4 < 1.0e-6
    assert res.bvp_canonical_d_term < 0.0
    assert res.bvp_canonical_universal_dterm_rel_err < 1.0e-8


def test_paper_i_non_native_equation_inventory_and_dag_audit() -> None:
    res = verify_paper_i_non_native_equation_inventory_and_dag_audit()
    assert res.dag_node_count >= 139
    assert res.dag_gate_error_count == 0
    assert res.dag_coupling_error_count == 0
    assert res.l022_status == "CERTIFIED_BU"
    assert res.l525_status == "CERTIFIED_BU"
    assert res.l323_status == "CERTIFIED_BU"
    assert res.certified_bu_subgraph_count >= 49
    assert res.paper1_node_count >= 18
    assert res.paper1_postulate_count == 0
    assert res.paper_i_eft_node_count >= 68
    assert res.paper_i_eft_postulates == (
        "L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE",
        "L6.0.1_EFT",
    )
    assert len(res.paper_i_imported_nodes) == 6
    assert len(res.paper_i_natively_converted_imports) >= 4
    assert set(res.paper_i_natively_converted_imports) | set(res.paper_i_remaining_queued_imports) == set(
        res.paper_i_imported_nodes
    )
