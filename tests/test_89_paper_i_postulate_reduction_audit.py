"""Tests for Pillar 89 / Milestone 48: Paper I Postulate-Reduction Upgrade (L0.4.0, L4.3.1, L6.1.0/L6.1.1)."""

from __future__ import annotations

import math

import pytest

from pft5.paper_i_postulate_reduction_audit import (
    verify_classical_coframe_p7_hyperbolic_lorentz_emergence,
    verify_gibbs_duhem_pext_zero_vacuum_self_tuning,
    verify_paper_i_postulate_reduction_dag_audit,
    verify_tvor_52_to_8_dirac_emergence_for_paper_i,
)

pytestmark = pytest.mark.slow


def test_gibbs_duhem_pext_zero_vacuum_self_tuning() -> None:
    res = verify_gibbs_duhem_pext_zero_vacuum_self_tuning()
    assert res.sympy_c3_const_mu_residual == 0
    assert res.sympy_coframe_lambda_identity_residual == 0
    assert res.sympy_free_boundary_pressure_residual == 0
    assert res.sympy_q_eq_lambda_residual == 0
    assert res.sympy_q_eq_nec_residual == 0
    assert res.sympy_bulk_modulus_residual == 0
    assert res.sympy_bare_xa_dust_coeff_residual == 0
    assert res.untuned_scan_max_rel_lambda_err < 1.0e-11
    assert res.untuned_scan_min_kbulk_ratio > 1.0
    assert res.bare_xa_dust_ratio_at_a2 < 0.0


def test_classical_coframe_p7_hyperbolic_lorentz_emergence() -> None:
    res = verify_classical_coframe_p7_hyperbolic_lorentz_emergence()
    assert res.solved_p_tuple == (-1, -2, -2, -4, 0, 8, 4)
    assert res.sympy_so3_triad_residual == 0
    assert res.sympy_static_ppn_gap_residual == 0
    assert res.sympy_tt_lightcone_residual == 0
    assert res.sympy_scalar_det_factor_residual == 0
    assert res.sympy_gravitomagnetic_det_residual == 0
    assert res.sympy_full_4d_tegr_identity_residual == 0
    assert res.sympy_emergent_boost_ward_norm == 0
    assert res.sympy_kappa_g_port_identity_residual == 0
    assert res.tegr_offshell_rank == 6
    assert res.tegr_lightcone_rank == 4
    assert res.perturbed_p7_scalar_ghost_det_nonzero is True
    assert res.perturbed_p1_boost_ward_nonzero is True


def test_tvor_52_to_8_dirac_emergence_for_paper_i() -> None:
    res = verify_tvor_52_to_8_dirac_emergence_for_paper_i()
    assert res.tvor_counts == (2, 14, 24, 12)
    assert res.betti_numbers_k0 == (1, 3, 3, 1)
    assert res.dirac_doublet_dim == 8
    assert res.optical_band_count == 44
    assert abs(res.optical_gap_k0 - 0.5 * math.sqrt(3.0)) < 1.0e-13
    assert res.clifford_anticommutator_err < 1.0e-13
    assert res.su2_taste_commutator_err < 1.0e-13
    assert res.dispersion_convergence_order_p > 1.99
    assert res.sympy_chiral_dirac_op_residual == 0
    assert res.sympy_pauli_g2_residual == 0
    assert res.sympy_levi_civita_zero_axial_torsion_residual == 0


def test_paper_i_postulate_reduction_dag_audit() -> None:
    res = verify_paper_i_postulate_reduction_dag_audit()
    assert res.dag_node_count >= 133
    assert res.gate_error_count == 0
    assert res.workspace_coupling_error_count == 0
    assert res.paper1_node_count >= 17
    assert len(res.paper1_sha256) == 64
    assert res.paper_i_eft_node_count >= 63
    assert res.paper_i_eft_postulates == (
        "L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE",
        "L6.0.1_EFT",
    )
    assert res.paper3_postulates == (
        "L3.2.0b_EFT_CLAY_4D_YANG_MILLS_ANALYTIC_MASS_GAP_POSTULATE",
        "L6.0.1_EFT",
    )
    assert res.certified_bu_subgraph_count >= 45
    assert res.upgraded_node_statuses["L0.4.0"] == "CERTIFIED_BU"
    assert res.upgraded_node_statuses["L0.4.1"] == "CERTIFIED_BU"
    assert res.upgraded_node_statuses["L4.3.1"] == "CERTIFIED_BU"
    assert res.upgraded_node_statuses["IMP.GR.LOVELOCK_WEITZENBOCK"] == "IMPORT_VALID_BU"
    assert res.upgraded_node_statuses["IMP.GR.YAN_CARTAN_REGGE"] == "IMPORT_VALID_BU"
    assert res.upgraded_node_statuses["L4.3.3"] == "CERTIFIED_BU"
    assert res.upgraded_node_statuses["L4.3.4_CLASSICAL_GR_EQUIVALENCE"] == "CERTIFIED_BU"
    assert res.upgraded_node_statuses["L6.1.0_TVOR_DIRAC_DOUBLET"] == "CERTIFIED_BU"
    assert res.upgraded_node_statuses["L6.1.1_DIRAC_IN_ACTION"] == "CERTIFIED_BU"
    assert res.upgraded_node_statuses["L8.1.1"] == "CERTIFIED_BU"
