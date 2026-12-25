"""Tests for Pillar 115: Sweep Engine v1.10 Upgrades & Round 23 Bell-Foundations Closures
(L6.2.8 + NG-IV.64, NG-IV.65)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round23_plenum_j_lock_gauge_bksf_and_gvh_closures import (
    verify_plenum_j_conjugation_gauge_bksf_dh_and_lie_poisson_gvh,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_10_bank_and_round22_memory() -> None:
    """Verify v1.10 bank (61+ ops, 54+ invariants), R22 memory exclusion, and 2 novel v1.10 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 61
    assert len(bank.invariants) >= 54

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=22,
    )
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 2
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    for r22_k in (
        "TKEL_ANTIPODAL_LANDAU_TSIRELSON_FLOOR",
        "VPFT_SYMPLECTIC_J_RENOU_COMPLEX_LOCK",
    ):
        assert r22_k not in kernels
    for r23_k in (
        "PLENUM_J_FERROMAG_QUOTIENT_GAP",
        "SO3_LIE_POISSON_CASIMIR_SPECTRUM",
    ):
        assert r23_k in kernels


@pytest.mark.slow
def test_l628_plenum_j_conjugation_gauge_bksf_dh_and_lie_poisson_gvh() -> None:
    """Verify L6.2.8 & NG-IV.64..65: Real-space J-conjugation lock, W_f=+1 BKSF DH on T_Kel(1) & 218-edge bicrystal, and Lie-Poisson/disturbance/GvH."""
    res = verify_plenum_j_conjugation_gauge_bksf_dh_and_lie_poisson_gvh()
    assert res.passed_all_assertions is True
    # Section 1: NG-IV.64 + Diagnostic Real-Symmetric Plenum J-Ferromagnetic Superselection
    assert res.a1_classification == "NOGO_THEOREM"
    assert res.a1_opbank_ferromag_err < 1.0e-15 and res.a1_opbank_su2_err < 1.0e-14
    assert res.a1_sympy_all_zero is True
    assert abs(res.a1_single_source_T - 6.0 * math.sqrt(2.0)) < 1.0e-13
    assert res.a1_single_source_err_vs_6sqrt2 < 1.0e-13
    assert abs(res.a1_two_source_w_aligned - 0.5) < 1.0e-14
    assert abs(res.a1_two_source_T - 4.0 * math.sqrt(2.0)) < 1.0e-13
    assert res.a1_two_source_err_vs_4sqrt2 < 1.0e-13
    assert res.a1_shared_bg_20_max_aligned_err < 1.0e-14
    assert res.a1_global_clock_max_weight_drift < 1.0e-14
    assert res.a1_global_clock_max_T_drift < 1.0e-13
    assert res.a2_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert abs(res.a2_two_source_gap_over_Lambda_J - 4.0) < 1.0e-14
    assert abs(res.a2_quotient_32D_T - 6.0 * math.sqrt(2.0)) < 1.0e-13
    assert res.a2_quotient_32D_err_vs_6sqrt2 < 1.0e-13
    assert abs(res.a2_bipartite_cut_ebits - 1.0) < 1.0e-14
    assert abs(res.a2_dephased_J_flag_I_bits - 1.0) < 1.0e-14
    assert res.a2_bipartite_schmidt_rank == 2
    assert res.a2_quotient_max_nosignaling_err < 1.0e-14
    assert res.a2_max_analytic_T_err < 1.0e-13
    assert res.a2_max_sweep_nosignaling_err < 1.0e-14
    assert abs(res.a2_all_pairs_x_crit - 0.2209890589) < 1.0e-7
    assert res.a2_all_pairs_x_crit_err < 1.0e-12
    assert 0.55 < res.a2_S_ebits_at_crit < 0.65
    # Section 2: Exact BKSF Algebraic Topology + Diagnostic W_f=+1 Gauge-Invariant DH
    assert res.b1_classification == "EXACT_ALGEBRAIC_TOPOLOGY"
    assert res.b1_p_cycle_bank_err < 1.0e-14
    assert res.b1_car_and_comm_viols == 0
    assert res.b1_bianchi_verified == 2
    assert res.b1_n_logical_qubits == 11
    assert res.b1_bare_X_violating_edge_count == 21
    assert res.b2_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.b2_gauge_and_micro_viols == 0
    assert res.b2_dh_max_locality_err < 1.0e-14
    assert res.b2_dh_max_signaling < 1.0e-14
    assert res.b2_dh_tsirelson_err < 1.0e-14
    assert res.b2_opbank_chsh_fro_err < 1.0e-13
    assert res.b2_full_H_phys_dim == 2048
    assert res.b2_full_H_phys_wf_err < 1.0e-14
    assert res.b2_full_H_phys_locality_err < 1.0e-14
    assert res.b2_full_H_phys_signaling_err < 1.0e-14
    assert res.b3_prism_p_cyc_bank_err < 1.0e-14
    assert res.b3_prism_dimer_viols == 0
    assert res.b3_prism_H_phys_dim == 512
    assert res.b3_prism_tsirelson_err < 1.0e-14
    assert (res.b3_bicrystal_V, res.b3_bicrystal_E, res.b3_bicrystal_F, res.b3_bicrystal_C) == (
        109,
        218,
        125,
        16,
    )
    assert res.b3_bicrystal_irregular_cells == 11
    assert res.b3_bicrystal_viol_BWf_plus_AWf == 0
    assert res.b3_bicrystal_total_BWf_plus_AWf_pairs == 40875
    assert res.b3_bicrystal_bianchi_verified == 16
    assert res.b3_bicrystal_dimer_plaq_viol == 0
    assert res.b3_bicrystal_dimer_plaq_total_pairs == 750
    assert res.b3_bicrystal_dimer_micro_viol == 0
    assert res.b3_bicrystal_dh_max_locality_err < 1.0e-14
    assert res.b3_bicrystal_dh_tsirelson_err < 1.0e-14
    # Section 3: NG-IV.65a/b/c + Diagnostic S^2 SW Star-Product Unlock
    assert res.c1_classification == "NOGO_THEOREM"
    assert res.c1_sympy_all_zero is True
    assert res.c1_opbank_so3_casimir_err < 1.0e-14
    assert res.c1_opbank_so3_spectrum_err < 1.0e-14
    assert abs(res.c1_lp_max_abs_S - 2.0) < 1.0e-13
    assert res.c1_lp_n_minus < 1.0e-13
    assert res.c1_abs_S_crn <= 2.0 + 1.0e-12
    assert res.c2_classification == "NOGO_THEOREM"
    assert res.c2_sympy_all_zero is True
    assert abs(res.c2_rk4_p_rich_proj - 4.0) < 0.15
    assert res.c2_rk4_max_proj_norm_err < 1.0e-14
    assert abs(res.c2_K3_noninvasive_baseline - 1.0) < 1.0e-12
    assert res.c2_max_K3_leggett_garg > 2.95
    assert res.c2_max_bell_abs_S_chsh <= 2.0 + 1.0e-12
    assert res.c2_max_bell_lp_n_minus < 1.0e-13
    assert res.c2_max_bell_signaling < 1.0e-14
    assert res.c3i_classification == "NOGO_THEOREM"
    assert res.c3i_sympy_all_zero is True
    assert res.c3i_gvh_moyal_anomaly == "-3*hbar**2"
    assert res.c3ii_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert abs(res.c3ii_sw_neg_num_v1 - 1.0 / 3.0) < 1.0e-14
    assert res.c3ii_tsirelson_err < 1.0e-14
    assert res.c3ii_b2_singlet_err < 1.0e-13
    assert res.c3ii_bell_8I_err < 1.0e-14
