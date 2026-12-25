"""Tests for Pillar 116: Sweep Engine v1.11 Upgrades & Rounds 24-25 Closures
(L1.2.4 Laguerre Seam Idler Transparency & L6.2.9 Post-Palmer No-Gos NG-IV.66..69)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round24_25_seam_idler_and_post_palmer_closures import (
    verify_laguerre_seam_idler_gap_and_adiabatic_polarization_transparency,
    verify_post_palmer_tolerance_lyapunov_emission_kl_w_zigzag_and_handle_nogos,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_11_bank_and_round23_memory() -> None:
    """Verify v1.11 bank (63+ ops, 56+ invariants), R23 memory exclusion, and 2 novel v1.11 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 63
    assert len(bank.invariants) >= 56

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=23,
    )
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 2
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    for r23_k in (
        "PLENUM_J_FERROMAG_QUOTIENT_GAP",
        "SO3_LIE_POISSON_CASIMIR_SPECTRUM",
    ):
        assert r23_k not in kernels
    for r24_25_k in (
        "SEAM_IDLER_UNITARY_GAP_PROTECTION",
        "TVOR_HANDLE_DEFECT_HARMONIC_ZERO_MODE",
    ):
        assert r24_25_k in kernels


@pytest.mark.slow
def test_l124_laguerre_seam_idler_gap_and_adiabatic_polarization_transparency() -> None:
    """Verify L1.2.4: 3D rotated Laguerre seam idler gap, adiabatic polarization transparency, Micius bounds, & SO(3) Haar averaging."""
    res = verify_laguerre_seam_idler_gap_and_adiabatic_polarization_transparency()
    assert res.passed_all_assertions is True
    assert res.sympy_all_zero is True
    assert res.so3_haar_var_Q_exact == "1/945"
    assert res.so3_haar_var_U_exact == "1/945"

    # 3D rotated two-grain Voronoi/Laguerre seam & conservative spectral gaps
    assert res.unrel_chi == 0 and res.lloyd_chi == 0
    assert res.unrel_maxwell_c2_min > 0.999999
    assert res.lloyd_maxwell_c2_min > 0.999999
    assert res.nonzero_k_kd_zero_modes_total == 0
    assert res.chiral_anticomm_err < 1.0e-14
    assert res.raw_is_bipartite is False
    assert res.frustrated_seam_faces_before == 131
    assert res.frustrated_contacts_after == 0
    assert res.subdivided_quotient_is_bipartite is True
    assert res.subdivided_supercell_is_bipartite is True
    assert res.de_seam_bulk_curl_planck_gev > 1.0e19
    assert res.de_seam_bulk_curl_lhaaso_gev > 1.0e12
    assert res.de_seam_kd_optical_unrel_planck_gev > 6.0e18
    assert res.de_seam_kd_optical_unrel_lhaaso_gev > 2.0e11

    # Coupled N=40 3-grid CN + N=300 first-order Duhamel sweep + Diagnostic Bell
    assert res.cn_convergence_order_verified is True
    assert res.expm_unitarity_err < 1.0e-12
    assert 1.99 <= res.cn_order_200_400 <= 2.01
    assert 1.99 <= res.cn_order_400_800 <= 2.01
    assert res.cn_max_norm_err < 1.0e-12
    assert res.suppression_dn_1p0_to_8p0 > 1.0e25
    assert res.gapped_8p0_dn_H < 1.0e-25
    assert res.bell_diag_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.resonant_control_d_which > 0.20
    assert res.gapped_8p0_d_which < 1.0e-15
    assert res.resonant_control_s_chsh < 2.35
    assert res.gapped_8p0_s_chsh_err_vs_2sqrt2 < 1.0e-14

    # Micius visibility clearance & conservative adiabatic extrapolation
    assert res.micius_vis_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert 1.50e-5 < res.micius_delta_phi_bound_rad < 1.58e-5
    assert res.micius_clearance_lhaaso_kdk2 > 38.0
    assert res.micius_clearance_planck_kdk2 > 52.0
    assert res.micius_clearance_lhaaso_kdk3 > 57.0
    assert res.micius_clearance_planck_kdk3 > 79.0
    assert res.micius_adiab_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.micius_adiab_floor_planck_gev > 6.0e18
    assert res.micius_adiab_floor_lhaaso_gev > 2.0e11
    assert res.micius_adiab_gauss_exp_planck > 1.0e56
    assert res.micius_adiab_gauss_exp_lhaaso > 1.0e42
    assert res.micius_adiab_total_dn_planck == 0.0
    assert res.micius_adiab_total_dn_lhaaso == 0.0

    # SO(3) Haar cancellation & operator_bank cross-check
    assert abs(res.so3_haar_mean_Q) < 1.0e-16
    assert abs(res.so3_haar_mean_U) < 1.0e-16
    assert res.so3_haar_var_Q_err < 1.0e-16
    assert res.so3_haar_var_U_err < 1.0e-16
    assert -0.52 <= res.random_walk_slope <= -0.48
    assert res.opbank_registry_match_err == 0.0
    assert res.opbank_so2_covariance_err < 1.0e-14
    assert res.opbank_unitarity_err < 1.0e-13


@pytest.mark.slow
def test_l629_post_palmer_tolerance_lyapunov_emission_kl_w_zigzag_and_handle_nogos() -> None:
    """Verify L6.2.9 & NG-IV.66..69: Niven/Lyapunov/I_U, Lean 4 §9 + T_Kel(2), GHZ/W-zigzag/Doob, T_Vor handles/ER=EPR, 3-form, Valentini, Zurek, & Muchowski MA4."""
    res = verify_post_palmer_tolerance_lyapunov_emission_kl_w_zigzag_and_handle_nogos(
        verify_lean_kernel=True
    )
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.66", "NG-IV.67", "NG-IV.68", "NG-IV.69")

    # R24A: NG-IV.66 Niven & finite-L tolerance cone
    assert res.r24a_total_coprime_pairs == 1103
    assert res.r24a_rational_q_values == (1, 2, 3)
    assert res.r24a_cyclotomic_max_res == 0
    assert res.r24a_L_crit_exact == 3142

    # R24B: Core Lean 4 v4.28.0 Section 9 kernel + T_Kel(2) 2-pair BKSF + 4-qubit DH
    assert res.r24b_lean4_kernel_verified is True
    assert res.r24b_lean4_returncode == 0
    assert res.r24b_lean4_prior_10_preserved is True
    assert res.r24b_lean4_section9_theorem == "multipair_factorized_commutation_and_simultaneous_chsh"
    assert set(res.r24b_lean4_section9_axioms) <= {"propext", "Quot.sound"}
    assert res.r24b_lean4_zero_sorry_ax is True
    assert res.r24b_lean4_zero_classical_choice is True
    assert res.r24b_lhv_max_abs_S1 == 2.0
    assert res.r24b_lhv_max_abs_S2 == 2.0
    assert res.r24b_lhv_max_abs_sum == 4.0
    assert res.r24b_tkel2_n_logical == 95
    assert res.r24b_tkel2_bianchi_verified == 16
    assert res.r24b_tkel2_total_viols == 0
    assert res.r24b_tkel2_rank_stabs_plus_dimers == 105
    assert res.r24b_dh_4q_model_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.r24b_dh_4q_sum_err < 1.0e-13
    assert res.r24b_dh_4q_max_signaling < 1.0e-14

    # R24C: Emission-surface FP KL & finite-T signaling vs. quantum trace
    assert res.r24c_quantum_trace_model_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.r24c_quantum_trace_max_sig < 1.0e-14

    # R25A: NG-IV.68 T_Vor handles & ER=EPR dichotomy
    assert res.r25a_global_max_hodge_zero < 1.0e-12
    assert res.r25a_global_max_str_err < 1.0e-12
    assert res.r25a_dynamic_max_ftl_signaling > 0.15
    assert res.r25a_quantum_erepr_model_role == "DIAGNOSTIC_COMPARISON_MODEL"

    # R25B: NG-IV.67 Retrocausal GHZ, W-zigzag, & Doob KL arrow
    assert res.r25b_ghz_sympy_res == 0
    assert res.r25b_ghz_overlap_count == 0
    assert res.r25b_ghz_all4_mermin_count == 0
    assert res.r25b_kl_sympy_pythagorean_res == 0

    # R25C: NG-IV.69 3-form exhaustion, Valentini reheating, Zurek envariance, & Muchowski MA4
    assert res.r25c_3form_rank_M4F == 1
    assert res.r25c_3form_propagating_pols == 0
    assert res.r25c_maxwell_propagating_pols == 2
    assert res.r25c_3form_force_R_exponent == 2
    assert res.r25c_3form_bosonic_exhaustion_pct == 100.0
    assert res.r25c_valentini_ode_res == 0
    assert res.r25c_valentini_rk4_verified is True
    assert res.r25c_zurek_model_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.r25c_zurek_max_born_err < 1.0e-5
    assert abs(res.r25c_muchowski_frozen_P - 0.5) < 1.0e-15
    assert abs(res.r25c_muchowski_qm_P - 0.25) < 1.0e-15
    assert res.r25c_muchowski_cn_verified is True
    assert 1.95 <= res.r25c_muchowski_order_P_2 <= 2.05
    assert 1.95 <= res.r25c_muchowski_order_L2_2 <= 2.05

    # Operator bank cross-check (QM.TVOR_HANDLE_DEFECT_CURL_15)
    assert res.opbank_handle_all_nullity_4 is True
    assert res.opbank_handle_max_zero_ev < 1.0e-11
    assert res.opbank_handle_min_ev4_gap > 0.05
    assert res.opbank_handle_max_ref_diff < 1.0e-14
