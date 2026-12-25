"""Tests for Pillar 114: Sweep Engine v1.9 Upgrades & Round 22 Bell-Foundations Closures
(L6.2.7 + NG-IV.61, NG-IV.62, NG-IV.63)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round22_bell_finetuning_msrjd_and_tkel_descriptors import (
    verify_wood_spekkens_msrjd_diffusive_fr_and_commuting_gelfand,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_9_bank_and_round21_memory() -> None:
    """Verify v1.9 bank (59+ ops, 52+ invariants), R21 memory exclusion, and 2 novel v1.9 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 59
    assert len(bank.invariants) >= 52

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=21,
    )
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 2
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    for r21_k in (
        "GV_12VORTOID_INTRACELL_SHAMIR_POSITIVITY",
        "SEAM_VORONOI_IRREGULAR_CELL_BIANCHI_CYCLE",
        "SCHWINGER_KELDYSH_CTP_SINGLET_ISOTROPY",
    ):
        assert r21_k not in kernels
    for r22_k in (
        "TKEL_ANTIPODAL_LANDAU_TSIRELSON_FLOOR",
        "VPFT_SYMPLECTIC_J_RENOU_COMPLEX_LOCK",
    ):
        assert r22_k in kernels


@pytest.mark.slow
def test_l627_wood_spekkens_msrjd_diffusive_fr_and_commuting_gelfand() -> None:
    """Verify L6.2.7 & NG-IV.61..63: Wood-Spekkens fine-tuning, MSRJD/diffusive FR, commuting Gelfand, DH & Renou J^2=-I."""
    res = verify_wood_spekkens_msrjd_diffusive_fr_and_commuting_gelfand()
    assert res.passed_all_assertions is True
    # Section 1: NG-IV.61 + Picard-Lefschetz Diagnostic
    assert abs(res.a1_bvp_order_p_S_cl - 2.0) < 0.05
    assert res.a1_breaks_ng_iv_59_factorized is True
    assert res.a1_bvp_I_bits < 0.047 and res.a1_gap_above_hall_bits < 2.0e-6
    assert res.a2_sympy_all_zero is True
    assert res.a2_codimension_zero_signaling == 4
    assert res.a2_bvp_prior_jacobian_rank == 4 and res.a2_bvp_dipolar_jacobian_rank == 4
    assert res.a2_sens_beta_temp > 0.05 and res.a2_sens_angle_alpha0 > 0.08
    assert res.a2_continuous_signaling_ptp > 0.05 and res.a2_active_fourier_harmonics == 7
    assert res.a3_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.a3_sympy_codim0_all_zero is True
    assert res.a3_opbank_ctp_err < 1.0e-14
    assert res.a3_random50_max_Z_err < 1.0e-14 and res.a3_random50_max_signaling < 1.0e-14
    # Section 2: NG-IV.62a/b + Lorentzian Homotopy Diagnostic
    assert res.b1_sympy_all_zero is True
    assert res.b1_msrjd_order_p >= 3.5
    assert res.b1_msrjd_N_minus_LHV < 1.0e-12
    assert res.b1_pawula_f_min < -1.0e-3
    assert res.b1_moyal_W_min_N96 < -0.01
    assert abs(res.b2_integral_K_FR) < 1.0e-14
    assert abs(res.b2_measured_decay_rate - 0.75) < 1.0e-4
    assert abs(res.b2_dyson_order_p - 2.0) < 0.05
    assert res.b2_dyson_N_minus_M96 < 1.0e-12
    assert res.b2_dyson_global_max_S_LP <= 2.0 + 1.0e-12
    assert res.b3_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.b3_max_lorentzian_mod_err < 1.0e-14
    assert res.b3_sw_quad_S_err < 1.0e-12
    assert abs(res.b3_singlet_N_minus_LHV - 0.5 * (math.sqrt(2.0) - 1.0)) < 1.0e-12
    # Section 3: NG-IV.63 + Antipodal T_Kel(1) DH & Renou / VPFT J^2=-I
    assert res.c1_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert abs(res.c1_tkel_tr_p_cycle - 13.0) < 1.0e-12
    assert res.c1_tkel_dh_bank_err < 1.0e-13
    assert res.c1_microcausality_err < 1.0e-14
    assert res.c1_max_locality_err_A < 1.0e-14 and res.c1_max_locality_err_B < 1.0e-14
    assert res.c1_max_signaling < 1.0e-14
    assert res.c1_chsh_tsirelson_err < 1.0e-14
    assert abs(res.c1_comm_A_norm - 2.0) < 1.0e-14 and abs(res.c1_comm_B_norm - 2.0) < 1.0e-14
    assert res.c2_sympy_all_zero is True
    assert res.c2_max_highs_lp_abs_S <= 2.0 + 1.0e-12
    assert abs(res.c3_classical_max_T - 6.0) < 1.0e-12
    assert abs(res.c3_complex_T - 6.0 * math.sqrt(2.0)) < 1.0e-13
    assert abs(res.c3_two_source_R4_doubled_T - 4.0 * math.sqrt(2.0)) < 1.0e-12
    assert res.c3_best_real_numeric_T < res.c3_renou_npa_bound < 6.0 * math.sqrt(2.0)
    assert res.c3_vpft_j_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.c3_vpft_j_all_sympy_zero is True
    assert res.c3_vpft_j32_sq_err < 1.0e-14
    assert abs(res.c3_vpft_T_symplectic_real_block - 6.0 * math.sqrt(2.0)) < 1.0e-13
    assert res.c3_vpft_T_err_vs_6sqrt2 < 1.0e-13
