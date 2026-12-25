"""Tests for Pillar 107: Sweep Engine v1.2 Upgrades & Round 15 Frontier Closures
(L5.3.4, L0.4.5, L4.3.16, L4.4.3, L6.1.7, L6.4.6)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round15_frontier_closures import (
    verify_ohd_double_cover_bcc_single_taste_chiral_dw_and_smg,
    verify_tvor4d_48simplex_symplectic_causal_evolution_and_gw,
    verify_tvor_and_ohd_bcc_spin32_nullity_and_rotor_causality,
    verify_tvor_so3_foam_liv_nogo_and_1loop_sqed,
    verify_two_loop_qed_eft_benchmark_and_bdr_quadrature,
    verify_weinberg_4form_bypass_bt_obstruction_and_beltrami_nec,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_2_bank_and_round14_memory() -> None:
    """Verify v1.2 bank (36+ ops, 29+ invariants), R14 memory exclusion, and 4 novel v1.2 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 36
    assert len(bank.invariants) >= 29

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=14,
    )
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 4
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    # Round 14 promoted kernels excluded by default known_up_to_round=14
    for r14_k in (
        "TVOR4D_48SIMPLEX_ECR",
        "TVOR_REAL_KD_SINGLE_TASTE_OH",
        "SMG_2SITE_HPAIR_GAP",
        "BRAZOVSKII_BCC_SHELL_LOCK",
    ):
        assert r14_k not in kernels
    # All 4 novel v1.2 Round 15 frontier kernels surface cleanly
    for r15_k in (
        "OHD_BCC_SINGLE_TASTE_WILSON",
        "PLENUM_WEINBERG_BYPASS_CAVITATION",
        "TVOR4D_CAUSAL_SYMPLECTIC_CFL",
        "SO3_POLYCRYSTALLINE_ISOTROPIC_LIV_NOGO",
    ):
        assert r15_k in kernels


@pytest.mark.slow
def test_l534_ohd_double_cover_bcc_single_taste_chiral_dw_and_smg() -> None:
    """Verify L5.3.4: 96-element O_h^D BCC V_0 Wilson (N_taste^em=1), 5D Shamir DW, Landau g->2, & mirror SMG."""
    res = verify_ohd_double_cover_bcc_single_taste_chiral_dw_and_smg()
    assert res.passed_all_assertions is True
    assert res.n_ohd_elements == 96
    assert res.ohd_equivariance_err < 1e-14
    assert res.gamma_zero_modes == 4
    assert res.bz_boundary_min_gap >= 0.999999
    assert res.peierls_ward_err < 1e-14
    assert abs(res.uehling_1taste_mhz - (-27.129)) < 0.01
    assert abs(res.landau_g_extrap - 2.0) < 1e-3
    assert abs(res.dw_decay_alpha_10_14 - res.dw_exact_ln5) < 1e-5
    assert res.smg16_min_gap_neut > 1.0
    assert res.smg16_min_gap_sp > 1.0


@pytest.mark.slow
def test_l045_weinberg_4form_bypass_bt_obstruction_and_beltrami_nec() -> None:
    """Verify L0.4.5 & NG-IV.37: Weinberg bypass, Bianchi-exact FRW+q(t) RK4, BT gap, & 3D Beltrami NEC."""
    res = verify_weinberg_4form_bypass_bt_obstruction_and_beltrami_nec()
    assert res.passed_all_assertions is True
    assert abs(res.post_quench1_lam) < 1e-13
    assert abs(res.post_quench2_lam) < 1e-13
    assert res.max_bianchi_err < 1e-14
    assert res.min_q_over_qspin >= 3.0 ** 0.75
    assert 3.95 <= res.rk4_p_transient <= 4.05
    assert 3.95 <= res.rk4_p_full <= 4.05
    assert abs(res.bt_minimax_ratio_1e4 - 1.0) < 1e-6


@pytest.mark.slow
def test_l4316_tvor4d_48simplex_symplectic_causal_evolution_and_gw() -> None:
    """Verify L4.3.16: 48-simplex CFL bound, symplectic unitarity, 3-grid O(d_K^2) GW & Schwarzschild, & crumpling."""
    res = verify_tvor4d_48simplex_symplectic_causal_evolution_and_gw()
    assert res.passed_all_assertions is True
    assert abs(res.c_cfl_exact - math.sqrt(2.0 * (math.sqrt(13.0) + 1.0))) < 1e-12
    assert res.symplectic_err < 1e-14
    assert res.shadow_energy_drift_200 < 1e-12
    assert res.gw_p_l2_32_64 >= 1.95
    assert res.gw_p_linf_32_64 >= 1.95
    assert res.schw_p_l2_16_32 >= 1.95
    assert res.schw_p_linf_16_32 >= 1.95
    assert 0.5 < res.eps_null_3face < res.eps_crit_metric < 2.0


@pytest.mark.slow
def test_l443_tvor_so3_foam_liv_nogo_and_1loop_sqed() -> None:
    """Verify L4.4.3, NG-IV.38 (SO(3) 0% suppression), & NG-IV.39 (3D-lattice N=1 SQED residual vs 4D B_4)."""
    res = verify_tvor_so3_foam_liv_nogo_and_1loop_sqed()
    assert res.so3_sympy_pointwise_res == 0
    assert res.so3_sympy_haar_res == 0
    assert res.so3_64pt_iso_err < 1e-14
    assert res.so3_64pt_traceless_err < 1e-14
    assert res.r2_scalar_ward_err < 1e-14
    assert abs(res.b1_sqed_over_qed_uv - 1.5) < 5e-4
    # NG-IV.39: finite O(alpha/pi) inter-species splits persist on 3D T_Vor x R even with N=1 SQED superpartners
    assert abs(res.r2_sqed_df_minus_dgam) > 0.05
    assert abs(res.r2_sqed_ds_minus_dgam) > 1.0
    assert abs(res.r2_sqed_df_minus_ds) > 1.0
    assert abs(res.r3_sqed_df_minus_dgam) > 0.05
    # 4D B_4 24-cell SQED locks all three species simultaneously
    assert res.b4_max_interspecies_split < 1e-11


@pytest.mark.slow
def test_l617_tvor_and_ohd_bcc_spin32_nullity_and_rotor_causality() -> None:
    """Verify pure bottom-up L6.1.7: S^2=3/4 & P_{3/2}=0 on T_Vor P_8 + O_h^D BCC V_0 & free rotor causality."""
    res = verify_tvor_and_ohd_bcc_spin32_nullity_and_rotor_causality()
    assert res.tvor_p8_casimir_err < 1e-14
    assert res.tvor_p8_p32_norm < 1e-14
    assert res.ohd_bcc_8d_casimir_err < 1e-14
    assert res.ohd_bcc_8d_p32_norm < 1e-14
    assert res.ohd_bcc_4d_casimir_err < 1e-14
    assert res.ohd_bcc_4d_p32_norm < 1e-14
    assert res.rotor_causality_sym_res == 0
    assert res.rotor_j_half_res == 0
    assert res.rotor_j_3half_res == 0
    assert res.strictly_subluminal is True


@pytest.mark.slow
def test_l646_two_loop_qed_eft_benchmark_and_bdr_quadrature() -> None:
    """Verify CONDITIONAL_EFT L6.4.6: 2-loop Sommerfield/Kallen-Sabry identities & 64->96 Brodsky-de Rafael."""
    res = verify_two_loop_qed_eft_benchmark_and_bdr_quadrature()
    assert res.sympy_novp_plus_vp1_res == 0
    assert res.sympy_uni_plus_vp1_res == 0
    assert abs(res.c2_uni_float - (-0.328478965579)) < 1e-11
    assert abs(res.c2_vp1_float - 0.015687421859) < 1e-11
    assert res.bdr_x1_abs_err < 1e-14
    assert res.bdr_x1_grid_drift < 1e-13
    assert abs(res.ac_ratio_1e3 - 1.0) < 1e-5
    assert res.elend_abs_diff < 1e-5
    assert abs(res.muon_c2_total - 0.76585742) < 1e-6
