"""Tests for Pillar 111: Sweep Engine v1.6 Upgrades & Round 19 Master Key Closures
(L2.2.5, L4.4.4, L6.2.4 + NG-IV.49, NG-IV.50, NG-IV.51, NG-IV.52, NG-IV.53)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round19_master_key_closures import (
    verify_confined_disphenoid_beltrami_port_homogenization,
    verify_four_dim_regulator_pareto_and_bosonic_ctau_lock,
    verify_koopman_automaton_and_local_bath_nogos,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_6_bank_and_round18_memory() -> None:
    """Verify v1.6 bank (51+ ops, 44+ invariants), R18 memory exclusion, and 3 novel v1.6 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 51
    assert len(bank.invariants) >= 44

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=18,
    )
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 3
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    for r18_k in (
        "HINDERER_BH_ZERO_LOVE_WRONSKIAN",
        "REMNANT_UNITARY_CAVITY_ECHO_SMATRIX",
        "SACHS_FOCUSING_CONCAVITY_BOUND",
        "WILDERMUTH_7BE_7LI_SPIN_ORBIT_PROJECTOR",
    ):
        assert r18_k not in kernels
    for r19_k in (
        "DISPHENOID_D2D_BIPARTITE_CHIRAL_SHEAR_CANCELLATION",
        "F4_24CELL_SPHERICAL_4DESIGN_ISOTROPY",
        "S3_HOPF_SINGLET_NONSEPARABLE_BOHM_CURVATURE",
    ):
        assert r19_k in kernels


@pytest.mark.slow
def test_l225_confined_disphenoid_beltrami_port_homogenization_and_unpinned_nogo() -> None:
    """Verify L2.2.5 & NG-IV.49: unpinned Beltrami/bipartite instability vs. confined disphenoid homogenization."""
    res = verify_confined_disphenoid_beltrami_port_homogenization()
    assert res.passed_all_assertions is True
    assert res.arnold_100_neg_eig < -1.0
    assert res.lin_growth_rate_nmax2 > 0.40
    assert res.beltrami_24_euler_amp > 1.0e4 and res.beltrami_24_euler_ret < 0.05
    assert res.beltrami_24_ns_amp > 1.0e4 and res.beltrami_24_ns_ret < 0.05
    assert res.beltrami_32_euler_amp > 1.0e4 and res.beltrami_32_euler_ret < 0.05
    assert res.bipartite_24_lamb_res > 0.50
    assert res.bipartite_24_euler_hstag_ret < 0.25
    assert res.bipartite_24_ns_hstag_ret <= 0.0
    assert res.bipartite_32_euler_hstag_ret < 0.25
    assert 4.50 < res.lam1_p10 < 4.58
    assert res.d1_9_to_10 < 1.5e-3
    assert res.max_eta_drift_9_to_10 < 1.0e-3
    assert res.max_coercivity_formula_err < 1.0e-14
    assert 2.25 < res.eta_iso_06 < 2.40
    assert 6.70 < res.eta_iso_08 < 7.10
    assert res.cell_even_block_err < 1.0e-14
    assert res.cell_odd_formula_err < 1.0e-14
    assert res.operator_bank_max_err < 1.0e-13
    assert res.mirror_conj_err < 1.0e-14
    assert res.max_kmac_err < 1.0e-13
    assert res.max_keff_bip_err < 1.0e-13
    assert res.max_kint_bip_err < 1.0e-13
    assert res.max_c2_rich_err < 1.0e-7
    assert res.max_c2_aniso < 1.0e-7
    assert res.uni_softening_06 < -3.0e-3
    assert res.uni_softening_08 < -3.0e-2
    assert res.h_net_bip_rel_max < 1.0e-13
    assert res.min_dh_dmu_belt >= (16.0 / 3.0) - 1.0e-12
    assert res.min_dh_dmu_poly_iso > 5.3
    assert res.odd_err_max < 1.0e-13


@pytest.mark.slow
def test_l444_four_dim_regulator_pareto_24cell_leapfrog_and_bosonic_ctau_lock() -> None:
    """Verify L4.4.4 & NG-IV.50: 2 D_4^* 24-cell leapfrog, 3-regime 4D OS/LIV Pareto, & bosonic c_tau=1 lock."""
    res = verify_four_dim_regulator_pareto_and_bosonic_ctau_lock()
    assert res.passed_all_assertions is True
    assert res.stacked_bcc_equals_2d4star is True
    assert res.wf4_order == 1152 and res.b4_order == 384
    assert res.t4_n24_max_err < 1.0e-14
    assert res.sympy_s0_f4_o3_res == 0 and res.sympy_w_f4_o4_res == 0
    assert res.reynolds_rank4_wf4 == 1 and res.reynolds_rank4_b4 == 2
    assert res.operator_bank_f4_err < 1.0e-14
    assert res.n_naive_f4_zeros == 72 and res.n_doublers_gapped_f4 == 71
    assert res.qed_l8_z4_dz_eb < 1.0e-13
    assert res.qed_l8_f4_dz_eb < 1.0e-13
    assert res.qed_l8_b4_dz_eb < 1.0e-13
    assert res.qed_l8_f4_ward < 1.0e-14
    assert res.os_z4_violations == 0 and res.os_z4_min_eig >= -1.0e-14
    assert res.os_f4_gamma_site < -0.04
    assert 0.65 < res.os_b4_uv_k_crit < 0.75
    assert 0.70 < res.os_b4_ir_ball_r05 < 0.73
    assert res.st_l633_unitarity_err < 1.0e-14
    assert res.z4_aniso_1pev < 1.0e-26
    assert res.det1_max_abs_df_b < 1.0e-10 and res.det1_max_abs_df_f < 1.0e-10
    assert res.sympy_t_tegr_res == 0 and res.sympy_d2_tegr_res == 0
    assert abs(res.kuhn4d_k0_shear_curv) < 1.0e-14
    assert abs(res.hooke_b4_d2f1 - 16.0 / 3.0) < 1.0e-14
    assert abs(res.kuhn_4simplex_d2f1 - 80.0 / 3.0) < 1.0e-14
    assert res.sm_instability_z4_cov < -70.0
    assert res.sm_instability_d4_vor < -80.0
    assert res.sm_instability_z4_oslink < -10.0
    assert res.vpft_164_1g_d4_vor > 50.0
    assert res.vpft_164_3g_z4_oslink > 50.0
    assert res.vpft_164_3g_d4_vor < 0.0
    assert res.vpft_216_3g_d4_vor > 10.0
    assert res.vpft_408_3g_z4_oslink > 180.0


@pytest.mark.slow
def test_l624_koopman_automaton_local_bath_nogos_and_s3_moduli_necessity() -> None:
    """Verify L6.2.4 & NG-IV.51..53: Koopman/Kapitza/Wallstrom, T_Kel permutation, & local S^3 x S^3 Bell no-gos."""
    res = verify_koopman_automaton_and_local_bath_nogos()
    assert res.passed_all_assertions is True
    assert res.moyal_o2_sympy_res == 0
    assert res.p_qm_thalf > 0.99 and res.p_cl_symp_max == 0.0
    assert res.kapitza_h_avg_sympy_res == 0
    assert res.kapitza_pb_has_d2q is False
    assert res.kapitza_all_zero_tunneling is True
    assert res.kapitza_p_ord_q_fine > 1.85
    assert abs(res.wallstrom_lam1_scalar) < 1.0e-12
    assert 0.13 < res.s3_lam1_fp_fine < 0.15
    assert 1.95 <= res.s3_p_ord_lam1 <= 2.10
    assert res.s3_rho_min > 0.09
    assert res.sde_scalar_crossings == 0
    assert 0.40 < res.p_sde_s3_r < 0.60
    assert res.tkel_dim == 2048 and res.tkel_bank_p_cycle_err < 1.0e-14
    assert res.perm_lin_period == 1533 and res.perm_nl_period > 1_000_000
    assert res.perm_lin_support == 1 and res.perm_nl_svn == 0.0
    assert abs(res.max_s_cl_adv - 2.0) < 1.0e-14
    assert res.tb_dt025_mean_supp > 500.0
    assert res.tb_dt025_mean_svn > 0.50 and res.tb_dt075_mean_svn > 1.50
    assert res.s_qm_2048_tsirelson_err < 1.0e-14
    assert res.c_ab_prod_sympy_res == 0 and res.c_ab_ent_sympy_res == 0
    assert abs(res.c_ab_at_half - (-4.0)) < 1.0e-14
    assert abs(res.d2_qb_at_half - (-8.0)) < 1.0e-14
    assert abs(res.corr_q2_exact - (-0.2)) < 1.0e-14
    assert res.bank_hessian_max_err < 1.0e-14
    assert abs(res.fine_lp_abs_max - 2.0) < 1.0e-14 and res.fine_lp_err_2 < 1.0e-14
    assert res.birkhoff_contraction_err < 1.0e-14
    assert res.qm_lp_feasible is False and res.v_star_err < 1.0e-14
    assert res.model_l_frac_crossed_a > 0.80 and res.model_l_frac_crossed_b > 0.80
    assert res.model_l_s_s3bath <= 2.0
    assert res.model_nl_tsirelson_err < 1.0e-14
    assert res.model_nl_z_above_bell > 30.0
    assert abs(res.model_nl_2d_sde_corr_q2 - (-0.2)) < 0.03
