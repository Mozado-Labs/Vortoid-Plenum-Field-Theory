"""Tests for Pillar 112: Sweep Engine v1.7 Upgrades & Round 20 Deep-Exploration Closures
(L0.4.8, L4.4.5, L6.2.5, L6.4.8, L7.3.5 + NG-IV.54, NG-IV.55, NG-IV.56, NG-IV.57)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round20_chiral_ctau_2loop_kerr_and_bell_closures import (
    verify_bvl_signaling_nogos_and_m2_wigner_necessity,
    verify_hartle_thorne_iloveq_and_kerr_boltzmann_quenching,
    verify_kinetic_boltzmann_is_and_nonbeltrami_ns_nec,
    verify_native_2loop_lattice_qed_ward_and_b4_lock,
    verify_zero_proxy_dewitt_chiral_ctau_and_shamir_os,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_7_bank_and_round19_memory() -> None:
    """Verify v1.7 bank (54+ ops, 47+ invariants), R19 memory exclusion, and 3 novel v1.7 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 54
    assert len(bank.invariants) >= 47

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=19,
    )
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 3
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    for r19_k in (
        "DISPHENOID_D2D_BIPARTITE_CHIRAL_SHEAR_CANCELLATION",
        "F4_24CELL_SPHERICAL_4DESIGN_ISOTROPY",
        "S3_HOPF_SINGLET_NONSEPARABLE_BOHM_CURVATURE",
    ):
        assert r19_k not in kernels
    for r20_k in (
        "KUHN4D_DEWITT_HARMONIC_FACTORIZATION",
        "SHAMIR_5D_DW_GLOBAL_OS_POSITIVITY",
        "WERNER_SINGLET_WIGNER_NEGATIVITY_BELL",
    ):
        assert r20_k in kernels


@pytest.mark.slow
def test_l048_kinetic_boltzmann_bgk_is_and_nonbeltrami_ns_nec() -> None:
    """Verify L0.4.8: relativistic mu=0 Boltzmann-BGK IS transport & 3-grid non-Beltrami viscous NS NEC."""
    res = verify_kinetic_boltzmann_is_and_nonbeltrami_ns_nec()
    assert res.passed_all_assertions is True
    assert res.g_opt == 44
    assert abs(res.m_opt_dK - (2.0 / 3.0) ** 0.5) < 1.0e-14
    assert res.sym_all_zero_residuals is True
    assert res.quad_max_drift_32_48 < 1.0e-13
    assert res.quad_max_drift_48_64 < 1.0e-13
    assert res.max_bessel_err < 1.0e-13
    assert res.max_landau_err < 1.0e-13
    assert res.min_zeta_ce > 0.0 and res.min_zeta_14 > 0.0
    assert res.max_cis_ce_sq < (1.0 / 3.0) and res.max_cis_14_sq < (1.0 / 3.0)
    assert res.max_hurwitz_re < 0.0
    assert res.max_opbank_diff < 1.0e-14
    assert res.rel_err_conformal_001 < 1.0e-3
    assert res.nb0 > 0.90 and res.nb_T > 0.50
    assert res.z_amp > 1.30
    assert res.viscous_err < 1.0e-13
    assert res.energy_err < 1.0e-9
    assert res.min_nec_pos > 0.0 and res.nec_final > 0.10
    assert res.p_ekin >= 2.0 and res.p_z >= 2.0 and res.p_l2 >= 2.0


@pytest.mark.slow
def test_l445_zero_proxy_dewitt_chiral_ctau_shamir_os_and_overlap_qed() -> None:
    """Verify L4.4.5 & NG-IV.56: DeWitt spin-2, 108x chiral c_tau=1 lock, 5D Shamir OS, Overlap QED & RG."""
    res = verify_zero_proxy_dewitt_chiral_ctau_and_shamir_os()
    assert res.passed_all_assertions is True
    assert res.max_dewitt_bank_err < 1.0e-14
    assert res.max_dewitt_factorization_err < 1.0e-13
    assert res.ghp_unique_count_L10 == res.ghp_total_nz_L10 == 9999
    assert res.kuhn_spin2_d2f_xi1 > 0.60
    assert res.kuhn_spin2_d2f_xi05 > 0.55 and res.kuhn_spin2_d2f_xi20 > 0.50
    assert res.kuhn_spin2_abs_df_L10 < 1.0e-9
    assert res.p_obs_grav_xi05_L6_8_10 > 3.5
    assert res.z4_spin1_xi_inv_err_L10 < 1.0e-14
    assert abs(res.z4_spin1_d2f_xi1 - res.z4_spin1_d2f_xi025) < 1.0e-10
    assert res.z4_kr_2form_d2f > 0.30 and res.p_obs_scal_L6_8_10 > 3.5
    assert res.tvor_prism_max_dec_bank_err < 1.0e-14
    assert res.tvor_prism_max_ecr_bank_err < 1.0e-14
    assert res.tvor_prism_min_abs_df_L4 > 0.50
    assert res.d2f_wilson_cov < -2.0
    assert -0.05 < res.d2f_overlap_m0 < 0.0
    assert res.d2f_shamir_pv_cov_Ls8 > 0.0
    assert res.chiral_reduction_ratio > 100.0
    assert res.sm_grav_wilson_cov < -30.0
    assert res.sm_grav_overlap_m0 > 8.5 and res.sm_grav_shamir_pv > 9.0
    assert res.ps_grav_kr_overlap > 20.0 and res.ps_grav_kr_shamir_pv > 20.0
    assert res.max_f4_bank_err < 1.0e-14 and res.max_shamir_bank_err < 1.0e-14
    assert res.gw_err_z4_M10 < 1.0e-13 and res.gw_err_f4_M10 < 1.0e-13
    assert res.doublers_z4_gapped == 15 and res.doublers_f4_gapped == 71
    assert res.o4_f4_aniso_sympy_zero is True
    assert res.locality_z4_r2 > 0.99
    assert res.os_z4_M10_site_fails == 0 and res.os_z4_M10_link_fails == 0
    assert res.os_f4_M10_link_fails == 1000
    assert res.shamir_5d_n3_pts == 1728
    assert res.shamir_5d_Ls8_neg_t == 0 and res.shamir_5d_Ls12_neg_t == 0
    assert res.shamir_5d_alpha_gw > 2.0 and res.shamir_5d_alpha_mres08 > 1.5
    assert res.shamir_5d_b4_384_max_err < 1.0e-13
    assert res.ov_qed_L6_ward_err < 1.0e-14
    assert res.ov_qed_L6_sig0_norm < 1.0e-14
    assert res.ov_qed_L6_dz_eb < 1.0e-13 and res.ov_qed_L6_dz_psi < 1.0e-13
    assert res.ctrl_wilson_additive_mass_L6 > 0.50
    assert 51.0 < res.rg_n_efolds_e < 52.0 and 22.0 < res.rg_n_decades_e < 23.0
    assert 3.90 < res.rg_p_rk4_qed < 4.10 and 3.90 < res.rg_p_rk4_sm < 4.10
    assert res.rg_decades_above_1e15_sm > 11.0
    assert res.rg_eta_b4_me == 0.0 and res.rg_dim6_1pev < 1.0e-26


@pytest.mark.slow
def test_l625_bvl_signaling_nogos_and_m2_wigner_necessity() -> None:
    """Verify L6.2.5 & NG-IV.54..55: KR wave, BvL gauge obstruction, Gisin-Bohm signaling, M_2 & Wigner."""
    res = verify_bvl_signaling_nogos_and_m2_wigner_necessity()
    assert res.passed_all_assertions is True
    assert res.kr_max_spacelike_leak == 0.0
    assert 1.95 < res.kr_p_exact_cfl1_fine < 2.05
    assert res.kr_s_chsh_retarded <= 2.0
    assert res.gw_all_sympy_zero is True
    assert res.gw_max_err_scaled_linked < 1.0e-14
    assert res.gw_max_err_stretched_n256 < 1.0e-11
    assert res.bvl_all_sympy_zero is True
    assert res.bvl_fp_c_ab_finest < 2.5e-3
    assert 1.95 < res.bvl_fp_p_l2_fine < 2.05
    assert res.bvl_qm_c_ab_max_finest > 0.85
    assert 1.95 < res.bvl_qm_p_e0 < 2.05
    assert res.bvl_sde_s_chsh <= 2.0
    assert abs(res.dipolar_decay_exp - 3.0) < 1.0e-4
    assert res.dipolar_quad_rel_err < 1.0e-12
    assert res.sig_s1_delta_p > 0.25 and res.sig_s1_z_score > 30.0
    assert res.sig_s2_delta_p > 0.50 and res.sig_s2_z_score > 80.0
    assert res.m2_pde_rho_l2_err_finest < 1.0e-7
    assert res.m2_pde_max_marginal_diff_finest < 1.0e-14
    assert res.m2_s_chsh_pde > 2.828
    assert res.m2_s_chsh_bohm > 2.75 and res.m2_bohm_z_above_2 > 30.0
    assert res.m2_s_chsh_qb0 <= 2.0001
    assert abs(res.tkel_tr_p_cycle - 13.0) < 1.0e-12 and res.tkel_logical_modes == 11
    assert abs(res.hopf_c_ab - (-4.0)) < 1.0e-14
    assert res.werner_sw_tr_singlet_err < 1.0e-14
    assert res.werner_sw_tr_bell_thresh_err < 1.0e-14
    assert res.moyal_quad_hbar2_zero is True
    assert res.symplectic_err < 1.0e-14
    assert res.wigner_liouville_max_diff_96 < 1.0e-6
    assert 1.98 < res.wigner_liouville_p_fine < 2.02
    assert res.cv_singlet_min_w < -0.10 and res.cv_singlet_neg_vol_exact > 0.42
    assert res.gaussian_max_chsh_all_r <= 2.0 + 1.0e-7
    assert abs(res.sw_singlet_min_w - (-0.5)) < 1.0e-14
    assert res.sw_bell_thresh_min_w < -0.27


@pytest.mark.slow
def test_l648_native_2loop_lattice_qed_ward_and_b4_lock() -> None:
    """Verify L6.4.8: native 2-loop 6-block lattice QED Ward & B_4 speed lock (zero L6.4.0_EFT)."""
    res = verify_native_2loop_lattice_qed_ward_and_b4_lock()
    assert res.passed_all_assertions is True
    assert res.pos_inv_res < 1.0e-14
    assert res.fd_err_pi1_q0 < 1.0e-9 and res.fd_err_pi2_q0 < 1.0e-11
    assert res.fd_err_pi1_qt < 1.0e-9 and res.fd_err_pi2_qt < 1.0e-11
    assert res.fd_long_null_qt < 1.0e-12
    assert res.max_ward2 < 1.0e-15 and res.max_long_null < 1.0e-15
    assert res.max_b4_lock_err < 1.0e-14
    assert res.min_aniso_split > 1.0e-3
    assert res.tot_deriv_match_L4 < 1.0e-9
    assert res.per_err_L4 < 1.0e-14 and res.cont_mass_L4 < 1.0e-12
    assert res.polyakov_decay_4_to_8 < 0.05
    assert res.ze2_L4 > 0.0 and res.ze2_L6 > 0.0
    assert res.ward1_L8 < 1.0e-15


@pytest.mark.slow
def test_l735_hartle_thorne_iloveq_and_kerr_boltzmann_quenching() -> None:
    """Verify L7.3.5 & NG-IV.57: Hartle-Thorne I-Love-Q universal curves & s=0 Kerr Boltzmann quenching."""
    res = verify_hartle_thorne_iloveq_and_kerr_boltzmann_quenching()
    assert res.passed_all_assertions is True
    assert res.sym_ht_all_zero is True
    assert res.op_tid_res < 1.0e-14
    assert 3.90 < res.min_rk4_order and res.max_rk4_order < 4.10
    assert res.max_I_spread < 0.01 and res.max_Q_spread < 0.01
    assert 3.95 < res.bh_edge_I_bar < 4.15
    assert 0.98 < res.bh_edge_Q_bar < 1.05
    assert res.lam_bh_lim < 1.0e-9
    assert res.kerr_schrod_res_zero is True
    assert res.max_wronsk_err < 1.0e-13
    assert res.unitary_err_a0 < 1.0e-14 and res.det_err_a0 < 1.0e-14
    assert res.a0_passive is True
    assert res.all_lossless_unstable is True
    assert res.all_boltz_stable is True
    assert res.echo_survives is True
    assert res.max_boltz_loop_gain_all < 1.0
    assert res.min_r_boltz_at_qnm > 0.25
