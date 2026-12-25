"""Tests for Pillar 113: Sweep Engine v1.8 Upgrades & Round 21 Closures
(L1.2.3, L4.4.6, L6.2.6 + NG-IV.58, NG-IV.59, NG-IV.60)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round21_3d_shamir_bicrystal_and_spacetime_bell_closures import (
    verify_3d_supercell_intracell_shamir_and_floquet_liv,
    verify_polycrystalline_bicrystal_cohomology_and_kr_seam,
    verify_spacetime_bell_dichotomy_bg_memory_and_horizon_gate4,
)
from pft5.operator_bank import get_default_bank

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_8_bank_and_round20_memory() -> None:
    """Verify v1.8 bank (57+ ops, 50+ invariants), R20 memory exclusion, and 3 novel v1.8 frontier hits."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 57
    assert len(bank.invariants) >= 50

    rep_novel = run_autonomous_sweep(
        profile="quick",
        max_depth=3,
        project_root=PROJECT_ROOT,
        exclude_known=True,
        known_up_to_round=20,
    )
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 3
    kernels = {h["kernel"] for h in rep_novel["hits"]}
    for r20_k in (
        "KUHN4D_DEWITT_HARMONIC_FACTORIZATION",
        "SHAMIR_5D_DW_GLOBAL_OS_POSITIVITY",
        "WERNER_SINGLET_WIGNER_NEGATIVITY_BELL",
    ):
        assert r20_k not in kernels
    for r21_k in (
        "GV_12VORTOID_INTRACELL_SHAMIR_POSITIVITY",
        "SEAM_VORONOI_IRREGULAR_CELL_BIANCHI_CYCLE",
        "SCHWINGER_KELDYSH_CTP_SINGLET_ISOTROPY",
    ):
        assert r21_k in kernels


@pytest.mark.slow
def test_l123_polycrystalline_bicrystal_cohomology_and_kr_seam() -> None:
    """Verify L1.2.3: 9/9 periodic rotated BCC Voronoi bicrystals, Z_2 Bianchi, Hodge orthogonality, & KR linking."""
    res = verify_polycrystalline_bicrystal_cohomology_and_kr_seam()
    assert res.passed_all_assertions is True
    assert res.n_bicrystal_configs == 9
    assert res.all_chi_zero is True
    assert res.all_nilpotency_exact_zero is True
    assert res.all_betti_1331_R_and_F2 is True
    assert res.all_irreg_frac_gt_half is True
    assert res.min_irreg_frac > 0.50 and res.max_irreg_frac <= 1.0
    assert res.total_irregular_cells_z2_closed == "251/251"
    assert res.worst_del_vol_rel_err < 1.0e-14
    assert res.worst_vor_vol_rel_err < 1.0e-14
    assert res.worst_p_cycle_idem_err < 1.0e-13
    assert abs(res.seam_prism_trace - 6.0) < 1.0e-13
    assert res.seam_prism_idem_err < 1.0e-14
    assert res.seam_prism_bianchi_z2_max == 0
    assert res.worst_hodge_orthogonality_geom < 1.0e-14
    assert res.worst_hodge_orthogonality_idler_pm40 < 1.0e-14
    assert res.worst_cohomology_class_shift_err < 1.0e-12
    assert res.min_linking_order_p >= 3.9 and res.max_linking_order_p <= 4.1
    assert res.max_linking_err_N256 < 1.0e-8
    assert abs(res.dipole_ols_slope - (-3.0)) < 1.0e-2
    assert abs(res.linking_scale_invariance_slope) < 1.0e-7


@pytest.mark.slow
def test_l446_3d_supercell_intracell_shamir_and_floquet_liv() -> None:
    """Verify L4.4.6 & NG-IV.58: 0 extra spatial dims, L_s=12 intra-cell Shamir, smooth BCC Floquet, & Z^3xR LIV no-go."""
    res = verify_3d_supercell_intracell_shamir_and_floquet_liv()
    assert res.passed_all_assertions is True
    assert res.extra_spatial_dimensions == 0
    assert res.d2d_mirror_err < 1.0e-14
    assert res.bipartite_odd_shear_cancel_err < 1.0e-14
    assert res.oh_48_port_isotropy_err < 1.0e-13
    assert res.f4_24cell_bank_max_err < 1.0e-14
    assert res.n_intracell_modes_ls == 12
    assert res.ks_independence_err == 0.0
    assert res.non_nn_realspace_residual < 1.0e-15
    assert res.b4_384_equivariance_err < 1.0e-13
    assert res.gv_12vortoid_a12_bank_max_err < 1.0e-14
    assert res.gv_12vortoid_a12_j12_inv_err < 1.0e-14
    assert res.shamir_transfer_48_bank_rel_err < 1.0e-13
    assert res.shamir_transfer_48_min_eig > 0.10
    assert res.shamir_transfer_48_max_det_err < 1.0e-12
    assert res.m_res_m08_ls12 < 1.0e-8
    assert res.gw_defect_m10_ls12 < 1.0e-10
    assert res.schur_polar_err_ls12 < 1.0e-14
    assert res.alpha_overlap_decay > 2.0
    assert abs(res.alpha_mres_decay - math.log(5.0)) < 1.0e-3
    assert res.quantum_n8_mu0_max_dO_dt < 1.0e-14
    assert res.clebsch_clock_max_phi_err < 1.0e-13
    assert 3.90 < res.clebsch_clock_3grid_p_rk4 < 4.15
    assert 3.95 < res.floquet_p_rk4_magnus < 4.05
    assert res.floquet_unitarity_err_nt128 < 1.0e-12
    assert res.floquet_ohd_96_equivariance_err < 1.0e-13
    assert res.floquet_acoustic_max_ceff_err < 1.0e-7
    assert res.floquet_strang_vs_trotter_bank_err < 1.0e-14
    assert res.floquet_2d4star_bank_err < 1.0e-14
    assert res.poisson_kummer_max_err < 1.0e-14
    assert res.quad_residue_max_err < 1.0e-15
    assert res.z3_x_r_ward_max_err < 1.0e-14
    assert res.z3_x_r_dc_nk6 < -5.40 and res.z3_x_r_dc_nk8 < -5.45 and res.z3_x_r_dc_nk12 < -5.50
    assert res.floquet_all_m_vs_z3r_dc_rel_err < 1.0e-10
    assert 0.25 < res.umklapp_m_nonzero_fraction_nk6 < 0.35
    assert res.z4_discrete_tick_abs_ze_minus_zb_L8 < 1.0e-15
    assert abs(res.z4_discrete_tick_dc_L8) < 1.0e-13


@pytest.mark.slow
def test_l626_spacetime_bell_dichotomy_bg_memory_and_horizon_gate4() -> None:
    """Verify L6.2.6, NG-IV.59, NG-IV.60: spacetime Bell dichotomy, Garg-Mermin & memory no-gos, FR duality, & Gate 4."""
    res = verify_spacetime_bell_dichotomy_bg_memory_and_horizon_gate4()
    assert res.passed_all_assertions is True
    assert abs(res.c1a_i_highs_lp_max_chsh - 2.0) < 1.0e-12
    assert res.c1a_i_max_signaling < 1.0e-14
    assert res.c1a_ii_sympy_crossratio_zero is True
    assert abs(res.c1a_ii_hall_I_min_bits - 0.0462738468534) < 1.0e-9
    assert abs(res.c1a_ii_hall_M_L1_min - (2.0 * math.sqrt(2.0) - 2.0) / 3.0) < 1.0e-12
    assert res.c1a_ii_balanced_I_bits > 0.080
    assert res.c1a_ii_balanced_M_L1 > 0.469
    assert res.c1a_ii_unbalanced_mean_signaling > 0.40 and res.c1a_ii_unbalanced_max_signaling > 0.80
    assert res.c1b_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.c1b_ctp_bank_mat_err < 1.0e-14
    assert res.c1b_max_signaling_err < 1.0e-14
    assert res.c1b_max_isotropic_corr_err < 1.0e-14
    assert res.c1b_max_S_chsh_err < 1.0e-14
    assert res.level3_m2_extra_spatial_dims == 0
    assert res.level3_m2_rat2_q_err < 1.0e-13
    assert res.level3_m2_gram_rank == 12
    assert res.level3_m2_hopf_hessian_bank_err < 1.0e-14
    assert abs(res.ng60a_16v_lp_max_S - 2.0) < 1.0e-12
    assert res.ng60a_fine_N_minus_lp_err < 1.0e-14
    assert abs(res.ng60a_garg_mermin_eta_exact - 2.0 * (math.sqrt(2.0) - 1.0)) < 1.0e-14
    assert res.ng60a_garg_mermin_eta_lp81_err < 1.0e-10
    assert res.ng60a_S_post_max_eta083 < 2.0 * math.sqrt(2.0)
    assert res.ng60b_min_rk4_order_p > 3.95
    assert res.ng60b_max_signaling_all_tau < 1.0e-14
    assert res.ng60b_max_abs_S_all_tau < 2.0
    assert res.fr_classification == "DIAGNOSTIC_COMPARISON_MODEL"
    assert abs(res.fr_singlet_abs_S - 2.0 * math.sqrt(2.0)) < 1.0e-13
    assert abs(res.fr_iso_triplet_W_min) < 1.0e-14
    assert abs(res.fr_iso_triplet_Q_husimi_min - (1.0 / 6.0)) < 1.0e-14
    assert abs(res.fr_iso_triplet_PT_min_eig - (1.0 / 6.0)) < 1.0e-14
    assert abs(res.fr_sw_duality_husimi_W_min - (-2.0)) < 1.0e-14
    assert abs(res.fr_sw_duality_husimi_E_min) < 1.0e-14
    assert abs(res.fr_sw_duality_interior_W_min - (-6.5)) < 1.0e-14
    assert abs(res.fr_sw_duality_interior_E_min - 0.5 * (1.0 - 1.0 / math.sqrt(3.0))) < 1.0e-12
    assert res.fr_sw_duality_husimi_S_err < 1.0e-13
    assert res.fr_sw_duality_interior_S_err < 1.0e-13
    assert res.gate4_nu_bulk == 0.0
    assert abs(res.gate4_trap_slope_Rsq - (-1.0)) < 1.0e-3
    assert res.gate4_trap_direct_current_err < 1.0e-14
    assert abs(res.gate4_box_slope_R - (-3.0)) < 1.0e-3
    assert abs(res.gate4_box_min_p_order - 2.0) < 1.0e-3
    assert res.gate4_cosmic_localized_exp > 1.8e52
    assert res.gate4_cosmic_rb87_gamma_s_inv < 1.0e-86
    assert res.gate4_cosmic_rb87_margin_decades > 68.0
