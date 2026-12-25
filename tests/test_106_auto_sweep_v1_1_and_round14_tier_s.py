"""Tests for Pillar 106: Sweep Engine v1.1 Upgrades & Round 14 Tier-S Closures (L4.3.9a, L4.4.9a, L1.1.9a, L5.3.3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pft5.auto_sweep_engine import run_autonomous_sweep
from pft5.dag_round14_tier_s_closures import (
    verify_laguerre_seam_shape_obstruction_and_brazovskii_shell,
    verify_oh_2site_smg_real_kd_5d_domain_wall_and_double_cover_nogo,
    verify_tvor4d_48simplex_simplicial_ecr_and_matter,
    verify_tvor_1loop_interspecies_liv_and_b4_control,
)
from pft5.operator_bank import (
    get_default_bank,
    tvor4d_48simplex_ecr_nullity,
    tvor_h_kd_real_52,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_auto_sweep_v1_1_dedup_memory_and_frontier_bank() -> None:
    """Verify v1.1 operator bank (32+ ops, 25+ invariants), real skew K_phys, projector dedup, and --exclude-known."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 32
    assert len(bank.invariants) >= 25

    # Fixed operator_bank.tvor_h_kd_real_52(0) must be purely real skew-symmetric (K_phys = d - d^dag)
    k0 = tvor_h_kd_real_52((0.0, 0.0, 0.0), r1=2.0)
    assert float(np.max(np.abs(np.imag(k0)))) < 1e-15
    assert float(np.max(np.abs(k0.T + k0))) < 1e-15

    # 48-simplex Lorentzian signature & 288 exact SO+(1,3) gauge nullity
    ecr48 = tvor4d_48simplex_ecr_nullity(1.0)
    assert ecr48["n_simplices"] == 48
    assert ecr48["n_lorentzian_simplices"] == 48
    assert ecr48["n_lorentz_gauge_params"] == 288
    assert ecr48["so13_gauge_invariance_err"] < 1e-13

    # Verify projector deduplication collapses GV Casimir duplicates & exclude_known (up to R13) isolates novel v1.1 hits
    rep_all = run_autonomous_sweep(
        profile="quick", max_depth=3, project_root=PROJECT_ROOT, exclude_known=False, known_up_to_round=13
    )
    rep_novel = run_autonomous_sweep(
        profile="quick", max_depth=3, project_root=PROJECT_ROOT, exclude_known=True, known_up_to_round=13
    )
    assert rep_novel["n_hits"] < rep_all["n_hits"]
    assert rep_novel["n_known_hits"] == 0
    assert rep_novel["n_hits"] >= 4
    novel_kernels = {h["kernel"] for h in rep_novel["hits"]}
    assert "TVOR4D_48SIMPLEX_ECR" in novel_kernels
    assert "TVOR_REAL_KD_SINGLE_TASTE_OH" in novel_kernels
    assert "SMG_2SITE_HPAIR_GAP" in novel_kernels
    assert "BRAZOVSKII_BCC_SHELL_LOCK" in novel_kernels
    # Projector dedup eliminates duplicate GV.SU3_ODD_CASIMIR / GV.SU2_BIP_CASIMIR algebraic hits
    alg_ops = [tuple(h["operators"]) for h in rep_all["hits"] if h["kernel"].startswith("ALGEBRA_")]
    assert not any("GV.SU3_ODD_CASIMIR" in ops or "GV.SU2_BIP_CASIMIR" in ops for ops in alg_ops)


@pytest.mark.slow
def test_l439a_tvor4d_48simplex_simplicial_ecr_and_matter() -> None:
    """Verify L4.3.9a closure: 48-simplex Lorentzian ECR, 288 SO+(1,3) nullity, H_16/H_32 Morse, & O(d_K^2) convergence."""
    res = verify_tvor4d_48simplex_simplicial_ecr_and_matter()
    assert res.h16_morse_index == 1
    assert res.h32_morse_index == 2
    assert res.max_gw_speed_err < 1e-5
    assert res.max_gw_pol_split < 1e-12
    assert res.p_tegr_3grid >= 1.95
    assert res.p_em_3grid >= 1.95
    assert res.p_dirac_3grid >= 1.95
    assert res.p_tot_3grid >= 1.95
    assert res.p_ecr_4_8 >= 1.90
    assert res.p_ecr_8_16 >= 1.95
    assert all(v < 0.0 for v in res.ecr_signed_densities)
    assert res.exact_ecr_signed < 0.0
    assert abs(res.ecr_signed_densities[-1] - res.exact_ecr_signed) / abs(res.exact_ecr_signed) < 0.01


@pytest.mark.slow
def test_l449a_tvor_1loop_interspecies_liv_and_b4_control() -> None:
    """Verify L4.4.9a closure & NG-IV.34: 3-grid Ward-exact 1-loop photon/KD LIV, Betti splitting, Witten STr, & B_4 control."""
    res = verify_tvor_1loop_interspecies_liv_and_b4_control()
    assert res.svd_recon_err < 1e-13
    assert res.peierls_ward_err < 1e-14
    assert res.r3_oh_iso_err < 1e-15
    assert res.r2_oh_iso_err < 1e-15
    # 3-grid Richardson convergence < 1% drift and non-zero pure-QED obstruction (NG-IV.34)
    assert res.r3_mismatch_drift < 0.01
    assert res.r2_mismatch_drift < 0.01
    assert abs(res.r3_mismatch_rich) > 0.15
    assert abs(res.r2_mismatch_rich) > 0.15
    # Exact 1+3+3+1 Betti-grade radiative splitting inside P_8 persists into IR m = 0.25
    assert res.r3_p8_grade_spread > 0.45
    assert res.r2_p8_grade_spread > 0.45
    assert res.r2_m025_p8_grade_spread > 0.40
    assert 0.95 < res.qed_uv_log_ratio < 1.15
    # Witten 26<->26 exact cancellation vs 4D B_4 24-cell exact speed locking
    assert res.max_witten_str_pow < 1e-11
    assert res.max_witten_str_log < 1e-13
    assert res.b4_24cell_mismatch < 1e-11


@pytest.mark.slow
def test_l119a_laguerre_seam_shape_and_brazovskii_shell() -> None:
    """Verify L1.1.9a closure & NG-IV.35: Kantorovich DOF exhaustion, L0 idler root, SymPy Brazovskii, & 3D PDE."""
    res = verify_laguerre_seam_shape_obstruction_and_brazovskii_shell()
    assert res.vol_err_22 < 1e-12
    assert res.vol_err_23 < 1e-12
    assert res.lam_min_perp_22 > 1.0
    assert res.lam_min_perp_23 > 1.0
    # NG-IV.35 quantized Gamma_0 benchmark lower bounds
    assert res.dshape_q_23_max > 0.20
    assert res.dshape_m_23_max > 0.20
    assert res.dshape_d_23_max > 0.45
    # Continuum-divisible L0 idler match
    assert res.sympy_idler_res == 0
    assert res.l0_matched_res_q < 1e-14
    assert res.l0_matched_res_m < 1e-14
    assert res.l0_matched_res_d < 1e-14
    # SymPy Brazovskii & Woltjer-Beltrami helicity-hyperenstrophy exact residuals
    assert res.sympy_braz_res == 0
    assert res.sympy_wb_res == 0
    assert res.sympy_cardano_alg_res == 0
    assert res.sympy_g110_lock_res == 0
    assert res.sympy_am_16_45_res == 0
    assert res.helical_cubic_num_err < 1e-13
    # 2-grid (16^3, 24^3) seeded Swift-Hohenberg BCC Bragg lock
    assert res.sh_monotone_both is True
    assert res.bcc_bragg_frac_16 > 0.99
    assert res.bcc_bragg_frac_24 > 0.99
    assert res.mesh_drift_16_24 < 1e-4


@pytest.mark.slow
def test_l533_oh_2site_smg_real_kd_domain_wall_and_double_cover_nogo() -> None:
    """Verify L5.3.3 & NG-IV.36: 12,870-state 2-site H_pair SMG, 48-O_h U_52 & K_phys, 5D Shamir DW, & double-cover no-go."""
    res = verify_oh_2site_smg_real_kd_5d_domain_wall_and_double_cover_nogo()
    assert res.passed_all_assertions is True
    assert res.tvor_k_phys_imag_err < 1e-15
    assert res.tvor_k_phys_skew_err < 1e-15
    assert res.ir_skew_u1_dim_48oh == 0
    assert res.n_u52_oh_elements == 48
