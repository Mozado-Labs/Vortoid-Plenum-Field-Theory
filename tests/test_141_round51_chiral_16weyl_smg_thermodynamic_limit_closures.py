"""Round 51 Pytest Suite — Campaign Z8 (`L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER` `CERTIFIED_BU`)."""
from __future__ import annotations

import pytest

from pft5.dag_round51_chiral_16weyl_smg_thermodynamic_limit_closures import (
    run_round51_fast_smoke,
    verify_l531_chiral_16weyl_smg_thermodynamic_limit_closures,
)


def test_round51_fast_algebraic_and_lean4_smoke() -> None:
    """Fast unmarked Spin(10) -> G_SM algebraic & offline Lean 4 §33 smoke check (< 0.3s)."""
    res = run_round51_fast_smoke()
    assert res["passed_all_assertions"] is True
    assert res["lean_decl_present"] is True
    assert res["lean_zero_sorry"] is True
    assert res["lean_axioms_print_count"] >= 35
    assert res["sym_err"] < 1e-14
    assert res["cliff_diag_err"] < 1e-14
    assert res["sm_equiv_err"] < 1e-13
    assert res["y_multiset_err"] < 1e-12
    assert res["n_ps_gens"] == 21
    assert res["n_sm_gens"] == 12


@pytest.mark.slow
def test_l531_chiral_16weyl_smg_thermodynamic_limit_closures() -> None:
    """Full 4-pillar pure-BU verification backing `L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER`."""
    res = verify_l531_chiral_16weyl_smg_thermodynamic_limit_closures()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.lean_axioms_print_count >= 35

    p1 = res.raw["pillar1_spin10_and_nogo106a"]
    p2 = res.raw["pillar2_kato_4site_and_o10_mc"]
    p3 = res.raw["pillar3_double_scaling_and_nogo106b"]
    p4 = res.raw["pillar4_local_gsm_bdg_and_nogo106c"]

    # Pillar 1 & NG-IV.106a
    assert p1["sym_err"] < 1e-14
    assert p1["cliff_err"] < 1e-14
    assert res.spin10_cov_err < 1e-14
    assert p1["sm_comm_err"] < 1e-14
    assert p1["y_multiset_err"] < 1e-12
    assert p1["max_16weyl_anom"] < 1e-14
    assert p1["ps_equiv_err"] < 1e-13
    assert res.sm_equiv_err < 1e-13
    assert p1["sm_bdg_cov_err"] < 1e-13
    assert p1["proper_2o_count"] == 48
    assert res.oh2_equiv_err < 1e-14
    assert p1["pf_skew_err"] < 1e-14
    assert abs(p1["pf_norm_sq_min"] - 1.0) < 1e-12
    assert p1["nogo106a_sym_ll_rank"] == 0
    assert p1["nogo106a_sym_ql_rank"] == 0
    assert p1["nogo106a_sym_qlll_rank"] == 0
    assert p1["nogo106a_s3_interp_min_gap"] < 1e-12
    assert abs(p1["s9_homotopy_min_sv"] - 1.0) < 1e-12

    # Pillar 2: Kato-Cluster, 4-site zero-dimer ED, & 4D O(10) MC
    assert p2["max_gauge_norm_drift"] < 1e-13
    assert p2["kato_gap_at_20"] > 3.0
    assert p2["dim_n8"] == 12870
    assert p2["dim_n7"] == 11440
    assert res.delta_neut_g0 < 1e-9
    assert p2["delta_sp_g0"] < 1e-9
    assert res.delta_neut_g4 > 5.0
    assert res.delta_sp_g4 > 8.0
    assert p2["max_dens_dev_g4"] < 1e-10
    assert p2["max_offdiag_vev_g4"] < 1e-10
    assert p2["spin_singlet_err_g4"] < 1e-10
    assert 0.76 < res.kappa_c_large_n < 0.78
    assert p2["pms_mc"][5]["mean_m2"] < p2["pms_mc"][4]["mean_m2"] < p2["pms_mc"][3]["mean_m2"]
    assert res.pms_m_l5 < 0.15
    assert res.fm_m_l5 > 0.60

    # Pillar 3: Double scaling (L_s, L) & NG-IV.106b
    assert p3["full_1536_vs_red_phys_err"] < 1e-11
    assert res.m_res_ls14 < 1e-8
    assert p3["m_res_ratio_6_to_14"] > 1e5
    assert res.delta_mir_ls14 > 1.0
    assert p3["nogo106b_bulk_phys_gap"] > 0.50
    assert p3["nogo106b_ymir0_mir_gap"] < 1e-12
    assert res.sigma_min_l4 > 0.45
    assert p3["disorder_vev_avg"][4] < p3["disorder_vev_avg"][3] < p3["disorder_vev_avg"][2]

    # Pillar 4: Full 1024-dim locally gauged G_SM 5D BdG & NG-IV.106c
    assert p4["bdg_dim"] == 1024
    assert p4["herm_err"] < 1e-14
    assert p4["unitary_conj_err"] < 1e-13
    assert res.bdg_sv_gauge_err < 1e-11
    assert p4["logdet_invariance_err"] < 1e-11
    assert res.phys_left_chiral_asym > 0.90
    assert p4["mir_min_ev"] > 0.50
    assert res.pms_gauge_mass_trace == 0.0
    assert p4["nogo106c_fm_color_broken_bosons"] == 5
    assert p4["nogo106c_fm_ew_broken_bosons"] == 3
    assert res.nogo106c_fm_gen_trace > 0.55
