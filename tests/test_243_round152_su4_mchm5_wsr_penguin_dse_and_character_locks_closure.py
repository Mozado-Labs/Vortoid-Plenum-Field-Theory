"""Pytest suite for Round 152 (L5.2.35 / L5.2.35a_NOGO, Pathway D):
Exact First-Principles 4x4 Buras (Q_3..Q_6) Fierz-Penguin Right-Eigenvector RG,
WSR1 + WSR2 Vector-Axial Bootstrap Eliminating a_HLS = 2, 3-Site MCHM5 Degree-1 sin^2(theta)
Determinant & Cutoff-Free Cauchy Residue Theorems, Kink-Free Composite GL(4) 1D Radial
SU(4)_c Rainbow-Ladder DSE, and 2D_4^* Symanzik (1, -1/12) Jensen Variational Character MF.
"""
from __future__ import annotations

import pytest

from pft5.dag_round152_su4_mchm5_wsr_penguin_dse_and_character_locks_closure import (
    verify_round152_fast_smoke,
    verify_round152_full,
)

pytestmark = pytest.mark.slow


def test_round152_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_round152_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 17
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec134"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 142
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert p1["buras_nc3_nf5_err"] < 1.0e-14
    assert p1["eikonal_ward"] == 0
    assert abs(p1["dc2_4_4_to_6"] - 1.25) < 1.0e-15
    assert abs(p1["dc2_4_4_to_10s"] + 0.75) < 1.0e-15


def test_round152_l5235_full_su4_mchm5_wsr_penguin_dse_and_character_locks_closure() -> None:
    res = verify_round152_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True

    # Block A: 2D_4^* optical Green trace & 4x4 Buras matrix RG
    ba = p2["block_a_buras_and_2d4star"]
    assert ba["ok"] is True
    opt = ba["optical_2d4star"]
    assert opt["n_bonds"] == 12 and opt["n_triangles"] == 32 and opt["n_rhombi"] == 48
    assert opt["frame_ortho_err"] < 1.0e-14
    assert ba["bz_monotone"] is True
    assert ba["p_rk4_4x4"] > 3.95
    assert ba["err_128_4x4"] < 1.0e-11
    s1 = ba["stage1_by_mode"]
    assert s1["nf6_LR_2x2"] < s1["nf6_full_4x4"] < s1["nf0_exact_15_16"] < s1["diag_L5222"]

    # Block B: WSR1+WSR2 axial bootstrap & 3-pole / 6-pole Cauchy residues
    bb = p2["block_b_wsr_and_cauchy"]
    assert bb["ok"] is True
    assert 1.0 < bb["fv2_over_f2_3site_2res"] < bb["fv2_over_f2_3site_rho_m"] < bb["fv2_over_f2_f07"] < 2.0
    assert abs(bb["alpha_gauge_cauchy"] - 1.529374281657e-2) < 1.0e-12
    assert bb["alpha_gauge_err"] < 1.0e-14
    assert abs(bb["alpha_top_cauchy"] + 1.925288114013e-2) < 1.0e-11
    assert bb["alpha_top_err"] < 1.0e-11
    assert bb["v_top_cw_diff"] < 5.0e-11
    assert bb["v_top_cut_2e4_diff"] < 1.0e-8

    # Block C: Composite GL(4) confining SU(4)_c DSE
    bc = p2["block_c_su4_dse"]
    assert bc["ok"] is True
    assert bc["p_sigma0"] > 7.0
    assert bc["p_f_ps"] > 4.5
    assert bc["drift_32_64_sig"] < 5.0e-8
    assert abs(bc["confining_conv"]["64"]["ratio"] - 3.0041608146) < 1.0e-6

    # Block D: SU(4) 3D Weyl-chamber Peter-Weyl & 2D_4^* Jensen MF
    bd = p2["block_d_character_mf"]
    assert bd["ok"] is True
    assert abs(bd["haar_norm"] - 1.0) < 1.0e-13
    assert bd["max_peter_weyl_orth_err"] < 1.0e-14
    assert abs(bd["beta_c_mf"] - 8.3886035225) < 1.0e-7
    assert bd["p_tri_jump_at_beta_c"] > 0.50

    # Pillar 3: Sharp no-go milestones NG-IV.204a & NG-IV.204b
    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng204a_passed"] is True
    assert p3["subcrit_ratio_lo"] > 13.0
    assert max(p3["subcrit_sig0"].values()) < 1.0e-15
    assert p3["a_hls2_wsr1_breach"] == 1.0
    assert p3["ng204b_passed"] is True
    assert p3["mac_delta_c2"]["4_4_to_10s"] == -0.75
    assert p3["wsr_fv2_kappa_shift"] == 0.0
    assert p3["vtop_kappa125_ratio"] > 2.0

    # Pillar 4 (quarantined in L5.2.24b_EFT clause 14)
    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT"
    assert p4["clause"] == 14
    assert p4["f07_gates_passed"] == 12
    assert abs(p4["mf_vs_f07"]["16"]["rel_err_pct"]) < 2.0
    assert abs(p4["mf_vs_f07"]["24"]["rel_err_pct"]) < 0.5
    assert abs(p4["mf_vs_f07"]["32"]["rel_err_pct"]) < 1.0
    assert p4["bare_16_rel_err_pct"] < -29.0
    assert all(r["in_l5222_subband"] and r["all3_enclosed"] for r in p4["m_int_modes"].values())
    assert p4["ksrf_sum_2l_mev"][1] < p4["desi_dr2_max_mev"] < p4["hls_a2_sum_2l_mev"][0]
