"""Tests for Pillar 156 (Round 66 / Wave 6):
  - Target 1: Retirement of `L4.4.0_EFT` & `L6.4.0_EFT_COV_RENORM` (`11 -> 9` `POSTULATE_EFT`)
  - Target 2: Pure-BU `L5.2.13` Native 4D `O_h^D` BCC Fermion `MSbar` Matching & 4D `T_Vor x Z_T`
    Watson Tadpole + Governed `L5.2.9` Update
  - Target 3: Pure-BU `L7.1.6` 44-Band Optical UV Non-Thermalization (`NG-IV.121a`) & 3D FLRW
    Polycrystalline Grain Coarsening (`NG-IV.121b`)
  - Target 4: Pure-BU `L8.1.10` Dimensionless Cored-Condensate AQUAL Scale Separation +
    Governed `L8.9.2` SPARC Fork Classification (`NG-IV.121c`)
  - Offline Core Lean 4 v4.28.0 Section 48 (`[propext]` only, `50` `#print axioms`).
"""
from __future__ import annotations

import pytest

from pft5.dag_round66_postulate_retirement_native_bcc_tvor_matching_optical_uv_coarsening_and_halo_aqual import (
    run_round66_fast_smoke,
    run_round66_full,
)


def test_round66_fast_algebraic_and_lean4_smoke() -> None:
    res = run_round66_fast_smoke()
    assert res["passed_all_assertions"] is True
    assert res["lean_decl_present"] is True
    assert res["lean_zero_sorry"] is True
    assert res["lean_axioms_print_count"] >= 50
    assert res["sym_ok"] is True


@pytest.mark.slow
def test_round66_wave6_postulate_retirement_native_bcc_optical_uv_and_cored_aqual_closures() -> None:
    res = run_round66_full()
    assert res["passed_all_assertions"] is True
    assert res["nogo_ids_closed"] == ("NG-IV.121a", "NG-IV.121b", "NG-IV.121c", "NG-IV.121d")

    # Pillar 1: L4.4.0_EFT & L6.4.0_EFT_COV_RENORM retirement (strictly B_4-consistent)
    p1 = res["p1"]
    assert p1["p1_passed"] is True
    assert p1["b4_group_order"] == 384
    assert p1["b4_reynolds_err"] < 1e-13
    assert p1["max_nilp_3d"] < 1e-14
    assert p1["max_nilp_4d"] < 1e-14
    assert p1["max_str_4d"] < 1e-13
    assert 1.85 < p1["p_sakh_b4"] < 2.25
    assert 1.85 < p1["p_sakh_2d4"] < 2.25
    assert 4.80 < p1["lambda_uv_b4_dk"] < 5.10
    assert 5.40 < p1["lambda_uv_2d4_dk"] < 5.70
    assert p1["b4_ze_zb_err"] < 1e-14
    assert p1["f4_24cell_ze_zb_err"] < 1e-14
    assert 1.50 < p1["p_ueh_23"] < 2.25
    assert p1["ueh_rich_rel_err"] < 3e-3

    # Pillar 2A (Pure-BU L5.2.13) & Pillar 2B (Governed EFT L5.2.9)
    p2a = res["p2a"]
    assert p2a["p2a_passed"] is True
    assert p2a["ward_bcc_temp_6"] < 1e-14
    assert p2a["ward_bcc_offaxis_6"] < 1e-13
    assert p2a["trace_bcc_temp_6"] < 1e-14
    assert p2a["trace_bcc_sp_6"] < 1e-14
    assert p2a["delta_p1_prism_aniso"] > 0.0060
    assert p2a["decomp_2d4_err"] < 1e-15
    assert p2a["ward_2d4_temp_6"] < 1e-14
    assert p2a["ward_2d4_offaxis_6"] < 1e-14
    assert p2a["trace_2d4_err_6"] < 1e-14
    assert p2a["f4_24cell_ze_zb_err"] < 1e-14
    assert 0.0030 < p2a["p1_f_2d4_lin"] < 0.0040
    assert p2a["p1_2d4_lin_quad_diff"] < 2e-4
    assert p2a["max_hodge_block_err"] < 1e-13
    assert p2a["max_proj_err"] < 1e-12
    assert abs(p2a["ir_res_full"] - 1.0) < 1e-5
    assert abs(p2a["ir_res_ac4"] - 1.0) < 1e-5
    assert p2a["i_tad_tvor_ac4_rich"] < 0.154933 < p2a["i_tad_tvor_full16_rich"]
    assert p2a["delta_i_opt12"] > 0.10

    p2b = res["p2b"]
    assert p2b["p2b_passed"] is True
    assert 3.90 < p2b["p_rk4"] < 4.10
    assert p2b["rel_err_aem_mid"] < 0.005
    assert p2b["rel_err_as_mid"] < 0.020

    # Pillar 3 (Pure-BU L7.1.6): 44-band optical UV non-thermalization & 3D FLRW grain coarsening
    p3 = res["p3"]
    assert p3["p3_passed"] is True
    assert p3["min_opt_gap"] > 0.69
    assert p3["max_ac_subluminal_ratio"] <= 1.0 + 1e-12
    assert p3["ratio_quant_001"] < 1e-22
    assert p3["ratio_rj_001"] > 2e5
    assert p3["n_resonant_3wave"] == 0
    assert p3["lyapunov_strict"] is True
    assert p3["xi_ratio_32"] > 1.20
    assert p3["xi_ratio_pinned_ng121b"] < 0.95
    assert p3["d23_xi"] < p3["d12_xi"]
    assert p3["dt_err_xi_23"] < p3["dt_err_xi_12"]
    assert 0.85 < p3["p_dt_xi"] < 1.25
    assert p3["dt_rel_err_xi"] < 5e-3
    assert p3["l2_dt_24"] < 3e-3
    assert p3["wkb_margin_decades"] >= 15.0
    assert p3["haar_domains_1d_decades"] >= 25.0

    # Pillar 4A (Pure-BU L8.1.10) & Pillar 4B (Governed EFT L8.9.2 SPARC fork)
    p4a = res["p4a"]
    assert p4a["p4a_passed"] is True
    assert 1.80 < p4a["p_dimless"] < 2.40
    assert p4a["overshoots"][0.10] > 0.15
    assert p4a["overshoots"][1.00] < 0.03

    p4b = res["p4b"]
    assert p4b["p4b_passed"] is True
    assert p4b["rms_cored_aqual"] < 0.085
    assert p4b["rms_nfw_newt_ng121c"] > 0.20
    assert p4b["ddo_nfw_newt_outer_err_ng121c"] < -0.35
    assert p4b["rms_nfw_aqual_ng113c"] > 0.20
