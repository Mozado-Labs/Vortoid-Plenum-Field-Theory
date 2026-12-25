"""VPFT Round 81 DAG Wrapper (`L5.2.22` `CERTIFIED_BU`, Sharpening Derived Bridge
`L5.2.0b_EFT` [`POSTULATE_EFT == 6`], `NG-IV.132a/b`, Core Lean 4 §63).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round81_3site_ope_ksrf_oblique_s_twostage_fierz_rg_and_pendleton_ross_so5_splitting import (
    run_round81_fast_smoke,
    run_round81_full_core,
)


@dataclass(frozen=True)
class Round81FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    p1_wsr1_res_zero: bool
    p1_wsr2_res_zero: bool
    p1_svz_q6_ok: bool
    p1_s_over_xi_ok: bool
    p1_gr_ksrf_n8: float
    p1_gr_ksrf_n6: float
    p1_gr_fesr_n8: float
    p1_s_tc_min: float
    p1_s_pngb_max: float
    p2_frame_ortho_err: float
    p2_rg_sympy_ok: bool
    p2_stage1_rk4_err: float
    p2_rk4_2loop_order_p: float
    p2_eta_cond_2stage: float
    p2_c6_ir_lo: float
    p2_c6_ir_hi: float
    p3_pr_ode_ok: bool
    p3_pr_spread_u8: float
    p3_deg_mh_over_mt_max: float
    p3_mh_mt_ope_dimless: float
    p3_delta_bg_max: float


@dataclass(frozen=True)
class Round81FullResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, str]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    p1_wsr1_res_zero: bool
    p1_wsr2_res_zero: bool
    p1_svz_q6_ok: bool
    p1_s_over_xi_ok: bool
    p1_gr_ksrf_n6: float
    p1_gr_fesr_n8: float
    p1_s_tc_min: float
    p1_s_pngb_max: float
    p2_tr_gopt: float
    p2_stage1_rk4_err: float
    p2_rk4_2loop_order_p: float
    p2_eta_q6_uv_ps: float
    p2_eta_m_ps_int: float
    p2_eta_cond_2stage: float
    p2_c6_ir_lo: float
    p2_c6_ir_hi: float
    p3_pr_ode_ok: bool
    p3_pr_spread_u8: float
    p3_pr_spread_u15: float
    p3_deg_tr1_to_4_zero: bool
    p3_deg_tr5_exact_ok: bool
    p3_split_tr1_to_2_zero: bool
    p3_split_tr3_exact_ok: bool
    p3_deg_mh_over_mt_max: float
    p3_mh_mt_ope_dimless: float
    p3_delta_bg_max: float
    p3_delta_bg_over_inv_xi: float
    p4_m_int_lo_pev: float
    p4_m_int_hi_pev: float
    p4_m_int_geom_pev: float
    p4_m_int_bench_enclosed: bool
    p4_rg_hi_all3: bool
    p4_rg_geom_all3: bool
    p4_rg_bench_all3: bool
    p4_s_tree_ksrf6: float
    p4_s_tree_fesr8: float
    p4_s_tc_fesr8: float
    p4_v_ew_ope_pred: float
    p4_m_t_ope_pred: float
    p4_m_h_ope_pred: float
    p4_m_t1_ope_pred: float
    p4_m_rho_ope_pred: float
    p4_v_rel_err: float
    p4_mt_rel_err: float
    p4_mh_rel_err: float


def verify_round81_fast_smoke() -> Round81FastSmokeResult:
    d = run_round81_fast_smoke(check_lean_compile=False)
    lean, p1, p2, p3 = d["lean"], d["pillar1"], d["pillar2"], d["pillar3"]
    return Round81FastSmokeResult(
        passed_all_assertions=bool(d["passed"]),
        zero_exploratory_imports=bool(d["ast_ok"]),
        lean_decl_present=bool(lean["decl_present"]),
        lean_zero_sorry=bool(lean["zero_sorry"]),
        lean_axiom_print_count=int(lean["axiom_print_count"]),
        p1_wsr1_res_zero=bool(p1["wsr1_res_zero"]),
        p1_wsr2_res_zero=bool(p1["wsr2_res_zero"]),
        p1_svz_q6_ok=bool(p1["svz_q6_ok"]),
        p1_s_over_xi_ok=bool(p1["s_over_xi_ok"]),
        p1_gr_ksrf_n8=float(p1["gr_ksrf_n8"]),
        p1_gr_ksrf_n6=float(p1["gr_ksrf_n6"]),
        p1_gr_fesr_n8=float(p1["gr_fesr_n8"]),
        p1_s_tc_min=float(p1["s_tc_min"]),
        p1_s_pngb_max=float(p1["s_pngb_max"]),
        p2_frame_ortho_err=float(p2["frame_ortho_err"]),
        p2_rg_sympy_ok=bool(p2["rg_sympy_ok"]),
        p2_stage1_rk4_err=float(p2["stage1_rk4_err"]),
        p2_rk4_2loop_order_p=float(p2["rk4_2loop_order_p"]),
        p2_eta_cond_2stage=float(p2["eta_cond_2stage"]),
        p2_c6_ir_lo=float(p2["c6_ir_lo"]),
        p2_c6_ir_hi=float(p2["c6_ir_hi"]),
        p3_pr_ode_ok=bool(p3["pr_ode_ok"]),
        p3_pr_spread_u8=float(p3["pr_spread_u8"]),
        p3_deg_mh_over_mt_max=float(p3["deg_mh_over_mt_max"]),
        p3_mh_mt_ope_dimless=float(p3["mh_mt_ope_dimless"]),
        p3_delta_bg_max=float(p3["delta_bg_max"]),
    )


def verify_round81_l5222_ope_fierz_and_so5_splitting(
    check_lean_compile: bool = True,
) -> Round81FullResult:
    d = run_round81_full_core(check_lean_compile=check_lean_compile)
    lean, p1, p2, p3, p4 = d["lean"], d["pillar1"], d["pillar2"], d["pillar3"], d["pillar4"]
    return Round81FullResult(
        passed_all_assertions=bool(d["passed"]),
        zero_exploratory_imports=bool(d["ast_ok"]),
        nogo_ids_closed=("NG-IV.132a", "NG-IV.132b"),
        lean_compiled=bool(lean["lean_compiled"]),
        lean_propext_only=bool(lean["lean_propext_only"]),
        lean_zero_warnings=bool(lean["lean_zero_warnings"]),
        lean_axiom_print_count=int(lean["axiom_print_count"]),
        p1_wsr1_res_zero=bool(p1["wsr1_res_zero"]),
        p1_wsr2_res_zero=bool(p1["wsr2_res_zero"]),
        p1_svz_q6_ok=bool(p1["svz_q6_ok"]),
        p1_s_over_xi_ok=bool(p1["s_over_xi_ok"]),
        p1_gr_ksrf_n6=float(p1["gr_ksrf_n6"]),
        p1_gr_fesr_n8=float(p1["gr_fesr_n8"]),
        p1_s_tc_min=float(p1["s_tc_min"]),
        p1_s_pngb_max=float(p1["s_pngb_max"]),
        p2_tr_gopt=float(p2["tr_gopt"]),
        p2_stage1_rk4_err=float(p2["stage1_rk4_err"]),
        p2_rk4_2loop_order_p=float(p2["rk4_2loop_order_p"]),
        p2_eta_q6_uv_ps=float(p2["eta_q6_uv_ps"]),
        p2_eta_m_ps_int=float(p2["eta_m_ps_int"]),
        p2_eta_cond_2stage=float(p2["eta_cond_2stage"]),
        p2_c6_ir_lo=float(p2["c6_ir_lo"]),
        p2_c6_ir_hi=float(p2["c6_ir_hi"]),
        p3_pr_ode_ok=bool(p3["pr_ode_ok"]),
        p3_pr_spread_u8=float(p3["pr_spread_u8"]),
        p3_pr_spread_u15=float(p3["pr_spread_u15"]),
        p3_deg_tr1_to_4_zero=bool(p3["deg_tr1_to_4_zero"]),
        p3_deg_tr5_exact_ok=bool(p3["deg_tr5_exact_ok"]),
        p3_split_tr1_to_2_zero=bool(p3["split_tr1_to_2_zero"]),
        p3_split_tr3_exact_ok=bool(p3["split_tr3_exact_ok"]),
        p3_deg_mh_over_mt_max=float(p3["deg_mh_over_mt_max"]),
        p3_mh_mt_ope_dimless=float(p3["mh_mt_ope_dimless"]),
        p3_delta_bg_max=float(p3["delta_bg_max"]),
        p3_delta_bg_over_inv_xi=float(p3["delta_bg_over_inv_xi"]),
        p4_m_int_lo_pev=float(p4["m_int_lo_pev"]),
        p4_m_int_hi_pev=float(p4["m_int_hi_pev"]),
        p4_m_int_geom_pev=float(p4["m_int_geom_pev"]),
        p4_m_int_bench_enclosed=bool(p4["m_int_bench_enclosed"]),
        p4_rg_hi_all3=bool(p4["rg_hi_all3"]),
        p4_rg_geom_all3=bool(p4["rg_geom_all3"]),
        p4_rg_bench_all3=bool(p4["rg_bench_all3"]),
        p4_s_tree_ksrf6=float(p4["s_tree_ksrf6"]),
        p4_s_tree_fesr8=float(p4["s_tree_fesr8"]),
        p4_s_tc_fesr8=float(p4["s_tc_fesr8"]),
        p4_v_ew_ope_pred=float(p4["v_ew_ope_pred"]),
        p4_m_t_ope_pred=float(p4["m_t_ope_pred"]),
        p4_m_h_ope_pred=float(p4["m_h_ope_pred"]),
        p4_m_t1_ope_pred=float(p4["m_t1_ope_pred"]),
        p4_m_rho_ope_pred=float(p4["m_rho_ope_pred"]),
        p4_v_rel_err=float(p4["v_rel_err"]),
        p4_mt_rel_err=float(p4["mt_rel_err"]),
        p4_mh_rel_err=float(p4["mh_rel_err"]),
    )
