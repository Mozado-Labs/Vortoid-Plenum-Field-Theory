"""VPFT Wave 14 / Round 80 DAG Wrapper (`L5.2.21` `CERTIFIED_BU` & Retirement of
`L5.2.0b_EFT` into Derived `CONDITIONAL_EFT` Factorization Bridge, `POSTULATE_EFT: 7 -> 6`,
`NG-IV.131a/b`, Core Lean 4 §62).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round80_su4_cabibbo_marinari_mc_oh_ps_alignment_3site_wsr_ewsb_and_l520b_bridge import (
    run_round80_fast_smoke,
    run_round80_full_core,
)


@dataclass(frozen=True)
class Round80FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    p2_n_a1g: int
    p2_sm_tr4: float
    p2_color_tr4: float
    p2_iso_tr4: float
    p2_t3zero_tr4: float
    p2_sm_gluon_mass_tr: float
    p2_min_opt_ev_12: float
    p2_c6_uv_1opt: float
    p3_wsr1_3site_zero: bool
    p3_wsr2_3site_zero: bool
    p3_det_3site_ok: bool
    p3_wsr1_2site_rho_ok: bool
    p3_wsr1_2site_unequal_ok: bool
    p3_gauge_uv_inv_err: float
    p3_th_star_dimless: float
    p3_mh_over_mt_dimless: float
    p3_mt1_over_f: float
    p3_mrho_over_f: float


@dataclass(frozen=True)
class Round80FullResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, str]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    p1_c1_tri_su4_l4: float
    p1_hc_sigma_b16: float
    p1_c2_tri_su4_wmean: float
    p1_c2_tri_over_c1_sq: float
    p1_c2_rho_su4_wmean: float
    p1_max_or_ds_err: float
    p1_max_staple_err: float
    p2_n_a1g: int
    p2_sm_tr4: float
    p2_c6_uv_1opt: float
    p3_wsr1_3site_zero: bool
    p3_wsr2_3site_zero: bool
    p3_gauge_uv_inv_err: float
    p3_mh_over_mt_dimless: float
    p4_rg_mc_direct_all3: bool
    p4_rg_env_plus_all3: bool
    p4_rg_env_minus_all3: bool
    p4_da4_mc_direct: float
    p4_a_uv_half_width: float
    p4_v_ew_pred: float
    p4_v_rel_err: float
    p4_m_t_pred: float
    p4_mt_rel_err: float
    p4_m_h_pred: float
    p4_mh_rel_err: float
    p4_m_t1_pred: float
    p4_m_rho_pred: float


def verify_round80_fast_smoke() -> Round80FastSmokeResult:
    d = run_round80_fast_smoke(check_lean_compile=False)
    lean, p2, p3 = d["lean"], d["pillar2"], d["pillar3"]
    tr = p2["traces"]
    return Round80FastSmokeResult(
        passed_all_assertions=bool(d["passed"]),
        zero_exploratory_imports=bool(d["ast_ok"]),
        lean_decl_present=bool(lean["decl_present"]),
        lean_zero_sorry=bool(lean["zero_sorry"]),
        lean_axiom_print_count=int(lean["axiom_print_count"]),
        p2_n_a1g=int(p2["n_a1g"]),
        p2_sm_tr4=float(tr["SM_44_plus"][2]),
        p2_color_tr4=float(tr["Color_1110_plus"][2]),
        p2_iso_tr4=float(tr["Iso_1111_plus"][2]),
        p2_t3zero_tr4=float(tr["SM_44_T3zero"][2]),
        p2_sm_gluon_mass_tr=float(tr["SM_44_plus"][3]),
        p2_min_opt_ev_12=float(p2["min_opt_ev_12"]),
        p2_c6_uv_1opt=float(p2["c6_uv_1opt"]),
        p3_wsr1_3site_zero=bool(p3["wsr1_3site_zero"]),
        p3_wsr2_3site_zero=bool(p3["wsr2_3site_zero"]),
        p3_det_3site_ok=bool(p3["det_3site_ok"]),
        p3_wsr1_2site_rho_ok=bool(p3["wsr1_2site_rho_ok"]),
        p3_wsr1_2site_unequal_ok=bool(p3["wsr1_2site_unequal_ok"]),
        p3_gauge_uv_inv_err=float(p3["gauge_uv_inv_err"]),
        p3_th_star_dimless=float(p3["th_star_dimless"]),
        p3_mh_over_mt_dimless=float(p3["mh_over_mt_dimless"]),
        p3_mt1_over_f=float(p3["mt1_over_f"]),
        p3_mrho_over_f=float(p3["mrho_over_f"]),
    )


def verify_round80_l5221_and_l520b_bridge(check_lean_compile: bool = True) -> Round80FullResult:
    d = run_round80_full_core(check_lean_compile=check_lean_compile)
    lean, p1, p2, p3, p4 = d["lean"], d["pillar1"], d["pillar2"], d["pillar3"], d["pillar4"]
    return Round80FullResult(
        passed_all_assertions=bool(d["passed"]),
        zero_exploratory_imports=bool(d["ast_ok"]),
        nogo_ids_closed=("NG-IV.131a", "NG-IV.131b"),
        lean_compiled=bool(lean["lean_compiled"]),
        lean_propext_only=bool(lean["lean_propext_only"]),
        lean_zero_warnings=bool(lean["lean_zero_warnings"]),
        lean_axiom_print_count=int(lean["axiom_print_count"]),
        p1_c1_tri_su4_l4=float(p1["c1_tri_su4_l4"]),
        p1_hc_sigma_b16=float(p1["hc_sigma_b16"]),
        p1_c2_tri_su4_wmean=float(p1["c2_tri_su4_wmean"]),
        p1_c2_tri_over_c1_sq=float(p1["c2_tri_over_c1_sq"]),
        p1_c2_rho_su4_wmean=float(p1["c2_rho_su4_wmean"]),
        p1_max_or_ds_err=float(p1["max_or_ds_err"]),
        p1_max_staple_err=float(p1["max_staple_err"]),
        p2_n_a1g=int(p2["n_a1g"]),
        p2_sm_tr4=float(p2["traces"]["SM_44_plus"][2]),
        p2_c6_uv_1opt=float(p2["c6_uv_1opt"]),
        p3_wsr1_3site_zero=bool(p3["wsr1_3site_zero"]),
        p3_wsr2_3site_zero=bool(p3["wsr2_3site_zero"]),
        p3_gauge_uv_inv_err=float(p3["gauge_uv_inv_err"]),
        p3_mh_over_mt_dimless=float(p3["mh_over_mt_dimless"]),
        p4_rg_mc_direct_all3=bool(p4["rg_mc_direct"]["all3"]),
        p4_rg_env_plus_all3=bool(p4["rg_env_plus"]["all3"]),
        p4_rg_env_minus_all3=bool(p4["rg_env_minus"]["all3"]),
        p4_da4_mc_direct=float(p4["rg_mc_direct"]["da4"]),
        p4_a_uv_half_width=float(p4["a_uv_half_width"]),
        p4_v_ew_pred=float(p4["v_ew_pred"]),
        p4_v_rel_err=float(p4["v_rel_err"]),
        p4_m_t_pred=float(p4["m_t_pred"]),
        p4_mt_rel_err=float(p4["mt_rel_err"]),
        p4_m_h_pred=float(p4["m_h_pred"]),
        p4_mh_rel_err=float(p4["mh_rel_err"]),
        p4_m_t1_pred=float(p4["m_t1_pred"]),
        p4_m_rho_pred=float(p4["m_rho_pred"]),
    )
