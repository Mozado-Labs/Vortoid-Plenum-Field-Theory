"""DAG verification wrapper for Wave 13 Stage 3B / Round 79 (`L5.2.20` `CERTIFIED_BU`
Narrowing `L5.2.0b_EFT` while Keeping `POSTULATE_EFT == 7`: `su(4)_c` Two-Cartan-Root
Quartic Lock `kappa_UV === 1/4` vs. `NG-IV.130b`, 2-Site `MCHM5` Obstruction `NG-IV.130c`
vs. 100% UV-Finite 3-Site Bipartite `V_+ <-> V_-` `SO(5)/SO(4)` Collective Top
Factorization, & Mean-Field Homogenization Equivalence + 2-Volume `L in {4, 6}` Overrelaxed
4D Compact-SU(2) MC on `2D_4^*` Symanzik `(1,-1/12)`, Core Lean 4 §61).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round79_su4_cartan_root_quartic_3site_bipartite_mchm5_and_2vol_2d4star_su2_mc import (
    run_round79_fast_smoke_core,
    run_round79_full_core,
)


@dataclass(frozen=True)
class Round79FastSmokeSummary:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    p1_kap_22: float
    p1_kap_haar: float
    p1_kap_su2_triad: float
    p1_t_cross_22: float
    p1_ratio_22: float
    p2_sympy_2site_tr2_zero: bool
    p2_sympy_2site_tr4_exact: bool
    p2_sympy_3site_tr2_zero: bool
    p2_sympy_3site_tr4_zero: bool
    p2_min_mh_over_mt_2site: float
    p2_uv_cutoff_invariance_err: float
    p2_mh_over_mt_3site: float
    p3_sympy_homog_ok: bool
    p3_c1_tri_l4: float
    p3_c1_tri_l6: float


@dataclass(frozen=True)
class Round79FullSummary:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, ...]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    p1_kap_22: float
    p1_t_cross_22: float
    p1_ratio_22: float
    p1_rel_diff_nda: float
    p2_sympy_3site_tr2_zero: bool
    p2_sympy_3site_tr4_zero: bool
    p2_min_mh_over_mt_2site: float
    p2_uv_cutoff_invariance_err: float
    p2_mh_over_mt_3site: float
    p3_sympy_homog_ok: bool
    p3_c1_tri_l4: float
    p3_c1_tri_l6: float
    p3_l4_c2_tri: float
    p3_l6_c2_tri: float
    p3_l6_c2_rho: float
    p3_z_l4_l6: float
    p4_f_ew_gev: float
    p4_m_t_pred: float
    p4_m_t1_pred: float
    p4_m_h_pred: float
    p4_mt_rel_err: float
    p4_mh_rel_err: float
    p4_tuning_3site: float
    p4_aem_rel_shift_l6: float
    p4_bond_l6_all3: bool


def verify_round79_fast_smoke() -> Round79FastSmokeSummary:
    res = run_round79_fast_smoke_core()
    lean, p1, p2, p3 = res["lean"], res["p1"], res["p2"], res["p3"]
    return Round79FastSmokeSummary(
        passed_all_assertions=bool(res["passed"]),
        zero_exploratory_imports=bool(res["zero_exploratory_imports"]),
        lean_decl_present=bool(lean["lean_decl_present"]),
        lean_zero_sorry=bool(lean["lean_zero_sorry"]),
        lean_axiom_print_count=int(lean["lean_axiom_print_count"]),
        p1_kap_22=float(p1["kap_22"]),
        p1_kap_haar=float(p1["kap_haar"]),
        p1_kap_su2_triad=float(p1["kap_su2_triad"]),
        p1_t_cross_22=float(p1["t_cross_22"]),
        p1_ratio_22=float(p1["ratio_22"]),
        p2_sympy_2site_tr2_zero=bool(p2["sympy_2site_tr2_zero"]),
        p2_sympy_2site_tr4_exact=bool(p2["sympy_2site_tr4_exact"]),
        p2_sympy_3site_tr2_zero=bool(p2["sympy_3site_tr2_zero"]),
        p2_sympy_3site_tr4_zero=bool(p2["sympy_3site_tr4_zero"]),
        p2_min_mh_over_mt_2site=float(p2["min_mh_over_mt_2site"]),
        p2_uv_cutoff_invariance_err=float(p2["uv_cutoff_invariance_err"]),
        p2_mh_over_mt_3site=float(p2["mh_over_mt_3site"]),
        p3_sympy_homog_ok=bool(p3["sympy_homog_ok"]),
        p3_c1_tri_l4=float(p3["c1_tri_l4"]),
        p3_c1_tri_l6=float(p3["c1_tri_l6"]),
    )


def verify_round79_l5220_cartan_3site_and_2vol_mc(
    check_lean_compile: bool = True,
) -> Round79FullSummary:
    res = run_round79_full_core(check_lean_compile=check_lean_compile)
    lean, p1, p2, p3, p4 = res["lean"], res["p1"], res["p2"], res["p3"], res["p4"]
    return Round79FullSummary(
        passed_all_assertions=bool(res["passed"]),
        zero_exploratory_imports=bool(res["zero_exploratory_imports"]),
        nogo_ids_closed=("NG-IV.130b", "NG-IV.130c"),
        lean_compiled=bool(lean["lean_compiled"]),
        lean_propext_only=bool(lean["lean_propext_only"]),
        lean_zero_warnings=bool(lean["lean_zero_warnings"]),
        lean_axiom_print_count=int(lean["lean_axiom_print_count"]),
        p1_kap_22=float(p1["kap_22"]),
        p1_t_cross_22=float(p1["t_cross_22"]),
        p1_ratio_22=float(p1["ratio_22"]),
        p1_rel_diff_nda=float(p1["rel_diff_nda"]),
        p2_sympy_3site_tr2_zero=bool(p2["sympy_3site_tr2_zero"]),
        p2_sympy_3site_tr4_zero=bool(p2["sympy_3site_tr4_zero"]),
        p2_min_mh_over_mt_2site=float(p2["min_mh_over_mt_2site"]),
        p2_uv_cutoff_invariance_err=float(p2["uv_cutoff_invariance_err"]),
        p2_mh_over_mt_3site=float(p2["mh_over_mt_3site"]),
        p3_sympy_homog_ok=bool(p3["sympy_homog_ok"]),
        p3_c1_tri_l4=float(p3["c1_tri_l4"]),
        p3_c1_tri_l6=float(p3["c1_tri_l6"]),
        p3_l4_c2_tri=float(p3["l4"]["c2_tri"]),
        p3_l6_c2_tri=float(p3["l6"]["c2_tri"]),
        p3_l6_c2_rho=float(p3["l6"]["c2_rho"]),
        p3_z_l4_l6=float(p3["z_l4_l6"]),
        p4_f_ew_gev=float(p4["f_ew_gev"]),
        p4_m_t_pred=float(p4["m_t_pred"]),
        p4_m_t1_pred=float(p4["m_t1_pred"]),
        p4_m_h_pred=float(p4["m_h_pred"]),
        p4_mt_rel_err=float(p4["mt_rel_err"]),
        p4_mh_rel_err=float(p4["mh_rel_err"]),
        p4_tuning_3site=float(p4["tuning_3site"]),
        p4_aem_rel_shift_l6=float(p4["aem_rel_shift_l6"]),
        p4_bond_l6_all3=bool(p4["rg_bond_l6"]["all3"]),
    )
