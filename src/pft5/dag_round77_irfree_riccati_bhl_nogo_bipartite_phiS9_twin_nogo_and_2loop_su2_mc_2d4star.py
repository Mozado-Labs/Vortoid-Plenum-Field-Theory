"""Thin DAG Dataclass Wrapper for Wave 12 Stage 3B / Round 77 (`L5.2.19` `CERTIFIED_BU`
Narrowing `L5.2.0b_EFT`, `NG-IV.129c/d`, Core Lean 4 §59).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round77_irfree_riccati_bhl_nogo_bipartite_phiS9_twin_nogo_and_2loop_su2_mc_2d4star import (
    run_round77_fast_smoke,
    run_round77_full_core,
    verify_zero_exploratory_imports,
)


@dataclass(frozen=True)
class Round77FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sympy_riccati_exact: bool
    sympy_antideriv_exact: bool
    disc_riccati: int
    disc_beta_lam: int
    t_an_k25: float
    t_an_k50: float
    rel_err_k25: float
    bhl_cross_count: int
    b1_unif_exact: bool
    b2_locks_f_eq_vew: bool
    b3_top_quad_cancel: bool
    b3_top_ewsb_quartic_exact: bool
    c1_tri_l4: float
    c1_rho_l4: float


@dataclass(frozen=True)
class Round77FullResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, ...]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    # Pillar 1 (NG-IV.129c)
    p1_disc_riccati: int
    p1_disc_beta_lam: int
    p1_t_an_k25: float
    p1_t_an_k50: float
    p1_rel_err_k25: float
    p1_rel_err_k50: float
    p1_k50_no_cross_above_25: bool
    p1_bhl_cross_count: int
    p1_box_l8_m13: float
    p1_max_box_drift: float
    # Pillar 2 (NG-IV.129d)
    p2_b1_unif_exact: bool
    p2_b2_theta_flat: bool
    p2_b2_locks_f_eq_vew: bool
    p2_b3_top_quad_cancel: bool
    p2_b3_top_ewsb_quartic_exact: bool
    # Pillar 3 (Overrelaxed 2-loop MC)
    p3_z4_c2_wmean: float
    p3_z4_c2_wse: float
    p3_d4_c1_tri_l4: float
    p3_d4_c1_rho_l4: float
    p3_d4_c1_tri_sq: float
    p3_d4_or_action_err: float
    p3_d4_or_group_id_err: float
    p3_d4_hot_cold_sigma_tri: float
    p3_d4_c2_tri_wmean: float
    p3_d4_c2_tri_wse: float
    p3_d4_c2_rho_wmean: float
    p3_d4_c2_rho_wse: float
    # Pillar 4 (Quarantined EFT)
    p4_mu_cw_k50_gev: float
    p4_mc2_bond_all3: bool
    p4_mc2_vol_all3: bool
    p4_rel_shift_aem_bond: float


def verify_round77_fast_smoke() -> Round77FastSmokeResult:
    d = run_round77_fast_smoke()
    p1, p2 = d["p1"], d["p2"]
    return Round77FastSmokeResult(
        passed_all_assertions=d["passed_all_assertions"],
        zero_exploratory_imports=d["zero_exploratory_imports"],
        lean_decl_present=d["lean"]["lean_decl_present"],
        lean_zero_sorry=d["lean"]["lean_zero_sorry"],
        lean_axiom_print_count=d["lean"]["lean_axiom_print_count"],
        sympy_riccati_exact=p1["sympy_riccati_exact"],
        sympy_antideriv_exact=p1["sympy_antideriv_exact"],
        disc_riccati=p1["disc_riccati"],
        disc_beta_lam=p1["disc_beta_lam"],
        t_an_k25=p1["t_an_k25"],
        t_an_k50=p1["t_an_k50"],
        rel_err_k25=p1["rel_err_k25"],
        bhl_cross_count=p1["bhl_cross_count"],
        b1_unif_exact=p2["b1_unif_exact"],
        b2_locks_f_eq_vew=p2["b2_locks_f_eq_vew"],
        b3_top_quad_cancel=p2["b3_top_quad_cancel"],
        b3_top_ewsb_quartic_exact=p2["b3_top_ewsb_quartic_exact"],
        c1_tri_l4=d["c1_tri_l4"],
        c1_rho_l4=d["c1_rho_l4"],
    )


def verify_round77_l5219_closures(check_lean_compile: bool = True) -> Round77FullResult:
    d = run_round77_full_core(check_lean_compile=check_lean_compile)
    p1, p2, p3, p4 = d["p1"], d["p2"], d["p3"], d["p4"]
    z4, d4 = p3["z4"], p3["d4"]
    return Round77FullResult(
        passed_all_assertions=d["passed_all_assertions"],
        zero_exploratory_imports=d["zero_exploratory_imports"],
        nogo_ids_closed=d["nogo_ids_closed"],
        lean_compiled=d["lean"]["lean_compiled"],
        lean_propext_only=d["lean"]["lean_propext_only"],
        lean_zero_warnings=d["lean"]["lean_zero_warnings"],
        lean_axiom_print_count=d["lean"]["lean_axiom_print_count"],
        p1_disc_riccati=p1["disc_riccati"],
        p1_disc_beta_lam=p1["disc_beta_lam"],
        p1_t_an_k25=p1["t_an_k25"],
        p1_t_an_k50=p1["t_an_k50"],
        p1_rel_err_k25=p1["rel_err_k25"],
        p1_rel_err_k50=p1["rel_err_k50"],
        p1_k50_no_cross_above_25=p1["k50_no_cross_above_25"],
        p1_bhl_cross_count=p1["bhl_cross_count"],
        p1_box_l8_m13=p1["box_l8"][1.3],
        p1_max_box_drift=p1["max_box_drift"],
        p2_b1_unif_exact=p2["b1_unif_exact"],
        p2_b2_theta_flat=p2["b2_theta_flat"],
        p2_b2_locks_f_eq_vew=p2["b2_locks_f_eq_vew"],
        p2_b3_top_quad_cancel=p2["b3_top_quad_cancel"],
        p2_b3_top_ewsb_quartic_exact=p2["b3_top_ewsb_quartic_exact"],
        p3_z4_c2_wmean=z4["c2_wmean"],
        p3_z4_c2_wse=z4["c2_wse"],
        p3_d4_c1_tri_l4=d4["c1_tri_l4"],
        p3_d4_c1_rho_l4=d4["c1_rho_l4"],
        p3_d4_c1_tri_sq=d4["c1_tri_sq"],
        p3_d4_or_action_err=d4["or_action_err"],
        p3_d4_or_group_id_err=d4["or_group_id_err"],
        p3_d4_hot_cold_sigma_tri=d4["hot_cold_sigma_tri"],
        p3_d4_c2_tri_wmean=d4["c2_tri_wmean"],
        p3_d4_c2_tri_wse=d4["c2_tri_wse"],
        p3_d4_c2_rho_wmean=d4["c2_rho_wmean"],
        p3_d4_c2_rho_wse=d4["c2_rho_wse"],
        p4_mu_cw_k50_gev=p4["mu_cw_k50_gev"],
        p4_mc2_bond_all3=p4["mc2_bond"]["all3"],
        p4_mc2_vol_all3=p4["mc2_vol"]["all3"],
        p4_rel_shift_aem_bond=p4["rel_shift_aem_bond"],
    )
