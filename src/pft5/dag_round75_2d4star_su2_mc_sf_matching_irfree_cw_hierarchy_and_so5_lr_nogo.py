"""Thin DAG Dataclass Wrapper for Wave 11 Stage 3B / Round 75 (`L5.2.18` `CERTIFIED_BU`
Narrowing `L5.2.0b_EFT`, `NG-IV.128d/e`, Core Lean 4 §57).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round75_2d4star_su2_mc_sf_matching_irfree_cw_hierarchy_and_so5_lr_nogo import (
    run_round75_fast_smoke,
    run_round75_full_core,
    verify_zero_exploratory_imports,
)


@dataclass(frozen=True)
class Round75FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    ratio_rho_over_tri_l6: float
    frac_lm_landau_l6: float
    frac_hf_unimp_l6: float
    ir_free_ok: bool
    sig15_cw_ratio: float
    nda1_ratio: float
    cw_vs_nda1_rel_diff: float
    d2_twin_zero: bool
    d2_top_coll_zero: bool


@dataclass(frozen=True)
class Round75FullResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, ...]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    # Pillar 1
    p1_i_landau_z4_cal: float
    p1_min_kmat_eig: float
    p1_f_tri_fin: float
    p1_f_rho_fin: float
    p1_i_landau_fin: float
    p1_f_2b_fin: float
    p1_ratio_rho_over_tri: float
    p1_frac_lm_landau: float
    p1_frac_lm_landau_sym: float
    p1_frac_hf_unimp: float
    p1_mc_staple_err: float
    p1_mc_b8_p_tri: float
    p1_mc_b8_p_rho: float
    p1_mc_b8_rel_err: float
    p1_sf_stokes_err: float
    p1_sf_stationarity_err: float
    p1_sf_envelope_err: float
    p1_sf_cartan_zero_err: float
    p1_sf_min_pos_ev: float
    p1_sf_xi_diff: float
    # Pillar 2
    p2_ir_free_ok: bool
    p2_sig15_cw_ratio: float
    p2_nda1_ratio: float
    p2_nda2_ratio: float
    p2_cw_vs_nda1_rel_diff: float
    # Pillar 3
    p3_d2_twin_zero: bool
    p3_d2_top_coll_zero: bool
    # Pillar 4 (quarantined EFT)
    p4_ptri_bond_all3: bool
    p4_ptri_vol_all3: bool
    p4_landau_bond_all3: bool
    p4_landau_aem_window: Tuple[float, float]
    p4_landau_sym_bond_all3: bool
    p4_landau_sym_vol_all3: bool
    p4_hf_bond_all3: bool
    p4_cw_d6_bond_all3: bool
    p4_cw_d6_vol_all3: bool
    p4_nda1_d6_bond_all3: bool
    p4_nda1_d6_vol_all3: bool
    p4_nda2_d6_bond_all3: bool
    p4_island_bond_all3_and_d6: Tuple[int, int]
    p4_island_vol_all3_and_d6: Tuple[int, int]
    p4_m_t_ll_gev: float
    p4_m_t_mpw_gev: float


def verify_round75_fast_smoke() -> Round75FastSmokeResult:
    d = run_round75_fast_smoke()
    return Round75FastSmokeResult(
        passed_all_assertions=d["passed_all_assertions"],
        zero_exploratory_imports=d["zero_exploratory_imports"],
        lean_decl_present=d["lean"]["lean_decl_present"],
        lean_zero_sorry=d["lean"]["lean_zero_sorry"],
        lean_axiom_print_count=d["lean"]["lean_axiom_print_count"],
        ratio_rho_over_tri_l6=d["bl6"]["ratio_rho_over_tri"],
        frac_lm_landau_l6=d["bl6"]["frac_lm_landau"],
        frac_hf_unimp_l6=d["bl6"]["frac_hf_unimp"],
        ir_free_ok=d["p2"]["ir_free_ok"],
        sig15_cw_ratio=d["p2"]["sig15_cw_ratio"],
        nda1_ratio=d["p2"]["nda1_ratio"],
        cw_vs_nda1_rel_diff=d["p2"]["cw_vs_nda1_rel_diff"],
        d2_twin_zero=d["p3"]["d2_twin_zero"],
        d2_top_coll_zero=d["p3"]["d2_top_coll_zero"],
    )


def verify_round75_l5218_closures(check_lean_compile: bool = True) -> Round75FullResult:
    d = run_round75_full_core(check_lean_compile=check_lean_compile)
    p1, p2, p3, p4 = d["p1"], d["p2"], d["p3"], d["p4"]
    bl, mc, sf = p1["bloch"], p1["mc"], p1["sf"]
    return Round75FullResult(
        passed_all_assertions=d["passed_all_assertions"],
        zero_exploratory_imports=d["zero_exploratory_imports"],
        nogo_ids_closed=d["nogo_ids_closed"],
        lean_compiled=d["lean"]["lean_compiled"],
        lean_propext_only=d["lean"]["lean_propext_only"],
        lean_zero_warnings=d["lean"]["lean_zero_warnings"],
        lean_axiom_print_count=d["lean"]["lean_axiom_print_count"],
        p1_i_landau_z4_cal=bl["i_landau_z4_cal"],
        p1_min_kmat_eig=bl["min_kmat_eig"],
        p1_f_tri_fin=bl["f_tri_fin"],
        p1_f_rho_fin=bl["f_rho_fin"],
        p1_i_landau_fin=bl["i_landau_fin"],
        p1_f_2b_fin=bl["f_2b_fin"],
        p1_ratio_rho_over_tri=bl["ratio_rho_over_tri"],
        p1_frac_lm_landau=bl["frac_lm_landau"],
        p1_frac_lm_landau_sym=bl["frac_lm_landau_sym"],
        p1_frac_hf_unimp=bl["frac_hf_unimp"],
        p1_mc_staple_err=mc["staple_err"],
        p1_mc_b8_p_tri=mc["by_beta"][8.0]["p_tri"],
        p1_mc_b8_p_rho=mc["by_beta"][8.0]["p_rho"],
        p1_mc_b8_rel_err=p1["mc_b8_rel_err"],
        p1_sf_stokes_err=sf["stokes_err"],
        p1_sf_stationarity_err=sf["stationarity_err"],
        p1_sf_envelope_err=sf["envelope_err"],
        p1_sf_cartan_zero_err=sf["cartan_zero_mode_err"],
        p1_sf_min_pos_ev=sf["min_pos_ev"],
        p1_sf_xi_diff=sf["xi_diff_sf"],
        p2_ir_free_ok=p2["ir_free_ok"],
        p2_sig15_cw_ratio=p2["sig15_cw_ratio"],
        p2_nda1_ratio=p2["nda1_ratio"],
        p2_nda2_ratio=p2["nda2_ratio"],
        p2_cw_vs_nda1_rel_diff=p2["cw_vs_nda1_rel_diff"],
        p3_d2_twin_zero=p3["d2_twin_zero"],
        p3_d2_top_coll_zero=p3["d2_top_coll_zero"],
        p4_ptri_bond_all3=p4["sch_ptri_bond"]["all3"],
        p4_ptri_vol_all3=p4["sch_ptri_vol"]["all3"],
        p4_landau_bond_all3=p4["sch_landau_bond"]["all3"],
        p4_landau_aem_window=p4["sch_landau_bond"]["aem"],
        p4_landau_sym_bond_all3=p4["sch_landau_sym_bond"]["all3"],
        p4_landau_sym_vol_all3=p4["sch_landau_sym_vol"]["all3"],
        p4_hf_bond_all3=p4["sch_hf_bond"]["all3"],
        p4_cw_d6_bond_all3=p4["cw_d6_bond_all3"],
        p4_cw_d6_vol_all3=p4["cw_d6_vol_all3"],
        p4_nda1_d6_bond_all3=p4["nda1_d6_bond_all3"],
        p4_nda1_d6_vol_all3=p4["nda1_d6_vol_all3"],
        p4_nda2_d6_bond_all3=p4["nda2_d6_bond_all3"],
        p4_island_bond_all3_and_d6=p4["island_bond_all3_and_d6"],
        p4_island_vol_all3_and_d6=p4["island_vol_all3_and_d6"],
        p4_m_t_ll_gev=p4["m_t_ll_gev"],
        p4_m_t_mpw_gev=p4["m_t_mpw_gev"],
    )
