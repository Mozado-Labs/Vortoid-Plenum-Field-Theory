"""DAG-facing wrapper for Wave 8 Stage 2 / Round 69 Closures
(`L5.2.15` `CERTIFIED_BU` & Upgraded Non-SUSY `L5.2.0b_EFT` / `L5.2.9_OPEN_ALPHA_EM`
`CONDITIONAL_EFT`, `NG-IV.124a/b`, Core Lean 4 §51).

Standalone wrapper (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from pft5._round69_triaxial_3gen_composite_split_spectrum_shamir_nonsusy_unification_and_phiS9_ewsb import (
    run_round69_fast_smoke_core,
    run_round69_full_core,
)


@dataclass(frozen=True)
class Round69FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    proj_ok: bool
    dim_ok: bool
    betas_exact: bool
    transmut_ok: bool
    b1_ps_str: List[str]
    b1_int_str: List[str]


@dataclass(frozen=True)
class Round69FullClosureResult:
    passed_all_assertions: bool
    nogo_ids_closed: Tuple[str, ...]
    lean_compiled: bool
    lean_propext_only: bool
    lean_axiom_print_count: int
    p1_dt_dt_pure: float
    p1_uncol_surviving_dt_dt: int
    p1_max_dt_landau_uncol: float
    p1_y_ir_bu_7mult: List[float]
    p1_p_rk4_bu: float
    p2_max_open_flat_err: float
    p2_slope_a5_12_14: float
    p2_sqrt_d2v_a5_ls12: float
    p2_d2v_cross_ls12: float
    p2_efolds_b4: float
    p2_p_rk4_dt: float
    p2_lam_uv_pure_bu: float
    p2_p_rk4_quart: float
    p3_d2f_base_l6: float
    p3_d2f_plus_phi_s9: float
    p3_d2f_int_nonsusy_33weyl: float
    p3_d2f_uv_ps_nonsusy_93weyl: float
    p4_p_rk4_eft: float
    p4_m_int_pev: float
    p4_aem0_bracket: Tuple[float, float]
    p4_aem0_midpoint: float
    p4_aem0_wil_lo: float
    p4_as_bracket: Tuple[float, float]
    p4_as_midpoint: float
    p4_s2w_bracket: Tuple[float, float]
    p4_s2w_midpoint: float
    p4_brackets_all_three: bool
    p4_min_score_nle6: float
    p4_lam_mint_for_pdg_mh: float
    p4_mh_bracket_gev: Tuple[float, float]
    p4_brackets_mh: bool
    p4_e_sph_gev: float
    p4_tau_p_planck_yr: float
    p4_d_e_pev_ecm: float
    p4_br_mu_e_gamma_pev: float
    p4_br_kl_mu_e_ps15: float


def verify_round69_fast_smoke() -> Round69FastSmokeResult:
    d = run_round69_fast_smoke_core()
    return Round69FastSmokeResult(**d)


def verify_round69_l5215_and_nonsusy_l520b_l529_closures(
    check_lean_compile: bool = False,
) -> Round69FullClosureResult:
    d = run_round69_full_core(check_lean_compile=check_lean_compile)
    lean, p1, p2, p3, p4 = d["lean"], d["p1"], d["p2"], d["p3"], d["p4"]
    return Round69FullClosureResult(
        passed_all_assertions=bool(d["passed_all_assertions"]),
        nogo_ids_closed=tuple(d["nogo_ids_closed"]),
        lean_compiled=bool(lean["lean_compiled"]),
        lean_propext_only=bool(lean["lean_propext_only"]),
        lean_axiom_print_count=int(lean["lean_axiom_print_count"]),
        p1_dt_dt_pure=float(p1["dt_dt_pure"]),
        p1_uncol_surviving_dt_dt=int(p1["uncol_surviving_dt_dt"]),
        p1_max_dt_landau_uncol=float(p1["max_dt_landau_uncol"]),
        p1_y_ir_bu_7mult=list(p1["y_ir_bu_7mult"]),
        p1_p_rk4_bu=float(p1["p_rk4_bu"]),
        p2_max_open_flat_err=float(p2["max_open_flat_err"]),
        p2_slope_a5_12_14=float(p2["slope_a5_12_14"]),
        p2_sqrt_d2v_a5_ls12=float(p2["sqrt_d2v_a5_ls12"]),
        p2_d2v_cross_ls12=float(p2["d2v_cross_ls12"]),
        p2_efolds_b4=float(p2["efolds_b4"]),
        p2_p_rk4_dt=float(p2["p_rk4_dt"]),
        p2_lam_uv_pure_bu=float(p2["lam_uv_at_dt13_pure_bu"]),
        p2_p_rk4_quart=float(p2["p_rk4_quart"]),
        p3_d2f_base_l6=float(p3["d2f_base_l6"]),
        p3_d2f_plus_phi_s9=float(p3["d2f_plus_phi_s9"]),
        p3_d2f_int_nonsusy_33weyl=float(p3["d2f_int_nonsusy_33weyl"]),
        p3_d2f_uv_ps_nonsusy_93weyl=float(p3["d2f_uv_ps_nonsusy_93weyl"]),
        p4_p_rk4_eft=float(p4["p_rk4_eft"]),
        p4_m_int_pev=float(p4["m_int_pev"]),
        p4_aem0_bracket=tuple(p4["aem0_bracket"]),
        p4_aem0_midpoint=float(p4["aem0_midpoint"]),
        p4_aem0_wil_lo=float(p4["aem0_wil_lo"]),
        p4_as_bracket=tuple(p4["as_bracket"]),
        p4_as_midpoint=float(p4["as_midpoint"]),
        p4_s2w_bracket=tuple(p4["s2w_bracket"]),
        p4_s2w_midpoint=float(p4["s2w_midpoint"]),
        p4_brackets_all_three=bool(p4["brackets_all_three"]),
        p4_min_score_nle6=float(p4["min_score_nle6"]),
        p4_lam_mint_for_pdg_mh=float(p4["lam_mint_for_pdg_mh"]),
        p4_mh_bracket_gev=tuple(p4["mh_bracket_gev"]),
        p4_brackets_mh=bool(p4["brackets_mh"]),
        p4_e_sph_gev=float(p4["e_sph_gev"]),
        p4_tau_p_planck_yr=float(p4["tau_p_planck_yr"]),
        p4_d_e_pev_ecm=float(p4["d_e_pev_ecm"]),
        p4_br_mu_e_gamma_pev=float(p4["br_mu_e_gamma_pev"]),
        p4_br_kl_mu_e_ps15=float(p4["br_kl_mu_e_ps15"]),
    )
