"""Thin DAG Dataclass Wrapper for Wave 12 Stage 3A / Round 76 (`L4.4.15` `CERTIFIED_BU`
Narrowing `L4.4.0b_EFT`, `NG-IV.129a/b`, Core Lean 4 §58).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round76_dual_unitary_lightcone_nogo_and_exact_creutz_character_eb_symmetry import (
    run_round76_fast_smoke,
    run_round76_full_core,
    verify_zero_exploratory_imports,
)


@dataclass(frozen=True)
class Round76FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sympy_du_exact: bool
    sympy_frob_at_pi4_zero: bool
    sympy_frob_at_zero_val: int
    sympy_z3_char_exact: bool
    cj_k2_causal_err: float
    cj_k4_causal_err: float
    cj_k4_kms_diff: float
    min_bessel_u1: float
    creutz_b06_herm_rel: float
    creutz_b06_lam_min: float
    creutz_b06_eb_diff: float
    ks_b06_eb_diff: float


@dataclass(frozen=True)
class Round76FullResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, ...]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    # Pillar 1 (NG-IV.129a + Choi-Jamiolkowski / OS bridge)
    p1_sympy_du_exact: bool
    p1_sympy_z3_char_exact: bool
    p1_du_unit_err: float
    p1_du_dual_err: float
    p1_du_max_interior: float
    p1_du_max_lightray: float
    p1_du_auto_max: float
    p1_sub_unit_err: float
    p1_sub_dual_err: float
    p1_sub_max_interior: float
    p1_sub_auto_min: float
    p1_cj_k2_causal_err: float
    p1_cj_k4_causal_err: float
    p1_cj_k2_kms_diff: float
    p1_cj_k4_kms_diff: float
    # Pillar 2 (Exact Creutz E <-> B symmetry vs NG-IV.129b Gaussian KS)
    p2_min_bessel_u1: float
    p2_max_herm_rel: float
    p2_min_lam: float
    p2_max_unit_err: float
    p2_max_eb_creutz: float
    p2_min_eb_ks: float
    p2_max_eb_ks: float


def verify_round76_fast_smoke() -> Round76FastSmokeResult:
    d = run_round76_fast_smoke()
    b06 = d["p2_fast"]["by_beta"][0.6]
    return Round76FastSmokeResult(
        passed_all_assertions=d["passed_all_assertions"],
        zero_exploratory_imports=d["zero_exploratory_imports"],
        lean_decl_present=d["lean"]["lean_decl_present"],
        lean_zero_sorry=d["lean"]["lean_zero_sorry"],
        lean_axiom_print_count=d["lean"]["lean_axiom_print_count"],
        sympy_du_exact=d["sym"]["sympy_du_exact"],
        sympy_frob_at_pi4_zero=d["sym"]["sympy_frob_at_pi4_zero"],
        sympy_frob_at_zero_val=d["sym"]["sympy_frob_at_zero_val"],
        sympy_z3_char_exact=d["sym"]["sympy_z3_char_exact"],
        cj_k2_causal_err=d["cj"][2]["causal_err"],
        cj_k4_causal_err=d["cj"][4]["causal_err"],
        cj_k4_kms_diff=d["cj"][4]["kms_norm_diff"],
        min_bessel_u1=d["p2_fast"]["min_bessel_u1"],
        creutz_b06_herm_rel=b06["herm_rel"],
        creutz_b06_lam_min=b06["lam_min"],
        creutz_b06_eb_diff=b06["eb_diff_creutz"],
        ks_b06_eb_diff=b06["eb_diff_ks"],
    )


def verify_round76_l4415_closures(check_lean_compile: bool = True) -> Round76FullResult:
    d = run_round76_full_core(check_lean_compile=check_lean_compile)
    p1, p2 = d["p1"], d["p2"]
    return Round76FullResult(
        passed_all_assertions=d["passed_all_assertions"],
        zero_exploratory_imports=d["zero_exploratory_imports"],
        nogo_ids_closed=d["nogo_ids_closed"],
        lean_compiled=d["lean"]["lean_compiled"],
        lean_propext_only=d["lean"]["lean_propext_only"],
        lean_zero_warnings=d["lean"]["lean_zero_warnings"],
        lean_axiom_print_count=d["lean"]["lean_axiom_print_count"],
        p1_sympy_du_exact=p1["sym"]["sympy_du_exact"],
        p1_sympy_z3_char_exact=p1["sym"]["sympy_z3_char_exact"],
        p1_du_unit_err=p1["du_unit_err"],
        p1_du_dual_err=p1["du_dual_err"],
        p1_du_max_interior=p1["du_max_interior"],
        p1_du_max_lightray=p1["du_max_lightray"],
        p1_du_auto_max=max(p1["du_auto_by_step"]),
        p1_sub_unit_err=p1["sub_unit_err"],
        p1_sub_dual_err=p1["sub_dual_err"],
        p1_sub_max_interior=p1["sub_max_interior"],
        p1_sub_auto_min=min(p1["sub_auto_by_step"]),
        p1_cj_k2_causal_err=p1["cj"][2]["causal_err"],
        p1_cj_k4_causal_err=p1["cj"][4]["causal_err"],
        p1_cj_k2_kms_diff=p1["cj"][2]["kms_norm_diff"],
        p1_cj_k4_kms_diff=p1["cj"][4]["kms_norm_diff"],
        p2_min_bessel_u1=p2["min_bessel_u1"],
        p2_max_herm_rel=p2["max_herm_rel"],
        p2_min_lam=p2["min_lam"],
        p2_max_unit_err=p2["max_unit_err"],
        p2_max_eb_creutz=p2["max_eb_creutz"],
        p2_min_eb_ks=p2["min_eb_ks"],
        p2_max_eb_ks=p2["max_eb_ks"],
    )
