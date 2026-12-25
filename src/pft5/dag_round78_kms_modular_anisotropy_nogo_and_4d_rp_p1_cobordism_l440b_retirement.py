"""DAG verification wrapper for Wave 13 Stage 3A / Round 78 (`L4.4.16` `CERTIFIED_BU`,
5-Primitive 4D Reflection-Symmetric `(P1)` Unification, & 100% Retirement of `L4.4.0b_EFT`
[`POSTULATE_EFT: 8 -> 7`], Promoting `L4.4.0b_EFT`, `L4.4.0_EFT`,
`IMP.GR.SAKHAROV_HEAT_KERNEL`, and `L4.4.1` Sakharov-Volovik Induced Gravity to
Zero-Postulate `CERTIFIED_BU` / `IMPORT_VALID_BU`, `NG-IV.130a`, Core Lean 4 §60).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round78_kms_modular_anisotropy_nogo_and_4d_rp_p1_cobordism_l440b_retirement import (
    run_round78_fast_smoke_core,
    run_round78_full_core,
)


@dataclass(frozen=True)
class Round78FastSmokeSummary:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    p1_n_states: int
    p1_max_rho_frob_diff: float
    p1_max_eb_creutz: float
    p1_max_eb_ks: float
    p2_sympy_gram_exact: bool
    p2_am_order_ok: bool
    p2_b4_reynolds_err: float
    p2_max_u_err: float
    p3_all_5x5_independent: bool


@dataclass(frozen=True)
class Round78FullSummary:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, ...]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    p1_n_states: int
    p1_min_svn: float
    p1_max_rho_frob_diff: float
    p1_max_ps_gs_diff: float
    p1_max_eb_creutz: float
    p1_max_eb_ks: float
    p2_sympy_gram_exact: bool
    p2_am_order_ok: bool
    p2_n_b4: int
    p2_b4_reynolds_err: float
    p2_min_lam: float
    p2_min_cone_ev: float
    p2_max_u_err: float
    p3_all_5x5_independent: bool
    p3_n_modes_n4: int
    p3_rebit_trace_dist: float


def verify_round78_fast_smoke() -> Round78FastSmokeSummary:
    res = run_round78_fast_smoke_core()
    lean, p1, p2, p3 = res["lean"], res["p1"], res["p2"], res["p3"]
    return Round78FastSmokeSummary(
        passed_all_assertions=bool(res["passed"]),
        zero_exploratory_imports=bool(res["zero_exploratory_imports"]),
        lean_decl_present=bool(lean["lean_decl_present"]),
        lean_zero_sorry=bool(lean["lean_zero_sorry"]),
        lean_axiom_print_count=int(lean["lean_axiom_print_count"]),
        p1_n_states=int(p1["n_states"]),
        p1_max_rho_frob_diff=float(p1["max_rho_frob_diff"]),
        p1_max_eb_creutz=float(p1["max_eb_creutz"]),
        p1_max_eb_ks=float(p1["max_eb_ks"]),
        p2_sympy_gram_exact=bool(p2["sympy_gram_exact"]),
        p2_am_order_ok=bool(p2["am_order_ok"]),
        p2_b4_reynolds_err=float(p2["b4_reynolds_err"]),
        p2_max_u_err=float(p2["max_u_err"]),
        p3_all_5x5_independent=bool(p3["passed"]),
    )


def verify_round78_l4416_and_l440b_retirement(
    check_lean_compile: bool = True,
) -> Round78FullSummary:
    res = run_round78_full_core(check_lean_compile=check_lean_compile)
    lean, p1, p2, p3 = res["lean"], res["p1"], res["p2"], res["p3"]
    return Round78FullSummary(
        passed_all_assertions=bool(res["passed"]),
        zero_exploratory_imports=bool(res["zero_exploratory_imports"]),
        nogo_ids_closed=("NG-IV.130a",),
        lean_compiled=bool(lean["lean_compiled"]),
        lean_propext_only=bool(lean["lean_propext_only"]),
        lean_zero_warnings=bool(lean["lean_zero_warnings"]),
        lean_axiom_print_count=int(lean["lean_axiom_print_count"]),
        p1_n_states=int(p1["n_states"]),
        p1_min_svn=float(p1["min_svn"]),
        p1_max_rho_frob_diff=float(p1["max_rho_frob_diff"]),
        p1_max_ps_gs_diff=float(p1["max_ps_gs_diff"]),
        p1_max_eb_creutz=float(p1["max_eb_creutz"]),
        p1_max_eb_ks=float(p1["max_eb_ks"]),
        p2_sympy_gram_exact=bool(p2["sympy_gram_exact"]),
        p2_am_order_ok=bool(p2["am_order_ok"]),
        p2_n_b4=int(p2["n_b4"]),
        p2_b4_reynolds_err=float(p2["b4_reynolds_err"]),
        p2_min_lam=float(p2["min_lam"]),
        p2_min_cone_ev=float(p2["min_cone_ev"]),
        p2_max_u_err=float(p2["max_u_err"]),
        p3_all_5x5_independent=bool(p3["passed"]),
        p3_n_modes_n4=int(p3["n_modes_n4"]),
        p3_rebit_trace_dist=float(p3["rebit_trace_dist"]),
    )
