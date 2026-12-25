r"""Cached Dataclass Wrapper for Wave 10 Stage 3A / Round 72 (`L4.4.13` `CERTIFIED_BU` Narrowing
`L4.4.0b_EFT`, Level-6/7 Pure-BU Scale-Free Promotions [`L6.1.5`, `L6.3.1_TVOR_DK_INDEX`, `L7.1.2`],
`NG-IV.127a`, Core Lean 4 §54).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

from pft5._round72_l440b_vacuum_nyquist_retirement_sakharov_bu_and_level6_decoupling import (
    run_round72_fast_smoke_core,
    run_round72_full_core,
)


@dataclass(frozen=True)
class Round72FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sympy_nyquist_gauge_ok: bool
    pw_irr_ok: bool
    pw_max_nyq_reconst_err: float
    qed_l4_eb_diff: float
    qed_l4_ward_err: float


@dataclass(frozen=True)
class Round72FullResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, ...]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    # Pillar 1 (2-grid x 3-seed Nyquist gauge invariance vs NG-IV.127a 2-tick inversion)
    p1_sympy_nyquist_gauge_ok: bool
    p1_n_configs: int
    p1_max_df_nyquist_abs: float
    p1_min_g00_eff: float
    p1_max_g00_eff: float
    p1_min_df_causal_raw: float
    p1_max_df_causal_raw: float
    p1_min_df_causal_unimod: float
    p1_max_df_causal_unimod: float
    # Pillar 2 (2-grid x 3-seed pointwise-unimodular tick-rate convexity)
    p2_n_configs: int
    p2_max_eta_sum_err: float
    p2_max_det_g_err: float
    p2_all_monotone: bool
    p2_min_df_amp10: float
    p2_min_quad_ratio: float
    p2_max_quad_ratio: float
    # Pillar 3
    p3_pw_freq_err_17: float
    p3_pw_freq_err_129: float
    p3_pw_state_err_17: float
    p3_pw_state_err_129: float
    p3_pw_max_nyq_reconst_err: float
    p3_qed_l4_eb_diff: float
    p3_qed_l4_ward_err: float
    p3_qed_l6_pi_e: float
    p3_qed_l6_eb_diff: float
    p3_qed_l6_ward_err: float


@lru_cache(maxsize=1)
def verify_round72_fast_smoke() -> Round72FastSmokeResult:
    r = run_round72_fast_smoke_core()
    return Round72FastSmokeResult(**r)


@lru_cache(maxsize=2)
def verify_round72_l440b_retirement_and_sakharov_bu_closures(
    check_lean_compile: bool = True,
) -> Round72FullResult:
    r = run_round72_full_core(check_lean_compile=check_lean_compile)
    ln = r["lean"]
    p1 = r["p1"]
    p2 = r["p2"]
    p3 = r["p3"]
    return Round72FullResult(
        passed_all_assertions=r["passed_all_assertions"],
        zero_exploratory_imports=r["zero_exploratory_imports"],
        nogo_ids_closed=r["nogo_ids_closed"],
        lean_compiled=ln["lean_compiled"],
        lean_propext_only=ln["lean_propext_only"],
        lean_zero_warnings=ln["lean_zero_warnings"],
        lean_axiom_print_count=ln["lean_axiom_print_count"],
        p1_sympy_nyquist_gauge_ok=p1["sympy_nyquist_gauge_ok"],
        p1_n_configs=p1["n_configs"],
        p1_max_df_nyquist_abs=p1["max_df_nyquist_abs"],
        p1_min_g00_eff=p1["min_g00_eff"],
        p1_max_g00_eff=p1["max_g00_eff"],
        p1_min_df_causal_raw=p1["min_df_causal_raw"],
        p1_max_df_causal_raw=p1["max_df_causal_raw"],
        p1_min_df_causal_unimod=p1["min_df_causal_unimod"],
        p1_max_df_causal_unimod=p1["max_df_causal_unimod"],
        p2_n_configs=p2["n_configs"],
        p2_max_eta_sum_err=p2["max_eta_sum_err"],
        p2_max_det_g_err=p2["max_det_g_err"],
        p2_all_monotone=p2["all_monotone"],
        p2_min_df_amp10=p2["min_df_amp10"],
        p2_min_quad_ratio=p2["min_quad_ratio"],
        p2_max_quad_ratio=p2["max_quad_ratio"],
        p3_pw_freq_err_17=p3["pw_freq_err_17"],
        p3_pw_freq_err_129=p3["pw_freq_err_129"],
        p3_pw_state_err_17=p3["pw_state_err_17"],
        p3_pw_state_err_129=p3["pw_state_err_129"],
        p3_pw_max_nyq_reconst_err=p3["pw_max_nyq_reconst_err"],
        p3_qed_l4_eb_diff=p3["qed_l4_eb_diff"],
        p3_qed_l4_ward_err=p3["qed_l4_ward_err"],
        p3_qed_l6_pi_e=p3["qed_l6_pi_e"],
        p3_qed_l6_eb_diff=p3["qed_l6_eb_diff"],
        p3_qed_l6_ward_err=p3["qed_l6_ward_err"],
    )
