"""DAG-facing wrapper for Wave 7 / Round 67 VPFT-0 `(P3c)` Self-Dual Cone &
Subspace Equivalence Derivation Reducing VPFT-0 from 6 to 5 Physical Primitives
(`L0.0.4` `CERTIFIED_BU`, `NG-IV.122a/b/c`, Core Lean 4 §49).

Standalone wrapper (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pft5._round67_vpft0_p3c_selfdual_cone_derivation_and_5primitive_reduction import (
    run_round67_fast_smoke_core,
    run_round67_full_core,
)


@dataclass(frozen=True)
class Round67FastSmokeResult:
    passed_all_assertions: bool
    primitive_count: int
    countermodel_count: int
    independence_matrix_ok: bool
    sym_pin_ok: bool
    max_haar_inv_err: float
    max_dual_cone_err: float
    b3_max_face_dim: int
    rp2_dim_minus: int
    cp2_dim_minus: int
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int


@dataclass(frozen=True)
class Round67FullClosureResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    primitive_count: int
    countermodel_count: int
    independence_matrix_ok: bool
    p1_sym_pin_ok: bool
    p1_max_haar_inv_err: float
    p1_max_sphere_disp: float
    p1_max_dual_cone_err: float
    p1_sq_selfdual_violation: float
    p1_boxworld_no_spd_selfdual_ok: bool
    p1_l4_satisfies_p2_and_non_selfdual_ok: bool
    p1_polar_p_max: float
    p1_restricted_cov_violation: float
    p2_central_sym_cap_two_sym_ok: bool
    p2_cyl_dim_plus: int
    p2_cyl_incompatible_2bit_ok: bool
    p2_t2_dim_plus: int
    p2_t2_incompatible_2bit_ok: bool
    p2_rp2_dim_minus: int
    p2_cp2_dim_minus: int
    p2_b3_max_face_dim: int
    p2_b3_max_hs_err: float
    p3_su_ranks: dict[int, int]
    p3_max_lie_closure_res: float
    p3_max_rayleigh_err: float
    p3_max_kv_homog_err: float
    p3_subspace_face_dims: dict[int, int]
    p3_subspace_stab_ranks: dict[int, int]
    p3_max_subspace_iso_err: float
    p3_sep_span_rank: int
    p3_singlet_swap_val: float
    p3_local_sep_aut_dim: int
    p4_rebit_dim_excess: int
    p4_rebit_local_diff: float
    p4_rebit_trace_dist: float
    p4_vac_amplitude: float
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    lean_compiled: bool
    lean_propext_only: bool


def audit_round67_fast_smoke() -> Round67FastSmokeResult:
    """Fast (< 2s) algebraic + structural Lean 4 §49 smoke gate."""
    d: dict[str, Any] = run_round67_fast_smoke_core()
    return Round67FastSmokeResult(
        passed_all_assertions=bool(d["passed_all_assertions"]),
        primitive_count=int(d["primitive_count"]),
        countermodel_count=int(d["countermodel_count"]),
        independence_matrix_ok=bool(d["independence_matrix_ok"]),
        sym_pin_ok=bool(d["sym_pin_ok"]),
        max_haar_inv_err=float(d["max_haar_inv_err"]),
        max_dual_cone_err=float(d["max_dual_cone_err"]),
        b3_max_face_dim=int(d["b3_max_face_dim"]),
        rp2_dim_minus=int(d["rp2_dim_minus"]),
        cp2_dim_minus=int(d["cp2_dim_minus"]),
        lean_decl_present=bool(d["lean_decl_present"]),
        lean_zero_sorry=bool(d["lean_zero_sorry"]),
        lean_axiom_print_count=int(d["lean_axiom_print_count"]),
    )


def audit_round67_vpft0_p3c_derivation_and_5primitive_closure(
    check_lean_compile: bool = True,
) -> Round67FullClosureResult:
    """Full 4-pillar Wave 7 / Round 67 closure certifying `L0.0.4` (`CERTIFIED_BU`)."""
    d: dict[str, Any] = run_round67_full_core(check_lean_compile=check_lean_compile)
    p1 = d["p1"]
    p2 = d["p2"]
    p3 = d["p3"]
    p4 = d["p4"]
    return Round67FullClosureResult(
        passed_all_assertions=bool(d["passed_all_assertions"]),
        nogo_ids_closed=tuple(d["nogo_ids_closed"]),
        primitive_count=int(d["primitive_count"]),
        countermodel_count=int(d["countermodel_count"]),
        independence_matrix_ok=bool(d["independence_matrix_ok"]),
        p1_sym_pin_ok=bool(p1["sym_pin_ok"]),
        p1_max_haar_inv_err=float(p1["max_haar_inv_err"]),
        p1_max_sphere_disp=float(p1["max_sphere_disp"]),
        p1_max_dual_cone_err=float(p1["max_dual_cone_err"]),
        p1_sq_selfdual_violation=float(p1["sq_selfdual_violation"]),
        p1_boxworld_no_spd_selfdual_ok=bool(p1["boxworld_no_spd_selfdual_ok"]),
        p1_l4_satisfies_p2_and_non_selfdual_ok=bool(p1["l4_satisfies_p2_and_non_selfdual_ok"]),
        p1_polar_p_max=float(p1["polar_p_max"]),
        p1_restricted_cov_violation=float(p1["restricted_cov_violation"]),
        p2_central_sym_cap_two_sym_ok=bool(p2["central_sym_cap_two_sym_ok"]),
        p2_cyl_dim_plus=int(p2["cyl_dim_plus"]),
        p2_cyl_incompatible_2bit_ok=bool(p2["cyl_incompatible_2bit_ok"]),
        p2_t2_dim_plus=int(p2["t2_dim_plus"]),
        p2_t2_incompatible_2bit_ok=bool(p2["t2_incompatible_2bit_ok"]),
        p2_rp2_dim_minus=int(p2["rp2_dim_minus"]),
        p2_cp2_dim_minus=int(p2["cp2_dim_minus"]),
        p2_b3_max_face_dim=int(p2["b3_max_face_dim"]),
        p2_b3_max_hs_err=float(p2["b3_max_hs_err"]),
        p3_su_ranks=dict(p3["su_ranks"]),
        p3_max_lie_closure_res=float(p3["max_lie_closure_res"]),
        p3_max_rayleigh_err=float(p3["max_rayleigh_err"]),
        p3_max_kv_homog_err=float(p3["max_kv_homog_err"]),
        p3_subspace_face_dims=dict(p3["subspace_face_dims"]),
        p3_subspace_stab_ranks=dict(p3["subspace_stab_ranks"]),
        p3_max_subspace_iso_err=float(p3["max_subspace_iso_err"]),
        p3_sep_span_rank=int(p3["sep_span_rank"]),
        p3_singlet_swap_val=float(p3["singlet_swap_val"]),
        p3_local_sep_aut_dim=int(p3["local_sep_aut_dim"]),
        p4_rebit_dim_excess=int(p4["rebit_dim_excess"]),
        p4_rebit_local_diff=float(p4["rebit_local_diff"]),
        p4_rebit_trace_dist=float(p4["rebit_trace_dist"]),
        p4_vac_amplitude=float(p4["vac_amplitude"]),
        lean_decl_present=bool(d["lean_decl_present"]),
        lean_zero_sorry=bool(d["lean_zero_sorry"]),
        lean_axiom_print_count=int(d["lean_axiom_print_count"]),
        lean_compiled=bool(d["lean_compiled"]),
        lean_propext_only=bool(d["lean_propext_only"]),
    )
