r"""VPFT Round 48 Closure: Physical Primitive Reconstruction of `VPFT-0` (`L0.0.2` Adjusted
+ `L0.0.3_VPFT0_UNITARY_COMPLEX_RECONSTRUCTION_FROM_REVERSIBILITY_AND_LOCAL_TOMOGRAPHY`
`CERTIFIED_BU`), `NG-IV.103a/b/c`, & Core Lean 4 §30
==========================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round48FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    sym_master_functor_bridge_ok: bool
    monoidal_bridge_err: float
    ghost_local_diff: float
    ghost_trace_dist: float
    chsh_explicit: float
    chsh_err: float


@dataclass(frozen=True)
class Round48VPFT0ReconstructionResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    sym_master_functor_bridge_ok: bool
    monoidal_bridge_err: float
    # Pillar 1 (NG-IV.103a)
    p1_passed: bool
    p1_rev_dims_all_zero: bool
    p1_max_vertex_purity_rate: float
    p1_max_step_purity: float
    p1_cuboctahedron_max_step_purity: float
    p1_sodalite_max_step_purity: float
    # Pillar 2 (NG-IV.103b)
    p2_passed: bool
    p2_ghost_local_diff: float
    p2_ghost_trace_dist: float
    p2_oct_norm_err: float
    p2_oct_assoc_norm: float
    p2_max_complex_gram_err: float
    p2_complex_rank_2x2: int
    p2_complex_rank_3x3: int
    # Pillar 3 (NG-IV.103c)
    p3_passed: bool
    p3_max_tang_err: float
    p3_min_non3_leak: float
    p3_d4_sd_leak: float
    p3_d7_leak: float
    p3_max_bch_prob_non3: float
    p3_d3_su4_rank: int
    p3_d3_su4_closure_leak: float
    # Pillar 4
    p4_passed: bool
    p4_norm0_err: float
    p4_purity_err: float
    p4_marg_err: float
    p4_min_joint_prob: float
    p4_chsh_horodecki: float
    p4_chsh_explicit: float
    p4_chsh_err: float
    p4_stone_dt_order: float
    p4_nc_ray_prob_err: float
    p4_independence_ok: bool
    p4_countermodel_count: int


@lru_cache(maxsize=1)
def verify_round48_fast_smoke() -> Round48FastSmokeResult:
    from ._round48_vpft0_physical_primitive_reconstruction_and_unitary_uniqueness import (
        run_round48_fast_smoke_core,
    )

    return Round48FastSmokeResult(**run_round48_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_round48_vpft0_physical_primitive_reconstruction() -> Round48VPFT0ReconstructionResult:
    from ._round48_vpft0_physical_primitive_reconstruction_and_unitary_uniqueness import (
        run_round48_full_core,
    )

    return Round48VPFT0ReconstructionResult(**run_round48_full_core())
