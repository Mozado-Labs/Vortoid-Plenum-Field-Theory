r"""VPFT Round 44 Closure: VPFT-0 Normalized Symmetric-Monoidal Unitary Functor
(`L0.0.2_VPFT0_FINITE_UNITARY_GLUING_AXIOM`), `NG-IV.99a/b/c`, & Graduation of
`L6.9.1_OPEN_BORN_BELL` (`dag_round44_vpft0_functorial_axiom_and_born_bell_closures.py`)
========================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier for:
  - `L0.0.2_VPFT0_FINITE_UNITARY_GLUING_AXIOM` (`AXIOM_BU`, Lean 4 §26)
  - `L6.9.1_OPEN_BORN_BELL` (`CERTIFIED_BU` graduation, `NG-IV.99a/b/c`, Lean 4 §26)
(not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round44FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    p1_passed: bool
    d3_unique_ok: bool
    chern_ok: bool
    k1_bipartite_ok: bool


@dataclass(frozen=True)
class VPFT0FunctorialAndBornBellGraduationResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    # Pillar 1
    p1_passed: bool
    unitary_forces_nu_zero: bool
    stokes_closure_ok: bool
    d3_unique_ok: bool
    chern_ok: bool
    k1_bipartite_ok: bool
    odd_k_solutions: int
    # Pillar 2
    p2_passed: bool
    p2_sym_ok: bool
    p_all_8_10: float
    p_nn_8_10: float
    nn_density_spread: float
    all_density_ratio: float
    p_rk4_smooth: float
    p_rk4_cusp: float
    ct_r0_shift: float
    ct_r005_static: float
    susy_r0_static: float
    susy_r005_static: float
    ct_dyn_drift: float
    susy_dyn_drift: float
    # Pillar 3
    p3_passed: bool
    liouville_id_err: float
    berezin_sym_err: float
    ghz_m3: float
    ghz_1body_err: float
    chsh_init: float
    chsh_exact: float
    afs_err_32: float
    afs_err_64: float
    afs_err_128: float
    p_afs_32_64: float
    p_afs_64_128: float
    afs_chsh_128: float
    afs_sig_128: float
    sp_err_16: float
    sp_err_32: float
    sp_err_64: float
    sp_err_128: float
    p_sp_32_64: float
    p_sp_64_128: float


@lru_cache(maxsize=1)
def run_round44_fast_smoke() -> Round44FastSmokeResult:
    from ._round44_vpft0_functorial_axiom_and_born_bell_closures import (
        run_round44_fast_smoke_core,
    )

    return Round44FastSmokeResult(**run_round44_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l691_vpft0_functorial_axiom_and_born_bell_closure() -> (
    VPFT0FunctorialAndBornBellGraduationResult
):
    from ._round44_vpft0_functorial_axiom_and_born_bell_closures import (
        verify_l691_vpft0_functorial_axiom_and_born_bell_core,
    )

    return VPFT0FunctorialAndBornBellGraduationResult(
        **verify_l691_vpft0_functorial_axiom_and_born_bell_core()
    )
