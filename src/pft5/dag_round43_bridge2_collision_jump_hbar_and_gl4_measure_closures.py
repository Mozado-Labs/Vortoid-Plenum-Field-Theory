r"""VPFT Round 43 Closure: Decisive Bridge 2 (Walls 1 & 2) Test, Ab Initio Dimensionless
Action Quantum Lock, & Convergent Non-Compact GL(4,R)/SO(1,3) Picard-Lefschetz Simplicial
Measure (`dag_round43_bridge2_collision_jump_hbar_and_gl4_measure_closures.py`)
=========================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier for `CERTIFIED_BU` DAG node:
  - `L6.2.23_BRIDGE2_COLLISION_JUMP_AUDIT_AB_INITIO_HBAR_LOCK_AND_PICARD_LEFSCHETZ_GL4_MEASURE_CLOSURE`
    (`NG-IV.98a/b/c`, Lean 4 §25)
(not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round43FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    eta_hbar_circ: float
    pair_3_4: int
    tens_3_4: int
    pair_6_2: int
    tens_6_2: int
    rect_err: float


@dataclass(frozen=True)
class Bridge2CollisionJumpHbarAndGL4MeasureResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    # Pillar 1
    p1_sym_ok: bool
    eta_hbar_circ: float
    eta_hbar_rel_homog: float
    eta_hbar_rel_fsi: float
    ma_homog: float
    ma_fsi: float
    g_dimless: float
    p1_passed: bool
    # Pillar 2
    p2_sym_ok: bool
    boost_vol_at_8: float
    euclid_ghp_div: float
    max_boost_recon_err: float
    max_lorentz_orth_err: float
    min_fp_abs_det: float
    fresnel_err: float
    tau_inv_1d: float
    p_pl_1d: float
    d2_48_64: float
    d2_64_96: float
    tau_inv_2d: float
    v_hc: float
    hc_drift: float
    hc_tau_inv: float
    deg_div_val: float
    p2_passed: bool
    # Pillar 3
    p3_sym_ok: bool
    p_hoppe_m8: float
    dE_m8: float
    dC_m8: float
    off_norm_init: float
    off_norm_fin: float
    sv_ab_min: float
    E_ad_ratio: float
    J_ad_err: float
    fine_lp_ceiling: float
    chsh_passive: float
    sig_passive: float
    sig_active: float
    p3_passed: bool
    # Pillar 4
    p4_sym_ok: bool
    w_pos_from_neg_cl: float
    w_neg_from_pos_cl: float
    bidir_prod_cl: float
    p_mid_cl: float
    p_bell_rk4: float
    kl_init: float
    kl_fin: float
    kl_viols: int
    max_bidir_bell: float
    norm_P_err: float
    nodal_pole_ratio: float
    chsh_bell: float
    chsh_bell_err: float
    max_sig_bell: float
    p4_passed: bool


@lru_cache(maxsize=1)
def run_round43_fast_smoke() -> Round43FastSmokeResult:
    from pft5._round43_bridge2_collision_jump_hbar_and_gl4_measure_closures import (
        run_round43_fast_smoke_core,
    )

    return Round43FastSmokeResult(**run_round43_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l6223_bridge2_collision_jump_hbar_and_gl4_measure_closure() -> (
    Bridge2CollisionJumpHbarAndGL4MeasureResult
):
    from pft5._round43_bridge2_collision_jump_hbar_and_gl4_measure_closures import (
        verify_l6223_bridge2_hbar_and_gl4_measure_core,
    )

    return Bridge2CollisionJumpHbarAndGL4MeasureResult(
        **verify_l6223_bridge2_hbar_and_gl4_measure_core()
    )
