r"""VPFT Round 38 Closure: Zero-Grassmann KKS Global Action, Forbidden Classical Diagonal
Theorem, 4-Vortoid Local Gauss Saturation & 1/r^2 Centrifugal Barrier, 3-Grid Gauged RK4
Evolution, & Grassmannian Gr(N, 2N) Plucker LLL Superexchange Bridge (`L6.2.21`, `NG-IV.93`,
Lean 4 §20) (`dag_round38_zero_grassmann_kks_global_action_and_grassmannian_bridge_closures.py`)
===============================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier for pure `CERTIFIED_BU` DAG node:
  - `L6.2.21_ZERO_GRASSMANN_KKS_GLOBAL_ACTION_DIAGONAL_CLASSICALITY_ELIMINATION_AND_GRASSMANNIAN_LLL_BRIDGE`
(not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round38FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    gr24_dim: int
    gr36_dim: int
    gr24_qubit_dim: int
    gr36_qubit_dim: int
    fine_lp_bound: float


@dataclass(frozen=True)
class ZeroGrassmannKKSAndGrassmannianBridgeResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    kks_inf_gauge_zero: bool
    max_haar_gauge_err: float
    ha1_gauss_identity_zero: bool
    diag_entries_zero: bool
    min_floor_ratio_50: float
    floor_violations_50: int
    ng93b_gauss_ok: bool
    ng93b_linear_tension_ok: bool
    local_4_gauss_ok: bool
    dE_4_dr_zero: bool
    bksf_net_zero: bool
    ha2_centrifugal_zero: bool
    ng93b_E2_at_r50: float
    local4_E4_at_r50_d1: float
    p_rk4: float
    max_gauss_err: float
    max_unit_err: float
    gauge_inv_trace_err: float
    min_floor_ratio_dyn: float
    plucker_dims: tuple[int, int, int]
    qubit_dims: tuple[int, int, int]
    pure_superexchange_gap_001: float
    leak_001: float
    chsh_001: float
    p_leak: float
    p_chsh: float
    ghz_m3_gr36: float
    fine_lp_max_chsh: float
    mc_cl_chsh: float


@lru_cache(maxsize=1)
def run_round38_fast_smoke() -> Round38FastSmokeResult:
    from . import _round38_zero_grassmann_kks_global_action_and_grassmannian_bridge_closures as core

    return Round38FastSmokeResult(**core.run_round38_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l6221_zero_grassmann_kks_global_action_and_grassmannian_bridge_closure() -> (
    ZeroGrassmannKKSAndGrassmannianBridgeResult
):
    from . import _round38_zero_grassmann_kks_global_action_and_grassmannian_bridge_closures as core

    return ZeroGrassmannKKSAndGrassmannianBridgeResult(**core.verify_l6221_core())
