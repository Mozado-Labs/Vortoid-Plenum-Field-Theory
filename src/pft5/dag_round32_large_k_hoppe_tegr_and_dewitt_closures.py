r"""VPFT Round 32 Closures: Large-K Hoppe Crystal Elasticity -> (1,2,-4) TEGR, Pure-Link Sakharov
a_1 Deficit, Universal kappa_G <-> g_tilde Lock, & Strong-Curvature DeWitt Matrix Ordering
(`L6.2.16`, `NG-IV.84`, Lean 4 §14)
(`dag_round32_large_k_hoppe_tegr_and_dewitt_closures.py`)
===============================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifiers for pure `CERTIFIED_BU` DAG node
`L6.2.16_LARGE_K_HOPPE_CRYSTAL_TEGR_ELASTICITY_SAKHAROV_LINK_TRACE_AND_DEWITT_CURVATURE_ORDERING_CLOSURE`
(zero exploratory imports; not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round32FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    sakharov_link_pair: int
    sakharov_6field: int
    port_ratio_12413: float


@dataclass(frozen=True)
class LargeKHoppeTegrDeWittResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    diag_comm_norm: float
    sym_cauchy_and_inertia_zero: bool
    spring_n_neg: int
    tegr_3d_n_neg: int
    a1_link_pair_coeff: float
    a1_6field_2m_coeff: float
    a1_6field_4m_coeff: float
    sym_tegr_bridge_zero: bool
    rank_passive: int
    rank_tegr: int
    port_ratio_12413: float
    dK_unit_ratio: float
    coframe_p_order: float
    coframe_err_32: float
    sym_dewitt_zero: bool
    E0_ref: float
    dw_p_order: float
    dw_err_256: float
    dw_rich_err: float
    ng84c_jordan_bias_256: float
    dw_im_H: float
    fd_grad_err: float
    uk_inv_err: float
    perm_inv_err: float
    inst_dC_err: float
    p_rk4_dw: float
    rk4_dC_400: float
    rk4_dH_400: float


@lru_cache(maxsize=1)
def run_round32_fast_smoke() -> Round32FastSmokeResult:
    from . import _round32_large_k_hoppe_tegr_and_dewitt_closures as core

    return Round32FastSmokeResult(**core.run_round32_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l6216_large_k_hoppe_tegr_and_dewitt_closure() -> LargeKHoppeTegrDeWittResult:
    from . import _round32_large_k_hoppe_tegr_and_dewitt_closures as core

    return LargeKHoppeTegrDeWittResult(**core.verify_l6216_core())
