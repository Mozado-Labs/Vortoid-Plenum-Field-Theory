r"""VPFT Round 31 Closures: Repaired Wall 4 Curved-TEGR + Hoppe-Adler / BKSF Consistency,
Zero 1-Loop 1/r Gravity Double-Counting, Spinar WEP, & Space-Bell Closure (`L6.2.15`, `NG-IV.83`, Lean 4 §13)
(`dag_round31_curved_tegr_hoppe_wall4_and_wep_closures.py`)
===========================================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifiers for pure `CERTIFIED_BU` DAG node
`L6.2.15_CURVED_TEGR_HOPPE_MATRIX_EQUIVALENCE_ZERO_1LOOP_GRAVITY_DOUBLE_COUNTING_AND_SPACE_BELL_CLOSURE`
(zero exploratory imports; not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round31FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    hurwitz_2c2_d3: int
    hurwitz_2c2_d9: int
    r_crit_over_dK: float
    dE_tidal_1m_eV: float


@dataclass(frozen=True)
class CurvedTegrHoppeWall4Result:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    sym_w41_zero: bool
    quad_drift_32_64: float
    c1_rich_err: float
    c3_rich_err: float
    diagnostic_bksf_role: str
    bksf_spec_err: float
    bksf_trace_err: float
    r_crit_over_dK: float
    r_crit_over_lPl: float
    atomic_1A_shift: float
    g2_shift_single: float
    g2_shift_pair: float
    sym_w42_zero: bool
    ng83a_fixed_lapse_dC: float
    ng83b_naive_im_H: float
    ng83b_naive_nonherm_vel: float
    rep_im_H: float
    fd_grad_err: float
    uk_inv_err: float
    inst_dC_err: float
    p_rk4_curved_adm: float
    rk4_dC_400: float
    rk4_dH_400: float
    sym_wep_zero: bool
    spinar_wep_cov_err: float
    ng83c_wep_wrong_err: float
    empty_vac_energy: float
    sym_w43_zero: bool
    dyn_N_midpoint_err: float
    dyn_N_w_shift: float
    trap_trans_break: float
    trap_d2_dw2: float
    dE_tidal_1m_eV: float
    tidal_slope: float
    dPhi_over_c2_leo: float
    dphi_bell_leo: float


@lru_cache(maxsize=1)
def run_round31_fast_smoke() -> Round31FastSmokeResult:
    from . import _round31_curved_tegr_hoppe_wall4_and_wep_closures as core

    return Round31FastSmokeResult(**core.run_round31_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l6215_curved_tegr_hoppe_wall4_and_wep_closure() -> CurvedTegrHoppeWall4Result:
    from . import _round31_curved_tegr_hoppe_wall4_and_wep_closures as core

    return CurvedTegrHoppeWall4Result(**core.verify_l6215_core())
