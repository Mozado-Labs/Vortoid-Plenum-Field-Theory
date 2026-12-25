r"""VPFT Round 45 Closure: Campaign M1 — `L7.3.6` (`CERTIFIED_BU`: `s = -2` Kerr
Sasaki-Nakamura Superradiance, Microscopic Voronoi Port+KMS Reflectivity, & Unitary
Page Evaporation) + Graduation of `L7.3.9_OPEN_LOVE_3D` (`NG-IV.100a/b/c`, Lean 4 §27)
======================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round45FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    p1_sym_ok: bool
    a22_0_err: float


@dataclass(frozen=True)
class Round45S2KerrVoronoiLoveMergersAndPageResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    # Pillar 1
    p1_passed: bool
    p1_sym_ok: bool
    a22_0_err: float
    p_sn: float
    flux_err_2400: float
    gain_pct_095: float
    gain_pct_099: float
    gain_pct_0998: float
    weak_wall_s0_loop: float
    weak_wall_s2_loop: float
    max_kms_loop: float
    max_vor_loop: float
    qnm_im_ll_099: float
    qnm_im_vor_099: float
    min_vor_echo_amp: float
    # Pillar 2
    p2_passed: bool
    gate_unit_err: float
    max_purity_err: float
    s_init: float
    s_page_mid: float
    s_page_peak: float
    s_page_final: float
    page_ceil: float
    s_hawking_final: float
    # Pillar 3
    p3_passed: bool
    p3_sym_ok: bool
    k0_l6: float
    c6_l6: float
    p_m: float
    p_r: float
    p_lam: float
    m_max: float
    c_max: float
    max_cs2: float
    r_14: float
    lam_14: float
    i_14: float
    q_14: float
    yy_i_err: float
    yy_q_err: float
    m_max_no_l6: float
    # Pillar 4
    p4_passed: bool
    merger_d12: float
    merger_d23: float
    p_merger: float
    merger_max_hp: float
    merger_max_hx: float
    headon_max_hx: float
    merger_dQ: float
    merger_dE: float
    merger_N_min: float


@lru_cache(maxsize=1)
def run_round45_fast_smoke() -> Round45FastSmokeResult:
    from ._round45_s2_kerr_voronoi_love_mergers_and_page_closures import (
        run_round45_fast_smoke_core,
    )

    return Round45FastSmokeResult(**run_round45_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l736_and_l739_s2_kerr_voronoi_love_mergers_and_page_closure() -> (
    Round45S2KerrVoronoiLoveMergersAndPageResult
):
    from ._round45_s2_kerr_voronoi_love_mergers_and_page_closures import (
        verify_l736_and_l739_s2_kerr_voronoi_love_mergers_and_page_core,
    )

    return Round45S2KerrVoronoiLoveMergersAndPageResult(
        **verify_l736_and_l739_s2_kerr_voronoi_love_mergers_and_page_core()
    )
