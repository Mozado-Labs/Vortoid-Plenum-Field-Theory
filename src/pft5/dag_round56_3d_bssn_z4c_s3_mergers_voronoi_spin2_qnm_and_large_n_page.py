r"""VPFT Round 56 Closure: Wave 4 Campaign #2 (`L7.3.9_OPEN_LOVE_3D`, Campaign M1) —
True 12-Cell `L1.1.3` <110> Voronoi Disphenoid 5x5 Spin-2 TT Impedance, 3-Grid
Complex-omega Kerr s = -2 QNM Stability, Arbitrary-N / N <= 256 (dim H_sub = 2^256 ~ 1.16e77,
dim H_tot = 2^512) Unitary Page Curve (`L7.3.8` `CERTIFIED_BU`), + Full 22-Component
Hyperbolic 3+1D BSSN/Z4c Binary S^3 (`N_S3`, B = 1 + 1 = 2) Spatial-E_4 Skyrme
Soliton-Star Merger (`L7.3.9_OPEN_LOVE_3D` `CONDITIONAL_EFT`, closing 100% of standalone
`Paper3` at 25/25 nodes, `NG-IV.111a/b/c`, Lean 4 §38).
======================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round56FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    disp_iso_eigenvalue: float


@dataclass(frozen=True)
class Round56StrongFieldAndMergerResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    # Pillar 1 (CERTIFIED_BU L7.3.8 & L7.3.9)
    p1_passed: bool
    r_el_inviscid_l221: float
    r_el_3d_disp: float
    r_110_long_biref_z: float
    r_long_only_E_z: float
    max_26dir_aniso: float
    max_26dir_biref: float
    max_3d_disp_loop_gain: float
    max_long_only_loop_gain: float
    # Pillar 2 (CERTIFIED_BU L7.3.8)
    p2_passed: bool
    abel_liouville_err: float
    max_junit_err: float
    w_bomb_099_re: float
    w_bomb_099_im: float
    res_bomb_099: float
    p_qnm_bomb_099: float
    r_disp_099: float
    w_disp_099_re: float
    w_disp_099_im: float
    res_disp_099: float
    p_qnm_disp_099: float
    w_bomb_095_im: float
    w_disp_095_im: float
    # Pillar 3 (CERTIFIED_BU L7.3.8)
    p3_passed: bool
    lrv_exact_density: float
    page_s_mid_32: float
    page_s_mid_64: float
    page_s_mid_128: float
    page_s_mid_256: float
    page_err_32: float
    page_err_256: float
    page_max_purity_err: float
    page_max_s_end: float
    page_curve64_mid: float
    s_hawking_256_overshoot: float
    # Pillar 4 (CONDITIONAL_EFT L7.3.9_OPEN_LOVE_3D)
    p4_passed: bool
    p_ricci_4th: float
    ricci_err_32: float
    merger_M0_l2_32: float
    merger_H0_l2_32: float
    merger_H_end_32: float
    merger_B_init_16: float
    merger_B_init_24: float
    merger_B_init_32: float
    merger_B_end_32: float
    merger_q_norm_err_32: float
    merger_al_min_32: float
    merger_max_hp22_32: float
    merger_max_hx22_32: float
    merger_headon_max_hx22: float
    merger_d12: float
    merger_d23: float
    p_merger: float
    z4c_seeded_H_end: float
    bssn_undamped_seeded_H_end: float
    z4c_seeded_Th_end: float
    z4c_undamped_seeded_Th_end: float
    newt_cf_h22_max: float


@lru_cache(maxsize=1)
def run_round56_fast_smoke() -> Round56FastSmokeResult:
    from ._round56_3d_bssn_z4c_s3_mergers_voronoi_spin2_qnm_and_large_n_page import (
        run_round56_fast_smoke_core,
    )

    return Round56FastSmokeResult(**run_round56_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l738_and_l739_round56_closure() -> Round56StrongFieldAndMergerResult:
    from ._round56_3d_bssn_z4c_s3_mergers_voronoi_spin2_qnm_and_large_n_page import (
        verify_l738_and_l739_round56_core,
    )

    return Round56StrongFieldAndMergerResult(**verify_l738_and_l739_round56_core())
