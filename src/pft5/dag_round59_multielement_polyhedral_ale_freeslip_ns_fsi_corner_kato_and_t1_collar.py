r"""VPFT Round 59 Closure: Wave 4 Campaign `#5` (`L4.1.9_OPEN_NS_COLLAR`, Campaign `Z2` —
Closing 100% of `L4.1` Fluid-Collar Spine & Completing Phase 4B).
=========================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round59FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    exp_convex_kelvin: float
    exp_reentrant: float


@dataclass(frozen=True)
class Round59PolyhedralNSCollarResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    # Pillar 1: Multi-element h-refined (8, 64, 216) 3D Taylor-Hood disphenoid collar & NG-IV.114a
    p1_passed: bool
    p1_vol_err_max: float
    p1_disjoint_mask_overlap_max: float
    p1_g_cond_8_64_216: tuple[float, float, float]
    p1_h_order_p: float
    p1_work_frac_216el: float
    p1_max_un: float
    p1_max_skew: float
    p1_re_order_fs: float
    p1_re_order_ns: float
    p1_admit_fs_640: float
    p1_admit_ns_640: float
    p1_ng114a_admit_choke_drop: float
    p1_g_ns_over_fs_640: float
    p1_g_fs_1280: float
    p1_g_ns_floor_1280: float
    # Pillar 2: 2D polar vector-Helmholtz / Womersley dihedral wedge & zero-injection Neumann corner Laplace (NG-IV.114b)
    p2_passed: bool
    p2_wedge_h_order_p: float
    p2_wedge_h_order_ns: float
    p2_laplace_h_order_p: float
    p2_wedge_re_order_fs: float
    p2_wedge_re_order_ns: float
    p2_fs_err_2560: float
    p2_fs_err_640_96: float
    p2_ns_err_640: float
    p2_same_re640_ns_over_fs: float
    p2_convex_corner_decay_ratio: float
    p2_ng114b_reentrant_blowup_ratio: float
    p2_convex_h2_ratio: float
    p2_ng114b_reentrant_h2_blowup: float
    # Pillar 3: Bounded 3D moving-wall polyhedral cell ALE free-slip NS FSI (covariant Hodge curl-curl)
    p3_passed: bool
    p3_enstrophy_amp_24: float
    p3_max_div_24: float
    p3_visc_e_err_24: float
    p3_inviscid_e_err: float
    p3_spatial_order_p: float
    p3_wall_d12: float
    p3_wall_d23: float
    p3_re_order_u: float
    p3_re_order_wall: float
    p3_du_2560: float
    # Pillar 4: Simulated 2D NS Borda-Carnot NG-IV.114c + bounded polyhedral Filippov T1
    p4_passed: bool
    p4_bc_u_min_step_re80: float
    p4_bc_u_min_conf_re80: float
    p4_bc_loss_step_re80: float
    p4_bc_loss_conf_re80: float
    p4_bc_psi_eddy_re80: float
    p4_bc_h_order_p: float
    p4_t1_crossings_24: int
    p4_t1_err_12_16: float
    p4_t1_err_16_24: float
    p4_t1_spatial_order_p: float
    p4_t1_re_order_p: float
    p4_t1_visc_e_err_24: float
    p4_t1_inviscid_e_err: float
    p4_t1_unsplit_e_err: float
    p4_t1_filippov_gain: float
    p4_t1_u_end_160_inf: tuple[float, float]


@lru_cache(maxsize=1)
def run_round59_fast_smoke() -> Round59FastSmokeResult:
    from pft5._round59_multielement_polyhedral_ale_freeslip_ns_fsi_corner_kato_and_t1_collar import (
        run_round59_fast_smoke_core,
    )

    return Round59FastSmokeResult(**run_round59_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l414_and_l419_round59_closure() -> Round59PolyhedralNSCollarResult:
    from pft5._round59_multielement_polyhedral_ale_freeslip_ns_fsi_corner_kato_and_t1_collar import (
        verify_l414_and_l419_round59_core,
    )

    return Round59PolyhedralNSCollarResult(**verify_l414_and_l419_round59_core())
