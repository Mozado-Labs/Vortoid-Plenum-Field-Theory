r"""VPFT Round 39 Closure — Complete Graduation of `L0.4.9_OPEN` (`Tier M`, Campaign `M2`):
Exact sigma_e -> 0+ 44^3 Linear-Tetrahedron 3D BZ Umklapp tau_R & Non-Affine 14-Face
Polyhedral Laguerre Moving-Mesh Topology-Changing (T1) Turbulent Collar FSI NEC DNS
(`NG-IV.94a/b`, Lean 4 §21)
(`dag_round39_exact_tetrahedron_umklapp_and_laguerre_t1_fsi_closures.py`)
======================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier for graduated pure `CERTIFIED_BU`
DAG node `L0.4.9_OPEN` (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round39FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    tet_norm_err: float
    t1_curve_err: float
    det_df_err: float
    n_band_triples: int


@dataclass(frozen=True)
class ExactTetrahedronUmklappAndLaguerreT1FSIResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    sym_all_zero: bool
    n_band_triples: int
    klein_24_equiv_err: float
    gamma_split_4: float
    gamma_split_6: float
    gamma_split_8: float
    gamma_umk_4: float
    gamma_umk_6: float
    gamma_umk_8: float
    gamma_norm_p_8: float
    drift_split_46: float
    drift_split_68: float
    drift_umk_46: float
    drift_umk_68: float
    aniso_100_111_8: float
    oh_rate_err_48: float
    oh_rate_err_4: float
    oh_tensor_iso_err_48: float
    n_sub_bands: int
    gamma_split_sub_tet: float
    gamma_split_sub_gauss: float
    c_IS_sq_z2: float
    log10_gamma_cmb_over_H0: float
    max_vol_sum_err: float
    lobatto_bnd_jump: float
    max_cheb_A_err: float
    max_cheb_V_err: float
    plateau_sl_0: float
    plateau_sr_0: float
    plateau_jump_0: float
    p_event_state: float
    dE_event_12_16: float
    dE_event_12_32: float
    dE_event_12_64: float
    dE_unsplit_12_16: float
    dE_unsplit_12_32: float
    dE_unsplit_12_64: float
    u_err_ratio_32: float
    dE_1way_12: float
    nb0_24: float
    z_amp_24: float
    dE_2way_24: float
    ekin_diff_12_16: float
    ekin_diff_16_24: float
    u_diff_12_16: float
    u_diff_16_24: float
    w_diff_12_16: float
    w_diff_16_24: float
    u_end_24: float
    w_end_24: float
    max_dv_cell_24: float
    min_nec_24: float
    final_nec_24: float
    n_events_24: int
    visited_all_3_24: bool
    nf_start: tuple[int, int]
    nf_mid: tuple[int, int]
    nf_end: tuple[int, int]
    area_old_start: float
    area_new_start: float
    area_old_end: float
    area_new_end: float


@lru_cache(maxsize=1)
def run_round39_fast_smoke() -> Round39FastSmokeResult:
    from . import _round39_exact_tetrahedron_umklapp_and_laguerre_t1_fsi_closures as core

    return Round39FastSmokeResult(**core.run_round39_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l049_exact_tetrahedron_umklapp_and_laguerre_t1_fsi_closure() -> (
    ExactTetrahedronUmklappAndLaguerreT1FSIResult
):
    from . import _round39_exact_tetrahedron_umklapp_and_laguerre_t1_fsi_closures as core

    return ExactTetrahedronUmklappAndLaguerreT1FSIResult(
        **core.verify_l049_exact_tetrahedron_umklapp_and_laguerre_t1_fsi_core()
    )
