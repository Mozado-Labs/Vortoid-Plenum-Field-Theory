r"""VPFT Round 36 Closures: Pillar A Anisotropic 44-Band 3D BZ Umklapp tau_R & Two-Way
Piola Moving-Seam Collar FSI NEC DNS (`L0.4.10`, `NG-IV.88`) + Pillar B Time-Symmetric
Two-Sheeted Stationary-Action BVP & Parseval Gluing (`L6.2.20`, `NG-IV.89`, Lean 4 §18)
(`dag_round36_umklapp_moving_seam_fsi_and_twosheet_bvp_closures.py`)
=======================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifiers for pure `CERTIFIED_BU` DAG nodes:
  - `L0.4.10_ANISOTROPIC_44BAND_BZ_UMKLAPP_TAU_R_AND_MOVING_SEAM_COLLAR_FSI_NEC_CLOSURE`
  - `L6.2.20_TIME_SYMMETRIC_TWOSHEET_STATIONARY_ACTION_BVP_AND_SPIN_ICE_PORT_GLUING`
(not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round36FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    g3_4form: float
    g4_4form: float
    pyth_quartic_defect: int
    u_c_t1: float


@dataclass(frozen=True)
class AnisotropicUmklappAndMovingSeamFSIResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    sym_part1_zero: bool
    g3_4form: float
    g4_4form: float
    zeros_gamma: tuple[int, int, int, int]
    n_acoustic_gamma: int
    opt_gap_gamma: float
    opt_max_gamma: float
    opt_ratio_gamma: float
    max_oh_spec_err: float
    aniso_disp_100_111: float
    gamma_split_4: float
    gamma_split_6: float
    gamma_split_8: float
    gamma_umk_4: float
    gamma_umk_6: float
    gamma_umk_8: float
    gamma_norm_p_8: float
    drift_split_68: float
    drift_umk_68: float
    aniso_tau_100_111_8: float
    oh_rate_err_8: float
    oh_tensor_iso_err_8: float
    c_IS_sq_z2: float
    log10_gamma_cmb_over_H0: float
    nb0_24: float
    z_amp_24: float
    dE_2way_24: float
    dE_1way_12: float
    ekin_diff_12_16: float
    ekin_diff_16_24: float
    s_diff_12_16: float
    s_diff_16_24: float
    max_abs_s_24: float
    u_c_t1: float
    min_nec_24: float
    final_nec_24: float
    no_kort_max_abs_s: float
    with_kort_max_abs_s: float


@dataclass(frozen=True)
class TwoSheetStationaryActionBVPResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    sym_part1_zero: bool
    p2_analytic_span: float
    p_sg_bvp: float
    twosheet_bvp_chsh: float
    diag_bvp_chsh: float
    slab_val_0: float
    slab_val_T: float
    slab_conservation_err: float
    twosheet_bvp_max_sig: float
    retro_adapt_sig: float
    quartic_port_sig: float


@lru_cache(maxsize=1)
def run_round36_fast_smoke() -> Round36FastSmokeResult:
    from . import _round36_umklapp_moving_seam_fsi_and_twosheet_bvp_closures as core

    return Round36FastSmokeResult(**core.run_round36_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l0410_anisotropic_umklapp_and_moving_seam_fsi_closure() -> (
    AnisotropicUmklappAndMovingSeamFSIResult
):
    from . import _round36_umklapp_moving_seam_fsi_and_twosheet_bvp_closures as core

    return AnisotropicUmklappAndMovingSeamFSIResult(**core.verify_l0410_core())


@lru_cache(maxsize=1)
def verify_l6220_twosheet_stationary_action_bvp_closure() -> (
    TwoSheetStationaryActionBVPResult
):
    from . import _round36_umklapp_moving_seam_fsi_and_twosheet_bvp_closures as core

    return TwoSheetStationaryActionBVPResult(**core.verify_l6220_core())
