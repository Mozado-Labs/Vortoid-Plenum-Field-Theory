r"""VPFT Round 42 Closure: Ab Initio Nucleation-to-Disphenoid Swirl & Helicity Lock,
Two-Way Piola-ALE Moving-Seam 3D Navier-Stokes Wall-Pinning FSI DNS (<1% Mesh Error),
& 12-Cell Bipartite Barotropic-Beltrami K_port Homogenization — Graduating
`L2.2.9_OPEN_KPORT` (`NG-IV.97a/b/c`, Lean 4 §24)
(`dag_round42_ab_initio_kport_moving_seam_fsi_and_helicity_closures.py`)
=====================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier for graduated `CERTIFIED_BU` DAG node:
  - `L2.2.9_OPEN_KPORT`
(not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round42FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    mu_nuc_dK: float
    arnold_ratio: float
    arnold_margin: float
    horn_vol_err: float
    rt0_bank_err: float


@dataclass(frozen=True)
class AbInitioKportMovingSeamFSIAndHelicityResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    fsi_vs_homog_rel_gap: float
    # Pillar 1
    hopf_circ_hel_ok: bool
    ng97a_sympy_ok: bool
    woltjer_enst_ok: bool
    lam1_p10: float
    lam2_p10: float
    near_degen_gap: float
    eta_tw_unreg_p10: float
    tw_unreg_diag_xx_p10: float
    ng97a_bfgs_rel_err: float
    mu_nuc_dK: float
    lmin_arnold_p10: float
    eta_rot_p10: float
    stiff_rot_p10: float
    drift_eta_rot_9_10: float
    hc_belt_p10: float
    hc_poly_p10: float
    drift_hc_belt_8_10: float
    drift_hc_poly_8_10: float
    h_tot_bip_err: float
    # Pillar 2
    coxeter_sympy_ok: bool
    piola_ale_sympy_ok: bool
    bevel_leak_32: float
    nb0_32: float
    z_amp_32: float
    h_ret_pinned_32: float
    h_ret_drift_24_32: float
    h_ret_unpinned_16: float
    e_err_2way_32: float
    e_err_1way_16: float
    div_rel_32: float
    max_s_pinned_32: float
    max_s_zerok_16: float
    lam_drift_24_32: float
    eta_fsi_16: float
    eta_fsi_24: float
    eta_fsi_32: float
    mu_eg_32: float
    mu_t2g_32: float
    eta_fsi_drift_16_24: float
    eta_fsi_drift_24_32: float
    # Pillar 3
    eta_bern_16: float
    eta_bern_24: float
    eta_bern_32: float
    eta_bern_rich: float
    eta_bern_drift_24_32: float
    bern_oh_iso_err: float
    eta_ind_tot: float
    eta_stiff_tot: float
    kint_bip_err: float
    keff_bip_err: float
    kint_uni_norm: float
    uni_softening_rel: float
    c2_rich_err: float
    c2_aniso: float
    planck_bridge_sympy_ok: bool
    kport_planck_dimless_val: float


@lru_cache(maxsize=1)
def run_round42_fast_smoke() -> Round42FastSmokeResult:
    from . import _round42_ab_initio_kport_moving_seam_fsi_and_helicity_closures as core

    return Round42FastSmokeResult(**core.run_round42_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l229_ab_initio_kport_moving_seam_fsi_and_helicity_closure() -> (
    AbInitioKportMovingSeamFSIAndHelicityResult
):
    from . import _round42_ab_initio_kport_moving_seam_fsi_and_helicity_closures as core

    return AbInitioKportMovingSeamFSIAndHelicityResult(**core.verify_l229_ab_initio_kport_core())
