r"""VPFT Round 47 Closure: Campaign M3 — `L8.1.7` (`CERTIFIED_BU`: Unconstrained 3D Cartesian
`S^3` Q-Hopfion Geodesic PDE Stability & Relativistic Einstein-Boltzmann + 2x2 Non-Zero-Shear
Sachs / ISW / RSD Closure) + Graduation of `L8.9.2_OPEN_3D_VOID_COSMO` (`NG-IV.102a/b/c`,
Core Lean 4 §29)
=============================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round47FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    ppn_1au_dev: float
    m_hopf_star_gev: float


@dataclass(frozen=True)
class Round47CosmoQHopfionBBNAndSPARCResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    ppn_1au_dev: float
    # Pillar 1
    p1_passed: bool
    p_boltz: float
    r_s_mpc: float
    D_M_mpc: float
    theta_star_100: float
    peak_heights: tuple[float, ...]
    odd_even_ok: bool
    well_starvation_ratio: float
    fs8_05: float
    p_fs8: float
    det_D_sachs: float
    p_sachs: float
    gamma_shear: float
    isw_val: float
    dz_pec: float
    # Pillar 2
    p2_passed: bool
    qhopf_dQ_24: float
    qhopf_dE_24: float
    qhopf_norm_err_24: float
    qhopf_E_24: float
    qhopf_Q_24: float
    qhopf_coleman_ratio: float
    qhopf_cap_ratio_spin: float
    qhopf_cap_ratio_nogo: float
    routh_drift_16_24: float
    routh_drift_24_32: float
    pde_drift_16_20: float
    pde_drift_20_24: float
    m_hopf_star_gev: float
    m_hopf_inferred_target_gev: float
    freezeout_completeness: float
    omega_c_h2: float
    sym_anti_ratio: float
    p_relic: float
    sigma_over_m_bullet: float
    # Pillar 3
    p3_passed: bool
    Y_p: float
    p_yp: float
    D_over_H: float
    p_dh: float
    He3_over_H: float
    Li7_over_H_std: float
    p_li: float
    Li7_over_H_cluster_shift: float
    # Pillar 4
    p4_passed: bool
    g_star_si: float
    ngc2841_v96: float
    ngc2841_newt: float
    ngc2841_p: float
    ngc3198_v96: float
    ngc3198_newt: float
    ngc3198_p: float
    ddo154_v96: float
    ddo154_newt: float
    ddo154_p: float
    ddo154_boost: float
    rar_max_dex: float
    min_bm_curl: float
    planck_decades_miss: float
    grain_decades_miss: float


@lru_cache(maxsize=1)
def run_round47_fast_smoke() -> Round47FastSmokeResult:
    from ._round47_3d_qhopfion_boltzmann_shear_bbn_and_sparc_closures import (
        run_round47_fast_smoke_core,
    )

    return Round47FastSmokeResult(**run_round47_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l817_and_l892_3d_qhopfion_boltzmann_shear_bbn_and_sparc_closure() -> (
    Round47CosmoQHopfionBBNAndSPARCResult
):
    from ._round47_3d_qhopfion_boltzmann_shear_bbn_and_sparc_closures import (
        verify_l817_and_l892_3d_qhopfion_boltzmann_shear_bbn_and_sparc_core,
    )

    return Round47CosmoQHopfionBBNAndSPARCResult(
        **verify_l817_and_l892_3d_qhopfion_boltzmann_shear_bbn_and_sparc_core()
    )
