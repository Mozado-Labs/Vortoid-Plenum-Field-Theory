r"""VPFT Round 41 Closure: Ab Initio Biot-Savart Osmotic + Hoppe-KKS Scale Selection &
3-Grid 3D Compressible Navier-Stokes-Madelung BCC Crystallization DNS — Graduating
`L1.1.9_OPEN_NUCLEATION` (`NG-IV.96a/b/c`, Lean 4 §23)
(`dag_round41_ab_initio_compressible_ns_madelung_nucleation_closures.py`)
===================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier for graduated `CERTIFIED_BU` DAG node:
  - `L1.1.9_OPEN_NUCLEATION`
(not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round41FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    x_hardcore: float
    x_fuzzy0: float
    x_sonic: float
    window_ordered: bool


@dataclass(frozen=True)
class AbInitioCompressibleNSMadelungNucleationResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    # Pillar 1
    osm_cap_identity_ok: bool
    k_star_formula_ok: bool
    k_star_exact_bcc_ok: bool
    ng96a_uv_slope_ok: bool
    bps_square_ok: bool
    bps_ode_res_zero: bool
    sigma_bps_ok: bool
    sigma_quad_err: float
    ng96a_uv_over_bcc_d0: float
    osmotic_uv_over_bcc_d1: float
    osmotic_uv_bounded_d1: float
    # Pillar 2
    ng96b_eq_ok: bool
    ng96b_ma_min: float
    nec_zero: bool
    poly7_ok: bool
    hess_eq_ok: bool
    fuzzy_hoppe_third_ok: bool
    hardcore_sym_ok: bool
    x_hardcore: float
    x_eq_0: float
    x_eq_full: float
    ma_eq_full: float
    min_global_hess: float
    spinodal_violations: int
    p_rk4_7th: float
    capture_err_7th: float
    max_p_res_7th: float
    max_dF_7th: float
    # Pillar 3
    Ef_16: float
    Ef_24: float
    Ef_32: float
    drift_16_24: float
    drift_24_32: float
    max_mass_err: float
    rho_min_32: float
    rho_max_32: float
    bcc_bragg_32: float
    sc_bragg_32: float
    fcc_bragg_32: float
    k_mean_32: float
    h_tot_init_32: float
    skew_bcc_16: float
    skew_sym_16: float
    Ef_sym_16: float
    gv_cm_diff: float
    bps_seg_penalty: float


@lru_cache(maxsize=1)
def run_round41_fast_smoke() -> Round41FastSmokeResult:
    from . import _round41_ab_initio_compressible_ns_madelung_nucleation_closures as core

    return Round41FastSmokeResult(**core.run_round41_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l119_ab_initio_compressible_ns_madelung_nucleation_closure() -> (
    AbInitioCompressibleNSMadelungNucleationResult
):
    from . import _round41_ab_initio_compressible_ns_madelung_nucleation_closures as core

    return AbInitioCompressibleNSMadelungNucleationResult(
        **core.verify_l119_ab_initio_nucleation_core()
    )
