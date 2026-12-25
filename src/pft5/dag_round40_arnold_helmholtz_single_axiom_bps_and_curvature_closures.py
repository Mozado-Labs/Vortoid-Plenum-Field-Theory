r"""VPFT Round 40 Closure: Arnold (1966) + Helmholtz (1887) Single-Axiom Reduction (`VPFT-A0`),
Exact N=1 Central-Charge BPS Confinement-vs-Deconfinement Bound, & Dual-Curvature Resolution
of Theorem N6 (`L6.2.22`, `NG-IV.95a/b/c`, Lean 4 §22)
(`dag_round40_arnold_helmholtz_single_axiom_bps_and_curvature_closures.py`)
=============================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier for pure `CERTIFIED_BU` DAG node:
  - `L6.2.22_ARNOLD_HELMHOLTZ_SINGLE_AXIOM_REDUCTION_BPS_CENTRAL_BOUND_AND_DUAL_CURVATURE_CLOSURE`
(not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round40FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    stab_dims: tuple[int, int, int]
    abelian_dims: tuple[int, int, int]
    b2_gr: tuple[int, int, int, int, int]
    bare_bps_r50: float
    balanced_bps_r50: float


@dataclass(frozen=True)
class ArnoldHelmholtzSingleAxiomBPSAndCurvatureResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    # Pillar 1
    helmholtz_closed_ok: bool
    ng95a_nc_energy_zero: bool
    ng95a_nc_h1_h2_ok_h3_fail: bool
    ng95a_mono_energy_zero: bool
    ng95a_mono_flux_4pi_ok: bool
    graded_bos_ferm_moment_ok: bool
    # Pillar 2
    ng95b_diff_curl_identity_zero: bool
    sdiff_witness_nonzero: bool
    init_gauss_err: float
    p_mw_rk4: float
    free_gauss_err: float
    kks_gauss_err: float
    kks_unit_err: float
    mw_recon_err: float
    raw_frame_diff: float
    trace_obs_err: float
    # Pillar 3
    odd_zero_solutions: bool
    even_exact_bipartite: bool
    ieff_sq_err: float
    stab_dims: tuple[int, int, int]
    abelian_dims: tuple[int, int, int]
    b2_gr: tuple[int, int, int, int, int]
    betti_sum_ok: bool
    # Pillar 4
    pauli_fierz_zero: bool
    bos_susy_zero: bool
    fock_dim: int
    max_qq_err: float
    max_susy_alg_err: float
    e_min_z0: float
    e_min_z1_r50: float
    e_min_z2_r50: float
    bps_bound_violations: int
    bps_balanced_r1e6: float
    bps_imbalanced_dn2_r50: float
    # Pillar 5
    max_pp_leak: float
    max_oneill_ident_err: float
    min_gr_ksec: float
    max_gr_ksec: float
    gr_geodesic_max_dist_ratio: float
    sav2_det_ok: bool
    sav2_jm_pos_ok: bool
    eis_9d_neg_ok: bool
    jm_9d_neg_ok: bool
    min_9d_eis_ksec: float
    min_9d_jm_ksec: float
    lyap_hoppe: float
    sv_9d_dE: float


@lru_cache(maxsize=1)
def run_round40_fast_smoke() -> Round40FastSmokeResult:
    from . import _round40_arnold_helmholtz_single_axiom_bps_and_curvature_closures as core

    return Round40FastSmokeResult(**core.run_round40_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l6222_arnold_helmholtz_single_axiom_bps_and_curvature_closure() -> (
    ArnoldHelmholtzSingleAxiomBPSAndCurvatureResult
):
    from . import _round40_arnold_helmholtz_single_axiom_bps_and_curvature_closures as core

    return ArnoldHelmholtzSingleAxiomBPSAndCurvatureResult(**core.verify_l6222_core())
