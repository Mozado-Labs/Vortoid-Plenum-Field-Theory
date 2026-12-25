r"""VPFT Round 55 Closure: Wave 4 Campaign #1 (`L6.9.2_OPEN_2LOOP_QED`, Campaign M4) —
Native 4D Twisted-Mass Lattice Schwinger Vertex (`0` Continuum Counterterms), 3-Volume
2-Loop Planar & Non-Planar Crossed Lattice Ward Identities, Pure-BU Cellular-Initialized
3x3 Machacek-Vaughn Pati-Salam RG & Dimensionless S^3 Rotor Decoupling (`L6.4.11`
`CERTIFIED_BU`), + 3-Spacing Euclidean Lattice TMR HVP & Multi-Loop EFT Graduation
(`L6.9.2_OPEN_2LOOP_QED` `CONDITIONAL_EFT`, `NG-IV.110a/b/c`, Lean 4 §37).
======================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round55FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    ps_gf_b1_4: float
    ps_gf_B2_12: float
    ps_gf_B2_21: float


@dataclass(frozen=True)
class Round55NativeLatticeQEDAndMultiLoopResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    # Pillar 1 (CERTIFIED_BU)
    p1_passed: bool
    cont_f2_08: float
    tm_f2_32: float
    tm_f2_16: float
    tm_f2_08: float
    tm_quad_drift_16: float
    tm_quad_drift_08: float
    p_tm_1: float
    p_tm_2: float
    tm_sym_extrap: float
    tm_sym_extrap_err: float
    wil_f2_32: float
    wil_f2_16: float
    wil_f2_08: float
    p_wil_2: float
    wilson_err_ratio_08: float
    wil_lin_extrap_err: float
    # Pillar 2 (CERTIFIED_BU)
    p2_passed: bool
    rain_ward_L4: float
    rain_ward_L6: float
    rain_ward_L8: float
    max_rain_ward_L468: float
    cross_ward_L3: float
    cross_ward_L4: float
    cross_ward_L5: float
    max_cross_ward_L345: float
    c2_vp_24: float
    c2_vp_36: float
    c2_vp_48: float
    c2_vp_err_48: float
    c2_vp_drift_36_48: float
    # Pillar 3 (CERTIFIED_BU, 0 CODATA/GeV)
    p3_passed: bool
    alpha_uv_cellular: float
    uv_gf_alpha4: float
    uv_gf_alpha2L: float
    uv_h_alpha4: float
    p_rk4_uv: float
    p_rk4_ir: float
    offdiag_shift_ir: float
    t_abelian_landau_1l: float
    t_abelian_blowup_2l: float
    rotor_spin12_leak: float
    rotor_p32_idem: float
    rotor_p32_tr_err: float
    rotor_quad_drift: float
    rotor_I_500: float
    rotor_I_1000: float
    rotor_I_2000: float
    p_rotor_decouple_1: float
    p_rotor_decouple_2: float
    p_rotor_logstripped_1: float
    p_rotor_logstripped_2: float
    # Pillar 4 (CONDITIONAL_EFT)
    p4_passed: bool
    tmr_laplace_rel_err: float
    a_mu_disp: float
    a_mu_lat_08: float
    a_mu_lat_04: float
    a_mu_lat_02: float
    p_hvp_mu_1: float
    p_hvp_mu_2: float
    a_mu_lat_extrap: float
    a_mu_lat_extrap_rel_err: float
    a_e_disp: float
    a_e_lat_02: float
    p_hvp_e_2: float
    a_e_lat_extrap: float
    a_e_lat_extrap_rel_err: float
    hvp_mu_short_1fm: float
    short_t_loss_frac: float
    a_e_qed_total: float
    a_e_err_vs_fan2023: float
    nu_lamb_tot_MHz: float
    nu_lamb_err_kHz: float
    nu_core_shift_Hz: float


@lru_cache(maxsize=1)
def run_round55_fast_smoke() -> Round55FastSmokeResult:
    from ._round55_native_lattice_qed_magnetic_vertex_tmr_hvp_and_multiloop_closure import (
        run_round55_fast_smoke_core,
    )

    return Round55FastSmokeResult(**run_round55_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l6411_and_l692_round55_closure() -> (
    Round55NativeLatticeQEDAndMultiLoopResult
):
    from ._round55_native_lattice_qed_magnetic_vertex_tmr_hvp_and_multiloop_closure import (
        verify_l6411_and_l692_round55_core,
    )

    return Round55NativeLatticeQEDAndMultiLoopResult(
        **verify_l6411_and_l692_round55_core()
    )
