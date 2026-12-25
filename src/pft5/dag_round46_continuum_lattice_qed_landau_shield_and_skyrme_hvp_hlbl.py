r"""VPFT Round 46 Closure: Campaign M4 — `L6.4.9` (`CERTIFIED_BU`: Continuum `a -> 0`
Twisted-Mass Lattice QED, 3-Grid `L=4,6,8` 2-Loop Ward/`B_4` Lock, 4-Loop Pati-Salam
UV Landau-Pole Shield, & `J=3/2` Skyrme-Rotor Polarizability Loop Decoupling) +
Graduation of `L6.9.2_OPEN_2LOOP_QED` (`NG-IV.101a/b/c`, Lean 4 §28)
====================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier (not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round46FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    a1_6_err: float


@dataclass(frozen=True)
class Round46ContinuumLatticeQEDAndSkyrmeHVPHLbLResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    sym_ok: bool
    a1_6_err: float
    # Pillar 1
    p1_passed: bool
    max_ward2_L468: float
    max_b4_lock_L468: float
    ward2_L8: float
    b4_lock_L8: float
    tm_ueh_err_04: float
    p_tm_ueh_2: float
    p_wil_ueh_2: float
    wilson_ratio_ueh: float
    tm_c2_04: float
    tm_c2_err_04: float
    p_tm_c2_2: float
    p_wil_c2_2: float
    wilson_ratio_c2: float
    ueh_sym_extrap_err: float
    c2_sym_extrap_err: float
    # Pillar 2
    p2_passed: bool
    t_landau_1l: float
    t_blowup_2l: float
    p_ps_rk4: float
    alpha_em_ps: float
    alpha_em_uv: float
    max_ps_alpha: float
    # Pillar 3
    p3_passed: bool
    max_rs_spin12_leak: float
    delta_loop_drift_24_32: float
    beta_M_fm3: float
    da_e_delta_loop: float
    dnu_2S_delta_kHz: float
    bad_min_rs_2: float
    bad_min_rs_4: float
    bad_min_rs_8: float
    bad_min_rs_ratio_8_4: float
    # Pillar 4
    p4_passed: bool
    skyrme_E_480: float
    skyrme_B_480: float
    skyrme_r2_iv: float
    p_skyrme_E: float
    p_skyrme_r2: float
    f_skyrme_Mrho: float
    M_rho_ksrf_MeV: float
    G_rho_ksrf_MeV: float
    M_phi_ksrf_MeV: float
    a_mu_hvp_216: float
    hvp_mu_drift: float
    a_e_hvp_216: float
    hvp_e_drift: float
    a_mu_hlbl_48: float
    hlbl_mu_drift: float
    a_mu_hlbl_skyrme_36: float
    hlbl_mu_skyrme_drift: float
    a_e_hlbl_48: float
    hlbl_e_drift: float
    wzw_div_2: float
    wzw_div_10: float
    wzw_div_50: float
    wzw_div_ratio: float
    a_e_tot: float
    a_e_err: float
    nu_lamb_tot_MHz: float
    nu_lamb_err_MHz: float
    nu_core_shift_Hz: float


@lru_cache(maxsize=1)
def run_round46_fast_smoke() -> Round46FastSmokeResult:
    from ._round46_continuum_lattice_qed_landau_shield_and_skyrme_hvp_hlbl import (
        run_round46_fast_smoke_core,
    )

    return Round46FastSmokeResult(**run_round46_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l649_and_l692_continuum_lattice_qed_and_skyrme_hvp_hlbl_closure() -> (
    Round46ContinuumLatticeQEDAndSkyrmeHVPHLbLResult
):
    from ._round46_continuum_lattice_qed_landau_shield_and_skyrme_hvp_hlbl import (
        verify_l649_and_l692_continuum_lattice_qed_and_skyrme_hvp_hlbl_core,
    )

    return Round46ContinuumLatticeQEDAndSkyrmeHVPHLbLResult(
        **verify_l649_and_l692_continuum_lattice_qed_and_skyrme_hvp_hlbl_core()
    )
