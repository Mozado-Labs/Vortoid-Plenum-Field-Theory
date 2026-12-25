r"""VPFT Round 37 Closures: Pillar A Isorotating Q-Hopfion Cap Stabilization (`L8.1.6`, `NG-IV.90`)
+ Pillar B Stroboscopic Breathing Tick Z_T + L_s=12 Intra-Cell Shamir DW-PV B_4 Speed Lock
(`L4.4.7`, `NG-IV.91`) + Pillar C Compressible hbar-TEGR Cellular Mach Lock & Zero-P_0
Circulation-Korteweg Quintic d_K Lock (`L1.1.5`, `NG-IV.92`), backed by Lean 4 §19
(`dag_round37_qhopfion_stroboscopic_shamir_and_weber_dk_closures.py`)
===============================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifiers for pure `CERTIFIED_BU` DAG nodes:
  - `L8.1.6_ISOROTATING_QHOPFION_CAP_STABILIZATION_AND_SINGLE_PLANE_INERTIA_NOGOS`
  - `L4.4.7_STROBOSCOPIC_BREATHING_TICK_LS12_SHAMIR_B4_SPEED_LOCK_AND_SMOOTH_FILTER_NOGO`
  - `L1.1.5_COMPRESSIBLE_MACH_PLANCK_WEBER_CAVITATION_DK_LOCK_AND_INCOMPRESSIBLE_SCALE_NOGO`
(not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round37FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    ward_16_pi2: float
    shamir_os_floor: float
    mach_cport1_at_12413: float
    margin_circ_only: float
    margin_kort_only: float


@dataclass(frozen=True)
class IsorotatingQHopfionCapClosureResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    all_sympy_zero: bool
    ward_e2_err: float
    ward_e4_err: float
    ward_qh_err: float
    ng90b_x_star: float
    ng90b_omega_star: float
    ng90b_E_tot: float
    x_star_160: float
    alpha_star_160: float
    r_ring_star_160: float
    E_tot_160: float
    omega_star_160: float
    Q_H_abs_160: float
    binding_margin_160: float
    hess_min_160: float
    hess_max_160: float
    drift_x_120_160: float
    drift_a_120_160: float
    drift_E_120_160: float
    eq_lock_r_ring: float
    eq_lock_dEdx_1: float
    eq_lock_omega: float
    eq_lock_E_tot: float
    p_rk4_cap: float
    cons_dE_rk4: float
    x_damp_final: float
    x_damp_err: float
    x_ng48_collapse: float


@dataclass(frozen=True)
class StroboscopicShamirB4SpeedLockResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    n_light_modes: int
    light_sv0: float
    fifth_sv0: float
    m_res_Ls12: float
    min_doubler_sv: float
    min_Bk_12cubed: float
    os_violations_12cubed: int
    qed4_ward_err: float
    qed4_mass_err: float
    qed4_Z_E: float
    qed4_Z_B: float
    qed4_photon_speed_split: float
    qed6_ward_err: float
    qed6_mass_err: float
    qed6_Z_E: float
    qed6_Z_B: float
    qed6_photon_speed_split: float
    qed4_aniso_speed_split: float
    rain4_Z_psi0: float
    rain4_Z_psi1: float
    rain4_fermion_speed_split: float
    ng91_quad_drift_48_72: float
    ng91_smooth_filter_speed_split: float


@dataclass(frozen=True)
class CompressibleMachWeberDkLockResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    lean_decl_present: bool
    lean_zero_sorry: bool
    all_sympy_ok: bool
    rank_incomp: int
    nullity_incomp: int
    rank_aug_L: int
    x_star: float
    y_eq: float
    beta_kort: float
    ma_cport1: float
    ma_cport_quarter: float
    x_sonic_cport1: float
    margin_circ_only: float
    margin_kort_only: float
    spinodal_ratio: float
    we_l226: float
    in_sakharov_window: bool
    p_rk4_relax: float
    y_comp_err: float
    y_dil_err: float
    max_p_grav_res: float
    max_dF_step: float


@lru_cache(maxsize=1)
def run_round37_fast_smoke() -> Round37FastSmokeResult:
    from . import _round37_qhopfion_stroboscopic_shamir_and_weber_dk_closures as core

    return Round37FastSmokeResult(**core.run_round37_fast_smoke_core())


@lru_cache(maxsize=1)
def verify_l816_isorotating_qhopfion_cap_stabilization_closure() -> (
    IsorotatingQHopfionCapClosureResult
):
    from . import _round37_qhopfion_stroboscopic_shamir_and_weber_dk_closures as core

    return IsorotatingQHopfionCapClosureResult(**core.verify_l816_core())


@lru_cache(maxsize=1)
def verify_l447_stroboscopic_breathing_tick_ls12_shamir_b4_speed_lock_closure() -> (
    StroboscopicShamirB4SpeedLockResult
):
    from . import _round37_qhopfion_stroboscopic_shamir_and_weber_dk_closures as core

    return StroboscopicShamirB4SpeedLockResult(**core.verify_l447_core())


@lru_cache(maxsize=1)
def verify_l115_compressible_mach_planck_weber_cavitation_dk_lock_closure() -> (
    CompressibleMachWeberDkLockResult
):
    from . import _round37_qhopfion_stroboscopic_shamir_and_weber_dk_closures as core

    return CompressibleMachWeberDkLockResult(**core.verify_l115_core())
