r"""VPFT Round 28 Closures: Hoppe-Adler Matrix Fluid, L7.1.4 Supertrace, Majorana 76Ge X-Rays,
Spinar Condensation (`L6.2.11`, `NG-IV.74`..`NG-IV.75`), and Conditional-Slice Optical Guidance,
Bell-Bohm-Sudbery GHZ/Renou/Avalanche, & Bridge Audit (`L6.2.12`, `NG-IV.76`..`NG-IV.77`)
(`dag_round28_hoppe_adler_bell_slit_and_spinar_closures.py`)
====================================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifiers for pure `CERTIFIED_BU` DAG nodes
`L6.2.11_HOPPE_MATRIX_FLUID_SUPERTRACE_XRAY_AND_SPINAR_CLOSURE` and
`L6.2.12_CONDITIONAL_SLICE_OPTICAL_GUIDANCE_BELL_BOHM_GHZ_AND_BRIDGE_AUDIT`
(zero exploratory imports; not eagerly imported in `pft5/__init__.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Round28FastSmokeResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    bipartite_realizability_err: float
    N_max_fundamental_qubits: int
    majorana_prefactor: float


@dataclass(frozen=True)
class HoppeSupertraceXraySpinarResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    thm1_idempotent_derivation_res: int
    thm2_real_J_commutant_dim: int
    thm2_iso_product_err: float
    weyl_convergence_order: float
    kelvin_C_B_K2_cancel_res: int
    zeitlin_dC_norm_nonzero: float
    hoppe_bosonic_jacobi_dC_res: int
    hoppe_fermionic_ward_res: int
    native_diag_force_max_err: float
    native_diag_force_sum_max: float
    pair_2x2_confining_res: int
    K_cosmic: float
    N_max_fundamental_qubits: int
    canonical_tachyonic_hermitian_res: int
    canonical_tachyonic_x2_coeff_res: int
    cartan_nullity_K4: int
    cartan_nullity_K8: int
    offdiag_berezin_rel_err_K4: float
    offdiag_berezin_rel_err_K8: float
    su4_kramers_max_split: float
    su4_min_real_det: float
    su4_max_rel_imag_det: float
    majorana_76Ge_prefactor: float
    lam_max_white_at_rC_1e7: float
    white_csl_exclusion_orders: float
    f_dom_Hz: float
    colored_xray_suppression_19keV: float
    electron_only_avalanche_rate_Hz: float
    mf1_null_shutoff_and_subluminal_res: int
    mf2_bjerknes_sinc_res: int
    townes_2d_exact_G_T: float
    sv_K4_p12: float
    sv_K4_p23: float
    sv_K4_long_dC: float
    sv_K8_p12: float
    sv_K8_p23: float
    sv_K8_max_dC: float
    fuzzy_sphere_balance_err: float
    fuzzy_sphere_C_B_err: float
    fuzzy_sphere_period_closure_err: float
    fuzzy_sphere_symp_det_err: float
    fuzzy_sphere_max_floquet_mod: float
    fuzzy_sphere_lyapunov_max: float
    fuzzy_sphere_n_unstable_modes: int
    adiabatic_lz_suppression_R5_vs_R1: float


@dataclass(frozen=True)
class GuidanceBellGhzBridgeResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    bell_bohm_model_role: str
    rk4_p12: float
    rk4_p23: float
    chsh_4timings_max_S_err: float
    chsh_4timings_max_sig: float
    chsh_4timings_max_eq_drift: float
    chsh_mc_abs_S: float
    chsh_mc_max_sig: float
    ghz_M_ode: float
    ghz_S_BC_Zcut: float
    ghz_S_BC_Xtwist: float
    ghz_G50_max_eq_err: float
    barandes_lp_indivisibility_L1: float
    avalanche_exp_law_err: float
    avalanche_J_ratio_N12: float
    renou_model_role: str
    renou_T_global_err: float
    renou_T_z2flip_err: float
    g1_and_g7b_sympy_res: int
    g2_1m_seam_P_leak: float
    g2_4km_seam_vis_loss: float
    g6a_fdt_swamp_ratio: float
    g7_local_flux_rel_err: float
    g7_global_rays_captured: int
    g7_global_max_upstream_dx: float
    g8_jacobi_cm_res: int
    g8_fein_V_th_10um: float
    bridge5a_mean_link_amp: float
    bridge5a_classical_S_CHSH: float
    bridge5a_bo_liouville_res: int
    bridge5b_N2_reducible_kl_final: float
    bridge5b_N4_chaotic_kl_final: float
    bridge5b_N4_kl_violations: int
    chemistry_model_role: str
    h2_R6A_rhf_err_Ha: float
    h2_R6A_fci_err_Ha: float
    parahelium_E_Ha: float
    parahelium_dE_corr_Ha: float
    parahelium_corr_rel_err: float


@lru_cache(maxsize=1)
def verify_round28_fast_algebraic_and_lean4_smoke() -> Round28FastSmokeResult:
    from . import _round28_hoppe_adler_bell_slit_and_spinar_closures as m

    return Round28FastSmokeResult(**m.run_round28_fast_smoke())


@lru_cache(maxsize=1)
def verify_hoppe_matrix_fluid_supertrace_xray_and_spinar_closure() -> HoppeSupertraceXraySpinarResult:
    from . import _round28_hoppe_adler_bell_slit_and_spinar_closures as m

    return HoppeSupertraceXraySpinarResult(**m.run_l6211_hoppe_supertrace_xray_spinar_suite())


@lru_cache(maxsize=1)
def verify_conditional_slice_guidance_bell_ghz_and_bridge_audit() -> GuidanceBellGhzBridgeResult:
    from . import _round28_hoppe_adler_bell_slit_and_spinar_closures as m

    return GuidanceBellGhzBridgeResult(**m.run_l6212_guidance_bell_ghz_bridge_suite())
