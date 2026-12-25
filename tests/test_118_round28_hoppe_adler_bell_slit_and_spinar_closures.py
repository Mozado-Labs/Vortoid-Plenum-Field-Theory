"""Tests for Pillar 118: Round 28 Closures (L6.2.11 Hoppe Matrix Fluid, L7.1.4 Supertrace,
Majorana 76Ge X-Rays, & Spinar Condensation NG-IV.74..75; L6.2.12 Conditional-Slice Optical
Guidance, Bell-Bohm-Sudbery GHZ/Renou/Avalanche, & Wave 5 Bridge Audit NG-IV.76..77)."""

from __future__ import annotations

import math

import pytest

from pft5.dag_round28_hoppe_adler_bell_slit_and_spinar_closures import (
    verify_conditional_slice_guidance_bell_ghz_and_bridge_audit,
    verify_hoppe_matrix_fluid_supertrace_xray_and_spinar_closure,
    verify_round28_fast_algebraic_and_lean4_smoke,
)


def test_round28_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) verification of Lean 4 Section 10 declaration, bipartite realizability, and cosmic ceiling."""
    res = verify_round28_fast_algebraic_and_lean4_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.bipartite_realizability_err < 1.0e-15
    assert res.N_max_fundamental_qubits == 606
    assert abs(res.majorana_prefactor - 0.1240) < 0.001


@pytest.mark.slow
def test_l6211_hoppe_matrix_fluid_supertrace_xray_and_spinar_closure() -> None:
    """Verify L6.2.11 & NG-IV.74..75: Hoppe fluid axioms, supertrace, Cartan zero modes, Majorana X-rays, & Spinars."""
    res = verify_hoppe_matrix_fluid_supertrace_xray_and_spinar_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.74", "NG-IV.75")

    # Derivations H1-H3 & Check S1-A
    assert res.thm1_idempotent_derivation_res == 0
    assert res.thm2_real_J_commutant_dim == 8
    assert res.thm2_iso_product_err < 1.0e-14
    assert 0.90 <= res.weyl_convergence_order <= 1.10
    assert res.kelvin_C_B_K2_cancel_res == 0
    assert res.zeitlin_dC_norm_nonzero > 0.1
    assert res.hoppe_bosonic_jacobi_dC_res == 0
    assert res.hoppe_fermionic_ward_res == 0
    assert res.native_diag_force_max_err < 1.0e-13
    assert res.native_diag_force_sum_max < 1.0e-13
    assert res.pair_2x2_confining_res == 0

    # Milestone 1 & NG-IV.74 (cosmic ceiling, tachyonic canonical lambda_tilde, Cartan zero modes, Kramers zero sign)
    assert res.N_max_fundamental_qubits == 606
    assert res.canonical_tachyonic_hermitian_res == 0
    assert res.canonical_tachyonic_x2_coeff_res == 0
    assert res.cartan_nullity_K4 == 8
    assert res.cartan_nullity_K8 == 16
    assert res.offdiag_berezin_rel_err_K4 < 1.0e-12
    assert res.offdiag_berezin_rel_err_K8 < 1.0e-12
    assert res.su4_kramers_max_split < 1.0e-12
    assert res.su4_min_real_det > 0.0
    assert res.su4_max_rel_imag_det < 1.0e-12

    # Milestone 2 & NG-IV.75 (Majorana 76Ge X-rays & colored grain cutoff)
    assert abs(res.majorana_76Ge_prefactor - 0.1240) < 0.001
    assert res.lam_max_white_at_rC_1e7 < 3.1e-15
    assert 6.45 < res.white_csl_exclusion_orders < 6.60
    assert 3.6e11 < res.f_dom_Hz < 3.8e11
    assert 6.0e-15 < res.colored_xray_suppression_19keV < 7.0e-15
    assert res.electron_only_avalanche_rate_Hz < 1.0e-12

    # Package M3.2 & Checks MF-1/MF-2 (Symplectic K=4,8, Townes BVP, Bipartite Fuzzy Sphere Floquet, Adiabatic LZ)
    assert res.mf1_null_shutoff_and_subluminal_res == 0
    assert res.mf2_bjerknes_sinc_res == 0
    assert 11.65 < res.townes_2d_exact_G_T < 11.76
    assert 1.95 <= res.sv_K4_p12 <= 2.05 and 1.95 <= res.sv_K4_p23 <= 2.05
    assert res.sv_K4_long_dC < 1.0e-13
    assert 1.95 <= res.sv_K8_p12 <= 2.05 and 1.95 <= res.sv_K8_p23 <= 2.05
    assert res.sv_K8_max_dC < 1.0e-13
    assert res.fuzzy_sphere_balance_err < 1.0e-14
    assert res.fuzzy_sphere_C_B_err < 1.0e-14
    assert res.fuzzy_sphere_symp_det_err < 1.0e-4
    assert res.fuzzy_sphere_n_unstable_modes == 18
    assert res.fuzzy_sphere_lyapunov_max > 0.9
    assert res.adiabatic_lz_suppression_R5_vs_R1 < 1.0e-15


@pytest.mark.slow
def test_l6212_conditional_slice_guidance_bell_ghz_and_bridge_audit() -> None:
    """Verify L6.2.12 & NG-IV.76..77: Bell-Bohm 4 timings/GHZ/LP/avalanche, Renou, Tests G1-G8, & Wave 5 bridges."""
    res = verify_conditional_slice_guidance_bell_ghz_and_bridge_audit()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.76", "NG-IV.77")

    # Package M3.1 (DIAGNOSTIC_COMPARISON_MODEL)
    assert res.bell_bohm_model_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert 3.90 <= res.rk4_p12 <= 4.10 and 3.90 <= res.rk4_p23 <= 4.10
    assert res.chsh_4timings_max_S_err < 3.0e-4
    assert res.chsh_4timings_max_sig < 1.0e-12
    assert abs(res.chsh_mc_abs_S - 2.0 * math.sqrt(2.0)) < 0.02
    assert abs(res.ghz_M_ode - 4.0) < 5.0e-4
    assert res.ghz_S_BC_Zcut <= math.sqrt(2.0) + 5.0e-4
    assert abs(res.ghz_S_BC_Xtwist - 2.0 * math.sqrt(2.0)) < 5.0e-4
    assert res.ghz_G50_max_eq_err < 2.0e-3
    assert abs(res.barandes_lp_indivisibility_L1 - 2.0) < 1.0e-10
    assert res.avalanche_exp_law_err < 1.0e-14
    assert res.avalanche_J_ratio_N12 < 2.0e-3

    # Benchmark B (Renou SO(3) grains)
    assert res.renou_model_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.renou_T_global_err < 1.0e-13
    assert res.renou_T_z2flip_err < 1.0e-13

    # Tests G1-G8 & NG-IV.76 (FDT classical guide swamping)
    assert res.g1_and_g7b_sympy_res == 0
    assert res.g2_1m_seam_P_leak < 6.5e-28
    assert res.g2_4km_seam_vis_loss < 5.0e-24
    assert res.g6a_fdt_swamp_ratio > 0.49e56
    assert res.g7_local_flux_rel_err < 1.0e-4
    assert res.g7_global_rays_captured >= 40
    assert res.g7_global_max_upstream_dx > 0.1
    assert res.g8_jacobi_cm_res == 0
    assert 0.994 < res.g8_fein_V_th_10um < 0.996

    # Wave 5 Bridge Audit (NG-IV.77) & Benchmark A Chemistry
    assert res.bridge5a_mean_link_amp > 0.05
    assert res.bridge5a_classical_S_CHSH <= 2.0 + 1.0e-12
    assert res.bridge5a_bo_liouville_res == 0
    assert res.bridge5b_N2_reducible_kl_final > 0.20
    assert res.bridge5b_N4_chaotic_kl_final < 1.0e-4
    assert res.bridge5b_N4_kl_violations == 0
    assert res.chemistry_model_role == "DIAGNOSTIC_COMPARISON_MODEL"
    assert res.h2_R6A_rhf_err_Ha > 0.25
    assert res.h2_R6A_fci_err_Ha < 1.0e-4
    assert res.parahelium_corr_rel_err < 0.01
