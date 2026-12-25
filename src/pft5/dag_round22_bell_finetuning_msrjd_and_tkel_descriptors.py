r"""VPFT Round 22 Closures: Nonlinear Time-Symmetric Wood-Spekkens Fine-Tuning No-Go (NG-IV.61),
Classical MSRJD Marcinkiewicz & Diffusive chi_FR=-1 Fermion-Sign No-Go (NG-IV.62), and
1-Wing Commuting Classical-Field Gelfand Positivstellensatz (NG-IV.63) + Antipodal T_Kel(1)
Deutsch-Hayden Descriptors & Renou Real-vs-Complex / VPFT Symplectic J^2=-I Gate
(`dag_round22_bell_finetuning_msrjd_and_tkel_descriptors.py`)
==============================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier for Round 22's pure `CERTIFIED_BU`
DAG node `L6.2.7_WOOD_SPEKKENS_MSRJD_DIFFUSIVE_FR_AND_COMMUTING_GELFAND_NOGOS` vetted by
`@vpft-hostile-referee` (zero exploratory imports; not eagerly imported in `pft5/__init__.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class WoodSpekkensMSRJDDiffusiveFRAndGelfandResult:
    passed_all_assertions: bool
    # Section 1: NG-IV.61 + Picard-Lefschetz Diagnostic
    a1_bvp_order_p_S_cl: float
    a1_bvp_I_bits: float
    a1_gap_above_hall_bits: float
    a1_breaks_ng_iv_59_factorized: bool
    a2_sympy_all_zero: bool
    a2_codimension_zero_signaling: int
    a2_bvp_prior_jacobian_rank: int
    a2_bvp_dipolar_jacobian_rank: int
    a2_sens_beta_temp: float
    a2_sens_angle_alpha0: float
    a2_continuous_signaling_ptp: float
    a2_active_fourier_harmonics: int
    a3_classification: str
    a3_sympy_codim0_all_zero: bool
    a3_opbank_ctp_err: float
    a3_random50_max_Z_err: float
    a3_random50_max_signaling: float
    # Section 2: NG-IV.62a/b + Lorentzian Homotopy Diagnostic
    b1_sympy_all_zero: bool
    b1_msrjd_order_p: float
    b1_msrjd_N_minus_LHV: float
    b1_pawula_f_min: float
    b1_moyal_W_min_N96: float
    b2_integral_K_FR: float
    b2_measured_decay_rate: float
    b2_dyson_order_p: float
    b2_dyson_N_minus_M96: float
    b2_dyson_global_max_S_LP: float
    b3_classification: str
    b3_max_lorentzian_mod_err: float
    b3_sw_quad_S_err: float
    b3_singlet_N_minus_LHV: float
    # Section 3: NG-IV.63 + Antipodal T_Kel(1) DH & Renou / VPFT J^2=-I
    c1_classification: str
    c1_tkel_tr_p_cycle: float
    c1_tkel_dh_bank_err: float
    c1_microcausality_err: float
    c1_max_locality_err_A: float
    c1_max_locality_err_B: float
    c1_max_signaling: float
    c1_chsh_tsirelson_err: float
    c1_comm_A_norm: float
    c1_comm_B_norm: float
    c2_sympy_all_zero: bool
    c2_max_highs_lp_abs_S: float
    c3_classical_max_T: float
    c3_complex_T: float
    c3_two_source_R4_doubled_T: float
    c3_best_real_numeric_T: float
    c3_renou_npa_bound: float
    c3_vpft_j_classification: str
    c3_vpft_j_all_sympy_zero: bool
    c3_vpft_j32_sq_err: float
    c3_vpft_T_symplectic_real_block: float
    c3_vpft_T_err_vs_6sqrt2: float


@lru_cache(maxsize=1)
def verify_wood_spekkens_msrjd_diffusive_fr_and_commuting_gelfand() -> (
    WoodSpekkensMSRJDDiffusiveFRAndGelfandResult
):
    """Verify `L6.2.7_WOOD_SPEKKENS_MSRJD_DIFFUSIVE_FR_AND_COMMUTING_GELFAND_NOGOS`."""
    from . import _round22_bell_finetuning_msrjd_fr_and_local_tkel_descriptors as r22

    res = r22.run_round22_bell_foundations_bundle()
    s1 = res["section1"]
    s2 = res["section2"]
    s3 = res["section3"]

    a1 = s1["part_a1_nonlinear_skyrme_bvp"]
    a2 = s1["part_a2_wood_spekkens_nogo"]
    a3 = s1["part_a3_picard_lefschetz_ctp"]

    b1 = s2["part_b1_msrjd_marcinkiewicz_nogo"]
    b2 = s2["part_b2_diffusive_fr_sign_nogo"]
    b3 = s2["part_b3_lorentzian_homotopy_comparison"]

    c1 = s3["part_c1_tkel_dh_local_descriptors"]
    c2 = s3["part_c2_commuting_gelfand_nogo"]
    c3 = s3["part_c3_renou_complex_gate_and_vpft_j"]
    c3_j = c3["vpft_symplectic_hopf_j_lock"]
    c3_j_sym = all(int(v) == 0 for v in c3_j["native_symplectic_hopf_sympy_residuals"].values())

    return WoodSpekkensMSRJDDiffusiveFRAndGelfandResult(
        passed_all_assertions=bool(res["passed_all_assertions"]),
        a1_bvp_order_p_S_cl=float(a1["bvp_3d_noncoplanar_convergence"]["order_p_S_cl"]),
        a1_bvp_I_bits=float(a1["non_additivity_and_ng_iv_59_break"]["I_bvp_bits"]),
        a1_gap_above_hall_bits=float(a1["non_additivity_and_ng_iv_59_break"]["gap_above_hall_bits"]),
        a1_breaks_ng_iv_59_factorized=bool(
            a1["non_additivity_and_ng_iv_59_break"]["breaks_NG_IV_59_factorized_obstruction"]
        ),
        a2_sympy_all_zero=bool(a2["sympy_wood_spekkens_proof"]["all_residuals_zero"]),
        a2_codimension_zero_signaling=int(
            a2["sympy_wood_spekkens_proof"]["codimension_zero_signaling_manifold"]
        ),
        a2_bvp_prior_jacobian_rank=int(
            a2["jacobian_and_sensitivities"]["bvp_source_prior_jacobian_rank"]
        ),
        a2_bvp_dipolar_jacobian_rank=int(
            a2["jacobian_and_sensitivities"]["physical_dipolar_bvp_jacobian_rank"]
        ),
        a2_sens_beta_temp=float(
            a2["jacobian_and_sensitivities"]["sensitivity_temperature_beta_norm"]
        ),
        a2_sens_angle_alpha0=float(
            a2["jacobian_and_sensitivities"]["sensitivity_analyzer_angle_alpha0_norm"]
        ),
        a2_continuous_signaling_ptp=float(
            a2["continuous_angle_infinite_tower"]["continuous_circle_signaling_ptp"]
        ),
        a2_active_fourier_harmonics=int(
            a2["continuous_angle_infinite_tower"]["nonzero_harmonics_gt_1e6"]
        ),
        a3_classification=str(a3["classification"]),
        a3_sympy_codim0_all_zero=bool(a3["sympy_codimension0_proof"]["all_residuals_zero"]),
        a3_opbank_ctp_err=float(
            a3["operator_bank_crosscheck"]["max_abs_err_vs_schwinger_keldysh_singlet_ctp_4"]
        ),
        a3_random50_max_Z_err=float(
            a3["random_perturbation_50draw_eps0p2_zero_finetuning"]["max_Z_minus_1"]
        ),
        a3_random50_max_signaling=float(
            a3["random_perturbation_50draw_eps0p2_zero_finetuning"]["max_signaling_dP"]
        ),
        b1_sympy_all_zero=bool(b1["symbolic_msrjd_vs_sk"]["all_residuals_zero"]),
        b1_msrjd_order_p=float(b1["classical_msrjd_skewed"]["observed_order_p"]),
        b1_msrjd_N_minus_LHV=float(b1["classical_msrjd_skewed"]["bell_chsh_highs_lp"]["N_minus_LHV"]),
        b1_pawula_f_min=float(b1["pawula_trunc3_marcinkiewicz_failure"]["f_min"]),
        b1_moyal_W_min_N96=float(b1["quantum_moyal_comparison"]["per_grid"]["96"]["W_min"]),
        b2_integral_K_FR=float(b2["exact_analytical_identities"]["integral_K_FR_over_SU2"]),
        b2_measured_decay_rate=float(
            b2["classical_diffusive_sign_obstruction"]["measured_asymptotic_decay_rate"]
        ),
        b2_dyson_order_p=float(b2["two_soliton_antisymmetrized_dyson"]["S_surv_observed_order_p"]),
        b2_dyson_N_minus_M96=float(
            b2["two_soliton_antisymmetrized_dyson"]["bell_chsh_highs_lp"]["N_minus_LHV_M96"]
        ),
        b2_dyson_global_max_S_LP=float(
            b2["two_soliton_antisymmetrized_dyson"]["bell_chsh_highs_lp"][
                "global_adversarial_max_S_LP_M64"
            ]
        ),
        b3_classification=str(b3["classification"]),
        b3_max_lorentzian_mod_err=float(b3["max_lorentzian_modulus_err"]),
        b3_sw_quad_S_err=float(b3["stratonovich_weyl_3grid_quadrature"]["n_theta=16"]["abs_S_minus_2sqrt2"]),
        b3_singlet_N_minus_LHV=float(b3["singlet_highs_lp"]["N_minus_LHV"]),
        c1_classification=str(c1["classification"]),
        c1_tkel_tr_p_cycle=float(c1["tkel_tr_p_cycle"]),
        c1_tkel_dh_bank_err=float(c1["tkel_bank_dh_chsh_match_err"]),
        c1_microcausality_err=float(c1["microcausality_commutator_err"]),
        c1_max_locality_err_A=float(c1["max_locality_err_A"]),
        c1_max_locality_err_B=float(c1["max_locality_err_B"]),
        c1_max_signaling=max(float(c1["max_signaling_A"]), float(c1["max_signaling_B"])),
        c1_chsh_tsirelson_err=float(c1["chsh_tsirelson_err"]),
        c1_comm_A_norm=float(c1["comm_A_norm"]),
        c1_comm_B_norm=float(c1["comm_B_norm"]),
        c2_sympy_all_zero=bool(c2["sympy_positivstellensatz"]["all_residuals_zero"]),
        c2_max_highs_lp_abs_S=float(c2["max_highs_lp_abs_S"]),
        c3_classical_max_T=float(c3["classical_bilocal"]["classical_max_T"]),
        c3_complex_T=float(c3["complex_qm_comparison"]["T_complex"]),
        c3_two_source_R4_doubled_T=float(
            c3["real_qm_obstruction"]["two_source_R4_doubled_exact_POVM_T"]
        ),
        c3_best_real_numeric_T=float(c3["real_qm_obstruction"]["best_real_numeric_T"]),
        c3_renou_npa_bound=float(c3["real_qm_obstruction"]["renou_universal_real_NPA_bound"]),
        c3_vpft_j_classification=str(c3_j["classification"]),
        c3_vpft_j_all_sympy_zero=bool(c3_j_sym),
        c3_vpft_j32_sq_err=float(c3_j["numeric_J32_sq_plus_I_err"]),
        c3_vpft_T_symplectic_real_block=float(c3_j["T_symplectic_real_block"]),
        c3_vpft_T_err_vs_6sqrt2=float(c3_j["err_vs_6_sqrt2"]),
    )
