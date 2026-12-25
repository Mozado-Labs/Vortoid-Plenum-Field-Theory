r"""VPFT Rounds 24-25 Closures: Laguerre Seam Idler Gap & Adiabatic Polarization
Transparency (`L1.2.4`) and Post-Palmer Tolerance-Cone, Lyapunov I_U, Emission KL,
GHZ/W-Zigzag/Doob Retrocausality, T_Vor Handle/ER=EPR, 3-Form C_{nu rho sigma},
Valentini Freeze-Out, & Muchowski MA4 Closures (`L6.2.9`, `NG-IV.66..69`)
(`dag_round24_25_seam_idler_and_post_palmer_closures.py`)
===================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifiers for Rounds 24-25 pure
`CERTIFIED_BU` DAG nodes vetted by `@vpft-hostile-referee`:
  - `L1.2.4_LAGUERRE_SEAM_IDLER_GAP_AND_ADIABATIC_POLARIZATION_TRANSPARENCY`
  - `L6.2.9_POST_PALMER_TOLERANCE_LYAPUNOV_EMISSION_KL_W_ZIGZAG_AND_HANDLE_NOGOS`

Zero exploratory-module imports; not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class LaguerreSeamIdlerTransparencyResult:
    passed_all_assertions: bool
    # Section 1: SymPy exact analytic identities
    sympy_all_zero: bool
    so3_haar_var_Q_exact: str
    so3_haar_var_U_exact: str
    # Section 2: 3D rotated two-grain Laguerre/Voronoi seam & spectral gaps
    unrel_chi: int
    lloyd_chi: int
    unrel_maxwell_c2_min: float
    lloyd_maxwell_c2_min: float
    nonzero_k_kd_zero_modes_total: int
    chiral_anticomm_err: float
    raw_is_bipartite: bool
    frustrated_seam_faces_before: int
    frustrated_contacts_after: int
    subdivided_quotient_is_bipartite: bool
    subdivided_supercell_is_bipartite: bool
    de_seam_bulk_curl_planck_gev: float
    de_seam_bulk_curl_lhaaso_gev: float
    de_seam_kd_optical_unrel_planck_gev: float
    de_seam_kd_optical_unrel_lhaaso_gev: float
    # Section 3: Coupled N=40 3-grid CN + N=300 first-order Duhamel sweep + Diagnostic Bell
    cn_convergence_order_verified: bool
    expm_unitarity_err: float
    cn_order_200_400: float
    cn_order_400_800: float
    cn_max_norm_err: float
    suppression_dn_1p0_to_8p0: float
    gapped_8p0_dn_H: float
    bell_diag_classification: str
    resonant_control_d_which: float
    gapped_8p0_d_which: float
    resonant_control_s_chsh: float
    gapped_8p0_s_chsh_err_vs_2sqrt2: float
    # Section 4: Micius visibility & conservative adiabatic extrapolation
    micius_vis_classification: str
    micius_delta_phi_bound_rad: float
    micius_clearance_lhaaso_kdk2: float
    micius_clearance_planck_kdk2: float
    micius_clearance_lhaaso_kdk3: float
    micius_clearance_planck_kdk3: float
    micius_adiab_classification: str
    micius_adiab_floor_planck_gev: float
    micius_adiab_floor_lhaaso_gev: float
    micius_adiab_gauss_exp_planck: float
    micius_adiab_gauss_exp_lhaaso: float
    micius_adiab_total_dn_planck: float
    micius_adiab_total_dn_lhaaso: float
    # Section 5: 3D GL SO(3) Haar cancellation & multi-grain 1/sqrt(N) scaling
    so3_haar_mean_Q: float
    so3_haar_mean_U: float
    so3_haar_var_Q_err: float
    so3_haar_var_U_err: float
    random_walk_slope: float
    # Section 6: Operator bank cross-check (SEAM.LAGUERRE_ANISO_IDLER_SCATTER_6)
    opbank_registry_match_err: float
    opbank_so2_covariance_err: float
    opbank_unitarity_err: float


@dataclass(frozen=True)
class PostPalmerClosuresResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    # R24A: Niven cyclotomic, finite-L tolerance cone, & Arnold cat-map Lyapunov double-bind
    r24a_total_coprime_pairs: int
    r24a_rational_q_values: tuple[int, ...]
    r24a_cyclotomic_max_res: int
    r24a_L_crit_exact: int
    # R24B: Core Lean 4 v4.28.0 Section 9 kernel + T_Kel(2) 2-pair BKSF + 4-qubit DH diagnostic
    r24b_lean4_kernel_verified: bool
    r24b_lean4_returncode: int
    r24b_lean4_prior_10_preserved: bool
    r24b_lean4_section9_theorem: str
    r24b_lean4_section9_axioms: tuple[str, ...]
    r24b_lean4_zero_sorry_ax: bool
    r24b_lean4_zero_classical_choice: bool
    r24b_lhv_max_abs_S1: float
    r24b_lhv_max_abs_S2: float
    r24b_lhv_max_abs_sum: float
    r24b_tkel2_n_logical: int
    r24b_tkel2_bianchi_verified: int
    r24b_tkel2_total_viols: int
    r24b_tkel2_rank_stabs_plus_dimers: int
    r24b_dh_4q_model_role: str
    r24b_dh_4q_sum_err: float
    r24b_dh_4q_max_signaling: float
    # R24C: Emission-surface S^2 FP KL + factorized I_U 4-way no-go + finite-T signaling
    r24c_quantum_trace_model_role: str
    r24c_quantum_trace_max_sig: float
    # R25A: T_Vor graph 1-handles & punctured tubes + equilibrium/dynamic classical handle + ER=EPR
    r25a_global_max_hodge_zero: float
    r25a_global_max_str_err: float
    r25a_dynamic_max_ftl_signaling: float
    r25a_quantum_erepr_model_role: str
    # R25B: Retrocausal GHZ, W-zigzag entanglement swapping, & Doob KL arrow
    r25b_ghz_sympy_res: int
    r25b_ghz_overlap_count: int
    r25b_ghz_all4_mermin_count: int
    r25b_kl_sympy_pythagorean_res: int
    # R25C: 4D 3-form C_{nu rho sigma}, Valentini reheating, Zurek envariance, & Muchowski MA4
    r25c_3form_rank_M4F: int
    r25c_3form_propagating_pols: int
    r25c_maxwell_propagating_pols: int
    r25c_3form_force_R_exponent: int
    r25c_3form_bosonic_exhaustion_pct: float
    r25c_valentini_ode_res: int
    r25c_valentini_rk4_verified: bool
    r25c_zurek_model_role: str
    r25c_zurek_max_born_err: float
    r25c_muchowski_frozen_P: float
    r25c_muchowski_qm_P: float
    r25c_muchowski_cn_verified: bool
    r25c_muchowski_order_P_2: float
    r25c_muchowski_order_L2_2: float
    # Operator bank cross-check (QM.TVOR_HANDLE_DEFECT_CURL_15)
    opbank_handle_all_nullity_4: bool
    opbank_handle_max_zero_ev: float
    opbank_handle_min_ev4_gap: float
    opbank_handle_max_ref_diff: float


@lru_cache(maxsize=1)
def verify_laguerre_seam_idler_gap_and_adiabatic_polarization_transparency() -> (
    LaguerreSeamIdlerTransparencyResult
):
    """Verify `L1.2.4_LAGUERRE_SEAM_IDLER_GAP_AND_ADIABATIC_POLARIZATION_TRANSPARENCY`."""
    from . import _round24_laguerre_seam_idler_gap_and_polarization_transparency as m

    res = m.run_laguerre_seam_idler_gap_and_polarization_transparency_suite()
    sym = res["sympy_analytic"]
    seam = res["laguerre_seam_3d"]
    geom = seam["two_grain_geometry"]
    bip = seam["idler_micro_eddy_bipartition"]
    gaps = seam["seam_spectral_gaps"]
    cn = res["cn_scattering_convergence"]
    wp = cn["wavepacket_traversal"]
    bell = cn["bell_singlet_chsh_diagnostic"]
    mic = res["micius_and_tabletop_bounds"]
    vis = mic["micius_bell_visibility_comparison"]
    adiab = mic["micius_adiabatic_extrapolation"]
    haar = res["so3_haar_averaging"]
    opb = res["operator_bank_crosscheck"]

    sym_zero = all(
        int(sym[k]) == 0
        for k in (
            "zero_slip_idler_residual",
            "odd_cycle_subdivided_parity",
            "gaussian_wavepacket_norm_residual",
            "gaussian_adiabatic_bound_residual",
            "h6_trace_minus_2omega_id_residual",
            "h6_hermiticity_max_residual",
            "h6_so2_rotation_covariance_max_residual",
            "h6_z2_lead_exchange_max_residual",
            "so3_haar_mean_Q_exact",
            "so3_haar_mean_U_exact",
        )
    )

    return LaguerreSeamIdlerTransparencyResult(
        passed_all_assertions=bool(res["passed_all_assertions"]),
        sympy_all_zero=sym_zero,
        so3_haar_var_Q_exact=str(sym["so3_haar_var_Q_exact_rational"]),
        so3_haar_var_U_exact=str(sym["so3_haar_var_U_exact_rational"]),
        unrel_chi=int(geom["unrel_chi"]),
        lloyd_chi=int(geom["lloyd_chi"]),
        unrel_maxwell_c2_min=float(min(geom["unrel_maxwell_c2_across"])),
        lloyd_maxwell_c2_min=float(min(geom["lloyd_maxwell_c2_across"])),
        nonzero_k_kd_zero_modes_total=int(
            geom["nonzero_k_kd_zero_modes_unrel"] + geom["nonzero_k_kd_zero_modes_lloyd"]
        ),
        chiral_anticomm_err=float(geom["chiral_anticomm_err"]),
        raw_is_bipartite=bool(bip["raw_is_bipartite"]),
        frustrated_seam_faces_before=int(bip["frustrated_seam_faces_before"]),
        frustrated_contacts_after=int(bip["frustrated_contacts_after"]),
        subdivided_quotient_is_bipartite=bool(bip["subdivided_quotient_is_bipartite"]),
        subdivided_supercell_is_bipartite=bool(bip["subdivided_supercell_is_bipartite"]),
        de_seam_bulk_curl_planck_gev=float(gaps["Delta_E_seam_bulk_curl_planck_GeV"]),
        de_seam_bulk_curl_lhaaso_gev=float(gaps["Delta_E_seam_bulk_curl_lhaaso_GeV"]),
        de_seam_kd_optical_unrel_planck_gev=float(gaps["Delta_E_kd_optical_unrel_planck_GeV"]),
        de_seam_kd_optical_unrel_lhaaso_gev=float(gaps["Delta_E_kd_optical_unrel_lhaaso_GeV"]),
        cn_convergence_order_verified=bool(cn["convergence_order_verified"]),
        expm_unitarity_err=float(cn["expm_unitarity_err"]),
        cn_order_200_400=float(cn["cn_convergence_order_200_400"]),
        cn_order_400_800=float(cn["cn_convergence_order_400_800"]),
        cn_max_norm_err=float(cn["cn_max_norm_err"]),
        suppression_dn_1p0_to_8p0=float(wp["suppression_Delta_n_1p0_to_8p0"]),
        gapped_8p0_dn_H=float(wp["sweep_Omega_id_over_omega_0"][-1]["Delta_n_idler_H"]),
        bell_diag_classification=str(bell["classification"]),
        resonant_control_d_which=float(bell["resonant_control_D_which"]),
        gapped_8p0_d_which=float(bell["gapped_8p0_D_which"]),
        resonant_control_s_chsh=float(bell["resonant_control_S_CHSH"]),
        gapped_8p0_s_chsh_err_vs_2sqrt2=float(bell["gapped_8p0_abs_err_vs_2sqrt2"]),
        micius_vis_classification=str(vis["classification"]),
        micius_delta_phi_bound_rad=float(vis["Micius_required_delta_phi_seam_bound_rad"]),
        micius_clearance_lhaaso_kdk2=float(vis["Micius_clearance_orders_LHAASO_O_kdk2"]),
        micius_clearance_planck_kdk2=float(vis["Micius_clearance_orders_Planck_O_kdk2"]),
        micius_clearance_lhaaso_kdk3=float(vis["Micius_clearance_orders_LHAASO_O_kdk3"]),
        micius_clearance_planck_kdk3=float(vis["Micius_clearance_orders_Planck_O_kdk3"]),
        micius_adiab_classification=str(adiab["classification"]),
        micius_adiab_floor_planck_gev=float(adiab["Delta_E_floor_planck_GeV"]),
        micius_adiab_floor_lhaaso_gev=float(adiab["Delta_E_floor_lhaaso_GeV"]),
        micius_adiab_gauss_exp_planck=float(adiab["gaussian_exponent_planck"]),
        micius_adiab_gauss_exp_lhaaso=float(adiab["gaussian_exponent_lhaaso"]),
        micius_adiab_total_dn_planck=float(adiab["N_seams_times_Delta_n_planck"]),
        micius_adiab_total_dn_lhaaso=float(adiab["N_seams_times_Delta_n_lhaaso"]),
        so3_haar_mean_Q=float(haar["exact_SO3_Haar_mean_Q"]),
        so3_haar_mean_U=float(haar["exact_SO3_Haar_mean_U"]),
        so3_haar_var_Q_err=float(haar["var_Q_err_vs_1_over_945"]),
        so3_haar_var_U_err=float(haar["var_U_err_vs_1_over_945"]),
        random_walk_slope=float(haar["random_walk_power_law_slope"]),
        opbank_registry_match_err=float(opb["max_registry_match_err"]),
        opbank_so2_covariance_err=float(opb["max_so2_rotation_covariance_err"]),
        opbank_unitarity_err=float(opb["max_scattering_unitarity_err"]),
    )


@lru_cache(maxsize=2)
def verify_post_palmer_tolerance_lyapunov_emission_kl_w_zigzag_and_handle_nogos(
    verify_lean_kernel: bool = True,
) -> PostPalmerClosuresResult:
    """Verify `L6.2.9_POST_PALMER_TOLERANCE_LYAPUNOV_EMISSION_KL_W_ZIGZAG_AND_HANDLE_NOGOS`."""
    from . import _round24_25_post_palmer_iu_w_zigzag_handle_and_malus_closures as m

    res = m.run_post_palmer_iu_w_zigzag_handle_and_malus_closures_suite(
        verify_lean_kernel=verify_lean_kernel
    )
    r24a = res["r24a_niven_cone_and_lyapunov"]
    a1 = r24a["part_A1_niven_cyclotomic_audit"]
    a2 = r24a["part_A2_finite_L_tolerance_cone_collapse"]

    r24b = res["r24b_lean4_and_tkel2_multipair"]
    l4 = r24b["lean4_section9_audit"]
    lhv = r24b["zsqrt2_256_lhv_crosscheck"]
    tk2 = r24b["tkel2_multipair_bksf"]
    dh4 = r24b["dh_4qubit_simultaneous_chsh"]
    tk2_viols = (
        int(tk2["car_AB_viol"])
        + int(tk2["car_AA_viol"])
        + int(tk2["viol_BW"])
        + int(tk2["viol_AW"])
        + int(tk2["viol_WW"])
        + int(tk2["su2_viol"])
        + int(tk2["plaq_viol"])
        + int(tk2["torus_viol"])
        + int(tk2["inter_dimer_viol"])
        + int(tk2["cross_pair_viol"])
    )

    r24c = res["r24c_emission_kl_and_iu_conditioning"]
    c3q = r24c["part_C3_finite_T_emit_signaling_vs_quantum_trace"]["quantum_operator_trace_comparison"]

    r25a = res["r25a_tvor_handles_and_er_epr"]
    d1 = r25a["part_D1_tvor_handles_and_supertrace_killer"]
    d2b = r25a["part_D2b_dynamic_setting_coupled_handle_ode"]
    d2c = r25a["part_D2c_quantum_er_epr_comparison"]

    r25b = res["r25b_retrocausal_ghz_w_zigzag_and_kl_arrow"]
    b1 = r25b["part_B1_test_A1_GHZ"]
    b3 = r25b["part_B3_test_A3_kl_arrow"]

    r25c = res["r25c_3form_valentini_envariance_and_muchowski_m1"]
    c1 = r25c["part_c1_3form_nogo"]
    c2 = r25c["part_c2_valentini_reheating"]
    c3 = r25c["part_c3_zurek_envariance"]
    c4 = r25c["part_c4_muchowski_m1"]

    opb = res["operator_bank_crosscheck"]

    return PostPalmerClosuresResult(
        passed_all_assertions=bool(res["passed_all_assertions"]),
        nogo_ids_closed=tuple(str(x) for x in res["nogo_ids_closed"]),
        r24a_total_coprime_pairs=int(a1["total_coprime_pairs_audited"]),
        r24a_rational_q_values=tuple(int(q) for q in a1["rational_q_values"]),
        r24a_cyclotomic_max_res=int(a1["cyclotomic_identity_max_residual"]),
        r24a_L_crit_exact=int(a2["L_crit_exact"]),
        r24b_lean4_kernel_verified=bool(l4["kernel_verified"]),
        r24b_lean4_returncode=int(l4["returncode"]),
        r24b_lean4_prior_10_preserved=bool(l4["prior_10_preserved"]),
        r24b_lean4_section9_theorem=str(l4["section9_theorem"]),
        r24b_lean4_section9_axioms=tuple(str(ax) for ax in l4["section9_axioms"]),
        r24b_lean4_zero_sorry_ax=bool(l4["zero_sorry_ax"]),
        r24b_lean4_zero_classical_choice=bool(l4["zero_classical_choice"]),
        r24b_lhv_max_abs_S1=float(lhv["lhv_max_abs_S1"]),
        r24b_lhv_max_abs_S2=float(lhv["lhv_max_abs_S2"]),
        r24b_lhv_max_abs_sum=float(lhv["lhv_max_abs_S1_plus_S2"]),
        r24b_tkel2_n_logical=int(tk2["n_logical_qubits"]),
        r24b_tkel2_bianchi_verified=int(tk2["bianchi_verified"]),
        r24b_tkel2_total_viols=tk2_viols,
        r24b_tkel2_rank_stabs_plus_dimers=int(tk2["rank_stabs_plus_8_dimers"]),
        r24b_dh_4q_model_role=str(dh4["model_role"]),
        r24b_dh_4q_sum_err=float(dh4["max_sum_tsirelson_err"]),
        r24b_dh_4q_max_signaling=float(dh4["max_1body_signaling_err"]),
        r24c_quantum_trace_model_role=str(c3q["model_role"]),
        r24c_quantum_trace_max_sig=float(c3q["max_delta_P_sig_all_T_ge_0"]),
        r25a_global_max_hodge_zero=float(d1["global_max_hodge_zero_mode_abs"]),
        r25a_global_max_str_err=float(d1["global_max_str_err_vs_chi"]),
        r25a_dynamic_max_ftl_signaling=float(d2b["max_ftl_signaling_delta_P_A"]),
        r25a_quantum_erepr_model_role=str(d2c["model_role"]),
        r25b_ghz_sympy_res=int(b1["sympy_product_identity_residual"]),
        r25b_ghz_overlap_count=int(b1["n_overlap_xxx_with_y_intersection"]),
        r25b_ghz_all4_mermin_count=int(b1["n_satisfying_all_4_mermin"]),
        r25b_kl_sympy_pythagorean_res=int(b3["sympy_pythagorean_kl_residual"]),
        r25c_3form_rank_M4F=int(c1["M_4F_rank"]),
        r25c_3form_propagating_pols=int(c1["three_form_propagating_polarizations"]),
        r25c_maxwell_propagating_pols=int(c1["maxwell_propagating_polarizations"]),
        r25c_3form_force_R_exponent=int(c1["membrane_shell_force_R_exponent"]),
        r25c_3form_bosonic_exhaustion_pct=float(c1["master_action_3d_bosonic_exhaustion_pct"]),
        r25c_valentini_ode_res=int(c2["sympy_desitter_ode_residual"]),
        r25c_valentini_rk4_verified=bool(c2["convergence_order_verified"]),
        r25c_zurek_model_role=str(c3["model_role"]),
        r25c_zurek_max_born_err=float(c3["numerical_max_born_prob_err"]),
        r25c_muchowski_frozen_P=float(c4["sympy_frozen_cascade_P"]),
        r25c_muchowski_qm_P=float(c4["sympy_quantum_malus_P"]),
        r25c_muchowski_cn_verified=bool(c4["convergence_order_verified"]),
        r25c_muchowski_order_P_2=float(c4["cn_fv_convergence_order_P"][1]),
        r25c_muchowski_order_L2_2=float(c4["cn_fv_convergence_order_L2"][1]),
        opbank_handle_all_nullity_4=bool(opb["all_nullity_eq_4"]),
        opbank_handle_max_zero_ev=float(opb["max_harmonic_zero_ev"]),
        opbank_handle_min_ev4_gap=float(opb["min_ev4_spectral_gap"]),
        opbank_handle_max_ref_diff=float(opb["max_ref_laplacian_diff"]),
    )
