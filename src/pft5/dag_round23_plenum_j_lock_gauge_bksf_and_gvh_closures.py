r"""VPFT Round 23 Closures: Real-Space J-Conjugation Superselection No-Go (NG-IV.64),
100% Gauge-Invariant (W_f = +1) BKSF Deutsch-Hayden Local Descriptors on T_Kel(1) & 218-Edge
Rotated BCC Voronoi Bicrystal, and Classical 3D Fluid Lie-Poisson / Measurement-Disturbance
Dichotomy / Groenewold-van Hove -3 hbar^2 Star-Bracket Unification (NG-IV.65)
(`dag_round23_plenum_j_lock_gauge_bksf_and_gvh_closures.py`)
=============================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier for Round 23's pure `CERTIFIED_BU`
DAG node `L6.2.8_PLENUM_J_CONJUGATION_GAUGE_BKSF_DH_AND_LIE_POISSON_GVH` vetted by
`@vpft-hostile-referee` (zero exploratory imports; not eagerly imported in `pft5/__init__.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class PlenumJConjugationGaugeBKSFAndGVHResult:
    passed_all_assertions: bool
    # Section 1: NG-IV.64 + Diagnostic Real-Symmetric Plenum J-Ferromagnetic Superselection
    a1_classification: str
    a1_opbank_ferromag_err: float
    a1_opbank_su2_err: float
    a1_sympy_all_zero: bool
    a1_single_source_T: float
    a1_single_source_err_vs_6sqrt2: float
    a1_two_source_w_aligned: float
    a1_two_source_T: float
    a1_two_source_err_vs_4sqrt2: float
    a1_shared_bg_20_max_aligned_err: float
    a1_global_clock_max_weight_drift: float
    a1_global_clock_max_T_drift: float
    a2_classification: str
    a2_two_source_gap_over_Lambda_J: float
    a2_quotient_32D_T: float
    a2_quotient_32D_err_vs_6sqrt2: float
    a2_bipartite_cut_ebits: float
    a2_dephased_J_flag_I_bits: float
    a2_bipartite_schmidt_rank: int
    a2_quotient_max_nosignaling_err: float
    a2_max_analytic_T_err: float
    a2_max_sweep_nosignaling_err: float
    a2_all_pairs_x_crit: float
    a2_all_pairs_x_crit_err: float
    a2_S_ebits_at_crit: float
    # Section 2: Exact BKSF Algebraic Topology + Diagnostic W_f = +1 Gauge-Invariant DH
    b1_classification: str
    b1_p_cycle_bank_err: float
    b1_car_and_comm_viols: int
    b1_bianchi_verified: int
    b1_n_logical_qubits: int
    b1_bare_X_violating_edge_count: int
    b2_classification: str
    b2_gauge_and_micro_viols: int
    b2_dh_max_locality_err: float
    b2_dh_max_signaling: float
    b2_dh_tsirelson_err: float
    b2_opbank_chsh_fro_err: float
    b2_full_H_phys_dim: int
    b2_full_H_phys_wf_err: float
    b2_full_H_phys_locality_err: float
    b2_full_H_phys_signaling_err: float
    b3_prism_p_cyc_bank_err: float
    b3_prism_dimer_viols: int
    b3_prism_H_phys_dim: int
    b3_prism_tsirelson_err: float
    b3_bicrystal_V: int
    b3_bicrystal_E: int
    b3_bicrystal_F: int
    b3_bicrystal_C: int
    b3_bicrystal_irregular_cells: int
    b3_bicrystal_viol_BWf_plus_AWf: int
    b3_bicrystal_total_BWf_plus_AWf_pairs: int
    b3_bicrystal_bianchi_verified: int
    b3_bicrystal_dimer_plaq_viol: int
    b3_bicrystal_dimer_plaq_total_pairs: int
    b3_bicrystal_dimer_micro_viol: int
    b3_bicrystal_dh_max_locality_err: float
    b3_bicrystal_dh_tsirelson_err: float
    # Section 3: NG-IV.65a/b/c + Diagnostic S^2 Stratonovich-Weyl Star-Product Unlock
    c1_classification: str
    c1_sympy_all_zero: bool
    c1_opbank_so3_casimir_err: float
    c1_opbank_so3_spectrum_err: float
    c1_lp_max_abs_S: float
    c1_lp_n_minus: float
    c1_abs_S_crn: float
    c2_classification: str
    c2_sympy_all_zero: bool
    c2_rk4_p_rich_proj: float
    c2_rk4_max_proj_norm_err: float
    c2_K3_noninvasive_baseline: float
    c2_max_K3_leggett_garg: float
    c2_max_bell_abs_S_chsh: float
    c2_max_bell_lp_n_minus: float
    c2_max_bell_signaling: float
    c3i_classification: str
    c3i_sympy_all_zero: bool
    c3i_gvh_moyal_anomaly: str
    c3ii_classification: str
    c3ii_sw_neg_num_v1: float
    c3ii_tsirelson_err: float
    c3ii_b2_singlet_err: float
    c3ii_bell_8I_err: float


@lru_cache(maxsize=1)
def verify_plenum_j_conjugation_gauge_bksf_dh_and_lie_poisson_gvh() -> (
    PlenumJConjugationGaugeBKSFAndGVHResult
):
    """Verify `L6.2.8_PLENUM_J_CONJUGATION_GAUGE_BKSF_DH_AND_LIE_POISSON_GVH`."""
    from . import _round23_plenum_j_lock_gauge_bksf_dh_and_lie_poisson_gvh as r23

    res = r23.run_round23_gauge_dh_jlock_and_gvh_bundle()
    s1 = res["section1"]
    s2 = res["section2"]
    s3 = res["section3"]

    a1 = s1["part_a1_conjugation_symmetry_nogo"]
    a2 = s1["part_a2_plenum_j_ferromag_superselection"]

    b1 = s2["part_b1_tkel1_bksf_algebra"]
    b2 = s2["part_b2_tkel1_gauge_invariant_dh"]
    b3 = s2["part_b3_irregular_seam_bksf_dh"]
    b3_pr = b3["pentagonal_prism"]
    b3_bc = b3["bicrystal_nc16_theta065"]

    c1 = s3["part_c1_fluid_lie_poisson_nogo"]
    c2 = s3["part_c2_measurement_disturbance_dichotomy_nogo"]
    c3 = s3["part_c3_groenewold_vanhove_and_sw_star"]
    c3i = c3["c3i_groenewold_van_hove_nogo"]
    c3ii = c3["c3ii_s2_sw_star_product_unlock"]

    a1_sym = a1["sympy_proofs"]
    a1_sym_ok = (
        all(
            int(v) == 0
            for k, v in a1_sym.items()
            if isinstance(v, (int, bool))
            and k not in ("V_lock1_real_dim", "P_lock1_trace_rank")
        )
        and int(a1_sym["V_lock1_real_dim"]) == 8
        and int(a1_sym["P_lock1_trace_rank"]) == 8
    )
    c1_sym_ok = all(
        int(v) == 0 for v in c1["sympy"].values() if isinstance(v, (int, bool))
    )
    c2_sym_ok = all(
        int(v) == 0 for v in c2["sympy"].values() if isinstance(v, (int, bool))
    )
    c3i_sym_ok = all(
        int(v) == 0 for v in c3i["sympy"].values() if isinstance(v, (int, bool))
    )

    b1_viols = (
        int(b1["car_AB_viol"])
        + int(b1["car_AA_viol"])
        + int(b1["viol_BWf"])
        + int(b1["viol_AWf"])
        + int(b1["viol_WfWf"])
        + int(b1["viol_BWt"])
        + int(b1["viol_AWt"])
    )
    b2_viols = (
        int(b2["plaquette_gauge_viol"])
        + int(b2["torus_gauge_viol"])
        + int(b2["su2_symplectic_viol"])
        + int(b2["microcausality_symplectic_viol"])
    )
    b2_dh = b2["dh_benchmark"]
    b2_full = b2_dh["full_H_phys_check"]
    b3_pr_dh = b3_pr["dh_benchmark"]
    b3_bc_dh = b3_bc["dh_benchmark"]

    c2_sweep = c2["sweep"]

    return PlenumJConjugationGaugeBKSFAndGVHResult(
        passed_all_assertions=bool(res["passed_all_assertions"]),
        a1_classification=str(a1["classification"]),
        a1_opbank_ferromag_err=float(
            a1["operator_bank_crosscheck"]["plenum_j_ferromag_lock_16_match_err"]
        ),
        a1_opbank_su2_err=float(a1["operator_bank_crosscheck"]["su2_closure_err"]),
        a1_sympy_all_zero=bool(a1_sym_ok),
        a1_single_source_T=float(a1["single_source_R16"]["T_single_source"]),
        a1_single_source_err_vs_6sqrt2=float(a1["single_source_R16"]["err_vs_6sqrt2"]),
        a1_two_source_w_aligned=float(a1["two_independent_sources_R256"]["w_aligned_canonical"]),
        a1_two_source_T=float(a1["two_independent_sources_R256"]["T_canonical"]),
        a1_two_source_err_vs_4sqrt2=float(a1["two_independent_sources_R256"]["err_vs_4sqrt2"]),
        a1_shared_bg_20_max_aligned_err=float(
            a1["two_independent_sources_R256"]["shared_bg_20_trials_max_aligned_err"]
        ),
        a1_global_clock_max_weight_drift=float(
            a1["global_real_clock_U_t"]["max_50_50_weight_drift"]
        ),
        a1_global_clock_max_T_drift=float(
            a1["global_real_clock_U_t"]["max_T_drift_vs_4sqrt2"]
        ),
        a2_classification=str(a2["classification"]),
        a2_two_source_gap_over_Lambda_J=float(a2["two_source_gap_all_pairs_over_Lambda_J"]),
        a2_quotient_32D_T=float(a2["quotient_32D_isomorphism"]["T_ground_32D"]),
        a2_quotient_32D_err_vs_6sqrt2=float(
            a2["quotient_32D_isomorphism"]["T_ground_err_vs_6sqrt2"]
        ),
        a2_bipartite_cut_ebits=float(
            a2["quotient_32D_isomorphism"]["bipartite_cut"]["entanglement_entropy_ebits"]
        ),
        a2_dephased_J_flag_I_bits=float(
            a2["quotient_32D_isomorphism"]["bipartite_cut"]["dephased_J_flag_mutual_info_bits"]
        ),
        a2_bipartite_schmidt_rank=int(
            a2["quotient_32D_isomorphism"]["bipartite_cut"]["vec_schmidt_rank"]
        ),
        a2_quotient_max_nosignaling_err=float(
            a2["quotient_32D_isomorphism"]["nosignaling"]["max_nosignaling_err"]
        ),
        a2_max_analytic_T_err=float(a2["max_analytic_T_err"]),
        a2_max_sweep_nosignaling_err=float(a2["max_sweep_nosignaling_err"]),
        a2_all_pairs_x_crit=float(a2["critical_threshold"]["all_pairs_x_crit"]),
        a2_all_pairs_x_crit_err=float(a2["critical_threshold"]["all_pairs_x_crit_err"]),
        a2_S_ebits_at_crit=float(a2["critical_threshold"]["S_ebits_at_crit"]),
        b1_classification=str(b1["classification"]),
        b1_p_cycle_bank_err=float(b1["p_cycle_bank_err"]),
        b1_car_and_comm_viols=int(b1_viols),
        b1_bianchi_verified=int(b1["bianchi_verified"]),
        b1_n_logical_qubits=int(b1["n_logical_qubits"]),
        b1_bare_X_violating_edge_count=int(b1["bare_X_violating_edge_count"]),
        b2_classification=str(b2["classification"]),
        b2_gauge_and_micro_viols=int(b2_viols),
        b2_dh_max_locality_err=max(
            float(b2_dh["max_locality_err_A"]), float(b2_dh["max_locality_err_B"])
        ),
        b2_dh_max_signaling=max(
            float(b2_dh["max_signaling_A"]), float(b2_dh["max_signaling_B"])
        ),
        b2_dh_tsirelson_err=float(b2_dh["tsirelson_err"]),
        b2_opbank_chsh_fro_err=float(b2_dh["opbank_chsh_fro_err"]),
        b2_full_H_phys_dim=int(b2_full["dim_H_phys"]),
        b2_full_H_phys_wf_err=float(b2_full["wf_plus1_eig_err"]),
        b2_full_H_phys_locality_err=float(b2_full["full_locality_err"]),
        b2_full_H_phys_signaling_err=float(b2_full["full_signaling_err"]),
        b3_prism_p_cyc_bank_err=float(b3_pr["p_cyc_bank_err"]),
        b3_prism_dimer_viols=int(b3_pr["dimer_plaq_viol"]) + int(b3_pr["dimer_micro_viol"]),
        b3_prism_H_phys_dim=int(b3_pr_dh["full_H_phys_check"]["dim_H_phys"]),
        b3_prism_tsirelson_err=float(b3_pr_dh["tsirelson_err"]),
        b3_bicrystal_V=int(b3_bc["V"]),
        b3_bicrystal_E=int(b3_bc["E"]),
        b3_bicrystal_F=int(b3_bc["F"]),
        b3_bicrystal_C=int(b3_bc["C"]),
        b3_bicrystal_irregular_cells=int(b3_bc["irregular_cells"]),
        b3_bicrystal_viol_BWf_plus_AWf=int(b3_bc["viol_BWf_plus_AWf"]),
        b3_bicrystal_total_BWf_plus_AWf_pairs=int(b3_bc["total_BWf_plus_AWf_pairs"]),
        b3_bicrystal_bianchi_verified=int(b3_bc["bianchi_verified"]),
        b3_bicrystal_dimer_plaq_viol=int(b3_bc["dimer_plaq_viol"]),
        b3_bicrystal_dimer_plaq_total_pairs=int(b3_bc["dimer_plaq_total_pairs"]),
        b3_bicrystal_dimer_micro_viol=int(b3_bc["dimer_micro_viol"]),
        b3_bicrystal_dh_max_locality_err=max(
            float(b3_bc_dh["max_locality_err_A"]), float(b3_bc_dh["max_locality_err_B"])
        ),
        b3_bicrystal_dh_tsirelson_err=float(b3_bc_dh["tsirelson_err"]),
        c1_classification=str(c1["classification"]),
        c1_sympy_all_zero=bool(c1_sym_ok),
        c1_opbank_so3_casimir_err=float(c1["operator_bank_so3_crosscheck"]["casimir_sq_err"]),
        c1_opbank_so3_spectrum_err=float(c1["operator_bank_so3_crosscheck"]["spectrum_err"]),
        c1_lp_max_abs_S=float(c1["lp_max_abs_S"]),
        c1_lp_n_minus=float(c1["lp_n_minus"]),
        c1_abs_S_crn=float(c1["abs_S_crn"]),
        c2_classification=str(c2["classification"]),
        c2_sympy_all_zero=bool(c2_sym_ok),
        c2_rk4_p_rich_proj=float(c2["rk4_3grid"]["p_rich_proj"]),
        c2_rk4_max_proj_norm_err=float(c2["rk4_3grid"]["max_proj_norm_err"]),
        c2_K3_noninvasive_baseline=float(c2["K3_noninvasive_baseline"]),
        c2_max_K3_leggett_garg=max(float(r["K3_leggett_garg"]) for r in c2_sweep),
        c2_max_bell_abs_S_chsh=max(float(r["bell_abs_S_chsh"]) for r in c2_sweep),
        c2_max_bell_lp_n_minus=max(float(r["bell_lp_n_minus"]) for r in c2_sweep),
        c2_max_bell_signaling=max(float(r["bell_signaling"]) for r in c2_sweep),
        c3i_classification=str(c3i["classification"]),
        c3i_sympy_all_zero=bool(c3i_sym_ok),
        c3i_gvh_moyal_anomaly=str(c3i["sympy"]["gvh_moyal_anomaly_expr"]),
        c3ii_classification=str(c3ii["classification"]),
        c3ii_sw_neg_num_v1=float(c3ii["sw_neg_num_v1"]),
        c3ii_tsirelson_err=float(c3ii["tsirelson_err"]),
        c3ii_b2_singlet_err=float(c3ii["b2_singlet_err"]),
        c3ii_bell_8I_err=float(c3ii["bell_8I_err"]),
    )
