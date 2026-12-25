r"""VPFT Round 26 Closures: Adler Trace Dynamics on G_V / T_Kel / T_Vor (NG-IV.70) and
Barandes Indivisible Stochastic Processes via Mori-Zwanzig Coarse-Graining (NG-IV.71)
(`dag_round26_adler_trace_and_barandes_indivisible_closures.py`)
==========================================================================================
Promoted standalone `@lru_cache(maxsize=1)` verifier for the pure `CERTIFIED_BU` DAG node
`L6.2.10_ADLER_TRACE_DYNAMICS_AND_BARANDES_INDIVISIBLE_STOCHASTIC_AUDIT` vetted by
`@vpft-hostile-referee` (zero exploratory imports; not eagerly imported in `pft5/__init__.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class AdlerTraceAndBarandesIndivisibleResult:
    passed_all_assertions: bool
    nogo_ids_closed: tuple[str, ...]
    # A1: exact trace algebra & Adler-Millard conservation on G_V
    a1_sv_order_p12: float
    a1_sv_order_p23: float
    a1_max_adler_drift: float
    # A2: bosonic Gaussian dispersion no-go & fermionic Berezin contrast
    a2_threshold_roots: tuple[str, ...]
    a2_expect_comm_res: int
    a2_bosonic_ward_res: int
    a2_fermionic_ward_res: int
    a2_uv_anomaly_at_nB_eq_nF: int
    a2_cB_equals_cF_holds: bool
    a2_gauss_hermite_max_err: float
    # A3: Wedderburn-Artin & positive-ensemble Bell / Renou dichotomy
    a3_lp_max_S: float
    a3_lp_N_minus: float
    a3_mc_abs_S_indep: float
    a3_diag_model_role: str
    a3_diag_1src_S_err: float
    a3_renou_T_indep: float
    a3_renou_T_global: float
    # B1: Mori-Zwanzig indivisibility on G_V
    b1_rk4_order_p1: float
    b1_rk4_order_p2: float
    b1_rk4_finest_err: float
    b1_ck_l1: float
    b1_divider_min: float
    # B2: Perron-Frobenius & Jarlskog
    b2_pf_global_min: float
    b2_pf_zero_count: int
    b2_gv_bistochastic: bool
    b2_gv_min_4j2: float
    b2_tvor14_model_role: str
    # B3: spacelike Bell factorization of indivisible baths
    b3_max_abs_S: float
    b3_max_signaling: float
    b3_max_N_minus: float
    b3_cross_wing_dP: float
    b3_singlet_model_role: str
    b3_singlet_S_err: float
    b3_singlet_N_minus: float
    # operator bank
    opbank_passed: bool


@lru_cache(maxsize=1)
def verify_adler_trace_dynamics_and_barandes_indivisible_stochastic_audit() -> (
    AdlerTraceAndBarandesIndivisibleResult
):
    """Verify `L6.2.10_ADLER_TRACE_DYNAMICS_AND_BARANDES_INDIVISIBLE_STOCHASTIC_AUDIT`."""
    from . import _round26_adler_trace_dynamics_and_barandes_indivisible_stochastic_closures as m

    res = m.run_adler_trace_dynamics_and_barandes_indivisible_stochastic_suite()
    A = res["part_a_adler_trace_dynamics"]
    B = res["part_b_barandes_indivisible_stochastic"]
    a1 = A["part_a1_exact_trace_algebra"]["gv_su3_odd_3grid_stormer_verlet"]
    a2 = A["part_a2_bosonic_ward_dispersion_nogo"]
    a2b = a2["sympy_exact_bosonic_gaussian_and_ward"]
    a2f = a2["sympy_exact_fermionic_grassmann_contrast"]
    a3 = A["part_a3_wedderburn_artin_bell_renou_dichotomy"]
    lp = a3["case_iii_positive_adler_ensemble_bell_nogo"]["highs_lp_16_vertex_polytope"]
    mc = a3["case_iii_positive_adler_ensemble_bell_nogo"]["gaussian_adler_20k_mc"]
    d4 = a3["case_iv_kronecker_tensor_diagnostic_comparison"]
    b1 = B["part_b1_native_mori_zwanzig_indivisibility"]["gv_12_to_3_fast_cycle"]
    rk = b1["rk4_3grid_convergence"]
    ck = b1["chapman_kolmogorov_indivisibility"]
    b2 = B["part_b2_perron_frobenius_jarlskog_nogo"]
    b3 = B["part_b3_spacelike_bell_factorization_and_singlet"]
    bath = b3["classical_64state_indivisible_bath"]
    sing = b3["barandes_2qubit_unistochastic_singlet_contrast"]

    return AdlerTraceAndBarandesIndivisibleResult(
        passed_all_assertions=bool(res["passed_all_assertions"]),
        nogo_ids_closed=tuple(str(x) for x in res["nogo_ids_closed"]),
        a1_sv_order_p12=float(a1["energy_convergence_order_p12"]),
        a1_sv_order_p23=float(a1["energy_convergence_order_p23"]),
        a1_max_adler_drift=float(a1["max_adler_C_drift_all_grids"]),
        a2_threshold_roots=tuple(str(r) for r in a2b["threshold_roots"]),
        a2_expect_comm_res=int(a2b["expect_comm_Q_P_res"]),
        a2_bosonic_ward_res=int(a2b["bosonic_scaling_ward_res"]),
        a2_fermionic_ward_res=int(a2f["fermionic_scaling_ward_res"]),
        a2_uv_anomaly_at_nB_eq_nF=int(a2f["combined_ward_UV_anomaly_at_nB_eq_nF"]),
        a2_cB_equals_cF_holds=bool(a2f["C_B_equals_C_F_holds_in_this_model"]),
        a2_gauss_hermite_max_err=float(a2["gauss_hermite_2d_quadrature_verification"]["max_abs_err"]),
        a3_lp_max_S=float(lp["highs_lp_max_S_CHSH"]),
        a3_lp_N_minus=float(lp["highs_lp_N_minus_optimal_positive"]),
        a3_mc_abs_S_indep=float(mc["indep_settings_20k_abs_S_CHSH"]),
        a3_diag_model_role=str(d4["model_role"]),
        a3_diag_1src_S_err=float(d4["one_source_chsh_N4"]["abs_err_vs_2sqrt2"]),
        a3_renou_T_indep=float(d4["renou_two_source_network_NG_IV_64"]["T_independent_50_50_average"]),
        a3_renou_T_global=float(d4["renou_two_source_network_NG_IV_64"]["T_aligned_lambda1_eq_lambda2"]),
        b1_rk4_order_p1=float(rk["order_p_50_100"]),
        b1_rk4_order_p2=float(rk["order_p_100_200"]),
        b1_rk4_finest_err=float(rk["max_abs_err_N200"]),
        b1_ck_l1=float(ck["norm_1_induced"]),
        b1_divider_min=float(ck["divider_min_entry"]),
        b2_pf_global_min=float(b2["perron_frobenius_gv_12_to_3"]["global_min_entry"]),
        b2_pf_zero_count=int(b2["perron_frobenius_gv_12_to_3"]["destructive_interference_zeros_count"]),
        b2_gv_bistochastic=bool(b2["jarlskog_on_coarse_grained_gv_12_to_3_chain"]["is_bistochastic"]),
        b2_gv_min_4j2=float(b2["jarlskog_on_coarse_grained_gv_12_to_3_chain"]["min_4J2_over_t_grid"]),
        b2_tvor14_model_role=str(b2["tvor_barandes_14x14_crosscheck"]["model_role"]),
        b3_max_abs_S=float(bath["max_abs_S_CHSH_across_all_angles"]),
        b3_max_signaling=float(bath["max_signaling_delta_P_across_all_angles"]),
        b3_max_N_minus=float(bath["max_N_minus_highs_lp_across_all_angles"]),
        b3_cross_wing_dP=float(b3["cross_wing_fast_bath_coupling_nogo_NG_IV_55"]["delta_P_A_ftl_signaling"]),
        b3_singlet_model_role=str(sing["model_role"]),
        b3_singlet_S_err=float(sing["err_vs_2sqrt2"]),
        b3_singlet_N_minus=float(sing["N_minus_highs_lp"]),
        opbank_passed=bool(res["operator_bank_crosscheck"]["passed_all_assertions"]),
    )
