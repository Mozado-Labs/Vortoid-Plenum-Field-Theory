"""VPFT Round 83 DAG Wrapper (`L8.1.12` `CERTIFIED_BU`, Run #2 — 9-Decade Galactic,
Wide-Binary, 1 Mpc Weak-Lensing, & X-COP Galaxy-Cluster Gravity Confrontation,
`NG-IV.134a/b/c`, Core Lean 4 §65).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from pft5._round83_aqual_efe_wide_binaries_1mpc_weak_lensing_and_xcop_cluster_phase_dichotomy import (
    run_round83_fast_smoke,
    run_round83_full_core,
)


@dataclass(frozen=True)
class Round83FastSmokeResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axiom_print_count: int
    p1_green_pde_ok: bool
    p1_gauss_flux_ok: bool
    p1_eta_vpft_ok: bool
    p1_eta_bvp_e2_r5: float
    p1_eta_iso_r3: float
    p1_simple_overboost_ratio: float
    p2_rar_inv_ok: bool
    p2_nfw_drop_ratio: float
    p2_v_galcore_outer_4r200: float
    p2_subjeans_flat_ratio: float
    p3_branch1_crit_ok: bool
    p3_branch2_identity_ok: bool
    p3_y_crit_l819: float


@dataclass(frozen=True)
class Round83FullResult:
    passed_all_assertions: bool
    zero_exploratory_imports: bool
    nogo_ids_closed: Tuple[str, str, str]
    lean_compiled: bool
    lean_propext_only: bool
    lean_zero_warnings: bool
    lean_axiom_print_count: int
    p1_green_pde_ok: bool
    p1_gauss_flux_ok: bool
    p1_eta_vpft_ok: bool
    p1_p_efe_bvp: float
    p1_eta_bvp_e2_r5: float
    p1_eta_bvp_e2_err: float
    p1_eta_iso_r3: float
    p1_simple_overboost_ratio: float
    p2_rar_inv_ok: bool
    p2_nfw_drop_ratio: float
    p2_galcore_inner_dev: float
    p2_v_galcore_outer_4r200: float
    p2_subjeans_flat_ratio: float
    p3_p_jeans_rk4: float
    p3_branch1_crit_ok: bool
    p3_branch2_identity_ok: bool
    p3_y_crit_l819: float
    p4_e_sun_vpft: float
    p4_eta_inf_vpft: float
    p4_dv_frac_vpft: float
    p4_alpha_grav_vpft: float
    p4_banik_pull_sigma: float
    p4_banik_simple_pull_sigma: float
    p4_wb_eta_30kau: float
    p4_sparc_gstar_pull_sigma: float
    p4_dg_sat_vpft: float
    p4_dg_sat_simple: float
    p4_ltg_1000_chi2_stat_dof: float
    p4_all_300_chi2_tot_dof: float
    p4_all_1000_chi2_tot_dof: float
    p4_mean_obs_flat_ratio: float
    p4_max_nfw_800_200_ratio: float
    p4_min_galcore_800_overshoot: float
    p4_max_galcore_800_overshoot: float
    p4_galcore_trunc_overshoot_floor: float
    p4_xcop_hse_bar_500_med: float
    p4_xcop_hse_dbl_500_med: float
    p4_xcop_hse_dbl_200_med: float
    p4_xcop_hse_norm_500_med: float
    p4_xcop_hse_norm_500_rms: float
    p4_xcop_hse_norm_200_med: float
    p4_xcop_hse_norm_200_rms: float
    p4_xcop_bar_500_med: float
    p4_xcop_dbl_500_med: float
    p4_xcop_dbl_200_med: float
    p4_xcop_norm_500_med: float
    p4_xcop_norm_500_rms: float
    p4_xcop_norm_200_med: float
    p4_xcop_norm_200_rms: float
    p4_xcop_norm_yb_500_rms: float
    p4_xcop_norm_yb_200_rms: float


def verify_round83_fast_smoke() -> Round83FastSmokeResult:
    d = run_round83_fast_smoke(check_lean_compile=False)
    lean, p1, p2, p3 = d["lean"], d["pillar1"], d["pillar2"], d["pillar3"]
    return Round83FastSmokeResult(
        passed_all_assertions=bool(d["passed"]),
        zero_exploratory_imports=bool(d["ast_ok"]),
        lean_decl_present=bool(lean["decl_present"]),
        lean_zero_sorry=bool(lean["zero_sorry"]),
        lean_axiom_print_count=int(lean["axiom_print_count"]),
        p1_green_pde_ok=bool(p1["green_pde_ok"]),
        p1_gauss_flux_ok=bool(p1["gauss_flux_ok"]),
        p1_eta_vpft_ok=bool(p1["eta_vpft_ok"]),
        p1_eta_bvp_e2_r5=float(p1["eta_bvp_e2_r5"]),
        p1_eta_iso_r3=float(p1["eta_iso_r3"]),
        p1_simple_overboost_ratio=float(p1["simple_overboost_ratio"]),
        p2_rar_inv_ok=bool(p2["rar_inv_ok"]),
        p2_nfw_drop_ratio=float(p2["nfw_drop_ratio"]),
        p2_v_galcore_outer_4r200=float(p2["v_galcore_outer_4r200"]),
        p2_subjeans_flat_ratio=float(p2["subjeans_flat_ratio"]),
        p3_branch1_crit_ok=bool(p3["branch1_crit_ok"]),
        p3_branch2_identity_ok=bool(p3["branch2_identity_ok"]),
        p3_y_crit_l819=float(p3["y_crit_l819"]),
    )


def verify_round83_l8112_galactic_wide_binary_lensing_and_cluster_confrontation(
    check_lean_compile: bool = True,
) -> Round83FullResult:
    d = run_round83_full_core(check_lean_compile=check_lean_compile)
    lean, p1, p2, p3, p4 = d["lean"], d["pillar1"], d["pillar2"], d["pillar3"], d["pillar4"]
    return Round83FullResult(
        passed_all_assertions=bool(d["passed"]),
        zero_exploratory_imports=bool(d["ast_ok"]),
        nogo_ids_closed=("NG-IV.134a", "NG-IV.134b", "NG-IV.134c"),
        lean_compiled=bool(lean["lean_compiled"]),
        lean_propext_only=bool(lean["lean_propext_only"]),
        lean_zero_warnings=bool(lean["lean_zero_warnings"]),
        lean_axiom_print_count=int(lean["axiom_print_count"]),
        p1_green_pde_ok=bool(p1["green_pde_ok"]),
        p1_gauss_flux_ok=bool(p1["gauss_flux_ok"]),
        p1_eta_vpft_ok=bool(p1["eta_vpft_ok"]),
        p1_p_efe_bvp=float(p1["p_efe_bvp"]),
        p1_eta_bvp_e2_r5=float(p1["eta_bvp_e2_r5"]),
        p1_eta_bvp_e2_err=float(p1["eta_bvp_e2_err"]),
        p1_eta_iso_r3=float(p1["eta_iso_r3"]),
        p1_simple_overboost_ratio=float(p1["simple_overboost_ratio"]),
        p2_rar_inv_ok=bool(p2["rar_inv_ok"]),
        p2_nfw_drop_ratio=float(p2["nfw_drop_ratio"]),
        p2_galcore_inner_dev=float(p2["galcore_inner_dev"]),
        p2_v_galcore_outer_4r200=float(p2["v_galcore_outer_4r200"]),
        p2_subjeans_flat_ratio=float(p2["subjeans_flat_ratio"]),
        p3_p_jeans_rk4=float(p3["p_jeans_rk4"]),
        p3_branch1_crit_ok=bool(p3["branch1_crit_ok"]),
        p3_branch2_identity_ok=bool(p3["branch2_identity_ok"]),
        p3_y_crit_l819=float(p3["y_crit_l819"]),
        p4_e_sun_vpft=float(p4["e_sun_vpft"]),
        p4_eta_inf_vpft=float(p4["eta_inf_vpft"]),
        p4_dv_frac_vpft=float(p4["dv_frac_vpft"]),
        p4_alpha_grav_vpft=float(p4["alpha_grav_vpft"]),
        p4_banik_pull_sigma=float(p4["banik_pull_sigma"]),
        p4_banik_simple_pull_sigma=float(p4["banik_simple_pull_sigma"]),
        p4_wb_eta_30kau=float(p4["wb_profile_kau"][30.0]),
        p4_sparc_gstar_pull_sigma=float(p4["sparc_gstar_pull_sigma"]),
        p4_dg_sat_vpft=float(p4["dg_sat_vpft"]),
        p4_dg_sat_simple=float(p4["dg_sat_simple"]),
        p4_ltg_1000_chi2_stat_dof=float(p4["ltg_1000_fit"]["chi2_stat_dof"]),
        p4_all_300_chi2_tot_dof=float(p4["all_300_fit"]["chi2_tot_dof"]),
        p4_all_1000_chi2_tot_dof=float(p4["all_1000_fit"]["chi2_tot_dof"]),
        p4_mean_obs_flat_ratio=float(p4["mean_obs_flat_ratio"]),
        p4_max_nfw_800_200_ratio=float(max(p4["nfw_800_200_ratios"])),
        p4_min_galcore_800_overshoot=float(min(p4["galcore_800_overshoots"])),
        p4_max_galcore_800_overshoot=float(max(p4["galcore_800_overshoots"])),
        p4_galcore_trunc_overshoot_floor=float(p4["galcore_trunc_overshoot_floor"]),
        p4_xcop_hse_bar_500_med=float(p4["xcop_hse_bar_500_med"]),
        p4_xcop_hse_dbl_500_med=float(p4["xcop_hse_dbl_500_med"]),
        p4_xcop_hse_dbl_200_med=float(p4["xcop_hse_dbl_200_med"]),
        p4_xcop_hse_norm_500_med=float(p4["xcop_hse_norm_500_med"]),
        p4_xcop_hse_norm_500_rms=float(p4["xcop_hse_norm_500_rms"]),
        p4_xcop_hse_norm_200_med=float(p4["xcop_hse_norm_200_med"]),
        p4_xcop_hse_norm_200_rms=float(p4["xcop_hse_norm_200_rms"]),
        p4_xcop_bar_500_med=float(p4["xcop_bar_500_med"]),
        p4_xcop_dbl_500_med=float(p4["xcop_dbl_500_med"]),
        p4_xcop_dbl_200_med=float(p4["xcop_dbl_200_med"]),
        p4_xcop_norm_500_med=float(p4["xcop_norm_500_med"]),
        p4_xcop_norm_500_rms=float(p4["xcop_norm_500_rms"]),
        p4_xcop_norm_200_med=float(p4["xcop_norm_200_med"]),
        p4_xcop_norm_200_rms=float(p4["xcop_norm_200_rms"]),
        p4_xcop_norm_yb_500_rms=float(p4["xcop_norm_yb_500_rms"]),
        p4_xcop_norm_yb_200_rms=float(p4["xcop_norm_yb_200_rms"]),
    )
