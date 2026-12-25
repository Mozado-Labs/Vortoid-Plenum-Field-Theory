"""DAG Wrapper for Round 85 (`L7.3.11` `CERTIFIED_BU` — Zero-Parameter WZW-KSRF Relativistic
Dirac-RMF Nuclear EoS Retiring Fitted `b_s = 0.24` & Cellular `O_h`-`TM_1` Hurwitz-Koide
Seesaw Hierarchy Closure, `NG-IV.136a/b`, Core Lean 4 §67).

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from typing import Any, Dict

from pft5 import (
    _round85_wzw_ksrf_dirac_rmf_nuclear_eos_and_oh_triaxial_tm1_koide_seesaw_closure as r85,
)


def verify_round85_fast_smoke(check_lean_compile: bool = False) -> Dict[str, Any]:
    """Fast (< 1.5s) pure-BU algebraic, AST quarantine, Lean 4 §67 source check, & smoke."""
    res = r85.run_round85_fast_smoke(check_lean_compile=check_lean_compile)
    p1 = res["pillar1"]
    p3 = res["pillar3"]
    return {
        "passed": res["passed"],
        "ast_ok": res["ast_ok"],
        "lean_passed": res["lean"]["passed"],
        "lean_axiom_count": res["lean"]["axiom_print_count"],
        "p1_sym_ok": p1["sym_ok"],
        "p1_m0_star_bu": p1["m0_star_bu"],
        "p1_a2_hat_bu": p1["a2_hat_bu"],
        "p1_a3_hat_bu": p1["a3_hat_bu"],
        "p1_k0_hat_bu": p1["k0_hat_bu"],
        "p1_k0_wal_to_wzw": p1["k0_wal_to_wzw"],
        "p3_sym_ok": p3["sym_ok"],
        "p3_r_delta_d2d": p3["r_delta_d2d"],
        "p3_takagi_pmns_err": p3["takagi_pmns_err"],
    }


def verify_round85_l7311_wzw_ksrf_dirac_rmf_and_cellular_seesaw_closure(
    check_lean_compile: bool = True,
) -> Dict[str, Any]:
    """Full Round 85 verification (`L7.3.11` `CERTIFIED_BU` Pillars 1-3 + Quarantined
    Pillar 4 nuclear/NS & NuFIT 6.0 seesaw confrontation + live Core Lean 4 §67 compile)."""
    res = r85.run_round85_full_core(check_lean_compile=check_lean_compile)
    p1 = res["pillar1"]
    p2 = res["pillar2"]
    p3 = res["pillar3"]
    p4 = res["pillar4"]
    return {
        "passed": res["passed"],
        "ast_ok": res["ast_ok"],
        "lean_passed": res["lean"]["passed"],
        "lean_compiled": res["lean"]["lean_compiled"],
        "lean_propext_only": res["lean"]["lean_propext_only"],
        "lean_zero_warnings": res["lean"]["lean_zero_warnings"],
        "lean_axiom_count": res["lean"]["axiom_print_count"],
        # Pillar 1 (Pure-BU)
        "p1_passed": p1["passed"],
        "p1_sym_ok": p1["sym_ok"],
        "p1_m0_star_bu": p1["m0_star_bu"],
        "p1_a2_hat_bu": p1["a2_hat_bu"],
        "p1_a3_hat_bu": p1["a3_hat_bu"],
        "p1_k0_hat_bu": p1["k0_hat_bu"],
        "p1_k0_fd_rel_err": p1["k0_fd_rel_err"],
        "p1_k0_wal_to_wzw": p1["k0_wal_to_wzw"],
        # Pillar 2 (Pure-BU)
        "p2_passed": p2["passed"],
        "p2_max_cheb_rel": p2["max_cheb_rel"],
        "p2_max_thermo_rel": p2["max_thermo_rel"],
        "p2_max_cs2_bu": p2["max_cs2_bu"],
        "p2_p_tov_m": p2["p_tov_m"],
        "p2_p_tov_r": p2["p_tov_r"],
        "p2_p_tov_lam": p2["p_tov_lam"],
        "p2_c_max_bu": p2["c_max_bu"],
        "p2_rho_pressure_boost": p2["rho_pressure_boost"],
        "p2_lam_wal_to_wzw_same_m": p2["lam_wal_to_wzw_same_m"],
        # Pillar 3 (Pure-BU)
        "p3_passed": p3["passed"],
        "p3_sym_ok": p3["sym_ok"],
        "p3_s12_sq": p3["s12_sq"],
        "p3_s13_sq": p3["s13_sq"],
        "p3_s23_sq": p3["s23_sq"],
        "p3_delta_cp_deg": p3["delta_cp_deg"],
        "p3_takagi_pmns_err": p3["takagi_pmns_err"],
        "p3_r_delta_iso": p3["r_delta_iso"],
        "p3_r_delta_beltrami": p3["r_delta_beltrami"],
        "p3_r_delta_spin2": p3["r_delta_spin2"],
        "p3_r_delta_d2d": p3["r_delta_d2d"],
        "p3_r_delta_quark_i3": p3["r_delta_quark_i3"],
        "p3_r_delta_quark_yu": p3["r_delta_quark_yu"],
        "p3_s13_sq_quark": p3["s13_sq_quark"],
        "p3_r_delta_quad_c1": p3["r_delta_quad_c1"],
        "p3_r_delta_quad_c2": p3["r_delta_quad_c2"],
        "p3_p_rg": p3["p_rg"],
        "p3_r_delta_rg_drift": p3["r_delta_rg_drift"],
        # Pillar 4A (Quarantined WZW-KSRF Nuclear EoS)
        "p4_passed": p4["passed"],
        "p4_g_omega_mev_fm3": p4["g_omega_mev_fm3"],
        "p4_g_rho_mev_fm3": p4["g_rho_mev_fm3"],
        "p4_mstar_ratio_phys": p4["mstar_ratio_phys"],
        "p4_k0_mev_phys": p4["k0_mev_phys"],
        "p4_pull_k0_wzw": p4["pull_k0_wzw"],
        "p4_k0_mev_wal": p4["k0_mev_wal"],
        "p4_pull_k0_wal": p4["pull_k0_wal"],
        "p4_jsym_mev_phys": p4["jsym_mev_phys"],
        "p4_m_max_msun": p4["m_max_msun"],
        "p4_cs2_mmax": p4["cs2_mmax"],
        "p4_r_1418_core_km": p4["r_1418_core_km"],
        "p4_r_1418_crust_km": p4["r_1418_crust_km"],
        "p4_pull_j0437_core": p4["pull_j0437_core"],
        "p4_pull_j0437_crust": p4["pull_j0437_crust"],
        "p4_r_2073_core_km": p4["r_2073_core_km"],
        "p4_r_2073_crust_km": p4["r_2073_crust_km"],
        "p4_pull_j0740_core": p4["pull_j0740_core"],
        "p4_pull_j0740_crust": p4["pull_j0740_crust"],
        "p4_lam14_core": p4["lam14_core"],
        "p4_lam14_crust": p4["lam14_crust"],
        "p4_lam14_crust_rel_diff": p4["lam14_crust_rel_diff"],
        "p4_lam1418_core": p4["lam1418_core"],
        "p4_lam14_passes_prl119": p4["lam14_passes_prl119"],
        "p4_lam14_passes_prl121": p4["lam14_passes_prl121"],
        "p4_lam14_prl121_gauss_equiv": p4["lam14_prl121_gauss_equiv"],
        "p4_lam14_wal": p4["lam14_wal"],
        "p4_r_1400_wal_km": p4["r_1400_wal_km"],
        "p4_mstar_ratio_wal_phys": p4["mstar_ratio_wal_phys"],
        "p4_gw230529_m1_is_bh": p4["gw230529_m1_is_bh"],
        # Pillar 4B (Quarantined NuFIT 6.0 Cellular Seesaw)
        "p4_pull_r_ic19": p4["pull_r_ic19"],
        "p4_pull_r_ic24": p4["pull_r_ic24"],
        "p4_m1_ic19_mev": p4["m1_ic19_mev"],
        "p4_m2_ic19_mev": p4["m2_ic19_mev"],
        "p4_m3_ic19_mev": p4["m3_ic19_mev"],
        "p4_sum_mnu_ic19_ev": p4["sum_mnu_ic19_ev"],
        "p4_sum_mnu_ic24_ev": p4["sum_mnu_ic24_ev"],
        "p4_pull_dm21_ic19": p4["pull_dm21_ic19"],
        "p4_pull_dm21_ic24": p4["pull_dm21_ic24"],
        "p4_m_beta_ic19_mev": p4["m_beta_ic19_mev"],
        "p4_mbb_min_ic19_mev": p4["mbb_min_ic19_mev"],
        "p4_mbb_max_ic19_mev": p4["mbb_max_ic19_mev"],
        "p4_m_r1_gev": p4["m_r1_gev"],
        "p4_m_r2_gev": p4["m_r2_gev"],
        "p4_m_r3_gev": p4["m_r3_gev"],
    }
