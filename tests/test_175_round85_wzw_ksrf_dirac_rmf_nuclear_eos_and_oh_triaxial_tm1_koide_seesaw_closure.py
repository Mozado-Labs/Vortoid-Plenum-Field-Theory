"""Targeted Pytest Suite for Round 85 (`L7.3.11` `CERTIFIED_BU` — Derivation #1 /
Bridges #2A & #2B: Zero-Parameter WZW-KSRF Relativistic Dirac-RMF Nuclear EoS Retiring
Fitted `b_s = 0.24` via Hugenholtz-Van Hove & Convex Boguta-Bodmer Potential `NG-IV.136a`,
and Exact Triaxial `O_h = E_{g,1} (+) A_1 (+) E_{g,2}` Isomorphism to `U_TBM` +
`TM_1`-Preserving Cellular Linear / Right-Handed Partial-Compositeness Hurwitz-Koide
Seesaw Hierarchy `NG-IV.136b`, Core Lean 4 §67).
"""
from __future__ import annotations

import pytest

from pft5 import (
    dag_round85_wzw_ksrf_dirac_rmf_nuclear_eos_and_oh_triaxial_tm1_koide_seesaw_closure as d85,
)


def test_round85_fast_algebraic_and_lean4_smoke() -> None:
    """Fast pure-BU smoke: AST quarantine, Lean 4 §67 source check (>= 69 #print axioms,
    0 sorry), Pillar 1 SymPy WZW-KSRF dual g_rho cancellation & convex Boguta-Bodmer lock,
    and Pillar 3 SymPy O_h-TBM isomorphism & dual TM_1 cellular seesaw realizations."""
    res = d85.verify_round85_fast_smoke(check_lean_compile=False)
    assert res["passed"] is True
    assert res["ast_ok"] is True
    assert res["lean_passed"] is True
    assert res["lean_axiom_count"] >= 69
    assert res["p1_sym_ok"] is True
    assert 0.75 < res["p1_m0_star_bu"] < 0.77
    assert res["p1_a2_hat_bu"] > 0.0
    assert res["p1_a3_hat_bu"] > 0.0
    assert res["p1_k0_wal_to_wzw"] > 2.0
    assert res["p3_sym_ok"] is True
    assert abs(res["p3_r_delta_d2d"] - 0.0294509) < 1e-5
    assert res["p3_takagi_pmns_err"] < 1e-13


@pytest.mark.slow
def test_round85_l7311_wzw_ksrf_dirac_rmf_and_cellular_seesaw_closure() -> None:
    """Full Round 85 closure (Pillars 1-3 pure-BU + 3-grid convergence + Quarantined
    Pillar 4 nuclear/NS & NuFIT 6.0 seesaw confrontation + live Core Lean 4 §67 compile)."""
    res = d85.verify_round85_l7311_wzw_ksrf_dirac_rmf_and_cellular_seesaw_closure(
        check_lean_compile=True
    )
    assert res["passed"] is True
    assert res["ast_ok"] is True
    assert res["lean_passed"] is True
    assert res["lean_compiled"] is True
    assert res["lean_propext_only"] is True
    assert res["lean_zero_warnings"] is True
    assert res["lean_axiom_count"] >= 69

    # Pillar 1 (Pure-BU: WZW-KSRF dual cancellation, Hugenholtz-Van Hove, NG-IV.136a(i))
    assert res["p1_passed"] is True
    assert res["p1_sym_ok"] is True
    assert res["p1_a2_hat_bu"] > 0.0 and res["p1_a3_hat_bu"] > 0.0
    assert res["p1_k0_fd_rel_err"] < 1e-8
    assert res["p1_k0_wal_to_wzw"] > 2.0

    # Pillar 2 (Pure-BU: Dimensionless beta-eq Dirac-RMF TOV + Hinderer 3-grid RK4)
    assert res["p2_passed"] is True
    assert res["p2_max_cheb_rel"] < 1e-8
    assert res["p2_max_thermo_rel"] < 1e-10
    assert res["p2_max_cs2_bu"] < 1.0
    assert 3.80 < res["p2_p_tov_m"] < 4.30
    assert 3.80 < res["p2_p_tov_r"] < 4.30
    assert 3.80 < res["p2_p_tov_lam"] < 4.30
    assert res["p2_c_max_bu"] < 4.0 / 9.0
    assert res["p2_rho_pressure_boost"] > 1.10
    assert res["p2_lam_wal_to_wzw_same_m"] > 2.0

    # Pillar 3 (Pure-BU: O_h-TBM isomorphism, dual TM_1 seesaw, NG-IV.136b, 3-grid RG)
    assert res["p3_passed"] is True
    assert res["p3_sym_ok"] is True
    assert abs(res["p3_s12_sq"] - 0.318706) < 1e-4
    assert abs(res["p3_s13_sq"] - 0.021470) < 1e-4
    assert abs(res["p3_s23_sq"] - 0.578841) < 1e-4
    assert 290.0 < res["p3_delta_cp_deg"] < 292.0
    assert res["p3_takagi_pmns_err"] < 1e-13
    assert abs(res["p3_r_delta_d2d"] - 0.0294509) < 1e-5
    assert res["p3_r_delta_d2d"] < res["p3_r_delta_spin2"] < res["p3_r_delta_beltrami"] < res["p3_r_delta_iso"]
    assert res["p3_r_delta_quark_i3"] < 5e-5
    assert res["p3_r_delta_quark_yu"] < 4e-3
    assert res["p3_s13_sq_quark"] < 1e-3
    assert res["p3_r_delta_quad_c2"] < 1e-3
    assert 3.85 < res["p3_p_rg"] < 4.15
    assert res["p3_r_delta_rg_drift"] < 5e-5

    # Pillar 4A (Quarantined zero-parameter WZW-KSRF Dirac-RMF vs. ISGMR, NICER 2024, GW170817)
    assert res["p4_passed"] is True
    assert abs(res["p4_g_omega_mev_fm3"] / res["p4_g_rho_mev_fm3"] - 9.0) < 1e-12
    assert 0.70 < res["p4_mstar_ratio_phys"] < 0.78
    assert 260.0 < res["p4_k0_mev_phys"] < 270.0
    assert abs(res["p4_pull_k0_wzw"]) < 1.4
    assert res["p4_pull_k0_wal"] > 15.0
    assert res["p4_m_max_msun"] > 2.073
    assert res["p4_cs2_mmax"] < 1.0
    assert abs(res["p4_pull_j0437_core"]) < 0.8
    assert abs(res["p4_pull_j0437_crust"]) < 1.2
    assert abs(res["p4_pull_j0740_core"]) < 1.85
    assert abs(res["p4_pull_j0740_crust"]) < 1.70
    assert res["p4_lam14_passes_prl119"] is True
    assert res["p4_lam14_passes_prl121"] is True
    assert res["p4_lam14_core"] <= 580.0
    assert res["p4_lam14_crust"] <= 580.0
    assert res["p4_lam14_crust_rel_diff"] < 0.005
    assert res["p4_lam14_wal"] > 1200.0
    assert 13.5 < res["p4_r_1400_wal_km"] < 14.0
    assert 0.53 < res["p4_mstar_ratio_wal_phys"] < 0.56
    assert res["p4_gw230529_m1_is_bh"] is True

    # Pillar 4B (Quarantined cellular O_h-TM_1 Hurwitz-Koide seesaw vs. NuFIT 6.0 IC19/IC24)
    assert abs(res["p4_pull_r_ic19"]) < 0.5
    assert abs(res["p4_pull_r_ic24"]) < 0.2
    assert abs(res["p4_pull_dm21_ic19"]) < 0.5
    assert abs(res["p4_pull_dm21_ic24"]) < 0.2
    assert 0.058 < res["p4_sum_mnu_ic19_ev"] < 0.061
    assert 0.058 < res["p4_sum_mnu_ic24_ev"] < 0.061
    assert 0.5 < res["p4_m1_ic19_mev"] < 1.2
    assert res["p4_m_beta_ic19_mev"] < 15.0
    assert res["p4_mbb_max_ic19_mev"] < 10.0
    assert 1e9 < res["p4_m_r1_gev"] < res["p4_m_r2_gev"] < res["p4_m_r3_gev"] < 1e15
