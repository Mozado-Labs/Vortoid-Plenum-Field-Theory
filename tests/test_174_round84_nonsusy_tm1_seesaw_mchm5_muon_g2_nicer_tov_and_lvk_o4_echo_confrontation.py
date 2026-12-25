"""Targeted Pytest Suite for Round 84 (`L7.3.10` `CERTIFIED_BU` — Run #3 of the
2024-2026 Observational Confrontation Suite: Non-SUSY Cellular `TM_1` Octant-CP
Sum Rule & Weinberg `d=5` Seesaw RG vs. NuFIT 6.0 / KamLAND-Zen 800 / KATRIN
`NG-IV.135a`, `MCHM5` `SO(5)/SO(4)` Couplings & Leveille Muon `(g-2)_mu`
Decoupling vs. Fermilab 2025 Final + WP25 & LHC Run 2/3 `NG-IV.135b`, Causal
Sextic-`L_6` TOV Scaling vs. NICER 2024 `PSR J0437-4715` / `PSR J0740+6620` /
`GW170817` / `GW230529` `NG-IV.135c`, and Kerr Disphenoid + KMS Stretched-Horizon
Echo Suppression vs. LVK O4 `GW250114` `NG-IV.135d`, Core Lean 4 §66).
"""
from __future__ import annotations

import pytest

from pft5 import (
    dag_round84_nonsusy_tm1_seesaw_mchm5_muon_g2_nicer_tov_and_lvk_o4_echo_confrontation as d84,
)


def test_round84_fast_algebraic_and_lean4_smoke() -> None:
    """Fast pure-BU smoke: AST quarantine, Lean 4 §66 source check (>= 68 #print axioms,
    0 sorry), exact SymPy TM_1 octant-CP / MCHM5 / Leveille / TOV / Kerr identities."""
    res = d84.verify_round84_fast_smoke(check_lean_compile=False)
    assert res["passed"] is True
    assert res["ast_ok"] is True
    assert res["lean_passed"] is True
    assert res["lean_axiom_count"] >= 68
    assert res["p1_sym_ok"] is True
    assert abs(res["p1_s12_sq"] - 0.318706) < 1e-4
    assert abs(res["p1_s23_sq_bevel"] - 0.578841) < 1e-4
    assert abs(res["p1_s13_sq"] - 0.021470) < 1e-4
    assert 290.0 < res["p1_delta_cp_deg_bevel"] < 292.0
    assert res["p2_sym_ok"] is True
    assert res["p2_iv_r1e8"] < 1e-7
    assert res["p3_sym_ok"] is True
    assert abs(res["p3_r_el_vpft"] - 0.085680) < 1e-5
    assert res["p3_r_vpft_bu"] < 0.02


@pytest.mark.slow
def test_round84_l7310_subatomic_and_compact_2025_confrontation() -> None:
    """Full Round 84 closure (Pillars 1-3 pure-BU + 3-grid convergence + Quarantined
    Pillar 4 2024-2025 observational confrontation + live offline Core Lean 4 §66 compile)."""
    res = d84.verify_round84_l7310_subatomic_and_compact_confrontation(
        check_lean_compile=True
    )
    assert res["passed"] is True
    assert res["ast_ok"] is True
    assert res["lean_passed"] is True
    assert res["lean_compiled"] is True
    assert res["lean_propext_only"] is True
    assert res["lean_zero_warnings"] is True
    assert res["lean_axiom_count"] >= 68

    # Pillar 1 (Pure-BU: TM_1 bevel octant-CP & 3-grid Weinberg d=5 RG)
    assert res["p1_passed"] is True
    assert res["p1_sym_ok"] is True
    assert 3.85 < res["p1_p_weinberg"] < 4.15
    assert res["p1_max_no_rg_drift"] < 1e-4
    assert res["p1_max_qd_rg_drift"] > 10.0 * res["p1_max_no_rg_drift"]
    assert abs(res["p1_s23_sq_maxcp"] - 0.5) < 1e-14

    # Pillar 2 (Pure-BU: MCHM5 & 3-grid GL Leveille massive-vector decoupling)
    assert res["p2_passed"] is True
    assert res["p2_sym_ok"] is True
    assert res["p2_gl_drift_32_64"] < 1e-12
    assert res["p2_asymp_v_rel_err"] < 1e-4
    assert res["p2_asymp_a_rel_err"] < 1e-4

    # Pillar 3 (Pure-BU: 3-grid dimensionless TOV & 3-grid Kerr Sasaki-Nakamura)
    assert res["p3_passed"] is True
    assert res["p3_sym_ok"] is True
    assert 3.80 < res["p3_p_tov_m"] < 4.30
    assert 3.80 < res["p3_p_tov_r"] < 4.30
    assert 3.80 < res["p3_p_tov_lam"] < 4.30
    assert res["p3_l6_mass_ratio"] > 2.80
    assert res["p3_c_max_l6"] < 4.0 / 9.0
    assert 3.80 < res["p3_p_sn"] < 4.20
    assert res["p3_flux_err_sn"] < 1e-4
    assert res["p3_suppression_vs_lossless"] > 50.0

    # Pillar 4A (NuFIT 6.0 verbatim IC19 w/o SK-atm & IC24 w/ SK-atm, KamLAND-Zen 800, KATRIN)
    assert res["p4_passed"] is True
    assert abs(res["p4_pull_s12_ic19"]) < 1.2
    assert abs(res["p4_pull_s13_ic19"]) < 1.2
    assert abs(res["p4_pull_s23_ic19"]) < 1.7
    assert res["p4_s23_in_ic19_3s"] is True
    assert res["p4_dcp_in_ic19_3s"] is True
    assert abs(res["p4_pull_tbm_s13_ic19"]) > 35.0
    assert res["p4_chi2_pmns_3_ic19"] < 5.0
    assert abs(res["p4_pull_s12_ic24"]) < 1.2
    assert abs(res["p4_pull_s13_ic24"]) < 1.5
    assert res["p4_s23_in_ic24_3s"] is True
    assert res["p4_dcp_in_ic24_3s"] is True
    assert abs(res["p4_pull_tbm_s13_ic24"]) > 35.0
    assert 0.058 < res["p4_sum_mnu_no_min_ev"] < 0.060 < 0.098 < res["p4_sum_mnu_io_min_ev"]
    assert res["p4_mbb_no0_hi_mev"] < 5.0 < 15.0 < res["p4_mbb_io0_lo_mev"] < 28.0 < res["p4_mbb_io0_hi_mev"]
    assert res["p4_m_beta_no0_mev"] < 15.0

    # Pillar 4B (Fermilab 2025 Final Muon g-2 + WP25 & LHC Run 2/3 Composite Higgs)
    assert abs(res["p4_pull_sm_wp25"]) < 1.0
    assert abs(res["p4_da_mu_vpft_envelope"]) < 6.0e-11
    assert abs(res["p4_pull_vpft_g2"]) < 1.0
    assert res["p4_pull_old_bsm_g2"] > 3.0
    assert abs(res["p4_kv_vpft"] - 0.98718) < 1e-4
    assert abs(res["p4_kf_vpft"] - 0.96139) < 1e-4
    assert abs(res["p4_pull_atlas_kv"]) < 2.0
    assert abs(res["p4_pull_atlas_kf"]) < 0.5
    assert abs(res["p4_pull_atlas_kv_500"]) > 5.0
    assert abs(res["p4_pull_atlas_kf_500"]) > 7.0

    # Pillar 4C (NICER 2024 PSR J0437-4715 / J0740+6620, GW170817, & GW230529)
    assert res["p4_m_max_024"] > 2.073
    assert abs(res["p4_pull_j0437_024"]) < 1.0
    assert abs(res["p4_pull_j0740_024"]) < 2.0
    assert abs(res["p4_pull_j0740_020"]) < 1.4
    assert res["p4_lam_14_024"] <= 580.0
    assert 0.0 < res["p4_gw170817_90cl_frac_024"] < 0.70
    assert res["p4_m_max_no_l6_phys"] < 0.85
    assert res["p4_gw230529_m1_is_bh"] is True

    # Pillar 4D (LVK O4 GW250114 Ringdown vs. Disphenoid+KMS Echoes & 3G CE/ET)
    assert 0.24 < res["p4_dt_echo_src_s"] < 0.30
    assert res["p4_snr_echo1_vpft_o4"] < 0.50
    assert res["p4_snr_echo1_lossless_o4"] > 10.0
    assert res["p4_snr_echo1_vpft_3g"] > 4.0
