"""Tests for Round 136 (`DC-02` / `L8.1.31` & `L8.1.31a_NOGO`): Primordial CMB Amplitude `A_s`,
Exact 2-Stage Conformal-Time/e-Fold RK4 Mukhanov-Sasaki `(n_s, r_0.05, alpha_s^CMB, beta_s, n_t)`,
Seeley-DeWitt `a_2` `R^2` Shortfall & Universal Species-Scale Contradiction (`NG-IV.188a`),
Quartic/Matter-Reheat Bounds (`NG-IV.188b`), and Non-Minimal Weyl-Scalaron Unification Closure.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round136_dc02_primordial_cmb_as_and_running_closure import (
    verify_l8131_fast_smoke,
    verify_l8131_full_closure,
)

pytestmark = pytest.mark.slow


def test_round136_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_l8131_fast_smoke()
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["init_lazy_quarantine_clean"] is True
    assert res["guard0_quarantine"]["pure_bu_functions_audited"] >= 7
    assert res["lean_presence"]["lean_presence_passed"] is True
    assert res["lean_presence"]["sec118_header_present"] is True
    assert res["lean_presence"]["sec118_theorem_present"] is True
    assert res["lean_presence"]["sec118_in_print_axioms"] is True
    assert res["lean_presence"]["zero_sorry"] is True
    assert res["lean_presence"]["n_print_axioms"] >= 126
    assert res["lean_presence"]["tier1_count"] >= 62
    assert res["lean_presence"]["tier2_count"] == 64
    assert res["pillar1_symbolic"]["all_zero_residual"] is True
    assert res["pillar1_symbolic"]["n_passed"] == 7
    assert res["pillar2_mukhanov_sasaki"]["pillar2_passed"] is True
    assert res["pillar3_seeley_dewitt"]["pillar3_passed"] is True
    assert res["pillar4_cmb_as_lean"]["observational_ok"] is True
    assert res["pillar4_cmb_as_lean"]["m01_m05_untouched_open"] is True
    assert res["pillar4_cmb_as_lean"]["zero_retired_fields"] is True
    assert res["all_passed"] is True


def test_round136_l8131_dc02_full_cmb_as_and_running_closure() -> None:
    from pft5.proof_dag_engine import ProofDAG

    res = verify_l8131_full_closure(quick=False)
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["pillar1_symbolic"]["all_zero_residual"] is True
    assert res["pillar1_symbolic"]["n_passed"] == 7
    assert res["pillar1_symbolic"]["a2_r2_goldstone_exact"] == "1/72"
    assert res["pillar1_symbolic"]["a2_c2_scalar_exact"] == "1/120"
    assert res["pillar1_symbolic"]["a2_e4_scalar_exact"] == "-1/360"
    assert res["pillar1_symbolic"]["rad_to_tree_ratio_exact"] == "lam_chi * L_UV / (8 * pi^2)"
    assert res["pillar1_symbolic"]["species_ratio_sq_exact"] == "L_UV / (24 * pi^2)"

    p2 = res["pillar2_mukhanov_sasaki"]
    assert p2["pillar2_passed"] is True
    assert 3.85 < p2["p_ms_rk4"] < 4.15
    assert p2["ns_nlo_err"] < 2.0e-5
    assert p2["r_nlo_rel_err"] < 2.0e-3
    assert p2["alpha_lo_rel_err"] < 0.04
    assert p2["consistency_err"] < 1.0e-3
    assert p2["quartic_to_staro_r_ratio"] > 80.0
    assert p2["r_shift_50_vs_62_pct"] > 45.0
    assert p2["alpha_shift_50_vs_62_pct"] > 50.0

    p3 = res["pillar3_seeley_dewitt"]
    assert p3["pillar3_passed"] is True
    assert p3["table"]["T_Vor_Witten_STr"]["alpha_r2"] == 0.0
    assert p3["shortfall_bu_uv77"] > 1.0e9
    assert p3["drift_i4"] < 5.0e-3
    assert p3["per_scalar_lat_r2"] < 5.0e-4
    assert p3["species_over_h_bu"] < 0.30
    assert p3["min_m2_over_mpl"] > 1.05

    p4 = res["pillar4_cmb_as_lean"]
    assert p4["pillar4_passed"] is True
    assert p4["lean_compile_ok"] is True
    assert p4["lean_counts"]["total_axiom_targets"] >= 126
    assert p4["lean_counts"]["tier1_count"] >= 62
    assert p4["lean_counts"]["tier2_count"] == 64
    assert set(p4["lean_counts"]["lean_axioms"]).issubset({"propext", "Quot.sound"})

    kin = p4["ms_kin"]
    assert 0.968 < kin["ns_ms"] < 0.9695
    assert 0.0027 < kin["r_ms"] < 0.0030
    assert -6.0e-4 < kin["alpha_s_ms"] < -4.0e-4
    assert -2.5e-5 < kin["beta_s_ms"] < -1.0e-5
    assert 0.96 < kin["consistency_ms"] < 0.98
    assert 2.5e13 < p4["mphi_req_gev"] < 2.8e13
    assert 6.5e8 < p4["alpha_r2_req"] < 7.5e8
    assert 5.0e4 < p4["xi_over_sqrt_lam"] < 5.5e4
    assert p4["shortfalls"]["L604_77_UV_pol_upper_bound"] > 5.0e9
    assert p4["shortfalls"]["T_Vor_52_uncancelled_boson_bound"] > 1.0e10
    assert p4["shortfalls"]["Goldstone_N1_xi0"] > 5.0e11
    assert p4["lambda_sp_over_hstar"] < 0.30
    assert p4["m2_77_over_mpl"] > 2.0
    assert p4["quartic_bk18_breach"] > 6.0
    assert p4["mat_r_shift_pct"] > 35.0
    assert p4["mat_alpha_shift_pct"] > 35.0
    assert p4["m01_m05_untouched_open"] is True
    assert p4["zero_retired_fields"] is True
    assert res["all_passed"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    nogo_id = (
        "L8.1.31a_NOGO_ONE_LOOP_TWO_LOOP_TVOR_SEELEY_DEWITT_R2_SHORTFALL_"
        "SPECIES_BOUND_QUARTIC_CHAOS_AND_MATTER_REHEAT_RUNNING_NOGO"
    )
    core_id = (
        "L8.1.31_PRIMORDIAL_CMB_AMPLITUDE_WEYL_SCALARON_UNIFICATION_"
        "AND_MUKHANOV_SASAKI_RUNNING_CLOSURE"
    )
    assert nogo_id in dag.nodes
    assert core_id in dag.nodes
