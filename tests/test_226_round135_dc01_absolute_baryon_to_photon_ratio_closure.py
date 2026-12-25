"""Tests for Round 135 (`DC-01` / `L8.1.30` & `L8.1.30a_NOGO`): Absolute Baryon-to-Photon
Ratio `eta_B` via Einstein-Cartan Kalb-Ramond Axial-Torsion Spontaneous Baryogenesis, Exact
Weinberg `dL = 2` + On-Shell `N_{R,1}` Kination Freeze-In, and `Delta_R` Co-Genesis.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pft5.dag_round135_dc01_absolute_eta_b_closure import (
    verify_l8130_fast_smoke,
    verify_l8130_full_closure,
)

pytestmark = pytest.mark.slow


def test_round135_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_l8130_fast_smoke()
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["init_lazy_quarantine_clean"] is True
    assert res["lean_presence"]["lean_presence_passed"] is True
    assert res["lean_presence"]["sec117_theorem_present"] is True
    assert res["lean_presence"]["sec117_in_print_axioms"] is True
    assert res["lean_presence"]["zero_sorry"] is True
    assert res["lean_presence"]["n_print_axioms"] >= 125
    assert res["pillar1_symbolic"]["all_zero_residual"] is True
    assert res["pillar1_symbolic"]["n_passed"] == 7
    assert res["pillar2_boltzmann"]["pillar2_passed"] is True
    assert res["pillar3_rg_therm"]["pillar3_passed"] is True
    assert res["pillar4_eta_b_lean"]["observational_ok"] is True
    assert res["pillar4_eta_b_lean"]["m01_m05_untouched_open"] is True
    assert res["pillar4_eta_b_lean"]["zero_retired_fields"] is True
    assert res["all_passed"] is True


def test_round135_l8130_dc01_full_absolute_eta_b_closure() -> None:
    from pft5.proof_dag_engine import ProofDAG

    res = verify_l8130_full_closure(quick=False)
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["pillar1_symbolic"]["all_zero_residual"] is True
    assert res["pillar1_symbolic"]["c_sph_unbroken"] == "28/79"
    assert res["pillar1_symbolic"]["c_sph_broken"] == "12/37"
    assert res["pillar1_symbolic"]["c_ht_sm"] == "66/79"
    assert res["pillar1_symbolic"]["c_ht_int_dirac_paired"] == "66/79"
    assert res["pillar1_symbolic"]["c_ht_int_yukawa_pos"] == "26/35"
    assert res["pillar1_symbolic"]["c_ht_int_yukawa_neg"] == "54/53"
    assert res["pillar1_symbolic"]["gamma_tot_pi5_coeff"] == 9
    assert res["pillar1_symbolic"]["gamma_eff_sm_pi5_coeff"] == "594/79"

    p2 = res["pillar2_boltzmann"]
    assert p2["pillar2_passed"] is True
    assert p2["closed_form_rel_err"] < 1.0e-6
    assert p2["yn1_weak_relax_rel_err"] < 1.0e-3
    assert 3.85 <= p2["p_rk4"] <= 4.15
    assert p2["y_bl_zero_kination"] == 0.0
    assert p2["kappa_therm_kin_rep"] < 1.0e-10

    p3 = res["pillar3_rg_therm"]
    assert p3["pillar3_passed"] is True
    assert 3.85 <= p3["p_rg"] <= 4.15
    assert 1.15 < p3["eta_w_uv"] < 1.40
    assert abs(p3["sm_desert_overshoot"] - (658.0 / 427.0) ** 1.5) < 1.0e-12
    assert p3["instant_reheat_weinberg_ratio"] == 16.0
    assert abs(p3["dilution_20dec_pure"] - 1.0e-60) < 1.0e-72

    p4 = res["pillar4_eta_b_lean"]
    assert p4["pillar4_passed"] is True
    assert p4["lean_compile_ok"] is True
    assert p4["lean_counts"]["total_axiom_targets"] >= 125
    assert p4["lean_counts"]["tier1_count"] >= 61
    assert p4["lean_counts"]["tier2_count"] == 64
    assert 2.0e-10 < p4["w23_only_mid"]["eta_b_unb"] < 6.12e-10
    assert p4["full_inst_mid"]["eta_b_unb"] > 6.12e-10
    assert p4["kappa_therm_kin_phys"] < 1.0e-10
    pc = p4["planck_crossing"]
    assert 0.15 < pc["t_on_star_over_tf"] < 0.45
    assert pc["rk4_vs_analytic_rel_err"] < 1.0e-4
    assert pc["omega_c_h2_unlocked_band"][0] <= 0.1200 <= pc["omega_c_h2_unlocked_band"][1]
    assert p4["sme_safety"]["safety_decades"] > 30.0
    assert p4["m01_m05_untouched_open"] is True
    assert p4["zero_retired_fields"] is True
    assert res["all_passed"] is True

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    nogo_id = (
        "L8.1.30a_NOGO_ZERO_KINATION_SPONTANEOUS_VANISHING_KINATION_SUPPRESSED_"
        "THERMAL_NR_AND_SM_DESERT_ETAB_OVERSHOOT_NOGO"
    )
    core_id = (
        "L8.1.30_ABSOLUTE_BARYON_TO_PHOTON_RATIO_KR_AXIAL_TORSION_"
        "WEINBERG_FREEZEIN_AND_DELTA_R_COGENESIS_CLOSURE"
    )
    assert nogo_id in dag.nodes
    assert core_id in dag.nodes
