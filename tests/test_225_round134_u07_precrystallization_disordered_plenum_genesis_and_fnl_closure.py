"""Tests for Round 134 (`U-07`, Final 15/15 Track-1 Domain): Pre-Crystallization
Disordered Plenum Cosmology (`t < t_cryst`), Curved NEC Superfluid Bounce, 3D
Compressible NS-Madelung Turbulent Washout onto BCC Attractors, & 3+1D
Weyl-Waterfall `delta N` / Primordial Non-Gaussianity `f_NL` Closure.
"""

from __future__ import annotations

import pytest

from pft5.dag_round134_u07_precrystallization_genesis_closure import (
    verify_l8129_fast_smoke,
    verify_l8129_full_closure,
)

pytestmark = pytest.mark.slow


def test_round134_fast_algebraic_and_lean4_smoke() -> None:
    res = verify_l8129_fast_smoke()
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["guard0_quarantine"]["init_lazy_quarantine_clean"] is True
    assert res["lean_presence"]["lean_presence_passed"] is True
    assert res["lean_presence"]["sec116_theorem_present"] is True
    assert res["lean_presence"]["sec116_in_print_axioms"] is True
    assert res["lean_presence"]["zero_sorry"] is True
    assert res["lean_presence"]["n_print_axioms"] >= 124
    assert res["pillar1_symbolic"]["all_zero_residual"] is True
    assert res["pillar1_symbolic"]["n_passed"] == 7
    assert res["pillar2_bounce_nsm"]["pillar2_passed"] is True
    assert res["pillar3_waterfall_fnl"]["pillar3_passed"] is True
    assert res["pillar4_manifest_obs_lean"]["manifest_ok"] is True
    assert res["pillar4_manifest_obs_lean"]["observational_ok"] is True
    assert res["pillar4_manifest_obs_lean"]["m01_m05_untouched_open"] is True
    assert res["pillar4_manifest_obs_lean"]["zero_retired_fields"] is True
    assert res["all_passed"] is True


def test_round134_l8129_u07_full_precrystallization_genesis_and_fnl_closure() -> None:
    from pft5.proof_dag_engine import ProofDAG

    res = verify_l8129_full_closure(quick=False)
    assert res["guard0_quarantine"]["quarantine_clean"] is True
    assert res["pillar1_symbolic"]["all_zero_residual"] is True

    p2 = res["pillar2_bounce_nsm"]
    assert p2["pillar2_passed"] is True
    assert 3.85 <= p2["p_rk4"] <= 4.15
    assert p2["min_nec"] >= 0.0
    assert p2["dH_at_bounce"] > 0.15
    assert p2["post_bounce_washout"]["n_efolds_post_bounce"] > 62.0
    assert p2["flat_max_dH"] <= 0.0 and p2["open_max_dH"] <= 0.0
    assert p2["bkl_max_H"] < 0.0
    assert 1.70 <= p2["p_nsm_xi"] <= 2.35
    assert 1.70 <= p2["p_nsm_e"] <= 2.35
    assert p2["xi_washout_rel_diff"] < 0.06
    assert p2["ef_washout_rel_diff"] < 0.05
    assert p2["shell_frac_washout_diff"] < 0.02
    assert p2["w3_bcc_gain"] > 0.0
    assert p2["uv_blowup_ratio_d0_over_d1"] > 5.0

    p3 = res["pillar3_waterfall_fnl"]
    assert p3["pillar3_passed"] is True
    assert 3.85 <= p3["p_deltaN_rk4"] <= 4.25
    assert 1.60 <= p3["p_wf_std"] <= 2.50
    assert p3["sig_frac_end"] > 0.30
    assert abs(p3["dfnl_cryst_shift"]) < 1.0e-4
    assert abs(p3["fnl_curvaton_foil"]) > 30.0

    p4 = res["pillar4_manifest_obs_lean"]
    assert p4["pillar4_passed"] is True
    assert p4["lean_compile_ok"] is True
    assert p4["lean_counts"]["total_axiom_targets"] >= 124
    assert p4["lean_counts"]["tier1_count"] >= 60
    assert p4["lean_counts"]["tier2_count"] == 64
    assert p4["drive_provenance"]["colab_session_stopped"] is True
    assert p4["drive_provenance"]["checkpoints_npz_sha256_verified"] is True
    assert p4["m01_m05_untouched_open"] is True
    assert p4["zero_retired_fields"] is True
    assert res["all_passed"] is True

    from pathlib import Path
    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    nogo_id = (
        "L8.1.29a_NOGO_FLAT_NEC_BOUNCE_IMPOSSIBILITY_SUPERCRITICAL_SHEAR_BKL_CRUNCH_"
        "AND_UNWASHED_TURBULENT_CURVATON_FNL_BREACH_NOGO"
    )
    core_id = (
        "L8.1.29_PRECRYSTALLIZATION_DISORDERED_PLENUM_CURVED_NEC_BOUNCE_"
        "3D_NS_MADELUNG_TURBULENT_WASHOUT_AND_STAROBINSKY_FNL_CLOSURE"
    )
    assert nogo_id in dag.nodes
    assert core_id in dag.nodes
    assert dag.nodes[nogo_id]["narrative_role"] == "nogo_theorem"
    assert dag.nodes[core_id]["narrative_role"] == "core_theorem"
    assert core_id in dag.nodes["L8.1.19b_EFT_DIMENSIONAL_COSMOLOGY_GALACTIC_QUMOND_AND_DARK_SECTOR_CONFRONTATION"]["depends_on"]
