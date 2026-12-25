"""Targeted pytest verification suite for L8.1.19 (Round 96, Track C Step C4 — Final Step of Track C):
4D Covariant Teleparallel Dielectric Gravity on Expanding Perturbed-FLRW Spacetimes (H != 0):
Exact 24-Component Weyl-Conformal Pure-Tensor Torsion Invariance, Single-Tetrad Perturbed-FLRW
Hubble-vs.-Zero-Slip Impossibility No-Go (NG-IV.147a), All-Orders Relative-Torsion Auxiliary-Coframe
Helmholtz-QUMOND Zero-Slip & Luminal-GW Promotion, 3-Grid 2D Axisymmetric Spin-Connection Dressing
BVP & Peak-Ring Caustic Audit, and Linearized 6-DOF Remnant-Lorentz Strong-Coupling Audit
(NG-IV.147b, Core Lean 4 §78).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from pft5.dag_round96_covariant_flrw_teleparallel_relative_torsion_qumond_spin_dressing_and_strong_coupling_closure import (
    verify_l8119_fast_smoke,
    verify_l8119_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC78_THEOREM = (
    "weyl_conformal_torsion_invariance_pure_tensor_slip_"
    "relative_torsion_positivity_and_lorentz_strong_coupling_witness_identities"
)
_L8119_NODE_ID = (
    "L8.1.19_COVARIANT_FLRW_WEYL_TORSION_RELATIVE_QUMOND_"
    "SPIN_DRESSING_AND_STRONG_COUPLING_CLOSURE"
)


def test_round96_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) Guard 0 AST quarantine, Core Lean 4 §78 presence, pure-BU expanding-FLRW
    RK4 & 2D axisymmetric spin-dressing smoke, and live ProofDAG L8.1.19 CERTIFIED_BU lock."""
    res = verify_l8119_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["pure_bu_function_count"] >= 15
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []

    lc = res["lean_sec78"]
    assert lc["present"] is True
    assert lc["has_sec78"] is True
    assert lc["has_decl"] is True
    assert lc["has_print"] is True
    assert lc["has_sorry"] is False
    assert lc["n_print_axioms"] >= 80

    sn = res["smoke_numeric_bu"]
    assert sn["passed"] is True
    assert sn["vpft_gamma_ppn"] == 1.0
    assert sn["vpft_tdot_ratio"] < 1.0e-6
    assert sn["pure_t2_lens_ratio"] < 0.875
    assert sn["sph16_max_s_anti"] < 1.0e-15

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eft_nodes = [
        nid for nid, nd in dag.nodes.items() if nd.get("local_status") == "POSTULATE_EFT"
    ]
    assert len(eft_nodes) == 6
    eval_map = dag.evaluate_all()
    assert _L8119_NODE_ID in eval_map
    assert eval_map[_L8119_NODE_ID].effective_status == "CERTIFIED_BU"


@pytest.mark.slow
def test_round96_l8119_full_3grid_flrw_teleparallel_spin_dressing_and_strong_coupling_closure() -> None:
    """Full 4-Pillar 3-grid verification + live offline Core Lean 4 §78 [propext] check for L8.1.19."""
    res = verify_l8119_full_closure(quick=False)
    assert res["all_passed"] is True

    # Guard 0 & Pillar 1 (5/5 exact 0-residual 4D SymPy theorems)
    assert res["quarantine_audit"]["quarantine_passed"] is True
    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["s1a_weyl_conformal_24comp"]["passed"] is True
    assert p1["s1a_weyl_conformal_24comp"]["t_weyl_invariant_nonzero_count"] == 0
    assert p1["s1b_single_tetrad_nogo_147a"]["passed"] is True
    assert p1["s1b_single_tetrad_nogo_147a"]["gamma_deep_ir"] == 0.5
    assert p1["s1b_single_tetrad_nogo_147a"]["lens_deep_ir"] == 0.75
    assert p1["s1c_relative_torsion_qumond_gw"]["passed"] is True
    assert p1["s1c_relative_torsion_qumond_gw"]["all_orders_weyl_subtraction_nonzero"] == 0
    assert p1["s1d_superpotential_pn_dressing"]["passed"] is True
    assert p1["s1d_superpotential_pn_dressing"]["exact_O_eps_antisym_vanishing_on_Phi_eq_Psi"] is True
    assert p1["s1d_superpotential_pn_dressing"]["res_O_eps3_backreaction_zero"] == 1
    assert p1["s1e_flrw_6dof_strong_coupling_147b"]["passed"] is True
    assert p1["s1e_flrw_6dof_strong_coupling_147b"]["kinetic_matrix_6x6_rank_zero"] is True

    # Pillar 2 (Pure-BU 3-grid RK4 expanding-FLRW perturbation growth & zero-slip transfer)
    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["rk4_grids"] == [200, 400, 800]
    assert 3.80 <= p2["p_flrw_sub"] <= 4.30
    assert 3.80 <= p2["p_flrw_sup"] <= 4.30
    assert p2["fine_rel_drift_sub"] < 1.0e-8
    assert p2["fine_rel_drift_sup"] < 1.0e-8
    assert p2["vpft_rel_q_sub"]["gamma_ppn_final"] == 1.0
    assert p2["vpft_rel_q_sub"]["lens_ratio_final"] == 1.0
    assert p2["vpft_rel_q_sub"]["min_y_inv"] > 0.0
    assert p2["vpft_rel_q_sup"]["min_y_inv"] > 0.0
    assert p2["ungated_fT_boost_erasure_frac"] > 0.99
    assert p2["pure_t2"]["gamma_ppn_final"] < 0.75
    assert p2["pure_t2"]["lens_ratio_final"] < 0.875

    # Pillar 3 (Pure-BU 3-grid 2D axisymmetric spin-connection dressing BVP & caustic audit)
    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["bvp_grids"] == [[32, 32], [64, 64], [128, 128]]
    assert 1.80 <= p3["p_dress_l2"] <= 2.35
    assert 1.80 <= p3["p_dress_pt"] <= 2.35
    assert p3["fine_drift_l2"] < 5.0e-3
    assert p3["fine_drift_pt"] < 5.0e-3
    assert p3["spherical_max_s_anti"] < 1.0e-15
    assert p3["bare_caustic_tr_sign_change"] is True
    assert p3["caustic_to_reg_ratio"] > 1000.0
    assert p3["ext_weak_reg_rel_err"] < 0.02

    # Pillar 4 (Quarantined physical FLRW, KiDS-1000, GW170817, Cassini, SPARC & Oort bounds)
    p4 = res["pillar4"]
    assert p4["passed"] is True
    p4a = p4["p4a_flrw_kids1000_gw_ppn"]
    assert p4a["passed"] is True
    assert p4a["gw170817_cgw_dev"] == 0.0
    assert p4a["planck_zstar_bg_hubble_shift"] == 0.0
    assert p4a["subhorizon_tdot_table"]["SPARC_disk_10kpc"]["tdot_over_grad_z0"] < 1.0e-12
    assert p4a["subhorizon_tdot_table"]["KiDS1000_1000kpc"]["tdot_over_grad_z0"] < 1.0e-8
    km = p4a["kids1000_models"]
    assert km["vpft_rel_q"]["ltg_1000_chi2_stat_4"] < 1.0
    assert km["vpft_rel_q"]["ltg_1000_chi2_tot_4"] < 0.70
    assert abs(km["vpft_rel_q"]["mean_flatness"] - 0.995) < 0.01
    assert km["pure_t2"]["ltg_1000_chi2_stat_4"] > 4.0
    assert km["pure_t2"]["all_1000_chi2_tot_4"] > 7.0
    assert km["ungated_fT"]["ltg_1000_chi2_stat_4"] > 100.0

    p4b = p4["p4b_sparc_oort_spin_dressing"]
    assert p4b["passed"] is True
    assert p4b["ngc2841_3grid_grids"] == [[48, 48], [96, 96], [192, 192]]
    ngc = p4b["sparc_disks"]["NGC2841_HSB"]
    assert 1.80 <= ngc["p_3grid_l2"] <= 2.35
    assert ngc["fine_drift"] < 5.0e-3
    assert ngc["phys_max_r_phi_rad"] < 1.0e-12
    assert ngc["backreaction_dT_over_T_O_eps4"] < 1.0e-25
    assert p4b["oort_q2_backreaction_O_eps4"] < 1.0e-45

    # Live offline Core Lean 4 §78 compilation check
    lean_candidates = [
        *([Path(w)] if (w := shutil.which("lean")) else []),
        Path.home() / ".elan" / "bin" / "lean",
        Path.home() / ".elan" / "bin" / "lean.exe",
        *(
            [Path(u) / ".elan" / "bin" / "lean.exe"]
            if (u := os.environ.get("USERPROFILE"))
            else []
        ),
    ]
    lean_exe = next((p for p in lean_candidates if p.is_file()), None)
    lean_file = Path(__file__).resolve().parents[1] / "formal" / "VPFTCore.lean"
    assert lean_exe is not None, f"Expected lean binary in {[str(p) for p in lean_candidates]}"
    proc = subprocess.run(
        [str(lean_exe), str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, f"lean failed:\n{proc.stdout}\n{proc.stderr}"
    m_ax = re.search(
        rf"'{re.escape(_LEAN4_SEC78_THEOREM)}'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
        re.DOTALL,
    )
    assert m_ax is not None, f"Missing #print axioms output for {_LEAN4_SEC78_THEOREM}"
    ax_tokens = {tok.strip() for tok in m_ax.group(1).split(",") if tok.strip()}
    assert ax_tokens == {"propext"}, f"Unexpected axioms for {_LEAN4_SEC78_THEOREM}: {ax_tokens}"
