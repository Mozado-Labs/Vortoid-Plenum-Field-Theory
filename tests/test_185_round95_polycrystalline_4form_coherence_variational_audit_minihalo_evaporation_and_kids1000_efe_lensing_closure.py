"""Targeted pytest verification suite for L8.1.18 (Round 95, Track C Step C3):
Polycrystalline & 4-Form Variational Audit of the Mesoscopic Dielectric Coherence
Length l_coh in [0.025, 250] pc (NG-IV.146a), Self-Gravitating Dynamical Hills
Evaporation of Pre-Existing z = 10 -> 1.28 Galactic Mini-Halos Across z_cross = 1.28
(NG-IV.146b), & Peebles Comoving Wigner-Seitz + Cosmic-EFE Exact Abel DeltaSigma(R)
Weak-Lensing Truncation of the 300-800 kpc KiDS-1000 Tail (Core Lean 4 §77).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from pft5.dag_round95_polycrystalline_4form_coherence_variational_audit_minihalo_evaporation_and_kids1000_efe_lensing_closure import (
    verify_l8118_fast_smoke,
    verify_l8118_full_closure,
)
from pft5.proof_dag_engine import ProofDAG

_LEAN4_SEC77_THEOREM = (
    "polycrystalline_bicrystal_boussinesq_ceiling_oh_rank2_isotropy_"
    "hills_avalanche_unbinding_and_wigner_seitz_neutrality_witness_identities"
)
_L8118_NODE_ID = (
    "L8.1.18_POLYCRYSTALLINE_4FORM_COHERENCE_LENGTH_VARIATIONAL_AUDIT_"
    "MINIHALO_HILLS_EVAPORATION_AND_KIDS1000_COSMIC_EFE_ABEL_LENSING_CLOSURE"
)


def test_round95_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 2s) Guard 0 AST quarantine, Core Lean 4 §77 presence, pure-BU bicrystal
    ceiling / exact SIS Abel / Hills avalanche smoke, and live ProofDAG L8.1.18 lock."""
    res = verify_l8118_fast_smoke()
    assert res["all_passed"] is True

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"] is True
    assert qa["pure_bu_function_count"] >= 17
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []
    assert qa["pillar4_literal_hits"] == []

    lc = res["lean_sec77"]
    assert lc["present"] is True
    assert lc["has_sec77"] is True
    assert lc["has_decl"] is True
    assert lc["has_print"] is True
    assert lc["has_sorry"] is False
    assert lc["n_print_axioms"] >= 79

    sn = res["smoke_numeric_bu"]
    assert sn["passed"] is True
    assert sn["lb2_extreme_contrast"] < 1.0 / 12.0
    assert sn["c2_fv_vs_green_rel_err"] < 1.0e-4
    assert sn["sis_err"] < 1.0e-4
    assert sn["hills_frozen_frac"] > 0.15
    assert sn["hills_dyn_ret"] < 1.0e-6
    assert sn["hills_max_lz_err"] < 1.0e-5

    dag = ProofDAG.load_workspace_dag(Path(__file__).resolve().parents[1])
    eft_nodes = [
        nid for nid, nd in dag.nodes.items() if nd.get("local_status") == "POSTULATE_EFT"
    ]
    assert len(eft_nodes) == 6
    eval_map = dag.evaluate_all()
    assert _L8118_NODE_ID in eval_map
    assert eval_map[_L8118_NODE_ID].effective_status == "CERTIFIED_BU"


@pytest.mark.slow
def test_round95_l8118_full_3grid_coherence_audit_minihalo_evaporation_and_kids1000_abel_lensing_closure() -> None:
    """Full 4-Pillar 3-grid verification + live offline Core Lean 4 §77 [propext] check for L8.1.18."""
    res = verify_l8118_full_closure(quick=False)
    assert res["all_passed"] is True

    # Guard 0 & Pillar 1 (5/5 exact 0-residual SymPy theorems)
    assert res["quarantine_audit"]["quarantine_passed"] is True
    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["s1a_bicrystal_boussinesq"]["passed"] is True
    assert p1["s1b_oh_isotropy_and_larkin"]["passed"] is True
    assert p1["s1c_toupin_mindlin_coercivity"]["passed"] is True
    assert p1["s1c_toupin_mindlin_coercivity"]["coupled_legendre_noncoercive_proved"] is True
    assert p1["s1c_toupin_mindlin_coercivity"]["sylvester_inertia_jacobian"] == (9, 0)
    assert p1["s1d_mono_vs_maxw_and_hills"]["passed"] is True
    assert p1["s1e_sis_abel_and_qumond_efe"]["passed"] is True

    # Pillar 2 (Pure-BU 3-grid symmetric +/- v_r planar-Cartesian RK4 self-gravitating N-shell evaporation)
    p2 = res["pillar2"]
    assert p2["passed"] is True
    assert p2["rk4_grids"] == [240, 480, 960]
    assert 3.85 <= p2["p_evap_rk4"] <= 4.35
    assert p2["fine_rel_drift"] < 1.0e-6
    assert p2["max_lz_err"] < 1.0e-7
    assert p2["gal_frozen_bound_frac"] > 0.15
    assert p2["gal_mono_dyn_ret_r200"] < 1.0e-6
    assert p2["gal_maxw_dyn_ret_r200"] > 0.02
    assert p2["cl_mono_dyn_ret_2r200"] > 0.95

    # Pillar 3 (Pure-BU 3-grid Peebles Wigner-Seitz + QUMOND-EFE + exact Abel lensing)
    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ws_grids"] == [160, 320, 640]
    assert 1.85 <= p3["p_ws_abel"] <= 2.25
    assert p3["fine_rel_drift"] < 5.0e-4
    assert abs(p3["m_pec_ws"]) < 1.0e-12
    assert p3["sis_rel_err"] < 1.0e-4
    assert p3["v_wl_e0"] > p3["v_wl_e030"] > p3["v_wl_e060"]
    assert p3["dm_e0"] > p3["dm_e030"] > p3["dm_e060"]

    # Pillar 4 (Quarantined physical confrontation: 4A, 4B, 4C)
    p4 = res["pillar4"]
    assert p4["passed"] is True

    # 4A: Polycrystalline & 4-form coherence variational audit (NG-IV.146a)
    p4a = p4["p4a_coherence_variational_audit"]
    assert p4a["passed"] is True
    assert p4a["l_bouss_max_mm"] < 0.20
    assert p4a["q2_bouss_dh24_sigma"] > 8.0
    assert p4a["alpha4_oh_pc"] < 1.0e-100
    assert p4a["sparc_rms_k1_nogo_pct"] > 35.0
    assert 2.4 <= p4a["l_4f_k2_pc"] <= 2.7
    assert 4.5 <= p4a["l_kz_k2_pc"] <= 4.9
    assert 1.85 <= p4a["p_c2_4f"] <= 2.20
    assert p4a["c2_4f_rel_err_vs_exact"] < 1.0e-4
    assert abs(p4a["q2_4f_hees_sigma"]) < 1.5
    assert abs(p4a["q2_4f_dh24_sigma"]) < 1.5
    assert p4a["dg_sat_10au_4f_si"] < 1.0e-15
    assert p4a["sparc_12pt_rms_4f_pct"] < 6.8
    assert p4a["ddo154_rms_4f_pct"] < 5.0

    # 4B: Self-gravitating Hills mini-halo evaporation (NG-IV.146b)
    p4b = p4["p4b_minihalo_hills_evaporation"]
    assert p4b["passed"] is True
    assert p4b["ngc2841_live_rk4_grids"] == [300, 600, 1200]
    assert 3.85 <= p4b["p_phys_evap_rk4"] <= 4.40
    assert p4b["phys_evap_fine_drift"] < 1.0e-6
    assert p4b["ngc2841_live_max_lz_err"] < 1.0e-7
    assert p4b["ngc2841_live_frozen_frac"] > 0.40
    assert p4b["ngc2841_live_dyn_ret_r200"] < 1.0e-6
    assert p4b["ngc2841_live_dyn_ret_20kpc"] < 1.0e-6
    assert p4b["ngc2841_prog_live_frozen_frac"] > 0.15
    assert p4b["ngc2841_prog_live_dyn_ret_r200"] < 1.0e-6
    assert p4b["ngc2841_prog_live_dyn_ret_20kpc"] < 1.0e-6
    assert p4b["hills_mono"]["Group_1p5e12"]["final_ret_frac"] > 0.95
    assert p4b["hills_mono"]["Cluster_A1795"]["final_ret_frac"] > 0.999
    assert p4b["hills_maxw"]["NGC2841_HSB_z0_full"]["final_ret_frac"] > 0.30

    # 4C: Mistele et al. (2024) KiDS-1000 Clamp-Free Isolated-Basin Peebles Wigner-Seitz + Cosmic-EFE Abel lensing
    p4c = p4["p4c_kids1000_cosmic_efe_abel_lensing"]
    assert p4c["passed"] is True
    assert p4c["abel_3grid_grids"] == [160, 320, 640]
    assert 1.80 <= p4c["p_phys_abel"] <= 2.50
    assert p4c["phys_abel_fine_drift"] < 5.0e-4
    assert min(p4c["ltg_bin_R_ws_kpc"]) > 1100.0
    e010 = p4c["elss_scan"]["e_0.010"]
    e012 = p4c["elss_scan"]["e_0.012"]
    assert e012["mean_flatness_1000_over_300"] < 0.995 < e010["mean_flatness_1000_over_300"]
    assert e012["ltg_1000_chi2_tot_4"] < 0.85
    assert p4c["cold_e010_ltg_chi2_stat_4"] > 15.0

    # Live offline Core Lean 4 §77 compilation check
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
        rf"'{re.escape(_LEAN4_SEC77_THEOREM)}'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
        re.DOTALL,
    )
    assert m_ax is not None, f"Missing #print axioms output for {_LEAN4_SEC77_THEOREM}"
    ax_tokens = {tok.strip() for tok in m_ax.group(1).split(",") if tok.strip()}
    assert ax_tokens == {"propext"}, f"Unexpected axioms for {_LEAN4_SEC77_THEOREM}: {ax_tokens}"
