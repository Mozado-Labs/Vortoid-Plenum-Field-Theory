"""Pytest verification suite for Round 91 (Track A Step A5 — P2a + P2b Closure, L8.1.16):
Weyl-Inflaton -> Kalb-Ramond Crystallization-Lock Bogoliubov Preheating & Four-Part Kination
Onset No-Go (NG-IV.142a(i)-(iv)), All-K Flat Chiral Moose & Ghost-Free WSR+KSRF Coset GHLS
Q-Hopfion Screening (NG-IV.142b(i)-(ii)), & Gravitational-Portal Quantized 4-Form Charge e_4 /
Parity-Locked theta_{4F} in {0, pi} Closure (NG-IV.142c), backed by Core Lean 4 §73 ([propext] only).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from pft5.dag_round91_weyl_kr_preheating_kination_all_k_qhopfion_screening_and_4form_charge_closure import (
    verify_l8116_fast_smoke,
    verify_l8116_weyl_kr_kination_all_k_qhopfion_and_4form_charge,
)
from pft5.proof_dag_engine import ProofDAG


_LEAN_THEOREM_NAME = (
    "weyl_pform_rank_weight_kr_wave_trace_nullity_deconstructed_moose_"
    "quartic_sum_and_4form_seesaw_witness_identities"
)

_NODE_ID = (
    "L8.1.16_WEYL_KR_CRYSTALLIZATION_BOGOLIUBOV_KINATION_ONSET_ALL_K_"
    "DECONSTRUCTED_QHOPFION_SCREENING_AND_4FORM_SEESAW_CHARGE_CLOSURE"
)


def test_round91_fast_algebraic_and_lean4_smoke() -> None:
    """Fast Tier-2 smoke (< 2s): AST dual-track quarantine (14 pure-BU functions),
    static Floquet Liouville conservation & kappa=1/2 tongue, exact factor-of-2-free flat moose
    poles (m_1^flat(K) <= pi*sqrt(2/15)) & ghost-free WSR+KSRF coset GHLS poles (m_A=3/2, m_2A=3),
    Lean 4 §73 presence, and live ProofDAG invariants (POSTULATE_EFT == 6, L8.1.16 == CERTIFIED_BU)."""
    res = verify_l8116_fast_smoke()
    assert res["all_passed"], f"Round 91 fast smoke failed: {res}"

    qa = res["quarantine_audit"]
    assert qa["quarantine_passed"]
    assert qa["pure_bu_functions_audited"] == 14
    assert qa["forbidden_import_hits"] == []
    assert qa["imp_leak_hits"] == []
    assert qa["literal_leak_hits"] == []

    fl = res["floquet_smoke"]
    assert fl["passed"]
    assert fl["max_det_err"] < 1.0e-8
    assert fl["mu_at_half"] > 0.03
    assert fl["mu_at_one"] == 0.0

    poles = res["moose_poles_bu"]
    assert res["poles_ok"]
    assert abs(poles["m_1_flat_K2"] - 1.0) < 1.0e-14
    assert abs(poles["m_2_flat_K3"] - 4.0 * math.sqrt(2.0) / 3.0) < 1.0e-14
    assert abs(poles["m_2_flat_K4"] - 0.5 * math.sqrt(17.0)) < 1.0e-14
    assert abs(poles["m_1_flat_Kinf"] - math.pi * math.sqrt(2.0 / 15.0)) < 1.0e-14
    assert abs(poles["m_A_GHLS"] - 1.5) < 1.0e-14
    assert abs(poles["m_2A_GHLS"] - 3.0) < 1.0e-14
    assert abs(poles["m_2V_KSRF"] - 2.0 * math.sqrt(2.0)) < 1.0e-14
    assert res["lean_sec73"]["present"]
    assert res["lean_sec73"]["axiom_print_count"] >= 75

    # Verify Lean 4 §73 declaration, zero sorry, and #print axioms lock in VPFTCore.lean
    project_root = Path(__file__).resolve().parents[1]
    lean_path = project_root / "formal" / "VPFTCore.lean"
    lean_text = lean_path.read_text(encoding="utf-8")
    assert f"theorem {_LEAN_THEOREM_NAME}" in lean_text
    assert f"#print axioms {_LEAN_THEOREM_NAME}" in lean_text
    sec73_block = lean_text.split("## Section 73")[1]
    assert "sorry" not in sec73_block

    # Verify live ProofDAG invariants: POSTULATE_EFT == 6 and L8.1.16 == CERTIFIED_BU
    dag = ProofDAG.load_workspace_dag(project_root)
    eval_res = dag.evaluate_all()
    assert sum(1 for n in dag.nodes.values() if n["local_status"] == "POSTULATE_EFT") == 6
    assert eval_res[_NODE_ID].effective_status == "CERTIFIED_BU"


@pytest.mark.slow
def test_round91_l8116_full_3grid_weyl_kr_kination_all_k_qhopfion_and_4form_charge_closure() -> None:
    """Full Round 91 verification: Guard 0 AST quarantine, 5/5 exact 0-res SymPy proofs
    (Weyl p=0..3 trichotomy Z_0 Z_2 === 1, KR wave w=+1/3 vs vorticity w=+1 [NG-IV.142a(i)],
    two-stage kination-to-EMD/rad laws [NG-IV.142a(iii)], exact factor-of-2-free flat moose +
    ghost-free WSR1+WSR2+KSRF coset GHLS + S^2_eq B^0===0 [NG-IV.142b(i)], and theta_{4F}=pi
    minimax + bare CDL B_0 ~ (M_Pl/M)^12 [NG-IV.142c]), 3-grid RK4 unquenched vs C^inf-locked
    WKB2 Bogoliubov preheating (incl. rolling invariant F_kin > 1.8 & O(dt^5) RK4 amplitude
    convergence p_lock_bog ~ 5.00), 3-grid all-K + GHLS Q-Hopfion Coleman bifurcation,
    quarantined Pillar 4 (pure-ODE ACT DR6 PGW-safe N=11 & fast-lock N=5 vs Ford 1987,
    zero-target-inversion coset & finite-K rho' Planck Omega_c h^2 enclosures, and corrected
    f_EW = 1,543 GeV gravitational-portal e_4^grav enclosure), and live Lean 4 §73 compilation."""
    res = verify_l8116_weyl_kr_kination_all_k_qhopfion_and_4form_charge(quick=False)
    assert res["all_passed"], f"Round 91 full verification failed: {res}"

    # Pillar 1: 5/5 exact radical-free SymPy proofs
    p1 = res["pillar1_sympy_weyl_kr_moose_4form_bu"]
    assert p1["passed"]
    for key in (
        "res_weyl_pform",
        "res_kr_trace_eos",
        "res_twostage_efold",
        "res_all_k_moose_b0",
        "res_4form_theta_cdl",
    ):
        assert p1[key] == 1, f"Pillar 1 SymPy identity failed: {key}"
    assert abs(p1["m1_flat_inf_float"] - math.pi * math.sqrt(2.0 / 15.0)) < 1.0e-14
    assert p1["m2_flat_k3_exact_str"] == "4*sqrt(2)/3"
    assert p1["m2_flat_k4_exact_str"] == "sqrt(17)/2"
    assert p1["mA_ghls_exact_str"] == "3/2"
    assert p1["m2A_ghls_exact_str"] == "3"
    assert p1["b0_cdl_power"] == 12

    # Pillar 2: Pure-BU Floquet + 3-grid RK4 unquenched vs C^inf smooth lock + WKB2 Bogoliubov
    p2 = res["pillar2_dimless_floquet_vs_lock_bogoliubov_bu"]
    assert p2["passed"]
    assert p2["floquet_static"]["max_det_err"] < 1.0e-10
    assert 3.85 <= p2["unquenched_3grid"]["p_unq"] <= 4.20
    assert abs(p2["unquenched_3grid"]["w_phi_avg"]) < 0.05
    assert p2["unquenched_3grid"]["i_unq_over_rho_bg"] < 0.08
    sl = p2["smooth_lock_3grid"]
    assert 3.85 <= sl["p_lock_kr"] <= 4.20
    assert 4.80 <= sl["p_lock_bog"] <= 5.20
    fin = sl["finest"]
    assert fin["f_kin"] > 1.80
    assert fin["f_kr_final"] > 0.9999
    assert fin["w_eff_final"] > 0.9998
    assert fin["max_bianchi_res"] < 1.0e-12
    assert fin["wronskian_err"] < 1.0e-8
    assert fin["uv_drop_ratio"] < 1.0e-5
    assert fin["uv_k5_to_k6_frac"] < 0.04

    # Pillar 3: Pure-BU 3-grid B=1 Skyrmion & 7/7 single-meson instability + 3-grid 2D GL
    p3 = res["pillar3_dimless_all_k_qhopfion_coleman_bu"]
    assert p3["passed"]
    assert p3["p_b1"] > 1.98
    assert p3["all_single_meson_unstable"]
    for key in (
        "m_1_flat_K2",
        "m_1_flat_K3",
        "m_1_flat_K4",
        "m_1_flat_Kinf",
        "m_V_GHLS",
        "m_V_KSRF",
        "m_A_GHLS",
    ):
        assert not p3["single_meson_poles"][key]["stable"]
        assert p3["single_meson_poles"][key]["col_min"] > 1.10
    assert p3["qh_err_finest"] < 1.0e-11
    assert p3["qh_err_by_grid"][2] < p3["qh_err_by_grid"][1] < p3["qh_err_by_grid"][0]
    assert p3["drift_2v_ksrf_fine"] < 1.0e-5
    assert p3["drift_2a_ghls_fine"] < 1.0e-5
    assert p3["monotone_ok"]

    # Pillar 4: Quarantined exact-ODE ACT DR6 preheating, Planck Q-Hopfion relic, & 4-form charge
    p4 = res["pillar4_quarantined_act_planck_4form"]
    assert p4["passed"]

    p4a = p4["p4a_kination_preheating"]
    assert 8.4e6 < p4a["t_dom_pgw_floor_sr_gev"] < 8.8e6
    assert p4a["ref_matter_w0"]["act_pull_sigma"] < -3.4
    assert p4a["eps_m_crit"] < 5.0e-12
    for lbl in ("Ns_1", "Ns_5", "Ns_15"):
        assert p4a["nogo_142a_iv_ford"][lbl]["pgw_excluded"]
    assert p4a["nogo_142a_iii_emd"]["eps_m_1e-2"]["act_pull_sigma"] < -3.0
    assert not p4a["bogoliubov_pred"]["N_1_KR_only"]["pgw_safe"]
    # N=5 is honestly marginal at baseline gamma0=2.5 (dNeff ~ 0.175) and passes at fast lock gamma0=4.0 / w_c=0.03
    assert 0.16 < p4a["bogoliubov_pred"]["N_5_KR_plus_Higgs4"]["dneff_pgw"] < 0.19
    assert p4a["lock_tdom_sensitivity"]["g40_w05"]["n5_pgw_safe"]
    assert p4a["lock_tdom_sensitivity"]["g25_w03"]["n5_pgw_safe"]
    # N=11 (1 KR + 10 Phi_S9_mirror, non-double-counted) is 5/5 PGW-safe across all (gamma0, w_c)
    assert p4a["bogoliubov_pred"]["N_11_KR_plus_S9_10"]["pgw_safe"]
    assert -1.70 < p4a["bogoliubov_pred"]["N_11_KR_plus_S9_10"]["act_pull_sigma"] < -1.55
    assert all(v["n11_pgw_safe"] for v in p4a["lock_tdom_sensitivity"].values())

    p4b = p4["p4b_composite_qhopfion_relic"]
    assert 3.85 <= p4b["p_relic_irk4"] <= 4.15
    assert p4b["sym_depletion_ratio"] < 1.0e-12
    assert p4b["all_n2_overclose"]
    assert p4b["primary_coset_encloses_planck"]
    assert abs(p4b["primary_coset_mid_rel_err"]) < 0.06
    assert p4b["finite_k_rho3_encloses_planck"]
    assert abs(p4b["finite_k_rho3_mid_rel_err"]) < 0.08
    assert p4b["relic_table"]["m_2_flat_Kinf"]["omega_c_h2"] > 0.23
    assert p4b["relic_table"]["m_2V_KSRF"]["sigma_over_m_cm2_g"] < 1.0e-3

    p4c = p4["p4c_quantized_4form_charge"]
    assert abs(p4c["f_ew_gev"] - 1542.884) < 0.5
    assert abs(p4c["scales"]["M_A_ew"]["M_gev"] - 6854.85) < 2.0
    assert p4c["scales"]["M_T1"]["bare_overshoot_ratio"] > 1.0e29
    assert p4c["scales"]["M_rho1"]["log10_b0_cdl"] > 180.0
    assert p4c["theta0_n1_encloses_obs"]
    assert p4c["thetapi_gs_encloses_obs"]
    assert p4c["epl_encloses_obs"]
    assert abs(p4c["scales"]["M_geom_T1_rho1"]["lam_theta0_n1_red_mev"] - p4c["lam_obs_mev"]) / p4c["lam_obs_mev"] < 0.01
    assert abs(p4c["scales"]["M_rho1"]["lam_thetapi_gs_red_mev"] - p4c["lam_obs_mev"]) / p4c["lam_obs_mev"] < 0.02

    # Verify offline Lean 4 §73 compilation produces strictly [propext], zero sorryAx/Classical
    exe_name = "lean.exe" if os.name == "nt" else "lean"
    which_hit = shutil.which("lean")
    elan_tc = sorted((Path.home() / ".elan" / "toolchains").glob(f"*/bin/{exe_name}"))
    lean_candidates = [
        *([Path(which_hit)] if which_hit else []),
        Path.home() / ".elan" / "bin" / exe_name,
        Path.home() / ".elan" / "bin" / "lean.exe",
        *elan_tc,
    ]
    lean_exe = next((p for p in lean_candidates if p.is_file()), None)
    assert lean_exe is not None, f"Lean 4 binary not found in {[str(p) for p in lean_candidates]}"
    lean_path = Path(__file__).resolve().parents[1] / "formal" / "VPFTCore.lean"
    proc = subprocess.run(
        [str(lean_exe), str(lean_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, f"Lean 4 compile failed: {proc.stderr}\n{proc.stdout}"
    assert "warning:" not in proc.stdout.lower(), f"Lean 4 stdout warning: {proc.stdout}"
    non_elan_stderr = [
        ln for ln in proc.stderr.splitlines() if "failed to query latest release" not in ln.lower()
    ]
    assert not any("warning:" in ln.lower() for ln in non_elan_stderr), (
        f"Lean 4 stderr warning: {non_elan_stderr}"
    )
    m_ax = re.search(
        rf"'{re.escape(_LEAN_THEOREM_NAME)}'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
    )
    assert m_ax is not None, f"Missing #print axioms line for {_LEAN_THEOREM_NAME}"
    ax_tokens = {tok.strip() for tok in m_ax.group(1).split(",") if tok.strip()}
    assert ax_tokens == {"propext"}, f"Forbidden axioms in Lean §73: {ax_tokens}"
