"""Tests for Round 64 Wave 5 Pass 1 (Referee-Hardened):
  - `L6.4.12` (`CERTIFIED_BU`, `4D_Euclidean`, `finite_dK_physical_UV_cutoff`):
    Finite-volume unquenched twisted-mass lattice QED entirety, 3-volume Planck
    Symanzik cutoff bound, & `NG-IV.119a` compact-U(1) / massless-photon Dyson
    obstruction proving why `L6.4.0b_EFT` stays `[DEFERRED_UNSOLVED_MATH]`.
  - `L4.1.5` (`CERTIFIED_BU`) + `IMP.PDE.BOURGAIN_GINIBRE_VELO_3D_SUBCRITICAL_GP_GLOBAL_WELLPOSEDNESS`
    (`IMPORT_VALID_BU`): Conservative 3D `p = 3 < 5` `C^2` Pauli-Madelung GP
    global regularity across vortex reconnection (`NG-IV.119c`), full 8-variable
    spin-texture identity, 3-grid converged passive-seed swap, & `NG-IV.119b`
    dissipative Lions obstruction + fixed-`xi` 3-mesh diffuse collar convergence.
"""
from __future__ import annotations

import pytest

from pft5.dag_round64_finite_dk_compact_haar_qed_remainder_and_lions_gp_global_regularity_bypass import (
    run_round64_fast_smoke,
    run_round64_finite_dk_and_lions_gp_bypasses,
)


def test_round64_fast_algebraic_and_lean4_smoke() -> None:
    """Fast unmarked Furry, Lions exponent, C^2 Pauli-Madelung, & Lean 4 §46 smoke test (< 0.5s)."""
    out = run_round64_fast_smoke()
    assert out["passed_all_assertions"] is True
    assert out["lean_decl_present"] is True
    assert out["lean_zero_sorry"] is True
    assert out["lean_axioms_print_count"] >= 48
    assert out["furry_2_4_err"] < 1e-12
    assert out["lions_young_ok"] is True
    assert out["c2_pauli_madelung_res"] < 1e-12


@pytest.mark.slow
def test_l640b_and_l410b_finite_dk_and_uv_dispersive_math_postulate_bypasses() -> None:
    """Full 4-pillar pure-BU verification for L6.4.12, IMP.PDE.BOURGAIN_..., & L4.1.5."""
    res = run_round64_finite_dk_and_lions_gp_bypasses()
    assert res["passed_all_assertions"] is True

    lean = res["lean"]
    assert lean["lean_decl_present"] is True
    assert lean["lean_zero_sorry"] is True
    assert lean["lean_axioms_print_count"] >= 48

    # Pillar 1 (L6.4.12 Part I, NG-IV.119a Part 1): Dyson & compact-U(1) weak-coupling no-go + unquenched Z_V
    p1 = res["pillar1_unquenched_qed_and_compact_u1_nogo"]
    assert p1["passed"] is True
    assert p1["sym_dyson_ratio_err"] == 0
    assert p1["sym_dyson_r_conv_zero"] is True
    assert p1["sym_compact_u1_ratio_err"] == 0
    assert p1["sym_compact_u1_weak_r_conv_zero"] is True
    for L in (2, 3, 4):
        v = p1["vols"][L]
        assert v["mean_plaq_f2"] > 0.10
        assert v["furry_err_per_v"] < 1e-12
        assert v["min_unquenched_leeyang_root"] > 0.90
        assert v["max_modulus_on_disk"] < 0.05
        assert v["z_exact_se"] > 0.0 and v["f_exact_se"] > 0.0
        assert v["bound_holds"] is True
        assert v["rem_actual_at_1_137"] < 1e-8
        assert v["cauchy_bound_5th_order"] < 1e-4

    # Pillar 2 (L6.4.12 Part II, NG-IV.119a Part 2): Massless l^1 divergence, Dyson N^{5/3} ball, & 3-vol Planck
    p2 = res["pillar2_massless_dyson_nogo_and_3vol_planck"]
    assert p2["passed"] is True
    assert p2["kappa_f_16_4"] > 0.25
    assert p2["chi_gamma_max_rel_err"] < 1e-13
    assert abs(p2["p_lam_cluster_radius"] - 2.0) < 1e-12
    assert p2["r_cluster_at_lam075"] > 0.0
    assert p2["dyson_instability_proved"] is True
    assert p2["vol_monotone_all_ams"] is True
    assert p2["vol_drift_24_32_at_020"] < 0.05
    assert p2["vol_drift_24_32_at_010"] < 0.10
    assert 1.50 <= p2["p_am_32_raw"] <= 2.15
    assert 1.85 <= p2["p_am_32_log_stripped"] <= 2.35
    assert p2["planck_cutoff_artifact_bound"] < 1e-46

    # Pillar 3 (L4.1.5 Part I, NG-IV.119b): Dissipative Lions energy-loss no-go + fixed-xi 3-mesh collar
    p3 = res["pillar3_dissipative_lions_nogo_and_fixed_xi_collar"]
    assert p3["passed"] is True
    assert p3["sym_lions_gronwall_ok"] is True
    assert p3["lions_max_div"] < 1e-13
    assert p3["lions_max_e_balance_err"] < 1e-6
    assert p3["lions_dissipated_energy_frac_32"] > 0.05
    assert p3["lions_l2_decay_ratio"] < 0.05
    assert p3["lions_h1_decay_ratio"] < 0.05
    assert p3["nogo119b_euler_uv_enstrophy_ratio"] > 15.0
    assert p3["nogo119b_euler_vs_lions_h1_err_ratio"] > 8.0
    assert p3["fixed_xi_dr_over_xi_finest"] < 0.30
    assert 1.60 <= p3["p_h_fixed_xi_collar"] <= 2.50
    assert p3["l410_gamma_ppn_diff_nu"] == 0.0

    # Pillar 4 (L4.1.5 Part II, NG-IV.119c): Bourgain/Ginibre-Velo 3D C^2 Pauli-Madelung GP reconnection
    p4 = res["pillar4_bourgain_ginibre_velo_pauli_madelung_spinor"]
    assert p4["passed"] is True
    assert p4["sym_c2_pauli_madelung_res"] == 0
    assert p4["mass_rel_err_max"] < 1e-13
    assert p4["hamiltonian_rel_err_max"] < 5e-4
    assert p4["h1_bound_all_ok"] is True
    assert p4["max_c2_pauli_madelung_res_32"] < 1e-12
    assert p4["max_spin_texture_mean_32"] > 0.05
    assert p4["min_rho_reconnection_32"] < 0.08
    assert p4["nogo119c_polar_vel_spike_ratio_32"] > 10.0
    assert p4["spinor_kin_ratio_32"] < 12.0
    assert p4["spinor_kin_drift_24_32"] < 0.05
    assert p4["polar_vel_sq_vs_spinor_kin_gain"] > 20.0
    assert p4["psi_l2_decay_ratio"] < 0.10
    assert p4["psi_h1_decay_ratio"] < 0.10
    assert p4["h2_drift_24_32"] < 0.02
    assert all(f >= 1 for f in p4["passive_t1_flips_all_grids"])
    assert max(p4["passive_t1_dd_diffs"]) < 1e-4
