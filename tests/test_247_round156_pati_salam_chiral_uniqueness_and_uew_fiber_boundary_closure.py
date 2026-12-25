"""Pytest suite for Round 156 (L5.3.11 / L5.3.11a_NOGO, UV-03):
Minimal Rank <= 5 Chiral Pati-Salam Uniqueness, Spin(10) -> G_PS Symmetric-Space
Involution & Proton-Decay Selection, G_V x O_h^D Commutants & BCC V_0 Wilczek-Zee
spin(4)_spacetime Collapse, 3-Grid FHS Convergence, 2D_4^* Custodial / Z_2^L x Z_2^R
Center, and Independent U_EW_chiral UV Link-Fiber Ontology Boundary.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from pft5.dag_round156_pati_salam_chiral_uniqueness_and_uew_fiber_boundary_closure import (
    verify_round156_fast_smoke,
    verify_round156_full,
)

pytestmark = pytest.mark.slow


def test_round156_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_round156_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 16
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec138"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 146
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert p1["slope_su5_exact"] == "218/115"
    assert abs(p1["tr_y_color3"] - 1.0 / 3.0) < 1.0e-12
    assert p1["b0_ferm_su2_nd12"] == -4.0
    assert abs(p1["b0_su2_nd12_gauge_plus_ferm"] - 10.0 / 3.0) < 1.0e-12


def test_round156_l5311_full_pati_salam_uniqueness_and_uew_fiber_boundary_closure() -> None:
    res = verify_round156_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True

    ba = p2["block_a_rank_le5_and_spin10"]
    assert ba["ok"] is True
    assert ba["total_le5"] == 115
    assert ba["r45_ss_total"] == 49
    assert ba["cat_self_conj"] == 30
    assert ba["cat_a2_or_mirror"] == 10
    assert ba["cat_rival_anomalous"] == 7
    assert ba["survivors"] == [("A3", "A1", "A1"), ("D5",)]
    assert ba["rank_mm"] == 21
    assert ba["f_comm_gps"] < 1.0e-14 and ba["f_anti_m"] < 1.0e-14
    assert ba["max_anom_16"] < 1.0e-14
    assert ba["su5_skew15_min_sv"] < 1.0e-13

    bb = p2["block_b_gv_ohd_and_bcc_wz"]
    assert bb["ok"] is True
    assert bb["dim_end_oh_pminus"] == 2 and bb["dim_end_o_pminus"] == 2
    assert bb["c4z_anti_err"] < 1.0e-14
    assert bb["gv_wz_off_bip_max"] < 1.0e-14
    assert bb["dim_w2l"] == 1 and bb["dim_w12_kin"] == 2 and bb["dim_w8_kin"] == 2
    assert bb["bcc_imag"]["rank"] == 0
    assert bb["bcc_real"]["rank"] == 3
    assert bb["bcc_all"]["rank"] == 6
    assert bb["bcc_all"]["max_anti_herm_err"] < 1.0e-14
    assert bb["bcc_all"]["max_g5_break"] > 0.02
    assert bb["sig_compact"] == (0, 0, 6) and bb["sig_lorentz"] == (3, 0, 3)

    bc = p2["block_c_3grid_fhs_and_2d4star"]
    assert bc["ok"] is True
    assert bc["grid_errs"]["64"] < 8.0e-4
    assert bc["p_wz"] > 1.98
    assert bc["max_unit_err"] < 1.0e-13
    assert bc["gauge_cov_err"] < 1.0e-12
    assert 3.97 < bc["p_eps_wz"] < 4.03
    assert 1.99 < bc["p_eps_su2"] < 2.01
    assert all(abs(c - 1.0) < 1.0e-7 for c in bc["c2_ew"])
    assert bc["z2_poly_avg"] < 1.0e-14
    assert bc["plaq_z2_err"] < 1.0e-14
    assert bc["plr_err"] < 1.0e-14
    assert bc["flat_poly"] == 1.0 and bc["flat_sigma"] == 0.0

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng208a_passed"] is True and p3["ng208b_passed"] is True
    assert p3["cc_shortfall_lo"] > 37.7
    assert p3["independent_uew_fiber_required"] is True

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT"
    assert p4["clause"] == 18
    assert p4["pull_su5_1l"] > 100.0
    assert p4["tau_su5_yr"] < 1.0e-9 * p4["tau_p_superk_yr"]
    assert p4["tau_spin10_uv_yr"] < 1.0e-2 * p4["tau_p_superk_yr"]
    assert p4["tau_spin10_mps_yr"] < 1.0e-2 * p4["tau_p_superk_yr"]
    assert p4["tau_p_planck_yr"] > 1.0e12 * p4["tau_p_superk_yr"]
    assert abs(p4["a_shamir_tw6"] - 0.277740) < 1.0e-5
    assert p4["shamir_shortfall_lo"] > 86.0
    assert p4["mu_pole_su2_shamir_gev"] > 5.0e18
    assert p4["encloses_3of3"] is True


def test_round156_spin10_symmetric_involution_and_bcc_wz_spin4_collapse() -> None:
    """Independent verification of sigma_{6,4} involution on 16_+ and O_h^D BCC V_0 doubler curvature."""
    from pft5._round156_pati_salam_chiral_uniqueness_and_uew_fiber_boundary_closure import (
        _dirac_alpha_beta_bu,
        _h_bcc_bu,
        _pauli_bu,
    )

    sx, sy, sz = _pauli_bu()
    i2 = np.eye(2, dtype=complex)
    i4 = np.eye(4, dtype=complex)
    vm = np.array([1.0, -1.0]) / math.sqrt(2.0)
    b_sub = np.kron(vm[:, None], np.vstack([np.zeros((2, 2), complex), i2]))

    def _p_sub(kvec: tuple[float, float, float]) -> np.ndarray:
        _, vecs = np.linalg.eigh(_h_bcc_bu(kvec, 1.0))
        u = vecs[:, :2]
        return u @ u.conj().T

    eps = 1.0e-5
    p0 = _p_sub((0.0, 0.0, 0.0))
    dpx = (_p_sub((eps, 0.0, 0.0)) - _p_sub((-eps, 0.0, 0.0))) / (2.0 * eps)
    dpy = (_p_sub((0.0, eps, 0.0)) - _p_sub((0.0, -eps, 0.0))) / (2.0 * eps)
    dpz = (_p_sub((0.0, 0.0, eps)) - _p_sub((0.0, 0.0, -eps))) / (2.0 * eps)
    assert np.allclose(b_sub.conj().T @ (p0 @ (dpx @ dpy - dpy @ dpx) @ p0) @ b_sub, (1.0j / 8.0) * sz, atol=1.0e-9)
    assert np.allclose(b_sub.conj().T @ (p0 @ (dpy @ dpz - dpz @ dpy) @ p0) @ b_sub, (1.0j / 8.0) * sx, atol=1.0e-9)
    assert np.allclose(b_sub.conj().T @ (p0 @ (dpz @ dpx - dpx @ dpz) @ p0) @ b_sub, (1.0j / 8.0) * sy, atol=1.0e-9)

    # Confirm real-bond velocity fails to commute with spatial spin while Peierls velocity is pure beta
    alphas, beta = _dirac_alpha_beta_bu()
    g5 = -1.0j * (alphas[0] @ alphas[1] @ alphas[2])
    sig_x = np.kron(i2, sx)
    assert float(np.linalg.norm((alphas[0] @ beta) @ g5 + g5 @ (alphas[0] @ beta))) < 1.0e-14
    assert float(np.linalg.norm((alphas[0] @ alphas[1] - alphas[1] @ alphas[0]) @ sig_x - sig_x @ (alphas[0] @ alphas[1] - alphas[1] @ alphas[0]))) > 1.0
    vp = np.array([1.0, 1.0]) / math.sqrt(2.0)
    vm = np.array([1.0, -1.0]) / math.sqrt(2.0)
    tx_i = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    bp4 = np.kron(vp[:, None], i4)
    bg4 = np.kron(vm[:, None], i4)
    z4 = np.zeros((4, 4), dtype=complex)
    ts1 = (-1.0j / 16.0) * (alphas[0] + alphas[1] + alphas[2]) - (1.0 / 8.0) * beta
    ts2 = (-1.0j / 16.0) * (-alphas[0] + alphas[1] - alphas[2]) - (1.0 / 8.0) * beta
    mi1 = bp4.conj().T @ np.block([[z4, 1.0j * ts1], [-1.0j * ts1.conj().T, z4]]) @ bg4
    mi2 = bp4.conj().T @ np.block([[z4, 1.0j * ts2], [-1.0j * ts2.conj().T, z4]]) @ bg4
    mr1 = bp4.conj().T @ np.block([[z4, ts1], [ts1.conj().T, z4]]) @ bg4
    mr2 = bp4.conj().T @ np.block([[z4, ts2], [ts2.conj().T, z4]]) @ bg4
    assert np.allclose(mi1, (1.0j / 8.0) * beta, atol=1.0e-15)
    assert np.allclose(mi2, (1.0j / 8.0) * beta, atol=1.0e-15)
    assert float(np.linalg.norm(mi1 @ (0.25 * i4) @ mi2.conj().T - mi2 @ (0.25 * i4) @ mi1.conj().T)) < 1.0e-15
    assert float(np.linalg.norm(mr1 @ (0.25 * i4) @ mr2.conj().T - mr2 @ (0.25 * i4) @ mr1.conj().T)) > 1.0e-3
    assert np.allclose(tx_i @ tx_i, i2)
