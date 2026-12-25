"""Pytest suite for Round 155 (L1.2.5 / L1.2.5a_NOGO, UV-02):
G_V Bloch Wilczek-Zee / Berry Link Holonomy, Spatial-Inversion Homogeneous
Metric-Strain Neutrality, 3-Regime Lie-Algebra Rank Classification, 3-Grid
SVD-Polar Plaquette Convergence, O(eps^4) vs. O(eps^2) Vacuum Scaling,
Dual-Kelvin T_Kel Symanzik Gluon Complex, and Independent U_SU3_color Fiber Boundary.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from pft5.dag_round155_gv_wilczek_zee_su3_holonomy_and_link_fiber_boundary_closure import (
    verify_round155_fast_smoke,
    verify_round155_full,
)

pytestmark = pytest.mark.slow


def test_round155_fast_smoke_guard0_lean4_and_pillar1() -> None:
    res = verify_round155_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 15
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec137"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 145
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_proofs"] == 7
    assert all(p1["res_flags"])
    assert p1["det_app0"] == -256
    assert abs(p1["d888_exact"] + 1.0 / (2.0 * math.sqrt(3.0))) < 1.0e-12
    assert p1["b0_ferm_nf6"] == -4.0
    assert p1["b0_su3_nf6"] == 7.0
    assert abs(p1["b0_su4_nf6"] - 32.0 / 3.0) < 1.0e-12


def test_round155_l125_full_gv_wilczek_zee_su3_holonomy_and_link_fiber_boundary_closure() -> None:
    res = verify_round155_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True

    # Block A: Bloch decomposition, finite-diff WZ curvature, & 3-regime Lie-rank audit
    ba = p2["block_a_bloch_and_lie_rank"]
    assert ba["ok"] is True
    assert ba["max_bloch_decomp_err"] < 1.0e-14
    assert ba["fd_omega_xy_err"] < 1.0e-9
    assert ba["uniform_strain_max_mp"] < 1.0e-14
    assert ba["span_real24"]["rank_00"] == 3 and ba["span_real24"]["rank_full"] == 6
    assert ba["span_real24"]["n_gm_zero"] == 5
    assert ba["span_imag24"]["rank_00"] == 3 and ba["span_imag24"]["rank_full"] == 6
    assert ba["span_imag24"]["n_gm_zero"] == 5
    assert ba["span_both48"]["rank_00"] == 9 and ba["span_both48"]["rank_full"] == 18
    assert ba["span_both48"]["n_gm_active"] == 8 and ba["span_both48"]["off_bip_max"] < 1.0e-14
    assert ba["span_sgrad18"]["rank_00"] == 3 and ba["span_sgrad18"]["rank_full"] == 3
    assert ba["span_sgrad18"]["conj_defect_max"] < 1.0e-14
    assert ba["span_kr12"]["rank_00"] == 3 and ba["span_kr12"]["rank_full"] == 6
    assert ba["span_kr12"]["conj_defect_max"] > 2.8
    assert ba["span_macro30"]["rank_00"] == 9 and ba["span_macro30"]["rank_full"] == 18
    assert ba["span_macro30"]["tr_max"] > 1.4 and ba["span_macro30"]["conj_defect_max"] > 2.8
    assert ba["span_macro30"]["n_gm_active"] == 8 and ba["span_macro30"]["off_bip_max"] < 1.0e-14

    # Block B: 3-grid SVD-polar WZ plaquette convergence & O(eps^4) vs O(eps^2) scaling
    bb = p2["block_b_wz_plaquette_and_scaling"]
    assert bb["ok"] is True
    assert bb["min_gap_torus"] > 1.70
    assert bb["max_unit_err"] < 1.0e-13
    assert bb["grid_errs"]["64"] < 5.0e-5
    assert bb["p_wz"] > 1.98
    assert bb["gauge_cov_err"] < 1.0e-12
    assert bb["strain_flat_err"] < 1.0e-13
    assert bb["b0_sym_gm_zero"] == 5
    assert 3.97 < bb["p_eps_wz"] < 4.03
    assert 1.99 < bb["p_eps_su3"] < 2.01

    # Block C: Dual-Kelvin T_Kel complex & Z_3 center
    bc = p2["block_c_tkel_gluon_and_z3"]
    assert bc["ok"] is True
    assert bc["n_sq_faces"] == 6 and bc["n_hex_faces"] == 8 and bc["n_total_faces"] == 14
    assert bc["euler_tkel"] == 0
    assert bc["max_nilp_err"] < 1.0e-14
    assert bc["rank_k_kel"] == 12 and bc["rank_color_modes"] == 96
    assert bc["z3_poly_avg"] < 1.0e-14
    assert bc["plaq_z3_err"] < 1.0e-14
    assert bc["wz_flat_poly"] == 1.0 and bc["wz_flat_sigma"] == 0.0

    # Pillar 3: NG-IV.207a/b & irreducible U_SU3_color lock
    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng207a_passed"] is True
    assert p3["ng207b_passed"] is True
    assert p3["cc_shortfall_lo"] > 37.7
    assert p3["independent_su3_fiber_required"] is True

    # Pillar 4: Quarantined L5.2.24b_EFT clause 17
    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT"
    assert p4["clause"] == 17
    assert abs(p4["a_shamir_tw6"] - 0.277740) < 1.0e-5
    assert p4["shamir_shortfall_lo"] > 86.0
    assert p4["mu_pole_shamir_gev"] > 6.0e18
    assert p4["mu_pole_cc_gev"] > 5.0e18
    assert p4["sigma_wz_flat_gev2"] == 0.0
    assert p4["encloses_as_pdg"] is True


def test_round155_tkel_dual_coboundary_and_symanzik_gluon_acoustic_cone() -> None:
    """Independent test of dual-Kelvin d1_Kel(k) d0_Kel(k) = 0 and isotropic Symanzik r_1=2 c_gluon^2 = 1."""
    from pft5._round155_gv_wilczek_zee_su3_holonomy_and_link_fiber_boundary_closure import (
        _build_gv_geometry_bu,
        _build_tkel_complex_bu,
    )

    _, edges, _ = _build_gv_geometry_bu()
    sq_faces, hex_faces, edge_lookup = _build_tkel_complex_bu(edges)
    all_faces = sq_faces + hex_faces
    assert len(sq_faces) == 6 and len(hex_faces) == 8 and len(edges) == 24

    w_sq, w_hex, s1_kel = 16.0 / 11.0, 8.0 / 11.0, 128.0 / 33.0
    wf = np.array([w_sq] * 6 + [w_hex] * 8, dtype=float)

    def _mats(kvec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d0 = np.zeros((24, 12), dtype=complex)
        for e_i, (u, v, _, delta) in enumerate(edges):
            d0[e_i, v] += np.exp(1j * float(np.dot(kvec, delta)))
            d0[e_i, u] -= 1.0
        d1 = np.zeros((14, 24), dtype=complex)
        for f_i, cyc in enumerate(all_faces):
            disp = np.zeros(3, dtype=float)
            for a, b, dv in cyc:
                ph = np.exp(1j * float(np.dot(kvec, disp)))
                if (a, b, dv) in edge_lookup:
                    d1[f_i, edge_lookup[(a, b, dv)]] += ph
                else:
                    d1[f_i, edge_lookup[(b, a, (-dv[0], -dv[1], -dv[2]))]] -= ph * np.exp(
                        1j * float(np.dot(kvec, dv))
                    )
                disp += np.array(dv, dtype=float)
        b1 = np.diag(np.sqrt(wf)) @ d1 / math.sqrt(s1_kel)
        return d0, d1, b1.conj().T @ b1

    # Nilpotency across non-zero Bloch points
    for k_pt in ([0.17, -0.29, 0.43], [math.pi / 3.0, math.pi / 5.0, -math.pi / 7.0]):
        d0, d1, _ = _mats(np.array(k_pt, dtype=float))
        assert float(np.linalg.norm(d1 @ d0)) < 1.0e-14

    # Isotropic c_gluon^2 = 1 and zeta_4 = 2/9 across [100], [110], [111]
    e1, e2 = 2.0e-2, 1.0e-2
    for uvec in ([1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]):
        u = np.array(uvec, dtype=float)
        u /= np.linalg.norm(u)
        ev1 = np.sort(np.real(np.linalg.eigvalsh(_mats(e1 * u)[2])))
        ev2 = np.sort(np.real(np.linalg.eigvalsh(_mats(e2 * u)[2])))
        c2_1 = ev1[ev1 > 1.0e-10][:2] / (e1 * e1)
        c2_2 = ev2[ev2 > 1.0e-10][:2] / (e2 * e2)
        c2_r = (4.0 * c2_2 - c2_1) / 3.0
        z4_r = (4.0 * ((1.0 - c2_2) / (e2 * e2)) - ((1.0 - c2_1) / (e1 * e1))) / 3.0
        assert np.allclose(c2_r, 1.0, atol=1.0e-6)
        assert np.allclose(z4_r, 2.0 / 9.0, atol=1.0e-3)
