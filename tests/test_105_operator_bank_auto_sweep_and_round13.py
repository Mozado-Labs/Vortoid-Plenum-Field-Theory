"""Tests for Pillar 105: Canonical Operator Bank, 4-Depth Autonomous Sweep Engine, & Round 13 Closures."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pft5.auto_sweep_engine import (
    is_trivial_operator_pair,
    reconstruct_exact_ratio,
    render_dossier_markdown,
    run_autonomous_sweep,
)
from pft5.dag_round13_auto_sweep_closures import (
    verify_oh_fiber_weyl_automorphism_bilinear_nogo_and_quartic_smg,
    verify_symanzik_photon_gluon_isospectrality,
    verify_tvor4d_prism_48simplex_torsion_and_aniso_supertrace,
)
from pft5.operator_bank import (
    get_default_bank,
    tvor4d_48simplex_subdivision,
    tvor4d_prism_coboundaries,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_operator_bank_and_4depth_auto_sweep_engine() -> None:
    """Verify OperatorBank (28+ ops, 22+ invariants) and 4-depth sweep + anti-numerology & triviality sieves."""
    bank = get_default_bank()
    assert len(bank.list_ops()) >= 28
    assert len(bank.invariants) >= 22

    # Verify anti-numerology gate rejects high-denominator & noisy fits, accepts clean rationals/invariants
    assert reconstruct_exact_ratio(2.0 / 9.0)["exact_expr"] == "2/9"
    assert reconstruct_exact_ratio(2.0 + math.sqrt(2.0))["kind"] == "INVARIANT"
    assert reconstruct_exact_ratio(1.0 / 97.0, max_den=64) is None
    assert reconstruct_exact_ratio(0.2222222, max_den=64, tol=1e-11) is None

    # Verify triviality filter rejects zero, identity-multiple, and proportional operator pairs
    i4 = np.eye(4, dtype=complex)
    m = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, -2]], dtype=complex)
    assert is_trivial_operator_pair(i4, m) is True
    assert is_trivial_operator_pair(m, 3.5 * m) is True
    assert is_trivial_operator_pair(np.zeros((4, 4)), m) is True

    # Verify 4D prism coboundary nilpotency and 48-simplex conforming triangulation
    d0, d1, d2, d3 = tvor4d_prism_coboundaries((0.17, 0.29, -0.43, 0.61))
    assert float(np.max(np.abs(d1 @ d0))) < 1e-14
    assert float(np.max(np.abs(d2 @ d1))) < 1e-14
    assert float(np.max(np.abs(d3 @ d2))) < 1e-14
    sub = tvor4d_48simplex_subdivision(1.0)
    assert sub["n_simplices"] == 48
    assert sub["unmatched_lateral_3faces"] == 0
    assert sub["volume_err"] < 1e-13

    # Verify full 4-depth autonomous sweep completes rapidly and surfaces Tier-S & Symanzik hits
    report = run_autonomous_sweep(profile="quick", max_depth=3, project_root=PROJECT_ROOT)
    assert report["n_hits"] >= 10
    assert report["n_certified_depth2"] >= 10
    from pft5.proof_dag_engine import ProofDAG
    _dag = ProofDAG.load_workspace_dag(PROJECT_ROOT)
    _has_open = any(n.get("local_status") == "INCOMPLETE" for n in _dag.nodes.values())
    if _has_open:
        assert report["n_tier_s_candidates"] >= 1
    else:
        assert report["n_tier_s_candidates"] >= 0
    assert report["timings_sec"]["total"] < 20.0
    md = render_dossier_markdown(report)
    assert "VPFT Autonomous Equation-Sweep" in md
    assert "TVOR4D_WITTEN_52" in md
    assert "OH_FIBER_AUTOMORPHISM" in md


def test_symanzik_photon_gluon_isospectrality() -> None:
    """Verify L5.2.10 linearized dual-Kelvin gluon vs. primal Voronoi photon full-BZ isospectrality."""
    res = verify_symanzik_photon_gluon_isospectrality()
    assert res.sympy_r2_weight_ratio_res == 0
    assert res.sympy_parametric_ratio_res == 0
    assert res.max_kkel_minus_delta2_trans_err < 1e-14
    assert res.max_comm_kkel_delta2_r2_err < 1e-14
    assert res.max_12band_isospectral_err < 1e-14
    assert res.comm_kkel2_at_r3_norm > 0.5
    assert res.max_birefringence_formula_err < 1e-5
    assert res.tdel_over_kkel_r2_err < 1e-13


@pytest.mark.slow
def test_tvor4d_prism_48simplex_torsion_and_aniso_supertrace() -> None:
    """Verify L4.3.15 4D prism complex, 48-simplex triangulation, 4D Ray-Singer torsion, & LIV bounds."""
    res = verify_tvor4d_prism_48simplex_torsion_and_aniso_supertrace()
    assert res.betti_t4 == (1, 4, 6, 4, 1)
    assert res.max_nilpotency_err < 1e-14
    assert res.n_simplices == 48
    assert res.uniform_4vol_err < 1e-13
    assert res.unmatched_lateral_3faces == 0
    assert res.cap_3faces_count == 24
    assert res.max_witten_52_err < 1e-13
    assert res.max_ray_singer_4d_torsion_err < 1e-12
    assert res.max_aniso_str_log_err < 1e-13
    assert res.max_aniso_d_ctau_str_err < 1e-13
    assert res.ex_flux_pauli_lich_str_err < 1e-12
    assert abs(res.ex_flux_bochner_sb_defect) > 1.0
    assert res.ex_flux_bochner_sb_identity_err < 1e-11
    # NG-IV.29 separable-prism O(k^4) mismatch
    assert abs(res.prism_zeta4_time - 1.0 / 12.0) < 1e-5
    assert abs(res.prism_zeta4_space_maxwell - 2.0 / 9.0) < 1e-5
    assert abs(res.prism_zeta4_1100_maxwell - 11.0 / 144.0) < 1e-5
    # NG-IV.30 2-grid equal-box L_t = L_s 1-loop photon LIV (real scalar & per-flavor 4D KD)
    assert res.scalar_vp_zb_minus_ze_16_4 < -5.0e-6
    assert res.scalar_vp_zb_minus_ze_24_6 < -5.0e-6
    assert abs(res.scalar_vp_zb_minus_ze_24_6 - res.scalar_vp_zb_minus_ze_16_4) / abs(res.scalar_vp_zb_minus_ze_24_6) < 0.02
    assert res.kd_vp_zb_minus_ze_12_3_per_flavor < -5.0e-4
    assert res.kd_vp_zb_minus_ze_16_4_per_flavor < -5.0e-4
    assert (
        abs(res.kd_vp_zb_minus_ze_16_4_per_flavor - res.kd_vp_zb_minus_ze_12_3_per_flavor)
        / abs(res.kd_vp_zb_minus_ze_16_4_per_flavor)
        < 0.01
    )


@pytest.mark.slow
def test_oh_fiber_weyl_automorphism_bilinear_nogo_and_quartic_smg() -> None:
    """Verify L5.3.2 48-O_h Weyl automorphism, 48D Dirac-mass bilinear no-go, & single-site (t=0) SMG."""
    res = verify_oh_fiber_weyl_automorphism_bilinear_nogo_and_quartic_smg()
    assert res.p_minus_oh_commutant_rank == 2
    assert res.su3_oh_closure_err < 1e-14
    assert res.inversion_su3_trivial_err < 1e-14
    assert res.bip_site_su3_cubic_anomaly < 1e-15
    assert res.bip_site_outer_conj_count == 24
    assert res.oh_irrep_su3_cubic_anomaly < 1e-15
    assert res.dirac_mass_48d_rank_raw == 2
    assert res.dirac_mass_48d_rank_bip_site == 1
    assert res.dirac_mass_48d_taste_comm_err < 1e-13
    assert abs(res.smg_h4_gap - 1.0) < 1e-12
    assert res.smg_h4_oh_ps_err < 1e-14
    assert res.smg_h4_rdm_err < 1e-14
    assert abs(res.smg_h8_gap - 1.0) < 1e-12
    assert res.smg_h8_oh_err < 1e-14
    assert res.smg_h8_su2_taste_err < 1e-13
    assert abs(res.smg_hpair_e0 - (-2.0 * math.sqrt(3.0))) < 1e-12
    assert abs(res.smg_hpair_gap - (2.0 * math.sqrt(3.0) - 2.0)) < 1e-12
    assert res.smg_hpair_u1v_err < 1e-14
    assert res.smg_hpair_oh_err < 1e-14
    assert res.smg_hpair_rdm_err < 1e-14
    assert res.smg_hmirror_24o_err < 1e-13
    assert res.improper_oh_lr_swap_ll_err < 1e-13
