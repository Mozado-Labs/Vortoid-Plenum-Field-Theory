"""Tests for Pillar 130: Round 40 Closure (`L6.2.22`, `NG-IV.95a/b/c`, Lean 4 §22):
Arnold (1966) + Helmholtz (1887) Single-Axiom Reduction (`VPFT-A0`), Exact N=1 Central-Charge
BPS Confinement-vs-Deconfinement Bound, & Dual-Curvature Resolution of Theorem N6.
"""
from __future__ import annotations

import pytest

from pft5.dag_round40_arnold_helmholtz_single_axiom_bps_and_curvature_closures import (
    run_round40_fast_smoke,
    verify_l6222_arnold_helmholtz_single_axiom_bps_and_curvature_closure,
)


def test_round40_fast_algebraic_and_lean4_smoke() -> None:
    """Fast (< 0.5s) unmarked smoke test for Lean 4 §22 and Grassmannian/BPS invariants."""
    res = run_round40_fast_smoke()
    assert res.passed_all_assertions is True
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    assert res.stab_dims == (7, 17, 31)
    assert res.abelian_dims == (3, 5, 7)
    assert res.b2_gr == (1, 1, 1, 1, 1)
    assert res.bare_bps_r50 == 50.0 and res.balanced_bps_r50 == 0.0


@pytest.mark.slow
def test_l6222_arnold_helmholtz_single_axiom_bps_and_curvature_closure() -> None:
    """Verify L6.2.22, NG-IV.95a/b/c, & Lean 4 §22 across all 5 analytic + numeric pillars."""
    res = verify_l6222_arnold_helmholtz_single_axiom_bps_and_curvature_closure()
    assert res.passed_all_assertions is True
    assert res.nogo_ids_closed == ("NG-IV.95",)
    assert res.lean_decl_present is True
    assert res.lean_zero_sorry is True
    # Pillar 1: Helmholtz (H1)-(H3) & NG-IV.95a
    assert res.helmholtz_closed_ok is True
    assert res.ng95a_nc_energy_zero is True and res.ng95a_nc_h1_h2_ok_h3_fail is True
    assert res.ng95a_mono_energy_zero is True and res.ng95a_mono_flux_4pi_ok is True
    assert res.graded_bos_ferm_moment_ok is True
    # Pillar 2: Diff->SDiff (NG-IV.95b) & Marsden-Weinstein Free<->KKS equivalence
    assert res.ng95b_diff_curl_identity_zero is True and res.sdiff_witness_nonzero is True
    assert res.init_gauss_err < 1e-15
    assert 3.95 < res.p_mw_rk4 < 4.05
    assert res.free_gauss_err < 1e-12 and res.kks_gauss_err < 1e-12 and res.kks_unit_err < 1e-12
    assert res.mw_recon_err < 1e-11 and res.raw_frame_diff > 0.2 and res.trace_obs_err < 1e-12
    # Pillar 3: Identical-spin bipartition, NG-IV.95c stabilizer shattering, & b_2 = 1
    assert res.odd_zero_solutions is True and res.even_exact_bipartite is True
    assert res.ieff_sq_err < 1e-15
    assert res.stab_dims == (7, 17, 31) and res.abelian_dims == (3, 5, 7)
    assert res.b2_gr == (1, 1, 1, 1, 1) and res.betti_sum_ok is True
    # Pillar 4: N=1 Central-charge SUSY algebra & BPS confinement-vs-deconfinement
    assert res.pauli_fierz_zero is True and res.bos_susy_zero is True
    assert res.max_qq_err < 1e-14 and res.max_susy_alg_err < 1e-12
    assert abs(res.e_min_z0) < 1e-14
    assert abs(res.e_min_z1_r50 - 50.0) < 1e-12 and abs(res.e_min_z2_r50 - 100.0) < 1e-12
    assert res.bps_bound_violations == 0
    assert res.bps_balanced_r1e6 == 0.0 and abs(res.bps_imbalanced_dn2_r50 - 100.0) < 1e-12
    # Pillar 5: Dual curvature (O'Neill Gr >= 0 vs. 9D su(2)^3 Eisenhart & JM < 0)
    assert res.max_pp_leak < 1e-15 and res.max_oneill_ident_err < 1e-14
    assert res.min_gr_ksec >= -1e-15 and res.max_gr_ksec > 0.1
    assert res.gr_geodesic_max_dist_ratio <= 1.0 + 1e-11
    assert res.sav2_det_ok is True and res.sav2_jm_pos_ok is True
    assert res.eis_9d_neg_ok is True and res.jm_9d_neg_ok is True
    assert res.min_9d_eis_ksec < -0.5 and res.min_9d_jm_ksec < -1.0
    assert res.lyap_hoppe > 0.1 and res.sv_9d_dE < 1e-3
