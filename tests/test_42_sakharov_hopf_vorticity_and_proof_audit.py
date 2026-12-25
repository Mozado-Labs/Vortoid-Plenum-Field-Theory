"""Tests for Pillar 42: Kalb-Ramond-Hopf vorticity, 4-form FRW closure, Sakharov-Volovik positivity, SEC BVP, T_Vor UV & SO(3), R^4 Wallstrom, and 3-doc audit."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import sympy as sp

from pft5.sakharov_hopf_vorticity_and_proof_audit import (
    verify_kalb_ramond_hopf_vorticity_and_four_form_frw,
    verify_sakharov_volovik_induced_tegr_positivity,
    verify_sec_monotonic_bps_skyrme_gravitating_bvp,
    verify_voronoi_photon_uv_polycrystalline_and_wallstrom_r4,
)

pytestmark = pytest.mark.slow


def test_kalb_ramond_hopf_vorticity_and_four_form_frw() -> None:
    res = verify_kalb_ramond_hopf_vorticity_and_four_form_frw()
    assert res.div_b_hopf_residual == 0
    assert res.poisson_chi_residual == 0
    assert res.origin_transverse_flow_z == sp.Rational(8, 3)
    assert res.far_field_order2_vanishes is True
    assert res.far_field_order3_nonzero is True
    assert abs(res.biotsavart_integral_ivort - (4.0 * 3.141592653589793**2 / 3.0)) < 1e-10
    assert res.derrick_scale_exponent == 1
    assert res.frw_equilibrium_q_const is True
    assert res.frw_lambda_eff_at_q0 == 0
    assert res.frw_p_vac_at_q0 == 0
    assert res.frw_negative_dust_eliminated is True


def test_sakharov_volovik_induced_tegr_positivity() -> None:
    res = verify_sakharov_volovik_induced_tegr_positivity()
    assert res.hodge_a1_ratios == (
        sp.Rational(1, 6),
        sp.Rational(-1, 3),
        sp.Integer(-1),
        sp.Rational(-1, 3),
        sp.Rational(1, 6),
    )
    assert res.mckean_singer_supertrace == 0
    assert res.kr_ghost_tower_a1_ratio == sp.Rational(1, 6)
    assert res.c_ind_kr == sp.Rational(1, 12)
    assert res.c_ind_em == sp.Rational(-1, 3)
    assert res.c_ind_dirac == sp.Rational(1, 6)
    assert res.c_ind_total_vpft == sp.Rational(2, 3)
    assert res.c_ind_single_dirac_floor == sp.Rational(1, 6)
    assert abs(res.d_k_over_lpl_pi_cutoff - 1.4472025091165353) < 1e-10
    assert res.positivity_verified is True


def test_sec_monotonic_bps_skyrme_gravitating_bvp() -> None:
    res = verify_sec_monotonic_bps_skyrme_gravitating_bvp()
    assert res.sec_trace_identity_residual == 0
    assert res.all_branches_monotonic_subluminal_lapse is True
    assert res.bvp_3grid_max_lapse_drift < 1e-5
    assert res.quad_convergence_order_p > 1.9
    for eps_g in (0.002, 0.02, 0.05, 0.08):
        row = res.bvp_rows[eps_g]
        assert abs(row["gamma_eff"] - 1.0) < 1e-5
        assert abs(row["beta_PPN"] - 1.0) < 5e-4
        assert row["E_bind"] > 0.0
        assert 0.0 < row["N_0"] < 1.0
        assert row["N_2"] > 0.0
        assert row["K_0"] > 0.0
        assert row["lambda_min_ADM"] > 0.0


def test_voronoi_photon_uv_polycrystalline_and_wallstrom_r4() -> None:
    res = verify_voronoi_photon_uv_polycrystalline_and_wallstrom_r4()
    assert abs(res.tvor_zeta4_by_dir["100"][0] - res.tvor_zeta4_by_dir["100"][1]) < 1e-9
    assert abs(res.tvor_zeta4_by_dir["111"][0] - res.tvor_zeta4_by_dir["111"][1]) < 1e-9
    assert res.tvor_oh_sum_rule_err < 1e-6
    assert 4.9e-28 < res.tvor_lhaaso_dk_max_m < 5.1e-28
    assert 5.4e-28 < res.tvor_lhaaso_dk_so3_m < 5.6e-28
    assert res.so3_avg_ic_residual == 0
    assert res.so3_avg_s4_value == sp.Rational(3, 5)
    assert res.so3_coherent_birefringence == 0
    assert res.poly_delta_phi_rms_10tev_rad < 1e-13
    assert res.poly_rayleigh_scat_length_m > 1e28
    assert abs(res.r4_2p_m1_circulation_winding - 1.0) < 1e-6
    assert res.r4_2p_m1_core_grad_finite is True
    assert abs(res.r4_skyrm_plus_vortex_winding - 2.0) < 1e-5
    assert abs(res.r4_nonconst_spin_berry_winding - 2.0 * math.cos(0.25) ** 2) < 1e-5
    assert abs(res.r4_nonconst_spin_berry_winding - round(res.r4_nonconst_spin_berry_winding)) > 0.1
    assert res.exploratory_missing_refs == ()
    assert res.exploratory_missing_cites == ()
    trk_tex = Path(__file__).resolve().parents[1] / "theory" / "bottom_up_proof_tracker.tex"
    assert trk_tex.exists()
    assert res.tracker_missing_refs == ()
    assert res.tracker_missing_cites == ()
    assert res.tracker_all_43_tests_indexed is True
