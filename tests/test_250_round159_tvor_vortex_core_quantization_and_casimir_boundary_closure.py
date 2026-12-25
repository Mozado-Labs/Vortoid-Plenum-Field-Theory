"""Round 159 (UV-07) pytest suite for L1.1.15 / L1.1.15a_NOGO & L5.2.24b_EFT cl. 20."""
from __future__ import annotations

import math

import pytest

from pft5.dag_round159_tvor_vortex_core_quantization_and_casimir_boundary_closure import (
    verify_round159_fast_smoke,
    verify_round159_full,
)

pytestmark = pytest.mark.slow


def test_round159_fast_smoke_guard0_lean4_and_pillar1() -> None:
    """Verify Guard 0 C-01 AST quarantine, Core Lean 4 §141 (#149), and 7/7 exact SymPy proofs."""
    res = verify_round159_fast_smoke()
    assert res["all_passed"] is True

    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 18
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec141"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 149
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_classical_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_passed"] == 7 and p1["n_total"] == 7
    assert math.isclose(p1["kappa_loop_r0"], math.sqrt(2.0) + 1.0, rel_tol=1.0e-14)
    assert p1["sigma_a_over_r0_harm"] > 1.13
    assert math.isclose(p1["xi_hat_max"], math.sqrt(2.0 * math.pi) / 8.0, rel_tol=1.0e-14)
    assert p1["zeta_m1"] == "-1/12"


def test_round159_l1115_full_tvor_vortex_core_quantization_and_casimir_boundary_closure() -> None:
    """Verify full UV-07 closure: pure-BU Pillars 1-3 (L1.1.15/a_NOGO) and quarantined Pillar 4 (cl. 20)."""
    res = verify_round159_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    ba, bb, bc = (
        p2["block_a_dec_and_subcell_casimir"],
        p2["block_b_kelvin_and_nyquist"],
        p2["block_c_rayleigh_plesset_bvp"],
    )
    assert ba["hodge_err"] < 1.0e-14
    assert ba["z_err_thin"] < 1.0e-14 and ba["z_err_diff"] < 1.0e-14
    assert ba["m0_concavity_excess"] > 1.0 and ba["m0_monotone_down"] is True
    assert ba["mw_abs_g1_growth_p2_to_p6"] > 700.0
    assert ba["mw_gmin_nondecreasing"] is True and ba["mw_gamma_mins"][-1] >= 2.0

    assert bb["kappa_loop_r0"] > 2.41 and bb["n_nyq"] == 1
    assert bb["uv_growth_1_to_32"] > 90.0
    assert bb["kelvin_dispersion"]["3e-03"]["rel_err"] < 2.0e-5

    assert 1.98 <= bc["p_conv_256_1024"] <= 2.02
    assert bc["grid_conv_dk_dir"]["512"]["a_mean_over_r0"] > 1.32

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng211a_passed"] is True and p3["ng211b_passed"] is True
    assert p3["boundary_sealed"] is True
    assert math.isclose(p3["a_uv_by_cimp"]["1/4"], p3["a_uv_thin_horn_2l"] / 1.5625, rel_tol=1.0e-13)
    assert math.isclose(p3["a_uv_by_cimp"]["3/4"], p3["a_uv_thin_horn_2l"] / 3.0625, rel_tol=1.0e-13)

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT" and p4["clause"] == 20
    assert p4["encloses_3_of_3_and_mw_lt_1p25s"] is True
    assert p4["solid_core_falsified"] is True
    lp = p4["solid_core_landau_poles"]
    assert lp["0"]["mu_pole_1l_gev"] < 1.0
    assert lp["1/4"]["mu_pole_1l_gev"] > 1.0e3
    assert lp["3/4"]["mu_pole_1l_gev"] > 5.0e5
    assert lp["1/4"]["pole_3l_guard"]["hit_pole_above_mz"] is True
    assert lp["3/4"]["pole_3l_guard"]["hit_pole_above_mz"] is True
    assert lp["0"]["pole_3l_guard"]["hit_pole_above_mz"] is False


def test_round159_dec_12band_impedance_invariance_and_rayleigh_plesset_bvp() -> None:
    """Spot-check DEC 12-band BZ Casimir drift, wall-prescription span, and Kelvin-wave swelling."""
    res = verify_round159_full()
    ba = res["pillar2"]["block_a_dec_and_subcell_casimir"]
    bc = res["pillar2"]["block_c_rayleigh_plesset_bvp"]

    assert ba["bz_zero_max"] < 1.0e-14
    assert ba["bz_drift_8_12"] < 1.0e-5
    assert 7.121 < ba["bz_casimir"]["12"]["e_cas_12band"] < 7.122
    assert 1.136 < ba["bz_casimir"]["12"]["w_geom"] < 1.138

    bcs = bc["bc_sensitivity_n512"]
    assert 0.64 < bcs["r0_dir"]["a_mean_over_r0"] < 0.66
    assert 0.79 < bcs["r0_neu"]["a_mean_over_r0"] < 0.81
    assert 1.05 < bcs["rin_dir"]["a_mean_over_r0"] < 1.07
    assert 1.31 < bcs["rin_neu"]["a_mean_over_r0"] < 1.34
    assert 1.32 < bcs["dk_dir"]["a_mean_over_r0"] < 1.34
    assert 1.69 < bcs["dk_neu"]["a_mean_over_r0"] < 1.72

    nkw = bc["nkw_swelling_dk_dir"]
    assert nkw["0"]["a_mean_over_r0"] < nkw["1"]["a_mean_over_r0"] < nkw["2"]["a_mean_over_r0"] < nkw["4"]["a_mean_over_r0"]
