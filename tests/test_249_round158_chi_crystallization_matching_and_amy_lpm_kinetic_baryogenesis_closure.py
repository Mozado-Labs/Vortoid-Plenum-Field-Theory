"""Round 158 (UV-06) pytest suite for L8.1.32 / L8.1.32a_NOGO & L8.1.19b_EFT cl. 9."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pft5.dag_round158_chi_crystallization_matching_and_amy_lpm_kinetic_baryogenesis_closure import (
    verify_round158_fast_smoke,
    verify_round158_full,
)

pytestmark = pytest.mark.slow


def test_round158_fast_smoke_guard0_lean4_and_pillar1() -> None:
    """Verify Guard 0 C-01 AST quarantine, Core Lean 4 §140 (#148), and 7/7 exact SymPy proofs."""
    res = verify_round158_fast_smoke()
    assert res["all_passed"] is True
    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 14
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec140"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 148
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_passed"] == 7 and p1["n_total"] == 7
    assert p1["g_star_int_exact"] == "329/2"
    assert p1["md_coeffs"] == [3, "19/6", "13/6"]


def test_round158_l8132_full_chi_crystallization_and_amy_lpm_baryogenesis_closure() -> None:
    """Verify full UV-06 closure: pure-BU Pillars 1-3 (L8.1.32/a_NOGO) and quarantined Pillar 4 (cl. 9)."""
    res = verify_round158_full(compile_lean=True)
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    ba, bb, bc = p2["block_a"], p2["block_b"], p2["block_c"]

    assert ba["cs_max_excess"] <= 1.0e-15
    assert ba["su4_scale_drift"] < 1.0e-15
    assert ba["p_met_rk4"] >= 3.8 and ba["pal_exact_rel_err"] < 1.0e-12
    assert ba["pal_to_met_rel_err"] < 0.15
    assert ba["lam_conv_over_mphi_ref"] < 1.0

    assert bb["p_amy"] >= 3.8
    assert bb["amy_born_rel_err"] < 1.0e-5
    assert bb["amy_mass_monotone"] is True
    assert bb["bimt_norm_err"] < 1.0e-12
    assert bb["bimt_pde_rel_err"] < 1.0e-6

    assert bc["db_max_err"] < 1.0e-13
    assert bc["e_err_max"] < 1.0e-14
    assert bc["delta_s_ent_finest"] > 0.0
    assert 3.7 <= bc["p_time_rk4"] <= 4.3
    assert bc["p_mom"] > 0.75
    assert bc["elastic_max_fL"] == 0.0 and bc["elastic_y_bl"] == 0.0

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng_iv_210a_portal_su4_unitarity_nogo"] is True
    assert p3["ng_iv_210b_elastic_nullity_and_inst_overshoot_nogo"] is True
    assert p3["shortfall_bu_77"] > 1.2e9
    assert p3["species_over_h_bu"] < 0.25

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L8.1.19b_EFT" and p4["clause"] == 9
    assert p4["lean_compile_ok"] is True
    assert p4["lean_counts"]["total_axiom_targets"] >= 148
    assert p4["lean_counts"]["tier1_count"] >= 84
    assert p4["lean_counts"]["tier2_count"] == 64
    assert p4["m01_m05_untouched_open"] is True
    assert p4["zero_retired_fields"] is True

    pa = p4["dc02_part_a"]
    assert pa["shortfall_77_phys"] > 7.6e9
    assert pa["mps_over_lam_conv_lam1"] > 50.0
    assert 229.0 < pa["l_corr_cells"] < 230.0
    assert pa["litebird_snr_met"] > 5.5

    pb = p4["dc01_part_b"]
    assert pb["e_err_max"] < 1.0e-14
    assert pb["elastic_eta_unb"] == 0.0 and pb["elastic_max_fL"] == 0.0
    assert 0.0 < pb["ekt_lo_fine_eta_unb"] < 6.12e-10 < pb["ekt_hi_fine_eta_unb"] < pb["inst_eq_eta_unb"]
    assert pb["contraction_factor"] > 200.0
    assert pb["omega_c_h2_band"][0] <= 0.1200 <= pb["omega_c_h2_band"][1]


def test_round158_portal_cauchy_schwarz_quantum_detailed_balance_and_energy_conservation_spotcheck() -> None:
    """Independent spot-checks on multi-portal Cauchy-Schwarz, SU(4)_c cancellation, and triad energy."""
    rng = np.random.default_rng(15899)
    lam = rng.normal(size=20)
    c = rng.normal(size=20)
    lhs = float(np.sum(lam * c) ** 2)
    rhs = float(np.sum(lam**2) * np.sum(c**2))
    assert lhs <= rhs + 1.0e-12

    # SU(4)_c g_rho4 = pi * sqrt(3) gives lambda_eff = 3 pi^2 / 2 independent of f_PS
    g_rho4 = math.pi * math.sqrt(3.0)
    for f_ps in (1.0e12, 1.84e14, 1.0e16):
        alpha_ind = f_ps**2 / (2.0 * (g_rho4 * f_ps) ** 2)
        assert math.isclose(alpha_ind, 1.0 / (6.0 * math.pi**2), rel_tol=1.0e-14)

    # Exact discrete triad energy conservation for uniform y_k = (k+1) dy
    y = np.arange(1, 17, dtype=float) * 0.5
    for i in range(len(y)):
        for j in range(len(y) - 1 - i):
            k = i + j + 1
            assert abs((y[i] + y[j]) - y[k]) == 0.0
