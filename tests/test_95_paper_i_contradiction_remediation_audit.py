"""Tests for Pillar 95: 12-item Paper I contradiction remediation audit."""

from __future__ import annotations

import sympy as sp

from pft5.paper_i_contradiction_remediation_audit import (
    prove_callan_witten_gell_mann_nishijima_and_nucleon_form_factors,
    prove_lepton_dirac_sea_fermionic_statistics_and_vacuum_enthalpy_scopes,
    prove_su2_taste_oh_nogo_ew_projector_and_universal_cover_tvor,
)


def test_su2_taste_oh_nogo_ew_projector_and_universal_cover_tvor() -> None:
    res = prove_su2_taste_oh_nogo_ew_projector_and_universal_cover_tvor()
    assert res.oh_group_order == 48
    assert res.oh_bilinear_taste_average == (0, 0, 0)
    assert res.n_taste_ew_projected == 1
    assert res.n_taste_unbroken_vector == 2
    assert res.uehling_coeff_n1 == sp.Rational(-1, 5)
    assert res.uehling_coeff_n2 == sp.Rational(-2, 5)
    assert res.c40_rat_n1 == sp.Rational(91, 120)
    assert res.c40_rat_n2 == sp.Rational(67, 120)
    assert abs(res.lamb_mhz_n1 - 1057.685) < 1e-6
    assert abs(res.lamb_mhz_n2 - 1030.556) < 1e-6
    assert res.landau_n0_degeneracy_n1 == 2
    assert res.landau_n0_degeneracy_n2 == 4
    assert res.quotient_self_loop_edges == 6
    assert res.quotient_cells_with_repeated_vertices == 12
    assert res.universal_cover_cells_with_4_distinct_vertices == 12
    assert res.universal_cover_dnabla_gauge_cov_err < 1e-14


def test_callan_witten_gell_mann_nishijima_and_nucleon_form_factors() -> None:
    res = prove_callan_witten_gell_mann_nishijima_and_nucleon_form_factors()
    assert res.isorotation_hopf_matrix_residual == sp.zeros(2, 2)
    assert res.u3_2pi_sign_on_su2 == -1
    assert res.offshell_baryon_divergence_residual == 0
    assert (res.cw_parity_C, res.cw_parity_P, res.cw_parity_T, res.cw_parity_CPT) == (1, 1, 1, 1)
    assert res.gmn_charges["p"] == 1
    assert res.gmn_charges["n"] == 0
    assert res.gmn_charges["pbar"] == -1
    assert res.gmn_charges["nbar"] == 0
    assert res.gmn_charges["pi+"] == 1
    assert res.gmn_charges["pi-"] == -1
    assert res.gmn_charges["d"] == 1
    assert res.gmn_charges["He4"] == 2
    assert res.proton_charge_integral == 1
    assert res.neutron_charge_integral == 0
    assert res.r2_isoscalar_over_elld2 == 3
    assert res.r2_isovector_sextic_over_elld2 == 1
    assert res.r2_proton_sextic_over_elld2 == 2
    assert res.r2_neutron_sextic_over_elld2 == 1


def test_lepton_dirac_sea_fermionic_statistics_and_vacuum_enthalpy_scopes() -> None:
    res = prove_lepton_dirac_sea_fermionic_statistics_and_vacuum_enthalpy_scopes()
    assert res.car_dirac_sea_bounded_below is True
    assert res.ccr_positive_norm_unbounded_below is True
    assert res.ccr_negative_norm_ghost is True
    assert res.pauli_double_occupancy_zero is True
    assert res.four_form_enthalpy_sum == 0
    assert res.vortex_circulation_enthalpy_positive is True
    assert res.tegr_tt_flux_dim_residual == 0
    assert res.qed_signature_q2_mapping_residual == 0
    assert res.muv0_skyrme_virial_residual == 0
    c_sh0, c_v0, c_shm, c_vm = sp.symbols("c_shape0 c_vol0 c_shapem c_volm", positive=True)
    assert sp.simplify(res.idler_bulk_energy_ratio_matched_gamma_over_r - (c_shm / c_vm) / (c_sh0 / c_v0)) == 0
