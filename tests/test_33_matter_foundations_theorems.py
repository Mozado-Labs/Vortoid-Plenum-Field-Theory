"""Tests for Pillar 33: Zero-parameter analytical Foundations of Matter theorems & exploratory manuscript lint."""

from __future__ import annotations

from pathlib import Path

import sympy as sp

from pft5.manuscript_math_audit import audit_latex_self_containment_and_references
from pft5.matter_foundations_theorems import (
    prove_charge_quantization_and_triaxial_confinement,
    prove_gordon_spin_current_and_zitterbewegung,
    prove_mechanical_soliton_inertia_equivalence,
    prove_topological_pauli_exclusion_and_exchange,
)


def test_topological_pauli_exclusion_and_exchange_homotopy() -> None:
    res = prove_topological_pauli_exclusion_and_exchange()
    assert abs(res.min_constituent_separation - 2.0) < 1e-12
    assert res.min_rational_map_denominator >= 1.0 - 1e-12
    assert res.endpoint_loop_closure_error < 1e-14
    for q_val in res.q_total_across_exchange:
        assert abs(q_val - 2.0) < 1e-3
    assert res.exchange_homotopy_winding == 1
    assert res.exchange_fr_sign == -1
    assert res.single_q1_2pi_rotation_winding == 1
    assert res.single_q1_2pi_fr_sign == -1
    assert res.coaxial_q2_2pi_rotation_winding == 2
    assert res.coaxial_q2_2pi_fr_sign == 1
    assert res.antisymmetric_swap_residual == 0
    assert res.identical_state_amplitude_residual == 0
    assert res.spatial_coincidence_amplitude_residual == 0
    assert res.parallel_spin_pair_correlation_origin == 0
    q_rel, r_sep = sp.symbols("q_rel r_sep", positive=True)
    assert sp.simplify(res.parallel_spin_pair_correlation_leading_term - (q_rel * r_sep) ** 2) == 0


def test_charge_quantization_and_triaxial_confinement() -> None:
    res = prove_charge_quantization_and_triaxial_confinement()
    assert res.compact_u1_noninteger_defect_at_half > 1.9
    assert res.compact_u1_integer_defect_at_one < 1e-14
    assert res.discrete_gauss_conservation_max_abs == 0
    assert len(res.port_cycle_winding_integers) == 12
    for share in res.axis_isotropic_trace_shares:
        assert abs(share - 1.0 / 3.0) < 1e-14
    for norm_sq in res.single_axis_quadrupole_norms_sq:
        assert abs(norm_sq - 3.0 / 8.0) < 1e-13
    assert abs(res.single_axis_string_tension_dimless - 3.0 / 8.0) < 1e-13
    assert abs(res.two_axis_diquark_string_tension_dimless - 3.0 / 8.0) < 1e-13
    assert abs(res.same_axis_pair_string_tension_dimless - 1.5) < 1e-13
    assert res.meson_color_singlet_string_tension < 1e-28
    assert res.baryon_color_singlet_string_tension < 1e-28
    assert res.fractional_quark_charges_rational == (sp.Rational(2, 3), sp.Rational(-1, 3))
    assert res.proton_uud_charge == 1
    assert res.neutron_udd_charge == 0
    assert res.pion_plus_udbar_charge == 1
    assert res.proton_plus_electron_neutrality_residual == 0


def test_mechanical_soliton_inertia_equivalence() -> None:
    res = prove_mechanical_soliton_inertia_equivalence()
    ell_d, f_sol, c_op = sp.symbols("ell_d F_sol c_op", positive=True)
    e0_expected = sp.Rational(7, 8) / sp.pi**2 * f_sol**2 * ell_d
    assert sp.simplify(res.rest_baryon_energy_eb - e0_expected / 2) == 0
    assert sp.simplify(res.rest_potential_energy_ev - e0_expected / 2) == 0
    assert sp.simplify(res.rest_total_energy_e0 - e0_expected) == 0
    assert res.derrick_virial_stress_defect == 0
    assert res.boosted_energy_ratio_over_gamma_e0 == 1
    assert res.boosted_momentum_residual == 0
    assert res.low_velocity_kinetic_energy_coeff_ratio == 1
    assert sp.simplify(res.m_inertial_expr - e0_expected / c_op**2) == 0
    assert sp.simplify(res.m_grav_clock_expr - e0_expected / c_op**2) == 0
    assert res.m_inertial_over_m_grav == 1
    delta_vir = sp.Symbol("Delta_vir", real=True)
    assert sp.simplify(res.laue_anomaly_coeff_when_virial_violated - delta_vir) == 0


def test_gordon_spin_current_zitterbewegung_and_exploratory_lint() -> None:
    res = prove_gordon_spin_current_and_zitterbewegung()
    m0, c_op, hbar_eff, q_em = sp.symbols("m_0 c_op hbar_eff q_em", positive=True)
    assert res.gordon_spin_curl_residual == (0, 0, 0)
    assert res.spin_current_divergence_residual == 0
    assert res.gaussian_norm_integral == 1
    assert sp.simplify(res.magnetic_moment_z_expr - q_em * hbar_eff / (2 * m0)) == 0
    assert sp.simplify(res.belinfante_spin_z_expr - hbar_eff / 2) == 0
    assert res.mechanical_gyromagnetic_g == 2
    assert res.rest_hamiltonian_velocity_anticommutators_zero is True
    assert res.zitterbewegung_oscillator_residual_zero is True
    assert sp.simplify(res.zitterbewegung_frequency_expr - 2 * m0 * c_op**2 / hbar_eff) == 0
    assert sp.simplify(res.zitterbewegung_radius_expr - hbar_eff / (2 * m0 * c_op)) == 0
    assert sp.simplify(res.zitterbewegung_orbital_spin_expr - hbar_eff / 2) == 0

    # Lint exploratory companion working paper once created
    exp_tex = Path(__file__).resolve().parents[1] / "theory" / "exploratory_horizons.tex"
    if exp_tex.exists():
        audit = audit_latex_self_containment_and_references(exp_tex)
        assert audit.missing_refs == ()
        assert audit.missing_figures == ()
        assert audit.defined_bibitems_count >= 15
        assert audit.missing_citations == ()
        assert audit.unused_bibitems == ()
        assert audit.forbidden_external_mentions == ()
        assert audit.has_inconsistent_16pi_kappaG is False
