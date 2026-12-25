"""Pillar 79 (Milestone 37): Pytest suite for helical-enstrophy k_* shell lock,
Alexander-McTague BCC vs. quasicrystal/stripe triad dominance, convergent 3D
conserved Swift-Hohenberg freezing (24^3 vs. 32^3), & L1.1.9 scorecard.
"""

from __future__ import annotations

from pft5.spontaneous_continuum_to_crystal_nucleation import (
    verify_3d_swift_hohenberg_continuum_to_bcc_freezing,
    verify_alexander_mctague_bcc_vs_quasicrystal_selection,
    verify_crystal_nucleation_and_l119_scorecard,
    verify_helical_beltrami_shell_wavelength_selection,
)


def test_helical_beltrami_shell_wavelength_selection() -> None:
    res = verify_helical_beltrami_shell_wavelength_selection()
    assert res.sympy_kstar_min_residual == 0
    assert res.sympy_kstar_curvature_positive is True
    assert res.sympy_bcc_reciprocity_residual == 0
    assert 0.70 < res.dk_over_lpl_window[0] < res.dk_over_lpl_window[1] < 1.30
    assert 1.50 < res.kstar_lpl_window[0] < res.kstar_lpl_window[1] < 3.20


def test_alexander_mctague_bcc_vs_quasicrystal_selection() -> None:
    res = verify_alexander_mctague_bcc_vs_quasicrystal_selection()
    assert res.sympy_bcc_c3_exact_residual == 0
    assert res.winner_shell == "3D_BCC_Kelvin"
    assert res.shell_triad_counts["3D_BCC_Kelvin"] == 8
    assert res.shell_triad_counts["Ico30_Edges"] == 20
    assert res.shell_triad_counts["3D_SC"] == 0
    assert res.shell_triad_counts["3D_FCC"] == 0
    assert abs(res.sympy_bcc_over_hex_ratio - 2.0 ** 0.5) < 1.0e-12
    assert abs(res.sympy_bcc_over_ico30_ratio - (10.0 ** 0.5) / 2.0) < 1.0e-12
    assert res.stage2_zeroslip_toroidal_mismatches == 0
    assert res.stage2_zeroslip_poloidal_mismatches == 0


def test_3d_swift_hohenberg_continuum_to_bcc_freezing() -> None:
    res = verify_3d_swift_hohenberg_continuum_to_bcc_freezing()
    assert res.lyapunov_monotone_coarse is True
    assert res.lyapunov_monotone_fine is True
    assert res.f_final_fine < res.f_initial
    assert res.mesh_convergence_rel_diff < 1.0e-8
    assert res.bcc_bragg_fraction_coarse > 0.98
    assert res.bcc_bragg_fraction_fine > 0.98
    assert res.k_rel_err_fine < 5.0e-3
    assert res.wavelength_polydispersity_fine < 0.03


def test_crystal_nucleation_and_l119_scorecard() -> None:
    res = verify_crystal_nucleation_and_l119_scorecard()
    assert res.architecture_totals == (1, 2, 2, 2, 5, 6)
    assert res.n5_gates_passed_or_bounded == 5
    assert res.n5_gate_statuses[-1].startswith("OPEN_FRONTIER")
