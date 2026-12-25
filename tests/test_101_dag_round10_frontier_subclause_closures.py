"""Pillar 101 (Milestone 60-DAG): Pytest verification of Round 10 DAG-staged CERTIFIED_BU closures."""

from __future__ import annotations

import pytest

from pft5.dag_round10_frontier_subclause_closures import (
    verify_alexander_mctague_bcc_kelvin_nucleation_selection,
    verify_bipartite_strong_cp_zero_and_anomaly_kappa_cw_lock,
    verify_relativistic_radial_pulsation_and_volkov_pp_wave_closure,
    verify_standing_vortex_4form_nec_reconciliation,
)

pytestmark = pytest.mark.slow


def test_standing_vortex_4form_nec_reconciliation() -> None:
    res = verify_standing_vortex_4form_nec_reconciliation()
    assert res.hilbert_variation_res == 0
    assert res.kelvin_q43_nec_res == 0
    assert res.curved_tetrad_16_err < 1e-13
    assert res.comoving_stretch_nogo_res == 0
    assert res.q23_cubic_kbulk_res == 0
    assert res.q23_cubic_unique_positive_ok is True
    assert res.q23_max_lambda_eff_err < 1e-13
    assert res.q23_max_kbulk_err < 1e-13


def test_alexander_mctague_bcc_kelvin_nucleation_selection() -> None:
    res = verify_alexander_mctague_bcc_kelvin_nucleation_selection()
    assert res.bcc_triad_count == 8
    assert res.sc_triad_count == 0
    assert res.fcc_triad_count == 0
    assert res.bcc_figure_of_merit_exact is True
    assert res.bcc_over_hex_ratio_exact is True
    assert res.landau_5lattice_table_exact is True


def test_bipartite_strong_cp_zero_and_anomaly_kappa_cw_lock() -> None:
    res = verify_bipartite_strong_cp_zero_and_anomaly_kappa_cw_lock()
    assert res.bipartite_max_cp_phase < 1e-14
    assert res.unpaired_max_cp_phase > 0.5
    assert res.anomaly_unique_solution_ok is True
    assert res.proton_electron_charge_lock_ok is True
    assert res.kappa_cw_half_exact is True


def test_relativistic_radial_pulsation_and_volkov_pp_wave_closure() -> None:
    res = verify_relativistic_radial_pulsation_and_volkov_pp_wave_closure()
    assert res.pp_dirac_spin_conn_4x4_res == 0
    assert res.pp_euler_heisenberg_invariants_res == 0
    assert res.pp_tem_nilpotent_res == 0
    assert res.radial_kinetic_sturm_liouville_res == 0
    assert res.stereographic_breathing_inertia_res == 0
    assert res.flat_omega0_sq > 0.04
    assert res.gravitating_eps005_omega0_sq > 0.02
    assert abs(res.gravitating_eps008_omega0_sq - 0.05310) < 5e-4
    assert res.gravitating_eps008_omega0_sq > 0.04
