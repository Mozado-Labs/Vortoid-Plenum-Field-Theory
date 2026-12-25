"""Tests for Pillar 58: 1-Loop CPS Velocity Splitting, 2- vs. 4-Supercharge
SUSY Dichotomy, and Cutoff-Free Discrete Sakharov Gravity on T_Vor.
"""

from __future__ import annotations

import math

import pytest
import sympy as sp

from pft5.tvor_1loop_cps_and_discrete_sakharov import (
    verify_1loop_cps_velocity_splitting_and_symanzik_nogo,
    verify_2_vs_4_supercharge_cps_dichotomy,
    verify_cutoff_free_discrete_sakharov_and_aether_cancellation,
    verify_tvor_52band_hodge_trisection_and_group_velocity,
)


@pytest.mark.slow
def test_tvor_52band_hodge_trisection_and_group_velocity() -> None:
    res = verify_tvor_52band_hodge_trisection_and_group_velocity()
    assert res.tvor_cochain_counts == (2, 14, 24, 12)
    assert res.max_trisection_err < 1e-13
    assert res.octant_vs_full_bz_err < 1e-11
    assert res.acoustic_c_em_min_err < 1e-5
    assert 0.75 < res.vg2_deficit_c0_by_nk[10] < 0.88
    assert 0.75 < res.vg2_deficit_em_by_nk[10] < 0.88
    assert 0.75 < res.vg2_deficit_c3_by_nk[10] < 0.88


@pytest.mark.slow
def test_1loop_cps_velocity_splitting_and_symanzik_nogo() -> None:
    res = verify_1loop_cps_velocity_splitting_and_symanzik_nogo()
    assert res.symbolic_continuum_lorentz_residual == 0
    assert 6.0e-4 < res.delta_c_c0_em_by_nk[10] < 1.1e-3
    assert 2.5e-4 < res.delta_c_c3_em_by_nk[10] < 5.5e-4
    assert 3.5e-4 < res.delta_c_matched_em_by_nk[10] < 7.0e-4
    assert 0.40 < res.symanzik_reduction_ratio < 0.65


def test_2_vs_4_supercharge_cps_dichotomy() -> None:
    res = verify_2_vs_4_supercharge_cps_dichotomy()
    assert res.symbolic_2susy_q_sq_err == 0
    assert res.symbolic_2susy_ham_match_err == sp.zeros(4)
    assert res.symbolic_2susy_intermultiplet_splitting != 0
    assert res.symbolic_4susy_bps_determinant_residual == 0
    sym_map = {s.name: s for s in res.symbolic_lattice_leibniz_obstruction.free_symbols}
    assert abs(float(res.symbolic_lattice_leibniz_obstruction.subs({sym_map["p_1"]: math.pi / 3, sym_map["p_2"]: math.pi / 4, sym_map["d_K"]: 1}))) > 0.5
    assert res.soft_broken_4susy_cps_bound < 1.0e-30 < res.experimental_cps_limit


@pytest.mark.slow
def test_cutoff_free_discrete_sakharov_and_aether_cancellation() -> None:
    res = verify_cutoff_free_discrete_sakharov_and_aether_cancellation()
    assert abs(res.effective_cutoff_c3_times_dk - math.pi) / math.pi < 0.03
    lo_dk, hi_dk = res.sakharov_dk_grade_n12_window
    assert lo_dk < res.hydrodynamic_pure3d_dk_over_lpl < res.hydrodynamic_horn_dk_over_lpl < res.sakharov_dk_uniform_c3_over_lpl < hi_dk
    assert 1.3 < res.sakharov_matched_dirac_n12_for_pure3d < 2.2
    assert res.unpaired_bosonic_shear_d2evac_min > 0.1
    assert res.susy_curved_evac_max_across_shears < 1e-12
    assert res.susy_curved_d2evac_max < 1e-8
