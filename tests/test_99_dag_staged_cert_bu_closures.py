"""Tests for Pillar 99 (Milestone 58-DAG): Eight DAG-Staged Postulate-Free (`CERTIFIED_BU`)
Closures Consolidated from Rounds 3–7 Scratchpad & Surgical Frontier Deep Dives.
"""

from __future__ import annotations

import math

import pytest

from pft5.dag_staged_cert_bu_closures import (
    verify_curved_flrw_trichotomy_closure,
    verify_dual_isospectrality_symanzik_ym_and_ward,
    verify_gv_kronecker_su3_commutant,
    verify_hydro_skyrme_functional_equivalence,
    verify_knds_zeroth_law_quasilocal_mass_and_spindle_core,
    verify_kuhn_3d_4d_morse_b4_and_tadpoles,
    verify_nonlinear_electrovacuum_pp_waves,
    verify_witten_pauli_lichnerowicz_and_optical_gap,
)

pytestmark = pytest.mark.slow


def test_gv_kronecker_su3_commutant() -> None:
    res = verify_gv_kronecker_su3_commutant()
    assert res.kronecker_adj_err == 0.0
    assert res.twin_odd_su3_su2_comm_err < 1e-15
    assert abs(res.twin_sym_su3_breaking_norm - 2.0 * math.sqrt(6.0)) < 1e-12
    assert res.bipartite_3_3bar_comm_err < 1e-15
    assert res.max_su3_cubic_anomaly_512 < 1e-15
    assert abs(res.single_3_d888 + 1.0 / (2.0 * math.sqrt(3.0))) < 1e-12


def test_hydro_skyrme_functional_equivalence() -> None:
    res = verify_hydro_skyrme_functional_equivalence()
    assert res.kr_scalar_16_stress_res == 0
    assert res.four_form_w_minus1_err < 1e-13
    assert res.pauli_bohm_tripartition_res == 0
    assert res.pullback_metric_res == 0
    assert res.quartic_fluid_director_res == 0
    assert res.baryon_helicity_4vec_res == 0
    assert res.radial_e2_e4_e6_el_res == 0
    assert res.bernoulli_uniqueness_res == 0
    assert res.frozen_director_res == 0
    assert res.gamma3_euler_eos_res == 0


def test_knds_zeroth_law_quasilocal_mass_and_spindle_core() -> None:
    res = verify_knds_zeroth_law_quasilocal_mass_and_spindle_core()
    assert res.knds_zeroth_law_res == 0
    assert res.ultracold_cubic_res == 0
    assert res.sds_coalescence_and_fermat_res == 0
    assert res.kn_smarr_first_law_res == 0
    assert res.quasilocal_mass_res == 0
    assert res.spindle_union_vol_res == 0
    assert abs(res.v_hill_over_r0_cubed - math.pi * (2.0 + math.sqrt(2.0)) ** 3 / 6.0) < 1e-12


def test_nonlinear_electrovacuum_pp_waves() -> None:
    res = verify_nonlinear_electrovacuum_pp_waves()
    assert res.vsi_torsion_invariants_res == 0
    assert res.maxwell_4eq_res == 0
    assert res.tegr_16eq_stress_res == 0


def test_kuhn_3d_4d_morse_b4_and_tadpoles() -> None:
    res = verify_kuhn_3d_4d_morse_b4_and_tadpoles()
    assert res.kuhn_3d_global_morse_ok
    assert res.kuhn_4d_global_morse_ok
    assert res.stueckelberg_22_zero_modes == 12
    assert res.c_kuhn_closed_form_err < 1e-15
    assert res.c_b4_closed_form_err < 1e-15
    assert abs(res.b4_1111_z4_tt + 3.0 / 64.0) < 1e-5
    assert abs(res.scalar_4d_watson_rich - 0.15493339) < 5e-6
    assert abs(res.ghp_conf_tadpole_rich - 0.188819) < 2e-5
    assert abs(res.tt5_graviton_tadpole_rich - 2.163198) < 2e-5
    assert res.delta3_r2_r3_invariance_err < 1e-15


def test_dual_isospectrality_symanzik_ym_and_ward() -> None:
    res = verify_dual_isospectrality_symanzik_ym_and_ward()
    assert res.max_isospectral_err < 1e-13
    assert res.symanzik_gluon_c2_err < 1e-3
    assert res.symanzik_gluon_zeta4_err < 1e-4
    assert res.kelvin_rank12_plaquette_err < 1e-11
    assert res.ward_pi_n6 < res.ward_pi_n4 / 10.0
    assert res.ward_oh_isotropy_err < 1e-7


def test_witten_pauli_lichnerowicz_and_optical_gap() -> None:
    res = verify_witten_pauli_lichnerowicz_and_optical_gap()
    assert res.witten_26_isospectral_err < 1e-14
    assert res.pointwise_ray_singer_err < 1e-12
    assert res.su3_78_pauli_lich_err < 1e-13
    assert res.su3_schwinger_bochner_err < 1e-11
    assert res.min_xmr_dirac_floor > 0.60
    assert res.global_44_optical_gap_r2 > 0.69


def test_curved_flrw_trichotomy_closure() -> None:
    res = verify_curved_flrw_trichotomy_closure()
    assert res.k_plus1_s3_tegr_res == 0
    assert res.k_minus1_h3_tegr_res == 0
    assert res.k_minus1_16_el_max_err < 1e-8
