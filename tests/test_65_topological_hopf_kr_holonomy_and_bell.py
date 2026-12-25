"""Pillar 65 (Milestone 23): Pytest verification suite for Topological Hopf / Kalb-Ramond
Holonomy, Asymptotic 12D (6Q) Configuration-Space Entanglement, and Bell/CHSH Nonlocality.
"""

from __future__ import annotations

import math
import pytest

from pft5.topological_hopf_kr_holonomy_and_bell import (
    verify_asymptotic_12d_product_moduli_and_bohm_spin_torque,
    verify_gauss_whitehead_linking_and_nonradiating_kr_holonomy,
    verify_local_classical_factorization_nogo_and_tsirelson_nosignaling,
    verify_two_soliton_born_singlet_relaxation_and_bell_scorecard,
)


def test_local_classical_factorization_nogo_and_tsirelson_nosignaling() -> None:
    res = verify_local_classical_factorization_nogo_and_tsirelson_nosignaling()
    assert res.deterministic_vertices_max_chsh == 2.0
    assert res.symbolic_chsh_bound_verified is True
    assert abs(res.classical_s2_dipole_corr_ratio - 1.0 / 3.0) < 1e-15
    assert abs(res.classical_s2_dipole_chsh - 2.0 * math.sqrt(2.0) / 3.0) < 1e-12
    assert abs(res.classical_s2_sign_chsh_planar - 2.0) < 1e-14
    assert res.classical_s2_sign_quad_err < 1e-2
    assert res.classical_s2_sign_mc_max_chsh <= 2.0 + 1e-12
    assert res.symbolic_cirelson_identity_residual_zero == 0
    assert abs(res.quantum_singlet_chsh - 2.0 * math.sqrt(2.0)) < 1e-12
    assert res.symbolic_unitary_nosignaling_err_zero == 0
    assert res.symbolic_kraus_nosignaling_err_zero == 0
    assert res.numeric_nosignaling_max_err < 1e-14


@pytest.mark.slow
def test_gauss_whitehead_linking_and_nonradiating_kr_holonomy() -> None:
    res = verify_gauss_whitehead_linking_and_nonradiating_kr_holonomy()
    assert res.symbolic_kr_gauge_invariance_zero == 0
    assert res.symbolic_kr_exterior_stress_zero == 0
    assert abs(res.half_quantum_holonomy_linked + 1.0) < 1e-15
    assert abs(res.half_quantum_holonomy_unlinked - 1.0) < 1e-15
    assert res.unlinked_max_lk_abs < 1e-12
    assert abs(res.standard_hopf_link_lk - 1.0) < 1e-10
    assert res.stretched_max_lk_err < 1e-8
    assert abs(abs(res.hopf_preimage_lk) - 1.0) < 1e-10
    assert res.hopf_preimage_unit_norm_err < 1e-14
    assert -3.05 < res.dipole_loglog_slope < -2.95


@pytest.mark.slow
def test_asymptotic_12d_product_moduli_and_bohm_spin_torque() -> None:
    res = verify_asymptotic_12d_product_moduli_and_bohm_spin_torque()
    assert res.z2_double_cover_invariance_err < 1e-14
    assert res.exchange_invariance_err < 1e-14
    assert all(r == 12 for r in res.metric_ranks)
    assert all(ev > 0.0 for ev in res.min_metric_eigenvalues)
    assert res.cross_coupling_ratios[-1] < 5e-3
    assert res.cross_decay_loglog_slope < -2.2
    assert res.symbolic_fr_spin_sign_verified is True
    assert res.symbolic_exchange_antisym_verified is True
    assert res.symbolic_s3_casimir_value == 6
    assert res.symbolic_singlet_density_match_zero == 0
    assert res.symbolic_product_bohm_mixed_torque_zero == 0
    assert abs(res.singlet_bohm_mixed_torque_r0) > 0.1
    assert abs(res.sg_singlet_chsh - 2.0 * math.sqrt(2.0)) < 1e-3
    assert res.bohm_trajectory_chsh > 2.75
    assert res.sg_marginal_nosignaling_max_err < 1e-13


@pytest.mark.slow
def test_two_soliton_born_singlet_relaxation_and_bell_scorecard() -> None:
    res = verify_two_soliton_born_singlet_relaxation_and_bell_scorecard()
    assert res.spectral_gap_eps0 < 1e-12
    assert res.spectral_gap_eps008 > 0.0
    assert max(res.chsh_trapped_eps0_history) < 1e-12
    assert res.chsh_ergodic_eps008_history[0] < 1e-12
    assert res.chsh_ergodic_eps008_history[-1] > 2.80
    assert all(
        res.kl_ergodic_eps008_history[i + 1] < res.kl_ergodic_eps008_history[i]
        for i in range(len(res.kl_ergodic_eps008_history) - 1)
    )
    assert res.kl_ergodic_eps008_history[-1] < 1e-4
    assert res.mass_conservation_max_err < 1e-12
    assert res.tsirelson_extrapolation_err < 1e-5
    assert res.valentini_eq_marginal_shift < 1e-14
    assert res.valentini_noneq_marginal_shift > 0.10
    assert res.model_kinematic_scores["M4_Born_12D_KR_Hopf_Holonomy_Singlet"] == 5
    assert res.model_kinematic_scores["M3_NonEq_Subquantum_Pilot"] == 4
    assert res.model_kinematic_scores["M1_Classical_Local_3D_Euler"] == 3
    assert res.model_kinematic_scores["M2_Energetic_Flux_Tube"] == 2
    assert res.model_total_audit_scores["M4_Born_12D_KR_Hopf_Holonomy_Singlet"] == 5
    assert res.audit_gate_total == 6
    assert len(res.open_tier3_obligations) == 2
