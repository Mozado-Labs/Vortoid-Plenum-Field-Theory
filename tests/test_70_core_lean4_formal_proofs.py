"""Tests for Pillar 70 (Milestone 28 + Milestone 42 Extension): Zero-Download
Core Lean 4 Formal Proofs covering T_Vor = (2, 14, 24, 12), D3Q15/T_Kel dual
isotropy, unsigned 4-cycle -i sigma_y swap, universal coprime (L+1, L) laws,
Fine/GHZ nonlocality, (4_x, 4_y, 4_z) 8-8-8 port graph & A_4/S_4/Koide-Fierz,
Alexander-McTague BCC triads & 24/24 bevel lock, native 6-field STr(1)=0 &
Route I G partition, and 4D D_4 site-OS / Minkowski & multi-Q / Hill jets.
"""

from __future__ import annotations

import pytest

from pft5.core_lean4_formal_proofs import (
    verify_lean4_alexander_mctague_bcc_and_bevel_lock,
    verify_lean4_bell_fine_ghz_and_dag_scorecard,
    verify_lean4_coprime_cycle_and_mass_gap,
    verify_lean4_d4_site_os_and_multi_q_hill_jets,
    verify_lean4_monomial_and_unsigned_swap,
    verify_lean4_native_6field_str_and_sakharov_partition,
    verify_lean4_port_graph_a4_s4_and_koide_fierz,
    verify_lean4_tvor_chain_and_dual_isotropy,
)


def test_lean4_tvor_chain_and_dual_isotropy() -> None:
    res = verify_lean4_tvor_chain_and_dual_isotropy()
    assert res.lean_file_exists is True
    assert res.lean_zero_sorry_in_source is True
    assert res.decl_present is True
    assert res.tvor_counts == (2, 14, 24, 12)
    assert res.tvor_euler_characteristic == 0
    assert res.d1_d2_max_abs == 0
    assert res.d2_d3_max_abs == 0
    assert res.orientable_face_abs_sum_min_max == (2, 2)
    assert res.boundary_ranks == (1, 10, 11)
    assert res.t3_betti_numbers == (1, 3, 3, 1)
    assert res.d3q15_weight_sum == 36
    assert abs(res.d3q15_rank4_ratio_xxxx_over_xxyy - 3.0) < 1e-14
    assert abs(res.hex8_rank4_ratio_xxxx_over_xxyy - 1.0) < 1e-14
    assert res.ym_kel_weighted_diag == 96
    assert res.ym_kel_unweighted_diag == 80


def test_lean4_monomial_and_unsigned_swap() -> None:
    res = verify_lean4_monomial_and_unsigned_swap()
    assert res.decl_present is True
    assert res.unsigned_swap_is_binary_01 is True
    assert res.unsigned_swap_order4_identity_err < 1e-15
    assert res.unsigned_swap_zb_minus_isigma_y_err < 1e-15
    assert res.unsigned_swap_order2_minus_identity_err < 1e-15
    assert res.signed_4cycle_order4_neg_err < 1e-15
    assert res.signed_4cycle_order8_id_err < 1e-15
    assert res.sympy_symbolic_proj_residual_zero == 0


def test_lean4_coprime_cycle_and_mass_gap() -> None:
    res = verify_lean4_coprime_cycle_and_mass_gap()
    assert res.decl_present is True
    assert res.gcd_checked_range == (2, 50)
    assert res.gcd_all_one is True
    assert res.joint_period_exact_count == 11 * 301
    assert res.equal_l_never_sync_verified is True
    assert res.ncell_compression_max_err < 1e-14
    assert res.calibrated_n_cell_star > 3.8e11
    assert res.calibrated_m0_over_delta_e_fast < 2e-12


@pytest.mark.slow
def test_lean4_bell_fine_ghz_and_dag_scorecard() -> None:
    res = verify_lean4_bell_fine_ghz_and_dag_scorecard()
    assert res.lean_compile_returncode == 0
    assert res.lean_compile_seconds < 180.0
    assert "4.28.0" in res.lean_version
    assert res.zero_sorry_ax is True
    assert res.zero_classical_choice is True
    assert len(res.verified_theorems) == 10
    assert res.axiom_audit["tvor_boundary_squared_zero"] == ()
    assert res.axiom_audit["d3q15_and_ym_dual_isotropy"] == ()
    assert res.axiom_audit["fine_chsh_lhv_bound"] == ()
    assert res.axiom_audit["monomial_cycle_and_unsigned_swap"] == ("propext",)
    assert res.axiom_audit["alexander_mctague_bcc_and_bevel_lock"] == ("propext",)
    assert res.axiom_audit["native_6field_str_and_sakharov_partition"] == ("propext",)
    assert set(res.axiom_audit["vpft_all_formal_gates_certified"]).issubset({"propext", "Quot.sound"})
    assert res.fine_chsh_max_lhv == 2
    assert res.ghz3_mermin_quantum == 4.0
    assert res.ghz3_mermin_lhv == 2
    assert res.ghz3_forbidden_xxx_plus_weight == 0
    assert res.ghz3_all_subset_nosignaling_exact is True
    assert res.ghz4_mabk_lhv_polytope_max == 8
    assert res.scorecard_totals == (1, 2, 3, 4, 6)
    assert res.scorecard_matrix[-1] == (True, True, True, True, True, True)


@pytest.mark.slow
def test_lean4_port_graph_a4_s4_and_koide_fierz() -> None:
    res = verify_lean4_port_graph_a4_s4_and_koide_fierz()
    assert res.decl_present is True
    assert set(res.kernel_axioms).issubset({"propext", "Quot.sound"})
    assert res.tvor_sublattice_counts == (4, 4, 4)
    assert res.intra_sublattice_ports == 0
    assert res.offdiag_inter_sublattice_ports == (8, 8, 8)
    assert abs(res.port_laplacian_evals[0]) < 1e-12
    assert abs(res.port_laplacian_evals[1] - 24.0) < 1e-12
    assert abs(res.port_laplacian_evals[2] - 24.0) < 1e-12
    assert res.a4_order == 12
    assert res.s4_order == 24
    assert res.sympy_hurwitz_fierz_ratio_err == 0
    assert res.sympy_koide_frob_poly_err == 0


@pytest.mark.slow
def test_lean4_alexander_mctague_bcc_and_bevel_lock() -> None:
    res = verify_lean4_alexander_mctague_bcc_and_bevel_lock()
    assert res.decl_present is True
    assert set(res.kernel_axioms).issubset({"propext", "Quot.sound"})
    assert res.unordered_triads_by_shell == {
        "3D_BCC_Kelvin": 8,
        "2D_HexRods": 2,
        "3D_FCC": 0,
        "3D_SC": 0,
        "Ico12_Vertices": 0,
        "Ico30_Edges": 20,
    }
    assert res.bcc_ordered_triads == 48
    assert abs(res.bcc_over_hex_c3_sq_ratio - 2.0) < 1e-14
    assert abs(res.bcc_over_ico30_c3_sq_ratio - 2.5) < 1e-14
    assert res.parallel_slip_sq == 4
    assert res.toroidal_mismatches == 0
    assert res.poloidal_mismatches == 0


@pytest.mark.slow
def test_lean4_native_6field_str_and_sakharov_partition() -> None:
    res = verify_lean4_native_6field_str_and_sakharov_partition()
    assert res.decl_present is True
    assert set(res.kernel_axioms).issubset({"propext", "Quot.sound"})
    assert res.n_boson_6field == 8
    assert res.str1_bare_dirac == 4
    assert res.str1_native_8v8 == 0
    assert res.str1_ext_24v24 == 0
    assert res.tvor_even_odd_cochains == (26, 26)
    assert res.tvor_betti_sum == 8
    assert res.sakharov_12_c_ind_8v8_4d == (4, 8)
    assert res.sympy_route1_non_double_counted_err == 0


@pytest.mark.slow
def test_lean4_d4_site_os_and_multi_q_hill_jets() -> None:
    res = verify_lean4_d4_site_os_and_multi_q_hill_jets()
    assert res.decl_present is True
    assert set(res.kernel_axioms).issubset({"propext", "Quot.sound"})
    assert res.d4_root_count == 24
    assert res.site_x0_preserved_count == 24
    assert res.diag_1111_preserved_count == 24
    assert res.link_reflected_off_lattice_count == 24
    assert res.mink_rank2_max_err < 1e-14
    assert res.mink_rank4_t0000_t1111 == (-12.0, 12.0)
    assert abs(res.mink_rank4_defect - 24.0) < 1e-14
    assert res.sympy_kr_jet_zero == 0
    assert res.sympy_hill_poly_zero == 0


@pytest.mark.slow
def test_lean4_full_corpus_tier_and_axiom_audit() -> None:
    from pft5.core_lean4_formal_proofs import verify_lean4_full_corpus_tier_audit

    res = verify_lean4_full_corpus_tier_audit()
    assert res.compiler_returncode == 0
    assert res.zero_sorry_verified is True
    assert res.allowed_axioms_only is True
    assert res.forbidden_axiom_violations == ()
    assert res.total_axiom_targets >= 80
    assert res.zero_axiom_count >= 3
    assert res.quot_sound_count >= 8
    assert res.propext_only_count >= 69
    assert res.tier1_count >= 16
    assert res.tier2_count == 64
    assert res.tier1_count + res.tier2_count == res.total_axiom_targets

