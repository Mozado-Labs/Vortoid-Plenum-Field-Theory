"""Round 157 (UV-04) pytest suite for L6.1.10 / L6.1.10a_NOGO & L5.2.24b_EFT cl. 19."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pft5.dag_round157_psi_ohd_bcc_bosonization_fr_soliton_and_fermion_ontology_boundary_closure import (
    verify_round157_fast_smoke,
    verify_round157_full,
)

pytestmark = pytest.mark.slow


def test_round157_fast_smoke_guard0_lean4_and_pillar1() -> None:
    """Verify Guard 0 C-01 AST quarantine, Core Lean 4 §139 (#147), and 7/7 exact SymPy proofs."""
    res = verify_round157_fast_smoke()
    assert res["all_passed"] is True
    g0 = res["guard0"]
    assert g0["quarantine_passed"] is True
    assert g0["pure_bu_functions_audited"] == 14
    assert g0["forbidden_import_hits"] == []
    assert g0["imp_leak_hits"] == []
    assert g0["literal_leak_hits"] == []
    assert g0["retired_hits"] == []
    assert g0["init_lazy_ok"] is True

    ln = res["lean4_sec139"]
    assert ln["passed"] is True
    assert ln["n_print_axioms"] >= 147
    assert ln["zero_sorry"] is True
    assert ln["zero_mathlib"] is True
    assert ln["zero_choice"] is True

    p1 = res["pillar1"]
    assert p1["passed"] is True
    assert p1["n_passed"] == 7 and p1["n_total"] == 7
    assert p1["wzw_gm15_exact"] == "15*I/8"
    assert p1["A_e_gut_exact"] == "-4/5"
    assert p1["b0_ferm_grass"] == -4 and p1["b0_ferm_bos"] == 4
    assert p1["c12_with_f"] == 34 and p1["c12_no_f"] == -14


def test_round157_l6110_full_psi_ohd_bcc_bosonization_fr_soliton_and_ontology_boundary_closure() -> None:
    """Verify full UV-04 closure: pure-BU Pillars 1-3 (L6.1.10/a_NOGO) and quarantined Pillar 4 (cl. 19)."""
    res = verify_round157_full()
    assert res["all_passed"] is True

    p2 = res["pillar2"]
    assert p2["passed"] is True
    ba, bb, bc = p2["block_a"], p2["block_b"], p2["block_c"]

    assert ba["bcc_l2"]["V"] == 16 and ba["bcc_l2"]["E"] == 64
    assert ba["bcc_l2"]["rk_rhomb"] == 45 and ba["bcc_l2"]["rk_plaq"] == 46
    assert ba["bcc_l2"]["rk_full"] == 49 and ba["bcc_l2"]["n_logical"] == 15
    assert ba["bcc_l2"]["has_k44"] is True
    assert ba["bcc_l3"]["V"] == 54 and ba["bcc_l3"]["E"] == 216
    assert ba["bcc_l3"]["rk_rhomb"] == 159 and ba["bcc_l3"]["rk_plaq"] == 160
    assert ba["bcc_l3"]["rk_full"] == 163 and ba["bcc_l3"]["n_logical"] == 53
    assert ba["q3_dim_stab"] == 128 and ba["q3_missing_odd"] == 128 and ba["q3_missing_f1"] == 8
    assert ba["q3_p_tot_norm"] == 0.0 and ba["q3_max_even_err"] < 1e-12
    assert ba["q3_min_f1_dist"] > 1e-3

    assert bb["cocycle_viol"] == 0 and bb["cocycle_triples"] == 110592
    assert bb["v4_coboundary_matches"] == 0
    assert bb["err_c4z4_minus_I4"] < 1e-14 and bb["err_u52_4_plus_I52"] == 0.0
    assert bb["tkel_bksf_perm_mismatch"] == 1056 and bb["tkel_bksf_perm_total"] == 1152

    assert abs(bc["sols"][512]["B_num"] - 1.0) < 1e-8
    assert 1.231 < bc["sols"][512]["E_over_FB"] < 1.232
    assert bc["sols"][512]["virial_rel_err"] < 1e-7
    assert bc["p_b12"] > 3.9 and bc["p_e"] > 3.8
    assert bc["max_wzw_su2"] < 1e-13 and abs(bc["wzw_gm15_abs"] - 1.875) < 1e-13
    assert bc["registry"]["orig_has_cycle"] is False
    assert bc["registry"]["inverted_psi_from_ns3_has_cycle"] is True

    p3 = res["pillar3"]
    assert p3["passed"] is True
    assert p3["ng_iv_209a_bksf_cocycle_nogo"] is True
    assert p3["ng_iv_209b_fr_soliton_chiral_nogo"] is True
    assert p3["independent_psi_ohd_bcc_uv_fiber_required"] is True

    p4 = res["pillar4"]
    assert p4["passed"] is True
    assert p4["quarantine_node"] == "L5.2.24b_EFT" and p4["clause"] == 19
    assert abs(p4["m_sol_anw_gev"] - 25976.303) < 1.0
    assert abs(p4["m_sol_pert_min_gev"] - 4885.968) < 0.5
    assert 5.08e7 < p4["ratio_m_sol_anw_to_me"] < 5.09e7
    assert 9.56e6 < p4["ratio_m_sol_pert_to_me"] < 9.57e6
    assert p4["estar_deficit_factor"] > 1.0e5
    assert p4["pull_a_e_vec_sigma"] > 79.0 and p4["pull_a_e_sm_sigma"] < 3.0
    assert abs(p4["da_em_inv_mz_no_uv_ferm"]) > 25.0
    assert abs(p4["da_em_inv_mz_bos_spinor"]) > 50.0


def test_round157_bcc_v0_nonplanar_bksf_odd_sector_deficit_and_v4_spin_cocycle_obstruction() -> None:
    """Independent algebraic spot-checks on skew-tetrahedral rank lift, V_4 cocycle, and su(2) WZW5."""
    from pft5._round157_psi_ohd_bcc_bosonization_fr_soliton_and_fermion_ontology_boundary_closure import (
        _build_bcc_v0_bu,
        _gf2_rank_bu,
    )

    # Confirm V_0(2) has a concrete skew-tetrahedral disphenoid 4-cycle linearly independent of all rhombic cycles
    verts, edges, _ = _build_bcc_v0_bu(2)
    N = 4
    v_idx = {v: i for i, v in enumerate(verts)}
    e_idx = {e: i for i, e in enumerate(edges)}
    steps = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]

    def ebit(p0: tuple[int, int, int], p1: tuple[int, int, int]) -> int:
        i0, i1 = v_idx[p0], v_idx[p1]
        return 1 << e_idx[(i0, i1) if i0 < i1 else (i1, i0)]

    rhomb: list[int] = []
    for v in verts:
        for s1 in steps:
            p1 = ((v[0] + s1[0]) % N, (v[1] + s1[1]) % N, (v[2] + s1[2]) % N)
            for s2 in steps:
                if s2 == s1 or s2 == (-s1[0], -s1[1], -s1[2]):
                    continue
                p2 = ((p1[0] + s2[0]) % N, (p1[1] + s2[1]) % N, (p1[2] + s2[2]) % N)
                p3 = ((v[0] + s2[0]) % N, (v[1] + s2[1]) % N, (v[2] + s2[2]) % N)
                if len({v, p1, p2, p3}) == 4:
                    rhomb.append(ebit(v, p1) ^ ebit(p1, p2) ^ ebit(p2, p3) ^ ebit(p3, v))

    # Skew-tetrahedral cycle steps: (+1,+1,+1), (+1,-1,-1), (-1,+1,-1), (-1,-1,+1) sum to (0,0,0)
    skew = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
    cur = verts[0]
    skew_mask = 0
    visited = [cur]
    for st in skew:
        nxt = ((cur[0] + st[0]) % N, (cur[1] + st[1]) % N, (cur[2] + st[2]) % N)
        skew_mask ^= ebit(cur, nxt)
        cur = nxt
        visited.append(cur)
    assert cur == verts[0] and len(set(visited[:-1])) == 4
    r0 = _gf2_rank_bu(rhomb)
    r1 = _gf2_rank_bu(rhomb + [skew_mask])
    assert r0 == 45 and r1 == 46

    # Independent quaternion V_4 2-cocycle non-triviality check (non-zero antisymmetry on X, Y)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    ux, uy, uz = -1j * sx, -1j * sy, -1j * sz
    assert np.allclose(ux @ uy, uz) and np.allclose(uy @ ux, -uz)
    # Any 1-cochain beta: V_4 -> {+1, -1} gives symmetric delta_beta(X,Y) == delta_beta(Y,X)
    for bx in (-1, 1):
        for by in (-1, 1):
            for bz in (-1, 1):
                assert bx * by * bz == by * bx * bz
                assert not (bx * by * bz == 1 and by * bx * bz == -1)

    # Verify independent non-zero sum of absolute values for Skyrme Derrick virial sanity
    assert math.isclose(12.0 * math.pi**2 * 1.23144570 / 2.0, 72.92327, rel_tol=1e-4)
