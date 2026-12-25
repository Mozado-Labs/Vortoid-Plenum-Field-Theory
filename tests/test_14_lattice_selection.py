"""Tests for Pillar 14: Variational selection of the 12-center orthogonal disphenoid lattice."""

from __future__ import annotations

import sympy as sp

from pft5.lattice_selection import (
    compare_candidate_3d_vortex_lattices,
    prove_bevel_port_noslip_and_chirality,
)


def test_bevel_port_noslip_and_global_chirality() -> None:
    res = prove_bevel_port_noslip_and_chirality()
    assert res.parallel_toroidal_slip_sq == 4
    assert res.orthogonal_normal_dot_sum == 0
    sTv, sTw, sPv, sPw = sp.symbols("sTv sTw sPv sPw", real=True)
    sv, sw = sp.symbols("sigma_v sigma_w", integer=True)
    assert sp.simplify(res.toroidal_matching_condition - (sTv * sw - sTw * sv)) == 0
    assert sp.simplify(res.poloidal_matching_condition - (sPv + sPw * sv * sw)) == 0
    assert len(res.global_s_T) == 12
    assert len(res.global_s_P) == 12
    assert res.toroidal_mismatches == 0
    assert res.poloidal_mismatches == 0
    assert res.max_3d_euclidean_slip < 1e-12


def test_candidate_3d_lattice_variational_selection() -> None:
    comp = compare_candidate_3d_vortex_lattices()
    assert comp.winner_name == "Orthogonal_Disphenoid_GV"
    assert comp.fcc_k4_max_orthogonal_edges == 5
    assert comp.fcc_k4_max_bevel_edges == 3
    assert comp.gv_bipartite_axis_counts == ((2, 2, 2), (2, 2, 2))

    by_name = {c.name: c for c in comp.candidates}
    assert by_name["SC"].max_bevel_port_fraction == 0.0
    assert by_name["BCC"].max_bevel_port_fraction == 0.0
    assert by_name["FCC"].max_bevel_port_fraction == 0.5
    assert by_name["Parallel_12"].max_bevel_port_fraction == 0.0
    gv = by_name["Orthogonal_Disphenoid_GV"]
    assert gv.max_bevel_port_fraction == 1.0
    assert gv.min_port_frustration_fraction == 0.0
    assert gv.cubic_axis_isotropic is True
    assert gv.space_filling_voronoi_facets == 4
