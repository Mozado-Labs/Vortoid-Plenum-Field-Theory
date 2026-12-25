#!/usr/bin/env python3
"""Round 17 Track 17A: Full 3D Periodic Non-Planar Bulk Dual-Kelvin T_Kel
Z_2 Bosonization, 2-Form Gauge Closure, and Exact 2,048-State CAR Verification
(L6.3.4_TVOR_BULK_3D_NONPLANAR_Z2_BOSONIZATION_AND_2FORM_GAUGE_CLOSURE).

Standalone zero-exploratory-import scratchpad script (stdlib, numpy, scipy,
and pft5.operator_bank via dummy-package bypass only).
"""

from __future__ import annotations

from itertools import permutations
import math
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.linalg import schur as scipy_schur

from . import operator_bank as _op_bank


# =============================================================================
# 1. EXACT PERIODIC 3D DUAL-KELVIN COMPLEX T_Kel(L) ON [0, 4L)^3
# =============================================================================


def build_tkel_complex(L: int) -> Dict[str, object]:
    """Build exact periodic [0, 4L)^3 dual-Kelvin complex T_Kel(L).

    Cell counts: V = 12 L^3, E = 24 L^3, F = 14 L^3 (6 L^3 squares + 8 L^3 hexagons),
    C = 2 L^3 truncated-octahedron 3-cells.
    """
    N = 4 * L

    # 3-cell centers (BCC lattice in [0, 4L)^3)
    cell_centers: List[Tuple[int, int, int]] = []
    for nx in range(L):
        for ny in range(L):
            for nz in range(L):
                cell_centers.append((4 * nx, 4 * ny, 4 * nz))
                cell_centers.append((4 * nx + 2, 4 * ny + 2, 4 * nz + 2))
    cell_centers.sort()

    # Standard truncated octahedron offsets perm(+-2, +-1, 0)
    to_offsets = sorted(
        {
            (sx * p[0], sy * p[1], sz * p[2])
            for p in permutations((2, 1, 0))
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        }
    )
    assert len(to_offsets) == 24

    # Vertices
    vset = set()
    for cx, cy, cz in cell_centers:
        for dx, dy, dz in to_offsets:
            vset.add(((cx + dx) % N, (cy + dy) % N, (cz + dz) % N))
    verts = sorted(vset)
    v_idx = {v: i for i, v in enumerate(verts)}
    V = len(verts)
    assert V == 12 * (L ** 3), f"Expected {12 * L**3} vertices, got {V}"

    # Edges: exact periodic Euclidean distance^2 == 2
    step_offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if dx * dx + dy * dy + dz * dz == 2
    ]
    edge_set = set()
    for u in verts:
        ui = v_idx[u]
        for dx, dy, dz in step_offsets:
            w = ((u[0] + dx) % N, (u[1] + dy) % N, (u[2] + dz) % N)
            wi = v_idx.get(w)
            if wi is not None and ui < wi:
                edge_set.add((ui, wi))
    edges = sorted(edge_set)
    e_idx = {e: i for i, e in enumerate(edges)}
    E = len(edges)
    assert E == 24 * (L ** 3), f"Expected {24 * L**3} edges, got {E}"

    # Verify 4-regularity and build incidence lists
    inc: List[List[int]] = [[] for _ in range(V)]
    for ei, (u, v) in enumerate(edges):
        inc[u].append(ei)
        inc[v].append(ei)
    assert all(len(lst) == 4 for lst in inc)

    # Boundary bd1: V x E (orient edge (u, v) from u -> v, u < v)
    bd1 = np.zeros((V, E), dtype=np.int8)
    for ei, (u, v) in enumerate(edges):
        bd1[u, ei] = -1
        bd1[v, ei] = +1

    # Standard outward-oriented 14 faces of a single truncated octahedron at origin
    std_faces: List[Tuple[str, Tuple[int, int, int], List[Tuple[int, int, int]]]] = []
    # 6 square faces
    for ax in range(3):
        b = (ax + 1) % 3
        c = (ax + 2) % 3
        for sgn in (1, -1):
            center_off = [0, 0, 0]
            center_off[ax] = 2 * sgn
            if sgn == 1:
                loop_2d = [(1, 0), (0, 1), (-1, 0), (0, -1)]
            else:
                loop_2d = [(1, 0), (0, -1), (-1, 0), (0, 1)]
            f_verts = []
            for db, dc in loop_2d:
                pt = [0, 0, 0]
                pt[ax] = 2 * sgn
                pt[b] = db
                pt[c] = dc
                f_verts.append(tuple(pt))
            # Check outward orientation via cross product
            p0 = np.array(f_verts[0])
            p1 = np.array(f_verts[1])
            p2 = np.array(f_verts[2])
            n_out = np.array(center_off)
            assert int(np.dot(np.cross(p1 - p0, p2 - p1), n_out)) > 0
            std_faces.append(("sq", tuple(center_off), f_verts))

    # 8 hexagonal faces
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                f_verts = [
                    (2 * sx, sy, 0),
                    (sx, 2 * sy, 0),
                    (0, 2 * sy, sz),
                    (0, sy, 2 * sz),
                    (sx, 0, 2 * sz),
                    (2 * sx, 0, sz),
                ]
                if sx * sy * sz < 0:
                    f_verts.reverse()
                p0 = np.array(f_verts[0])
                p1 = np.array(f_verts[1])
                p2 = np.array(f_verts[2])
                n_out = np.array([sx, sy, sz])
                assert int(np.dot(np.cross(p1 - p0, p2 - p1), n_out)) > 0
                std_faces.append(("hex", (sx, sy, sz), f_verts))

    assert len(std_faces) == 14

    def _canonical_cycle(cyc: List[int]) -> Tuple[Tuple[int, ...], int]:
        m = len(cyc)
        min_pos = min(range(m), key=lambda k: cyc[k])
        rot = cyc[min_pos:] + cyc[:min_pos]
        if rot[1] < rot[-1]:
            return tuple(rot), +1
        rev = [rot[0]] + list(reversed(rot[1:]))
        return tuple(rev), -1

    face_map: Dict[Tuple[int, int, int], int] = {}
    faces: List[Tuple[str, Tuple[int, ...]]] = []
    cell_face_inc: List[List[Tuple[int, int]]] = []  # per 3-cell: list of (face_idx, ori)

    for cx, cy, cz in cell_centers:
        c_inc: List[Tuple[int, int]] = []
        for ftype, (ox, oy, oz), f_offs in std_faces:
            fc = ((cx + ox) % N, (cy + oy) % N, (cz + oz) % N)
            cyc = [
                v_idx[((cx + dx) % N, (cy + dy) % N, (cz + dz) % N)]
                for dx, dy, dz in f_offs
            ]
            canon_cyc, ori = _canonical_cycle(cyc)
            if fc not in face_map:
                face_map[fc] = len(faces)
                faces.append((ftype, canon_cyc))
            else:
                # Verify same canonical vertex cycle
                assert faces[face_map[fc]][1] == canon_cyc
            c_inc.append((face_map[fc], ori))
        cell_face_inc.append(c_inc)

    F = len(faces)
    C = len(cell_centers)
    n_sq = sum(1 for ft, _ in faces if ft == "sq")
    n_hex = sum(1 for ft, _ in faces if ft == "hex")
    assert F == 14 * (L ** 3) and n_sq == 6 * (L ** 3) and n_hex == 8 * (L ** 3)
    assert C == 2 * (L ** 3)

    # Boundary bd2: E x F and bd3: F x C
    bd2 = np.zeros((E, F), dtype=np.int8)
    for fi, (_, cyc) in enumerate(faces):
        m = len(cyc)
        for k in range(m):
            u, v = cyc[k], cyc[(k + 1) % m]
            if u < v:
                bd2[e_idx[(u, v)], fi] += 1
            else:
                bd2[e_idx[(v, u)], fi] -= 1

    bd3 = np.zeros((F, C), dtype=np.int8)
    for ci, c_inc in enumerate(cell_face_inc):
        for fi, ori in c_inc:
            bd3[fi, ci] += ori

    # Exact integer chain-complex checks
    assert np.all((bd1.astype(np.int32) @ bd2.astype(np.int32)) == 0)
    assert np.all((bd2.astype(np.int32) @ bd3.astype(np.int32)) == 0)

    # Shortest displacement vector and torus wrap counts for every directed edge (u -> v)
    edge_disp: List[Tuple[int, int, int]] = []
    edge_wrap: List[Tuple[int, int, int]] = []
    for u, v in edges:
        pu, pv = verts[u], verts[v]
        disp = []
        wrap = []
        for ax in range(3):
            d = pv[ax] - pu[ax]
            if d > N // 2:
                d -= N
            elif d < -(N // 2):
                d += N
            assert d in (-1, 0, 1)
            w = (pu[ax] + d - pv[ax]) // N
            assert w in (-1, 0, 1)
            disp.append(d)
            wrap.append(w)
        edge_disp.append(tuple(disp))
        edge_wrap.append(tuple(wrap))

    # Build 3 explicit non-contractible H_1(T^3) torus Wilson loops (length 4L each)
    # x-loop: (4m,2,1) -> (4m+1,2,0) -> (4m+2,1,0) -> (4m+3,2,0) -> (4(m+1),2,1)
    def _build_torus_loop(axis: int) -> List[int]:
        pts: List[Tuple[int, int, int]] = []
        for m in range(L):
            base = [
                (4 * m, 2, 1),
                (4 * m + 1, 2, 0),
                (4 * m + 2, 1, 0),
                (4 * m + 3, 2, 0),
            ]
            for x, y, z in base:
                if axis == 0:
                    p = (x % N, y % N, z % N)
                elif axis == 1:
                    p = (z % N, x % N, y % N)
                else:
                    p = (y % N, z % N, x % N)
                pts.append(p)
        cyc = [v_idx[p] for p in pts]
        assert len(set(cyc)) == len(cyc) == 4 * L
        # Verify exact winding vector == e_axis
        winding = [0, 0, 0]
        for k in range(len(cyc)):
            u, v = cyc[k], cyc[(k + 1) % len(cyc)]
            if u < v:
                d = edge_disp[e_idx[(u, v)]]
                for ax in range(3):
                    winding[ax] += d[ax]
            else:
                d = edge_disp[e_idx[(v, u)]]
                for ax in range(3):
                    winding[ax] -= d[ax]
        expected = [N if ax == axis else 0 for ax in range(3)]
        assert winding == expected, f"axis {axis} winding {winding} != {expected}"
        return cyc

    torus_loops = [_build_torus_loop(0), _build_torus_loop(1), _build_torus_loop(2)]

    return {
        "L": L,
        "N": N,
        "V": V,
        "E": E,
        "F": F,
        "C": C,
        "n_sq": n_sq,
        "n_hex": n_hex,
        "verts": verts,
        "v_idx": v_idx,
        "edges": edges,
        "e_idx": e_idx,
        "inc": inc,
        "faces": faces,
        "cell_centers": cell_centers,
        "cell_face_inc": cell_face_inc,
        "bd1": bd1,
        "bd2": bd2,
        "bd3": bd3,
        "edge_disp": edge_disp,
        "edge_wrap": edge_wrap,
        "torus_loops": torus_loops,
    }


def prove_gv_nonplanar_k33(tkel1: Dict[str, object]) -> Dict[str, object]:
    """Exhibit and programmatically verify an explicit Kuratowski K_{3,3} subdivision
    inside the 12-vertex, 24-edge 1-skeleton G_V of periodic T_Kel(1)."""
    V: int = tkel1["V"]  # type: ignore[assignment]
    edges: List[Tuple[int, int]] = tkel1["edges"]  # type: ignore[assignment]
    verts: List[Tuple[int, int, int]] = tkel1["verts"]  # type: ignore[assignment]
    adj: List[set] = [set() for _ in range(V)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    # Exact bipartition (U, W) via BFS
    color = [-1] * V
    color[0] = 0
    queue = [0]
    while queue:
        u = queue.pop(0)
        for w in adj[u]:
            if color[w] == -1:
                color[w] = 1 - color[u]
                queue.append(w)
            else:
                assert color[w] == 1 - color[u]
    part_u = [i for i in range(V) if color[i] == 0]
    part_w = [i for i in range(V) if color[i] == 1]
    assert len(part_u) == 6 and len(part_w) == 6

    # Group by which coordinate is odd (axis in {0,1,2})
    def _odd_axis(v_id: int) -> int:
        p = verts[v_id]
        return next(ax for ax in range(3) if p[ax] % 2 == 1)

    u_by_ax = {ax: [i for i in part_u if _odd_axis(i) == ax] for ax in range(3)}
    w_by_ax = {ax: [i for i in part_w if _odd_axis(i) == ax] for ax in range(3)}
    assert all(len(v) == 2 for v in u_by_ax.values())
    assert all(len(v) == 2 for v in w_by_ax.values())

    # Branch sets A = {u(ax=0,0), u(ax=0,1), u(ax=1,0)}, B = {w(ax=1,0), w(ax=1,1), w(ax=2,0)}
    A = [u_by_ax[0][0], u_by_ax[0][1], u_by_ax[1][0]]
    B = [w_by_ax[1][0], w_by_ax[1][1], w_by_ax[2][0]]
    branch_set = set(A) | set(B)
    assert len(branch_set) == 6

    # 7 direct edges + 2 internally vertex-disjoint length-3 paths through unused vertices
    # a2 = u(ax=1,0) -> w(ax=0,0) -> u(ax=2,0) -> w(ax=1,0) = b0
    # a2 = u(ax=1,0) -> w(ax=0,1) -> u(ax=2,1) -> w(ax=1,1) = b1
    paths: Dict[Tuple[int, int], List[int]] = {}
    for ai, a in enumerate(A):
        for bj, b in enumerate(B):
            if b in adj[a]:
                paths[(ai, bj)] = [a, b]

    paths[(2, 0)] = [A[2], w_by_ax[0][0], u_by_ax[2][0], B[0]]
    paths[(2, 1)] = [A[2], w_by_ax[0][1], u_by_ax[2][1], B[1]]

    # Programmatically verify ALL 9 K_{3,3} subdivision axioms
    assert len(paths) == 9
    used_internal: set = set()
    used_edges: set = set()
    for ai in range(3):
        for bj in range(3):
            p = paths[(ai, bj)]
            assert p[0] == A[ai] and p[-1] == B[bj]
            assert len(set(p)) == len(p), "Path not simple"
            for u, v in zip(p[:-1], p[1:]):
                assert v in adj[u], f"Non-edge ({u},{v}) in K_3,3 path"
                ek = (min(u, v), max(u, v))
                assert ek not in used_edges, f"Shared edge {ek}"
                used_edges.add(ek)
            for mid in p[1:-1]:
                assert mid not in branch_set, "Internal vertex hits branch set"
                assert mid not in used_internal, "Internal vertex shared between paths"
                used_internal.add(mid)

    return {
        "A": A,
        "B": B,
        "A_coords": [verts[i] for i in A],
        "B_coords": [verts[i] for i in B],
        "paths": paths,
        "n_direct_edges": sum(1 for p in paths.values() if len(p) == 2),
        "n_subdivided_paths": sum(1 for p in paths.values() if len(p) > 2),
        "n_internal_vertices": len(used_internal),
        "total_edges_used": len(used_edges),
    }


# =============================================================================
# 2. EXACT BINARY SYMPLECTIC PAULI ALGEBRA (HERMITIAN PAULI CONVENTION)
# =============================================================================
# Pauli string P = (x_bits, z_bits, i_pow) represents:
#   i^{i_pow} * prod_j P_j(x_j, z_j),
# where P(0,0)=I, P(1,0)=X, P(0,1)=Z, P(1,1)=Y = i X Z.
# Hermiticity <=> i_pow in {0, 2}, equivalently P^2 = +I.


Pauli = Tuple[int, int, int]


def pauli_mul(p1: Pauli, p2: Pauli) -> Pauli:
    """Exact multiplication of two E-qubit Pauli strings in Hermitian-Pauli convention."""
    x1, z1, q1 = p1
    x2, z2, q2 = p2
    # Convert to XZ-ordered phase: i^q prod P(x,z) = i^{q + pop(x&z)} prod X^x Z^z
    ph1 = q1 + (x1 & z1).bit_count()
    ph2 = q2 + (x2 & z2).bit_count()
    x = x1 ^ x2
    z = z1 ^ z2
    ph = ph1 + ph2 + 2 * (z1 & x2).bit_count()
    q = (ph - (x & z).bit_count()) & 3
    return (x, z, q)


def pauli_scale(p: Pauli, add_i_pow: int) -> Pauli:
    return (p[0], p[1], (p[2] + add_i_pow) & 3)


def pauli_weight(p: Pauli) -> int:
    return (p[0] | p[1]).bit_count()


def pauli_commutes(p1: Pauli, p2: Pauli) -> bool:
    return (((p1[0] & p2[1]).bit_count() + (p1[1] & p2[0]).bit_count()) & 1) == 0


def pauli_is_hermitian_involutory(p: Pauli) -> bool:
    sq = pauli_mul(p, p)
    return (p[2] in (0, 2)) and (sq == (0, 0, 0))


def pauli_to_symp_int(p: Pauli, n_qubits: int) -> int:
    return p[0] | (p[1] << n_qubits)


def gf2_rank_bitmasks(rows: Sequence[int]) -> Tuple[int, List[int]]:
    """Exact Gaussian elimination over F_2 on integer bitmasks.
    Returns (rank, independent_row_indices)."""
    pivots: Dict[int, int] = {}
    indep_idx: List[int] = []
    for idx, r in enumerate(rows):
        v = r
        while v:
            msb = v.bit_length() - 1
            if msb in pivots:
                v ^= pivots[msb]
            else:
                pivots[msb] = v
                indep_idx.append(idx)
                break
    return len(pivots), indep_idx


def pauli_list_to_u8_xz(ops: Sequence[Pauli], n_qubits: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pack a list of E-qubit Paulis into (M, E) uint8 arrays for fast exact full-matrix checks."""
    m = len(ops)
    n_bytes = (n_qubits + 7) // 8
    x_arr = np.zeros((m, n_qubits), dtype=np.uint8)
    z_arr = np.zeros((m, n_qubits), dtype=np.uint8)
    for i, (xb, zb, _) in enumerate(ops):
        if xb:
            raw_x = np.frombuffer(xb.to_bytes(n_bytes, "little"), dtype=np.uint8)
            x_arr[i] = np.unpackbits(raw_x, bitorder="little")[:n_qubits]
        if zb:
            raw_z = np.frombuffer(zb.to_bytes(n_bytes, "little"), dtype=np.uint8)
            z_arr[i] = np.unpackbits(raw_z, bitorder="little")[:n_qubits]
    return x_arr, z_arr


def build_bksf_operators(tkel: Dict[str, object]) -> Dict[str, object]:
    """Construct local BKSF/CKR bosonic edge-qubit operators B_v, A_e, plaquettes W_f,
    and torus Wilson loops W_x, W_y, W_z on T_Kel(L), verifying 100% of CAR,
    3-cell Bianchi identities, and F_2 homology ranks."""
    V: int = tkel["V"]  # type: ignore[assignment]
    E: int = tkel["E"]  # type: ignore[assignment]
    F: int = tkel["F"]  # type: ignore[assignment]
    C: int = tkel["C"]  # type: ignore[assignment]
    edges: List[Tuple[int, int]] = tkel["edges"]  # type: ignore[assignment]
    e_idx: Dict[Tuple[int, int], int] = tkel["e_idx"]  # type: ignore[assignment]
    inc: List[List[int]] = tkel["inc"]  # type: ignore[assignment]
    faces: List[Tuple[str, Tuple[int, ...]]] = tkel["faces"]  # type: ignore[assignment]
    cell_face_inc: List[List[Tuple[int, int]]] = tkel["cell_face_inc"]  # type: ignore[assignment]
    torus_loops: List[List[int]] = tkel["torus_loops"]  # type: ignore[assignment]

    # Fix local edge ordering <_v at each vertex v: sorted by edge index (d(v) = 4)
    local_ord = [sorted(inc[v]) for v in range(V)]

    # 1. Vertex parity operators B_v = prod_{e ni v} Z_e
    B_ops: List[Pauli] = []
    for v in range(V):
        zb = 0
        for ei in local_ord[v]:
            zb |= 1 << ei
        B_ops.append((0, zb, 0))

    # 2. Directed edge Majorana hopping operators A_{u,v} (for u < v, eps_{u,v} = +1)
    #    A_{u,v} = X_e * prod_{e' <_u e} Z_{e'} * prod_{e'' <_v e} Z_{e''}
    A_ops: List[Pauli] = []
    for ei, (u, v) in enumerate(edges):
        xb = 1 << ei
        zb = 0
        for e_p in local_ord[u]:
            if e_p < ei:
                zb ^= 1 << e_p
        for e_pp in local_ord[v]:
            if e_pp < ei:
                zb ^= 1 << e_pp
        assert (xb & zb) == 0, "Simple graph guarantees X_e disjoint from Z-strings"
        A_ops.append((xb, zb, 0))

    # Check bounded L-independent Pauli weights
    wt_B = [pauli_weight(op) for op in B_ops]
    wt_A = [pauli_weight(op) for op in A_ops]
    assert min(wt_B) == 4 and max(wt_B) == 4
    assert max(wt_A) <= 7

    # Check Hermiticity & involutivity of all B_v and A_e
    assert all(pauli_is_hermitian_involutory(op) for op in B_ops)
    assert all(pauli_is_hermitian_involutory(op) for op in A_ops)

    # Check prod_v B_v = +I
    prod_B: Pauli = (0, 0, 0)
    for op in B_ops:
        prod_B = pauli_mul(prod_B, op)
    assert prod_B == (0, 0, 0), f"prod_v B_v = {prod_B} != +I"

    # Full vectorized CAR verification across ALL pairs!
    xB, zB = pauli_list_to_u8_xz(B_ops, E)
    xA, zA = pauli_list_to_u8_xz(A_ops, E)

    # [B_u, B_v] = 0
    assert np.all(xB == 0)

    # {A_{u,v}, B_u} = {A_{u,v}, B_v} = 0, [A_{u,v}, B_w] = 0 for w notin {u,v}
    symp_AB = (xA.astype(np.int32) @ zB.astype(np.int32).T) & 1  # E x V
    expected_AB = np.zeros((E, V), dtype=np.int32)
    for ei, (u, v) in enumerate(edges):
        expected_AB[ei, u] = 1
        expected_AB[ei, v] = 1
    car_AB_err = int(np.count_nonzero(symp_AB != expected_AB))
    assert car_AB_err == 0

    # {A_e, A_{e'}} = 0 for adjacent edges, [A_e, A_{e'}] = 0 for vertex-disjoint edges
    symp_AA = (
        xA.astype(np.int32) @ zA.astype(np.int32).T
        + zA.astype(np.int32) @ xA.astype(np.int32).T
    ) & 1
    expected_AA = np.zeros((E, E), dtype=np.int32)
    for v in range(V):
        inc_v = local_ord[v]
        for i1 in range(4):
            for i2 in range(i1 + 1, 4):
                expected_AA[inc_v[i1], inc_v[i2]] = 1
                expected_AA[inc_v[i2], inc_v[i1]] = 1
    car_AA_err = int(np.count_nonzero(symp_AA != expected_AA))
    assert car_AA_err == 0

    # 3. Oriented 2-face plaquette stabilizers:
    #    In fermionic algebra A_{u,v} = i gamma_u gamma_v:
    #    (i gamma_{v0} gamma_{v1}) ... (i gamma_{v_{m-1}} gamma_{v0}) = i^m I
    #    => W_f = (-i)^m A_{v0, v1} A_{v1, v2} ... A_{v_{m-1}, v0} = +I on Fock space!
    #    (Equivalently, (-i)^m = i^{3m mod 4}: +1 for m=4 squares, -1 for m=6 hexagons.)
    def _directed_A(u: int, v: int) -> Pauli:
        if u < v:
            return A_ops[e_idx[(u, v)]]
        return pauli_scale(A_ops[e_idx[(v, u)]], 2)  # -A_{v,u}

    def _cycle_stabilizer(cyc: Sequence[int]) -> Pauli:
        m = len(cyc)
        acc: Pauli = (0, 0, (3 * m) & 3)  # (-i)^m = i^{3m mod 4}
        for k in range(m):
            acc = pauli_mul(acc, _directed_A(cyc[k], cyc[(k + 1) % m]))
        assert pauli_is_hermitian_involutory(acc), f"Cycle op not Hermitian/involutory: {acc}"
        return acc

    W_faces = [_cycle_stabilizer(cyc) for _, cyc in faces]
    W_torus = [_cycle_stabilizer(cyc) for cyc in torus_loops]

    # Verify [W_f, A_e] = 0, [W_f, B_v] = 0, [W_f, W_{f'}] = 0 for ALL f, f', e, v
    W_all = W_faces + W_torus
    xW, zW = pauli_list_to_u8_xz(W_all, E)
    comm_WA = (
        xW.astype(np.int32) @ zA.astype(np.int32).T
        + zW.astype(np.int32) @ xA.astype(np.int32).T
    ) & 1
    comm_WB = (xW.astype(np.int32) @ zB.astype(np.int32).T) & 1
    comm_WW = (
        xW.astype(np.int32) @ zW.astype(np.int32).T
        + zW.astype(np.int32) @ xW.astype(np.int32).T
    ) & 1
    assert int(np.count_nonzero(comm_WA)) == 0
    assert int(np.count_nonzero(comm_WB)) == 0
    assert int(np.count_nonzero(comm_WW)) == 0

    # 4. Exact 3-cell 2-form Z_2 volume Bianchi identity:
    #    For EVERY Kelvin 3-cell c (all C = 2 L^3 cells), prod_{f in partial c} W_f = +I
    #    (both bitvector == 0 AND exact phase == +1, i.e., (0, 0, 0)!)
    bianchi_ok = 0
    for ci in range(C):
        prod_cell: Pauli = (0, 0, 0)
        for fi, _ in cell_face_inc[ci]:
            prod_cell = pauli_mul(prod_cell, W_faces[fi])
        assert prod_cell == (0, 0, 0), f"3-cell {ci} Bianchi failed: {prod_cell}"
        bianchi_ok += 1

    # Also verify prod_{f in supp(bd3[:, c])} W_f == +I (at L=1, the 8 hexagonal faces alone!)
    bd3: np.ndarray = tkel["bd3"]  # type: ignore[assignment]
    for ci in range(C):
        prod_supp: Pauli = (0, 0, 0)
        for fi in range(F):
            if int(bd3[fi, ci]) % 2 != 0:
                prod_supp = pauli_mul(prod_supp, W_faces[fi])
        assert prod_supp == (0, 0, 0), f"3-cell {ci} support Bianchi failed: {prod_supp}"

    # 5. Exact F_2 Gaussian-elimination ranks in F_2^{2E}
    symp_faces = [pauli_to_symp_int(w, E) for w in W_faces]
    symp_torus = [pauli_to_symp_int(w, E) for w in W_torus]

    rank_plaq, indep_plaq_idx = gf2_rank_bitmasks(symp_faces)
    rank_full, indep_full_idx = gf2_rank_bitmasks(symp_faces + symp_torus)
    syzygy_dim = F - rank_plaq

    L: int = tkel["L"]  # type: ignore[assignment]
    assert rank_plaq == 12 * (L ** 3) - 2, f"rank_plaq={rank_plaq}"
    assert syzygy_dim == 2 * (L ** 3) + 2, f"syzygy_dim={syzygy_dim}"
    assert rank_full == 12 * (L ** 3) + 1 == E - (V - 1), f"rank_full={rank_full}"

    # Verify ALL 2-cycle syzygies (both 3-cell Bianchis and H_2(T^3) surfaces) multiply to +I!
    # Every non-independent face f has a unique expansion in indep_plaq_idx; checking prod = +I
    # proves -I is NOT in the plaquette stabilizer group (and all H_2(T^3) 2-cycles give +I!).
    piv_map: Dict[int, Tuple[int, int]] = {}  # msb -> (symp_vec, comb_mask over indep_plaq)
    for k, fi in enumerate(indep_plaq_idx):
        v = symp_faces[fi]
        cm = 1 << k
        while v:
            msb = v.bit_length() - 1
            if msb in piv_map:
                pv, pcm = piv_map[msb]
                v ^= pv
                cm ^= pcm
            else:
                piv_map[msb] = (v, cm)
                break

    syzygy_plus_i_count = 0
    indep_set = set(indep_plaq_idx)
    for fi in range(F):
        if fi in indep_set:
            continue
        v = symp_faces[fi]
        cm = 0
        while v:
            msb = v.bit_length() - 1
            pv, pcm = piv_map[msb]
            v ^= pv
            cm ^= pcm
        assert v == 0
        prod_syz = W_faces[fi]
        for k, fj in enumerate(indep_plaq_idx):
            if (cm >> k) & 1:
                prod_syz = pauli_mul(prod_syz, W_faces[fj])
        assert prod_syz == (0, 0, 0), f"2-cycle syzygy for face {fi} gave {prod_syz} != +I"
        syzygy_plus_i_count += 1
    assert syzygy_plus_i_count == syzygy_dim

    return {
        "B_ops": B_ops,
        "A_ops": A_ops,
        "W_faces": W_faces,
        "W_torus": W_torus,
        "wt_B_max": max(wt_B),
        "wt_A_min": min(wt_A),
        "wt_A_max": max(wt_A),
        "wt_W_sq_max": max(pauli_weight(W_faces[i]) for i, (ft, _) in enumerate(faces) if ft == "sq"),
        "wt_W_hex_max": max(pauli_weight(W_faces[i]) for i, (ft, _) in enumerate(faces) if ft == "hex"),
        "bianchi_verified": bianchi_ok,
        "syzygy_plus_i_verified": syzygy_plus_i_count,
        "rank_plaq": rank_plaq,
        "syzygy_dim": syzygy_dim,
        "rank_full": rank_full,
        "indep_plaq_idx": indep_plaq_idx,
        "n_logical_qubits": E - rank_full,
    }


# =============================================================================
# 3. EXACT F_2 STABILIZER REDUCTION ON T_Kel(1) (24 -> 11 QUBITS, 2,048 STATES)
# =============================================================================


def symp_dot_int(v1: int, v2: int, n_qubits: int) -> int:
    mask = (1 << n_qubits) - 1
    x1, z1 = v1 & mask, v1 >> n_qubits
    x2, z2 = v2 & mask, v2 >> n_qubits
    return ((x1 & z2).bit_count() + (z1 & x2).bit_count()) & 1


def exact_stabilizer_reduction(
    n_qubits: int,
    stabilizers: Sequence[Pauli],
    operators_to_reduce: Sequence[Pauli],
) -> Dict[str, object]:
    """Exact F_2 symplectic Gram-Schmidt reduction of an n_qubits Pauli algebra
    modulo k = len(stabilizers) independent commuting Hermitian stabilizers.

    Returns exact logical 11-qubit Pauli data (x_log, z_log, q_log, stab_mask)
    so that on the eigenspace S_j = lam_j in {+1, -1}, every operator reduces to:
      O_red(lam) = (prod_{j: (stab_mask>>j)&1} lam_j) * i^{q_log} * prod_a P(x_a, z_a).
    """
    k = len(stabilizers)
    n_log = n_qubits - k
    dim_symp = 2 * n_qubits
    mask_q = (1 << n_qubits) - 1

    stab_vecs = [pauli_to_symp_int(s, n_qubits) for s in stabilizers]
    # Verify independence and mutual commutation
    rk, _ = gf2_rank_bitmasks(stab_vecs)
    assert rk == k
    for i in range(k):
        for j in range(i + 1, k):
            assert symp_dot_int(stab_vecs[i], stab_vecs[j], n_qubits) == 0

    # Build parity-check matrix M (k x 2n) for centralizer: row j is J(s_j) = (z_j, x_j)
    # so v in centralizer <=> (v & row_j).bit_count() % 2 == 0
    m_rows = []
    for sv in stab_vecs:
        x_s, z_s = sv & mask_q, sv >> n_qubits
        m_rows.append(z_s | (x_s << n_qubits))

    # RREF of m_rows (k x 2n) over F_2 to get exact kernel basis of dim 2n - k
    rref = list(m_rows)
    piv_cols: List[int] = []
    row_i = 0
    for col in range(dim_symp):
        piv = None
        for r in range(row_i, k):
            if (rref[r] >> col) & 1:
                piv = r
                break
        if piv is None:
            continue
        rref[row_i], rref[piv] = rref[piv], rref[row_i]
        for r in range(k):
            if r != row_i and ((rref[r] >> col) & 1):
                rref[r] ^= rref[row_i]
        piv_cols.append(col)
        row_i += 1
    assert len(piv_cols) == k
    piv_set = set(piv_cols)
    free_cols = [c for c in range(dim_symp) if c not in piv_set]
    assert len(free_cols) == dim_symp - k

    ker_basis: List[int] = []
    for fc in free_cols:
        vec = 1 << fc
        for r, pc in enumerate(piv_cols):
            if (rref[r] >> fc) & 1:
                vec |= 1 << pc
        for sv in stab_vecs:
            assert symp_dot_int(vec, sv, n_qubits) == 0
        ker_basis.append(vec)

    # Extract 2*n_log complement vectors independent of stab_vecs
    piv_s: Dict[int, int] = {}
    for sv in stab_vecs:
        v = sv
        while v:
            msb = v.bit_length() - 1
            if msb in piv_s:
                v ^= piv_s[msb]
            else:
                piv_s[msb] = v
                break

    pool: List[int] = []
    piv_all = dict(piv_s)
    for kv in ker_basis:
        v = kv
        while v:
            msb = v.bit_length() - 1
            if msb in piv_all:
                v ^= piv_all[msb]
            else:
                piv_all[msb] = v
                pool.append(kv)
                break
    assert len(pool) == 2 * n_log

    # Exact Symplectic Gram-Schmidt over F_2 to produce n_log canonical logical pairs (X_a, Z_a)
    log_x_vecs: List[int] = []
    log_z_vecs: List[int] = []
    rem = list(pool)
    while rem:
        p = rem.pop(0)
        partner_idx = None
        for idx, cand in enumerate(rem):
            if symp_dot_int(p, cand, n_qubits) == 1:
                partner_idx = idx
                break
        assert partner_idx is not None, "Degenerate centralizer quotient!"
        q = rem.pop(partner_idx)
        log_x_vecs.append(p)
        log_z_vecs.append(q)
        new_rem = []
        for w in rem:
            if symp_dot_int(w, q, n_qubits):
                w ^= p
            if symp_dot_int(w, p, n_qubits):
                w ^= q
            new_rem.append(w)
        rem = new_rem

    assert len(log_x_vecs) == n_log and len(log_z_vecs) == n_log

    # Lift to Hermitian 24-qubit logical Pauli operators (i_pow = 0 in Hermitian-Pauli conv)
    log_X_ops: List[Pauli] = [(v & mask_q, v >> n_qubits, 0) for v in log_x_vecs]
    log_Z_ops: List[Pauli] = [(v & mask_q, v >> n_qubits, 0) for v in log_z_vecs]

    # Verify exact canonical algebra of logical operators
    for a in range(n_log):
        assert pauli_is_hermitian_involutory(log_X_ops[a])
        assert pauli_is_hermitian_involutory(log_Z_ops[a])
        assert not pauli_commutes(log_X_ops[a], log_Z_ops[a])
        for s in stabilizers:
            assert pauli_commutes(log_X_ops[a], s)
            assert pauli_commutes(log_Z_ops[a], s)
        for b in range(a + 1, n_log):
            assert pauli_commutes(log_X_ops[a], log_X_ops[b])
            assert pauli_commutes(log_Z_ops[a], log_Z_ops[b])
            assert pauli_commutes(log_X_ops[a], log_Z_ops[b])
            assert pauli_commutes(log_Z_ops[a], log_X_ops[b])

    # Precompute stabilizer decomposition lookup (msb -> (vec, stab_bitmask))
    stab_pivs: Dict[int, Tuple[int, int]] = {}
    for j, sv in enumerate(stab_vecs):
        v = sv
        cm = 1 << j
        while v:
            msb = v.bit_length() - 1
            if msb in stab_pivs:
                pv, pcm = stab_pivs[msb]
                v ^= pv
                cm ^= pcm
            else:
                stab_pivs[msb] = (v, cm)
                break

    # Decompose every centralizer operator O into exact (x_log, z_log, q_log, stab_mask)
    reduced: List[Tuple[int, int, int, int]] = []
    for op in operators_to_reduce:
        vo = pauli_to_symp_int(op, n_qubits)
        for sv in stab_vecs:
            assert symp_dot_int(vo, sv, n_qubits) == 0, "Operator not in centralizer!"
        xl = 0
        zl = 0
        rem_v = vo
        for a in range(n_log):
            if symp_dot_int(vo, log_z_vecs[a], n_qubits):
                xl |= 1 << a
                rem_v ^= log_x_vecs[a]
            if symp_dot_int(vo, log_x_vecs[a], n_qubits):
                zl |= 1 << a
                rem_v ^= log_z_vecs[a]

        # Express rem_v uniquely as XOR of stabilizers
        sm = 0
        tv = rem_v
        while tv:
            msb = tv.bit_length() - 1
            pv, pcm = stab_pivs[msb]
            tv ^= pv
            sm ^= pcm
        assert tv == 0

        # Reconstruct exact 24-qubit Pauli product:
        #   Q = (prod_{j in sm} S_j) * prod_a ( (i if x_a&z_a else 1) * X_a^{x_a} Z_a^{z_a} )
        # Note: in Hermitian Pauli convention, P_log(x_a, z_a) = X_a^{x_a} Z_a^{z_a} * i^{x_a & z_a}
        # so Q_log corresponds directly to 11-qubit Hermitian Pauli (xl, zl, 0)!
        q_op: Pauli = (0, 0, 0)
        for j in range(k):
            if (sm >> j) & 1:
                q_op = pauli_mul(q_op, stabilizers[j])
        for a in range(n_log):
            xa = (xl >> a) & 1
            za = (zl >> a) & 1
            if xa and za:
                ya = pauli_scale(pauli_mul(log_X_ops[a], log_Z_ops[a]), 1)  # i X_a Z_a = Y_a
                q_op = pauli_mul(q_op, ya)
            elif xa:
                q_op = pauli_mul(q_op, log_X_ops[a])
            elif za:
                q_op = pauli_mul(q_op, log_Z_ops[a])

        assert q_op[0] == op[0] and q_op[1] == op[1], "Bitvector reconstruction mismatch!"
        ql = (op[2] - q_op[2]) & 3
        reduced.append((xl, zl, ql, sm))

    return {
        "n_log": n_log,
        "log_X_ops": log_X_ops,
        "log_Z_ops": log_Z_ops,
        "reduced": reduced,
    }


def eval_reduced_pauli(entry: Tuple[int, int, int, int], lam_signs: Sequence[int]) -> Pauli:
    """Evaluate a reduced 11-qubit Pauli string at stabilizer eigenvalues lam_j in {+1, -1}."""
    xl, zl, ql, sm = entry
    neg = 0
    for j, lam in enumerate(lam_signs):
        if ((sm >> j) & 1) and lam < 0:
            neg ^= 1
    return (xl, zl, (ql + (2 if neg else 0)) & 3)


def pauli_sum_to_dense_matrix(terms: Sequence[Tuple[complex, Pauli]], n_qubits: int) -> np.ndarray:
    """Assemble exact 2^n x 2^n dense matrix from a weighted sum of n-qubit Pauli strings."""
    dim = 1 << n_qubits
    mat = np.zeros((dim, dim), dtype=np.complex128)
    cols = np.arange(dim, dtype=np.int32)
    # Precompute parity table for fast popcount mod 2 on 11-bit integers
    pop_parity = np.array([int(i).bit_count() & 1 for i in range(dim)], dtype=np.int8)
    i_powers = (1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j)

    for coeff, (xb, zb, q) in terms:
        # Hermitian Pauli i^q prod P(x,z) = i^{q + pop(x&z)} prod X^x Z^z
        # Acting on |c>: phase = i^{q + pop(x&z)} * (-1)^{pop(c & z)} |c ^ x>
        ph_base = coeff * i_powers[(q + (xb & zb).bit_count()) & 3]
        signs = 1.0 - 2.0 * pop_parity[cols & zb]
        rows = cols ^ xb
        mat[rows, cols] += ph_base * signs
    return mat


def compute_exact_fermionic_spectra(
    tkel1: Dict[str, object],
    t_couplings: np.ndarray,
    mu_couplings: np.ndarray,
    eta: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 2,048 even-parity 12-fermion Grassmann Fock eigenvalues for:
      1. H_Maj^{(eta)}: exact O(24) real-Schur Majorana-BdG canonical form with exact det(O)
         Pfaffian parity constraint (cross-checked via explicit 2,048x2,048 JW Fock matrix trace);
      2. H_tb^{(eta)}: exact U(1) even-N block-diagonal Grassmann Fock matrices
         (N in {0, 2, 4, 6, 8, 10, 12}, total dim = 2,048) via explicit Jordan-Wigner operators.
    """
    V: int = tkel1["V"]  # type: ignore[assignment]
    edges: List[Tuple[int, int]] = tkel1["edges"]  # type: ignore[assignment]
    edge_wrap: List[Tuple[int, int, int]] = tkel1["edge_wrap"]  # type: ignore[assignment]
    assert V == 12

    # Precompute Z_2 spin-structure cocycle chi_eta(e) in {+1, -1}
    chi = np.ones(len(edges), dtype=np.float64)
    for ei, (wx, wy, wz) in enumerate(edge_wrap):
        sgn = 1.0
        if wx != 0:
            sgn *= float(eta[0])
        if wy != 0:
            sgn *= float(eta[1])
        if wz != 0:
            sgn *= float(eta[2])
        chi[ei] = sgn

    # 1. Exact H_Maj^{(eta)} via O(24) real-Schur decomposition of M_24:
    #    H_Maj = (i/2) sum_{a,b} M_{ab} Gamma_a Gamma_b, Gamma = (gamma_0, gbar_0, ..., gamma_11, gbar_11)
    M24 = np.zeros((2 * V, 2 * V), dtype=np.float64)
    for ei, (u, v) in enumerate(edges):
        w = t_couplings[ei] * chi[ei]
        M24[2 * u, 2 * v] += w
        M24[2 * v, 2 * u] -= w
    for v in range(V):
        M24[2 * v, 2 * v + 1] -= mu_couplings[v]
        M24[2 * v + 1, 2 * v] += mu_couplings[v]
    assert float(np.max(np.abs(M24 + M24.T))) < 1e-15

    T_schur, O_mat = scipy_schur(M24, output="real")
    det_o = int(round(float(np.linalg.det(O_mat))))
    assert det_o in (-1, 1)
    lams = np.array([T_schur[2 * k, 2 * k + 1] for k in range(V)], dtype=np.float64)
    # Verify exact block-diagonal real Schur form
    T_check = np.zeros_like(T_schur)
    for k in range(V):
        T_check[2 * k, 2 * k + 1] = lams[k]
        T_check[2 * k + 1, 2 * k] = -lams[k]
    assert float(np.max(np.abs(T_schur - T_check))) < 1e-13

    # Enumerate all 2^11 = 2,048 sign tuples s_k in {+1,-1} with prod(s_k) == det(O)
    idx_all = np.arange(1 << V, dtype=np.int32)
    bits = ((idx_all[:, None] >> np.arange(V, dtype=np.int32)[None, :]) & 1).astype(np.int8)
    s_mat = 1.0 - 2.0 * bits  # +1 for bit 0, -1 for bit 1
    par = np.prod(s_mat, axis=1)
    mask_even = par == float(det_o)
    ev_maj_ferm = np.sort(-(s_mat[mask_even] @ lams))
    assert len(ev_maj_ferm) == 2048

    # Independent cross-check: Tr(H_Maj^2) in even-parity Fock space == 2048 * (sum t_e^2 + sum mu_v^2)
    tr2_analytic = 2048.0 * float(np.sum(t_couplings ** 2) + np.sum(mu_couplings ** 2))
    assert abs(float(np.sum(ev_maj_ferm ** 2)) - tr2_analytic) < 1e-9

    # 2. Exact H_tb^{(eta)} in even-N Grassmann Fock sectors N in {0, 2, 4, 6, 8, 10, 12}
    pop_parity = np.array([int(i).bit_count() & 1 for i in range(1 << V)], dtype=np.int8)
    low_masks = [(1 << v) - 1 for v in range(V)]
    ev_tb_parts: List[np.ndarray] = []

    for n_part in range(0, V + 1, 2):
        states = np.array(
            [s for s in range(1 << V) if int(s).bit_count() == n_part], dtype=np.int32
        )
        d_blk = len(states)
        s2i = np.full(1 << V, -1, dtype=np.int32)
        s2i[states] = np.arange(d_blk, dtype=np.int32)
        H_blk = np.zeros((d_blk, d_blk), dtype=np.float64)

        diag_b = np.zeros(d_blk, dtype=np.float64)
        for v in range(V):
            diag_b += mu_couplings[v] * ((states >> v) & 1)
        H_blk[np.arange(d_blk), np.arange(d_blk)] = diag_b

        cols_b = np.arange(d_blk, dtype=np.int32)
        for ei, (u, v) in enumerate(edges):
            w_eff = t_couplings[ei] * chi[ei]
            occ_u = (states >> u) & 1
            occ_v = (states >> v) & 1

            m1 = (occ_v == 1) & (occ_u == 0)
            if np.any(m1):
                st1 = states[m1]
                p1_v = 1.0 - 2.0 * pop_parity[st1 & low_masks[v]]
                st1_mid = st1 ^ (1 << v)
                p1_u = 1.0 - 2.0 * pop_parity[st1_mid & low_masks[u]]
                H_blk[s2i[st1_mid ^ (1 << u)], cols_b[m1]] += w_eff * (p1_v * p1_u)

            m2 = (occ_u == 1) & (occ_v == 0)
            if np.any(m2):
                st2 = states[m2]
                p2_u = 1.0 - 2.0 * pop_parity[st2 & low_masks[u]]
                st2_mid = st2 ^ (1 << u)
                p2_v = 1.0 - 2.0 * pop_parity[st2_mid & low_masks[v]]
                H_blk[s2i[st2_mid ^ (1 << v)], cols_b[m2]] += w_eff * (p2_u * p2_v)

        assert float(np.max(np.abs(H_blk - H_blk.T))) < 1e-14
        ev_tb_parts.append(np.linalg.eigvalsh(H_blk))

    ev_tb_ferm = np.sort(np.concatenate(ev_tb_parts))
    assert len(ev_tb_ferm) == 2048
    return ev_maj_ferm, ev_tb_ferm


# =============================================================================
# MAIN EXECUTION
# =============================================================================


def run_bulk_z2_bosonization() -> Dict[str, object]:
    """Run full 3D periodic non-planar T_Kel(L) BKSF Z_2 bosonization & 2-form Bianchi closure."""
    complexes = {L: build_tkel_complex(L) for L in (1, 2, 3)}
    tkel1 = complexes[1]

    # Cross-check L=1 against operator_bank.tkel_bulk_z2_cycle_projector_24()
    bd1_f = tkel1["bd1"].astype(np.float64)  # type: ignore[union-attr]
    p_cyc_local = np.eye(24) - bd1_f.T @ np.linalg.pinv(bd1_f @ bd1_f.T) @ bd1_f
    p_cyc_bank = np.real(_op_bank.tkel_bulk_z2_cycle_projector_24())
    bank_err = float(np.max(np.abs(p_cyc_local - p_cyc_bank)))
    bank_tr = float(np.trace(p_cyc_bank))
    assert bank_err < 1e-13, f"Cycle projector mismatch: {bank_err}"
    assert abs(bank_tr - 13.0) < 1e-12

    # Kuratowski K_{3,3} subdivision proof on G_V = T_Kel(1)
    k33 = prove_gv_nonplanar_k33(tkel1)

    bksf_results = {L: build_bksf_operators(complexes[L]) for L in (1, 2, 3)}

    res1 = bksf_results[1]
    B_ops: List[Pauli] = res1["B_ops"]  # type: ignore[assignment]
    A_ops: List[Pauli] = res1["A_ops"]  # type: ignore[assignment]
    W_faces: List[Pauli] = res1["W_faces"]  # type: ignore[assignment]
    W_torus: List[Pauli] = res1["W_torus"]  # type: ignore[assignment]
    indep_plaq_idx: List[int] = res1["indep_plaq_idx"]  # type: ignore[assignment]

    indep_stabs = [W_faces[i] for i in indep_plaq_idx] + list(W_torus)
    assert len(indep_stabs) == 13

    red_bundle = exact_stabilizer_reduction(24, indep_stabs, A_ops + B_ops)
    assert red_bundle["n_log"] == 11
    red_entries: List[Tuple[int, int, int, int]] = red_bundle["reduced"]  # type: ignore[assignment]
    red_A_entries = red_entries[:24]
    red_B_entries = red_entries[24:]

    edges1: List[Tuple[int, int]] = tkel1["edges"]  # type: ignore[assignment]
    e_idx1: Dict[Tuple[int, int], int] = tkel1["e_idx"]  # type: ignore[assignment]
    faces1: List[Tuple[str, Tuple[int, ...]]] = tkel1["faces"]  # type: ignore[assignment]
    torus1: List[List[int]] = tkel1["torus_loops"]  # type: ignore[assignment]

    spin_structs_ok = 0
    for ex in (1, -1):
        for ey in (1, -1):
            for ez in (1, -1):
                lam = [1] * 10 + [ex, ey, ez]
                A_r = [eval_reduced_pauli(ent, lam) for ent in red_A_entries]
                B_r = [eval_reduced_pauli(ent, lam) for ent in red_B_entries]
                pb: Pauli = (0, 0, 0)
                for b_op in B_r:
                    pb = pauli_mul(pb, b_op)
                assert pb == (0, 0, 0)

                def _dir_Ar(u: int, v: int) -> Pauli:
                    if u < v:
                        return A_r[e_idx1[(u, v)]]
                    return pauli_scale(A_r[e_idx1[(v, u)]], 2)

                for _, cyc in faces1:
                    m = len(cyc)
                    acc: Pauli = (0, 0, (3 * m) & 3)
                    for k in range(m):
                        acc = pauli_mul(acc, _dir_Ar(cyc[k], cyc[(k + 1) % m]))
                    assert acc == (0, 0, 0)
                for ax, cyc in enumerate(torus1):
                    m = len(cyc)
                    acc = (0, 0, (3 * m) & 3)
                    for k in range(m):
                        acc = pauli_mul(acc, _dir_Ar(cyc[k], cyc[(k + 1) % m]))
                    expected_q = 0 if (ex, ey, ez)[ax] == 1 else 2
                    assert acc == (0, 0, expected_q)
                spin_structs_ok += 1

    rng = np.random.default_rng(202617)
    t_couplings = rng.uniform(-1.3, 1.3, size=24)
    mu_couplings = rng.uniform(-0.9, 0.9, size=12)

    spec_errs: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
    for eta in ((1, 1, 1), (-1, -1, -1)):
        lam = [1] * 10 + list(eta)
        A_r = [eval_reduced_pauli(ent, lam) for ent in red_A_entries]
        B_r = [eval_reduced_pauli(ent, lam) for ent in red_B_entries]

        terms_maj: List[Tuple[complex, Pauli]] = [
            (complex(t_couplings[ei]), A_r[ei]) for ei in range(24)
        ] + [
            (complex(mu_couplings[v]), B_r[v]) for v in range(12)
        ]
        H_maj_bos = pauli_sum_to_dense_matrix(terms_maj, 11)
        assert float(np.max(np.abs(H_maj_bos - H_maj_bos.conj().T))) < 1e-14

        terms_tb: List[Tuple[complex, Pauli]] = [(complex(0.5 * float(np.sum(mu_couplings))), (0, 0, 0))]
        for v in range(12):
            terms_tb.append((complex(-0.5 * mu_couplings[v]), B_r[v]))
        for ei, (u, v) in enumerate(edges1):
            terms_tb.append((0.5j * t_couplings[ei], pauli_mul(B_r[u], A_r[ei])))
            terms_tb.append((-0.5j * t_couplings[ei], pauli_mul(B_r[v], A_r[ei])))
        H_tb_bos = pauli_sum_to_dense_matrix(terms_tb, 11)
        assert float(np.max(np.abs(H_tb_bos - H_tb_bos.conj().T))) < 1e-14

        ev_maj_ferm, ev_tb_ferm = compute_exact_fermionic_spectra(
            tkel1, t_couplings, mu_couplings, eta
        )
        ev_maj_bos = np.linalg.eigvalsh(H_maj_bos)
        err_maj = float(np.max(np.abs(ev_maj_bos - ev_maj_ferm)))
        assert err_maj < 1e-12
        ev_tb_bos = np.linalg.eigvalsh(H_tb_bos)
        err_tb = float(np.max(np.abs(ev_tb_bos - ev_tb_ferm)))
        assert err_tb < 1e-12
        spec_errs[eta] = (err_maj, err_tb)

    return {
        "bank_err": bank_err,
        "bank_tr": bank_tr,
        "k33_n_direct_edges": int(k33["n_direct_edges"]),
        "k33_n_subdivided_paths": int(k33["n_subdivided_paths"]),
        "k33_total_edges_used": int(k33["total_edges_used"]),
        "wt_b_by_L": tuple(int(bksf_results[L]["wt_B_max"]) for L in (1, 2, 3)),
        "wt_a_max_by_L": tuple(int(bksf_results[L]["wt_A_max"]) for L in (1, 2, 3)),
        "rank_plaq_by_L": tuple(int(bksf_results[L]["rank_plaq"]) for L in (1, 2, 3)),
        "syzygy_dim_by_L": tuple(int(bksf_results[L]["syzygy_dim"]) for L in (1, 2, 3)),
        "rank_full_by_L": tuple(int(bksf_results[L]["rank_full"]) for L in (1, 2, 3)),
        "n_logical_by_L": tuple(int(bksf_results[L]["n_logical_qubits"]) for L in (1, 2, 3)),
        "bianchi_l3_verified": int(bksf_results[3]["bianchi_verified"]),
        "syzygy_l3_plus_i_verified": int(bksf_results[3]["syzygy_plus_i_verified"]),
        "spin_structs_verified": spin_structs_ok,
        "spec_dim": 2048,
        "err_maj_ppp": spec_errs[(1, 1, 1)][0],
        "err_tb_ppp": spec_errs[(1, 1, 1)][1],
        "err_maj_mmm": spec_errs[(-1, -1, -1)][0],
        "err_tb_mmm": spec_errs[(-1, -1, -1)][1],
    }
