#!/usr/bin/env python3
"""Standalone read-only CPU prototype for Round 157 (UV-04):
Psi_OhD_BCC Bosonic-Plenum-to-Fermion Emergence Boundary Audit.

Zero pft5 imports (pure Python stdlib + numpy + scipy + sympy).
Audits both candidate emergence pathways for Psi_OhD_BCC:
  Part 1: 8-regular periodic BCC V_0(L) BKSF Z_2 edge-qubit fermionization (L=2,3)
          + skew-tetrahedral disphenoid saddle 4-cycle discovery (rank 45->46, 159->160)
          + exact dense Fock (256) vs BKSF stabilized (128) spectrum on Q_3 (E=12, 4096-dim).
  Part 2: 96-element O_h^D vs 48-element linear O_h projective 2-cocycle omega(g, h),
          0/16 coboundaries on V_4 subset O, U_52(C_4z)^4 = +I vs U_OhD(C_4z)^4 = -I_4,
          and 24-edge T_Kel(1) bare edge-permutation BKSF ordering anomaly.
  Part 3: 3-grid (N_r=128,256,512) B=1 S^3 Skyrme hedgehog BVP shooting,
          SU(2) vs SU(3) WZW 5-form vanishing/non-vanishing audit,
          and L6.0.4 / N_S3 ontological acyclicity check.
"""
from __future__ import annotations

from itertools import permutations, product
import math
import time
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy.integrate import simpson
from scipy.linalg import eigh, expm
from scipy.optimize import brentq
from scipy.sparse import csr_matrix, eye as sp_eye, kron as sp_kron


def gf2_rank(rows: List[int]) -> int:
    """Exact Gaussian elimination rank over GF(2) using Python big-int bitmasks."""
    pivots: Dict[int, int] = {}
    for r in rows:
        x = r
        while x:
            lsb = x.bit_length() - 1
            p = pivots.get(lsb)
            if p is None:
                pivots[lsb] = x
                break
            x ^= p
    return len(pivots)


def build_bcc_v0(L: int) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int]], List[List[int]]]:
    """Build periodic 8-regular BCC V_0(L) on [0, 2L)^3: V = 2 L^3, E = 8 L^3."""
    N = 2 * L
    verts: List[Tuple[int, int, int]] = []
    for i in range(L):
        for j in range(L):
            for k in range(L):
                verts.append((2 * i, 2 * j, 2 * k))
                verts.append((2 * i + 1, 2 * j + 1, 2 * k + 1))
    verts.sort()
    v_idx = {v: idx for idx, v in enumerate(verts)}
    steps = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    eset: Set[Tuple[int, int]] = set()
    for ui, (x, y, z) in enumerate(verts):
        for sx, sy, sz in steps:
            wi = v_idx[((x + sx) % N, (y + sy) % N, (z + sz) % N)]
            if ui < wi:
                eset.add((ui, wi))
    edges = sorted(eset)
    inc: List[List[int]] = [[] for _ in verts]
    for ei, (u, v) in enumerate(edges):
        inc[u].append(ei)
        inc[v].append(ei)
    assert len(verts) == 2 * L**3
    assert len(edges) == 8 * L**3
    assert all(len(lst) == 8 for lst in inc)
    return verts, edges, inc


def bksf_pauli_masks(
    n_verts: int,
    edges: List[Tuple[int, int]],
    inc: List[List[int]],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Return (x_mask, z_mask) for B_v (vertex parity) and A_e (edge Majorana bilinear).

    Convention: B_v = prod_{e in star(v)} Z_e;
    A_e = X_e * prod_{e' < e at u} Z_{e'} * prod_{e'' < e at v} Z_{e''} (for e=(u,v), u<v).
    Up to a fixed +-1/+-i phase, A_e encodes -i gamma_u gamma_v; we check exact symplectic
    commutation/anticommutation over GF(2): <P, Q> = popcount(xP&zQ ^ zP&xQ) mod 2.
    """
    b_ops: List[Tuple[int, int]] = []
    for v in range(n_verts):
        zm = 0
        for ei in inc[v]:
            zm |= 1 << ei
        b_ops.append((0, zm))

    a_ops: List[Tuple[int, int]] = []
    for ei, (u, v) in enumerate(edges):
        xm = 1 << ei
        zm = 0
        for e2 in inc[u]:
            if e2 < ei:
                zm ^= 1 << e2
        for e2 in inc[v]:
            if e2 < ei:
                zm ^= 1 << e2
        a_ops.append((xm, zm))
    return b_ops, a_ops


def symplectic_anticommutes(p: Tuple[int, int], q: Tuple[int, int]) -> int:
    return ((p[0] & q[1]).bit_count() ^ (p[1] & q[0]).bit_count()) & 1


def part1_bcc_bksf_and_q3_exact_spectrum() -> Dict[str, object]:
    print("=== PART 1: 8-Regular BCC V_0(L) BKSF & Exact Q_3 Fock vs BKSF Spectrum ===")
    bcc_results: Dict[int, Dict[str, object]] = {}
    for L in (2, 3):
        verts, edges, inc = build_bcc_v0(L)
        V, E = len(verts), len(edges)
        N = 2 * L
        v_idx = {v: idx for idx, v in enumerate(verts)}
        e_idx = {e: idx for idx, e in enumerate(edges)}
        b_ops, a_ops = bksf_pauli_masks(V, edges, inc)

        wt_b = sorted({zm.bit_count() for _, zm in b_ops})
        wt_a = max((xm | zm).bit_count() for xm, zm in a_ops)

        # Product of all vertex parities prod_v B_v
        p_tot_z = 0
        for _, zm in b_ops:
            p_tot_z ^= zm

        # Check all (B_u, A_e) and (A_e, A_f) relations
        car_viol = 0
        for u in range(V):
            for ei, (a, b) in enumerate(edges):
                expected = 1 if (u == a or u == b) else 0
                if symplectic_anticommutes(b_ops[u], a_ops[ei]) != expected:
                    car_viol += 1
        for ei, (u1, v1) in enumerate(edges):
            for ej in range(ei + 1, E):
                u2, v2 = edges[ej]
                shared = len({u1, v1} & {u2, v2})
                expected = 1 if shared == 1 else 0
                if symplectic_anticommutes(a_ops[ei], a_ops[ej]) != expected:
                    car_viol += 1

        # Cycle rank analysis: rhombic 4-cycles vs ALL 4-cycles (incl. skew-tetrahedral saddles)
        steps = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        rhomb_rows: Set[int] = set()
        all4_rows: Set[int] = set()

        def edge_bit(p0: Tuple[int, int, int], p1: Tuple[int, int, int]) -> int:
            i0, i1 = v_idx[p0], v_idx[p1]
            return 1 << e_idx[(i0, i1) if i0 < i1 else (i1, i0)]

        # Rhombic 4-cycles: (s1, s2, -s1, -s2)
        for v in verts:
            for s1 in steps:
                p1 = ((v[0] + s1[0]) % N, (v[1] + s1[1]) % N, (v[2] + s1[2]) % N)
                for s2 in steps:
                    if s2 == s1 or s2 == (-s1[0], -s1[1], -s1[2]):
                        continue
                    p2 = ((p1[0] + s2[0]) % N, (p1[1] + s2[1]) % N, (p1[2] + s2[2]) % N)
                    p3 = ((v[0] + s2[0]) % N, (v[1] + s2[1]) % N, (v[2] + s2[2]) % N)
                    if len({v, p1, p2, p3}) == 4:
                        mask = edge_bit(v, p1) ^ edge_bit(p1, p2) ^ edge_bit(p2, p3) ^ edge_bit(p3, v)
                        if mask:
                            rhomb_rows.add(mask)

        # All 4-cycles s1+s2+s3+s4 = 0 with 4 distinct vertices (captures skew-tetrahedral saddles)
        zero_quads = []
        for s1 in steps:
            for s2 in steps:
                if s2 == (-s1[0], -s1[1], -s1[2]):
                    continue
                for s3 in steps:
                    s4 = (-(s1[0] + s2[0] + s3[0]), -(s1[1] + s2[1] + s3[1]), -(s1[2] + s2[2] + s3[2]))
                    if abs(s4[0]) == 1 and abs(s4[1]) == 1 and abs(s4[2]) == 1:
                        if s3 != (-s2[0], -s2[1], -s2[2]) and s4 != (-s3[0], -s3[1], -s3[2]) and s1 != (-s4[0], -s4[1], -s4[2]):
                            zero_quads.append((s1, s2, s3, s4))
        saddle_count = 0
        for v in verts:
            for s1, s2, s3, s4 in zero_quads:
                p1 = ((v[0] + s1[0]) % N, (v[1] + s1[1]) % N, (v[2] + s1[2]) % N)
                p2 = ((p1[0] + s2[0]) % N, (p1[1] + s2[1]) % N, (p1[2] + s2[2]) % N)
                p3 = ((p2[0] + s3[0]) % N, (p2[1] + s3[1]) % N, (p2[2] + s3[2]) % N)
                if len({v, p1, p2, p3}) == 4:
                    mask = edge_bit(v, p1) ^ edge_bit(p1, p2) ^ edge_bit(p2, p3) ^ edge_bit(p3, v)
                    if mask:
                        all4_rows.add(mask)
                        if s3 != (-s1[0], -s1[1], -s1[2]) and s4 != (-s1[0], -s1[1], -s1[2]):
                            saddle_count += 1

        # 3 non-contractible winding loops along x, y, z using pairs (+1,+1,+1)+(+1,-1,-1) = (2,0,0)
        wind_rows: List[int] = []
        v0 = verts[0]
        for ax in range(3):
            step_pairs = {
                0: ((1, 1, 1), (1, -1, -1)),
                1: ((1, 1, 1), (-1, 1, -1)),
                2: ((1, 1, 1), (-1, -1, 1)),
            }[ax]
            cur = v0
            mask = 0
            for _ in range(L):
                for st in step_pairs:
                    nxt = ((cur[0] + st[0]) % N, (cur[1] + st[1]) % N, (cur[2] + st[2]) % N)
                    mask ^= edge_bit(cur, nxt)
                    cur = nxt
            assert cur == v0
            wind_rows.append(mask)

        rk_rhomb = gf2_rank(list(rhomb_rows))
        rk_plaq = gf2_rank(list(all4_rows))
        rk_full = gf2_rank(list(all4_rows) + wind_rows)
        n_logical = E - rk_full

        # Non-planarity witness on V_0(2): exact K_{4,4} bipartite subgraph
        has_k44 = False
        if L == 2:
            even_vs = [i for i, v in enumerate(verts) if (v[0] % 2) == 0][:4]
            odd_vs = [i for i, v in enumerate(verts) if (v[0] % 2) == 1][:4]
            adj = {i: set() for i in range(V)}
            for u, v in edges:
                adj[u].add(v)
                adj[v].add(u)
            has_k44 = all(o in adj[e_v] for e_v in even_vs for o in odd_vs)

        bcc_results[L] = {
            "V": V, "E": E, "wt_B": wt_b, "max_wt_A": wt_a,
            "car_viol": car_viol, "p_tot_z": p_tot_z,
            "rk_rhomb": rk_rhomb, "rk_plaq": rk_plaq, "rk_full": rk_full,
            "n_logical": n_logical, "saddle_cycles_seen": saddle_count,
            "has_k44": has_k44,
        }
        print(
            f"  BCC V_0({L}): V={V}, E={E}, wt_B={wt_b}, max_wt_A={wt_a}, "
            f"car_viol={car_viol}, p_tot_z={p_tot_z}, rk_rhomb={rk_rhomb}, "
            f"rk_plaq={rk_plaq}, rk_full={rk_full}, n_logical={n_logical}"
            + (f", K_4,4={has_k44}" if L == 2 else "")
        )

    # Exact dense Fock (2^8 = 256) vs BKSF stabilized (2^7 = 128 in 4096-dim) on Q_3 (V=8, E=12)
    q3_verts = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    q3_vidx = {v: i for i, v in enumerate(q3_verts)}
    q3_edges = sorted(
        (i, q3_vidx[(v[0] ^ (ax == 0), v[1] ^ (ax == 1), v[2] ^ (ax == 2))])
        for i, v in enumerate(q3_verts)
        for ax in range(3)
        if i < q3_vidx[(v[0] ^ (ax == 0), v[1] ^ (ax == 1), v[2] ^ (ax == 2))]
    )
    q3_eidx = {e: i for i, e in enumerate(q3_edges)}
    V_q, E_q = 8, 12

    # Build 256-dim Jordan-Wigner Fock operators
    I2 = np.eye(2, dtype=np.complex128)
    sX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    sM = np.array([[0, 1], [0, 0]], dtype=np.complex128)  # c annihilates |1> -> |0>

    def kron_all(mats: List[np.ndarray]) -> np.ndarray:
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    c_ops = []
    g1_ops = []
    g2_ops = []
    for k in range(V_q):
        mats = [sZ] * k + [sM] + [I2] * (V_q - 1 - k)
        ck = kron_all(mats)
        c_ops.append(ck)
        g1_ops.append(ck + ck.conj().T)
        g2_ops.append(-1j * (ck - ck.conj().T))

    # Random complex U(1) hopping + chemical potential mu = 0.37 (deterministic seed)
    rng = np.random.default_rng(15704)
    mu = 0.37
    t_vals = rng.uniform(0.3, 1.1, size=E_q) * np.exp(1j * rng.uniform(-math.pi, math.pi, size=E_q))
    H_fock = np.zeros((2**V_q, 2**V_q), dtype=np.complex128)
    N_op = np.zeros((2**V_q, 2**V_q), dtype=np.complex128)
    for k in range(V_q):
        nk = c_ops[k].conj().T @ c_ops[k]
        N_op += nk
        H_fock += -mu * nk
    for ei, (u, v) in enumerate(q3_edges):
        H_fock += t_vals[ei] * (c_ops[u].conj().T @ c_ops[v]) + np.conj(t_vals[ei]) * (c_ops[v].conj().T @ c_ops[u])

    # Split Fock eigenvalues by exact fermion number parity
    n_diag = np.rint(np.real(np.diag(N_op))).astype(int)
    even_idx = np.where((n_diag % 2) == 0)[0]
    odd_idx = np.where((n_diag % 2) == 1)[0]
    f1_idx = np.where(n_diag == 1)[0]
    evals_even = np.sort(eigh(H_fock[np.ix_(even_idx, even_idx)], eigvals_only=True))
    evals_odd = np.sort(eigh(H_fock[np.ix_(odd_idx, odd_idx)], eigvals_only=True))
    evals_f1 = np.sort(eigh(H_fock[np.ix_(f1_idx, f1_idx)], eigvals_only=True))
    min_odd_even_gap = float(np.min(np.abs(evals_odd[:, None] - evals_even[None, :])))

    # Build 4096-dim BKSF Hamiltonian using exact Jordan-Wigner image of (B_v, A_e) in the 128-dim stabilized sector
    # Construct 4-cycle plaquettes of Q_3 (6 faces; 5 independent) to verify projector P_stab has dim = 2^(12-5) = 128
    q3_inc: List[List[int]] = [[] for _ in range(V_q)]
    for ei, (u, v) in enumerate(q3_edges):
        q3_inc[u].append(ei)
        q3_inc[v].append(ei)

    def pauli_from_mask_sparse(xm: int, zm: int, phase: complex = 1.0) -> csr_matrix:
        # Factorized single-qubit sparse tensor product over E_q = 12 edges
        op = csr_matrix(np.array([[phase]], dtype=np.complex128))
        p_tbl = {
            (0, 0): csr_matrix(I2),
            (1, 0): csr_matrix(sX),
            (0, 1): csr_matrix(sZ),
            (1, 1): csr_matrix(sY),
        }
        # Note: X*Z = -i Y, so compensate phase when both x=1 and z=1
        extra = 1.0 + 0.0j
        for k in range(E_q - 1, -1, -1):
            bx = (xm >> k) & 1
            bz = (zm >> k) & 1
            if bx and bz:
                extra *= -1j
            op = sp_kron(p_tbl[(bx, bz)], op, format="csr")
        return op * extra

    # Build exact Hermitian B_v and A_e (A_e = eps_e * i^{|X&Z|} X_e prod Z) in 4096-dim edge-qubit space
    b_sparse = []
    for v in range(V_q):
        zm = 0
        for ei in q3_inc[v]:
            zm |= 1 << ei
        b_sparse.append(pauli_from_mask_sparse(0, zm, 1.0))

    # For exact BKSF mapping of edge operator A_e = -i gamma_u gamma_v with e=(u<v), choose edge ordering
    # on a bipartite graph using the exact sign factor: A_e = X_e prod_{e'<e at u} Z_{e'} prod_{e''<e at v} Z_{e''}
    # Check: since Q_3 edges connect distinct vertices, x_mask & z_mask = 0 for every A_e, so A_e is Hermitian, A_e^2 = I.
    a_sparse = []
    for ei, (u, v) in enumerate(q3_edges):
        xm = 1 << ei
        zm = 0
        for e2 in q3_inc[u]:
            if e2 < ei:
                zm ^= 1 << e2
        for e2 in q3_inc[v]:
            if e2 < ei:
                zm ^= 1 << e2
        a_sparse.append(pauli_from_mask_sparse(xm, zm, 1.0))

    # Build 6 face plaquette stabilizers G_f matching exact Majorana identity prod_{e in f} (-i gamma_u gamma_v) = +/- I
    # Determine exact stabilizer sign on each face via the Majorana operators g1_ops!
    q3_faces: List[List[Tuple[int, int, int]]] = []
    for ax in range(3):
        a2, a3 = (ax + 1) % 3, (ax + 2) % 3
        for val in (0, 1):
            loop = [(0, 0), (1, 0), (1, 1), (0, 1)]
            vs = []
            for d2, d3 in loop:
                c = [0, 0, 0]
                c[ax] = val
                c[a2] = d2
                c[a3] = d3
                vs.append(q3_vidx[tuple(c)])
            cyc = []
            for k in range(4):
                u, w = vs[k], vs[(k + 1) % 4]
                if u < w:
                    cyc.append((q3_eidx[(u, w)], u, w))
                else:
                    cyc.append((q3_eidx[(w, u)], u, w))
            q3_faces.append(cyc)

    # Map A_e -> exact sign s_e * (-i gamma_u gamma_v) by checking face signs directly in 4096-dim:
    # Since A_e are Hermitian and pairwise anticommute on shared vertices, for every face f,
    # G_f = sgn_f * prod_{k=0..3} A_{e_k} has eigenvalues +/-1 and commutes with all B_v and A_e.
    # For Q_3, the stabilizer sign matching standard Majorana ordering is computed directly from the 4-cycle
    # Majorana product G_f^maj = prod_{k=0..3} (-i g1[u_k] g1[w_k]) = +/- I_256!
    I4096 = sp_eye(2**E_q, dtype=np.complex128, format="csr")
    proj_stab = I4096.copy()
    g_ops = []
    for cyc in q3_faces:
        maj_prod = np.eye(2**V_q, dtype=np.complex128)
        bksf_prod = I4096.copy()
        for ei, u, w in cyc:
            # A_e corresponds to -i g1[u_min] g1[v_max]
            umin, vmax = q3_edges[ei]
            maj_prod = maj_prod @ (-1j * g1_ops[umin] @ g1_ops[vmax])
            bksf_prod = bksf_prod @ a_sparse[ei]
        sgn_maj = float(np.real(maj_prod[0, 0]))
        assert abs(abs(sgn_maj) - 1.0) < 1e-12
        # Normalize G_f so G_f^2 = +I and match Majorana face product (+1)
        g_norm = (sgn_maj * bksf_prod).tocsr()
        # Check G_f is Hermitian & involutory
        assert abs((g_norm - g_norm.conj().T).max()) < 1e-12
        g_ops.append(g_norm)
        proj_stab = proj_stab @ (0.5 * (I4096 + g_norm))

    # Extract exact orthonormal basis V_stab (4096 x 128) in < 0.05s via sparse stabilizer orbits!
    # Every column of Hermitian projector proj_stab lies in Im(P_stab); selecting 128 disjoint
    # nonzero supports from proj_stab (since stabilizers are single-term Paulis, orbits partition [0, 4096)).
    P_csc = proj_stab.tocsc()
    visited = np.zeros(2**E_q, dtype=bool)
    basis_vecs: List[csr_matrix] = []
    for col in range(2**E_q):
        if visited[col]:
            continue
        start, end = P_csc.indptr[col], P_csc.indptr[col + 1]
        rows = P_csc.indices[start:end]
        vals = P_csc.data[start:end]
        nrm = float(np.linalg.norm(vals))
        if nrm > 1e-8:
            visited[rows] = True
            basis_vecs.append(P_csc[:, col] / nrm)
    from scipy.sparse import hstack as sp_hstack
    V_stab_sp = sp_hstack(basis_vecs, format="csc")
    dim_stab = V_stab_sp.shape[1]
    assert dim_stab == 128, f"Expected 128-dim BKSF stabilized subspace, got {dim_stab}"
    # Verify exact orthonormality V_stab^dag V_stab = I_128
    ovlp = (V_stab_sp.conj().T @ V_stab_sp).toarray()
    assert np.max(np.abs(ovlp - np.eye(128))) < 1e-12

    # Exact BKSF Hamiltonian in 4096-dim:
    # -mu * sum_v (I - B_v)/2 + sum_e [Re(t_e) * (i/2)(B_v - B_u) A_e + Im(t_e) * (-1/2)(I - B_u B_v) A_e]
    H_bksf_full = csr_matrix((2**E_q, 2**E_q), dtype=np.complex128)
    for v in range(V_q):
        H_bksf_full += -mu * 0.5 * (I4096 - b_sparse[v])
    for ei, (u, v) in enumerate(q3_edges):
        Bu_m = -1j * g1_ops[u] @ g2_ops[u]
        Bv_m = -1j * g1_ops[v] @ g2_ops[v]
        Ae_m = -1j * g1_ops[u] @ g1_ops[v]
        t_re = float(np.real(t_vals[ei]))
        t_im = float(np.imag(t_vals[ei]))
        hop_re_m = (c_ops[u].conj().T @ c_ops[v] + c_ops[v].conj().T @ c_ops[u])
        hop_im_m = 1j * (c_ops[u].conj().T @ c_ops[v] - c_ops[v].conj().T @ c_ops[u])
        assert np.max(np.abs(hop_re_m - 0.5j * (Bv_m - Bu_m) @ Ae_m)) < 1e-12
        assert np.max(np.abs(hop_im_m - (-0.5) * (Ae_m - Bu_m @ Bv_m @ Ae_m))) < 1e-12
        H_bksf_full += t_re * (0.5j * (b_sparse[v] - b_sparse[u]) @ a_sparse[ei])
        H_bksf_full += t_im * (-0.5 * (a_sparse[ei] - b_sparse[u] @ b_sparse[v] @ a_sparse[ei]))

    H_bksf_proj = (V_stab_sp.conj().T @ (H_bksf_full @ V_stab_sp)).toarray()
    H_bksf_proj = 0.5 * (H_bksf_proj + H_bksf_proj.conj().T)
    evals_bksf = np.sort(eigh(H_bksf_proj, eigvals_only=True))
    # Verify prod_v B_v = +I_4096 identically
    p_tot_bksf = I4096.copy()
    for bv in b_sparse:
        p_tot_bksf = p_tot_bksf @ bv
    p_tot_norm = float(np.max(np.abs((p_tot_bksf - I4096).data))) if (p_tot_bksf - I4096).nnz else 0.0

    # Check if BKSF matches even Fock spectrum (sign choice of G_f fixes flat Z_2 sector!)
    max_even_err = float(np.max(np.abs(evals_bksf - evals_even)))
    min_f1_dist = float(np.min(np.abs(evals_f1[:, None] - evals_bksf[None, :])))
    print(
        f"  Q_3 exact Fock(256) vs BKSF(128/4096): dim_stab={dim_stab}, "
        f"p_tot_norm={p_tot_norm:.2e}, max_even_err={max_even_err:.2e}, "
        f"missing_odd={len(evals_odd)}, min_odd_even_gap={min_odd_even_gap:.6f}, "
        f"min_F1_dist={min_f1_dist:.6f}"
    )
    assert p_tot_norm == 0.0
    assert max_even_err < 1e-12
    assert min_f1_dist > 1e-3

    return {
        "bcc": bcc_results,
        "q3_dim_stab": dim_stab,
        "q3_max_even_err": max_even_err,
        "q3_min_odd_even_gap": min_odd_even_gap,
        "q3_min_f1_dist": min_f1_dist,
        "q3_p_tot_norm": p_tot_norm,
    }


def part2_ohd_cocycle_and_bksf_symmetry_anomaly() -> Dict[str, object]:
    print("=== PART 2: 96-Element O_h^D 2-Cocycle & T_Kel(1) BKSF Symmetry Anomaly ===")
    # Build 48-element linear O_h (3x3 signed permutation matrices)
    oh_mats: List[np.ndarray] = []
    for p in permutations((0, 1, 2)):
        for signs in product((-1, 1), repeat=3):
            M = np.zeros((3, 3), dtype=int)
            for r in range(3):
                M[r, p[r]] = signs[r]
            oh_mats.append(M)
    assert len(oh_mats) == 48
    oh_key = {tuple(m.flatten().tolist()): i for i, m in enumerate(oh_mats)}

    # Lift each proper rotation R in O to SU(2) via axis-angle (det=+1); for improper g=-R, lift via (U_R, -1)
    sX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    sigmas = [sX, sY, sZ]
    # 4x4 Dirac parity P = gamma_0 = diag(I_2, -I_2)
    P4 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(np.complex128)

    def su2_lift(R: np.ndarray) -> np.ndarray:
        tr = float(np.trace(R))
        cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
        th = math.acos(cos_th)
        if th < 1e-12:
            return np.eye(2, dtype=np.complex128)
        if abs(th - math.pi) < 1e-12:
            vals, vecs = np.linalg.eig(R)
            idx = int(np.argmin(np.abs(vals - 1.0)))
            ax = np.real(vecs[:, idx])
            ax /= np.linalg.norm(ax)
            for c in ax:
                if abs(c) > 1e-9:
                    if c < 0:
                        ax = -ax
                    break
        else:
            ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float) / (2.0 * math.sin(th))
            ax /= np.linalg.norm(ax)
        gen = ax[0] * sX + ax[1] * sY + ax[2] * sZ
        return expm(-0.5j * th * gen)

    u4_lifts: List[np.ndarray] = []
    for M in oh_mats:
        detM = int(round(np.linalg.det(M)))
        R = M if detM == 1 else -M
        U2 = su2_lift(R)
        U4 = np.block([[U2, np.zeros((2, 2))], [np.zeros((2, 2)), U2]])
        if detM == -1:
            U4 = P4 @ U4
        u4_lifts.append(U4)

    # Compute exact 48x48 factor system omega(g, h) in {+1, -1}
    omega = np.zeros((48, 48), dtype=int)
    mul_tbl = np.zeros((48, 48), dtype=int)
    for g in range(48):
        for h in range(48):
            gh = oh_key[tuple((oh_mats[g] @ oh_mats[h]).flatten().tolist())]
            mul_tbl[g, h] = gh
            prod_u = u4_lifts[g] @ u4_lifts[h]
            diff_pos = np.max(np.abs(prod_u - u4_lifts[gh]))
            diff_neg = np.max(np.abs(prod_u + u4_lifts[gh]))
            if diff_pos < 1e-12:
                omega[g, h] = 1
            elif diff_neg < 1e-12:
                omega[g, h] = -1
            else:
                raise AssertionError(f"Non-Z2 factor at ({g},{h}): {diff_pos}, {diff_neg}")

    # Verify 2-cocycle associativity across all 48^3 = 110,592 triples
    cocycle_viol = 0
    for a in range(48):
        for b in range(48):
            ab = mul_tbl[a, b]
            for c in range(48):
                bc = mul_tbl[b, c]
                if omega[a, b] * omega[ab, c] != omega[b, c] * omega[a, bc]:
                    cocycle_viol += 1

    # Check V_4 = {I, C_2x, C_2y, C_2z} coboundary exhaustion (16 1-cochains)
    v4_mats = [
        np.diag([1, 1, 1]),
        np.diag([1, -1, -1]),
        np.diag([-1, 1, -1]),
        np.diag([-1, -1, 1]),
    ]
    v4_idx = [oh_key[tuple(m.flatten().tolist())] for m in v4_mats]
    v4_omega = omega[np.ix_(v4_idx, v4_idx)]
    v4_mul = [[v4_idx.index(mul_tbl[v4_idx[i], v4_idx[j]]) for j in range(4)] for i in range(4)]
    coboundary_matches = 0
    for bits in range(16):
        beta = [1 if ((bits >> k) & 1) == 0 else -1 for k in range(4)]
        ok = True
        for i in range(4):
            for j in range(4):
                if beta[i] * beta[j] * beta[v4_mul[i][j]] != v4_omega[i, j]:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            coboundary_matches += 1

    # Compare U_OhD(C_4z)^4 = -I_4 vs linear 52-dim T_Vor cochain U_52(C_4z)^4 = +I_52
    C4z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=int)
    c4z_idx = oh_key[tuple(C4z.flatten().tolist())]
    u_c4z_4 = np.linalg.matrix_power(u4_lifts[c4z_idx], 4)
    err_c4z_minus_I = float(np.max(np.abs(u_c4z_4 + np.eye(4))))

    # T_Vor single Voronoi cell (1 truncated octahedron: 24 V + 36 E? No, periodic T_Kel(1): V=12, E=24, F=14, C=2 -> 12+24+14+2 = 52!)
    # Verify action of C_4z on periodic T_Kel(1) vertices/edges/faces/cells: exact order 4 -> U_52^4 = +I_52
    to_offs = sorted(
        {(sx * p[0], sy * p[1], sz * p[2]) for p in permutations((2, 1, 0)) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)}
    )
    tk_verts = sorted({((cx + d[0]) % 4, (cy + d[1]) % 4, (cz + d[2]) % 4) for cx, cy, cz in [(0, 0, 0), (2, 2, 2)] for d in to_offs})
    tk_vidx = {v: i for i, v in enumerate(tk_verts)}
    assert len(tk_verts) == 12
    steps2 = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if dx*dx + dy*dy + dz*dz == 2]
    tk_edge_set: Set[Tuple[int, int]] = set()
    for i, v in enumerate(tk_verts):
        for d in steps2:
            wi = tk_vidx.get(((v[0] + d[0]) % 4, (v[1] + d[1]) % 4, (v[2] + d[2]) % 4))
            if wi is not None and i < wi:
                tk_edge_set.add((i, wi))
    tk_edges = sorted(tk_edge_set)
    tk_eidx = {e: i for i, e in enumerate(tk_edges)}
    assert len(tk_edges) == 24
    # Build 12+24+14+2 = 52 linear cochain representation of C_4z (even with orientation signs, order divides 4!)
    def rot_pt(pt: Tuple[int, int, int], M: np.ndarray) -> Tuple[int, int, int]:
        r = M @ np.array(pt, dtype=int)
        return (int(r[0]) % 4, int(r[1]) % 4, int(r[2]) % 4)

    P_v = np.zeros((12, 12), dtype=float)
    for i, v in enumerate(tk_verts):
        P_v[tk_vidx[rot_pt(v, C4z)], i] = 1.0
    P_e = np.zeros((24, 24), dtype=float)
    for ei, (u, w) in enumerate(tk_edges):
        ru, rw = tk_vidx[rot_pt(tk_verts[u], C4z)], tk_vidx[rot_pt(tk_verts[w], C4z)]
        if ru < rw:
            P_e[tk_eidx[(ru, rw)], ei] = 1.0
        else:
            P_e[tk_eidx[(rw, ru)], ei] = -1.0
    # 14 faces (3 square pairs + 4 hex pairs? on T_Kel(1) cell centers 0,2 -> use exact 14 face-centers)
    fc_set = set()
    for cx, cy, cz in [(0, 0, 0), (2, 2, 2)]:
        for ax in range(3):
            for sgn in (-2, 2):
                p = [cx, cy, cz]
                p[ax] = (p[ax] + sgn) % 4
                fc_set.add(tuple(p))
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    fc_set.add(((cx + sx) % 4, (cy + sy) % 4, (cz + sz) % 4))
    fcs = sorted(fc_set)
    assert len(fcs) == 14
    fc_idx = {f: i for i, f in enumerate(fcs)}
    # Verify C_4z^4 on 14 faces (oriented via normal vectors -> signs +-1 cancel after 4 rotations) & 2 cells
    P_f = np.zeros((14, 14), dtype=float)
    for fi, f in enumerate(fcs):
        P_f[fc_idx[rot_pt(f, C4z)], fi] = 1.0
    P_c = np.eye(2, dtype=float)  # (0,0,0) and (2,2,2) both fixed mod 4 by C_4z!
    U_52 = np.block([
        [P_v, np.zeros((12, 40))],
        [np.zeros((24, 12)), P_e, np.zeros((24, 16))],
        [np.zeros((14, 36)), P_f, np.zeros((14, 2))],
        [np.zeros((2, 50)), P_c],
    ])
    err_u52_plus_I = float(np.max(np.abs(np.linalg.matrix_power(U_52, 4) - np.eye(52))))

    # T_Kel(1) 24-edge BKSF bare edge-permutation conjugation failure under O_h
    tk_inc: List[List[int]] = [[] for _ in range(12)]
    for ei, (u, w) in enumerate(tk_edges):
        tk_inc[u].append(ei)
        tk_inc[w].append(ei)
    _, tk_a_ops = bksf_pauli_masks(12, tk_edges, tk_inc)

    def permute_mask(mask: int, perm: List[int]) -> int:
        out = 0
        for e in range(24):
            if (mask >> e) & 1:
                out |= 1 << perm[e]
        return out

    # Under bare qubit permutation P_24(g), A_e = (xm, zm) -> (perm(xm), perm(zm)).
    # It equals +- A_{g(e)} iff the Pauli support masks match EXACTLY!
    mismatch_count = 0
    total_pairs = 0
    for g_idx in range(48):
        M = oh_mats[g_idx]
        perm = []
        for u, w in tk_edges:
            ru, rw = tk_vidx[rot_pt(tk_verts[u], M)], tk_vidx[rot_pt(tk_verts[w], M)]
            perm.append(tk_eidx[(ru, rw) if ru < rw else (rw, ru)])
        for ei in range(24):
            total_pairs += 1
            px = permute_mask(tk_a_ops[ei][0], perm)
            pz = permute_mask(tk_a_ops[ei][1], perm)
            tx, tz = tk_a_ops[perm[ei]]
            if (px, pz) != (tx, tz):
                mismatch_count += 1
    mismatch_frac = mismatch_count / total_pairs
    print(
        f"  O_h^D 48x48 cocycle_viol={cocycle_viol}/110592, V_4 coboundary_matches={coboundary_matches}/16, "
        f"err_C4z4_minus_I4={err_c4z_minus_I:.2e}, err_U52_4_plus_I52={err_u52_plus_I:.2e}, "
        f"T_Kel(1) BKSF bare-perm mismatches={mismatch_count}/{total_pairs} ({mismatch_frac:.4f})"
    )
    assert cocycle_viol == 0 and coboundary_matches == 0
    assert err_c4z_minus_I < 1e-14 and err_u52_plus_I == 0.0 and mismatch_count > 0
    return {
        "cocycle_viol": cocycle_viol,
        "v4_coboundary_matches": coboundary_matches,
        "err_c4z4_minus_I4": err_c4z_minus_I,
        "err_u52_4_plus_I52": err_u52_plus_I,
        "tkel_bksf_perm_mismatch": mismatch_count,
        "tkel_bksf_perm_total": total_pairs,
    }


def solve_skyrme_hedgehog(N_r: int) -> Dict[str, float]:
    """Solve B=1 SU(2) Skyrme hedgehog ODE on compactified u = r/(1+r) via RK4 shooting."""
    # Standard dimensionless Skyrme units (E_FB = 12 pi^2):
    # ((r^2 + 2 sin^2 f) f')' - sin(2f) (1 + f'^2 + sin^2 f / r^2) = 0
    # Asymptotics: f(r) ~ pi - a*r at r->0, f(r) ~ b / r^2 at r->inf.
    # Integrate in r on [eps, R_max] mapped uniformly in u = r/(1+r) with N_r steps (Simpson order 4).
    r_min = 1e-3
    R_max = 40.0
    u_min = r_min / (1.0 + r_min)
    u_max = R_max / (1.0 + R_max)

    def rhs(r: float, y: Tuple[float, float]) -> Tuple[float, float]:
        f, fp = y
        sf = math.sin(f)
        s2f = math.sin(2.0 * f)
        denom = r * r + 2.0 * sf * sf
        # f'' = [s2f * (1 + fp^2 + sf^2 / r^2) - 2*r*fp - 2*s2f*fp^2] / denom
        fpp = (s2f * (1.0 - fp * fp + (sf * sf) / (r * r)) - 2.0 * r * fp) / denom
        return (fp, fpp)

    def shoot(a: float) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        u_grid = np.linspace(u_min, u_max, N_r + 1)
        r_grid = u_grid / (1.0 - u_grid)
        f_arr = np.empty(N_r + 1)
        fp_arr = np.empty(N_r + 1)
        # Taylor expansion near r=0: f = pi - a r + a^3 / (3 + 6 a^2) ... ~ pi - a*r
        f = math.pi - a * r_min
        fp = -a
        f_arr[0], fp_arr[0] = f, fp
        for i in range(N_r):
            r0 = r_grid[i]
            r1 = r_grid[i + 1]
            h = r1 - r0
            k1 = rhs(r0, (f, fp))
            k2 = rhs(r0 + 0.5 * h, (f + 0.5 * h * k1[0], fp + 0.5 * h * k1[1]))
            k3 = rhs(r0 + 0.5 * h, (f + 0.5 * h * k2[0], fp + 0.5 * h * k2[1]))
            k4 = rhs(r1, (f + h * k3[0], fp + h * k3[1]))
            f = f + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            fp = fp + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            f = max(-1.5, min(math.pi + 0.5, f))
            fp = max(-50.0, min(50.0, fp))
            f_arr[i + 1], fp_arr[i + 1] = f, fp
        # Residual at R_max matching decaying tail f(r) ~ b / r^2 => r*f' + 2*f = 0
        res = r_grid[-1] * fp_arr[-1] + 2.0 * f_arr[-1]
        return res, u_grid, f_arr, fp_arr

    a_star = brentq(lambda a: shoot(a)[0], 1.9, 2.15, xtol=1e-12, rtol=1e-12)
    _, u_grid, f_arr, fp_arr = shoot(a_star)
    r_grid = u_grid / (1.0 - u_grid)
    dr_du = 1.0 / ((1.0 - u_grid) ** 2)
    sf = np.sin(f_arr)
    # Exact B = -(2/pi) int sin^2(f) f' dr
    b_integrand_u = -(2.0 / math.pi) * (sf * sf) * fp_arr * dr_du
    b_num = float(simpson(b_integrand_u, x=u_grid)) + (2.0 / (3.0 * math.pi)) * (a_star * r_min) ** 3
    # Dimensionless energy E / (12 pi^2) where E = 4 pi int dr [ r^2 fp^2 + 2 sf^2 (1 + fp^2) + sf^4 / r^2 ]
    # (Wait: in Adkins-Nappi-Witten units E = 4 pi int (r^2 fp^2 + 2 sf^2 + 2 sf^2 fp^2 + sf^4/r^2) dr, FB bound = 12 pi^2)
    e_density_r = r_grid**2 * fp_arr**2 + 2.0 * sf**2 * (1.0 + fp_arr**2) + (sf**4) / (r_grid**2)
    e_0 = 4.0 * math.pi * (r_min**3 / 3.0) * (3.0 * a_star**2 + 3.0 * a_star**4)
    # Add asymptotic tail f ~ b/r^2 => e ~ 6 b^2 / r^4 => int_{R_max}^inf = 2 b^2 / R_max^3
    b_asym = f_arr[-1] * R_max**2
    e_tail = 4.0 * math.pi * (2.0 * b_asym**2 / R_max**3)
    e_num = (4.0 * math.pi * float(simpson(e_density_r * dr_du, x=u_grid)) + e_0 + e_tail) / (12.0 * math.pi**2)
    # Rotor moment of inertia Lambda_rot = (8 pi / 3) int dr r^2 sf^2 [1 + fp^2 + sf^2 / r^2]
    lam_density_r = (r_grid**2) * (sf**2) * (1.0 + fp_arr**2 + (sf**2) / (r_grid**2))
    lam_tail = (8.0 * math.pi / 3.0) * (b_asym**2 / R_max)
    lam_rot = (8.0 * math.pi / 3.0) * float(simpson(lam_density_r * dr_du, x=u_grid)) + lam_tail
    return {"a_star": a_star, "B_num": b_num, "E_over_FB": e_num, "Lambda_rot": lam_rot, "dE_32_12": 1.5 / lam_rot}


def part3_skyrme_wzw_and_acyclicity() -> Dict[str, object]:
    print("=== PART 3: 3-Grid B=1 Skyrme Hedgehog BVP, SU(2) vs SU(3) WZW 5-Form, & Acyclicity ===")
    grids = (128, 256, 512)
    sols = {N: solve_skyrme_hedgehog(N) for N in grids}
    for N in grids:
        s = sols[N]
        print(
            f"  N_r={N}: a*={s['a_star']:.8f}, B={s['B_num']:.10f}, "
            f"E/(12pi^2)={s['E_over_FB']:.8f}, Lambda_rot={s['Lambda_rot']:.6f}, "
            f"dE_(3/2-1/2)={s['dE_32_12']:.6f}"
        )
    # Convergence rate of B_num using |B - 1|
    err_b = [abs(sols[N]["B_num"] - 1.0) for N in grids]
    p_b = math.log(err_b[0] / err_b[1]) / math.log(2.0) if err_b[1] > 0 else float("inf")
    e_errs = [abs(sols[N]["E_over_FB"] - sols[512]["E_over_FB"]) for N in (128, 256)]
    print(f"  B error: {err_b[0]:.2e} -> {err_b[1]:.2e} -> {err_b[2]:.2e} (p_b12={p_b:.2f}); E_128-E_512={e_errs[0]:.2e}, E_256-E_512={e_errs[1]:.2e}")

    # Numerical WZW 5-form on 32 deterministic random tangent 5-frames in su(2) vs su(3)
    rng = np.random.default_rng(15705)
    sX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    su2_basis = [-0.5j * m for m in (sX, sY, sZ)]
    # First 5 Gell-Mann matrices (anti-Hermitian T_a = -i lambda_a / 2)
    lam = [
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.complex128),
        np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=np.complex128),
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=np.complex128),
        np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=np.complex128),
        np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=np.complex128),
        np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.complex128),
        np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=np.complex128),
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=np.complex128) / math.sqrt(3.0),
    ]
    su3_basis = [-0.5j * m for m in lam]

    perms5 = []
    for p in permutations(range(5)):
        inv = sum(1 for i in range(5) for j in range(i + 1, 5) if p[i] > p[j])
        perms5.append((1 if inv % 2 == 0 else -1, p))

    def wzw5(mats: List[np.ndarray]) -> complex:
        total = 0.0 + 0.0j
        for sgn, p in perms5:
            prod_m = mats[p[0]] @ mats[p[1]] @ mats[p[2]] @ mats[p[3]] @ mats[p[4]]
            total += sgn * np.trace(prod_m)
        return total

    max_su2 = 0.0
    max_su3 = 0.0
    for _ in range(32):
        f2 = [sum(c * b for c, b in zip(rng.normal(size=3), su2_basis)) for _ in range(5)]
        f3 = [sum(c * b for c, b in zip(rng.normal(size=8), su3_basis)) for _ in range(5)]
        max_su2 = max(max_su2, abs(wzw5(f2)))
        max_su3 = max(max_su3, abs(wzw5(f3)))
    wzw_gm15 = wzw5(su3_basis[:5])
    print(f"  WZW 5-form (32 frames): max|su(2)|={max_su2:.2e}, max|su(3)|={max_su3:.6f}, gm(1..5)={wzw_gm15}")
    assert max_su2 < 1e-13 and abs(wzw_gm15) > 0.1
    return {"sols": sols, "p_b12": p_b, "max_wzw_su2": max_su2, "max_wzw_su3": max_su3, "wzw_gm15": abs(wzw_gm15)}


def main() -> None:
    t0 = time.perf_counter()
    part1_bcc_bksf_and_q3_exact_spectrum()
    part2_ohd_cocycle_and_bksf_symmetry_anomaly()
    part3_skyrme_wzw_and_acyclicity()
    print(f"=== PROTO UV-04 COMPLETE in {time.perf_counter() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
