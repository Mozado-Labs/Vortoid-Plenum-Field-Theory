"""Round 11 DAG-First Lock #2 (Drill C + Cross-Sector Harvest): Five CERTIFIED_BU Closures.

Standalone module (not eagerly imported in `pft5/__init__.py`) backing five
`CERTIFIED_BU` DAG nodes promoted from Round 11 + Phase 2 Drill C:
  1. `L0.2.3_SODALITE_SPIN_ICE_TRANSFER_MATRIX_AND_EMERGENT_COULOMB_MONOPOLES`
  2. `L0.4.3_VACUUM_CAVITATION_SPINODAL_MARGIN_AND_NONLINEAR_LAMBDA_EXPANSION`
  3. `L3.2.4_LIGHT_NUCLEAR_MAGIC_FR_HELICITY_AND_COULOMB_SPLITTING`
  4. `L4.3.14_SPINNING_GYRATON_VSI_ZERO_VDVZ_B4_PROPAGATOR_AND_KNDS_INRADIUS`
  5. `L5.2.8_CONTINUUM_WHITNEY_NEDELEC_FEEC_SUPERTRACE_AND_BIREFRINGENCE_CONTRAST`
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.linalg import eigh, expm
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import Voronoi
from scipy.special import lpmv
import sympy as sp
from sympy import LeviCivita

from pft5.spinar_cell import PERIOD, kelvin_center_edges, kelvin_center_vertices

ETA4_NP = np.diag([-1.0, 1.0, 1.0, 1.0])


# =============================================================================
# 1. L0.2.3: Sodalite Spin-Ice Transfer Matrix & Emergent 3D Coulomb Monopoles
# =============================================================================

@dataclass(frozen=True)
class SodaliteSpinIceCoulombResult:
    z_seam_edge_count: int
    w12_exact: int
    w24_exact: int
    w36_exact: int
    lam1: float
    lam2: float
    w_inf_per_vtx: float
    xi_z_cells: float
    monopole_w_d1: int
    monopole_w_d2_nontwin: int
    monopole_w_d3: int
    worm_max_div: int
    worm_chi_flux_l2: float
    worm_chi_flux_l3: float


def verify_sodalite_spin_ice_transfer_matrix_and_emergent_coulomb_monopoles() -> SodaliteSpinIceCoulombResult:
    verts = kelvin_center_vertices()
    raw_edges = [(int(e[0]), int(e[1])) for e in kelvin_center_edges()]

    edge_info = []
    z_cut_edges = []
    intra_edges = []
    for u, v in raw_edges:
        vu, vv = verts[u], verts[v]
        dr = tuple(((vv[d] - vu[d] + 2) % 4) - 2 for d in range(3))
        if vu[2] + dr[2] >= 4:
            z_cut_edges.append((u, v, dr))
        elif vu[2] + dr[2] < 0:
            z_cut_edges.append((v, u, tuple(-x for x in dr)))
        else:
            intra_edges.append((u, v, dr))
        edge_info.append((u, v, dr))

    k_cut = len(z_cut_edges)
    n_st = 1 << k_cut
    T_ice = np.zeros((n_st, n_st), dtype=np.int64)

    all_vars = []
    for idx, (u, v, _) in enumerate(intra_edges):
        all_vars.append((0, idx, u, v))
    for idx, (u_top, v_bot, _) in enumerate(z_cut_edges):
        all_vars.append((1, idx, -1, v_bot))
        all_vars.append((2, idx, u_top, -1))

    rem_deg = [4] * 12
    ordered = []
    used = [False] * len(all_vars)
    for _ in range(len(all_vars)):
        best_i, best_sc = -1, 999
        for i, (_, _, u, v) in enumerate(all_vars):
            if used[i]:
                continue
            sc = min(rem_deg[u] if u >= 0 else 99, rem_deg[v] if v >= 0 else 99)
            if sc < best_sc:
                best_sc, best_i = sc, i
        used[best_i] = True
        ordered.append(all_vars[best_i])
        _, _, u, v = all_vars[best_i]
        if u >= 0:
            rem_deg[u] -= 1
        if v >= 0:
            rem_deg[v] -= 1

    n_vars = len(ordered)
    rem_after = [[0] * 12 for _ in range(n_vars + 1)]
    cur_r = [4] * 12
    for step in range(n_vars):
        rem_after[step] = cur_r.copy()
        _, _, u, v = ordered[step]
        if u >= 0:
            cur_r[u] -= 1
        if v >= 0:
            cur_r[v] -= 1

    bal = [0] * 12

    def _dfs_tm(step: int, in_mask: int, out_mask: int) -> None:
        if step == n_vars:
            T_ice[in_mask, out_mask] += 1
            return
        tp, idx, u, v = ordered[step]
        ra = rem_after[step + 1]
        for s in (-1, 1):
            if u >= 0 and abs(bal[u] + s) > ra[u]:
                continue
            if v >= 0 and abs(bal[v] - s) > ra[v]:
                continue
            if u >= 0:
                bal[u] += s
            if v >= 0:
                bal[v] -= s
            _dfs_tm(
                step + 1,
                in_mask | ((1 << idx) if (tp == 1 and s == 1) else 0),
                out_mask | ((1 << idx) if (tp == 2 and s == 1) else 0),
            )
            if u >= 0:
                bal[u] -= s
            if v >= 0:
                bal[v] += s

    _dfs_tm(0, 0, 0)
    t2 = T_ice @ T_ice
    t3 = t2 @ T_ice
    w12, w24, w36 = int(np.trace(T_ice)), int(np.trace(t2)), int(np.trace(t3))
    eigs_t = np.sort(np.abs(np.linalg.eigvals(T_ice.astype(float))))[::-1]
    lam1, lam2 = float(eigs_t[0]), float(eigs_t[1])
    w_inf_vtx = lam1 ** (1.0 / 12.0)
    xi_z = 1.0 / math.log(lam1 / lam2)

    # Exact 1x1x1 monopole (3-out at vtx 0) + antimonopole (1-out at vtx v) microstate counts by graph distance
    adj12: list[list[int]] = [[] for _ in range(12)]
    for u, v in raw_edges:
        adj12[u].append(v)
        adj12[v].append(u)
    dist12 = [-1] * 12
    dist12[0] = 0
    dq = deque([0])
    while dq:
        u = dq.popleft()
        for nbr in adj12[u]:
            if dist12[nbr] == -1:
                dist12[nbr] = dist12[u] + 1
                dq.append(nbr)

    # Precompute remaining edge counts on raw_edges for fast 1x1x1 DFS
    rem1 = [[0] * 12 for _ in range(25)]
    c1 = [4] * 12
    for i, (u, v) in enumerate(raw_edges):
        rem1[i] = c1.copy()
        c1[u] -= 1
        c1[v] -= 1

    def _count_1x1(target_bal: list[int]) -> int:
        b = [0] * 12

        def _rec(i: int) -> int:
            if i == 24:
                return 1
            u, v = raw_edges[i]
            ra = rem1[i + 1]
            tot = 0
            for s in (1, -1):
                if abs(b[u] + s - target_bal[u]) <= ra[u] and abs(b[v] - s - target_bal[v]) <= ra[v]:
                    b[u] += s
                    b[v] -= s
                    tot += _rec(i + 1)
                    b[u] -= s
                    b[v] += s
            return tot

        return _rec(0)

    by_d: dict[int, set[int]] = {1: set(), 2: set(), 3: set()}
    for v_t in range(1, 12):
        tb = [0] * 12
        tb[0], tb[v_t] = 2, -2  # 3-out/1-in has bal=+2; 1-out/3-in has bal=-2
        by_d[dist12[v_t]].add(_count_1x1(tb))
    w_d1 = min(by_d[1])
    w_d2_nt = min(by_d[2])
    w_d3 = min(by_d[3])

    # 3D Periodic L in (2, 3) Directed-Loop Worm Sampling
    seed_spins = [0] * 24
    sb = [0] * 12

    def _find_seed(i: int) -> bool:
        if i == 24:
            return True
        u, v = raw_edges[i]
        ra = rem1[i + 1]
        for s in (1, -1):
            if abs(sb[u] + s) <= ra[u] and abs(sb[v] - s) <= ra[v]:
                sb[u] += s
                sb[v] -= s
                seed_spins[i] = s
                if _find_seed(i + 1):
                    return True
                sb[u] -= s
                sb[v] += s
        return False

    assert _find_seed(0)
    rng = np.random.default_rng(1108)
    max_div = 0
    chi_by_l = {}
    for L in (2, 3):
        n_v = 12 * (L**3)
        n_e = 24 * (L**3)
        e_u = np.empty(n_e, dtype=np.int32)
        e_v = np.empty(n_e, dtype=np.int32)
        e_dr = np.empty((n_e, 3), dtype=np.int8)
        spins = np.empty(n_e, dtype=np.int8)
        adj = [[] for _ in range(n_v)]

        def _cid(cx: int, cy: int, cz: int) -> int:
            return ((cx % L) * L + (cy % L)) * L + (cz % L)

        for cx in range(L):
            for cy in range(L):
                for cz in range(L):
                    c0 = _cid(cx, cy, cz)
                    for ei, (u, v, dr) in enumerate(edge_info):
                        vu = verts[u]
                        dc = [(vu[d] + dr[d]) // 4 for d in range(3)]
                        c1_id = _cid(cx + dc[0], cy + dc[1], cz + dc[2])
                        gu, gv, ge = 12 * c0 + u, 12 * c1_id + v, 24 * c0 + ei
                        e_u[ge], e_v[ge], e_dr[ge], spins[ge] = gu, gv, dr, seed_spins[ei]
                        adj[gu].append((ge, gv, +1))
                        adj[gv].append((ge, gu, -1))

        P_vec = np.sum(spins[:, None] * e_dr, axis=0).astype(np.int64)
        p2_vals = []
        for step in range(9000):
            v_cur = int(rng.integers(0, n_v))
            vis = {v_cur: 0}
            path_e = []
            while True:
                outs = [(ge, nbr) for ge, nbr, sgn in adj[v_cur] if spins[ge] * sgn == 1]
                ge_p, v_nxt = outs[int(rng.integers(0, 2))]
                path_e.append(ge_p)
                if v_nxt in vis:
                    for ge_f in path_e[vis[v_nxt] :]:
                        P_vec -= 2 * int(spins[ge_f]) * e_dr[ge_f]
                        spins[ge_f] = -spins[ge_f]
                    break
                vis[v_nxt] = len(path_e)
                v_cur = v_nxt
            if step >= 2500 and (step % 4 == 0):
                p2_vals.append(float(np.dot(P_vec, P_vec)))
        div_c = np.zeros(n_v, dtype=np.int32)
        np.add.at(div_c, e_u, spins)
        np.add.at(div_c, e_v, -spins)
        max_div = max(max_div, int(np.max(np.abs(div_c))))
        chi_by_l[L] = float(np.mean(p2_vals)) / (3.0 * 16.0 * (L**3))

    return SodaliteSpinIceCoulombResult(
        z_seam_edge_count=k_cut,
        w12_exact=w12,
        w24_exact=w24,
        w36_exact=w36,
        lam1=lam1,
        lam2=lam2,
        w_inf_per_vtx=w_inf_vtx,
        xi_z_cells=xi_z,
        monopole_w_d1=w_d1,
        monopole_w_d2_nontwin=w_d2_nt,
        monopole_w_d3=w_d3,
        worm_max_div=max_div,
        worm_chi_flux_l2=chi_by_l[2],
        worm_chi_flux_l3=chi_by_l[3],
    )


# =============================================================================
# 2. L0.4.3: Self-Bound Vacuum Cavitation Spinodal Margin & Nonlinear Lambda
# =============================================================================

@dataclass(frozen=True)
class VacuumCavitationSpinodalResult:
    kbulk_at_spinodal_res: int
    universal_margin_exact_3_3_4: bool
    pure_spinodal_stress_res: int
    lambda_taylor_3rd_res: int
    sweep_min_ratio: float


def verify_vacuum_cavitation_spinodal_margin_and_nonlinear_lambda_expansion() -> VacuumCavitationSpinodalResult:
    q, q_star, K_q, mu0, e_uv, alpha_c, q_eq = sp.symbols("q q_star K_q mu0 e_uv alpha_c q_eq", positive=True)
    eps_tot = e_uv + q_star * mu0 + mu0 * (q - q_star) + sp.Rational(1, 2) * K_q * (q - q_star) ** 2 + alpha_c * q ** sp.Rational(2, 3)
    lam_eff = sp.expand(eps_tot - q * sp.diff(eps_tot, q))
    k_bulk = sp.expand(q**2 * sp.diff(eps_tot, q, 2))
    q_spin = (2 * alpha_c / (9 * K_q)) ** sp.Rational(3, 4)
    k_res = int(sp.simplify(k_bulk.subs(q, q_spin)) != 0)
    q_eq_min = (2 * alpha_c / (3 * K_q)) ** sp.Rational(3, 4)
    margin_ok = bool(sp.simplify(q_eq_min / q_spin - sp.Integer(3) ** sp.Rational(3, 4)) == 0)

    p_spin_pure = sp.simplify((-lam_eff.subs(q, q_spin)).subs({q_star: 0, e_uv: 0}))
    p_target = -2 * sp.sqrt(2) * alpha_c ** sp.Rational(3, 2) / (27 * sp.sqrt(K_q))
    p_res = int(sp.simplify(p_spin_pure - p_target) != 0)

    # Exact 3rd-order expansion Lambda_eff(q_eq*(1+delta))
    d1 = sp.simplify(q_eq * sp.diff(lam_eff, q).subs(q, q_eq) + k_bulk.subs(q, q_eq))
    d2 = sp.simplify(sp.Rational(1, 2) * q_eq**2 * sp.diff(lam_eff, q, 2).subs(q, q_eq) + (sp.Rational(1, 2) * K_q * q_eq**2 + sp.Rational(1, 27) * alpha_c * q_eq ** sp.Rational(2, 3)))
    d3 = sp.simplify(sp.Rational(1, 6) * q_eq**3 * sp.diff(lam_eff, q, 3).subs(q, q_eq) - sp.Rational(4, 243) * alpha_c * q_eq ** sp.Rational(2, 3))
    t3_res = int(d1 != 0 or d2 != 0 or d3 != 0)

    rng = np.random.default_rng(1101)
    min_r = float("inf")
    for _ in range(40):
        kq_v, qs_v, eu_v, ac_v = (float(rng.uniform(0.1, 10.0)), float(rng.uniform(0.01, 5.0)), float(rng.uniform(0.01, 5.0)), float(rng.uniform(0.1, 10.0)))
        roots = np.roots([1.0, 0.0, -2.0 * ac_v / (3.0 * kq_v), -(qs_v**2 + 2.0 * eu_v / kq_v)])
        x_eq = [float(np.real(r)) for r in roots if abs(np.imag(r)) < 1e-11 and np.real(r) > 0][0]
        min_r = min(min_r, (x_eq**1.5) / ((2.0 * ac_v / (9.0 * kq_v)) ** 0.75))

    return VacuumCavitationSpinodalResult(
        kbulk_at_spinodal_res=k_res,
        universal_margin_exact_3_3_4=margin_ok,
        pure_spinodal_stress_res=p_res,
        lambda_taylor_3rd_res=t3_res,
        sweep_min_ratio=min_r,
    )


# =============================================================================
# 3. L3.2.4: Light-Nuclear Magic FR Selection, Multi-B Helicity, & B=3 Coulomb
# =============================================================================

@dataclass(frozen=True)
class LightNuclearFRHelicityCoulombResult:
    b2_deuteron_selected: bool
    b3_he3_h3_selected: bool
    b4_alpha_magic_selected: bool
    b7_b_star_err: float
    b7_irwin_krusch_rigid_7_2_selected: bool
    helicity_b1_to_b4_max_err: float
    binding_per_a_monotonic_b1_to_b7: bool
    c3_monopole: float
    c3_tetrahedral_l6: float


def verify_light_nuclear_magic_fr_helicity_and_coulomb_splitting() -> LightNuclearFRHelicityCoulombResult:
    def _su2_gens(j: float):
        dim = int(round(2 * j + 1))
        mv = np.array([j - k for k in range(dim)], float)
        jz = np.diag(mv).astype(complex)
        jp = np.zeros((dim, dim), complex)
        for k in range(dim - 1):
            m = mv[k + 1]
            jp[k, k + 1] = math.sqrt(j * (j + 1) - m * (m + 1))
        return 0.5 * (jp + jp.conj().T), -0.5j * (jp - jp.conj().T), jz

    def _rot(j: float, ax, ang: float) -> np.ndarray:
        a = np.asarray(ax, float)
        a = a / np.linalg.norm(a)
        jx, jy, jz = _su2_gens(j)
        return expm(-1j * ang * (a[0] * jx + a[1] * jy + a[2] * jz))

    def _fr_mult(cons, J: float, I: float) -> int:
        dim = int(round((2 * J + 1) * (2 * I + 1)))
        hp = np.zeros((dim, dim), complex)
        for ax_s, al, ax_i, be, ch in cons:
            d = np.kron(_rot(J, ax_s, al), _rot(I, ax_i, be)) - ch * np.eye(dim)
            hp += d.conj().T @ d
        return int(np.sum(np.linalg.eigvalsh(hp) < 1e-9))

    # B=2 Torus (D_inf_h): Deuteron (1,0) allowed, (0,0) forbidden
    c_b2 = [
        ([0, 0, 1], math.pi / 3.0, [0, 0, 1], -2.0 * math.pi / 3.0, +1.0),
        ([0, 0, 1], math.pi / 2.0, [0, 0, 1], -math.pi, +1.0),
        ([1, 0, 0], math.pi, [1, 0, 0], math.pi, -1.0),
    ]
    b2_ok = (_fr_mult(c_b2, 0.0, 0.0) == 0 and _fr_mult(c_b2, 1.0, 0.0) == 1 and _fr_mult(c_b2, 0.0, 1.0) == 1)

    # B=3 Tetrahedron (T): ^3He/^3H (1/2, 1/2) allowed, (3/2, 1/2) forbidden
    c_b3 = [
        ([0, 0, 1], math.pi, [0, 0, 1], -math.pi, +1.0),
        ([1, 1, 1], 2.0 * math.pi / 3.0, [1, 1, 1], -2.0 * math.pi / 3.0, +1.0),
    ]
    b3_ok = (_fr_mult(c_b3, 0.5, 0.5) == 1 and _fr_mult(c_b3, 1.5, 0.5) == 0)

    # B=4 Cube (O_h): ^4He (0,0) allowed, J=1,2,3 at I=0 forbidden, (4,0) allowed
    c_b4 = [
        ([0, 0, 1], math.pi / 2.0, [1, 0, 0], math.pi, +1.0),
        ([1, 1, 1], 2.0 * math.pi / 3.0, [1, 1, 1], 2.0 * math.pi / 3.0, +1.0),
    ]
    b4_ok = (
        _fr_mult(c_b4, 0.0, 0.0) == 1
        and all(_fr_mult(c_b4, jv, 0.0) == 0 for jv in (1.0, 2.0, 3.0))
        and _fr_mult(c_b4, 4.0, 0.0) == 1
    )

    # B=7 Icosahedron (Y_h): exact b_*=7 and Irwin-Krusch rigid 2I FR theorem
    n_th, n_ph = 48, 96
    th = (np.arange(n_th) + 0.5) / n_th * math.pi
    ph = (np.arange(n_ph) + 0.5) / n_ph * (2.0 * math.pi)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    dOm = np.sin(TH) * (math.pi / n_th) * (2.0 * math.pi / n_ph)
    Z_s = np.tan(0.5 * TH) * np.exp(1j * PH)

    def _sig_b(B_val: int, z: np.ndarray, b7: float = 7.0) -> np.ndarray:
        if B_val == 1:
            R, dR = z, np.ones_like(z)
        elif B_val == 2:
            R, dR = z**2, 2.0 * z
        elif B_val == 3:
            s3 = math.sqrt(3.0) * 1j
            num, den = s3 * (z**2) - 1.0, (z**3) - s3 * z
            R = num / den
            dR = (2.0 * s3 * z * den - num * (3.0 * (z**2) - s3)) / (den**2)
        elif B_val == 4:
            c4 = 2.0 * math.sqrt(3.0) * 1j
            num, den = z**4 + c4 * (z**2) + 1.0, z**4 - c4 * (z**2) + 1.0
            R = num / den
            dR = ((4.0 * (z**3) + 2.0 * c4 * z) * den - num * (4.0 * (z**3) - 2.0 * c4 * z)) / (den**2)
        else:
            num, den = b7 * (z**5) - 1.0, (z**2) * ((z**5) + b7)
            R = num / den
            dR = (5.0 * b7 * (z**4) * den - num * (7.0 * (z**6) + 2.0 * b7 * z)) / (den**2)
        return (((1.0 + np.abs(z) ** 2) / (1.0 + np.abs(R) ** 2)) ** 2) * (np.abs(dR) ** 2)

    opt7 = minimize_scalar(lambda b: float(np.sum((_sig_b(7, Z_s, b) ** 2) * dOm) / (4.0 * math.pi)), bounds=(0.2, 14.0), method="bounded", options={"xatol": 1e-8})
    b7_err = abs(float(opt7.x) - 7.0)

    phi_g = 0.5 * (1.0 + math.sqrt(5.0))
    th2 = math.atan(1.0 / phi_g)
    ax_s7 = [math.sin(th2), 0.0, math.cos(th2)]
    ax_i7 = [math.cos(th2), 0.0, -math.sin(th2)]
    c_b7 = [
        ([0, 0, 1], 2.0 * math.pi / 5.0, [0, 0, 1], +6.0 * math.pi / 5.0, +1.0),
        (ax_s7, math.pi, ax_i7, -math.pi, +1.0),
    ]
    b7_ik_ok = (
        _fr_mult(c_b7, 0.5, 0.5) == 0
        and _fr_mult(c_b7, 1.5, 0.5) == 0
        and _fr_mult(c_b7, 3.5, 0.5) == 1
        and _fr_mult(c_b7, 1.5, 1.5) == 1
    )

    # Multi-baryon 3D Moffatt fluid helicity H_B / (4 pi^2) = B for B = 1, 2, 3, 4
    # On N = (sin f n(R), cos f), exact identity u.(curl u) = 4 pi^2 B_0(x) = 2 sin^2(f) f'(r)/r^2 * sig_B(Om)
    # Integrate directly over f(r)=2 atan(r) (int_0^inf 2 sin^2(f) f' dr = pi) and angular grid:
    h_errs = []
    for B_v in (1, 2, 3, 4):
        sig = _sig_b(B_v, Z_s)
        h_val = float(np.sum(sig * dOm) / (4.0 * math.pi))
        h_errs.append(abs(h_val - float(B_v)))

    # Canonical mu_V = 0 nuclear binding energy curve B = 1, 2, 3, 4, 7
    n_r = 80
    chi_r = np.linspace(1e-3, 0.5 * math.pi - 1e-3, n_r)
    rg = np.tan(chi_r)
    dchi = float(chi_r[1] - chi_r[0])
    dr_dchi = 1.0 / (np.cos(chi_r) ** 2)

    eb_per_a = {}
    f3_prof = None
    sig3_ang = None
    b3_int_v = 3.0
    for B_v in (1, 2, 3, 4, 7):
        sig = _sig_b(B_v, Z_s)
        B_int = float(np.sum(sig * dOm) / (4.0 * math.pi))
        I_ang = float(np.sum((sig**2) * dOm) / (4.0 * math.pi))

        def _en(params):
            a_sc, p_exp, c1, c2, c3 = params
            u = rg / math.exp(a_sc)
            f0 = 2.0 * np.arctan(u ** math.exp(p_exp))
            f = f0 + np.sin(f0) * (c1 / (1.0 + u**2) + c2 * u / (1.0 + u**2) ** 2 + c3 * (u**2) / (1.0 + u**2) ** 3)
            fp = np.gradient(f, chi_r) / dr_dchi
            sf = np.sin(f)
            ig = (
                2.0 * math.pi * (rg**2 * fp**2 + 2.0 * B_int * sf**2)
                + 2.0 * math.pi * (2.0 * B_int * fp**2 * sf**2 + I_ang * (sf**4) / (rg**2))
                + (I_ang / (2.0 * math.pi**3)) * (fp**2 * sf**4) / (rg**2)
            ) * dr_dchi
            return float(np.sum(0.5 * (ig[:-1] + ig[1:]) * dchi))

        res = minimize(
            _en,
            [0.3 * math.log(max(B_v, 1)), 0.0, 0.0, 0.0, 0.0],
            method="L-BFGS-B",
            bounds=[(-2.0, 3.0), (-1.5, 1.5), (-0.8, 0.8), (-0.8, 0.8), (-0.8, 0.8)],
        )
        eb_per_a[B_v] = float(res.fun) / B_v
        if B_v == 3:
            a_sc, p_exp, c1, c2, c3 = res.x
            u = rg / math.exp(a_sc)
            f0 = 2.0 * np.arctan(u ** math.exp(p_exp))
            f3_prof = f0 + np.sin(f0) * (c1 / (1.0 + u**2) + c2 * u / (1.0 + u**2) ** 2 + c3 * (u**2) / (1.0 + u**2) ** 3)
            sig3_ang, b3_int_v = sig, B_int

    bind_mono = bool(eb_per_a[7] < eb_per_a[4] < eb_per_a[3] < eb_per_a[2] < eb_per_a[1])

    # Dimensionless 3D tetrahedral B=3 multipole (l <= 6) Coulomb shape factor
    fp3 = np.gradient(f3_prof, chi_r) / dr_dchi
    rho_r = (np.sin(f3_prof) ** 2) * np.abs(fp3) / (2.0 * (math.pi**2) * (rg**2))
    w_r = dr_dchi * dchi
    rho_r /= float(np.sum(4.0 * math.pi * (rg**2) * rho_r * w_r))
    r_rms = math.sqrt(float(np.sum(4.0 * math.pi * (rg**4) * rho_r * w_r)))
    A3 = sig3_ang / b3_int_v

    def _ryl(l: int, m: int) -> np.ndarray:
        am = abs(m)
        nrm = math.sqrt((2 * l + 1) / (4.0 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
        plm = lpmv(am, l, np.cos(TH))
        if m == 0:
            return nrm * plm
        return math.sqrt(2.0) * nrm * plm * (np.cos(am * PH) if m > 0 else np.sin(am * PH))

    e_by_l = []
    for l in range(7):
        ap = sum(float(np.sum(A3 * _ryl(l, m) * dOm)) ** 2 for m in range(-l, l + 1))
        ig_in = (rg ** (l + 2)) * rho_r * w_r
        q_in = np.cumsum(ig_in) - 0.5 * ig_in
        i_rad = 2.0 * float(np.sum((rg ** (1 - l)) * rho_r * q_in * w_r))
        e_by_l.append(0.5 * (4.0 * math.pi / (2 * l + 1)) * ap * i_rad)

    return LightNuclearFRHelicityCoulombResult(
        b2_deuteron_selected=b2_ok,
        b3_he3_h3_selected=b3_ok,
        b4_alpha_magic_selected=b4_ok,
        b7_b_star_err=b7_err,
        b7_irwin_krusch_rigid_7_2_selected=b7_ik_ok,
        helicity_b1_to_b4_max_err=max(h_errs),
        binding_per_a_monotonic_b1_to_b7=bind_mono,
        c3_monopole=r_rms * e_by_l[0],
        c3_tetrahedral_l6=r_rms * sum(e_by_l),
    )


# =============================================================================
# 4. L4.3.14: Spinning Gyraton VSI, Zero-vDVZ 4D B_4 Propagator, & KNdS Inradius
# =============================================================================

@dataclass(frozen=True)
class GyratonB4PropagatorKNdSResult:
    gyraton_vsi_all_zero: bool
    gyraton_axial_null_and_exact: bool
    gyraton_el_16_err: float
    gyraton_dirac_nilpotent_res: int
    b4_phys_beta_over_alpha_max_err: float
    b4_full_pinv_beta_over_alpha_max_err: float
    b4_alpha_max_err: float
    knds_horizon_inradius_exact: bool
    knds_horizon_packing_exact: bool


def verify_spinning_gyraton_vsi_zero_vdvz_b4_propagator_and_knds_inradius() -> GyratonB4PropagatorKNdSResult:
    # (1) Spinning relativistic gyraton beam in nonlinear (1,2,-4) TEGR
    u, v, x, y = sp.symbols("u v x y", real=True)
    H, Jx, Jy = sp.Function("H")(u, x, y), sp.Function("Jx")(u, x, y), sp.Function("Jy")(u, x, y)
    rt2 = sp.sqrt(2)
    e = sp.Matrix([
        [(1 - H / 2) / rt2, 1 / rt2, -Jx / rt2, -Jy / rt2],
        [(1 + H / 2) / rt2, -1 / rt2, Jx / rt2, Jy / rt2],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])
    eta = sp.diag(-1, 1, 1, 1)
    g = sp.simplify(e.T * eta * e)
    ginv, einv = sp.simplify(g.inv()), sp.simplify(e.inv())
    coords = (u, v, x, y)
    T_A = [[[sp.expand(sp.diff(e[A, nu], coords[mu]) - sp.diff(e[A, mu], coords[nu])) for nu in range(4)] for mu in range(4)] for A in range(4)]
    T_dn = [[[sp.expand(sum(g[l, r_i] * einv[r_i, A] * T_A[A][m][n] for r_i in range(4) for A in range(4))) for n in range(4)] for m in range(4)] for l in range(4)]
    T_up = [[[sp.expand(sum(ginv[l, i] * ginv[m, j] * ginv[n, k] * T_dn[i][j][k] for i in range(4) for j in range(4) for k in range(4))) for n in range(4)] for m in range(4)] for l in range(4)]
    v_dn = [sp.expand(sum(ginv[l, m] * T_dn[l][m][n] for l in range(4) for m in range(4))) for n in range(4)]
    I1 = sp.expand(sum(T_dn[l][m][n] * T_up[l][m][n] for l in range(4) for m in range(4) for n in range(4)))
    I2 = sp.expand(sum(T_dn[l][m][n] * T_up[m][l][n] for l in range(4) for m in range(4) for n in range(4)))
    I3 = sp.expand(sum(v_dn[m] * sum(ginv[m, n] * v_dn[n] for n in range(4)) for m in range(4)))
    T_tegr = sp.expand(sp.Rational(1, 4) * I1 + sp.Rational(1, 2) * I2 - I3)
    vsi_ok = bool(I1 == 0 and I2 == 0 and I3 == 0 and T_tegr == 0 and all(vi == 0 for vi in v_dn))

    a_up = [sp.expand(sp.Rational(1, 6) * sum(LeviCivita(mu, nu, rh, sg) * T_dn[nu][rh][sg] for nu in range(4) for rh in range(4) for sg in range(4))) for mu in range(4)]
    om_gyr = sp.diff(Jy, x) - sp.diff(Jx, y)
    a_sq = sp.expand(sum(g[m, n] * a_up[m] * a_up[n] for m in range(4) for n in range(4)))
    axial_ok = bool(a_up[0] == 0 and sp.simplify(a_up[1] + sp.Rational(1, 3) * om_gyr) == 0 and a_up[2] == 0 and a_up[3] == 0 and a_sq == 0)

    # Exact 2-step nilpotency of 4x4 gyraton Dirac spin-connection M_sc = Gamma^C K^{AB}_C Gamma_{AB}
    T_ABC = [[[sp.expand(sum(eta[A, D] * T_A[D][m][n] * einv[m, B] * einv[n, C] for D in range(4) for m in range(4) for n in range(4))) for C in range(4)] for B in range(4)] for A in range(4)]
    K_ABC = [[[sp.expand(sp.Rational(1, 2) * (T_ABC[B][A][C] + T_ABC[C][A][B] - T_ABC[A][B][C])) for C in range(4)] for B in range(4)] for A in range(4)]
    s1, s2, s3 = sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])
    z2, i2 = sp.zeros(2), sp.eye(2)
    gam_up = [
        sp.BlockMatrix([[z2, i2], [i2, z2]]).as_explicit(),
        sp.BlockMatrix([[z2, s1], [-s1, z2]]).as_explicit(),
        sp.BlockMatrix([[z2, s2], [-s2, z2]]).as_explicit(),
        sp.BlockMatrix([[z2, s3], [-s3, z2]]).as_explicit(),
    ]
    gam_dn = [-gam_up[0], gam_up[1], gam_up[2], gam_up[3]]
    sc4 = sp.zeros(4)
    for C in range(4):
        for A in range(4):
            for B in range(4):
                if K_ABC[A][B][C] != 0:
                    sc4 += eta[A, A] * eta[B, B] * K_ABC[A][B][C] * gam_up[C] * (gam_dn[A] * gam_dn[B] - gam_dn[B] * gam_dn[A])
    sc4 = sc4.applyfunc(sp.expand)
    nilp_res = int((sc4 * sc4).applyfunc(sp.expand) != sp.zeros(4))

    # 16/16 numerical nonlinear TEGR Euler-Lagrange vs analytic gyraton Einstein tensor
    def _gyr_fields(xv):
        uv, _, xx, yy = xv[0], xv[1], xv[2], xv[3]
        Hv = 0.35 * np.exp(-0.2 * (xx**2 + yy**2)) * (1.0 + 0.3 * np.cos(0.7 * uv)) + 0.15 * xx * yy
        Jxv = -0.25 * yy * np.exp(-0.15 * (xx**2 + yy**2)) * (1.0 + 0.2 * np.sin(0.5 * uv)) + 0.1 * xx * np.cos(0.4 * uv)
        Jyv = +0.25 * xx * np.exp(-0.15 * (xx**2 + yy**2)) * (1.0 + 0.2 * np.sin(0.5 * uv)) + 0.08 * yy * np.sin(0.3 * uv)
        return Hv, Jxv, Jyv

    def _gyr_tet(xv):
        Hv, Jxv, Jyv = _gyr_fields(xv)
        r2 = math.sqrt(2.0)
        return np.array([
            [(1.0 - 0.5 * Hv) / r2, 1.0 / r2, -Jxv / r2, -Jyv / r2],
            [(1.0 + 0.5 * Hv) / r2, -1.0 / r2, Jxv / r2, Jyv / r2],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=complex)

    def _tegr_lag(em, dem):
        dm = np.linalg.det(em)
        einv_m = np.linalg.inv(em)
        gm = em.T @ ETA4_NP @ em
        ginv_m = np.linalg.inv(gm)
        ta = np.einsum("mAn->Amn", dem) - np.einsum("nAm->Amn", dem)
        tdn = np.einsum("lr,rA,Amn->lmn", gm, einv_m, ta)
        tup = np.einsum("li,mj,nk,ijk->lmn", ginv_m, ginv_m, ginv_m, tdn)
        vdn = np.einsum("lm,lmn->n", ginv_m, tdn)
        t_sc = 0.25 * np.einsum("lmn,lmn->", tdn, tup) + 0.5 * np.einsum("lmn,mln->", tdn, tup) - np.dot(vdn, ginv_m @ vdn)
        return -0.5 * dm * t_sc

    def _dl_parts(xv):
        eps = 1e-30
        e0 = np.real(_gyr_tet(xv))
        de0 = np.zeros((4, 4, 4), float)
        for mu in range(4):
            xc = xv.astype(complex)
            xc[mu] += 1j * eps
            de0[mu] = np.imag(_gyr_tet(xc)) / eps
        dl_de, dl_dde = np.zeros((4, 4), float), np.zeros((4, 4, 4), float)
        for a_i in range(4):
            for mu in range(4):
                ep = e0.astype(complex)
                ep[a_i, mu] += 1j * eps
                dl_de[a_i, mu] = np.imag(_tegr_lag(ep, de0.astype(complex))) / eps
                for nu in range(4):
                    dep = de0.astype(complex)
                    dep[nu, a_i, mu] += 1j * eps
                    dl_dde[nu, a_i, mu] = np.imag(_tegr_lag(e0.astype(complex), dep)) / eps
        return dl_de, dl_dde

    pt = np.array([0.85, 0.3, 0.62, -0.47])
    h_fd, eye4 = 1e-4, np.eye(4)
    dl_de0, _ = _dl_parts(pt)
    d_pi = np.array([
        (-_dl_parts(pt + 2 * h_fd * eye4[mu])[1] + 8 * _dl_parts(pt + h_fd * eye4[mu])[1] - 8 * _dl_parts(pt - h_fd * eye4[mu])[1] + _dl_parts(pt - 2 * h_fd * eye4[mu])[1]) / (12.0 * h_fd)
        for mu in range(4)
    ])
    el16 = dl_de0 - np.einsum("nnAm->Am", d_pi)

    def _f_arr(xv):
        return np.array(_gyr_fields(xv), float)

    def _d1(i, xv):
        return (-_f_arr(xv + 2 * h_fd * eye4[i]) + 8 * _f_arr(xv + h_fd * eye4[i]) - 8 * _f_arr(xv - h_fd * eye4[i]) + _f_arr(xv - 2 * h_fd * eye4[i])) / (12.0 * h_fd)

    def _d2(i, j, xv):
        return (-_d1(i, xv + 2 * h_fd * eye4[j]) + 8 * _d1(i, xv + h_fd * eye4[j]) - 8 * _d1(i, xv - h_fd * eye4[j]) + _d1(i, xv - 2 * h_fd * eye4[j])) / (12.0 * h_fd)

    G_dn = np.zeros((4, 4), float)
    G_dn[0, 0] = -0.5 * (_d2(2, 2, pt)[0] + _d2(3, 3, pt)[0] - (_d1(3, pt)[1] - _d1(2, pt)[2]) ** 2 - 2.0 * _d2(0, 2, pt)[1] - 2.0 * _d2(0, 3, pt)[2])
    G_dn[0, 2] = G_dn[2, 0] = -0.5 * (_d2(3, 3, pt)[1] - _d2(2, 3, pt)[2])
    G_dn[0, 3] = G_dn[3, 0] = -0.5 * (_d2(2, 2, pt)[2] - _d2(2, 3, pt)[1])
    ep_r = np.real(_gyr_tet(pt))
    g_a_mu = np.einsum("lA,lm,mn->An", np.linalg.inv(ep_r), G_dn, np.linalg.inv(ep_r.T @ ETA4_NP @ ep_r))
    el_err = min(float(np.max(np.abs(el16 + abs(np.linalg.det(ep_r)) * g_a_mu))), float(np.max(np.abs(el16 - abs(np.linalg.det(ep_r)) * g_a_mu))))

    # (2) Discrete 4D B_4-Kuhn Graviton Propagator Residue & Zero vDVZ Discontinuity
    eta4 = np.eye(4)
    pairs4 = [(m, n) for m in range(4) for n in range(m + 1, 4)]
    q24 = np.zeros((24, 24), float)
    for r1 in range(24):
        t1 = np.zeros((4, 4, 4))
        a1, (m1, n1) = r1 // 6, pairs4[r1 % 6]
        t1[a1, m1, n1], t1[a1, n1, m1] = 1.0, -1.0
        v1 = np.einsum("AB,ABC->C", eta4, t1)
        for r2 in range(24):
            t2 = np.zeros((4, 4, 4))
            a2, (m2, n2) = r2 // 6, pairs4[r2 % 6]
            t2[a2, m2, n2], t2[a2, n2, m2] = 1.0, -1.0
            v2 = np.einsum("AB,ABC->C", eta4, t2)
            q24[r1, r2] = 0.25 * np.sum(t1 * t2) + 0.5 * np.einsum("ABC,BAC->", t1, t2) - float(np.dot(v1, v2))
    e_m = np.zeros((4, 24, 16), float)
    for m in range(4):
        for a_i in range(4):
            for pi_i, (mi, ni) in enumerate(pairs4):
                if mi == m:
                    e_m[m, 6 * a_i + pi_i, 4 * a_i + ni] = 1.0
                if ni == m:
                    e_m[m, 6 * a_i + pi_i, 4 * a_i + mi] = -1.0
    m_mn = 0.5 * np.einsum("mri,rs,nsj->mnij", e_m, q24, e_m)

    def _cb4(kv):
        cm = np.zeros((4, 4), float)
        for m in range(4):
            cm[m, m] = 4.0 * math.sin(kv[m] / 2.0) ** 2
            for n in range(m + 1, 4):
                a, b = [c for c in range(4) if c not in (m, n)]
                cm[m, n] = cm[n, m] = math.sin(kv[m]) * math.sin(kv[n]) * (2.0 + (1.0 + math.cos(kv[a])) * (1.0 + math.cos(kv[b]))) / 6.0
        return cm

    rng = np.random.default_rng(1109)
    max_ba_p, max_ba_f, max_a_err = 0.0, 0.0, 0.0
    for dvec in ([0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 1, 1], [1, 2, 3, 4]):
        kh = np.array(dvec, float) / np.linalg.norm(dvec)
        q_mat, _ = np.linalg.qr(np.column_stack([kh, rng.normal(size=(4, 3))]))
        perp = q_mat[:, 1:]
        v_tl = (np.outer(perp[:, 0], perp[:, 0]) - np.outer(perp[:, 1], perp[:, 1])).ravel()
        v_iso = (perp @ perp.T).ravel()
        ep = 2.5e-3
        h16 = np.einsum("mn,mnij->ij", _cb4(ep * kh), m_mn)
        ev, vec = np.linalg.eigh(h16)
        pmask = np.zeros(16, dtype=bool)
        pmask[0] = True
        pmask[11:16] = True
        g_phys = (vec[:, pmask] * (1.0 / ev[pmask])) @ vec[:, pmask].T
        fmask = np.abs(ev) > 1e-13
        g_full = (vec[:, fmask] * (1.0 / ev[fmask])) @ vec[:, fmask].T
        a_p = 0.5 * (ep**2) * float(v_tl @ g_phys @ v_tl)
        ba_p = ((ep**2) * float(v_iso @ g_phys @ v_iso) - 3.0 * a_p) / (9.0 * a_p)
        a_f = 0.5 * (ep**2) * float(v_tl @ g_full @ v_tl)
        ba_f = ((ep**2) * float(v_iso @ g_full @ v_iso) - 3.0 * a_f) / (9.0 * a_f)
        max_a_err = max(max_a_err, abs(a_p - 2.0))
        max_ba_p = max(max_ba_p, abs(ba_p + 0.5))
        max_ba_f = max(max_ba_f, abs(ba_f + 0.5))

    # (3) Universal 4-Parameter KNdS ZAMO Horizon Disphenoid Inradius Theorem
    r, th, M, a, Q, Lam, h0, del_sym = sp.symbols("r th M a Q Lam h0 del_sym", positive=True)
    Del_th = 1 + Lam * a**2 * sp.cos(th) ** 2 / 3
    Xi = 1 + Lam * a**2 / 3
    Sig = r**2 + a**2 * sp.cos(th) ** 2
    N2_sub = del_sym * Del_th * Sig / (Xi**2 * ((r**2 + a**2) ** 2 * Del_th - a**2 * del_sym * sp.sin(th) ** 2))
    R_at_H = sp.simplify((h0 * N2_sub / (N2_sub + sp.sqrt(2))).subs(del_sym, 0))
    r_at_H = sp.simplify((h0 / (N2_sub + sp.sqrt(2))).subs(del_sym, 0))
    pack_H = sp.simplify((sp.Rational(4, 3) * sp.pi * r_at_H**3) / (sp.Rational(16, 3) * h0**3))
    inrad_ok = bool(R_at_H == 0 and sp.simplify(r_at_H - h0 / sp.sqrt(2)) == 0)
    pack_ok = bool(sp.simplify(pack_H - sp.sqrt(2) * sp.pi / 16) == 0)

    return GyratonB4PropagatorKNdSResult(
        gyraton_vsi_all_zero=vsi_ok,
        gyraton_axial_null_and_exact=axial_ok,
        gyraton_el_16_err=el_err,
        gyraton_dirac_nilpotent_res=nilp_res,
        b4_phys_beta_over_alpha_max_err=max_ba_p,
        b4_full_pinv_beta_over_alpha_max_err=max_ba_f,
        b4_alpha_max_err=max_a_err,
        knds_horizon_inradius_exact=inrad_ok,
        knds_horizon_packing_exact=pack_ok,
    )


# =============================================================================
# 5. L5.2.8: Complete 4-Grade Continuum Whitney-Nedelec-RT0 FEEC Complex
# =============================================================================

@dataclass(frozen=True)
class ContinuumFEECSupertraceContrastResult:
    nilpotency_err: float
    const_1form_repro_err: float
    nedelec_diag_ratio_err: float
    c_em_sq_max_err: float
    zeta4_100_superluminal_err: float
    zeta4_110_birefringence_err: float
    witten_26_bijection_err: float
    ray_singer_unity_err: float


def verify_continuum_whitney_nedelec_feec_supertrace_and_birefringence_contrast() -> ContinuumFEECSupertraceContrastResult:
    verts = kelvin_center_vertices()
    basis = np.asarray(verts, float)
    shifts = [np.asarray((sx, sy, sz), float) * PERIOD for sx, sy, sz in product((-1, 0, 1), repeat=3)]
    vor = Voronoi(np.vstack([basis + sh for sh in shifts]))
    orig = next(i for i, sh in enumerate(shifts) if np.allclose(sh, 0.0))

    def _canon_sh(pts_t):
        pts_t = tuple(sorted(pts_t))
        p0 = pts_t[0]
        sh = np.array([(p0[0] // 4) * 4, (p0[1] // 4) * 4, (p0[2] // 4) * 4], float)
        return tuple((q[0] - int(sh[0]), q[1] - int(sh[1]), q[2] - int(sh[2])) for q in pts_t), sh

    def _vid_sh(p):
        sh = np.array([(p[0] // 4) * 4, (p[1] // 4) * 4, (p[2] // 4) * 4], float)
        pr = (p[0] - int(sh[0]), p[1] - int(sh[1]), p[2] - int(sh[2]))
        return (0 if pr == (0, 0, 0) else 1), sh

    tets, tris, segs, tris_d, segs_d = [], [], [], {}, {}
    for idx in range(orig * 12, (orig + 1) * 12):
        reg = vor.regions[vor.point_region[idx]]
        pts = tuple(sorted((int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))) for pt in vor.vertices[reg]))
        tets.append(pts)
        for k in range(4):
            tr, _ = _canon_sh(tuple(pts[j] for j in range(4) if j != k))
            if tr not in tris_d:
                tris_d[tr] = len(tris)
                tris.append(tr)
            for m in range(3):
                sg, _ = _canon_sh(tuple(tr[j] for j in range(3) if j != m))
                if sg not in segs_d:
                    segs_d[sg] = len(segs)
                    segs.append(sg)

    edges_loc = [(i, j) for i in range(4) for j in range(i + 1, 4)]

    def _local_feec(pts_arr):
        vol = abs(np.linalg.det(pts_arr[1:] - pts_arr[0])) / 6.0
        grads = np.linalg.inv(np.hstack([pts_arr, np.ones((4, 1))]))[:3, :].T
        gg = grads @ grads.T
        m0 = (vol / 20.0) * (np.ones((4, 4)) + np.eye(4))
        m1 = np.zeros((6, 6), float)
        for r1, (a, b) in enumerate(edges_loc):
            for r2, (c, d) in enumerate(edges_loc):
                m1[r1, r2] = (vol / 20.0) * (
                    (2.0 if a == c else 1.0) * gg[b, d]
                    - (2.0 if a == d else 1.0) * gg[b, c]
                    - (2.0 if b == c else 1.0) * gg[a, d]
                    + (2.0 if b == d else 1.0) * gg[a, c]
                )
        m2 = np.zeros((4, 4), float)
        for a in range(4):
            for b in range(4):
                s = sum((2.0 if i == j else 1.0) * float(np.dot(pts_arr[i] - pts_arr[a], pts_arr[j] - pts_arr[b])) for i in range(4) for j in range(4))
                m2[a, b] = (vol / 20.0) * s / (9.0 * vol**2)
        return m0, m1, m2

    e_vecs = np.array([np.array(vb, float) - np.array(va, float) for va, vb in segs])
    f_vecs = np.array([0.5 * np.cross(np.array(tr[1], float) - np.array(tr[0], float), np.array(tr[2], float) - np.array(tr[0], float)) for tr in tris])

    def _assemble(kv):
        m0_g, m1_g, m2_g = np.zeros((2, 2), complex), np.zeros((14, 14), complex), np.zeros((24, 24), complex)
        m3_g = np.eye(12, dtype=complex) * (3.0 / 16.0)
        d0_g, d1_g, d2_g = np.zeros((14, 2), complex), np.zeros((24, 14), complex), np.zeros((12, 24), complex)
        for ei, (va, vb) in enumerate(segs):
            ia, sha = _vid_sh(va)
            ib, shb = _vid_sh(vb)
            d0_g[ei, ib] += np.exp(1j * np.dot(kv, shb))
            d0_g[ei, ia] -= np.exp(1j * np.dot(kv, sha))
        for fi, (v0, v1, v2) in enumerate(tris):
            for (u_v, w_v), sgn_f in (((v0, v1), 1.0), ((v1, v2), 1.0), ((v0, v2), -1.0)):
                sg, sh = _canon_sh((u_v, w_v))
                d1_g[fi, segs_d[sg]] += sgn_f * (1.0 if tuple(u_v) < tuple(w_v) else -1.0) * np.exp(1j * np.dot(kv, sh))
        for ci, pts_t in enumerate(tets):
            pts_arr = np.asarray(pts_t, float)
            m0l, m1l, m2l = _local_feec(pts_arr)
            v_ids, v_ph = [], []
            for a in range(4):
                vid, sh = _vid_sh(pts_t[a])
                v_ids.append(vid)
                v_ph.append(np.exp(1j * np.dot(kv, sh)))
            for a in range(4):
                for b in range(4):
                    m0_g[v_ids[a], v_ids[b]] += np.conj(v_ph[a]) * m0l[a, b] * v_ph[b]
            e_ids, e_ph = [], []
            for a, b in edges_loc:
                sg, sh = _canon_sh((pts_t[a], pts_t[b]))
                e_ids.append(segs_d[sg])
                e_ph.append((1.0 if pts_t[a] < pts_t[b] else -1.0) * np.exp(1j * np.dot(kv, sh)))
            for a in range(6):
                for b in range(6):
                    m1_g[e_ids[a], e_ids[b]] += np.conj(e_ph[a]) * m1l[a, b] * e_ph[b]
            f_ids, f_ph = [], []
            for k in range(4):
                sub = [pts_arr[j] for j in range(4) if j != k]
                n_out = 0.5 * np.cross(sub[1] - sub[0], sub[2] - sub[0])
                if np.dot(n_out, pts_arr[k] - sub[0]) > 0:
                    n_out = -n_out
                tr, sh = _canon_sh(tuple(pts_t[j] for j in range(4) if j != k))
                fi = tris_d[tr]
                sgn_f = 1.0 if np.dot(n_out, f_vecs[fi]) > 0 else -1.0
                f_ids.append(fi)
                f_ph.append(sgn_f * np.exp(1j * np.dot(kv, sh)))
                d2_g[ci, fi] += sgn_f * np.exp(1j * np.dot(kv, sh))
            for a in range(4):
                for b in range(4):
                    m2_g[f_ids[a], f_ids[b]] += np.conj(f_ph[a]) * m2l[a, b] * f_ph[b]
        return m0_g, m1_g, m2_g, m3_g, d0_g, d1_g, d2_g

    m0_0, m1_0, m2_0, m3_0, d0_0, d1_0, d2_0 = _assemble(np.zeros(3))
    nilp_err = max(float(np.linalg.norm(d1_0 @ d0_0)), float(np.linalg.norm(d2_0 @ d1_0)))
    repro_err = float(np.max(np.abs(np.real(e_vecs.T @ m1_0 @ e_vecs) - 64.0 * np.eye(3))))
    diag1 = np.diag(np.real(m1_0))
    ratio_err = abs(float(np.max(diag1) / np.min(diag1)) - 15.0 / 8.0)

    c_err = 0.0
    z4_100 = 0.0
    biref_110 = 0.0
    for name, dvec in (("[100]", [1, 0, 0]), ("[110]", [1, 1, 0]), ("[111]", [1, 1, 1])):
        kh = np.array(dvec, float) / np.linalg.norm(dvec)
        eps1, eps2 = 2e-2, 1e-2
        vals = []
        for ep in (eps1, eps2):
            _, m1k, m2k, _, _, d1k, _ = _assemble(ep * kh)
            ev = np.sort(np.real(eigh(d1k.conj().T @ m2k @ d1k, m1k, eigvals_only=True)))
            vals.append(ev[2:4])
        c_err = max(c_err, float(np.max(np.abs(vals[1] / eps2**2 - 1.0))))
        z4_r = ((1.0 - vals[0] / eps1**2) / eps1**2 - 4.0 * (1.0 - vals[1] / eps2**2) / eps2**2) / (-3.0)
        if name == "[100]":
            z4_100 = float(0.5 * (z4_r[0] + z4_r[1]))
        elif name == "[110]":
            biref_110 = float(abs(z4_r[0] - z4_r[1]))

    def _pow_h(mat, p):
        w, v = np.linalg.eigh(mat)
        return (v * (w**p)) @ v.conj().T

    max_wit, max_rs = 0.0, 0.0
    for kv in ([0.23, -0.41, 0.57], [math.pi / 4, 0.19, -0.33]):
        m0k, m1k, m2k, m3k, d0k, d1k, d2k = _assemble(np.array(kv))
        b0 = _pow_h(m1k, 0.5) @ d0k @ _pow_h(m0k, -0.5)
        b1 = _pow_h(m2k, 0.5) @ d1k @ _pow_h(m1k, -0.5)
        b2 = _pow_h(m3k, 0.5) @ d2k @ _pow_h(m2k, -0.5)
        leo = np.block([[b0, b1.conj().T], [np.zeros((12, 2)), b2]])
        ev_e = np.sort(np.real(np.linalg.eigvalsh(leo.conj().T @ leo)))
        ev_o = np.sort(np.real(np.linalg.eigvalsh(leo @ leo.conj().T)))
        max_wit = max(max_wit, float(np.max(np.abs(ev_e - ev_o))))
        ld = [
            np.linalg.slogdet(b0.conj().T @ b0)[1],
            np.linalg.slogdet(b0 @ b0.conj().T + b1.conj().T @ b1)[1],
            np.linalg.slogdet(b1 @ b1.conj().T + b2.conj().T @ b2)[1],
            np.linalg.slogdet(b2 @ b2.conj().T)[1],
        ]
        max_rs = max(max_rs, abs(math.exp(ld[0] - ld[1] + ld[2] - ld[3]) - 1.0))

    return ContinuumFEECSupertraceContrastResult(
        nilpotency_err=nilp_err,
        const_1form_repro_err=repro_err,
        nedelec_diag_ratio_err=ratio_err,
        c_em_sq_max_err=c_err,
        zeta4_100_superluminal_err=abs(z4_100 + 1.0 / 6.0),
        zeta4_110_birefringence_err=abs(biref_110 - 2.0 / 9.0),
        witten_26_bijection_err=max_wit,
        ray_singer_unity_err=max_rs,
    )
