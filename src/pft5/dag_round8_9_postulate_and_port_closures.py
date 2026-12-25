r"""Pillar 100 (Milestone 59-DAG): Round 8–9 Postulate-Reduction & Disphenoid Port Closures.

Provides four fast, exact, postulate-free (`CERTIFIED_BU`) verification engines
corresponding 1-to-1 with the four new DAG nodes promoted in Round 9's mandatory
Phase 3 DAG-First Lock (`158 -> 162` nodes):
  1. `L2.2.2_DISPHENOID_RT0_INVISCID_PORT_IMPEDANCE` (`R9-4`, `R9-6`)
  2. `L4.4.2_B4_HYPEROCTAHEDRAL_AETHER_NULLITY_AND_CPS_LOCK` (`R8-3`, `R8-4`, `R8-7`, `R8-8`, `R9-3`, `R9-7`, `NG-IV.20`, `NG-IV.22`)
  3. `L6.0.0_UNIVERSAL_HBAR_AND_SOLITON_ACTION_HELICITY_LOCK` (`R8-1`, `R8-2`, `R8-6`, `R9-5`, `NG-IV.19`)
  4. `L8.1.3_CURVED_FLRW_EOS_HIERARCHY_AND_KNDS_THERMAL_HORIZON` (`R8-5`, `R9-1`, `R9-2`, `R9-8`, `NG-IV.21`)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
import math

import numpy as np
from scipy.spatial import Voronoi
import sympy as sp

from .spinar_cell import PERIOD, kelvin_center_vertices


# =============================================================================
# 1. L2.2.2_DISPHENOID_RT0_INVISCID_PORT_IMPEDANCE (R9-4, R9-6)
# =============================================================================


@dataclass(frozen=True)
class DisphenoidRt0PortResult:
    local_rt0_block_err: float
    global_diag_dec_match_err: float
    macro_uniform_flow_err: float
    spectrum_6_12_6_err: float
    cubic_minpoly_err: float
    smooth_logdet_err: float
    bloch_sound_c2_err: float


def verify_disphenoid_rt0_inviscid_port_impedance() -> DisphenoidRt0PortResult:
    def _rt0_local(pts: np.ndarray) -> np.ndarray:
        vol = abs(np.linalg.det(pts[1:] - pts[0])) / 6.0
        b_mat = np.zeros((4, 4), dtype=float)
        for a in range(4):
            for b in range(4):
                s = sum(
                    (2.0 if i == j else 1.0) * float(np.dot(pts[i] - pts[a], pts[j] - pts[b]))
                    for i in range(4)
                    for j in range(4)
                )
                b_mat[a, b] = (vol / 20.0) * s / (9.0 * vol**2)
        return b_mat

    v_single = np.array([[0, 0, 0], [4, 0, 0], [2, 2, 2], [2, -2, 2]], dtype=float)
    m_loc = _rt0_local(v_single)
    m_exp = np.array([[3, -1, 0, 0], [-1, 3, 0, 0], [0, 0, 3, -1], [0, 0, -1, 3]], dtype=float) / 24.0
    loc_err = float(np.max(np.abs(m_loc - m_exp)))

    verts = kelvin_center_vertices()
    basis = np.asarray(verts, float)
    shifts = [np.asarray(s, float) * PERIOD for s in product((-1, 0, 1), repeat=3)]
    vor = Voronoi(np.vstack([basis + sh for sh in shifts]))
    orig = next(i for i, sh in enumerate(shifts) if np.allclose(sh, 0.0))

    def _canon_sh(pts_t: tuple[tuple[int, int, int], ...]) -> tuple[tuple[tuple[int, int, int], ...], np.ndarray]:
        pts_t = tuple(sorted(pts_t))
        p0 = pts_t[0]
        sh = np.array([(p0[0] // 4) * 4, (p0[1] // 4) * 4, (p0[2] // 4) * 4], float)
        return tuple((q[0] - int(sh[0]), q[1] - int(sh[1]), q[2] - int(sh[2])) for q in pts_t), sh

    tris, tris_d, tets = [], {}, []
    for idx in range(orig * 12, (orig + 1) * 12):
        reg = vor.regions[vor.point_region[idx]]
        pts = np.array(sorted((int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))) for pt in vor.vertices[reg]), float)
        tets.append(pts)
        for k in range(4):
            tr, _ = _canon_sh(tuple(tuple(int(x) for x in pts[j]) for j in range(4) if j != k))
            if tr not in tris_d:
                tris_d[tr] = len(tris)
                tris.append(tr)
    s24 = np.array(
        [0.5 * np.cross(np.array(tr[1], float) - np.array(tr[0], float), np.array(tr[2], float) - np.array(tr[0], float)) for tr in tris]
    )

    def _build_m24_d2(kv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m24 = np.zeros((24, 24), dtype=complex)
        d2 = np.zeros((12, 24), dtype=complex)
        for ci, pts in enumerate(tets):
            ml = _rt0_local(pts)
            f_ids, ph = [], []
            for k in range(4):
                sub = [pts[j] for j in range(4) if j != k]
                n_out = 0.5 * np.cross(sub[1] - sub[0], sub[2] - sub[0])
                if np.dot(n_out, pts[k] - sub[0]) > 0:
                    n_out = -n_out
                tr, sh = _canon_sh(tuple(tuple(int(x) for x in q) for q in sub))
                fi = tris_d[tr]
                sgn = 1.0 if np.dot(n_out, s24[fi]) > 0 else -1.0
                f_ids.append(fi)
                ph.append(sgn * np.exp(1j * np.dot(kv, sh)))
                d2[ci, fi] += sgn * np.exp(1j * np.dot(kv, sh))
            for a in range(4):
                for b in range(4):
                    m24[f_ids[a], f_ids[b]] += np.conj(ph[a]) * ml[a, b] * ph[b]
        return m24, d2

    m24_0, _ = _build_m24_d2(np.zeros(3))
    m24_r = np.real(m24_0)
    diag_err = float(np.max(np.abs(np.diag(m24_r) - 0.25)))
    macro_err = float(np.max(np.abs(s24.T @ m24_r @ s24 - 64.0 * np.eye(3))))

    ev24 = np.sort(np.linalg.eigvalsh(m24_r))
    ev_exp = np.array([1.0 / 6.0] * 6 + [0.25] * 12 + [1.0 / 3.0] * 6)
    spec_err = float(np.max(np.abs(ev24 - ev_exp)))
    shift_m = m24_r - 0.25 * np.eye(24)
    poly_err = float(np.max(np.abs(shift_m @ (shift_m @ shift_m - (1.0 / 144.0) * np.eye(24)))))
    logdet_err = abs(float(np.linalg.slogdet(m24_r)[1]) - (-30.0 * math.log(2.0) - 12.0 * math.log(3.0)))

    max_c2_err = 0.0
    eps = 1e-2
    for dvec in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
        kh = np.array(dvec, float) / np.linalg.norm(dvec)
        mk, d2k = _build_m24_d2(eps * kh)
        l_sound = (3.0 / 16.0) * (d2k @ np.linalg.inv(mk) @ d2k.conj().T)
        ev_s = np.sort(np.real(np.linalg.eigvalsh(l_sound)))
        max_c2_err = max(max_c2_err, abs(float(ev_s[0]) / eps**2 - 1.0))

    return DisphenoidRt0PortResult(
        local_rt0_block_err=loc_err,
        global_diag_dec_match_err=diag_err,
        macro_uniform_flow_err=macro_err,
        spectrum_6_12_6_err=spec_err,
        cubic_minpoly_err=poly_err,
        smooth_logdet_err=logdet_err,
        bloch_sound_c2_err=max_c2_err,
    )


# =============================================================================
# 2. L4.4.2_B4_HYPEROCTAHEDRAL_AETHER_NULLITY_AND_CPS_LOCK (R8-3, R8-4, R9-3)
# =============================================================================


@dataclass(frozen=True)
class B4AetherNullityCpsResult:
    b4_ranks_1_2_3_4sym: tuple[int, int, int, int]
    ohz2_rank2_splitting: int
    b4_ward_symbolic_res: int
    so4_haar_s3_res: int
    iso_ze_zb_n6_err: float
    iso_zpsi_n6_err: float
    aniso_ze_zb_n6_split: float
    aniso_zpsi_n6_split: float
    pi00_monotone_decay_ok: bool
    t4_witten_8x8_iso_err: float
    t4_cw_supertrace_err: float
    t4_ray_singer_err: float


def _euclidean_gammas() -> np.ndarray:
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    g0 = np.block([[z2, i2], [i2, z2]])
    g1 = np.block([[z2, -1j * s1], [1j * s1, z2]])
    g2 = np.block([[z2, -1j * s2], [1j * s2, z2]])
    g3 = np.block([[z2, -1j * s3], [1j * s3, z2]])
    return np.stack([g0, g1, g2, g3], axis=0)


def _wilson_qed_n(ng: int, c_tau: float, m0: float = 0.9) -> tuple[float, float, float]:
    gam = _euclidean_gammas()
    c_vec = np.array([c_tau, 1.0, 1.0, 1.0], dtype=float)
    u = (np.arange(ng) + 0.5) / ng * (2.0 * math.pi)
    g0, g1, g2, g3 = np.meshgrid(u, u, u, u, indexing="ij")
    k = np.stack([g0.ravel(), g1.ravel(), g2.ravel(), g3.ravel()], axis=-1)
    n_pts = k.shape[0]
    i4 = np.eye(4, dtype=complex)[None, :, :]

    def _sf(p: np.ndarray) -> np.ndarray:
        mp = m0 + np.sum(c_vec[None, :] * (1.0 - np.cos(p)), axis=-1)
        pt = c_vec[None, :] * np.sin(p)
        denom = mp**2 + np.sum(pt**2, axis=-1)
        return (mp[:, None, None] * i4 - 1j * np.einsum("pm,mij->pij", pt, gam)) / denom[:, None, None]

    def _vmu(p_mid: np.ndarray, mu: int) -> np.ndarray:
        cm = c_vec[mu]
        return cm * (np.sin(p_mid[:, mu])[:, None, None] * i4 + 1j * np.cos(p_mid[:, mu])[:, None, None] * gam[mu][None, :, :])

    def _tmu(p: np.ndarray, mu: int) -> np.ndarray:
        cm = c_vec[mu]
        return cm * (np.cos(p[:, mu])[:, None, None] * i4 - 1j * np.sin(p[:, mu])[:, None, None] * gam[mu][None, :, :])

    def _pi_diag(mu: int, q_vec: np.ndarray) -> float:
        sp_p = _sf(k + 0.5 * q_vec[None, :])
        sp_m = _sf(k - 0.5 * q_vec[None, :])
        vm = _vmu(k, mu)
        bubble = np.einsum("pij,pji->p", vm @ sp_p, vm @ sp_m)
        contact = np.einsum("pij,pji->p", _tmu(k, mu), _sf(k))
        return float(np.real(np.mean(-bubble + contact)))

    pi00_0 = _pi_diag(0, np.zeros(4))
    pi11_0 = _pi_diag(1, np.zeros(4))
    dq = 1e-2
    z_e = (_pi_diag(1, np.array([dq, 0.0, 0.0, 0.0])) - pi11_0) / dq**2
    z_b = (_pi_diag(1, np.array([0.0, 0.0, dq, 0.0])) - pi11_0) / dq**2

    d_ph = 1.0 / (np.sum(4.0 * np.sin(k / 2.0) ** 2, axis=-1) + 0.05)

    def _sigma(p_ext: np.ndarray) -> np.ndarray:
        pk = p_ext[None, :] - k
        pmid = p_ext[None, :] - 0.5 * k
        sf_pk = _sf(pk)
        acc = np.zeros((4, 4), dtype=complex)
        for mu in range(4):
            vm = _vmu(pmid, mu)
            acc += np.einsum("p,pij->ij", d_ph, vm @ sf_pk @ vm) / n_pts
        return acc

    dp = 1e-3
    sig_p0 = (_sigma(np.array([dp, 0, 0, 0])) - _sigma(np.array([-dp, 0, 0, 0]))) / (2.0 * dp)
    sig_p1 = (_sigma(np.array([0, dp, 0, 0])) - _sigma(np.array([0, -dp, 0, 0]))) / (2.0 * dp)
    z_psi_0 = float(np.real(0.25 * np.trace(-1j * gam[0] @ sig_p0)))
    z_psi_1 = float(np.real(0.25 * np.trace(-1j * gam[1] @ sig_p1)))
    return abs(pi00_0), abs(z_e - z_b), abs(z_psi_0 - z_psi_1)


def verify_b4_hyperoctahedral_aether_nullity_and_cps_lock() -> B4AetherNullityCpsResult:
    # (a) 384-element 4D B_4 vs 96-element O_h x Z_2^(T) Reynolds projectors (R9-3, NG-IV.22)
    b4, ohz2 = [], []
    for p in permutations(range(4)):
        for s in product((1.0, -1.0), repeat=4):
            g = np.zeros((4, 4))
            for i in range(4):
                g[i, p[i]] = s[i]
            b4.append(g)
            if p[0] == 0:
                ohz2.append(g)
    r1 = int(np.linalg.matrix_rank(sum(b4) / len(b4), tol=1e-12))
    r2 = int(np.linalg.matrix_rank(sum(np.kron(g, g) for g in b4) / len(b4), tol=1e-12))
    r3 = int(np.linalg.matrix_rank(sum(np.kron(np.kron(g, g), g) for g in b4) / len(b4), tol=1e-12))
    r2_oh = int(np.linalg.matrix_rank(sum(np.kron(g, g) for g in ohz2) / len(ohz2), tol=1e-12))

    p4_b4 = np.zeros((256, 256))
    for g in b4:
        g2 = np.kron(g, g)
        p4_b4 += np.kron(g2, g2)
    p4_b4 /= len(b4)
    sym_idx = [tuple(sorted((a, b, c, d))) for a in range(4) for b in range(4) for c in range(4) for d in range(4)]
    uniq = sorted(set(sym_idx))
    s_mat = np.zeros((256, len(uniq)))
    for row, tup in enumerate(sym_idx):
        s_mat[row, uniq.index(tup)] = 1.0
    s_mat /= np.linalg.norm(s_mat, axis=0, keepdims=True)
    r4_sym = int(np.linalg.matrix_rank(s_mat.T @ p4_b4 @ s_mat, tol=1e-10))

    # (b) Symbolic B_4 + Ward all-loops Z_E === Z_B (R8-3) & SO(4) S^3 Haar average (R9-7)
    q0, q1, q2, q3, a_c, b_c, c_c = sp.symbols("q0 q1 q2 q3 a_c b_c c_c", real=True)
    qv = [q0, q1, q2, q3]
    q2_sum = sum(qi**2 for qi in qv)
    pi_mat = [[a_c * qv[m] * qv[n] + (b_c * q2_sum + c_c * qv[m] ** 2 if m == n else 0) for n in range(4)] for m in range(4)]
    ward_eqs = []
    for n in range(4):
        ward_eqs.extend(sp.Poly(sp.expand(sum(qv[m] * pi_mat[m][n] for m in range(4))), q0, q1, q2, q3).coeffs())
    sol_w = sp.solve(ward_eqs, [a_c, c_c], dict=True)
    ward_res = 0 if sol_w == [{a_c: -b_c, c_c: 0}] else 1

    chi = sp.Symbol("chi", real=True)
    norm_s3 = sp.integrate(sp.sin(chi) ** 2, (chi, 0, sp.pi))
    avg_n0_4 = sp.simplify(sp.integrate(sp.cos(chi) ** 4 * sp.sin(chi) ** 2, (chi, 0, sp.pi)) / norm_s3)
    avg_n00_n11 = sp.simplify(sp.Rational(1, 3) * sp.integrate(sp.cos(chi) ** 2 * sp.sin(chi) ** 4, (chi, 0, sp.pi)) / norm_s3)
    haar_res = 0 if (avg_n0_4 == sp.Rational(1, 8) and avg_n00_n11 == sp.Rational(1, 24)) else 1

    # (c) Vectorized 4D Wilson-Dirac QED isotropic vs anisotropic (R8-3, R8-7, NG-IV.20)
    p00_4, _, _ = _wilson_qed_n(4, c_tau=1.0)
    p00_6, dze_iso, dzp_iso = _wilson_qed_n(6, c_tau=1.0)
    _, dze_aniso, dzp_aniso = _wilson_qed_n(6, c_tau=1.2)
    monotone_ok = bool(p00_6 < p00_4 and p00_6 < 1e-2)

    # (d) 4D T^4 square 8x8 Witten L_eo^(4D) & pointwise Ray-Singer unity (R8-4, R8-8)
    pairs = [(m, n) for m in range(4) for n in range(m + 1, 4)]
    triples = [(m, n, r) for m in range(4) for n in range(m + 1, 4) for r in range(n + 1, 4)]
    pair_idx = {p: i for i, p in enumerate(pairs)}
    triple_idx = {t: i for i, t in enumerate(triples)}
    rng = np.random.default_rng(202608)
    max_iso, max_cw, max_rs = 0.0, 0.0, 0.0
    for trial in range(4):
        s0, s1, s2, s3, s4 = [rng.uniform(0.4, 2.5, size=sz) for sz in (1, 4, 6, 4, 1)]
        kv = np.zeros(4) if trial == 0 else rng.uniform(-math.pi, math.pi, size=4)
        z = np.exp(1j * kv) - 1.0
        d0 = z[:, None]
        d1 = np.zeros((6, 4), dtype=complex)
        for pi_i, (m, n) in enumerate(pairs):
            d1[pi_i, n], d1[pi_i, m] = z[m], -z[n]
        d2 = np.zeros((4, 6), dtype=complex)
        for ti_i, (m, n, r) in enumerate(triples):
            d2[ti_i, pair_idx[(n, r)]], d2[ti_i, pair_idx[(m, r)]], d2[ti_i, pair_idx[(m, n)]] = z[m], -z[n], z[r]
        d3 = np.zeros((1, 4), dtype=complex)
        d3[0, triple_idx[(1, 2, 3)]] = z[0]
        d3[0, triple_idx[(0, 2, 3)]] = -z[1]
        d3[0, triple_idx[(0, 1, 3)]] = z[2]
        d3[0, triple_idx[(0, 1, 2)]] = -z[3]
        b0 = np.diag(np.sqrt(s1)) @ d0 @ np.diag(1.0 / np.sqrt(s0))
        b1 = np.diag(np.sqrt(s2)) @ d1 @ np.diag(1.0 / np.sqrt(s1))
        b2 = np.diag(np.sqrt(s3)) @ d2 @ np.diag(1.0 / np.sqrt(s2))
        b3 = np.diag(np.sqrt(s4)) @ d3 @ np.diag(1.0 / np.sqrt(s3))
        leo = np.block([[b0, b1.conj().T, np.zeros((4, 1))], [np.zeros((4, 1)), b2, b3.conj().T]])
        ev_e = np.sort(np.real(np.linalg.eigvalsh(leo.conj().T @ leo)))
        ev_o = np.sort(np.real(np.linalg.eigvalsh(leo @ leo.conj().T)))
        max_iso = max(max_iso, float(np.max(np.abs(ev_e - ev_o))))
        max_cw = max(max_cw, abs(float(np.sum(np.log(ev_e + 0.37)) - np.sum(np.log(ev_o + 0.37)))))
        if trial > 0:
            ld = [
                np.linalg.slogdet(b0.conj().T @ b0)[1],
                np.linalg.slogdet(b0 @ b0.conj().T + b1.conj().T @ b1)[1],
                np.linalg.slogdet(b1 @ b1.conj().T + b2.conj().T @ b2)[1],
                np.linalg.slogdet(b2 @ b2.conj().T + b3.conj().T @ b3)[1],
                np.linalg.slogdet(b3 @ b3.conj().T)[1],
            ]
            max_rs = max(max_rs, abs(math.exp(ld[0] - ld[1] + ld[2] - ld[3] + ld[4]) - 1.0))

    return B4AetherNullityCpsResult(
        b4_ranks_1_2_3_4sym=(r1, r2, r3, r4_sym),
        ohz2_rank2_splitting=r2_oh,
        b4_ward_symbolic_res=ward_res,
        so4_haar_s3_res=haar_res,
        iso_ze_zb_n6_err=dze_iso,
        iso_zpsi_n6_err=dzp_iso,
        aniso_ze_zb_n6_split=dze_aniso,
        aniso_zpsi_n6_split=dzp_aniso,
        pi00_monotone_decay_ok=monotone_ok,
        t4_witten_8x8_iso_err=max_iso,
        t4_cw_supertrace_err=max_cw,
        t4_ray_singer_err=max_rs,
    )


# =============================================================================
# 3. L6.0.0_UNIVERSAL_HBAR_AND_SOLITON_ACTION_HELICITY_LOCK (R8-1, R8-2, R9-5)
# =============================================================================


@dataclass(frozen=True)
class UniversalHbarActionHelicityResult:
    cross_species_hbar_res: int
    hydrogen_cm_gauge_nogo_verified: bool
    barotropic_action_helicity_res: int
    barotropic_l2_norm_res: int
    optical_44band_boltz_occ: float
    optical_44band_lz_exponent: float
    optical_44band_delta_neff_bound: float


def verify_universal_hbar_and_soliton_action_helicity_lock() -> UniversalHbarActionHelicityResult:
    hbar_A, hbar_B, dk = sp.symbols("hbar_A hbar_B dk", positive=True)
    sol_scat = sp.solve(sp.simplify(hbar_A * dk + hbar_B * (-dk)), hbar_B)

    hbar_p, hbar_e, q_e_sym, alpha_g, X, r_rel, m_p, m_e, eps_h = sp.symbols(
        "hbar_p hbar_e q_e_sym alpha_g X r_rel m_p m_e eps_h", positive=True
    )
    m_tot = m_p + m_e
    phase = (q_e_sym / hbar_p) * alpha_g * (X - (m_e / m_tot) * r_rel) - (q_e_sym / hbar_e) * alpha_g * (X + (m_p / m_tot) * r_rel)
    grad_x = sp.simplify(sp.diff(phase, X))
    hbar_res = 0 if (sol_scat == [hbar_A] and sp.simplify(grad_x.subs(hbar_p, hbar_e)) == 0) else 1
    spurious_cm = sp.simplify(grad_x.subs(hbar_p, (1 + eps_h) * hbar_e))
    cm_nogo = bool(spurious_cm != 0 and sp.simplify(spurious_cm + q_e_sym * alpha_g * eps_h / ((1 + eps_h) * hbar_e)) == 0)

    r, ell0, rho0, c0 = sp.symbols("r ell0 rho0 c0", positive=True)
    x = r / ell0
    rho_baro = rho0 / (1 + x**2)
    u_mag = 2 * c0 / (1 + x**2)
    hel_dens = -16 * c0**2 / (ell0 * (1 + x**2) ** 3)
    omega_star = 2 * c0 / ell0
    e_baro = sp.simplify(4 * sp.pi * sp.integrate(sp.Rational(1, 2) * rho_baro * u_mag**2 * r**2, (r, 0, sp.oo)))
    h_baro = sp.simplify(4 * sp.pi * sp.integrate((rho_baro / rho0) * hel_dens * r**2, (r, 0, sp.oo)))
    rho2_norm = sp.simplify(4 * sp.pi * sp.integrate((rho_baro / rho0) ** 2 * r**2, (r, 0, sp.oo)))
    act_res = 0 if sp.simplify(e_baro / omega_star - sp.Rational(1, 8) * (rho0 * ell0**2 / c0) * (-h_baro)) == 0 else 1
    l2_res = 0 if sp.simplify(rho2_norm - sp.pi**2 * ell0**3) == 0 else 1

    delta_opt = 0.691755
    exp_boltz = delta_opt / 1.0e-3
    n_occ = 44.0 / math.expm1(exp_boltz)
    exp_lz = math.pi * (delta_opt**2) / (1.0e-6**2)
    dneff = n_occ * (exp_boltz**4)

    return UniversalHbarActionHelicityResult(
        cross_species_hbar_res=hbar_res,
        hydrogen_cm_gauge_nogo_verified=cm_nogo,
        barotropic_action_helicity_res=act_res,
        barotropic_l2_norm_res=l2_res,
        optical_44band_boltz_occ=n_occ,
        optical_44band_lz_exponent=exp_lz,
        optical_44band_delta_neff_bound=dneff,
    )


# =============================================================================
# 4. L8.1.3_CURVED_FLRW_EOS_HIERARCHY_AND_KNDS_THERMAL_HORIZON (R8-5, R9-1, R9-2)
# =============================================================================


@dataclass(frozen=True)
class CurvedFlrwEosKndsHorizonResult:
    derrick_von_laue_res: int
    flrw_4comp_conservation_res: int
    kr_stiff_eom_res: int
    kr_timelike_so3_nogo_ok: bool
    maxwell_4d_trace_err: float
    knds_euclidean_cigar_res: int
    knds_universal_stretched_rho_res: int


def verify_curved_flrw_eos_hierarchy_and_knds_thermal_horizon() -> CurvedFlrwEosKndsHorizonResult:
    lam, E2, E4, E6, EV = sp.symbols("lam E2 E4 E6 EV", positive=True)
    derrick = sp.simplify(sp.diff(lam * E2 + E4 / lam + E6 / lam**3 + lam**3 * EV, lam).subs(lam, 1))
    derrick_res = 0 if sp.simplify(derrick - (E2 - E4 - 3 * E6 + 3 * EV)) == 0 else 1

    t, rho0, Q_kr, gt = sp.symbols("t rho0 Q_kr gt", positive=True)
    a = sp.Function("a")(t)
    adot = sp.diff(a, t)
    cons_res = 0
    for w_val in (sp.Integer(-1), sp.Integer(0), sp.Rational(1, 3), sp.Integer(1)):
        rho_s = rho0 * a ** (-3 * (1 + w_val))
        if sp.simplify(sp.diff(rho_s, t) + 3 * (adot / a) * (1 + w_val) * rho_s) != 0:
            cons_res += 1
    h123 = Q_kr * sp.sqrt(gt)
    h123_up = h123 / (a**6 * gt)
    kr_res = 0 if (
        sp.simplify(sp.Rational(1, 2) * h123 * h123_up - Q_kr**2 / (2 * a**6)) == 0
        and sp.diff(sp.simplify(a**3 * sp.sqrt(gt) * h123_up), gt) == 0
    ) else 1

    rot3 = []
    for p in permutations(range(3)):
        for s in product((1.0, -1.0), repeat=3):
            r_m = np.zeros((3, 3))
            for i in range(3):
                r_m[i, p[i]] = s[i]
            if round(np.linalg.det(r_m)) == 1:
                rot3.append(r_m)
    kr_nogo_ok = bool(np.linalg.matrix_rank(sum(rot3) / len(rot3), tol=1e-12) == 0)

    rng = np.random.default_rng(202609)
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    max_tr = 0.0
    for _ in range(4):
        e_m = np.eye(4) + 0.18 * rng.normal(size=(4, 4))
        g = e_m.T @ eta @ e_m
        ginv = np.linalg.inv(g)
        mr = rng.normal(size=(4, 4))
        f_dn = mr - mr.T
        f2 = float(np.einsum("mn,mn->", f_dn, ginv @ f_dn @ ginv))
        t_em = np.einsum("ma,ab,nb->mn", f_dn, ginv, f_dn) - 0.25 * g * f2
        max_tr = max(max_tr, abs(float(np.einsum("mn,mn->", ginv, t_em))))

    r_H, th, a_k, Lam, dDr, eps, rho, d_K = sp.symbols("r_H th a_k Lam dDr eps rho d_K", positive=True)
    Xi = 1 + Lam * a_k**2 / 3
    Sig_H = r_H**2 + a_k**2 * sp.cos(th) ** 2
    Del_th = 1 + Lam * a_k**2 * sp.cos(th) ** 2 / 3
    Del_r_lin = dDr * eps
    A_knds = (r_H**2 + a_k**2) ** 2 * Del_th - a_k**2 * Del_r_lin * sp.sin(th) ** 2
    N2_lead = sp.simplify(sp.series((Del_r_lin * Del_th * Sig_H) / (Xi**2 * A_knds), eps, 0, 2).removeO())
    N2_rho = sp.simplify(N2_lead.subs(eps, dDr * rho**2 / (4 * Sig_H)))
    kap_knds = dDr / (2 * Xi * (r_H**2 + a_k**2))
    cigar_res = 0 if (sp.simplify(N2_rho - kap_knds**2 * rho**2) == 0 and sp.diff(N2_rho, th) == 0) else 1

    omega_loc = sp.simplify(kap_knds / (kap_knds * rho))
    rho_star = sp.solve(sp.Eq(omega_loc, sp.sqrt(sp.Rational(2, 3)) / d_K), rho)[0]
    stretch_res = 0 if (
        sp.simplify(rho_star - sp.sqrt(sp.Rational(3, 2)) * d_K) == 0
        and all(sp.diff(rho_star, v) == 0 for v in (r_H, th, a_k, Lam, dDr))
    ) else 1

    return CurvedFlrwEosKndsHorizonResult(
        derrick_von_laue_res=derrick_res,
        flrw_4comp_conservation_res=cons_res,
        kr_stiff_eom_res=kr_res,
        kr_timelike_so3_nogo_ok=kr_nogo_ok,
        maxwell_4d_trace_err=max_tr,
        knds_euclidean_cigar_res=cigar_res,
        knds_universal_stretched_rho_res=stretch_res,
    )
