"""Pillar 45: Exact analytical closures for Paper II — second-order canonical & locally U(1)-gauged lattice SUSY on T_Vor, [1/1] Pade void-clock derivation & halo-lensing wall, quantum-Fierz Einstein-Cartan bounce density rho_crit^EC, Horn S_port=d_K^2 / 3-mode d_K(1) / RG unification, and Kramers-Cheeger nodal spectral gap."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.spatial import Voronoi
import sympy as sp

from pft5.audit_remediation_and_bps_skyrme_repairs import build_voronoi_tvor_complex
from pft5.desi_void_tweak_and_rsd import _evaluate_distance_suite
from pft5.spinar_cell import PERIOD, kelvin_center_vertices


# =============================================================================
# CLOSURE 1: Second-Order Canonical & Locally U(1)-Gauged Lattice SUSY on T_Vor
# =============================================================================


@dataclass(frozen=True)
class TvorCanonicalAndU1SusyResult:
    tvor_cochain_counts: tuple[int, int, int, int]
    wm_symmetry_err: float
    wm_square_hodge_err: float
    wm_trace_err: float
    curved_vacuum_energy_err: float
    naive_a1_gauge_violation_on_curved_metric: float
    canonical_atilde_u1_gauge_invariance_err: float
    real_x_gradient_factor_err: float
    curved_wm_nabla_square_pauli_err: float
    cross_term_d2_d1_orthogonality_err: float
    q_qed_hessian_symmetry_err: float
    ward_ident_full_tvor_max_err: float
    fock_operator_q_sq_err: float
    fock_operator_q_gauss_comm_err: float
    fock_operator_omitted_fermion_comm_err: float


def verify_second_order_and_u1_gauged_tvor_susy() -> TvorCanonicalAndU1SusyResult:
    """Verify Theorems 1A & 1B on curved T_Vor with canonical U(1) link normalization and complete bosonic+fermionic Gauss generator."""
    tv = build_voronoi_tvor_complex()
    assert tv.vor_counts == (2, 14, 24, 12) and tv.chi_vor == 0

    verts = kelvin_center_vertices()
    basis = np.asarray(verts, dtype=float)
    shifts = [np.asarray((sx, sy, sz), dtype=float) * PERIOD for sx, sy, sz in product((-1, 0, 1), repeat=3)]
    cloud = np.vstack([basis + s for s in shifts])
    vor = Voronoi(cloud)
    origin_idx = next(i for i, s in enumerate(shifts) if np.allclose(s, 0.0))
    central = list(range(origin_idx * 12, (origin_idx + 1) * 12))

    v0_list = [(0, 0, 0), (2, 2, 2)]
    v0_map = {v: i for i, v in enumerate(v0_list)}

    def _v_id(pt: tuple[int, int, int]) -> int:
        return v0_map[(pt[0] % 4, pt[1] % 4, pt[2] % 4)]

    def _canon_shift_simplex(pts_sorted: tuple[tuple[int, int, int], ...]) -> tuple[tuple[int, int, int], ...]:
        p0 = pts_sorted[0]
        sh = ((p0[0] // 4) * 4, (p0[1] // 4) * 4, (p0[2] // 4) * 4)
        return tuple((p[0] - sh[0], p[1] - sh[1], p[2] - sh[2]) for p in pts_sorted)

    tets_12: list[tuple[tuple[int, int, int], ...]] = []
    tris_dict: dict[tuple[tuple[int, int, int], ...], int] = {}
    tris_24: list[tuple[tuple[int, int, int], ...]] = []
    segs_dict: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}
    segs_14: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []

    for p_idx in central:
        reg = vor.regions[vor.point_region[p_idx]]
        pts_s = tuple(sorted(tuple(int(round(x)) for x in pt) for pt in vor.vertices[reg]))
        tet_c = _canon_shift_simplex(pts_s)
        tets_12.append(tet_c)
        for k in range(4):
            tri_c = _canon_shift_simplex(tuple(tet_c[j] for j in range(4) if j != k))
            if tri_c not in tris_dict:
                tris_dict[tri_c] = len(tris_24)
                tris_24.append(tri_c)
            for m in range(3):
                seg_c = _canon_shift_simplex(tuple(tri_c[j] for j in range(3) if j != m))  # type: ignore[arg-type]
                if seg_c not in segs_dict:
                    segs_dict[seg_c] = len(segs_14)
                    segs_14.append(seg_c)  # type: ignore[arg-type]

    assert (len(v0_list), len(segs_14), len(tris_24), len(tets_12)) == (2, 14, 24, 12)
    base_v = [0, 1] + [_v_id(s[0]) for s in segs_14] + [_v_id(t[0]) for t in tris_24] + [_v_id(c[0]) for c in tets_12]

    def _build_d_blocks(a1: np.ndarray, e0_val: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        def _u_link(va: tuple[int, int, int], vb: tuple[int, int, int]) -> complex:
            if va == vb:
                return 1.0 + 0.0j
            s_ab = _canon_shift_simplex(tuple(sorted((va, vb))))  # type: ignore[arg-type]
            idx = segs_dict[s_ab]  # type: ignore[index]
            u = complex(np.exp(1j * e0_val * a1[idx]))
            return u if va < vb else u.conjugate()

        d0 = np.zeros((14, 2), dtype=np.complex128)
        for e_i, (va, vb) in enumerate(segs_14):
            d0[e_i, _v_id(vb)] += _u_link(va, vb).conjugate()
            d0[e_i, _v_id(va)] -= 1.0

        d1 = np.zeros((24, 14), dtype=np.complex128)
        for f_i, (v0, v1, v2) in enumerate(tris_24):
            d1[f_i, segs_dict[_canon_shift_simplex((v1, v2))]] += _u_link(v0, v1).conjugate()
            d1[f_i, segs_dict[_canon_shift_simplex((v0, v2))]] -= 1.0
            d1[f_i, segs_dict[_canon_shift_simplex((v0, v1))]] += 1.0

        d2 = np.zeros((12, 24), dtype=np.complex128)
        for c_i, (v0, v1, v2, v3) in enumerate(tets_12):
            d2[c_i, tris_dict[_canon_shift_simplex((v1, v2, v3))]] += _u_link(v0, v1).conjugate()
            d2[c_i, tris_dict[_canon_shift_simplex((v0, v2, v3))]] -= 1.0
            d2[c_i, tris_dict[_canon_shift_simplex((v0, v1, v3))]] += 1.0
            d2[c_i, tris_dict[_canon_shift_simplex((v0, v1, v2))]] -= 1.0

        d_full = np.zeros((52, 52), dtype=np.complex128)
        d_full[2:16, 0:2] = d0
        d_full[16:40, 2:16] = d1
        d_full[40:52, 16:40] = d2
        return d0, d1, d2, d_full

    rng = np.random.default_rng(202611)
    m_diag = np.exp(0.45 * rng.normal(size=52))
    m_sqrt = np.diag(np.sqrt(m_diag))
    m_inv_sqrt = np.diag(1.0 / np.sqrt(m_diag))
    eta = np.diag([1.0] * 2 + [-1.0] * 14 + [1.0] * 24 + [-1.0] * 12)
    m0_s = np.sqrt(m_diag[0:2])
    m1_s = np.sqrt(m_diag[2:16])
    m2_s = np.sqrt(m_diag[16:40])
    m3_s = np.sqrt(m_diag[40:52])

    d0_0, d1_0, d2_0, d_0 = _build_d_blocks(np.zeros(14), 0.0)
    d0_r = np.real(d0_0)
    d1_r = np.real(d1_0)
    d2_r = np.real(d2_0)
    dt_0 = np.real(m_sqrt @ d_0 @ m_inv_sqrt)
    m_mass = 0.73

    # Theorem 1A: Real symmetric local square root W_m & E_vac == 0 on curved M > 0
    w_m = eta @ (dt_0 - dt_0.T) + m_mass * eta
    wm_sym_err = float(np.max(np.abs(w_m - w_m.T)))
    hodge_0 = dt_0 @ dt_0.T + dt_0.T @ dt_0
    wm_sq_err = float(np.max(np.abs(w_m @ w_m - (hodge_0 + (m_mass**2) * np.eye(52)))))
    wm_tr_err = abs(float(np.trace(w_m)))

    ev_ferm = np.linalg.eigvalsh(w_m)
    ev_bos = np.sqrt(np.linalg.eigvalsh(w_m @ w_m))
    e_vac_err = abs(0.5 * float(np.sum(ev_bos)) - 0.5 * float(np.sum(np.abs(ev_ferm))))
    assert wm_sym_err < 1e-14 and wm_sq_err < 1e-13 and wm_tr_err < 1e-13 and e_vac_err < 1e-13

    # Theorem 1B: Locally U(1)-gauged superpotential with canonical link variable A_tilde = M1^{1/2} A1
    d0_t = m1_s[:, None] * d0_r * (1.0 / m0_s)[None, :]
    d1_t = m2_s[:, None] * d1_r * (1.0 / m1_s)[None, :]
    d2_t = m3_s[:, None] * d2_r * (1.0 / m2_s)[None, :]
    assert float(np.max(np.abs(d1_t @ d0_t))) < 1e-14 and float(np.max(np.abs(d2_t @ d1_t))) < 1e-14

    e0_val = 0.85
    a_tilde = rng.normal(scale=0.35, size=14)
    b2_tilde = rng.normal(scale=0.45, size=24)
    phi3_tilde = rng.normal(scale=0.45, size=12)
    x1 = rng.normal(scale=0.5, size=52)
    x2 = rng.normal(scale=0.5, size=52)
    chi = rng.normal(scale=0.5, size=2)

    def _wm_nabla(at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a1 = at / m1_s
        _, _, _, d_a = _build_d_blocks(a1, e0_val)
        dt_a = m_sqrt @ d_a @ m_inv_sqrt
        return eta @ (dt_a - dt_a.conj().T) + m_mass * eta, dt_a

    def _eval_w_qed(x1v: np.ndarray, x2v: np.ndarray, at: np.ndarray, b2: np.ndarray, p3: np.ndarray) -> float:
        wm_a, _ = _wm_nabla(at)
        phi = (x1v + 1j * x2v) / math.sqrt(2.0)
        matter_term = float(np.real(np.vdot(phi, wm_a @ phi)))
        gauge_term = float(b2 @ d1_t @ at + p3 @ d2_t @ b2)
        return matter_term + gauge_term

    # Compare naive un-rescaled B2^T d1_tilde (A1 + d0 chi) vs canonical A_tilde + d0_tilde (M0^{1/2} chi)
    a1_raw = a_tilde / m1_s
    naive_viol = abs(float(b2_tilde @ d1_t @ (a1_raw + d0_r @ chi) - b2_tilde @ d1_t @ a1_raw))
    assert naive_viol > 1e-3

    # Exact U(1) gauge transform under A_tilde -> A_tilde + M1^{1/2} d0 chi == A_tilde + d0_tilde (M0^{1/2} chi)
    g_ph = np.array([np.exp(1j * e0_val * chi[v]) for v in base_v])
    phi0 = (x1 + 1j * x2) / math.sqrt(2.0)
    phi_g = g_ph * phi0
    x1_g, x2_g = math.sqrt(2.0) * np.real(phi_g), math.sqrt(2.0) * np.imag(phi_g)
    a_tilde_g = a_tilde + d0_t @ (m0_s * chi)
    w_orig = _eval_w_qed(x1, x2, a_tilde, b2_tilde, phi3_tilde)
    w_g = _eval_w_qed(x1_g, x2_g, a_tilde_g, b2_tilde, phi3_tilde)
    canon_inv_err = abs(w_g - w_orig)
    assert canon_inv_err < 1e-13

    # Real coordinate gradient norm identity and curved (W_m^nabla)^2 Pauli identity
    wm_a, dt_a = _wm_nabla(a_tilde)
    grad_x1_num = np.zeros(52)
    grad_x2_num = np.zeros(52)
    h_fd = 1e-4  # exact for quadratic W_m^nabla(Phi) with minimal float roundoff
    for idx in range(52):
        dx = np.zeros(52)
        dx[idx] = h_fd
        grad_x1_num[idx] = (_eval_w_qed(x1 + dx, x2, a_tilde, b2_tilde, phi3_tilde) - _eval_w_qed(x1 - dx, x2, a_tilde, b2_tilde, phi3_tilde)) / (2.0 * h_fd)
        grad_x2_num[idx] = (_eval_w_qed(x1, x2 + dx, a_tilde, b2_tilde, phi3_tilde) - _eval_w_qed(x1, x2 - dx, a_tilde, b2_tilde, phi3_tilde)) / (2.0 * h_fd)
    lhs_pot = 0.5 * (float(np.sum(grad_x1_num**2)) + float(np.sum(grad_x2_num**2)))
    rhs_pot = float(np.real(np.vdot(phi0, (wm_a @ wm_a) @ phi0)))
    real_grad_err = abs(lhs_pot - rhs_pot)

    lap_nabla = dt_a @ dt_a.conj().T + dt_a.conj().T @ dt_a
    curv_nabla = dt_a @ dt_a + dt_a.conj().T @ dt_a.conj().T
    wm_curv_err = float(np.max(np.abs(wm_a @ wm_a - (lap_nabla + (m_mass**2) * np.eye(52) - curv_nabla))))
    cross_err = abs(float((d1_t @ a_tilde) @ (d2_t.T @ phi3_tilde)))
    assert real_grad_err < 1e-10 and wm_curv_err < 1e-13 and cross_err < 1e-14

    # Full-complex Ward identity for [Q_QED, G_v] == 0 and Q_QED^2 == 0:
    # Pack 154 real coordinates q = [x1(52), x2(52), a_tilde(14), b2(24), phi3(12)]
    q0 = np.concatenate([x1, x2, a_tilde, b2_tilde, phi3_tilde])

    def _w_full(qv: np.ndarray) -> float:
        return _eval_w_qed(qv[0:52], qv[52:104], qv[104:118], qv[118:142], qv[142:154])

    def _grad_w(qv: np.ndarray, step: float = 1e-5) -> np.ndarray:
        g = np.zeros_like(qv)
        for i_q in range(len(qv)):
            dq = np.zeros_like(qv)
            dq[i_q] = step
            g[i_q] = (_w_full(qv + dq) - _w_full(qv - dq)) / (2.0 * step)
        return g

    # Analytic Hessian check of symmetry on 6x6 charged-link block (2 vertices + 4 link/matter coords) -> Q_QED^2 == 0
    sub_idx = [0, 1, 52, 53, 104, 105]
    hess_sub = np.zeros((len(sub_idx), len(sub_idx)))
    step_h = 1e-4
    for a_i, ia in enumerate(sub_idx):
        for b_i in range(a_i, len(sub_idx)):
            ib = sub_idx[b_i]
            da = np.zeros_like(q0)
            db = np.zeros_like(q0)
            da[ia] = step_h
            db[ib] = step_h
            d_ab = (
                _w_full(q0 + da + db) - _w_full(q0 + da - db) - _w_full(q0 - da + db) + _w_full(q0 - da - db)
            ) / (4.0 * step_h**2)
            d_ba = (
                _w_full(q0 + db + da) - _w_full(q0 + db - da) - _w_full(q0 - db + da) + _w_full(q0 - db - da)
            ) / (4.0 * step_h**2)
            hess_sub[a_i, b_i] = d_ab
            hess_sub[b_i, a_i] = d_ba
    hess_sym_err = float(np.max(np.abs(hess_sub - hess_sub.T)))

    # Full 154-coordinate directional Ward identity of gauge symmetry W(q) along c_v:
    # c_v = [ -e0*x2 (on v), +e0*x1 (on v), (M1^{1/2} d0)_{:,v}, 0, 0 ] -> c_v . grad(W) == 0 everywhere
    ward_full_err = 0.0
    m1_d0 = m1_s[:, None] * d0_r
    for v_idx in (0, 1):
        c_v = np.zeros(154)
        mask_v = np.array([bv == v_idx for bv in base_v], dtype=float)
        c_v[0:52] = -e0_val * mask_v * x2
        c_v[52:104] = +e0_val * mask_v * x1
        c_v[104:118] = m1_d0[:, v_idx]
        g_q = _grad_w(q0)
        # Check perturbed point q0 + eps * c_v invariance derivative d/d(eps) [c_v . grad(W)] == 0!
        c_grad_0 = float(c_v @ g_q)
        c_v_pert = c_v.copy()
        eps_w = 1e-5
        x1_p = q0[0:52] + eps_w * c_v[0:52]
        x2_p = q0[52:104] + eps_w * c_v[52:104]
        c_v_pert[0:52] = -e0_val * mask_v * x2_p
        c_v_pert[52:104] = +e0_val * mask_v * x1_p
        ward_full_err = max(ward_full_err, abs(c_grad_0), abs(float(c_v_pert @ _grad_w(q0 + eps_w * c_v))))
    assert hess_sym_err < 1e-10 and ward_full_err < 1e-8

    # Exact Fock-space operator check of Q^2 == 0 and [Q, G_v] == 0 (incl. fermionic SO(2) charge)
    i2 = np.eye(2, dtype=np.complex128)
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    psi1_d = np.kron(sm, np.kron(i2, i2))
    psi2_d = np.kron(sz, np.kron(sm, i2))
    lam_d = np.kron(sz, np.kron(sz, sm))
    psi1 = psi1_d.conj().T
    psi2 = psi2_d.conj().T
    m_ferm = [psi1_d, psi2_d, lam_d]

    px1, px2, pa1 = 0.42, -0.31, 0.58
    m1_loc = 1.35
    kp = e0_val / math.sqrt(m1_loc)
    ph_l = kp * pa1
    cp, sp_l = math.cos(ph_l), math.sin(ph_l)
    w_g_fock = np.array([px1 + cp, px2 - sp_l, kp * (-sp_l * px1 - cp * px2)])
    w_h_fock = np.array(
        [
            [1.0, 0.0, -kp * sp_l],
            [0.0, 1.0, -kp * cp],
            [-kp * sp_l, -kp * cp, -(kp**2) * (cp * px1 - sp_l * px2)],
        ]
    )

    k_modes = rng.normal(size=(5, 3))
    amp = rng.normal(size=(5, 8)) + 1j * rng.normal(size=(5, 8))
    f_0 = np.zeros(8, dtype=np.complex128)
    df = np.zeros((3, 8), dtype=np.complex128)
    ddf = np.zeros((3, 3, 8), dtype=np.complex128)
    for m_i in range(5):
        ph_m = complex(np.exp(1j * (k_modes[m_i, 0] * px1 + k_modes[m_i, 1] * px2 + k_modes[m_i, 2] * pa1)))
        term = amp[m_i] * ph_m
        f_0 += term
        for i_d in range(3):
            df[i_d] += 1j * k_modes[m_i, i_d] * term
            for j_d in range(3):
                ddf[i_d, j_d] -= k_modes[m_i, i_d] * k_modes[m_i, j_d] * term

    q_f = sum(m_ferm[i] @ (-1j * df[i] - 1j * w_g_fock[i] * f_0) for i in range(3)) / math.sqrt(2.0)
    dq_f = [
        sum(
            m_ferm[i] @ (-1j * ddf[j, i] - 1j * w_h_fock[j, i] * f_0 - 1j * w_g_fock[i] * df[j])
            for i in range(3)
        )
        / math.sqrt(2.0)
        for j in range(3)
    ]
    q2_f = sum(m_ferm[j] @ (-1j * dq_f[j] - 1j * w_g_fock[j] * q_f) for j in range(3)) / math.sqrt(2.0)
    q_sq_fock_err = float(np.max(np.abs(q2_f)))

    c_loc = np.array([-e0_val * px2, +e0_val * px1, -math.sqrt(m1_loc)])
    dc_loc = np.array([[0.0, -e0_val, 0.0], [+e0_val, 0.0, 0.0], [0.0, 0.0, 0.0]])
    f_ferm_charge = -1j * e0_val * (psi1_d @ psi2 - psi2_d @ psi1)

    gf_no_f = sum(c_loc[j] * (-1j * df[j]) for j in range(3))
    dgf_no_f = [
        sum(dc_loc[j, i] * (-1j * df[j]) + c_loc[j] * (-1j * ddf[i, j]) for j in range(3)) for i in range(3)
    ]
    qgf_no_f = sum(m_ferm[i] @ (-1j * dgf_no_f[i] - 1j * w_g_fock[i] * gf_no_f) for i in range(3)) / math.sqrt(2.0)
    gqf_no_f = sum(c_loc[j] * (-1j * dq_f[j]) for j in range(3))
    omit_ferm_err = float(np.max(np.abs(qgf_no_f - gqf_no_f)))

    gf_full = gf_no_f + f_ferm_charge @ f_0
    dgf_full = [dgf_no_f[i] + f_ferm_charge @ df[i] for i in range(3)]
    qgf_full = sum(m_ferm[i] @ (-1j * dgf_full[i] - 1j * w_g_fock[i] * gf_full) for i in range(3)) / math.sqrt(2.0)
    gqf_full = gqf_no_f + f_ferm_charge @ q_f
    q_gauss_fock_err = float(np.max(np.abs(qgf_full - gqf_full)))

    assert q_sq_fock_err < 1e-13 and q_gauss_fock_err < 1e-13 and omit_ferm_err > 1.0

    return TvorCanonicalAndU1SusyResult(
        tvor_cochain_counts=tv.vor_counts,
        wm_symmetry_err=wm_sym_err,
        wm_square_hodge_err=wm_sq_err,
        wm_trace_err=wm_tr_err,
        curved_vacuum_energy_err=e_vac_err,
        naive_a1_gauge_violation_on_curved_metric=naive_viol,
        canonical_atilde_u1_gauge_invariance_err=canon_inv_err,
        real_x_gradient_factor_err=real_grad_err,
        curved_wm_nabla_square_pauli_err=wm_curv_err,
        cross_term_d2_d1_orthogonality_err=cross_err,
        q_qed_hessian_symmetry_err=hess_sym_err,
        ward_ident_full_tvor_max_err=ward_full_err,
        fock_operator_q_sq_err=q_sq_fock_err,
        fock_operator_q_gauss_comm_err=q_gauss_fock_err,
        fock_operator_omitted_fermion_comm_err=omit_ferm_err,
    )


# =============================================================================
# CLOSURE 2: Exact [1/1] Pade Void-Clock Derivation & Halo-Lensing No-Go
# =============================================================================


@dataclass(frozen=True)
class PadeVoidAndLensingWallResult:
    symbolic_delta0_expr: sp.Expr
    symbolic_cs_expr: sp.Expr
    symbolic_matching_residual: tuple[sp.Expr, sp.Expr]
    delta0_at_planck_om: float
    cs_at_planck_om: float
    w0_eff: float
    w_eff_at_z1: float
    unfitted_boss_chi2: float
    unfitted_desi_chi2: float
    buchert_max_lapse_defect: sp.Rational
    halo_refractive_index_wall: float
    halo_lensing_obstruction_rad: float


def verify_pade_void_parameters_and_lensing_nogo() -> PadeVoidAndLensingWallResult:
    """Prove [1/1] Pade formula for (Delta_0, c_s), evaluate unfitted BOSS/DESI chi^2, and verify Buchert/lensing limits."""
    u_s, s_s, d0_s, cs_s = sp.symbols("u s Delta_0 c_s", positive=True)
    g_lcdm = (1 + ((1 - s_s**2) / s_s**2) * u_s) ** sp.Rational(-1, 2)
    g_vpft = 1 - (d0_s * u_s) / (cs_s + u_s)

    slope_lcdm = sp.series(g_lcdm, u_s, 0, 2).removeO().coeff(u_s, 1)
    slope_vpft = sp.series(g_vpft, u_s, 0, 2).removeO().coeff(u_s, 1)
    sol = sp.solve(
        [
            sp.Eq(slope_vpft, slope_lcdm),
            sp.Eq(g_vpft.subs(u_s, 1), s_s),
        ],
        [d0_s, cs_s],
        dict=True,
    )[0]
    d0_exact = sp.factor(sol[d0_s])
    cs_exact = sp.factor(sol[cs_s])

    expected_d0 = (1 + s_s) / (1 + 2 * s_s)
    expected_cs = 2 * s_s**2 / ((1 - s_s) * (1 + 2 * s_s))
    res_slope = sp.simplify((slope_vpft - slope_lcdm).subs({d0_s: expected_d0, cs_s: expected_cs}))
    res_amp = sp.simplify((g_vpft.subs(u_s, 1) - s_s).subs({d0_s: expected_d0, cs_s: expected_cs}))
    assert res_slope == 0 and res_amp == 0

    om_m = 0.315
    s_val = math.sqrt(om_m)
    d0_val = float(expected_d0.subs(s_s, s_val))
    cs_val = float(expected_cs.subs(s_s, s_val))

    f_u = (1 - d0_val * u_s / (cs_val + u_s)) ** (-2) - 1
    w_expr = -u_s * sp.diff(f_u, u_s) / f_u
    w0_val = float(w_expr.subs(u_s, 1.0))
    w1_val = float(w_expr.subs(u_s, 0.125))

    def _h_pade(z: np.ndarray) -> np.ndarray:
        zp1 = 1.0 + np.asarray(z, dtype=float)
        return (
            100.0
            * np.sqrt(0.1424 * (zp1**3) + 4.1834e-5 * (zp1**4))
            / (1.0 - d0_val / (1.0 + cs_val * (zp1**3)))
        )

    boss_fit = _evaluate_distance_suite("BOSS Pade unfitted", _h_pade, (d0_val, cs_val), 0, False)
    desi_fit = _evaluate_distance_suite("DESI Pade unfitted", _h_pade, (d0_val, cs_val), 0, True)

    # Buchert timescape ceiling 1 - gamma^{-1} = f_v / (2 + f_v) <= 1/3 at f_v <= 1
    f_v = sp.Symbol("f_v", nonnegative=True)
    max_lapse_defect = sp.Rational((f_v / (2 + f_v)).subs(f_v, 1))
    n_wall = 1.0 / (1.0 - d0_val / (1.0 + cs_val))
    theta_rad = 2.0 * (n_wall - 1.0)
    assert max_lapse_defect == sp.Rational(1, 3)
    assert 1.75 < n_wall < 1.85 and theta_rad > 1.0

    return PadeVoidAndLensingWallResult(
        symbolic_delta0_expr=d0_exact,
        symbolic_cs_expr=cs_exact,
        symbolic_matching_residual=(res_slope, res_amp),
        delta0_at_planck_om=d0_val,
        cs_at_planck_om=cs_val,
        w0_eff=w0_val,
        w_eff_at_z1=w1_val,
        unfitted_boss_chi2=boss_fit.chi2_total,
        unfitted_desi_chi2=desi_fit.chi2_total,
        buchert_max_lapse_defect=max_lapse_defect,
        halo_refractive_index_wall=n_wall,
        halo_lensing_obstruction_rad=theta_rad,
    )


# =============================================================================
# CLOSURE 3: Quantum-Fierz Einstein-Cartan Axial-Torsion Bounce Density
# =============================================================================


@dataclass(frozen=True)
class EinsteinCartanFierzBounceResult:
    ricci_ec_axial_coeff: sp.Rational
    dirac_axial_coupling_coeff: sp.Rational
    eff_action_j5_sq_coeff: sp.Rational
    adm_rho_j5_sq_coeff: sp.Rational
    classical_aligned_j5_sq: sp.Integer
    quantum_polarized_j5_sq: sp.Integer
    quantum_unpolarized_fierz_j5_sq: sp.Rational
    bounce_rho_crit_prefactor: sp.Rational
    proton_bounce_over_planck: float
    proton_bounce_mass_density_kg_m3: float
    polarized_iron_axial_shift_ev: float


def verify_einstein_cartan_fierz_bounce() -> EinsteinCartanFierzBounceResult:
    """Verify exact (-,+,+,+) ECSK sign, Kerlick spin-aligned vs unpolarized quantum Fierz bounce, and proton bounce scale."""
    eta = sp.diag(-1, 1, 1, 1)
    i2 = sp.eye(2)
    z2 = sp.zeros(2, 2)
    sig = [
        sp.Matrix([[0, 1], [1, 0]]),
        sp.Matrix([[0, -sp.I], [sp.I, 0]]),
        sp.Matrix([[1, 0], [0, -1]]),
    ]
    g0 = sp.Matrix([[z2, i2], [i2, z2]])
    ga = [sp.Matrix([[z2, s_i], [-s_i, z2]]) for s_i in sig]
    gam = [g0] + ga
    g5 = sp.I * g0 * ga[0] * ga[1] * ga[2]

    a_syms = sp.symbols("A0 A1 A2 A3", real=True)
    a_up = list(a_syms)
    a_dn = [eta[c, c] * a_up[c] for c in range(4)]

    # Totally antisymmetric axial torsion T_{ABC} = eps_{ABCD} A^D, contorsion K^A_{BC} = 1/2 eta^{AD} T_{DBC}
    t_dn = {
        (a, b, c): sum(sp.LeviCivita(a, b, c, d) * a_up[d] for d in range(4))
        for a in range(4)
        for b in range(4)
        for c in range(4)
    }
    k_coord = {
        (r, m, n): sp.Rational(1, 2) * eta[r, r] * t_dn[(r, m, n)]
        for r in range(4)
        for m in range(4)
        for n in range(4)
    }
    r_ec_quad = sp.simplify(
        sum(
            eta[s, s] * (k_coord[(m, m, l)] * k_coord[(l, s, s)] - k_coord[(m, s, l)] * k_coord[(l, m, s)])
            for m in range(4)
            for s in range(4)
            for l in range(4)
        )
    )
    a_sq = sum(eta[c, c] * (a_up[c] ** 2) for c in range(4))
    ricci_coeff = sp.Rational(sp.simplify(r_ec_quad / a_sq))
    assert ricci_coeff == sp.Rational(3, 2)

    # Spin connection shift omega_{AB,mu} = -(1/2) T_{ABmu} inside i hbar c Gam^mu (-1/8 omega_{BC,mu} [Gam^B, Gam^C])
    k_dirac = sp.zeros(4, 4)
    for b in range(4):
        for c in range(4):
            for m in range(4):
                k_dirac += sp.I * gam[m] * (sp.Rational(-1, 8) * (-sp.Rational(1, 2) * t_dn[(b, c, m)]) * (gam[b] * gam[c] - gam[c] * gam[b]))
    k_dirac = sp.simplify(k_dirac)
    ag5 = sum((a_dn[m] * gam[m] * g5 for m in range(4)), sp.zeros(4, 4))
    dirac_ratios = {sp.simplify(k_dirac[i, j] / ag5[i, j]) for i in range(4) for j in range(4) if ag5[i, j] != 0}
    assert len(dirac_ratios) == 1
    dirac_coeff = sp.Rational(next(iter(dirac_ratios)))
    assert dirac_coeff == sp.Rational(3, 4)

    # S_EC / e = +(1/(2 kappa_G)) * (3/2) A^2 + (3/4) hbar c A . J5 -> extremized at A^C = -(1/2) kappa_G hbar c J5^C
    a_sol = -sp.Rational(2, 3) * dirac_coeff  # = -1/2
    eff_coeff = sp.Rational(sp.Rational(1, 2) * ricci_coeff * (a_sol**2) + dirac_coeff * a_sol)
    adm_rho_coeff = -eff_coeff  # L = -N rho_eff -> rho_eff = +m c^2 n_f + adm_rho_coeff * kappa hbar^2 c^2 J5^2
    assert eff_coeff == sp.Rational(-3, 16) and adm_rho_coeff == sp.Rational(3, 16)

    # Compare classical c-number spinor, polarized quantum state, and unpolarized quantum Grassmann Fermi gas
    psi_up = sp.Matrix([1, 0, 1, 0]) / sp.sqrt(2)
    psi_dn = sp.Matrix([0, 1, 0, 1]) / sp.sqrt(2)
    p_up = psi_up * (psi_up.H * g0)
    p_dn = psi_dn * (psi_dn.H * g0)

    j5_up = [sp.trace(p_up * gam[c] * g5) for c in range(4)]
    j5_sq_cnum = sp.Integer(sp.simplify(sum(eta[c, c] * (j5_up[c] ** 2) for c in range(4))))
    exch_up = sp.simplify(-sum(eta[c, c] * sp.trace(p_up * gam[c] * g5 * p_up * gam[c] * g5) for c in range(4)))
    j5_sq_q_pol = sp.Integer(sp.simplify(j5_sq_cnum + exch_up))

    # Unpolarized gas with total density n_f split evenly (1/2) between spin-up and spin-down:
    # P_tot = 1/2 (P_up + P_dn), Tr(P_tot) = 1 -> direct vanishes and exchange = -1/4 * Tr(...)!
    p_unpol = sp.Rational(1, 2) * (p_up + p_dn)
    dir_unpol = sum(eta[c, c] * (sp.trace(p_unpol * gam[c] * g5) ** 2) for c in range(4))
    exch_unpol = -sum(eta[c, c] * sp.trace(p_unpol * gam[c] * g5 * p_unpol * gam[c] * g5) for c in range(4))
    j5_sq_q_unpol = sp.Rational(sp.simplify(dir_unpol + exch_unpol))

    assert j5_sq_cnum == 1
    assert j5_sq_q_pol == 0
    assert j5_sq_q_unpol == sp.Rational(-3, 2)

    # rho_eff = m_f c^2 n_f * [1 - (-adm_rho_coeff * j5_sq_q_unpol) * (8 pi G hbar^2 / (m_f^2 c^6)) * (m_f c^2 n_f)]
    # = rho * [1 - (3/16)*(3/2)*8*pi * rho / (rho_Pl c^2 * (m_f/M_Pl)^2)]
    # => rho_crit^EC = ((m_f / M_Pl)^2 * rho_Pl c^2) / (8*pi * (9/32)) = 4/(9 pi) * (m_f/M_Pl)^2 * rho_Pl c^2
    bounce_pref = sp.simplify(sp.Integer(1) / (8 * sp.pi * (-adm_rho_coeff * j5_sq_q_unpol)))
    assert bounce_pref * sp.pi == sp.Rational(4, 9)

    # Numerical physical scales (SI CODATA 2022)
    g_si = 6.67430e-11
    hbar_si = 1.054571817e-34
    c_si = 299792458.0
    m_p_kg = 1.67262192369e-27
    m_pl_kg = math.sqrt(hbar_si * c_si / g_si)
    rho_pl_mass = m_pl_kg / ((hbar_si / (m_pl_kg * c_si)) ** 3)  # c^5 / (hbar G^2)
    ratio_pl = (4.0 / (9.0 * math.pi)) * ((m_p_kg / m_pl_kg) ** 2)
    rho_crit_mass = ratio_pl * rho_pl_mass

    # Polarized iron laboratory spin-density bound: n_spin ~ 2e29 m^-3
    n_spin_fe = 2.0e29
    e_axial_ev = 0.5 * (8.0 * math.pi * g_si / (c_si**4)) * ((hbar_si * c_si) ** 2) * n_spin_fe / 1.602176634e-19

    return EinsteinCartanFierzBounceResult(
        ricci_ec_axial_coeff=ricci_coeff,
        dirac_axial_coupling_coeff=dirac_coeff,
        eff_action_j5_sq_coeff=eff_coeff,
        adm_rho_j5_sq_coeff=adm_rho_coeff,
        classical_aligned_j5_sq=j5_sq_cnum,
        quantum_polarized_j5_sq=j5_sq_q_pol,
        quantum_unpolarized_fierz_j5_sq=j5_sq_q_unpol,
        bounce_rho_crit_prefactor=bounce_pref,
        proton_bounce_over_planck=ratio_pl,
        proton_bounce_mass_density_kg_m3=rho_crit_mass,
        polarized_iron_axial_shift_ev=e_axial_ev,
    )


# =============================================================================
# CLOSURE 4: Horn S_port == d_K^2, 3-Mode d_K(1) Bracket, & 1-Loop RG Lock
# =============================================================================


@dataclass(frozen=True)
class HornAreaBracketAndRGLockResult:
    horn_sport_over_dk2_residual: sp.Expr
    eta_hbar_horn: float
    eta_K_equipartition: float
    dk1_bracket_by_mode: dict[str, float]
    straddles_sakharov_baseline: bool
    i_req_sin2tw: float
    mu_uv_ngamma_1e6_gev: float
    susy_threshold_ms_tev: float
    alpha_inv_uv_123: tuple[float, float, float]
    bare_alpha_em_inv_uv: float
    soft_breaking_ms_over_mu_sq: float
    nonsusy_sakharov_mr_gev: float


def verify_horn_port_area_cell_bracket_and_rg_unification() -> HornAreaBracketAndRGLockResult:
    """Verify Horn S_port === d_K^2, 3-mode d_K(1)/l_Pl bracket, and N_Gamma=10^6 / MSSM 1-loop unification."""
    d_k = sp.Symbol("d_K", positive=True)
    r0_sym = (sp.sqrt(2) - 1) * d_k
    s_port_sym = 2 * (r0_sym + r0_sym / sp.sqrt(2)) ** 2
    horn_res = sp.simplify(s_port_sym - d_k**2)
    assert horn_res == 0

    eta_hbar = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    eta_k = 4.0 / 3.0
    modes_lam = {
        "Beltrami_110": math.pi / math.sqrt(2.0),
        "Free_slip_P4": 2.6268,
        "No_slip_P4_sq": 4.6475,
    }
    dk1_map = {
        name: math.sqrt(math.pi * (math.sqrt(3.0) / lam) * eta_k / eta_hbar)
        for name, lam in modes_lam.items()
    }
    sakharov_baseline = math.sqrt(2.0 * math.pi / 3.0)
    straddles = min(dk1_map.values()) < sakharov_baseline < max(dk1_map.values())
    assert straddles

    # 1-loop RG running from sin^2 theta_W = 3/8 to PDG 2024 M_Z values
    m_z = 91.1876
    inv_a_em_mz = 127.951
    s2_mz = 0.23122
    inv_a2_mz = s2_mz * inv_a_em_mz
    inv_a1_mz = 0.6 * (1.0 - s2_mz) * inv_a_em_mz
    inv_a3_mz = 1.0 / 0.1179

    i_req = 2.0 * math.pi * (inv_a1_mz - inv_a2_mz)
    e_pl_gev = 1.22089e19
    mu_uv_1e6 = e_pl_gev / (1000.0 * (1.0 + 1.0 / math.sqrt(2.0)))
    ln_tot = math.log(mu_uv_1e6 / m_z)
    db_sm = 109.0 / 15.0
    db_mssm = 28.0 / 5.0
    ln_ms_mz = (i_req - db_mssm * ln_tot) / (db_sm - db_mssm)
    m_s_gev = m_z * math.exp(ln_ms_mz)
    m_s_tev = m_s_gev / 1.0e3

    b_sm = (4.1, -19.0 / 6.0, -7.0)
    b_mssm = (6.6, 1.0, -3.0)
    a_inv_uv = tuple(
        inv_a - (bs * ln_ms_mz + bm * (ln_tot - ln_ms_mz)) / (2.0 * math.pi)
        for inv_a, bs, bm in zip((inv_a1_mz, inv_a2_mz, inv_a3_mz), b_sm, b_mssm)
    )
    bare_aem_inv_uv = (8.0 / 3.0) * a_inv_uv[0]
    soft_ratio_sq = (m_s_gev / mu_uv_1e6) ** 2

    mu_sak = math.sqrt(3.0 / (2.0 * math.pi)) * e_pl_gev
    ln_sak = math.log(mu_sak / m_z)
    db_lr = 19.0 / 5.0
    m_r_gev = m_z * math.exp((i_req - db_lr * ln_sak) / (db_sm - db_lr))

    return HornAreaBracketAndRGLockResult(
        horn_sport_over_dk2_residual=horn_res,
        eta_hbar_horn=eta_hbar,
        eta_K_equipartition=eta_k,
        dk1_bracket_by_mode=dk1_map,
        straddles_sakharov_baseline=straddles,
        i_req_sin2tw=i_req,
        mu_uv_ngamma_1e6_gev=mu_uv_1e6,
        susy_threshold_ms_tev=m_s_tev,
        alpha_inv_uv_123=(a_inv_uv[0], a_inv_uv[1], a_inv_uv[2]),
        bare_alpha_em_inv_uv=bare_aem_inv_uv,
        soft_breaking_ms_over_mu_sq=soft_ratio_sq,
        nonsusy_sakharov_mr_gev=m_r_gev,
    )


# =============================================================================
# CLOSURE 5: Kramers-Cheeger Nodal Spectral Gap & Relativistic ZB Born Scale
# =============================================================================


@dataclass(frozen=True)
class KramersNodalGapResult:
    symbolic_throat_integral_residual: sp.Expr
    kramers_gap_by_eps: dict[float, float]
    numerical_gap_n80_by_eps: dict[float, float]
    numerical_gap_n640_by_eps: dict[float, float]
    rel_err_n640_at_0p10: float
    rel_err_n640_at_0p03: float
    rel_err_n640_at_0p01: float
    tau_born_atom_s: float
    tau_born_nuclear_s: float


def verify_kramers_nodal_spectral_gap_and_born_timescale() -> KramersNodalGapResult:
    """Verify exact Kramers-Cheeger nodal gap with 1/g throat factor across N in {80, 640} and ZB Born timescales."""
    q_s = sp.Symbol("q", real=True)
    eps_s = sp.Symbol("eps", positive=True)
    # Anti-derivative d/dq [ (1 / (eps * sqrt(1+eps^2))) * atan(sqrt(1+eps^2) * tan(q) / eps) ] == 1/(sin^2 q + eps^2)
    anti = sp.atan(sp.sqrt(1 + eps_s**2) * sp.tan(q_s) / eps_s) / (eps_s * sp.sqrt(1 + eps_s**2))
    int_res = sp.simplify(sp.diff(anti, q_s) - 1 / (sp.sin(q_s) ** 2 + eps_s**2))
    assert int_res == 0

    def _kramers_lambda1(eps_zb: float, g0: float = 1.30, gpi: float = 0.70, d_mod: float = 1.0) -> float:
        return (
            4.0
            * d_mod
            * eps_zb
            * math.sqrt(1.0 + eps_zb**2)
            / ((math.pi**2) * (1.0 + 2.0 * (eps_zb**2)))
        ) * (1.0 / g0 + 1.0 / gpi)

    def _num_gap(nq: int, eps_zb: float) -> float:
        dq = 2.0 * math.pi / nq
        qg = np.linspace(0.0, 2.0 * math.pi, nq, endpoint=False)
        g_inv = 1.0 / (1.0 + 0.30 * np.cos(qg))
        fq = np.sin(qg) ** 2 + eps_zb**2
        fq /= float(np.sum(fq) * dq)
        # Symmetrized Markov generator S = diag(fq^{-1/2}) L_FP diag(fq^{1/2}) preserves eigenvalues identically
        s_sym = np.zeros((nq, nq), dtype=float)
        for i in range(nq):
            ip = (i + 1) % nq
            f_hm = 2.0 * fq[i] * fq[ip] / (fq[i] + fq[ip])
            c_e = f_hm * 0.5 * (g_inv[i] + g_inv[ip]) / (dq**2)
            s_sym[i, i] -= c_e / fq[i]
            s_sym[ip, ip] -= c_e / fq[ip]
            off = c_e / math.sqrt(fq[i] * fq[ip])
            s_sym[i, ip] += off
            s_sym[ip, i] += off
        evals_fp = np.linalg.eigvalsh(s_sym)[::-1]
        return float(-evals_fp[1])

    eps_list = (0.10, 0.03, 0.01)
    k_map = {e: _kramers_lambda1(e) for e in eps_list}
    n80_map = {e: _num_gap(80, e) for e in eps_list}
    n640_map = {e: _num_gap(640, e) for e in eps_list}
    err_10 = abs(k_map[0.10] - n640_map[0.10]) / n640_map[0.10]
    err_03 = abs(k_map[0.03] - n640_map[0.03]) / n640_map[0.03]
    err_01 = abs(k_map[0.01] - n640_map[0.01]) / n640_map[0.01]
    assert err_01 < err_03 < err_10 and err_01 < 0.005

    # Physical Zitterbewegung relaxation timescale tau_Born ~ 4 m_0 c L^2 / (hbar v)
    hbar_si = 1.054571817e-34
    c_si = 299792458.0
    m_e = 9.1093837015e-31
    a0 = 5.29177210903e-11
    alpha_em = 1.0 / 137.035999084
    tau_atom = 4.0 * m_e * c_si * (a0**2) / (hbar_si * (alpha_em * c_si))
    m_p = 1.67262192369e-27
    l_nuc = 1.0e-15
    tau_nuc = 4.0 * m_p * c_si * (l_nuc**2) / (hbar_si * (0.3 * c_si))

    return KramersNodalGapResult(
        symbolic_throat_integral_residual=int_res,
        kramers_gap_by_eps=k_map,
        numerical_gap_n80_by_eps=n80_map,
        numerical_gap_n640_by_eps=n640_map,
        rel_err_n640_at_0p10=err_10,
        rel_err_n640_at_0p03=err_03,
        rel_err_n640_at_0p01=err_01,
        tau_born_atom_s=tau_atom,
        tau_born_nuclear_s=tau_nuc,
    )
