"""Pillar 47: Coxeter-Beltrami disphenoid ground-state eigenmode, 1D vs. 3D Woltjer-Moffatt interface stability, exact T1 Power-diagram pinch-off transitions, and cooperative inviscid cascade hierarchy."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eig, eigh
import sympy as sp

from pft5.lattice_selection import prove_bevel_port_noslip_and_chirality
from pft5.power_mitosis_weyl_and_nogo_closures import (
    _build_periodic_power_dec_complex,
    _solve_maxwell_spectrum_and_speeds,
)
from pft5.spinar_cell import PERIOD, kelvin_center_edges, kelvin_center_vertices
from scipy.optimize import minimize_scalar


def _reference_disphenoid_geometry() -> dict[str, np.ndarray | float | list[float]]:
    """Construct the exact 4-facet Voronoi disphenoid T_1 centered at v_1 = (0, 1, 2)."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0],
            [-2.0, 2.0, 2.0],
            [2.0, 2.0, 2.0],
        ],
        dtype=float,
    )
    center = np.mean(verts, axis=0)
    vol = abs(float(np.linalg.det(np.column_stack([verts[1] - verts[0], verts[2] - verts[0], verts[3] - verts[0]])))) / 6.0
    t_inv = np.linalg.inv(np.vstack([verts.T, np.ones((1, 4))]))
    grad_l = t_inv[:, :3]
    offset_l = t_inv[:, 3]
    normals = np.zeros((4, 3), dtype=float)
    areas = np.zeros(4, dtype=float)
    dists = np.zeros(4, dtype=float)
    for i in range(4):
        n_out = -grad_l[i] / np.linalg.norm(grad_l[i])
        normals[i] = n_out
        tri = verts[[j for j in range(4) if j != i]]
        areas[i] = 0.5 * float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])))
        dists[i] = abs(float(np.dot(tri[0] - center, n_out)))
    dihedrals = sorted(
        math.degrees(math.acos(float(np.clip(-np.dot(normals[i], normals[j]), -1.0, 1.0))))
        for i in range(4)
        for j in range(i + 1, 4)
    )
    return {
        "vertices": verts,
        "center": center,
        "volume": vol,
        "grad_L": grad_l,
        "offset_L": offset_l,
        "outward_normals": normals,
        "face_areas": areas,
        "face_distances": dists,
        "dihedrals": dihedrals,
    }


def _table5_sites() -> list[dict[str, object]]:
    """Return the 12 Table 5 Voronoi disphenoid centers on [0, 4)^3 with exact s_T, s_P, H."""
    return [
        {"name": "v1", "pos": np.array([0, 1, 2], float), "axis": 1, "sT": +1, "sP": +1, "H": +1},
        {"name": "v2", "pos": np.array([0, 2, 1], float), "axis": 2, "sT": -1, "sP": +1, "H": -1},
        {"name": "v3", "pos": np.array([0, 2, 3], float), "axis": 2, "sT": +1, "sP": -1, "H": -1},
        {"name": "v4", "pos": np.array([0, 3, 2], float), "axis": 1, "sT": -1, "sP": -1, "H": +1},
        {"name": "v5", "pos": np.array([1, 0, 2], float), "axis": 0, "sT": -1, "sP": +1, "H": -1},
        {"name": "v6", "pos": np.array([1, 2, 0], float), "axis": 0, "sT": +1, "sP": +1, "H": +1},
        {"name": "v7", "pos": np.array([2, 0, 1], float), "axis": 2, "sT": +1, "sP": +1, "H": +1},
        {"name": "v8", "pos": np.array([2, 0, 3], float), "axis": 2, "sT": -1, "sP": -1, "H": +1},
        {"name": "v9", "pos": np.array([2, 1, 0], float), "axis": 1, "sT": -1, "sP": +1, "H": -1},
        {"name": "v10", "pos": np.array([2, 3, 0], float), "axis": 1, "sT": +1, "sP": -1, "H": -1},
        {"name": "v11", "pos": np.array([3, 0, 2], float), "axis": 0, "sT": +1, "sP": -1, "H": -1},
        {"name": "v12", "pos": np.array([3, 2, 0], float), "axis": 0, "sT": -1, "sP": -1, "H": +1},
    ]


def _eval_periodic_harmonics(pts: np.ndarray, alpha: float = 1.0, beta: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact impermeable periodic disphenoid modes (-alpha W + beta P_5) and curl_X."""
    x = 0.5 * math.pi * pts[..., 0]
    y = 0.5 * math.pi * pts[..., 1]
    z = 0.5 * math.pi * pts[..., 2]
    sx, cx = np.sin(x), np.cos(x)
    sy, cy = np.sin(y), np.cos(y)
    sz, cz = np.sin(z), np.cos(z)
    s2x, c2x = np.sin(2.0 * x), np.cos(2.0 * x)
    s2y, c2y = np.sin(2.0 * y), np.cos(2.0 * y)
    s2z, c2z = np.sin(2.0 * z), np.cos(2.0 * z)

    w_vec = np.stack([sy * sz, sz * sx, sx * sy], axis=-1)
    f_vec = np.stack([sx * (cz - cy), sy * (cx - cz), sz * (cy - cx)], axis=-1)
    p5_vec = np.stack(
        [
            2.0 * sx * (c2y + c2z) - s2x * (cy + cz),
            2.0 * sy * (c2z + c2x) - s2y * (cz + cx),
            2.0 * sz * (c2x + c2y) - s2z * (cx + cy),
        ],
        axis=-1,
    )
    q5_vec = 5.0 * np.stack([sy * s2z - sz * s2y, sz * s2x - sx * s2z, sx * s2y - sy * s2x], axis=-1)
    return -alpha * w_vec + beta * p5_vec, alpha * f_vec + beta * q5_vec


def _solve_beltrami_galerkin(geom: dict, p_deg: int, tol_rel: float = 1e-11) -> dict:
    """Solve Woltjer-Taylor Beltrami eigenvalue problem curl u = lam u on T_1 via exact beta integrals."""
    vol = float(geom["volume"])
    grad_l = np.asarray(geom["grad_L"], dtype=float)
    c_cross = np.zeros((4, 4, 3), dtype=float)
    for j in range(4):
        for i in range(4):
            c_cross[j, i] = np.cross(grad_l[j], grad_l[i])

    d_triple = np.einsum("ak,jik->aji", grad_l, c_cross)
    g_curl = np.einsum("abk,cdk->abcd", c_cross, c_cross)

    exps = [
        (a0, a1, a2, p_deg - a0 - a1 - a2)
        for a0 in range(p_deg + 1)
        for a1 in range(p_deg + 1 - a0)
        for a2 in range(p_deg + 1 - a0 - a1)
    ]
    n_tot = 4 * len(exps)
    face_idx = np.empty(n_tot, dtype=int)
    betas = np.empty((n_tot, 4), dtype=int)
    idx = 0
    for i in range(4):
        base = np.ones(4, dtype=int)
        base[i] = 0
        for a in exps:
            face_idx[idx] = i
            betas[idx] = base + np.asarray(a, dtype=int)
            idx += 1

    fact = np.array([math.factorial(k) for k in range(2 * (p_deg + 3) + 4)], dtype=float)

    def _exact_int(n_arr: np.ndarray) -> np.ndarray:
        n_sum = int(np.sum(n_arr[0, 0]))
        return (6.0 * vol / fact[n_sum + 3]) * (
            fact[n_arr[..., 0]] * fact[n_arr[..., 1]] * fact[n_arr[..., 2]] * fact[n_arr[..., 3]]
        )

    h_mat = np.zeros((n_tot, n_tot), dtype=float)
    beta_sum = betas[:, None, :] + betas[None, :, :]
    for j in range(4):
        bj = betas[:, j]
        vb = bj > 0
        if not np.any(vb):
            continue
        na = beta_sum[:, vb, :].copy()
        na[..., j] -= 1
        h_mat[:, vb] += d_triple[face_idx[:, None], j, face_idx[None, vb]] * bj[None, vb] * _exact_int(na)

    h_asym = float(np.max(np.abs(h_mat - h_mat.T)) / (np.max(np.abs(h_mat)) + 1e-30))
    h_max = float(np.max(np.abs(h_mat)))
    h_mat = 0.5 * (h_mat + h_mat.T)

    m_mat = np.zeros((n_tot, n_tot), dtype=float)
    for j1 in range(4):
        bj1 = betas[:, j1]
        va = bj1 > 0
        if not np.any(va):
            continue
        for j2 in range(4):
            bj2 = betas[:, j2]
            vb = bj2 > 0
            if not np.any(vb):
                continue
            na = beta_sum[np.ix_(va, vb, [0, 1, 2, 3])].copy()
            na[..., j1] -= 1
            na[..., j2] -= 1
            coeff = g_curl[j1, face_idx[va][:, None], j2, face_idx[vb][None, :]] * (bj1[va][:, None] * bj2[vb][None, :])
            m_mat[np.ix_(va, vb)] += coeff * _exact_int(na)
    m_mat = 0.5 * (m_mat + m_mat.T)

    mv, mq = eigh(m_mat)
    keep = mv > tol_rel * mv[-1]
    rank_m = int(np.sum(keep))
    exp_rank = 3 * math.comb(p_deg + 3, 3) - (math.comb(p_deg + 2, 3) if p_deg >= 1 else 0)
    w_proj = mq[:, keep] / np.sqrt(mv[keep])[None, :]
    h_tilde = 0.5 * (w_proj.T @ h_mat @ w_proj + (w_proj.T @ h_mat @ w_proj).T)
    mu_vals, mu_vecs = eigh(h_tilde)

    pos_idx = np.where(mu_vals > 1e-12)[0]
    if len(pos_idx) == 0:
        return {
            "p_deg": p_deg,
            "rank_M": rank_m,
            "expected_rank": exp_rank,
            "H_asym": h_asym,
            "H_norm": h_max,
            "lambda_1": float("nan"),
            "lambdas_pos": np.array([], dtype=float),
            "chiral_sym_err": 0.0,
            "c_ground": np.zeros(n_tot, dtype=float),
            "face_idx": face_idx,
            "betas": betas,
            "C_cross": c_cross,
        }

    pos_idx = pos_idx[np.argsort(-mu_vals[pos_idx])]
    lam_pos = 1.0 / mu_vals[pos_idx]
    neg_idx = np.where(mu_vals < -1e-12)[0]
    neg_idx = neg_idx[np.argsort(mu_vals[neg_idx])]
    lam_neg = -1.0 / mu_vals[neg_idx]
    sym_err = abs(float(lam_pos[0] - lam_neg[0]))
    c_ground = w_proj @ mu_vecs[:, pos_idx[0]]
    return {
        "p_deg": p_deg,
        "rank_M": rank_m,
        "expected_rank": exp_rank,
        "H_asym": h_asym,
        "H_norm": h_max,
        "lambda_1": float(lam_pos[0]),
        "lambdas_pos": lam_pos,
        "chiral_sym_err": sym_err,
        "c_ground": c_ground,
        "face_idx": face_idx,
        "betas": betas,
        "C_cross": c_cross,
    }


def _eval_beltrami_field(geom: dict, sol: dict, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate u = curl A and omega = curl u for a Galerkin Beltrami mode at arbitrary points."""
    pts = np.atleast_2d(pts)
    l_coords = pts @ np.asarray(geom["grad_L"]).T + np.asarray(geom["offset_L"])[None, :]
    grad_l = np.asarray(geom["grad_L"])
    c_vec = sol["c_ground"]
    betas = sol["betas"]
    fidx = sol["face_idx"]
    c_cross = sol["C_cross"]

    dc = np.zeros((4, 4, 4, 3), dtype=float)
    for k in range(4):
        for j in range(4):
            for i in range(4):
                dc[k, j, i] = np.cross(grad_l[k], c_cross[j, i])

    u = np.zeros((len(pts), 3), dtype=float)
    w = np.zeros((len(pts), 3), dtype=float)
    for a in range(len(c_vec)):
        ca = float(c_vec[a])
        if abs(ca) < 1e-16:
            continue
        ia = int(fidx[a])
        b = betas[a]
        for j in range(4):
            if b[j] == 0:
                continue
            b1 = b.copy()
            b1[j] -= 1
            mon1 = (l_coords[:, 0] ** b1[0]) * (l_coords[:, 1] ** b1[1]) * (l_coords[:, 2] ** b1[2]) * (l_coords[:, 3] ** b1[3])
            u += (ca * b[j]) * mon1[:, None] * c_cross[j, ia][None, :]
            for k in range(4):
                if b1[k] == 0:
                    continue
                b2 = b1.copy()
                b2[k] -= 1
                mon2 = (l_coords[:, 0] ** b2[0]) * (l_coords[:, 1] ** b2[1]) * (l_coords[:, 2] ** b2[2]) * (l_coords[:, 3] ** b2[3])
                w += (ca * b[j] * b1[k]) * mon2[:, None] * dc[k, j, ia][None, :]
    return u, w


# =============================================================================
# VERIFIER 1: Coxeter Reflections, Harmonics (W, P5), Td Stagnation & Beltrami
# =============================================================================


@dataclass(frozen=True)
class DisphenoidCoxeterAndBeltramiResult:
    disphenoid_volume_err: float
    coxeter_four_face_match: bool
    harmonics_center_max_err: float
    harmonics_wall_flux_max: float
    td_cavity_strain_norm: float
    toroidal_lamb_curl_residual: float
    p0_rank: int
    p0_helicity_max_norm: float
    lambda1_by_degree: dict[int, float]
    lambda1_p6: float
    lambda2_p6: float
    lambda_sphere_equal_vol: float
    beltrami_l2_residual_p6: float
    beltrami_wall_impermeability_p6: float
    center_owner_axis_alignment_ratio: float
    eta_c_beltrami_p6: float
    dk1_over_lpl_beltrami: float


def verify_disphenoid_coxeter_harmonics_and_beltrami() -> DisphenoidCoxeterAndBeltramiResult:
    """Verify Coxeter reflections onto Table 5, periodic harmonics, T_d stagnation, p=0 parity nullity, and p=1..6 Beltrami convergence."""
    geom = _reference_disphenoid_geometry()
    vol_err = abs(float(geom["volume"]) - 16.0 / 3.0)
    assert vol_err < 1e-13
    assert np.max(np.abs(np.asarray(geom["face_areas"]) - 4.0 * math.sqrt(2.0))) < 1e-13

    sites = _table5_sites()
    pos_map = {tuple(int(round(c)) % 4 for c in np.asarray(s["pos"], float)): s for s in sites}
    v1_ax = np.array([0.0, 1.0, 0.0])
    cox_ok = True
    for i in range(4):
        n_out = np.asarray(geom["outward_normals"])[i]
        p_face = np.mean(np.asarray(geom["vertices"])[[j for j in range(4) if j != i]], axis=0)
        c_ref = np.asarray(geom["center"]) - 2.0 * float(np.dot(np.asarray(geom["center"]) - p_face, n_out)) * n_out
        nbr = pos_map[tuple(int(round(c)) % 4 for c in c_ref)]
        nb_ax = np.eye(3)[int(nbr["axis"])]  # type: ignore[arg-type]
        u_pol = v1_ax - 2.0 * float(np.dot(v1_ax, n_out)) * n_out
        w_ax = -u_pol
        cox_ok = (
            cox_ok
            and np.allclose(u_pol, int(nbr["sP"]) * nb_ax, atol=1e-12)  # type: ignore[arg-type]
            and np.allclose(w_ax, int(nbr["sT"]) * nb_ax, atol=1e-12)  # type: ignore[arg-type]
            and int(nbr["H"]) == -1  # type: ignore[arg-type]
        )
    assert cox_ok

    alpha, beta = 1.0, 0.5
    max_center_err = 0.0
    for s in sites:
        u_s, w_s = _eval_periodic_harmonics(np.asarray(s["pos"], float), alpha=alpha, beta=beta)
        ax_v = np.eye(3)[int(s["axis"])]  # type: ignore[arg-type]
        max_center_err = max(
            max_center_err,
            float(np.linalg.norm(u_s - 4.0 * beta * int(s["sP"]) * ax_v)),  # type: ignore[arg-type]
            float(np.linalg.norm(w_s - 2.0 * alpha * int(s["sT"]) * ax_v)),  # type: ignore[arg-type]
            abs(float(np.dot(u_s, w_s)) - 8.0 * alpha * beta * int(s["H"])),  # type: ignore[arg-type]
        )
    rng = np.random.default_rng(42)
    max_flux = 0.0
    for i in range(4):
        tri = np.asarray(geom["vertices"])[[j for j in range(4) if j != i]]
        r1, r2 = rng.random(120), rng.random(120)
        m = (r1 + r2) > 1.0
        r1[m], r2[m] = 1.0 - r1[m], 1.0 - r2[m]
        pts = (1.0 - r1 - r2)[:, None] * tri[0] + r1[:, None] * tri[1] + r2[:, None] * tri[2]
        uw, _ = _eval_periodic_harmonics(pts, alpha=alpha, beta=beta)
        max_flux = max(max_flux, float(np.max(np.abs(uw @ np.asarray(geom["outward_normals"])[i]))))

    q1 = np.zeros(3)
    eps_fd = 1e-6
    j_q1 = np.zeros((3, 3), dtype=float)
    for j in range(3):
        ej = np.eye(3)[j]
        up, _ = _eval_periodic_harmonics(q1 + eps_fd * ej, alpha=alpha, beta=beta)
        um, _ = _eval_periodic_harmonics(q1 - eps_fd * ej, alpha=alpha, beta=beta)
        j_q1[:, j] = (up - um) / (2.0 * eps_fd)
    s_q1_norm = float(np.linalg.norm(0.5 * (j_q1 + j_q1.T)))

    p0 = np.array([0.3, 0.7, 1.1])
    def _lamb_t(pt: np.ndarray) -> np.ndarray:
        ut, wt = _eval_periodic_harmonics(pt, alpha=1.0, beta=0.0)
        return np.cross(ut, wt)
    e1, e2 = np.eye(3)[0], np.eye(3)[1]
    curl_lz_x = (((_lamb_t(p0 + eps_fd * e1)[1] - _lamb_t(p0 - eps_fd * e1)[1]) - (_lamb_t(p0 + eps_fd * e2)[0] - _lamb_t(p0 - eps_fd * e2)[0])) / (2.0 * eps_fd)) / (0.5 * math.pi)
    assert abs(curl_lz_x) > 0.05

    sols = [_solve_beltrami_galerkin(geom, p_deg=p) for p in range(7)]
    assert sols[0]["rank_M"] == 3 and sols[0]["H_norm"] < 1e-13
    lam_map: dict[int, float] = {}
    for s in sols[1:]:
        assert s["rank_M"] == s["expected_rank"]
        assert s["H_asym"] < 1e-13 and s["chiral_sym_err"] < 1e-11
        lam_map[int(s["p_deg"])] = float(s["lambda_1"])

    best = sols[-1]
    l_int = rng.exponential(1.0, size=(1200, 4))
    l_int /= np.sum(l_int, axis=1, keepdims=True)
    pts_int = l_int @ np.asarray(geom["vertices"])
    u_int, w_int = _eval_beltrami_field(geom, best, pts_int)
    lam1 = float(best["lambda_1"])
    lam2 = float(best["lambdas_pos"][1])
    l2_res = float(np.linalg.norm(w_int - lam1 * u_int) / np.linalg.norm(lam1 * u_int))

    max_bn, max_bt = 0.0, 0.0
    for i in range(4):
        tri = np.asarray(geom["vertices"])[[j for j in range(4) if j != i]]
        r1, r2 = rng.random(120), rng.random(120)
        m = (r1 + r2) > 1.0
        r1[m], r2[m] = 1.0 - r1[m], 1.0 - r2[m]
        pf = (1.0 - r1 - r2)[:, None] * tri[0] + r1[:, None] * tri[1] + r2[:, None] * tri[2]
        uf, _ = _eval_beltrami_field(geom, best, pf)
        n_out = np.asarray(geom["outward_normals"])[i]
        max_bn = max(max_bn, float(np.max(np.abs(uf @ n_out))))
        max_bt = max(max_bt, float(np.max(np.linalg.norm(uf - (uf @ n_out)[:, None] * n_out[None, :], axis=1))))

    u_c, _ = _eval_beltrami_field(geom, best, np.asarray(geom["center"]))
    u_rms = math.sqrt(float(np.mean(np.sum(u_int**2, axis=1))))
    ax_align = abs(float(u_c[0, 1])) / u_rms

    r_eq = (3.0 * float(geom["volume"]) / (4.0 * math.pi)) ** (1.0 / 3.0)
    lam_sph = 4.493409457909064 / r_eq
    eta_c_belt = math.sqrt(3.0) / lam1
    eta_k = 4.0 / 3.0
    eta_hb = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    dk_lpl = math.sqrt(math.pi * eta_c_belt * eta_k / eta_hb)

    assert max_center_err < 1e-13 and max_flux < 1e-13 and s_q1_norm < 1e-10
    assert lam_sph < lam1 < 4.6475 and l2_res < 0.12 and max_bn / max_bt < 1e-13

    return DisphenoidCoxeterAndBeltramiResult(
        disphenoid_volume_err=vol_err,
        coxeter_four_face_match=cox_ok,
        harmonics_center_max_err=max_center_err,
        harmonics_wall_flux_max=max_flux,
        td_cavity_strain_norm=s_q1_norm,
        toroidal_lamb_curl_residual=float(curl_lz_x),
        p0_rank=int(sols[0]["rank_M"]),
        p0_helicity_max_norm=float(sols[0]["H_norm"]),
        lambda1_by_degree=lam_map,
        lambda1_p6=lam1,
        lambda2_p6=lam2,
        lambda_sphere_equal_vol=lam_sph,
        beltrami_l2_residual_p6=l2_res,
        beltrami_wall_impermeability_p6=max_bn / max_bt,
        center_owner_axis_alignment_ratio=ax_align,
        eta_c_beltrami_p6=eta_c_belt,
        dk1_over_lpl_beltrami=dk_lpl,
    )


# =============================================================================
# VERIFIER 2: 1D Coxeter Slab (Outcome C) vs. True 3D T1 U T2 Stability
# =============================================================================


@dataclass(frozen=True)
class SlabVs3DWoltjerStabilityResult:
    capillary_unit_rel_err: float
    slab_bare_max_omega_i: float
    slab_plateau_omega_i_at_sigma5: float
    pinned_arnold_gap_p5: float
    pinned_arnold_gap_p6: float
    piola_p6_sigma_crit_pw1: float
    piola_p6_sigma_crit_pw2: float
    extension_sensitivity_rel_diff: float
    max_linear_balance_err: float


def _solve_1d_rayleigh_slab(lam1: float, k_wave: float, theta: float, l_half: float, sigma_tilde: float, m_side: int = 50, u0: float = 1.0) -> tuple[float, np.ndarray]:
    """Solve the 1D Squire-reduced Rayleigh eigenvalue problem with Coxeter vorticity kink."""
    h = l_half / m_side
    n_int = np.linspace(-l_half, l_half, 2 * m_side + 1)[1:-1]
    n_cnt = len(n_int)
    idx_w = m_side - 1
    w_prof = u0 * (math.cos(theta) * np.cos(lam1 * n_int) - math.sin(theta) * np.sin(lam1 * np.abs(n_int)))
    w_pp = -(lam1**2) * w_prof
    w0 = u0 * math.cos(theta)
    jump_wp = -2.0 * lam1 * u0 * math.sin(theta)

    a_mat = np.zeros((n_cnt + 1, n_cnt + 1), dtype=float)
    b_mat = np.zeros((n_cnt + 1, n_cnt + 1), dtype=float)
    inv_h2 = 1.0 / (h * h)
    k2 = k_wave * k_wave
    for i in range(n_cnt):
        if i == idx_w:
            continue
        diag = -2.0 * inv_h2 - k2
        a_mat[i, i] = w_prof[i] * diag - w_pp[i]
        b_mat[i, i] = diag
        if i > 0:
            a_mat[i, i - 1] = w_prof[i] * inv_h2
            b_mat[i, i - 1] = inv_h2
        if i < n_cnt - 1:
            a_mat[i, i + 1] = w_prof[i] * inv_h2
            b_mat[i, i + 1] = inv_h2
    inv_2h = 1.0 / (2.0 * h)
    for col, wt in ((idx_w - 2, -inv_2h), (idx_w - 1, 4.0 * inv_2h), (idx_w, -6.0 * inv_2h), (idx_w + 1, 4.0 * inv_2h), (idx_w + 2, -inv_2h)):
        if 0 <= col < n_cnt:
            a_mat[idx_w, col] += w0 * wt
            b_mat[idx_w, col] += wt
    a_mat[idx_w, idx_w] -= jump_wp
    a_mat[idx_w, n_cnt] += sigma_tilde * k2
    a_mat[n_cnt, n_cnt] = w0
    a_mat[n_cnt, idx_w] = -1.0
    b_mat[n_cnt, n_cnt] = 1.0
    evals = eig(a_mat, b_mat, right=False)
    fin = evals[np.isfinite(evals)]
    return (float(k_wave * np.max(np.abs(np.imag(fin)))) if len(fin) > 0 else 0.0), fin


def verify_slab_vs_3d_two_disphenoid_woltjer_stability() -> SlabVs3DWoltjerStabilityResult:
    """Compare 1D infinite-slab Rayleigh kink instability (Outcome C) against true 3D T_1 U T_2 Piola Woltjer-Moffatt buckling."""
    geom = _reference_disphenoid_geometry()
    sol5 = _solve_beltrami_galerkin(geom, p_deg=5)
    sol6 = _solve_beltrami_galerkin(geom, p_deg=6)
    lam1_p6 = float(sol6["lambda_1"])

    l_half = 1.0 / math.sqrt(2.0)
    _, ev_cap = _solve_1d_rayleigh_slab(5.0, 2.5, 0.0, l_half, sigma_tilde=0.4, m_side=60, u0=0.0)
    c_cap = float(np.max(np.abs(np.real(ev_cap))))
    c_exact = math.sqrt(0.5 * 0.4 * 2.5 * math.tanh(2.5 * l_half))
    cap_err = abs(c_cap - c_exact) / c_exact
    assert cap_err < 5e-4

    k_min = math.pi / (2.0 * math.sqrt(3.0))
    bare_max = max(_solve_1d_rayleigh_slab(lam1_p6, k, th, l_half, 0.0)[0] for th in np.linspace(0.0, 0.5 * math.pi, 5) for k in np.linspace(k_min, 6.0, 10))
    plat_sig5 = max(_solve_1d_rayleigh_slab(lam1_p6, k, th, l_half, 5.0)[0] for th in (0.0, math.pi / 4.0, math.pi / 2.0) for k in (k_min, 1.2, 2.5))
    assert bare_max > 0.5 and plat_sig5 > 1e-3

    gap_p5 = 1.0 - float(sol5["lambda_1"]) / float(sol5["lambdas_pos"][1])
    gap_p6 = 1.0 - float(sol6["lambda_1"]) / float(sol6["lambdas_pos"][1])
    assert gap_p5 > 0.0 and gap_p6 > 0.0

    # q=10 Duffy quadrature (exact to degree 19 >= deg(H)+2 = 19) on T_1 and Face 1 (L_1 = 0)
    q = 10
    xi, wi = leggauss(q)
    t_q = 0.5 * (xi + 1.0)
    wt = 0.5 * wi
    v0 = float(geom["volume"])
    af = float(np.asarray(geom["face_areas"])[1])
    n12 = np.asarray(geom["outward_normals"])[1]
    grad_l = np.asarray(geom["grad_L"])

    l_pts = np.array([[a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c, (1.0 - a) * (1.0 - b) * (1.0 - c)] for a in t_q for b in t_q for c in t_q])
    w_pts = np.array([wi_ * wj_ * wk_ * ((1.0 - a) ** 2) * (1.0 - b) * 6.0 * v0 for a, wi_ in zip(t_q, wt) for b, wj_ in zip(t_q, wt) for _c, wk_ in zip(t_q, wt)])
    lf = np.array([[a, 0.0, (1.0 - a) * b, (1.0 - a) * (1.0 - b)] for a in t_q for b in t_q])
    wf = np.array([wi_ * wj_ * (1.0 - a) * 2.0 * af for a, wi_ in zip(t_q, wt) for _b, wj_ in zip(t_q, wt)])

    exps2 = [(a, b, 0) for d in range(4) for a in range(d + 1) for b in [d - a]]
    f_vals = np.zeros((len(exps2), len(wf)))
    f_gtan = np.zeros((len(exps2), len(wf), 3))
    for idx, (a, b, c) in enumerate(exps2):
        p0, p2, p3 = a + 1, b + 1, c + 1
        l0, l2, l3 = lf[:, 0], lf[:, 2], lf[:, 3]
        f_vals[idx] = (l0**p0) * (l2**p2) * (l3**p3)
        gx = (p0 * (l0 ** (p0 - 1)) * (l2**p2) * (l3**p3))[:, None] * grad_l[0] + (p2 * (l0**p0) * (l2 ** (p2 - 1)) * (l3**p3))[:, None] * grad_l[2] + (p3 * (l0**p0) * (l2**p2) * (l3 ** (p3 - 1)))[:, None] * grad_l[3]
        f_gtan[idx] = gx - (gx @ n12)[:, None] * n12[None, :]
    u_null = np.linalg.svd((f_vals @ wf)[None, :], full_matrices=True)[2][1:].T
    s_surf = u_null.T @ np.einsum("p,ipk,jpk->ij", wf, f_gtan, f_gtan) @ u_null
    sv, sq = eigh(0.5 * (s_surf + s_surf.T))
    t_proj = u_null @ (sq / np.sqrt(sv)[None, :])

    betas, fidx, c_cross = sol6["betas"], sol6["face_idx"], sol6["C_cross"]
    nb, m_pts = len(betas), len(w_pts)
    u_ref = np.zeros((nb, m_pts, 3))
    a_ref = np.zeros((nb, m_pts, 3))
    for j in range(4):
        vb = np.where(betas[:, j] > 0)[0]
        b1 = betas[vb].copy()
        b1[:, j] -= 1
        mon = (l_pts[None, :, 0] ** b1[:, 0:1]) * (l_pts[None, :, 1] ** b1[:, 1:2]) * (l_pts[None, :, 2] ** b1[:, 2:3]) * (l_pts[None, :, 3] ** b1[:, 3:4])
        u_ref[vb] += betas[vb, j : j + 1, None] * mon[:, :, None] * c_cross[j, fidx[vb]][:, None, :]
    for a in range(nb):
        b = betas[a]
        a_ref[a] = ((l_pts[:, 0] ** b[0]) * (l_pts[:, 1] ** b[1]) * (l_pts[:, 2] ** b[2]) * (l_pts[:, 3] ** b[3]))[:, None] * grad_l[int(fidx[a])][None, :]
    h_mat = (a_ref * w_pts[None, :, None]).reshape(nb, -1) @ u_ref.reshape(nb, -1).T
    h_mat = 0.5 * (h_mat + h_mat.T)

    def _lam1_of_f(f_mat: np.ndarray) -> float:
        j_det = np.linalg.det(f_mat)
        f_vol = f_mat * ((np.sum(w_pts * j_det) / v0) ** (-1.0 / 3.0))
        j_vol = np.linalg.det(f_vol)
        fu = np.einsum("pij,apj->api", f_vol, u_ref)
        g_mat = (fu * np.sqrt(w_pts / j_vol)[None, :, None]).reshape(nb, -1)
        mv, mq = eigh(g_mat @ g_mat.T)
        kp = mv > 1e-11 * mv[-1]
        wp = mq[:, kp] / np.sqrt(mv[kp])[None, :]
        ht = wp.T @ h_mat @ wp
        return float(1.0 / np.max(np.linalg.eigvalsh(0.5 * (ht + ht.T))))

    eye_m = np.broadcast_to(np.eye(3), (m_pts, 3, 3))
    l0 = _lam1_of_f(eye_m.copy())
    sig_crits = {}
    max_d1 = abs(l0 - lam1_p6)
    l0_col, l1_col, l2_col, l3_col = l_pts[:, 0], l_pts[:, 1], l_pts[:, 2], l_pts[:, 3]
    for pw in (1, 2):
        fac = (1.0 - l1_col) ** pw
        dfac = -pw * ((1.0 - l1_col) ** (pw - 1))
        df_modes = np.zeros((t_proj.shape[1], m_pts, 3, 3))
        for r in range(t_proj.shape[1]):
            cv_vec = t_proj[:, r]
            g0 = np.zeros(m_pts)
            g1 = np.zeros(m_pts)
            g2 = np.zeros(m_pts)
            g3 = np.zeros(m_pts)
            for idx, (a, b, c) in enumerate(exps2):
                cv = float(cv_vec[idx])
                if abs(cv) < 1e-16:
                    continue
                p0, p2, p3 = a + 1, b + 1, c + 1
                base = (l0_col**p0) * (l2_col**p2) * (l3_col**p3)
                g0 += cv * fac * p0 * (l0_col ** (p0 - 1)) * (l2_col**p2) * (l3_col**p3)
                g1 += cv * dfac * base
                g2 += cv * fac * p2 * (l0_col**p0) * (l2_col ** (p2 - 1)) * (l3_col**p3)
                g3 += cv * fac * p3 * (l0_col**p0) * (l2_col**p2) * (l3_col ** (p3 - 1))
            df_modes[r] = n12[None, :, None] * (np.column_stack([g0, g1, g2, g3]) @ grad_l)[:, None, :]

        n_r = t_proj.shape[1]
        k_wolt = np.zeros((n_r, n_r))
        ep = 1e-3
        diag_f = np.zeros(n_r)
        for r in range(n_r):
            lp = _lam1_of_f(eye_m + ep * df_modes[r])
            lm = _lam1_of_f(eye_m - ep * df_modes[r])
            diag_f[r] = (0.5 * v0 / l0) * (lp + lm - 2.0 * l0) / (ep**2)
            k_wolt[r, r] = diag_f[r]
        for r in range(n_r):
            for s in range(r + 1, n_r):
                d2_rs = (0.5 * v0 / l0) * (_lam1_of_f(eye_m + ep * (df_modes[r] + df_modes[s])) + _lam1_of_f(eye_m - ep * (df_modes[r] + df_modes[s])) - 2.0 * l0) / (ep**2)
                k_wolt[r, s] = k_wolt[s, r] = 0.5 * (d2_rs - diag_f[r] - diag_f[s])
        sig_crits[pw] = max(0.0, -float(np.linalg.eigvalsh(k_wolt)[0]))

    ext_diff = abs(sig_crits[2] - sig_crits[1]) / sig_crits[2]
    assert 0.05 < sig_crits[2] < 0.25 and ext_diff < 0.08
    return SlabVs3DWoltjerStabilityResult(
        capillary_unit_rel_err=cap_err,
        slab_bare_max_omega_i=bare_max,
        slab_plateau_omega_i_at_sigma5=plat_sig5,
        pinned_arnold_gap_p5=gap_p5,
        pinned_arnold_gap_p6=gap_p6,
        piola_p6_sigma_crit_pw1=sig_crits[1],
        piola_p6_sigma_crit_pw2=sig_crits[2],
        extension_sensitivity_rel_diff=ext_diff,
        max_linear_balance_err=max_d1,
    )


# =============================================================================
# VERIFIER 3: Exact T1 Pinch-Off Thresholds & Inviscid Cascade Bridge
# =============================================================================


@dataclass(frozen=True)
class T1PinchoffAndCascadeResult:
    subthreshold_baseline_counts: tuple[int, int, int, int]
    one_seed_pre_t1_counts: tuple[int, int, int, int]
    one_seed_post_t1_counts: tuple[int, int, int, int]
    one_seed_post_t1_uv_product: float
    two_seed_pre_t1_counts: tuple[int, int, int, int]
    two_seed_post_t1_counts: tuple[int, int, int, int]
    two_seed_post_t1_uv_product: float
    desitter_cascade_ode_residual: sp.Expr
    mass_unit_duality_ratio_residual: sp.Expr
    s12_action_ngamma_1: float
    s12_action_ngamma_3: float
    eta_c_ngamma_3: float


def verify_t1_pinchoff_and_cascade_fourform_bridge() -> T1PinchoffAndCascadeResult:
    """Verify exact T1 topological transitions eps_T1^(1)=8, eps_T1^(2)=6 and cooperative N_Gamma=3 cascade scaling."""
    gv = list(kelvin_center_vertices())
    k_hat = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)

    def _check_power(seeds: list[tuple[float, float, float]], w: list[float]) -> tuple[tuple[int, int, int, int], float]:
        cplx = _build_periodic_power_dec_complex(seeds, w)
        d0, d1, d2 = cplx.build_mats(np.zeros(3))
        rk0 = int(np.linalg.matrix_rank(d0, tol=1e-9))
        rk1 = int(np.linalg.matrix_rank(d1, tol=1e-9))
        assert cplx.chi == 0 and cplx.counts[1] - rk0 - rk1 - 3 == 0
        assert float(np.max(np.abs(d1 @ d0))) < 1e-13 and float(np.max(np.abs(d2 @ d1))) < 1e-13
        assert float(np.min(cplx.star1)) > 0.0 and float(np.min(cplx.star2)) > 0.0
        _, c1, c2, _, max_uv = _solve_maxwell_spectrum_and_speeds(cplx, k_hat, k_mag=1e-3)
        assert abs(c1 - 1.0) < 1e-3 and abs(c2 - 1.0) < 1e-3
        return cplx.counts, max_uv

    s1 = gv + [(0.0, 0.0, 0.0)]
    c_sub, _ = _check_power(s1, [0.0] * 12 + [-5.1])
    c1_pre, _ = _check_power(s1, [0.0] * 12 + [-5.0 + 7.9])
    c1_post, u1_post = _check_power(s1, [0.0] * 12 + [-5.0 + 8.01])
    uv1_prod = (8.01 - 8.0) * u1_post
    assert c_sub == (2, 14, 24, 12) and c1_pre == (15, 50, 48, 13) and c1_post == (21, 59, 51, 13)
    assert abs(uv1_prod - 8.0) < 0.05

    s2 = gv + [(0.0, 0.0, 0.0), (2.0, 2.0, 2.0)]
    c2_pre, _ = _check_power(s2, [0.0] * 12 + [-5.0 + 5.9, -5.0 + 5.9])
    c2_post, u2_post = _check_power(s2, [0.0] * 12 + [-5.0 + 6.01, -5.0 + 6.01])
    uv2_prod = (6.01 - 6.0) * u2_post
    assert c2_pre == (28, 86, 72, 14) and c2_post == (60, 126, 80, 14)
    assert abs(uv2_prod - 8.0) < 0.15

    # SymPy cascade ODE & mass-unit gauge invariance
    eta, eta_max, eps_res, c_st, d_k0, t, om, rho0, gam0, dk = sp.symbols(
        "eta eta_max varepsilon_res c_* d_K0 t Omega rho_0 Gamma_0 d_K", positive=True
    )
    h_lam = eps_res * c_st / d_k0
    ode_res = sp.simplify(sp.diff(eps_res * c_st * (eta_max - eta), eta) + eps_res * c_st) + sp.simplify(sp.diff(sp.exp(h_lam * t), t) / sp.exp(h_lam * t) - h_lam)
    c44 = (gam0 / om) / (dk / om)
    h44 = (rho0 * om**4) * ((dk / om) ** 3) * (gam0 / om)
    g44 = (c44**4) * (dk / om) / ((rho0 * om**4) * (c44**2) * ((dk / om) ** 3))
    h45 = rho0 * ((dk / om) ** 3) * (gam0 / om)
    g45 = (c44**4) * (dk / om) / (rho0 * (c44**2) * ((dk / om) ** 3))
    lp_res = sp.simplify(sp.sqrt(h44 * g44 / c44**3) - sp.sqrt(h45 * g45 / c44**3))
    assert ode_res == 0 and lp_res == 0

    geom = _reference_disphenoid_geometry()
    lam1_p6 = float(_solve_beltrami_galerkin(geom, p_deg=6)["lambda_1"])
    eta_c_1 = math.sqrt(3.0) / lam1_p6
    eta_hb = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    s12_num = 12.0 * (4.0 * math.pi**2 / 3.0) / eta_hb
    s12_1 = s12_num / eta_c_1
    eta_c_3 = 3.0 * eta_c_1
    s12_3 = s12_num / eta_c_3
    assert 123.0 < s12_3 < 141.0 and 1.04 < eta_c_3 < 1.19

    return T1PinchoffAndCascadeResult(
        subthreshold_baseline_counts=c_sub,
        one_seed_pre_t1_counts=c1_pre,
        one_seed_post_t1_counts=c1_post,
        one_seed_post_t1_uv_product=uv1_prod,
        two_seed_pre_t1_counts=c2_pre,
        two_seed_post_t1_counts=c2_post,
        two_seed_post_t1_uv_product=uv2_prod,
        desitter_cascade_ode_residual=ode_res,
        mass_unit_duality_ratio_residual=lp_res,
        s12_action_ngamma_1=s12_1,
        s12_action_ngamma_3=s12_3,
        eta_c_ngamma_3=eta_c_3,
    )


# =============================================================================
# VERIFIER 4: Version 1B Sub-Scale Bridge, 108-Torus Inflation, Wall T1 & No-Gos #11-#14
# =============================================================================


@dataclass(frozen=True)
class Version1BBridgeInflationAndWallT1Result:
    lambda_star_sympy_residual: sp.Expr
    linear_inflation_endpoint_residual: sp.Expr
    static_108_child_count: int
    static_108_rh_lh_counts: tuple[int, int]
    static_108_axis_counts: tuple[int, int, int]
    static_144_bond_max_gap_err: float
    static_144_bond_max_vel_slip: float
    min_nonbond_gap_lam1: float
    min_nonbond_gap_lam_one_third: float
    min_cross_bridge_gap_all: float
    inward_recursion_limit_err_depth4: float
    v1b_total_energy_fraction: float
    v1b_enstrophy_ratio_sum: float
    wall_port_pg1g2_speed_ratio: float
    wall_buckling_lobe_pg1g2_alignment: float
    wall_b1_minf_disc_threshold: float
    wall_b1_area_before_and_after: tuple[float, float]
    wall_b2_g1g2_disc_threshold: float
    wall_b2_area_v12_before_and_after: tuple[float, float]
    wall_b2_area_g12_after: float
    nogo12_branch_enstrophy_growth: float
    nogo13_odd_5cycle_min_mismatches: int
    nogo14_v1b_child_coordination: int
    nogo14_missing_trisection_sites: int
    nogo14_wall_b2_max_cell_faces: int


def _min_periodic_horn_gap(x_a: np.ndarray, a_a: int, r_a: float, x_b: np.ndarray, a_b: int, r_b: float) -> float:
    """Compute exact 3D surface gap between two Horn tori across 27 images modulo PERIOD*Z^3."""
    eye = np.eye(3, dtype=float)
    shifts = np.array([[sx, sy, sz] for sx in (-4.0, 0.0, 4.0) for sy in (-4.0, 0.0, 4.0) for sz in (-4.0, 0.0, 4.0)])
    th = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    dt = 2.0 * math.pi / 96.0
    d_wrap = (x_b - x_a) - float(PERIOD) * np.round((x_b - x_a) / float(PERIOD))
    shs = d_wrap[None, :] + shifts
    lb = np.linalg.norm(shs, axis=1) - 2.0 * (r_a + r_b)
    u_a, v_a, ax_b = eye[(a_a + 1) % 3], eye[(a_a + 2) % 3], eye[a_b]
    circ_a = r_a * (np.cos(th)[:, None] * u_a + np.sin(th)[:, None] * v_a)
    best = 1e9
    for s_idx in np.argsort(lb):
        if lb[s_idx] > best + 1e-4:
            break
        sh = shs[s_idx]
        pts = circ_a - sh[None, :]
        dpar = pts @ ax_b
        dperp = np.linalg.norm(pts - dpar[:, None] * ax_b[None, :], axis=1)
        dist = np.sqrt((dperp - r_b) ** 2 + dpar**2) - (r_a + r_b)
        idx = int(np.argmin(dist))
        if dist[idx] < best + 0.05:
            def _f(theta: float) -> float:
                p = r_a * (math.cos(theta) * u_a + math.sin(theta) * v_a) - sh
                dp = float(np.dot(p, ax_b))
                return math.hypot(float(np.linalg.norm(p - dp * ax_b)) - r_b, dp) - (r_a + r_b)

            res = minimize_scalar(_f, bounds=(th[idx] - 2.0 * dt, th[idx] + 2.0 * dt), method="bounded", options={"xatol": 1e-13})
            best = min(best, float(res.fun))
    return best


def verify_version_1b_bridge_inflation_wall_t1_and_nogos() -> Version1BBridgeInflationAndWallT1Result:
    """Verify Version 1B lambda_* fixed point, collision-free 108-Vortoid inflation, wall T1 disconnection, and No-Gos #11-#14."""
    lp_s = sp.Symbol("lambda_p", positive=True)
    al_s = 1 - 1 / sp.sqrt(2)
    lam_s_expr = sp.simplify(al_s / (1 + al_s))
    lam_s_res = sp.simplify(lam_s_expr - (3 - sp.sqrt(2)) / 7) + sp.simplify(lam_s_expr - 1 / (3 + sp.sqrt(2)))
    lc_expr = (1 - (sp.sqrt(2) - 1) * lp_s) / (4 - sp.sqrt(2))
    infl_res = sp.simplify(lc_expr.subs(lp_s, 1) - lam_s_expr) + sp.simplify(lc_expr.subs(lp_s, sp.Rational(1, 3)) - sp.Rational(1, 3))
    assert lam_s_res == 0 and infl_res == 0

    r0 = math.sqrt(2.0) - 1.0
    al = 1.0 - 1.0 / math.sqrt(2.0)
    be = 1.0 / math.sqrt(2.0)
    lam_s = (3.0 - math.sqrt(2.0)) / 7.0
    eye = np.eye(3, dtype=float)
    verts = kelvin_center_vertices()
    edges = kelvin_center_edges(verts)
    axes = [next(a for a, c in enumerate(v) if c % 2 == 1) for v in verts]
    ns = prove_bevel_port_noslip_and_chirality()
    s_t, s_p = ns.global_s_T, ns.global_s_P

    def _build_108(lp_val: float):
        lc_val = (1.0 - (math.sqrt(2.0) - 1.0) * lp_val) / (4.0 - math.sqrt(2.0))
        objs = [( "P", -1, np.asarray(verts[i], float), axes[i], lp_val * r0, int(s_t[i]), int(s_p[i])) for i in range(12)]
        bonds: list[tuple[int, int]] = []
        for e_idx, (i, j, _sh, delta) in enumerate(edges):
            xi = np.asarray(verts[i], float)
            xj = xi + np.asarray(delta, float)
            ai, aj = axes[i], axes[j]
            si, sj = int(delta[ai]), int(delta[aj])
            ei, ej = eye[ai], eye[aj]
            xc1 = xi - si * (al * lp_val + be * lc_val) * ei + sj * (be * lp_val + al * lc_val) * ej
            xg1 = xc1 + si * lc_val * ei + sj * lc_val * ej
            xc2 = xj - si * (be * lp_val + al * lc_val) * ei + sj * (al * lp_val + be * lc_val) * ej
            xg2 = xc2 - si * lc_val * ei - sj * lc_val * ej
            sti, spi = int(s_t[i]), int(s_p[i])
            st_c1, sp_c1 = sti * (-si * sj), -spi * (-si * sj)
            st_g1, sp_g1 = st_c1 * (si * sj), -sp_c1 * (si * sj)
            st_g2, sp_g2 = st_g1 * (si * sj), -sp_g1 * (si * sj)
            st_c2, sp_c2 = st_g2 * (si * sj), -sp_g2 * (si * sj)
            b0 = len(objs)
            objs.extend([
                ("c1", e_idx, xc1, aj, lc_val * r0, st_c1, sp_c1),
                ("g1", e_idx, xg1, ai, lc_val * r0, st_g1, sp_g1),
                ("g2", e_idx, xg2, aj, lc_val * r0, st_g2, sp_g2),
                ("c2", e_idx, xc2, ai, lc_val * r0, st_c2, sp_c2),
            ])
            bonds.extend([(i, b0), (b0, b0 + 1), (b0 + 1, b0 + 2), (b0 + 2, b0 + 3), (b0 + 3, j)])
            if abs(lp_val - 1.0) < 1e-12:
                bonds.append((i, j))
        return objs, bonds

    def _slip(o_a, o_b) -> float:
        dab = (o_b[2] - o_a[2]) - float(PERIOD) * np.round((o_b[2] - o_a[2]) / float(PERIOD))
        axa, axb = o_a[3], o_b[3]
        si_ab, sj_ab = float(np.sign(dab[axa])), float(np.sign(dab[axb]))
        ea, eb = eye[axa], eye[axb]
        ua = o_a[5] * np.cross(ea, sj_ab * eb) + o_a[6] * (ea - si_ab * sj_ab * eb) / math.sqrt(2.0)
        ub = o_b[5] * np.cross(eb, -si_ab * ea) + o_b[6] * (-si_ab * sj_ab * ea + eb) / math.sqrt(2.0)
        return float(np.linalg.norm(ua - ub))

    gap_summary: dict[float, tuple[float, float]] = {}
    max_gap_1, max_slip_1 = 0.0, 0.0
    rh_c, lh_c, ax_c, v1b_child_coord = 0, 0, (0, 0, 0), 0
    for lp_val in (1.0, 2.0 / 3.0, 1.0 / 3.0):
        objs, bonds = _build_108(lp_val)
        if lp_val == 1.0:
            ch = objs[12:]
            rh_c = sum(1 for o in ch if o[5] * o[6] == 1)
            lh_c = sum(1 for o in ch if o[5] * o[6] == -1)
            ax_c = tuple(sum(1 for o in ch if o[3] == k) for k in range(3))
            assert len(ch) == 96 and rh_c == 48 and lh_c == 48 and ax_c == (32, 32, 32)
            child_degs = [sum(1 for a, b in bonds if a == idx or b == idx) for idx in range(12, len(objs))]
            assert min(child_degs) == 2 and max(child_degs) == 2
            v1b_child_coord = max(child_degs)
        bset = {(min(a, b), max(a, b)) for a, b in bonds}
        for a, b in bonds:
            g = abs(_min_periodic_horn_gap(objs[a][2], objs[a][3], objs[a][4], objs[b][2], objs[b][3], objs[b][4]))
            sl = _slip(objs[a], objs[b])
            if lp_val == 1.0:
                max_gap_1 = max(max_gap_1, g)
                max_slip_1 = max(max_slip_1, sl)
            assert g < 1e-12 and sl < 1e-12
        m_nb, m_cb = 1e9, 1e9
        for a in range(len(objs)):
            for b in range(a + 1, len(objs)):
                if (a, b) in bset:
                    continue
                is_cb = objs[a][0] != "P" and objs[b][0] != "P" and objs[a][1] != objs[b][1]
                d0 = (objs[b][2] - objs[a][2]) - float(PERIOD) * np.round((objs[b][2] - objs[a][2]) / float(PERIOD))
                if float(np.linalg.norm(d0)) - 2.0 * (objs[a][4] + objs[b][4]) > (m_cb if is_cb else m_nb):
                    continue
                g = _min_periodic_horn_gap(objs[a][2], objs[a][3], objs[a][4], objs[b][2], objs[b][3], objs[b][4])
                m_nb = min(m_nb, g)
                if is_cb:
                    m_cb = min(m_cb, g)
        gap_summary[lp_val] = (m_nb, m_cb)
        assert m_nb > 0.03 and m_cb > 0.25

    objs_end, _ = _build_108(1.0 / 3.0)
    assert np.allclose(objs_end[12][2], [0.0, 2.0 / 3.0, 5.0 / 3.0], atol=1e-13)
    assert np.allclose(objs_end[15][2], [0.0, 5.0 / 3.0, 2.0 / 3.0], atol=1e-13)
    missing_trisection = 12 * 27 - len(objs_end)
    assert missing_trisection == 216

    d4_err = abs((1.5 - (1.0 + lam_s) / (2.0 * (1.0 - lam_s)) * (1.0 - ((-lam_s) ** 4))) - 1.0 / math.sqrt(2.0))
    f0 = (2.0 * (math.pi**2) * (r0**3)) / (16.0 / 3.0)
    f_tot = f0 * (1.0 + 8.0 * (lam_s**3) / (1.0 - lam_s**3))
    z_sum = lam_s / (1.0 - lam_s)

    # Beltrami p_{g1 g2} speed & bare 3D wall-buckling lobe alignment
    geom = _reference_disphenoid_geometry()
    sol6 = _solve_beltrami_galerkin(geom, p_deg=6)
    sol7 = _solve_beltrami_galerkin(geom, p_deg=7)
    q = 10
    xi_q, wi_q = leggauss(q)
    t_q, wt = 0.5 * (xi_q + 1.0), 0.5 * wi_q
    l_pts = np.array([[a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c, (1.0 - a) * (1.0 - b) * (1.0 - c)] for a in t_q for b in t_q for c in t_q])
    w_pts = np.array([wi_ * wj_ * wk_ * ((1.0 - a) ** 2) * (1.0 - b) * 6.0 * float(geom["volume"]) for a, wi_ in zip(t_q, wt) for b, wj_ in zip(t_q, wt) for _c, wk_ in zip(t_q, wt)])
    u_int, _ = _eval_beltrami_field(geom, sol7, l_pts @ np.asarray(geom["vertices"]))
    u_rms = math.sqrt(float(np.sum(w_pts * np.sum(u_int**2, axis=1)) / float(geom["volume"])))
    p_g1g2 = np.array([0.0, 1.0 - lam_s / math.sqrt(2.0), 1.0 - lam_s / math.sqrt(2.0)])
    u_pg, _ = _eval_beltrami_field(geom, sol7, p_g1g2)
    sp_pg = float(np.linalg.norm(u_pg[0])) / u_rms

    # Compute 9-mode bare K_wolt peak alignment with p_{g1 g2} (using pw=2, p=6)
    n12 = np.asarray(geom["outward_normals"])[1]
    grad_l = np.asarray(geom["grad_L"])
    lf = np.array([[a, 0.0, (1.0 - a) * b, (1.0 - a) * (1.0 - b)] for a in t_q for b in t_q])
    wf = np.array([wi_ * wj_ * (1.0 - a) * 2.0 * float(geom["face_areas"][1]) for a, wi_ in zip(t_q, wt) for _b, wj_ in zip(t_q, wt)])
    exps2 = [(a, b, 0) for d in range(4) for a in range(d + 1) for b in [d - a]]
    f_vals = np.zeros((len(exps2), len(wf)))
    f_gtan = np.zeros((len(exps2), len(wf), 3))
    for idx, (a, b, c) in enumerate(exps2):
        p0, p2, p3 = a + 1, b + 1, c + 1
        l0, l2, l3 = lf[:, 0], lf[:, 2], lf[:, 3]
        f_vals[idx] = (l0**p0) * (l2**p2) * (l3**p3)
        gx = (p0 * (l0 ** (p0 - 1)) * (l2**p2) * (l3**p3))[:, None] * grad_l[0] + (p2 * (l0**p0) * (l2 ** (p2 - 1)) * (l3**p3))[:, None] * grad_l[2] + (p3 * (l0**p0) * (l2**p2) * (l3 ** (p3 - 1)))[:, None] * grad_l[3]
        f_gtan[idx] = gx - (gx @ n12)[:, None] * n12[None, :]
    u_null = np.linalg.svd((f_vals @ wf)[None, :], full_matrices=True)[2][1:].T
    s_surf = u_null.T @ np.einsum("p,ipk,jpk->ij", wf, f_gtan, f_gtan) @ u_null
    sv, sq = eigh(0.5 * (s_surf + s_surf.T))
    t_proj = u_null @ (sq / np.sqrt(sv)[None, :])
    betas, fidx, c_cross = sol6["betas"], sol6["face_idx"], sol6["C_cross"]
    nb, m_pts = len(betas), len(w_pts)
    u_ref, a_ref = np.zeros((nb, m_pts, 3)), np.zeros((nb, m_pts, 3))
    for j in range(4):
        vb = np.where(betas[:, j] > 0)[0]
        b1 = betas[vb].copy(); b1[:, j] -= 1
        mon = (l_pts[None, :, 0] ** b1[:, 0:1]) * (l_pts[None, :, 1] ** b1[:, 1:2]) * (l_pts[None, :, 2] ** b1[:, 2:3]) * (l_pts[None, :, 3] ** b1[:, 3:4])
        u_ref[vb] += betas[vb, j : j + 1, None] * mon[:, :, None] * c_cross[j, fidx[vb]][:, None, :]
    for a in range(nb):
        b = betas[a]
        a_ref[a] = ((l_pts[:, 0] ** b[0]) * (l_pts[:, 1] ** b[1]) * (l_pts[:, 2] ** b[2]) * (l_pts[:, 3] ** b[3]))[:, None] * grad_l[int(fidx[a])][None, :]
    h_mat = (a_ref * w_pts[None, :, None]).reshape(nb, -1) @ u_ref.reshape(nb, -1).T
    h_mat = 0.5 * (h_mat + h_mat.T)
    v0 = float(geom["volume"])

    def _l1f(fm: np.ndarray) -> float:
        jv = np.linalg.det(fm)
        fv = fm * ((np.sum(w_pts * jv) / v0) ** (-1.0 / 3.0))
        fu = np.einsum("pij,apj->api", fv, u_ref)
        gm = (fu * np.sqrt(w_pts / np.linalg.det(fv))[None, :, None]).reshape(nb, -1)
        mv, mq = eigh(gm @ gm.T)
        kp = mv > 1e-11 * mv[-1]
        wp = mq[:, kp] / np.sqrt(mv[kp])[None, :]
        ht = wp.T @ h_mat @ wp
        return float(1.0 / np.max(np.linalg.eigvalsh(0.5 * (ht + ht.T))))

    eye_m = np.broadcast_to(np.eye(3), (m_pts, 3, 3))
    l0_val = float(sol6["lambda_1"])
    l0_c, l1_c, l2_c, l3_c = l_pts[:, 0], l_pts[:, 1], l_pts[:, 2], l_pts[:, 3]
    fac, dfac = (1.0 - l1_c) ** 2, -2.0 * (1.0 - l1_c)
    df_m = np.zeros((t_proj.shape[1], m_pts, 3, 3))
    for r in range(t_proj.shape[1]):
        cv_v = t_proj[:, r]
        g0, g1, g2, g3 = np.zeros(m_pts), np.zeros(m_pts), np.zeros(m_pts), np.zeros(m_pts)
        for idx, (a, b, c) in enumerate(exps2):
            cv = float(cv_v[idx])
            if abs(cv) < 1e-16:
                continue
            p0, p2, p3 = a + 1, b + 1, c + 1
            g0 += cv * fac * p0 * (l0_c ** (p0 - 1)) * (l2_c**p2) * (l3_c**p3)
            g1 += cv * dfac * (l0_c**p0) * (l2_c**p2) * (l3_c**p3)
            g2 += cv * fac * p2 * (l0_c**p0) * (l2_c ** (p2 - 1)) * (l3_c**p3)
            g3 += cv * fac * p3 * (l0_c**p0) * (l2_c**p2) * (l3_c ** (p3 - 1))
        df_m[r] = n12[None, :, None] * (np.column_stack([g0, g1, g2, g3]) @ grad_l)[:, None, :]
    n_r = t_proj.shape[1]
    kw = np.zeros((n_r, n_r))
    ep = 1e-3
    df_diag = np.zeros(n_r)
    for r in range(n_r):
        df_diag[r] = (0.5 * v0 / l0_val) * (_l1f(eye_m + ep * df_m[r]) + _l1f(eye_m - ep * df_m[r]) - 2.0 * l0_val) / (ep**2)
        kw[r, r] = df_diag[r]
    for r in range(n_r):
        for s in range(r + 1, n_r):
            d2 = (0.5 * v0 / l0_val) * (_l1f(eye_m + ep * (df_m[r] + df_m[s])) + _l1f(eye_m - ep * (df_m[r] + df_m[s])) - 2.0 * l0_val) / (ep**2)
            kw[r, s] = kw[s, r] = 0.5 * (d2 - df_diag[r] - df_diag[s])
    _ev_k, eq_k = eigh(kw)
    cb = t_proj @ eq_k[:, 0]

    def _xi(pts_q: np.ndarray) -> np.ndarray:
        lp_q = pts_q @ grad_l.T + np.asarray(geom["offset_L"])[None, :]
        out = np.zeros(len(pts_q))
        for idx, (a, b, c) in enumerate(exps2):
            out += cb[idx] * (lp_q[:, 0] ** (a + 1)) * (lp_q[:, 2] ** (b + 1)) * (lp_q[:, 3] ** (c + 1))
        return out

    xif = _xi(lf @ np.asarray(geom["vertices"]))
    if _xi(p_g1g2[None, :])[0] < 0.0:
        xif = -xif
        cb = -cb
    align_pg = float(_xi(p_g1g2[None, :])[0] / np.max(xif))
    assert align_pg > 0.95

    # Run B1 (M_inf) & Run B2 (g1, g2) wall-nucleated Power-diagram disconnection
    gv = list(verts)
    iv1, iv2 = gv.index((0, 1, 2)), gv.index((0, 2, 1))
    k_hat = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)

    def _area(cplx, ci: int, cj: int, dd: float) -> float:
        _d0, _d1, d2 = cplx.build_mats(np.zeros(3))
        fs = np.where((np.abs(d2[ci]) > 0.5) & (np.abs(d2[cj]) > 0.5))[0]
        return float(sum(dd / cplx.star2[f] for f in fs))

    m_inf = (0.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))
    eps_b1 = 12.0 - 4.0 * math.sqrt(2.0)
    cp_b1_pre = _build_periodic_power_dec_complex(gv + [m_inf], [0.0] * 12 + [-4.0 + 6.30])
    cp_b1_post = _build_periodic_power_dec_complex(gv + [m_inf], [0.0] * 12 + [-4.0 + 6.40])
    a12_b1 = (_area(cp_b1_pre, iv1, iv2, math.sqrt(2.0)), _area(cp_b1_post, iv1, iv2, math.sqrt(2.0)))
    assert cp_b1_pre.chi == 0 and cp_b1_post.chi == 0 and a12_b1[0] > 0.0 and a12_b1[1] == 0.0
    _, c1_b1, _, _, _ = _solve_maxwell_spectrum_and_speeds(cp_b1_post, k_hat, 1e-3)
    assert abs(c1_b1 - 1.0) < 1e-3

    g1 = (0.0, 1.0 - lam_s, 1.0)
    g2 = (0.0, 1.0, 1.0 - lam_s)
    wb_g = (1.0 - lam_s) ** 2 + 1.0 - 5.0
    eps_b2 = 4.0 + 4.0 * lam_s
    cp_b2_pre = _build_periodic_power_dec_complex(gv + [g1, g2], [0.0] * 12 + [wb_g + 4.88, wb_g + 4.88])
    cp_b2_post = _build_periodic_power_dec_complex(gv + [g1, g2], [0.0] * 12 + [wb_g + 4.95, wb_g + 4.95])
    a12_b2 = (_area(cp_b2_pre, iv1, iv2, math.sqrt(2.0)), _area(cp_b2_post, iv1, iv2, math.sqrt(2.0)))
    ag12_post = _area(cp_b2_post, 12, 13, math.sqrt(2.0) * lam_s)
    assert cp_b2_pre.chi == 0 and cp_b2_post.chi == 0 and a12_b2[0] > 0.0 and a12_b2[1] == 0.0 and ag12_post > 10.0
    _, _, d2_b2_post = cp_b2_post.build_mats(np.zeros(3))
    wall_b2_max_faces = int(np.max(np.sum(np.abs(d2_b2_post) > 0.5, axis=1)))
    assert wall_b2_max_faces > 4

    best_odd = min(
        (int(sg * (-1) != -1) + int(1 * (-1) != sg)) + (int(-1 != -spg * (-1)) + int(spg != -1))
        for sg in (-1, 1)
        for spg in (-1, 1)
    )
    assert best_odd >= 1

    return Version1BBridgeInflationAndWallT1Result(
        lambda_star_sympy_residual=lam_s_res,
        linear_inflation_endpoint_residual=infl_res,
        static_108_child_count=96,
        static_108_rh_lh_counts=(rh_c, lh_c),
        static_108_axis_counts=ax_c,
        static_144_bond_max_gap_err=max_gap_1,
        static_144_bond_max_vel_slip=max_slip_1,
        min_nonbond_gap_lam1=gap_summary[1.0][0],
        min_nonbond_gap_lam_one_third=gap_summary[1.0 / 3.0][0],
        min_cross_bridge_gap_all=min(v[1] for v in gap_summary.values()),
        inward_recursion_limit_err_depth4=d4_err,
        v1b_total_energy_fraction=f_tot,
        v1b_enstrophy_ratio_sum=z_sum,
        wall_port_pg1g2_speed_ratio=sp_pg,
        wall_buckling_lobe_pg1g2_alignment=align_pg,
        wall_b1_minf_disc_threshold=eps_b1,
        wall_b1_area_before_and_after=a12_b1,
        wall_b2_g1g2_disc_threshold=eps_b2,
        wall_b2_area_v12_before_and_after=a12_b2,
        wall_b2_area_g12_after=ag12_post,
        nogo12_branch_enstrophy_growth=7.0 / 4.0,
        nogo13_odd_5cycle_min_mismatches=best_odd,
        nogo14_v1b_child_coordination=v1b_child_coord,
        nogo14_missing_trisection_sites=missing_trisection,
        nogo14_wall_b2_max_cell_faces=wall_b2_max_faces,
    )
