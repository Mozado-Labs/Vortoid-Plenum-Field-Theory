"""Pillar 57: 12-Cell Periodic H^1 Finite-Element Homogenization, 3D Beltrami
Hydrodynamic Impulse & Symplectic Action Audit, T_Vor Brillouin-Zone UV Scale &
Ab Initio Vacuum Polarization, and Non-Circular Forward alpha_EM^-1(0) Prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigvalsh
from scipy.optimize import brentq, root
from scipy.spatial import Voronoi
import sympy as sp

from pft5.cellular_euler_em_skyrme_and_disclination_bridge import (
    ALPHA_EM_CODATA_INV,
    M_Z_GEV,
    SIN2_TW_MZ,
    _cached_beltrami_degree,
    _cached_disphenoid_geom,
)
from pft5.continuum_divisible_vortoid_and_planck_rg import (
    ALPHA_S_MZ,
    verify_infinitely_divisible_planck_cell_rg_and_channel_tortuosity,
)
from pft5.disphenoid_beltrami_and_t1_cascade import _eval_beltrami_field, _table5_sites
from pft5.power_mitosis_weyl_and_nogo_closures import _build_periodic_power_dec_complex
from pft5.strong_coupling_2loop_and_color_geometry import (
    _integrate_2loop_down,
    _lambda_qcd_nf5_mev,
    _planck_cell_scales,
)

# Particle masses in GeV (PDG) for ab initio MSbar(M_Z) -> q^2=0 QED/QCD decoupling
M_E_GEV = 0.00051099895
M_MU_GEV = 0.1056583755
M_TAU_GEV = 1.77686
M_W_GEV = 80.377
M_C_MSBAR_GEV = 1.27
M_B_MSBAR_GEV = 4.18


@lru_cache(maxsize=1)
def _build_12cell_t1_isometries() -> tuple[
    list[dict[str, object]],
    list[tuple[int, int, int]],
    list[np.ndarray],
    list[np.ndarray],
]:
    """Construct exact O(3) isometries mapping T_1 onto all 12 disphenoids of T_Vor."""
    geom = _cached_disphenoid_geom()
    verts_t1 = np.asarray(geom["vertices"], dtype=float)
    ctr_t1 = np.asarray(geom["center"], dtype=float)
    rel_t1 = verts_t1 - ctr_t1[None, :]
    pinv_rel_t1 = np.linalg.pinv(rel_t1.T)

    sites = _table5_sites()
    base_pts = [tuple(int(x) for x in s["pos"]) for s in sites]
    shifts = [np.asarray(s, dtype=float) * 4.0 for s in product((-1, 0, 1), repeat=3)]
    cloud = np.vstack([np.asarray(base_pts, dtype=float) + s for s in shifts])
    vor = Voronoi(cloud)
    orig_idx = next(i for i, s in enumerate(shifts) if np.allclose(s, 0.0))

    cells_verts: list[np.ndarray] = []
    cells_q: list[np.ndarray] = []
    for v_idx in range(12):
        p_idx = orig_idx * 12 + v_idx
        reg = vor.regions[vor.point_region[p_idx]]
        pts_arr = np.array(
            [[int(round(x)) for x in pt] for pt in vor.vertices[reg]], dtype=float
        )
        ctr_v = np.asarray(sites[v_idx]["pos"], dtype=float)
        rel_v = pts_arr - ctr_v[None, :]
        ax_v = int(sites[v_idx]["axis"])
        h_v = int(sites[v_idx]["H"])

        found_q: np.ndarray | None = None
        for perm in permutations(range(4)):
            q_cand = rel_v[list(perm)].T @ pinv_rel_t1
            if (
                np.allclose(q_cand.T @ q_cand, np.eye(3), atol=1e-12)
                and abs(float(np.linalg.det(q_cand)) - h_v) < 1e-12
                and abs(abs(float((q_cand @ np.array([0.0, 1.0, 0.0]))[ax_v])) - 1.0)
                < 1e-12
            ):
                found_q = q_cand
                break
        assert found_q is not None
        cells_q.append(found_q)
        cells_verts.append(np.round(ctr_v[None, :] + rel_t1 @ found_q.T))

    return sites, base_pts, cells_verts, cells_q


@lru_cache(maxsize=1)
def _t1_volume_quadrature_7() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 343-point Gauss-Legendre simplex rule and p=7 Beltrami speed on T_1."""
    geom = _cached_disphenoid_geom()
    vol_t1 = float(geom["volume"])
    verts_t1 = np.asarray(geom["vertices"], dtype=float)
    sol7 = _cached_beltrami_degree(7)

    xi7, wi7 = leggauss(7)
    tq7, wt7 = 0.5 * (xi7 + 1.0), 0.5 * wi7
    lq = np.array(
        [
            [
                a,
                (1.0 - a) * b,
                (1.0 - a) * (1.0 - b) * c,
                (1.0 - a) * (1.0 - b) * (1.0 - c),
            ]
            for a in tq7
            for b in tq7
            for c in tq7
        ],
        dtype=float,
    )
    wq = np.array(
        [
            wa * wb * wc * ((1.0 - a) ** 2) * (1.0 - b) * 6.0 * vol_t1
            for a, wa in zip(tq7, wt7)
            for b, wb in zip(tq7, wt7)
            for _c, wc in zip(tq7, wt7)
        ],
        dtype=float,
    )
    xq_t1 = lq @ verts_t1
    uq_t1, _ = _eval_beltrami_field(geom, sol7, xq_t1)
    umag_q = np.linalg.norm(uq_t1, axis=1)
    umean = float(np.sum(wq * umag_q) / vol_t1)
    u2mean = float(np.sum(wq * (umag_q**2)) / vol_t1)
    return lq, wq, umag_q / umean, (umag_q**2) / u2mean


def _solve_12cell_periodic_h1_homogenization(
    p_deg: int, mode: str
) -> tuple[int, float, float]:
    """Solve periodic H^1 Lagrange FE cell problem on the 12-disphenoid [0,4)^3 torus."""
    sites, _base_pts, cells_verts, _cells_q = _build_12cell_t1_isometries()
    lq, wq, w_umag_q, w_u2_q = _t1_volume_quadrature_7()
    rg_res = verify_infinitely_divisible_planck_cell_rg_and_channel_tortuosity()
    belt_xyz = rg_res.directional_tortuosity_belt_xyz
    bub_xyz = rg_res.directional_tortuosity_bubble_xyz

    b_tuples = [
        (b0, b1, b2, p_deg - b0 - b1 - b2)
        for b0 in range(p_deg + 1)
        for b1 in range(p_deg + 1 - b0)
        for b2 in range(p_deg + 1 - b0 - b1)
    ]
    n_loc = len(b_tuples)
    b_pts_ref = np.array(b_tuples, dtype=float) / float(p_deg)
    exps = np.array(b_tuples, dtype=int)
    v_mat = np.ones((n_loc, n_loc), dtype=float)
    for m in range(n_loc):
        for d in range(4):
            if exps[m, d] > 0:
                v_mat[:, m] *= b_pts_ref[:, d] ** exps[m, d]
    inv_v = np.linalg.inv(v_mat)

    dl_mon = np.zeros((len(lq), n_loc, 4), dtype=float)
    for m in range(n_loc):
        for j in range(4):
            if exps[m, j] > 0:
                term = float(exps[m, j]) * np.ones(len(lq), dtype=float)
                for d in range(4):
                    pw = exps[m, d] - (1 if d == j else 0)
                    if pw > 0:
                        term *= lq[:, d] ** pw
                dl_mon[:, m, j] = term
    dphi_dl = np.einsum("qmj,mk->qkj", dl_mon, inv_v)

    node_map: dict[tuple[int, int, int], int] = {}
    cell_dofs = np.zeros((12, n_loc), dtype=int)
    for v_idx in range(12):
        tv_int = cells_verts[v_idx].astype(int)
        for k, bt in enumerate(b_tuples):
            key = tuple(
                int(sum(bt[j] * tv_int[j, d] for j in range(4))) % (4 * p_deg)
                for d in range(3)
            )
            if key not in node_map:
                node_map[key] = len(node_map)
            cell_dofs[v_idx, k] = node_map[key]

    n_dofs = len(node_map)
    k_glob = np.zeros((n_dofs, n_dofs), dtype=float)
    f_glob = np.zeros((n_dofs, 3), dtype=float)
    e0_mat = np.zeros((3, 3), dtype=float)

    for v_idx in range(12):
        tv = cells_verts[v_idx]
        grad_lv = np.linalg.inv(np.vstack([tv.T, np.ones((1, 4))]))[:, :3]
        gphi = np.einsum("qkj,ja->qka", dphi_dl, grad_lv)
        ax_v = int(sites[v_idx]["axis"])
        if mode == "piecewise_belt":
            vals = [1.0 / belt_xyz[0], 1.0 / belt_xyz[0], 1.0 / belt_xyz[0]]
            vals[ax_v] = 1.0 / belt_xyz[1]
            sig_q = np.broadcast_to(np.diag(vals), (len(lq), 3, 3)).copy()
        elif mode == "piecewise_bub":
            vals = [1.0 / bub_xyz[0], 1.0 / bub_xyz[0], 1.0 / bub_xyz[0]]
            vals[ax_v] = 1.0 / bub_xyz[1]
            sig_q = np.broadcast_to(np.diag(vals), (len(lq), 3, 3)).copy()
        elif mode == "subcell_umag":
            sig_q = w_umag_q[:, None, None] * np.eye(3)[None, :, :]
        elif mode == "subcell_u2":
            sig_q = w_u2_q[:, None, None] * np.eye(3)[None, :, :]
        else:
            raise ValueError(mode)

        ke = np.einsum("q,qka,qab,qlb->kl", wq, gphi, sig_q, gphi)
        fe = -np.einsum("q,qka,qab->kb", wq, gphi, sig_q)
        e0_mat += np.einsum("q,qab->ab", wq, sig_q)

        idx = cell_dofs[v_idx]
        # Accumulate with np.add.at because periodic simplices repeat vertex/edge DOFs
        np.add.at(k_glob, (idx[:, None], idx[None, :]), ke)
        np.add.at(f_glob, idx, fe)

    chi = np.zeros((n_dofs, 3), dtype=float)
    chi[1:, :] = np.linalg.solve(k_glob[1:, 1:], f_glob[1:, :])
    sig_hom = (e0_mat - f_glob.T @ chi) / 64.0
    s_iso = float(np.mean(np.diag(sig_hom)))
    iso_err = float(np.max(np.abs(sig_hom - s_iso * np.eye(3))))
    return n_dofs, s_iso, iso_err


# =============================================================================
# VERIFIER 1: 12-Cell Periodic H^1 Finite-Element Homogenization on T_Vor
# =============================================================================


@dataclass(frozen=True)
class PeriodicTwelveCellHomogenizationResult:
    dof_count_by_degree: dict[int, int]
    face_normal_vel_max: float
    face_beltrami_speed_jump_max: float
    reuss_sigma_belt: float
    voigt_sigma_belt: float
    reuss_sigma_bub: float
    voigt_sigma_bub: float
    sigma_hom_belt_by_degree: dict[int, float]
    sigma_hom_bub_by_degree: dict[int, float]
    sigma_hom_subcell_umag_by_degree: dict[int, float]
    sigma_hom_subcell_u2_by_degree: dict[int, float]
    max_cubic_isotropy_err: float
    p4_to_p5_rel_drift_belt: float
    p4_to_p5_rel_drift_bub: float
    alpha0_inv_homog_belt: float
    alpha0_inv_homog_bub: float
    alpha0_inv_subcell_umag: float
    alpha0_inv_subcell_u2: float


@lru_cache(maxsize=1)
def verify_periodic_12cell_h1_homogenization() -> (
    PeriodicTwelveCellHomogenizationResult
):
    """Verify exact C^0 continuity of |u_Belt| across all 24 bevel faces of T_Vor and
    solve p=1..5 periodic H^1 Lagrange FE cell problems removing single-cell Voigt-Reuss bounds.
    """
    geom = _cached_disphenoid_geom()
    ctr_t1 = np.asarray(geom["center"], dtype=float)
    sol7 = _cached_beltrami_degree(7)
    sites, _base_pts, cells_verts, cells_q = _build_12cell_t1_isometries()

    xi6, wi6 = leggauss(6)
    tq6 = 0.5 * (xi6 + 1.0)
    face_norm_max = 0.0
    face_speed_jump_max = 0.0
    face_count = 0
    for i in range(12):
        pi = np.asarray(sites[i]["pos"], dtype=float)
        for j in range(i + 1, 12):
            pj0 = np.asarray(sites[j]["pos"], dtype=float)
            for sh in product((-1, 0, 1), repeat=3):
                dx = (pj0 + 4.0 * np.asarray(sh, dtype=float)) - pi
                if abs(float(np.dot(dx, dx)) - 2.0) < 1e-9:
                    face_count += 1
                    vi = cells_verts[i]
                    vj = cells_verts[j] + 4.0 * np.asarray(sh, dtype=float)
                    common = [p for p in vi if any(np.allclose(p, q) for q in vj)]
                    assert len(common) == 3
                    tri = np.array(common, dtype=float)
                    pf = np.array(
                        [
                            (1.0 - a) * tri[0]
                            + a * (1.0 - b) * tri[1]
                            + a * b * tri[2]
                            for a in tq6
                            for b in tq6
                        ],
                        dtype=float,
                    )
                    xi_i = (pf - pi[None, :]) @ cells_q[i] + ctr_t1[None, :]
                    xi_j = (
                        pf - (pj0 + 4.0 * np.asarray(sh, dtype=float))[None, :]
                    ) @ cells_q[j] + ctr_t1[None, :]
                    ui, _ = _eval_beltrami_field(geom, sol7, xi_i)
                    uj, _ = _eval_beltrami_field(geom, sol7, xi_j)
                    ui_phys = ui @ cells_q[i].T
                    uj_phys = uj @ cells_q[j].T
                    n_ij = dx / math.sqrt(2.0)
                    face_norm_max = max(
                        face_norm_max,
                        float(np.max(np.abs(ui_phys @ n_ij))),
                        float(np.max(np.abs(uj_phys @ n_ij))),
                    )
                    face_speed_jump_max = max(
                        face_speed_jump_max,
                        float(
                            np.max(
                                np.abs(
                                    np.linalg.norm(ui_phys, axis=1)
                                    - np.linalg.norm(uj_phys, axis=1)
                                )
                            )
                        ),
                    )

    assert face_count == 24
    assert face_norm_max < 1e-13
    assert face_speed_jump_max < 1e-9

    rg_res = verify_infinitely_divisible_planck_cell_rg_and_channel_tortuosity()
    belt_xyz = rg_res.directional_tortuosity_belt_xyz
    bub_xyz = rg_res.directional_tortuosity_bubble_xyz
    v_belt = (2.0 / belt_xyz[0] + 1.0 / belt_xyz[1]) / 3.0
    r_belt = 3.0 / (2.0 * belt_xyz[0] + belt_xyz[1])
    v_bub = (2.0 / bub_xyz[0] + 1.0 / bub_xyz[1]) / 3.0
    r_bub = 3.0 / (2.0 * bub_xyz[0] + bub_xyz[1])

    dof_map: dict[int, int] = {}
    s_belt: dict[int, float] = {}
    s_bub: dict[int, float] = {}
    s_umag: dict[int, float] = {}
    s_u2: dict[int, float] = {}
    max_iso_err = 0.0

    for p_deg in (1, 2, 3, 4, 5):
        nd_b, sb, eb = _solve_12cell_periodic_h1_homogenization(p_deg, "piecewise_belt")
        nd_u, su, eu = _solve_12cell_periodic_h1_homogenization(p_deg, "piecewise_bub")
        nd_m, sm, em = _solve_12cell_periodic_h1_homogenization(p_deg, "subcell_umag")
        nd_q, sq, eq = _solve_12cell_periodic_h1_homogenization(p_deg, "subcell_u2")
        assert nd_b == nd_u == nd_m == nd_q == 2 * (p_deg**3)
        dof_map[p_deg] = nd_b
        s_belt[p_deg] = sb
        s_bub[p_deg] = su
        s_umag[p_deg] = sm
        s_u2[p_deg] = sq
        max_iso_err = max(max_iso_err, eb, eu, em, eq)

    assert max_iso_err < 2e-3
    assert r_belt < s_belt[5] < v_belt
    assert r_bub < s_bub[5] < v_bub
    assert s_belt[1] >= s_belt[3] >= s_belt[4] >= s_belt[5]
    assert s_bub[1] >= s_bub[3] >= s_bub[4] >= s_bub[5]

    drift_b = abs(s_belt[5] - s_belt[4]) / s_belt[5]
    drift_u = abs(s_bub[5] - s_bub[4]) / s_bub[5]
    assert drift_b < 1e-3 and drift_u < 2e-4

    _dk, _mu, _eh, _ec, a0_dec, _a0_bub, _a0_belt, _ap = _planck_cell_scales()
    return PeriodicTwelveCellHomogenizationResult(
        dof_count_by_degree=dof_map,
        face_normal_vel_max=face_norm_max,
        face_beltrami_speed_jump_max=face_speed_jump_max,
        reuss_sigma_belt=float(r_belt),
        voigt_sigma_belt=float(v_belt),
        reuss_sigma_bub=float(r_bub),
        voigt_sigma_bub=float(v_bub),
        sigma_hom_belt_by_degree=s_belt,
        sigma_hom_bub_by_degree=s_bub,
        sigma_hom_subcell_umag_by_degree=s_umag,
        sigma_hom_subcell_u2_by_degree=s_u2,
        max_cubic_isotropy_err=max_iso_err,
        p4_to_p5_rel_drift_belt=float(drift_b),
        p4_to_p5_rel_drift_bub=float(drift_u),
        alpha0_inv_homog_belt=float(a0_dec * s_belt[5]),
        alpha0_inv_homog_bub=float(a0_dec * s_bub[5]),
        alpha0_inv_subcell_umag=float(a0_dec * s_umag[5]),
        alpha0_inv_subcell_u2=float(a0_dec * s_u2[5]),
    )


# =============================================================================
# VERIFIER 2: 3D Beltrami Hydrodynamic Impulse, Angular Momentum & Symplectic Audit
# =============================================================================


@dataclass(frozen=True)
class ThreeDBeltramiSymplecticActionResult:
    lambda1_by_degree: dict[int, float]
    axial_ang_mom_by_degree: dict[int, float]
    bulk_impulse_y_by_degree: dict[int, float]
    net_bounded_impulse_max: float
    meridional_poloidal_flux_p7: float
    helicity_over_flux_sq_p7: float
    gamma_cell_p7: float
    eta_hbar_horn_ref: float
    eta_hbar_beltrami_3d_p7: float
    eta_hbar_rel_offset_vs_horn: float
    alpha0_inv_pure_3d_beltrami: float


@lru_cache(maxsize=1)
def verify_3d_beltrami_symplectic_action_and_impulse() -> (
    ThreeDBeltramiSymplecticActionResult
):
    """Evaluate 3D Beltrami angular momentum, bulk vs vortex-sheet hydrodynamic impulse,
    meridional poloidal flux, and native 3D action-to-circulation invariant eta_hbar^(Belt,3D).
    """
    geom = _cached_disphenoid_geom()
    vol_t1 = float(geom["volume"])
    verts_t1 = np.asarray(geom["vertices"], dtype=float)
    ctr_t1 = np.asarray(geom["center"], dtype=float)
    normals_t1 = np.asarray(geom["outward_normals"], dtype=float)
    areas_t1 = np.asarray(geom["face_areas"], dtype=float)

    lq, wq, _wu, _wu2 = _t1_volume_quadrature_7()
    xq_t1 = lq @ verts_t1

    xi12, wi12 = leggauss(12)
    tq12, wt12 = 0.5 * (xi12 + 1.0), 0.5 * wi12
    tri_mer = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0], [0.0, 2.0, 2.0]], dtype=float)
    pf_mer = np.array(
        [
            (1.0 - a) * tri_mer[0] + a * (1.0 - b) * tri_mer[1] + a * b * tri_mer[2]
            for a in tq12
            for b in tq12
        ],
        dtype=float,
    )
    wf_mer = np.array(
        [wa * wb * a * 4.0 for a, wa in zip(tq12, wt12) for _b, wb in zip(tq12, wt12)],
        dtype=float,
    )

    face_quads = []
    for iface in range(4):
        tri_f = verts_t1[[j for j in range(4) if j != iface]]
        pf = np.array(
            [
                (1.0 - a) * tri_f[0] + a * (1.0 - b) * tri_f[1] + a * b * tri_f[2]
                for a in tq12
                for b in tq12
            ],
            dtype=float,
        )
        wf = np.array(
            [
                wa * wb * a * 2.0 * areas_t1[iface]
                for a, wa in zip(tq12, wt12)
                for _b, wb in zip(tq12, wt12)
            ],
            dtype=float,
        )
        face_quads.append((normals_t1[iface], pf, wf))

    lam_map: dict[int, float] = {}
    lang_map: dict[int, float] = {}
    pbulk_map: dict[int, float] = {}
    net_imp_max = 0.0
    gamma_pol_p7 = 0.0
    h_over_g2_p7 = 0.0

    for p_deg in (5, 6, 7):
        solp = _cached_beltrami_degree(p_deg)
        lamp = float(solp["lambda_1"])
        up, wp = _eval_beltrami_field(geom, solp, xq_t1)
        norm_u = math.sqrt(float(np.sum(wq * np.sum(up**2, axis=1))) / vol_t1)
        up = up / norm_u
        wp = wp / norm_u

        l_ang = np.einsum("q,qa->a", wq, np.cross(xq_t1 - ctr_t1[None, :], up))
        p_bulk = 0.5 * np.einsum("q,qa->a", wq, np.cross(xq_t1 - ctr_t1[None, :], wp))
        p_sheet = np.zeros(3, dtype=float)
        for n_out, pf, wf in face_quads:
            uf, _ = _eval_beltrami_field(geom, solp, pf)
            uf = uf / norm_u
            gamma_s = np.cross(uf, n_out[None, :])
            p_sheet += 0.5 * np.einsum(
                "q,qa->a", wf, np.cross(pf - ctr_t1[None, :], gamma_s)
            )
        net_imp_max = max(net_imp_max, float(np.linalg.norm(p_bulk + p_sheet)))

        lam_map[p_deg] = lamp
        lang_map[p_deg] = abs(float(l_ang[1]))
        pbulk_map[p_deg] = abs(float(p_bulk[1]))

        if p_deg == 7:
            _, w_mer = _eval_beltrami_field(geom, solp, pf_mer)
            w_mer = w_mer / norm_u
            gamma_pol_p7 = abs(float(np.sum(wf_mer * w_mer[:, 0])))
            h_wolt = lamp * vol_t1
            h_over_g2_p7 = h_wolt / (gamma_pol_p7**2)

    assert net_imp_max < 1e-13
    assert abs(lang_map[7] - lang_map[6]) / lang_map[7] < 5e-3

    eta_c = math.sqrt(3.0) / lam_map[7]
    gamma_cell_p7 = 2.0 * math.sqrt(3.0) * eta_c
    eta_hbar_horn = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    eta_hbar_3d = lang_map[7] / gamma_cell_p7
    rel_off = (eta_hbar_3d - eta_hbar_horn) / eta_hbar_horn

    hom_res = verify_periodic_12cell_h1_homogenization()
    sigma_sub_umag = hom_res.sigma_hom_subcell_umag_by_degree[5]
    a0_pure3d = (4.0 * math.pi / (eta_hbar_3d * eta_c)) * sigma_sub_umag
    assert abs(rel_off) < 0.08
    assert 24.5 < a0_pure3d < 26.2

    return ThreeDBeltramiSymplecticActionResult(
        lambda1_by_degree=lam_map,
        axial_ang_mom_by_degree=lang_map,
        bulk_impulse_y_by_degree=pbulk_map,
        net_bounded_impulse_max=net_imp_max,
        meridional_poloidal_flux_p7=float(gamma_pol_p7),
        helicity_over_flux_sq_p7=float(h_over_g2_p7),
        gamma_cell_p7=float(gamma_cell_p7),
        eta_hbar_horn_ref=float(eta_hbar_horn),
        eta_hbar_beltrami_3d_p7=float(eta_hbar_3d),
        eta_hbar_rel_offset_vs_horn=float(rel_off),
        alpha0_inv_pure_3d_beltrami=float(a0_pure3d),
    )


# =============================================================================
# VERIFIER 3: T_Vor Brillouin-Zone UV Scale & Ab Initio MSbar(M_Z) -> 0 VP
# =============================================================================


@dataclass(frozen=True)
class BrillouinScaleAndAbInitioVPResult:
    bz_em_scale_ratio_by_nk: dict[int, float]
    bz_scalar_scale_ratio_by_nk: dict[int, float]
    bz_em_n8_to_n10_rel_drift: float
    bz_gauge_zero_max: float
    mu_bz_em_gev: float
    symbolic_feynman_norm_integral: sp.Expr
    symbolic_on_shell_log_integral: sp.Expr
    ab_initio_lept_1l: float
    ab_initio_lept_2l: float
    ab_initio_w_decoupling: float
    ab_initio_heavy_cb: float
    ab_initio_light_uds_pdg_lam: float
    ab_initio_light_uds_vpft_lam: float
    ab_initio_total_shift_pdg_lam: float
    ab_initio_total_shift_vpft_lam: float
    m_vmd_pdg_mev: float
    m_vmd_vpft_mev: float


def _ab_initio_msbar_to_thomson_shift(
    alpha_mz: float, alpha_s_mz: float, lam_qcd5_gev: float
) -> dict[str, float]:
    """Compute ab initio MSbar(M_Z) -> Thomson (q^2=0) vacuum-polarization shift
    without using empirical alpha_EM(0)=1/137.036 or e+e- hadronic fits.
    """
    d_lept_1l = sum(
        (1.0 / (3.0 * math.pi)) * math.log((M_Z_GEV / ml) ** 2)
        for ml in (M_E_GEV, M_MU_GEV, M_TAU_GEV)
    )
    d_lept_2l = sum(
        (alpha_mz / (4.0 * (math.pi**2)))
        * (math.log((M_Z_GEV / ml) ** 2) + 15.0 / 4.0)
        for ml in (M_E_GEV, M_MU_GEV, M_TAU_GEV)
    )
    d_w = -(7.0 / (4.0 * math.pi)) * math.log((M_Z_GEV / M_W_GEV) ** 2) + 1.0 / (
        6.0 * math.pi
    )
    d_cb = sum(
        (3.0 * q2 / (3.0 * math.pi))
        * (math.log((M_Z_GEV / mq) ** 2) + (15.0 / 4.0) * (alpha_s_mz / math.pi))
        for q2, mq in ((4.0 / 9.0, M_C_MSBAR_GEV), (1.0 / 9.0, M_B_MSBAR_GEV))
    )
    m_rho_est = math.pi * lam_qcd5_gev
    m_q_dyn = 0.5 * m_rho_est
    d_uds = (2.0 / (3.0 * math.pi)) * (
        math.log((M_Z_GEV / m_q_dyn) ** 2) + (15.0 / 4.0) * (alpha_s_mz / math.pi)
    )
    tot = d_lept_1l + d_lept_2l + d_w + d_cb + d_uds
    return {
        "lept_1l": d_lept_1l,
        "lept_2l": d_lept_2l,
        "w": d_w,
        "cb": d_cb,
        "uds": d_uds,
        "m_rho_mev": m_rho_est * 1000.0,
        "total": tot,
    }


@lru_cache(maxsize=1)
def verify_brillouin_uv_scale_and_ab_initio_vacuum_polarization() -> (
    BrillouinScaleAndAbInitioVPResult
):
    """Evaluate 3D Brillouin-zone logarithmic matching scale mu_BZ on T_Vor=(2,14,24,12)
    and symbolic/numerical ab initio MSbar(M_Z) -> Thomson (q^2=0) vacuum polarization.
    """
    x_sym = sp.Symbol("x", real=True)
    feyn_norm = sp.simplify(sp.integrate(6 * x_sym * (1 - x_sym), (x_sym, 0, 1)))
    on_shell_const = sp.simplify(
        sp.integrate(6 * x_sym * (1 - x_sym) * sp.log(x_sym * (1 - x_sym)), (x_sym, 0, 1))
    )
    assert feyn_norm == 1
    assert on_shell_const == sp.Rational(-5, 3)

    _sites, base_pts, _cv, _cq = _build_12cell_t1_isometries()
    dec = _build_periodic_power_dec_complex(base_pts, np.zeros(12, dtype=float))
    s0_isq = np.diag(1.0 / np.sqrt(dec.star0))
    s1_diag = np.diag(dec.star1)
    s1_isq = np.diag(1.0 / np.sqrt(dec.star1))
    s2_diag = np.diag(dec.star2)

    em_ratios: dict[int, float] = {}
    sc_ratios: dict[int, float] = {}
    gauge_zero_max = 0.0

    for nk in (6, 8, 10):
        k1d = (np.arange(nk, dtype=float) + 0.5) / nk * (0.5 * math.pi) - 0.25 * math.pi
        ln_w2_em: list[float] = []
        ln_w2_sc: list[float] = []
        for kx in k1d:
            for ky in k1d:
                for kz in k1d:
                    d0k, d1k, _d2k = dec.build_mats(np.array([kx, ky, kz], dtype=float))
                    l0 = s0_isq @ d0k.conj().T @ s1_diag @ d0k @ s0_isq
                    ev0 = eigvalsh(0.5 * (l0 + l0.conj().T))
                    assert np.min(ev0) > 1e-6
                    ln_w2_sc.extend(np.log(ev0).tolist())

                    w1 = s1_isq @ d1k.conj().T @ s2_diag @ d1k @ s1_isq
                    ev1 = eigvalsh(0.5 * (w1 + w1.conj().T))
                    gauge_zero_max = max(gauge_zero_max, float(np.max(np.abs(ev1[:2]))))
                    phys1 = ev1[2:]
                    assert len(phys1) == 12 and np.min(phys1) > 1e-6
                    ln_w2_em.extend(np.log(phys1).tolist())

        em_ratios[nk] = math.exp(0.5 * float(np.mean(ln_w2_em)))
        sc_ratios[nk] = math.exp(0.5 * float(np.mean(ln_w2_sc)))

    assert gauge_zero_max < 1e-12
    bz_drift = abs(em_ratios[10] - em_ratios[8]) / em_ratios[10]
    assert bz_drift < 1e-4

    _dk, mu_uv, _eh, _ec, _a0d, _a0b, _a0bl, _ap = _planck_cell_scales()
    mu_bz_em = mu_uv * em_ratios[10]

    lam5_pdg_gev = _lambda_qcd_nf5_mev(ALPHA_S_MZ) / 1000.0
    lam5_vpft_gev = _lambda_qcd_nf5_mev(0.1218) / 1000.0
    sh_pdg = _ab_initio_msbar_to_thomson_shift(1.0 / 130.0, ALPHA_S_MZ, lam5_pdg_gev)
    sh_vpft = _ab_initio_msbar_to_thomson_shift(1.0 / 130.0, ALPHA_S_MZ, lam5_vpft_gev)
    assert 8.3 < sh_pdg["total"] < 9.0
    assert 8.2 < sh_vpft["total"] < 8.9

    return BrillouinScaleAndAbInitioVPResult(
        bz_em_scale_ratio_by_nk=em_ratios,
        bz_scalar_scale_ratio_by_nk=sc_ratios,
        bz_em_n8_to_n10_rel_drift=float(bz_drift),
        bz_gauge_zero_max=gauge_zero_max,
        mu_bz_em_gev=float(mu_bz_em),
        symbolic_feynman_norm_integral=feyn_norm,
        symbolic_on_shell_log_integral=on_shell_const,
        ab_initio_lept_1l=float(sh_pdg["lept_1l"]),
        ab_initio_lept_2l=float(sh_pdg["lept_2l"]),
        ab_initio_w_decoupling=float(sh_pdg["w"]),
        ab_initio_heavy_cb=float(sh_pdg["cb"]),
        ab_initio_light_uds_pdg_lam=float(sh_pdg["uds"]),
        ab_initio_light_uds_vpft_lam=float(sh_vpft["uds"]),
        ab_initio_total_shift_pdg_lam=float(sh_pdg["total"]),
        ab_initio_total_shift_vpft_lam=float(sh_vpft["total"]),
        m_vmd_pdg_mev=float(sh_pdg["m_rho_mev"]),
        m_vmd_vpft_mev=float(sh_vpft["m_rho_mev"]),
    )


# =============================================================================
# VERIFIER 4: Zero-Circularity Out-of-Sample Prediction of alpha_EM^-1(0)
# =============================================================================


@dataclass(frozen=True)
class NonCircularAlphaEMPredictionResult:
    mu_cell_gev: float
    mu_bz_em_gev: float
    # Keyed by model name -> (a0_uv, ms_star_tev, mr_star_gev, a_em_mz_pred, a_em_0_pred, rel_err_vs_codata)
    predictions_at_mu_cell: dict[
        str, tuple[float, float, float, float, float, float]
    ]
    predictions_at_mu_bz: dict[str, tuple[float, float, float, float, float, float]]
    homog_belt_color_bracket_a0_0: tuple[float, float]
    bz_scale_shift_on_alpha_em_0: float
    hadronic_nonpert_gap_vs_empirical: float
    quadrature_uncertainty_on_alpha_em_0: float


def _solve_noncircular_forward(
    a0_uv: float, a3_uv: float, ln_uv: float, as_target: float = ALPHA_S_MZ
) -> tuple[float, float, float, float, float]:
    """Solve 2-loop SUSY-LR RG using ONLY non-EM inputs (sin^2 theta_W, alpha_s at M_Z).
    Never accesses 127.951 or 137.036; returns (ms_tev, mr_gev, a_em_mz, d_ab, a_em_0).
    """

    def _res(v: np.ndarray) -> np.ndarray:
        y_mz = _integrate_2loop_down(a0_uv, a3_uv, float(v[1]), float(v[0]), ln_uv)
        s2w = y_mz[1] / (y_mz[1] + (5.0 / 3.0) * y_mz[0])
        return np.array([s2w - SIN2_TW_MZ, (1.0 / y_mz[2]) - as_target], dtype=float)

    sol = root(
        _res,
        np.array([math.log(6.0e3 / M_Z_GEV), math.log(1.0e13 / M_Z_GEV)], dtype=float),
        tol=1e-11,
    )
    assert sol.success, sol.message
    lms_s, lmr_s = float(sol.x[0]), float(sol.x[1])
    y_mz = _integrate_2loop_down(a0_uv, a3_uv, lmr_s, lms_s, ln_uv)
    a_em_mz = float(y_mz[1] + (5.0 / 3.0) * y_mz[0])
    lam5_gev = _lambda_qcd_nf5_mev(1.0 / float(y_mz[2])) / 1000.0
    sh = _ab_initio_msbar_to_thomson_shift(1.0 / a_em_mz, 1.0 / float(y_mz[2]), lam5_gev)
    a_em_0 = a_em_mz + sh["total"]
    return (
        M_Z_GEV * math.exp(lms_s) / 1000.0,
        M_Z_GEV * math.exp(lmr_s),
        a_em_mz,
        float(sh["total"]),
        float(a_em_0),
    )


@lru_cache(maxsize=1)
def verify_noncircular_forward_alpha_em_prediction() -> (
    NonCircularAlphaEMPredictionResult
):
    """Run 100% non-circular out-of-sample 2-loop RG predictions of alpha_EM^-1(M_Z) and
    alpha_EM^-1(0) across 12-cell homogenized models, pure-3D Beltrami, and (8,8,8) bounds.
    """
    hom_res = verify_periodic_12cell_h1_homogenization()
    bel_res = verify_3d_beltrami_symplectic_action_and_impulse()
    vp_res = verify_brillouin_uv_scale_and_ab_initio_vacuum_polarization()

    _dk, mu_cell, _eh, _ec, a0_dec, _a0b, _a0bl, aperp_belt = _planck_cell_scales()
    mu_bz = vp_res.mu_bz_em_gev
    a3_trans = a0_dec / aperp_belt
    a3_mid = 0.5 * (a3_trans + a0_dec)

    models = {
        "Pure-3D-Belt": bel_res.alpha0_inv_pure_3d_beltrami,
        "12Cell-Homog-Belt": hom_res.alpha0_inv_homog_belt,
        "12Cell-Homog-Bub": hom_res.alpha0_inv_homog_bub,
        "Subcell-|u|": hom_res.alpha0_inv_subcell_umag,
        "Subcell-|u|^2": hom_res.alpha0_inv_subcell_u2,
    }

    pred_cell: dict[str, tuple[float, float, float, float, float, float]] = {}
    pred_bz: dict[str, tuple[float, float, float, float, float, float]] = {}

    ln_cell = math.log(mu_cell / M_Z_GEV)
    ln_bz = math.log(mu_bz / M_Z_GEV)

    for mname, a0_uv in models.items():
        ms_c, mr_c, amz_c, _d_c, a0_c = _solve_noncircular_forward(
            a0_uv, a3_mid, ln_cell
        )
        err_c = (a0_c - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV
        pred_cell[mname] = (a0_uv, ms_c, mr_c, amz_c, a0_c, err_c)

        if mname in ("Pure-3D-Belt", "12Cell-Homog-Belt", "12Cell-Homog-Bub"):
            ms_b, mr_b, amz_b, _d_b, a0_b = _solve_noncircular_forward(
                a0_uv, a3_mid, ln_bz
            )
            err_b = (a0_b - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV
            pred_bz[mname] = (a0_uv, ms_b, mr_b, amz_b, a0_b, err_b)

    # Sweep (8,8,8) color bracket [a3_trans, a0_dec] on 12Cell-Homog-Belt
    a0_hb = models["12Cell-Homog-Belt"]
    _, _, _, _, a0_ir_lo = _solve_noncircular_forward(a0_hb, a0_dec, ln_cell)
    _, _, _, _, a0_ir_hi = _solve_noncircular_forward(a0_hb, a3_trans, ln_cell)

    assert abs(pred_cell["Pure-3D-Belt"][5]) < 0.015
    assert abs(pred_cell["12Cell-Homog-Belt"][5]) < 0.020
    assert abs(pred_cell["12Cell-Homog-Bub"][5]) < 0.025
    assert pred_cell["Subcell-|u|^2"][4] < ALPHA_EM_CODATA_INV < pred_cell["Subcell-|u|"][4]
    assert a0_ir_lo < ALPHA_EM_CODATA_INV < a0_ir_hi

    bz_shift = pred_bz["12Cell-Homog-Belt"][4] - pred_cell["12Cell-Homog-Belt"][4]
    had_gap = 9.0850 - vp_res.ab_initio_total_shift_pdg_lam
    half_color = 0.5 * (a0_ir_hi - a0_ir_lo)
    quad_unc = math.sqrt(half_color**2 + bz_shift**2 + had_gap**2)

    return NonCircularAlphaEMPredictionResult(
        mu_cell_gev=float(mu_cell),
        mu_bz_em_gev=float(mu_bz),
        predictions_at_mu_cell=pred_cell,
        predictions_at_mu_bz=pred_bz,
        homog_belt_color_bracket_a0_0=(float(a0_ir_lo), float(a0_ir_hi)),
        bz_scale_shift_on_alpha_em_0=float(bz_shift),
        hadronic_nonpert_gap_vs_empirical=float(had_gap),
        quadrature_uncertainty_on_alpha_em_0=float(quad_unc),
    )
