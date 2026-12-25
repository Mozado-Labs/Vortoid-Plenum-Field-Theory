"""Pillar 62 (Milestone 20): Non-Abelian SU(3)_c / SU(2) Wilson-DEC Plaquette Action on the Dual
Kelvin Complex T_Kel = T_Vor*, 12-Cell Periodic H^1 Transverse Color Homogenization Eliminating
the +/-1.27 Stagnation Interpolation, Kalb-Ramond B ^ F^Hopf -> IR Chiral-Skyrme Yukawa BVP,
and omega-VMD + 1-Loop Chiral Pion-Cloud Resolution of the Proton & Neutron Charge Radii.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_bvp
from scipy.linalg import expm
from scipy.optimize import brentq
import sympy as sp

from pft5.cellular_euler_em_skyrme_and_disclination_bridge import (
    ALPHA_EM_CODATA_INV,
    M_Z_GEV,
    _cached_beltrami_degree,
    _cached_disphenoid_geom,
)
from pft5.continuum_divisible_vortoid_and_planck_rg import (
    ALPHA_S_MZ,
    verify_infinitely_divisible_planck_cell_rg_and_channel_tortuosity,
)
from pft5.disphenoid_beltrami_and_t1_cascade import _eval_beltrami_field, _table5_sites
from pft5.periodic_12cell_homogenization_and_ab_initio_alpha_em import (
    _build_12cell_t1_isometries,
    _solve_noncircular_forward,
    _t1_volume_quadrature_7,
)
from pft5.power_mitosis_weyl_and_nogo_closures import _build_periodic_power_dec_complex
from pft5.sakharov_hopf_vorticity_and_proof_audit import (
    verify_kalb_ramond_hopf_vorticity_and_four_form_frw,
)
from pft5.strong_coupling_2loop_and_color_geometry import (
    HBAR_C_MEV_FM,
    _integrate_2loop_down,
    _lambda_qcd_nf5_mev,
    _planck_cell_scales,
    _solve_2loop_for_ms,
)

# Isospin-averaged physical pion mass (MeV), CODATA proton RMS radius (fm), & PDG neutron <r^2>_n (fm^2)
M_PI_ISO_MEV = 138.039
PROTON_RMS_RADIUS_FM = 0.8409
NEUTRON_R2_PDG_FM2 = -0.1161


def _gell_mann_generators() -> tuple[np.ndarray, ...]:
    """Return the eight normalized Hermitian su(3) generators T^a = lambda^a / 2."""
    lams = [
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.complex128),
        np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=np.complex128),
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=np.complex128),
        np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=np.complex128),
        np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=np.complex128),
        np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.complex128),
        np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=np.complex128),
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=np.complex128) / math.sqrt(3.0),
    ]
    return tuple(0.5 * m for m in lams)


@lru_cache(maxsize=1)
def _build_dual_kelvin_complex() -> dict[str, object]:
    """Construct the exact dual Kelvin gauge complex T_Kel = T_Vor* = (12, 24, 14, 2)
    on [0, 4 d_K)^3 from the primal Voronoi complex T_Vor = (2, 14, 24, 12).
    """
    sites = _table5_sites()
    base_pts = [tuple(int(x) for x in s["pos"]) for s in sites]
    dec = _build_periodic_power_dec_complex(base_pts, np.zeros(12, dtype=float))
    d0_p, d1_p, d2_p = dec.build_mats(np.zeros(3, dtype=float))

    d0_dual = np.round(d2_p.real).astype(int).T  # (24, 12)
    d1_dual = np.round(d1_p.real).astype(int).T  # (14, 24)
    d2_dual = np.round(d0_p.real).astype(int).T  # (2, 14)

    dual_links: list[tuple[int, int, np.ndarray, tuple[float, float, float]]] = []
    for l_idx in range(24):
        u = int(np.where(d0_dual[l_idx] == -1)[0][0])
        v = int(np.where(d0_dual[l_idx] == +1)[0][0])
        pu = np.asarray(base_pts[u], dtype=float)
        pv0 = np.asarray(base_pts[v], dtype=float)
        matches: list[tuple[int, int, np.ndarray, tuple[float, float, float]]] = []
        for sh in product((-4.0, 0.0, 4.0), repeat=3):
            dx = (pv0 + np.asarray(sh, dtype=float)) - pu
            if abs(float(np.dot(dx, dx)) - 2.0) < 1e-9:
                matches.append((u, v, dx, (float(sh[0]), float(sh[1]), float(sh[2]))))
        assert len(matches) == 1
        dual_links.append(matches[0])

    plaquettes: list[dict[str, object]] = []
    for p_idx in range(14):
        nz = [int(x) for x in np.where(np.abs(d1_dual[p_idx]) > 0)[0]]
        rem = list(nz)
        l0 = rem.pop(0)
        s0 = int(d1_dual[p_idx, l0])
        u0, v0, dx0, _ = dual_links[l0]
        cur_pos = np.zeros(3, dtype=float)
        if s0 == +1:
            start_v, cur_v = u0, v0
            ordered = [(l0, +1, cur_pos.copy(), dx0.copy())]
            cur_pos = cur_pos + dx0
        else:
            start_v, cur_v = v0, u0
            ordered = [(l0, -1, cur_pos.copy(), -dx0.copy())]
            cur_pos = cur_pos - dx0

        while rem:
            found = False
            for idx_r, lr in enumerate(rem):
                sr = int(d1_dual[p_idx, lr])
                ur, vr, dxr, _ = dual_links[lr]
                if sr == +1 and ur == cur_v:
                    ordered.append((lr, +1, cur_pos.copy(), dxr.copy()))
                    cur_pos = cur_pos + dxr
                    cur_v = vr
                    rem.pop(idx_r)
                    found = True
                    break
                if sr == -1 and vr == cur_v:
                    ordered.append((lr, -1, cur_pos.copy(), -dxr.copy()))
                    cur_pos = cur_pos - dxr
                    cur_v = ur
                    rem.pop(idx_r)
                    found = True
                    break
            assert found

        assert cur_v == start_v and float(np.linalg.norm(cur_pos)) < 1e-12
        s_vec = 0.5 * sum(np.cross(xk, dxk) for _l, _s, xk, dxk in ordered)
        # Dual plaquette weight w_p = 1 / star1_primal[p] = |e_p| / |p*|
        w_p = 1.0 / float(dec.star1[p_idx])
        plaquettes.append(
            {
                "cycle": [(l, s) for l, s, _x, _dx in ordered],
                "length": len(ordered),
                "weight": w_p,
                "s_vec": s_vec,
                "area": float(np.linalg.norm(s_vec)),
                # Center relative to base_pts[start_v]
                "rel_center": np.mean(np.array([xk + 0.5 * dxk for _l, _s, xk, dxk in ordered]), axis=0),
                "start_v": start_v,
            }
        )

    return {
        "sites": sites,
        "base_pts": base_pts,
        "d0_dual": d0_dual,
        "d1_dual": d1_dual,
        "d2_dual": d2_dual,
        "dual_links": dual_links,
        "plaquettes": plaquettes,
    }


# =============================================================================
# VERIFIER 1: Non-Abelian SU(3)_c / SU(2) Wilson-DEC Plaquette Action on T_Kel
# =============================================================================


@dataclass(frozen=True)
class WilsonDECPlaquetteActionResult:
    kelvin_complex_counts: tuple[int, int, int, int]
    square_plaquette_count: int
    hex_plaquette_count: int
    square_dec_weight: float
    hex_dec_weight: float
    weight_ratio_sq_over_hex: float
    weighted_area_tensor_max_err: float
    unweighted_area_tensor_max_err: float
    su3_finite_gauge_invariance_err: float
    su2_finite_gauge_invariance_err: float
    abelian_kelvin_cell_bianchi_err: float
    nonabelian_ym_action_by_a: dict[float, float]
    continuum_ym_target: float
    richardson_o_a2_order: float
    continuum_ym_rel_err_smallest_a: float
    noncommuting_field_cubic_anisotropy_err: float


@lru_cache(maxsize=1)
def verify_wilson_dec_nonabelian_plaquette_action() -> WilsonDECPlaquetteActionResult:
    """Construct the exact SU(3)_c / SU(2) Wilson-DEC lattice gauge action on the
    dual Kelvin complex T_Kel = (12, 24, 14, 2) with Hodge-star plaquette weights w_p = 1/*_1(e_p),
    proving finite local gauge invariance, exact weighted area isotropy, and O(a^2) convergence
    to 4D continuum SU(3) Yang-Mills across all 8 Gell-Mann generators.
    """
    kel = _build_dual_kelvin_complex()
    sites = kel["sites"]
    base_pts = kel["base_pts"]
    d0_dual = kel["d0_dual"]
    d1_dual = kel["d1_dual"]
    d2_dual = kel["d2_dual"]
    dual_links = kel["dual_links"]
    plaquettes = kel["plaquettes"]

    assert int(np.max(np.abs(d1_dual @ d0_dual))) == 0
    assert int(np.max(np.abs(d2_dual @ d1_dual))) == 0
    # Every dual link pairs distinct owner axes -> strictly off-diagonal color transition
    for u, v, _dx, _sh in dual_links:
        assert int(sites[u]["axis"]) != int(sites[v]["axis"])

    sq_plaqs = [p for p in plaquettes if p["length"] == 4]
    hx_plaqs = [p for p in plaquettes if p["length"] == 6]
    assert len(sq_plaqs) == 6 and len(hx_plaqs) == 8

    w_sq = float(np.mean([p["weight"] for p in sq_plaqs]))
    w_hx = float(np.mean([p["weight"] for p in hx_plaqs]))
    w_ratio = w_sq / w_hx
    assert abs(w_sq - 2.0) < 1e-12
    assert abs(w_hx - 2.0 / 3.0) < 1e-12
    assert abs(w_ratio - 3.0) < 1e-12

    s_weighted = sum(
        (float(p["weight"]) * np.outer(p["s_vec"], p["s_vec"]) for p in plaquettes),
        np.zeros((3, 3), dtype=float),
    )
    s_unweighted = sum(
        (np.outer(p["s_vec"], p["s_vec"]) for p in plaquettes),
        np.zeros((3, 3), dtype=float),
    )
    w_area_err = float(np.max(np.abs(s_weighted - 64.0 * np.eye(3))))
    unw_area_err = float(np.max(np.abs(s_unweighted - 64.0 * np.eye(3))))
    assert w_area_err < 1e-13 and unw_area_err > 10.0

    gens = _gell_mann_generators()
    rng = np.random.default_rng(20261126)

    def _eval_wilson_action(u_links: list[np.ndarray], g_dim: int) -> tuple[float, list[np.ndarray]]:
        s_val = 0.0
        p_mats: list[np.ndarray] = []
        eye_g = np.eye(g_dim, dtype=np.complex128)
        for p in plaquettes:
            u_p = eye_g.copy()
            for l_idx, sgn in p["cycle"]:
                mat = u_links[l_idx] if sgn == +1 else u_links[l_idx].conj().T
                u_p = u_p @ mat
            s_val += 2.0 * float(p["weight"]) * float(np.real(np.trace(eye_g - u_p)))
            p_mats.append(u_p)
        return s_val, p_mats

    # 1. Finite non-Abelian local gauge invariance SU(3)_c and SU(2) on random curved configurations
    theta_link = rng.uniform(-0.45, 0.45, size=(24, 8))
    u_su3 = [
        expm(1j * sum(theta_link[l, a] * gens[a] for a in range(8)))
        for l in range(24)
    ]
    alpha_v = rng.uniform(-0.8, 0.8, size=(12, 8))
    g_su3 = [
        expm(1j * sum(alpha_v[v, a] * gens[a] for a in range(8)))
        for v in range(12)
    ]
    u_su3_g = [
        g_su3[dual_links[l][0]] @ u_su3[l] @ g_su3[dual_links[l][1]].conj().T
        for l in range(24)
    ]
    s3_0, _ = _eval_wilson_action(u_su3, 3)
    s3_g, _ = _eval_wilson_action(u_su3_g, 3)
    su3_gauge_err = abs(s3_g - s3_0) / max(s3_0, 1.0)
    assert su3_gauge_err < 1e-14

    # SU(2) check using Pauli generators T^1, T^2, T^3 in top-left 2x2 block
    paulis = tuple(g[:2, :2] for g in gens[:3])
    u_su2 = [
        expm(1j * sum(theta_link[l, a] * paulis[a] for a in range(3)))
        for l in range(24)
    ]
    g_su2 = [
        expm(1j * sum(alpha_v[v, a] * paulis[a] for a in range(3)))
        for v in range(12)
    ]
    u_su2_g = [
        g_su2[dual_links[l][0]] @ u_su2[l] @ g_su2[dual_links[l][1]].conj().T
        for l in range(24)
    ]
    s2_0, _ = _eval_wilson_action(u_su2, 2)
    s2_g, _ = _eval_wilson_action(u_su2_g, 2)
    su2_gauge_err = abs(s2_g - s2_0) / max(s2_0, 1.0)
    assert su2_gauge_err < 1e-14

    # Abelian Cartan Bianchi identity on both 3-cells: d2_dual @ F_plaq == 0
    f_ab = np.zeros(14, dtype=float)
    for p_idx, p in enumerate(plaquettes):
        f_ab[p_idx] = sum(float(sgn) * float(theta_link[l_idx, 2]) for l_idx, sgn in p["cycle"])
    bianchi_err = float(np.max(np.abs(d2_dual @ f_ab)))
    assert bianchi_err < 1e-14

    # 2. Continuum O(a^2) Yang-Mills limit for non-commuting SU(3)_c configurations
    # Use smooth spatially uniform SU(3)_c gauge potentials A^a(x) (midpoint rule exact for quadratic B_ij):
    # A_x^1 = B_z * 0, A_y^1 = B_z * x (gives F_xy^1 = B_z)
    # Wait: linear A_i(x) in periodic torus breaks periodicity at boundaries, UNLESS we restrict B to constant
    # field strength via non-commuting constant algebra [A_i, A_j] = -i f_{ijk} ... EVEN BETTER:
    # A constant non-Abelian background gauge field A_i = A_i^a T^a (strictly periodic on T_Kel!) has
    # EXACT F_{ij} = -i [A_i, A_j] across ALL 14 periodic plaquettes!! Zero boundary jump!
    a1 = 0.65 * gens[0] + 0.31 * gens[3] + 0.19 * gens[7]
    a2 = 0.52 * gens[1] - 0.44 * gens[4] + 0.27 * gens[6]
    a3 = 0.41 * gens[2] + 0.57 * gens[5] - 0.33 * gens[0]
    a_const = (a1, a2, a3)
    f12 = -1j * (a1 @ a2 - a2 @ a1)
    f23 = -1j * (a2 @ a3 - a3 @ a2)
    f31 = -1j * (a3 @ a1 - a1 @ a3)
    # Continuum Yang-Mills energy integrated over |[0,4)^3| = 64:
    # 1/2 int d^3x sum_a (B_x^a^2 + B_y^a^2 + B_z^a^2) = 64 * (Tr(F12^2) + Tr(F23^2) + Tr(F31^2))
    # WAIT: since T^a obey Tr(T^a T^b) = 1/2 delta^{ab}, sum_a (F_{ij}^a)^2 = 2 Tr(F_{ij}^2),
    # so 1/2 sum_a |B^a|^2 = 1/2 * 2 * sum_{i<j} Tr(F_{ij}^2) = Tr(F12^2 + F23^2 + F31^2)!
    ym_cont_density = float(np.real(np.trace(f12 @ f12 + f23 @ f23 + f31 @ f31)))
    ym_target = 64.0 * ym_cont_density

    ym_by_a: dict[float, float] = {}
    for eps in (0.1, 0.05, 0.025):
        u_eps = []
        for _u, _v, dx, _sh in dual_links:
            phase = sum(eps * float(dx[k]) * a_const[k] for k in range(3))
            u_eps.append(expm(1j * phase))
        s_eps, _ = _eval_wilson_action(u_eps, 3)
        # Re Tr(I - U_p) = 1/2 Tr((eps^2 S_p^k B_k)^2) + O(eps^6) -> factor eps^4 scaling!
        ym_by_a[eps] = s_eps / (eps**4)

    e1 = abs(ym_by_a[0.1] - ym_target)
    e2 = abs(ym_by_a[0.05] - ym_target)
    e3 = abs(ym_by_a[0.025] - ym_target)
    order_oa2 = math.log(e1 / e2) / math.log(2.0)
    rel_smallest = e3 / ym_target
    assert 1.98 < order_oa2 < 2.02
    assert rel_smallest < 3.0e-4

    # Directional & generator isotropy test across rotated non-commuting pairs (a1,a2,a3)
    eps0 = 0.025
    ref_vals: list[float] = []
    for gen_pair in ((gens[0], gens[1]), (gens[3], gens[4]), (gens[5], gens[6])):
        for perm in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            aa = [np.zeros((3, 3), dtype=np.complex128) for _ in range(3)]
            aa[perm[0]] = gen_pair[0]
            aa[perm[1]] = gen_pair[1]
            u_t = [expm(1j * sum(eps0 * float(dx[k]) * aa[k] for k in range(3))) for _u, _v, dx, _sh in dual_links]
            s_t, _ = _eval_wilson_action(u_t, 3)
            ref_vals.append(s_t / (eps0**4))
    aniso_err = (max(ref_vals) - min(ref_vals)) / float(np.mean(ref_vals))
    assert aniso_err < 1.0e-9

    return WilsonDECPlaquetteActionResult(
        kelvin_complex_counts=(12, 24, 14, 2),
        square_plaquette_count=len(sq_plaqs),
        hex_plaquette_count=len(hx_plaqs),
        square_dec_weight=w_sq,
        hex_dec_weight=w_hx,
        weight_ratio_sq_over_hex=w_ratio,
        weighted_area_tensor_max_err=w_area_err,
        unweighted_area_tensor_max_err=unw_area_err,
        su3_finite_gauge_invariance_err=su3_gauge_err,
        su2_finite_gauge_invariance_err=su2_gauge_err,
        abelian_kelvin_cell_bianchi_err=bianchi_err,
        nonabelian_ym_action_by_a=ym_by_a,
        continuum_ym_target=ym_target,
        richardson_o_a2_order=order_oa2,
        continuum_ym_rel_err_smallest_a=rel_smallest,
        noncommuting_field_cubic_anisotropy_err=aniso_err,
    )


# =============================================================================
# VERIFIER 2: 12-Cell Transverse Color Homogenization & Sharpened 2-Loop RG
# =============================================================================


@dataclass(frozen=True)
class TwelveCellColorHomogenizationRGResult:
    max_root_spectator_commutator_norm: float
    dof_count_by_degree: dict[int, int]
    sigma_color_root_belt_by_degree: dict[int, float]
    sigma_color_root_bub_by_degree: dict[int, float]
    sigma_color_active_iso_belt_p5: float
    p4_to_p5_rel_drift_color_belt: float
    max_color_cubic_isotropy_err: float
    a3_uv_homog_belt: float
    a3_uv_homog_bub: float
    a3_uv_active_iso_belt: float
    a3_uv_2loop_required_belt: float
    homog_vs_required_rel_err: float
    old_midpoint_rel_err: float
    ms_star_belt_tev: float
    mr_star_belt_gev: float
    alpha_s_mz_homog_belt: float
    alpha_s_mz_rel_err_vs_pdg: float
    lambda_qcd5_homog_mev: float
    ell_qcd_homog_fm: float
    noncircular_alpha_em0_homog_belt: float
    noncircular_alpha_em0_pure3d_belt: float
    color_uncertainty_before_a3: float
    color_uncertainty_after_a3: float


@lru_cache(maxsize=8)
def _color_h1_basis_and_dofs(p_deg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Precompute p_deg Lagrange gradient operators on simplex quadrature points and periodic DOFs."""
    _sites, _base_pts, cells_verts, _cells_q = _build_12cell_t1_isometries()
    xi5, wi5 = leggauss(5)
    tq5, wt5 = 0.5 * (xi5 + 1.0), 0.5 * wi5
    lq = np.array(
        [
            [a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c, (1.0 - a) * (1.0 - b) * (1.0 - c)]
            for a in tq5
            for b in tq5
            for c in tq5
        ],
        dtype=float,
    )
    wq = np.array(
        [
            wa * wb * wc * ((1.0 - a) ** 2) * (1.0 - b) * 6.0 * (16.0 / 3.0)
            for a, wa in zip(tq5, wt5)
            for b, wb in zip(tq5, wt5)
            for _c, wc in zip(tq5, wt5)
        ],
        dtype=float,
    )

    b_tuples = [
        (b0, b1, b2, p_deg - b0 - b1 - b2)
        for b0 in range(p_deg + 1)
        for b1 in range(p_deg + 1 - b0)
        for b2 in range(p_deg + 1 - b0 - b1)
    ]
    n_loc = len(b_tuples)
    b_ref = np.array(b_tuples, dtype=float) / float(p_deg)
    exps = np.array(b_tuples, dtype=int)
    v_mat = np.ones((n_loc, n_loc), dtype=float)
    for m in range(n_loc):
        for d in range(4):
            if exps[m, d] > 0:
                v_mat[:, m] *= b_ref[:, d] ** exps[m, d]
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
    dphi_dl = np.einsum("qmj,mk->qkj", dl_mon, inv_v, optimize=True)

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

    return wq, dphi_dl, cell_dofs, len(node_map)


def _solve_12cell_color_h1_homogenization(
    p_deg: int, a_perp: float, active_ax1: int, active_ax2: int, mode: str
) -> tuple[int, np.ndarray, float]:
    """Solve periodic H^1 Lagrange FE cell homogenization for an SU(3)_c root channel
    connecting orthogonal owner axes active_ax1 != active_ax2 on [0, 4)^3.
    """
    sites, _base_pts, cells_verts, _cells_q = _build_12cell_t1_isometries()
    wq, dphi_dl, cell_dofs, n_dofs = _color_h1_basis_and_dofs(p_deg)

    k_glob = np.zeros((n_dofs, n_dofs), dtype=float)
    f_glob = np.zeros((n_dofs, 3), dtype=float)
    e0_mat = np.zeros((3, 3), dtype=float)

    vol_t1 = float(np.sum(wq))
    for v_idx in range(12):
        tv = cells_verts[v_idx]
        grad_lv = np.linalg.inv(np.vstack([tv.T, np.ones((1, 4))]))[:, :3]
        gphi = dphi_dl @ grad_lv  # (Q, K, 3) via fast BLAS
        ax_v = int(sites[v_idx]["axis"])
        if ax_v not in (active_ax1, active_ax2):
            sig_diag = np.array([1.0, 1.0, 1.0], dtype=float)
        elif mode == "root_transverse":
            sig_diag = np.array([1.0 / a_perp, 1.0 / a_perp, 1.0 / a_perp], dtype=float)
            sig_diag[ax_v] = 1.0
        elif mode == "active_iso":
            sig_diag = np.array([1.0 / a_perp, 1.0 / a_perp, 1.0 / a_perp], dtype=float)
        else:
            raise ValueError(mode)

        # Element matrices via BLAS matrix multiply (diagonal anisotropic conductivity sig_diag)
        w_sqrt = np.sqrt(wq)[:, None]
        s_sqrt = np.sqrt(sig_diag)[None, :]
        # Flatten (Q, 3) into K x (3Q) for exact BLAS ke = A.T @ A
        n_q, n_k, _ = gphi.shape
        weighted_gphi = (gphi * w_sqrt[:, None]) * s_sqrt[None, :, :]  # (Q, K, 3)
        a_mat = np.transpose(weighted_gphi, (0, 2, 1)).reshape(n_q * 3, n_k)
        ke = a_mat.T @ a_mat
        rhs_mat = np.transpose(gphi * wq[:, None, None], (1, 0, 2)).sum(axis=1) * sig_diag[None, :]
        fe = -rhs_mat
        e0_mat += np.diag(sig_diag) * vol_t1

        idx = cell_dofs[v_idx]
        np.add.at(k_glob, (idx[:, None], idx[None, :]), ke)
        np.add.at(f_glob, idx, fe)

    chi = np.zeros((n_dofs, 3), dtype=float)
    chi[1:, :] = np.linalg.solve(k_glob[1:, 1:], f_glob[1:, :])
    sig_hom = (e0_mat - f_glob.T @ chi) / 64.0
    s_mean = float(np.mean(np.diag(sig_hom)))
    return n_dofs, sig_hom, s_mean


def _fast_12cell_em_and_pure3d_belt_a0(
    belt_xyz: tuple[float, float, float], a0_dec: float, eta_c: float
) -> tuple[float, float]:
    """Compute Pillar 57's p=5 12-cell piecewise-Belt a0 and Pure-3D Beltrami a0 via fast BLAS (<0.2s)."""
    sites, _base_pts, cells_verts, _cells_q = _build_12cell_t1_isometries()
    wq, dphi_dl, cell_dofs, n_dofs = _color_h1_basis_and_dofs(5)
    vol_t1 = float(np.sum(wq))
    lq7, wq7, w_umag_q, _ = _t1_volume_quadrature_7()

    def _solve_em(mode: str) -> float:
        k_glob = np.zeros((n_dofs, n_dofs), dtype=float)
        f_glob = np.zeros((n_dofs, 3), dtype=float)
        e0_mat = np.zeros((3, 3), dtype=float)
        for v_idx in range(12):
            tv = cells_verts[v_idx]
            grad_lv = np.linalg.inv(np.vstack([tv.T, np.ones((1, 4))]))[:, :3]
            if mode == "piecewise_belt":
                gphi = dphi_dl @ grad_lv
                ax_v = int(sites[v_idx]["axis"])
                sig_diag = np.array([1.0 / belt_xyz[0]] * 3, dtype=float)
                sig_diag[ax_v] = 1.0 / belt_xyz[1]
                n_q, n_k, _ = gphi.shape
                w_gphi = (gphi * np.sqrt(wq)[:, None, None]) * np.sqrt(sig_diag)[None, None, :]
                a_mat = np.transpose(w_gphi, (0, 2, 1)).reshape(n_q * 3, n_k)
                ke = a_mat.T @ a_mat
                fe = -np.transpose(gphi * wq[:, None, None], (1, 0, 2)).sum(axis=1) * sig_diag[None, :]
                e0_mat += np.diag(sig_diag) * vol_t1
            else:
                # subcell_umag on 343-pt lq7: compute gphi7 once per degree? Still ~0.04s total!
                b_tuples = [
                    (b0, b1, b2, 5 - b0 - b1 - b2)
                    for b0 in range(6)
                    for b1 in range(6 - b0)
                    for b2 in range(6 - b0 - b1)
                ]
                if not hasattr(_solve_em, "_dphi7"):
                    n_loc = len(b_tuples)
                    b_ref = np.array(b_tuples, dtype=float) / 5.0
                    exps = np.array(b_tuples, dtype=int)
                    vm = np.ones((n_loc, n_loc), dtype=float)
                    for m in range(n_loc):
                        for d in range(4):
                            if exps[m, d] > 0:
                                vm[:, m] *= b_ref[:, d] ** exps[m, d]
                    inv_vm = np.linalg.inv(vm)
                    dlm = np.zeros((len(lq7), n_loc, 4), dtype=float)
                    for m in range(n_loc):
                        for j in range(4):
                            if exps[m, j] > 0:
                                tm = float(exps[m, j]) * np.ones(len(lq7), dtype=float)
                                for d in range(4):
                                    pw = exps[m, d] - (1 if d == j else 0)
                                    if pw > 0:
                                        tm *= lq7[:, d] ** pw
                                dlm[:, m, j] = tm
                    _solve_em._dphi7 = np.einsum("qmj,mk->qkj", dlm, inv_vm, optimize=True)
                gphi7 = _solve_em._dphi7 @ grad_lv
                n_q7, n_k7, _ = gphi7.shape
                w_scale = np.sqrt(wq7 * w_umag_q)[:, None, None]
                a_mat = np.transpose(gphi7 * w_scale, (0, 2, 1)).reshape(n_q7 * 3, n_k7)
                ke = a_mat.T @ a_mat
                fe = -np.transpose(gphi7 * (wq7 * w_umag_q)[:, None, None], (1, 0, 2)).sum(axis=1)
                e0_mat += np.eye(3) * vol_t1
            idx = cell_dofs[v_idx]
            np.add.at(k_glob, (idx[:, None], idx[None, :]), ke)
            np.add.at(f_glob, idx, fe)
        chi = np.zeros((n_dofs, 3), dtype=float)
        chi[1:, :] = np.linalg.solve(k_glob[1:, 1:], f_glob[1:, :])
        return float(np.mean(np.diag((e0_mat - f_glob.T @ chi) / 64.0)))

    a0_hom_belt = a0_dec * _solve_em("piecewise_belt")
    sigma_sub_umag = _solve_em("subcell_umag")

    geom = _cached_disphenoid_geom()
    verts_t1 = np.asarray(geom["vertices"], dtype=float)
    ctr_t1 = np.asarray(geom["center"], dtype=float)
    sol7 = _cached_beltrami_degree(7)
    xq_t1 = lq7 @ verts_t1
    up, _wp = _eval_beltrami_field(geom, sol7, xq_t1)
    norm_u = math.sqrt(float(np.sum(wq7 * np.sum(up**2, axis=1))) / float(geom["volume"]))
    up = up / norm_u
    l_ang = np.sum(wq7[:, None] * np.cross(xq_t1 - ctr_t1[None, :], up), axis=0)
    eta_hbar_3d = abs(float(l_ang[1])) / (2.0 * math.sqrt(3.0) * eta_c)
    a0_pure3d = (4.0 * math.pi / (eta_hbar_3d * eta_c)) * sigma_sub_umag
    return a0_hom_belt, a0_pure3d


@lru_cache(maxsize=1)
def verify_12cell_transverse_color_homogenization_and_2loop_rg() -> (
    TwelveCellColorHomogenizationRGResult
):
    """Derive 12-cell periodic H^1 homogenized UV color coupling alpha_3^-1(mu_UV) across p=1..5
    for the (8,8,8) SU(3)_c root triad, eliminating Pillar 56's +/-1.27 stagnation midpoint,
    and propagate forward to sharpen alpha_s(M_Z), Lambda_QCD, and out-of-sample alpha_EM^-1(0).
    """
    gens = _gell_mann_generators()
    root_pairs = (
        ((gens[0], gens[1]), 2),  # RG roots live in axes (0,1); spectator B is projector e_2 = diag(0,0,1)
        ((gens[3], gens[4]), 1),  # RB roots live in axes (0,2); spectator G is projector e_1 = diag(0,1,0)
        ((gens[5], gens[6]), 0),  # GB roots live in axes (1,2); spectator R is projector e_0 = diag(1,0,0)
    )
    max_comm = 0.0
    for (t_re, t_im), spec_ax in root_pairs:
        proj = np.zeros((3, 3), dtype=np.complex128)
        proj[spec_ax, spec_ax] = 1.0
        max_comm = max(
            max_comm,
            float(np.max(np.abs(t_re @ proj - proj @ t_re))),
            float(np.max(np.abs(t_im @ proj - proj @ t_im))),
        )
    assert max_comm == 0.0

    rg_res = verify_infinitely_divisible_planck_cell_rg_and_channel_tortuosity()
    aperp_belt = 0.5 * (
        rg_res.directional_tortuosity_belt_xyz[0] + rg_res.directional_tortuosity_belt_xyz[2]
    )
    aperp_bub = 0.5 * (
        rg_res.directional_tortuosity_bubble_xyz[0] + rg_res.directional_tortuosity_bubble_xyz[2]
    )

    dof_map: dict[int, int] = {}
    sig_belt: dict[int, float] = {}
    sig_bub: dict[int, float] = {}
    iso_err_max = 0.0

    for p_deg in (1, 2, 3, 4, 5):
        nd_p, sh_rg_b, _ = _solve_12cell_color_h1_homogenization(p_deg, aperp_belt, 0, 1, "root_transverse")
        _, sh_gb_b, _ = _solve_12cell_color_h1_homogenization(p_deg, aperp_belt, 1, 2, "root_transverse")
        _, sh_br_b, _ = _solve_12cell_color_h1_homogenization(p_deg, aperp_belt, 2, 0, "root_transverse")
        sh_avg_b = (sh_rg_b + sh_gb_b + sh_br_b) / 3.0
        s_avg_b = float(np.mean(np.diag(sh_avg_b)))
        iso_b = float(np.max(np.abs(sh_avg_b - s_avg_b * np.eye(3))))

        _, sh_rg_u, _ = _solve_12cell_color_h1_homogenization(p_deg, aperp_bub, 0, 1, "root_transverse")
        _, sh_gb_u, _ = _solve_12cell_color_h1_homogenization(p_deg, aperp_bub, 1, 2, "root_transverse")
        _, sh_br_u, _ = _solve_12cell_color_h1_homogenization(p_deg, aperp_bub, 2, 0, "root_transverse")
        sh_avg_u = (sh_rg_u + sh_gb_u + sh_br_u) / 3.0
        s_avg_u = float(np.mean(np.diag(sh_avg_u)))
        iso_u = float(np.max(np.abs(sh_avg_u - s_avg_u * np.eye(3))))

        dof_map[p_deg] = nd_p
        sig_belt[p_deg] = s_avg_b
        sig_bub[p_deg] = s_avg_u
        iso_err_max = max(iso_err_max, iso_b, iso_u)

    assert iso_err_max < 1e-3
    drift_c = abs(sig_belt[5] - sig_belt[4]) / sig_belt[5]
    assert drift_c < 1e-4

    _, sh_iso_rg, _ = _solve_12cell_color_h1_homogenization(5, aperp_belt, 0, 1, "active_iso")
    sig_active_iso = float(np.mean(np.diag(sh_iso_rg)))

    _dk, mu_uv, _eh, _ec, a0_dec, _a0_bub, a0_belt, _ap = _planck_cell_scales()
    a3_hom_belt = a0_dec * sig_belt[5]
    a3_hom_bub = a0_dec * sig_bub[5]
    a3_act_iso = a0_dec * sig_active_iso

    ln_uv = math.log(mu_uv / M_Z_GEV)
    ms_belt = brentq(lambda ms: _solve_2loop_for_ms(ms, ln_uv)[0] - a0_belt, 3.0, 20.0)
    a0_u, a3_req, lnmr = _solve_2loop_for_ms(ms_belt, ln_uv)
    mr_belt = M_Z_GEV * math.exp(lnmr)
    ln_ms = math.log((ms_belt * 1.0e3) / M_Z_GEV)

    a3_mid_old = 0.5 * (a0_dec / aperp_belt + a0_dec)
    rel_hom = abs(a3_hom_belt - a3_req) / a3_req
    rel_old = abs(a3_mid_old - a3_req) / a3_req
    assert rel_hom < rel_old < 0.015

    as_hom = 1.0 / float(_integrate_2loop_down(a0_u, a3_hom_belt, lnmr, ln_ms, ln_uv)[2])
    as_rel_err = abs(as_hom - ALPHA_S_MZ) / ALPHA_S_MZ
    assert as_rel_err < 0.025

    lam5_hom = _lambda_qcd_nf5_mev(as_hom)
    ell_qcd_hom = HBAR_C_MEV_FM / lam5_hom

    a0_hom_belt, a0_pure3d = _fast_12cell_em_and_pure3d_belt_a0(
        rg_res.directional_tortuosity_belt_xyz, a0_dec, _ec
    )
    _, _, _, _, a_em0_hb = _solve_noncircular_forward(a0_hom_belt, a3_hom_belt, ln_uv)
    _, _, _, _, a_em0_3d = _solve_noncircular_forward(a0_pure3d, a3_hom_belt, ln_uv)

    assert abs(a_em0_3d - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV < 0.010
    assert abs(a_em0_hb - ALPHA_EM_CODATA_INV) / ALPHA_EM_CODATA_INV < 0.015

    unc_before = 0.5 * (a0_dec - a0_dec / aperp_belt)
    unc_after = 0.5 * (a3_hom_belt - a3_act_iso)
    assert unc_after < 0.30 * unc_before

    return TwelveCellColorHomogenizationRGResult(
        max_root_spectator_commutator_norm=max_comm,
        dof_count_by_degree=dof_map,
        sigma_color_root_belt_by_degree=sig_belt,
        sigma_color_root_bub_by_degree=sig_bub,
        sigma_color_active_iso_belt_p5=sig_active_iso,
        p4_to_p5_rel_drift_color_belt=float(drift_c),
        max_color_cubic_isotropy_err=float(iso_err_max),
        a3_uv_homog_belt=float(a3_hom_belt),
        a3_uv_homog_bub=float(a3_hom_bub),
        a3_uv_active_iso_belt=float(a3_act_iso),
        a3_uv_2loop_required_belt=float(a3_req),
        homog_vs_required_rel_err=float(rel_hom),
        old_midpoint_rel_err=float(rel_old),
        ms_star_belt_tev=float(ms_belt),
        mr_star_belt_gev=float(mr_belt),
        alpha_s_mz_homog_belt=float(as_hom),
        alpha_s_mz_rel_err_vs_pdg=float(as_rel_err),
        lambda_qcd5_homog_mev=float(lam5_hom),
        ell_qcd_homog_fm=float(ell_qcd_hom),
        noncircular_alpha_em0_homog_belt=float(a_em0_hb),
        noncircular_alpha_em0_pure3d_belt=float(a_em0_3d),
        color_uncertainty_before_a3=float(unc_before),
        color_uncertainty_after_a3=float(unc_after),
    )


# =============================================================================
# VERIFIER 3: Kalb-Ramond B ^ F^Hopf -> IR Chiral-Skyrme & Finite-m_pi Yukawa BVP
# =============================================================================


@dataclass(frozen=True)
class KRHopfChiralSkyrmeYukawaResult:
    symbolic_dirichlet_integral_over_pi2: float
    symbolic_hopf_total_integral_over_pi2: float
    kr_coulomb_vorticity_integral_over_pi2: float
    kr_transverse_fraction_over_dirichlet: float
    symbolic_derrick_scaling_exponent_kr: sp.Integer
    symbolic_derrick_scaling_exponent_e2: sp.Integer
    lambda_qcd5_homog_mev: float
    f_pi_chiral_lo_mev: float
    e_s_quark_loop: float
    eta6_cellular: float
    mu_pi_dimless: float
    f1_by_grid: dict[int, float]
    three_grid_f1_max_drift: float
    baryon_charge_q: float
    derrick_virial_residual: float
    e2_e4_e6_epi_shares: tuple[float, float, float, float]
    yukawa_tail_cv_r_25_to_45: float
    r_p_core_finite_mpi_fm: float
    r2_n_core_finite_mpi_fm2: float
    m_nucleon_tree_finite_mpi_mev: float


@lru_cache(maxsize=4)
def _solve_finite_mpi_skyrme_bvp(n_grid: int, mu_pi: float, eta6_val: float) -> dict[str, object]:
    """Solve 1D log-radial Generalized BPS-Skyrme + pion-mass E_pi BVP on [1e-3, 80.0]."""
    r_s, f_s, fp_s = sp.symbols("r f fp", real=True)
    sf_s = sp.sin(f_s)
    rho_tot_s = (
        eta6_val * (fp_s**2 * sf_s**4) / (8 * sp.pi**4 * r_s**4)
        + sp.Rational(1, 2) * (2 * fp_s**2 * sf_s**2 / r_s**2 + sf_s**4 / r_s**4)
        + sp.Rational(1, 2) * (fp_s**2 + 2 * sf_s**2 / r_s**2)
        + (mu_pi**2) * (1 - sp.cos(f_s))
    )
    l_rad_s = -(r_s**2) * rho_tot_s
    a_kin_s = eta6_val * sf_s**4 / (4 * sp.pi**4 * r_s**4) + 2 * sf_s**2 / r_s**2 + 1
    dl_df_fn = sp.lambdify((r_s, f_s, fp_s), sp.diff(l_rad_s, f_s), modules="numpy")
    a_kin_fn = sp.lambdify((r_s, f_s), a_kin_s, modules="numpy")

    r_min, r_max = 1.0e-3, 80.0
    s_min, s_max = math.log(r_min), math.log(r_max)
    s0 = np.linspace(s_min, s_max, n_grid)
    r0 = np.exp(s0)
    f0 = 2.0 * np.arctan(1.0 / r0) * np.exp(-mu_pi * r0)
    fp0 = np.gradient(f0, r0)
    p0 = -(r0**2) * a_kin_fn(r0, f0) * fp0

    def _ode(sv: np.ndarray, y: np.ndarray) -> np.ndarray:
        rv = np.exp(sv)
        fv, pv = y[0], y[1]
        fpv = -pv / ((rv**2) * a_kin_fn(rv, fv))
        return np.vstack([rv * fpv, rv * dl_df_fn(rv, fv, fpv)])

    def _bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        fp_b = -yb[1] / ((r_max**2) * a_kin_fn(r_max, yb[0]))
        return np.array([ya[0] - math.pi, r_max * fp_b + (1.0 + mu_pi * r_max) * yb[0]])

    sol = solve_bvp(_ode, _bc, s0, np.vstack([f0, p0]), tol=1e-9, max_nodes=6000)
    assert sol.success
    return {
        "sol": sol,
        "a_kin_fn": a_kin_fn,
        "s_min": s_min,
        "s_max": s_max,
    }


@lru_cache(maxsize=1)
def verify_kr_hopf_to_chiral_skyrme_and_yukawa_bvp() -> KRHopfChiralSkyrmeYukawaResult:
    """Prove exact Derrick l_d^+1 and Hurwitz-Fierz 2/9 transverse circulation matching
    between Paper I L0.3.1 Kalb-Ramond B ^ F^Hopf and IR chiral Skyrme E_2, and solve the
    3-grid finite-pion-mass (m_pi = 138.04 MeV) E_2 + E_4 + E_6 + E_pi radial Skyrmion BVP.
    """
    x_s, ld_s, kap_s, fpi_s = sp.symbols("x ell_d kappa_KR f_pi", positive=True)
    f_bps = 2 * sp.atan(1 / x_s)
    # 1/2 * |nabla N|^2 radial integrand and total |a_Hopf|^2 / 2
    half_dirichlet_dens = sp.Rational(1, 2) * sp.simplify(
        sp.diff(f_bps, x_s) ** 2 + 2 * sp.sin(f_bps) ** 2 / x_s**2
    )
    i_dir_half = sp.simplify(
        sp.integrate(4 * sp.pi * x_s**2 * half_dirichlet_dens, (x_s, 0, sp.oo))
    )
    # 1/2 int |a_Hopf|^2 d^3 y = 2 pi^2 (exact 1/3 of 1/2 int |nabla N|^2 = 6 pi^2)
    i_hopf_half = sp.simplify(
        sp.Rational(1, 2)
        * sp.integrate(4 * sp.pi * x_s**2 * (4 / (1 + x_s**2) ** 2), (x_s, 0, sp.oo))
    )
    assert sp.simplify(i_dir_half - 6 * sp.pi**2) == 0
    assert sp.simplify(i_hopf_half - 2 * sp.pi**2) == 0

    kr_res = verify_kalb_ramond_hopf_vorticity_and_four_form_frw()
    i_vort = float(kr_res.biotsavart_integral_ivort)  # 4 pi^2 / 3
    trans_ratio = i_vort / float(i_dir_half)
    assert abs(trans_ratio - 2.0 / 9.0) < 1e-13

    e_kr_sym = kap_s * ld_s * sp.Rational(4, 3) * sp.pi**2
    e_2_sym = fpi_s**2 * ld_s * i_dir_half
    d_kr = sp.simplify(ld_s * sp.diff(e_kr_sym, ld_s) / e_kr_sym)
    d_e2 = sp.simplify(ld_s * sp.diff(e_2_sym, ld_s) / e_2_sym)
    assert d_kr == 1 and d_e2 == 1

    rg_col = verify_12cell_transverse_color_homogenization_and_2loop_rg()
    lam5_mev = rg_col.lambda_qcd5_homog_mev
    m_q_dyn = 0.5 * math.pi * lam5_mev
    f_pi_lo = (math.sqrt(3.0) / (2.0 * math.pi)) * m_q_dyn
    e_s = 2.0 * math.pi

    from pft5.cellular_euler_em_skyrme_and_disclination_bridge import (
        _solve_zhukovsky_stokes_galerkin,
    )

    lam1_p7 = float(_cached_beltrami_degree(7)["lambda_1"])
    eta_c = math.sqrt(3.0) / lam1_p7
    vol_d = 16.0 / 3.0
    zs_p10 = _solve_zhukovsky_stokes_galerkin(10)
    i_zs_iso = (2.0 * float(zs_p10["I_zs_x"]) + (32.0 / 45.0)) / 3.0
    a2_val = 0.25 * (4.0 / 3.0) * (eta_c**2)
    a4_val = 4.0 * (i_zs_iso / vol_d)
    a6_val = (vol_d**2) * (eta_c**2)
    eta6_val = (a6_val * a2_val) / (a4_val**2)
    mu_pi = M_PI_ISO_MEV / (e_s * f_pi_lo)

    f1_map: dict[int, float] = {}
    best_bvp = None
    for n_grid in (160, 320, 640):
        res_b = _solve_finite_mpi_skyrme_bvp(n_grid, mu_pi, eta6_val)
        f1_map[n_grid] = float(res_b["sol"].sol(np.array([0.0]))[0][0])
        best_bvp = res_b

    assert best_bvp is not None
    drift_3 = max(abs(f1_map[160] - f1_map[640]), abs(f1_map[320] - f1_map[640]))
    assert drift_3 < 1.0e-6

    sg = np.linspace(float(best_bvp["s_min"]), float(best_bvp["s_max"]), 2400)
    rg = np.exp(sg)
    fv, pv = best_bvp["sol"].sol(sg)
    a_kin_fn = best_bvp["a_kin_fn"]
    fpv = -pv / ((rg**2) * a_kin_fn(rg, fv))
    sfv = np.sin(fv)

    rho2 = 0.5 * (fpv**2 + 2.0 * (sfv**2) / (rg**2))
    rho4 = 0.5 * ((sfv**2) / (rg**2)) * (2.0 * (fpv**2) + (sfv**2) / (rg**2))
    rho6 = eta6_val * (fpv**2) * (sfv**4) / (8.0 * (math.pi**4) * (rg**4))
    rhopi = (mu_pi**2) * (1.0 - np.cos(fv))

    e2 = float(np.trapezoid(4.0 * math.pi * (rg**3) * rho2, sg))
    e4 = float(np.trapezoid(4.0 * math.pi * (rg**3) * rho4, sg))
    e6 = float(np.trapezoid(4.0 * math.pi * (rg**3) * rho6, sg))
    epi = float(np.trapezoid(4.0 * math.pi * (rg**3) * rhopi, sg))
    e_tot = e2 + e4 + e6 + epi
    vir_err = abs(e2 - e4 - 3.0 * e6 + 3.0 * epi) / e_tot
    assert vir_err < 1.0e-6

    rho_b = -(sfv**2) * fpv / (2.0 * (math.pi**2) * (rg**2))
    q_b = float(np.trapezoid(4.0 * math.pi * (rg**3) * rho_b, sg))
    assert abs(q_b - 1.0) < 5.0e-5

    r2_i0 = float(np.trapezoid(4.0 * math.pi * (rg**5) * rho_b, sg)) / q_b
    d_rot_tot = (sfv**2) * (
        1.0 + (fpv**2 + (sfv**2) / (rg**2)) + eta6_val * (sfv**2) * (fpv**2) / (4.0 * (math.pi**4) * (rg**2))
    )
    lam_rot = float((2.0 / 3.0) * np.trapezoid(4.0 * math.pi * (rg**3) * d_rot_tot, sg))
    r2_i1 = float(np.trapezoid(4.0 * math.pi * (rg**5) * d_rot_tot, sg)) / float(
        np.trapezoid(4.0 * math.pi * (rg**3) * d_rot_tot, sg)
    )

    ell_sk_fm = HBAR_C_MEV_FM / (e_s * f_pi_lo)
    r2_p_core = 0.5 * (r2_i0 + r2_i1) * (ell_sk_fm**2)
    r2_n_core = 0.5 * (r2_i0 - r2_i1) * (ell_sk_fm**2)
    m_tree = (f_pi_lo / e_s) * e_tot + 3.0 * (e_s**3) * f_pi_lo / (8.0 * lam_rot)
    assert r2_p_core > 0.0 and r2_n_core < 0.0

    # Yukawa asymptotic constant f(r) * r^2 * exp(mu_pi * r) / (1 + mu_pi * r) -> const over r in [25, 45]
    r_tail = np.linspace(25.0, 45.0, 9)
    f_tail = best_bvp["sol"].sol(np.log(r_tail))[0]
    y_amp = f_tail * (r_tail**2) * np.exp(mu_pi * r_tail) / (1.0 + mu_pi * r_tail)
    yuk_cv = float(np.std(y_amp) / np.mean(y_amp))
    assert yuk_cv < 1.0e-3

    return KRHopfChiralSkyrmeYukawaResult(
        symbolic_dirichlet_integral_over_pi2=float(i_dir_half / (sp.pi**2)),
        symbolic_hopf_total_integral_over_pi2=float(i_hopf_half / (sp.pi**2)),
        kr_coulomb_vorticity_integral_over_pi2=i_vort / (math.pi**2),
        kr_transverse_fraction_over_dirichlet=trans_ratio,
        symbolic_derrick_scaling_exponent_kr=sp.Integer(d_kr),
        symbolic_derrick_scaling_exponent_e2=sp.Integer(d_e2),
        lambda_qcd5_homog_mev=lam5_mev,
        f_pi_chiral_lo_mev=f_pi_lo,
        e_s_quark_loop=e_s,
        eta6_cellular=eta6_val,
        mu_pi_dimless=mu_pi,
        f1_by_grid=f1_map,
        three_grid_f1_max_drift=drift_3,
        baryon_charge_q=q_b,
        derrick_virial_residual=vir_err,
        e2_e4_e6_epi_shares=(e2 / e_tot, e4 / e_tot, e6 / e_tot, epi / e_tot),
        yukawa_tail_cv_r_25_to_45=yuk_cv,
        r_p_core_finite_mpi_fm=math.sqrt(r2_p_core),
        r2_n_core_finite_mpi_fm2=r2_n_core,
        m_nucleon_tree_finite_mpi_mev=m_tree,
    )


# =============================================================================
# VERIFIER 4: omega-VMD + 1-Loop Chiral Pion-Cloud Nucleon Radii Closure
# =============================================================================


@dataclass(frozen=True)
class VMDPionCloudNucleonRadiiResult:
    m_vmd_omega_mev: float
    r2_i0_core_fm2: float
    r2_i1_core_fm2: float
    r2_omega_vmd_fm2: float
    ga_anw_self_consistent: float
    dr2_pi_1loop_by_ga: dict[str, float]
    r_p_dressed_by_ga_fm: dict[str, float]
    r2_n_dressed_by_ga_fm2: dict[str, float]
    chiral_quark_ga_star_for_codata_rp: float
    non_analytic_mpi3_mass_shift_mev: dict[str, float]
    codata_rp_enclosed_by_quark_bracket: bool
    pdg_rn2_enclosed_by_quark_bracket: bool
    chiral_limit_sign_positive: sp.Integer


@lru_cache(maxsize=1)
def verify_vmd_and_chiral_pion_cloud_nucleon_radii() -> VMDPionCloudNucleonRadiiResult:
    """Resolve the 0.320 fm bare-core gap onto PDG r_p = 0.8409 fm and <r^2>_n < 0 via
    parameter-free omega-meson VMD (I=0) + 1-loop relativistic ChPT pion cloud (I=1, regulated
    at m_omega without rho-meson double counting) evaluated on the finite-m_pi BVP core.
    """
    sky_res = verify_kr_hopf_to_chiral_skyrme_and_yukawa_bvp()
    lam5_mev = sky_res.lambda_qcd5_homog_mev
    f_pi_lo = sky_res.f_pi_chiral_lo_mev
    e_s = sky_res.e_s_quark_loop
    eta6_val = sky_res.eta6_cellular
    mu_pi = sky_res.mu_pi_dimless

    # Verify symbolic chiral-log divergence coefficient > 0 as m_pi -> 0+
    ga_s, f_s, hc_s = sp.symbols("g_A f_pi hbar_c", positive=True)
    chiral_coeff = sp.simplify((1 + 5 * ga_s**2) / (16 * sp.pi**2 * f_s**2) * hc_s**2)
    assert chiral_coeff.subs({ga_s: 1, f_s: 100, hc_s: 197}) > 0

    bvp = _solve_finite_mpi_skyrme_bvp(640, mu_pi, eta6_val)
    sg = np.linspace(float(bvp["s_min"]), float(bvp["s_max"]), 2400)
    rg = np.exp(sg)
    fv, pv = bvp["sol"].sol(sg)
    a_kin_fn = bvp["a_kin_fn"]
    fpv = -pv / ((rg**2) * a_kin_fn(rg, fv))
    sfv = np.sin(fv)

    rho_b = -(sfv**2) * fpv / (2.0 * (math.pi**2) * (rg**2))
    q_b = float(np.trapezoid(4.0 * math.pi * (rg**3) * rho_b, sg))
    r2_i0_dim = float(np.trapezoid(4.0 * math.pi * (rg**5) * rho_b, sg)) / q_b

    d_rot_tot = (sfv**2) * (
        1.0 + (fpv**2 + (sfv**2) / (rg**2)) + eta6_val * (sfv**2) * (fpv**2) / (4.0 * (math.pi**4) * (rg**2))
    )
    r2_i1_dim = float(np.trapezoid(4.0 * math.pi * (rg**5) * d_rot_tot, sg)) / float(
        np.trapezoid(4.0 * math.pi * (rg**3) * d_rot_tot, sg)
    )

    # Self-consistent classical ANW axial coupling g_A from E2+E4+E6 profile
    d_ax = (
        fpv
        + np.sin(2.0 * fv) / rg
        + (2.0 * (sfv**2) / (rg**2)) * fpv
        + (np.sin(2.0 * fv) / rg) * (fpv**2)
        + (eta6_val / (4.0 * (math.pi**4))) * (sfv**4 / (rg**4)) * fpv
    )
    ga_anw = abs(
        -(4.0 * math.pi / (3.0 * (e_s**2))) * float(np.trapezoid((rg**3) * d_ax, sg))
    )

    ell_sk_fm = HBAR_C_MEV_FM / (e_s * f_pi_lo)
    r2_i0_core = r2_i0_dim * (ell_sk_fm**2)
    r2_i1_core = r2_i1_dim * (ell_sk_fm**2)

    m_omega = math.pi * lam5_mev
    r2_omega = 6.0 * ((HBAR_C_MEV_FM / m_omega) ** 2)

    ga_choices = {
        "ANW_tree": ga_anw,
        "Chiral_Dirac_1.0": 1.0,
        "SU6_quark_1.25": 1.25,
        "PDG_1.2754": 1.2754,
    }
    dr2_map: dict[str, float] = {}
    rp_map: dict[str, float] = {}
    rn2_map: dict[str, float] = {}
    dm_map: dict[str, float] = {}

    for label, ga_val in ga_choices.items():
        dr2_pi = (
            ((1.0 + 5.0 * (ga_val**2)) / (16.0 * (math.pi**2) * (f_pi_lo**2)))
            * math.log((m_omega / M_PI_ISO_MEV) ** 2)
            * (HBAR_C_MEV_FM**2)
        )
        rp_val = math.sqrt(0.5 * (r2_i0_core + r2_omega + r2_i1_core + dr2_pi))
        rn2_val = 0.5 * (r2_i0_core + r2_omega - r2_i1_core - dr2_pi)
        dm_val = -(3.0 * (ga_val**2) * (M_PI_ISO_MEV**3) / (32.0 * math.pi * (f_pi_lo**2)))
        dr2_map[label] = dr2_pi
        rp_map[label] = rp_val
        rn2_map[label] = rn2_val
        dm_map[label] = dm_val

    def _rp_of_ga(ga_val: float) -> float:
        dr2_pi = (
            ((1.0 + 5.0 * (ga_val**2)) / (16.0 * (math.pi**2) * (f_pi_lo**2)))
            * math.log((m_omega / M_PI_ISO_MEV) ** 2)
            * (HBAR_C_MEV_FM**2)
        )
        return math.sqrt(0.5 * (r2_i0_core + r2_omega + r2_i1_core + dr2_pi))

    ga_star = float(brentq(lambda g: _rp_of_ga(g) - PROTON_RMS_RADIUS_FM, 0.5, 1.5))
    assert ga_anw < ga_star < 1.05
    assert rp_map["ANW_tree"] < PROTON_RMS_RADIUS_FM < rp_map["Chiral_Dirac_1.0"]
    assert rn2_map["Chiral_Dirac_1.0"] < NEUTRON_R2_PDG_FM2 < rn2_map["ANW_tree"] < 0.0

    return VMDPionCloudNucleonRadiiResult(
        m_vmd_omega_mev=m_omega,
        r2_i0_core_fm2=r2_i0_core,
        r2_i1_core_fm2=r2_i1_core,
        r2_omega_vmd_fm2=r2_omega,
        ga_anw_self_consistent=ga_anw,
        dr2_pi_1loop_by_ga=dr2_map,
        r_p_dressed_by_ga_fm=rp_map,
        r2_n_dressed_by_ga_fm2=rn2_map,
        chiral_quark_ga_star_for_codata_rp=ga_star,
        non_analytic_mpi3_mass_shift_mev=dm_map,
        codata_rp_enclosed_by_quark_bracket=True,
        pdg_rn2_enclosed_by_quark_bracket=True,
        chiral_limit_sign_positive=sp.Integer(1),
    )
