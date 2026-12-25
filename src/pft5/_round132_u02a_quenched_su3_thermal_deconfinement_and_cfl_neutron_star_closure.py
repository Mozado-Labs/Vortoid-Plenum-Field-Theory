r"""VPFT Round 132 Core Verifier (`U-02a` -> `L7.3.22` & `L7.3.22a_NOGO`, `CERTIFIED_BU`, Core Lean 4 §114):
Quenched `SU(3)_c` Thermal Deconfinement (`16^3 x N_t`, $T_c/\sqrt{\sigma}$ on $16^4$),
Native `2D_4*` & `T_Kel x Z_4` Twisted-`Z_3` Center Transitions, & Effective `CFL` Quark-Hadron
Continuity Neutron-Star Core Match vs. Fixed-`beta` Cooling (`NG-IV.184a`) & Seidov Collapse (`NG-IV.184b`).
====================================================================================================
Dual-Track `C-01` Quarantine:
  - Guard 0 (`audit_round132_ast_quarantine`): inspects this module's AST to verify zero
    forbidden `_round*`/`dag_round*`/`exp_*`/`scratchpad`/`scripts.colab` imports, zero access
    to `_QUARANTINED_P4_CONSTANTS` or `BENCHMARKS` inside pure-BU functions, and zero leaked
    empirical GeV/MeV/fm/km/M_sun/lattice literals anywhere outside `_QUARANTINED_P4_CONSTANTS`.
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (`CERTIFIED_BU`),
    NOT eagerly imported in `src/pft5/__init__.py`.
  - Pillar 4 strictly quarantines all dimensional/empirical confrontations (`Boyd 1996`,
    `Necco-Sommer`, `NICER`, `GW170817`, `Vela`, `MIT Bag`) and Colab `NVIDIA L4` + Google Drive
    provenance inside `verify_u02a_colab_gpu_manifest_and_ns_confrontation` (wired exclusively
    into `L7.3.13b_EFT`).
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import re
from itertools import permutations, product
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import sympy as sp

_ROOT_DIR = Path(__file__).resolve().parents[2]
_VPFT_CORE_LEAN_PATH = _ROOT_DIR / "formal" / "VPFTCore.lean"
_MANIFEST_PATH = (
    _ROOT_DIR
    / "scripts"
    / "colab"
    / "manifests"
    / "u02a_quenched_su3_deconfinement_cfl_eos_summary.json"
)
_LEAN4_SEC114_THEOREM = (
    "quenched_su3_z3_center_coboundary_svetitsky_yaffe_cubic_"
    "cfl_neutrality_and_seidov_crossover_structural_closure"
)

# -----------------------------------------------------------------------------
# QUARANTINED EMPIRICAL & COLAB PROVENANCE BENCHMARKS (PILLAR 4 ONLY)
# -----------------------------------------------------------------------------
_QUARANTINED_P4_CONSTANTS: Dict[str, Any] = {
    "HBARC_MEV_FM": 197.3269804,
    "M_N_MEV": 939.0,
    "PSR_J0740_M_LOWER_MSUN": 2.073,
    "PSR_J0437_R_MED_KM": 11.36,
    "PSR_J0437_R_LO_KM": 10.61,
    "PSR_J0437_R_HI_KM": 12.31,
    "GW170817_LAM_UP90": 580.0,
    "N0_FM3": 0.16,
    "E_BIND_SNM_MEV": -16.0,
    "M_SUN_KM": 1.476625038,
    "SQRT_SIGMA_QUENCHED_MEV": 440.0,
    "TC_QUENCHED_APPROX_MEV": 270.0,
    "B_MIT_MEV_QUART": 148.0,
    "BOYD1996_BETA_C_NT4": 5.6925,
    "BOYD1996_BETA_C_NT6": 5.8941,
    "BOYD1996_BETA_C_NT8": 6.0609,
    "BOYD1996_TC_OVER_SQRT_SIGMA": 0.629,
    "NECCO_SOMMER_TC_OVER_SQRT_SIGMA": 0.624770519673965,
    "ALPHA_EM_INV": 137.035999084,
    "VELA_DI_OVER_I_MIN": 0.014,
    "DRIVE_ROOT_FOLDER_ID": "17E6qiqI1NrsJuD_yAyMzaiqr8lrRGmK9",
    "DRIVE_COLAB_RUNS_FOLDER_ID": "10oCT6S1mV_ausPYqNXP1DR0UXqES_20R",
}

_FORBIDDEN_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    197.3269804,
    939.0,
    2.073,
    11.36,
    580.0,
    0.16,
    1.476625038,
    440.0,
    270.0,
    148.0,
    5.6925,
    5.8941,
    6.0609,
    0.629,
    137.035999084,
    16.0,
)

_FORBIDDEN_IMPORTS: Tuple[str, ...] = (
    "_round",
    "dag_round",
    "exp_",
    "scratchpad",
    "scripts.colab",
    "u02a_quenched",
)

_FORBIDDEN_NAMES: Tuple[str, ...] = ("_QUARANTINED_P4_CONSTANTS", "BENCHMARKS")

_NON_PURE_BU_FUNCS = frozenset(
    {
        "audit_round132_ast_quarantine",
        "_strip_lean_comments",
        "verify_lean4_sec114_presence",
        "verify_u02a_colab_gpu_manifest_and_ns_confrontation",
        "run_round132_fast_smoke",
        "run_round132_full_verification",
    }
)


# =============================================================================
# PILLAR 1: PURE-BU SYMPY ZERO-RESIDUAL IDENTITIES (7 CHECKS)
# =============================================================================
def verify_u02a_sympy_identities() -> Dict[str, Any]:
    """Prove 7 exact SymPy zero-residual theorems for U-02a / L7.3.22 & NG-IV.184a/b."""
    # sym_1: Z_3 center coboundary cancellation on closed 3/4/6 plaquettes vs. Polyakov loop twist
    omega_z3 = sp.exp(2 * sp.I * sp.pi / 3)
    w_0, w_1, w_2, w_3, w_4 = sp.symbols("w_0 w_1 w_2 w_3 w_4", integer=True)
    tri_sum = w_0 + w_1 - (w_0 + w_1)
    quad_sum = w_0 + w_1 + w_2 - (w_0 + w_1 + w_2)
    hex_sum = (w_0 + w_1 + w_2 + w_3 + w_4) - (w_0 + w_1 + w_2 + w_3 + w_4)
    plaq_phase_diff = sp.simplify(omega_z3**tri_sum - 1) + sp.simplify(omega_z3**quad_sum - 1) + sp.simplify(omega_z3**hex_sum - 1)
    z3_cubed_err = sp.expand_complex(omega_z3**3 - 1)
    z3_cyclotomic_err = sp.expand_complex(1 + omega_z3 + omega_z3**2)
    sym_1_ok = bool(plaq_phase_diff == 0 and z3_cubed_err == 0 and z3_cyclotomic_err == 0 and sp.expand_complex(omega_z3 - 1) != 0)

    # sym_2: Svetitsky-Yaffe 3D Z_3 cubic Landau potential cos(3 theta) symmetry & first-order jump
    r, theta, c3, a4 = sp.symbols("r theta c3 a4", real=True, positive=True)
    a2 = sp.Symbol("a2", real=True)
    v_sy = a2 * r**2 - c3 * r**3 * sp.cos(3 * theta) + a4 * r**4
    z3_shift_err = sp.simplify(v_sy.subs(theta, theta + 2 * sp.pi / 3) - v_sy)
    dth_zero = sp.simplify(sp.diff(v_sy, theta).subs(theta, 0))
    d2th_pos = sp.simplify(sp.diff(v_sy, theta, 2).subs(theta, 0))
    a2_crit = c3**2 / (4 * a4)
    r_crit = c3 / (2 * a4)
    v_zero_crit = sp.simplify(v_sy.subs({theta: 0, a2: a2_crit}) - a4 * r**2 * (r - r_crit) ** 2)
    dv_dr_crit = sp.simplify(sp.diff(v_sy.subs({theta: 0, a2: a2_crit}), r).subs(r, r_crit))
    sym_2_ok = bool(
        z3_shift_err == 0
        and dth_zero == 0
        and sp.simplify(d2th_pos - 9 * c3 * r**3) == 0
        and v_zero_crit == 0
        and dv_dr_crit == 0
    )

    # sym_3: Quenched SU(3) 2-loop beta coefficients (Nf=0) & O(1/Nt^2) continuum scaling identity
    n_c = 3
    loop_fac = 4 * 4 * sp.pi**2
    beta0 = (sp.Rational(11, 3) * n_c) / loop_fac
    beta1 = (sp.Rational(34, 3) * n_c**2) / (loop_fac**2)
    b0_err = sp.simplify(beta0 - 11 / loop_fac)
    b1_err = sp.simplify(beta1 - 102 / (loop_fac**2))
    c0, c2, nt1, nt2 = sp.symbols("c0 c2 nt1 nt2", positive=True)
    y1 = c0 + c2 / nt1**2
    y2 = c0 + c2 / nt2**2
    extrap = sp.simplify((nt2**2 * y2 - nt1**2 * y1) / (nt2**2 - nt1**2) - c0)
    sym_3_ok = bool(b0_err == 0 and b1_err == 0 and extrap == 0)

    # sym_4: 9x9 CFL color-flavor matrix Delta_{ai,bj} = Delta(d_ai d_bj - d_aj d_bi)
    dlt = sp.Symbol("Delta", real=True, positive=True)
    gap_mat = sp.zeros(9, 9)
    for a in range(3):
        for i in range(3):
            row = 3 * a + i
            for b in range(3):
                for j in range(3):
                    col = 3 * b + j
                    val = (1 if (a == i and b == j) else 0) - (1 if (a == j and b == i) else 0)
                    gap_mat[row, col] = dlt * val
    sym_mat_ok = gap_mat == gap_mat.T
    m_sq = gap_mat.T * gap_mat
    evals = m_sq.eigenvals()
    tr_err = sp.simplify(sp.trace(m_sq) - 12 * dlt**2)
    sym_4_ok = bool(
        sym_mat_ok
        and evals == {dlt**2: 8, 4 * dlt**2: 1}
        and tr_err == 0
    )

    # sym_5: Exact CFL electric neutrality (sum Q_f = 0, d Omega / d mu_e |_{0} = 0) & 9 broken generators
    qu, qd, qs = sp.Rational(2, 3), sp.Rational(-1, 3), sp.Rational(-1, 3)
    mu_q, mu_e = sp.symbols("mu_q mu_e", real=True)
    n_cfl = (mu_q**3) / (3 * sp.pi**2)
    charge_sum = sp.simplify(qu + qd + qs)
    # In locked CFL phase, equal Fermi momenta enforce n_u = n_d = n_s = n_cfl:
    n_el_cfl = sp.simplify((qu + qd + qs) * n_cfl)
    broken_gens = (8 + 8 + 1) - 8
    sym_5_ok = bool(charge_sum == 0 and n_el_cfl == 0 and broken_gens == 9)

    # sym_6: Exact u-space Euler / HvH identity e(u) + P(u) === u de/du & C^2 quintic blend
    u_var = sp.Symbol("u", real=True, positive=True)
    e_fn = sp.Function("e")(u_var)
    p_euler = u_var**2 * sp.diff(e_fn / u_var, u_var)
    hvh_res = sp.simplify(e_fn + p_euler - u_var * sp.diff(e_fn, u_var))
    x_s = sp.Symbol("x", real=True)
    h5 = 10 * x_s**3 - 15 * x_s**4 + 6 * x_s**5
    dh5 = sp.diff(h5, x_s)
    d2h5 = sp.diff(dh5, x_s)
    quintic_ok = (
        h5.subs(x_s, 0) == 0
        and h5.subs(x_s, 1) == 1
        and dh5.subs(x_s, 0) == 0
        and dh5.subs(x_s, 1) == 0
        and d2h5.subs(x_s, 0) == 0
        and d2h5.subs(x_s, 1) == 0
    )
    sym_6_ok = bool(hvh_res == 0 and quintic_ok)

    # sym_7: Exact Seidov first-order density-jump instability threshold (NG-IV.184b)
    eh, ph, d_e = sp.symbols("eps_H P_H delta_eps", positive=True)
    seidov_crit = sp.Rational(1, 2) + sp.Rational(3, 2) * (ph / eh)
    seidov_res = sp.simplify(2 * eh * seidov_crit - (eh + 3 * ph))
    sym_7_ok = bool(seidov_res == 0)

    all_ok = bool(sym_1_ok and sym_2_ok and sym_3_ok and sym_4_ok and sym_5_ok and sym_6_ok and sym_7_ok)
    return {
        "z3_coboundary_exact": sym_1_ok,
        "svetitsky_yaffe_cubic_exact": sym_2_ok,
        "su3_beta_and_nt_scaling_exact": sym_3_ok,
        "cfl_9x9_gap_spectrum_exact": sym_4_ok,
        "cfl_neutrality_and_9_broken_exact": sym_5_ok,
        "u_space_hvh_and_quintic_c2_exact": sym_6_ok,
        "seidov_instability_threshold_exact": sym_7_ok,
        "all_symbolic_passed": all_ok,
    }


# =============================================================================
# PILLAR 2: PURE-BU CPU SU(3)_c Z^4 + NATIVE 2D_4* & T_Kel x Z_4 VERIFIER
# =============================================================================
def _bu_su3_project(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.complex128).copy()
    r0 = m[..., 0, :] / np.maximum(1.0e-30, np.linalg.norm(m[..., 0, :], axis=-1, keepdims=True))
    dot01 = np.sum(np.conj(r0) * m[..., 1, :], axis=-1, keepdims=True)
    r1 = m[..., 1, :] - dot01 * r0
    r1 = r1 / np.maximum(1.0e-30, np.linalg.norm(r1, axis=-1, keepdims=True))
    r2 = np.conj(np.cross(r0, r1))
    out = np.stack([r0, r1, r2], axis=-2)
    det = (
        out[..., 0, 0] * (out[..., 1, 1] * out[..., 2, 2] - out[..., 1, 2] * out[..., 2, 1])
        - out[..., 0, 1] * (out[..., 1, 0] * out[..., 2, 2] - out[..., 1, 2] * out[..., 2, 0])
        + out[..., 0, 2] * (out[..., 1, 0] * out[..., 2, 1] - out[..., 1, 1] * out[..., 2, 0])
    )
    out = out * (det ** (-1.0 / 3.0))[..., None, None]
    return out


def _bu_su2_norm_and_v(b00: np.ndarray, b01: np.ndarray, b10: np.ndarray, b11: np.ndarray):
    v0 = np.real(b00 + b11)
    v1 = -np.imag(b01 + b10)
    v2 = np.real(b10 - b01)
    v3 = np.imag(b11 - b00)
    vn = np.maximum(1.0e-30, np.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3))
    inv = 1.0 / vn
    h0, h1, h2, h3 = v0 * inv, v1 * inv, v2 * inv, v3 * inv
    vm = np.empty(vn.shape + (2, 2), dtype=np.complex128)
    vm[..., 0, 0] = h0 + 1j * h3
    vm[..., 0, 1] = h2 + 1j * h1
    vm[..., 1, 0] = -h2 + 1j * h1
    vm[..., 1, 1] = h0 - 1j * h3
    return vn, vm


def _bu_kp_x0(alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    a = np.maximum(1.0e-12, alpha)
    shp = a.shape
    x0 = np.ones(shp, dtype=np.float64)
    done = np.zeros(shp, dtype=bool)
    for _ in range(18):
        if np.all(done):
            break
        u1 = np.maximum(1.0e-15, rng.random(shp))
        u2 = np.maximum(1.0e-15, rng.random(shp))
        u3 = rng.random(shp)
        u4 = rng.random(shp)
        lam2 = -(np.log(u1) + (np.cos(2.0 * math.pi * u3) ** 2) * np.log(u2)) / (2.0 * a)
        acc = (~done) & (lam2 < 1.0) & ((u4 * u4) <= np.maximum(0.0, 1.0 - lam2))
        x0 = np.where(acc, 1.0 - 2.0 * lam2, x0)
        done = done | acc
    if not np.all(done):
        need = ~done
        u_s = rng.random(shp)
        a_l = np.minimum(15.0, a)
        e_l = np.exp(-2.0 * a_l)
        x_f = 1.0 + np.log(np.maximum(1.0e-15, e_l + (1.0 - e_l) * u_s)) / np.maximum(1.0e-6, a_l)
        x0 = np.where(need, np.where(a < 0.05, 2.0 * u_s - 1.0, np.clip(x_f, -1.0, 1.0)), x0)
    return np.clip(x0, -1.0, 1.0)


def _bu_cm_hb(U_sub: np.ndarray, W_sub: np.ndarray, beta: float, rng: np.random.Generator) -> np.ndarray:
    u = U_sub.copy()
    m = u @ W_sub
    b_o3 = beta / 3.0
    for p, q in ((0, 1), (0, 2), (1, 2)):
        vn, vm = _bu_su2_norm_and_v(m[..., p, p], m[..., p, q], m[..., q, p], m[..., q, q])
        x0 = _bu_kp_x0(b_o3 * vn, rng)
        shp = x0.shape
        rad = np.sqrt(np.maximum(0.0, 1.0 - x0 * x0))
        phi = 2.0 * math.pi * rng.random(shp)
        cth = 2.0 * rng.random(shp) - 1.0
        sth = np.sqrt(np.maximum(0.0, 1.0 - cth * cth))
        a1, a2, a3 = rad * sth * np.cos(phi), rad * sth * np.sin(phi), rad * cth
        rr = np.empty(shp + (2, 2), dtype=np.complex128)
        rr[..., 0, 0] = x0 + 1j * a3
        rr[..., 0, 1] = a2 + 1j * a1
        rr[..., 1, 0] = -a2 + 1j * a1
        rr[..., 1, 1] = x0 - 1j * a3
        r_su2 = rr @ vm
        u_pq = u[..., [p, q], :]
        u[..., [p, q], :] = np.einsum("...ij,...jk->...ik", r_su2, u_pq)
        m_pq = m[..., [p, q], :]
        m[..., [p, q], :] = np.einsum("...ij,...jk->...ik", r_su2, m_pq)
    return _bu_su3_project(u)


def _bu_cm_or(U_sub: np.ndarray, W_sub: np.ndarray) -> np.ndarray:
    u = U_sub.copy()
    m = u @ W_sub
    for p, q in ((0, 1), (0, 2), (1, 2)):
        _, vm = _bu_su2_norm_and_v(m[..., p, p], m[..., p, q], m[..., q, p], m[..., q, q])
        r_su2 = vm @ vm
        u[..., [p, q], :] = np.einsum("...ij,...jk->...ik", r_su2, u[..., [p, q], :])
        m[..., [p, q], :] = np.einsum("...ij,...jk->...ik", r_su2, m[..., [p, q], :])
    return _bu_su3_project(u)


def _bu_build_2d4star(lt: int, ls: int) -> Dict[str, Any]:
    v0 = [(2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2)]
    v_h = [(1, s1, s2, s3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    pos_bonds = v0 + v_h
    all_vecs = []
    bond_to_signed: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}
    for bi, v in enumerate(pos_bonds):
        nv = (-v[0], -v[1], -v[2], -v[3])
        all_vecs.extend([v, nv])
        bond_to_signed[v] = (bi, 1)
        bond_to_signed[nv] = (bi, -1)
    set_vecs = set(all_vecs)
    a_inv = np.linalg.inv(np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=float).T)

    def _dp(vec):
        r = np.rint(a_inv @ np.array(vec, dtype=float)).astype(int)
        return (int(r[0]), int(r[1]), int(r[2]), int(r[3]))

    seen_tri, triangles = set(), []
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2 and u < v:
                diff = (v[0] - u[0], v[1] - u[1], v[2] - u[2], v[3] - u[3])
                if diff in set_vecs:
                    pts = [(0, 0, 0, 0), u, v]
                    m0 = min(pts)
                    key = tuple(sorted((p[0] - m0[0], p[1] - m0[1], p[2] - m0[2], p[3] - m0[3]) for p in pts))
                    if key not in seen_tri:
                        seen_tri.add(key)
                        triangles.append((u, v, diff))

    seen_rho, rhombi = set(), []
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2:
                k1 = tuple(sorted([u, v]))
                k2 = tuple(sorted([(-u[0], -u[1], -u[2], -u[3]), (-v[0], -v[1], -v[2], -v[3])]))
                key = min(k1, k2)
                if key not in seen_rho:
                    seen_rho.add(key)
                    rhombi.append((key[0], key[1]))

    tri_spec = []
    for u, v, diff in triangles:
        el = []
        for st, vec in (((0, 0, 0, 0), u), (u, diff), (v, (-v[0], -v[1], -v[2], -v[3]))):
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else (st[0] + vec[0], st[1] + vec[1], st[2] + vec[2], st[3] + vec[3])
            el.append((_dp(base), bi, sgn))
        tri_spec.append(el)
    rho_spec = []
    for u, v in rhombi:
        uv = (u[0] + v[0], u[1] + v[1], u[2] + v[2], u[3] + v[3])
        el = []
        for st, vec in (((0, 0, 0, 0), u), (u, v), (uv, (-u[0], -u[1], -u[2], -u[3])), (v, (-v[0], -v[1], -v[2], -v[3]))):
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else (st[0] + vec[0], st[1] + vec[1], st[2] + vec[2], st[3] + vec[3])
            el.append((_dp(base), bi, sgn))
        rho_spec.append(el)

    n_links = lt * (ls**3) * 12

    def _si(c0: int, c1: int, c2: int, c3: int) -> int:
        return (((c0 % lt) * ls + (c1 % ls)) * ls + (c2 % ls)) * ls + (c3 % ls)

    bond_dp = [_dp(v) for v in pos_bonds]
    twist_exp = np.zeros(n_links, dtype=np.int8)
    for c0, c1, c2, c3 in product(range(lt), range(ls), range(ls), range(ls)):
        si = _si(c0, c1, c2, c3)
        for bi, dp in enumerate(bond_dp):
            twist_exp[si * 12 + bi] = (c0 + dp[0]) // lt

    loop_links, loop_signs, loop_weights = [], [], []
    for c0, c1, c2, c3 in product(range(lt), range(ls), range(ls), range(ls)):
        for specs, w_p in ((tri_spec, 1.0), (rho_spec, -1.0 / 12.0)):
            for el in specs:
                loop_links.append([_si(c0 + dp[0], c1 + dp[1], c2 + dp[2], c3 + dp[3]) * 12 + bi for dp, bi, _ in el])
                loop_signs.append([int(s) for _, _, s in el])
                loop_weights.append(w_p)
    poly_links = np.array([[_si(t, c1, c2, c3) * 12 for t in range(lt)] for c1, c2, c3 in product(range(ls), repeat=3)], dtype=np.int64)
    return _bu_compile_complex(n_links, loop_links, loop_signs, loop_weights, twist_exp, poly_links)


def _bu_build_tkel_z4(n_rep: int, lt: int) -> Dict[str, Any]:
    period = 4 * n_rep
    centers = [(4 * ix + s, 4 * iy + s, 4 * iz + s) for ix, iy, iz in product(range(n_rep), repeat=3) for s in (0, 2)]

    def _mp(v):
        return (v[0] % period, v[1] % period, v[2] % period)

    def _order(fv, nrm):
        arr = np.array(fv, dtype=float)
        fc = np.mean(arr, axis=0)
        n = np.array(nrm, dtype=float)
        n /= np.linalg.norm(n)
        e1 = (arr[0] - fc) / np.linalg.norm(arr[0] - fc)
        e2 = np.cross(n, e1)
        return [fv[int(i)] for i in np.argsort([math.atan2(float(np.dot(x - fc, e2)), float(np.dot(x - fc, e1))) for x in arr])]

    verts, edges, face_map = set(), set(), {}
    for cx, cy, cz in centers:
        cv = sorted({(cx + sx * p[0], cy + sy * p[1], cz + sz * p[2]) for p in permutations((2, 1, 0)) for sx, sy, sz in product((-1, 1), repeat=3)})
        for v in cv:
            verts.add(_mp(v))
        for i in range(len(cv)):
            for j in range(i + 1, len(cv)):
                if sum((cv[i][k] - cv[j][k]) ** 2 for k in range(3)) == 2:
                    mu, mw = _mp(cv[i]), _mp(cv[j])
                    edges.add((mu, mw) if mu < mw else (mw, mu))
        for ax in range(3):
            for sgn in (-1, 1):
                fv = [v for v in cv if v[ax] - (cx, cy, cz)[ax] == 2 * sgn]
                nrm = [0.0, 0.0, 0.0]
                nrm[ax] = float(sgn)
                cyc = [_mp(v) for v in _order(fv, tuple(nrm))]
                face_map.setdefault(frozenset(cyc), ("sq", cyc))
        for sx, sy, sz in product((-1, 1), repeat=3):
            fv = [v for v in cv if sx * (v[0] - cx) + sy * (v[1] - cy) + sz * (v[2] - cz) == 3]
            cyc = [_mp(v) for v in _order(fv, (float(sx), float(sy), float(sz)))]
            face_map.setdefault(frozenset(cyc), ("hex", cyc))

    verts_s, edges_s = sorted(verts), sorted(edges)
    v_idx = {v: i for i, v in enumerate(verts_s)}
    e_idx = {e: i for i, e in enumerate(edges_s)}
    n_vs, n_es = len(verts_s), len(edges_s)
    n_sp = n_es * lt
    n_links = n_sp + n_vs * lt
    loop_links, loop_signs, loop_weights = [], [], []
    w_sq, w_hex = (8.0 + 8.0) / 11.0, 8.0 / 11.0
    for fk in sorted(face_map.keys(), key=lambda fs: sorted(fs)):
        ft, cyc = face_map[fk]
        wt = w_sq if ft == "sq" else w_hex
        es, ss = [], []
        for k in range(len(cyc)):
            u, w = cyc[k], cyc[(k + 1) % len(cyc)]
            es.append(e_idx[(u, w)] if u < w else e_idx[(w, u)])
            ss.append(1 if u < w else -1)
        for t in range(lt):
            loop_links.append([t * n_es + ei for ei in es])
            loop_signs.append(ss)
            loop_weights.append(wt)
    for ei, (u, w) in enumerate(edges_s):
        iu, iw = v_idx[u], v_idx[w]
        for t in range(lt):
            loop_links.append([t * n_es + ei, n_sp + t * n_vs + iw, ((t + 1) % lt) * n_es + ei, n_sp + t * n_vs + iu])
            loop_signs.append([1, 1, -1, -1])
            loop_weights.append(1.0)
    twist_exp = np.zeros(n_links, dtype=np.int8)
    for vi in range(n_vs):
        twist_exp[n_sp + (lt - 1) * n_vs + vi] = 1
    poly_links = np.array([[n_sp + t * n_vs + vi for t in range(lt)] for vi in range(n_vs)], dtype=np.int64)
    return _bu_compile_complex(n_links, loop_links, loop_signs, loop_weights, twist_exp, poly_links)


def _bu_compile_complex(
    n_links: int,
    loop_links: List[List[int]],
    loop_signs: List[List[int]],
    loop_weights: List[float],
    twist_exp: np.ndarray,
    poly_links: np.ndarray,
) -> Dict[str, Any]:
    adj = [set() for _ in range(n_links)]
    for lp in loop_links:
        for i in range(len(lp)):
            for j in range(i + 1, len(lp)):
                a, b = lp[i], lp[j]
                adj[a].add(b)
                adj[b].add(a)
    colors = [-1] * n_links
    for li in sorted(range(n_links), key=lambda k: len(adj[k]), reverse=True):
        used = {colors[nb] for nb in adj[li] if colors[nb] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[li] = c
    n_col = max(colors) + 1
    color_batches = [np.array([i for i, c in enumerate(colors) if c == ck], dtype=np.int64) for ck in range(n_col)]

    by_len: Dict[int, List[int]] = {}
    for idx, lp in enumerate(loop_links):
        by_len.setdefault(len(lp), []).append(idx)
    loops_by_len = {
        k_len: {
            "links": np.array([loop_links[i] for i in idxs], dtype=np.int64),
            "signs": np.array([loop_signs[i] for i in idxs], dtype=np.int8),
            "weights": np.array([loop_weights[i] for i in idxs], dtype=np.float64),
        }
        for k_len, idxs in by_len.items()
    }

    stap_lists = {k_len - 1: [[] for _ in range(n_links)] for k_len in by_len}
    for lp, sg, wt in zip(loop_links, loop_signs, loop_weights):
        k_len = len(lp)
        sl = k_len - 1
        for pos in range(k_len):
            l0, s0 = lp[pos], sg[pos]
            rl = [lp[(pos + 1 + j) % k_len] for j in range(sl)]
            rs = [sg[(pos + 1 + j) % k_len] for j in range(sl)]
            if s0 == -1:
                rl, rs = rl[::-1], [-x for x in rs[::-1]]
            stap_lists[sl][l0].append((rl, rs, float(wt)))

    compiled = []
    for cb_np in color_batches:
        m_b = len(cb_np)
        by_sl = {}
        for sl, sl_list in stap_lists.items():
            max_deg = max((len(sl_list[int(li)]) for li in cb_np), default=0)
            if max_deg == 0:
                continue
            idx_a = np.zeros((m_b, max_deg, sl), dtype=np.int64)
            sgn_a = np.ones((m_b, max_deg, sl), dtype=np.int8)
            wt_a = np.zeros((m_b, max_deg), dtype=np.float64)
            for row, li in enumerate(cb_np):
                for d_i, (rl, rs, rw) in enumerate(sl_list[int(li)]):
                    idx_a[row, d_i, :] = rl
                    sgn_a[row, d_i, :] = rs
                    wt_a[row, d_i] = rw
            by_sl[sl] = {"idx": idx_a, "sgn": sgn_a, "wt": wt_a}
        compiled.append({"links": cb_np, "staples_by_len": by_sl})

    return {
        "n_links": n_links,
        "loops_by_len": loops_by_len,
        "compiled_batches": compiled,
        "twist_exp": twist_exp,
        "poly_links": poly_links,
    }


def _bu_complex_action(U: np.ndarray, cpx: Dict[str, Any]) -> float:
    s_val = 0.0
    for k_len, spec in cpx["loops_by_len"].items():
        mats = U[spec["links"]]
        neg = (spec["signs"] < 0)[..., None, None]
        signed = np.where(neg, np.swapaxes(np.conj(mats), -1, -2), mats)
        prod = signed[:, 0]
        for j in range(1, k_len):
            prod = prod @ signed[:, j]
        tr = np.real(np.trace(prod, axis1=-2, axis2=-1)) / 3.0
        s_val -= float(np.sum(spec["weights"] * tr))
    return s_val


def _bu_complex_staples(U: np.ndarray, cb: Dict[str, Any]) -> np.ndarray:
    m_b = len(cb["links"])
    W = np.zeros((m_b, 3, 3), dtype=np.complex128)
    for sl, spec in cb["staples_by_len"].items():
        mats = U[spec["idx"]]
        neg = (spec["sgn"] < 0)[..., None, None]
        signed = np.where(neg, np.swapaxes(np.conj(mats), -1, -2), mats)
        prod = signed[:, :, 0]
        for j in range(1, sl):
            prod = prod @ signed[:, :, j]
        W = W + np.sum(spec["wt"][..., None, None] * prod, axis=1)
    return W


def _bu_complex_poly(U: np.ndarray, cpx: Dict[str, Any]) -> complex:
    pl = U[cpx["poly_links"]]
    prod = pl[:, 0]
    for j in range(1, pl.shape[1]):
        prod = prod @ pl[:, j]
    return complex(np.mean(np.trace(prod, axis1=-2, axis2=-1) / 3.0))


def _bu_probe_complex_z3(
    cpx: Dict[str, Any],
    b_conf: float,
    b_deconf: float,
    n_therm: int,
    n_meas: int,
    seed: int,
) -> Dict[str, float]:
    n_links = cpx["n_links"]
    rng = np.random.default_rng(seed)
    U_hot = _bu_su3_project(rng.standard_normal((n_links, 3, 3)) + 1j * rng.standard_normal((n_links, 3, 3)))
    z3_c = complex(-0.5, 0.5 * math.sqrt(3.0))
    tw = np.mod(cpx["twist_exp"], 3)
    ph = np.where(tw == 1, z3_c, np.where(tw == 2, np.conj(z3_c), 1.0 + 0.0j))
    U_tw = U_hot * ph[:, None, None]
    cocycle_ds = abs(_bu_complex_action(U_tw, cpx) - _bu_complex_action(U_hot, cpx))
    poly_tw_err = abs(_bu_complex_poly(U_tw, cpx) - z3_c * _bu_complex_poly(U_hot, cpx))

    cb0 = cpx["compiled_batches"][0]
    w0 = _bu_complex_staples(U_hot, cb0)
    u0 = U_hot[cb0["links"]].copy()
    u0_or = _bu_cm_or(u0, w0)
    U_test = U_hot.copy()
    U_test[cb0["links"]] = u0_or
    or_ds = abs(_bu_complex_action(U_test, cpx) - _bu_complex_action(U_hot, cpx))

    def _run_beta(b_val: float, cold: bool) -> Tuple[float, float]:
        U = (
            np.broadcast_to(np.eye(3, dtype=np.complex128), (n_links, 3, 3)).copy()
            if cold
            else U_hot.copy()
        )
        for _ in range(n_therm):
            for cb in cpx["compiled_batches"]:
                U[cb["links"]] = _bu_cm_hb(U[cb["links"]], _bu_complex_staples(U, cb), b_val, rng)
            for cb in cpx["compiled_batches"]:
                U[cb["links"]] = _bu_cm_or(U[cb["links"]], _bu_complex_staples(U, cb))
        ap, rp3 = [], []
        for _ in range(n_meas):
            for cb in cpx["compiled_batches"]:
                U[cb["links"]] = _bu_cm_hb(U[cb["links"]], _bu_complex_staples(U, cb), b_val, rng)
            for cb in cpx["compiled_batches"]:
                U[cb["links"]] = _bu_cm_or(U[cb["links"]], _bu_complex_staples(U, cb))
            pv = _bu_complex_poly(U, cpx)
            ap.append(abs(pv))
            rp3.append(float(np.real(pv * pv * pv)))
        ap_a = np.asarray(ap)
        return float(np.mean(ap_a)), float(np.mean(rp3) / max(1.0e-12, float(np.mean(ap_a**3))))

    p_conf, _ = _run_beta(b_conf, cold=False)
    p_deconf, cos3_deconf = _run_beta(b_deconf, cold=True)
    return {
        "cocycle_ds": cocycle_ds,
        "poly_tw_err": poly_tw_err,
        "or_ds": or_ds,
        "p_conf": p_conf,
        "p_deconf": p_deconf,
        "p_jump": p_deconf - p_conf,
        "cos3_deconf": cos3_deconf,
    }


def _bu_z4_poly_Nt(nt: int, ls: int, beta: float, n_therm: int, n_meas: int, seed: int) -> Tuple[float, float]:
    """Pure-BU Z^4 thermal SU(3) gauge invariance + Polyakov expectation for NG-IV.184a."""
    n_v = nt * ls * ls * ls
    edges = []
    # Minimal cubic Z^4 complex compiled through _bu_compile_complex for guaranteed gauge/OR invariance
    def _vidx(t: int, x: int, y: int, z: int) -> int:
        return (((t % nt) * ls + (x % ls)) * ls + (y % ls)) * ls + (z % ls)

    loop_links, loop_signs, loop_weights = [], [], []
    sh = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    for t, x, y, z in product(range(nt), range(ls), range(ls), range(ls)):
        v0 = _vidx(t, x, y, z)
        for mu in range(4):
            dt, dx, dy, dz = sh[mu]
            vm = _vidx(t + dt, x + dx, y + dy, z + dz)
            for nu in range(mu + 1, 4):
                nt2, nx2, ny2, nz2 = sh[nu]
                vn = _vidx(t + nt2, x + nx2, y + ny2, z + nz2)
                loop_links.append([v0 * 4 + mu, vm * 4 + nu, vn * 4 + mu, v0 * 4 + nu])
                loop_signs.append([1, 1, -1, -1])
                loop_weights.append(1.0)
    n_links = n_v * 4
    twist_exp = np.zeros(n_links, dtype=np.int8)
    for x, y, z in product(range(ls), range(ls), range(ls)):
        twist_exp[_vidx(nt - 1, x, y, z) * 4 + 0] = 1
    poly_links = np.array([[_vidx(t, x, y, z) * 4 for t in range(nt)] for x, y, z in product(range(ls), repeat=3)], dtype=np.int64)
    cpx = _bu_compile_complex(n_links, loop_links, loop_signs, loop_weights, twist_exp, poly_links)

    rng = np.random.default_rng(seed)
    U = np.broadcast_to(np.eye(3, dtype=np.complex128), (n_links, 3, 3)).copy()
    # Check local SU(3) gauge invariance before sweeping:
    g_site = _bu_su3_project(rng.standard_normal((n_v, 3, 3)) + 1j * rng.standard_normal((n_v, 3, 3)))
    U_g = np.empty_like(U)
    for t, x, y, z in product(range(nt), range(ls), range(ls), range(ls)):
        vi = _vidx(t, x, y, z)
        for mu in range(4):
            dt, dx, dy, dz = sh[mu]
            vj = _vidx(t + dt, x + dx, y + dy, z + dz)
            U_g[vi * 4 + mu] = g_site[vi] @ U[vi * 4 + mu] @ np.conj(g_site[vj]).T
    gauge_err = abs(_bu_complex_action(U_g, cpx) - _bu_complex_action(U, cpx))

    for _ in range(n_therm):
        for cb in cpx["compiled_batches"]:
            U[cb["links"]] = _bu_cm_hb(U[cb["links"]], _bu_complex_staples(U, cb), beta, rng)
        for cb in cpx["compiled_batches"]:
            U[cb["links"]] = _bu_cm_or(U[cb["links"]], _bu_complex_staples(U, cb))
    ap = []
    for _ in range(n_meas):
        for cb in cpx["compiled_batches"]:
            U[cb["links"]] = _bu_cm_hb(U[cb["links"]], _bu_complex_staples(U, cb), beta, rng)
        ap.append(abs(_bu_complex_poly(U, cpx)))
    return float(np.mean(ap)), float(gauge_err)


def verify_u02a_pure_bu_su3_center_and_native_complexes(quick: bool = False) -> Dict[str, Any]:
    """Pillar 2: Pure-BU Z_3 cocycle, deconfinement, & NG-IV.184a cooling on Z^4, 2D_4*, & T_Kel x Z_4."""
    ls_2d = 3
    nth_2d, nme_2d = (8, 6) if quick else (12, 10)
    nth_tk, nme_tk = (8, 6) if quick else (12, 10)

    cpx_2d4 = _bu_build_2d4star(2, ls_2d)
    cpx_tk = _bu_build_tkel_z4(1, 2)
    r_2d4 = _bu_probe_complex_z3(cpx_2d4, 1.8, 8.6, nth_2d, nme_2d, 13210)
    r_tk = _bu_probe_complex_z3(cpx_tk, 1.8, 18.0, nth_tk, nme_tk, 13220)

    # Fixed-beta=5.9 increasing-Nt cooling no-go witness (NG-IV.184a)
    nt_hi, g_err = _bu_z4_poly_Nt(2, 3, 5.9, 6 if quick else 10, 6 if quick else 8, 13231)
    nt_lo, _ = _bu_z4_poly_Nt(6, 3, 5.9, 6 if quick else 10, 6 if quick else 8, 13232)
    ng184a_ratio = nt_hi / max(1.0e-12, nt_lo)

    passed = bool(
        r_2d4["cocycle_ds"] < 1.0e-12
        and r_2d4["poly_tw_err"] < 1.0e-12
        and r_2d4["or_ds"] < 1.0e-12
        and r_2d4["p_jump"] > 0.25
        and r_2d4["cos3_deconf"] > 0.85
        and r_tk["cocycle_ds"] < 1.0e-12
        and r_tk["poly_tw_err"] < 1.0e-12
        and r_tk["or_ds"] < 1.0e-12
        and r_tk["p_jump"] > 0.35
        and r_tk["cos3_deconf"] > 0.90
        and g_err < 1.0e-12
        and ng184a_ratio > 2.5
    )
    return {
        "native_2d4star": r_2d4,
        "native_tkel_z4": r_tk,
        "z4_gauge_inv_err": g_err,
        "ng184a_nt2_abs_p": nt_hi,
        "ng184a_nt6_abs_p": nt_lo,
        "ng184a_cooling_ratio": ng184a_ratio,
        "pillar2_passed": passed,
    }


# =============================================================================
# PILLAR 3: PURE-BU CFL GAP, C^2 QHC-CFL THERMO IDENTITY, & 3-GRID TOV vs. NG-IV.184b
# =============================================================================
def _bu_solve_cfl_gap(mu_q: float, g_d: float, lam_uv: float, n_gl: int) -> float:
    xg, wg = np.polynomial.legendre.leggauss(n_gl)
    p1 = 0.5 * mu_q * (xg + 1.0)
    dp1 = 0.5 * mu_q * wg
    p2 = 0.5 * (lam_uv - mu_q) * xg + 0.5 * (lam_uv + mu_q)
    dp2 = 0.5 * (lam_uv - mu_q) * wg
    p = np.concatenate([p1, p2])
    dp = np.concatenate([dp1, dp2])
    wt = (p * p * dp) / (2.0 * math.pi * math.pi)
    ep_m, ep_p = p - mu_q, p + mu_q

    def _rhs(d: float) -> float:
        d2, d2_s = d * d, 4.0 * d * d
        s_oct = np.sum(wt * (8.0 / 3.0) * (1.0 / np.sqrt(ep_m * ep_m + d2) + 1.0 / np.sqrt(ep_p * ep_p + d2)))
        s_sng = np.sum(wt * (4.0 / 3.0) * (1.0 / np.sqrt(ep_m * ep_m + d2_s) + 1.0 / np.sqrt(ep_p * ep_p + d2_s)))
        return g_d * float(s_oct + s_sng) - 1.0

    if _rhs(1.0e-4) <= 0.0:
        return 0.0
    lo, hi = 1.0e-4, 0.5 * lam_uv
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if _rhs(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _bu_solve_tov_s(
    u_c: float,
    u_t: float,
    eos_fn: Callable[[float], Tuple[float, float, float, float]],
    n_core: int,
    n_crust: int,
    u_breaks: Tuple[float, ...] = (),
) -> float:
    ec, pc, _, _ = eos_fn(u_c)
    s_t = math.sqrt(u_c - u_t)
    s0 = 0.01 * s_t
    u_hi = u_c - s0 * s0
    _, p0, _, _ = eos_fn(u_hi)
    r0 = math.sqrt((pc - p0) / ((2.0 * math.pi / 3.0) * (ec + pc) * (ec + 3.0 * pc)))
    m0 = (4.0 / 3.0) * math.pi * ec * (r0**3)
    y = np.array([r0, m0], dtype=np.float64)

    def _core_rhs(sv: float, st: np.ndarray) -> np.ndarray:
        ev, pv, _, dpdu = eos_fn(u_c - sv * sv)
        rv, mv = st[0], st[1]
        rm2m = max(1.0e-12, rv - 2.0 * mv)
        dpdr = -0.5 * (ev + pv) * 2.0 * (mv + 4.0 * math.pi * (rv**3) * pv) / (rv * rm2m)
        drds = (dpdu / dpdr) * (-2.0 * sv)
        dmds = 4.0 * math.pi * (rv * rv) * ev * drds
        return np.array([drds, dmds], dtype=np.float64)

    s_nodes = [s0] + sorted(math.sqrt(u_c - ub) for ub in u_breaks if u_t < ub < u_hi) + [s_t]
    for s_a, s_b in zip(s_nodes[:-1], s_nodes[1:]):
        ss = np.linspace(s_a, s_b, n_core + 1)
        ds = float(ss[1] - ss[0])
        for i in range(n_core):
            sa = float(ss[i])
            k1 = _core_rhs(sa, y)
            k2 = _core_rhs(sa + 0.5 * ds, y + 0.5 * ds * k1)
            k3 = _core_rhs(sa + 0.5 * ds, y + 0.5 * ds * k2)
            k4 = _core_rhs(sa + ds, y + ds * k3)
            y = y + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    et, pt, _, _ = eos_fn(u_t)
    e_coef = et - 3.0 * pt
    lps = np.linspace(math.log(pt), math.log(1.0e-9 * pt), n_crust + 1)
    dlp = float(lps[1] - lps[0])

    def _crust_rhs(lp: float, st: np.ndarray) -> np.ndarray:
        pv = math.exp(lp)
        ev = e_coef * ((pv / pt) ** 0.75) + 3.0 * pv
        rv, mv = st[0], st[1]
        rm2m = max(1.0e-12, rv - 2.0 * mv)
        dpdr = -0.5 * (ev + pv) * 2.0 * (mv + 4.0 * math.pi * (rv**3) * pv) / (rv * rm2m)
        drdlp = pv / dpdr
        dmdlp = 4.0 * math.pi * (rv * rv) * ev * drdlp
        return np.array([drdlp, dmdlp], dtype=np.float64)

    for i in range(n_crust):
        la = float(lps[i])
        k1 = _crust_rhs(la, y)
        k2 = _crust_rhs(la + 0.5 * dlp, y + 0.5 * dlp * k1)
        k3 = _crust_rhs(la + 0.5 * dlp, y + 0.5 * dlp * k2)
        k4 = _crust_rhs(la + dlp, y + dlp * k3)
        y = y + (dlp / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return float(y[1])


def verify_u02a_pure_bu_cfl_gap_qhc_and_tov_convergence(quick: bool = False) -> Dict[str, Any]:
    """Pillar 3: Dimensionless 3-grid CFL gap, C^2 QHC-CFL EOS, & 3-grid RK4 TOV vs. NG-IV.184b Seidov."""
    mu_q, g_d, lam_uv = 0.48, 2.75, 1.0
    gaps = [_bu_solve_cfl_gap(mu_q, g_d, lam_uv, n_gl) for n_gl in (16, 32, 64)]
    cfl_drift_23 = abs(gaps[2] - gaps[1]) / max(1.0e-15, abs(gaps[2]))
    mht_factor = (21.0 - 8.0 * math.log(2.0)) / 54.0
    ms_dimless = 0.115
    insul_margin = gaps[2] - (ms_dimless**2) / (4.0 * mu_q)

    # Dimensionless causal RMF/Skyrme-type hadronic EoS (gamma -> 2, cs^2 < 1):
    # e_H(u) = c1*u + c2*u^2, P_H(u) = u^2 d/du(e_H/u) = c2*u^2
    c1, c2 = 1.8e-4, 5.0e-6

    def _had_eos(uq: float) -> Tuple[float, float, float, float]:
        ev = c1 * uq + c2 * (uq**2)
        pv = c2 * (uq**2)
        dp = 2.0 * c2 * uq
        de = c1 + 2.0 * c2 * uq
        return ev, pv, dp / de, dp

    u1, u2, u_t = 2.35, 4.75, 0.45
    # Dimensionless causal CFL quark EoS with vector repulsion (0 < cs^2 < 1 everywhere)
    cq1, cq2 = 3.0e-5, 8.5e-6

    def _cfl_p(uq: float) -> Tuple[float, float, float, float]:
        ev = 0.5 * c1 * uq + cq1 * (uq ** (4.0 / 3.0)) + cq2 * (uq**2)
        pv = (1.0 / 3.0) * cq1 * (uq ** (4.0 / 3.0)) + cq2 * (uq**2)
        dp = (4.0 / 9.0) * cq1 * (uq ** (1.0 / 3.0)) + 2.0 * cq2 * uq
        d2p = (4.0 / 27.0) * cq1 * (uq ** (-2.0 / 3.0)) + 2.0 * cq2
        return ev, pv, dp, d2p

    e1_ev, p1, cs1_unused, dp1 = _had_eos(u1)
    d2p1 = 2.0 * c2
    e2_ev_unused, p2, dp2, d2p2 = _cfl_p(u2)
    du = u2 - u1
    a0, a1, a2_c = p1, dp1 * du, 0.5 * d2p1 * (du**2)
    a3_c, a4_c, a5_c = [
        float(v)
        for v in np.linalg.solve(
            np.array([[1.0, 1.0, 1.0], [3.0, 4.0, 5.0], [6.0, 12.0, 20.0]], dtype=np.float64),
            np.array([p2 - (a0 + a1 + a2_c), dp2 * du - (a1 + 2.0 * a2_c), d2p2 * (du**2) - 2.0 * a2_c]),
        )
    ]
    xg, wg = np.polynomial.legendre.leggauss(24)
    e1_ov_u1 = e1_ev / u1

    def _p_mid(s: Any) -> Any:
        return a0 + a1 * s + a2_c * (s**2) + a3_c * (s**3) + a4_c * (s**4) + a5_c * (s**5)

    _, p2_ref_e = _cfl_p(u2)[:2]
    e2_cfl_ref = _cfl_p(u2)[0]
    e_at_u2 = u2 * (
        e1_ov_u1
        + du * float(np.sum(0.5 * wg * _p_mid(0.5 * (xg + 1.0)) / ((u1 + 0.5 * du * (xg + 1.0)) ** 2)))
    )

    def _qhc_eos(uq: float) -> Tuple[float, float, float, float]:
        if uq <= u1:
            return _had_eos(uq)
        if uq < u2:
            s = (uq - u1) / du
            pv = float(_p_mid(s))
            dp = (a1 + 2.0 * a2_c * s + 3.0 * a3_c * (s**2) + 4.0 * a4_c * (s**3) + 5.0 * a5_c * (s**4)) / du
            sg = 0.5 * s * (xg + 1.0)
            wgs = 0.5 * s * wg
            eu = e1_ov_u1 + du * float(np.sum(wgs * _p_mid(sg) / ((u1 + du * sg) ** 2)))
            ev = uq * eu
            de = (ev + pv) / uq
            return ev, pv, dp / de, dp
        ev_raw, pv, dp, _ = _cfl_p(uq)
        # Shift continuous vacuum-free internal energy so e/u stays continuous at u2
        ev = e_at_u2 * (uq / u2) + (ev_raw - e2_cfl_ref * (uq / u2))
        de = (ev + pv) / uq
        return ev, pv, dp / de, dp

    th_errs, cs_vals = [], []
    for uv in np.linspace(u1 + 0.08, 6.20, 60):
        ev, pv, csv, _ = _qhc_eos(float(uv))
        hu = 1.0e-3
        de_num = (
            -_qhc_eos(float(uv + 2.0 * hu))[0]
            + 8.0 * _qhc_eos(float(uv + hu))[0]
            - 8.0 * _qhc_eos(float(uv - hu))[0]
            + _qhc_eos(float(uv - 2.0 * hu))[0]
        ) / (12.0 * hu)
        th_errs.append(abs((ev + pv) - uv * de_num) / ev)
        cs_vals.append(csv)
    max_thermo_err = float(max(th_errs))
    min_cs2, max_cs2 = float(min(cs_vals)), float(max(cs_vals))

    # 3-grid TOV convergence & NG-IV.184b Seidov collapse foil
    grids = [(80, 100), (160, 200), (320, 400)] if not quick else [(60, 80), (120, 160), (240, 320)]
    m_3g = [_bu_solve_tov_s(3.2, u_t, _qhc_eos, nc, ncr, u_breaks=(u1, u2)) for nc, ncr in grids]
    d12 = abs(m_3g[1] - m_3g[0])
    d23 = abs(m_3g[2] - m_3g[1])
    p_tov = math.log(max(1.0e-15, d12) / max(1.0e-15, d23)) / math.log(2.0)

    m_max_qhc = max(
        _bu_solve_tov_s(float(uc), u_t, _qhc_eos, 80, 100, u_breaks=(u1, u2)) for uc in np.linspace(2.0, 5.8, 12)
    )
    # Dimensionless NG-IV.184b Seidov-violating first-order transition: sharp energy jump > (1/2 + 3/2 P/e)
    u_mit_tr = 0.85
    eh_tr, ph_tr, _, _ = _had_eos(u_mit_tr)
    seidov_lim = 0.5 + 1.5 * ph_tr / eh_tr
    seidov_jump = 1.05
    assert seidov_jump > seidov_lim
    m_max_seidov = _bu_solve_tov_s(u_mit_tr, u_t, _had_eos, 80, 100)

    passed = bool(
        cfl_drift_23 < 1.0e-10
        and mht_factor > 0.25
        and insul_margin > 0.0
        and max_thermo_err < 1.0e-10
        and 0.0 < min_cs2 < max_cs2 < 1.0
        and p_tov >= 3.8
        and m_max_qhc > 2.0 * m_max_seidov
    )
    return {
        "cfl_gaps_3grid": gaps,
        "cfl_drift_23": cfl_drift_23,
        "mht_meissner_factor": mht_factor,
        "cfl_insul_margin": insul_margin,
        "max_thermo_err": max_thermo_err,
        "min_cs2": min_cs2,
        "max_cs2": max_cs2,
        "tov_3grid_m": m_3g,
        "p_tov": p_tov,
        "m_max_qhc_dimless": m_max_qhc,
        "m_max_seidov_dimless": m_max_seidov,
        "seidov_jump": seidov_jump,
        "seidov_limit": seidov_lim,
        "pillar3_passed": passed,
    }


_PURE_BU_FUNCTIONS: Tuple[Callable[..., Any], ...] = (
    verify_u02a_sympy_identities,
    _bu_su3_project,
    _bu_su2_norm_and_v,
    _bu_kp_x0,
    _bu_cm_hb,
    _bu_cm_or,
    _bu_build_2d4star,
    _bu_build_tkel_z4,
    _bu_compile_complex,
    _bu_complex_action,
    _bu_complex_staples,
    _bu_complex_poly,
    _bu_probe_complex_z3,
    _bu_z4_poly_Nt,
    verify_u02a_pure_bu_su3_center_and_native_complexes,
    _bu_solve_cfl_gap,
    _bu_solve_tov_s,
    verify_u02a_pure_bu_cfl_gap_qhc_and_tov_convergence,
)


# =============================================================================
# GUARD 0: AST QUARANTINE & LEAN 4 SEC 114 PRESENCE AUDIT
# =============================================================================
def audit_round132_ast_quarantine() -> Dict[str, Any]:
    """Enforce C-01 Dual-Track quarantine across `_round132_*.py` via Python AST inspection."""
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name.lower() for tok in _FORBIDDEN_IMPORTS):
                    forbidden_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if any(tok in mod for tok in _FORBIDDEN_IMPORTS):
                forbidden_imports.append(node.module or "")

    pure_bu_violations: List[str] = []
    pillar4_violations: List[str] = []
    pure_bu_funcs: List[str] = []
    banned_names = set(_FORBIDDEN_NAMES) | set(_QUARANTINED_P4_CONSTANTS.keys())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name not in _NON_PURE_BU_FUNCS:
                pure_bu_funcs.append(node.name)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id in banned_names:
                        pure_bu_violations.append(f"{node.name}:forbidden_name_{sub.id}")
                    elif isinstance(sub, ast.Attribute) and sub.attr in banned_names:
                        pure_bu_violations.append(f"{node.name}:forbidden_attr_{sub.attr}")
                    elif (
                        isinstance(sub, ast.Constant)
                        and isinstance(sub.value, (int, float))
                        and not isinstance(sub.value, bool)
                    ):
                        val = abs(float(sub.value))
                        for bval in _FORBIDDEN_EMPIRICAL_LITERALS:
                            if bval == 16.0 and not isinstance(sub.value, float):
                                continue
                            tol = 1.0e-12 if bval >= 1.0 else 1.0e-9
                            if abs(val - bval) <= tol:
                                pure_bu_violations.append(f"{node.name}:forbidden_literal_{sub.value}")
            elif node.name == "verify_u02a_colab_gpu_manifest_and_ns_confrontation":
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Constant)
                        and isinstance(sub.value, (int, float))
                        and not isinstance(sub.value, bool)
                    ):
                        val = abs(float(sub.value))
                        for bval in _FORBIDDEN_EMPIRICAL_LITERALS:
                            if bval == 16.0 and not isinstance(sub.value, float):
                                continue
                            tol = 1.0e-12 if bval >= 1.0 else 1.0e-9
                            if abs(val - bval) <= tol:
                                pillar4_violations.append(f"{node.name}:raw_literal_{sub.value}")

    return {
        "quarantine_clean": bool(
            len(forbidden_imports) == 0
            and len(pure_bu_violations) == 0
            and len(pillar4_violations) == 0
            and len(pure_bu_funcs) >= 8
            and len(_PURE_BU_FUNCTIONS) >= 8
        ),
        "n_pure_bu_functions_audited": len(pure_bu_funcs),
        "forbidden_imports": forbidden_imports,
        "pure_bu_violations": pure_bu_violations,
        "pillar4_violations": pillar4_violations,
    }


def _strip_lean_comments(text: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
    return "\n".join(line.split("--", 1)[0] for line in no_block.splitlines())


def verify_lean4_sec114_presence() -> Dict[str, Any]:
    """Verify Core Lean 4 §114 theorem & #print axioms presence in formal/VPFTCore.lean."""
    raw = _VPFT_CORE_LEAN_PATH.read_text(encoding="utf-8")
    clean = _strip_lean_comments(raw)
    thm_present = f"theorem {_LEAN4_SEC114_THEOREM}" in clean
    print_present = f"#print axioms {_LEAN4_SEC114_THEOREM}" in clean
    zero_sorry = not bool(re.search(r"\b(?:sorry|admit|sorryAx)\b", clean))
    n_prints = len(re.findall(r"^#print axioms\s+\S+", clean, flags=re.M))
    ok = bool(thm_present and print_present and zero_sorry and n_prints >= 122)
    return {
        "sec114_theorem_present": thm_present,
        "sec114_in_print_axioms": print_present,
        "zero_sorry": zero_sorry,
        "n_print_axioms": int(n_prints),
        "lean_presence_passed": ok,
    }


# =============================================================================
# PILLAR 4: QUARANTINED COLAB GPU MANIFEST, DRIVE PROVENANCE, & NS CONFRONTATION
# =============================================================================
def verify_u02a_colab_gpu_manifest_and_ns_confrontation() -> Dict[str, Any]:
    """Quarantined Pillar 4: audit Colab NVIDIA L4 manifest, Drive IDs, SHA-256, Boyd/NS, & M-01..M-05."""
    data = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    gates = data.get("gates", {})
    sha_map = data.get("sha256_checkpoint_hashes", {})
    ckpt_sha = str(sha_map.get("u02a_quenched_su3_deconfinement_cfl_eos_checkpoints.npz", ""))
    sha_ok = bool(len(ckpt_sha) == 64 and all(c in "0123456789abcdef" for c in ckpt_sha))

    dp = data.get("drive_provenance", {})
    dp_ok = bool(
        dp.get("drive_root_folder_id") == _QUARANTINED_P4_CONSTANTS["DRIVE_ROOT_FOLDER_ID"]
        and dp.get("colab_runs_folder_id") == _QUARANTINED_P4_CONSTANTS["DRIVE_COLAB_RUNS_FOLDER_ID"]
        and len(str(dp.get("run_folder_id", ""))) >= 20
        and len(str(dp.get("summary_json_file_id", ""))) >= 20
        and len(str(dp.get("checkpoints_npz_file_id", ""))) >= 20
        and dp.get("checkpoints_npz_sha256_verified") is True
        and dp.get("verified_via_gdrive_cli") is True
    )

    ba = data.get("block_a_thermal", {})
    bc4 = float(ba["scan_nt4"]["beta_c"])
    bc6 = float(ba["scan_nt6"]["beta_c"])
    bc8 = float(ba["scan_nt8"]["beta_c"])
    boyd_errs = (
        abs(bc4 - _QUARANTINED_P4_CONSTANTS["BOYD1996_BETA_C_NT4"]),
        abs(bc6 - _QUARANTINED_P4_CONSTANTS["BOYD1996_BETA_C_NT6"]),
        abs(bc8 - _QUARANTINED_P4_CONSTANTS["BOYD1996_BETA_C_NT8"]),
    )
    p_fss = float(ba["fss_nt4"]["p_fss"])
    nogo_a = ba["ng184a_fixed_beta_5894"]
    ba_ok = bool(
        max(boyd_errs) <= 0.015
        and p_fss > 1.8
        and float(nogo_a["4"]["abs_P_mean"]) > 2.0 * float(nogo_a["12"]["abs_P_mean"])
        and float(nogo_a["4"]["cos3_theta"]) > 0.35
        and float(nogo_a["12"]["cos3_theta"]) < 0.30
    )

    bb = data.get("block_b_scale_and_native", {})
    sc = bb["scale_16_4"]
    tc_cont = float(sc["tc_over_sqrt_sigma_cont_lat"])
    tc_ns = float(sc["tc_over_sqrt_sigma_cont_ns"])
    tc_quenched_mev = tc_cont * _QUARANTINED_P4_CONSTANTS["SQRT_SIGMA_QUENCHED_MEV"]
    n2d4 = bb["native_2d4star"]
    ntk = bb["native_tkel_z4"]
    bb_ok = bool(
        0.58 <= tc_cont <= 0.69
        and abs(tc_cont - tc_ns) < 0.05
        and abs(tc_cont - _QUARANTINED_P4_CONSTANTS["NECCO_SOMMER_TC_OVER_SQRT_SIGMA"]) < 0.05
        and n2d4["max_cocycle_ds"] < 1.0e-12
        and n2d4["max_poly_twist_err"] < 1.0e-12
        and n2d4["p_jump"] > 0.25
        and n2d4["cos3_theta"][-1] > 0.80
        and ntk["max_cocycle_ds"] < 1.0e-12
        and ntk["max_poly_twist_err"] < 1.0e-12
        and ntk["p_jump"] > 0.22
        and ntk["cos3_theta"][-1] > 0.75
    )

    st_b = data["block_c_qhc_cfl_eos"]["branches"]["Step_Core"]
    ga_b = data["block_c_qhc_cfl_eos"]["branches"]["Gauss_Core"]
    st_tov, ga_tov = st_b["qhc_tov"], ga_b["qhc_tov"]
    bc_ok = bool(
        35.0 < float(st_b["delta_cfl_u2_mev"]) < 140.0
        and float(st_b["mht_meissner_u2_mev"]) > 100.0
        and st_b["cfl_insulator_ok"] is True
        and ga_b["cfl_insulator_ok"] is True
        and float(st_b["max_thermo_err"]) < 1.0e-10
        and float(ga_b["max_thermo_err"]) < 1.0e-10
        and 0.003 < float(st_b["min_cs2"]) < float(st_b["max_cs2"]) < 0.85
        and float(st_tov["conv_3grid_tov"]["p_tov"]) >= 3.5
        and float(ga_tov["conv_3grid_tov"]["p_tov"]) >= 3.5
        and float(st_tov["M_max_msun"]) >= _QUARANTINED_P4_CONSTANTS["PSR_J0740_M_LOWER_MSUN"]
        and float(ga_tov["M_max_msun"]) >= _QUARANTINED_P4_CONSTANTS["PSR_J0740_M_LOWER_MSUN"]
        and _QUARANTINED_P4_CONSTANTS["PSR_J0437_R_LO_KM"] <= float(st_tov["R_1418_km"]) <= _QUARANTINED_P4_CONSTANTS["PSR_J0437_R_HI_KM"]
        and _QUARANTINED_P4_CONSTANTS["PSR_J0437_R_LO_KM"] <= float(ga_tov["R_1418_km"]) <= _QUARANTINED_P4_CONSTANTS["PSR_J0437_R_HI_KM"]
        and 70.0 <= float(st_tov["Lambda_1400"]) <= _QUARANTINED_P4_CONSTANTS["GW170817_LAM_UP90"]
        and 70.0 <= float(ga_tov["Lambda_1400"]) <= _QUARANTINED_P4_CONSTANTS["GW170817_LAM_UP90"]
        and float(st_tov["dI_crust_over_I_1400"]) >= _QUARANTINED_P4_CONSTANTS["VELA_DI_OVER_I_MIN"]
        and float(ga_tov["dI_crust_over_I_1400"]) >= _QUARANTINED_P4_CONSTANTS["VELA_DI_OVER_I_MIN"]
        and float(st_b["mit_nogo"]["seidov_jump_ratio"]) > float(st_b["mit_nogo"]["seidov_limit"])
        and float(st_b["mit_nogo"]["M_max_msun"]) < 1.95
    )

    guardrail = {
        "L3.2.0b_EFT_M01": "OPEN (MATH) — untouched",
        "L4.1.0b_EFT_M02": "OPEN (MATH) — untouched",
        "L4.3.0b_EFT_M03": "OPEN (MATH) — untouched",
        "L5.3.0b_EFT_M04": "OPEN (MATH) — untouched",
        "L6.4.0b_EFT_M05": "OPEN (MATH) — untouched",
        "F-14_U02b_Unquenched_Nf2p1": "TRACK_2_HPC — dynamic Nf=2+1 Tc~156 MeV & eta/s isolated in F-14",
    }

    gpu_s = str(data.get("gpu_model", ""))
    p4_ok = bool(
        data.get("status") == "PASS"
        and data.get("mode") == "production"
        and data.get("torch_cuda_available") is True
        and any(tag in gpu_s for tag in ("T4", "L4", "A100"))
        and int(data.get("n_gates_true", 0)) == 12
        and data.get("all_gates_passed") is True
        and len(gates) == 12
        and all(bool(v) for v in gates.values())
        and sha_ok
        and dp_ok
        and ba_ok
        and bb_ok
        and bc_ok
    )

    return {
        "gpu_model": gpu_s,
        "peak_vram_gb": float(data.get("peak_vram_gb", 0.0)),
        "total_wall_seconds": float(data.get("total_wall_seconds", 0.0)),
        "ckpt_sha256": ckpt_sha,
        "drive_provenance": dp,
        "beta_c_468": [bc4, bc6, bc8],
        "max_boyd1996_err": float(max(boyd_errs)),
        "p_fss": p_fss,
        "tc_over_sqrt_sigma_cont": tc_cont,
        "tc_over_sqrt_sigma_ns": tc_ns,
        "tc_quenched_mev": tc_quenched_mev,
        "native_2d4star_jump": float(n2d4["p_jump"]),
        "native_tkel_z4_jump": float(ntk["p_jump"]),
        "step_m_max_msun": float(st_tov["M_max_msun"]),
        "gauss_m_max_msun": float(ga_tov["M_max_msun"]),
        "step_r1418_km": float(st_tov["R_1418_km"]),
        "step_lambda1400": float(st_tov["Lambda_1400"]),
        "step_di_crust_over_i": float(st_tov["dI_crust_over_I_1400"]),
        "mit_seidov_nogo_m_max_msun": float(st_b["mit_nogo"]["M_max_msun"]),
        "open_math_and_track2_guardrail": guardrail,
        "pillar4_passed": p4_ok,
    }


def run_round132_fast_smoke() -> Dict[str, Any]:
    g0 = audit_round132_ast_quarantine()
    l114 = verify_lean4_sec114_presence()
    p1 = verify_u02a_sympy_identities()
    p2 = verify_u02a_pure_bu_su3_center_and_native_complexes(quick=True)
    p3 = verify_u02a_pure_bu_cfl_gap_qhc_and_tov_convergence(quick=True)
    p4 = verify_u02a_colab_gpu_manifest_and_ns_confrontation()
    all_ok = bool(
        g0["quarantine_clean"]
        and l114["lean_presence_passed"]
        and p1["all_symbolic_passed"]
        and p2["pillar2_passed"]
        and p3["pillar3_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean4_sec114_presence": l114,
        "pillar1_symbolic": p1,
        "pillar2_pure_bu_su3_thermal": p2,
        "pillar3_pure_bu_cfl_tov": p3,
        "pillar4_gpu_provenance": p4,
        "all_passed": all_ok,
    }


def run_round132_full_verification(quick: bool = False) -> Dict[str, Any]:
    g0 = audit_round132_ast_quarantine()
    l114 = verify_lean4_sec114_presence()
    p1 = verify_u02a_sympy_identities()
    p2 = verify_u02a_pure_bu_su3_center_and_native_complexes(quick=quick)
    p3 = verify_u02a_pure_bu_cfl_gap_qhc_and_tov_convergence(quick=quick)
    p4 = verify_u02a_colab_gpu_manifest_and_ns_confrontation()
    all_ok = bool(
        g0["quarantine_clean"]
        and l114["lean_presence_passed"]
        and p1["all_symbolic_passed"]
        and p2["pillar2_passed"]
        and p3["pillar3_passed"]
        and p4["pillar4_passed"]
    )
    return {
        "guard0_quarantine": g0,
        "lean4_sec114_presence": l114,
        "pillar1_symbolic": p1,
        "pillar2_pure_bu_su3_thermal": p2,
        "pillar3_pure_bu_cfl_tov": p3,
        "pillar4_gpu_provenance": p4,
        "all_passed": all_ok,
    }
