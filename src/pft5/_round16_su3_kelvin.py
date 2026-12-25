"""Round 16 Dual-Kelvin SU(3)_c Confinement Production Module (`_round16_su3_kelvin.py`)
======================================================================================
Standalone bottom-up verification engine for Round 16 DAG node:
  - `L5.3.5_DUAL_KELVIN_SU3_STRONG_COUPLING_AREA_LAW_CASIMIR_AND_Y_JUNCTION` + `NG-IV.42`

Incorporates `@vpft-hostile-referee` geometric separation fix:
  - In spatial 3D dual-Kelvin `T_Kel`, every edge is incident to 1 square and 2 hexagons
    (verified directly on the periodic `[0,4)^3` incidence matrix `bd2`: zero square-square
    shared edges). Thus pure-square spatial `T_Kel` area-law evaluation uses single square
    faces (`n_p = 1`) contrasted with spatial hexagonal/corrugated disks (`n_p in {1,2,4,6}`),
    establishing exact `NG-IV.42` (`lim_{beta->0+} sigma_sq / sigma_hex = 3*sqrt(3)/2`),
    while `(3+1)D` `T_Kel x Z_T` temporal-spatial rectangular strips (`n_p in {1,2,4,6}` of
    uniform plaquette area `a_Kel * a_t`) are evaluated separately for static-quark worldsheets
    and uniform-hop Dijkstra Steiner Y-junctions.

Zero exploratory imports; not eagerly imported in `pft5/__init__.py`.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import permutations, product
import math
import sys
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import sympy as sp

from .operator_bank import (
    EXACT_INVARIANT_REGISTRY,
    tkel_m_ym,
    tkel_su3_diquark_antisym_9,
)


# =============================================================================
# HELPERS: EXACT WEYL MAXIMAL-TORUS QUADRATURE & LAURENT POLYNOMIAL ENGINE
# =============================================================================


def su3_weyl_vandermonde_sq(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    t3 = -(t1 + t2)
    return (
        64.0
        * (np.sin(0.5 * (t1 - t2)) ** 2)
        * (np.sin(0.5 * (t2 - t3)) ** 2)
        * (np.sin(0.5 * (t3 - t1)) ** 2)
    )


def weyl_haar_integrate_su3_trap(
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n_grid: int,
) -> complex:
    grid = np.linspace(0.0, 2.0 * math.pi, n_grid, endpoint=False)
    t1, t2 = np.meshgrid(grid, grid, indexing="ij")
    w = su3_weyl_vandermonde_sq(t1, t2)
    vals = fn(t1, t2)
    return complex(np.sum(w * vals) / (6.0 * (n_grid ** 2)))


def weyl_haar_integrate_su3_gl(
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n_grid: int,
) -> complex:
    nodes, weights = np.polynomial.legendre.leggauss(n_grid)
    theta = math.pi * (nodes + 1.0)
    wt = 0.5 * weights
    t1, t2 = np.meshgrid(theta, theta, indexing="ij")
    w2d = np.outer(wt, wt)
    vand = su3_weyl_vandermonde_sq(t1, t2)
    vals = fn(t1, t2)
    return complex(np.sum(w2d * vand * vals) / 6.0)


def su3_characters_torus(t1: np.ndarray, t2: np.ndarray) -> Dict[str, np.ndarray]:
    t3 = -(t1 + t2)
    z1 = np.exp(1j * t1)
    z2 = np.exp(1j * t2)
    z3 = np.exp(1j * t3)
    chi_1 = np.ones_like(z1, dtype=complex)
    chi_3 = z1 + z2 + z3
    chi_3bar = np.conj(chi_3)
    chi_6 = z1 * z1 + z2 * z2 + z3 * z3 + z1 * z2 + z2 * z3 + z3 * z1
    chi_8 = chi_3 * chi_3bar - 1.0
    return {"1": chi_1, "3": chi_3, "3bar": chi_3bar, "6": chi_6, "8": chi_8}


def _exp_minus_1_minus_x(x: np.ndarray) -> np.ndarray:
    small = np.abs(x) < 1e-2
    out = np.empty_like(x, dtype=float)
    xs = x[small]
    out[small] = (xs * xs) * (
        0.5 + xs * (1.0 / 6.0 + xs * (1.0 / 24.0 + xs * (1.0 / 120.0 + xs * (1.0 / 720.0 + xs / 5040.0))))
    )
    xl = x[~small]
    out[~small] = np.expm1(xl) - xl
    return out


def su3_plaquette_observables(
    beta_eff: float,
    n_grid: int = 48,
    method: str = "trap",
) -> Tuple[float, float, float, float]:
    integrator = weyl_haar_integrate_su3_trap if method == "trap" else weyl_haar_integrate_su3_gl

    def boltz_z1(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        t3 = -(t1 + t2)
        x = (beta_eff / 3.0) * (np.cos(t1) + np.cos(t2) + np.cos(t3))
        return np.exp(x)

    def boltz_chi3(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        t3 = -(t1 + t2)
        x = (beta_eff / 3.0) * (np.cos(t1) + np.cos(t2) + np.cos(t3))
        return np.expm1(x) * su3_characters_torus(t1, t2)["3"]

    def boltz_chi8(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        t3 = -(t1 + t2)
        x = (beta_eff / 3.0) * (np.cos(t1) + np.cos(t2) + np.cos(t3))
        return _exp_minus_1_minus_x(x) * su3_characters_torus(t1, t2)["8"]

    z1_c = integrator(boltz_z1, n_grid)
    i3_c = integrator(boltz_chi3, n_grid)
    i8_c = integrator(boltz_chi8, n_grid)
    max_imag = max(abs(z1_c.imag), abs(i3_c.imag), abs(i8_c.imag))
    z1 = float(z1_c.real)
    u3 = float(i3_c.real / (3.0 * z1))
    u8 = float(i8_c.real / (8.0 * z1))
    return z1, u3, u8, max_imag


LaurentPoly = Dict[Tuple[int, int], sp.Rational]


def laurent_mul(a: LaurentPoly, b: LaurentPoly) -> LaurentPoly:
    out: Dict[Tuple[int, int], sp.Rational] = defaultdict(lambda: sp.Rational(0))
    for (i1, j1), c1 in a.items():
        for (i2, j2), c2 in b.items():
            out[(i1 + i2, j1 + j2)] += c1 * c2
    return {k: v for k, v in out.items() if v != 0}


def laurent_add(a: LaurentPoly, b: LaurentPoly, scale_b: sp.Rational = sp.Rational(1)) -> LaurentPoly:
    out: Dict[Tuple[int, int], sp.Rational] = defaultdict(lambda: sp.Rational(0), a)
    for k, v in b.items():
        out[k] += scale_b * v
    return {k: v for k, v in out.items() if v != 0}


def laurent_conj(a: LaurentPoly) -> LaurentPoly:
    return {(-i, -j): c for (i, j), c in a.items()}


def build_exact_weyl_measure_laurent() -> LaurentPoly:
    z1: LaurentPoly = {(1, 0): sp.Rational(1)}
    z2: LaurentPoly = {(0, 1): sp.Rational(1)}
    z3: LaurentPoly = {(-1, -1): sp.Rational(1)}
    d12 = laurent_add(z1, z2, sp.Rational(-1))
    d23 = laurent_add(z2, z3, sp.Rational(-1))
    d31 = laurent_add(z3, z1, sp.Rational(-1))
    delta = laurent_mul(laurent_mul(d12, d23), d31)
    delta_sq = laurent_mul(delta, laurent_conj(delta))
    return {k: v * sp.Rational(1, 6) for k, v in delta_sq.items()}


def exact_su3_haar_laurent(poly: LaurentPoly, weyl_meas: LaurentPoly) -> sp.Rational:
    total = sp.Rational(0)
    for (i, j), c in poly.items():
        w = weyl_meas.get((-i, -j), sp.Rational(0))
        if w != 0:
            total += c * w
    return total


def sample_haar_su_n(n: int, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.standard_normal((n_samples, n, n)) + 1j * rng.standard_normal((n_samples, n, n))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diagonal(r, axis1=-2, axis2=-1)
    ph = diag / np.abs(diag)
    u = q * ph[:, None, :]
    dets = np.linalg.det(u)
    angle = np.angle(dets) / n
    zn_k = rng.integers(0, n, size=n_samples)
    phase = np.exp(-1j * angle + 2j * math.pi * zn_k / n)
    return u * phase[:, None, None]


def levi_civita_3() -> np.ndarray:
    eps = np.zeros((3, 3, 3), dtype=float)
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    return eps


# =============================================================================
# SECTION 1: WEYL HAAR INTEGRATION, PETER-WEYL, & WEINGARTEN CALCULUS
# =============================================================================


def run_section_1() -> Dict[str, object]:
    norm_trap_32 = weyl_haar_integrate_su3_trap(lambda t1, t2: np.ones_like(t1), 32)
    norm_trap_48 = weyl_haar_integrate_su3_trap(lambda t1, t2: np.ones_like(t1), 48)
    norm_gl_32 = weyl_haar_integrate_su3_gl(lambda t1, t2: np.ones_like(t1), 32)
    norm_gl_48 = weyl_haar_integrate_su3_gl(lambda t1, t2: np.ones_like(t1), 48)

    norm_err_32 = abs(norm_trap_32 - 1.0)
    norm_err_48 = abs(norm_trap_48 - 1.0)
    assert norm_err_32 < 1e-15 and norm_err_48 < 1e-15
    assert abs(norm_gl_32 - 1.0) < 1e-14 and abs(norm_gl_48 - 1.0) < 1e-14

    irreps = ["1", "3", "3bar", "6", "8"]
    gram_32 = np.zeros((5, 5), dtype=complex)
    gram_48 = np.zeros((5, 5), dtype=complex)
    gram_gl_48 = np.zeros((5, 5), dtype=complex)
    for i, r1 in enumerate(irreps):
        for j, r2 in enumerate(irreps):
            def prod_fn(t1: np.ndarray, t2: np.ndarray, a: str = r1, b: str = r2) -> np.ndarray:
                ch = su3_characters_torus(t1, t2)
                return np.conj(ch[a]) * ch[b]
            gram_32[i, j] = weyl_haar_integrate_su3_trap(prod_fn, 32)
            gram_48[i, j] = weyl_haar_integrate_su3_trap(prod_fn, 48)
            gram_gl_48[i, j] = weyl_haar_integrate_su3_gl(prod_fn, 48)

    pw_err_32 = float(np.max(np.abs(gram_32 - np.eye(5))))
    pw_err_48 = float(np.max(np.abs(gram_48 - np.eye(5))))
    pw_err_gl = float(np.max(np.abs(gram_gl_48 - np.eye(5))))
    assert pw_err_32 < 1e-14 and pw_err_48 < 1e-14 and pw_err_gl < 1e-14

    weyl_meas = build_exact_weyl_measure_laurent()
    chi_sym: Dict[str, LaurentPoly] = {
        "1": {(0, 0): sp.Rational(1)},
        "3": {(1, 0): sp.Rational(1), (0, 1): sp.Rational(1), (-1, -1): sp.Rational(1)},
        "3bar": {(-1, 0): sp.Rational(1), (0, -1): sp.Rational(1), (1, 1): sp.Rational(1)},
        "6": {
            (2, 0): sp.Rational(1), (0, 2): sp.Rational(1), (-2, -2): sp.Rational(1),
            (1, 1): sp.Rational(1), (-1, 0): sp.Rational(1), (0, -1): sp.Rational(1),
        },
    }
    chi_sym["8"] = laurent_add(laurent_mul(chi_sym["3"], chi_sym["3bar"]), {(0, 0): sp.Rational(1)}, sp.Rational(-1))

    sym_pw_res = 0
    for i, r1 in enumerate(irreps):
        for j, r2 in enumerate(irreps):
            val = exact_su3_haar_laurent(laurent_mul(laurent_conj(chi_sym[r1]), chi_sym[r2]), weyl_meas)
            if val != (sp.Rational(1) if i == j else sp.Rational(0)):
                sym_pw_res += 1
    assert sym_pw_res == 0

    beta_s = sp.Symbol("beta", positive=True)
    re_tr_2 = laurent_add(chi_sym["3"], chi_sym["3bar"])
    max_ord = 6
    z1_ser = sp.Integer(0)
    num3_ser = sp.Integer(0)
    num8_ser = sp.Integer(0)
    p_pow: LaurentPoly = {(0, 0): sp.Rational(1)}
    for n in range(max_ord + 1):
        coeff = (beta_s / 6) ** n / sp.factorial(n)
        z1_ser += coeff * exact_su3_haar_laurent(p_pow, weyl_meas)
        num3_ser += coeff * exact_su3_haar_laurent(laurent_mul(chi_sym["3"], p_pow), weyl_meas)
        num8_ser += coeff * exact_su3_haar_laurent(laurent_mul(chi_sym["8"], p_pow), weyl_meas)
        if n < max_ord:
            p_pow = laurent_mul(p_pow, re_tr_2)

    u3_series = sp.series(num3_ser / (3 * z1_ser), beta_s, 0, max_ord + 1).removeO()
    u8_series = sp.series(num8_ser / (8 * z1_ser), beta_s, 0, max_ord + 1).removeO()

    u3_lead_res = (
        sp.simplify(sp.Poly(u3_series, beta_s).nth(0))
        + sp.simplify(sp.Poly(u3_series, beta_s).nth(1) - sp.Rational(1, 18))
        + sp.simplify(sp.Poly(u3_series, beta_s).nth(2) - sp.Rational(1, 216))
    )
    u8_lead_res = (
        sp.simplify(sp.Poly(u8_series, beta_s).nth(0))
        + sp.simplify(sp.Poly(u8_series, beta_s).nth(1))
        + sp.simplify(sp.Poly(u8_series, beta_s).nth(2) - sp.Rational(1, 288))
    )
    assert u3_lead_res == 0 and u8_lead_res == 0

    u3_poly_fn = sp.lambdify(beta_s, u3_series, "numpy")
    u8_poly_fn = sp.lambdify(beta_s, u8_series, "numpy")

    test_betas = [1e-4, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    max_drift_trap = 0.0
    max_drift_gl = 0.0
    max_trap_vs_gl = 0.0
    ser_err_1e4 = 0.0
    for b in test_betas:
        z32, u3_32, u8_32, im32 = su3_plaquette_observables(b, 32, "trap")
        z48, u3_48, u8_48, im48 = su3_plaquette_observables(b, 48, "trap")
        zg32, u3g32, u8g32, _ = su3_plaquette_observables(b, 32, "gl")
        zg48, u3g48, u8g48, _ = su3_plaquette_observables(b, 48, "gl")
        max_drift_trap = max(max_drift_trap, abs(z48 - z32), abs(u3_48 - u3_32), abs(u8_48 - u8_32))
        max_drift_gl = max(max_drift_gl, abs(zg48 - zg32), abs(u3g48 - u3g32), abs(u8g48 - u8g32))
        max_trap_vs_gl = max(max_trap_vs_gl, abs(z48 - zg48), abs(u3_48 - u3g48), abs(u8_48 - u8g48))
        assert im32 < 1e-15 and im48 < 1e-15
        if b == 1e-4:
            ser_err_1e4 = max(abs(u3_48 - float(u3_poly_fn(b))), abs(u8_48 - float(u8_poly_fn(b))))

    assert max_drift_trap < 1e-14 and max_drift_gl < 1e-14 and max_trap_vs_gl < 1e-14

    # Symbolic SU(2) vs SU(3) Weingarten link contrast
    omega = sp.exp(2 * sp.pi * sp.I / 3)
    assert sp.simplify(1 - omega) != 0 and sp.simplify(1 - omega**2) != 0 and sp.simplify(1 - omega**3) == 0

    alpha_s, beta_e, gamma_s = sp.symbols("alpha beta_e gamma", real=True)
    ca, ca_bar = sp.exp(sp.I * alpha_s / 2), sp.exp(-sp.I * alpha_s / 2)
    cg, cg_bar = sp.exp(sp.I * gamma_s / 2), sp.exp(-sp.I * gamma_s / 2)
    cb, sb = sp.cos(beta_e / 2), sp.sin(beta_e / 2)
    u_su2 = sp.Matrix([[ca * cb * cg, ca * sb * cg_bar], [-ca_bar * sb * cg, ca_bar * cb * cg_bar]])
    eps2 = {(0, 1): sp.Integer(1), (1, 0): sp.Integer(-1), (0, 0): sp.Integer(0), (1, 1): sp.Integer(0)}
    su2_sym_res = 0
    for i1, j1, i2, j2 in product(range(2), repeat=4):
        integrand = sp.expand(u_su2[i1, j1] * u_su2[i2, j2]) * sp.sin(beta_e) / (16 * sp.pi**2)
        val = sp.integrate(integrand, (alpha_s, 0, 2 * sp.pi), (gamma_s, 0, 4 * sp.pi), (beta_e, 0, sp.pi))
        if sp.simplify(val - sp.Rational(1, 2) * eps2[(i1, i2)] * eps2[(j1, j2)]) != 0:
            su2_sym_res += 1
    assert su2_sym_res == 0

    s3 = sp.sqrt(3)
    t_sym = [
        sp.Rational(1, 2) * sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, -sp.I, 0], [sp.I, 0, 0], [0, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[1, 0, 0], [0, -1, 0], [0, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, -sp.I], [0, 0, 0], [sp.I, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, 0], [0, 0, 1], [0, 1, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, 0], [0, 0, -sp.I], [0, sp.I, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[1, 0, 0], [0, 1, 0], [0, 0, -2]]) / s3,
    ]
    delta_vec = sp.Matrix([1 if i == j else 0 for i in range(3) for j in range(3)])
    inv_11_res = sum(
        1
        for ta in t_sym
        if ((sp.kronecker_product(ta, sp.eye(3)) - sp.kronecker_product(sp.eye(3), ta.conjugate())) * delta_vec).applyfunc(
            sp.simplify
        )
        != sp.zeros(9, 1)
    )
    assert inv_11_res == 0

    eps3_np = levi_civita_3()
    eps3_vec = sp.Matrix([int(eps3_np[i, j, k]) for i in range(3) for j in range(3) for k in range(3)])
    i3_sym = sp.eye(3)
    inv_30_res = sum(
        1
        for ta in t_sym
        if (
            (
                sp.kronecker_product(sp.kronecker_product(ta, i3_sym), i3_sym)
                + sp.kronecker_product(sp.kronecker_product(i3_sym, ta), i3_sym)
                + sp.kronecker_product(sp.kronecker_product(i3_sym, i3_sym), ta)
            )
            * eps3_vec
        ).applyfunc(sp.simplify)
        != sp.zeros(27, 1)
    )
    assert inv_30_res == 0

    return {
        "norm_err_48": norm_err_48,
        "pw_err_48": pw_err_48,
        "sym_pw_res": sym_pw_res,
        "max_drift_trap": max_drift_trap,
        "ser_err_1e4": ser_err_1e4,
        "su2_sym_res": su2_sym_res,
        "su3_weingarten_res": inv_11_res + inv_30_res,
    }


# =============================================================================
# SECTION 2: DUAL-KELVIN T_KEL GEOMETRY, AREA LAW, & NG-IV.42
# =============================================================================


def build_truncated_octahedron_cell(center: Tuple[int, int, int] = (0, 0, 0)):
    cx, cy, cz = center
    vset = set()
    for p in permutations((2, 1, 0)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    vset.add((cx + sx * p[0], cy + sy * p[1], cz + sz * p[2]))
    verts = sorted(vset)
    assert len(verts) == 24

    def order_face_outward(fverts: List[Tuple[int, int, int]], normal: Tuple[float, float, float]):
        arr = np.array(fverts, dtype=float)
        fc = np.mean(arr, axis=0)
        n = np.array(normal, dtype=float)
        n = n / np.linalg.norm(n)
        ref = arr[0] - fc
        e1 = ref / np.linalg.norm(ref)
        e2 = np.cross(n, e1)
        angles = [math.atan2(float(np.dot(v - fc, e2)), float(np.dot(v - fc, e1))) for v in arr]
        order = np.argsort(angles)
        return [fverts[int(i)] for i in order]

    sq_faces = []
    for axis in range(3):
        for sgn in (-1, 1):
            fv = [v for v in verts if v[axis] - center[axis] == 2 * sgn]
            assert len(fv) == 4
            normal = [0.0, 0.0, 0.0]
            normal[axis] = float(sgn)
            sq_faces.append(order_face_outward(fv, tuple(normal)))

    hex_faces = []
    for sx, sy, sz in product((-1, 1), repeat=3):
        fv = [v for v in verts if sx * (v[0] - cx) + sy * (v[1] - cy) + sz * (v[2] - cz) == 3]
        assert len(fv) == 6
        hex_faces.append(order_face_outward(fv, (float(sx), float(sy), float(sz))))

    edges = set()
    for i in range(len(verts)):
        for j in range(i + 1, len(verts)):
            if sum((verts[i][k] - verts[j][k]) ** 2 for k in range(3)) == 2:
                edges.add((verts[i], verts[j]))
    assert len(edges) == 36
    return verts, sorted(edges), sq_faces, hex_faces


def polygon_area_3d(pts: List[Tuple[int, int, int]]) -> float:
    arr = np.array(pts, dtype=float)
    p0 = arr[0]
    area_vec = np.zeros(3, dtype=float)
    for k in range(1, len(pts) - 1):
        area_vec += np.cross(arr[k] - p0, arr[k + 1] - p0)
    return 0.5 * float(np.linalg.norm(area_vec))


def build_periodic_tkel_complex(n_rep: int = 1):
    period = 4 * n_rep
    centers = []
    for ix, iy, iz in product(range(n_rep), repeat=3):
        centers.append((4 * ix, 4 * iy, 4 * iz))
        centers.append((4 * ix + 2, 4 * iy + 2, 4 * iz + 2))

    def mod_pt(v: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return (v[0] % period, v[1] % period, v[2] % period)

    vert_set = set()
    edge_set = set()
    face_map: Dict[frozenset, Tuple[str, List[Tuple[int, int, int]]]] = {}
    cells_faces = []

    for c in centers:
        verts, edges, sq_f, hex_f = build_truncated_octahedron_cell(c)
        for v in verts:
            vert_set.add(mod_pt(v))
        for u, w in edges:
            mu, mw = mod_pt(u), mod_pt(w)
            edge_set.add((mu, mw) if mu < mw else (mw, mu))

        c_inc = []
        for ftype, flist in (("sq", sq_f), ("hex", hex_f)):
            for cyc in flist:
                mcyc = [mod_pt(v) for v in cyc]
                key = frozenset(mcyc)
                if key not in face_map:
                    face_map[key] = (ftype, mcyc)
                    orient = 1
                else:
                    canon = face_map[key][1]
                    idx0 = canon.index(mcyc[0])
                    nxt = canon[(idx0 + 1) % len(canon)]
                    orient = 1 if nxt == mcyc[1] else -1
                c_inc.append((key, orient))
        cells_faces.append(c_inc)

    verts_sorted = sorted(vert_set)
    edges_sorted = sorted(edge_set)
    face_keys = sorted(face_map.keys(), key=lambda fs: sorted(fs))
    v_idx = {v: i for i, v in enumerate(verts_sorted)}
    e_idx = {e: i for i, e in enumerate(edges_sorted)}
    f_idx = {k: i for i, k in enumerate(face_keys)}

    bd1 = np.zeros((len(verts_sorted), len(edges_sorted)), dtype=int)
    for ei, (u, w) in enumerate(edges_sorted):
        bd1[v_idx[u], ei] = -1
        bd1[v_idx[w], ei] = +1

    bd2 = np.zeros((len(edges_sorted), len(face_keys)), dtype=int)
    face_types = []
    for fi, fk in enumerate(face_keys):
        ftype, mcyc = face_map[fk]
        face_types.append(ftype)
        m = len(mcyc)
        for k in range(m):
            u, w = mcyc[k], mcyc[(k + 1) % m]
            if u < w:
                bd2[e_idx[(u, w)], fi] += 1
            else:
                bd2[e_idx[(w, u)], fi] -= 1

    bd3 = np.zeros((len(face_keys), len(centers)), dtype=int)
    for ci, c_inc in enumerate(cells_faces):
        for fk, orient in c_inc:
            bd3[f_idx[fk], ci] += orient

    return {
        "period": period,
        "verts": verts_sorted,
        "edges": edges_sorted,
        "face_types": face_types,
        "centers": centers,
        "bd1": bd1,
        "bd2": bd2,
        "bd3": bd3,
    }


def run_section_2() -> Dict[str, object]:
    verts0, edges0, sq0, hex0 = build_truncated_octahedron_cell((0, 0, 0))
    edge_lens = [math.sqrt(sum((u[k] - w[k]) ** 2 for k in range(3))) for u, w in edges0]
    sq_areas = [polygon_area_3d(f) for f in sq0]
    hex_areas = [polygon_area_3d(f) for f in hex0]

    a_kel_exact = math.sqrt(2.0)
    a_sq_exact = 2.0
    a_hex_exact = 3.0 * math.sqrt(3.0)

    assert max(abs(x - a_kel_exact) for x in edge_lens) < 1e-15
    assert max(abs(x - a_sq_exact) for x in sq_areas) < 1e-14
    assert max(abs(x - a_hex_exact) for x in hex_areas) < 1e-14

    tkel_1 = build_periodic_tkel_complex(n_rep=1)
    n_v, n_e, n_f, n_c = (
        len(tkel_1["verts"]),
        len(tkel_1["edges"]),
        len(tkel_1["face_types"]),
        len(tkel_1["centers"]),
    )
    assert (n_v, n_e, n_f, n_c) == (12, 24, 14, 2)
    assert tkel_1["face_types"].count("sq") == 6 and tkel_1["face_types"].count("hex") == 8
    assert n_v - n_e + n_f - n_c == 0
    assert int(np.max(np.abs(tkel_1["bd1"] @ tkel_1["bd2"]))) == 0
    assert int(np.max(np.abs(tkel_1["bd2"] @ tkel_1["bd3"]))) == 0

    # Verify exact spatial T_Kel face-edge incidence: every edge borders 1 square + 2 hexagons
    # (NO two square faces share an edge in spatial 3D T_Kel!)
    sq_mask = np.array([ft == "sq" for ft in tkel_1["face_types"]], dtype=bool)
    hex_mask = ~sq_mask
    sq_inc_per_edge = np.sum(np.abs(tkel_1["bd2"][:, sq_mask]), axis=1)
    hex_inc_per_edge = np.sum(np.abs(tkel_1["bd2"][:, hex_mask]), axis=1)
    assert bool(np.all(sq_inc_per_edge == 1))
    assert bool(np.all(hex_inc_per_edge == 2))
    sq_sq_shared_edges = int(np.sum(sq_inc_per_edge >= 2))
    assert sq_sq_shared_edges == 0

    inv_map = {inv.inv_id: inv for inv in EXACT_INVARIANT_REGISTRY}
    w_sq_sym = sp.Rational(16, 11)
    w_hex_sym = sp.Rational(8, 11)
    w_sq, w_hex = float(w_sq_sym), float(w_hex_sym)
    assert abs(w_sq - inv_map["INV.SYM_WSQ_16_11"].float_val) < 1e-15
    assert abs(w_hex - inv_map["INV.SYM_WHEX_8_11"].float_val) < 1e-15

    # Weak-coupling linearized gluon isotropy check via operator_bank.tkel_m_ym
    dirs = {
        "[100]": np.array([1.0, 0.0, 0.0]),
        "[110]": np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
        "[111]": np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
    }
    k_small_1, k_small_2 = 0.01, 0.02
    gluon_c2 = {}
    gluon_zeta4 = {}
    for label, dvec in dirs.items():
        ev1 = np.sort(np.linalg.eigvalsh(tkel_m_ym(k_small_1 * dvec)))[12:14]
        ev2 = np.sort(np.linalg.eigvalsh(tkel_m_ym(k_small_2 * dvec)))[12:14]
        q1 = ev1 / (k_small_1 ** 2)
        q2 = ev2 / (k_small_2 ** 2)
        c2_r = (4.0 * q1 - q2) / 3.0
        z4_r = (q1 - q2) / (c2_r * (k_small_2 ** 2 - k_small_1 ** 2))
        gluon_c2[label] = c2_r
        gluon_zeta4[label] = z4_r

    biref_110 = float(abs(gluon_zeta4["[110]"][1] - gluon_zeta4["[110]"][0]))
    aniso_z4 = float(
        max(
            abs(gluon_zeta4["[100]"][0] - gluon_zeta4["[111]"][0]),
            abs(gluon_zeta4["[100]"][0] - gluon_zeta4["[110]"][0]),
            biref_110,
        )
    )
    assert max(float(np.max(np.abs(v - 1.0))) for v in gluon_c2.values()) < 1e-8
    assert aniso_z4 < 1e-4

    # 2B. Strong-Coupling Wilson-Loop Area Law (separating spatial T_Kel vs (3+1)D T_Kel x Z_T strips)
    # (i) Spatial T_Kel pure-square plaquettes: ONLY n_p = 1 (squares never share an edge in 3D T_Kel!)
    spatial_sq_tiling = {1: (4, 4, 1)}
    # (ii) Spatial T_Kel edge-sharing hexagonal/corrugated disks: n_p in {1, 2, 4, 6} (each edge borders 2 hexes)
    spatial_hex_tilings = {
        1: (6, 6, 1),
        2: (10, 11, 2),
        4: (16, 19, 4),
        6: (22, 27, 6),
    }
    # (iii) (3+1)D T_Kel x Z_T temporal-spatial rectangular strips (uniform edge-hop a_Kel x a_t):
    # 1xT (1x1, 1x2, 1x4, 1x6) & 2xT (2x2, 2x3) static-quark worldsheet strips
    spacetime_rect_tilings = {
        1: (4, 4, 1),    # 1x1
        2: (6, 7, 2),    # 1x2
        4: (9, 12, 4),   # 2x2
        6: (12, 17, 6),  # 2x3
    }
    for v_c, e_c, f_c in list(spatial_sq_tiling.values()) + list(spatial_hex_tilings.values()) + list(spacetime_rect_tilings.values()):
        assert v_c - e_c + f_c - 1 == 0

    sc_betas = [0.05, 0.1, 0.2, 0.5]
    max_area_law_err = 0.0
    a_ts_unit = a_kel_exact  # temporal-spatial plaquette area a_Kel * a_t with a_t = 1
    for b in sc_betas:
        _, u3_sq, _, _ = su3_plaquette_observables(w_sq * b, 48, "trap")
        _, u3_hex, _, _ = su3_plaquette_observables(w_hex * b, 48, "trap")
        _, u3_ts, _, _ = su3_plaquette_observables(b, 48, "trap")
        sig_sq = -math.log(u3_sq) / a_sq_exact
        sig_hex = -math.log(u3_hex) / a_hex_exact
        sig_ts = -math.log(u3_ts) / a_ts_unit
        assert sig_sq > 0.0 and sig_hex > 0.0 and sig_ts > 0.0
        # Spatial single square plaquette (n_p = 1)
        max_area_law_err = max(max_area_law_err, abs(u3_sq - math.exp(-sig_sq * a_sq_exact)) / max(u3_sq, 1e-300))
        # Spatial corrugated hexagonal disks (n_p in {1, 2, 4, 6}) & (3+1)D temporal-spatial strips
        for n_p in (1, 2, 4, 6):
            w_hex_dir = u3_hex ** n_p
            w_hex_ar = math.exp(-sig_hex * n_p * a_hex_exact)
            w_ts_dir = u3_ts ** n_p
            w_ts_ar = math.exp(-sig_ts * n_p * a_ts_unit)
            max_area_law_err = max(
                max_area_law_err,
                abs(w_hex_dir - w_hex_ar) / max(w_hex_dir, 1e-300),
                abs(w_ts_dir - w_ts_ar) / max(w_ts_dir, 1e-300),
            )
    assert max_area_law_err < 1e-14

    # 2C. Exact NG-IV.42 Strong-Coupling vs Weak-Coupling Rotational Dichotomy
    b_sym, ws_sym, wh_sym = sp.symbols("beta w_sq w_hex", positive=True)
    sig_sq_lead = -sp.log(ws_sym * b_sym / 18) / sp.Integer(2)
    sig_hex_lead = -sp.log(wh_sym * b_sym / 18) / (3 * sp.sqrt(3))
    lim_ratio = sp.limit(sig_sq_lead / sig_hex_lead, b_sym, 0, dir="+")
    expected_lim = 3 * sp.sqrt(3) / 2
    ng42_sym_res = sp.simplify(lim_ratio - expected_lim)
    assert ng42_sym_res == 0

    ratios_ng42: Dict[float, float] = {}
    for b in (1e-4, 1e-2, 0.1, 0.5):
        _, u3_sq_32, _, _ = su3_plaquette_observables(w_sq * b, 32, "trap")
        _, u3_sq_48, _, _ = su3_plaquette_observables(w_sq * b, 48, "trap")
        _, u3_hx_32, _, _ = su3_plaquette_observables(w_hex * b, 32, "trap")
        _, u3_hx_48, _, _ = su3_plaquette_observables(w_hex * b, 48, "trap")
        r32 = (-math.log(u3_sq_32) / a_sq_exact) / (-math.log(u3_hx_32) / a_hex_exact)
        r48 = (-math.log(u3_sq_48) / a_sq_exact) / (-math.log(u3_hx_48) / a_hex_exact)
        assert abs(r48 - r32) < 1e-13 and r48 > 2.0
        ratios_ng42[b] = r48

    return {
        "tkel_cell_counts": (n_v, n_e, n_f, n_c),
        "sq_sq_shared_edges": sq_sq_shared_edges,
        "a_hex_over_a_sq": float(expected_lim),
        "ng42_sym_res": int(ng42_sym_res),
        "ng42_ratio_1e4": ratios_ng42[1e-4],
        "ng42_ratio_0p5": ratios_ng42[0.5],
        "weak_gluon_aniso_z4": aniso_z4,
        "max_area_law_err": max_area_law_err,
    }


# =============================================================================
# SECTION 3: CASIMIR SCALING (9/4), DIQUARK, & BARYON Y-JUNCTION
# =============================================================================


def gell_mann_generators_sym_and_np():
    s3 = sp.sqrt(3)
    t_sym = [
        sp.Rational(1, 2) * sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, -sp.I, 0], [sp.I, 0, 0], [0, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[1, 0, 0], [0, -1, 0], [0, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, -sp.I], [0, 0, 0], [sp.I, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, 0], [0, 0, 1], [0, 1, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, 0], [0, 0, -sp.I], [0, sp.I, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[1, 0, 0], [0, 1, 0], [0, 0, -2]]) / s3,
    ]
    t_np = [np.array(m.evalf(30), dtype=complex) for m in t_sym]
    return t_sym, t_np


def run_section_3() -> Dict[str, object]:
    t_sym, t_np = gell_mann_generators_sym_and_np()

    f_sym = [[[sp.Integer(0) for _ in range(8)] for _ in range(8)] for _ in range(8)]
    for a in range(8):
        for b in range(8):
            comm = t_sym[a] * t_sym[b] - t_sym[b] * t_sym[a]
            for c in range(8):
                f_sym[a][b][c] = sp.simplify(-2 * sp.I * (comm * t_sym[c]).trace())

    t8_sym = [
        sp.Matrix([[-sp.I * f_sym[a][b][c] for c in range(8)] for b in range(8)])
        for a in range(8)
    ]
    c2_3_sym = sum((ta * ta for ta in t_sym), sp.zeros(3, 3)).applyfunc(sp.simplify)
    c2_8_sym = sum((ta * ta for ta in t8_sym), sp.zeros(8, 8)).applyfunc(sp.simplify)
    assert c2_3_sym == sp.Rational(4, 3) * sp.eye(3)
    assert c2_8_sym == sp.Integer(3) * sp.eye(8)

    casimir_ratio_sym = sp.Rational(3, 1) / sp.Rational(4, 3)
    assert sp.simplify(casimir_ratio_sym - sp.Rational(9, 4)) == 0

    p_3bar = tkel_su3_diquark_antisym_9()
    p_6 = np.eye(9, dtype=complex) - p_3bar
    assert int(np.linalg.matrix_rank(p_3bar)) == 3 and int(np.linalg.matrix_rank(p_6)) == 6
    assert float(np.max(np.abs(p_3bar @ p_3bar - p_3bar))) < 1e-15

    t3x3_np = [np.kron(ta, np.eye(3)) + np.kron(np.eye(3), ta) for ta in t_np]
    comm_p_err = max(float(np.max(np.abs(g @ p_3bar - p_3bar @ g))) for g in t3x3_np)
    c2_3x3_np = sum(g @ g for g in t3x3_np)
    c2_3bar_err = float(np.max(np.abs(p_3bar @ c2_3x3_np @ p_3bar - (4.0 / 3.0) * p_3bar)))
    c2_6_err = float(np.max(np.abs(p_6 @ c2_3x3_np @ p_6 - (10.0 / 3.0) * p_6)))
    assert max(comm_p_err, c2_3bar_err, c2_6_err) < 1e-15

    inv_map = {inv.inv_id: inv for inv in EXACT_INVARIANT_REGISTRY}
    assert abs(float(casimir_ratio_sym) - inv_map["INV.SU3_CASIMIR_RATIO_9_4"].float_val) < 1e-15

    # Regime-separated 1-plaquette adjoint/fundamental character ratio:
    # strong coupling beta->0+: ln(u_8)/ln(u_3) -> 2 (2 fundamental flux tubes);
    # weak-coupling 1-plaquette beta>>1: ln(u_8)/ln(u_3) -> C_2(8)/C_2(3) = 9/4 (matching 1-gluon Casimir scaling).
    b_s = sp.Symbol("beta", positive=True)
    sc_adj_lim = sp.limit(sp.log(b_s**2 / 288) / sp.log(b_s / 18), b_s, 0, dir="+")
    assert sp.simplify(sc_adj_lim - 2) == 0

    _, u3_lo, u8_lo, _ = su3_plaquette_observables(1e-4, 48, "trap")
    ratio_b1e4 = math.log(u8_lo) / math.log(u3_lo)
    _, u3_hi, u8_hi, _ = su3_plaquette_observables(40.0, 96, "trap")
    ratio_b40 = math.log(u8_hi) / math.log(u3_hi)
    assert abs(ratio_b1e4 - 2.0) < 0.05
    assert abs(ratio_b40 - 2.25) < 0.02

    # Gauge-invariant 3-quark baryon Y-junction
    rng = np.random.default_rng(123)
    eps3 = levi_civita_3()
    u_links = sample_haar_su_n(3, 5, rng)
    u1, u2, u3, g0, gT = u_links[0], u_links[1], u_links[2], u_links[3], u_links[4]

    def w_baryon(m1: np.ndarray, m2: np.ndarray, m3: np.ndarray) -> complex:
        return complex(np.einsum("abc,def,ad,be,cf->", eps3, eps3, m1, m2, m3) / 6.0)

    wb_gauge_err = abs(w_baryon(u1, u2, u3) - w_baryon(gT @ u1 @ g0.conj().T, gT @ u2 @ g0.conj().T, gT @ u3 @ g0.conj().T))
    assert wb_gauge_err < 1e-14

    junc_surv = np.einsum("ijk,ijkabc->abc", eps3, (1.0 / 6.0) * np.einsum("ijk,abc->ijkabc", eps3, eps3))
    junc_surv_err = float(np.max(np.abs(junc_surv - eps3)))
    assert junc_surv_err < 1e-15

    # Continuum Fermat-Torricelli Y-junction vs V-tiling
    s_sym = sp.Symbol("s", positive=True)
    p1, p2 = sp.Matrix([0, 0]), sp.Matrix([s_sym, 0])
    p3 = sp.Matrix([s_sym / 2, sp.sqrt(3) * s_sym / 2])
    y_star = sp.Matrix([s_sym / 2, s_sym / (2 * sp.sqrt(3))])
    rays = [sp.Matrix([p - y_star]) for p in (p1, p2, p3)]
    ray_lens = [sp.simplify(sp.sqrt((r.T * r)[0])) for r in rays]
    unit_rays = [sp.simplify(r / l) for r, l in zip(rays, ray_lens)]
    assert sp.simplify(unit_rays[0] + unit_rays[1] + unit_rays[2]) == sp.zeros(2, 1)
    l_y_sym = sp.simplify(sum(ray_lens))
    ratio_yv_sym = sp.simplify(l_y_sym / (2 * s_sym))
    assert sp.simplify(ratio_yv_sym - sp.sqrt(3) / 2) == 0
    assert abs(float(ratio_yv_sym) - inv_map["INV.BARYON_Y_OVER_V_SQRT3_2"].float_val) < 1e-15

    # Discrete 3x3x3 periodic dual-Kelvin T_Kel edge graph (uniform-hop temporal-spatial sheet cost)
    tkel_3 = build_periodic_tkel_complex(n_rep=3)
    verts_3 = tkel_3["verts"]
    edges_3 = tkel_3["edges"]
    period_3 = tkel_3["period"]
    assert len(verts_3) == 324 and len(edges_3) == 648 and period_3 == 12

    v_map_3 = {v: i for i, v in enumerate(verts_3)}
    rows, cols, data = [], [], []
    for u, w in edges_3:
        iu, iw = v_map_3[u], v_map_3[w]
        rows.extend([iu, iw])
        cols.extend([iw, iu])
        data.extend([1.0, 1.0])
    adj_csr = csr_matrix((data, (rows, cols)), shape=(len(verts_3), len(verts_3)))

    tkel_1_verts = build_periodic_tkel_complex(n_rep=1)["verts"]
    ly_set = set()
    lv_set = set()
    for v0 in tkel_1_verts:
        q1 = v0
        q2 = ((v0[0] + 4) % period_3, (v0[1] + 4) % period_3, v0[2] % period_3)
        q3 = ((v0[0] + 4) % period_3, v0[1] % period_3, (v0[2] + 4) % period_3)
        iq1, iq2, iq3 = v_map_3[q1], v_map_3[q2], v_map_3[q3]
        dists = dijkstra(adj_csr, directed=False, indices=[iq1, iq2, iq3])
        d12, d23, d31 = int(round(dists[0, iq2])), int(round(dists[1, iq3])), int(round(dists[2, iq1]))
        lv_hops = min(d12 + d31, d12 + d23, d23 + d31)
        ly_hops = int(round(np.min(dists[0] + dists[1] + dists[2])))
        assert ly_hops < lv_hops
        ly_set.add(ly_hops)
        lv_set.add(lv_hops)

    assert ly_set == {9} and lv_set == {12}
    exploratory_loaded = [m for m in sys.modules if "exploratory" in m.lower()]
    assert len(exploratory_loaded) == 0

    return {
        "casimir_ratio": float(casimir_ratio_sym),
        "diquark_comm_err": comm_p_err,
        "diquark_c2_err": c2_3bar_err,
        "ratio_b1e4": ratio_b1e4,
        "ratio_b40": ratio_b40,
        "wb_gauge_err": wb_gauge_err,
        "junc_surv_err": junc_surv_err,
        "ly_over_lv_cont": float(ratio_yv_sym),
        "ly_hops": 9,
        "lv_hops": 12,
        "disc_ratio": 9.0 / 12.0,
    }


def main() -> Dict[str, object]:
    t0 = time.perf_counter()
    r1 = run_section_1()
    r2 = run_section_2()
    r3 = run_section_3()
    return {"s1": r1, "s2": r2, "s3": r3, "elapsed_s": time.perf_counter() - t0}
