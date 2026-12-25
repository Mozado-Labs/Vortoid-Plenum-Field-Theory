r"""VPFT Round 150 Dual-Track Verifier (`L1.1.12` & `L1.1.12a_NOGO`, Pathways A & B, Core Lean 4 §132):
Exact Infinite-Volume `2D_4^*` Schwinger-Bessel Series + `B_4` Weyl-Orbit 2-Loop Sunsets,
`T_Vor` Global `p`-Refined `H^1` / `H(curl)` / Dual `H^1` & Bey 1-to-8 Uniform `h`-Refined
Variational Sandwiches (Exact Analytic `u_rms` + Upgraded `GL(5/6/8)` Quadrature),
and Transparent `Round 50 -> Round 62 -> Round 100` `a_UV` Provenance Audit.
====================================================================================================
Strict Schema v1.2 C-01 Dual-Track Quarantine:
  - Guard 0: Self-AST audit verifying zero forbidden imports (`_round*`, `dag_round*`, `exp_*`,
    `scratchpad`, `torch`, `cupy`), zero `_IMP_*` or empirical float literal leaks in pure-BU
    functions, zero retired tokens, lazy `src/pft5/__init__.py` isolation, and Core Lean 4 §132
    declaration / zero-`sorry` / zero-`Classical.choice` / `#print axioms >= 140` presence.
  - Pillars 1, 2, and 3 (`L1.1.12` `CERTIFIED_BU` & `L1.1.12a_NOGO` `NOGO_PROVED`) are 100%
    dimensionless, zero-postulate, pure bottom-up (zero GeV/PDG/CODATA/Planck literals).
  - Pillar 4 (strictly quarantined in `L5.2.24b_EFT` clause 12) audits Pathway B against the
    archived `DC-05` NVIDIA L4 manifest (`+1.170e-4` rel `J_sun(0)` finite-volume drift fix) and
    runs the full 3-loop SM/PGJ + Weinberg-Hall + 2L TI + Sirlin/ACFW `M_W` + 2L gauge Riccati
    `f_EW` readout across all Pathway A prescriptions, decisively falsifying naive `sqrt(sg*sc)`.
  - Read-only provenance audit: inspects frozen `_round50`, `_round62`, and `_round100` via
    `Path.read_text()` (ZERO imports!) without retroactively modifying any frozen node or module.

STANDALONE VERIFIER: Never import this module in `src/pft5/__init__.py`.
"""
from __future__ import annotations

import ast
import json
import math
import re
import time
from collections import Counter, deque
from itertools import permutations, product
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import Voronoi
from scipy.special import ive
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
INIT_PY = PROJECT_ROOT / "src" / "pft5" / "__init__.py"
LEAN4_R150_DECL = (
    "exact_2d4star_schwinger_bessel_weyl_orbit_and_tvor_hcurl_variational_sandwich_structural_closure"
)

# Exact pure-BU 2D_4^* lattice & frozen-spine dimensionless constants (zero empirical units)
_SQRT8_BU: float = math.sqrt(8.0)
_A_COEFF_BU: float = _SQRT8_BU / 6.0
_B_COEFF_BU: float = 4.0 * _SQRT8_BU / 3.0
_LAM1_DISP_BU: float = 4.54208796
_CPORT_FSI_BU: float = 0.631623
_PERIOD_TVOR_BU: int = 4
_V_REF_DISP_BU = np.array(
    [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 2.0, 2.0], [2.0, -2.0, 2.0]],
    dtype=float,
)
_D2_PERMS_BU: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (1, 0, 3, 2),
    (2, 3, 0, 1),
    (3, 2, 1, 0),
)

# Pure-BU 1L/2L/3L gauge beta tensors (GUT-normalized U(1), SU(2)_L, SU(3)_c / SU(4), SU(2)_L, SU(2)_R)
_C1_0_2D4_SYM_BU: float = 0.100474
_C1_M1_2D4_SYM_BU: float = -0.030427
_C2_OVER_C1_SU4_F07_BU: float = 0.05323747770936555
_G_RHO_KSRF_BU: float = math.pi * math.sqrt(2.0)
_B1_PS_BU = np.array([2.5, 17.0 / 6.0, 9.5], dtype=float)
_B2_PS_BU = np.array(
    [[424.5, 4.5, 76.5], [22.5, 94.0 + 1.0 / 3.0, 6.0], [382.5, 6.0, 281.0]], dtype=float
)
_B1_INT_BU = np.array([4.9, 13.0 / 6.0, -3.0], dtype=float)
_B2_INT_BU = np.array(
    [[4.34, 4.5, 8.8], [1.5, 86.0 + 1.0 / 6.0, 12.0], [1.1, 4.5, 70.0]], dtype=float
)
_B1_SM_BU = np.array([4.1, -19.0 / 6.0, -7.0], dtype=float)
_B2_SM_BU = np.array(
    [[3.98, 2.7, 8.8], [0.9, 5.0 + 5.0 / 6.0, 12.0], [1.1, 4.5, -26.0]], dtype=float
)
_C_TOP_SM_BU = np.array([1.7, 1.5, 2.0], dtype=float)

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARKS (PILLAR 4 ONLY — NEVER USED IN PILLARS 1-3)
# =============================================================================

_IMP_ROUND150_BENCHMARKS: Dict[str, Any] = {
    "MANIFEST_REL_PATH": "scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json",
    "E_PL_GEV": 1.220890e19,
    "M_Z_GEV": 91.1876,
    "M_W_PDG_GEV": 80.3692,
    "M_W_PDG_ERR_GEV": 0.0133,
    "M_H_GEV": 125.20,
    "M_T_POLE_GEV": 172.69,
    "V_EW_GEV": 246.21965,
    "G_F_GEV_M2": 1.1663788e-5,
    "ALPHA_EM_CODATA_INV": 137.035999084,
    "SIN2_TW_MSBAR_PDG": 0.23122,
    "ALPHA_S_MZ_PDG": 0.1179,
    "DELTA_ALPHA_HAD5": 0.02766,
    "DELTA_ALPHA_TOP": -0.00007,
    "M_E_GEV": 0.00051099895,
    "M_MU_GEV": 0.1056583755,
    "M_TAU_GEV": 1.77686,
    "M_PS_GEV": 1.0306e15,
    "M_INT_GEV": 10.0**7.5,
    "F_EW_STAR_GEV": 1606.77,
    "L5228_DT_FERM_PHYS": 0.13295533712714702,
}

_RETIRED_TOKENS: Tuple[str, ...] = (
    "sigma_dilaton",
    "u_mu_JB_comoving",
    "X_a_bare_Kn_penalty",
    "psi_duplicate_scalar",
    "G_P_incomplete_2skeleton",
    "eta_em_linear_horn_tilt",
    "bare_R_times_r_without_h_bridge",
)

_PURE_BU_FUNC_NAMES: Tuple[str, ...] = (
    "_c_nm_table_bu",
    "_heat_kernel_bessel_bu",
    "_heat_kernel_batch_bessel_bu",
    "_heat_kernel_origin_asymp_bu",
    "_integral_origin_exact_bu",
    "_generate_2d4star_orbits_bu",
    "_compute_green_orbits_exact_bu",
    "_solve_coupled_pitch_2l_bu",
    "_cpu_2d4star_fft_sun0_bu",
    "_build_tvor_12cell_24port_bu",
    "_tet_gl_rule_bu",
    "_build_compact_beltrami_eval_bu",
    "_eval_beltrami_compact_bu",
    "_bey_subdivide_once_bu",
    "_build_periodic_topology_bu",
    "_solve_h1_dense_bu",
    "_solve_hcurl_dense_bu",
    "_solve_h1_sparse_bu",
    "_solve_hcurl_n11_fast_bu",
    "_solve_hcurl_n12_sparse_bu",
    "_bergman_milton_bounds_bu",
    "_horn_a0_dec_bu",
    "run_pillar1_exact_sympy_proofs_bu",
    "_run_block_a_pathway_b_2d4star_bu",
    "_run_block_b_pathway_a_tvor_pref_bu",
    "_run_block_c_pathway_a_hrefined_bu",
    "run_pillar2_pathway_b_and_pathway_a_bu",
    "_audit_r50_r62_r100_provenance_readonly_bu",
    "run_pillar3_sharp_nogo_milestones_bu",
)


# =============================================================================
# GUARD 0: C-01 DUAL-TRACK AST QUARANTINE & CORE LEAN 4 §132 AUDIT
# =============================================================================


def _strip_lean_comments_bu(text: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
    return "\n".join(ln for ln in no_block.splitlines() if not ln.lstrip().startswith("--"))


def audit_round150_c01_ast_quarantine() -> Dict[str, Any]:
    """AST-audit pure-BU functions for zero forbidden imports, _IMP_ leaks, literals, or retired tokens."""
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    forbidden_tokens = ("_round", "dag_round", "exp_", "scratchpad", "torch", "cupy")
    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in forbidden_tokens):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(tok in mod for tok in forbidden_tokens):
                forbidden_import_hits.append(mod)

    func_map: Dict[str, ast.FunctionDef] = {
        n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
    }
    emp_vals = {
        float(v)
        for k, v in _IMP_ROUND150_BENCHMARKS.items()
        if isinstance(v, (int, float)) and not k.endswith(("_ERR", "_TOL"))
    }
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    for fname in _PURE_BU_FUNC_NAMES:
        fn = func_map.get(fname)
        if fn is None:
            imp_leak_hits.append(f"MISSING:{fname}")
            continue
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and "_IMP_" in sub.id:
                imp_leak_hits.append(f"{fname}:{sub.id}")
            if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = sub.value
                for ev in emp_vals:
                    if ev != 0.0 and abs(val - ev) <= 1.0e-9 * abs(ev):
                        literal_leak_hits.append(f"{fname}:{val}=={ev}")

    retired_hits: List[str] = []
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_RETIRED_TOKENS"
        ):
            continue
        seg = ast.get_source_segment(src_text, node) or ""
        for tok in _RETIRED_TOKENS:
            if tok in seg:
                retired_hits.append(tok)

    init_text = INIT_PY.read_text(encoding="utf-8")
    init_lazy_ok = ("_round150" not in init_text) and ("dag_round150" not in init_text)

    quarantine_passed = bool(
        not forbidden_import_hits
        and not imp_leak_hits
        and not literal_leak_hits
        and not retired_hits
        and init_lazy_ok
    )
    return {
        "quarantine_passed": quarantine_passed,
        "pure_bu_functions_audited": len(_PURE_BU_FUNC_NAMES),
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "retired_hits": retired_hits,
        "init_lazy_ok": init_lazy_ok,
    }


def audit_round150_lean4_sec132() -> Dict[str, Any]:
    """Verify Core Lean 4 §132 header, theorem, #print axioms count (>= 140), zero sorry/Mathlib/choice."""
    text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    sec_pos = text.find("-- SECTION 132:")
    sec_text = text[sec_pos:] if sec_pos >= 0 else ""
    code_only = _strip_lean_comments_bu(sec_text)
    all_code = _strip_lean_comments_bu(text)

    n_print_axioms = len(re.findall(r"^#print axioms\s+\S+", text, flags=re.M))
    zero_sorry = ("sorry" not in code_only) and ("admit" not in code_only)
    zero_mathlib = "import Mathlib" not in all_code
    zero_choice = "Classical.choice" not in all_code
    decl_present = f"theorem {LEAN4_R150_DECL}" in sec_text
    print_present = f"#print axioms {LEAN4_R150_DECL}" in sec_text
    passed = bool(
        sec_pos >= 0
        and decl_present
        and print_present
        and n_print_axioms >= 140
        and zero_sorry
        and zero_mathlib
        and zero_choice
    )
    return {
        "passed": passed,
        "sec132_header_present": sec_pos >= 0,
        "decl_present": decl_present,
        "print_axioms_present": print_present,
        "n_print_axioms": n_print_axioms,
        "zero_sorry": zero_sorry,
        "zero_mathlib": zero_mathlib,
        "zero_classical_choice": zero_choice,
    }


# =============================================================================
# SELF-CONTAINED T_VOR 12-DISPHENOID GEOMETRY & BELTRAMI SPECTRAL SOLVER (PURE-BU)
# =============================================================================


def _simplex_multi_indices_bu(deg: int) -> List[Tuple[int, int, int, int]]:
    out = []
    for a0 in range(deg + 1):
        for a1 in range(deg - a0 + 1):
            for a2 in range(deg - a0 - a1 + 1):
                out.append((a0, a1, a2, deg - a0 - a1 - a2))
    return out


class _DisphenoidCurlSpectralSolverBU:
    """Self-contained exact polynomial H_0(curl, Omega_disp) cap P_p^3 spectral solver."""

    def __init__(self, verts: np.ndarray, p_deg: int) -> None:
        self.verts = np.asarray(verts, dtype=float)
        self.p_deg = p_deg
        self.vol = abs(float(np.linalg.det(self.verts[1:] - self.verts[0]))) / 6.0

        mat = np.hstack([self.verts, np.ones((4, 1), dtype=float)])
        inv_mat = np.linalg.inv(mat)
        self.grads = inv_mat[:3, :].T
        assert np.max(np.abs(np.sum(self.grads, axis=0))) < 1.0e-14

        self.cross_g = np.zeros((4, 4, 3), dtype=float)
        for k in range(4):
            for i in range(4):
                self.cross_g[k, i] = np.cross(self.grads[k], self.grads[i])

        self.fact = np.array([float(math.factorial(k)) for k in range(2 * p_deg + 6)], dtype=float)
        alphas = _simplex_multi_indices_bu(p_deg - 3)
        gens: List[Tuple[int, Tuple[int, int, int, int]]] = []
        for i in range(4):
            for al in alphas:
                a = [al[j] + (0 if j == i else 1) for j in range(4)]
                gens.append((i, (a[0], a[1], a[2], a[3])))
        self.n_gen = len(gens)
        self.u_exps = np.zeros((self.n_gen, 3, 4), dtype=int)
        self.u_vecs = np.zeros((self.n_gen, 3, 3), dtype=float)
        self.a_exps = np.zeros((self.n_gen, 4), dtype=int)
        self.a_vecs = np.zeros((self.n_gen, 3), dtype=float)

        for m, (i, a) in enumerate(gens):
            self.a_exps[m] = a
            self.a_vecs[m] = self.grads[i]
            slot = 0
            for k in range(4):
                if k == i:
                    continue
                if a[k] > 0:
                    exp_u = list(a)
                    exp_u[k] -= 1
                    self.u_exps[m, slot] = exp_u
                    self.u_vecs[m, slot] = a[k] * self.cross_g[k, i]
                slot += 1

        self._assemble()

    def _int_monomial_array(self, exps: np.ndarray) -> np.ndarray:
        f = self.fact
        e0, e1, e2, e3 = exps[..., 0], exps[..., 1], exps[..., 2], exps[..., 3]
        return (6.0 * self.vol) * (f[e0] * f[e1] * f[e2] * f[e3]) / f[e0 + e1 + e2 + e3 + 3]

    def _assemble(self) -> None:
        n = self.n_gen
        e_mat = np.zeros((n, n), dtype=float)
        b_mat = np.zeros((n, n), dtype=float)
        for s1 in range(3):
            v1, e1 = self.u_vecs[:, s1, :], self.u_exps[:, s1, :]
            b_mat += (self.a_vecs @ v1.T) * self._int_monomial_array(
                self.a_exps[:, None, :] + e1[None, :, :]
            )
            for s2 in range(s1, 3):
                v2, e2 = self.u_vecs[:, s2, :], self.u_exps[:, s2, :]
                blk = (v1 @ v2.T) * self._int_monomial_array(e1[:, None, :] + e2[None, :, :])
                if s1 == s2:
                    e_mat += blk
                else:
                    e_mat += blk + blk.T
        e_mat = 0.5 * (e_mat + e_mat.T)
        b_mat = 0.5 * (b_mat + b_mat.T)
        diag_scale = np.sqrt(np.maximum(np.diag(e_mat), 1.0e-30))
        inv_ds = 1.0 / diag_scale
        e_s = (inv_ds[:, None] * e_mat) * inv_ds[None, :]
        evals_e, evecs_e = eigh(e_s)
        keep = evals_e > (1.0e-11 * float(evals_e[-1]))
        expected_dim = 3 * math.comb(self.p_deg, 3) - math.comb(self.p_deg - 1, 3)
        assert int(np.sum(keep)) == expected_dim
        self.W = inv_ds[:, None] * (evecs_e[:, keep] / np.sqrt(evals_e[keep])[None, :])
        b_red = self.W.T @ b_mat @ self.W
        b_red = 0.5 * (b_red + b_red.T)
        gammas, v_gam = eigh(b_red)
        self.gammas = gammas
        self.v_gam = v_gam
        self.lambda1_curl = 1.0 / float(gammas[-1])


def _build_tvor_12cell_24port_bu() -> Dict[str, Any]:
    """Construct the exact 12-disphenoid / 24-port periodic T_Vor mesh in [0, 4)^3."""
    p = _PERIOD_TVOR_BU
    verts = sorted(
        {
            tuple((signs[i] * perm[i]) % p for i in range(3))
            for perm in set(permutations((0, 1, 2)))
            for signs in product((1, -1), repeat=3)
        }
    )
    adj: List[List[int]] = [[] for _ in range(len(verts))]
    for i, a in enumerate(verts):
        for j in range(i + 1, len(verts)):
            b = verts[j]
            delta = tuple(((b[k] - a[k]) + p // 2) % p - p // 2 for k in range(3))
            if sum(v * v for v in delta) == 2:
                adj[i].append(j)
                adj[j].append(i)
    col = [0] * len(verts)
    col[0] = 1
    q = deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if col[v] == 0:
                col[v] = -col[u]
                q.append(v)
    chs = [float(c) for c in col]

    basis = np.asarray(verts, dtype=float)
    shifts = [np.asarray(s, dtype=float) * p for s in product((-1, 0, 1), repeat=3)]
    vor = Voronoi(np.vstack([basis + sh for sh in shifts]))
    orig = next(i for i, sh in enumerate(shifts) if np.allclose(sh, 0.0))

    tets: List[np.ndarray] = []
    cell_info: List[Dict[str, Any]] = []
    for ci, idx in enumerate(range(orig * 12, (orig + 1) * 12)):
        reg = vor.regions[vor.point_region[idx]]
        pts = np.array(
            sorted((int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))) for pt in vor.vertices[reg]),
            dtype=float,
        )
        tets.append(pts)
        long_pairs = [
            (i, j)
            for i in range(4)
            for j in range(i + 1, 4)
            if abs(float(np.linalg.norm(pts[i] - pts[j])) - 4.0) < 1.0e-8
        ]
        i, j = long_pairs[0]
        k, l_idx = long_pairs[1]
        ez = (0.5 * (pts[k] + pts[l_idx]) - 0.5 * (pts[i] + pts[j])) / 2.0
        cell_info.append({"z_axis": int(np.argmax(np.abs(ez))), "chirality": chs[ci]})
    assert len(tets) == 12
    return {"verts": verts, "chs": chs, "tets": tets, "cell_info": cell_info}


def _tet_gl_rule_bu(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Duffy-collapsed tensor-product Gauss-Legendre rule on reference tetrahedron (sum w = 1)."""
    xi, wi = leggauss(n)
    tq, wt = 0.5 * (xi + 1.0), 0.5 * wi
    pts = np.array(
        [
            [a, (1.0 - a) * b, (1.0 - a) * (1.0 - b) * c, (1.0 - a) * (1.0 - b) * (1.0 - c)]
            for a in tq
            for b in tq
            for c in tq
        ],
        dtype=float,
    )
    wts = np.array(
        [
            wa * wb * wc * ((1.0 - a) ** 2) * (1.0 - b) * 6.0
            for a, wa in zip(tq, wt)
            for b, wb in zip(tq, wt)
            for _c, wc in zip(tq, wt)
        ],
        dtype=float,
    )
    return pts, wts


def _build_compact_beltrami_eval_bu(
    sol: _DisphenoidCurlSpectralSolverBU, c_vec: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Compress the p=7 Beltrami velocity polynomial to its 80 unique barycentric monomials."""
    monoms = sorted(
        {
            tuple(int(x) for x in sol.u_exps[m, s])
            for m in range(sol.n_gen)
            for s in range(3)
            if np.any(sol.u_vecs[m, s])
        }
    )
    m_idx = {e: i for i, e in enumerate(monoms)}
    u_coeff = np.zeros((len(monoms), 3), dtype=float)
    for m in range(sol.n_gen):
        cm = float(c_vec[m])
        for s in range(3):
            v = sol.u_vecs[m, s]
            if np.any(v):
                u_coeff[m_idx[tuple(int(x) for x in sol.u_exps[m, s])]] += cm * v
    ex_arr = np.array(monoms, dtype=int)
    max_deg = int(np.max(ex_arr))
    return ex_arr, u_coeff, max_deg


def _eval_beltrami_compact_bu(
    lq_pts: np.ndarray, ex_arr: np.ndarray, u_coeff: np.ndarray, max_deg: int
) -> np.ndarray:
    """Fast exact evaluation of the compressed Beltrami velocity polynomial (~8x faster than naive loop)."""
    n_pts = len(lq_pts)
    p = [np.ones((n_pts, max_deg + 1), dtype=float) for _ in range(4)]
    for d in range(4):
        coord = lq_pts[:, d]
        for k in range(1, max_deg + 1):
            p[d][:, k] = p[d][:, k - 1] * coord
    mon_mat = (
        p[0][:, ex_arr[:, 0]]
        * p[1][:, ex_arr[:, 1]]
        * p[2][:, ex_arr[:, 2]]
        * p[3][:, ex_arr[:, 3]]
    )
    return mon_mat @ u_coeff


def _setup_tvor_bundle_bu() -> Dict[str, Any]:
    """Build exact p=7 Beltrami mode, exact analytic u_rms, GL(10)-D2 <|u|>, and aligned 12-cell T_Vor."""
    sol7 = _DisphenoidCurlSpectralSolverBU(_V_REF_DISP_BU, 7)
    c7 = sol7.W @ sol7.v_gam[:, -1]
    ex_arr, u_coeff, max_deg = _build_compact_beltrami_eval_bu(sol7, c7)
    u_rms_exact = 1.0 / math.sqrt(sol7.vol)

    # Exact GL(10) D2-symmetrized <|u|> reference
    lq10_b, wq10_b = _tet_gl_rule_bu(10)
    lq10 = np.vstack([lq10_b[:, list(perm)] for perm in _D2_PERMS_BU])
    wq10 = np.concatenate([0.25 * wq10_b for _ in _D2_PERMS_BU])
    u10 = _eval_beltrami_compact_bu(lq10, ex_arr, u_coeff, max_deg) / u_rms_exact
    umag_mean_exact = float(np.sum(wq10 * np.linalg.norm(u10, axis=1)))

    # Align all 12 periodic disphenoids via chirality-aligned O(3) isometries
    geom_12 = _build_tvor_12cell_24port_bu()
    ctr_ref = np.mean(_V_REF_DISP_BU, axis=0)
    rel_ref = _V_REF_DISP_BU - ctr_ref[None, :]
    pinv_ref = np.linalg.pinv(rel_ref.T)
    aligned_cells: List[np.ndarray] = []
    q_isos: List[np.ndarray] = []
    tets_lvl0: List[Tuple[np.ndarray, np.ndarray, int]] = []
    for cid, cv in enumerate(geom_12["tets"]):
        cv_arr = np.asarray(cv, dtype=float)
        rel_v = cv_arr - np.mean(cv_arr, axis=0)[None, :]
        ch_v = float(geom_12["chs"][cid])
        z_ax = int(geom_12["cell_info"][cid]["z_axis"])
        matched_v = None
        matched_q = None
        for perm in permutations(range(4)):
            q_iso = rel_v[list(perm)].T @ pinv_ref
            if (
                np.allclose(q_iso.T @ q_iso, np.eye(3), atol=1.0e-10)
                and abs(float(np.linalg.det(q_iso)) - ch_v) < 1.0e-10
                and abs(abs(float((q_iso @ np.array([0.0, 0.0, 1.0]))[z_ax])) - 1.0) < 1.0e-10
            ):
                matched_v = cv_arr[list(perm)]
                matched_q = q_iso
                break
        assert matched_v is not None and matched_q is not None
        aligned_cells.append(matched_v)
        q_isos.append(matched_q)
        iv = np.rint(matched_v).astype(np.int64)
        assert np.allclose(iv.astype(float), matched_v, atol=1.0e-12)
        tets_lvl0.append((iv, np.eye(4, dtype=float), cid))

    # Build both GL(6)-D2 (legacy R50 comparison) and GL(8)-D2 (exact through deg 15) single-cell setups
    def _make_setup(n_gl: int, use_exact_norm: bool) -> Dict[str, Any]:
        lqb, wqb = _tet_gl_rule_bu(n_gl)
        lq = np.vstack([lqb[:, list(perm)] for perm in _D2_PERMS_BU])
        wq = np.concatenate([0.25 * wqb * sol7.vol for _ in _D2_PERMS_BU])
        u_q = _eval_beltrami_compact_bu(lq, ex_arr, u_coeff, max_deg)
        if use_exact_norm:
            u_rms = u_rms_exact
            u_q = u_q / u_rms
            umag_q = np.linalg.norm(u_q, axis=1)
            w_u2_q = umag_q**2
            w_umag_q = umag_q / umag_mean_exact
        else:
            u_rms = math.sqrt(float(np.sum(wq * np.sum(u_q**2, axis=1))) / sol7.vol)
            u_q = u_q / u_rms
            umag_q = np.linalg.norm(u_q, axis=1)
            w_u2_q = (umag_q**2) / float(np.sum(wq * (umag_q**2)) / sol7.vol)
            w_umag_q = umag_q / float(np.sum(wq * umag_q) / sol7.vol)
        return {
            "sol7": sol7,
            "lq": lq,
            "wq": wq,
            "u_q": u_q,
            "umag_q": umag_q,
            "w_u2_q": w_u2_q,
            "w_umag_q": w_umag_q,
            "aligned_cells": aligned_cells,
            "q_isos": q_isos,
        }

    return {
        "sol7": sol7,
        "c7": c7,
        "ex_arr": ex_arr,
        "u_coeff": u_coeff,
        "max_deg": max_deg,
        "u_rms_exact": u_rms_exact,
        "umag_mean_exact": umag_mean_exact,
        "tets_lvl0": tets_lvl0,
        "setup_gl6": _make_setup(6, use_exact_norm=False),
        "setup_gl8": _make_setup(8, use_exact_norm=True),
        "n_unique_monomials": int(len(ex_arr)),
    }


# =============================================================================
# PILLAR 1 (PURE-BU): 6 EXACT ZERO-RESIDUAL SYMPY PROOFS
# =============================================================================


def run_pillar1_exact_sympy_proofs_bu() -> Dict[str, Any]:
    """Prove 6 exact zero-residual SymPy identities for Pathways A & B and R50->R62 provenance."""
    k0, k1, k2, k3 = sp.symbols("k0 k1 k2 k3", real=True)
    ks = [k0, k1, k2, k3]

    # (1) 12-bond 2D_4^* dispersion == factored form, 8 exact BZ zeros, O(k^4) isotropy
    axes = [[2 if j == m else 0 for j in range(4)] for m in range(4)]
    diags = [[1, s1, s2, s3] for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    pos_bonds = axes + diags
    s8 = sp.sqrt(8)
    w_12bond = (s8 / 6) * sum(1 - sp.cos(sum(b[m] * ks[m] for m in range(4))) for b in pos_bonds)
    w_factored = s8 * (
        sp.Rational(1, 6) * sum(1 - sp.cos(2 * k) for k in ks)
        + sp.Rational(4, 3) * (1 - sp.prod(sp.cos(k) for k in ks))
    )
    disp_res = sp.simplify(sp.expand_trig(w_12bond - w_factored))
    n_zeros = 0
    for bits in range(16):
        pt = [sp.pi if (bits >> m) & 1 else 0 for m in range(4)]
        if sp.simplify(w_factored.subs(list(zip(ks, pt)))) == 0:
            n_zeros += 1
            assert bin(bits).count("1") % 2 == 0

    def _cos_poly(x: sp.Expr, deg: int) -> sp.Expr:
        return sum((-1) ** r * x ** (2 * r) / sp.factorial(2 * r) for r in range(deg // 2 + 1))

    eps = sp.Symbol("eps", positive=True)
    w_ser = sp.expand(
        sp.Rational(1, 6) * sum(1 - _cos_poly(2 * k, 8) for k in ks)
        + sp.Rational(4, 3) * (1 - sp.expand(sp.prod(_cos_poly(k, 8) for k in ks)))
    )

    def _homog_part(expr: sp.Expr, deg: int) -> sp.Expr:
        sub = sp.expand(expr.subs([(k, eps * k) for k in ks]))
        return sp.expand(sp.Poly(sub, eps).coeff_monomial(eps**deg))

    w2, w4, w6, w8 = (_homog_part(w_ser, d) for d in (2, 4, 6, 8))
    k2_sym = sum(k**2 for k in ks)
    p1_ok = bool(
        disp_res == 0
        and n_zeros == 8
        and sp.simplify(w2 - k2_sym) == 0
        and sp.simplify(w4 + sp.Rational(1, 6) * k2_sym**2) == 0
    )

    # (2) Exact 1/tau asymptotic coeffs c1=1, c2=4/3, c3=83/36 & continuum tails
    def _dfact(m: int) -> int:
        res = 1
        for j in range(m, 0, -2):
            res *= j
        return res

    def _gauss_exp(poly: sp.Expr) -> sp.Rational:
        tot = sp.Rational(0)
        for exps, coeff in sp.Poly(sp.expand(poly), *ks).terms():
            if any(e % 2 == 1 for e in exps):
                continue
            pm = sp.Rational(1)
            for e in exps:
                pm *= sp.Rational(_dfact(e - 1), 2 ** (e // 2))
            tot += sp.Rational(coeff) * pm
        return sp.simplify(tot)

    c1_tau = _gauss_exp(-w4)
    c2_tau = _gauss_exp(sp.Rational(1, 2) * w4**2 - w6)
    c3_tau = _gauss_exp(-sp.Rational(1, 6) * w4**3 + w4 * w6 - w8)
    r_sym, r0_sym = sp.symbols("R R0", positive=True)
    c0_sym = 2 / (sp.pi**2 * s8)
    tail_sun_int = sp.integrate(
        sp.Rational(1, 8) * 2 * sp.pi**2 * (c0_sym / r_sym**2) ** 3 * r_sym**3,
        (r_sym, r0_sym, sp.oo),
    )
    tail_sun_ok = sp.simplify(tail_sun_int - (sp.pi**2 / 8) * c0_sym**3 / r0_sym**2) == 0
    tail_der_int = sp.integrate(
        sp.Rational(1, 8) * 2 * sp.pi**2 * 4 * c0_sym**3 * r_sym**3 / r_sym**8,
        (r_sym, r0_sym, sp.oo),
    )
    tail_der_ok = sp.simplify(tail_der_int - (sp.pi**2 / 4) * c0_sym**3 / r0_sym**4) == 0
    p2_ok = bool(
        c1_tau == 1
        and c2_tau == sp.Rational(4, 3)
        and c3_tau == sp.Rational(83, 36)
        and sp.simplify(c0_sym - 1 / (sp.pi**2 * sp.sqrt(2))) == 0
        and tail_sun_ok
        and tail_der_ok
    )

    # (3) Schwinger-Bessel linear recurrence & 24-bond second-moment isotropy
    m_sym = sp.Symbol("m", integer=True)
    x_sym = sp.Symbol("x", real=True)
    rec_res = sp.simplify(
        sp.trigsimp(sp.cos(x_sym) * sp.cos(m_sym * x_sym) - sp.Rational(1, 2) * (sp.cos((m_sym - 1) * x_sym) + sp.cos((m_sym + 1) * x_sym)))
    )
    all_24 = pos_bonds + [[-c for c in b] for b in pos_bonds]
    iso_mat = [[sum(b[i] * b[j] for b in all_24) for j in range(4)] for i in range(4)]
    p3_ok = bool(rec_res == 0 and iso_mat == [[24 if i == j else 0 for j in range(4)] for i in range(4)])

    # (4) Bey 1-to-8 uniform tetrahedral subdivision Euler & face-pairing invariance
    v_s, e_s, f_s, t_s = sp.symbols("V E F T", integer=True)
    vp, ep, fp, tp = v_s + e_s, 2 * e_s + 3 * f_s + t_s, 4 * f_s + 8 * t_s, 8 * t_s
    euler_res = sp.simplify((vp - ep + fp - tp) - (v_s - e_s + f_s - t_s))
    face_res = sp.simplify((fp - 2 * tp) - 4 * (f_s - 2 * t_s))
    p4_ok = bool(euler_res == 0 and face_res == 0)

    # (5) Exact 3D Hashin-Shtrikman / Voigt / Reuss ordering & 1D layered dual Hodge identity
    w1, w2_v = sp.symbols("w1 w2", positive=True)
    p_frac = sp.Rational(1, 2)
    voigt = p_frac * w1 + (1 - p_frac) * w2_v
    reuss = 1 / (p_frac / w1 + (1 - p_frac) / w2_v)
    dual_inv = 1 / (p_frac * (1 / w1) + (1 - p_frac) * (1 / w2_v))
    # Exact algebraic factorization: voigt - reuss = (w1 - w2)^2 / (2 (w1 + w2)) >= 0
    vr_res = sp.simplify((voigt - reuss) - (w1 - w2_v) ** 2 / (2 * (w1 + w2_v)))
    hodge_res = sp.simplify(dual_inv - reuss)
    hs_lo = 1 / (p_frac / (w1 + 2 * w1) + (1 - p_frac) / (w2_v + 2 * w1)) - 2 * w1
    hs_lo_minus_reuss = sp.simplify(hs_lo - reuss)
    # HS-(w1) - Reuss = 2 w1 (w1 - w2)^2 / ((w1+w2)(5w1+w2)) >= 0
    hs_fac_res = sp.simplify(
        hs_lo_minus_reuss - 2 * w1 * (w1 - w2_v) ** 2 / ((w1 + w2_v) * (5 * w1 + w2_v))
    )
    p5_ok = bool(vr_res == 0 and hodge_res == 0 and hs_fac_res == 0)

    # (6) Round 50 -> Round 62 -> Round 100 midpoint & symmetric back-computation identity
    au2, ap3d, amid62 = sp.symbols("a_u2 a_p3d a_mid62", positive=True)
    amid50 = sp.Rational(1, 2) * (au2 + ap3d)
    ahi100 = 2 * amid62 - amid50
    p6_ok = bool(
        sp.simplify((amid50 - au2) - sp.Rational(1, 2) * (ap3d - au2)) == 0
        and sp.simplify((ahi100 - amid62) - (amid62 - amid50)) == 0
    )

    flags = [p1_ok, p2_ok, p3_ok, p4_ok, p5_ok, p6_ok]
    return {
        "passed": all(flags),
        "n_proofs": len(flags),
        "res_flags": flags,
        "c1_tau": float(c1_tau),
        "c2_tau": float(c2_tau),
        "c3_tau": float(c3_tau),
        "c0_asym": float(2.0 / ((math.pi**2) * _SQRT8_BU)),
        "n_zeros": n_zeros,
    }


# =============================================================================
# PILLAR 2 (PURE-BU): PATHWAY B EXACT 2D_4^* & PATHWAY A p/h-REFINED T_VOR
# =============================================================================


def _c_nm_table_bu(n_max: int, m_vals: Tuple[int, ...], s: float) -> np.ndarray:
    max_m = max(m_vals)
    m_bound = n_max + max_m + 1
    iv_arr = ive(np.arange(m_bound // 2 + 2), s)
    row = np.zeros(m_bound + 2, dtype=np.float64)
    for k in range(0, m_bound + 1, 2):
        row[k] = iv_arr[k // 2]
    m_arr = np.array(m_vals, dtype=np.int64)
    out = np.zeros((n_max + 1, len(m_vals)), dtype=np.float64)
    out[0, :] = row[m_arr]
    for n in range(1, n_max + 1):
        new_lim = m_bound - n
        nxt = np.empty(new_lim + 2, dtype=np.float64)
        nxt[0] = row[1]
        nxt[1 : new_lim + 1] = 0.5 * (row[0:new_lim] + row[2 : new_lim + 2])
        nxt[new_lim + 1] = 0.0
        row = nxt
        out[n, :] = row[m_arr]
    return out


def _heat_kernel_bessel_bu(x: Tuple[int, int, int, int], t: float, mu2: float = 0.0) -> float:
    if t == 0.0:
        return 1.0 if x == (0, 0, 0, 0) else 0.0
    ax = tuple(abs(c) for c in x)
    parity = ax[0] & 1
    lam = _B_COEFF_BU * t
    n_hi = int(lam + 10.5 * math.sqrt(lam) + 32)
    uniq_m = tuple(sorted(set(ax)))
    idx_map = {m: i for i, m in enumerate(uniq_m)}
    c_tab = _c_nm_table_bu(n_hi, uniq_m, _A_COEFF_BU * t)
    ns = np.arange(n_hi + 1, dtype=np.float64)
    log_p = -lam + ns * math.log(lam) - np.array([math.lgamma(n + 1.0) for n in ns])
    p = np.exp(log_p)
    prod = np.ones(n_hi + 1, dtype=np.float64)
    for m in ax:
        prod *= c_tab[:, idx_map[m]]
    mask = (np.arange(n_hi + 1) & 1) == parity
    val = float(np.sum(p[mask] * prod[mask]))
    return val * math.exp(-mu2 * t) if mu2 != 0.0 else val


def _heat_kernel_batch_bessel_bu(
    sites: List[Tuple[int, int, int, int]], t: float, mu2: float = 0.0
) -> np.ndarray:
    if t == 0.0:
        return np.array([1.0 if x == (0, 0, 0, 0) else 0.0 for x in sites], dtype=np.float64)
    lam = _B_COEFF_BU * t
    n_hi = int(lam + 10.5 * math.sqrt(lam) + 32)
    uniq_m = tuple(sorted({abs(c) for x in sites for c in x}))
    idx_map = {m: i for i, m in enumerate(uniq_m)}
    c_tab = _c_nm_table_bu(n_hi, uniq_m, _A_COEFF_BU * t)
    ns = np.arange(n_hi + 1, dtype=np.float64)
    p = np.exp(-lam + ns * math.log(lam) - np.array([math.lgamma(n + 1.0) for n in ns]))
    even_mask = (np.arange(n_hi + 1) & 1) == 0
    odd_mask = ~even_mask
    decay = math.exp(-mu2 * t) if mu2 != 0.0 else 1.0
    p_even = p[even_mask] * decay
    p_odd = p[odd_mask] * decay
    c_even = c_tab[even_mask, :]
    c_odd = c_tab[odd_mask, :]
    out = np.empty(len(sites), dtype=np.float64)
    for i, x in enumerate(sites):
        j0, j1, j2, j3 = (
            idx_map[abs(x[0])],
            idx_map[abs(x[1])],
            idx_map[abs(x[2])],
            idx_map[abs(x[3])],
        )
        if (x[0] & 1) == 0:
            out[i] = float(np.sum(p_even * c_even[:, j0] * c_even[:, j1] * c_even[:, j2] * c_even[:, j3]))
        else:
            out[i] = float(np.sum(p_odd * c_odd[:, j0] * c_odd[:, j1] * c_odd[:, j2] * c_odd[:, j3]))
    return out


def _heat_kernel_origin_asymp_bu(t: float, c1_tau: float, c2_tau: float, c3_tau: float) -> float:
    tau = _SQRT8_BU * t
    return (8.0 / ((4.0 * math.pi * tau) ** 2)) * (
        1.0 + c1_tau / tau + c2_tau / (tau**2) + c3_tau / (tau**3)
    )


def _integral_origin_exact_bu(
    mu2: float, c1_tau: float, c2_tau: float, c3_tau: float, t_cut: float = 28.0
) -> float:
    panels = [(0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)]
    acc = 0.0
    for a, b, nq in panels:
        xi, wi = leggauss(nq)
        ts = 0.5 * (b - a) * xi + 0.5 * (a + b)
        ws = 0.5 * (b - a) * wi
        for t, w in zip(ts, ws):
            acc += float(w) * _heat_kernel_bessel_bu((0, 0, 0, 0), float(t), mu2)
    if mu2 == 0.0:
        pref = 1.0 / (16.0 * math.pi**2)
        tau_c = _SQRT8_BU * t_cut
        tail = (pref / t_cut) * (
            1.0
            + c1_tau / (2.0 * tau_c)
            + c2_tau / (3.0 * tau_c**2)
            + c3_tau / (4.0 * tau_c**3)
        )
        return acc + tail
    tail, _ = quad(
        lambda t: math.exp(-mu2 * t) * _heat_kernel_origin_asymp_bu(t, c1_tau, c2_tau, c3_tau),
        t_cut,
        200.0,
        epsabs=1.0e-16,
        epsrel=1.0e-14,
    )
    return acc + float(tail)


def _generate_2d4star_orbits_bu(r2_max: int) -> List[Tuple[Tuple[int, int, int, int], int]]:
    orbits: List[Tuple[Tuple[int, int, int, int], int]] = []
    r_max = int(math.isqrt(r2_max))
    for a in range(r_max + 1):
        par = a & 1
        a2 = a * a
        for b in range(par, a + 1, 2):
            ab2 = a2 + b * b
            if ab2 > r2_max:
                break
            for c in range(par, b + 1, 2):
                abc2 = ab2 + c * c
                if abc2 > r2_max:
                    break
                for d in range(par, c + 1, 2):
                    if abc2 + d * d > r2_max:
                        break
                    nz = sum(1 for v in (a, b, c, d) if v > 0)
                    cnt = Counter((a, b, c, d))
                    n_perm = math.factorial(4)
                    for v in cnt.values():
                        n_perm //= math.factorial(v)
                    orbits.append(((a, b, c, d), n_perm * (1 << nz)))
    return orbits


def _compute_green_orbits_exact_bu(
    orbits: List[Tuple[Tuple[int, int, int, int], int]], mu2: float, t_cut: float = 20.0
) -> np.ndarray:
    reps = [rep for rep, _ in orbits]
    r2 = np.array([sum(c * c for c in rep) for rep in reps], dtype=np.float64)
    g_vals = np.zeros(len(reps), dtype=np.float64)
    for a, b, nq in ((0.0, 2.0, 40), (2.0, 8.0, 56), (8.0, t_cut, 56)):
        xi, wi = leggauss(nq)
        ts = 0.5 * (b - a) * xi + 0.5 * (a + b)
        ws = 0.5 * (b - a) * wi
        for t, w in zip(ts, ws):
            g_vals += float(w) * _heat_kernel_batch_bessel_bu(reps, float(t), mu2)
    tau_c = _SQRT8_BU * t_cut
    if mu2 == 0.0:
        pref_tau = 8.0 / ((4.0 * math.pi) ** 2 * _SQRT8_BU)
        for i, rr in enumerate(r2):
            if rr == 0.0:
                g_vals[i] += pref_tau * (1.0 / tau_c + 1.0 / (2.0 * tau_c**2))
            else:
                uc = rr / (4.0 * tau_c)
                eu = math.exp(-uc)
                j2 = (4.0 / rr) * (1.0 - eu)
                j3 = (16.0 / (rr**2)) * (1.0 - (1.0 + uc) * eu)
                j4 = (64.0 / (rr**3)) * (2.0 - (2.0 + 2.0 * uc + uc**2) * eu)
                j5 = (256.0 / (rr**4)) * (6.0 - (6.0 + 6.0 * uc + 3.0 * uc**2 + uc**3) * eu)
                g_vals[i] += pref_tau * (j2 + j3 - (rr / 4.0) * j4 + (rr**2 / 96.0) * j5)
    else:
        xi, wi = leggauss(96)
        t_hi = t_cut + 110.0
        ts = 0.5 * (t_hi - t_cut) * xi + 0.5 * (t_hi + t_cut)
        ws = 0.5 * (t_hi - t_cut) * wi
        pref_t = 1.0 / (16.0 * math.pi**2)
        for t, w in zip(ts, ws):
            tau = _SQRT8_BU * float(t)
            q = r2 / (4.0 * tau)
            corr = 1.0 + (1.0 - q + q * q / 6.0) / tau
            g_vals += float(w) * (pref_t / (float(t) ** 2)) * np.exp(-q - mu2 * float(t)) * corr
    return g_vals


def _solve_coupled_pitch_2l_bu(c_port: float, c_ind: float, i_bz_eff: float) -> float:
    rhs_scale = 1.0 / (1.0 + c_ind * i_bz_eff)
    c_kin = 1.0 / 16.0

    def _res(xv: float) -> float:
        ma = (xv * xv) / (3.0 * (math.pi**2) * c_port)
        bracket = 1.0 - (2.0 / 3.0) * c_kin * (ma * ma) - (math.sqrt(2.0) / (3.0 * math.pi)) * ma
        return (xv / math.pi) * bracket - (4.0 / 9.0) * rhs_scale

    lo, hi = 0.8, 2.2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _res(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _cpu_2d4star_fft_sun0_bu(n_sz: int) -> float:
    pos = [tuple(2 if k == m else 0 for k in range(4)) for m in range(4)]
    pos += [(1, s1, s2, s3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    a_inv = np.linalg.inv(
        np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=float).T
    )
    bond_dp = [tuple(int(x) for x in np.rint(a_inv @ np.array(b, dtype=float))) for b in pos]
    u1d = (2.0 * math.pi / float(n_sz)) * np.arange(n_sz, dtype=float)
    wf4 = np.zeros((n_sz, n_sz, n_sz, n_sz), dtype=float)
    for d0, d1, d2, d3 in bond_dp:
        ph = (
            d0 * u1d[:, None, None, None]
            + d1 * u1d[None, :, None, None]
            + d2 * u1d[None, None, :, None]
            + d3 * u1d[None, None, None, :]
        )
        wf4 += 1.0 - np.cos(ph)
    wf4 *= _SQRT8_BU / 6.0
    gk0 = np.zeros_like(wf4)
    mask = wf4 > 1.0e-12
    gk0[mask] = 1.0 / wf4[mask]
    gx0 = np.fft.ifftn(gk0).real
    return float(np.sum(gx0**3))


def _run_block_a_pathway_b_2d4star_bu(p1: Dict[str, Any]) -> Dict[str, Any]:
    c1, c2, c3, c0_asym = p1["c1_tau"], p1["c2_tau"], p1["c3_tau"], p1["c0_asym"]
    overlap: Dict[str, float] = {}
    for t_val in (12.0, 20.0, 28.0, 36.0):
        kb = _heat_kernel_bessel_bu((0, 0, 0, 0), t_val, 0.0)
        ka = _heat_kernel_origin_asymp_bu(t_val, c1, c2, c3)
        overlap[str(int(t_val))] = abs(kb - ka) / kb

    i1_t20 = _integral_origin_exact_bu(0.0, c1, c2, c3, t_cut=20.0)
    i1_t28 = _integral_origin_exact_bu(0.0, c1, c2, c3, t_cut=28.0)
    i1_t36 = _integral_origin_exact_bu(0.0, c1, c2, c3, t_cut=36.0)
    i1_m025 = _integral_origin_exact_bu(0.25, c1, c2, c3, t_cut=28.0)

    j_m025_by_r2: Dict[str, float] = {}
    for r2_max in (64, 144, 256):
        orbs = _generate_2d4star_orbits_bu(r2_max)
        mults = np.array([m for _, m in orbs], dtype=np.float64)
        gs = _compute_green_orbits_exact_bu(orbs, mu2=0.25, t_cut=20.0)
        j_m025_by_r2[str(r2_max)] = float(np.sum(mults * (gs**3)))

    axes = [[2 if j == m else 0 for j in range(4)] for m in range(4)]
    diags = [[1, s1, s2, s3] for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    all_bonds = axes + diags + [[-c for c in b] for b in axes + diags]
    orbits_all = _generate_2d4star_orbits_bu(324)
    gs_all = _compute_green_orbits_exact_bu(orbits_all, mu2=0.0, t_cut=20.0)
    g_map = {rep: float(val) for (rep, _), val in zip(orbits_all, gs_all)}

    max_lap_res = 0.0
    for (rep, _), g0 in zip(orbits_all, gs_all):
        if sum(c * c for c in rep) > 64:
            continue
        acc = 0.0
        for b in all_bonds[:12]:
            xp = tuple(sorted((abs(rep[m] + b[m]) for m in range(4)), reverse=True))
            xm = tuple(sorted((abs(rep[m] - b[m]) for m in range(4)), reverse=True))
            acc += 2.0 * g0 - g_map[xp] - g_map[xm]
        tgt = 1.0 if rep == (0, 0, 0, 0) else 0.0
        max_lap_res = max(max_lap_res, abs((_SQRT8_BU / 12.0) * acc - tgt))

    g16_r2 = g_map[(16, 0, 0, 0)] * 256.0
    tail_coeff_sun0 = (math.pi**2 / 8.0) * (c0_asym**3)
    tail_coeff_deriv = (math.pi**2 / 4.0) * (c0_asym**3)
    j_sun0_by_r2: Dict[str, float] = {}
    j_der2_by_r2: Dict[str, float] = {}
    n_orb_256 = 0
    for r2_cut in (64, 144, 256):
        s_sun = 0.0
        s_der = 0.0
        n_sites = 0
        n_orb = 0
        for (rep, mult), g0 in zip(orbits_all, gs_all):
            if sum(c * c for c in rep) > r2_cut:
                continue
            n_orb += 1
            n_sites += mult
            s_sun += mult * (g0**3)
            d2 = 0.0
            for b in all_bonds:
                xp = tuple(sorted((abs(rep[m] + b[m]) for m in range(4)), reverse=True))
                d2 += (g_map[xp] - g0) ** 2
            s_der += mult * g0 * (d2 / 24.0)
        r_eff2 = math.sqrt(16.0 * n_sites / (math.pi**2))
        j_sun0_by_r2[str(r2_cut)] = s_sun + tail_coeff_sun0 / r_eff2
        j_der2_by_r2[str(r2_cut)] = s_der + tail_coeff_deriv / (r_eff2**2)
        if r2_cut == 256:
            n_orb_256 = n_orb

    j_sun0 = j_sun0_by_r2["256"]
    j_der2 = j_der2_by_r2["256"]
    # Exact pure-BU 2-loop Goldstone shift (c_ind = 1/6, 1/(16 pi^2) loop factor)
    delta_i2_gold = j_der2 / (16.0 * (math.pi**2))
    i_eff_2l_gold = i1_t36 + delta_i2_gold
    x_eq_1l_inf = _solve_coupled_pitch_2l_bu(_CPORT_FSI_BU, 1.0 / 6.0, i1_t36)
    x_eq_2l_gold = _solve_coupled_pitch_2l_bu(_CPORT_FSI_BU, 1.0 / 6.0, i_eff_2l_gold)

    ok = bool(
        overlap["36"] < 1.0e-7
        and abs(i1_t28 - i1_t36) < 1.0e-11
        and max_lap_res < 1.0e-7
        and abs(g16_r2 - c0_asym) / c0_asym < 2.0e-4
        and abs(j_m025_by_r2["256"] - j_m025_by_r2["144"]) < 1.0e-9
        and abs(j_sun0_by_r2["256"] - j_sun0_by_r2["144"]) < 1.0e-8
        and abs(j_der2_by_r2["256"] - j_der2_by_r2["144"]) < 1.0e-8
    )
    return {
        "ok": ok,
        "overlap_rel": overlap,
        "i1_t20": i1_t20,
        "i1_t28": i1_t28,
        "i1_inf": i1_t36,
        "i1_cut_diff": abs(i1_t28 - i1_t36),
        "i1_m025": i1_m025,
        "j_m025_by_r2": j_m025_by_r2,
        "j_m025": j_m025_by_r2["256"],
        "max_lap_res": max_lap_res,
        "g16_r2": g16_r2,
        "c0_asym": c0_asym,
        "n_orbits_256": n_orb_256,
        "j_sun0_by_r2": j_sun0_by_r2,
        "j_sun0": j_sun0,
        "j_der2_by_r2": j_der2_by_r2,
        "j_deriv2": j_der2,
        "delta_i2_gold": delta_i2_gold,
        "i_eff_2l_gold": i_eff_2l_gold,
        "x_eq_1l_inf": x_eq_1l_inf,
        "x_eq_2l_gold": x_eq_2l_gold,
    }


def _periodic_vkey_bu(pt: np.ndarray, scale: int = 1) -> Tuple[int, int, int]:
    return tuple(int(round(pt[a] * scale)) % (_PERIOD_TVOR_BU * scale) for a in range(3))


def _solve_h1_dense_bu(
    setup: Dict[str, Any], p_fe: int, m_ref_q: np.ndarray
) -> Tuple[float, float, int]:
    lq, wq = setup["lq"], setup["wq"]
    aligned_cells, q_isos = setup["aligned_cells"], setup["q_isos"]
    b_tuples = [
        (b0, b1, b2, p_fe - b0 - b1 - b2)
        for b0 in range(p_fe + 1)
        for b1 in range(p_fe + 1 - b0)
        for b2 in range(p_fe + 1 - b0 - b1)
    ]
    n_loc = len(b_tuples)
    b_ref = np.array(b_tuples, dtype=float) / float(p_fe)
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
    dphi_dl = np.einsum("qmj,mk->qkj", dl_mon, inv_v)

    node_map: Dict[Tuple[int, int, int], int] = {}
    cell_dofs = np.zeros((12, n_loc), dtype=int)
    cell_grad_l = np.zeros((12, 4, 3), dtype=float)
    for cid, cv in enumerate(aligned_cells):
        m_aff = np.hstack([cv, np.ones((4, 1), dtype=float)])
        cell_grad_l[cid] = np.linalg.inv(m_aff)[:3, :].T
        for loc_i, pt in enumerate(b_ref @ cv):
            key = _periodic_vkey_bu(pt, p_fe)
            if key not in node_map:
                node_map[key] = len(node_map)
            cell_dofs[cid, loc_i] = node_map[key]
    n_dof = len(node_map)
    k_glob = np.zeros((n_dof, n_dof), dtype=float)
    rhs_glob = np.zeros((n_dof, 3), dtype=float)
    a_voigt = np.zeros((3, 3), dtype=float)
    for cid in range(12):
        dphi_x = np.einsum("qkj,ja->qka", dphi_dl, cell_grad_l[cid], optimize=True)
        q_rot = q_isos[cid]
        m_cell = np.einsum("ia,qab,jb->qij", q_rot, m_ref_q, q_rot, optimize=True)
        wm = wq[:, None, None] * m_cell
        wd = np.einsum("qab,qjb->qja", wm, dphi_x, optimize=True)
        q_len, n_loc_c, _ = dphi_x.shape
        d_flat = dphi_x.transpose(0, 2, 1).reshape(q_len * 3, n_loc_c)
        wd_flat = wd.transpose(0, 2, 1).reshape(q_len * 3, n_loc_c)
        k_loc = d_flat.T @ wd_flat
        r_loc = -np.sum(wd, axis=0)
        dofs = cell_dofs[cid]
        np.add.at(k_glob, (dofs[:, None], dofs[None, :]), k_loc)
        np.add.at(rhs_glob, (dofs, slice(None)), r_loc)
        a_voigt += np.sum(wm, axis=0)
    free = np.arange(1, n_dof)
    chi = np.zeros((n_dof, 3), dtype=float)
    chi[free, :] = np.linalg.solve(k_glob[np.ix_(free, free)], rhs_glob[free, :])
    a_eff = (a_voigt - rhs_glob.T @ chi) / 64.0
    iso_val = float(np.trace(a_eff) / 3.0)
    iso_err = float(np.max(np.abs(a_eff - iso_val * np.eye(3))))
    return iso_val, iso_err, n_dof


def _solve_hcurl_dense_bu(
    setup: Dict[str, Any], kind: str, m_ref_q: np.ndarray
) -> Tuple[float, float, int, int, float]:
    lq, wq = setup["lq"], setup["wq"]
    aligned_cells, q_isos = setup["aligned_cells"], setup["q_isos"]
    q_n = len(lq)
    edge_map: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], int] = {}
    face_map: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]], int] = {}
    cell_edges: List[List[Tuple[int, int, int]]] = []
    cell_faces: List[List[Tuple[int, Tuple[int, int, int]]]] = []
    for cv in aligned_cells:
        vkeys = [_periodic_vkey_bu(cv[i], 1) for i in range(4)]
        ipts = [tuple(int(round(cv[i, a])) for a in range(3)) for i in range(4)]
        el = []
        for i in range(4):
            for j in range(i + 1, 4):
                da = tuple(ipts[j][a] - ipts[i][a] for a in range(3))
                db = tuple(-x for x in da)
                k_ij, k_ji = (vkeys[i], da), (vkeys[j], db)
                ek, la, lb = (k_ij, i, j) if k_ij < k_ji else (k_ji, j, i)
                if ek not in edge_map:
                    edge_map[ek] = len(edge_map)
                el.append((edge_map[ek], la, lb))
        cell_edges.append(el)
        fl = []
        for opp in range(4):
            idxs = [i for i in range(4) if i != opp]
            best = None
            for base in idxs:
                others = [x for x in idxs if x != base]
                d1 = tuple(ipts[others[0]][a] - ipts[base][a] for a in range(3))
                d2 = tuple(ipts[others[1]][a] - ipts[base][a] for a in range(3))
                cand = (
                    ((vkeys[base], d1, d2), (base, others[0], others[1]))
                    if d1 <= d2
                    else ((vkeys[base], d2, d1), (base, others[1], others[0]))
                )
                if best is None or cand[0] < best[0]:
                    best = cand
            fk, ordered = best
            if fk not in face_map:
                face_map[fk] = len(face_map)
            fl.append((face_map[fk], ordered))
        cell_faces.append(fl)
    n_e, n_f = len(edge_map), len(face_map)
    assert n_e == 14 and n_f == 24
    n_dof = n_e if kind == "N1_1" else (2 * n_e + 2 * n_f if kind == "N1_2" else 3 * n_e + 3 * n_f + 36)
    k_glob = np.zeros((n_dof, n_dof), dtype=float)
    rhs_glob = np.zeros((n_dof, 3), dtype=float)
    a_voigt = np.zeros((3, 3), dtype=float)
    for cid, cv in enumerate(aligned_cells):
        gl = np.linalg.inv(np.hstack([cv, np.ones((4, 1), dtype=float)]))[:3, :].T
        q_rot = q_isos[cid]
        m_cell = np.einsum("ia,qab,jb->qij", q_rot, m_ref_q, q_rot)
        wm = wq[:, None, None] * m_cell
        a_voigt += np.sum(wm, axis=0)
        dofs: List[int] = []
        curls: List[np.ndarray] = []
        for eid, la, lb in cell_edges[cid]:
            gab = np.cross(gl[la], gl[lb])
            if kind == "N1_1":
                dofs.append(eid)
                curls.append(np.broadcast_to((2.0 * gab)[None, :], (q_n, 3)).copy())
            else:
                dofs.extend([2 * eid if kind == "N1_2" else 3 * eid, (2 * eid + 1) if kind == "N1_2" else (3 * eid + 1)])
                curls.append(np.broadcast_to((2.0 * gab)[None, :], (q_n, 3)).copy())
                curls.append((3.0 * (lq[:, la] - lq[:, lb]))[:, None] * gab[None, :])
                if kind == "N2_2":
                    dofs.append(3 * eid + 2)
                    curls.append((4.0 * lq[:, la] * lq[:, lb])[:, None] * gab[None, :])
        if kind in ("N1_2", "N2_2"):
            for fid, (fi, fj, fk) in cell_faces[cid]:
                gij = np.cross(gl[fi], gl[fj])
                gjk = np.cross(gl[fj], gl[fk])
                gki = np.cross(gl[fk], gl[fi])
                c0 = -lq[:, fi, None] * gjk[None, :] - lq[:, fj, None] * gki[None, :] + 2.0 * lq[:, fk, None] * gij[None, :]
                c1 = -lq[:, fj, None] * gki[None, :] - lq[:, fk, None] * gij[None, :] + 2.0 * lq[:, fi, None] * gjk[None, :]
                if kind == "N1_2":
                    base = 2 * n_e + 2 * fid
                    dofs.extend([base, base + 1])
                    curls.extend([c0, c1])
                else:
                    c2 = -lq[:, fk, None] * gij[None, :] - lq[:, fi, None] * gjk[None, :] + 2.0 * lq[:, fj, None] * gki[None, :]
                    base = 3 * n_e + 3 * fid
                    dofs.extend([base, base + 1, base + 2])
                    curls.extend([c0, c1, c2])
        if kind == "N2_2":
            base_tb = 3 * n_e + 3 * n_f + 3 * cid
            for k_tb, (pi, qi, ai, bi) in enumerate(((2, 3, 0, 1), (0, 3, 1, 2), (0, 1, 2, 3))):
                lp, lqv = lq[:, pi, None], lq[:, qi, None]
                grad_pq = lqv * gl[pi][None, :] + lp * gl[qi][None, :]
                wh = lq[:, ai, None] * gl[bi][None, :] - lq[:, bi, None] * gl[ai][None, :]
                dofs.append(base_tb + k_tb)
                curls.append(np.cross(grad_pq, wh) + 2.0 * lp * lqv * np.cross(gl[ai], gl[bi])[None, :])
        curl_arr = np.stack(curls, axis=1)
        wc = np.einsum("qab,qjb->qja", wm, curl_arr, optimize=True)
        q_len_c, n_loc_c, _ = curl_arr.shape
        c_flat = curl_arr.transpose(0, 2, 1).reshape(q_len_c * 3, n_loc_c)
        wc_flat = wc.transpose(0, 2, 1).reshape(q_len_c * 3, n_loc_c)
        k_loc = c_flat.T @ wc_flat
        r_loc = -np.sum(wc, axis=0)
        dofs_arr = np.array(dofs, dtype=int)
        np.add.at(k_glob, (dofs_arr[:, None], dofs_arr[None, :]), k_loc)
        np.add.at(rhs_glob, (dofs_arr, slice(None)), r_loc)
    evals, evecs = np.linalg.eigh(0.5 * (k_glob + k_glob.T))
    pos = evals > (1.0e-11 * float(np.max(evals)))
    null_rhs = float(np.max(np.abs(evecs[:, ~pos].T @ rhs_glob))) if int(np.sum(~pos)) > 0 else 0.0
    assert null_rhs < 1.0e-10
    a_sol = evecs[:, pos] @ ((evecs[:, pos].T @ rhs_glob) / evals[pos, None])
    a_eff = (a_voigt - rhs_glob.T @ a_sol) / 64.0
    iso_val = float(np.trace(a_eff) / 3.0)
    iso_err = float(np.max(np.abs(a_eff - iso_val * np.eye(3))))
    return iso_val, iso_err, n_dof, int(np.sum(pos)), null_rhs


def _bergman_milton_bounds_bu(w: np.ndarray, wq: np.ndarray, vol: float) -> Dict[str, float]:
    w_mean = float(np.sum(wq * w) / vol)
    assert abs(w_mean - 1.0) < 1.0e-10
    w_min, w_max = float(np.min(w)), float(np.max(w))
    reuss = float(vol / np.sum(wq / np.maximum(w, 1.0e-30)))
    hs_lo = float(vol / np.sum(wq / (w + 2.0 * w_min)) - 2.0 * w_min)
    hs_hi = float(vol / np.sum(wq / (w + 2.0 * w_max)) - 2.0 * w_max)
    var = float(np.sum(wq * ((w - 1.0) ** 2)) / vol)
    skew = float(np.sum(wq * ((w - 1.0) ** 3)) / vol)
    return {
        "w_min": w_min,
        "w_max": w_max,
        "reuss": reuss,
        "hs_lo": hs_lo,
        "hs_hi": hs_hi,
        "voigt": w_mean,
        "var": var,
        "skew": skew,
        "ll2": 1.0 - var / 3.0,
    }


def _run_block_b_pathway_a_tvor_pref_bu(bundle: Dict[str, Any]) -> Dict[str, Any]:
    s6 = bundle["setup_gl6"]
    s8 = bundle["setup_gl8"]
    vol = s6["sol7"].vol
    eye3 = np.eye(3)[None, :, :]
    bm_u2 = _bergman_milton_bounds_bu(s6["w_u2_q"], s6["wq"], vol)
    bm_um = _bergman_milton_bounds_bu(s6["w_umag_q"], s6["wq"], vol)
    bm_u2_gl8 = _bergman_milton_bounds_bu(s8["w_u2_q"], s8["wq"], vol)

    m_u2_6 = s6["w_u2_q"][:, None, None] * eye3
    m_um_6 = s6["w_umag_q"][:, None, None] * eye3
    sg_u2_gl6: Dict[str, float] = {}
    sg_um_gl6: Dict[str, float] = {}
    max_iso_err = 0.0
    for p_fe in (1, 2, 3, 4, 5, 6, 7, 8):
        su, eu, _ = _solve_h1_dense_bu(s6, p_fe, m_u2_6)
        sm, em, _ = _solve_h1_dense_bu(s6, p_fe, m_um_6)
        sg_u2_gl6[str(p_fe)] = su
        sg_um_gl6[str(p_fe)] = sm
        max_iso_err = max(max_iso_err, eu, em)

    # Exact GL(8)-D2 (analytic u_rms) cross-check at p=4 and p=8 exposing GL(6) deg-14 aliasing
    m_u2_8 = s8["w_u2_q"][:, None, None] * eye3
    m_um_8 = s8["w_umag_q"][:, None, None] * eye3
    sg_u2_gl8_p4, eu84, _ = _solve_h1_dense_bu(s8, 4, m_u2_8)
    sg_um_gl8_p4, em84, _ = _solve_h1_dense_bu(s8, 4, m_um_8)
    sg_u2_gl8_p8, eu88, _ = _solve_h1_dense_bu(s8, 8, m_u2_8)
    sg_um_gl8_p8, em88, _ = _solve_h1_dense_bu(s8, 8, m_um_8)
    max_iso_err = max(max_iso_err, eu84, em84, eu88, em88)

    # Single-cell Nedelec N1_1, N1_2, N2_2 & Dual H^1 p=8 (GL(6)-D2 comparison baseline)
    n11_u2, e_n11_u2, nd_n11, rk_n11, _ = _solve_hcurl_dense_bu(s6, "N1_1", m_u2_6)
    n11_um, e_n11_um, _, _, _ = _solve_hcurl_dense_bu(s6, "N1_1", m_um_6)
    n12_u2, e_n12_u2, nd_n12, rk_n12, _ = _solve_hcurl_dense_bu(s6, "N1_2", m_u2_6)
    n12_um, e_n12_um, _, _, _ = _solve_hcurl_dense_bu(s6, "N1_2", m_um_6)
    n22_u2, e_n22_u2, nd_n22, rk_n22, null_u2 = _solve_hcurl_dense_bu(s6, "N2_2", m_u2_6)
    n22_um, e_n22_um, _, _, null_um = _solve_hcurl_dense_bu(s6, "N2_2", m_um_6)
    sd_u2_inv, _, _ = _solve_h1_dense_bu(s6, 8, (1.0 / s6["w_u2_q"])[:, None, None] * eye3)
    sd_um_inv, _, _ = _solve_h1_dense_bu(s6, 8, (1.0 / s6["w_umag_q"])[:, None, None] * eye3)
    sd_u2_p8 = 1.0 / sd_u2_inv
    sd_um_p8 = 1.0 / sd_um_inv

    # First-principles Round 50 Beltrami angular-momentum pure3d & midpoint UV couplings (zero hardcoded floats)
    ctr_ref = np.mean(_V_REF_DISP_BU, axis=0)
    xq_ref = s6["lq"] @ _V_REF_DISP_BU
    l_ang_z = abs(float(np.einsum("q,qa->a", s6["wq"], np.cross(xq_ref - ctr_ref[None, :], s6["u_q"]))[2]))
    eta_c_p7 = math.sqrt(3.0) / s6["sol7"].lambda1_curl
    eta_h_3d = l_ang_z / (2.0 * math.sqrt(3.0) * eta_c_p7)
    a0_dec_r50 = _horn_a0_dec_bu()
    a0_u2_r50 = a0_dec_r50 * sg_u2_gl6["4"]
    a0_pure3d_r50 = (4.0 * math.pi / (eta_h_3d * eta_c_p7)) * sg_um_gl6["4"]
    a0_mid_r50 = 0.5 * (a0_u2_r50 + a0_pure3d_r50)

    # Anisotropic Beltrami stiffness tensors M^perp & M^par
    u_q = s6["u_q"]
    u_outer = np.einsum("qa,qb->qab", u_q, u_q)
    u2_norm = np.sum(u_q**2, axis=1)
    u2_mean = float(np.sum(s6["wq"] * u2_norm) / vol)
    m_perp = 1.5 * (u2_norm[:, None, None] * eye3 - u_outer) / u2_mean
    m_par = 3.0 * u_outer / u2_mean
    sg_perp, _, _ = _solve_h1_dense_bu(s6, 8, m_perp)
    sc_perp, _, _, _, _ = _solve_hcurl_dense_bu(s6, "N2_2", m_perp)
    sg_par, _, _ = _solve_h1_dense_bu(s6, 8, m_par)
    sc_par, _, _, _, _ = _solve_hcurl_dense_bu(s6, "N2_2", m_par)

    shift_p4_p8_u2 = (sg_u2_gl6["8"] - sg_u2_gl6["4"]) / sg_u2_gl6["4"]
    shift_p4_p8_um = (sg_um_gl6["8"] - sg_um_gl6["4"]) / sg_um_gl6["4"]
    shift_p4_p8_u2_gl8 = (sg_u2_gl8_p8 - sg_u2_gl8_p4) / sg_u2_gl8_p4
    shift_p4_p8_um_gl8 = (sg_um_gl8_p8 - sg_um_gl8_p4) / sg_um_gl8_p4

    monotone_u2 = all(sg_u2_gl6[str(p + 1)] <= sg_u2_gl6[str(p)] + 1.0e-12 for p in range(1, 8))
    monotone_um = all(sg_um_gl6[str(p + 1)] <= sg_um_gl6[str(p)] + 1.0e-12 for p in range(1, 8))
    ok = bool(
        monotone_u2
        and monotone_um
        and max_iso_err < 1.0e-12
        and max(e_n11_u2, e_n11_um, e_n12_u2, e_n12_um, e_n22_u2, e_n22_um) < 1.0e-12
        and max(null_u2, null_um) < 1.0e-10
        and nd_n22 == 150
        and rk_n22 == 108
        and bm_u2["reuss"] <= bm_u2["hs_lo"] <= sd_u2_p8 < sg_u2_gl6["8"] < n22_u2
        and n22_u2 <= n12_u2 + 1e-12
        and n12_u2 <= n11_u2 + 1e-12
        and n11_u2 <= bm_u2["voigt"] + 1e-12
        and bm_um["reuss"] <= bm_um["hs_lo"] <= sd_um_p8 < sg_um_gl6["8"] < n22_um
        and n22_um <= n12_um + 1e-12
        and n12_um <= n11_um + 1e-12
        and n11_um <= bm_um["voigt"] + 1e-12
    )
    return {
        "ok": ok,
        "bm_u2": bm_u2,
        "bm_umag": bm_um,
        "bm_u2_gl8": bm_u2_gl8,
        "sg_u2_gl6": sg_u2_gl6,
        "sg_um_gl6": sg_um_gl6,
        "sg_u2_gl8_p4": sg_u2_gl8_p4,
        "sg_u2_gl8_p8": sg_u2_gl8_p8,
        "sg_um_gl8_p4": sg_um_gl8_p4,
        "sg_um_gl8_p8": sg_um_gl8_p8,
        "shift_p4_p8_u2": shift_p4_p8_u2,
        "shift_p4_p8_um": shift_p4_p8_um,
        "shift_p4_p8_u2_gl8": shift_p4_p8_u2_gl8,
        "shift_p4_p8_um_gl8": shift_p4_p8_um_gl8,
        "n11_u2": n11_u2,
        "n11_umag": n11_um,
        "n11_ndof": nd_n11,
        "n11_rank": rk_n11,
        "n12_u2": n12_u2,
        "n12_umag": n12_um,
        "n12_ndof": nd_n12,
        "n12_rank": rk_n12,
        "n22_u2": n22_u2,
        "n22_umag": n22_um,
        "n22_ndof": nd_n22,
        "n22_rank": rk_n22,
        "sd_u2_p8": sd_u2_p8,
        "sd_um_p8": sd_um_p8,
        "r50_u2_true": a0_u2_r50,
        "r50_pure3d_true": a0_pure3d_r50,
        "r50_mid_true": a0_mid_r50,
        "m_perp": {"sg": sg_perp, "sc": sc_perp, "sqrt_sg_sc": math.sqrt(sg_perp * sc_perp)},
        "m_par": {"sg": sg_par, "sc": sc_par, "sqrt_sg_sc": math.sqrt(sg_par * sc_par)},
        "max_iso_err": max_iso_err,
        "monotone_u2": monotone_u2,
        "monotone_um": monotone_um,
    }


def _bey_subdivide_once_bu(
    tets: List[Tuple[np.ndarray, np.ndarray, int]], period: int
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, int]], int]:
    new_period = period * 2
    out: List[Tuple[np.ndarray, np.ndarray, int]] = []
    diags = (
        ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)),
        ((0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2)),
        ((0, 3), (1, 2), (0, 1), (2, 3), (0, 2), (1, 3)),
    )
    for iv, bmat, cid in tets:
        v = iv * 2
        m = {(i, j): (v[i] + v[j]) // 2 for i in range(4) for j in range(i + 1, 4)}
        bm = {(i, j): 0.5 * (bmat[i] + bmat[j]) for i in range(4) for j in range(i + 1, 4)}
        for cv, cb in (
            ((v[0], m[(0, 1)], m[(0, 2)], m[(0, 3)]), (bmat[0], bm[(0, 1)], bm[(0, 2)], bm[(0, 3)])),
            ((m[(0, 1)], v[1], m[(1, 2)], m[(1, 3)]), (bm[(0, 1)], bmat[1], bm[(1, 2)], bm[(1, 3)])),
            ((m[(0, 2)], m[(1, 2)], v[2], m[(2, 3)]), (bm[(0, 2)], bm[(1, 2)], bmat[2], bm[(2, 3)])),
            ((m[(0, 3)], m[(1, 3)], m[(2, 3)], v[3]), (bm[(0, 3)], bm[(1, 3)], bm[(2, 3)], bmat[3])),
        ):
            out.append((np.stack(cv, axis=0), np.stack(cb, axis=0), cid))
        best = None
        for d_idx, (a, b, c, d, e, f) in enumerate(diags):
            pa, pb = m[a], m[b]
            ka = tuple(int(x % new_period) for x in pa)
            kb = tuple(int(x % new_period) for x in pb)
            key = (int(np.sum((pa - pb) ** 2)), min(ka, kb), max(ka, kb), d_idx)
            if best is None or key < best[0]:
                best = (key, (a, b, c, d, e, f))
        a, b, c, d, e, f = best[1]
        eq = (c, e, d, f)
        for k in range(4):
            p1, p2 = eq[k], eq[(k + 1) % 4]
            out.append((np.stack([m[a], m[b], m[p1], m[p2]], axis=0), np.stack([bm[a], bm[b], bm[p1], bm[p2]], axis=0), cid))
    return out, new_period


def _build_periodic_topology_bu(
    tets: List[Tuple[np.ndarray, np.ndarray, int]], period: int
) -> Dict[str, Any]:
    vert_map: Dict[Tuple[int, int, int], int] = {}
    edge_map: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], int] = {}
    face_map: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]], int] = {}
    cell_verts: List[Tuple[int, int, int, int]] = []
    cell_edges: List[List[Tuple[int, int, int]]] = []
    cell_faces: List[List[Tuple[int, Tuple[int, int, int]]]] = []
    face_count: Counter = Counter()
    total_vol = 0.0
    scale = 4.0 / float(period)
    for iv, _, _ in tets:
        pts_f = iv.astype(float) * scale
        total_vol += abs(float(np.linalg.det(pts_f[1:] - pts_f[0]))) / 6.0
        vkeys = [tuple(int(x % period) for x in iv[i]) for i in range(4)]
        vids = []
        for vk in vkeys:
            if vk not in vert_map:
                vert_map[vk] = len(vert_map)
            vids.append(vert_map[vk])
        cell_verts.append((vids[0], vids[1], vids[2], vids[3]))
        el = []
        for i in range(4):
            for j in range(i + 1, 4):
                da = tuple(int(iv[j, k] - iv[i, k]) for k in range(3))
                db = tuple(-x for x in da)
                k_ij, k_ji = (vkeys[i], da), (vkeys[j], db)
                ek, la, lb = (k_ij, i, j) if k_ij < k_ji else (k_ji, j, i)
                if ek not in edge_map:
                    edge_map[ek] = len(edge_map)
                el.append((edge_map[ek], la, lb))
        cell_edges.append(el)
        fl = []
        for opp in range(4):
            idxs = [i for i in range(4) if i != opp]
            best = None
            for base in idxs:
                others = [x for x in idxs if x != base]
                d1 = tuple(int(iv[others[0], k] - iv[base, k]) for k in range(3))
                d2 = tuple(int(iv[others[1], k] - iv[base, k]) for k in range(3))
                cand = (
                    ((vkeys[base], d1, d2), (base, others[0], others[1]))
                    if d1 <= d2
                    else ((vkeys[base], d2, d1), (base, others[1], others[0]))
                )
                if best is None or cand[0] < best[0]:
                    best = cand
            fk, ordered = best
            if fk not in face_map:
                face_map[fk] = len(face_map)
            fid = face_map[fk]
            face_count[fid] += 1
            fl.append((fid, ordered))
        cell_faces.append(fl)
    n_v, n_e, n_f, n_t = len(vert_map), len(edge_map), len(face_map), len(tets)
    euler = n_v - n_e + n_f - n_t
    assert abs(total_vol - 64.0) < 1.0e-10
    assert all(c == 2 for c in face_count.values())
    assert euler == 0
    return {
        "n_v": n_v,
        "n_e": n_e,
        "n_f": n_f,
        "n_t": n_t,
        "euler": euler,
        "vol": total_vol,
        "scale": scale,
        "cell_verts": cell_verts,
        "cell_edges": cell_edges,
        "cell_faces": cell_faces,
    }


def _solve_h1_sparse_bu(
    tets: List[Tuple[np.ndarray, np.ndarray, int]],
    topo: Dict[str, Any],
    lq: np.ndarray,
    wq_unit: np.ndarray,
    w_field: np.ndarray,
    p_fe: int,
) -> Tuple[float, float, int]:
    """Fast BLAS-vectorized sparse periodic H^1(T_Vor) homogenization (p=1 or p=2)."""
    scale, n_t, n_v, n_e = topo["scale"], topo["n_t"], topo["n_v"], topo["n_e"]
    cell_verts, cell_edges = topo["cell_verts"], topo["cell_edges"]
    if p_fe == 1:
        n_dof = n_v
        w_sums = w_field @ wq_unit
        rows = np.empty(n_t * 16, dtype=np.int32)
        cols = np.empty(n_t * 16, dtype=np.int32)
        vals = np.empty(n_t * 16, dtype=np.float64)
        rhs = np.zeros((n_dof, 3), dtype=np.float64)
        a_voigt = 0.0
        for tid, (iv, _, _) in enumerate(tets):
            pts_f = iv.astype(float) * scale
            gl = np.linalg.inv(np.hstack([pts_f, np.ones((4, 1), dtype=float)]))[:3, :].T
            vol_t = abs(float(np.linalg.det(pts_f[1:] - pts_f[0]))) / 6.0
            w_int = float(w_sums[tid]) * vol_t
            a_voigt += w_int
            dofs = np.array(cell_verts[tid], dtype=np.int32)
            k_loc = w_int * (gl @ gl.T)
            r_loc = -w_int * gl
            off = tid * 16
            rows[off : off + 16] = np.repeat(dofs, 4)
            cols[off : off + 16] = np.tile(dofs, 4)
            vals[off : off + 16] = k_loc.ravel()
            np.add.at(rhs, (dofs, slice(None)), r_loc)
    else:
        n_dof = n_v + n_e
        dphi_dl = np.zeros((len(lq), 10, 4), dtype=float)
        for i in range(4):
            dphi_dl[:, i, i] = 4.0 * lq[:, i] - 1.0
        for e_loc, (a, b) in enumerate(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))):
            dphi_dl[:, 4 + e_loc, a] = 4.0 * lq[:, b]
            dphi_dl[:, 4 + e_loc, b] = 4.0 * lq[:, a]
        d_mat = dphi_dl.reshape(len(lq), 40)
        d2_mat = (d_mat[:, :, None] * d_mat[:, None, :]).reshape(len(lq), 1600)
        g_all = ((w_field * wq_unit[None, :]) @ d2_mat).reshape(n_t, 10, 4, 10, 4)
        s_all = ((w_field * wq_unit[None, :]) @ d_mat).reshape(n_t, 10, 4)

        rows = np.empty(n_t * 100, dtype=np.int32)
        cols = np.empty(n_t * 100, dtype=np.int32)
        vals = np.empty(n_t * 100, dtype=np.float64)
        rhs = np.zeros((n_dof, 3), dtype=np.float64)
        a_voigt = 0.0
        edge_pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        w_sums = w_field @ wq_unit
        for tid, (iv, _, _) in enumerate(tets):
            pts_f = iv.astype(float) * scale
            gl = np.linalg.inv(np.hstack([pts_f, np.ones((4, 1), dtype=float)]))[:3, :].T
            vol_t = abs(float(np.linalg.det(pts_f[1:] - pts_f[0]))) / 6.0
            a_voigt += float(w_sums[tid]) * vol_t
            gg = gl @ gl.T
            k_loc = vol_t * np.tensordot(g_all[tid], gg, axes=([1, 3], [0, 1]))
            r_loc = -vol_t * (s_all[tid] @ gl)
            emap_loc = {(min(la, lb), max(la, lb)): n_v + eid for eid, la, lb in cell_edges[tid]}
            dofs = np.array(list(cell_verts[tid]) + [emap_loc[p] for p in edge_pairs], dtype=np.int32)
            off = tid * 100
            rows[off : off + 100] = np.repeat(dofs, 10)
            cols[off : off + 100] = np.tile(dofs, 10)
            vals[off : off + 100] = k_loc.ravel()
            np.add.at(rhs, (dofs, slice(None)), r_loc)

    k_csc = csc_matrix((vals, (rows, cols)), shape=(n_dof, n_dof))
    keep = np.arange(1, n_dof)
    chi = np.zeros((n_dof, 3), dtype=float)
    chi[keep, :] = spsolve(k_csc[keep, :][:, keep], rhs[keep, :])
    a_eff = (a_voigt * np.eye(3) - rhs.T @ chi) / 64.0
    iso_val = float(np.trace(a_eff) / 3.0)
    iso_err = float(np.max(np.abs(a_eff - iso_val * np.eye(3))))
    return iso_val, iso_err, n_dof


def _solve_hcurl_n11_fast_bu(
    tets: List[Tuple[np.ndarray, np.ndarray, int]],
    topo: Dict[str, Any],
    wq_unit: np.ndarray,
    w_field: np.ndarray,
    eps_gauge: float = 1.0e-10,
) -> Tuple[float, float, int]:
    """Analytic constant-curl + analytic Whitney 1-form L^2 mass gauge N1_1 solver (zero quad loop)."""
    scale, n_e, cell_edges = topo["scale"], topo["n_e"], topo["cell_edges"]
    b_int = (np.ones((4, 4)) + np.eye(4)) / 20.0
    n_t = len(tets)
    rows = np.empty(n_t * 36, dtype=np.int32)
    cols = np.empty(n_t * 36, dtype=np.int32)
    vals = np.empty(n_t * 36, dtype=np.float64)
    rhs = np.zeros((n_e, 3), dtype=np.float64)
    a_voigt = 0.0
    w_sums = w_field @ wq_unit
    for tid, (iv, _, _) in enumerate(tets):
        pts_f = iv.astype(float) * scale
        gl = np.linalg.inv(np.hstack([pts_f, np.ones((4, 1), dtype=float)]))[:3, :].T
        vol_t = abs(float(np.linalg.det(pts_f[1:] - pts_f[0]))) / 6.0
        w_int = float(w_sums[tid]) * vol_t
        a_voigt += w_int
        el = cell_edges[tid]
        dofs = np.array([e[0] for e in el], dtype=np.int32)
        la = np.array([e[1] for e in el], dtype=np.int32)
        lb = np.array([e[2] for e in el], dtype=np.int32)
        curls = 2.0 * np.cross(gl[la], gl[lb])
        k_loc = w_int * (curls @ curls.T)
        if eps_gauge > 0.0:
            gg = gl @ gl.T
            m_loc = vol_t * (
                b_int[la[:, None], la[None, :]] * gg[lb[:, None], lb[None, :]]
                - b_int[la[:, None], lb[None, :]] * gg[lb[:, None], la[None, :]]
                - b_int[lb[:, None], la[None, :]] * gg[la[:, None], lb[None, :]]
                + b_int[lb[:, None], lb[None, :]] * gg[la[:, None], la[None, :]]
            )
            k_loc = k_loc + eps_gauge * m_loc
        r_loc = -w_int * curls
        off = tid * 36
        rows[off : off + 36] = np.repeat(dofs, 6)
        cols[off : off + 36] = np.tile(dofs, 6)
        vals[off : off + 36] = k_loc.ravel()
        np.add.at(rhs, (dofs, slice(None)), r_loc)
    k_csc = csc_matrix((vals, (rows, cols)), shape=(n_e, n_e))
    a_sol = spsolve(k_csc, rhs)
    a_eff = (a_voigt * np.eye(3) - rhs.T @ a_sol) / 64.0
    iso_val = float(np.trace(a_eff) / 3.0)
    iso_err = float(np.max(np.abs(a_eff - iso_val * np.eye(3))))
    return iso_val, iso_err, n_e


def _solve_hcurl_n12_sparse_bu(
    tets: List[Tuple[np.ndarray, np.ndarray, int]],
    topo: Dict[str, Any],
    lq: np.ndarray,
    wq_unit: np.ndarray,
    w_field: np.ndarray,
    eps_gauge: float = 1.0e-10,
) -> Tuple[float, float, int]:
    """Sparse second-order Nedelec N1_2 periodic H(curl) solver (L<=1)."""
    scale, n_e, n_f = topo["scale"], topo["n_e"], topo["n_f"]
    cell_edges, cell_faces = topo["cell_edges"], topo["cell_faces"]
    q_n = len(lq)
    n_dof = 2 * n_e + 2 * n_f
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    rhs = np.zeros((n_dof, 3), dtype=np.float64)
    a_voigt = 0.0
    for tid, (iv, _, _) in enumerate(tets):
        pts_f = iv.astype(float) * scale
        gl = np.linalg.inv(np.hstack([pts_f, np.ones((4, 1), dtype=float)]))[:3, :].T
        vol_t = abs(float(np.linalg.det(pts_f[1:] - pts_f[0]))) / 6.0
        ww = wq_unit * vol_t * w_field[tid]
        w_vol = wq_unit * vol_t
        a_voigt += float(np.sum(ww))
        dofs: List[int] = []
        curls: List[np.ndarray] = []
        bases: List[np.ndarray] = []
        for eid, la, lb in cell_edges[tid]:
            ga, gb = gl[la], gl[lb]
            gab = np.cross(ga, gb)
            w0 = lq[:, la, None] * gb[None, :] - lq[:, lb, None] * ga[None, :]
            dofs.extend([2 * eid, 2 * eid + 1])
            curls.append(np.broadcast_to((2.0 * gab)[None, :], (q_n, 3)).copy())
            bases.append(w0)
            curls.append((3.0 * (lq[:, la] - lq[:, lb]))[:, None] * gab[None, :])
            bases.append((lq[:, la] - lq[:, lb])[:, None] * w0)
        for fid, (fi, fj, fk) in cell_faces[tid]:
            gi, gj, gk = gl[fi], gl[fj], gl[fk]
            gij, gjk, gki = np.cross(gi, gj), np.cross(gj, gk), np.cross(gk, gi)
            base = 2 * n_e + 2 * fid
            dofs.extend([base, base + 1])
            curls.append(-lq[:, fi, None] * gjk[None, :] - lq[:, fj, None] * gki[None, :] + 2.0 * lq[:, fk, None] * gij[None, :])
            curls.append(-lq[:, fj, None] * gki[None, :] - lq[:, fk, None] * gij[None, :] + 2.0 * lq[:, fi, None] * gjk[None, :])
            bases.append(lq[:, fk, None] * (lq[:, fi, None] * gj[None, :] - lq[:, fj, None] * gi[None, :]))
            bases.append(lq[:, fi, None] * (lq[:, fj, None] * gk[None, :] - lq[:, fk, None] * gj[None, :]))
        curl_arr = np.stack(curls, axis=1)
        base_arr = np.stack(bases, axis=1)
        n_loc_c = curl_arr.shape[1]
        wc = ww[:, None, None] * curl_arr
        k_loc = curl_arr.transpose(0, 2, 1).reshape(q_n * 3, n_loc_c).T @ wc.transpose(0, 2, 1).reshape(q_n * 3, n_loc_c)
        if eps_gauge > 0.0:
            wb = w_vol[:, None, None] * base_arr
            k_loc += eps_gauge * (
                base_arr.transpose(0, 2, 1).reshape(q_n * 3, n_loc_c).T @ wb.transpose(0, 2, 1).reshape(q_n * 3, n_loc_c)
            )
        r_loc = -np.sum(wc, axis=0)
        da = np.array(dofs, dtype=np.int32)
        rr, cc = np.meshgrid(da, da, indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append(k_loc.ravel())
        np.add.at(rhs, (da, slice(None)), r_loc)
    k_csc = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_dof, n_dof))
    a_sol = spsolve(k_csc, rhs)
    a_eff = (a_voigt * np.eye(3) - rhs.T @ a_sol) / 64.0
    iso_val = float(np.trace(a_eff) / 3.0)
    iso_err = float(np.max(np.abs(a_eff - iso_val * np.eye(3))))
    return iso_val, iso_err, n_dof


def _run_block_c_pathway_a_hrefined_bu(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Bey 1-to-8 uniform h-refinement L=0..3 with exact analytic u_rms and upgraded GL(8/8/8/5) rules.

    Note on quadrature exactness: velocity u has degree 6, |u|^2 has degree 12, and Duffy Jacobian
    (1-a)^2(1-b) raises the degree in 'a' to 14. GL(6) (exact deg 11) had -0.91% aliasing on L=0,
    whereas GL(8) (exact deg 15) gives <u2> = 1.000000000000000 at L=0, L=1, and L=2, and GL(5) gives
    <u2> error ~ 1.24e-7 at L=3. Because |u| vanishes at disphenoid vertices v0..v3 and long-edge
    midpoints e01, e23, dual-H^1 integrands 1/|u|^2 are singular rational functions; the GL(6)->GL(8)
    sensitivity at L=2 is -1.78% on sd1(u^2), -0.71% on sd2(u^2), and -0.21% on sd2(|u|).
    """
    ex_arr, u_coeff, max_deg = bundle["ex_arr"], bundle["u_coeff"], bundle["max_deg"]
    u_rms_ex, umag_ex = bundle["u_rms_exact"], bundle["umag_mean_exact"]
    meshes: List[Tuple[int, List[Tuple[np.ndarray, np.ndarray, int]], int]] = [(0, bundle["tets_lvl0"], 4)]
    cur_t, cur_p = bundle["tets_lvl0"], 4
    for lvl in (1, 2, 3):
        cur_t, cur_p = _bey_subdivide_once_bu(cur_t, cur_p)
        meshes.append((lvl, cur_t, cur_p))

    gl_by_lvl = {0: 8, 1: 8, 2: 8, 3: 5}
    levels_out: Dict[str, Dict[str, Any]] = {}
    eps_gauge_diff = 0.0
    max_u2_err = 0.0
    for lvl, tets, period in meshes:
        nq = gl_by_lvl[lvl]
        lq, wq = _tet_gl_rule_bu(nq)
        topo = _build_periodic_topology_bu(tets, period)
        n_t, q_n = len(tets), len(lq)
        w_u2 = np.empty((n_t, q_n), dtype=float)
        w_um = np.empty((n_t, q_n), dtype=float)
        for st in range(0, n_t, 512):
            en = min(n_t, st + 512)
            lqp = np.array([lq @ tets[k][1] for k in range(st, en)], dtype=float).reshape(-1, 4)
            u_all = _eval_beltrami_compact_bu(lqp, ex_arr, u_coeff, max_deg) / u_rms_ex
            um = np.linalg.norm(u_all, axis=1).reshape(en - st, q_n)
            w_u2[st:en] = um * um
            w_um[st:en] = um / umag_ex
        mean_u2 = float(np.mean(w_u2 @ wq))
        mean_um = float(np.mean(w_um @ wq))
        # Normalize weights only after verifying raw quadrature accuracy
        raw_u2_err = abs(mean_u2 - 1.0)
        max_u2_err = max(max_u2_err, raw_u2_err)
        w_one = np.ones_like(w_u2)
        g1_one, e_g1_one, _ = _solve_h1_sparse_bu(tets, topo, lq, wq, w_one, p_fe=1)
        c1_one, e_c1_one, _ = _solve_hcurl_n11_fast_bu(tets, topo, wq, w_one, eps_gauge=1.0e-10)
        assert abs(g1_one - 1.0) < 1.0e-12 and e_g1_one < 1.0e-12
        assert abs(c1_one - 1.0) < 1.0e-9 and e_c1_one < 1.0e-9

        row: Dict[str, Any] = {
            "gl_order": nq,
            "n_t": topo["n_t"],
            "n_f": topo["n_f"],
            "n_e": topo["n_e"],
            "n_v": topo["n_v"],
            "euler": topo["euler"],
            "vol": topo["vol"],
            "mean_u2": mean_u2,
            "mean_umag": mean_um,
            "raw_u2_err": raw_u2_err,
            "min_u2": float(np.min(w_u2)),
        }
        row["sg1_u2"], row["eg1_u2"], _ = _solve_h1_sparse_bu(tets, topo, lq, wq, w_u2, p_fe=1)
        row["sg1_umag"], row["eg1_umag"], _ = _solve_h1_sparse_bu(tets, topo, lq, wq, w_um, p_fe=1)
        row["sc1_u2"], row["ec1_u2"], _ = _solve_hcurl_n11_fast_bu(tets, topo, wq, w_u2, eps_gauge=1.0e-10)
        row["sc1_umag"], row["ec1_umag"], _ = _solve_hcurl_n11_fast_bu(tets, topo, wq, w_um, eps_gauge=1.0e-10)
        d1_u2, _, _ = _solve_h1_sparse_bu(tets, topo, lq, wq, 1.0 / w_u2, p_fe=1)
        d1_um, _, _ = _solve_h1_sparse_bu(tets, topo, lq, wq, 1.0 / w_um, p_fe=1)
        row["sd1_u2"] = 1.0 / d1_u2
        row["sd1_umag"] = 1.0 / d1_um
        if lvl <= 2:
            row["sg2_u2"], _, nd2 = _solve_h1_sparse_bu(tets, topo, lq, wq, w_u2, p_fe=2)
            row["sg2_umag"], _, _ = _solve_h1_sparse_bu(tets, topo, lq, wq, w_um, p_fe=2)
            row["h1_p2_ndof"] = nd2
            d2_u2, _, _ = _solve_h1_sparse_bu(tets, topo, lq, wq, 1.0 / w_u2, p_fe=2)
            d2_um, _, _ = _solve_h1_sparse_bu(tets, topo, lq, wq, 1.0 / w_um, p_fe=2)
            row["sd2_u2"] = 1.0 / d2_u2
            row["sd2_umag"] = 1.0 / d2_um
        if lvl == 2:
            s9, _, _ = _solve_hcurl_n11_fast_bu(tets, topo, wq, w_u2, eps_gauge=1.0e-9)
            s11, _, _ = _solve_hcurl_n11_fast_bu(tets, topo, wq, w_u2, eps_gauge=1.0e-11)
            eps_gauge_diff = abs(s9 - s11)
        if lvl <= 1:
            row["sc2_u2"], _, ndc2 = _solve_hcurl_n12_sparse_bu(tets, topo, lq, wq, w_u2, eps_gauge=1.0e-10)
            row["sc2_umag"], _, _ = _solve_hcurl_n12_sparse_bu(tets, topo, lq, wq, w_um, eps_gauge=1.0e-10)
            row["n12_ndof"] = ndc2
        levels_out[str(lvl)] = row

    l1, l2, l3 = levels_out["1"], levels_out["2"], levels_out["3"]
    sc_u2_lo = max(l2["sd2_u2"], l3["sd1_u2"])
    sc_u2_hi = min(l3["sc1_u2"], l1["sc2_u2"])
    sc_um_lo = max(l2["sd2_umag"], l3["sd1_umag"])
    sc_um_hi = min(l3["sc1_umag"], l1["sc2_umag"])
    sg_u2_best = l2["sg2_u2"]
    sg_um_best = l2["sg2_umag"]
    sc_u2_mid = 0.5 * (sc_u2_lo + sc_u2_hi)
    sc_um_mid = 0.5 * (sc_um_lo + sc_um_hi)

    ok = bool(
        max_u2_err < 1.0e-3
        and l2["raw_u2_err"] < 1.0e-6
        and levels_out["0"]["raw_u2_err"] < 1.0e-12
        and l1["raw_u2_err"] < 1.0e-12
        and eps_gauge_diff < 1.0e-8
        and sc_u2_lo < sc_u2_mid < sc_u2_hi
        and sc_um_lo < sc_um_mid < sc_um_hi
        and l3["sc1_u2"] < l2["sc1_u2"] < l1["sc1_u2"]
    )
    return {
        "ok": ok,
        "levels": levels_out,
        "eps_gauge_diff_l2": eps_gauge_diff,
        "max_u2_err": max_u2_err,
        "sg_u2_best": sg_u2_best,
        "sg_umag_best": sg_um_best,
        "sc_u2_sandwich": [sc_u2_lo, sc_u2_hi],
        "sc_u2_mid": sc_u2_mid,
        "sc_u2_half_width": 0.5 * (sc_u2_hi - sc_u2_lo),
        "sc_umag_sandwich": [sc_um_lo, sc_um_hi],
        "sc_umag_mid": sc_um_mid,
        "sc_umag_half_width": 0.5 * (sc_um_hi - sc_um_lo),
    }


def _horn_a0_dec_bu() -> float:
    eta_h_horn = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    eta_c_conv = math.sqrt(3.0) / _LAM1_DISP_BU
    return 4.0 * math.pi / (eta_h_horn * eta_c_conv)


def run_pillar2_pathway_b_and_pathway_a_bu(p1: Dict[str, Any]) -> Dict[str, Any]:
    bundle = _setup_tvor_bundle_bu()
    ba = _run_block_a_pathway_b_2d4star_bu(p1)
    bb = _run_block_b_pathway_a_tvor_pref_bu(bundle)
    bc = _run_block_c_pathway_a_hrefined_bu(bundle)

    a0_dec = _horn_a0_dec_bu()
    a_u2_p4_true = a0_dec * bb["sg_u2_gl6"]["4"]
    a_u2_p8_true = a0_dec * bb["sg_u2_gl6"]["8"]
    a_u2_l2p2 = a0_dec * bc["sg_u2_best"]
    a_um_l2p2 = a0_dec * bc["sg_umag_best"]
    a_ym_u2_mid = a0_dec * math.sqrt(bc["sg_u2_best"] * bc["sc_u2_mid"])
    a_ym_u2_lo = a0_dec * math.sqrt(bc["sg_u2_best"] * bc["sc_u2_sandwich"][0])
    a_ym_um_mid = a0_dec * math.sqrt(bc["sg_umag_best"] * bc["sc_umag_mid"])

    bd = {
        "a0_dec_uv": a0_dec,
        "a_u2_p4_true": a_u2_p4_true,
        "a_u2_p8_true": a_u2_p8_true,
        "a_u2_l2p2": a_u2_l2p2,
        "a_umag_l2p2": a_um_l2p2,
        "a_ym_u2_mid": a_ym_u2_mid,
        "a_ym_u2_lo": a_ym_u2_lo,
        "a_ym_umag_mid": a_ym_um_mid,
        "n_unique_beltrami_monomials": bundle["n_unique_monomials"],
        "u_rms_exact": bundle["u_rms_exact"],
        "umag_mean_exact": bundle["umag_mean_exact"],
    }
    return {
        "passed": bool(ba["ok"] and bb["ok"] and bc["ok"]),
        "block_a_pathway_b": ba,
        "block_b_pathway_a_pref": bb,
        "block_c_pathway_a_href": bc,
        "block_d_uv_couplings": bd,
    }


# =============================================================================
# PILLAR 3 (PURE-BU): SHARP NO-GO MILESTONES (NG-IV.202a & NG-IV.202b)
# =============================================================================


def _audit_r50_r62_r100_provenance_readonly_bu(
    r50_u2_true: float,
    r50_pure3d_true: float,
    r50_mid_true: float,
) -> Dict[str, Any]:
    """Forensically verify frozen R50 -> R62 -> R100 a_UV literals via read-only text scan (ZERO imports!)."""
    p50 = PROJECT_ROOT / "src/pft5/_round50_alpha_em_chiral_pati_salam_sphaleron_flavor_and_fcnc_closures.py"
    p62 = PROJECT_ROOT / "src/pft5/_round62_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron.py"
    p100 = PROJECT_ROOT / "src/pft5/_round100_ew_riccati_sensitivity_and_up_quark_color_singlet_closure.py"
    t50, t62, t100 = p50.read_text(encoding="utf-8"), p62.read_text(encoding="utf-8"), p100.read_text(encoding="utf-8")

    r50_mid_formula_ok = "a0_homog_mid_uv = 0.5 * (a0_homog_u2_uv + a0_pure3d_uv)" in t50
    m_u2 = re.search(r"_A0_HOMOG_U2_L5211:\s*float\s*=\s*([0-9.]+)", t62)
    m_mid = re.search(r"_A0_HOMOG_MID_L5211:\s*float\s*=\s*([0-9.]+)", t62)
    m_lo100 = re.search(r"_A_LO_BU:\s*float\s*=\s*([0-9.]+)", t100)
    m_mid100 = re.search(r"_A_MID_BU:\s*float\s*=\s*([0-9.]+)", t100)
    assert m_u2 and m_mid and m_lo100 and m_mid100

    r62_u2 = float(m_u2.group(1))
    r62_mid = float(m_mid.group(1))
    r100_lo = float(m_lo100.group(1))
    r100_mid = float(m_mid100.group(1))
    r100_hi = 2.0 * r100_mid - r100_lo
    r100_hi_formula_ok = "_A_HI_BU: float = 2.0 * _A_MID_BU - _A_LO_BU" in t100

    mislabel_shift = r62_u2 - r50_u2_true
    mid_rel_vs_r50_mid = abs(r62_mid - r50_mid_true) / r50_mid_true

    return {
        "r50_mid_formula_ok": r50_mid_formula_ok,
        "r100_hi_formula_ok": r100_hi_formula_ok,
        "r50_u2_true": r50_u2_true,
        "r50_pure3d_true": r50_pure3d_true,
        "r50_mid_ref": r50_mid_true,
        "r62_u2_literal": r62_u2,
        "r62_mid_literal": r62_mid,
        "r100_hi_backcomputed": r100_hi,
        "r62_u2_matches_r50_mid_rel": abs(r62_u2 - r50_mid_true) / r50_mid_true,
        "mislabel_shift_abs": mislabel_shift,
        "mislabel_shift_rel": mislabel_shift / r50_u2_true,
        "r62_mid_minus_r50_mid": r62_mid - r50_mid_true,
        "r62_mid_rel_vs_r50_mid": mid_rel_vs_r50_mid,
    }


def run_pillar3_sharp_nogo_milestones_bu(p2: Dict[str, Any]) -> Dict[str, Any]:
    ba = p2["block_a_pathway_b"]
    bb = p2["block_b_pathway_a_pref"]
    bd = p2["block_d_uv_couplings"]
    prov = _audit_r50_r62_r100_provenance_readonly_bu(
        bb["r50_u2_true"],
        bb["r50_pure3d_true"],
        bb["r50_mid_true"],
    )

    # NG-IV.202a: p=4->8 shift > 4%, naive sqrt(sg*sc) drops > 20%, R50->R62 mislabel shift > 1%
    p4_p8_drop_pct = abs(bb["shift_p4_p8_u2"]) * 100.0
    ym_drop_frac = (bd["a_u2_p4_true"] - bd["a_ym_u2_mid"]) / bd["a_u2_p4_true"]
    ng202a_passed = bool(
        p4_p8_drop_pct > 4.0
        and ym_drop_frac > 0.20
        and prov["r50_mid_formula_ok"]
        and prov["r100_hi_formula_ok"]
        and prov["r62_u2_matches_r50_mid_rel"] < 2.0e-7
        and prov["mislabel_shift_rel"] > 0.01
    )

    # NG-IV.202b: Pure-BU finite-volume 2D_4^* FFT massless J_sun(0) IR drift vs exact infinite volume
    fft_n8 = _cpu_2d4star_fft_sun0_bu(8)
    fft_n12 = _cpu_2d4star_fft_sun0_bu(12)
    fft_n16 = _cpu_2d4star_fft_sun0_bu(16)
    j_exact = ba["j_sun0"]
    rel_err_n8 = (j_exact - fft_n8) / j_exact
    rel_err_n12 = (j_exact - fft_n12) / j_exact
    rel_err_n16 = (j_exact - fft_n16) / j_exact
    ng202b_passed = bool(rel_err_n8 > rel_err_n12 > rel_err_n16 > 1.0e-2)

    return {
        "passed": bool(ng202a_passed and ng202b_passed),
        "ng202a_passed": ng202a_passed,
        "ng202a_p4_p8_drop_pct": p4_p8_drop_pct,
        "ng202a_ym_drop_frac": ym_drop_frac,
        "provenance": prov,
        "ng202b_passed": ng202b_passed,
        "j_sun0_fft_n8": fft_n8,
        "j_sun0_fft_n12": fft_n12,
        "j_sun0_fft_n16": fft_n16,
        "rel_err_n8": rel_err_n8,
        "rel_err_n12": rel_err_n12,
        "rel_err_n16": rel_err_n16,
    }


# =============================================================================
# PILLAR 4 (QUARANTINED IN L5.2.24b_EFT CLAUSE 12): DC-05 AUDIT & 3L+WH READOUT
# =============================================================================


def _p4_pgj_3loop_b2(cg: sp.Rational, weyl_list: List[Tuple[int, sp.Rational, sp.Rational]]) -> float:
    sw = sum(sp.Integer(m) * s2 for m, s2, _ in weyl_list)
    t1 = -sp.Rational(2857, 54) * (cg**3)
    t2 = sum(
        sp.Integer(m) * s2 * (sp.Rational(1415, 54) * (cg**2) + sp.Rational(205, 18) * cg * c2 - c2**2)
        for m, s2, c2 in weyl_list
    )
    t3 = -sw * sum(
        sp.Integer(m) * s2 * (sp.Rational(79, 54) * cg + sp.Rational(11, 9) * c2)
        for m, s2, c2 in weyl_list
    )
    return float(sp.simplify(t1 + t2 + t3))


def _p4_sm_3loop_da(a_vec: np.ndarray, yt: float, lam: float) -> np.ndarray:
    inv_a = 1.0 / np.maximum(a_vec, 1.0e-6)
    rhs = -_B1_SM_BU / (2.0 * math.pi) - (_B2_SM_BU @ inv_a) / (8.0 * math.pi**2) + _C_TOP_SM_BU * (yt * yt) / (32.0 * math.pi**3)
    a1_gut = 1.0 / (4.0 * math.pi * max(float(a_vec[0]), 1.0e-6))
    a_y, a2, a3 = 0.6 * a1_gut, 1.0 / (4.0 * math.pi * max(float(a_vec[1]), 1.0e-6)), 1.0 / (4.0 * math.pi * max(float(a_vec[2]), 1.0e-6))
    at, al = (yt * yt) / (16.0 * math.pi**2), lam / (16.0 * math.pi**2)
    b3_y = -(388613.0 / 2592.0) * a_y**2 + (205.0 / 48.0) * a_y * a2 + (1315.0 / 32.0) * a2**2 - (274.0 / 27.0) * a_y * a3 - 2.0 * a2 * a3 + 198.0 * a3**2 - ((2827.0 / 144.0) * a_y + (785.0 / 16.0) * a2 + (58.0 / 3.0) * a3) * at + (315.0 / 8.0) * at**2 + 3.0 * (a_y + a2) * al - 6.0 * al**2
    b3_2 = -(5597.0 / 288.0) * a_y**2 + (291.0 / 16.0) * a_y * a2 + (324953.0 / 864.0) * a2**2 - (2.0 / 3.0) * a_y * a3 + 78.0 * a2 * a3 + 162.0 * a3**2 - ((593.0 / 48.0) * a_y + (729.0 / 16.0) * a2 + 14.0 * a3) * at + (147.0 / 8.0) * at**2 + (a_y + 3.0 * a2) * al - 6.0 * al**2
    b3_3 = -(2615.0 / 108.0) * a_y**2 + 0.25 * a_y * a2 + (109.0 / 4.0) * a2**2 + (154.0 / 9.0) * a_y * a3 + 42.0 * a2 * a3 + 65.0 * a3**2 - ((101.0 / 12.0) * a_y + (93.0 / 4.0) * a2 + 80.0 * a3) * at + 30.0 * at**2
    inv_4pi = 1.0 / (4.0 * math.pi)
    return rhs + np.array([-0.6 * inv_4pi * b3_y, -inv_4pi * b3_2, -inv_4pi * b3_3], dtype=float)


def _p4_coupled_yt_lam_rhs(a_vec: np.ndarray, yt: float, lam: float) -> Tuple[float, float]:
    k16 = 1.0 / (16.0 * math.pi**2)
    g1_sq = 4.0 * math.pi / max(float(a_vec[0]), 1.0e-6)
    gy_sq, g2_sq, g3_sq = 0.6 * g1_sq, 4.0 * math.pi / max(float(a_vec[1]), 1.0e-6), 4.0 * math.pi / max(float(a_vec[2]), 1.0e-6)
    yt2 = yt * yt
    dyt1 = yt * (4.5 * yt2 - 8.0 * g3_sq - 2.25 * g2_sq - (17.0 / 12.0) * gy_sq)
    dlam1 = 24.0 * lam**2 + 12.0 * lam * yt2 - 6.0 * yt2**2 - 3.0 * lam * (3.0 * g2_sq + gy_sq) + 0.375 * (2.0 * g2_sq**2 + (g2_sq + gy_sq) ** 2)
    dyt2 = yt * (-12.0 * yt2**2 + yt2 * ((131.0 / 16.0) * gy_sq + (225.0 / 16.0) * g2_sq + 36.0 * g3_sq - 12.0 * lam) + 6.0 * lam**2 + (1187.0 / 216.0) * gy_sq**2 - 0.75 * gy_sq * g2_sq + (19.0 / 9.0) * gy_sq * g3_sq - 5.75 * g2_sq**2 + 9.0 * g2_sq * g3_sq - 108.0 * g3_sq**2)
    dlam2 = -312.0 * lam**3 - 144.0 * lam**2 * yt2 + 36.0 * lam**2 * (3.0 * g2_sq + gy_sq) - 3.0 * lam * yt2**2 + lam * yt2 * ((85.0 / 6.0) * gy_sq + 22.5 * g2_sq + 80.0 * g3_sq) + lam * ((629.0 / 24.0) * gy_sq**2 + 9.75 * gy_sq * g2_sq - (73.0 / 8.0) * g2_sq**2) + 30.0 * yt2**3 - 32.0 * yt2**2 * g3_sq - (8.0 / 3.0) * yt2**2 * gy_sq - 0.75 * yt2 * ((19.0 / 3.0) * gy_sq**2 - 14.0 * gy_sq * g2_sq + 3.0 * g2_sq**2) + (1.0 / 48.0) * (915.0 * g2_sq**3 - 289.0 * g2_sq**2 * gy_sq - 559.0 * g2_sq * gy_sq**2 - 379.0 * gy_sq**3)
    return k16 * dyt1 + (k16**2) * dyt2, k16 * dlam1 + (k16**2) * dlam2


def _p4_integrate_rk4(
    y0: np.ndarray, dt: float, n_steps: int, seg: str, b3_int: np.ndarray, b3_ps: np.ndarray, couple: bool
) -> np.ndarray:
    h = dt / float(n_steps)
    y = y0.astype(float).copy()

    def _rhs(st: np.ndarray) -> np.ndarray:
        a, yt, lam = st[:3], float(st[3]), float(st[4])
        if seg == "PS":
            inv_a = 1.0 / np.maximum(a, 1.0e-6)
            ah = 1.0 / (4.0 * math.pi * np.maximum(a, 1.0e-6))
            da = -_B1_PS_BU / (2.0 * math.pi) - (_B2_PS_BU @ inv_a) / (8.0 * math.pi**2) - (b3_ps * ah * ah) / (4.0 * math.pi)
            dyt, dlam = 0.0, 0.0
        elif seg == "INT":
            inv_a = 1.0 / np.maximum(a, 1.0e-6)
            ah = 1.0 / (4.0 * math.pi * np.maximum(a, 1.0e-6))
            da = -_B1_INT_BU / (2.0 * math.pi) - (_B2_INT_BU @ inv_a) / (8.0 * math.pi**2) + _C_TOP_SM_BU * (yt * yt) / (32.0 * math.pi**3) - (b3_int * ah * ah) / (4.0 * math.pi)
            dyt, dlam = _p4_coupled_yt_lam_rhs(a, yt, lam) if couple else (0.0, 0.0)
        else:
            da = _p4_sm_3loop_da(a, yt, lam)
            dyt, dlam = _p4_coupled_yt_lam_rhs(a, yt, lam) if couple else (0.0, 0.0)
        return np.array([da[0], da[1], da[2], dyt, dlam], dtype=float)

    for _ in range(n_steps):
        k1 = _rhs(y)
        k2 = _rhs(y + 0.5 * h * k1)
        k3 = _rhs(y + 0.5 * h * k2)
        k4 = _rhs(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def _p4_riccati_tc_2l(a_uv: float, n_steps: int = 128, kappa_uv: float = 0.25) -> float:
    k16 = 16.0 * math.pi**2
    du = 11.5 / float(n_steps)
    a4, r = a_uv, kappa_uv

    def _rhs(a_now: float, r_now: float) -> Tuple[float, float]:
        g4_sq = 4.0 * math.pi / max(a_now, 1.0e-6)
        return 2.5 / (2.0 * math.pi) + 424.5 / (8.0 * math.pi**2 * max(a_now, 1.0e-6)), -(g4_sq / k16) * (46.0 * r_now**2 - 53.0 * r_now + 16.0)

    def _step(a_s: float, r_s: float, h: float) -> Tuple[float, float]:
        ka1, kr1 = _rhs(a_s, r_s)
        ka2, kr2 = _rhs(a_s + 0.5 * h * ka1, r_s + 0.5 * h * kr1)
        ka3, kr3 = _rhs(a_s + 0.5 * h * ka2, r_s + 0.5 * h * kr2)
        ka4, kr4 = _rhs(a_s + h * ka3, r_s + h * kr3)
        return a_s + (h / 6.0) * (ka1 + 2.0 * ka2 + 2.0 * ka3 + ka4), r_s + (h / 6.0) * (kr1 + 2.0 * kr2 + 2.0 * kr3 + kr4)

    u = 0.0
    for _ in range(n_steps):
        an, rn = _step(a4, r, du)
        if rn <= 0.0:
            lo, hi = 0.0, du
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                _, rm = _step(a4, r, mid)
                if rm > 0.0:
                    lo = mid
                else:
                    hi = mid
            return u + 0.5 * (lo + hi)
        a4, r = an, rn
        u += du
    return u


def run_pillar4_quarantined_dc05_and_ew_confrontation(
    p2: Dict[str, Any], p3: Dict[str, Any]
) -> Dict[str, Any]:
    """Quarantined Pillar 4 (L5.2.24b_EFT clause 12): DC-05 audit & Pathway A 3L+WH EW readout."""
    b = _IMP_ROUND150_BENCHMARKS
    manifest = json.loads((PROJECT_ROOT / b["MANIFEST_REL_PATH"]).read_text(encoding="utf-8"))
    m_ba = manifest["observables"]["block_a_momentum_grids"]
    m_bb = manifest["observables"]["block_b_bloch_and_shamir"]
    m_bc = manifest["observables"]["block_c_su2_mc"]

    pb = p2["block_a_pathway_b"]
    bd = p2["block_d_uv_couplings"]
    # Compare Pathway B exact infinite-volume CPU integrals vs archived DC-05 NVIDIA L4 manifest
    diff_i1_inf = pb["i1_inf"] - float(m_ba["i1_inf"])
    diff_i1_m025 = pb["i1_m025"] - float(m_ba["sunsets"]["64"]["i1_m025"])
    diff_j_m025 = pb["j_m025"] - float(m_ba["j_m025_inf"])
    rel_j_sun0_fix = (pb["j_sun0"] - float(m_ba["j_sun0_inf"])) / float(m_ba["j_sun0_inf"])
    abs_j_sun0_fix = pb["j_sun0"] - float(m_ba["j_sun0_inf"])
    rel_j_der2 = (pb["j_deriv2"] - float(m_ba["j_deriv2_inf"])) / float(m_ba["j_deriv2_inf"])
    diff_i_eff = pb["i_eff_2l_gold"] - float(m_ba["i_eff_2l_gold"])
    diff_xeq_1l = pb["x_eq_1l_inf"] - float(m_ba["x_eq_1l_inf"])
    diff_xeq_2l = pb["x_eq_2l_gold"] - float(m_ba["x_eq_2l_gold"])

    # Full DC-05 3L + Weinberg-Hall + 2L TI + Sirlin/ACFW M_W + 2L Riccati readout
    f_tri_inf = float(m_bb["f_tri_inf"])
    p1_sh12 = float(m_bb["shamir_m0_1"]["p1_lin"])
    p2_f_su4 = float(m_bb["p2_f_ti_su4"])
    p2_f_su2 = float(m_bb["p2_f_ti_su2"])
    c2_su2 = float(m_bc["c2_over_c1_su2_final"])
    x_eq_2l = pb["x_eq_2l_gold"]

    e_pl, m_z, m_t_pole, m_h = float(b["E_PL_GEV"]), float(b["M_Z_GEV"]), float(b["M_T_POLE_GEV"]), float(b["M_H_GEV"])
    v_ew, g_f = float(b["V_EW_GEV"]), float(b["G_F_GEV_M2"])
    aem0_obs, s2w_obs, as_obs = float(b["ALPHA_EM_CODATA_INV"]), float(b["SIN2_TW_MSBAR_PDG"]), float(b["ALPHA_S_MZ_PDG"])
    m_ps, m_int, f_ew_star = float(b["M_PS_GEV"]), float(b["M_INT_GEV"]), float(b["F_EW_STAR_GEV"])
    mu_uv = e_pl / x_eq_2l
    as_mt = as_obs / (1.0 + ((23.0 / 3.0) * as_obs / (2.0 * math.pi)) * math.log(m_t_pole / m_z))
    x_qcd = as_mt / math.pi
    yt_mt = math.sqrt(2.0) * (m_t_pole / (1.0 + (4.0 / 3.0) * x_qcd + 10.95 * x_qcd**2)) / v_ew
    lam_mt = (m_h * m_h) / (2.0 * v_ew * v_ew)

    b3_ps = np.array(
        [
            2.0 * _p4_pgj_3loop_b2(sp.Integer(4), [(12, sp.Rational(1, 2), sp.Rational(15, 8))]),
            2.0 * _p4_pgj_3loop_b2(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))]),
            2.0 * _p4_pgj_3loop_b2(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))]),
        ],
        dtype=float,
    )
    b3_int = np.array(
        [
            0.0,
            2.0 * _p4_pgj_3loop_b2(sp.Integer(2), [(16, sp.Rational(1, 2), sp.Rational(3, 4)), (3, sp.Integer(2), sp.Integer(2))]),
            2.0 * _p4_pgj_3loop_b2(sp.Integer(3), [(12, sp.Rational(1, 2), sp.Rational(4, 3)), (2, sp.Integer(3), sp.Integer(3))]),
        ],
        dtype=float,
    )
    da_wh = np.array([-7.0 / (30.0 * math.pi), 0.0, -1.0 / (12.0 * math.pi)], dtype=float)
    ln_uv_ps, ln_ps_int, ln_int_mz = math.log(m_ps / mu_uv), math.log(m_int / m_ps), math.log(m_z / m_int)
    xi_star = (v_ew / f_ew_star) ** 2
    m_rho_minus = 0.5 * math.sqrt(3.0 - math.sqrt(5.0)) * _G_RHO_KSRF_BU * f_ew_star
    ds_np = 28.0 * math.pi * xi_star / (_G_RHO_KSRF_BU**2) + (xi_star / (12.0 * math.pi)) * math.log((m_rho_minus / m_h) ** 2)
    dt_np = -(3.0 * xi_star / (16.0 * math.pi * (1.0 - s2w_obs))) * math.log((m_rho_minus / m_h) ** 2) + float(b["L5228_DT_FERM_PHYS"])
    d_lep_mz = (1.0 / (3.0 * math.pi * aem0_obs)) * sum(
        math.log((m_z * m_z) / (ml * ml)) - 5.0 / 3.0
        for ml in (float(b["M_E_GEV"]), float(b["M_MU_GEV"]), float(b["M_TAU_GEV"]))
    )

    def _eval_ew(a_uv: float) -> Dict[str, float]:
        g0_sq = 4.0 * math.pi / a_uv
        t1_4 = (_C1_0_2D4_SYM_BU * 4.0 + _C1_M1_2D4_SYM_BU / 4.0) - (1.0 + _C2_OVER_C1_SU4_F07_BU * g0_sq) * (15.0 / 16.0) * f_tri_inf
        t1_2 = (_C1_0_2D4_SYM_BU * 2.0 + _C1_M1_2D4_SYM_BU / 2.0) - (1.0 + c2_su2 * g0_sq) * (3.0 / 8.0) * f_tri_inf
        d_vec = np.array(
            [
                -4.0 * math.pi * t1_4 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su4 * g0_sq),
                -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq),
                -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq),
            ],
            dtype=float,
        )
        y_ps = _p4_integrate_rk4(np.array([a_uv + d_vec[0], a_uv + d_vec[1], a_uv + d_vec[2], 0.0, 0.0]), ln_uv_ps, 128, "PS", b3_int, b3_ps, False)
        a_sm0 = np.array([0.6 * y_ps[2] + 0.4 * y_ps[0], y_ps[1], y_ps[0]]) + da_wh
        yt_int, lam_int = 0.56, 0.02
        for _ in range(2):
            y_int = _p4_integrate_rk4(np.array([a_sm0[0], a_sm0[1], a_sm0[2], yt_int, lam_int]), ln_ps_int, 128, "INT", b3_int, b3_ps, True)
            y_mz = _p4_integrate_rk4(np.array([y_int[0], y_int[1], y_int[2], yt_mt, lam_mt]), ln_int_mz, 128, "SM", b3_int, b3_ps, True)
            y_up = _p4_integrate_rk4(np.array([y_mz[0], y_mz[1], y_mz[2], yt_mt, lam_mt]), -ln_int_mz, 128, "SM", b3_int, b3_ps, True)
            yt_int, lam_int = float(y_up[3]), float(y_up[4])
        as_mz = 1.0 / float(y_mz[2])
        a_em_mz = float(y_mz[1] + (5.0 / 3.0) * y_mz[0])
        s2w = float(y_mz[1] / a_em_mz)
        d_alpha_tot = d_lep_mz + float(b["DELTA_ALPHA_HAD5"])
        d_h_log, d_h_sq = math.log(m_h / 100.0), (m_h / 100.0) ** 2
        d_t = (m_t_pole / 174.3) ** 2 - 1.0
        mw_sm = 80.3799 - 0.05429 * d_h_log - 0.008939 * d_h_log**2 + 0.0000890 * d_h_log**4 + 0.000161 * (d_h_sq - 1.0) - 1.070 * (d_alpha_tot / 0.05907 - 1.0) + 0.5256 * d_t - 0.0737 * d_t**2 - 0.00179 * d_h_log * d_t + 0.0000659 * d_h_sq * d_t - 0.0795 * (as_mz / 0.119 - 1.0) + 114.9 * (m_z / 91.1875 - 1.0)
        cw2_sm = (mw_sm / m_z) ** 2
        mw_gev = mw_sm + ((1.0 / a_em_mz) * mw_sm / (2.0 * (2.0 * cw2_sm - 1.0))) * (-0.5 * ds_np + cw2_sm * dt_np)
        msbar_os_w = (5.0 / (9.0 * math.pi)) * (20.0 / 3.0) - (1.0 / (6.0 * math.pi)) - (7.0 / (2.0 * math.pi)) * math.log(m_z / mw_gev)
        d_had5 = float(b["DELTA_ALPHA_HAD5"]) * ((1.0 + as_mz / math.pi) / (1.0 + as_obs / math.pi))
        aem0_inv = (a_em_mz + msbar_os_w) / (1.0 - (d_lep_mz + d_had5 + float(b["DELTA_ALPHA_TOP"])))
        f_ew_2l = mu_uv * math.exp(-4.0 * _p4_riccati_tc_2l(a_uv))
        return {
            "a_uv": a_uv,
            "aem0_inv": aem0_inv,
            "aem0_err_pct": (aem0_inv / aem0_obs - 1.0) * 100.0,
            "s2w_mz": s2w,
            "s2w_err_pct": (s2w / s2w_obs - 1.0) * 100.0,
            "as_mz": as_mz,
            "as_err_pct": (as_mz / as_obs - 1.0) * 100.0,
            "mw_gev": mw_gev,
            "mw_pull": (mw_gev - float(b["M_W_PDG_GEV"])) / float(b["M_W_PDG_ERR_GEV"]),
            "f_ew_2l_gev": f_ew_2l,
        }

    prov = p3["provenance"]
    readouts = {
        "r50_r62_u2_actually_mid": _eval_ew(prov["r62_u2_literal"]),
        "r62_mid": _eval_ew(prov["r62_mid_literal"]),
        "true_a0_sg_u2_l2p2": _eval_ew(bd["a_u2_l2p2"]),
        "true_a0_sg_umag_l2p2": _eval_ew(bd["a_umag_l2p2"]),
        "naive_ym_u2_mid": _eval_ew(bd["a_ym_u2_mid"]),
        "naive_ym_u2_lo": _eval_ew(bd["a_ym_u2_lo"]),
        "naive_ym_umag_mid": _eval_ew(bd["a_ym_umag_mid"]),
    }
    ym_u2 = readouts["naive_ym_u2_mid"]
    passed = bool(
        abs(diff_i1_inf) < 1.0e-10
        and abs(diff_i1_m025) < 1.0e-13
        and abs(diff_j_m025) < 1.0e-9
        and abs(rel_j_sun0_fix - 1.170e-4) < 5.0e-6
        and abs(rel_j_der2) < 2.0e-6
        and abs(diff_i_eff) < 1.0e-9
        and abs(diff_xeq_1l) < 1.0e-10
        and abs(diff_xeq_2l) < 1.0e-10
        # Decisive falsification of naive sqrt(sg*sc) proxy
        and abs(ym_u2["aem0_err_pct"]) > 10.0
        and ym_u2["as_mz"] > 0.25
        and abs(ym_u2["mw_pull"]) > 7.0
        and ym_u2["f_ew_2l_gev"] > 1.0e6
    )
    return {
        "passed": passed,
        "quarantine_node": "L5.2.24b_EFT",
        "clause": 12,
        "dc05_diffs": {
            "i1_inf": diff_i1_inf,
            "i1_m025": diff_i1_m025,
            "j_m025": diff_j_m025,
            "j_sun0_abs_fix": abs_j_sun0_fix,
            "j_sun0_rel_fix": rel_j_sun0_fix,
            "j_deriv2_rel": rel_j_der2,
            "i_eff_2l_gold": diff_i_eff,
            "x_eq_1l_inf": diff_xeq_1l,
            "x_eq_2l_gold": diff_xeq_2l,
        },
        "readouts": readouts,
    }


def run_round150_fast_smoke() -> Dict[str, Any]:
    g0 = audit_round150_c01_ast_quarantine()
    ln = audit_round150_lean4_sec132()
    p1 = run_pillar1_exact_sympy_proofs_bu()
    return {
        "all_passed": bool(g0["quarantine_passed"] and ln["passed"] and p1["passed"]),
        "guard0": g0,
        "lean4_sec132": ln,
        "pillar1": p1,
    }


def run_round150_full_closure() -> Dict[str, Any]:
    t0 = time.perf_counter()
    smoke = run_round150_fast_smoke()
    p2 = run_pillar2_pathway_b_and_pathway_a_bu(smoke["pillar1"])
    p3 = run_pillar3_sharp_nogo_milestones_bu(p2)
    p4 = run_pillar4_quarantined_dc05_and_ew_confrontation(p2, p3)
    return {
        "all_passed": bool(smoke["all_passed"] and p2["passed"] and p3["passed"] and p4["passed"]),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "guard0": smoke["guard0"],
        "lean4_sec132": smoke["lean4_sec132"],
        "pillar1": smoke["pillar1"],
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
    }
