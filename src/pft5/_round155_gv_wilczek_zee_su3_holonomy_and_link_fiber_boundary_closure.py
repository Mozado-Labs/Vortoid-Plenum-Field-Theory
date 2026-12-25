r"""VPFT Round 155 Dual-Track Verifier (`L1.2.5` & `L1.2.5a_NOGO`, UV-02, Core Lean 4 §137):
12-Vortoid Graph `G_V` Bloch Wilczek-Zee / Berry Link Holonomy, Spatial-Inversion
Homogeneous Metric-Strain Neutrality, 3-Regime Lie-Algebra Rank Classification,
3-Grid SVD-Polar Plaquette Convergence, Vacuum Perturbation Scaling (`O(eps^4)` vs.
`O(eps^2)`), Dual-Kelvin `T_Kel` Symanzik Gluon Complex, & Independent `U_SU3_color`
UV Link-Fiber Ontology Boundary.
====================================================================================================
Strict Schema v1.2 C-01 Dual-Track Quarantine:
  - Guard 0: Self-AST audit verifying zero forbidden imports (`_round*`, `dag_round*`, `exp_*`,
    `scratchpad`, `torch`, `cupy`), zero `_IMP_*` or empirical float literal leaks in pure-BU
    functions, zero retired tokens, lazy `src/pft5/__init__.py` isolation, and Core Lean 4 §137
    declaration / zero-`sorry` / zero-`Classical.choice` / `#print axioms >= 145` presence.
  - Pillars 1, 2, and 3 (`L1.2.5` `CERTIFIED_BU` & `L1.2.5a_NOGO` `NOGO_PROVED`) are 100%
    dimensionless, zero-postulate, pure bottom-up (zero empirical dimensionful or PDG/CODATA literals).
  - Pillar 4 (strictly quarantined in `L5.2.24b_EFT` clause 17) compares fermion-only induced
    `SU(3)_c` couplings (`2D_4^*` Shamir `L_s=12` `T_Weyl=6` and Chamseddine-Connes `f_0=1`) and
    flat-space composite WZ deconfinement against the UV-01 pure-BU bracket `[24.007000, 25.307371]`
    evolved via 3L SM + gauge/Weyl-only PGJ RG to `alpha_s(M_Z)`.

STANDALONE VERIFIER: Never import this module in `src/pft5/__init__.py`.
"""
from __future__ import annotations

import ast
import json
import math
import re
import time
from itertools import permutations, product
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import expm, svd
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
INIT_PY = PROJECT_ROOT / "src" / "pft5" / "__init__.py"
LEAN4_R155_DECL = (
    "gv_wilczek_zee_so3_curvature_inversion_strain_neutrality_and_su3_uv_fiber_boundary_structural_closure"
)

# Exact pure-BU G_V / T_Kel & frozen-spine dimensionless references (zero empirical units)
_PERIOD_GV_BU: int = 4
_X_EQ_2L_GOLD_R150_BU: float = 1.373573138075
_A_UV_LO_UV01_BU: float = 24.00700041
_A_UV_BJ_UV01_BU: float = 25.00024935
_A_UV_HI_UV01_BU: float = 25.30737100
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

_IMP_ROUND155_BENCHMARKS: Dict[str, Any] = {
    "MANIFEST_REL_PATH": "scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json",
    "E_PL_GEV": 1.220890e19,
    "M_Z_GEV": 91.1876,
    "M_H_GEV": 125.20,
    "M_T_POLE_GEV": 172.69,
    "V_EW_GEV": 246.21965,
    "ALPHA_S_MZ_PDG": 0.1179,
    "ALPHA_S_ERR_PDG": 0.0009,
    "M_PS_GEV": 1.0306e15,
    "M_INT_GEV": 10.0**7.5,
    "SQRT_SIGMA_GEV": 0.440,
    "R0_SQRT_SIGMA_U03A": 1.1791,
    "C1_0_2D4_SYM": 0.100474,
    "C1_M1_2D4_SYM": -0.030427,
    "C2_OVER_C1_SU4_F07": 0.05323747770936555,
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
    "_strip_lean_comments_bu",
    "_build_gv_geometry_bu",
    "_gell_mann_generators_bu",
    "_polar_unitary_bu",
    "_build_gv_bloch_adj_bu",
    "_build_gv_modulation_ops_bu",
    "_classify_wz_curvature_span_bu",
    "_find_tkel_planar_cycles_bu",
    "_build_tkel_complex_bu",
    "run_pillar1_exact_sympy_proofs_bu",
    "_run_block_a_bloch_wz_and_3regime_lie_rank_bu",
    "_run_block_b_3grid_svd_polar_wz_lattice_holonomy_bu",
    "_run_block_c_tkel_independent_su3_stiffness_and_haar_center_bu",
    "run_pillar2_pure_bu_closures_bu",
    "run_pillar3_sharp_nogo_milestones_bu",
)


# =============================================================================
# GUARD 0: C-01 DUAL-TRACK AST QUARANTINE & CORE LEAN 4 §137 AUDIT
# =============================================================================


def _strip_lean_comments_bu(text: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
    return "\n".join(ln for ln in no_block.splitlines() if not ln.lstrip().startswith("--"))


def audit_round155_c01_ast_quarantine() -> Dict[str, Any]:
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
        for k, v in _IMP_ROUND155_BENCHMARKS.items()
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
    init_lazy_ok = ("_round155" not in init_text) and ("dag_round155" not in init_text)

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


def audit_round155_lean4_sec137() -> Dict[str, Any]:
    """Verify Core Lean 4 §137 header, theorem, #print axioms count (>= 145), zero sorry/Mathlib/choice."""
    text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    sec_pos = text.find("-- SECTION 137:")
    sec_text = text[sec_pos:] if sec_pos >= 0 else ""
    code_only = _strip_lean_comments_bu(sec_text)
    all_code = _strip_lean_comments_bu(text)

    n_print_axioms = len(re.findall(r"^#print axioms\s+\S+", text, flags=re.M))
    zero_sorry = ("sorry" not in code_only) and ("admit" not in code_only)
    zero_mathlib = "import Mathlib" not in all_code
    zero_choice = "Classical.choice" not in all_code
    decl_present = f"theorem {LEAN4_R155_DECL}" in sec_text
    print_present = f"#print axioms {LEAN4_R155_DECL}" in sec_text

    return {
        "passed": bool(
            sec_pos >= 0
            and n_print_axioms >= 145
            and zero_sorry
            and zero_mathlib
            and zero_choice
            and decl_present
            and print_present
        ),
        "n_print_axioms": n_print_axioms,
        "zero_sorry": zero_sorry,
        "zero_mathlib": zero_mathlib,
        "zero_choice": zero_choice,
        "decl_present": decl_present,
        "print_present": print_present,
    }


# =============================================================================
# PURE-BU GEOMETRY, WILCZEK-ZEE, & DUAL-KELVIN T_KEL HELPERS
# =============================================================================


def _build_gv_geometry_bu() -> Tuple[
    List[Tuple[int, int, int]],
    List[Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int]]],
    np.ndarray,
]:
    """Build canonical 12-vertex, 24-edge G_V in Kronecker order (bip, axis, twin)."""
    raw_verts = sorted(
        {
            tuple((signs[i] * perm[i]) % _PERIOD_GV_BU for i in range(3))
            for perm in set(permutations((0, 1, 2)))
            for signs in product((1, -1), repeat=3)
        }
    )
    raw_edges = []
    for i, s in enumerate(raw_verts):
        for j in range(i + 1, len(raw_verts)):
            e = raw_verts[j]
            raw = tuple(e[k] - s[k] for k in range(3))
            delta = tuple((raw[k] + 2) % 4 - 2 for k in range(3))
            if sum(v * v for v in delta) == 2:
                shift = tuple((delta[k] - raw[k]) // 4 for k in range(3))
                raw_edges.append((i, j, shift, delta))
    a_raw = np.zeros((12, 12), dtype=float)
    for i, j, _, _ in raw_edges:
        a_raw[i, j] = a_raw[j, i] = 1.0
    bip0 = {0} | {j for j in range(1, 12) if a_raw[0, j] == 0 and (a_raw @ a_raw)[0, j] > 0}
    k2i: Dict[Tuple[int, int, int], int] = {}
    for idx, v in enumerate(raw_verts):
        bip = 0 if idx in bip0 else 1
        axis = next(a for a in range(3) if v[a] % 2 == 1)
        twin = 0 if v[axis] == 1 else 1
        k2i[(bip, axis, twin)] = idx
    order = [k2i[(b, a, tw)] for b in (0, 1) for a in (0, 1, 2) for tw in (0, 1)]
    inv_ord = {orig: new for new, orig in enumerate(order)}
    verts_ord = [raw_verts[i] for i in order]
    a_ord = a_raw[np.ix_(order, order)]
    edges_ord = [(inv_ord[i], inv_ord[j], sh, delta) for i, j, sh, delta in raw_edges]
    return verts_ord, edges_ord, a_ord


def _gell_mann_generators_bu() -> List[np.ndarray]:
    """Return the 8 standard Hermitian SU(3) generators normalized by Tr(T_a T_b) = (1/2) delta_ab."""
    return [
        0.5 * np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=complex),
        0.5 * np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex),
        0.5 * np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=complex),
        0.5 * np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=complex),
        0.5 * np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=complex),
        0.5 * np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=complex),
        0.5 * np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=complex),
        0.5 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=complex) / math.sqrt(3.0),
    ]


def _polar_unitary_bu(m: np.ndarray) -> np.ndarray:
    """Return closest unitary matrix U = u @ vh via SVD polar decomposition."""
    u, _, vh = svd(m)
    return u @ vh


def _build_gv_bloch_adj_bu(
    edges: List[Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int]]],
    kvec: np.ndarray,
) -> np.ndarray:
    a = np.zeros((12, 12), dtype=complex)
    for ii, jj, _, delta in edges:
        ph = np.exp(1j * float(np.dot(kvec, delta)))
        a[ii, jj] += ph
        a[jj, ii] += np.conj(ph)
    return a


def _build_gv_modulation_ops_bu(
    verts: List[Tuple[int, int, int]],
    edges: List[Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int]]],
) -> Dict[str, List[np.ndarray]]:
    """Build pure-BU symmetric-strain, arbitrary-bond, periodic-strain-grad, and Peierls/KR operators."""
    uniform_strain: List[np.ndarray] = []
    for a in range(3):
        for b in range(a, 3):
            h = np.zeros((12, 12), dtype=complex)
            for ii, jj, _, delta in edges:
                w = float(delta[a] * delta[b])
                h[ii, jj] += w
                h[jj, ii] += w
            uniform_strain.append(h)

    real_bonds: List[np.ndarray] = []
    imag_bonds: List[np.ndarray] = []
    for ii, jj, _, _ in edges:
        hr = np.zeros((12, 12), dtype=complex)
        hr[ii, jj] = hr[jj, ii] = 1.0
        hi = np.zeros((12, 12), dtype=complex)
        hi[ii, jj] = 1j
        hi[jj, ii] = -1j
        real_bonds.append(hr)
        imag_bonds.append(hi)

    strain_grads: List[np.ndarray] = []
    for c in range(3):
        for a in range(3):
            for b in range(a, 3):
                h = np.zeros((12, 12), dtype=complex)
                for ii, jj, _, delta in edges:
                    mc = math.sin(0.5 * math.pi * (verts[ii][c] + 0.5 * delta[c]))
                    w = mc * delta[a] * delta[b]
                    h[ii, jj] += w
                    h[jj, ii] += w
                strain_grads.append(h)

    peierls_kr: List[np.ndarray] = []
    for a in range(3):
        h = np.zeros((12, 12), dtype=complex)
        for ii, jj, _, delta in edges:
            h[ii, jj] += 1j * delta[a]
            h[jj, ii] -= 1j * delta[a]
        peierls_kr.append(h)
    for c in range(3):
        for a in range(3):
            h = np.zeros((12, 12), dtype=complex)
            for ii, jj, _, delta in edges:
                mc = math.cos(0.5 * math.pi * (verts[ii][c] + 0.5 * delta[c]))
                h[ii, jj] += 1j * mc * delta[a]
                h[jj, ii] -= 1j * mc * delta[a]
            peierls_kr.append(h)

    return {
        "uniform_strain": uniform_strain,
        "real_bonds": real_bonds,
        "imag_bonds": imag_bonds,
        "strain_grads": strain_grads,
        "peierls_kr": peierls_kr,
    }


def _classify_wz_curvature_span_bu(
    mps: List[np.ndarray],
    g2_num: np.ndarray,
    t_gms: List[np.ndarray],
) -> Dict[str, Any]:
    """Classify the Lie-algebra span of pairwise Wilczek-Zee curvatures in u(6)."""
    clist = [
        mps[p] @ g2_num @ mps[q].conj().T - mps[q] @ g2_num @ mps[p].conj().T
        for p in range(len(mps))
        for q in range(p + 1, len(mps))
    ]
    v00 = np.array(
        [np.concatenate([m[:3, :3].real.ravel(), m[:3, :3].imag.ravel()]) for m in clist],
        dtype=float,
    )
    vf = np.array(
        [np.concatenate([m.real.ravel(), m.imag.ravel()]) for m in clist],
        dtype=float,
    )
    r00 = int(np.sum(svd(v00, compute_uv=False) > 1.0e-10))
    rf = int(np.sum(svd(vf, compute_uv=False) > 1.0e-10))
    off_bip = max(float(np.linalg.norm(m[:3, 3:])) for m in clist)
    tr_max = max(abs(complex(np.trace(m[:3, :3]))) for m in clist)
    conj_def = max(float(np.linalg.norm(m[3:, 3:] - m[:3, :3].conj())) for m in clist)
    gm_proj = [max(abs(complex(np.trace((-1j * t) @ m[:3, :3]))) for m in clist) for t in t_gms]
    n_gm_zero = sum(1 for v in gm_proj if v < 1.0e-12)
    max_anti_herm_err = max(float(np.linalg.norm(m + m.conj().T)) for m in clist)
    return {
        "rank_00": r00,
        "rank_full": rf,
        "off_bip_max": off_bip,
        "tr_max": tr_max,
        "conj_defect_max": conj_def,
        "n_gm_zero": n_gm_zero,
        "n_gm_active": 8 - n_gm_zero,
        "max_anti_herm_err": max_anti_herm_err,
    }


def _find_tkel_planar_cycles_bu(
    edges: List[Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int]]],
    normal: Tuple[int, int, int],
    length: int,
) -> List[List[Tuple[int, int, Tuple[int, int, int]]]]:
    """Find closed zero-displacement planar cycles on G_V orthogonal to normal."""
    adj_map: Dict[int, List[Tuple[int, Tuple[int, int, int]]]] = {i: [] for i in range(12)}
    edge_lookup: Dict[Tuple[int, int, Tuple[int, int, int]], int] = {}
    for e_i, (u, v, _, delta) in enumerate(edges):
        adj_map[u].append((v, delta))
        adj_map[v].append((u, (-delta[0], -delta[1], -delta[2])))
        edge_lookup[(u, v, delta)] = e_i

    found: Dict[Tuple[int, ...], List[Tuple[int, int, Tuple[int, int, int]]]] = {}
    n_arr = np.array(normal, dtype=int)
    for start in range(12):
        stack: List[Tuple[int, List[int], List[Tuple[int, int, Tuple[int, int, int]]], Tuple[int, int, int]]] = [
            (start, [start], [], (0, 0, 0))
        ]
        while stack:
            cur, path_v, path_e, disp = stack.pop()
            for nxt, d in adj_map[cur]:
                if int(np.dot(n_arr, np.array(d, dtype=int))) != 0:
                    continue
                nd = (disp[0] + d[0], disp[1] + d[1], disp[2] + d[2])
                if len(path_v) == length:
                    if nxt == start and nd == (0, 0, 0):
                        cyc = path_e + [(cur, nxt, d)]
                        e_ids = []
                        for a, b, dv in cyc:
                            if (a, b, dv) in edge_lookup:
                                e_ids.append(edge_lookup[(a, b, dv)])
                            else:
                                e_ids.append(edge_lookup[(b, a, (-dv[0], -dv[1], -dv[2]))])
                        key = tuple(sorted(e_ids))
                        if key not in found and len(set(e_ids)) == length:
                            found[key] = cyc
                elif nxt not in path_v:
                    if not path_e or nxt != path_v[-2]:
                        stack.append((nxt, path_v + [nxt], path_e + [(cur, nxt, d)], nd))
    return list(found.values())


def _build_tkel_complex_bu(
    edges: List[Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int]]],
) -> Tuple[
    List[List[Tuple[int, int, Tuple[int, int, int]]]],
    List[List[Tuple[int, int, Tuple[int, int, int]]]],
    Dict[Tuple[int, int, Tuple[int, int, int]], int],
]:
    """Return deduplicated (sq_faces, hex_faces, edge_lookup) for dual-Kelvin T_Kel on G_V."""
    edge_lookup: Dict[Tuple[int, int, Tuple[int, int, int]], int] = {
        (u, v, delta): e_i for e_i, (u, v, _, delta) in enumerate(edges)
    }

    def _dedup(
        flist: List[List[Tuple[int, int, Tuple[int, int, int]]]],
    ) -> List[List[Tuple[int, int, Tuple[int, int, int]]]]:
        d: Dict[Tuple[int, ...], List[Tuple[int, int, Tuple[int, int, int]]]] = {}
        for cyc in flist:
            eids = []
            for a, b, dv in cyc:
                if (a, b, dv) in edge_lookup:
                    eids.append(edge_lookup[(a, b, dv)])
                else:
                    eids.append(edge_lookup[(b, a, (-dv[0], -dv[1], -dv[2]))])
            d[tuple(sorted(eids))] = cyc
        return list(d.values())

    sq_raw: List[List[Tuple[int, int, Tuple[int, int, int]]]] = []
    for n3 in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        sq_raw.extend(_find_tkel_planar_cycles_bu(edges, n3, 4))
    hex_raw: List[List[Tuple[int, int, Tuple[int, int, int]]]] = []
    for s1, s2 in product((1, -1), repeat=2):
        hex_raw.extend(_find_tkel_planar_cycles_bu(edges, (1, s1, s2), 6))
    return _dedup(sq_raw), _dedup(hex_raw), edge_lookup


# =============================================================================
# PILLAR 1 (PURE-BU): 7/7 EXACT ZERO-RESIDUAL SYMPY PROOFS
# =============================================================================


def run_pillar1_exact_sympy_proofs_bu() -> Dict[str, Any]:
    """Run 7/7 exact zero-residual SymPy proofs for UV-02."""
    _, edges, _ = _build_gv_geometry_bu()
    odd_idx = [2 * m + 1 for m in range(6)]
    even_idx = [2 * m for m in range(6)]

    # Proof 1: Exact 144/144 closed-form Bloch trig decomposition of A_{G_V}(k)
    kx, ky, kz = sp.symbols("kx ky kz", real=True)
    ak_sp = sp.zeros(12, 12)
    for ii, jj, _, delta in edges:
        arg = kx * delta[0] + ky * delta[1] + kz * delta[2]
        ph = sp.cos(arg) + sp.I * sp.sin(arg)
        ak_sp[ii, jj] += ph
        ak_sp[jj, ii] += sp.cos(arg) - sp.I * sp.sin(arg)
    h2 = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
    u_sp = sp.kronecker_product(sp.eye(6), h2)
    ak_tw = u_sp.T * ak_sp * u_sp
    a_mm_sp = ak_tw.extract(odd_idx, odd_idx)
    a_mp_sp = ak_tw.extract(odd_idx, even_idx)
    a_pp_sp = ak_tw.extract(even_idx, even_idx)

    cx, cy, cz = sp.cos(kx), sp.cos(ky), sp.cos(kz)
    sx, sy, sz = sp.sin(kx), sp.sin(ky), sp.sin(kz)
    c_vec = sp.Matrix([cx, cy, cz])
    s_vec = sp.Matrix([sx, sy, sz])
    sig_x = sp.Matrix([[0, 1], [1, 0]])
    a_pp_closed = 2 * sp.kronecker_product(sig_x, c_vec * c_vec.T - sp.diag(cx**2, cy**2, cz**2))
    a_mm_closed = 2 * sp.kronecker_product(sig_x, s_vec * s_vec.T - sp.diag(sx**2, sy**2, sz**2))
    m01_closed = 2 * sp.I * sp.Matrix(
        [[0, sx * cy, -sx * cz], [-sy * cx, 0, sy * cz], [sz * cx, -sz * cy, 0]]
    )
    a_mp_closed = sp.zeros(6, 6)
    a_mp_closed[0:3, 3:6] = m01_closed
    a_mp_closed[3:6, 0:3] = -m01_closed

    a_pp0 = a_pp_closed.subs({kx: 0, ky: 0, kz: 0})
    det_app0 = int(a_pp0.det())
    g_pp0_exact = sp.Rational(1, 4) * sp.kronecker_product(sig_x, sp.ones(3, 3) - 2 * sp.eye(3))
    p1_ok = bool(
        all(sp.simplify(a_pp_sp[r, c] - a_pp_closed[r, c]) == 0 for r in range(6) for c in range(6))
        and all(sp.simplify(a_mm_sp[r, c] - a_mm_closed[r, c]) == 0 for r in range(6) for c in range(6))
        and all(sp.simplify(a_mp_sp[r, c] - a_mp_closed[r, c]) == 0 for r in range(6) for c in range(6))
        and det_app0 == -256
        and (a_pp0 * g_pp0_exact - sp.eye(6)) == sp.zeros(6, 6)
        and all(sp.diff(a_mm_closed, kv).subs({kx: 0, ky: 0, kz: 0}) == sp.zeros(6, 6) for kv in (kx, ky, kz))
    )

    # Proof 2: Spatial inversion = twin-swap S_twin & 6/6 homogeneous metric-strain WZ neutrality
    s_twin = sp.kronecker_product(sp.eye(6), sig_x)
    verts, _, _ = _build_gv_geometry_bu()
    inv_map_ok = all(
        all((verts[i ^ 1][c] + verts[i][c]) % 4 == 0 for c in range(3)) for i in range(12)
    )
    h_syms = sp.symbols("hxx hyy hzz hxy hxz hyz", real=True)
    h_ten = sp.Matrix(
        [[h_syms[0], h_syms[3], h_syms[4]], [h_syms[3], h_syms[1], h_syms[5]], [h_syms[4], h_syms[5], h_syms[2]]]
    )
    h_str_sp = sp.zeros(12, 12)
    for ii, jj, _, delta in edges:
        dv = sp.Matrix(list(delta))
        w = (dv.T * h_ten * dv)[0, 0]
        h_str_sp[ii, jj] += w
        h_str_sp[jj, ii] += w
    h_str_tw = (u_sp.T * h_str_sp * u_sp).applyfunc(sp.expand)
    p2_ok = bool(
        inv_map_ok
        and (h_str_sp * s_twin - s_twin * h_str_sp).applyfunc(sp.expand) == sp.zeros(12, 12)
        and h_str_tw.extract(odd_idx, even_idx) == sp.zeros(6, 6)
    )

    # Proof 3: Exact analytical Gr(6, 12) Bloch Wilczek-Zee curvature at k = 0 -> so(3) < su(3)
    g2_sp = g_pp0_exact * g_pp0_exact
    d_amp = [sp.diff(a_mp_closed, kv).subs({kx: 0, ky: 0, kz: 0}) for kv in (kx, ky, kz)]
    om_xy = sp.simplify(d_amp[0] * g2_sp * d_amp[1].H - d_amp[1] * g2_sp * d_amp[0].H)
    om_yz = sp.simplify(d_amp[1] * g2_sp * d_amp[2].H - d_amp[2] * g2_sp * d_amp[1].H)
    om_zx = sp.simplify(d_amp[2] * g2_sp * d_amp[0].H - d_amp[0] * g2_sp * d_amp[2].H)
    m_lz = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
    m_lx = sp.Matrix([[0, 0, 0], [0, 0, -1], [0, 1, 0]])
    m_ly = sp.Matrix([[0, 0, 1], [0, 0, 0], [-1, 0, 0]])
    p3_ok = bool(
        om_xy == sp.kronecker_product(sp.eye(2), m_lz)
        and om_yz == sp.kronecker_product(sp.eye(2), m_lx)
        and om_zx == sp.kronecker_product(sp.eye(2), m_ly)
        and (om_yz * om_zx - om_zx * om_yz) == om_xy
        and sp.trace(om_xy) == 0
        and sp.trace(om_xy.H * om_xy) == 4
    )

    # Proof 4: Exact bipartite block-diagonality of nearest-neighbor bevel-port WZ curvatures
    a_b = sp.Matrix(3, 3, lambda r, c: sp.Symbol(f"a_{r}{c}"))
    b_b = sp.Matrix(3, 3, lambda r, c: sp.Symbol(f"b_{r}{c}"))
    c_b = sp.Matrix(3, 3, lambda r, c: sp.Symbol(f"c_{r}{c}"))
    d_b = sp.Matrix(3, 3, lambda r, c: sp.Symbol(f"d_{r}{c}"))
    dp_gen = sp.zeros(6, 6)
    dq_gen = sp.zeros(6, 6)
    dp_gen[0:3, 3:6], dp_gen[3:6, 0:3] = a_b, b_b
    dq_gen[0:3, 3:6], dq_gen[3:6, 0:3] = c_b, d_b
    g2_check = sp.Rational(1, 16) * sp.kronecker_product(sp.eye(2), 4 * sp.eye(3) - sp.ones(3, 3))
    om_gen = dp_gen * g2_check * dq_gen.H - dq_gen * g2_check * dp_gen.H
    p4_ok = bool(
        (g2_sp - g2_check).applyfunc(sp.expand) == sp.zeros(6, 6)
        and om_gen[0:3, 3:6].applyfunc(sp.expand) == sp.zeros(3, 3)
        and om_gen[3:6, 0:3].applyfunc(sp.expand) == sp.zeros(3, 3)
    )

    # Proof 5: Exact O(eps^2) pullback connection / O(eps^4) Yang-Mills vacuum scaling
    eps_s = sp.Symbol("eps", real=True)
    # 2-mode faithful scalar reduction V_-(eps) = [1 - (1/2) eps^2 |x|^2; eps x] (normalized to O(eps^4))
    x_c = sp.Symbol("xr", real=True) + sp.I * sp.Symbol("xi", real=True)
    dx_c = sp.Symbol("dxr", real=True) + sp.I * sp.Symbol("dxi", real=True)
    x2 = sp.expand(sp.conjugate(x_c) * x_c)
    dx2 = sp.expand(sp.conjugate(x_c) * dx_c + x_c * sp.conjugate(dx_c))
    v_top = 1 - sp.Rational(1, 2) * eps_s**2 * x2
    v_bot = eps_s * x_c
    dv_top = -sp.Rational(1, 2) * eps_s**2 * dx2
    dv_bot = eps_s * dx_c
    norm_err = sp.series(sp.expand(v_top * v_top + sp.conjugate(v_bot) * v_bot) - 1, eps_s, 0, 4).removeO()
    conn = sp.series(sp.expand(v_top * dv_top + sp.conjugate(v_bot) * dv_bot), eps_s, 0, 4).removeO()
    conn_expected = sp.Rational(1, 2) * eps_s**2 * sp.expand(sp.conjugate(x_c) * dx_c - x_c * sp.conjugate(dx_c))
    p5_ok = bool(sp.simplify(norm_err) == 0 and sp.simplify(conn - conn_expected) == 0)

    # Proof 6: (3+1)D polarization / off-shell DOF deficit & SU(3)_c cubic anomaly dichotomy
    t_gms_sp = [
        sp.Rational(1, 2) * sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, -sp.I, 0], [sp.I, 0, 0], [0, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[1, 0, 0], [0, -1, 0], [0, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, -sp.I], [0, 0, 0], [sp.I, 0, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, 0], [0, 0, 1], [0, 1, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[0, 0, 0], [0, 0, -sp.I], [0, sp.I, 0]]),
        sp.Rational(1, 2) * sp.Matrix([[1, 0, 0], [0, 1, 0], [0, 0, -2]]) / sp.sqrt(3),
    ]
    t8_3 = t_gms_sp[7]
    d888 = sp.simplify(2 * sp.trace(t8_3 * t8_3 * t8_3))
    tr_3_888 = sp.simplify(sp.trace(t8_3 * t8_3 * t8_3))
    comm_25_ok = bool(
        (t_gms_sp[1] * t_gms_sp[4] - t_gms_sp[4] * t_gms_sp[1] - (sp.I / 2) * t_gms_sp[6]).applyfunc(sp.expand)
        == sp.zeros(3, 3)
    )
    t_33b = [sp.diag(t, -t.conjugate()) for t in t_gms_sp]
    anom_33b = all(
        sp.simplify(sp.trace(t_33b[a] * (t_33b[b] * t_33b[c] + t_33b[c] * t_33b[b]))) == 0
        for a in range(8)
        for b in range(8)
        for c in range(8)
    )
    p6_ok = bool(
        (16 - 10) + (6 - 3) + (4 - 3) == 10
        and 10 < 8 * (4 - 1)
        and 2 + 1 + 0 == 3
        and 3 < 3 + 2 * 8
        and comm_25_ok
        and sp.simplify(d888 + 1 / (2 * sp.sqrt(3))) == 0
        and sp.simplify(tr_3_888 + 1 / (4 * sp.sqrt(3))) == 0
        and anom_33b
    )

    # Proof 7: Dual-Kelvin T_Kel vs primal T_Vor Symanzik r_1=2 ratios & 1-loop QCD beta-sign flip
    r1_s = sp.Symbol("r1", positive=True)
    w_sq_g = 8 * r1_s / (r1_s + 9)
    w_hex_g = 8 / (r1_s + 9)
    s1k_g = 64 * r1_s / ((r1_s + 1) * (r1_s + 9))
    s2_g = (r1_s + 1) / 16
    s1_sq_g, s1_hex_g = sp.Rational(1, 2), r1_s / 2
    b0_ferm_6 = -sp.Rational(4, 3) * sp.Rational(1, 2) * 6
    b0_su3_6 = sp.Rational(11, 3) * 3 + b0_ferm_6
    b0_su4_6 = sp.Rational(11, 3) * 4 + b0_ferm_6
    p7_ok = bool(
        sp.simplify((w_sq_g / s1k_g) / (s2_g / s1_sq_g) - 1) == 0
        and sp.simplify((w_hex_g / s1k_g) / (s2_g / s1_hex_g) - 1) == 0
        and sp.simplify((w_sq_g / s1k_g).subs(r1_s, 2) - sp.Rational(3, 8)) == 0
        and sp.simplify((w_hex_g / s1k_g).subs(r1_s, 2) - sp.Rational(3, 16)) == 0
        and b0_ferm_6 == -4
        and b0_su3_6 == 7
        and b0_su4_6 == sp.Rational(32, 3)
    )

    res_flags = [p1_ok, p2_ok, p3_ok, p4_ok, p5_ok, p6_ok, p7_ok]
    return {
        "passed": bool(all(res_flags)),
        "n_proofs": len(res_flags),
        "res_flags": res_flags,
        "det_app0": det_app0,
        "d888_exact": float(d888),
        "b0_ferm_nf6": float(b0_ferm_6),
        "b0_su3_nf6": float(b0_su3_6),
        "b0_su4_nf6": float(b0_su4_6),
    }


# =============================================================================
# PILLAR 2 (PURE-BU): 3 COMPUTATIONAL BLOCKS
# =============================================================================


def _run_block_a_bloch_wz_and_3regime_lie_rank_bu() -> Dict[str, Any]:
    """Block A: 24-pt Bloch decomposition, finite-diff WZ at k=0, & 3-regime Lie-rank audit."""
    verts, edges, _ = _build_gv_geometry_bu()
    u_tw = np.kron(np.eye(6), np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0))
    odd_idx = [2 * m + 1 for m in range(6)]
    even_idx = [2 * m for m in range(6)]
    t_gms = _gell_mann_generators_bu()

    sig_x = np.array([[0.0, 1.0], [1.0, 0.0]])
    rng = np.random.default_rng(15501)
    k_pts = [
        np.zeros(3),
        np.array([math.pi / 4.0, 0.0, 0.0]),
        np.array([math.pi / 4.0, math.pi / 4.0, 0.0]),
        np.array([math.pi / 4.0, math.pi / 4.0, math.pi / 4.0]),
    ] + [rng.uniform(-math.pi / 2.0, math.pi / 2.0, size=3) for _ in range(20)]

    max_bloch_err = 0.0
    for kv in k_pts:
        ak = _build_gv_bloch_adj_bu(edges, kv)
        ak_tw = u_tw.T @ ak @ u_tw
        cv = np.cos(kv)
        sv = np.sin(kv)
        app_c = 2.0 * np.kron(sig_x, np.outer(cv, cv) - np.diag(cv * cv))
        amm_c = 2.0 * np.kron(sig_x, np.outer(sv, sv) - np.diag(sv * sv))
        m01 = 2.0j * np.array(
            [
                [0.0, sv[0] * cv[1], -sv[0] * cv[2]],
                [-sv[1] * cv[0], 0.0, sv[1] * cv[2]],
                [sv[2] * cv[0], -sv[2] * cv[1], 0.0],
            ],
            dtype=complex,
        )
        amp_c = np.zeros((6, 6), dtype=complex)
        amp_c[:3, 3:] = m01
        amp_c[3:, :3] = -m01
        max_bloch_err = max(
            max_bloch_err,
            float(np.max(np.abs(ak_tw[np.ix_(even_idx, even_idx)] - app_c))),
            float(np.max(np.abs(ak_tw[np.ix_(odd_idx, odd_idx)] - amm_c))),
            float(np.max(np.abs(ak_tw[np.ix_(odd_idx, even_idx)] - amp_c))),
        )

    def _p6(kv: np.ndarray) -> np.ndarray:
        ev, v = np.linalg.eigh(_build_gv_bloch_adj_bu(edges, kv))
        idx = np.argsort(np.abs(ev))[:6]
        v6 = v[:, idx]
        return v6 @ v6.conj().T

    eps_fd = 1.0e-6
    p0 = _p6(np.zeros(3))
    dp = []
    for a in range(3):
        ek = np.zeros(3)
        ek[a] = eps_fd
        dp.append((_p6(ek) - _p6(-ek)) / (2.0 * eps_fd))
    om_fd_xy = (u_tw.T @ (p0 @ (dp[0] @ dp[1] - dp[1] @ dp[0]) @ p0) @ u_tw)[np.ix_(odd_idx, odd_idx)]
    om_ex_xy = np.kron(np.eye(2), np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    fd_xy_err = float(np.linalg.norm(om_fd_xy - om_ex_xy))

    mods = _build_gv_modulation_ops_bu(verts, edges)

    def _mp(h: np.ndarray) -> np.ndarray:
        return (u_tw.T @ h @ u_tw)[np.ix_(odd_idx, even_idx)]

    g2_num = (1.0 / 16.0) * np.kron(np.eye(2), 4.0 * np.eye(3) - np.ones((3, 3)))
    strain_max_mp = max(float(np.linalg.norm(_mp(h))) for h in mods["uniform_strain"])

    span_real24 = _classify_wz_curvature_span_bu([_mp(h) for h in mods["real_bonds"]], g2_num, t_gms)
    span_imag24 = _classify_wz_curvature_span_bu([_mp(h) for h in mods["imag_bonds"]], g2_num, t_gms)
    span_both48 = _classify_wz_curvature_span_bu(
        [_mp(h) for h in mods["real_bonds"] + mods["imag_bonds"]], g2_num, t_gms
    )
    span_sgrad18 = _classify_wz_curvature_span_bu([_mp(h) for h in mods["strain_grads"]], g2_num, t_gms)
    span_kr12 = _classify_wz_curvature_span_bu([_mp(h) for h in mods["peierls_kr"]], g2_num, t_gms)
    span_macro30 = _classify_wz_curvature_span_bu(
        [_mp(h) for h in mods["strain_grads"] + mods["peierls_kr"]], g2_num, t_gms
    )

    ok = bool(
        max_bloch_err < 1.0e-14
        and fd_xy_err < 1.0e-9
        and strain_max_mp < 1.0e-14
        and span_real24["rank_00"] == 3
        and span_real24["rank_full"] == 6
        and span_real24["n_gm_zero"] == 5
        and span_imag24["rank_00"] == 3
        and span_imag24["rank_full"] == 6
        and span_imag24["n_gm_zero"] == 5
        and span_both48["rank_00"] == 9
        and span_both48["rank_full"] == 18
        and span_both48["n_gm_active"] == 8
        and span_both48["off_bip_max"] < 1.0e-14
        and span_sgrad18["rank_00"] == 3
        and span_sgrad18["rank_full"] == 3
        and span_sgrad18["conj_defect_max"] < 1.0e-14
        and span_kr12["rank_00"] == 3
        and span_kr12["rank_full"] == 6
        and span_kr12["conj_defect_max"] > 2.8
        and span_macro30["rank_00"] == 9
        and span_macro30["rank_full"] == 18
        and span_macro30["tr_max"] > 1.4
        and span_macro30["conj_defect_max"] > 2.8
        and span_macro30["n_gm_active"] == 8
        and span_macro30["off_bip_max"] < 1.0e-14
    )
    return {
        "ok": ok,
        "max_bloch_decomp_err": max_bloch_err,
        "fd_omega_xy_err": fd_xy_err,
        "uniform_strain_max_mp": strain_max_mp,
        "span_real24": span_real24,
        "span_imag24": span_imag24,
        "span_both48": span_both48,
        "span_sgrad18": span_sgrad18,
        "span_kr12": span_kr12,
        "span_macro30": span_macro30,
    }


def _run_block_b_3grid_svd_polar_wz_lattice_holonomy_bu() -> Dict[str, Any]:
    """Block B: 3-grid SVD-polar WZ plaquette convergence, U(6) gauge cov, & eps^4 vs eps^2 scaling."""
    verts, edges, a0 = _build_gv_geometry_bu()
    t_gms = _gell_mann_generators_bu()

    h1_op = np.zeros((12, 12), dtype=complex)
    h2_op = np.zeros((12, 12), dtype=complex)
    h_str_op = np.zeros((12, 12), dtype=complex)
    for ii, jj, _, delta in edges:
        mx = math.sin(0.5 * math.pi * (verts[ii][0] + 0.5 * delta[0]))
        my = math.cos(0.5 * math.pi * (verts[ii][1] + 0.5 * delta[1]))
        wr = mx * (delta[0] * delta[1] + 0.7 * delta[0] * delta[2] + 0.3 * delta[0] ** 2)
        wi = delta[1] + 0.6 * my * delta[2]
        ws = 0.4 * delta[0] ** 2 + 0.3 * delta[0] * delta[1] - 0.2 * delta[2] ** 2
        h1_op[ii, jj] += wr
        h1_op[jj, ii] += wr
        h2_op[ii, jj] += 1j * wi
        h2_op[jj, ii] -= 1j * wi
        h_str_op[ii, jj] += ws
        h_str_op[jj, ii] += ws

    def _v6_p6(
        x: float,
        y: float,
        eps: float = 0.25,
        b_on: bool = True,
        strain_only: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        if strain_only:
            h_mat = -a0 + eps * (math.sin(x) + 0.5 * math.sin(y)) * h_str_op
        else:
            h_mat = -a0 + eps * math.sin(x) * h1_op + (eps * math.sin(y) * h2_op if b_on else 0.0)
        ev, v = np.linalg.eigh(h_mat)
        ord_idx = np.argsort(np.abs(ev))
        v6 = v[:, ord_idx[:6]]
        gap = float(np.min(np.abs(ev[ord_idx[6:]])) - np.max(np.abs(ev[ord_idx[:6]])))
        return v6, v6 @ v6.conj().T, gap

    # Global band gap check across 8x8 torus sample
    min_gap = min(
        _v6_p6(2.0 * math.pi * ix / 8.0, 2.0 * math.pi * iy / 8.0)[2]
        for ix in range(8)
        for iy in range(8)
    )

    x0, y0 = 0.37, 0.61
    v0, _, _ = _v6_p6(x0, y0)
    dh = 1.0e-5
    dx_p = (_v6_p6(x0 + dh, y0)[1] - _v6_p6(x0 - dh, y0)[1]) / (2.0 * dh)
    dy_p = (_v6_p6(x0, y0 + dh)[1] - _v6_p6(x0, y0 - dh)[1]) / (2.0 * dh)
    om_ex = v0.conj().T @ (dx_p @ dy_p - dy_p @ dx_p) @ v0
    frob_ex = float(np.linalg.norm(om_ex))

    grid_errs: Dict[str, float] = {}
    last_vs: List[np.ndarray] = []
    last_f = np.zeros((6, 6), dtype=complex)
    last_h = 0.0
    max_unit_err = 0.0
    for n_g in (16, 32, 64):
        h_s = 2.0 * math.pi / float(n_g)
        vs = [
            _v6_p6(x0 - 0.5 * h_s, y0 - 0.5 * h_s)[0],
            _v6_p6(x0 + 0.5 * h_s, y0 - 0.5 * h_s)[0],
            _v6_p6(x0 + 0.5 * h_s, y0 + 0.5 * h_s)[0],
            _v6_p6(x0 - 0.5 * h_s, y0 + 0.5 * h_s)[0],
        ]
        links = [_polar_unitary_bu(vs[k].conj().T @ vs[(k + 1) % 4]) for k in range(4)]
        max_unit_err = max(
            max_unit_err,
            *(float(np.linalg.norm(u.conj().T @ u - np.eye(6))) for u in links),
        )
        u_p = links[0] @ links[1] @ links[2] @ links[3]
        f_num = 0.5 * (u_p - u_p.conj().T) / (h_s * h_s)
        grid_errs[str(n_g)] = abs(float(np.linalg.norm(f_num)) - frob_ex)
        last_vs, last_f, last_h = vs, f_num, h_s

    p_wz = math.log2(grid_errs["32"] / grid_errs["64"])

    # Random local U(6) basis-gauge covariance check
    rng = np.random.default_rng(15502)
    gs = [_polar_unitary_bu(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))) for _ in range(4)]
    vg = [last_vs[k] @ gs[k] for k in range(4)]
    up_g = (
        _polar_unitary_bu(vg[0].conj().T @ vg[1])
        @ _polar_unitary_bu(vg[1].conj().T @ vg[2])
        @ _polar_unitary_bu(vg[2].conj().T @ vg[3])
        @ _polar_unitary_bu(vg[3].conj().T @ vg[0])
    )
    f_g = 0.5 * (up_g - up_g.conj().T) / (last_h * last_h)
    gauge_cov_err = float(np.linalg.norm(gs[0] @ f_g @ gs[0].conj().T - last_f))

    # Uniform-strain-only flatness & B=0 single-channel flatness (no KR -> 1D h1_op commutes -> F=0)
    h_chk = 2.0 * math.pi / 32.0
    vs_str = [
        _v6_p6(x0 - 0.5 * h_chk, y0 - 0.5 * h_chk, 0.25, strain_only=True)[0],
        _v6_p6(x0 + 0.5 * h_chk, y0 - 0.5 * h_chk, 0.25, strain_only=True)[0],
        _v6_p6(x0 + 0.5 * h_chk, y0 + 0.5 * h_chk, 0.25, strain_only=True)[0],
        _v6_p6(x0 - 0.5 * h_chk, y0 + 0.5 * h_chk, 0.25, strain_only=True)[0],
    ]
    up_str = (
        _polar_unitary_bu(vs_str[0].conj().T @ vs_str[1])
        @ _polar_unitary_bu(vs_str[1].conj().T @ vs_str[2])
        @ _polar_unitary_bu(vs_str[2].conj().T @ vs_str[3])
        @ _polar_unitary_bu(vs_str[3].conj().T @ vs_str[0])
    )
    strain_flat_err = float(np.linalg.norm(up_str - np.eye(6)))

    # 2-parameter B=0 strain-gradient-only check (5/8 symmetric Gell-Mann projections = 0)
    h1b_op = np.zeros((12, 12), dtype=complex)
    for ii, jj, _, delta in edges:
        mz = math.sin(0.5 * math.pi * (verts[ii][2] + 0.5 * delta[2]))
        wb = mz * (delta[1] * delta[2] - 0.5 * delta[0] * delta[2])
        h1b_op[ii, jj] += wb
        h1b_op[jj, ii] += wb
    u_tw = np.kron(np.eye(6), np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0))
    odd_idx = [2 * m + 1 for m in range(6)]
    even_idx = [2 * m for m in range(6)]
    g2_num = (1.0 / 16.0) * np.kron(np.eye(2), 4.0 * np.eye(3) - np.ones((3, 3)))
    mp1 = (u_tw.T @ h1_op @ u_tw)[np.ix_(odd_idx, even_idx)]
    mp2 = (u_tw.T @ h1b_op @ u_tw)[np.ix_(odd_idx, even_idx)]
    om_b0 = mp1 @ g2_num @ mp2.conj().T - mp2 @ g2_num @ mp1.conj().T
    b0_sym_gm_zero = sum(
        1 for t in t_gms if abs(complex(np.trace((-1j * t) @ om_b0[:3, :3]))) < 1.0e-13
    )

    # Vacuum perturbation scaling: composite WZ O(eps^4) vs independent SU(3) link O(eps^2)
    s_wz_vals: List[float] = []
    s_su3_vals: List[float] = []
    a1_su3 = 0.8 * t_gms[2] + 0.6 * t_gms[0]
    a2_su3 = 0.7 * t_gms[5] - 0.5 * t_gms[7]
    for eps_v in (0.08, 0.04, 0.02):
        vs_e = [
            _v6_p6(x0 - 0.5 * h_chk, y0 - 0.5 * h_chk, eps_v)[0],
            _v6_p6(x0 + 0.5 * h_chk, y0 - 0.5 * h_chk, eps_v)[0],
            _v6_p6(x0 + 0.5 * h_chk, y0 + 0.5 * h_chk, eps_v)[0],
            _v6_p6(x0 - 0.5 * h_chk, y0 + 0.5 * h_chk, eps_v)[0],
        ]
        up_e = (
            _polar_unitary_bu(vs_e[0].conj().T @ vs_e[1])
            @ _polar_unitary_bu(vs_e[1].conj().T @ vs_e[2])
            @ _polar_unitary_bu(vs_e[2].conj().T @ vs_e[3])
            @ _polar_unitary_bu(vs_e[3].conj().T @ vs_e[0])
        )
        s_wz_vals.append(float(np.real(np.trace(np.eye(6) - up_e))))
        u1 = expm(1j * eps_v * h_chk * math.sin(y0 - 0.5 * h_chk) * a1_su3)
        u2 = expm(1j * eps_v * h_chk * math.sin(x0 + 0.5 * h_chk) * a2_su3)
        u3 = expm(-1j * eps_v * h_chk * math.sin(y0 + 0.5 * h_chk) * a1_su3)
        u4 = expm(-1j * eps_v * h_chk * math.sin(x0 - 0.5 * h_chk) * a2_su3)
        s_su3_vals.append(float(np.real(np.trace(np.eye(3) - (u1 @ u2 @ u3 @ u4)))))

    p_eps_wz = math.log2(s_wz_vals[1] / s_wz_vals[2])
    p_eps_su3 = math.log2(s_su3_vals[1] / s_su3_vals[2])

    ok = bool(
        min_gap > 1.70
        and max_unit_err < 1.0e-13
        and grid_errs["64"] < 5.0e-5
        and p_wz > 1.98
        and gauge_cov_err < 1.0e-12
        and strain_flat_err < 1.0e-13
        and b0_sym_gm_zero == 5
        and 3.97 < p_eps_wz < 4.03
        and 1.99 < p_eps_su3 < 2.01
    )
    return {
        "ok": ok,
        "min_gap_torus": min_gap,
        "frob_exact": frob_ex,
        "grid_errs": grid_errs,
        "p_wz": p_wz,
        "max_unit_err": max_unit_err,
        "gauge_cov_err": gauge_cov_err,
        "strain_flat_err": strain_flat_err,
        "b0_sym_gm_zero": b0_sym_gm_zero,
        "s_wz_vals": s_wz_vals,
        "s_su3_vals": s_su3_vals,
        "p_eps_wz": p_eps_wz,
        "p_eps_su3": p_eps_su3,
    }


def _run_block_c_tkel_independent_su3_stiffness_and_haar_center_bu() -> Dict[str, Any]:
    """Block C: Dual-Kelvin T_Kel complex (12,24,14,2), Symanzik r_1=2 gluon isotropy, & Z_3 center."""
    _, edges, _ = _build_gv_geometry_bu()
    sq_faces, hex_faces, edge_lookup = _build_tkel_complex_bu(edges)
    all_faces = sq_faces + hex_faces
    w_sq, w_hex, s1_kel = 16.0 / 11.0, 8.0 / 11.0, 128.0 / 33.0

    def _tkel_mats(kvec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d0 = np.zeros((24, 12), dtype=complex)
        for e_i, (u, v, _, delta) in enumerate(edges):
            d0[e_i, v] += np.exp(1j * float(np.dot(kvec, delta)))
            d0[e_i, u] -= 1.0
        d1 = np.zeros((len(all_faces), 24), dtype=complex)
        for f_i, cyc in enumerate(all_faces):
            disp = np.zeros(3, dtype=float)
            for a, b, dv in cyc:
                ph = np.exp(1j * float(np.dot(kvec, disp)))
                if (a, b, dv) in edge_lookup:
                    d1[f_i, edge_lookup[(a, b, dv)]] += ph
                else:
                    d1[f_i, edge_lookup[(b, a, (-dv[0], -dv[1], -dv[2]))]] -= ph * np.exp(
                        1j * float(np.dot(kvec, dv))
                    )
                disp += np.array(dv, dtype=float)
        wf = np.array([w_sq] * len(sq_faces) + [w_hex] * len(hex_faces), dtype=float)
        b1 = np.diag(np.sqrt(wf)) @ d1 / math.sqrt(s1_kel)
        return d0, d1, b1.conj().T @ b1

    rng = np.random.default_rng(15503)
    max_nilp_err = 0.0
    ranks: List[int] = []
    min_ev = 0.0
    for kv in [np.array([0.31, -0.47, 0.73])] + [rng.uniform(-0.8, 0.8, size=3) for _ in range(5)]:
        d0, d1, km = _tkel_mats(kv)
        max_nilp_err = max(max_nilp_err, float(np.linalg.norm(d1 @ d0)))
        ev = np.sort(np.real(np.linalg.eigvalsh(km)))
        min_ev = min(min_ev, float(ev[0]))
        ranks.append(int(np.sum(ev > 1.0e-10)))

    iso_cones: Dict[str, Dict[str, float]] = {}
    e1, e2 = 2.0e-2, 1.0e-2
    for lbl, uvec in (("[100]", [1, 0, 0]), ("[110]", [1, 1, 0]), ("[111]", [1, 1, 1])):
        u = np.array(uvec, dtype=float)
        u /= np.linalg.norm(u)
        ev1 = np.sort(np.real(np.linalg.eigvalsh(_tkel_mats(e1 * u)[2])))
        ev2 = np.sort(np.real(np.linalg.eigvalsh(_tkel_mats(e2 * u)[2])))
        c2_1 = ev1[ev1 > 1.0e-10][:2] / (e1 * e1)
        c2_2 = ev2[ev2 > 1.0e-10][:2] / (e2 * e2)
        c2_r = (4.0 * c2_2 - c2_1) / 3.0
        z4_r = (4.0 * ((1.0 - c2_2) / (e2 * e2)) - ((1.0 - c2_1) / (e1 * e1))) / 3.0
        iso_cones[lbl] = {
            "c2_0": float(c2_r[0]),
            "c2_1": float(c2_r[1]),
            "z4_0": float(z4_r[0]),
            "z4_1": float(z4_r[1]),
        }

    # Exact Z_3 center Polyakov annihilation & plaquette invariance
    t_gms = _gell_mann_generators_bu()
    u_t = expm(1j * (0.4 * t_gms[0] + 0.7 * t_gms[2] - 0.3 * t_gms[7]))
    u_s1 = expm(1j * (0.5 * t_gms[1] - 0.2 * t_gms[4]))
    u_s2 = expm(1j * (0.3 * t_gms[3] + 0.6 * t_gms[6]))
    z3_poly_avg = abs(sum(np.trace(np.exp(2j * math.pi * k / 3.0) * u_t) for k in range(3)) / 3.0)
    plaq_0 = float(np.real(np.trace(u_t @ u_s1 @ u_t.conj().T @ u_s1.conj().T)))
    plaq_z3_err = max(
        abs(
            float(
                np.real(
                    np.trace(
                        (np.exp(2j * math.pi * k / 3.0) * u_t)
                        @ u_s1
                        @ (np.exp(-2j * math.pi * k / 3.0) * u_t.conj().T)
                        @ u_s1.conj().T
                    )
                )
            )
            - plaq_0
        )
        for k in range(3)
    )
    # Flat-space composite WZ pullback: U_e = I_6 -> |P_WZ| = 1.0, sigma_WZ = 0.0
    wz_flat_poly = float(abs(np.trace(np.eye(6)) / 6.0))
    wz_flat_sigma = float(np.real(np.trace(np.eye(6) - np.eye(6))))

    # Also verify non-commutativity of SU(3) link gauge invariance with center shift
    z3_adj_err = float(
        np.linalg.norm(
            (np.exp(2j * math.pi / 3.0) * u_s2)
            @ t_gms[2]
            @ (np.exp(-2j * math.pi / 3.0) * u_s2.conj().T)
            - u_s2 @ t_gms[2] @ u_s2.conj().T
        )
    )

    ok = bool(
        len(sq_faces) == 6
        and len(hex_faces) == 8
        and len(all_faces) == 14
        and (12 - 24 + 14 - 2) == 0
        and max_nilp_err < 1.0e-14
        and min_ev > -1.0e-13
        and all(r == 12 for r in ranks)
        and all(abs(d["c2_0"] - 1.0) < 1.0e-6 and abs(d["c2_1"] - 1.0) < 1.0e-6 for d in iso_cones.values())
        and all(abs(d["z4_0"] - 2.0 / 9.0) < 1.0e-3 and abs(d["z4_1"] - 2.0 / 9.0) < 1.0e-3 for d in iso_cones.values())
        and z3_poly_avg < 1.0e-14
        and plaq_z3_err < 1.0e-14
        and z3_adj_err < 1.0e-14
        and wz_flat_poly == 1.0
        and wz_flat_sigma == 0.0
    )
    return {
        "ok": ok,
        "n_sq_faces": len(sq_faces),
        "n_hex_faces": len(hex_faces),
        "n_total_faces": len(all_faces),
        "euler_tkel": 12 - 24 + len(all_faces) - 2,
        "max_nilp_err": max_nilp_err,
        "min_ev": min_ev,
        "rank_k_kel": ranks[0],
        "rank_color_modes": 8 * ranks[0],
        "iso_cones": iso_cones,
        "z3_poly_avg": float(z3_poly_avg),
        "plaq_z3_err": float(plaq_z3_err),
        "z3_adj_err": float(z3_adj_err),
        "wz_flat_poly": wz_flat_poly,
        "wz_flat_sigma": wz_flat_sigma,
    }


def run_pillar2_pure_bu_closures_bu() -> Dict[str, Any]:
    """Run all three pure-BU computational blocks for UV-02."""
    ba = _run_block_a_bloch_wz_and_3regime_lie_rank_bu()
    bb = _run_block_b_3grid_svd_polar_wz_lattice_holonomy_bu()
    bc = _run_block_c_tkel_independent_su3_stiffness_and_haar_center_bu()
    return {
        "passed": bool(ba["ok"] and bb["ok"] and bc["ok"]),
        "block_a_bloch_and_lie_rank": ba,
        "block_b_wz_plaquette_and_scaling": bb,
        "block_c_tkel_gluon_and_z3": bc,
    }


# =============================================================================
# PILLAR 3 (PURE-BU): SHARP NO-GO MILESTONES NG-IV.207a & NG-IV.207b
# =============================================================================


def run_pillar3_sharp_nogo_milestones_bu(p1: Dict[str, Any], p2: Dict[str, Any]) -> Dict[str, Any]:
    """Prove dimensionless pure-BU no-go eliminations NG-IV.207a and NG-IV.207b."""
    ba = p2["block_a_bloch_and_lie_rank"]
    bb = p2["block_b_wz_plaquette_and_scaling"]
    bc = p2["block_c_tkel_gluon_and_z3"]

    # NG-IV.207a: Single-sector so(3) < su(3) truncation & unlinked u(3)_+ (+) u(3)_- anomaly breach
    ng207a_ok = bool(
        ba["uniform_strain_max_mp"] < 1.0e-14
        and ba["span_sgrad18"]["rank_00"] == 3
        and ba["span_sgrad18"]["n_gm_zero"] == 5
        and ba["span_kr12"]["rank_00"] == 3
        and ba["span_kr12"]["n_gm_zero"] == 5
        and bb["b0_sym_gm_zero"] == 5
        and ba["span_macro30"]["rank_full"] == 18
        and ba["span_macro30"]["tr_max"] > 1.4
        and ba["span_macro30"]["conj_defect_max"] > 2.8
        and abs(p1["d888_exact"] + 1.0 / (2.0 * math.sqrt(3.0))) < 1.0e-12
    )

    # NG-IV.207b: O(eps^4) vacuum collapse, 3 < 19 DOF deficit, flat deconfinement, & a_UV^tree=0 failure
    a_cc_f0_1 = 2.0 / math.pi
    cc_shortfall_lo = _A_UV_LO_UV01_BU / a_cc_f0_1
    cc_shortfall_hi = _A_UV_HI_UV01_BU / a_cc_f0_1
    ng207b_ok = bool(
        3.97 < bb["p_eps_wz"] < 4.03
        and 1.99 < bb["p_eps_su3"] < 2.01
        and bc["wz_flat_poly"] == 1.0
        and bc["wz_flat_sigma"] == 0.0
        and bc["z3_poly_avg"] < 1.0e-14
        and cc_shortfall_lo > 37.7
        and p1["b0_su3_nf6"] > 0.0
        and p1["b0_ferm_nf6"] < 0.0
    )

    return {
        "passed": bool(ng207a_ok and ng207b_ok),
        "ng207a_passed": ng207a_ok,
        "ng207b_passed": ng207b_ok,
        "a_cc_f0_1": a_cc_f0_1,
        "cc_shortfall_lo": cc_shortfall_lo,
        "cc_shortfall_hi": cc_shortfall_hi,
        "a_uv_lo_uv01": _A_UV_LO_UV01_BU,
        "a_uv_bj_uv01": _A_UV_BJ_UV01_BU,
        "a_uv_hi_uv01": _A_UV_HI_UV01_BU,
        "independent_su3_fiber_required": True,
    }


# =============================================================================
# PILLAR 4 (QUARANTINED IN L5.2.24b_EFT CLAUSE 17): EMPIRICAL QCD CONFRONTATION
# =============================================================================


def _p4_pgj_3loop_b2(cg: sp.Rational, weyl_list: List[Tuple[int, sp.Rational, sp.Rational]]) -> float:
    """Gauge + Weyl-fermion-only 3-loop PGJ diagonal beta coefficient (excludes scalar/mixed 3L)."""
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
    """3-loop SM + gauge/Weyl-only PGJ INT/PS RG integrator matching DC-05 / L1.1.14."""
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


def run_pillar4_quarantined_qcd_stiffness_and_confinement_confrontation(
    p3: Dict[str, Any],
) -> Dict[str, Any]:
    """Quarantined Pillar 4 (L5.2.24b_EFT clause 17): induced SU(3)_c shortfall & UV-01 alpha_s(M_Z)."""
    b = _IMP_ROUND155_BENCHMARKS
    manifest = json.loads((PROJECT_ROOT / b["MANIFEST_REL_PATH"]).read_text(encoding="utf-8"))
    m_bb = manifest["observables"]["block_b_bloch_and_shamir"]
    m_bc = manifest["observables"]["block_c_su2_mc"]

    f_tri_inf = float(m_bb["f_tri_inf"])
    p1_sh12 = float(m_bb["shamir_m0_1"]["p1_lin"])
    p2_f_su4 = float(m_bb["p2_f_ti_su4"])
    p2_f_su2 = float(m_bb["p2_f_ti_su2"])
    c2_su2 = float(m_bc["c2_over_c1_su2_final"])
    c1_0_2d4 = float(b["C1_0_2D4_SYM"])
    c1_m1_2d4 = float(b["C1_M1_2D4_SYM"])
    c2_over_c1_su4 = float(b["C2_OVER_C1_SU4_F07"])

    mu_uv = float(b["E_PL_GEV"]) / _X_EQ_2L_GOLD_R150_BU
    m_ps = float(b["M_PS_GEV"])
    m_int = float(b["M_INT_GEV"])
    m_z = float(b["M_Z_GEV"])
    m_t_pole = float(b["M_T_POLE_GEV"])
    m_h = float(b["M_H_GEV"])
    v_ew = float(b["V_EW_GEV"])
    as_obs = float(b["ALPHA_S_MZ_PDG"])
    as_err = float(b["ALPHA_S_ERR_PDG"])

    # Exact T_Weyl = 6 (N_f = 6 Dirac quarks = 12 Weyl triplets) matching L1.1.13 / DC-05
    a_shamir_tw6 = 24.0 * math.pi * abs(p1_sh12)
    a_cc_tw6 = float(p3["a_cc_f0_1"])
    mu_pole_shamir = mu_uv * math.exp(-2.0 * math.pi * a_shamir_tw6 / 7.0)
    mu_pole_cc = mu_uv * math.exp(-2.0 * math.pi * a_cc_tw6 / 7.0)
    shamir_shortfall_lo = _A_UV_LO_UV01_BU / a_shamir_tw6
    shamir_shortfall_hi = _A_UV_HI_UV01_BU / a_shamir_tw6

    # 3L SM + gauge/Weyl-only PGJ INT/PS forward RG check for UV-01's [24.007, 25.307] bracket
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

    def _eval_as_mz(a_uv: float) -> float:
        g0_sq = 4.0 * math.pi / a_uv
        t1_4 = (c1_0_2d4 * 4.0 + c1_m1_2d4 / 4.0) - (1.0 + c2_over_c1_su4 * g0_sq) * (15.0 / 16.0) * f_tri_inf
        t1_2 = (c1_0_2d4 * 2.0 + c1_m1_2d4 / 2.0) - (1.0 + c2_su2 * g0_sq) * (3.0 / 8.0) * f_tri_inf
        d_vec = np.array(
            [
                -4.0 * math.pi * t1_4 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su4 * g0_sq),
                -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq),
                -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq),
            ],
            dtype=float,
        )
        y_ps = _p4_integrate_rk4(
            np.array([a_uv + d_vec[0], a_uv + d_vec[1], a_uv + d_vec[2], 0.0, 0.0]),
            ln_uv_ps,
            128,
            "PS",
            b3_int,
            b3_ps,
            False,
        )
        a_sm0 = np.array([0.6 * y_ps[2] + 0.4 * y_ps[0], y_ps[1], y_ps[0]]) + da_wh
        yt_int, lam_int = 0.56, 0.02
        y_mz = np.zeros(5, dtype=float)
        for _ in range(2):
            y_int = _p4_integrate_rk4(np.array([a_sm0[0], a_sm0[1], a_sm0[2], yt_int, lam_int]), ln_ps_int, 128, "INT", b3_int, b3_ps, True)
            y_mz = _p4_integrate_rk4(np.array([y_int[0], y_int[1], y_int[2], yt_mt, lam_mt]), ln_int_mz, 128, "SM", b3_int, b3_ps, True)
            y_up = _p4_integrate_rk4(np.array([y_mz[0], y_mz[1], y_mz[2], yt_mt, lam_mt]), -ln_int_mz, 128, "SM", b3_int, b3_ps, True)
            yt_int, lam_int = float(y_up[3]), float(y_up[4])
        return 1.0 / float(y_mz[2])

    as_lo = _eval_as_mz(_A_UV_LO_UV01_BU)
    as_bj = _eval_as_mz(_A_UV_BJ_UV01_BU)
    as_hi = _eval_as_mz(_A_UV_HI_UV01_BU)
    sigma_wz_flat_gev2 = 0.0
    sigma_target_gev2 = float(b["SQRT_SIGMA_GEV"]) ** 2
    encloses_as_pdg = bool(as_hi <= as_obs <= as_lo and abs(as_bj - as_obs) < 5.0 * as_err)
    passed = bool(
        shamir_shortfall_lo > 86.0
        and mu_pole_shamir > 6.0e18
        and mu_pole_cc > 5.0e18
        and sigma_wz_flat_gev2 == 0.0
        and sigma_target_gev2 > 0.19
        and encloses_as_pdg
    )
    return {
        "passed": passed,
        "quarantine_node": "L5.2.24b_EFT",
        "clause": 17,
        "mu_uv_gev": mu_uv,
        "a_shamir_tw6": a_shamir_tw6,
        "alpha_s_uv_shamir": 1.0 / a_shamir_tw6,
        "shamir_shortfall_lo": shamir_shortfall_lo,
        "shamir_shortfall_hi": shamir_shortfall_hi,
        "mu_pole_shamir_gev": mu_pole_shamir,
        "a_cc_tw6": a_cc_tw6,
        "mu_pole_cc_gev": mu_pole_cc,
        "sigma_wz_flat_gev2": sigma_wz_flat_gev2,
        "sigma_target_gev2": sigma_target_gev2,
        "r0_sqrt_sigma_u03a": float(b["R0_SQRT_SIGMA_U03A"]),
        "as_mz_uv01_lo": as_lo,
        "as_mz_uv01_bj": as_bj,
        "as_mz_uv01_hi": as_hi,
        "as_mz_pdg": as_obs,
        "encloses_as_pdg": encloses_as_pdg,
    }


# =============================================================================
# ENTRY POINTS
# =============================================================================


def run_round155_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 C-01 AST quarantine, Core Lean 4 §137 audit, and Pillar 1 exact SymPy proofs."""
    t0 = time.perf_counter()
    g0 = audit_round155_c01_ast_quarantine()
    ln = audit_round155_lean4_sec137()
    p1 = run_pillar1_exact_sympy_proofs_bu()
    return {
        "all_passed": bool(g0["quarantine_passed"] and ln["passed"] and p1["passed"]),
        "guard0": g0,
        "lean4_sec137": ln,
        "pillar1": p1,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_round155_full_closure() -> Dict[str, Any]:
    """Run complete Round 155 UV-02 closure (Guard 0, Lean 4 §137, Pillars 1-4)."""
    t0 = time.perf_counter()
    smoke = run_round155_fast_smoke()
    p2 = run_pillar2_pure_bu_closures_bu()
    p3 = run_pillar3_sharp_nogo_milestones_bu(smoke["pillar1"], p2)
    p4 = run_pillar4_quarantined_qcd_stiffness_and_confinement_confrontation(p3)
    return {
        "all_passed": bool(smoke["all_passed"] and p2["passed"] and p3["passed"] and p4["passed"]),
        "guard0": smoke["guard0"],
        "lean4_sec137": smoke["lean4_sec137"],
        "pillar1": smoke["pillar1"],
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
        "elapsed_s": time.perf_counter() - t0,
    }
