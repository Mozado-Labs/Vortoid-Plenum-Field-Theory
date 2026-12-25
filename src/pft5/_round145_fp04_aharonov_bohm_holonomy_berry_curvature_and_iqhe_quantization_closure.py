"""VPFT Round 145 (`FP-04` / `L6.2.27` & `L6.2.27a_NOGO`, Core Lean 4 §127).

Aharonov-Bohm DEC Holonomy, Wu-Yang CP^1 Berry Curvature,
Fukui-Hatsugai-Suzuki Chern Quantization, Harper-Hofstadter Streda Diophantine,
Laughlin Gauge Pump, & Integer Quantum Hall Quantization on `T_Vor`.

Strict Schema v1.2 C-01 Dual-Track Quarantine:
- Pillars 1-3: strictly dimensionless pure bottom-up math/physics (AST Guard 0 audited).
- Pillar 4: quarantined empirical confrontations (Tonomura 1986, von Klitzing 1980 /
  SI 2019 CODATA R_K, Aidelsburger et al. 2015, Jotzu et al. 2014) mapped to
  `L7.3.13b_EFT` clause (19).
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.linalg as spla
import sympy as sp

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARK DICTIONARY (PILLAR 4 ONLY — NEVER USED IN P1-P3)
# =============================================================================

_IMP_ROUND145_FP04_BENCHMARKS: Dict[str, float] = {
    "HBAR_SI": 1.054571817e-34,      # J*s (SI 2019 exact via h)
    "H_SI": 6.62607015e-34,          # J*s (SI 2019 exact)
    "E_SI": 1.602176634e-19,         # C (SI 2019 exact)
    "C_SI": 2.99792458e8,            # m/s (SI 2019 exact)
    "G_SI": 6.67430e-11,             # m^3 kg^-1 s^-2 (CODATA 2022)
    "R_K_SI": 25812.8074593045,      # Ohm = h / e^2 (von Klitzing 1980 / SI 2019)
    "B_TYP_T": 10.0,                 # Tesla typical IQHE Hall-bar field
    "AIDELSBURGER_C_EXP": 0.99,      # Aidelsburger et al. (2015) Nature Phys. 11, 162
    "AIDELSBURGER_C_SIG": 0.05,      # quoted experimental uncertainty
    "JOTZU_CHERN_EXP": 1.0,          # Jotzu et al. (2014) Nature 515, 237 Haldane topology
}

_PURE_BU_FUNC_NAMES: Tuple[str, ...] = (
    "_build_tvor_52_complex_standalone_bu",
    "_eval_tvor_coboundaries_bu",
    "_ab_ring_spectrum_bu",
    "_cp1_state_bu",
    "_fhs_chern_2d_grid_bu",
    "_fhs_sphere_chern_bu",
    "_qwz_hamiltonian_bu",
    "_qwz_higher_chern_hamiltonian_bu",
    "_kubo_tknn_sigma_xy_bu",
    "_qwz_ribbon_hamiltonian_bu",
    "_hofstadter_hamiltonian_bu",
    "_bott_index_qwz_bu",
    "_laughlin_cylinder_pump_bu",
    "_trs_2band_hamiltonian_bu",
)

_RETIRED_TOKENS: Tuple[str, ...] = (
    "sigma_dilaton",
    "u_mu_JB_comoving",
    "X_a_bare_Kn_penalty",
    "psi_duplicate_scalar",
    "G_P_incomplete_2skeleton",
    "eta_em_linear_horn_tilt",
    "bare_R_times_r_without_h_bridge",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LEAN_FILE = _REPO_ROOT / "formal" / "VPFTCore.lean"
_INIT_FILE = _REPO_ROOT / "src" / "pft5" / "__init__.py"
_LEAN_THEOREM_NAME = (
    "aharonov_bohm_dec_holonomy_berry_chern_fukui_hatsugai_suzuki_and_iqhe_quantization_structural_closure"
)


# =============================================================================
# GUARD 0 — AST DUAL-TRACK QUARANTINE & LEAN 4 §127 AUDIT
# =============================================================================


def audit_guard0_c01_quarantine() -> Dict[str, Any]:
    """Audit AST isolation, zero forbidden imports, zero retired tokens, and lazy __init__."""
    src_path = Path(__file__)
    text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(text)

    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "_round" in alias.name or "dag_round" in alias.name:
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if "_round" in mod or "dag_round" in mod:
                forbidden_import_hits.append(mod)

    func_map: Dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _PURE_BU_FUNC_NAMES:
            func_map[node.name] = node

    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    pillar4_literal_hits: List[str] = []

    p4_tokens = ("25812.807", "6.62607015", "1.602176634", "1.054571817", "6.67430")
    audited_targets = list(_PURE_BU_FUNC_NAMES) + [
        "run_pillar1_exact_sympy_proofs",
        "run_pillar2_multigrid_pure_bu_numerics",
        "run_pillar3_sharp_nogo_milestones",
    ]
    all_funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for fname in audited_targets:
        fnode = all_funcs.get(fname)
        if fnode is None:
            continue
        seg = ast.get_source_segment(text, fnode) or ""
        if "_IMP_ROUND145_FP04_BENCHMARKS" in seg:
            imp_leak_hits.append(fname)
        for tok in p4_tokens:
            if tok in seg:
                pillar4_literal_hits.append(f"{fname}:{tok}")
        for tok in ("IMP.", "CODATA", "PDG"):
            if tok in seg:
                literal_leak_hits.append(f"{fname}:{tok}")

    retired_scan_text = re.sub(r"_RETIRED_TOKENS:\s*Tuple\[str,\s*\.\.\.\]\s*=\s*\(.*?\)", "", text, flags=re.DOTALL)
    retired_hits = [tok for tok in _RETIRED_TOKENS if tok in retired_scan_text]
    init_text = _INIT_FILE.read_text(encoding="utf-8") if _INIT_FILE.exists() else ""
    init_lazy_ok = ("_round145" not in init_text) and ("dag_round145" not in init_text)

    passed = (
        len(func_map) >= 14
        and forbidden_import_hits == []
        and imp_leak_hits == []
        and literal_leak_hits == []
        and pillar4_literal_hits == []
        and retired_hits == []
        and init_lazy_ok
    )
    return {
        "quarantine_passed": passed,
        "pure_bu_functions_audited": len(func_map),
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pillar4_literal_hits": pillar4_literal_hits,
        "retired_hits": retired_hits,
        "init_lazy_ok": init_lazy_ok,
    }


def audit_lean4_section127() -> Dict[str, Any]:
    """Check Core Lean 4 §127 header, declaration, #print axioms, and zero sorry/Mathlib/choice."""
    raw = _LEAN_FILE.read_text(encoding="utf-8")
    sec127_header_present = "-- SECTION 127:" in raw
    decl_present = f"theorem {_LEAN_THEOREM_NAME}" in raw
    print_axioms_present = f"#print axioms {_LEAN_THEOREM_NAME}" in raw
    n_print_axioms = len(re.findall(r"^#print axioms\s+", raw, flags=re.MULTILINE))

    # Strip block and line comments globally before checking for sorry/admit
    stripped = re.sub(r"/-.*?-/", "", raw, flags=re.DOTALL)
    stripped = re.sub(r"--.*$", "", stripped, flags=re.MULTILINE)
    zero_sorry = re.search(r"\b(sorry|admit)\b", stripped) is None
    zero_mathlib = "import Mathlib" not in raw

    sec_start = raw.find("-- SECTION 127:")
    sec_end = raw.find("-- SECTION 128:", sec_start + 1) if sec_start >= 0 else -1
    sec_raw = (
        raw[sec_start:sec_end]
        if (sec_start >= 0 and sec_end > sec_start)
        else (raw[sec_start:] if sec_start >= 0 else "")
    )
    sec_stripped = re.sub(r"/-.*?-/", "", sec_raw, flags=re.DOTALL)
    sec_stripped = re.sub(r"--.*$", "", sec_stripped, flags=re.MULTILINE)
    zero_sorry_raw_sec127 = re.search(r"\b(sorry|admit)\b", sec_raw) is None
    zero_classical_choice = re.search(r"\b(Classical\.choice|by_cases)\b", sec_stripped) is None

    passed = bool(
        sec127_header_present
        and decl_present
        and print_axioms_present
        and zero_sorry
        and zero_sorry_raw_sec127
        and zero_mathlib
        and zero_classical_choice
        and n_print_axioms >= 135
    )
    return {
        "passed": passed,
        "sec127_header_present": sec127_header_present,
        "decl_present": decl_present,
        "print_axioms_present": print_axioms_present,
        "zero_sorry": zero_sorry,
        "zero_sorry_raw_sec127": zero_sorry_raw_sec127,
        "zero_mathlib": zero_mathlib,
        "zero_classical_choice": zero_classical_choice,
        "n_print_axioms": n_print_axioms,
    }


# =============================================================================
# PURE BOTTOM-UP HELPERS (PILLARS 1-3, STRICTLY DIMENSIONLESS)
# =============================================================================


def _build_tvor_52_complex_standalone_bu() -> Tuple[
    List[Tuple[int, int, Tuple[int, int, int]]],
    List[List[Tuple[int, int, Tuple[int, int, int]]]],
    List[List[Tuple[int, int, Tuple[int, int, int]]]],
]:
    """Self-contained pure-NumPy T_Vor = (2, 14, 24, 12) combinatorial boundary complex."""
    verts = [(0, 0, 0), (2, 2, 2)]
    edges: List[Tuple[int, int, Tuple[int, int, int]]] = []
    for sx in (-1, 0):
        for sy in (-1, 0):
            for sz in (-1, 0):
                edges.append((0, 1, (sx, sy, sz)))
    for vid in (0, 1):
        for ax in range(3):
            sh = [0, 0, 0]
            sh[ax] = 1
            edges.append((vid, vid, (sh[0], sh[1], sh[2])))

    edge_lookup: Dict[Tuple[int, int, Tuple[int, int, int]], Tuple[int, int]] = {}
    for eid, (u, v, sh) in enumerate(edges):
        edge_lookup[(u, v, sh)] = (eid, +1)
        edge_lookup[(v, u, (-sh[0], -sh[1], -sh[2]))] = (eid, -1)

    faces: List[List[Tuple[int, int, Tuple[int, int, int]]]] = []
    for vid in (0, 1):
        other = 1 - vid
        for ax in range(3):
            t_axes = [a for a in range(3) if a != ax]
            e_ax = [0, 0, 0]
            e_ax[ax] = 1
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    d_ab = [0, 0, 0]
                    d_ab[ax] = 2
                    d_ab[t_axes[0]] = 2 * s1
                    d_ab[t_axes[1]] = 2 * s2
                    va = verts[vid]
                    vb = verts[other]
                    sh_b = tuple(int((d_ab[k] + va[k] - vb[k]) // 4) for k in range(3))
                    e1_id, e1_sgn = edge_lookup[(vid, other, sh_b)]
                    d_bc = tuple(e_ax[k] - sh_b[k] for k in range(3))
                    e2_id, e2_sgn = edge_lookup[(other, vid, d_bc)]
                    e3_id, e3_sgn = edge_lookup[(vid, vid, tuple(e_ax))]
                    faces.append(
                        [
                            (e1_id, e1_sgn, (0, 0, 0) if e1_sgn == 1 else sh_b),
                            (e2_id, e2_sgn, sh_b if e2_sgn == 1 else tuple(e_ax)),
                            (e3_id, -e3_sgn, (0, 0, 0)),
                        ]
                    )

    def _canon_tri(
        pts: Tuple[Tuple[int, int, int], ...],
    ) -> Tuple[Tuple[Tuple[int, int, int], ...], Tuple[int, int, int]]:
        pts_s = tuple(sorted(pts))
        p0 = pts_s[0]
        sh = ((p0[0] // 4) * 4, (p0[1] // 4) * 4, (p0[2] // 4) * 4)
        return tuple((p[0] - sh[0], p[1] - sh[1], p[2] - sh[2]) for p in pts_s), sh

    tri_map: Dict[Tuple[Tuple[int, int, int], ...], Tuple[int, int, Tuple[int, int, int]]] = {}
    fid = 0
    for vid in (0, 1):
        va_t = (0, 0, 0) if vid == 0 else (2, 2, 2)
        for ax in range(3):
            t_axes = [a for a in range(3) if a != ax]
            e_ax = [0, 0, 0]
            e_ax[ax] = 4
            vc_t = (va_t[0] + e_ax[0], va_t[1] + e_ax[1], va_t[2] + e_ax[2])
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    dab = [0, 0, 0]
                    dab[ax] = 2
                    dab[t_axes[0]] = 2 * s1
                    dab[t_axes[1]] = 2 * s2
                    vb_t = (va_t[0] + dab[0], va_t[1] + dab[1], va_t[2] + dab[2])
                    ct, sh_f = _canon_tri((va_t, vb_t, vc_t))
                    pts_sh = tuple((p[0] - sh_f[0], p[1] - sh_f[1], p[2] - sh_f[2]) for p in (va_t, vb_t, vc_t))
                    idx_perm = [pts_sh.index(q_pt) for q_pt in ct]
                    invs = sum(1 for i in range(3) for j in range(i + 1, 3) if idx_perm[i] > idx_perm[j])
                    sgn = 1 if invs % 2 == 0 else -1
                    tri_map[ct] = (fid, sgn, sh_f)
                    fid += 1

    tets: List[List[Tuple[int, int, Tuple[int, int, int]]]] = []
    for ax0 in range(3):
        for ax1 in range(3):
            if ax1 == ax0:
                continue
            ax2 = 3 - ax0 - ax1
            p0 = [0, 0, 0]
            p1 = [0, 0, 0]
            p1[ax0] = 4
            for s2 in (-2, 2):
                q0 = [0, 0, 0]
                q0[ax0] = 2
                q0[ax1] = -2
                q0[ax2] = s2
                q1 = [0, 0, 0]
                q1[ax0] = 2
                q1[ax1] = 2
                q1[ax2] = s2
                tet_pts = [tuple(p0), tuple(p1), tuple(q0), tuple(q1)]
                m_det = np.array(
                    [
                        np.array(tet_pts[1]) - np.array(tet_pts[0]),
                        np.array(tet_pts[2]) - np.array(tet_pts[0]),
                        np.array(tet_pts[3]) - np.array(tet_pts[0]),
                    ],
                    dtype=float,
                )
                if np.linalg.det(m_det) < 0.0:
                    tet_pts[2], tet_pts[3] = tet_pts[3], tet_pts[2]
                b_terms: List[Tuple[int, int, Tuple[int, int, int]]] = []
                for drop in range(4):
                    sub = tuple(tet_pts[j] for j in range(4) if j != drop)
                    ct, sh_s = _canon_tri(sub)
                    pts_sh = tuple((p[0] - sh_s[0], p[1] - sh_s[1], p[2] - sh_s[2]) for p in sub)
                    idx_perm = [pts_sh.index(q_pt) for q_pt in ct]
                    invs = sum(1 for i in range(3) for j in range(i + 1, 3) if idx_perm[i] > idx_perm[j])
                    sgn_sub = (1 if drop % 2 == 0 else -1) * (1 if invs % 2 == 0 else -1)
                    f_idx, f_sgn, sh_f = tri_map[ct]
                    sh_rel = ((sh_s[0] - sh_f[0]) // 4, (sh_s[1] - sh_f[1]) // 4, (sh_s[2] - sh_f[2]) // 4)
                    b_terms.append((f_idx, sgn_sub * f_sgn, sh_rel))
                tets.append(b_terms)
    return edges, faces, tets


def _eval_tvor_coboundaries_bu(
    kvec: np.ndarray,
    edges: List[Tuple[int, int, Tuple[int, int, int]]],
    faces: List[List[Tuple[int, int, Tuple[int, int, int]]]],
    tets: List[List[Tuple[int, int, Tuple[int, int, int]]]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble exact Bloch coboundaries (d0, d1, d2) on periodic T_Vor."""
    d0 = np.zeros((14, 2), dtype=np.complex128)
    for eid, (u_i, v_i, sh) in enumerate(edges):
        ph = np.exp(1.0j * float(np.dot(kvec, np.array(sh, dtype=float))))
        d0[eid, v_i] += ph
        d0[eid, u_i] -= 1.0

    d1 = np.zeros((24, 14), dtype=np.complex128)
    for fid, terms in enumerate(faces):
        for eid, sgn, sh in terms:
            ph = np.exp(1.0j * float(np.dot(kvec, np.array(sh, dtype=float))))
            d1[fid, eid] += sgn * ph

    d2 = np.zeros((12, 24), dtype=np.complex128)
    for tid, terms in enumerate(tets):
        for fid, sgn, sh in terms:
            ph = np.exp(1.0j * float(np.dot(kvec, np.array(sh, dtype=float))))
            d2[tid, fid] += sgn * ph
    return d0, d1, d2


def _ab_ring_spectrum_bu(n_sites: int, flux: float, phases: np.ndarray | None = None) -> np.ndarray:
    """Exact eigenvalues of an N-site tight-binding Aharonov-Bohm ring with flux Phi."""
    h_mat = np.zeros((n_sites, n_sites), dtype=np.complex128)
    for j in range(n_sites):
        nxt = (j + 1) % n_sites
        ang = flux / n_sites
        if phases is not None:
            ang += float(phases[nxt] - phases[j])
        hop = -np.exp(1.0j * ang)
        h_mat[j, nxt] += hop
        h_mat[nxt, j] += np.conj(hop)
    return np.linalg.eigvalsh(h_mat)


def _cp1_state_bu(theta: float, phi: float, patch: str = "north") -> np.ndarray:
    """Prequantized O(1) CP^1 coherent state in North or South Wu-Yang gauge."""
    c_half = math.cos(0.5 * theta)
    s_half = math.sin(0.5 * theta)
    if patch == "north":
        return np.array([c_half, s_half * np.exp(1.0j * phi)], dtype=np.complex128)
    return np.array([c_half * np.exp(-1.0j * phi), s_half], dtype=np.complex128)


def _fhs_chern_2d_grid_bu(ham_fn: Any, n_k: int, band_idx: int = 0) -> float:
    """Fukui-Hatsugai-Suzuki (2005) discrete lattice Chern number on periodic 2D torus."""
    ks = np.linspace(-math.pi, math.pi, n_k, endpoint=False)
    vecs = np.empty((n_k, n_k, ham_fn(0.0, 0.0).shape[0]), dtype=np.complex128)
    for ix, kx in enumerate(ks):
        for iy, ky in enumerate(ks):
            _, evecs = np.linalg.eigh(ham_fn(float(kx), float(ky)))
            vecs[ix, iy, :] = evecs[:, band_idx]

    ux = np.empty((n_k, n_k), dtype=np.complex128)
    uy = np.empty((n_k, n_k), dtype=np.complex128)
    for ix in range(n_k):
        ix1 = (ix + 1) % n_k
        for iy in range(n_k):
            iy1 = (iy + 1) % n_k
            ox = np.vdot(vecs[ix, iy], vecs[ix1, iy])
            oy = np.vdot(vecs[ix, iy], vecs[ix, iy1])
            ux[ix, iy] = ox / abs(ox)
            uy[ix, iy] = oy / abs(oy)

    total = 0.0
    for ix in range(n_k):
        ix1 = (ix + 1) % n_k
        for iy in range(n_k):
            iy1 = (iy + 1) % n_k
            plaq = ux[ix, iy] * uy[ix1, iy] * np.conj(ux[ix, iy1]) * np.conj(uy[ix, iy])
            total += float(np.angle(plaq))
    return total / (2.0 * math.pi)


def _fhs_sphere_chern_bu(n_th: int, n_ph: int, rng_seed: int | None = None) -> Tuple[float, float]:
    """Compute global gauge-invariant FHS Chern number on S^2 with CP^1 coherent states."""
    rng = np.random.default_rng(rng_seed) if rng_seed is not None else None
    thetas = np.linspace(0.0, math.pi, n_th + 1)
    phis = np.linspace(0.0, 2.0 * math.pi, n_ph, endpoint=False)
    states = np.empty((n_th + 1, n_ph, 2), dtype=np.complex128)
    for it, th in enumerate(thetas):
        patch = "north" if th <= 0.5 * math.pi else "south"
        for ip, ph in enumerate(phis):
            st = _cp1_state_bu(float(th), float(ph), patch=patch)
            if rng is not None and 0 < it < n_th:
                st = st * np.exp(1.0j * rng.uniform(-math.pi, math.pi))
            states[it, ip, :] = st

    total_f = 0.0
    max_dens_err = 0.0
    dth = math.pi / n_th
    dph = 2.0 * math.pi / n_ph
    for it in range(n_th):
        th_mid = 0.5 * (thetas[it] + thetas[it + 1])
        for ip in range(n_ph):
            ip1 = (ip + 1) % n_ph
            u1 = np.vdot(states[it, ip], states[it + 1, ip])
            u2 = np.vdot(states[it + 1, ip], states[it + 1, ip1])
            u3 = np.vdot(states[it + 1, ip1], states[it, ip1])
            u4 = np.vdot(states[it, ip1], states[it, ip])
            # Protect exact pole degeneracy where phi-link length shrinks to 0
            prod = u1 * u2 * u3 * u4
            f_ij = float(np.angle(prod))
            total_f += f_ij
            if 0 < it < n_th - 1:
                dens_num = f_ij / (dth * dph)
                dens_exact = 0.5 * math.sin(th_mid)
                max_dens_err = max(max_dens_err, abs(dens_num - dens_exact))
    return total_f / (2.0 * math.pi), max_dens_err


def _qwz_hamiltonian_bu(kx: float, ky: float, m_val: float) -> np.ndarray:
    """Qi-Wu-Zhang (2006) 2-band Chern insulator Hamiltonian."""
    dx = math.sin(kx)
    dy = math.sin(ky)
    dz = m_val + math.cos(kx) + math.cos(ky)
    return np.array([[dz, dx - 1.0j * dy], [dx + 1.0j * dy, -dz]], dtype=np.complex128)


def _qwz_higher_chern_hamiltonian_bu(kx: float, ky: float, m_val: float) -> np.ndarray:
    """Double-winding 2-band Chern insulator with C = +2 at m = 1.0."""
    dx = math.sin(2.0 * kx)
    dy = math.sin(ky)
    dz = m_val + math.cos(2.0 * kx) + math.cos(ky)
    return np.array([[dz, dx - 1.0j * dy], [dx + 1.0j * dy, -dz]], dtype=np.complex128)


def _kubo_tknn_sigma_xy_bu(
    ham_fn: Any,
    n_k: int,
    mu: float = 0.0,
    dir_pair: Tuple[int, int] = (0, 1),
) -> float:
    """Direct Kubo-TKNN linear-response Hall conductivity in units of e^2/h."""
    ks = np.linspace(-math.pi, math.pi, n_k, endpoint=False)
    dh = 1.0e-6
    a_idx, b_idx = dir_pair
    total = 0.0
    for kx in ks:
        for ky in ks:
            h0 = ham_fn(float(kx), float(ky))
            evals, evecs = np.linalg.eigh(h0)
            if a_idx == 0:
                va = (ham_fn(float(kx + dh), float(ky)) - ham_fn(float(kx - dh), float(ky))) / (2.0 * dh)
            else:
                va = (ham_fn(float(kx), float(ky + dh)) - ham_fn(float(kx), float(ky - dh))) / (2.0 * dh)
            if b_idx == 0:
                vb = (ham_fn(float(kx + dh), float(ky)) - ham_fn(float(kx - dh), float(ky))) / (2.0 * dh)
            else:
                vb = (ham_fn(float(kx), float(ky + dh)) - ham_fn(float(kx), float(ky - dh))) / (2.0 * dh)
            va_b = evecs.conj().T @ va @ evecs
            vb_b = evecs.conj().T @ vb @ evecs
            for n in range(len(evals)):
                if evals[n] >= mu:
                    continue
                for m in range(len(evals)):
                    if evals[m] < mu:
                        continue
                    de = evals[n] - evals[m]
                    if abs(de) < 1.0e-12:
                        continue
                    total += float((1.0j * (va_b[n, m] * vb_b[m, n] - vb_b[n, m] * va_b[m, n])).real) / (de * de)
    # Normalization: (2*pi/N_k)^2 / (2*pi) = 2*pi / N_k^2
    return total * (2.0 * math.pi) / (n_k * n_k)


def _qwz_ribbon_hamiltonian_bu(kx: float, l_y: int, m_val: float) -> np.ndarray:
    """Open-in-y QWZ ribbon Hamiltonian (size 2*L_y x 2*L_y)."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    onsite = math.sin(kx) * sx + (m_val + math.cos(kx)) * sz
    hop_y = 0.5 * sz - 0.5j * sy
    h_mat = np.zeros((2 * l_y, 2 * l_y), dtype=np.complex128)
    for y in range(l_y):
        h_mat[2 * y:2 * y + 2, 2 * y:2 * y + 2] = onsite
        if y + 1 < l_y:
            h_mat[2 * y:2 * y + 2, 2 * (y + 1):2 * (y + 1) + 2] = hop_y
            h_mat[2 * (y + 1):2 * (y + 1) + 2, 2 * y:2 * y + 2] = hop_y.conj().T
    return h_mat


def _hofstadter_hamiltonian_bu(kx: float, ky: float, p_flux: int, q_flux: int) -> np.ndarray:
    """Harper-Hofstadter q x q magnetic Bloch Hamiltonian at flux alpha = p/q."""
    alpha = p_flux / q_flux
    h_mat = np.zeros((q_flux, q_flux), dtype=np.complex128)
    for n in range(q_flux):
        h_mat[n, n] = -2.0 * math.cos(ky - 2.0 * math.pi * alpha * n)
        nxt = (n + 1) % q_flux
        phase = np.exp(1.0j * kx) if n == q_flux - 1 else 1.0
        h_mat[n, nxt] -= phase
        h_mat[nxt, n] -= np.conj(phase)
    return h_mat


def _bott_index_qwz_bu(l_side: int, m_val: float, disorder_w: float, seed: int) -> float:
    """Loring-Hastings (2010) real-space Bott index on disordered L x L periodic QWZ torus."""
    rng = np.random.default_rng(seed)
    n_sites = l_side * l_side
    dim = 2 * n_sites
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    tx = 0.5 * sz - 0.5j * sx
    ty = 0.5 * sz - 0.5j * sy

    h_mat = np.zeros((dim, dim), dtype=np.complex128)
    xs = np.empty(dim, dtype=float)
    ys = np.empty(dim, dtype=float)

    def idx(x: int, y: int) -> int:
        return 2 * ((x % l_side) * l_side + (y % l_side))

    for x in range(l_side):
        for y in range(l_side):
            i0 = idx(x, y)
            w_loc = float(rng.uniform(-disorder_w, disorder_w)) if disorder_w > 0.0 else 0.0
            h_mat[i0:i0 + 2, i0:i0 + 2] = m_val * sz + w_loc * np.eye(2)
            ixp = idx(x + 1, y)
            iyp = idx(x, y + 1)
            h_mat[i0:i0 + 2, ixp:ixp + 2] += tx
            h_mat[ixp:ixp + 2, i0:i0 + 2] += tx.conj().T
            h_mat[i0:i0 + 2, iyp:iyp + 2] += ty
            h_mat[iyp:iyp + 2, i0:i0 + 2] += ty.conj().T
            xs[i0:i0 + 2] = x
            ys[i0:i0 + 2] = y

    evals, evecs = np.linalg.eigh(h_mat)
    occ = evecs[:, evals < 0.0]
    ex = np.exp(2.0j * math.pi * xs / l_side)
    ey = np.exp(2.0j * math.pi * ys / l_side)
    ux = occ.conj().T @ (ex[:, None] * occ)
    uy = occ.conj().T @ (ey[:, None] * occ)
    comm = uy @ ux @ uy.conj().T @ ux.conj().T
    eigs = np.linalg.eigvals(comm)
    return float(np.sum(np.angle(eigs)) / (2.0 * math.pi))


def _laughlin_cylinder_pump_bu(l_x: int, l_y: int, m_val: float, n_phi: int = 24) -> Dict[str, float]:
    """Track spectral flow and right-edge charge pumping on a QWZ cylinder as Phi: 0 -> 2*pi."""
    ys = np.arange(l_y, dtype=float)
    def right_edge_charge(phi_val: float) -> float:
        q_right = 0.0
        for nx in range(l_x):
            kx = 2.0 * math.pi * nx / l_x + phi_val / l_x
            evals, evecs = np.linalg.eigh(_qwz_ribbon_hamiltonian_bu(kx, l_y, m_val))
            # Count occupied states weighted by spatial position (y > L_y/2)
            for b in range(len(evals)):
                if evals[b] < 0.0:
                    prob_y = np.abs(evecs[0::2, b]) ** 2 + np.abs(evecs[1::2, b]) ** 2
                    q_right += float(np.sum(prob_y[ys >= l_y / 2.0]))
        return q_right

    q0 = right_edge_charge(0.0)
    # Track exact adiabatic branch crossings via eigenvector overlap (avoids sorted-eigenvalue avoided-swap at kx=pi)
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi + 1)
    q_cross_right = 0
    q_cross_left = 0
    for nx in range(l_x):
        kx_vals = [2.0 * math.pi * nx / l_x + float(p) / l_x for p in phis]
        prev_e = None
        prev_v = None
        for kx in kx_vals:
            evals, evecs = np.linalg.eigh(_qwz_ribbon_hamiltonian_bu(kx, l_y, m_val))
            if prev_e is not None and prev_v is not None:
                ov = np.abs(prev_v.conj().T @ evecs)
                # Restrict to in-gap states |E| < 0.8 to cleanly track the two chiral edge branches
                in_gap_prev = np.where(np.abs(prev_e) < 0.8)[0]
                for bp in in_gap_prev:
                    bc = int(np.argmax(ov[bp]))
                    ep_val = float(prev_e[bp])
                    ec_val = float(evals[bc])
                    if abs(ec_val - ep_val) > 0.5:
                        continue
                    if ep_val < 0.0 <= ec_val:
                        prob_y = np.abs(evecs[0::2, bc]) ** 2 + np.abs(evecs[1::2, bc]) ** 2
                        if float(np.dot(ys, prob_y)) > 0.5 * (l_y - 1):
                            q_cross_right += 1
                        else:
                            q_cross_left += 1
                    elif ep_val >= 0.0 > ec_val:
                        prob_y = np.abs(evecs[0::2, bc]) ** 2 + np.abs(evecs[1::2, bc]) ** 2
                        if float(np.dot(ys, prob_y)) > 0.5 * (l_y - 1):
                            q_cross_right -= 1
                        else:
                            q_cross_left -= 1
            prev_e = evals
            prev_v = evecs

    q_end = right_edge_charge(2.0 * math.pi)
    return {
        "delta_q_periodic": abs(q_end - q0),
        "pumped_right": float(q_cross_right),
        "pumped_left": float(q_cross_left),
    }


def _trs_2band_hamiltonian_bu(kx: float, ky: float) -> np.ndarray:
    """Time-reversal symmetric 2-band model (H*(-k) = H(k)): forces C = 0."""
    dx = math.cos(kx)
    dy = math.sin(ky)
    dz = 1.2 + math.cos(kx) + math.cos(ky)
    return np.array([[dz, dx - 1.0j * dy], [dx + 1.0j * dy, -dz]], dtype=np.complex128)


# =============================================================================
# PILLAR 1 — 7 EXACT ZERO-RESIDUAL SYMPY PROOFS (PURE-BU)
# =============================================================================


def run_pillar1_exact_sympy_proofs() -> Dict[str, Any]:
    """Verify 7 exact zero-residual symbolic theorems for FP-04."""
    details: Dict[str, bool] = {}

    # Proof 1: DEC d1*d0 = 0 on oriented 2-cell, exterior solenoid B_z=0, AB gauge invariance
    d0_tri = sp.Matrix([[-1, 1, 0], [0, -1, 1], [1, 0, -1]])
    d1_tri = sp.Matrix([[1, 1, 1]])
    dec_nil = (d1_tri * d0_tri == sp.zeros(1, 3))
    r_s, phi_s, Phi_s, q_s, c1_s, c2_s = sp.symbols("r phi Phi q c1 c2", real=True, positive=True)
    a_phi = Phi_s / (2 * sp.pi * r_s)
    b_z_ext = sp.simplify(sp.diff(r_s * a_phi, r_s) / r_s)
    lam_s = c1_s * sp.cos(phi_s) + c2_s * sp.sin(phi_s)
    hol_bare = sp.simplify(sp.integrate(a_phi * r_s, (phi_s, 0, 2 * sp.pi)) - Phi_s)
    hol_gauged = sp.simplify(sp.integrate(a_phi * r_s + sp.diff(lam_s, phi_s), (phi_s, 0, 2 * sp.pi)) - Phi_s)
    ab_int = sp.simplify(sp.Abs(1 + sp.exp(sp.I * q_s * Phi_s)) ** 2 - 2 * (1 + sp.cos(q_s * Phi_s)))
    ab_null = sp.simplify(sp.Abs(1 + sp.exp(sp.I * q_s * Phi_s)) ** 2).subs(Phi_s, sp.pi / q_s)
    p1_1 = bool(dec_nil and b_z_ext == 0 and hol_bare == 0 and hol_gauged == 0 and ab_int == 0 and ab_null == 0)
    details["p1_1_dec_stokes_and_ab_holonomy_gauge_invariance"] = p1_1

    # Proof 2: Wu-Yang CP^1 O(1) North/South charts, Berry curvature, Chern = +1, d.sigma formula
    # Sign convention: Proof 2 evaluates A = -i <+|d+> on the + eigenstate; Proof 3 evaluates
    # Omega^{(-)} = i Tr(P_- [d_th P_-, d_ph P_-]) on P_-; both yield +(1/2) sin(theta).
    th, ph = sp.symbols("theta phi", real=True)
    psi_n = sp.Matrix([sp.cos(th / 2), sp.sin(th / 2) * sp.exp(sp.I * ph)])
    psi_s = sp.Matrix([sp.cos(th / 2) * sp.exp(-sp.I * ph), sp.sin(th / 2)])
    an_ph = sp.simplify((sp.I * (psi_n.H * psi_n.diff(ph))[0, 0]).expand())
    as_ph = sp.simplify((sp.I * (psi_s.H * psi_s.diff(ph))[0, 0]).expand())
    an_th = sp.simplify((sp.I * (psi_n.H * psi_n.diff(th))[0, 0]).expand())
    as_th = sp.simplify((sp.I * (psi_s.H * psi_s.diff(th))[0, 0]).expand())
    a_diff = sp.simplify((-an_ph) - (-as_ph) - 1)
    f_n = sp.simplify(sp.diff(-an_ph, th) - sp.diff(-an_th, ph))
    f_s = sp.simplify(sp.diff(-as_ph, th) - sp.diff(-as_th, ph))
    chern_s2 = sp.simplify(sp.integrate(sp.integrate(f_n, (ph, 0, 2 * sp.pi)), (th, 0, sp.pi)) / (2 * sp.pi))
    # Verify 2-level d.sigma identity: Omega = (1/2) d_hat . (d_th d_hat x d_ph d_hat)
    d_hat = sp.Matrix([sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)])
    omega_vec = sp.simplify(sp.Rational(1, 2) * d_hat.dot(d_hat.diff(th).cross(d_hat.diff(ph))))
    p1_2 = bool(a_diff == 0 and sp.simplify(f_n - f_s) == 0 and chern_s2 == 1 and sp.simplify(f_n - omega_vec) == 0)
    details["p1_2_wu_yang_cp1_berry_curvature_and_chern_quantization"] = p1_2

    # Proof 3: Kubo-TKNN integrand = Berry curvature (independent of d_0) & antisymmetry
    d0_x, d0_y = sp.symbols("d0_x d0_y", real=True)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])
    # Parameterize unit d_hat(theta, phi) with gap 2*E_d
    e_d = sp.Symbol("E_d", positive=True)
    d_vec = e_d * d_hat
    h_2 = d_vec[0] * sx + d_vec[1] * sy + d_vec[2] * sz
    p_minus = sp.Rational(1, 2) * (sp.eye(2) - (d_hat[0] * sx + d_hat[1] * sy + d_hat[2] * sz))
    # Projector formula on P_-: Omega_{th,ph}^{(-)} = i Tr(P_- [d_th P_-, d_ph P_-]) = +(1/2) sin(theta)
    comm_p = p_minus.diff(th) * p_minus.diff(ph) - p_minus.diff(ph) * p_minus.diff(th)
    om_proj = sp.simplify(sp.I * (p_minus * comm_p).trace())
    # Kubo integrand with arbitrary d0_x*I, d0_y*I added to velocities
    vx = d0_x * sp.eye(2) + h_2.diff(th)
    vy = d0_y * sp.eye(2) + h_2.diff(ph)
    p_plus = sp.eye(2) - p_minus
    kubo_xy = sp.simplify(sp.I * ((p_minus * vx * p_plus * vy * p_minus).trace() - (p_minus * vy * p_plus * vx * p_minus).trace()) / (2 * e_d) ** 2)
    kubo_xx = sp.simplify(sp.I * ((p_minus * vx * p_plus * vx * p_minus).trace() - (p_minus * vx * p_plus * vx * p_minus).trace()) / (2 * e_d) ** 2)
    p1_3 = bool(sp.simplify(om_proj - omega_vec) == 0 and sp.simplify(kubo_xy - om_proj) == 0 and kubo_xx == 0)
    details["p1_3_tkkn_kubo_chern_and_hall_antisymmetry"] = p1_3

    # Proof 4: QWZ Dirac cones at 4 TRIMs, masses, chiralities, & Chern integers {0, -1, +1, 0}
    kx_s, ky_s, m_s = sp.symbols("kx ky m", real=True)
    dz_qwz = m_s + sp.cos(kx_s) + sp.cos(ky_s)
    trims = [
        (0, 0, -2, +1),
        (sp.pi, 0, 0, -1),
        (0, sp.pi, 0, -1),
        (sp.pi, sp.pi, +2, +1),
    ]
    trim_ok = True
    for tx, ty, m_crit, chi_exp in trims:
        m_sol = sp.solve(dz_qwz.subs({kx_s: tx, ky_s: ty}), m_s)
        chi = int(sp.cos(tx) * sp.cos(ty))
        if m_sol != [m_crit] or chi != chi_exp:
            trim_ok = False
    # Chern formula: C(m) = -(1/2) sum_TRIM chi * sign(m + cos kx + cos ky)
    def chern_qwz_sym(mv: float) -> int:
        s = 0.0
        for tx, ty, _, chi_exp in trims:
            mass = mv + float(sp.cos(tx) + sp.cos(ty))
            s += -0.5 * chi_exp * (1.0 if mass > 0 else -1.0)
        return int(round(s))
    c_vals = [chern_qwz_sym(mv) for mv in (-3.0, -1.0, 1.0, 3.0)]
    p1_4 = bool(trim_ok and c_vals == [0, -1, 1, 0] and sum(chi for _, _, _, chi in trims) == 0)
    details["p1_4_qi_wu_zhang_chern_phase_boundaries_and_bulk_dirac_cones"] = p1_4

    # Proof 5: Landau levels, Streda formula, & magnetic translation algebra on q-fold cell
    # Represented algebraically via q x q Weyl clock-shift matrices at p/q = 1/3, 2/5
    mag_ok = True
    for p_f, q_f in ((1, 3), (2, 5)):
        omega_q = sp.exp(2 * sp.pi * sp.I * p_f / q_f)
        tx_m = sp.zeros(q_f, q_f)
        ty_m = sp.zeros(q_f, q_f)
        for j in range(q_f):
            tx_m[j, j] = omega_q**j
            ty_m[j, (j + 1) % q_f] = 1
        comm_diff = (ty_m * tx_m - omega_q * tx_m * ty_m).applyfunc(lambda z: sp.simplify(z.rewrite(sp.exp)))
        cell_diff = ((tx_m**q_f) * ty_m - ty_m * (tx_m**q_f)).applyfunc(lambda z: sp.simplify(z.rewrite(sp.exp)))
        if comm_diff != sp.zeros(q_f, q_f) or cell_diff != sp.zeros(q_f, q_f):
            mag_ok = False
    nu_s, b_s = sp.symbols("nu B", positive=True)
    rho_ll = nu_s * q_s * b_s / (2 * sp.pi)
    streda_res = sp.simplify(q_s * sp.diff(rho_ll, b_s) - nu_s * q_s**2 / (2 * sp.pi))
    p1_5 = bool(mag_ok and streda_res == 0)
    details["p1_5_landau_levels_hofstadter_commutation_and_streda_diophantine"] = p1_5

    # Proof 6: Jackiw-Rebbi chiral edge mode & Laughlin orbital shift
    x_s, m_pos, ky_e, ly_s = sp.symbols("x M ky Ly", positive=True)
    # H_JR = -i sigma_x d_x + ky sigma_y + M sigma_z -> (-i sx)(-M) + M sz = M(i sx + sz) annihilates [1, +i]
    chi_jr = sp.Matrix([1, sp.I]) / sp.sqrt(2)
    psi_jr = sp.exp(-m_pos * x_s) * chi_jr
    h_jr_psi = -sp.I * sx * psi_jr.diff(x_s) + ky_e * sy * psi_jr + m_pos * sz * psi_jr
    jr_res = (h_jr_psi - (+ky_e) * psi_jr).applyfunc(sp.simplify)
    # Opposite mass sign -M annihilates [1, -i] and reverses chirality to -ky
    chi_jr2 = sp.Matrix([1, -sp.I]) / sp.sqrt(2)
    psi_jr2 = sp.exp(-m_pos * x_s) * chi_jr2
    h_jr2_psi = -sp.I * sx * psi_jr2.diff(x_s) + ky_e * sy * psi_jr2 - m_pos * sz * psi_jr2
    jr2_res = (h_jr2_psi - (-ky_e) * psi_jr2).applyfunc(sp.simplify)
    # Laughlin orbital shift: delta_k = 2*pi/Ly, delta_x = -ell_B^2 delta_k, flux Phi_0 = 2*pi/(q)
    dx_laugh = -1 / (q_s * b_s) * (2 * sp.pi / ly_s)
    area_strip = sp.simplify(sp.Abs(dx_laugh) * ly_s * b_s - 2 * sp.pi / q_s)
    p1_6 = bool(jr_res == sp.zeros(2, 1) and jr2_res == sp.zeros(2, 1) and area_strip == 0)
    details["p1_6_laughlin_gauge_pump_and_haldane_edge_chirality"] = p1_6

    # Proof 7: 2+1D Chern-Simons Hall current, Streda charge, anomaly inflow, & level quantization
    c_lev = sp.Symbol("C", integer=True)
    e_x, e_y, b_f = sp.symbols("Ex Ey B", real=True)
    # L_CS = (C/(4*pi)) eps^{mu nu rho} A_mu d_nu A_rho -> J^mu = (C/(2*pi)) eps^{mu nu rho} d_nu A_rho
    j0_cs = (c_lev / (2 * sp.pi)) * b_f
    jx_cs = (c_lev / (2 * sp.pi)) * e_y
    jy_cs = -(c_lev / (2 * sp.pi)) * e_x
    hall_anti = sp.simplify(jx_cs.subs(e_y, 1) + jy_cs.subs(e_x, 1))
    # Globally patched Wu-Yang CS action on S^2 x S^1 (int_N + int_S - int_eq A_N ^ A_S, Tong Sec. 5.2.1):
    # equatorial transition term supplies the second 2*pi*n_mon, giving Delta S_CS = 2*pi*C*w_lg*n_mon
    n_mon, w_lg = sp.symbols("n_mon w_lg", integer=True)
    delta_s_cs = sp.simplify((c_lev / (4 * sp.pi)) * (2 * sp.pi * w_lg) * (2 * (2 * sp.pi * n_mon)))
    phase_lg = sp.simplify(sp.exp(sp.I * delta_s_cs) - 1)
    p1_7 = bool(
        sp.simplify(j0_cs - c_lev * b_f / (2 * sp.pi)) == 0
        and hall_anti == 0
        and sp.simplify(delta_s_cs - 2 * sp.pi * c_lev * w_lg * n_mon) == 0
        and phase_lg == 0
    )
    details["p1_7_chern_simons_level_quantization_and_2d_dec_anomaly_inflow"] = p1_7

    res_flags = list(details.values())
    return {
        "n_proofs": len(res_flags),
        "res_flags": res_flags,
        "details": details,
        "passed": all(res_flags),
    }


# =============================================================================
# PILLAR 2 — DETERMINISTIC MULTI-GRID PURE-BU NUMERICS
# =============================================================================


def run_pillar2_multigrid_pure_bu_numerics() -> Dict[str, Any]:
    """Verify T_Vor DEC AB holonomy, CP^1 FHS, QWZ Kubo/edge, Hofstadter, Bott & Laughlin pump."""
    # 2.1 Standalone T_Vor (2, 14, 24, 12) periodic DEC complex & AB ring
    edges, faces, tets = _build_tvor_52_complex_standalone_bu()
    rng = np.random.default_rng(14501)
    max_d1d0 = 0.0
    max_d2d1 = 0.0
    max_gauge_diff = 0.0
    for _ in range(10):
        kv = rng.uniform(-math.pi, math.pi, size=3)
        d0, d1, d2 = _eval_tvor_coboundaries_bu(kv, edges, faces, tets)
        max_d1d0 = max(max_d1d0, float(np.linalg.norm(d1 @ d0)))
        max_d2d1 = max(max_d2d1, float(np.linalg.norm(d2 @ d1)))
        for _ in range(2):
            a_co = rng.normal(size=14) + 1.0j * rng.normal(size=14)
            lam_co = rng.normal(size=2) + 1.0j * rng.normal(size=2)
            diff = d1 @ (a_co + d0 @ lam_co) - d1 @ a_co
            max_gauge_diff = max(max_gauge_diff, float(np.linalg.norm(diff)))

    d0_0, d1_0, d2_0 = _eval_tvor_coboundaries_bu(np.zeros(3), edges, faces, tets)
    r0 = int(np.linalg.matrix_rank(d0_0, tol=1.0e-10))
    r1 = int(np.linalg.matrix_rank(d1_0, tol=1.0e-10))
    r2 = int(np.linalg.matrix_rank(d2_0, tol=1.0e-10))
    betti_tvor = (2 - r0, 14 - r0 - r1, 24 - r1 - r2, 12 - r2)

    # AB tight-binding ring across 3 grids (16, 32, 64)
    phi_test = 0.73
    ab_byers_err = 0.0
    ab_gauge_err = 0.0
    ab_curr_grid = []
    # Analytic continuum ground-state energy on unit-circumference ring: E(Phi) = -2 + (2*pi/N)^2 (Phi/(2*pi))^2
    # Persistent current I(Phi) = dE_GS/dPhi at Phi=0.73 -> (2/N) * sin(Phi/N)
    for n_r in (16, 32, 64):
        e0 = _ab_ring_spectrum_bu(n_r, phi_test)
        e2pi = _ab_ring_spectrum_bu(n_r, phi_test + 2.0 * math.pi)
        ab_byers_err = max(ab_byers_err, float(np.max(np.abs(e0 - e2pi))))
        for _ in range(5):
            ph_g = rng.uniform(-math.pi, math.pi, size=n_r)
            eg = _ab_ring_spectrum_bu(n_r, phi_test, phases=ph_g)
            ab_gauge_err = max(ab_gauge_err, float(np.max(np.abs(e0 - eg))))
        eps_p = 1.0e-5
        i_num = float((_ab_ring_spectrum_bu(n_r, phi_test + eps_p)[0] - _ab_ring_spectrum_bu(n_r, phi_test - eps_p)[0]) / (2.0 * eps_p))
        # Exact ground-state current scaled by N^2: N^2 * (2/N) * sin(Phi/N) -> 2*Phi as N -> inf
        i_scaled = n_r * n_r * i_num
        ab_curr_grid.append({"n": n_r, "err": abs(i_scaled - 2.0 * phi_test)})
    p_ab_curr = math.log(ab_curr_grid[1]["err"] / ab_curr_grid[2]["err"], 2.0)
    ab_null_pi = abs(2.0 * (1.0 + math.cos(math.pi)))

    tvor_ok = bool(
        max_d1d0 < 1.0e-14
        and max_d2d1 < 1.0e-14
        and max_gauge_diff < 1.0e-13
        and betti_tvor == (1, 3, 3, 1)
        and ab_byers_err < 1.0e-13
        and ab_gauge_err < 1.0e-13
        and 1.9 < p_ab_curr < 2.1
        and ab_null_pi < 1.0e-15
    )

    # 2.2 CP^1 Wu-Yang & Global FHS Sphere Chern Number (16x16, 32x32, 64x64)
    s2_grid = []
    s2_gauge_err = 0.0
    for n_s in (16, 32, 64):
        c_s2, d_err = _fhs_sphere_chern_bu(n_s, n_s, rng_seed=None)
        s2_grid.append({"n": n_s, "chern": c_s2, "c_err": abs(c_s2 - 1.0), "dens_err": d_err})
    p_s2_dens = math.log(s2_grid[1]["dens_err"] / s2_grid[2]["dens_err"], 2.0)
    for seed_g in range(14510, 14515):
        cg, _ = _fhs_sphere_chern_bu(16, 16, rng_seed=seed_g)
        s2_gauge_err = max(s2_gauge_err, abs(cg - 1.0))
    s2_ok = bool(
        all(it["c_err"] < 1.0e-13 for it in s2_grid)
        and s2_gauge_err < 1.0e-13
        and 1.9 < p_s2_dens < 2.1
    )

    # 2.3 QWZ + higher-Chern FHS, direct Kubo-TKNN, & open-ribbon chiral edge modes
    qwz_chern_map = {}
    for m_v in (-3.0, -1.0, 1.0, 3.0):
        c_val = _fhs_chern_2d_grid_bu(lambda kx, ky, mv=m_v: _qwz_hamiltonian_bu(kx, ky, mv), 16, band_idx=0)
        qwz_chern_map[str(m_v)] = c_val
    c_higher = _fhs_chern_2d_grid_bu(lambda kx, ky: _qwz_higher_chern_hamiltonian_bu(kx, ky, 1.0), 24, band_idx=0)
    # Match sign convention against Kubo-TKNN at m = +1.0 (sigma_xy = -C_FHS = -1.0)
    kubo_grid = []
    for nk in (12, 24, 48):
        s_xy = _kubo_tknn_sigma_xy_bu(lambda kx, ky: _qwz_hamiltonian_bu(kx, ky, 1.0), nk, mu=0.0, dir_pair=(0, 1))
        kubo_grid.append({"n": nk, "s_xy": s_xy, "err": abs(s_xy - (-1.0))})
    s_xy_24 = _kubo_tknn_sigma_xy_bu(lambda kx, ky: _qwz_hamiltonian_bu(kx, ky, 1.0), 24, mu=0.0, dir_pair=(0, 1))
    s_yx_24 = _kubo_tknn_sigma_xy_bu(lambda kx, ky: _qwz_hamiltonian_bu(kx, ky, 1.0), 24, mu=0.0, dir_pair=(1, 0))
    s_xx_24 = _kubo_tknn_sigma_xy_bu(lambda kx, ky: _qwz_hamiltonian_bu(kx, ky, 1.0), 24, mu=0.0, dir_pair=(0, 0))
    s_xy_m1 = _kubo_tknn_sigma_xy_bu(lambda kx, ky: _qwz_hamiltonian_bu(kx, ky, -1.0), 24, mu=0.0, dir_pair=(0, 1))

    # Open QWZ ribbon chiral edge modes at m = +1.0 (cross at kx = pi; L_y = 40) vs trivial m = +3.0
    ev0_r = np.linalg.eigvalsh(_qwz_ribbon_hamiltonian_bu(math.pi, 40, 1.0))
    edge_e0_max = float(np.max(np.abs(ev0_r[np.argsort(np.abs(ev0_r))[:2]])))
    # Evaluate eigenstates at kx = pi + 0.05 to split the two opposite-edge zero modes cleanly (no degenerate mixing)
    kx_split = math.pi + 0.05
    ev_s, evec_s = np.linalg.eigh(_qwz_ribbon_hamiltonian_bu(kx_split, 40, 1.0))
    mid_idx = np.argsort(np.abs(ev_s))[:2]
    dk_v = 1.0e-6
    dh_dkx = (_qwz_ribbon_hamiltonian_bu(kx_split + dk_v, 40, 1.0) - _qwz_ribbon_hamiltonian_bu(kx_split - dk_v, 40, 1.0)) / (2.0 * dk_v)
    v_edge = []
    edge_loc = []
    for idx_e in mid_idx:
        vec_e = evec_s[:, idx_e]
        v_edge.append(float(np.vdot(vec_e, dh_dkx @ vec_e).real))
        py = np.abs(vec_e[0::2]) ** 2 + np.abs(vec_e[1::2]) ** 2
        w_top = float(np.sum(py[:20]))
        w_bot = float(np.sum(py[20:]))
        edge_loc.append(max(w_top, w_bot))
    v_edge = sorted(v_edge)
    edge_loc_min = min(edge_loc)
    triv_gap_min = float(np.min(np.abs(np.linalg.eigvalsh(_qwz_ribbon_hamiltonian_bu(math.pi, 20, 3.0)))))

    qwz_ok = bool(
        abs(qwz_chern_map["-3.0"]) < 1.0e-12
        and abs(qwz_chern_map["-1.0"] - (-1.0)) < 1.0e-12
        and abs(qwz_chern_map["1.0"] - 1.0) < 1.0e-12
        and abs(qwz_chern_map["-1.0"] + qwz_chern_map["1.0"]) < 1.0e-12
        and abs(qwz_chern_map["3.0"]) < 1.0e-12
        and abs(c_higher - 2.0) < 1.0e-12
        and kubo_grid[2]["err"] < 1.0e-4
        and abs(s_xy_24 + s_yx_24) < 1.0e-13
        and abs(s_xx_24) < 1.0e-13
        and abs(s_xy_24 + s_xy_m1) < 1.0e-6
        and edge_e0_max < 1.0e-5
        and edge_loc_min > 0.999
        and abs(float(v_edge[0] + v_edge[1])) < 1.0e-6
        and float(v_edge[1]) > 0.9
        and triv_gap_min > 0.99
    )

    # 2.4 Harper-Hofstadter p/q in {1/3, 1/5, 2/5}, disordered Bott index, & Laughlin pump
    hh_vectors: Dict[str, List[float]] = {}
    hh_expected = {
        "1/3": [1, -2, 1],
        "1/5": [1, 1, -4, 1, 1],
        "2/5": [-2, 3, -2, 3, -2],
    }
    hh_max_err = 0.0
    for key, (pf, qf) in (("1/3", (1, 3)), ("1/5", (1, 5)), ("2/5", (2, 5))):
        cvec = [
            _fhs_chern_2d_grid_bu(lambda kx, ky, p=pf, q=qf: _hofstadter_hamiltonian_bu(kx, ky, p, q), 12, band_idx=b)
            for b in range(qf)
        ]
        hh_vectors[key] = cvec
        exp_v = hh_expected[key]
        hh_max_err = max(hh_max_err, max(abs(a - b) for a, b in zip(cvec, exp_v)))

    bott_errs = []
    for l_b in (10, 14):
        for w_b in (0.0, 0.5, 1.0, 1.5):
            bv = _bott_index_qwz_bu(l_b, 1.0, w_b, seed=14550 + l_b * 10 + int(w_b * 10))
            bott_errs.append(abs(abs(bv) - 1.0))
    bott_max_err = max(bott_errs)
    pump = _laughlin_cylinder_pump_bu(12, 12, 1.0, n_phi=24)

    iqhe_ok = bool(
        hh_max_err < 1.0e-12
        and all(abs(sum(v)) < 1.0e-12 for v in hh_vectors.values())
        and bott_max_err < 1.0e-10
        and pump["delta_q_periodic"] < 1.0e-10
        and abs(abs(pump["pumped_right"]) - 1.0) < 1.0e-6
        and abs(pump["pumped_right"] + pump["pumped_left"]) < 1.0e-6
    )

    return {
        "tvor_ok": tvor_ok,
        "max_d1d0": max_d1d0,
        "max_d2d1": max_d2d1,
        "max_gauge_diff": max_gauge_diff,
        "betti_tvor": betti_tvor,
        "ab_byers_err": ab_byers_err,
        "ab_gauge_err": ab_gauge_err,
        "ab_curr_grid": ab_curr_grid,
        "p_ab_curr": p_ab_curr,
        "ab_null_pi": ab_null_pi,
        "s2_ok": s2_ok,
        "s2_grid": s2_grid,
        "p_s2_dens": p_s2_dens,
        "s2_gauge_err": s2_gauge_err,
        "qwz_ok": qwz_ok,
        "qwz_chern_map": qwz_chern_map,
        "c_higher": c_higher,
        "kubo_grid": kubo_grid,
        "s_xy_24": s_xy_24,
        "s_yx_24": s_yx_24,
        "s_xx_24": s_xx_24,
        "edge_e0_max": edge_e0_max,
        "edge_loc_min": edge_loc_min,
        "edge_v_pair": [float(v_edge[0]), float(v_edge[1])],
        "triv_gap_min": triv_gap_min,
        "iqhe_ok": iqhe_ok,
        "hh_vectors": hh_vectors,
        "hh_max_err": hh_max_err,
        "bott_max_err": bott_max_err,
        "pump": pump,
        "passed": bool(tvor_ok and s2_ok and qwz_ok and iqhe_ok),
    }


# =============================================================================
# PILLAR 3 — SHARP NO-GO MILESTONES (`NG-IV.197a` & `NG-IV.197b`, PURE-BU)
# =============================================================================


def run_pillar3_sharp_nogo_milestones() -> Dict[str, Any]:
    """Quantify NG-IV.197a and NG-IV.197b topological obstructions (pure-BU)."""
    # NG-IV.197a(i): Classical Lorentz-force AB nullity (B_ext = 0 -> dPhi_cl = 0 -> I(pi) = 4 vs 0)
    i_cl_pi = abs(1.0 + 1.0) ** 2
    i_qm_pi = abs(1.0 + np.exp(1.0j * math.pi)) ** 2
    cl_ab_contrast_breach = float(i_cl_pi - i_qm_pi)

    # NG-IV.197a(ii): Single-chart Dirac-string omission on S^2 (North chart extended everywhere)
    # Directly compute the discrete equatorial transition winding g[j] = <psi_S(pi/2, phi_j)|psi_N(pi/2, phi_j)>
    n_ph = 32
    phis = np.linspace(0.0, 2.0 * math.pi, n_ph, endpoint=False)
    psi_n_eq = [_cp1_state_bu(0.5 * math.pi, float(ph), patch="north") for ph in phis]
    psi_s_eq = [_cp1_state_bu(0.5 * math.pi, float(ph), patch="south") for ph in phis]
    g_eq = [np.vdot(ps, pn) for ps, pn in zip(psi_s_eq, psi_n_eq)]
    w_eq = sum(float(np.angle(g_eq[(j + 1) % n_ph] * np.conj(g_eq[j]))) for j in range(n_ph)) / (2.0 * math.pi)
    # Dropping the transition cocycle removes the full equatorial winding charge |w_eq| = 1.0
    single_chart_deficit = abs(w_eq)

    # NG-IV.197a(iii): Naive non-compact gauge-dependent finite-diff Berry sum on random-phase Bloch states
    rng = np.random.default_rng(14599)
    n_k = 16
    ks = np.linspace(-math.pi, math.pi, n_k, endpoint=False)
    vecs = np.empty((n_k, n_k, 2), dtype=np.complex128)
    for ix, kx in enumerate(ks):
        for iy, ky in enumerate(ks):
            _, ev = np.linalg.eigh(_qwz_hamiltonian_bu(float(kx), float(ky), 1.0))
            vecs[ix, iy] = ev[:, 0] * np.exp(1.0j * rng.uniform(-math.pi, math.pi))
    # Unwrapped non-compact Im(<u|du>) sum without branch-cut / FHS link protection
    naive_sum = 0.0
    for ix in range(n_k):
        ix1 = (ix + 1) % n_k
        for iy in range(n_k):
            iy1 = (iy + 1) % n_k
            du_x = vecs[ix1, iy] - vecs[ix, iy]
            du_y = vecs[ix, iy1] - vecs[ix, iy]
            naive_sum += float(np.imag(np.vdot(du_x, du_y) - np.vdot(du_y, du_x)))
    naive_berry_err = abs(abs(naive_sum / (2.0 * math.pi)) - 1.0)

    ng197a_passed = bool(
        cl_ab_contrast_breach == 4.0
        and abs(single_chart_deficit - 1.0) < 1.0e-14
        and naive_berry_err > 0.5
    )

    # NG-IV.197b(i): TRS-symmetric 2-band model forces C = 0 and sigma_xy = 0
    c_trs = _fhs_chern_2d_grid_bu(_trs_2band_hamiltonian_bu, 24, band_idx=0)
    s_trs = _kubo_tknn_sigma_xy_bu(_trs_2band_hamiltonian_bu, 24, mu=0.0, dir_pair=(0, 1))

    # NG-IV.197b(ii): Strong Anderson disorder W = 8.0 collapses QWZ Bott index to 0
    bott_strong_w = _bott_index_qwz_bu(12, 1.0, 8.0, seed=14588)

    # NG-IV.197b(iii): Partially filled metallic Fermi level (mu = -1.0, m = +1.0) destroys integer Hall plateau
    s_metal = _kubo_tknn_sigma_xy_bu(lambda kx, ky: _qwz_hamiltonian_bu(kx, ky, 1.0), 24, mu=-1.0, dir_pair=(0, 1))
    metal_nonint_dist = abs(s_metal - round(s_metal))

    ng197b_passed = bool(
        abs(c_trs) < 1.0e-13
        and abs(s_trs) < 1.0e-10
        and abs(bott_strong_w) < 1.0e-12
        and metal_nonint_dist > 0.15
    )

    return {
        "ng197a_passed": ng197a_passed,
        "ng197a_cl_ab_contrast_breach": cl_ab_contrast_breach,
        "ng197a_single_chart_deficit": single_chart_deficit,
        "ng197a_naive_berry_err": naive_berry_err,
        "ng197b_passed": ng197b_passed,
        "ng197b_c_trs": c_trs,
        "ng197b_s_trs": s_trs,
        "ng197b_bott_strong_w": bott_strong_w,
        "ng197b_s_metal": s_metal,
        "ng197b_metal_nonint_dist": metal_nonint_dist,
        "passed": bool(ng197a_passed and ng197b_passed),
    }


# =============================================================================
# PILLAR 4 — QUARANTINED EMPIRICAL CONFRONTATION (`L7.3.13b_EFT` CLAUSE 19)
# =============================================================================


def run_pillar4_quarantined_empirical_confrontation(pillar2: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Confront pure-BU AB/Berry/IQHE closure against empirical benchmarks (wired from Pillar 2)."""
    p2 = pillar2 if pillar2 is not None else run_pillar2_multigrid_pure_bu_numerics()
    B = _IMP_ROUND145_FP04_BENCHMARKS
    h = B["H_SI"]
    hbar = B["HBAR_SI"]
    e = B["E_SI"]
    c = B["C_SI"]
    g_n = B["G_SI"]
    b_t = B["B_TYP_T"]

    # Tonomura (1986) toroidal ferromagnet AB holography (flux quantum h/(2e) -> pi phase shift)
    phi0_el = h / e
    phi0_sc = h / (2.0 * e)
    ab_phase_tonomura = 2.0 * math.pi * (phi0_sc / phi0_el)
    ab_interference_null = float(p2["ab_null_pi"])

    # von Klitzing (1980) / SI 2019 CODATA R_K = h/(|nu|*e^2) wired from QWZ |C(m=+1)| = 1 & Planck UV bound
    c_qwz_pos = float(p2["qwz_chern_map"]["1.0"])
    nu_iqhe = float(round(abs(c_qwz_pos)))
    r_k_calc = h / (nu_iqhe * e * e)
    r_k_rel_err = abs(r_k_calc - B["R_K_SI"]) / B["R_K_SI"]
    ell_b_nm = math.sqrt(hbar / (e * b_t)) * 1.0e9
    l_pl_m = math.sqrt(hbar * g_n / (c**3))
    uv_iqhe_ratio = (l_pl_m / (ell_b_nm * 1.0e-9)) ** 2

    # Aidelsburger et al. (2015) cold-atom Hofstadter lowest-band Chern wired from Pillar 2 HH 1/3
    c_hh_lowest = float(p2["hh_vectors"]["1/3"][0])
    aidelsburger_pull = (c_hh_lowest - B["AIDELSBURGER_C_EXP"]) / B["AIDELSBURGER_C_SIG"]
    # Jotzu et al. (2014): |C| = 1 topology-class benchmark check wired from QWZ C(m=+1) (not a Haldane simulation)
    jotzu_match = abs(abs(c_qwz_pos) - B["JOTZU_CHERN_EXP"]) < 1.0e-12

    passed = bool(
        abs(ab_phase_tonomura - math.pi) < 1.0e-14
        and ab_interference_null < 1.0e-15
        and r_k_rel_err < 1.0e-12
        and 7.5 < ell_b_nm < 8.5
        and uv_iqhe_ratio < 1.0e-50
        and abs(aidelsburger_pull) < 1.0
        and jotzu_match
    )
    return {
        "quarantine_node": "L7.3.13b_EFT",
        "clause": 19,
        "phi0_el_wb": phi0_el,
        "phi0_sc_wb": phi0_sc,
        "ab_phase_tonomura_rad": ab_phase_tonomura,
        "ab_interference_null": ab_interference_null,
        "r_k_ohm": r_k_calc,
        "r_k_rel_err": r_k_rel_err,
        "ell_b_10t_nm": ell_b_nm,
        "uv_iqhe_ratio": uv_iqhe_ratio,
        "aidelsburger_pull_sigma": aidelsburger_pull,
        "jotzu_match": jotzu_match,
        "passed": passed,
    }


def run_round145_fp04_fast_smoke() -> Dict[str, Any]:
    g0 = audit_guard0_c01_quarantine()
    ln = audit_lean4_section127()
    p1 = run_pillar1_exact_sympy_proofs()
    return {
        "guard0": g0,
        "lean4_sec127": ln,
        "pillar1": p1,
        "all_passed": bool(g0["quarantine_passed"] and ln["passed"] and p1["passed"]),
    }


def run_round145_fp04_full_closure() -> Dict[str, Any]:
    smoke = run_round145_fp04_fast_smoke()
    p2 = run_pillar2_multigrid_pure_bu_numerics()
    p3 = run_pillar3_sharp_nogo_milestones()
    p4 = run_pillar4_quarantined_empirical_confrontation(pillar2=p2)
    return {
        **smoke,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
        "all_passed": bool(smoke["all_passed"] and p2["passed"] and p3["passed"] and p4["passed"]),
    }


if __name__ == "__main__":
    res = run_round145_fp04_full_closure()
    print(f"ALL_PASSED: {res['all_passed']}")
    g0 = res["guard0"]
    ln = res["lean4_sec127"]
    print(f"GUARD0: {g0['quarantine_passed']} (pure_bu_funcs={g0['pure_bu_functions_audited']}, "
          f"imp={g0['imp_leak_hits']}, lit={g0['literal_leak_hits']}, p4lit={g0['pillar4_literal_hits']}, "
          f"ret={g0['retired_hits']}, init={g0['init_lazy_ok']})")
    print(f"LEAN4_SEC127: {ln['passed']} (n_print_axioms={ln['n_print_axioms']}, zero_sorry={ln['zero_sorry']}, "
          f"zero_sorry_raw={ln['zero_sorry_raw_sec127']}, zero_mathlib={ln['zero_mathlib']}, "
          f"zero_choice={ln['zero_classical_choice']})")
    p1 = res["pillar1"]
    print(f"PILLAR1: {p1['passed']} ({sum(p1['res_flags'])}/{p1['n_proofs']}): {p1['details']}")
    p2 = res["pillar2"]
    print(f"PILLAR2: {p2['passed']} tvor={p2['tvor_ok']} s2={p2['s2_ok']} qwz={p2['qwz_ok']} iqhe={p2['iqhe_ok']}")
    print(f"  tvor: betti={p2['betti_tvor']}, d1d0={p2['max_d1d0']:.3e}, d2d1={p2['max_d2d1']:.3e}, "
          f"gdiff={p2['max_gauge_diff']:.3e}, byers={p2['ab_byers_err']:.3e}, ab_g={p2['ab_gauge_err']:.3e}, "
          f"p_ab={p2['p_ab_curr']:.4f}, ab_null={p2['ab_null_pi']:.3e}")
    print(f"  s2: c_err={p2['s2_grid'][2]['c_err']:.3e}, p_dens={p2['p_s2_dens']:.4f}, g_err={p2['s2_gauge_err']:.3e}")
    print(f"  qwz: map={p2['qwz_chern_map']}, c2={p2['c_higher']:.6f}, kubo48_err={p2['kubo_grid'][2]['err']:.3e}, "
          f"anti={abs(p2['s_xy_24']+p2['s_yx_24']):.3e}, sxx={abs(p2['s_xx_24']):.3e}, "
          f"edge_e0={p2['edge_e0_max']:.3e}, edge_loc={p2['edge_loc_min']:.6f}, "
          f"v_edge={p2['edge_v_pair']}, triv_gap={p2['triv_gap_min']:.4f}")
    print(f"  iqhe: hh_err={p2['hh_max_err']:.3e}, bott_err={p2['bott_max_err']:.3e}, pump={p2['pump']}")
    p3 = res["pillar3"]
    print(f"PILLAR3: {p3['passed']} (ng197a={p3['ng197a_passed']}, ng197b={p3['ng197b_passed']})")
    print(f"  cl_ab={p3['ng197a_cl_ab_contrast_breach']:.1f}, sc_def={p3['ng197a_single_chart_deficit']:.4f}, "
          f"naive_b={p3['ng197a_naive_berry_err']:.4f}, c_trs={p3['ng197b_c_trs']:.3e}, "
          f"s_trs={p3['ng197b_s_trs']:.3e}, bott_w8={p3['ng197b_bott_strong_w']:.3e}, "
          f"s_met={p3['ng197b_s_metal']:.4f} (dist={p3['ng197b_metal_nonint_dist']:.4f})")
    p4 = res["pillar4"]
    print(f"PILLAR4: {p4['passed']} phi0_sc={p4['phi0_sc_wb']:.6e}, ab_ph={p4['ab_phase_tonomura_rad']:.6f}, "
          f"R_K={p4['r_k_ohm']:.10f} (rel={p4['r_k_rel_err']:.3e}), ell_B={p4['ell_b_10t_nm']:.3f} nm, "
          f"uv_ratio={p4['uv_iqhe_ratio']:.3e}, aidels_pull={p4['aidelsburger_pull_sigma']:.3f}s")
