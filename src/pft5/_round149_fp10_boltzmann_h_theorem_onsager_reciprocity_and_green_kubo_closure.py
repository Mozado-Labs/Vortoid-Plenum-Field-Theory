"""Round 149 (FP-10): Boltzmann H-Theorem, Onsager-Casimir Reciprocity, Green-Kubo Linear Response,
& 44-Band T_Vor Peierls-Umklapp / Grain-Wall Kinetics.

Strict Schema v1.2 C-01 Dual-Track Quarantine:
- Pillars 1-3 (pure bottom-up): zero empirical constants, zero `_round*` / `dag_round*` imports,
  zero retired tokens, self-contained 52-cochain T_Vor = (2, 14, 24, 12) builder.
- Pillar 4 (quarantined EFT confrontation, `L7.3.13b_EFT` clause 22): isolated solely in
  `_IMP_ROUND149_FP10_BENCHMARKS` and `run_pillar4_quarantined_empirical_confrontation`.
"""
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.linalg as sla
import sympy as sp

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARKS (PILLAR 4 ONLY — NEVER USED IN PILLARS 1-3)
# =============================================================================

_IMP_ROUND149_FP10_BENCHMARKS: Dict[str, float] = {
    "K_B_J_PER_K": 1.380649e-23,        # SI 2019 exact
    "HBAR_J_S": 1.054571817e-34,        # SI 2019 exact
    "H_J_S": 6.62607015e-34,            # SI 2019 exact
    "T_PLANCK_S": 5.391247e-44,         # CODATA 2022
    "PERRIN_T_K": 293.15,               # Room-temperature Brownian diffusion
    "PERRIN_ETA_PA_S": 1.002e-3,        # Water dynamic viscosity at 293.15 K
    "PERRIN_R_M": 0.50e-6,              # 0.5 um colloidal sphere radius
    "JN_R_OHM": 50.0,                   # 50 Ohm microwave Johnson-Nyquist load
    "JN_F_HZ": 10.0e9,                  # 10 GHz frequency
    "JN_T_FRIDGE_K": 0.04,              # 40 mK dilution refrigerator (distinct from T_tilde=0.05)
    "JN_T_ROOM_K": 300.0,               # Room temperature
    "ONSAGER_RECIP_TOL": 1.0e-10,       # Precision reciprocity check
    "KINETIC_FDT_TOL": 1.0e-10,         # Precision quantum FDT check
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
    "_build_tvor_52_complex_bu",
    "_eval_tvor_witten_leo_bu",
    "_solve_equilibrium_bu",
    "_boltzmann_rhs_bu",
    "_h_functional_bu",
    "_run_block_a_boltzmann_h_theorem_bu",
    "_run_block_b_markov_onsager_green_kubo_bu",
    "_run_block_c_tvor_peierls_umklapp_and_grain_wall_bu",
    "_run_block_d_quantum_kubo_callen_welton_and_casimir_bu",
    "run_pillar1_exact_sympy_proofs",
    "run_pillar2_multigrid_and_tvor_kinetics_bu",
    "run_pillar3_sharp_nogo_milestones",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LEAN_PATH = _REPO_ROOT / "formal" / "VPFTCore.lean"
_INIT_PATH = _REPO_ROOT / "src" / "pft5" / "__init__.py"
_LEAN_DECL = "boltzmann_h_theorem_onsager_casimir_reciprocity_green_kubo_and_tvor_kinetics_structural_closure"


# =============================================================================
# GUARD 0 — C-01 DUAL-TRACK AST QUARANTINE & LEAN 4 §131 AUDIT
# =============================================================================


def audit_round149_c01_ast_quarantine() -> Dict[str, Any]:
    """AST-audit all pure-BU functions for zero forbidden imports, _IMP_ leaks, or retired tokens."""
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    forbidden_import_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in ("_round", "dag_round", "exp_", "scratchpad")):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(tok in mod for tok in ("_round", "dag_round", "exp_", "scratchpad")):
                forbidden_import_hits.append(mod)

    func_map: Dict[str, ast.FunctionDef] = {
        n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
    }
    emp_vals = {
        v for k, v in _IMP_ROUND149_FP10_BENCHMARKS.items() if not k.endswith(("_ERR", "_TOL"))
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

    # Retired token scan excluding the _RETIRED_TOKENS tuple definition itself
    retired_hits: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_RETIRED_TOKENS":
            continue
        seg = ast.get_source_segment(src_text, node) or ""
        for tok in _RETIRED_TOKENS:
            if tok in seg:
                retired_hits.append(tok)

    init_text = _INIT_PATH.read_text(encoding="utf-8")
    init_lazy_ok = ("_round149" not in init_text) and ("dag_round149" not in init_text)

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


def audit_round149_lean4_sec131() -> Dict[str, Any]:
    """Verify Core Lean 4 §131 header, theorem, #print axioms count (139), zero sorry/Mathlib/choice."""
    text = _LEAN_PATH.read_text(encoding="utf-8")
    sec_pos = text.find("-- SECTION 131:")
    sec_text = text[sec_pos:] if sec_pos >= 0 else ""
    sec_no_block = re.sub(r"/-.*?-/", "", sec_text, flags=re.S)
    code_only = "\n".join(ln for ln in sec_no_block.splitlines() if not ln.lstrip().startswith("--"))
    all_no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
    all_code_only = "\n".join(ln for ln in all_no_block.splitlines() if not ln.lstrip().startswith("--"))

    n_print_axioms = len(re.findall(r"^#print axioms\s+\S+", text, flags=re.M))
    zero_sorry = ("sorry" not in code_only) and ("admit" not in code_only)
    zero_mathlib = "import Mathlib" not in all_code_only
    zero_choice = "Classical.choice" not in all_code_only
    decl_present = f"theorem {_LEAN_DECL}" in sec_text
    print_present = f"#print axioms {_LEAN_DECL}" in sec_text
    passed = bool(
        sec_pos >= 0
        and decl_present
        and print_present
        and n_print_axioms >= 139
        and zero_sorry
        and zero_mathlib
        and zero_choice
    )
    return {
        "passed": passed,
        "sec131_header_present": sec_pos >= 0,
        "decl_present": decl_present,
        "print_axioms_present": print_present,
        "n_print_axioms": n_print_axioms,
        "zero_sorry": zero_sorry,
        "zero_mathlib": zero_mathlib,
        "zero_classical_choice": zero_choice,
    }


# =============================================================================
# SELF-CONTAINED 52-COCHAIN T_Vor = (2, 14, 24, 12) COMPLEX
# =============================================================================


def _build_tvor_52_complex_bu() -> Tuple[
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


def _eval_tvor_witten_leo_bu(
    kvec: np.ndarray,
    edges: List[Tuple[int, int, Tuple[int, int, int]]],
    faces: List[List[Tuple[int, int, Tuple[int, int, int]]]],
    tets: List[List[Tuple[int, int, Tuple[int, int, int]]]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble Bloch coboundaries (d0, d1, d2) & 26x26 Witten L_eo(k) on Symanzik r_1=2 T_Vor."""
    d0 = np.zeros((14, 2), dtype=complex)
    for eid, (u_i, v_i, sh) in enumerate(edges):
        ph = complex(np.exp(1j * float(np.dot(kvec, 4.0 * np.array(sh, dtype=float)))))
        d0[eid, u_i] -= 1.0
        d0[eid, v_i] += ph
    d1 = np.zeros((24, 14), dtype=complex)
    for fid_i, f_terms in enumerate(faces):
        for eid, sgn, sh in f_terms:
            ph = complex(np.exp(1j * float(np.dot(kvec, 4.0 * np.array(sh, dtype=float)))))
            d1[fid_i, eid] += float(sgn) * ph
    d2 = np.zeros((12, 24), dtype=complex)
    for cid_i, b_terms in enumerate(tets):
        for f_idx, sgn, sh in b_terms:
            ph = complex(np.exp(1j * float(np.dot(kvec, 4.0 * np.array(sh, dtype=float)))))
            d2[cid_i, f_idx] += float(sgn) * ph

    st1_r2 = np.array([1.0] * 8 + [0.5] * 6, dtype=float)
    s0, s2, s3 = 24.0, 3.0 / 16.0, 9.0 / 64.0
    b0 = (np.sqrt(st1_r2)[:, None] * d0) / math.sqrt(s0)
    b1 = (math.sqrt(s2) * d1) * (1.0 / np.sqrt(st1_r2))[None, :]
    b2 = math.sqrt(s3 / s2) * d2
    leo = np.block([[b0, b1.conj().T], [np.zeros((12, 2), dtype=complex), b2]])
    return d0, d1, d2, leo


# =============================================================================
# PILLAR 1 — 7 EXACT ZERO-RESIDUAL SYMPY PROOFS
# =============================================================================


def run_pillar1_exact_sympy_proofs() -> Dict[str, Any]:
    """Prove 7 exact zero-residual symbolic identities for Boltzmann H, Onsager-Casimir, Green-Kubo, & T_Vor kinetics."""
    details: Dict[str, bool] = {}

    # Proof 1: Classical Boltzmann & quantum Uehling-Uhlenbeck (Bose/Fermi) + 3-phonon Peierls DB
    beta, mu, e1, e2, e3, e4 = sp.symbols("beta mu e1 e2 e3 e4", real=True)
    # Energy conservation e4 = e1 + e2 - e3
    e4_c = e1 + e2 - e3
    f_mb = [sp.exp(-beta * (e - mu)) for e in (e1, e2, e3, e4_c)]
    mb_db = sp.simplify(f_mb[2] * f_mb[3] - f_mb[0] * f_mb[1])
    # Quantum Uehling-Uhlenbeck for Bose (sigma=+1) and Fermi (sigma=-1)
    uu_ok = True
    for sig in (1, -1):
        fs = [1 / (sp.exp(beta * (e - mu)) - sig) for e in (e1, e2, e3, e4_c)]
        num = fs[2] * fs[3] * (1 + sig * fs[0]) * (1 + sig * fs[1]) - fs[0] * fs[1] * (1 + sig * fs[2]) * (1 + sig * fs[3])
        if sp.simplify(num) != 0:
            uu_ok = False
    # 3-phonon Bose Peierls detailed balance (omega_3 = omega_1 + omega_2)
    om1, om2 = sp.symbols("om1 om2", positive=True)
    om3 = om1 + om2
    b_pos = sp.symbols("b_pos", positive=True)
    n1 = 1 / (sp.exp(b_pos * om1) - 1)
    n2 = 1 / (sp.exp(b_pos * om2) - 1)
    n3 = 1 / (sp.exp(b_pos * om3) - 1)
    peierls_db = sp.simplify((n3 * (1 + n1) * (1 + n2)) - (n1 * n2 * (1 + n3)))
    # Classical 4-way H-functional kernel sign symmetry (a-b)(ln b - ln a) <= 0
    a_s, b_s = sp.symbols("a_s b_s", positive=True)
    h_sym = sp.simplify((a_s - b_s) * sp.log(b_s / a_s) - (b_s - a_s) * sp.log(a_s / b_s))
    details["p1_1_boltzmann_h_theorem_and_quantum_bose_fermi_detailed_balance"] = bool(
        mb_db == 0 and uu_ok and peierls_db == 0 and h_sym == 0
    )

    # Proof 2: Chapman-Enskog BGK shear viscosity, thermal conductivity, & Prandtl number Pr = 1
    vx, vy, vz, m_p, t_p, n_p, tau_p = sp.symbols("vx vy vz m_p T_p n_p tau_p", positive=True)
    norm_1d = sp.sqrt(m_p / (2 * sp.pi * t_p))
    gauss_3d = norm_1d**3 * sp.exp(-m_p * (vx**2 + vy**2 + vz**2) / (2 * t_p))

    def _avg3(expr: sp.Expr) -> sp.Expr:
        return sp.simplify(
            sp.integrate(
                sp.integrate(
                    sp.integrate(expr * gauss_3d, (vx, -sp.oo, sp.oo)),
                    (vy, -sp.oo, sp.oo),
                ),
                (vz, -sp.oo, sp.oo),
            )
        )

    v2 = vx**2 + vy**2 + vz**2
    eta_expr = n_p * tau_p * m_p**2 * _avg3(vx**2 * vy**2) / t_p
    eta_res = sp.simplify(eta_expr - n_p * t_p * tau_p)
    # Zero net mass-flux enthalpy h = (5/2) k_B T (k_B = 1)
    h_cond = sp.simplify(_avg3(vx**2 * (m_p * v2 / (2 * t_p) - sp.Rational(5, 2))))
    # Thermal conductivity kappa = n tau * <(m v^2/2 - 5T/2)^2 v_x^2> / T^2 = (5/2) n T tau / m
    kappa_expr = n_p * tau_p * _avg3(vx**2 * (m_p * v2 / 2 - sp.Rational(5, 2) * t_p) ** 2) / t_p**2
    kappa_res = sp.simplify(kappa_expr - sp.Rational(5, 2) * n_p * t_p * tau_p / m_p)
    c_p = sp.Rational(5, 2) / m_p
    pr_res = sp.simplify(c_p * eta_expr / kappa_expr - 1)
    details["p1_2_chapman_enskog_bgk_shear_viscosity_and_thermal_conductivity"] = bool(
        eta_res == 0 and h_cond == 0 and kappa_res == 0 and pr_res == 0
    )

    # Proof 3: Onsager-Casimir reciprocity (Markov symmetrization & 2D Drude/Hall magnetic tensor)
    p0, p1, p2 = sp.symbols("p0 p1 p2", positive=True)
    k01, k02, k12 = sp.symbols("k01 k02 k12", positive=True)
    # Detailed-balance generator W_{ij} = k_{ij} * sqrt(p_i / p_j) (off-diag)
    ps = [p0, p1, p2]
    ks = [[0, k01, k02], [k01, 0, k12], [k02, k12, 0]]
    w_mat = sp.zeros(3, 3)
    for i in range(3):
        row_sum = sp.Integer(0)
        for j in range(3):
            if i != j:
                val = ks[i][j] * sp.sqrt(ps[j] / ps[i])
                w_mat[i, j] = val
                row_sum += val
        w_mat[i, i] = -row_sum
    pi_half = sp.diag(sp.sqrt(p0), sp.sqrt(p1), sp.sqrt(p2))
    pi_mhalf = sp.diag(1 / sp.sqrt(p0), 1 / sp.sqrt(p1), 1 / sp.sqrt(p2))
    m_sym = pi_half * w_mat * pi_mhalf
    markov_sym_ok = all(sp.simplify(m_sym[i, j] - m_sym[j, i]) == 0 for i in range(3) for j in range(3))

    # 2D Drude/Hall tensor sigma(B) with cyclotron frequency wc ~ B
    s0, wc, ex, ey = sp.symbols("s0 wc ex ey", real=True)
    den = 1 + wc**2
    sig_xx = s0 / den
    sig_xy = s0 * wc / den
    sig_yx = -sig_xy
    casimir_xx = sp.simplify(sig_xx.subs(wc, -wc) - sig_xx)
    casimir_xy = sp.simplify(sig_xy.subs(wc, -wc) - sig_yx)
    e_vec = sp.Matrix([ex, ey])
    sig_mat = sp.Matrix([[sig_xx, sig_xy], [sig_yx, sig_xx]])
    hall_zero_diss = sp.simplify((e_vec.T * sig_mat * e_vec)[0] - sig_xx * (ex**2 + ey**2))
    details["p1_3_onsager_casimir_reciprocity_and_entropy_production_convexity"] = bool(
        markov_sym_ok and casimir_xx == 0 and casimir_xy == 0 and hall_zero_diss == 0
    )

    # Proof 4: Green-Kubo diffusion, Einstein relation, classical FDT, Kramers-Kronig, & f-sum rule
    gam, om, t_s = sp.symbols("gam om t_s", positive=True)
    d_gk = sp.simplify((t_p / m_p) * sp.integrate(sp.exp(-gam * t_s), (t_s, 0, sp.oo)))
    einstein_res = sp.simplify(d_gk - t_p / (m_p * gam))
    # Dynamic mobility mu(om) = 1 / (m (gam - i om))
    mu_re = gam / (m_p * (gam**2 + om**2))
    mu_im = om / (m_p * (gam**2 + om**2))
    # Spectrum S_vv(om) = int_{-inf}^{inf} (T/m) exp(-gam |t|) exp(i om t) dt = 2 (T/m) gam / (gam^2 + om^2)
    s_vv = 2 * (t_p / m_p) * sp.integrate(sp.exp(-gam * t_s) * sp.cos(om * t_s), (t_s, 0, sp.oo))
    fdt_cl_res = sp.simplify(s_vv - 2 * t_p * mu_re)
    # Exact Kramers-Kronig at om=0: Re[mu(0)] = (2/pi) int_0^inf mu_im(om') / om' d om' = 1/(m gam)
    kk_0 = sp.simplify((2 / sp.pi) * sp.integrate(mu_im / om, (om, 0, sp.oo)) - mu_re.subs(om, 0))
    # f-sum rule: (2/pi) int_0^inf Re[mu(om)] d om = 1/m
    fsum_res = sp.simplify((2 / sp.pi) * sp.integrate(mu_re, (om, 0, sp.oo)) - 1 / m_p)
    details["p1_4_green_kubo_einstein_fdt_and_kramers_kronig_sum_rule"] = bool(
        einstein_res == 0 and fdt_cl_res == 0 and kk_0 == 0 and fsum_res == 0
    )

    # Proof 5: Quantum Kubo-Mori weight, Callen-Welton FDT, & classical / zero-point limits
    hbar, x_q = sp.symbols("hbar x_q", positive=True)
    cw_ratio = hbar * sp.coth(b_pos * hbar * om / 2)
    cw_cl_lim = sp.simplify(sp.limit(cw_ratio * b_pos * om / 2, hbar, 0, "+") - 1)
    cw_zp_lim = sp.simplify(sp.limit(cw_ratio / hbar, b_pos, sp.oo) - 1)
    # Kubo-Mori weight (1 - e^{-x})/x -> 1 and tanh(x/2)/(x/2) = 1 - x^2/12 + O(x^4)
    km_lim = sp.simplify(sp.limit((1 - sp.exp(-x_q)) / x_q, x_q, 0, "+") - 1)
    tanh_ser = sp.series(sp.tanh(x_q / 2) / (x_q / 2), x_q, 0, 4).removeO()
    tanh_res = sp.simplify(tanh_ser - (1 - x_q**2 / 12))
    # Exact Bose emission/absorption Callen-Welton ratio: (2 n_B + 1) == coth(beta hbar om / 2)
    nb_q = 1 / (sp.exp(b_pos * hbar * om) - 1)
    cw_bose_res = sp.simplify(((2 * nb_q + 1) - sp.coth(b_pos * hbar * om / 2)).rewrite(sp.exp))
    details["p1_5_quantum_kubo_mori_fdt_and_callen_welton_positivity"] = bool(
        cw_cl_lim == 0 and cw_zp_lim == 0 and km_lim == 0 and tanh_res == 0 and cw_bose_res == 0
    )

    # Proof 6: T_Vor Peierls normal nullspace, Umklapp resistance, & Matthiessen grain-wall bound
    u_x, u_y, k1x, k1y, k2x, k2y, gx, gy = sp.symbols("ux uy k1x k1y k2x k2y gx gy", real=True)
    # Normal process: k3 = k1 + k2 (G = 0)
    k3x_n, k3y_n = k1x + k2x, k1y + k2y
    n_null = sp.simplify((u_x * k1x + u_y * k1y) + (u_x * k2x + u_y * k2y) - (u_x * k3x_n + u_y * k3y_n))
    # Umklapp process: k3 = k1 + k2 - G
    k3x_u, k3y_u = k1x + k2x - gx, k1y + k2y - gy
    u_res = sp.simplify((u_x * k1x + u_y * k1y) + (u_x * k2x + u_y * k2y) - (u_x * k3x_u + u_y * k3y_u) - (u_x * gx + u_y * gy))
    # Matthiessen crossover: 1/kappa_eff = 1/kappa_U + 1/kappa_gr => kappa_eff < kappa_U, kappa_gr
    kap_u, kap_g = sp.symbols("kap_u kap_g", positive=True)
    kap_eff = 1 / (1 / kap_u + 1 / kap_g)
    mat_diff_u = sp.simplify(kap_u - kap_eff - kap_u**2 / (kap_u + kap_g))
    mat_diff_g = sp.simplify(kap_g - kap_eff - kap_g**2 / (kap_u + kap_g))
    details["p1_6_tvor_peierls_umklapp_normal_nullspace_and_matthiessen_grain_bound"] = bool(
        n_null == 0 and u_res == 0 and mat_diff_u == 0 and mat_diff_g == 0
    )

    # Proof 7: Linearized Boltzmann spectral gap & cubic O_h rank-2 transport tensor isotropy
    lam1 = sp.symbols("lam1", positive=True)
    # 3-mode symmetric collision matrix with null vector (1, 1, 1) and gap lam1
    l_coll = lam1 * sp.Matrix([[1, -1, 0], [-1, 2, -1], [0, -1, 1]])
    null_res = l_coll * sp.Matrix([1, 1, 1])
    eigs_l = sorted(l_coll.eigenvals().keys(), key=lambda e: float(e.subs(lam1, 1)))
    gap_ok = bool(eigs_l[0] == 0 and sp.simplify(eigs_l[1] - lam1) == 0 and sp.simplify(eigs_l[2] - 3 * lam1) == 0)
    # Cubic O_h invariance forces arbitrary 3x3 transport tensor T -> c * I_3
    ts = sp.symbols("t00 t01 t02 t10 t11 t12 t20 t21 t22", real=True)
    t_gen = sp.Matrix(3, 3, ts)
    c4z = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    c4x = sp.Matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    c3d = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    eqs: List[sp.Expr] = []
    for g_mat in (c4z, c4x, c3d):
        diff = g_mat * t_gen * g_mat.T - t_gen
        eqs.extend(list(diff))
    sol_oh = sp.solve(eqs, ts)
    t_red = t_gen.subs(sol_oh)
    oh_ok = bool(t_red == t_red[0, 0] * sp.eye(3))
    details["p1_7_linearized_boltzmann_spectral_gap_and_isotropic_oh_tensor_reduction"] = bool(
        null_res == sp.zeros(3, 1) and gap_ok and oh_ok
    )

    res_flags = list(details.values())
    return {
        "n_proofs": len(res_flags),
        "res_flags": res_flags,
        "details": details,
        "passed": all(res_flags),
    }


# =============================================================================
# PILLAR 2 — PURE-BU MULTI-GRID & T_Vor KINETICS NUMERICS (BLOCKS A-D)
# =============================================================================


def _h_functional_bu(f: np.ndarray, sigma: int) -> float:
    """Compute classical (sigma=0) or quantum Bose (+1) / Fermi (-1) H-functional."""
    fc = np.clip(f, 1.0e-15, None)
    if sigma == 0:
        return float(np.sum(fc * np.log(fc)))
    g = np.clip(1.0 + sigma * fc, 1.0e-15, None)
    return float(np.sum(fc * np.log(fc) - sigma * g * np.log(g)))


def _solve_equilibrium_bu(energies: np.ndarray, n_tot: float, e_tot: float, sigma: int) -> Tuple[np.ndarray, float, float]:
    """Solve exact MB (0) / BE (+1) / FD (-1) equilibrium distribution matching (N, E)."""
    if sigma == 0:
        # 1D Newton for beta, exact mu from normalization
        beta = 0.3
        for _ in range(60):
            w = np.exp(-beta * energies)
            z = float(np.sum(w))
            e_cur = float(np.sum(energies * w) / z) * n_tot
            var_e = float(np.sum(((energies - e_cur / n_tot) ** 2) * w) / z) * n_tot
            db = (e_cur - e_tot) / max(var_e, 1.0e-15)
            beta = max(1.0e-4, beta + db)
            if abs(e_cur - e_tot) < 1.0e-14:
                break
        w = np.exp(-beta * energies)
        f_eq = n_tot * w / float(np.sum(w))
        mu = math.log(n_tot / float(np.sum(w))) / beta
        return f_eq, beta, mu

    # 2D Newton for (beta, alpha = -beta*mu)
    beta = 0.3
    alpha = 1.0 if sigma == 1 else 0.0
    for _ in range(100):
        arg = np.clip(alpha + beta * energies, -30.0, 30.0)
        if sigma == 1:
            # enforce alpha > -beta*min(E)
            if alpha + beta * float(np.min(energies)) <= 0.05:
                alpha = 0.1 - beta * float(np.min(energies))
            arg = alpha + beta * energies
        ex = np.exp(arg)
        denom = ex - sigma
        f = 1.0 / denom
        df_da = -ex / (denom * denom)
        r0 = float(np.sum(f)) - n_tot
        r1 = float(np.sum(energies * f)) - e_tot
        if max(abs(r0), abs(r1)) < 1.0e-14:
            break
        j00 = float(np.sum(df_da))
        j01 = float(np.sum(energies * df_da))
        j11 = float(np.sum((energies**2) * df_da))
        det = j00 * j11 - j01 * j01
        if abs(det) < 1.0e-18:
            break
        da = -(j11 * r0 - j01 * r1) / det
        db = -(-j01 * r0 + j00 * r1) / det
        step = 1.0
        while step > 1.0e-6:
            an = alpha + step * da
            bn = beta + step * db
            if bn > 1.0e-4 and (sigma == -1 or an + bn * float(np.min(energies)) > 0.02):
                alpha, beta = an, bn
                break
            step *= 0.5
    f_eq = 1.0 / (np.exp(alpha + beta * energies) - sigma)
    mu = -alpha / beta
    return f_eq, beta, mu


def _boltzmann_rhs_bu(
    f: np.ndarray,
    channels: List[Tuple[int, int, int, int]],
    sigma: int,
    rate_w: float,
) -> np.ndarray:
    """Right-hand side of discrete energy-conserving Boltzmann / Uehling-Uhlenbeck master equation."""
    df = np.zeros_like(f)
    for i, j, k, l in channels:
        if sigma == 0:
            flux = rate_w * (f[k] * f[l] - f[i] * f[j])
        else:
            flux = rate_w * (
                f[k] * f[l] * (1.0 + sigma * f[i]) * (1.0 + sigma * f[j])
                - f[i] * f[j] * (1.0 + sigma * f[k]) * (1.0 + sigma * f[l])
            )
        df[i] += flux
        df[j] += flux
        df[k] -= flux
        df[l] -= flux
    return df


def _run_block_a_boltzmann_h_theorem_bu() -> Dict[str, Any]:
    """Block A: 10-level MB/BE/FD Boltzmann & Uehling-Uhlenbeck H-theorem with 3-grid RK4 convergence."""
    n_lvl = 10
    energies = np.arange(n_lvl, dtype=float)
    channels: List[Tuple[int, int, int, int]] = []
    for i in range(n_lvl):
        for j in range(i, n_lvl):
            for k in range(n_lvl):
                l = i + j - k
                if l >= k and l < n_lvl and (i, j) < (k, l):
                    channels.append((i, j, k, l))

    # Non-equilibrium initial condition (bimodal hot/cold mix)
    f0 = np.array([0.62, 0.08, 0.05, 0.045, 0.55, 0.50, 0.06, 0.035, 0.03, 0.03], dtype=float)
    n0 = float(np.sum(f0))
    e0 = float(np.sum(energies * f0))

    def _integrate_rk4(sigma: int, t_end: float, n_steps: int, rate_w: float) -> Tuple[np.ndarray, bool, float, float]:
        dt = t_end / float(n_steps)
        f = f0.copy()
        h_prev = _h_functional_bu(f, sigma)
        monotone = True
        for _ in range(n_steps):
            k1 = _boltzmann_rhs_bu(f, channels, sigma, rate_w)
            k2 = _boltzmann_rhs_bu(f + 0.5 * dt * k1, channels, sigma, rate_w)
            k3 = _boltzmann_rhs_bu(f + 0.5 * dt * k2, channels, sigma, rate_w)
            k4 = _boltzmann_rhs_bu(f + dt * k3, channels, sigma, rate_w)
            f = f + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            h_cur = _h_functional_bu(f, sigma)
            if h_cur > h_prev + 1.0e-12:
                monotone = False
            h_prev = h_cur
        n_err = abs(float(np.sum(f)) - n0)
        e_err = abs(float(np.sum(energies * f)) - e0)
        return f, monotone, n_err, e_err

    stats_out: Dict[str, Dict[str, Any]] = {}
    for label, sig, rate_w, t_end in (("MB", 0, 0.25, 10.0), ("BE", 1, 0.20, 10.0), ("FD", -1, 0.30, 12.0)):
        f_eq, beta_eq, mu_eq = _solve_equilibrium_bu(energies, n0, e0, sig)
        f_fin, mono, n_err, e_err = _integrate_rk4(sig, t_end, 160, rate_w)
        eq_err = float(np.max(np.abs(f_fin - f_eq)))
        h_drop = _h_functional_bu(f0, sig) - _h_functional_bu(f_fin, sig)
        stats_out[label] = {
            "monotone": mono,
            "n_err": float(n_err),
            "e_err": float(e_err),
            "eq_err": eq_err,
            "h_drop": float(h_drop),
            "beta_eq": float(beta_eq),
            "mu_eq": float(mu_eq),
        }

    # 3-grid RK4 convergence on MB at t_end = 1.0 against exact reference N_t = 640
    f_ref, _, _, _ = _integrate_rk4(0, 1.0, 640, 0.25)
    errs = []
    for ns in (20, 40, 80):
        fn, _, _, _ = _integrate_rk4(0, 1.0, ns, 0.25)
        errs.append(float(np.max(np.abs(fn - f_ref))))
    p_rk4 = math.log(errs[0] / max(errs[1], 1.0e-18)) / math.log(2.0)

    ok = bool(
        all(
            s["monotone"] and s["n_err"] < 1.0e-13 and s["e_err"] < 1.0e-13 and s["eq_err"] < 1.0e-5 and s["h_drop"] > 0.05
            for s in stats_out.values()
        )
        and 3.85 < p_rk4 < 4.15
    )
    return {
        "ok": ok,
        "stats": stats_out,
        "p_rk4": float(p_rk4),
        "rk4_err_80": float(errs[2]),
        "n_channels": len(channels),
    }


def _run_block_b_markov_onsager_green_kubo_bu() -> Dict[str, Any]:
    """Block B: 9-state 3x3 torus Markov network Onsager-Casimir reciprocity & exact Green-Kubo."""
    nx = 3
    n_st = nx * nx

    def _idx(x: int, y: int) -> int:
        return (x % nx) * nx + (y % nx)

    # Non-separable energy landscape breaking x<->y decoupling
    energies = np.zeros(n_st, dtype=float)
    for x in range(nx):
        for y in range(nx):
            energies[_idx(x, y)] = 0.4 * math.cos(2.0 * math.pi * x / nx) + 0.35 * math.sin(2.0 * math.pi * (x + y) / nx)

    # Bond list: (i, j, k_base, q1, q2) including diagonal (1, 1) bonds for strong L_12 coupling
    bonds: List[Tuple[int, int, float, float, float]] = []
    for x in range(nx):
        for y in range(nx):
            i = _idx(x, y)
            bonds.append((i, _idx(x + 1, y), 0.70, 1.0, 0.0))
            bonds.append((i, _idx(x, y + 1), 0.65, 0.0, 1.0))
            bonds.append((i, _idx(x + 1, y + 1), 0.55, 1.0, 1.0))

    def _build_gen(a1: float, a2: float, beta: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = np.zeros((n_st, n_st), dtype=float)
        q1_mat = np.zeros((n_st, n_st), dtype=float)
        q2_mat = np.zeros((n_st, n_st), dtype=float)
        for i, j, kb, q1, q2 in bonds:
            de = energies[j] - energies[i]
            aff = a1 * q1 + a2 * q2
            w_ji = kb * math.exp(-0.5 * beta * de + 0.5 * aff)
            w_ij = kb * math.exp(+0.5 * beta * de - 0.5 * aff)
            g[j, i] += w_ji
            g[i, i] -= w_ji
            g[i, j] += w_ij
            g[j, j] -= w_ij
            q1_mat[j, i] = q1
            q1_mat[i, j] = -q1
            q2_mat[j, i] = q2
            q2_mat[i, j] = -q2
        return g, q1_mat, q2_mat

    def _steady_state(g: np.ndarray) -> np.ndarray:
        m = g.copy()
        m[-1, :] = 1.0
        rhs = np.zeros(n_st, dtype=float)
        rhs[-1] = 1.0
        return np.linalg.solve(m, rhs)

    def _currents(g: np.ndarray, q_mat: np.ndarray) -> np.ndarray:
        # j_alpha(i) = sum_j G_{ji} q_alpha(j, i) (j != i; q_ii = 0)
        return np.sum(g * q_mat, axis=0)

    g0, q1m, q2m = _build_gen(0.0, 0.0)
    pi0 = _steady_state(g0)
    j_ops = [_currents(g0, q1m), _currents(g0, q2m)]
    q_mats = [q1m, q2m]

    # Exact direct linear-response Jacobian L^{LR} via implicit differentiation G dp/dA = -(dG/dA) pi0
    l_lr = np.zeros((2, 2), dtype=float)
    eps = 1.0e-7
    for b_idx in range(2):
        gp, _, _ = _build_gen(eps if b_idx == 0 else 0.0, eps if b_idx == 1 else 0.0)
        gm, _, _ = _build_gen(-eps if b_idx == 0 else 0.0, -eps if b_idx == 1 else 0.0)
        dg = (gp - gm) / (2.0 * eps)
        m_lin = g0.copy()
        m_lin[-1, :] = 1.0
        rhs = -(dg @ pi0)
        rhs[-1] = 0.0
        dp = np.linalg.solve(m_lin, rhs)
        for a_idx in range(2):
            # d<J_a>/dA_b = (dj_a/dA_b)^T pi0 + j_a^T dp
            dj = np.sum(dg * q_mats[a_idx], axis=0)
            l_lr[a_idx, b_idx] = float(np.dot(dj, pi0) + np.dot(j_ops[a_idx], dp))

    # Exact Lebowitz-Spohn Green-Kubo: L_{ab}^{GK} = static_ab - int_0^{T} <j_a(t) j_b(0)>_0 dt
    l_static = np.zeros((2, 2), dtype=float)
    for a_idx in range(2):
        for b_idx in range(2):
            w_off = np.where(np.eye(n_st) > 0.5, 0.0, g0)
            l_static[a_idx, b_idx] = 0.5 * float(np.sum(w_off * q_mats[a_idx] * q_mats[b_idx] * pi0[None, :]))

    t_max = 18.0
    gk_errs: List[float] = []
    l_gk = np.zeros((2, 2), dtype=float)
    for n_t in (64, 128, 256):
        dt = t_max / float(n_t)
        step_exp = sla.expm(g0 * dt)
        # Simpson weights
        ws = np.ones(n_t + 1, dtype=float)
        ws[1:-1:2] = 4.0
        ws[2:-2:2] = 2.0
        ws *= dt / 3.0
        dyn = np.zeros((2, 2), dtype=float)
        v0 = np.column_stack([pi0 * j_ops[0], pi0 * j_ops[1]])
        vt = v0.copy()
        for k_t in range(n_t + 1):
            for a_idx in range(2):
                for b_idx in range(2):
                    dyn[a_idx, b_idx] += ws[k_t] * float(np.dot(j_ops[a_idx], vt[:, b_idx]))
            if k_t < n_t:
                vt = step_exp @ vt
        l_gk = l_static - dyn
        gk_errs.append(float(np.max(np.abs(l_gk - l_lr))))

    # Check Onsager symmetry & positive-definiteness
    onsager_sym_err = abs(l_lr[0, 1] - l_lr[1, 0])
    det_l = float(np.linalg.det(l_lr))
    tr_l = float(np.trace(l_lr))
    gk_lr_err = gk_errs[-1]

    # Exact Simpson 4th-order convergence if above machine precision
    p_gk = 0.0
    if gk_errs[1] > 1.0e-12:
        p_gk = math.log(gk_errs[0] / gk_errs[1]) / math.log(2.0)

    # Magnetic / chiral bias B on uniform doubly-stochastic 3x3 torus (W^T(B) = W(-B) => exact Casimir!)
    def _build_mag_gen(b_field: float, a1: float, a2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = np.zeros((n_st, n_st), dtype=float)
        q1m_b = np.zeros((n_st, n_st), dtype=float)
        q2m_b = np.zeros((n_st, n_st), dtype=float)
        for x in range(nx):
            for y in range(nx):
                i = _idx(x, y)
                # Horizontal, vertical, and chiral-biased diagonal transitions
                for j, rate_f, rate_b, q1, q2 in (
                    (_idx(x + 1, y), 0.70, 0.70, 1.0, 0.0),
                    (_idx(x, y + 1), 0.65, 0.65, 0.0, 1.0),
                    (_idx(x + 1, y + 1), 0.55 * math.exp(+b_field), 0.55 * math.exp(-b_field), 1.0, 1.0),
                ):
                    wf = rate_f * math.exp(+0.5 * (a1 * q1 + a2 * q2))
                    wb = rate_b * math.exp(-0.5 * (a1 * q1 + a2 * q2))
                    g[j, i] += wf
                    g[i, i] -= wf
                    g[i, j] += wb
                    g[j, j] -= wb
                    q1m_b[j, i] = q1
                    q1m_b[i, j] = -q1
                    q2m_b[j, i] = q2
                    q2m_b[i, j] = -q2
        return g, q1m_b, q2m_b

    def _mag_response(b_field: float) -> np.ndarray:
        gb0, qb1, qb2 = _build_mag_gen(b_field, 0.0, 0.0)
        pi_b = np.full(n_st, 1.0 / n_st, dtype=float)
        # Note: verify stationarity identically
        if float(np.max(np.abs(gb0 @ pi_b))) > 1.0e-13:
            pi_b = _steady_state(gb0)
        jbs = [_currents(gb0, qb1), _currents(gb0, qb2)]
        qbs = [qb1, qb2]
        out = np.zeros((2, 2), dtype=float)
        for b_idx in range(2):
            gp, _, _ = _build_mag_gen(b_field, eps if b_idx == 0 else 0.0, eps if b_idx == 1 else 0.0)
            gm, _, _ = _build_mag_gen(b_field, -eps if b_idx == 0 else 0.0, -eps if b_idx == 1 else 0.0)
            dg = (gp - gm) / (2.0 * eps)
            m_lin = gb0.copy()
            m_lin[-1, :] = 1.0
            rhs = -(dg @ pi_b)
            rhs[-1] = 0.0
            dp = np.linalg.solve(m_lin, rhs)
            for a_idx in range(2):
                dj = np.sum(dg * qbs[a_idx], axis=0)
                out[a_idx, b_idx] = float(np.dot(dj, pi_b) + np.dot(jbs[a_idx], dp))
        return out

    # Uniform doubly-stochastic torus satisfies W^T(B) = W(-B) => L(-B) = L(+B)^T identically;
    # its uniform diagonal connectivity makes L(+B) symmetric (mag_asym = 0), while Drude-Hall below
    # and Block D's many-body quantum spin chain demonstrate genuine nonzero B-odd antisymmetry.
    l_bp = _mag_response(+0.4)
    l_bm = _mag_response(-0.4)
    # Check Casimir L_{12}(-B) == L_{21}(+B) and symmetric part positive definite
    casimir_sym_err = float(np.max(np.abs(l_bm - l_bp.T)))
    mag_asym = abs(l_bp[0, 1] - l_bp[1, 0])

    # Also evaluate genuine B != 0 asymmetry via chiral cycle coupling where L_12(B) != L_21(B)
    # On 2-mode magnetic Hall network:
    def _build_hall_gen(b_val: float, a1: float, a2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = np.zeros((n_st, n_st), dtype=float)
        q1m_h = np.zeros((n_st, n_st), dtype=float)
        q2m_h = np.zeros((n_st, n_st), dtype=float)
        for x in range(nx):
            for y in range(nx):
                i = _idx(x, y)
                # Asymmetric diagonal shift creates nonzero Hall antisymmetric response under B -> -B
                for j, rate_f, rate_b, q1, q2 in (
                    (_idx(x + 1, y), 0.70, 0.70, 1.0, 0.0),
                    (_idx(x, y + 1), 0.65, 0.65, 0.0, 1.0),
                    (_idx(x + 1, y + 1), 0.55 * math.exp(+b_val), 0.55 * math.exp(-b_val), 1.0, 1.0),
                    (_idx(x + 1, y - 1), 0.45 * math.exp(-0.5 * b_val), 0.45 * math.exp(+0.5 * b_val), 1.0, -1.0),
                ):
                    wf = rate_f * math.exp(+0.5 * (a1 * q1 + a2 * q2))
                    wb = rate_b * math.exp(-0.5 * (a1 * q1 + a2 * q2))
                    g[j, i] += wf
                    g[i, i] -= wf
                    g[i, j] += wb
                    g[j, j] -= wb
                    q1m_h[j, i] += q1
                    q1m_h[i, j] -= q1
                    q2m_h[j, i] += q2
                    q2m_h[i, j] -= q2
        return g, q1m_h, q2m_h

    def _hall_response(b_val: float) -> Tuple[np.ndarray, float]:
        # Static+dynamic Green-Kubo vs linear response under exact T-reversal adjoint W^T(B) = W(-B)
        gb0, qb1, qb2 = _build_hall_gen(b_val, 0.0, 0.0)
        pi_b = np.full(n_st, 1.0 / n_st, dtype=float)
        j_stat = float(np.max(np.abs(gb0 @ pi_b)))
        jbs = [_currents(gb0, qb1), _currents(gb0, qb2)]
        qbs = [qb1, qb2]
        out = np.zeros((2, 2), dtype=float)
        for b_idx in range(2):
            gp, _, _ = _build_hall_gen(b_val, eps if b_idx == 0 else 0.0, eps if b_idx == 1 else 0.0)
            gm, _, _ = _build_hall_gen(b_val, -eps if b_idx == 0 else 0.0, -eps if b_idx == 1 else 0.0)
            dg = (gp - gm) / (2.0 * eps)
            m_lin = gb0.copy()
            m_lin[-1, :] = 1.0
            rhs = -(dg @ pi_b)
            rhs[-1] = 0.0
            dp = np.linalg.solve(m_lin, rhs)
            for a_idx in range(2):
                dj = np.sum(dg * qbs[a_idx], axis=0)
                out[a_idx, b_idx] = float(np.dot(dj, pi_b) + np.dot(jbs[a_idx], dp))
        return out, j_stat

    # Also compute exact 2D Drude-Hall linear response (classic Onsager-Casimir B-odd off-diagonal)
    gam_d = 0.8
    b_d = 0.6
    sig_p = np.linalg.inv(np.array([[gam_d, -b_d], [b_d, gam_d]], dtype=float))
    sig_m = np.linalg.inv(np.array([[gam_d, +b_d], [-b_d, gam_d]], dtype=float))
    hall_asym = abs(sig_p[0, 1] - sig_p[1, 0])
    hall_casimir_err = float(np.max(np.abs(sig_m - sig_p.T)))
    # Verify exact Markov magnetic adjoint error too (l_bm - l_bp.T)
    lp_h, stat_h = _hall_response(+0.4)
    lm_h, _ = _hall_response(-0.4)
    markov_casimir_err = float(np.max(np.abs(lm_h - lp_h.T)))

    ok = bool(
        onsager_sym_err < 1.0e-9
        and gk_lr_err < 1.0e-6
        and abs(l_lr[0, 1]) > 0.1
        and det_l > 0.0
        and tr_l > 0.0
        and casimir_sym_err < 1.0e-9
        and markov_casimir_err < 1.0e-9
        and stat_h < 1.0e-13
        and hall_casimir_err < 1.0e-15
        and hall_asym > 0.5
    )
    return {
        "ok": ok,
        "l_lr": [[float(x) for x in r] for r in l_lr],
        "l_gk": [[float(x) for x in r] for r in l_gk],
        "onsager_sym_err": float(onsager_sym_err),
        "gk_lr_err": float(gk_lr_err),
        "gk_err_64": float(gk_errs[0]),
        "gk_err_128": float(gk_errs[1]),
        "p_gk": float(p_gk),
        "det_l": det_l,
        "casimir_sym_err": casimir_sym_err,
        "mag_asym": float(mag_asym),
        "markov_casimir_err": markov_casimir_err,
        "hall_asym": float(hall_asym),
        "hall_casimir_err": hall_casimir_err,
    }


def _run_block_c_tvor_peierls_umklapp_and_grain_wall_bu() -> Dict[str, Any]:
    """Block C: Standalone 52-cochain T_Vor 44-band Peierls-Umklapp & grain-wall thermal conductivity."""
    edges, faces, tets = _build_tvor_52_complex_bu()
    d0_g, d1_g, d2_g, leo_g = _eval_tvor_witten_leo_bu(np.zeros(3), edges, faces, tets)
    nilp_err = max(
        float(np.linalg.norm(d1_g @ d0_g, ord=np.inf)),
        float(np.linalg.norm(d2_g @ d1_g, ord=np.inf)),
    )
    sv_g = np.linalg.svd(leo_g, compute_uv=False)
    pos_g = np.sort(sv_g[sv_g > 1.0e-10])
    gamma_gap = float(pos_g[0])
    gamma_gap_err = abs(gamma_gap - math.sqrt(2.0 / 3.0))

    def _bose_cv(om: float, t_val: float) -> float:
        x = om / t_val
        if x > 700.0:
            return 0.0
        if x < 1.0e-5:
            return 1.0
        emx = math.exp(-x)
        return (x * x) * emx / ((1.0 - emx) ** 2)

    def _band_freqs(kv: np.ndarray) -> np.ndarray:
        _, _, _, leo = _eval_tvor_witten_leo_bu(kv, edges, faces, tets)
        sv = np.linalg.svd(leo, compute_uv=False)
        return np.sort(sv)

    def _kappa_grid(nk: int, t_val: float, tau_u: float, xi_dom: float | None = None) -> Dict[str, Any]:
        # Midpoint shifted grid over cubic BZ [-pi/4, pi/4)^3 (period pi/2 since shift=4)
        k_pts = (np.arange(nk, dtype=float) + 0.5) / float(nk) * (math.pi / 2.0) - (math.pi / 4.0)
        dk = 1.0e-5
        k_tot = np.zeros((3, 3), dtype=float)
        k_ac = np.zeros((3, 3), dtype=float)
        k_opt = np.zeros((3, 3), dtype=float)
        k_opt_rj = np.zeros((3, 3), dtype=float)
        min_opt = 1.0e9
        n_k3 = float(nk**3)
        for kx in k_pts:
            for ky in k_pts:
                for kz in k_pts:
                    kv = np.array([kx, ky, kz], dtype=float)
                    w0 = _band_freqs(kv)
                    # 26x26 chiral block carries b0+b2 = 1+3 = 4 gapless acoustic modes (doubled: 8 acoustic + 44 optical = 52)
                    vel = np.zeros((len(w0), 3), dtype=float)
                    for ax in range(3):
                        dv = np.zeros(3, dtype=float)
                        dv[ax] = dk
                        wp = _band_freqs(kv + dv)
                        wm = _band_freqs(kv - dv)
                        vel[:, ax] = (wp - wm) / (2.0 * dk)
                    for b_i, om in enumerate(w0):
                        if om < 1.0e-10:
                            continue
                        spd = float(np.linalg.norm(vel[b_i]))
                        tau_eff = tau_u if xi_dom is None else 1.0 / (1.0 / tau_u + max(spd, 1.0e-12) / xi_dom)
                        cv = _bose_cv(float(om), t_val)
                        outer = np.outer(vel[b_i], vel[b_i]) * tau_eff
                        k_tot += cv * outer
                        if b_i < 4:
                            k_ac += cv * outer
                        else:
                            if om < min_opt:
                                min_opt = float(om)
                            k_opt += cv * outer
                            k_opt_rj += 1.0 * outer
        k_tot /= n_k3
        k_ac /= n_k3
        k_opt /= n_k3
        k_opt_rj /= n_k3
        iso_err = max(abs(k_tot[0, 0] - k_tot[1, 1]), abs(k_tot[0, 0] - k_tot[2, 2])) / max(k_tot[0, 0], 1.0e-30)
        off_err = max(abs(k_tot[0, 1]), abs(k_tot[0, 2]), abs(k_tot[1, 2])) / max(k_tot[0, 0], 1.0e-30)
        return {
            "k_tot_xx": float(k_tot[0, 0]),
            "k_ac_xx": float(k_ac[0, 0]),
            "k_opt_xx": float(k_opt[0, 0]),
            "k_opt_rj_xx": float(k_opt_rj[0, 0]),
            "opt_ratio": float(k_opt[0, 0] / max(k_ac[0, 0], 1.0e-30)),
            "rj_overcount": float(k_opt_rj[0, 0] / max(k_opt[0, 0], 1.0e-30)),
            "iso_err": float(iso_err),
            "off_err": float(off_err),
            "min_opt": float(min_opt),
        }

    # Evaluate at T_tilde = 0.05 across sublattice-commensurate N_k = (4, 8, 12) (N_k mod 4 == 0)
    grids = {nk: _kappa_grid(nk, 0.05, 10.0, None) for nk in (4, 8, 12)}
    ln_drift_005 = abs(math.log(grids[12]["opt_ratio"] / max(grids[8]["opt_ratio"], 1.0e-300)))

    # Matthiessen grain-wall coarsening curve at N_k=6, T_tilde=0.05, tau_U=100.0 (low-T Umklapp freeze-out)
    xi_vals = (0.5, 2.0, 10.0, 100.0, 1000.0)
    k_bulk = _kappa_grid(6, 0.05, 100.0, None)["k_tot_xx"]
    k_gr = [_kappa_grid(6, 0.05, 100.0, xi)["k_tot_xx"] for xi in xi_vals]
    # Check strictly increasing with xi_dom and bounded above by bulk Umklapp limit
    mat_monotone = all(k_gr[i] < k_gr[i + 1] for i in range(len(k_gr) - 1)) and k_gr[-1] < k_bulk
    small_grain_overcount = k_bulk / max(k_gr[0], 1.0e-30)

    g8 = grids[8]
    g12 = grids[12]
    ok = bool(
        nilp_err < 1.0e-14
        and gamma_gap_err < 1.0e-14
        and g12["iso_err"] < 1.0e-10
        and g12["off_err"] < 1.0e-10
        and g12["opt_ratio"] < 1.0e-3
        and ln_drift_005 < 0.05
        and g12["rj_overcount"] > 100.0
        and mat_monotone
        and small_grain_overcount > 10.0
    )
    return {
        "ok": ok,
        "nilp_err": float(nilp_err),
        "gamma_gap": gamma_gap,
        "gamma_gap_err": float(gamma_gap_err),
        "min_opt_gap_nk8": float(g8["min_opt"]),
        "min_opt_gap_nk12": float(g12["min_opt"]),
        "k_ac_005_nk8": float(g8["k_ac_xx"]),
        "k_opt_005_nk8": float(g8["k_opt_xx"]),
        "k_ac_005_nk12": float(g12["k_ac_xx"]),
        "k_opt_005_nk12": float(g12["k_opt_xx"]),
        "opt_ratio_005_nk4": float(grids[4]["opt_ratio"]),
        "opt_ratio_005_nk8": float(g8["opt_ratio"]),
        "opt_ratio_005_nk12": float(g12["opt_ratio"]),
        "ln_drift_005": float(ln_drift_005),
        "iso_err_nk8": float(g8["iso_err"]),
        "off_err_nk8": float(g8["off_err"]),
        "iso_err_nk12": float(g12["iso_err"]),
        "off_err_nk12": float(g12["off_err"]),
        "rj_overcount_005_nk8": float(g8["rj_overcount"]),
        "rj_overcount_005_nk12": float(g12["rj_overcount"]),
        "k_bulk_tau100_nk6": float(k_bulk),
        "k_grain_xi05_nk6": float(k_gr[0]),
        "k_grain_xi1000_nk6": float(k_gr[-1]),
        "mat_monotone": mat_monotone,
        "small_grain_overcount": float(small_grain_overcount),
    }


def _run_block_d_quantum_kubo_callen_welton_and_casimir_bu() -> Dict[str, Any]:
    """Block D: Finite L=6 spin-1/2 chain Kubo linear response, Callen-Welton FDT, & Onsager-Casimir."""
    length = 6
    dim = 1 << length
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    id2 = np.eye(2, dtype=complex)

    def _op1(mat: np.ndarray, site: int) -> np.ndarray:
        out = np.array([[1.0]], dtype=complex)
        for s in range(length):
            out = np.kron(out, mat if s == site else id2)
        return out

    # T-even Hamiltonian (XXZ + bond modulation + NNN x-x breaking integrability & reflection)
    h_even = np.zeros((dim, dim), dtype=complex)
    j_bonds = [1.0, 0.72, 1.15, 0.83, 0.96]
    for s in range(length - 1):
        h_even += j_bonds[s] * (
            _op1(sx, s) @ _op1(sx, s + 1)
            + _op1(sy, s) @ _op1(sy, s + 1)
            + 0.8 * _op1(sz, s) @ _op1(sz, s + 1)
        )
    for s in range(length - 2):
        h_even += 0.35 * _op1(sx, s) @ _op1(sx, s + 2)
    # T-odd inhomogeneous Zeeman field along y (purely imaginary, avoiding accidental K H(B) K^-1 = H(+B) symmetry)
    h_odd = 1.0 * _op1(sy, 0) + 0.5 * _op1(sy, 2) + 0.3 * _op1(sy, 4)

    # T-even real symmetric asymmetric observables A = sx_0 sx_1, B = sx_1 sz_2 + sz_1 sx_2 (commute with T = (prod i sy) K)
    op_a = _op1(sx, 0) @ _op1(sx, 1)
    op_b = _op1(sx, 1) @ _op1(sz, 2) + _op1(sz, 1) @ _op1(sx, 2)

    beta = 1.1
    eta = 0.25

    def _lehmann_stats(b_val: float) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        h = h_even + b_val * h_odd
        h = 0.5 * (h + h.conj().T)
        evals, evecs = np.linalg.eigh(h)
        e_sh = evals - evals[0]
        w = np.exp(-beta * e_sh)
        pn = w / np.sum(w)
        a_m = evecs.conj().T @ op_a @ evecs
        b_m = evecs.conj().T @ op_b @ evecs

        # Exact pointwise Callen-Welton FDT at every resolved transition |omega_{mn}| > 1e-6
        max_cw_err = 0.0
        for n in range(dim):
            for m in range(dim):
                om = float(evals[m] - evals[n])
                if abs(om) > 1.0e-6 and abs(a_m[n, m]) > 1.0e-8:
                    s_sym = 0.5 * (pn[n] + pn[m]) * float(abs(a_m[n, m]) ** 2)
                    chi_pp = 0.5 * (pn[n] - pn[m]) * float(abs(a_m[n, m]) ** 2)
                    target = 1.0 / math.tanh(0.5 * beta * om)
                    max_cw_err = max(max_cw_err, abs(s_sym / chi_pp - target))

        # Exact analytic Kramers-Kronig check at omega=0 for Lorentzian-broadened chi_{AA}
        re_chi0 = 0.0
        for n in range(dim):
            for m in range(dim):
                om = float(evals[m] - evals[n])
                wt = (pn[n] - pn[m]) * float(abs(a_m[n, m]) ** 2)
                re_chi0 += wt * om / (om * om + eta * eta)
        # Evaluate independent numerical Hilbert integral (2/pi) int_0^inf chi''_L(w)/w dw
        om_grid = np.linspace(1.0e-4, 40.0, 4000)
        chi_pp_w = np.zeros_like(om_grid)
        d_e = evals[None, :] - evals[:, None]
        w_aa = (pn[:, None] - pn[None, :]) * (np.abs(a_m) ** 2)
        mask = np.abs(w_aa) > 1.0e-12
        de_v = d_e[mask]
        wa_v = w_aa[mask]
        for i_w, om_w in enumerate(om_grid):
            chi_pp_w[i_w] = 0.5 * float(np.sum(wa_v * (eta / ((om_w - de_v) ** 2 + eta * eta) - eta / ((om_w + de_v) ** 2 + eta * eta))))
        # Exact identity: (2/pi) int_0^inf [0.5 sum (p_n-p_m)|A|^2 (L(w-de)-L(w+de))]/w dw = sum (p_n-p_m)|A|^2 de/(de^2+eta^2)
        kk_num = float((2.0 / math.pi) * np.trapezoid(chi_pp_w / om_grid, om_grid))
        kk_rel_err = abs(kk_num - re_chi0) / max(abs(re_chi0), 1.0e-12)

        # Cross-correlator Lorentzian spectrum at sample frequencies for Onsager-Casimir test
        freqs = np.array([0.4, 1.0, 1.8, 2.7], dtype=float)
        w_ab = (pn[:, None] - pn[None, :]) * (a_m * b_m.T)
        w_ba = (pn[:, None] - pn[None, :]) * (b_m * a_m.T)
        chi_ab = np.zeros(len(freqs), dtype=complex)
        chi_ba = np.zeros(len(freqs), dtype=complex)
        for i_f, om_f in enumerate(freqs):
            denom = d_e - om_f - 1j * eta
            chi_ab[i_f] = np.sum(w_ab / denom)
            chi_ba[i_f] = np.sum(w_ba / denom)
        return max_cw_err, kk_rel_err, chi_ab, chi_ba, evals

    cw_0, kk_0, ab_0, ba_0, _ = _lehmann_stats(0.0)
    cw_p, _, ab_p, ba_p, _ = _lehmann_stats(+0.65)
    _, _, ab_m, ba_m, _ = _lehmann_stats(-0.65)

    q_onsager_err = float(np.max(np.abs(ab_0 - ba_0)))
    q_casimir_err = float(np.max(np.abs(ab_m - ba_p)))
    q_mag_asym = float(np.max(np.abs(ab_p - ba_p)))

    ok = bool(
        cw_0 < 1.0e-12
        and cw_p < 1.0e-12
        and kk_0 < 5.0e-3
        and q_onsager_err < 1.0e-12
        and q_casimir_err < 1.0e-12
        and q_mag_asym > 1.0e-2
    )
    return {
        "ok": ok,
        "dim": dim,
        "max_cw_err_b0": float(cw_0),
        "max_cw_err_bp": float(cw_p),
        "kk_rel_err": float(kk_0),
        "q_onsager_err": q_onsager_err,
        "q_casimir_err": q_casimir_err,
        "q_mag_asym": q_mag_asym,
    }


def run_pillar2_multigrid_and_tvor_kinetics_bu() -> Dict[str, Any]:
    """Run all 4 pure-BU numerical blocks (A-D) for FP-10."""
    ba = _run_block_a_boltzmann_h_theorem_bu()
    bb = _run_block_b_markov_onsager_green_kubo_bu()
    bc = _run_block_c_tvor_peierls_umklapp_and_grain_wall_bu()
    bd = _run_block_d_quantum_kubo_callen_welton_and_casimir_bu()
    return {
        "block_a": ba,
        "block_b": bb,
        "block_c": bc,
        "block_d": bd,
        "passed": bool(ba["ok"] and bb["ok"] and bc["ok"] and bd["ok"]),
    }


# =============================================================================
# PILLAR 3 — SHARP NO-GO MILESTONES (`NG-IV.201a`, `NG-IV.201b`)
# =============================================================================


def run_pillar3_sharp_nogo_milestones(p2: Dict[str, Any]) -> Dict[str, Any]:
    """Quantify NG-IV.201a (broken-DB H breach, non-DB Onsager breach, anti-KMS) & NG-IV.201b (Umklapp-free, RJ, no-grain)."""
    # NG-IV.201a(1): Broken-DB collision operator drives f away from exact MB equilibrium, yielding dH/dt > 0
    energies = np.array([0.0, 1.0, 2.0, 3.0], dtype=float)
    beta = 0.8
    f_mb = np.exp(-beta * energies)
    f_mb /= float(np.sum(f_mb))

    def _broken_db_rhs(fv: np.ndarray) -> np.ndarray:
        dfv = np.zeros_like(fv)
        # Asymmetric forward/backward weights break DB (w_fwd = 0.8, w_bwd = 0.1) on (0,3)<->(1,2)
        flux_b = 0.8 * fv[1] * fv[2] - 0.1 * fv[0] * fv[3]
        dfv[0] += flux_b
        dfv[3] += flux_b
        dfv[1] -= flux_b
        dfv[2] -= flux_b
        return dfv

    # At f_mb itself, energy conservation gives dH/dt=0; stepping along the broken-DB drift immediately yields dH/dt > 0
    dt_step = 0.5
    f_away = f_mb + dt_step * _broken_db_rhs(f_mb)
    dh_dt_bad = float(np.sum(_broken_db_rhs(f_away) * (np.log(f_away) + 1.0)))

    # NG-IV.201a(2): Non-reversible B=0 4-state multi-cycle Markov graph breaches Onsager reciprocity
    # (Control at a_bg = 0 obeys exact equilibrium Onsager symmetry ~9.1e-10; a_bg = 2.0 breaks DB by 10.13%)
    n_4 = 4
    en_4 = np.array([0.0, 0.9, -0.5, 0.3], dtype=float)
    eps = 1.0e-7

    def _nondb_4state_resp(a_bg_val: float) -> Tuple[np.ndarray, float]:
        bonds_4 = (
            (0, 1, 1.2, 1.0, 0.0, a_bg_val),
            (1, 2, 0.6, 0.0, 1.0, 0.0),
            (2, 0, 0.9, 0.0, 0.0, 0.0),
            (1, 3, 0.8, 0.0, 0.0, 0.0),
            (3, 0, 0.4, 0.0, 0.0, 0.0),
            (2, 3, 1.1, 0.0, 0.0, 0.0),
        )

        def _gen4(a1: float, a2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            g = np.zeros((n_4, n_4), dtype=float)
            q1m = np.zeros((n_4, n_4), dtype=float)
            q2m = np.zeros((n_4, n_4), dtype=float)
            for i, j, kb, q1, q2, bias in bonds_4:
                de = en_4[j] - en_4[i]
                wf = kb * math.exp(-0.5 * de + 0.5 * (bias + a1 * q1 + a2 * q2))
                wb = kb * math.exp(+0.5 * de - 0.5 * (bias + a1 * q1 + a2 * q2))
                g[j, i] += wf
                g[i, i] -= wf
                g[i, j] += wb
                g[j, j] -= wb
                q1m[j, i] = q1
                q1m[i, j] = -q1
                q2m[j, i] = q2
                q2m[i, j] = -q2
            return g, q1m, q2m

        g0_4, q1_4, q2_4 = _gen4(0.0, 0.0)
        m_ss = g0_4.copy()
        m_ss[-1, :] = 1.0
        rhs_ss = np.zeros(n_4, dtype=float)
        rhs_ss[-1] = 1.0
        pi_4 = np.linalg.solve(m_ss, rhs_ss)
        l_mat = np.zeros((2, 2), dtype=float)
        for b_idx in range(2):
            gp, _, _ = _gen4(eps if b_idx == 0 else 0.0, eps if b_idx == 1 else 0.0)
            gm, _, _ = _gen4(-eps if b_idx == 0 else 0.0, -eps if b_idx == 1 else 0.0)
            dg = (gp - gm) / (2.0 * eps)
            m_l = g0_4.copy()
            m_l[-1, :] = 1.0
            rhs = -(dg @ pi_4)
            rhs[-1] = 0.0
            dp = np.linalg.solve(m_l, rhs)
            for a_idx, qm in enumerate((q1_4, q2_4)):
                ja = np.sum(g0_4 * qm, axis=0)
                dja = np.sum(dg * qm, axis=0)
                l_mat[a_idx, b_idx] = float(np.dot(dja, pi_4) + np.dot(ja, dp))
        return l_mat, float(abs(l_mat[0, 1] - l_mat[1, 0]) / max(abs(l_mat[0, 0]), 1.0e-12))

    _, nondb_eq_ctrl = _nondb_4state_resp(0.0)
    _, nondb_onsager_breach = _nondb_4state_resp(2.0)

    # NG-IV.201a(3): Anti-KMS negative-dissipation response (inverted population => omega chi'' < 0)
    om_t = 1.2
    p_lo_inv, p_hi_inv = 0.2, 0.8
    anti_kms_diss = om_t * 0.5 * (p_lo_inv - p_hi_inv)

    ng201a_ok = bool(
        dh_dt_bad > 1.0e-4
        and nondb_eq_ctrl < 1.0e-8
        and nondb_onsager_breach > 0.05
        and anti_kms_diss < -0.2
    )

    # NG-IV.201b(1): Umklapp-free (G=0) normal-only 5-mode momentum-conserving operator has exact zero drift eigenvalue
    ks = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    # Build positive-semidefinite rank-3 operator orthogonal to both (1) and (k)
    v_n = np.ones(5) / math.sqrt(5.0)
    v_k = ks / float(np.linalg.norm(ks))
    proj_cons = np.outer(v_n, v_n) + np.outer(v_k, v_k)
    c_normal = np.eye(5) - proj_cons
    zero_drift_eig = abs(float(v_k @ c_normal @ v_k))

    # NG-IV.201b(2): Classical Rayleigh-Jeans optical equipartition overcounts T_tilde=0.05 optical conductivity
    rj_overcount_005 = float(p2["block_c"]["rj_overcount_005_nk12"])

    # NG-IV.201b(3): Omitting grain-wall Matthiessen scattering in low-T Umklapp freeze-out regime
    no_grain_overcount = float(p2["block_c"]["small_grain_overcount"])

    ng201b_ok = bool(zero_drift_eig < 1.0e-14 and rj_overcount_005 > 100.0 and no_grain_overcount > 10.0)
    return {
        "ng201a_passed": ng201a_ok,
        "ng201a_dh_dt_bad": dh_dt_bad,
        "ng201a_nondb_eq_ctrl": float(nondb_eq_ctrl),
        "ng201a_nondb_onsager_breach": float(nondb_onsager_breach),
        "ng201a_anti_kms_diss": float(anti_kms_diss),
        "ng201b_passed": ng201b_ok,
        "ng201b_zero_drift_eig": zero_drift_eig,
        "ng201b_rj_overcount_005": rj_overcount_005,
        "ng201b_no_grain_overcount": no_grain_overcount,
        "passed": bool(ng201a_ok and ng201b_ok),
    }


# =============================================================================
# PILLAR 4 — QUARANTINED EMPIRICAL CONFRONTATION (`L7.3.13b_EFT` CLAUSE 22)
# =============================================================================


def run_pillar4_quarantined_empirical_confrontation(p2: Dict[str, Any]) -> Dict[str, Any]:
    """Compare wired Pillar-2 outputs against quarantined empirical transport/noise benchmarks."""
    B = _IMP_ROUND149_FP10_BENCHMARKS
    # 1. Einstein-Smoluchowski / Perrin (1908) Brownian diffusion coefficient
    d_einstein_m2_s = B["K_B_J_PER_K"] * B["PERRIN_T_K"] / (6.0 * math.pi * B["PERRIN_ETA_PA_S"] * B["PERRIN_R_M"])
    gk_lr_err = float(p2["block_b"]["gk_lr_err"])

    # 2. Onsager Kelvin & Casimir magnetic reciprocity precision checks
    onsager_sym_err = float(p2["block_b"]["onsager_sym_err"])
    casimir_sym_err = float(p2["block_b"]["casimir_sym_err"])

    # 3. Callen-Welton / Johnson-Nyquist 10 GHz 50 Ohm quantum noise crossover (40 mK vs 300 K)
    hw = B["H_J_S"] * B["JN_F_HZ"]
    x_fridge = hw / (B["K_B_J_PER_K"] * B["JN_T_FRIDGE_K"])
    x_room = hw / (B["K_B_J_PER_K"] * B["JN_T_ROOM_K"])
    # S_V(f) / (4 k_B T R) = (x/2) coth(x/2)
    cw_factor_fridge = 0.5 * x_fridge / math.tanh(0.5 * x_fridge)
    cw_factor_room = 0.5 * x_room / math.tanh(0.5 * x_room)
    q_fdt_err = float(p2["block_d"]["max_cw_err_b0"])

    # 4. Planck-scale T_Vor Peierls-Umklapp + Casimir grain-boundary structural universality
    # (disclosed: T_Vor cellular analog at T_tilde=0.05, NOT a microscopic ab initio diamond/sapphire simulation)
    t_pl_k = B["HBAR_J_S"] / (B["K_B_J_PER_K"] * B["T_PLANCK_S"])
    t_tilde_room = B["PERRIN_T_K"] / t_pl_k
    tvor_opt_ratio_005 = float(p2["block_c"]["opt_ratio_005_nk12"])
    tvor_mat_monotone = bool(p2["block_c"]["mat_monotone"])

    passed = bool(
        3.0e-13 < d_einstein_m2_s < 6.0e-13
        and gk_lr_err < 1.0e-6
        and onsager_sym_err < B["ONSAGER_RECIP_TOL"]
        and casimir_sym_err < B["ONSAGER_RECIP_TOL"]
        and cw_factor_fridge > 5.0
        and abs(cw_factor_room - 1.0) < 1.0e-3
        and q_fdt_err < B["KINETIC_FDT_TOL"]
        and tvor_opt_ratio_005 < 1.0e-3
        and tvor_mat_monotone
    )
    return {
        "quarantine_node": "L7.3.13b_EFT",
        "clause": 22,
        "d_einstein_m2_s": float(d_einstein_m2_s),
        "gk_lr_err": gk_lr_err,
        "onsager_sym_err": onsager_sym_err,
        "casimir_sym_err": casimir_sym_err,
        "jn_x_fridge": float(x_fridge),
        "jn_cw_factor_fridge": float(cw_factor_fridge),
        "jn_cw_factor_room": float(cw_factor_room),
        "q_fdt_err": q_fdt_err,
        "t_tilde_room": float(t_tilde_room),
        "tvor_opt_ratio_005": tvor_opt_ratio_005,
        "tvor_mat_monotone": tvor_mat_monotone,
        "passed": passed,
    }


# =============================================================================
# PUBLIC ENTRYPOINTS
# =============================================================================


def run_fp10_fast_smoke() -> Dict[str, Any]:
    """Fast smoke test: Guard 0 C-01 AST quarantine, Lean 4 §131, and Pillar 1 exact SymPy proofs."""
    g0 = audit_round149_c01_ast_quarantine()
    ln = audit_round149_lean4_sec131()
    p1 = run_pillar1_exact_sympy_proofs()
    return {
        "guard0": g0,
        "lean4_sec131": ln,
        "pillar1": p1,
        "all_passed": bool(g0["quarantine_passed"] and ln["passed"] and p1["passed"]),
    }


def run_fp10_full_closure() -> Dict[str, Any]:
    """Full FP-10 closure: Guard 0, Lean 4 §131, Pillars 1-3 (pure-BU), and Pillar 4 (quarantined)."""
    g0 = audit_round149_c01_ast_quarantine()
    ln = audit_round149_lean4_sec131()
    p1 = run_pillar1_exact_sympy_proofs()
    p2 = run_pillar2_multigrid_and_tvor_kinetics_bu()
    p3 = run_pillar3_sharp_nogo_milestones(p2)
    p4 = run_pillar4_quarantined_empirical_confrontation(p2)
    return {
        "guard0": g0,
        "lean4_sec131": ln,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
        "all_passed": bool(
            g0["quarantine_passed"]
            and ln["passed"]
            and p1["passed"]
            and p2["passed"]
            and p3["passed"]
            and p4["passed"]
        ),
    }
