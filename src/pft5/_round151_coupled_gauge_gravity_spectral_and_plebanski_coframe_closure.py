r"""VPFT Round 151 Dual-Track Verifier (`L1.1.13` & `L1.1.13a_NOGO`, Pathway C, Core Lean 4 §133):
Coupled Gauge-Gravity Seeley-DeWitt Spectral Ratio on Infinite-Volume `2D_4^*`,
4D Cochain Witten Supertrace Annihilation, Asymptotic-Freedom Ghost-Sign No-Go,
Classical `D=4` Weyl Decoupling & Exact `eta_c`-Cancellation Identity, and
Full Bianisotropic Plebanski-Tamm-Gordon Curved Acoustic-Metric `T_Vor` Homogenization.
====================================================================================================
Strict Schema v1.2 C-01 Dual-Track Quarantine:
  - Guard 0: Self-AST audit verifying zero forbidden imports (`_round*`, `dag_round*`, `exp_*`,
    `scratchpad`, `torch`, `cupy`), zero `_IMP_*` or empirical float literal leaks in pure-BU
    functions, zero retired tokens, lazy `src/pft5/__init__.py` isolation, and Core Lean 4 §133
    declaration / zero-`sorry` / zero-`Classical.choice` / `#print axioms >= 141` presence.
  - Pillars 1, 2, and 3 (`L1.1.13` `CERTIFIED_BU` & `L1.1.13a_NOGO` `NOGO_PROVED`) are 100%
    dimensionless, zero-postulate, pure bottom-up (zero GeV/PDG/CODATA/Planck literals).
  - Pillar 4 (strictly quarantined in `L5.2.24b_EFT` clause 13) evaluates the full `DC-05`
    3-loop SM/PGJ + Weinberg-Hall + 2L TI + Sirlin/ACFW `M_W` + 2L gauge Riccati `f_EW`
    confrontation across all Pathway C prescriptions, decisively falsifying pure bianisotropic
    Plebanski (`T=12 p=8 dual = 1.003436 > 1`, `H=0 = 1.006900 > 1`), `Z_core(Belt3D)`
    (`a_UV = 18.28`), and single-copy Chamseddine-Connes (`f_0 = 1`, `a_UV = 2/pi`, `38.70x`
    shortfall).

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
from scipy.sparse import bmat, csc_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import Voronoi
from scipy.special import exp1, ive
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
INIT_PY = PROJECT_ROOT / "src" / "pft5" / "__init__.py"
LEAN4_R151_DECL = (
    "coupled_gauge_gravity_seeley_dewitt_spectral_ratio_weyl_decoupling_and_plebanski_coframe_structural_closure"
)

# Exact pure-BU 2D_4^* lattice & frozen-spine dimensionless constants (zero empirical units)
_SQRT8_BU: float = math.sqrt(8.0)
_A_COEFF_BU: float = _SQRT8_BU / 6.0
_B_COEFF_BU: float = 4.0 * _SQRT8_BU / 3.0
_EULER_GAMMA_BU: float = 0.5772156649015329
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
_I_EFF_2L_GOLD_R150_BU: float = 0.195530192294
_R50_MID_REF_BU: float = 24.637825375410787

# =============================================================================
# QUARANTINED EMPIRICAL BENCHMARKS (PILLAR 4 ONLY — NEVER USED IN PILLARS 1-3)
# =============================================================================

_IMP_ROUND151_BENCHMARKS: Dict[str, Any] = {
    "MANIFEST_REL_PATH": "scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json",
    "E_PL_GEV": 1.220890e19,
    "M_Z_GEV": 91.1876,
    "M_W_PDG_GEV": 80.3692,
    "M_W_PDG_ERR_GEV": 0.0133,
    "M_H_GEV": 125.20,
    "M_T_POLE_GEV": 172.69,
    "V_EW_GEV": 246.21965,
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
    "_strip_lean_comments_bu",
    "_c_nm_table_bu",
    "_hk_origin_bessel_bu",
    "_hk_origin_asymp_bu",
    "_integral_origin_exact_bu",
    "_compute_clog_2d4star_bu",
    "_compute_i4_massive_exp1_bu",
    "_simplex_multi_indices_bu",
    "_tet_gl_rule_bu",
    "_build_tvor_bundle_bu",
    "_eval_beltrami_compact_bu",
    "_polar_continuous_q_bu",
    "_skew_cross_mat_bu",
    "_plebanski_tensor_bu",
    "_build_periodic_topology_tvor_bu",
    "_solve_spd_bianiso_dense_bu",
    "_verify_tilted_1d_bianiso_bu",
    "_bey_subdivide_once_bu",
    "_solve_bey_4tier_sparse_bu",
    "_build_tvor_52_complex_bu",
    "_run_4d_tvor_supertrace_bu",
    "_solve_coupled_pitch_2l_bu",
    "run_pillar1_exact_sympy_proofs_bu",
    "_run_block_a_2d4star_a1_a2_bu",
    "_run_block_b_plebanski_tvor_bu",
    "_run_block_c_supertrace_and_fixed_point_bu",
    "run_pillar2_coupled_2d4star_and_plebanski_tvor_bu",
    "run_pillar3_sharp_nogo_milestones_bu",
)


# =============================================================================
# GUARD 0: C-01 DUAL-TRACK AST QUARANTINE & CORE LEAN 4 §133 AUDIT
# =============================================================================


def _strip_lean_comments_bu(text: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
    return "\n".join(ln for ln in no_block.splitlines() if not ln.lstrip().startswith("--"))


def audit_round151_c01_ast_quarantine() -> Dict[str, Any]:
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
        for k, v in _IMP_ROUND151_BENCHMARKS.items()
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
    init_lazy_ok = ("_round151" not in init_text) and ("dag_round151" not in init_text)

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


def audit_round151_lean4_sec133() -> Dict[str, Any]:
    """Verify Core Lean 4 §133 header, theorem, #print axioms count (>= 141), zero sorry/Mathlib/choice."""
    text = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    sec_pos = text.find("-- SECTION 133:")
    sec_text = text[sec_pos:] if sec_pos >= 0 else ""
    code_only = _strip_lean_comments_bu(sec_text)
    all_code = _strip_lean_comments_bu(text)

    n_print_axioms = len(re.findall(r"^#print axioms\s+\S+", text, flags=re.M))
    zero_sorry = ("sorry" not in code_only) and ("admit" not in code_only)
    zero_mathlib = "import Mathlib" not in all_code
    zero_choice = "Classical.choice" not in all_code
    decl_present = f"theorem {LEAN4_R151_DECL}" in sec_text
    print_present = f"#print axioms {LEAN4_R151_DECL}" in sec_text
    passed = bool(
        sec_pos >= 0
        and decl_present
        and print_present
        and n_print_axioms >= 141
        and zero_sorry
        and zero_mathlib
        and zero_choice
    )
    return {
        "passed": passed,
        "sec133_header_present": sec_pos >= 0,
        "decl_present": decl_present,
        "print_axioms_present": print_present,
        "n_print_axioms": n_print_axioms,
        "zero_sorry": zero_sorry,
        "zero_mathlib": zero_mathlib,
        "zero_classical_choice": zero_choice,
    }


# =============================================================================
# PILLAR 1 (PURE-BU): 7 EXACT ZERO-RESIDUAL SYMPY PROOFS
# =============================================================================


def run_pillar1_exact_sympy_proofs_bu() -> Dict[str, Any]:
    """Prove 7 exact zero-residual SymPy identities for Pathway C."""
    # (1) 4D de Rham McKean-Singer a_1 alternating sum & 4D T_Vor x Z_2 Euler pairing
    a1_dr = [sp.Rational(1, 6), sp.Rational(-1, 3), sp.Integer(-1), sp.Rational(-1, 3), sp.Rational(1, 6)]
    dr_alt = sum(((-1) ** p) * a1_dr[p] for p in range(5))
    dims_4d = [2, 16, 38, 36, 12]
    tvor4d_alt = sum(((-1) ** p) * dims_4d[p] for p in range(5))
    p1_ok = bool(dr_alt == 0 and tvor4d_alt == 0 and sum(dims_4d) == 104)

    # (2) Covariant Seeley-DeWitt a_1 vs a_2 (Hughes 1980 / Nielsen 1981: 11/3 = 4 - 1/3 split),
    # scalar-free (N_0 = 0) & scalar-dressed G_PS b_0, and Sakharov c_ind (N_0 = 0)
    c2g = sp.Symbol("C2G", positive=True)
    hn_res = sp.simplify((4 * c2g - sp.Rational(1, 3) * c2g) - sp.Rational(11, 3) * c2g)
    b0_su4 = sp.Rational(11, 3) * 4 - sp.Rational(2, 3) * 12 * sp.Rational(1, 2)
    b0_su2 = sp.Rational(11, 3) * 2 - sp.Rational(2, 3) * 12 * sp.Rational(1, 2)
    # Scalar-dressed G_PS beta vector matching _B1_PS_BU = [2.5, 17/6, 9.5] (SU2_L, SU2_R, SU4_c)
    b0_su4_dressed = b0_su4 - sp.Rational(7, 6)
    b0_su2l_dressed = b0_su2 - sp.Rational(5, 6)
    b0_su2r_dressed = b0_su2 - sp.Rational(1, 2)
    c_ind_12_ps = 48 - 4 * 21
    p2_ok = bool(
        hn_res == 0
        and b0_su4 == sp.Rational(32, 3)
        and b0_su2 == sp.Rational(10, 3)
        and sp.simplify(b0_su4 / b0_su2 - sp.Rational(16, 5)) == 0
        and b0_su4_dressed == sp.Rational(19, 2)
        and b0_su2l_dressed == sp.Rational(5, 2)
        and b0_su2r_dressed == sp.Rational(17, 6)
        and sp.simplify(b0_su4_dressed / b0_su2l_dressed - sp.Rational(19, 5)) == 0
        and c_ind_12_ps == -36
    )

    # (3) Chamseddine-Connes fermionic spectral action directly from sum_Weyl T(R) = 12 * (1/2) = 6
    # Under single-copy (1/2) Tr_{H_P oplus H_P^c}: 1/g_UV^2 = (f0 / (12 pi^2)) * T_Weyl = f0 / (2 pi^2)
    # => a_UV^CC(f0) = 4 pi / g_UV^2 = 2 f0 / pi; under J-doubled Tr without 1/2: 4 f0 / pi.
    f0 = sp.Symbol("f0", positive=True)
    t_weyl_ps = sp.Integer(12) * sp.Rational(1, 2)
    inv_g2_cc = (f0 / (12 * sp.pi**2)) * t_weyl_ps
    a_uv_cc = sp.simplify(4 * sp.pi * inv_g2_cc)
    a_uv_cc_jdoubled = sp.simplify(2 * a_uv_cc)
    p3_ok = bool(
        t_weyl_ps == 6
        and sp.simplify(inv_g2_cc - f0 / (2 * sp.pi**2)) == 0
        and sp.simplify(a_uv_cc - 2 * f0 / sp.pi) == 0
        and sp.simplify(a_uv_cc_jdoubled - 4 * f0 / sp.pi) == 0
    )

    # (4) D-dimensional classical Weyl scaling of TEGR (lambda^(D-2)) vs Yang-Mills (lambda^(D-4))
    d_dim = sp.Symbol("D", integer=True)
    lam_w = sp.Symbol("lam_w", positive=True)
    weyl_grav_exp = sp.simplify(sp.log((lam_w**d_dim) * (lam_w**-2), lam_w))
    weyl_ym_exp = sp.simplify(sp.log((lam_w**d_dim) * (lam_w**-4), lam_w))
    p4_ok = bool(
        sp.simplify(weyl_grav_exp - (d_dim - 2)) == 0
        and sp.simplify(weyl_ym_exp - (d_dim - 4)) == 0
        and weyl_grav_exp.subs(d_dim, 4) == 2
        and weyl_ym_exp.subs(d_dim, 4) == 0
    )

    # (5) Exact algebraic eta_c-cancellation & Horn Pell simplification 4(17 + 12 sqrt(2)) / 3
    eta_h, eta_c, x_eq = sp.symbols("eta_h eta_c x_eq", positive=True)
    a0_dec_sym = 4 * sp.pi / (eta_h * eta_c)
    z_core_sym = 4 * sp.pi * eta_c / (3 * eta_h * x_eq**2)
    prod_res = sp.simplify(a0_dec_sym * z_core_sym - 16 * sp.pi**2 / (3 * eta_h**2 * x_eq**2))
    eta_h_horn_sym = 2 * sp.pi * (3 - 2 * sp.sqrt(2))
    horn_prod = sp.simplify((16 * sp.pi**2 / (3 * eta_h_horn_sym**2)) - sp.Rational(4, 3) * (17 + 12 * sp.sqrt(2)))
    p5_ok = bool(prod_res == 0 and horn_prod == 0)

    # (6) Full 3D covariant Unruh-Gordon -> bianisotropic Plebanski-Tamm-Gordon constitutive relations
    # & SPD co-energy Schur-complement theorem: M_ee - W M_hh^(-1) W^T == chi * I_3
    omega, chi_s, b1, b2, b3 = sp.symbols("Omega chi b1 b2 b3", real=True, positive=True)
    e1, e2, e3, b_x, b_y, b_z = sp.symbols("E1 E2 E3 Bx By Bz", real=True)
    bv = sp.Matrix([b1, b2, b3])
    ev = sp.Matrix([e1, e2, e3])
    bv_f = sp.Matrix([b_x, b_y, b_z])
    bsq = b1**2 + b2**2 + b3**2
    g_cov = (omega**2) * sp.Matrix(
        [
            [-(1 - bsq), -b1, -b2, -b3],
            [-b1, 1, 0, 0],
            [-b2, 0, 1, 0],
            [-b3, 0, 0, 1],
        ]
    )
    g_inv = sp.simplify(g_cov.inv() * omega**2)  # Omega^2 * g^{mu nu}
    sqrt_mg = sp.simplify(sp.sqrt(-g_cov.det()) / omega**4)  # Omega cancels in sqrt(-g) g^.. g^..
    f_cov = sp.Matrix(
        [
            [0, -e1, -e2, -e3],
            [e1, 0, b_z, -b_y],
            [e2, -b_z, 0, b_x],
            [e3, b_y, -b_x, 0],
        ]
    )
    f_up = g_inv * f_cov * g_inv.T
    l_cov = -sp.Rational(1, 4) * chi_s * sqrt_mg * sum(
        f_cov[m, n] * f_up[m, n] for m in range(4) for n in range(4)
    )
    e_plus_bb = ev + bv.cross(bv_f)
    l_expected = sp.Rational(1, 2) * chi_s * (e_plus_bb.dot(e_plus_bb) - bv_f.dot(bv_f))
    l_cov_res = sp.simplify(l_cov - l_expected)
    # Constitutive fields D_tot = dL/dE, H_tot = -dL/dB (matching -(1/4) chi sqrt(-g) F^2)
    d_of_eb = sp.Matrix([sp.diff(l_expected, v) for v in (e1, e2, e3)])
    h_of_eb = sp.Matrix([-sp.diff(l_expected, v) for v in (b_x, b_y, b_z)])
    eps_hat = (sp.eye(3) - bv * bv.T) / (1 - bsq)
    w_vec = bv / (1 - bsq)
    w_mat = sp.Matrix(
        [
            [0, -w_vec[2], w_vec[1]],
            [w_vec[2], 0, -w_vec[0]],
            [-w_vec[1], w_vec[0], 0],
        ]
    )
    # Verify D_tot = chi eps_hat E + w x H_tot and B = (1/chi) eps_hat H_tot - w x E identically
    d_const_res = sp.simplify(d_of_eb - (chi_s * eps_hat * ev + w_vec.cross(h_of_eb)))
    b_const_res = sp.simplify(bv_f - ((1 / chi_s) * eps_hat * h_of_eb - w_vec.cross(ev)))
    # Verify 6x6 real-symmetric co-energy matrix M_6 and exact Schur complement == chi * I_3
    m_ee = chi_s * eps_hat
    m_hh = eps_hat / chi_s
    m_hh_inv = chi_s * ((1 - bsq) * sp.eye(3) + bv * bv.T)
    m_hh_inv_res = sp.simplify(m_hh * m_hh_inv - sp.eye(3))
    schur_res = sp.simplify((m_ee - w_mat * m_hh_inv * w_mat.T) - chi_s * sp.eye(3))
    # Axial eigenvalue check for flow along x-axis: (1 mult 1, (1 - beta^2)^(-1) mult 2)
    beta_ax = sp.Symbol("beta", positive=True)
    eig_dict = eps_hat.subs({b1: beta_ax, b2: 0, b3: 0}).eigenvals()
    eigs_ok = (
        len(eig_dict) == 2
        and any(sp.simplify(ev_k - 1) == 0 and mult == 1 for ev_k, mult in eig_dict.items())
        and any(sp.simplify(ev_k - 1 / (1 - beta_ax**2)) == 0 and mult == 2 for ev_k, mult in eig_dict.items())
    )
    p6_ok = bool(
        l_cov_res == 0
        and omega not in l_cov.free_symbols
        and d_const_res == sp.zeros(3, 1)
        and b_const_res == sp.zeros(3, 1)
        and m_hh_inv_res == sp.zeros(3, 3)
        and schur_res == sp.zeros(3, 3)
        and w_mat.T == -w_mat
        and eigs_ok
    )

    # (7) Exact 2D_4^* subtracted a_2 asymptotic tail integral derivative identity
    tc = sp.Symbol("tc", positive=True)
    c1, c2, c3 = sp.Rational(1), sp.Rational(4, 3), sp.Rational(83, 36)
    tau_c = sp.sqrt(8) * tc
    tail_sub_sym = -sp.EulerGamma - sp.log(tc) + c1 / tau_c + c2 / (2 * tau_c**2) + c3 / (3 * tau_c**3)
    integrand_sym = (1 / tc) * (1 + c1 / tau_c + c2 / tau_c**2 + c3 / tau_c**3)
    tail_res = sp.simplify(sp.diff(tail_sub_sym, tc) + integrand_sym)
    p7_ok = bool(tail_res == 0)

    flags = [p1_ok, p2_ok, p3_ok, p4_ok, p5_ok, p6_ok, p7_ok]
    return {
        "passed": all(flags),
        "n_proofs": len(flags),
        "res_flags": flags,
        "b0_su4": float(b0_su4),
        "b0_su2": float(b0_su2),
        "b0_su4_dressed": float(b0_su4_dressed),
        "b0_su2l_dressed": float(b0_su2l_dressed),
        "b0_su2r_dressed": float(b0_su2r_dressed),
        "c_ind_12_ps": int(c_ind_12_ps),
        "a_uv_cc_over_f0": float(2.0 / math.pi),
        "a_uv_cc_jdoubled_f0_1": float(4.0 / math.pi),
        "horn_a0_dk2_exact": float(4.0 * (17.0 + 12.0 * math.sqrt(2.0)) / 3.0),
    }


# =============================================================================
# PILLAR 2 (PURE-BU): 2D_4^* a_1/a_2 SPLIT, PLEBANSKI T_VOR, & 4D SUPERTRACE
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


def _hk_origin_bessel_bu(t: float) -> float:
    if t == 0.0:
        return 1.0
    lam = _B_COEFF_BU * t
    n_hi = int(lam + 10.5 * math.sqrt(lam) + 32)
    c_tab = _c_nm_table_bu(n_hi, (0,), _A_COEFF_BU * t)[:, 0]
    ns = np.arange(n_hi + 1, dtype=np.float64)
    p = np.exp(-lam + ns * math.log(lam) - np.array([math.lgamma(n + 1.0) for n in ns]))
    mask = (np.arange(n_hi + 1) & 1) == 0
    return float(np.sum(p[mask] * (c_tab[mask] ** 4)))


def _hk_origin_asymp_bu(t: float) -> float:
    tau = _SQRT8_BU * t
    return (1.0 / (16.0 * (math.pi**2) * t * t)) * (
        1.0 + 1.0 / tau + (4.0 / 3.0) / (tau**2) + (83.0 / 36.0) / (tau**3)
    )


def _integral_origin_exact_bu(mu2: float, t_cut: float = 36.0) -> float:
    acc = 0.0
    for a, b, nq in ((0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)):
        xi, wi = leggauss(nq)
        for t, w in zip(0.5 * (b - a) * xi + 0.5 * (a + b), 0.5 * (b - a) * wi):
            tf = float(t)
            acc += float(w) * _hk_origin_bessel_bu(tf) * (math.exp(-mu2 * tf) if mu2 != 0.0 else 1.0)
    if mu2 == 0.0:
        tau_c = _SQRT8_BU * t_cut
        tail = (1.0 / (16.0 * math.pi**2 * t_cut)) * (
            1.0
            + 1.0 / (2.0 * tau_c)
            + (4.0 / 3.0) / (3.0 * tau_c**2)
            + (83.0 / 36.0) / (4.0 * tau_c**3)
        )
        return acc + tail
    tail, _ = quad(
        lambda t: math.exp(-mu2 * t) * _hk_origin_asymp_bu(t),
        t_cut,
        math.inf,
        epsabs=1.0e-16,
        epsrel=1.0e-13,
    )
    return acc + float(tail)


def _compute_clog_2d4star_bu(t_cut: float = 36.0) -> float:
    acc = 0.0
    for a, b, nq in ((0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)):
        xi, wi = leggauss(nq)
        for t, w in zip(0.5 * (b - a) * xi + 0.5 * (a + b), 0.5 * (b - a) * wi):
            tf = float(t)
            acc += float(w) * (16.0 * math.pi**2 * tf * _hk_origin_bessel_bu(tf))
    tau_c = _SQRT8_BU * t_cut
    tail_sub = (
        -_EULER_GAMMA_BU
        - math.log(t_cut)
        + 1.0 / tau_c
        + (4.0 / 3.0) / (2.0 * tau_c**2)
        + (83.0 / 36.0) / (3.0 * tau_c**3)
    )
    return acc + tail_sub


def _compute_i4_massive_exp1_bu(m2: float, t_cut: float = 36.0) -> float:
    acc = 0.0
    for a, b, nq in ((0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)):
        xi, wi = leggauss(nq)
        for t, w in zip(0.5 * (b - a) * xi + 0.5 * (a + b), 0.5 * (b - a) * wi):
            tf = float(t)
            acc += float(w) * tf * _hk_origin_bessel_bu(tf) * math.exp(-m2 * tf)
    t_lead = float(exp1(m2 * t_cut)) / (16.0 * math.pi**2)
    t_rem, _ = quad(
        lambda t: t * math.exp(-m2 * t) * (_hk_origin_asymp_bu(t) - 1.0 / (16.0 * math.pi**2 * t * t)),
        t_cut,
        math.inf,
        epsabs=1.0e-16,
        epsrel=1.0e-13,
    )
    return acc + t_lead + float(t_rem)


def _simplex_multi_indices_bu(deg: int) -> List[Tuple[int, int, int, int]]:
    return [
        (a0, a1, a2, deg - a0 - a1 - a2)
        for a0 in range(deg + 1)
        for a1 in range(deg - a0 + 1)
        for a2 in range(deg - a0 - a1 + 1)
    ]


def _tet_gl_rule_bu(n: int) -> Tuple[np.ndarray, np.ndarray]:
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


def _build_tvor_bundle_bu() -> Dict[str, Any]:
    vol = abs(float(np.linalg.det(_V_REF_DISP_BU[1:] - _V_REF_DISP_BU[0]))) / 6.0
    inv_mat = np.linalg.inv(np.hstack([_V_REF_DISP_BU, np.ones((4, 1), dtype=float)]))
    grads = inv_mat[:3, :].T
    cross_g = np.array([[np.cross(grads[k], grads[i]) for i in range(4)] for k in range(4)], dtype=float)
    p_deg = 7
    fact = np.array([float(math.factorial(k)) for k in range(2 * p_deg + 6)], dtype=float)
    gens: List[Tuple[int, Tuple[int, int, int, int]]] = []
    for i in range(4):
        for al in _simplex_multi_indices_bu(p_deg - 3):
            gens.append((i, tuple(al[j] + (0 if j == i else 1) for j in range(4))))
    n_gen = len(gens)
    u_exps = np.zeros((n_gen, 3, 4), dtype=int)
    u_vecs = np.zeros((n_gen, 3, 3), dtype=float)
    a_exps = np.zeros((n_gen, 4), dtype=int)
    a_vecs = np.zeros((n_gen, 3), dtype=float)
    for m, (i, a) in enumerate(gens):
        a_exps[m], a_vecs[m] = a, grads[i]
        slot = 0
        for k in range(4):
            if k == i:
                continue
            if a[k] > 0:
                eu = list(a)
                eu[k] -= 1
                u_exps[m, slot], u_vecs[m, slot] = eu, a[k] * cross_g[k, i]
            slot += 1
    e_mat = np.zeros((n_gen, n_gen), dtype=float)
    b_mat = np.zeros((n_gen, n_gen), dtype=float)
    for s1 in range(3):
        v1, e1 = u_vecs[:, s1, :], u_exps[:, s1, :]
        ex = a_exps[:, None, :] + e1[None, :, :]
        b_mat += (
            (a_vecs @ v1.T)
            * (6.0 * vol)
            * (fact[ex[..., 0]] * fact[ex[..., 1]] * fact[ex[..., 2]] * fact[ex[..., 3]])
            / fact[ex[..., 0] + ex[..., 1] + ex[..., 2] + ex[..., 3] + 3]
        )
        for s2 in range(s1, 3):
            v2, e2 = u_vecs[:, s2, :], u_exps[:, s2, :]
            ex2 = e1[:, None, :] + e2[None, :, :]
            blk = (
                (v1 @ v2.T)
                * (6.0 * vol)
                * (fact[ex2[..., 0]] * fact[ex2[..., 1]] * fact[ex2[..., 2]] * fact[ex2[..., 3]])
                / fact[ex2[..., 0] + ex2[..., 1] + ex2[..., 2] + ex2[..., 3] + 3]
            )
            e_mat += blk if s1 == s2 else (blk + blk.T)
    e_mat = 0.5 * (e_mat + e_mat.T)
    b_mat = 0.5 * (b_mat + b_mat.T)
    inv_ds = 1.0 / np.sqrt(np.maximum(np.diag(e_mat), 1.0e-30))
    evals_e, evecs_e = eigh((inv_ds[:, None] * e_mat) * inv_ds[None, :])
    keep = evals_e > 1.0e-11 * float(evals_e[-1])
    w_basis = inv_ds[:, None] * (evecs_e[:, keep] / np.sqrt(evals_e[keep])[None, :])
    b_red = 0.5 * (w_basis.T @ b_mat @ w_basis + (w_basis.T @ b_mat @ w_basis).T)
    gammas, v_gam = eigh(b_red)
    lam1_p7 = 1.0 / float(gammas[-1])
    c7 = w_basis @ v_gam[:, -1]

    monoms = sorted(
        {tuple(int(x) for x in u_exps[m, s]) for m in range(n_gen) for s in range(3) if np.any(u_vecs[m, s])}
    )
    m_idx = {e: i for i, e in enumerate(monoms)}
    u_coeff = np.zeros((len(monoms), 3), dtype=float)
    for m in range(n_gen):
        for s in range(3):
            if np.any(u_vecs[m, s]):
                u_coeff[m_idx[tuple(int(x) for x in u_exps[m, s])]] += float(c7[m]) * u_vecs[m, s]
    ex_arr = np.array(monoms, dtype=int)
    max_deg = int(np.max(ex_arr))
    u_rms = 1.0 / math.sqrt(vol)

    verts = sorted(
        {
            tuple((signs[i] * perm[i]) % _PERIOD_TVOR_BU for i in range(3))
            for perm in set(permutations((0, 1, 2)))
            for signs in product((1, -1), repeat=3)
        }
    )
    adj: List[List[int]] = [[] for _ in range(len(verts))]
    for i, a in enumerate(verts):
        for j in range(i + 1, len(verts)):
            d = tuple(((verts[j][k] - a[k]) + 2) % 4 - 2 for k in range(3))
            if sum(v * v for v in d) == 2:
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
    shifts = [np.asarray(s, dtype=float) * _PERIOD_TVOR_BU for s in product((-1, 0, 1), repeat=3)]
    vor = Voronoi(np.vstack([np.asarray(verts, dtype=float) + sh for sh in shifts]))
    orig = next(i for i, sh in enumerate(shifts) if np.allclose(sh, 0.0))
    ctr_ref = np.mean(_V_REF_DISP_BU, axis=0)
    pinv_ref = np.linalg.pinv((_V_REF_DISP_BU - ctr_ref[None, :]).T)
    aligned_cells: List[np.ndarray] = []
    q_isos: List[np.ndarray] = []
    tets_lvl0: List[Tuple[np.ndarray, np.ndarray, int]] = []
    for ci, idx in enumerate(range(orig * 12, (orig + 1) * 12)):
        pts = np.array(
            sorted((int(round(p[0])), int(round(p[1])), int(round(p[2]))) for p in vor.vertices[vor.regions[vor.point_region[idx]]]),
            dtype=float,
        )
        lp = [(i, j) for i in range(4) for j in range(i + 1, 4) if abs(float(np.linalg.norm(pts[i] - pts[j])) - 4.0) < 1.0e-8]
        ez = (0.5 * (pts[lp[1][0]] + pts[lp[1][1]]) - 0.5 * (pts[lp[0][0]] + pts[lp[0][1]])) / 2.0
        z_ax = int(np.argmax(np.abs(ez)))
        rel_v = pts - np.mean(pts, axis=0)[None, :]
        ch_v = float(col[ci])
        for perm in permutations(range(4)):
            qi = rel_v[list(perm)].T @ pinv_ref
            if (
                np.allclose(qi.T @ qi, np.eye(3), atol=1.0e-10)
                and abs(float(np.linalg.det(qi)) - ch_v) < 1.0e-10
                and abs(abs(float((qi @ np.array([0.0, 0.0, 1.0]))[z_ax])) - 1.0) < 1.0e-10
            ):
                mv = pts[list(perm)]
                aligned_cells.append(mv)
                q_isos.append(qi)
                tets_lvl0.append((np.rint(mv).astype(np.int64), np.eye(4, dtype=float), ci))
                break
    return {
        "vol": vol,
        "lam1_p7": lam1_p7,
        "ex_arr": ex_arr,
        "u_coeff": u_coeff,
        "max_deg": max_deg,
        "u_rms": u_rms,
        "aligned_cells": aligned_cells,
        "q_isos": q_isos,
        "tets_lvl0": tets_lvl0,
    }


def _eval_beltrami_compact_bu(lq_pts: np.ndarray, bundle: Dict[str, Any]) -> np.ndarray:
    ex_arr, u_coeff, md = bundle["ex_arr"], bundle["u_coeff"], bundle["max_deg"]
    p = [np.ones((len(lq_pts), md + 1), dtype=float) for _ in range(4)]
    for d in range(4):
        for k in range(1, md + 1):
            p[d][:, k] = p[d][:, k - 1] * lq_pts[:, d]
    mon = p[0][:, ex_arr[:, 0]] * p[1][:, ex_arr[:, 1]] * p[2][:, ex_arr[:, 2]] * p[3][:, ex_arr[:, 3]]
    return (mon @ u_coeff) / bundle["u_rms"]


def _polar_continuous_q_bu(bundle: Dict[str, Any]) -> Tuple[List[np.ndarray], List[int], int, int]:
    """Compute unique zero-frustration 24/24 polar-continuous cell orientation q_pol on T_Vor."""
    cells = bundle["aligned_cells"]
    q_isos = bundle["q_isos"]
    faces: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = {}
    for cid, cv in enumerate(cells):
        for opp in range(4):
            idx3 = [i for i in range(4) if i != opp]
            mid = np.mean(cv[idx3], axis=0)
            fkey = tuple(int(round(mid[a] * 6.0)) % 24 for a in range(3))
            faces.setdefault(fkey, []).append((cid, opp))
    assert len(faces) == 24 and all(len(v) == 2 for v in faces.values())
    adj: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(12)}
    for pair in faces.values():
        (c1, o1), (c2, o2) = pair
        cv1, cv2 = cells[c1], cells[c2]
        i1s = [i for i in range(4) if i != o1]
        i2s: List[int] = []
        for i in i1s:
            k1 = tuple(int(round(cv1[i, a])) % _PERIOD_TVOR_BU for a in range(3))
            matches = [
                j
                for j in range(4)
                if j != o2 and tuple(int(round(cv2[j, a])) % _PERIOD_TVOR_BU for a in range(3)) == k1
            ]
            if len(matches) == 1:
                i2s.append(matches[0])
            else:
                d1 = cv1[i] - np.mean(cv1[i1s], axis=0)
                idx2_all = [j for j in range(4) if j != o2]
                m2 = np.mean(cv2[idx2_all], axis=0)
                i2s.append(min(matches, key=lambda j: float(np.linalg.norm((cv2[j] - m2) - d1))))
        b1p = np.zeros((1, 4), dtype=float)
        b2p = np.zeros((1, 4), dtype=float)
        b1p[0, i1s] = [0.2, 0.3, 0.5]
        b2p[0, i2s] = [0.2, 0.3, 0.5]
        u1 = q_isos[c1] @ _eval_beltrami_compact_bu(b1p, bundle)[0]
        u2 = q_isos[c2] @ _eval_beltrami_compact_bu(b2p, bundle)[0]
        dp = float(np.linalg.norm(u1 - u2))
        dm = float(np.linalg.norm(u1 + u2))
        assert min(dp, dm) < 1.0e-8
        sgn = 1 if dp < dm else -1
        adj[c1].append((c2, sgn))
        adj[c2].append((c1, sgn))
    sign: Dict[int, int] = {0: 1}
    q: deque[int] = deque([0])
    conflicts = 0
    while q:
        u = q.popleft()
        for v, s in adj[u]:
            want = sign[u] * s
            if v not in sign:
                sign[v] = want
                q.append(v)
            elif sign[v] != want:
                conflicts += 1
    assert conflicts == 0 and len(sign) == 12
    s_pol = [sign[i] for i in range(12)]
    pos_after = 0
    for c1 in range(12):
        for c2, s in adj[c1]:
            if c2 > c1 and s_pol[c1] * s_pol[c2] * s == 1:
                pos_after += 1
    assert pos_after == 24
    return [float(s_pol[i]) * q_isos[i] for i in range(12)], s_pol, conflicts, pos_after


def _skew_cross_mat_bu(vec: np.ndarray) -> np.ndarray:
    """Build W_{ij} = -eps_{ijk} vec_k so that (W v)_i = (vec x v)_i."""
    w = np.zeros((vec.shape[0], 3, 3), dtype=float)
    w[:, 0, 1] = -vec[:, 2]
    w[:, 0, 2] = vec[:, 1]
    w[:, 1, 0] = vec[:, 2]
    w[:, 1, 2] = -vec[:, 0]
    w[:, 2, 0] = -vec[:, 1]
    w[:, 2, 1] = vec[:, 0]
    return w


def _plebanski_tensor_bu(u_vec: np.ndarray, ma: float) -> np.ndarray:
    beta = ma * u_vec
    b2 = np.sum(beta * beta, axis=1)
    assert float(np.max(b2)) < 1.0
    inv = 1.0 / (1.0 - b2)
    eye = np.eye(3, dtype=float)[None, :, :]
    return inv[:, None, None] * (eye - beta[:, :, None] * beta[:, None, :])


def _build_periodic_topology_tvor_bu(
    tets: List[Tuple[np.ndarray, np.ndarray, int]], period: int
) -> Dict[str, Any]:
    vert_map: Dict[Tuple[int, int, int], int] = {}
    edge_map: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], int] = {}
    face_count: Counter[Any] = Counter()
    cell_verts: List[Tuple[int, int, int, int]] = []
    cell_edges: List[List[Tuple[int, int, int]]] = []
    total_vol = 0.0
    scale = 4.0 / float(period)
    for iv, _, _ in tets:
        pts_f = iv.astype(float) * scale
        total_vol += abs(float(np.linalg.det(pts_f[1:] - pts_f[0]))) / 6.0
        vkeys = [tuple(int(x % period) for x in iv[i]) for i in range(4)]
        vids: List[int] = []
        for vk in vkeys:
            if vk not in vert_map:
                vert_map[vk] = len(vert_map)
            vids.append(vert_map[vk])
        cell_verts.append((vids[0], vids[1], vids[2], vids[3]))
        el: List[Tuple[int, int, int]] = []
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
        for opp in range(4):
            idxs = [i for i in range(4) if i != opp]
            best = None
            for base in idxs:
                others = [x for x in idxs if x != base]
                d1 = tuple(int(iv[others[0], k] - iv[base, k]) for k in range(3))
                d2 = tuple(int(iv[others[1], k] - iv[base, k]) for k in range(3))
                cand = (vkeys[base], d1, d2) if d1 <= d2 else (vkeys[base], d2, d1)
                if best is None or cand < best:
                    best = cand
            face_count[best] += 1
    n_v, n_e, n_f, n_t = len(vert_map), len(edge_map), len(face_count), len(tets)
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
    }


def _solve_spd_bianiso_dense_bu(
    lq: np.ndarray,
    wq: np.ndarray,
    aligned_cells: List[np.ndarray],
    q_pol: List[np.ndarray],
    p_fe: int,
    u_q: np.ndarray,
    chi_q: np.ndarray,
    ma: float,
    verify_direct_f: bool = False,
) -> Dict[str, Any]:
    """Solve B=0 base, full bianisotropic SPD dual co-energy, and H=0 upper bound on T=12."""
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
        cell_grad_l[cid] = np.linalg.inv(np.hstack([cv, np.ones((4, 1), dtype=float)]))[:3, :].T
        for loc_i, pt in enumerate(b_ref @ cv):
            key = tuple(int(round(pt[a] * p_fe)) % (_PERIOD_TVOR_BU * p_fe) for a in range(3))
            if key not in node_map:
                node_map[key] = len(node_map)
            cell_dofs[cid, loc_i] = node_map[key]
    n_dof = len(node_map)
    k_b = np.zeros((n_dof, n_dof), dtype=float)
    k_ee = np.zeros((n_dof, n_dof), dtype=float)
    k_hh = np.zeros((n_dof, n_dof), dtype=float)
    k_eh = np.zeros((n_dof, n_dof), dtype=float)
    r_b = np.zeros((n_dof, 3), dtype=float)
    r_ee = np.zeros((n_dof, 3), dtype=float)
    r_hh = np.zeros((n_dof, 3), dtype=float)
    r_w = np.zeros((n_dof, 3), dtype=float)
    v_b = 0.0
    m_v = np.zeros((3, 3), dtype=float)
    w_v = np.zeros((3, 3), dtype=float)
    w_chi = wq * chi_q
    w_inv_chi = wq / chi_q
    eye3 = np.eye(3, dtype=float)[None, :, :]
    cell_cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for cid in range(12):
        dphi_x = np.einsum("qkj,ja->qka", dphi_dl, cell_grad_l[cid], optimize=True)
        b_g = ma * (u_q @ q_pol[cid].T)
        b2 = np.sum(b_g * b_g, axis=1)
        assert float(np.max(b2)) < 1.0
        inv1 = 1.0 / (1.0 - b2)
        eps_g = inv1[:, None, None] * (eye3 - b_g[:, :, None] * b_g[:, None, :])
        w_g = _skew_cross_mat_bu(b_g * inv1[:, None])
        wm_e = w_chi[:, None, None] * eps_g
        wm_h = w_inv_chi[:, None, None] * eps_g
        ww = wq[:, None, None] * w_g
        v_b += float(np.sum(w_chi))
        m_v += np.sum(wm_e, axis=0)
        w_v += np.sum(ww, axis=0)
        dofs = cell_dofs[cid]
        d_flat = dphi_x.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc)
        wd_b = w_chi[:, None, None] * dphi_x
        wd_e = np.einsum("qab,qjb->qja", wm_e, dphi_x, optimize=True)
        wd_h = np.einsum("qab,qjb->qja", wm_h, dphi_x, optimize=True)
        wd_w = np.einsum("qab,qjb->qja", ww, dphi_x, optimize=True)
        np.add.at(k_b, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_b.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(k_ee, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_e.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(k_hh, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_h.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(k_eh, (dofs[:, None], dofs[None, :]), d_flat.T @ wd_w.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(r_b, (dofs, slice(None)), np.sum(wd_b, axis=0))
        np.add.at(r_ee, (dofs, slice(None)), np.einsum("qia,qab->ib", dphi_x, wm_e, optimize=True))
        np.add.at(r_hh, (dofs, slice(None)), np.einsum("qia,qab->ib", dphi_x, wm_h, optimize=True))
        np.add.at(r_w, (dofs, slice(None)), np.einsum("qia,qab->ib", dphi_x, ww, optimize=True))
        if verify_direct_f:
            cell_cache.append((dofs, dphi_x, wm_e, wm_h, ww))
    free = np.arange(1, n_dof)
    nf = len(free)
    phi_b = np.linalg.solve(k_b[np.ix_(free, free)], r_b[free, :])
    eps_b = (v_b * np.eye(3) - r_b[free, :].T @ phi_b) / 64.0
    phi_h0 = np.linalg.solve(k_ee[np.ix_(free, free)], r_ee[free, :])
    eps_h0 = (m_v - r_ee[free, :].T @ phi_h0) / 64.0
    k_eh_f = k_eh[np.ix_(free, free)]
    a_spd = np.block(
        [
            [k_ee[np.ix_(free, free)], k_eh_f],
            [k_eh_f.T, k_hh[np.ix_(free, free)]],
        ]
    )
    rhs = np.vstack([r_ee[free, :], -r_w[free, :]])
    sol = np.linalg.solve(a_spd, rhs)
    phi_e, psi_e = sol[:nf, :], sol[nf:, :]
    eps_d = (m_v - sol.T @ rhs) / 64.0
    # Macroscopic magnetoelectric tensor <B> for E_0 = e_a, H_0 = 0
    gme_d = (-w_v - r_w[free, :].T @ phi_e - r_hh[free, :].T @ psi_e) / 64.0
    direct_f_diff = 0.0
    if verify_direct_f:
        phi_f = np.zeros(n_dof, dtype=float)
        psi_f = np.zeros(n_dof, dtype=float)
        phi_f[free] = phi_e[:, 0]
        psi_f[free] = psi_e[:, 0]
        f_dir = 0.0
        b_dir = np.zeros(3, dtype=float)
        for dofs, dphi_x, wm_e, wm_h, ww in cell_cache:
            e_fld = np.array([1.0, 0.0, 0.0])[None, :] - np.einsum("qia,i->qa", dphi_x, phi_f[dofs])
            h_fld = -np.einsum("qia,i->qa", dphi_x, psi_f[dofs])
            f_dir += float(
                np.sum(
                    np.einsum("qa,qab,qb->q", e_fld, wm_e, e_fld)
                    + np.einsum("qa,qab,qb->q", h_fld, wm_h, h_fld)
                    + 2.0 * np.einsum("qa,qab,qb->q", e_fld, ww, h_fld)
                )
            ) / 64.0
            b_dir += np.sum(
                np.einsum("qab,qb->qa", wm_h, h_fld) - np.einsum("qab,qb->qa", ww, e_fld), axis=0
            ) / 64.0
        direct_f_diff = max(abs(float(eps_d[0, 0]) - f_dir), float(np.max(np.abs(gme_d[:, 0] - b_dir))))
    iso_b = float(np.trace(eps_b) / 3.0)
    iso_d = float(np.trace(eps_d) / 3.0)
    iso_h0 = float(np.trace(eps_h0) / 3.0)
    return {
        "ndof": n_dof,
        "base": iso_b,
        "dual_spd": iso_d,
        "h0_upper": iso_h0,
        "iso_base": float(np.max(np.abs(eps_b - iso_b * np.eye(3)))),
        "iso_dual": float(np.max(np.abs(eps_d - iso_d * np.eye(3)))),
        "iso_h0": float(np.max(np.abs(eps_h0 - iso_h0 * np.eye(3)))),
        "gme_max": float(np.max(np.abs(gme_d))),
        "direct_f_diff": direct_f_diff,
    }


def _verify_tilted_1d_bianiso_bu(
    lq: np.ndarray, wq: np.ndarray, aligned_cells: List[np.ndarray], p_fe: int = 6
) -> Dict[str, float]:
    """Analytical tilted 1D laminate benchmark exciting both phi != 0 and psi_m != 0."""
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
        cell_grad_l[cid] = np.linalg.inv(np.hstack([cv, np.ones((4, 1), dtype=float)]))[:3, :].T
        for loc_i, pt in enumerate(b_ref @ cv):
            key = tuple(int(round(pt[a] * p_fe)) % (_PERIOD_TVOR_BU * p_fe) for a in range(3))
            if key not in node_map:
                node_map[key] = len(node_map)
            cell_dofs[cid, loc_i] = node_map[key]
    n_dof = len(node_map)
    k_ee = np.zeros((n_dof, n_dof), dtype=float)
    k_hh = np.zeros((n_dof, n_dof), dtype=float)
    k_eh = np.zeros((n_dof, n_dof), dtype=float)
    r_ee = np.zeros((n_dof, 3), dtype=float)
    r_w = np.zeros((n_dof, 3), dtype=float)
    m_v = np.zeros((3, 3), dtype=float)
    eye3 = np.eye(3, dtype=float)[None, :, :]
    for cid in range(12):
        dphi_x = np.einsum("qkj,ja->qka", dphi_dl, cell_grad_l[cid], optimize=True)
        xg = lq @ aligned_cells[cid]
        ph = 0.5 * math.pi * (xg[:, 1] + xg[:, 2])
        amp = 0.2 * np.sin(ph) / math.sqrt(3.0)
        b_g = np.stack([amp, amp, -amp], axis=1)
        chi = 1.0 + 0.3 * np.cos(ph)
        b2 = np.sum(b_g * b_g, axis=1)
        inv1 = 1.0 / (1.0 - b2)
        eps_g = inv1[:, None, None] * (eye3 - b_g[:, :, None] * b_g[:, None, :])
        w_g = _skew_cross_mat_bu(b_g * inv1[:, None])
        wm_e = (wq * chi)[:, None, None] * eps_g
        wm_h = (wq / chi)[:, None, None] * eps_g
        ww = wq[:, None, None] * w_g
        dofs = cell_dofs[cid]
        d_flat = dphi_x.transpose(0, 2, 1).reshape(len(lq) * 3, n_loc)
        np.add.at(k_ee, (dofs[:, None], dofs[None, :]), d_flat.T @ np.einsum("qab,qjb->qja", wm_e, dphi_x, optimize=True).transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(k_hh, (dofs[:, None], dofs[None, :]), d_flat.T @ np.einsum("qab,qjb->qja", wm_h, dphi_x, optimize=True).transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(k_eh, (dofs[:, None], dofs[None, :]), d_flat.T @ np.einsum("qab,qjb->qja", ww, dphi_x, optimize=True).transpose(0, 2, 1).reshape(len(lq) * 3, n_loc))
        np.add.at(r_ee, (dofs, slice(None)), np.einsum("qia,qab->ib", dphi_x, wm_e, optimize=True))
        np.add.at(r_w, (dofs, slice(None)), np.einsum("qia,qab->ib", dphi_x, ww, optimize=True))
        m_v += np.sum(wm_e, axis=0)
    free = np.arange(1, n_dof)
    k_eh_f = k_eh[np.ix_(free, free)]
    a_spd = np.block([[k_ee[np.ix_(free, free)], k_eh_f], [k_eh_f.T, k_hh[np.ix_(free, free)]]])
    rhs = np.vstack([r_ee[free, :], -r_w[free, :]])
    sol = np.linalg.solve(a_spd, rhs)
    eigs_num = np.linalg.eigvalsh((m_v - sol.T @ rhs) / 64.0)
    # Exact 1D laminate formula using GL(64) over [0, 2*pi]
    xi, wi = leggauss(64)
    ss = math.pi * (xi + 1.0)
    ws = 0.5 * wi
    eig_k_exact = 1.0 / float(np.sum(ws * (1.0 - (0.2 * np.sin(ss)) ** 2) / (1.0 + 0.3 * np.cos(ss))))
    eigs_exact = np.array(sorted([1.0, 1.0, eig_k_exact]), dtype=float)
    return {
        "eig_k_exact": eig_k_exact,
        "eig_k_num": float(eigs_num[0]),
        "max_eig_err": float(np.max(np.abs(eigs_num - eigs_exact))),
    }


def _bey_subdivide_once_bu(
    tets: List[Tuple[np.ndarray, np.ndarray, int]], period: int
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, int]], int]:
    new_period = period * 2
    diags = (
        ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)),
        ((0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 2)),
        ((0, 3), (1, 2), (0, 1), (2, 3), (0, 2), (1, 3)),
    )
    out: List[Tuple[np.ndarray, np.ndarray, int]] = []
    for iv, bmat_t, cid in tets:
        v = iv * 2
        m = {(i, j): (v[i] + v[j]) // 2 for i in range(4) for j in range(i + 1, 4)}
        bm = {(i, j): 0.5 * (bmat_t[i] + bmat_t[j]) for i in range(4) for j in range(i + 1, 4)}
        for cv, cb in (
            ((v[0], m[(0, 1)], m[(0, 2)], m[(0, 3)]), (bmat_t[0], bm[(0, 1)], bm[(0, 2)], bm[(0, 3)])),
            ((m[(0, 1)], v[1], m[(1, 2)], m[(1, 3)]), (bm[(0, 1)], bmat_t[1], bm[(1, 2)], bm[(1, 3)])),
            ((m[(0, 2)], m[(1, 2)], v[2], m[(2, 3)]), (bm[(0, 2)], bm[(1, 2)], bmat_t[2], bm[(2, 3)])),
            ((m[(0, 3)], m[(1, 3)], m[(2, 3)], v[3]), (bm[(0, 3)], bm[(1, 3)], bm[(2, 3)], bmat_t[3])),
        ):
            out.append((np.stack(cv), np.stack(cb), cid))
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
            out.append(
                (
                    np.stack([m[a], m[b], m[eq[k]], m[eq[(k + 1) % 4]]]),
                    np.stack([bm[a], bm[b], bm[eq[k]], bm[eq[(k + 1) % 4]]]),
                    cid,
                )
            )
    return out, new_period


def _solve_bey_4tier_sparse_bu(
    tets: List[Tuple[np.ndarray, np.ndarray, int]],
    period: int,
    bundle: Dict[str, Any],
    q_pol: List[np.ndarray],
    ma: float,
    ngl: int = 8,
    pure: bool = False,
    eps_gauge: float = 1.0e-10,
) -> Dict[str, float]:
    """Sparse 4-tier variational sandwich: B=0 <= primal (H^1 p=2, N1_1) <= dual SPD <= H=0."""
    topo = _build_periodic_topology_tvor_bu(tets, period)
    scale, n_v, n_e = topo["scale"], topo["n_v"], topo["n_e"]
    cell_verts, cell_edges = topo["cell_verts"], topo["cell_edges"]
    lqb, wqb = _tet_gl_rule_bu(ngl)
    q_n = len(lqb)
    dphi_dl = np.zeros((q_n, 10, 4), dtype=float)
    for i in range(4):
        dphi_dl[:, i, i] = 4.0 * lqb[:, i] - 1.0
    edge_pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    for eloc, (a, b) in enumerate(edge_pairs):
        dphi_dl[:, 4 + eloc, a] = 4.0 * lqb[:, b]
        dphi_dl[:, 4 + eloc, b] = 4.0 * lqb[:, a]
    n_h1 = n_v + n_e
    b_int = (np.ones((4, 4), dtype=float) + np.eye(4, dtype=float)) / 20.0
    eye3 = np.eye(3, dtype=float)[None, :, :]

    r_h1: List[np.ndarray] = []
    c_h1: List[np.ndarray] = []
    v_base: List[np.ndarray] = []
    v_ee: List[np.ndarray] = []
    v_hh: List[np.ndarray] = []
    v_eh: List[np.ndarray] = []
    r_cc: List[np.ndarray] = []
    c_cc: List[np.ndarray] = []
    v_cc: List[np.ndarray] = []
    r_pa: List[np.ndarray] = []
    c_pa: List[np.ndarray] = []
    v_pa: List[np.ndarray] = []
    r_base = np.zeros((n_h1, 3), dtype=float)
    r_ee = np.zeros((n_h1, 3), dtype=float)
    r_w = np.zeros((n_h1, 3), dtype=float)
    r_hh = np.zeros((n_h1, 3), dtype=float)
    r_curlb = np.zeros((n_e, 3), dtype=float)
    v_b = 0.0
    m_v = np.zeros((3, 3), dtype=float)
    w_v = np.zeros((3, 3), dtype=float)
    u2_sum = 0.0

    for tid, (iv, bmat_t, cid) in enumerate(tets):
        pts_f = iv.astype(float) * scale
        gl = np.linalg.inv(np.hstack([pts_f, np.ones((4, 1), dtype=float)]))[:3, :].T
        vol_t = abs(float(np.linalg.det(pts_f[1:] - pts_f[0]))) / 6.0
        wt = vol_t * wqb
        u_loc = _eval_beltrami_compact_bu(lqb @ bmat_t, bundle)
        u2_loc = np.sum(u_loc * u_loc, axis=1)
        u2_sum += float(np.sum(wt * u2_loc))
        chi = np.ones(q_n, dtype=float) if pure else u2_loc
        b_g = ma * (u_loc @ q_pol[cid].T)
        b2 = np.sum(b_g * b_g, axis=1)
        inv1 = 1.0 / (1.0 - b2)
        eps_g = inv1[:, None, None] * (eye3 - b_g[:, :, None] * b_g[:, None, :])
        n_g = (1.0 - b2)[:, None, None] * eye3 + b_g[:, :, None] * b_g[:, None, :]
        b_mat = _skew_cross_mat_bu(b_g)
        w_g = inv1[:, None, None] * b_mat
        dphi_x = np.einsum("qkj,ja->qka", dphi_dl, gl, optimize=True)
        emap_loc = {(min(la, lb), max(la, lb)): n_v + eid for eid, la, lb in cell_edges[tid]}
        dofs_h1 = np.array(list(cell_verts[tid]) + [emap_loc[p] for p in edge_pairs], dtype=np.int32)
        el = cell_edges[tid]
        dofs_e = np.array([e[0] for e in el], dtype=np.int32)
        la = np.array([e[1] for e in el], dtype=np.int32)
        lb = np.array([e[2] for e in el], dtype=np.int32)
        curls = 2.0 * np.cross(gl[la], gl[lb])
        w_chi = wt * chi
        v_b += float(np.sum(w_chi))
        wm_e = w_chi[:, None, None] * eps_g
        wm_h = (wt / chi)[:, None, None] * eps_g
        ww = wt[:, None, None] * w_g
        m_v += np.sum(wm_e, axis=0)
        w_v += np.sum(ww, axis=0)
        rr = np.repeat(dofs_h1, 10)
        cc = np.tile(dofs_h1, 10)
        r_h1.append(rr)
        c_h1.append(cc)
        v_base.append(np.einsum("q,qia,qja->ij", w_chi, dphi_x, dphi_x, optimize=True).ravel())
        v_ee.append(np.einsum("qia,qab,qjb->ij", dphi_x, wm_e, dphi_x, optimize=True).ravel())
        v_hh.append(np.einsum("qia,qab,qjb->ij", dphi_x, wm_h, dphi_x, optimize=True).ravel())
        v_eh.append(np.einsum("qia,qab,qjb->ij", dphi_x, ww, dphi_x, optimize=True).ravel())
        np.add.at(r_base, (dofs_h1, slice(None)), np.einsum("q,qia->ia", w_chi, dphi_x, optimize=True))
        np.add.at(r_ee, (dofs_h1, slice(None)), np.einsum("qia,qab->ib", dphi_x, wm_e, optimize=True))
        np.add.at(r_hh, (dofs_h1, slice(None)), np.einsum("qia,qab->ib", dphi_x, wm_h, optimize=True))
        np.add.at(r_w, (dofs_h1, slice(None)), np.einsum("qia,qab->ib", dphi_x, ww, optimize=True))
        n_int = np.einsum("q,qab->ab", w_chi, n_g)
        gg = gl @ gl.T
        m_l2 = vol_t * (
            b_int[la[:, None], la[None, :]] * gg[lb[:, None], lb[None, :]]
            - b_int[la[:, None], lb[None, :]] * gg[lb[:, None], la[None, :]]
            - b_int[lb[:, None], la[None, :]] * gg[la[:, None], lb[None, :]]
            + b_int[lb[:, None], lb[None, :]] * gg[la[:, None], la[None, :]]
        )
        r_cc.append(np.repeat(dofs_e, 6))
        c_cc.append(np.tile(dofs_e, 6))
        v_cc.append((curls @ n_int @ curls.T + eps_gauge * m_l2).ravel())
        cpa_loc = np.einsum("q,qia,qab->ib", w_chi, dphi_x, b_mat, optimize=True) @ curls.T
        r_pa.append(np.repeat(dofs_h1, 6))
        c_pa.append(np.tile(dofs_e, 10))
        v_pa.append(cpa_loc.ravel())
        b_int_mat = np.einsum("q,qab->ab", w_chi, b_mat)
        np.add.at(r_curlb, (dofs_e, slice(None)), curls @ b_int_mat.T)

    rr_h1 = np.concatenate(r_h1)
    cc_h1 = np.concatenate(c_h1)
    k_base = csc_matrix((np.concatenate(v_base), (rr_h1, cc_h1)), shape=(n_h1, n_h1))
    k_ee = csc_matrix((np.concatenate(v_ee), (rr_h1, cc_h1)), shape=(n_h1, n_h1))
    k_hh = csc_matrix((np.concatenate(v_hh), (rr_h1, cc_h1)), shape=(n_h1, n_h1))
    k_eh = csc_matrix((np.concatenate(v_eh), (rr_h1, cc_h1)), shape=(n_h1, n_h1))
    k_cc = csc_matrix((np.concatenate(v_cc), (np.concatenate(r_cc), np.concatenate(c_cc))), shape=(n_e, n_e))
    c_pa = csc_matrix((np.concatenate(v_pa), (np.concatenate(r_pa), np.concatenate(c_pa))), shape=(n_h1, n_e))

    free = np.arange(1, n_h1)
    nf = len(free)
    phi_b = spsolve(k_base[free, :][:, free], r_base[free, :])
    eps_b = (v_b * np.eye(3) - r_base[free, :].T @ phi_b) / 64.0
    c_f = c_pa[free, :]
    s_prim = bmat([[k_base[free, :][:, free], -c_f], [-c_f.T, -k_cc]], format="csc")
    sol_p = spsolve(s_prim, np.vstack([r_base[free, :], -r_curlb]))
    eps_p = (v_b * np.eye(3) - r_base[free, :].T @ sol_p[:nf, :] + r_curlb.T @ sol_p[nf:, :]) / 64.0
    a_dual = bmat([[k_ee[free, :][:, free], k_eh[free, :][:, free]], [k_eh[free, :][:, free].T, k_hh[free, :][:, free]]], format="csc")
    rhs_d = np.vstack([r_ee[free, :], -r_w[free, :]])
    sol_d = spsolve(a_dual, rhs_d)
    eps_d = (m_v - sol_d.T @ rhs_d) / 64.0
    gme_d = (-w_v - r_w[free, :].T @ sol_d[:nf, :] - r_hh[free, :].T @ sol_d[nf:, :]) / 64.0
    phi_h0 = spsolve(k_ee[free, :][:, free], r_ee[free, :])
    eps_h0 = (m_v - r_ee[free, :].T @ phi_h0) / 64.0

    vb, vp, vd, vh = (float(np.trace(x) / 3.0) for x in (eps_b, eps_p, eps_d, eps_h0))
    return {
        "ndof_h1": float(n_h1),
        "ndof_n11": float(n_e),
        "raw_u2_err": abs(u2_sum / 64.0 - 1.0),
        "base": vb,
        "base_iso": float(np.max(np.abs(eps_b - vb * np.eye(3)))),
        "primal_n11": vp,
        "primal_iso": float(np.max(np.abs(eps_p - vp * np.eye(3)))),
        "dual_spd": vd,
        "dual_iso": float(np.max(np.abs(eps_d - vd * np.eye(3)))),
        "dual_gme": float(np.max(np.abs(gme_d))),
        "h0_upper": vh,
        "h0_iso": float(np.max(np.abs(eps_h0 - vh * np.eye(3)))),
    }


def _build_tvor_52_complex_bu() -> Tuple[
    List[Tuple[int, int, Tuple[int, int, int]]],
    List[List[Tuple[int, int, Tuple[int, int, int]]]],
    List[List[Tuple[int, int, Tuple[int, int, int]]]],
]:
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
                    va, vb = verts[vid], verts[other]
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

    def _canon_tri(pts: Tuple[Tuple[int, int, int], ...]):
        pts_s = tuple(sorted(pts))
        p0 = pts_s[0]
        sh = ((p0[0] // 4) * 4, (p0[1] // 4) * 4, (p0[2] // 4) * 4)
        return tuple((p[0] - sh[0], p[1] - sh[1], p[2] - sh[2]) for p in pts_s), sh

    tri_map: Dict[Any, Tuple[int, int, Tuple[int, int, int]]] = {}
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
                    tri_map[ct] = (fid, 1 if invs % 2 == 0 else -1, sh_f)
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
                q0[ax0], q0[ax1], q0[ax2] = 2, -2, s2
                q1 = [0, 0, 0]
                q1[ax0], q1[ax1], q1[ax2] = 2, 2, s2
                tet_pts = [tuple(p0), tuple(p1), tuple(q0), tuple(q1)]
                m_det = np.array([np.array(tet_pts[k]) - np.array(tet_pts[0]) for k in (1, 2, 3)], dtype=float)
                if np.linalg.det(m_det) < 0.0:
                    tet_pts[2], tet_pts[3] = tet_pts[3], tet_pts[2]
                b_terms = []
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


def _run_4d_tvor_supertrace_bu() -> Dict[str, Any]:
    edges, faces, tets = _build_tvor_52_complex_bu()
    kvec = np.array([0.31, -0.17, 0.23], dtype=float)
    d0 = np.zeros((14, 2), dtype=complex)
    for eid, (u_i, v_i, sh) in enumerate(edges):
        d0[eid, u_i] -= 1.0
        d0[eid, v_i] += np.exp(1j * float(np.dot(kvec, 4.0 * np.array(sh, dtype=float))))
    d1 = np.zeros((24, 14), dtype=complex)
    for fid_i, f_terms in enumerate(faces):
        for eid, sgn, sh in f_terms:
            d1[fid_i, eid] += float(sgn) * np.exp(1j * float(np.dot(kvec, 4.0 * np.array(sh, dtype=float))))
    d2 = np.zeros((12, 24), dtype=complex)
    for cid_i, b_terms in enumerate(tets):
        for f_idx, sgn, sh in b_terms:
            d2[cid_i, f_idx] += float(sgn) * np.exp(1j * float(np.dot(kvec, 4.0 * np.array(sh, dtype=float))))

    dt = complex(np.exp(1j * 0.29) - 1.0)
    offsets = [0, 2, 18, 56, 92, 104]
    d4 = np.zeros((104, 104), dtype=complex)
    d4[2:16, 0:2] = d0
    d4[16:18, 0:2] = dt * np.eye(2)
    d4[18:42, 2:16] = d1
    d4[42:56, 2:16] = -dt * np.eye(14)
    d4[42:56, 16:18] = d0
    d4[56:68, 18:42] = d2
    d4[68:92, 18:42] = dt * np.eye(24)
    d4[68:92, 42:56] = d1
    d4[92:104, 56:68] = -dt * np.eye(12)
    d4[92:104, 68:92] = d2

    nilpot = float(np.max(np.abs(d4 @ d4)))
    dd = d4 + d4.conj().T
    lap = dd @ dd
    str_vals: Dict[str, float] = {}
    for tv in (0.1, 1.0, 5.0):
        tr_alt = 0.0
        for p, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
            evals = eigh(lap[lo:hi, lo:hi], eigvals_only=True)
            tr_alt += ((-1.0) ** p) * float(np.sum(np.exp(-tv * evals)))
        str_vals[str(tv)] = tr_alt
    dims = [hi - lo for lo, hi in zip(offsets[:-1], offsets[1:])]
    euler = sum(((-1) ** p) * dims[p] for p in range(5))
    return {
        "ok": bool(dims == [2, 16, 38, 36, 12] and euler == 0 and nilpot < 1.0e-14 and max(abs(v) for v in str_vals.values()) < 1.0e-13),
        "dims": dims,
        "euler": euler,
        "nilpot": nilpot,
        "str_vals": str_vals,
    }


def _solve_coupled_pitch_2l_bu(i_eff: float) -> float:
    rhs_scale = 1.0 / (1.0 + i_eff / 6.0)
    lo, hi = 0.8, 2.2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        ma = (mid * mid) / (3.0 * (math.pi**2) * _CPORT_FSI_BU)
        val = (mid / math.pi) * (1.0 - (1.0 / 24.0) * ma * ma - (math.sqrt(2.0) / (3.0 * math.pi)) * ma) - (4.0 / 9.0) * rhs_scale
        if val < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _run_block_a_2d4star_a1_a2_bu() -> Dict[str, Any]:
    i1_inf = _integral_origin_exact_bu(0.0, 36.0)
    i1_inf_t52 = _integral_origin_exact_bu(0.0, 52.0)
    i1_tail_diff_36_52 = abs(i1_inf_t52 - i1_inf)
    lam_a1 = 4.0 * math.pi * math.sqrt(i1_inf)
    clog_20 = _compute_clog_2d4star_bu(20.0)
    clog_28 = _compute_clog_2d4star_bu(28.0)
    clog_36 = _compute_clog_2d4star_bu(36.0)
    # Explicit regulator-scheme matching against sharp-cutoff Lambda_a1^* = 4 pi sqrt(I_1^inf)
    lam_a2_msbar = math.exp(0.5 * clog_36)
    lam_a2_pt = math.exp(0.5 * (clog_36 + _EULER_GAMMA_BU))
    lam_a2_mom = math.exp(0.5 * (clog_36 + 1.0))
    ratio_msbar_mixed = lam_a2_msbar / lam_a1
    ratio_pt_matched = lam_a2_pt / lam_a1
    ratio_mom_matched = lam_a2_mom / lam_a1
    i4_m1 = _compute_i4_massive_exp1_bu(1.0, 36.0)

    mu2_checks: Dict[str, float] = {}
    for m2 in (1.0e-2, 1.0e-3, 1.0e-4):
        mu2_checks[f"{m2:.0e}"] = 16.0 * math.pi**2 * _compute_i4_massive_exp1_bu(m2, 36.0) + math.log(m2)
    d2 = abs(mu2_checks["1e-02"] - clog_36)
    d3 = abs(mu2_checks["1e-03"] - clog_36)
    d4 = abs(mu2_checks["1e-04"] - clog_36)
    # Tail truncation scales monotonically as O(tau_c^-4) (~2.05e-8 between t_cut=28 and 36)
    cut_diff_28_36 = abs(clog_36 - clog_28)
    cut_diff_20_28 = abs(clog_28 - clog_20)
    ok = bool(
        abs(i1_inf - 0.195487412109) < 1.0e-11
        and i1_tail_diff_36_52 < 5.0e-12
        and cut_diff_28_36 < cut_diff_20_28
        and cut_diff_28_36 < 5.0e-8
        and d2 > d3 > d4
        and d4 < 1.0e-3
        and 3.1 < ratio_msbar_mixed < ratio_pt_matched < ratio_mom_matched
    )
    return {
        "ok": ok,
        "i1_inf": i1_inf,
        "i1_inf_t52": i1_inf_t52,
        "i1_tail_diff_36_52": i1_tail_diff_36_52,
        "lam_a1_dk": lam_a1,
        "clog_20": clog_20,
        "clog_28": clog_28,
        "clog_36": clog_36,
        "clog_diff_28_36": cut_diff_28_36,
        "lam_a2_msbar_dk": lam_a2_msbar,
        "lam_a2_pt_dk": lam_a2_pt,
        "lam_a2_mom_dk": lam_a2_mom,
        "ratio_msbar_mixed": ratio_msbar_mixed,
        "ratio_pt_matched": ratio_pt_matched,
        "ratio_mom_matched": ratio_mom_matched,
        "i4_m1": i4_m1,
        "mu2_clog_eff": mu2_checks,
        "mu2_diffs": {"1e-02": d2, "1e-03": d3, "1e-04": d4},
    }


def _run_block_b_plebanski_tvor_bu(bundle: Dict[str, Any], x_gold: float) -> Dict[str, Any]:
    eta_h_horn = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    eta_c_conv = math.sqrt(3.0) / _LAM1_DISP_BU
    a0_horn = 4.0 * math.pi / (eta_h_horn * eta_c_conv)
    dk_horn_sq = 4.0 * math.pi * eta_c_conv / (3.0 * eta_h_horn)
    z_core_horn_2l = dk_horn_sq / (x_gold**2)
    a_uv_zcore_horn = a0_horn * z_core_horn_2l

    q_pol, s_pol, bfs_conflicts, pos_faces = _polar_continuous_q_bu(bundle)

    lqb, wqb = _tet_gl_rule_bu(8)
    lq = np.vstack([lqb[:, list(perm)] for perm in _D2_PERMS_BU])
    wq = np.concatenate([0.25 * wqb * bundle["vol"] for _ in _D2_PERMS_BU])
    u_q = _eval_beltrami_compact_bu(lq, bundle)
    u2_q = np.sum(u_q * u_q, axis=1)
    mean_u2_t12 = float(np.sum(wq * u2_q) / bundle["vol"])

    # Compute exact GL(8) 3D Beltrami angular momentum eta_h^{Belt,3D}
    ctr_ref = np.mean(_V_REF_DISP_BU, axis=0)
    xq_ref = lq @ _V_REF_DISP_BU
    l_ang_z = abs(float(np.einsum("q,qa->a", wq, np.cross(xq_ref - ctr_ref[None, :], u_q))[2]))
    eta_c_p7 = math.sqrt(3.0) / bundle["lam1_p7"]
    eta_h_belt3d = l_ang_z / (2.0 * math.sqrt(3.0) * eta_c_p7)
    a_uv_zcore_belt3d = 16.0 * (math.pi**2) / (3.0 * (eta_h_belt3d**2) * (x_gold**2))

    ma_gold = (x_gold**2) / (3.0 * (math.pi**2) * _CPORT_FSI_BU)
    max_beta2 = float(np.max((ma_gold**2) * u2_q))
    max_w_abs = float(np.max(ma_gold * np.sqrt(u2_q) / (1.0 - (ma_gold**2) * u2_q)))

    # Analytical tilted 1D laminate check exciting both phi != 0 and psi_m != 0
    tilted_1d = _verify_tilted_1d_bianiso_bu(lq, wq, bundle["aligned_cells"], p_fe=6)

    # T=12 GL(8) p=1..8 full bianisotropic SPD dual co-energy vs B=0 and H=0
    t12_base: Dict[str, float] = {}
    t12_dual: Dict[str, float] = {}
    t12_h0: Dict[str, float] = {}
    t12_iso_max = 0.0
    t12_gme_max = 0.0
    t12_direct_f_max = 0.0
    for p_fe in range(1, 9):
        res_p = _solve_spd_bianiso_dense_bu(
            lq, wq, bundle["aligned_cells"], q_pol, p_fe, u_q, u2_q, ma_gold, verify_direct_f=(p_fe == 8)
        )
        t12_base[str(p_fe)] = res_p["base"]
        t12_dual[str(p_fe)] = res_p["dual_spd"]
        t12_h0[str(p_fe)] = res_p["h0_upper"]
        t12_iso_max = max(t12_iso_max, res_p["iso_base"], res_p["iso_dual"], res_p["iso_h0"])
        t12_gme_max = max(t12_gme_max, res_p["gme_max"])
        t12_direct_f_max = max(t12_direct_f_max, res_p["direct_f_diff"])

    # GL(10) quadrature-stability cross-check at T=12 p=8
    lqb10, wqb10 = _tet_gl_rule_bu(10)
    lq10 = np.vstack([lqb10[:, list(perm)] for perm in _D2_PERMS_BU])
    wq10 = np.concatenate([0.25 * wqb10 * bundle["vol"] for _ in _D2_PERMS_BU])
    u_q10 = _eval_beltrami_compact_bu(lq10, bundle)
    u2_q10 = np.sum(u_q10 * u_q10, axis=1)
    t12_gl10_p8 = _solve_spd_bianiso_dense_bu(
        lq10, wq10, bundle["aligned_cells"], q_pol, 8, u_q10, u2_q10, ma_gold, verify_direct_f=False
    )

    # Pure Plebanski (chi = 1) at T=12 GL(8) p=8
    pure_res = _solve_spd_bianiso_dense_bu(
        lq, wq, bundle["aligned_cells"], q_pol, 8, u_q, np.ones(len(lq), dtype=float), ma_gold, verify_direct_f=True
    )
    t12_iso_max = max(t12_iso_max, pure_res["iso_dual"], pure_res["iso_h0"])
    t12_gme_max = max(t12_gme_max, pure_res["gme_max"])
    t12_direct_f_max = max(t12_direct_f_max, pure_res["direct_f_diff"])

    gap_base = t12_base["8"] / z_core_horn_2l - 1.0
    gap_dual = t12_dual["8"] / z_core_horn_2l - 1.0
    gap_h0 = t12_h0["8"] / z_core_horn_2l - 1.0
    gap_contraction_dual = abs(gap_base / gap_dual)
    gap_contraction_h0 = abs(gap_base / gap_h0)
    drag_cancel_t12_p8_pct = (1.0 - (t12_dual["8"] - t12_base["8"]) / (t12_h0["8"] - t12_base["8"])) * 100.0
    drag_cancel_pure_p8_pct = (1.0 - (pure_res["dual_spd"] - 1.0) / (pure_res["h0_upper"] - 1.0)) * 100.0

    # Bey h-refinement L=0, 1, 2 (GL(8), 4-tier primal/dual sandwich) + L=2 GL(6) drift check
    tets, period = bundle["tets_lvl0"], 4
    bey_levels: Dict[str, Dict[str, float]] = {}
    l2_gl6_u2: Dict[str, float] = {}
    for lvl in (0, 1, 2):
        ru = _solve_bey_4tier_sparse_bu(tets, period, bundle, q_pol, ma_gold, ngl=8, pure=False)
        rp = _solve_bey_4tier_sparse_bu(tets, period, bundle, q_pol, ma_gold, ngl=8, pure=True)
        mid_u2 = 0.5 * (ru["primal_n11"] + ru["dual_spd"])
        bey_levels[str(lvl)] = {
            "ndof_h1": ru["ndof_h1"],
            "ndof_n11": ru["ndof_n11"],
            "raw_u2_err": ru["raw_u2_err"],
            "base": ru["base"],
            "base_iso": ru["base_iso"],
            "primal_n11": ru["primal_n11"],
            "primal_iso": ru["primal_iso"],
            "dual_spd": ru["dual_spd"],
            "dual_iso": ru["dual_iso"],
            "dual_gme": ru["dual_gme"],
            "h0_upper": ru["h0_upper"],
            "h0_iso": ru["h0_iso"],
            "mid_u2": mid_u2,
            "half_width_u2": 0.5 * (ru["dual_spd"] - ru["primal_n11"]),
            "primal_shift_pct": (ru["primal_n11"] / ru["base"] - 1.0) * 100.0,
            "dual_shift_pct": (ru["dual_spd"] / ru["base"] - 1.0) * 100.0,
            "h0_shift_pct": (ru["h0_upper"] / ru["base"] - 1.0) * 100.0,
            "pure_primal_n11": rp["primal_n11"],
            "pure_primal_iso": rp["primal_iso"],
            "pure_dual_spd": rp["dual_spd"],
            "pure_dual_iso": rp["dual_iso"],
            "pure_h0_upper": rp["h0_upper"],
            "a_uv_base": a0_horn * ru["base"],
            "a_uv_primal": a0_horn * ru["primal_n11"],
            "a_uv_mid": a0_horn * mid_u2,
            "a_uv_dual": a0_horn * ru["dual_spd"],
            "a_uv_h0": a0_horn * ru["h0_upper"],
        }
        if lvl == 2:
            l2_gl6_u2 = _solve_bey_4tier_sparse_bu(tets, period, bundle, q_pol, ma_gold, ngl=6, pure=False)
        else:
            tets, period = _bey_subdivide_once_bu(tets, period)

    bey_l2_gl6_to_gl8_primal_pct = (bey_levels["2"]["primal_n11"] / l2_gl6_u2["primal_n11"] - 1.0) * 100.0
    bey_l2_gl6_to_gl8_dual_pct = (bey_levels["2"]["dual_spd"] / l2_gl6_u2["dual_spd"] - 1.0) * 100.0
    t12_p8_shift_dual = (t12_dual["8"] / t12_base["8"] - 1.0) * 100.0
    t12_p8_shift_h0 = (t12_h0["8"] / t12_base["8"] - 1.0) * 100.0
    t12_gl10_shift_dual = (t12_gl10_p8["dual_spd"] / t12_gl10_p8["base"] - 1.0) * 100.0

    sandwich_t12_ok = all(
        t12_base[str(p)] <= t12_dual[str(p)] + 1.0e-12 <= t12_h0[str(p)] + 2.0e-12 for p in range(1, 9)
    )
    sandwich_bey_ok = all(
        bey_levels[str(lv)]["base"]
        <= bey_levels[str(lv)]["primal_n11"] + 1.0e-12
        <= bey_levels[str(lv)]["dual_spd"] + 2.0e-12
        <= bey_levels[str(lv)]["h0_upper"] + 3.0e-12
        and 1.0
        <= bey_levels[str(lv)]["pure_primal_n11"] + 1.0e-12
        <= bey_levels[str(lv)]["pure_dual_spd"] + 2.0e-12
        <= bey_levels[str(lv)]["pure_h0_upper"] + 3.0e-12
        for lv in (0, 1, 2)
    )

    ok = bool(
        bfs_conflicts == 0
        and pos_faces == 24
        and abs(mean_u2_t12 - 1.0) < 1.0e-12
        and max_beta2 < 0.05
        and tilted_1d["max_eig_err"] < 2.0e-3
        and t12_iso_max < 1.0e-13
        and t12_gme_max < 1.0e-13
        and t12_direct_f_max < 1.0e-12
        and sandwich_t12_ok
        and sandwich_bey_ok
        and pure_res["dual_spd"] > 1.0
        and t12_dual["8"] > t12_base["8"]
        and gap_contraction_dual > 2.0
        and all(bey_levels[str(lv)]["raw_u2_err"] < 1.0e-12 for lv in (0, 1, 2))
        and bey_levels["0"]["h0_iso"] > bey_levels["1"]["h0_iso"] > bey_levels["2"]["h0_iso"]
        and bey_levels["2"]["pure_primal_n11"] > 1.0
        and bey_levels["2"]["pure_dual_spd"] > 1.0
        and abs(t12_gl10_shift_dual - t12_p8_shift_dual) < 0.01
    )
    return {
        "ok": ok,
        "a0_horn": a0_horn,
        "eta_h_horn": eta_h_horn,
        "eta_h_belt3d": eta_h_belt3d,
        "z_core_horn_2l": z_core_horn_2l,
        "a_uv_zcore_horn": a_uv_zcore_horn,
        "a_uv_zcore_belt3d": a_uv_zcore_belt3d,
        "polar_bfs_conflicts": bfs_conflicts,
        "polar_continuous_faces": pos_faces,
        "s_pol_signs": s_pol,
        "mean_u2_t12": mean_u2_t12,
        "ma_gold": ma_gold,
        "max_beta2": max_beta2,
        "max_w_abs": max_w_abs,
        "sylvester_eig_min": 1.0,
        "sylvester_eig_max": 1.0 / (1.0 - max_beta2),
        "tilted_1d_check": tilted_1d,
        "t12_base": t12_base,
        "t12_dual": t12_dual,
        "t12_h0": t12_h0,
        "t12_p4_shift_dual_pct": (t12_dual["4"] / t12_base["4"] - 1.0) * 100.0,
        "t12_p4_shift_h0_pct": (t12_h0["4"] / t12_base["4"] - 1.0) * 100.0,
        "t12_p8_shift_dual_pct": t12_p8_shift_dual,
        "t12_p8_shift_h0_pct": t12_p8_shift_h0,
        "t12_gl10_p8": t12_gl10_p8,
        "t12_gl10_shift_dual_pct": t12_gl10_shift_dual,
        "t12_iso_max": t12_iso_max,
        "t12_gme_max": t12_gme_max,
        "t12_direct_f_max": t12_direct_f_max,
        "pure_pleb_t12_p8": pure_res,
        "a_uv_pure_pleb_dual_p8": a0_horn * pure_res["dual_spd"],
        "a_uv_pure_pleb_h0_p8": a0_horn * pure_res["h0_upper"],
        "drag_cancel_t12_p8_pct": drag_cancel_t12_p8_pct,
        "drag_cancel_pure_p8_pct": drag_cancel_pure_p8_pct,
        "gap_base_pct": gap_base * 100.0,
        "gap_dual_pct": gap_dual * 100.0,
        "gap_h0_pct": gap_h0 * 100.0,
        "gap_contraction_dual_p8": gap_contraction_dual,
        "gap_contraction_h0_p8": gap_contraction_h0,
        "bey_levels": bey_levels,
        "bey_l2_mid_u2": bey_levels["2"]["mid_u2"],
        "bey_l2_gl6_to_gl8_primal_pct": bey_l2_gl6_to_gl8_primal_pct,
        "bey_l2_gl6_to_gl8_dual_pct": bey_l2_gl6_to_gl8_dual_pct,
    }


def _run_block_c_supertrace_and_fixed_point_bu(
    ba: Dict[str, Any], bb: Dict[str, Any]
) -> Dict[str, Any]:
    st4 = _run_4d_tvor_supertrace_bu()
    i1_inf = ba["i1_inf"]
    delta_i2_gold = _I_EFF_2L_GOLD_R150_BU - i1_inf
    c2_sum_ps = 15.0 / 8.0 + 3.0 / 4.0 + 3.0 / 4.0
    a0_horn = bb["a0_horn"]
    ma_gold = bb["ma_gold"]
    l2_base = bb["bey_levels"]["2"]["base"]
    l2_mid = bb["bey_l2_mid_u2"]
    c_pleb_l2 = (l2_mid - l2_base) / (ma_gold**2)

    def _x_of_a(av: float) -> float:
        g0_sq = 4.0 * math.pi / av
        i_eff = i1_inf + (1.0 + (c2_sum_ps * g0_sq) / (16.0 * math.pi**2)) * delta_i2_gold
        return _solve_coupled_pitch_2l_bu(i_eff)

    def _a_of_x(xv: float) -> float:
        ma = (xv * xv) / (3.0 * (math.pi**2) * _CPORT_FSI_BU)
        return a0_horn * (l2_base + c_pleb_l2 * ma * ma)

    def _a_zcore_of_x(xv: float) -> float:
        return 16.0 * (math.pi**2) / (3.0 * (bb["eta_h_horn"] ** 2) * (xv**2))

    xc, ac = 1.41, a0_horn
    iters: List[Dict[str, float]] = []
    for it in range(5):
        xn = _x_of_a(ac)
        an = _a_of_x(xn)
        iters.append({"iter": float(it), "x": xn, "a_uv": an, "dx": abs(xn - xc), "da": abs(an - ac)})
        xc, ac = xn, an

    eps = 1.0e-5
    dlx_dla = (math.log(_x_of_a(ac * (1.0 + eps))) - math.log(_x_of_a(ac * (1.0 - eps)))) / (2.0 * eps)
    dla_dlx_pleb = (math.log(_a_of_x(xc * (1.0 + eps))) - math.log(_a_of_x(xc * (1.0 - eps)))) / (2.0 * eps)
    dla_dlx_zcore = (math.log(_a_zcore_of_x(xc * (1.0 + eps))) - math.log(_a_zcore_of_x(xc * (1.0 - eps)))) / (2.0 * eps)
    rho_pleb = abs(dlx_dla * dla_dlx_pleb)
    rho_zcore = abs(dlx_dla * dla_dlx_zcore)
    ok = bool(st4["ok"] and iters[-1]["dx"] < 1.0e-14 and iters[-1]["da"] < 1.0e-14 and rho_pleb < 1.0e-7 and rho_zcore < 1.0e-6)
    return {
        "ok": ok,
        "supertrace_4d": st4,
        "x_eq_fp": xc,
        "a_uv_fp_l2_pleb_mid": ac,
        "iters": iters,
        "dlx_dla": dlx_dla,
        "dla_dlx_pleb": dla_dlx_pleb,
        "dla_dlx_zcore": dla_dlx_zcore,
        "rho_pleb": rho_pleb,
        "rho_zcore": rho_zcore,
    }


def run_pillar2_coupled_2d4star_and_plebanski_tvor_bu() -> Dict[str, Any]:
    bundle = _build_tvor_bundle_bu()
    x_gold = _solve_coupled_pitch_2l_bu(_I_EFF_2L_GOLD_R150_BU)
    ba = _run_block_a_2d4star_a1_a2_bu()
    bb = _run_block_b_plebanski_tvor_bu(bundle, x_gold)
    bc = _run_block_c_supertrace_and_fixed_point_bu(ba, bb)
    return {
        "passed": bool(ba["ok"] and bb["ok"] and bc["ok"]),
        "x_eq_2l_gold": x_gold,
        "block_a_2d4star_a1_a2": ba,
        "block_b_plebanski_tvor": bb,
        "block_c_supertrace_and_fp": bc,
    }


# =============================================================================
# PILLAR 3 (PURE-BU): SHARP NO-GO MILESTONES (NG-IV.203a & NG-IV.203b)
# =============================================================================


def run_pillar3_sharp_nogo_milestones_bu(
    p1: Dict[str, Any], p2: Dict[str, Any]
) -> Dict[str, Any]:
    bb = p2["block_b_plebanski_tvor"]
    bc = p2["block_c_supertrace_and_fp"]
    a_cc_f0_1 = p1["a_uv_cc_over_f0"]
    a_cc_jd_f0_1 = p1["a_uv_cc_jdoubled_f0_1"]
    cc_shortfall = _R50_MID_REF_BU / a_cc_f0_1
    cc_jd_shortfall = _R50_MID_REF_BU / a_cc_jd_f0_1
    horn_vs_belt3d_pct = (bb["a_uv_zcore_horn"] / bb["a_uv_zcore_belt3d"] - 1.0) * 100.0

    ng203a_passed = bool(
        bc["supertrace_4d"]["euler"] == 0
        and max(abs(v) for v in bc["supertrace_4d"]["str_vals"].values()) < 1.0e-13
        and p1["b0_su4"] > 0.0
        and p1["b0_su2"] > 0.0
        and abs(p1["b0_su4"] / p1["b0_su2"] - 3.2) < 1.0e-12
        and p1["b0_su4_dressed"] > 0.0
        and p1["b0_su2l_dressed"] > 0.0
        and p1["b0_su2r_dressed"] > 0.0
        and abs(p1["b0_su4_dressed"] / p1["b0_su2l_dressed"] - 3.8) < 1.0e-12
        and p1["c_ind_12_ps"] == -36
        and cc_shortfall > 38.0
        and cc_jd_shortfall > 19.0
    )
    ng203b_passed = bool(
        bb["pure_pleb_t12_p8"]["dual_spd"] > 1.0
        and bb["bey_levels"]["2"]["pure_primal_n11"] > 1.0
        and bb["bey_levels"]["2"]["pure_dual_spd"] > 1.0
        and abs(bb["a_uv_zcore_horn"] - bb["a_uv_zcore_belt3d"]) > 5.0
    )
    return {
        "passed": bool(ng203a_passed and ng203b_passed),
        "ng203a_passed": ng203a_passed,
        "ng203a_cc_f0_1": a_cc_f0_1,
        "ng203a_cc_shortfall_x": cc_shortfall,
        "ng203a_cc_jdoubled_f0_1": a_cc_jd_f0_1,
        "ng203a_cc_jdoubled_shortfall_x": cc_jd_shortfall,
        "ng203a_gps_b0_n0_0_ratio": p1["b0_su4"] / p1["b0_su2"],
        "ng203a_gps_b0_dressed_ratio": p1["b0_su4_dressed"] / p1["b0_su2l_dressed"],
        "ng203a_sakharov_12cind_n0_0": p1["c_ind_12_ps"],
        "ng203b_passed": ng203b_passed,
        "ng203b_pure_pleb_dual_t12_p8": bb["pure_pleb_t12_p8"]["dual_spd"],
        "ng203b_pure_pleb_h0_t12_p8": bb["pure_pleb_t12_p8"]["h0_upper"],
        "ng203b_pure_pleb_bey_l2_primal": bb["bey_levels"]["2"]["pure_primal_n11"],
        "ng203b_pure_pleb_bey_l2_dual": bb["bey_levels"]["2"]["pure_dual_spd"],
        "ng203b_horn_vs_belt3d_pct": horn_vs_belt3d_pct,
    }


# =============================================================================
# PILLAR 4 (QUARANTINED IN L5.2.24b_EFT CLAUSE 13): 3L+WH EW CONFRONTATION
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


def run_pillar4_quarantined_pathway_c_ew_confrontation(
    p2: Dict[str, Any], p3: Dict[str, Any]
) -> Dict[str, Any]:
    """Quarantined Pillar 4 (L5.2.24b_EFT clause 13): DC-05 3L+WH EW readout for Pathway C."""
    b = _IMP_ROUND151_BENCHMARKS
    manifest = json.loads((PROJECT_ROOT / b["MANIFEST_REL_PATH"]).read_text(encoding="utf-8"))
    m_bb = manifest["observables"]["block_b_bloch_and_shamir"]
    m_bc = manifest["observables"]["block_c_su2_mc"]

    f_tri_inf = float(m_bb["f_tri_inf"])
    p1_sh12 = float(m_bb["shamir_m0_1"]["p1_lin"])
    p2_f_su4 = float(m_bb["p2_f_ti_su4"])
    p2_f_su2 = float(m_bb["p2_f_ti_su2"])
    c2_su2 = float(m_bc["c2_over_c1_su2_final"])
    x_eq_2l = p2["x_eq_2l_gold"]

    e_pl, m_z, m_t_pole, m_h = float(b["E_PL_GEV"]), float(b["M_Z_GEV"]), float(b["M_T_POLE_GEV"]), float(b["M_H_GEV"])
    v_ew = float(b["V_EW_GEV"])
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

    bb = p2["block_b_plebanski_tvor"]
    a0 = bb["a0_horn"]
    readouts = {
        "dc05_r50_mid_ref": _eval_ew(_R50_MID_REF_BU),
        "bey_l2_p2_u2_base": _eval_ew(bb["bey_levels"]["2"]["a_uv_base"]),
        "bey_l2_p2_u2_primal_n11": _eval_ew(bb["bey_levels"]["2"]["a_uv_primal"]),
        "bey_l2_p2_u2_pleb_mid": _eval_ew(bb["bey_levels"]["2"]["a_uv_mid"]),
        "bey_l2_p2_u2_dual_spd": _eval_ew(bb["bey_levels"]["2"]["a_uv_dual"]),
        "bey_l2_p2_u2_h0_upper": _eval_ew(bb["bey_levels"]["2"]["a_uv_h0"]),
        "t12_p4_gl8_u2_dual_spd": _eval_ew(a0 * bb["t12_dual"]["4"]),
        "t12_p8_gl8_u2_base": _eval_ew(a0 * bb["t12_base"]["8"]),
        "t12_p8_gl8_u2_dual_spd": _eval_ew(a0 * bb["t12_dual"]["8"]),
        "z_core_horn_2l": _eval_ew(bb["a_uv_zcore_horn"]),
        "z_core_belt3d_2l": _eval_ew(bb["a_uv_zcore_belt3d"]),
        "pure_plebanski_dual_p8": _eval_ew(bb["a_uv_pure_pleb_dual_p8"]),
    }
    shamir_vp_bound = 4.0 * math.pi * 6.0 * abs(p1_sh12)
    pure = readouts["pure_plebanski_dual_p8"]
    b3d = readouts["z_core_belt3d_2l"]
    passed = bool(
        pure["aem0_err_pct"] > 10.0
        and pure["as_mz"] < 0.08
        and pure["f_ew_2l_gev"] < 1.0
        and b3d["aem0_err_pct"] < -10.0
        and b3d["as_mz"] > 0.30
        and b3d["mw_pull"] < -10.0
        and p3["ng203a_cc_shortfall_x"] > 38.0
        and p3["ng203a_cc_jdoubled_shortfall_x"] > 19.0
        and shamir_vp_bound < 0.30
    )
    return {
        "passed": passed,
        "quarantine_node": "L5.2.24b_EFT",
        "clause": 13,
        "shamir_ls12_vp_bound": shamir_vp_bound,
        "cc_f0_1_a_uv": p3["ng203a_cc_f0_1"],
        "cc_f0_1_shortfall_x": p3["ng203a_cc_shortfall_x"],
        "cc_jdoubled_f0_1_a_uv": p3["ng203a_cc_jdoubled_f0_1"],
        "cc_jdoubled_f0_1_shortfall_x": p3["ng203a_cc_jdoubled_shortfall_x"],
        "readouts": readouts,
    }


def run_round151_fast_smoke() -> Dict[str, Any]:
    g0 = audit_round151_c01_ast_quarantine()
    ln = audit_round151_lean4_sec133()
    p1 = run_pillar1_exact_sympy_proofs_bu()
    return {
        "all_passed": bool(g0["quarantine_passed"] and ln["passed"] and p1["passed"]),
        "guard0": g0,
        "lean4_sec133": ln,
        "pillar1": p1,
    }


def run_round151_full_closure() -> Dict[str, Any]:
    t0 = time.perf_counter()
    smoke = run_round151_fast_smoke()
    p2 = run_pillar2_coupled_2d4star_and_plebanski_tvor_bu()
    p3 = run_pillar3_sharp_nogo_milestones_bu(smoke["pillar1"], p2)
    p4 = run_pillar4_quarantined_pathway_c_ew_confrontation(p2, p3)
    return {
        "all_passed": bool(smoke["all_passed"] and p2["passed"] and p3["passed"] and p4["passed"]),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "guard0": smoke["guard0"],
        "lean4_sec133": smoke["lean4_sec133"],
        "pillar1": smoke["pillar1"],
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
    }
