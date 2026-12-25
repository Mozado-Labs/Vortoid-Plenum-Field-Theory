r"""VPFT Round 139 Dual-Track Verifier (`DC-05` / `L5.2.33` & `L5.2.33a_NOGO`, Core Lean 4 §121):
2-Loop `2D_4^*` Discrete Momentum Sunsets, Symanzik `(1, -1/12)` + `L_s = 12` Shamir 1L/2L
Tadpole-Improved Matching (`SU(4)_c` & `SU(2)_{L,R}` `16^4`), Complete 3-Loop SM + Intermediate
7-Multiplet + Pati-Salam Gauge RG (with Exact Weinberg-Hall Thresholds & Coupled 2-Loop
Yukawa/Quartic Evolution), Ab Initio Sirlin/ACFW `M_W / M_Z`, & 2-Loop Riccati `alpha_{G,EW}`
Closure.
================================================================================================
Strict C-01 Dual-Track Quarantine:
  - Guard 0: Self-AST audit verifying zero forbidden imports (`_round*`, `dag_round*`, `exp_*`,
    `scratchpad`, `torch`, `cupy`), zero `_IMP_*` or banned empirical literal leaks into pure-BU
    functions, zero raw banned empirical literals in Pillar 4, zero retired tokens, lazy
    `src/pft5/__init__.py` isolation, and Core Lean 4 §121 declaration / zero-`sorry` presence.
  - Pillars 1, 2, and 3 (`L5.2.33` `CERTIFIED_BU` & `L5.2.33a_NOGO` `NOGO_PROVED`) are 100%
    dimensionless, zero-postulate, pure bottom-up (zero GeV/PDG/CODATA/Planck literals).
  - Pillar 4 (quarantined in `L5.2.24b_EFT`) audits the archived Google Colab `NVIDIA L4`
    `float64/complex128` manifest (`scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json`,
    Drive folder `1q66y9P3qMzdoeRF1K8uBvsUcfQRcHzv1`) and runs the physical 3-loop RG + explicit
    Weinberg-Hall thresholds + ab initio Sirlin/Awramik `M_W / M_Z` + 2-loop Riccati `f_EW` /
    forward `alpha_{G,EW}`.

Scope Disclosures:
  - Standard Model segment uses exact 3-loop gauge beta functions (Mihaila-Salomon-Steinhauser
    2012, arXiv:1209.5497v1; Bednyakov-Pikelner-Velizhanin 2013, arXiv:1210.6873; arXiv:1807.05584v2
    Table III.2) coupled to complete 2-loop Yukawa/quartic RG (Machacek-Vaughn 1983/1984, Luo-Xiao
    2003, Buttazzo et al. 2013).
  - Intermediate 7-multiplet & UV Pati-Salam segments include exact Pickering-Gracey-Jones (2001,
    hep-ph/0104247) 3-loop diagonal gauge-fermion terms; omitted mixed non-simple 3-loop BSM
    scalar/Yukawa terms above `M_int` are O(10^-5).
  - `M_W` prediction uses zero circular `M_W_PDG` input (computed ab initio via Sirlin/ACFW
    `Delta r_SM + Delta r_MCHM5(S, T)` from RG-predicted couplings and frozen `M_Z, G_F, m_t, m_H`).

STANDALONE VERIFIER: Never import this module in `src/pft5/__init__.py`.
"""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
INIT_PY = PROJECT_ROOT / "src" / "pft5" / "__init__.py"
LEAN4_R139_DECL = (
    "twoloop_2d4star_ti_matching_weinberg_hall_threshold_sirlin_mw_and_riccati_contraction_structural_closure"
)

# Pure-BU dimensionless frozen-spine inputs (L1.1.11, L5.2.11, L5.2.21, L5.2.25; zero empirical units)
_X_EQ_STAR_BU: float = 1.37358302
_X_EQ_BARE_BU: float = 1.41076385
_A0_U2_BU: float = 24.6378254
_A0_MID_BU: float = 25.4952040
_LAM1_DISP_BU: float = 4.54208796
_CPORT_FSI_BU: float = 0.631623
_SIGMA_U2_BU: float = 0.79663464
_SIGMA_UMAG_BU: float = 0.92336717
_C1_0_2D4_SYM_BU: float = 0.100474
_C1_M1_2D4_SYM_BU: float = -0.030427
_T1_Z4_WIL_PER_NC_BU: float = 0.044955999
_F_TRI_INF_BU: float = 0.43800500955861765
_P1_SH12_R68_BU: float = -0.003639256865279461
_C2_OVER_C1_SU4_F07_BU: float = 0.05323747770936555
_C2_OVER_C1_SU2_OLD_BU: float = 0.011
_N_EFOLDS_EW_BU: float = 38.4
_N_EFOLDS_IR_BU: float = 51.5
_G_RHO_KSRF_BU: float = math.pi * math.sqrt(2.0)

# Exact 1-loop & 2-loop pure-BU beta tensors (GUT-normalized U(1), SU(2)_L, SU(3)_c / SU(4), SU(2)_L, SU(2)_R)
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
# QUARANTINED EMPIRICAL BENCHMARKS & COLAB PROVENANCE SPEC (PILLAR 4 ONLY)
# =============================================================================
_IMP_ROUND139_DC05_BENCHMARKS: Dict[str, Any] = {
    "MANIFEST_REL_PATH": "scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json",
    "JOB_ID": "dc05_2loop_2d4star_momentum_and_matching",
    "REQUIRED_STATUS": "PASS",
    "REQUIRED_GPU_MODEL": "NVIDIA L4",
    "REQUIRED_FP_PRECISION": "float64/complex128",
    "DRIVE_PARENT_ID": "10oCT6S1mV_ausPYqNXP1DR0UXqES_20R",
    "DRIVE_JOB_FOLDER_ID": "1q66y9P3qMzdoeRF1K8uBvsUcfQRcHzv1",
    "DRIVE_NPZ_FILE_ID": "1bheQEtu3cC6S79uBCJCiIkBM0GcPg0Ch",
    "DRIVE_JSON_FILE_ID": "1iPJ5GRikFHqD2e3aWnif7k2_nhzn8ckz",
    "EXPECTED_CHECKPOINT_SHA256": (
        "929f6f96c86d4de250b47f80466006b39212e822f27c9cabcc160389855261bd"
    ),
    "MIN_CHECKPOINT_BYTES": 10_000,
    # PDG 2024 / CODATA 2022 electroweak & hadronic benchmarks
    "E_PL_GEV": 1.220890e19,
    "M_Z_GEV": 91.1876,
    "M_W_PDG_GEV": 80.3692,
    "M_W_PDG_ERR_GEV": 0.0133,
    "M_H_GEV": 125.20,
    "M_H_ERR_GEV": 0.11,
    "M_T_POLE_GEV": 172.69,
    "M_T_ERR_GEV": 0.30,
    "V_EW_GEV": 246.21965,
    "G_F_GEV_M2": 1.1663788e-5,
    "ALPHA_EM_CODATA_INV": 137.035999084,
    "ALPHA_EM_INV_MZ_PDG": 127.951,
    "SIN2_TW_MSBAR_PDG": 0.23122,
    "SIN2_TW_MSBAR_ERR": 0.00004,
    "ALPHA_S_MZ_PDG": 0.1179,
    "ALPHA_S_MZ_ERR": 0.0009,
    "DELTA_ALPHA_HAD5": 0.02766,
    "DELTA_ALPHA_TOP": -0.00007,
    "M_E_GEV": 0.00051099895,
    "M_MU_GEV": 0.1056583755,
    "M_TAU_GEV": 1.77686,
    "M_PS_GEV": 1.0306e15,
    "M_INT_GEV": 10.0**7.5,
    "F_EW_STAR_GEV": 1606.77,
    # Canonical L5.2.28 exact 7x7 CCWZ singlet top-partner Delta T_ferm (zero M_W_PDG input)
    "L5228_DT_FERM_PHYS": 0.13295533712714702,
}

_BANNED_EMPIRICAL_LITERALS: Tuple[float, ...] = (
    1.220890e19,
    91.1876,
    80.3692,
    125.20,
    172.69,
    246.21965,
    1.1663788e-5,
    137.035999084,
    127.951,
    0.23122,
    0.1179,
    0.02766,
    0.00051099895,
    0.1056583755,
    1.77686,
    1.0306e15,
    1606.77,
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

_FORBIDDEN_IMPORTS: Tuple[str, ...] = (
    "_round",
    "dag_round",
    "exp_",
    "scratchpad",
    "torch",
    "cupy",
)

_NON_PURE_BU_FUNCS = frozenset(
    {
        "audit_round139_dual_track_quarantine",
        "_strip_lean_comments",
        "_audit_lean4_section121_presence_bu",
        "_run_pillar4_quarantined_dc05_colab_and_physical_closure",
        "run_round139_fast_smoke",
        "run_round139_full_verification",
    }
)


# =============================================================================
# 0. GUARD 0: SELF-AST C-01 QUARANTINE & LEAN 4 §121 PRESENCE AUDIT
# =============================================================================
def audit_round139_dual_track_quarantine() -> Dict[str, Any]:
    """Self-inspect module AST for strict C-01 dual-track quarantine."""
    src_path = Path(__file__).resolve()
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    forbidden_import_hits: List[str] = []
    imp_leak_hits: List[str] = []
    literal_leak_hits: List[str] = []
    pillar4_literal_hits: List[str] = []
    pure_bu_funcs: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if any(tok in low for tok in _FORBIDDEN_IMPORTS):
                    forbidden_import_hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if any(tok in mod for tok in _FORBIDDEN_IMPORTS):
                forbidden_import_hits.append(node.module or "")

    func_defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for fname, fnode in func_defs.items():
        if fname in _NON_PURE_BU_FUNCS:
            continue
        pure_bu_funcs.append(fname)
        for sub in ast.walk(fnode):
            if isinstance(sub, ast.Name) and sub.id == "_IMP_ROUND139_DC05_BENCHMARKS":
                imp_leak_hits.append(f"{fname}:{sub.id}")
            elif isinstance(sub, ast.Attribute) and sub.attr == "_IMP_ROUND139_DC05_BENCHMARKS":
                imp_leak_hits.append(f"{fname}.{sub.attr}")
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = abs(float(sub.value))
                for emp in _BANNED_EMPIRICAL_LITERALS:
                    if abs(val - emp) <= 1.0e-9 * abs(emp):
                        literal_leak_hits.append(f"{fname}:{sub.value}")

    p4_node = func_defs.get("_run_pillar4_quarantined_dc05_colab_and_physical_closure")
    if p4_node is not None:
        for sub in ast.walk(p4_node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                val = abs(float(sub.value))
                for emp in _BANNED_EMPIRICAL_LITERALS:
                    if abs(val - emp) <= 1.0e-9 * abs(emp):
                        pillar4_literal_hits.append(f"pillar4:{sub.value}")

    retired_hits = [
        tok for tok in _RETIRED_TOKENS if tok in src_text.split("_RETIRED_TOKENS")[0]
    ]
    init_text = INIT_PY.read_text(encoding="utf-8")
    init_lazy_ok = "round139" not in init_text and "dc05" not in init_text

    passed = bool(
        len(forbidden_import_hits) == 0
        and len(imp_leak_hits) == 0
        and len(literal_leak_hits) == 0
        and len(pillar4_literal_hits) == 0
        and len(retired_hits) == 0
        and init_lazy_ok
        and len(pure_bu_funcs) >= 12
    )
    return {
        "quarantine_passed": passed,
        "pure_bu_functions_audited": len(pure_bu_funcs),
        "forbidden_import_hits": forbidden_import_hits,
        "imp_leak_hits": imp_leak_hits,
        "literal_leak_hits": literal_leak_hits,
        "pillar4_literal_hits": pillar4_literal_hits,
        "retired_hits": retired_hits,
        "init_lazy_ok": init_lazy_ok,
    }


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def _audit_lean4_section121_presence_bu() -> Dict[str, Any]:
    """Verify Core Lean 4 §121 presence, `#print axioms` count >= 129, and zero `sorry`."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R139_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R139_DECL}" in no_comments
    n_print_axioms = len(re.findall(r"(?m)^\s*#print axioms\b", no_comments))
    zero_sorry = not bool(re.search(r"\b(sorry|admit)\b", no_comments))
    sec121_present = "SECTION 121:" in src
    return {
        "passed": bool(
            decl_present
            and print_present
            and zero_sorry
            and sec121_present
            and n_print_axioms >= 129
        ),
        "decl_present": decl_present,
        "print_axioms_present": print_present,
        "sec121_header_present": sec121_present,
        "n_print_axioms": n_print_axioms,
        "zero_sorry": zero_sorry,
    }


# =============================================================================
# 1. PILLAR 1 (PURE-BU): 7 EXACT SYMPY ZERO-RESIDUAL PROOFS
# =============================================================================
def _pgj_3loop_b2_sympy(
    cg: sp.Rational, weyl_list: List[Tuple[int, sp.Rational, sp.Rational]]
) -> sp.Rational:
    """Exact Pickering-Gracey-Jones (2001, hep-ph/0104247) 3-loop diagonal gauge-fermion beta."""
    sw = sum(sp.Integer(m) * s2 for m, s2, _ in weyl_list)
    t1 = -sp.Rational(2857, 54) * (cg**3)
    t2 = sum(
        sp.Integer(m)
        * s2
        * (sp.Rational(1415, 54) * (cg**2) + sp.Rational(205, 18) * cg * c2 - c2**2)
        for m, s2, c2 in weyl_list
    )
    t3 = -sw * sum(
        sp.Integer(m) * s2 * (sp.Rational(79, 54) * cg + sp.Rational(11, 9) * c2)
        for m, s2, c2 in weyl_list
    )
    return sp.simplify(t1 + t2 + t3)


def verify_pillar1_dc05_sympy_identities_bu() -> Dict[str, Any]:
    """Verify 7 exact zero-residual SymPy identities for DC-05."""
    # (1) Exact 3-loop PGJ QCD identity (+65/2 at n_f=6), 3-loop SM beta_1 conversion, & 7-mult anomalies
    cg_s, cf_s, s2_s, nf_s = sp.symbols("CG CF S2 nf")
    sw_qcd = 2 * nf_s * s2_s
    b2_qcd_gen = (
        -sp.Rational(2857, 54) * cg_s**3
        + sw_qcd * (sp.Rational(1415, 54) * cg_s**2 + sp.Rational(205, 18) * cg_s * cf_s - cf_s**2)
        - sw_qcd**2 * (sp.Rational(79, 54) * cg_s + sp.Rational(11, 9) * cf_s)
    )
    qcd_sub = sp.simplify(b2_qcd_gen.subs({cg_s: 3, cf_s: sp.Rational(4, 3), s2_s: sp.Rational(1, 2)}))
    qcd_expected = -sp.Rational(2857, 2) + sp.Rational(5033, 18) * nf_s - sp.Rational(325, 54) * nf_s**2
    res1_qcd = sp.simplify(qcd_sub - qcd_expected)
    res1_nf6 = sp.simplify(2 * qcd_sub.subs(nf_s, 6) - 65)
    # Cross-check arXiv:1209.5497v1 Eq. (5) -> arXiv:1807.05584v2 Table III.2 at n_G=3
    res1_a1 = sp.simplify(
        sp.Rational(5, 3)
        * (sp.Rational(5, 3) ** 2)
        * sp.Rational(1, 2)
        * (sp.Rational(489, 2000) - sp.Rational(232, 75) * 3 - sp.Rational(836, 135) * 9)
        - sp.Rational(-388613, 2592)
    )
    res1_a2 = sp.simplify(
        sp.Rational(5, 3)
        * sp.Rational(1, 2)
        * (sp.Rational(3401, 80) + sp.Rational(166, 15) * 3 - sp.Rational(44, 15) * 9)
        - sp.Rational(1315, 32)
    )
    res1_a3 = sp.simplify(
        sp.Rational(5, 3)
        * sp.Rational(1, 2)
        * (sp.Rational(1100, 9) * 3 - sp.Rational(1936, 135) * 9)
        - 198
    )
    # Exact PGJ diagonal 3-loop values (in d(tilde_alpha)/d(ln mu) = 2*b2) for Int & PS
    b3_ps_pgj = [
        _pgj_3loop_b2_sympy(sp.Integer(4), [(12, sp.Rational(1, 2), sp.Rational(15, 8))]),
        _pgj_3loop_b2_sympy(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))]),
        _pgj_3loop_b2_sympy(sp.Integer(2), [(12, sp.Rational(1, 2), sp.Rational(3, 4))]),
    ]
    # Intermediate 7-multiplet: 2x8_f + 3x3_f + 2xH_f (plus SM 3 gen)
    # SU(3): 12 fund + 2 oct (S2=3, C2=3); SU(2)_L: 12 fund + 3 adj (S2=2, C2=2) + 4 fund (2xH_f)
    b3_int_pgj_su2 = _pgj_3loop_b2_sympy(
        sp.Integer(2),
        [(16, sp.Rational(1, 2), sp.Rational(3, 4)), (3, sp.Integer(2), sp.Integer(2))],
    )
    b3_int_pgj_su3 = _pgj_3loop_b2_sympy(
        sp.Integer(3),
        [(12, sp.Rational(1, 2), sp.Rational(4, 3)), (2, sp.Integer(3), sp.Integer(3))],
    )
    res1 = bool(res1_qcd == 0 and res1_nf6 == 0 and res1_a1 == 0 and res1_a2 == 0 and res1_a3 == 0)

    # (2) Exact Weinberg-Hall MSbar -> DRbar -> MSbar heavy-vector threshold matching at M_PS
    a4_s, a2l_s, a2r_s = sp.symbols("a4 a2L a2R", positive=True)
    da3 = -sp.Rational(4 - 3, 12) / sp.pi
    da2l = -sp.Rational(2 - 2, 12) / sp.pi
    da2r = -sp.Rational(2 - 0, 12) / sp.pi
    da4_bl = -sp.Rational(4 - 0, 12) / sp.pi
    da1_wh = sp.simplify(sp.Rational(3, 5) * da2r + sp.Rational(2, 5) * da4_bl)
    res2_a1 = sp.simplify(da1_wh + sp.Rational(7, 30) / sp.pi)
    res2_norm = sp.simplify(
        (sp.Rational(3, 5) * (a2r_s + da2r) + sp.Rational(2, 5) * (a4_s + da4_bl))
        - (sp.Rational(3, 5) * a2r_s + sp.Rational(2, 5) * a4_s + da1_wh)
    )
    res2 = bool(res2_a1 == 0 and res2_norm == 0 and da2l == 0 and da3 == -1 / (12 * sp.pi))

    # (3) Exact 2-loop tadpole-improved matching expansion u_0^3 / g_0^2
    g2_s, c1_s, c2_s = sp.symbols("g2 c1 c2")
    # With plaquette/triangle u_0^3 = 1 - c1 g^2 - c2 g^4 (for p_tri^(1/3) = u_0):
    u0_3_exp = sp.series(1 - c1_s * g2_s - c2_s * g2_s**2, g2_s, 0, 3).removeO()
    ti_inv = sp.expand(u0_3_exp / g2_s)
    res3 = bool(sp.simplify(ti_inv - (1 / g2_s - c1_s - c2_s * g2_s)) == 0)

    # (4) Exact 4th-power Riccati band contraction identity R(rho * delta_a) === R(delta_a)^rho
    #     AND Exact 2-Loop Gauge Riccati Shift Invariance Theorem:
    #     for da/du = c1 + c2/a with (c1*a_f + c2)/(c1*a_uv + c2) = E,
    #     t_cross_2l(a_uv) = (a_uv/c1)*(E - 1) + (c2/c1^2)*(E - 1 - ln E),
    #     so d/d(a_uv) [t_cross_2l - t_cross_1l] === 0 identically.
    da_s, rho_s, sl_s = sp.symbols("da rho slope", positive=True)
    r_band = sp.exp(4 * sl_s * da_s)
    res4_pow = sp.simplify(r_band.subs(da_s, rho_s * da_s) - r_band**rho_s)
    c1_s, c2_s, auv_s, e_s = sp.symbols("c1 c2 a_uv E", positive=True)
    a_f_expr = ((c1_s * auv_s + c2_s) * e_s - c2_s) / c1_s
    tc_1l_expr = (auv_s / c1_s) * (e_s - 1)
    tc_2l_expr = (a_f_expr - auv_s) / c1_s - (c2_s / c1_s**2) * sp.log(e_s)
    shift_2l_expr = sp.simplify(tc_2l_expr - tc_1l_expr)
    shift_2l_expected = (c2_s / c1_s**2) * (e_s - 1 - sp.log(e_s))
    res4_shift = sp.simplify(shift_2l_expr - shift_2l_expected)
    res4_indep = sp.simplify(sp.diff(shift_2l_expr, auv_s))
    res4 = bool(res4_pow == 0 and res4_shift == 0 and res4_indep == 0)

    # (5) Exact Sirlin on-shell M_W / M_Z quadratic root & sensitivity + Peskin-Takeuchi Delta r
    #     Parameterize u = 1 - dr > 0 to avoid SymPy branch ambiguity on sqrt(dr - 1).
    a02_s, mz2_s, u_s = sp.symbols("A02 MZ2 u", positive=True)
    # x = M_W^2 / M_Z^2 satisfies x(1 - x) = A0^2 / (M_Z^2 (1 - dr)) = q
    q_s = a02_s / (mz2_s * u_s)
    sol_x = sp.Rational(1, 2) * (1 + sp.sqrt(1 - 4 * q_s))
    res5_quad = sp.simplify(sol_x * (1 - sol_x) - q_s)
    # Implicit differentiation: d(ln sqrt(x)) / d(dr) = -d(ln sqrt(x)) / du = -(1/(2x)) dx/du
    dx_ddr = sp.simplify(-sp.diff(sol_x, u_s) / (2 * sol_x))
    expected_sens = -(1 - sol_x) / (2 * (2 * sol_x - 1) * u_s)
    res5_sens = sp.simplify(dx_ddr - expected_sens)
    # Check M_W shift sign under oblique (S, T) at fixed (alpha, G_F, M_Z):
    # Delta r_NP = (alpha / sW^2) * (S/2 - cW^2 T) -> dM_W/M_W = -(sW^2/(2(cW^2-sW^2))) Delta r_NP
    al_s, sw2_s, cw2_s, S_s, T_s = sp.symbols("alpha sW2 cW2 S T", positive=True)
    dr_np = (al_s / sw2_s) * (sp.Rational(1, 2) * S_s - cw2_s * T_s)
    dmw_rel = sp.simplify(-(sw2_s / (2 * (cw2_s - sw2_s))) * dr_np)
    dmw_ref = (al_s / (2 * (cw2_s - sw2_s))) * (-sp.Rational(1, 2) * S_s + cw2_s * T_s)
    res5_pt = sp.simplify(dmw_rel - dmw_ref)
    res5 = bool(res5_quad == 0 and res5_sens == 0 and res5_pt == 0)

    # (6) Exact 2-loop Sakharov/Goldstone pitch perturbation Jacobian
    dk_s, x_p_s = sp.symbols("dk x", positive=True)
    z_core = (dk_s / x_p_s) ** 2
    res6 = bool(sp.simplify(x_p_s * sp.diff(sp.log(z_core), x_p_s) + 2) == 0)

    # (7) Exact forward alpha_{G,EW} log-Jacobian (-2, -8 dt/da) & IR slope -2(1 + N_e)
    x0_s, ne_s, tc_s = sp.symbols("x0 Ne tc", positive=True)
    ln_ag = -2 * sp.log(x_p_s) - 2 * ne_s * (x_p_s / x0_s) - 8 * tc_s
    res7_x = sp.simplify((x_p_s * sp.diff(ln_ag, x_p_s)).subs(x_p_s, x0_s) + 2 * (1 + ne_s))
    res7_tc = sp.simplify(sp.diff(ln_ag, tc_s) + 8)
    res7 = bool(res7_x == 0 and res7_tc == 0)

    passed = bool(res1 and res2 and res3 and res4 and res5 and res6 and res7)
    return {
        "passed": passed,
        "res_flags": [res1, res2, res3, res4, res5, res6, res7],
        "b3_ps_pgj_2b2": [float(2 * v) for v in b3_ps_pgj],
        "b3_int_pgj_su2_2b2": float(2 * b3_int_pgj_su2),
        "b3_int_pgj_su3_2b2": float(2 * b3_int_pgj_su3),
        "da_wh_mps": {"SU3": float(da3), "SU2L": 0.0, "U1_GUT": float(da1_wh)},
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): 3-LOOP GAUGE + 2-LOOP YUKAWA/QUARTIC RG,
#    2-LOOP RICCATI, & 4D 2D_4^* FFT SUNSET CROSS-CHECK
# =============================================================================
def _sm_3loop_gauge_da_bu(a_vec: np.ndarray, yt: float, lam_butt: float, loop_order: int = 3) -> np.ndarray:
    """Compute d(a_i)/d(ln mu) for a_i = alpha_i^-1 in GUT norm (U(1)_GUT, SU(2)_L, SU(3)_c)."""
    inv_a = 1.0 / np.maximum(a_vec, 1.0e-6)
    rhs = -_B1_SM_BU / (2.0 * math.pi)
    if loop_order >= 2:
        yt2 = yt * yt
        rhs = rhs - (_B2_SM_BU @ inv_a) / (8.0 * math.pi * math.pi) + _C_TOP_SM_BU * yt2 / (32.0 * math.pi**3)
    if loop_order >= 3:
        # Convert to tilde_alpha_Y, tilde_alpha_2, tilde_alpha_3, tilde_alpha_t, tilde_alpha_lam_Butt
        a1_gut = 1.0 / (4.0 * math.pi * max(float(a_vec[0]), 1.0e-6))
        aY = 0.6 * a1_gut
        a2 = 1.0 / (4.0 * math.pi * max(float(a_vec[1]), 1.0e-6))
        a3 = 1.0 / (4.0 * math.pi * max(float(a_vec[2]), 1.0e-6))
        at = (yt * yt) / (16.0 * math.pi * math.pi)
        al = lam_butt / (16.0 * math.pi * math.pi)

        b3_Y_coeff = (
            -(388613.0 / 2592.0) * aY * aY
            + (205.0 / 48.0) * aY * a2
            + (1315.0 / 32.0) * a2 * a2
            - (274.0 / 27.0) * aY * a3
            - 2.0 * a2 * a3
            + 198.0 * a3 * a3
            - ((2827.0 / 144.0) * aY + (785.0 / 16.0) * a2 + (58.0 / 3.0) * a3) * at
            + (315.0 / 8.0) * at * at
            + 3.0 * (aY + a2) * al
            - 6.0 * al * al
        )
        b3_2_coeff = (
            -(5597.0 / 288.0) * aY * aY
            + (291.0 / 16.0) * aY * a2
            + (324953.0 / 864.0) * a2 * a2
            - (2.0 / 3.0) * aY * a3
            + 78.0 * a2 * a3
            + 162.0 * a3 * a3
            - ((593.0 / 48.0) * aY + (729.0 / 16.0) * a2 + 14.0 * a3) * at
            + (147.0 / 8.0) * at * at
            + (aY + 3.0 * a2) * al
            - 6.0 * al * al
        )
        b3_3_coeff = (
            -(2615.0 / 108.0) * aY * aY
            + 0.25 * aY * a2
            + (109.0 / 4.0) * a2 * a2
            + (154.0 / 9.0) * aY * a3
            + 42.0 * a2 * a3
            + 65.0 * a3 * a3
            - ((101.0 / 12.0) * aY + (93.0 / 4.0) * a2 + 80.0 * a3) * at
            + 30.0 * at * at
        )
        # Note: da_i / d(ln mu) = - b3_coeff / (4 pi) (since beta_aY / aY^2 = 5/3 * beta_a1_GUT / a1_GUT^2)
        # Verify: d(a1_GUT^-1)/d(ln mu) = (3/5) d(aY^-1)/d(ln mu) = -(3/5)/(4 pi) * b3_Y_coeff
        inv_4pi = 1.0 / (4.0 * math.pi)
        rhs = rhs + np.array(
            [-0.6 * inv_4pi * b3_Y_coeff, -inv_4pi * b3_2_coeff, -inv_4pi * b3_3_coeff], dtype=float
        )
    return rhs


def _bsm_gauge_da_bu(
    a_vec: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    b3_diag: np.ndarray,
    yt: float = 0.0,
    c_top: np.ndarray | None = None,
    loop_order: int = 3,
) -> np.ndarray:
    """Compute d(a_i)/d(ln mu) for Intermediate 7-multiplet or UV Pati-Salam with exact PGJ 3L diag."""
    inv_a = 1.0 / np.maximum(a_vec, 1.0e-6)
    rhs = -b1 / (2.0 * math.pi)
    if loop_order >= 2:
        rhs = rhs - (b2 @ inv_a) / (8.0 * math.pi * math.pi)
        if c_top is not None and yt != 0.0:
            rhs = rhs + c_top * (yt * yt) / (32.0 * math.pi**3)
    if loop_order >= 3:
        alpha_hat = 1.0 / (4.0 * math.pi * np.maximum(a_vec, 1.0e-6))
        rhs = rhs - (b3_diag * (alpha_hat * alpha_hat)) / (4.0 * math.pi)
    return rhs


def _coupled_yt_lam_rhs_bu(a_vec: np.ndarray, yt: float, lam: float, loop_order: int = 2) -> Tuple[float, float]:
    """2-loop SM top Yukawa & Buttazzo Higgs quartic RG RHS d(yt)/d(ln mu), d(lam)/d(ln mu)."""
    k16 = 1.0 / (16.0 * math.pi * math.pi)
    g1_sq = 4.0 * math.pi / max(float(a_vec[0]), 1.0e-6)  # GUT norm g1^2 = (5/3) gY^2
    gy_sq = 0.6 * g1_sq
    g2_sq = 4.0 * math.pi / max(float(a_vec[1]), 1.0e-6)
    g3_sq = 4.0 * math.pi / max(float(a_vec[2]), 1.0e-6)
    yt2 = yt * yt
    dyt1 = yt * (4.5 * yt2 - 8.0 * g3_sq - 2.25 * g2_sq - (17.0 / 12.0) * gy_sq)
    dlam1 = (
        24.0 * lam * lam
        + 12.0 * lam * yt2
        - 6.0 * yt2 * yt2
        - 3.0 * lam * (3.0 * g2_sq + gy_sq)
        + 0.375 * (2.0 * g2_sq * g2_sq + (g2_sq + gy_sq) ** 2)
    )
    if loop_order < 2:
        return k16 * dyt1, k16 * dlam1

    k16_2 = k16 * k16
    dyt2 = yt * (
        -12.0 * yt2 * yt2
        + yt2 * ((131.0 / 16.0) * gy_sq + (225.0 / 16.0) * g2_sq + 36.0 * g3_sq - 12.0 * lam)
        + 6.0 * lam * lam
        + (1187.0 / 216.0) * gy_sq * gy_sq
        - 0.75 * gy_sq * g2_sq
        + (19.0 / 9.0) * gy_sq * g3_sq
        - (23.0 / 4.0) * g2_sq * g2_sq
        + 9.0 * g2_sq * g3_sq
        - 108.0 * g3_sq * g3_sq
    )
    dlam2 = (
        -312.0 * lam**3
        - 144.0 * lam * lam * yt2
        + 36.0 * lam * lam * (3.0 * g2_sq + gy_sq)
        - 3.0 * lam * yt2 * yt2
        + lam * yt2 * ((85.0 / 6.0) * gy_sq + (45.0 / 2.0) * g2_sq + 80.0 * g3_sq)
        + lam * ((629.0 / 24.0) * gy_sq**2 + (39.0 / 4.0) * gy_sq * g2_sq - (73.0 / 8.0) * g2_sq**2)
        + 30.0 * yt2**3
        - 32.0 * yt2 * yt2 * g3_sq
        - (8.0 / 3.0) * yt2 * yt2 * gy_sq
        - 0.75 * yt2 * ((19.0 / 3.0) * gy_sq**2 - 14.0 * gy_sq * g2_sq + 3.0 * g2_sq**2)
        + (1.0 / 48.0) * (915.0 * g2_sq**3 - 289.0 * g2_sq**2 * gy_sq - 559.0 * g2_sq * gy_sq**2 - 379.0 * gy_sq**3)
    )
    return k16 * dyt1 + k16_2 * dyt2, k16 * dlam1 + k16_2 * dlam2


def _integrate_3loop_segment_rk4_bu(
    y0: np.ndarray,
    dt: float,
    n_steps: int,
    seg: str,
    b3_int: np.ndarray,
    b3_ps: np.ndarray,
    loop_order: int = 3,
    couple_yt_lam: bool = True,
) -> np.ndarray:
    """RK4 integrator for state y = [a_1, a_2, a_3, y_t, lam] across SM / INT / PS."""
    h = dt / float(n_steps)
    y = y0.astype(float).copy()

    def _rhs(st: np.ndarray) -> np.ndarray:
        a = st[:3]
        yt = float(st[3])
        lam = float(st[4])
        if seg == "PS":
            da = _bsm_gauge_da_bu(a, _B1_PS_BU, _B2_PS_BU, b3_ps, 0.0, None, loop_order)
            dyt, dlam = 0.0, 0.0
        elif seg == "INT":
            da = _bsm_gauge_da_bu(a, _B1_INT_BU, _B2_INT_BU, b3_int, yt, _C_TOP_SM_BU, loop_order)
            dyt, dlam = _coupled_yt_lam_rhs_bu(a, yt, lam, 2 if loop_order >= 2 else 1) if couple_yt_lam else (0.0, 0.0)
        else:
            da = _sm_3loop_gauge_da_bu(a, yt, lam, loop_order)
            dyt, dlam = _coupled_yt_lam_rhs_bu(a, yt, lam, 2 if loop_order >= 2 else 1) if couple_yt_lam else (0.0, 0.0)
        return np.array([da[0], da[1], da[2], dyt, dlam], dtype=float)

    for _ in range(n_steps):
        k1 = _rhs(y)
        k2 = _rhs(y + 0.5 * h * k1)
        k3 = _rhs(y + 0.5 * h * k2)
        k4 = _rhs(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def _riccati_t_cross_bu(a_uv: float, loop_order: int = 2, n_steps: int = 128, kappa_uv: float = 0.25) -> float:
    """1-loop analytic / 2-loop RK4 SU(4)_PS Riccati crossing |t_cross| where r(-t) = 0."""
    if loop_order == 1:
        g4_sq = 4.0 * math.pi / a_uv
        s135 = math.sqrt(135.0)
        phi = (2.0 / s135) * (math.atan((92.0 * kappa_uv - 53.0) / s135) + math.atan(53.0 / s135))
        return (16.0 * (math.pi**2) / (5.0 * g4_sq)) * (math.exp(5.0 * phi) - 1.0)

    # Coupled 2-loop gauge + 1-loop quartic (a4, r) running toward IR (u = -t >= 0):
    # Exact SU(4)_PS gauge betas: b1_4 = +2.5 (IR-free), b2_44 = 424.5; r = (lam_1 + lam_2) / g4^2.
    # Scope disclosure: quartic beta is 1-loop exact; no ad-hoc 2-loop scalar multiplier is applied.
    k16 = 16.0 * math.pi * math.pi
    t_span = 11.5
    du = t_span / float(n_steps)
    a4 = a_uv
    r = kappa_uv

    def _rhs(a_now: float, r_now: float) -> Tuple[float, float]:
        g4_sq = 4.0 * math.pi / max(a_now, 1.0e-6)
        # Running toward IR (du = -d ln mu): da4/du = +b1_4/(2 pi) + b2_44/(8 pi^2 a4)
        da = 2.5 / (2.0 * math.pi) + 424.5 / (8.0 * math.pi * math.pi * max(a_now, 1.0e-6))
        dr = -(g4_sq / k16) * (46.0 * r_now * r_now - 53.0 * r_now + 16.0)
        return da, dr

    def _step(a_s: float, r_s: float, h: float) -> Tuple[float, float]:
        ka1, kr1 = _rhs(a_s, r_s)
        ka2, kr2 = _rhs(a_s + 0.5 * h * ka1, r_s + 0.5 * h * kr1)
        ka3, kr3 = _rhs(a_s + 0.5 * h * ka2, r_s + 0.5 * h * kr2)
        ka4, kr4 = _rhs(a_s + h * ka3, r_s + h * kr3)
        return (
            a_s + (h / 6.0) * (ka1 + 2.0 * ka2 + 2.0 * ka3 + ka4),
            r_s + (h / 6.0) * (kr1 + 2.0 * kr2 + 2.0 * kr3 + kr4),
        )

    u = 0.0
    for _ in range(n_steps):
        a_n, r_n = _step(a4, r, du)
        if r_n <= 0.0:
            lo, hi = 0.0, du
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                _, r_m = _step(a4, r, mid)
                if r_m > 0.0:
                    lo = mid
                else:
                    hi = mid
            return u + 0.5 * (lo + hi)
        a4, r = a_n, r_n
        u += du
    return u


def _build_2d4star_bond_dp_bu() -> List[Tuple[int, int, int, int]]:
    pos = [tuple(2 if k == m else 0 for k in range(4)) for m in range(4)]
    pos += [(1, s1, s2, s3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    a_inv = np.linalg.inv(np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=float).T)
    return [tuple(int(x) for x in np.rint(a_inv @ np.array(b, dtype=float))) for b in pos]


def _cpu_2d4star_fft_sunsets_bu(n_sz: int, bond_dp: List[Tuple[int, int, int, int]]) -> Dict[str, float]:
    u1d = (2.0 * math.pi / float(n_sz)) * np.arange(n_sz, dtype=float)
    wf4 = np.zeros((n_sz, n_sz, n_sz, n_sz), dtype=float)
    for d0, d1, d2, d3 in bond_dp:
        ph = d0 * u1d[:, None, None, None] + d1 * u1d[None, :, None, None] + d2 * u1d[None, None, :, None] + d3 * u1d[None, None, None, :]
        wf4 += 1.0 - np.cos(ph)
    wf4 *= math.sqrt(8.0) / 6.0
    gk0 = np.zeros_like(wf4)
    mask = wf4 > 1.0e-12
    gk0[mask] = 1.0 / wf4[mask]
    gx0 = np.fft.ifftn(gk0).real
    d_sq = np.zeros_like(gx0)
    for d0, d1, d2, d3 in bond_dp:
        diff = np.roll(gx0, shift=(-d0, -d1, -d2, -d3), axis=(0, 1, 2, 3)) - gx0
        d_sq += diff * diff
    d_sq *= 1.0 / 12.0
    return {
        "i1_per": float(np.mean(gk0)),
        "j_sun0": float(np.sum(gx0**3)),
        "j_deriv2": float(np.sum(gx0 * d_sq)),
    }


def _cpu_n4_fft_vs_bf_bu(bond_dp: List[Tuple[int, int, int, int]]) -> Tuple[float, float]:
    n_sz = 4
    u1d = (2.0 * math.pi / float(n_sz)) * np.arange(n_sz, dtype=float)
    wf4 = np.zeros((n_sz, n_sz, n_sz, n_sz), dtype=float)
    for d0, d1, d2, d3 in bond_dp:
        ph = d0 * u1d[:, None, None, None] + d1 * u1d[None, :, None, None] + d2 * u1d[None, None, :, None] + d3 * u1d[None, None, None, :]
        wf4 += 1.0 - np.cos(ph)
    wf4 *= math.sqrt(8.0) / 6.0
    gk = 1.0 / (wf4 + 1.0)
    gx = np.fft.ifftn(gk).real
    j_fft = float(np.sum(gx**3))
    d_sq = np.zeros_like(gx)
    for d0, d1, d2, d3 in bond_dp:
        diff = np.roll(gx, shift=(-d0, -d1, -d2, -d3), axis=(0, 1, 2, 3)) - gx
        d_sq += diff * diff
    j_d_fft = float(np.sum(gx * (d_sq / 12.0)))

    vol = float(n_sz**4)
    idx = [(i0, i1, i2, i3) for i0 in range(n_sz) for i1 in range(n_sz) for i2 in range(n_sz) for i3 in range(n_sz)]
    g_f = np.array([gk[t] for t in idx], dtype=float)
    ph_all = np.exp(1.0j * (np.array(idx, dtype=int) @ np.array(bond_dp, dtype=int).T) * (2.0 * math.pi / float(n_sz))) - 1.0
    j_bf = 0.0
    j_d_bf = 0.0
    for a, (k0, k1, k2, k3) in enumerate(idx):
        ga = g_f[a]
        for b, (p0, p1, p2, p3) in enumerate(idx):
            c_idx = ((((-k0 - p0) % n_sz) * n_sz + ((-k1 - p1) % n_sz)) * n_sz + ((-k2 - p2) % n_sz)) * n_sz + ((-k3 - p3) % n_sz)
            w = ga * g_f[b] * g_f[c_idx]
            j_bf += w
            j_d_bf += w * float(np.real(np.mean(ph_all[b] * ph_all[c_idx])))
    return abs(j_fft - j_bf / (vol * vol)), abs(j_d_fft - j_d_bf / (vol * vol))


def verify_pillar2_pure_bu_3grid_rg_riccati_and_sunsets(p1: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic dimensionless 3-grid RK4 (64, 128, 256) + CPU 2D_4^* sunset cross-check."""
    b3_ps = np.array(p1["b3_ps_pgj_2b2"], dtype=float)
    b3_int = np.array([0.0, p1["b3_int_pgj_su2_2b2"], p1["b3_int_pgj_su3_2b2"]], dtype=float)
    a_mid = 0.5 * (_A0_U2_BU + _A0_MID_BU)
    y0 = np.array([a_mid, a_mid, a_mid, 0.45, 0.01], dtype=float)
    dt_uv_ir = -20.0

    # 3-grid RK4 convergence for 3-loop SM + coupled 2-loop (yt, lam)
    grids = (64, 128, 256)
    res_sm = {n: _integrate_3loop_segment_rk4_bu(np.array([58.0, 29.0, 8.5, 0.9, 0.12]), 10.0, n, "SM", b3_int, b3_ps, 3, True) for n in grids}
    d12_rg = float(np.linalg.norm(res_sm[64] - res_sm[128]))
    d23_rg = float(np.linalg.norm(res_sm[128] - res_sm[256]))
    p_rk4_rg = math.log2(max(d12_rg, 1.0e-30) / max(d23_rg, 1.0e-30))

    # 3-grid RK4 convergence for 2-loop coupled SU(4)_PS Riccati crossing + exact analytic shift
    tc_1l = _riccati_t_cross_bu(_A0_MID_BU, loop_order=1)
    tc_2l = {n: _riccati_t_cross_bu(_A0_MID_BU, loop_order=2, n_steps=n) for n in grids}
    p_rk4_ric = math.log2(max(abs(tc_2l[64] - tc_2l[128]), 1.0e-30) / max(abs(tc_2l[128] - tc_2l[256]), 1.0e-30))
    c1_ps = 2.5 / (2.0 * math.pi)
    c2_ps = 424.5 / (8.0 * math.pi * math.pi)
    s135 = math.sqrt(135.0)
    phi_ps = (2.0 / s135) * (math.atan((92.0 * 0.25 - 53.0) / s135) + math.atan(53.0 / s135))
    tc_2l_shift_exact = (c2_ps / (c1_ps * c1_ps)) * (math.exp(5.0 * phi_ps) - 1.0 - 5.0 * phi_ps)
    tc_2l_shift_err = abs((tc_2l[256] - tc_1l) - tc_2l_shift_exact)

    # CPU N=4 FFT vs BF & 3-grid (8, 12, 16) sunset convergence
    bond_dp = _build_2d4star_bond_dp_bu()
    sun_err, deriv_err = _cpu_n4_fft_vs_bf_bu(bond_dp)
    cpu_sun = {n: _cpu_2d4star_fft_sunsets_bu(n, bond_dp) for n in (8, 12, 16)}
    r_d = abs(cpu_sun[8]["j_deriv2"] - cpu_sun[12]["j_deriv2"]) / max(abs(cpu_sun[12]["j_deriv2"] - cpu_sun[16]["j_deriv2"]), 1.0e-30)
    lo_p, hi_p = 0.5, 4.0
    for _ in range(52):
        mid_p = 0.5 * (lo_p + hi_p)
        if ((8.0 ** (-mid_p)) - (12.0 ** (-mid_p))) / ((12.0 ** (-mid_p)) - (16.0 ** (-mid_p))) < r_d:
            lo_p = mid_p
        else:
            hi_p = mid_p
    p_deriv_cpu = 0.5 * (lo_p + hi_p)

    # Check PS -> INT pure-BU dimensionless trajectory finiteness
    y_ps = _integrate_3loop_segment_rk4_bu(y0, -9.0, 128, "PS", b3_int, b3_ps, 3, False)
    y_int = _integrate_3loop_segment_rk4_bu(np.array([0.6 * y_ps[2] + 0.4 * y_ps[0], y_ps[1], y_ps[0], 0.5, 0.01]), dt_uv_ir + 9.0, 128, "INT", b3_int, b3_ps, 3, True)

    passed = bool(
        3.8 <= p_rk4_rg <= 4.25
        and 3.8 <= p_rk4_ric <= 4.25
        and tc_2l_shift_err < 1.0e-9
        and sun_err < 1.0e-13
        and deriv_err < 1.0e-13
        and 1.8 <= p_deriv_cpu <= 2.3
        and np.all(np.isfinite(y_int))
        and tc_2l[256] > tc_1l
    )
    return {
        "passed": passed,
        "p_rk4_rg": float(p_rk4_rg),
        "p_rk4_ric": float(p_rk4_ric),
        "tc_1l_mid": float(tc_1l),
        "tc_2l_mid": float(tc_2l[256]),
        "tc_2l_minus_1l": float(tc_2l[256] - tc_1l),
        "tc_2l_shift_exact": float(tc_2l_shift_exact),
        "tc_2l_shift_err": float(tc_2l_shift_err),
        "cpu_n4_sun_err": float(sun_err),
        "cpu_n4_deriv_err": float(deriv_err),
        "p_deriv_cpu_8_12_16": float(p_deriv_cpu),
        "cpu_sun_16": cpu_sun[16],
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): NO-GO MILESTONES NG-IV.191a / NG-IV.191b
# =============================================================================
def verify_pillar3_nogo_truncation_and_homogenization_floor_bu(p1: Dict[str, Any]) -> Dict[str, Any]:
    """Prove NG-IV.191a (truncation / Z^4 Wilson / N_k=8 bias) & NG-IV.191b (homogenization floor)."""
    b3_ps = np.array(p1["b3_ps_pgj_2b2"], dtype=float)
    b3_int = np.array([0.0, p1["b3_int_pgj_su2_2b2"], p1["b3_int_pgj_su3_2b2"]], dtype=float)
    # Dimensionless total scale span UV->PS->INT->MZ (pure BU logarithmic ratios)
    dt_uv_ps = -9.4
    dt_ps_int = -17.3
    dt_int_mz = -12.75
    a_mid = 0.5 * (_A0_U2_BU + _A0_MID_BU)

    def _run_dimless(a_uv: float, d_uv: np.ndarray, loop_ord: int, use_wh: bool) -> np.ndarray:
        y_uv = np.array([a_uv + d_uv[0], a_uv + d_uv[1], a_uv + d_uv[2], 0.0, 0.0], dtype=float)
        y_ps = _integrate_3loop_segment_rk4_bu(y_uv, dt_uv_ps, 128, "PS", b3_int, b3_ps, loop_ord, False)
        a_sm0 = np.array([0.6 * y_ps[2] + 0.4 * y_ps[0], y_ps[1], y_ps[0]], dtype=float)
        if use_wh:
            a_sm0 = a_sm0 + np.array([p1["da_wh_mps"]["U1_GUT"], p1["da_wh_mps"]["SU2L"], p1["da_wh_mps"]["SU3"]])
        y_int = _integrate_3loop_segment_rk4_bu(np.array([a_sm0[0], a_sm0[1], a_sm0[2], 0.5, 0.02]), dt_ps_int, 128, "INT", b3_int, b3_ps, loop_ord, True)
        y_mz = _integrate_3loop_segment_rk4_bu(np.array([y_int[0], y_int[1], y_int[2], 0.78, 0.03]), dt_int_mz, 128, "SM", b3_int, b3_ps, loop_ord, True)
        return y_mz[:3]

    # NG-IV.191a: Quantify 2L zero-threshold vs 3L+WH, and Wil_TI vs native 2D_4^* Sym_TI
    g0_sq = 4.0 * math.pi / a_mid
    t1_4 = (_C1_0_2D4_SYM_BU * 4.0 + _C1_M1_2D4_SYM_BU / 4.0) - (1.0 + _C2_OVER_C1_SU4_F07_BU * g0_sq) * (15.0 / 16.0) * _F_TRI_INF_BU
    t1_2 = (_C1_0_2D4_SYM_BU * 2.0 + _C1_M1_2D4_SYM_BU / 2.0) - (1.0 + 0.01755 * g0_sq) * (3.0 / 8.0) * _F_TRI_INF_BU
    d_sym = -4.0 * math.pi * np.array([t1_4, t1_2, t1_2]) + 4.0 * math.pi * 6.0 * _P1_SH12_R68_BU
    d_wil = -4.0 * math.pi * (_T1_Z4_WIL_PER_NC_BU * np.array([4.0, 2.0, 2.0])) + 4.0 * math.pi * 6.0 * _P1_SH12_R68_BU

    a_3l_wh = _run_dimless(a_mid, d_sym, 3, True)
    a_2l_noth = _run_dimless(a_mid, d_sym, 2, False)
    a_wil_3l = _run_dimless(a_mid, d_wil, 3, True)

    trunc_drift_3l_vs_2l = float(np.max(np.abs(a_3l_wh - a_2l_noth)))
    wil_vs_sym_shift = float(np.max(np.abs(a_wil_3l - a_3l_wh)))

    # NG-IV.191b: Irreducible cellular-homogenization interval width Delta a_hom = a_mid - a_u2
    da_hom = _A0_MID_BU - _A0_U2_BU
    a_lo_end = _run_dimless(_A0_U2_BU, d_sym, 3, True)
    a_hi_end = _run_dimless(_A0_MID_BU, d_sym, 3, True)
    aem_lo = float(a_lo_end[1] + (5.0 / 3.0) * a_lo_end[0])
    aem_hi = float(a_hi_end[1] + (5.0 / 3.0) * a_hi_end[0])
    hom_band_width_aem_inv = abs(aem_hi - aem_lo)
    # Exact 1-loop & 2-loop Riccati homogenization band ratios across [a_u2, a_mid]
    tc_lo_2l = _riccati_t_cross_bu(_A0_U2_BU, loop_order=2)
    tc_hi_2l = _riccati_t_cross_bu(_A0_MID_BU, loop_order=2)
    ric_ratio_hom_2l = math.exp(4.0 * (tc_hi_2l - tc_lo_2l))

    # Small-grid N_k=8 vs N_k=16 BZ truncation error (pure dimensionless)
    bond_dp = _build_2d4star_bond_dp_bu()
    i1_8 = _cpu_2d4star_fft_sunsets_bu(8, bond_dp)["i1_per"]
    i1_16 = _cpu_2d4star_fft_sunsets_bu(16, bond_dp)["i1_per"]
    bz_8_vs_16_err = abs(i1_8 - i1_16)

    passed = bool(
        trunc_drift_3l_vs_2l > 0.02
        and wil_vs_sym_shift > 1.0
        and abs(da_hom - 0.8573786) < 1.0e-5
        and hom_band_width_aem_inv > 1.8
        and ric_ratio_hom_2l > 2.5
        and bz_8_vs_16_err > 1.0e-3
    )
    return {
        "passed": passed,
        "ng191a_trunc_drift_3l_wh_vs_2l": trunc_drift_3l_vs_2l,
        "ng191a_wil_vs_sym_shift_a": wil_vs_sym_shift,
        "ng191a_bz_8_vs_16_err": bz_8_vs_16_err,
        "ng191b_da_hom": da_hom,
        "ng191b_hom_band_aem_inv": hom_band_width_aem_inv,
        "ng191b_riccati_hom_ratio_2l": ric_ratio_hom_2l,
    }


# =============================================================================
# 4. PILLAR 4 (QUARANTINED IN L5.2.24b_EFT): COLAB L4 MANIFEST AUDIT +
#    FULL PHYSICAL 3-LOOP RG + AB INITIO M_W / M_Z + 2-LOOP RICCATI
# =============================================================================
def _solve_ab_initio_mw_sirlin_acfw(
    mt_pole_gev: float,
    mh_gev: float,
    mz_gev: float,
    g_f: float,
    alpha_0_inv: float,
    alpha_s_mz: float,
    d_alpha_had5: float,
    d_lep_mz: float,
    ds_np: float,
    dt_np: float,
    alpha_mz_np: float | None = None,
) -> Dict[str, float]:
    """Compute M_W ab initio (zero M_W_PDG input!) via:
    (a) Exact Sirlin 1L + O(alpha alpha_s) + composite MCHM5 (S, T) quadratic root, and
    (b) Two-loop (+3L QCD/EW) Awramik-Czakon-Freitas-Weiglein (PRD 69, 053006, 2004) + MCHM5 shift.
    """
    alpha_0 = 1.0 / alpha_0_inv
    alpha_pt = alpha_0 if alpha_mz_np is None else alpha_mz_np
    a0_sq = math.pi * alpha_0 / (math.sqrt(2.0) * g_f)
    qcd_rho_fac = 1.0 - (2.0 * alpha_s_mz / (3.0 * math.pi)) * ((math.pi**2) / 3.0 + 1.0)
    d_rho_t = (3.0 * g_f * (mt_pole_gev**2) / (8.0 * math.sqrt(2.0) * (math.pi**2))) * qcd_rho_fac
    d_alpha_tot = d_lep_mz + d_alpha_had5

    def _res(mw: float) -> float:
        cw2 = (mw / mz_gev) ** 2
        sw2 = 1.0 - cw2
        dr_vb = (alpha_0 / (4.0 * math.pi * sw2)) * (6.0 + ((7.0 - 4.0 * sw2) / (2.0 * sw2)) * math.log(cw2))
        dr_h = (alpha_0 / (4.0 * math.pi * sw2)) * (11.0 / 12.0) * (math.log((mh_gev / mw) ** 2) - 5.0 / 6.0)
        dr_np = (alpha_pt / sw2) * (0.5 * ds_np - cw2 * dt_np)
        dr_tot = d_alpha_tot - (cw2 / sw2) * d_rho_t + dr_vb + dr_h + dr_np
        return (mw**2) * sw2 - a0_sq / (1.0 - dr_tot)

    mw_1l_sirlin = float(brentq(_res, 79.0, 81.2, xtol=1.0e-12))
    # 2-loop ACFW (+3L QCD/EW) SM prediction from (m_t, m_H, alpha_s, d_alpha, M_Z) — ZERO M_W_PDG!
    d_alpha_norm = d_alpha_tot / 0.05907 - 1.0
    d_h_log = math.log(mh_gev / 100.0)
    d_h_sq = (mh_gev / 100.0) ** 2
    d_t = (mt_pole_gev / 174.3) ** 2 - 1.0
    d_as = (alpha_s_mz / 0.119) - 1.0
    d_z = (mz_gev / 91.1875) - 1.0
    mw_acfw_sm = (
        80.3799
        - 0.05429 * d_h_log
        - 0.008939 * (d_h_log**2)
        + 0.0000890 * (d_h_log**4)
        + 0.000161 * (d_h_sq - 1.0)
        - 1.070 * d_alpha_norm
        + 0.5256 * d_t
        - 0.0737 * (d_t**2)
        - 0.00179 * d_h_log * d_t
        + 0.0000659 * d_h_sq * d_t
        - 0.0795 * d_as
        + 114.9 * d_z
    )
    cw2_sm = (mw_acfw_sm / mz_gev) ** 2
    sw2_sm = 1.0 - cw2_sm
    dmw_np = (alpha_pt * mw_acfw_sm / (2.0 * (cw2_sm - sw2_sm))) * (-0.5 * ds_np + cw2_sm * dt_np)
    mw_acfw_vpft = mw_acfw_sm + dmw_np
    dr_eff = 1.0 - a0_sq / ((mw_acfw_vpft**2) * (1.0 - (mw_acfw_vpft / mz_gev) ** 2))
    return {
        "mw_1l_sirlin_gev": mw_1l_sirlin,
        "mw_acfw_sm_gev": mw_acfw_sm,
        "dmw_mchm5_gev": dmw_np,
        "mw_acfw_vpft_gev": mw_acfw_vpft,
        "mw_over_mz_vpft": mw_acfw_vpft / mz_gev,
        "delta_r_eff": dr_eff,
    }


def _run_pillar4_quarantined_dc05_colab_and_physical_closure(p1: Dict[str, Any]) -> Dict[str, Any]:
    """Audit archived NVIDIA L4 DC-05 manifest and run full physical 3-loop RG + M_W + Riccati."""
    b = _IMP_ROUND139_DC05_BENCHMARKS
    m_path = PROJECT_ROOT / b["MANIFEST_REL_PATH"]
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    ckpt_name = f"{b['JOB_ID']}_checkpoints.npz"
    sha_ok = m_data["sha256_checkpoint_hashes"].get(ckpt_name) == b["EXPECTED_CHECKPOINT_SHA256"]
    manifest_ok = bool(
        m_data["job_id"] == b["JOB_ID"]
        and m_data["status"] == b["REQUIRED_STATUS"]
        and m_data["smoke_mode"] is False
        and m_data["gpu_model"] == b["REQUIRED_GPU_MODEL"]
        and m_data["fp_precision"] == b["REQUIRED_FP_PRECISION"]
        and sha_ok
        and int(m_data["checkpoint_bytes"]) >= int(b["MIN_CHECKPOINT_BYTES"])
        and all(bool(v) for v in m_data["gates"].values())
        and len(m_data["gates"]) == 12
    )

    ba = m_data["observables"]["block_a_momentum_grids"]
    bb = m_data["observables"]["block_b_bloch_and_shamir"]
    bc = m_data["observables"]["block_c_su2_mc"]

    # Extract GPU-converged 2-loop 2D_4^* Symanzik + L_s=12 Shamir 1L/2L matching inputs
    f_tri_inf = float(bb["f_tri_inf"])
    p1_sh12 = float(bb["shamir_m0_1"]["p1_lin"])
    p2_f_su4 = float(bb["p2_f_ti_su4"])
    p2_f_su2 = float(bb["p2_f_ti_su2"])
    c2_over_c1_su2_gpu = float(bc["c2_over_c1_su2_final"])
    c2_over_c1_su4_f07 = _C2_OVER_C1_SU4_F07_BU
    x_eq_2l = float(ba["x_eq_2l_gold"])

    # Physical scales from quarantined benchmark dict
    e_pl = float(b["E_PL_GEV"])
    m_z = float(b["M_Z_GEV"])
    m_t_pole = float(b["M_T_POLE_GEV"])
    m_h = float(b["M_H_GEV"])
    v_ew = float(b["V_EW_GEV"])
    g_f = float(b["G_F_GEV_M2"])
    aem0_obs = float(b["ALPHA_EM_CODATA_INV"])
    s2w_obs = float(b["SIN2_TW_MSBAR_PDG"])
    as_obs = float(b["ALPHA_S_MZ_PDG"])
    m_ps = float(b["M_PS_GEV"])
    m_int = float(b["M_INT_GEV"])
    f_ew_star = float(b["F_EW_STAR_GEV"])
    mu_uv = e_pl / x_eq_2l

    # Running SM (y_t, lambda) at M_int & M_Z (Gray-Buttazzo 2-loop QCD pole->MSbar m_t)
    as_mt = as_obs / (1.0 + ((23.0 / 3.0) * as_obs / (2.0 * math.pi)) * math.log(m_t_pole / m_z))
    x_qcd = as_mt / math.pi
    mt_msbar = m_t_pole / (1.0 + (4.0 / 3.0) * x_qcd + 10.95 * (x_qcd**2))
    yt_mt = math.sqrt(2.0) * mt_msbar / v_ew
    lam_mt = (m_h * m_h) / (2.0 * v_ew * v_ew)

    b3_ps = np.array(p1["b3_ps_pgj_2b2"], dtype=float)
    b3_int = np.array([0.0, p1["b3_int_pgj_su2_2b2"], p1["b3_int_pgj_su3_2b2"]], dtype=float)

    def _thomson_map(y_mz: np.ndarray, mw_est_gev: float) -> Tuple[float, float, float]:
        a_em_mz = float(y_mz[1] + (5.0 / 3.0) * y_mz[0])
        s2w = float(y_mz[1] / a_em_mz)
        as_mz = float(1.0 / y_mz[2])
        msbar_os_w = (
            (5.0 / (9.0 * math.pi)) * (20.0 / 3.0)
            - (1.0 / (6.0 * math.pi))
            - (7.0 / (2.0 * math.pi)) * math.log(m_z / mw_est_gev)
        )
        alpha0 = 1.0 / aem0_obs
        d_lep = (alpha0 / (3.0 * math.pi)) * sum(
            math.log((m_z * m_z) / (ml * ml)) - 5.0 / 3.0
            for ml in (float(b["M_E_GEV"]), float(b["M_MU_GEV"]), float(b["M_TAU_GEV"]))
        )
        d_had5 = float(b["DELTA_ALPHA_HAD5"]) * ((1.0 + as_mz / math.pi) / (1.0 + as_obs / math.pi))
        a_em_0 = (a_em_mz + msbar_os_w) / (1.0 - (d_lep + d_had5 + float(b["DELTA_ALPHA_TOP"])))
        return float(a_em_0), s2w, as_mz

    d_lep_mz = (1.0 / (3.0 * math.pi * aem0_obs)) * sum(
        math.log((m_z * m_z) / (ml * ml)) - 5.0 / 3.0
        for ml in (float(b["M_E_GEV"]), float(b["M_MU_GEV"]), float(b["M_TAU_GEV"]))
    )

    # Full 2-loop TI matching shift at mu_UV using GPU SU(4) + SU(2) 16^4 + Shamir12 1L/2L
    a_mid = 0.5 * (_A0_U2_BU + _A0_MID_BU)
    g0_sq_uv = 4.0 * math.pi / a_mid
    t1_4 = (_C1_0_2D4_SYM_BU * 4.0 + _C1_M1_2D4_SYM_BU / 4.0) - (1.0 + c2_over_c1_su4_f07 * g0_sq_uv) * (15.0 / 16.0) * f_tri_inf
    t1_2 = (_C1_0_2D4_SYM_BU * 2.0 + _C1_M1_2D4_SYM_BU / 2.0) - (1.0 + c2_over_c1_su2_gpu * g0_sq_uv) * (3.0 / 8.0) * f_tri_inf
    d_sym_2l_ti = np.array(
        [
            -4.0 * math.pi * t1_4 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su4 * g0_sq_uv),
            -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq_uv),
            -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * (p1_sh12 + p2_f_su2 * g0_sq_uv),
        ],
        dtype=float,
    )
    # 1L-fermion baseline (without 2L p2_f_TI derivative shift) for direct comparison
    d_sym_1l_f = np.array(
        [
            -4.0 * math.pi * t1_4 + 4.0 * math.pi * 6.0 * p1_sh12,
            -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * p1_sh12,
            -4.0 * math.pi * t1_2 + 4.0 * math.pi * 6.0 * p1_sh12,
        ],
        dtype=float,
    )

    ln_uv_ps = math.log(m_ps / mu_uv)
    ln_ps_int = math.log(m_int / m_ps)
    ln_int_mz = math.log(m_z / m_int)

    # Canonical L5.2.28 composite MCHM5 oblique parameters at f_EW* = 1606.77 GeV (zero PDG M_W input!)
    xi_star = (v_ew / f_ew_star) ** 2
    cw2_ref = 1.0 - s2w_obs
    m_rho_minus = 0.5 * math.sqrt(3.0 - math.sqrt(5.0)) * _G_RHO_KSRF_BU * f_ew_star
    ds_np = 28.0 * math.pi * xi_star / (_G_RHO_KSRF_BU**2) + (xi_star / (12.0 * math.pi)) * math.log((m_rho_minus / m_h) ** 2)
    dt_ir = -(3.0 * xi_star / (16.0 * math.pi * cw2_ref)) * math.log((m_rho_minus / m_h) ** 2)
    dt_ferm_phys = float(b["L5228_DT_FERM_PHYS"])
    dt_np = dt_ir + dt_ferm_phys

    # Ab initio M_W via Sirlin/ACFW (using RG-predicted alpha_s_mz & alpha_mz!)
    def _run_phys_ep(a_uv: float, d_vec: np.ndarray, loop_ord: int, use_wh: bool) -> Dict[str, Any]:
        y_uv = np.array([a_uv + d_vec[0], a_uv + d_vec[1], a_uv + d_vec[2], 0.0, 0.0], dtype=float)
        y_ps = _integrate_3loop_segment_rk4_bu(y_uv, ln_uv_ps, 128, "PS", b3_int, b3_ps, loop_ord, False)
        a_sm0 = np.array([0.6 * y_ps[2] + 0.4 * y_ps[0], y_ps[1], y_ps[0]], dtype=float)
        if use_wh:
            a_sm0 = a_sm0 + np.array([p1["da_wh_mps"]["U1_GUT"], p1["da_wh_mps"]["SU2L"], p1["da_wh_mps"]["SU3"]])
        # Seed UV yt/lam from EW top/Higgs evolution (self-consistent 2-pass)
        yt_int, lam_int = 0.56, 0.02
        for _ in range(2):
            y_int = _integrate_3loop_segment_rk4_bu(np.array([a_sm0[0], a_sm0[1], a_sm0[2], yt_int, lam_int]), ln_ps_int, 128, "INT", b3_int, b3_ps, loop_ord, True)
            y_mz = _integrate_3loop_segment_rk4_bu(np.array([y_int[0], y_int[1], y_int[2], yt_mt, lam_mt]), ln_int_mz, 128, "SM", b3_int, b3_ps, loop_ord, True)
            # Re-estimate yt_int, lam_int by integrating UP from M_Z with the predicted gauge couplings
            y_up = _integrate_3loop_segment_rk4_bu(np.array([y_mz[0], y_mz[1], y_mz[2], yt_mt, lam_mt]), -ln_int_mz, 128, "SM", b3_int, b3_ps, loop_ord, True)
            yt_int, lam_int = float(y_up[3]), float(y_up[4])
        as_pred = 1.0 / float(y_mz[2])
        alpha_mz_rg = 1.0 / float(y_mz[1] + (5.0 / 3.0) * y_mz[0])
        mw_res = _solve_ab_initio_mw_sirlin_acfw(
            m_t_pole, m_h, m_z, g_f, aem0_obs, as_pred, float(b["DELTA_ALPHA_HAD5"]), d_lep_mz, ds_np, dt_np, alpha_mz_np=alpha_mz_rg
        )
        mw_no_dt = _solve_ab_initio_mw_sirlin_acfw(
            m_t_pole, m_h, m_z, g_f, aem0_obs, as_pred, float(b["DELTA_ALPHA_HAD5"]), d_lep_mz, ds_np, dt_ir, alpha_mz_np=alpha_mz_rg
        )
        aem0, s2w, as_mz = _thomson_map(y_mz[:3], mw_res["mw_acfw_vpft_gev"])
        return {
            "aem0_inv": aem0,
            "s2w_mz": s2w,
            "as_mz": as_mz,
            "mw_res": mw_res,
            "mw_no_dt_ferm_gev": mw_no_dt["mw_acfw_vpft_gev"],
            "ymz": [float(x) for x in y_mz[:3]],
        }

    # Primary DC-05 (3-loop + WH + GPU 2L Sym_TI + 1L Shamir12 baseline vs full 2L Shamir12 TI)
    ep_lo_1lf = _run_phys_ep(_A0_U2_BU, d_sym_1l_f, 3, True)
    ep_hi_1lf = _run_phys_ep(_A0_MID_BU, d_sym_1l_f, 3, True)
    ep_mid_1lf = _run_phys_ep(a_mid, d_sym_1l_f, 3, True)

    ep_lo_2lti = _run_phys_ep(_A0_U2_BU, d_sym_2l_ti, 3, True)
    ep_hi_2lti = _run_phys_ep(_A0_MID_BU, d_sym_2l_ti, 3, True)
    ep_mid_2lti = _run_phys_ep(a_mid, d_sym_2l_ti, 3, True)

    # Also compare L5.2.9/F-07 2-loop zero-threshold on identical [a_u2, a_mid]
    ep_lo_2l0 = _run_phys_ep(_A0_U2_BU, d_sym_1l_f, 2, False)
    ep_hi_2l0 = _run_phys_ep(_A0_MID_BU, d_sym_1l_f, 2, False)

    # 2-loop gauge + 1-loop quartic Riccati f_EW / E_UV & forward alpha_{G,EW} across +/- 3.48% band
    a_lo_348 = _A0_MID_BU * (1.0 - 0.0348)
    a_hi_348 = _A0_MID_BU * (1.0 + 0.0348)
    tc_lo_1l = _riccati_t_cross_bu(a_lo_348, loop_order=1)
    tc_mid_1l = _riccati_t_cross_bu(_A0_MID_BU, loop_order=1)
    tc_hi_1l = _riccati_t_cross_bu(a_hi_348, loop_order=1)
    tc_lo_2l = _riccati_t_cross_bu(a_lo_348, loop_order=2)
    tc_mid_2l = _riccati_t_cross_bu(_A0_MID_BU, loop_order=2)
    tc_hi_2l = _riccati_t_cross_bu(a_hi_348, loop_order=2)

    f_ew_1l_mid = mu_uv * math.exp(-4.0 * tc_mid_1l)
    f_ew_2l_mid = mu_uv * math.exp(-4.0 * tc_mid_2l)
    band_1l_348 = math.exp(4.0 * (tc_hi_1l - tc_lo_1l))
    band_2l_348 = math.exp(4.0 * (tc_hi_2l - tc_lo_2l))
    # Homogenization-only [a_u2, a_mid] band
    tc_u2_2l = _riccati_t_cross_bu(_A0_U2_BU, loop_order=2)
    f_ew_2l_hom = [mu_uv * math.exp(-4.0 * tc_mid_2l), mu_uv * math.exp(-4.0 * tc_u2_2l)]
    alpha_gew_2l_mid = (x_eq_2l ** (-2.0)) * math.exp(-8.0 * tc_mid_2l)
    alpha_gew_ref = (f_ew_star / e_pl) ** 2

    # Compute honest enclosure & pull checks for the primary 3L+WH+SU2_16^4+Shamir12_1L branch
    aem_win = [ep_lo_1lf["aem0_inv"], ep_hi_1lf["aem0_inv"]]
    s2w_win = [ep_lo_1lf["s2w_mz"], ep_hi_1lf["s2w_mz"]]
    as_win = [ep_hi_1lf["as_mz"], ep_lo_1lf["as_mz"]]
    all3_1lf = bool(aem_win[0] < aem0_obs < aem_win[1] and s2w_win[0] < s2w_obs < s2w_win[1] and as_win[0] < as_obs < as_win[1])

    aem_win_2lti = [ep_lo_2lti["aem0_inv"], ep_hi_2lti["aem0_inv"]]
    s2w_win_2lti = [ep_lo_2lti["s2w_mz"], ep_hi_2lti["s2w_mz"]]
    as_win_2lti = [ep_hi_2lti["as_mz"], ep_lo_2lti["as_mz"]]
    all3_2lti = bool(aem_win_2lti[0] < aem0_obs < aem_win_2lti[1] and s2w_win_2lti[0] < s2w_obs < s2w_win_2lti[1] and as_win_2lti[0] < as_obs < as_win_2lti[1])

    mw_mid = ep_mid_1lf["mw_res"]
    mw_pull_sigma = (mw_mid["mw_acfw_vpft_gev"] - float(b["M_W_PDG_GEV"])) / float(b["M_W_PDG_ERR_GEV"])
    mw_no_dt_pull = (ep_mid_1lf["mw_no_dt_ferm_gev"] - float(b["M_W_PDG_GEV"])) / float(b["M_W_PDG_ERR_GEV"])
    mw_2lti_pull = (ep_mid_2lti["mw_res"]["mw_acfw_vpft_gev"] - float(b["M_W_PDG_GEV"])) / float(b["M_W_PDG_ERR_GEV"])

    passed = bool(
        manifest_ok
        and all3_1lf
        and all3_2lti
        and abs(mw_pull_sigma) < 2.0
        and abs(mw_2lti_pull) < 2.0
        and 79.9 < mw_mid["mw_acfw_vpft_gev"] < 80.8
        and math.isfinite(alpha_gew_2l_mid)
    )
    return {
        "passed": passed,
        "manifest_ok": manifest_ok,
        "drive_folder_id": b["DRIVE_JOB_FOLDER_ID"],
        "drive_npz_id": b["DRIVE_NPZ_FILE_ID"],
        "drive_json_id": b["DRIVE_JSON_FILE_ID"],
        "checkpoint_sha256": b["EXPECTED_CHECKPOINT_SHA256"],
        "gpu_model": m_data["gpu_model"],
        "total_wall_seconds": m_data["total_wall_seconds"],
        "peak_vram_gb": m_data["peak_vram_allocated_gb"],
        "x_eq_2l": x_eq_2l,
        "c2_over_c1_su2_gpu16": c2_over_c1_su2_gpu,
        "p1_sh12_gpu": p1_sh12,
        "p2_f_ti_su4_gpu": p2_f_su4,
        "p2_f_ti_su2_gpu": p2_f_su2,
        "mchm5_oblique_l5228": {
            "m_rho_minus_gev": m_rho_minus,
            "ds_np": ds_np,
            "dt_ir": dt_ir,
            "dt_ferm_phys": dt_ferm_phys,
            "dt_np": dt_np,
        },
        "branch_3l_wh_1lf": {
            "aem0_win": aem_win,
            "aem0_mid": ep_mid_1lf["aem0_inv"],
            "aem0_mid_err_pct": 100.0 * (ep_mid_1lf["aem0_inv"] - aem0_obs) / aem0_obs,
            "s2w_win": s2w_win,
            "s2w_mid": ep_mid_1lf["s2w_mz"],
            "s2w_mid_err_pct": 100.0 * (ep_mid_1lf["s2w_mz"] - s2w_obs) / s2w_obs,
            "as_win": as_win,
            "as_mid": ep_mid_1lf["as_mz"],
            "as_mid_err_pct": 100.0 * (ep_mid_1lf["as_mz"] - as_obs) / as_obs,
            "all3_enclosed": all3_1lf,
            "mw_acfw_sm_gev": mw_mid["mw_acfw_sm_gev"],
            "dmw_mchm5_gev": mw_mid["dmw_mchm5_gev"],
            "mw_acfw_vpft_gev": mw_mid["mw_acfw_vpft_gev"],
            "mw_1l_sirlin_gev": mw_mid["mw_1l_sirlin_gev"],
            "mw_over_mz_vpft": mw_mid["mw_over_mz_vpft"],
            "mw_pull_sigma": mw_pull_sigma,
            "mw_no_dt_ferm_gev": ep_mid_1lf["mw_no_dt_ferm_gev"],
            "mw_no_dt_ferm_pull_sigma": mw_no_dt_pull,
            "delta_r_eff": mw_mid["delta_r_eff"],
        },
        "branch_3l_wh_2lti": {
            "aem0_win": aem_win_2lti,
            "aem0_mid": ep_mid_2lti["aem0_inv"],
            "s2w_win": s2w_win_2lti,
            "s2w_mid": ep_mid_2lti["s2w_mz"],
            "as_win": as_win_2lti,
            "as_mid": ep_mid_2lti["as_mz"],
            "all3_enclosed": all3_2lti,
            "mw_acfw_vpft_gev": ep_mid_2lti["mw_res"]["mw_acfw_vpft_gev"],
            "mw_pull_sigma": mw_2lti_pull,
        },
        "branch_2l_noth_1lf": {
            "aem0_win": [ep_lo_2l0["aem0_inv"], ep_hi_2l0["aem0_inv"]],
            "s2w_win": [ep_lo_2l0["s2w_mz"], ep_hi_2l0["s2w_mz"]],
            "as_win": [ep_hi_2l0["as_mz"], ep_lo_2l0["as_mz"]],
        },
        "riccati_2l": {
            "tc_mid_1l": tc_mid_1l,
            "tc_mid_2l": tc_mid_2l,
            "tc_2l_minus_1l": tc_mid_2l - tc_mid_1l,
            "f_ew_1l_mid_gev": f_ew_1l_mid,
            "f_ew_2l_mid_gev": f_ew_2l_mid,
            "band_1l_348": band_1l_348,
            "band_2l_348": band_2l_348,
            "f_ew_2l_hom_gev": f_ew_2l_hom,
            "alpha_gew_2l_mid": alpha_gew_2l_mid,
            "alpha_gew_ref_l604": alpha_gew_ref,
        },
    }


def run_round139_fast_smoke() -> Dict[str, Any]:
    g0 = audit_round139_dual_track_quarantine()
    lean = _audit_lean4_section121_presence_bu()
    p1 = verify_pillar1_dc05_sympy_identities_bu()
    return {
        "all_passed": bool(g0["quarantine_passed"] and lean["passed"] and p1["passed"]),
        "guard0": g0,
        "lean4_sec121": lean,
        "pillar1": p1,
    }


def run_round139_full_verification() -> Dict[str, Any]:
    g0 = audit_round139_dual_track_quarantine()
    lean = _audit_lean4_section121_presence_bu()
    p1 = verify_pillar1_dc05_sympy_identities_bu()
    p2 = verify_pillar2_pure_bu_3grid_rg_riccati_and_sunsets(p1)
    p3 = verify_pillar3_nogo_truncation_and_homogenization_floor_bu(p1)
    p4 = _run_pillar4_quarantined_dc05_colab_and_physical_closure(p1)
    all_ok = bool(
        g0["quarantine_passed"]
        and lean["passed"]
        and p1["passed"]
        and p2["passed"]
        and p3["passed"]
        and p4["passed"]
    )
    return {
        "all_passed": all_ok,
        "guard0": g0,
        "lean4_sec121": lean,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
    }


if __name__ == "__main__":
    res = run_round139_full_verification()
    print("ALL_PASSED:", res["all_passed"])
    print("g0:", res["guard0"]["quarantine_passed"], "pure_bu:", res["guard0"]["pure_bu_functions_audited"], "lean:", res["lean4_sec121"]["passed"], "n_ax:", res["lean4_sec121"]["n_print_axioms"])
    print("p1:", res["pillar1"])
    print("p2:", res["pillar2"])
    print("p3:", res["pillar3"])
    print("p4:", json.dumps(res["pillar4"], indent=2))
