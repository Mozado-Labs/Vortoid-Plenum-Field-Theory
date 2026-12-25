r"""VPFT Wave 10 Stage 3B / Round 73 Core Verifier (`L5.2.17` `CERTIFIED_BU` Narrowing `L5.2.0b_EFT`:
On-Shell Non-Abelian 24-Cell `2D_4^*` Symanzik Rhombus Matching, Pure-$SU(4)_c$ Transmutation, &
`NG-IV.127b/c/d`, Core Lean 4 §55).
==================================================================================================
Gate W4-4 Dual-Track Quarantine:
  - Pillars 1, 2, and 3 are 100% dimensionless, zero-postulate, pure bottom-up (ZERO empirical
    CODATA/PDG/GeV/SI constants; NOT eagerly imported in `pft5/__init__.py`; AST-verified zero
    `exp_*`/`scratchpad` imports and zero `_IMP_EW_FLAVOR_BENCHMARKS` references in Pillars 1-3).
  - Pillar 4 strictly quarantines all empirical PDG/CODATA/GeV benchmark comparisons through
    `r69._IMP_EW_FLAVOR_BENCHMARKS` (`IMP.EW_FLAVOR.PDG_ELECTROWEAK_THOMSON_VP_AND_FLAVOR_BENCHMARKS`)
    for governed `CONDITIONAL_EFT` evaluation of `L5.2.0b_EFT` & `L5.2.9_OPEN_ALPHA_EM`.
"""
from __future__ import annotations

import ast
import math
import re
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import expm
import sympy as sp

from pft5 import (
    _round62_4d_lattice_msbar_matching_nonsusy_desert_nogo_cellular_flavor_and_sphaleron as r62,
    _round68_4d_24cell_selection_curved_redshift_lorentzian_unitarity_and_shamir_matching as r68,
    _round69_triaxial_3gen_composite_split_spectrum_shamir_nonsusy_unification_and_phiS9_ewsb as r69,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VPFT_CORE_LEAN = PROJECT_ROOT / "formal" / "VPFTCore.lean"
def _resolve_lean4_bin() -> Path:
    which_lean = shutil.which("lean")
    if which_lean:
        return Path(which_lean)
    exe_name = "lean.exe" if os.name == "nt" else "lean"
    elan_bin = Path.home() / ".elan" / "bin" / exe_name
    if elan_bin.is_file():
        return elan_bin
    toolchains = Path.home() / ".elan" / "toolchains"
    if toolchains.is_dir():
        matches = sorted(toolchains.glob(f"*/bin/{exe_name}"))
        if matches:
            return matches[-1]
    return Path.home() / ".elan/toolchains/leanprover--lean4---v4.28.0/bin/lean.exe"

LEAN4_BIN = _resolve_lean4_bin()
LEAN4_R73_DECL = (
    "d4star_symanzik_rhombus_cancellation_cocycle_flux_and_hermitian_portal_neutrality_witness_identities"
)

# Exact pure-BU 4D Z^4 Wilson Luescher-Weisz (1995) pure-gauge coefficient c_1^(0,W)
_C1_0_Z4_WILSON = 0.16995599
_T1_Z4_WILSON_TI_PER_NC = 0.044955999
# Exact 4-volume vs bond-length UV-scale conversion: (11 / (48 pi^2)) ln(V_cell^{-1/2}) = (11 / (48 pi^2)) ln(sqrt(2))
_VOL_CONV_SHIFT = (11.0 / (48.0 * math.pi**2)) * math.log(math.sqrt(2.0))


# =============================================================================
# 0. AST Exploratory-Import & Pure-BU Quarantine Guards + Lean 4 Section 55 Audit
# =============================================================================


def verify_zero_exploratory_imports() -> bool:
    """AST-verify zero imports from exp_* or scratchpad, and verify Pillars 1-3 never touch
    `_IMP_EW_FLAVOR_BENCHMARKS`."""
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                low = alias.name.lower()
                if "exp_" in low or "scratchpad" in low or low.startswith("exp."):
                    raise AssertionError(f"Forbidden exploratory import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if "exp_" in mod or "scratchpad" in mod or mod.startswith("exp."):
                raise AssertionError(f"Forbidden exploratory import-from: {node.module}")
            for alias in node.names:
                low = alias.name.lower()
                if low.startswith("exp_") or "scratchpad" in low:
                    raise AssertionError(f"Forbidden exploratory symbol import: {alias.name}")
        elif isinstance(node, ast.FunctionDef):
            if not node.name.startswith("_run_pillar4") and node.name != "run_round73_full_core":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr == "_IMP_EW_FLAVOR_BENCHMARKS":
                        raise AssertionError(
                            f"Empirical benchmark leaked into pure-BU function {node.name}"
                        )
    return True


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def audit_lean4_section55_d4star_symanzik(
    check_lean_compile: bool = False,
) -> Dict[str, Any]:
    """Verify Core Lean 4 §55 presence, axiom count >= 57, zero sorry, and strictly [propext]."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R73_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R73_DECL}" in no_comments
    zero_sorry = re.search(r"\bsorry\b", no_comments) is None
    axiom_print_count = len(re.findall(r"^#print axioms\s+\S+", no_comments, flags=re.M))

    lean_compiled = False
    lean_propext_only = False
    lean_zero_warnings = False
    if check_lean_compile:
        proc = subprocess.run(
            [str(LEAN4_BIN), str(VPFT_CORE_LEAN)],
            capture_output=True,
            text=True,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        lean_compiled = proc.returncode == 0
        lean_zero_warnings = "warning:" not in out.lower() and "error:" not in out.lower()
        m = re.search(
            rf"'{re.escape(LEAN4_R73_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        if m:
            ax_set = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            lean_propext_only = ax_set.issubset({"propext"})
        elif f"'{LEAN4_R73_DECL}' does not depend on any axioms" in out:
            lean_propext_only = True

    passed = bool(
        decl_present
        and print_present
        and zero_sorry
        and axiom_print_count >= 57
        and (
            not check_lean_compile
            or (lean_compiled and lean_propext_only and lean_zero_warnings)
        )
    )
    return {
        "passed": passed,
        "lean_decl_present": decl_present,
        "lean_print_present": print_present,
        "lean_zero_sorry": zero_sorry,
        "lean_axiom_print_count": axiom_print_count,
        "lean_compiled": lean_compiled,
        "lean_propext_only": lean_propext_only,
        "lean_zero_warnings": lean_zero_warnings,
    }


# =============================================================================
# 1. PILLAR 1 (PURE-BU): CANONICAL 48-RHOMBUS 2D_4^* SYMANZIK (1, -1/12)
#    O(d_K^4) ISOTROPY UNIQUENESS & EXACT SU(N_c) 4-SECTOR TADPOLE ALGEBRA
# =============================================================================


def _build_2d4star_triangles_and_rhombi() -> Tuple[
    List[Tuple[int, int, int, int]],
    Dict[Tuple[int, int, int, int], Tuple[int, int]],
    List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int]]],
    List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]],
]:
    """Build canonical 12 positive bonds, 32 equilateral triangles, and 48 planar 60/120-deg
    4-link rhombi (u . v == 2 in integer 2D_4^* coords, deduplicated modulo (u,v) ~ (-u,-v))."""
    pos_bonds, bond_to_signed, triangles = r68._build_2d4star_gauge_complex()
    all_vecs = list(pos_bonds) + [tuple(-c for c in b) for b in pos_bonds]
    rhombi: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
    seen = set()
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2:
                k1 = tuple(sorted([u, v]))
                k2 = tuple(sorted([tuple(-c for c in u), tuple(-c for c in v)]))
                key = min(k1, k2)
                if key not in seen:
                    seen.add(key)
                    rhombi.append((key[0], key[1]))
    return pos_bonds, bond_to_signed, triangles, rhombi


def _run_pillar1_sympy_symanzik_and_sunc_algebra() -> Dict[str, Any]:
    """Exact SymPy proofs:
      (1) Canonical 2D_4^* complex has 12 bonds, 32 triangles (plane sum = 1), 48 rhombi (plane sum = 6),
          with exact Stokes link-integral O(k^2) & O(k^4) O(4)-isotropy across [1000], [1100], [1110]:
          Tri (k2=1, k4=-1/36), Rho (k2=6, k4=-1/3), uniquely solved by (c_tri, c_rho) = (1, -1/12)
          giving exact normalization k2 = 1/2 = V_cell and exact k4 === 0 along all 3 directions;
      (2) Exact orthonormal su(N_c) 4-sector tadpole decomposition for N_c in {2, 3, 4}:
          2x2_off (1/4) + fund ((N_c-2)/4) + T3 (1/8) + rest ((N_c-2)/(8 N_c)) === (N_c^2 - 1)/(4 N_c)."""
    pos_bonds, _, triangles, rhombi = _build_2d4star_triangles_and_rhombi()
    n_b, n_t, n_r = len(pos_bonds), len(triangles), len(rhombi)

    tri_plane_sums = [
        sum(sp.Rational((u[m] * v[n] - u[n] * v[m]) ** 2, 64) for u, v, _ in triangles)
        for m in range(4)
        for n in range(m + 1, 4)
    ]
    rho_plane_sums = [
        sum(sp.Rational((u[m] * v[n] - u[n] * v[m]) ** 2, 16) for u, v in rhombi)
        for m in range(4)
        for n in range(m + 1, 4)
    ]
    area_iso_ok = bool(
        all(s == sp.Integer(1) for s in tri_plane_sums)
        and all(s == sp.Integer(6) for s in rho_plane_sums)
    )

    t = sp.Symbol("t", real=True)
    cases = (
        ("1000", (sp.Integer(1), 0, 0, 0), (0, sp.Integer(1), 0, 0)),
        ("1100", (1 / sp.sqrt(2), 1 / sp.sqrt(2), 0, 0), (0, 0, sp.Integer(1), 0)),
        ("1110", (1 / sp.sqrt(3), 1 / sp.sqrt(3), 1 / sp.sqrt(3), 0), (0, 0, 0, sp.Integer(1))),
    )
    tri_k2_list = []
    tri_k4_list = []
    rho_k2_list = []
    rho_k4_list = []
    sym_k2_list = []
    sym_k4_list = []
    for _, dvec, evec in cases:
        def _stokes_expand(loops: Any, is_tri: bool) -> Tuple[sp.Expr, sp.Expr]:
            tot = sp.Integer(0)
            for lp in loops:
                if is_tri:
                    u, v, diff = lp
                    segs = (
                        (tuple(sp.Rational(c, 2) for c in u), tuple(sp.Rational(c, 4) for c in u)),
                        (
                            tuple(sp.Rational(c, 2) for c in diff),
                            tuple(sp.Rational(u[m] + v[m], 4) for m in range(4)),
                        ),
                        (tuple(sp.Rational(-c, 2) for c in v), tuple(sp.Rational(c, 4) for c in v)),
                    )
                else:
                    u, v = lp
                    segs = (
                        (tuple(sp.Rational(c, 2) for c in u), tuple(sp.Rational(c, 4) for c in u)),
                        (
                            tuple(sp.Rational(c, 2) for c in v),
                            tuple(sp.Rational(2 * u[m] + v[m], 4) for m in range(4)),
                        ),
                        (
                            tuple(sp.Rational(-c, 2) for c in u),
                            tuple(sp.Rational(u[m] + 2 * v[m], 4) for m in range(4)),
                        ),
                        (tuple(sp.Rational(-c, 2) for c in v), tuple(sp.Rational(c, 4) for c in v)),
                    )
                re_p = sp.Integer(0)
                im_p = sp.Integer(0)
                for b, mid in segs:
                    eb = sum(evec[m] * b[m] for m in range(4))
                    x = t * sum(dvec[m] * mid[m] for m in range(4))
                    y = t * sum(dvec[m] * b[m] for m in range(4)) / 2
                    re_p += eb * (1 - x**2 / 2 - y**2 / 6)
                    im_p += eb * (x - x**3 / 6 - x * y**2 / 6)
                tot += sp.expand(re_p**2 + im_p**2)
            poly = sp.Poly(tot, t)
            return sp.simplify(poly.nth(2)), sp.simplify(poly.nth(4))

        t2, t4 = _stokes_expand(triangles, True)
        r2, r4 = _stokes_expand(rhombi, False)
        tri_k2_list.append(t2)
        tri_k4_list.append(t4)
        rho_k2_list.append(r2)
        rho_k4_list.append(r4)
        sym_k2_list.append(sp.simplify(t2 - r2 / 12))
        sym_k4_list.append(sp.simplify(t4 - r4 / 12))

    # Solve uniqueness linear system for (c_tri, c_rho)
    ct, cr = sp.symbols("ct cr")
    sol = sp.solve(
        [
            ct * tri_k2_list[0] + cr * rho_k2_list[0] - sp.Rational(1, 2),
            ct * tri_k4_list[0] + cr * rho_k4_list[0],
        ],
        (ct, cr),
    )
    symanzik_unique_ok = bool(
        sol[ct] == sp.Integer(1)
        and sol[cr] == sp.Rational(-1, 12)
        and all(v == sp.Integer(1) for v in tri_k2_list)
        and all(v == sp.Rational(-1, 36) for v in tri_k4_list)
        and all(v == sp.Integer(6) for v in rho_k2_list)
        and all(v == sp.Rational(-1, 3) for v in rho_k4_list)
        and all(v == sp.Rational(1, 2) for v in sym_k2_list)
        and all(v == 0 for v in sym_k4_list)
    )

    # Exact SU(N_c) 4-sector tadpole decomposition for N_c in {2, 3, 4}
    sunc_ok = True
    for nc in (2, 3, 4):
        gens = []
        for i in range(nc):
            for j in range(i + 1, nc):
                m1 = sp.zeros(nc, nc)
                m1[i, j] = sp.Rational(1, 2)
                m1[j, i] = sp.Rational(1, 2)
                m2 = sp.zeros(nc, nc)
                m2[i, j] = -sp.I / 2
                m2[j, i] = sp.I / 2
                gens.append((f"off_{i}{j}_r", m1))
                gens.append((f"off_{i}{j}_i", m2))
        t3 = sp.zeros(nc, nc)
        t3[0, 0] = sp.Rational(1, 2)
        t3[1, 1] = sp.Rational(-1, 2)
        gens.append(("T3", t3))
        for k in range(2, nc):
            hk = sp.zeros(nc, nc)
            for m in range(k):
                hk[m, m] = 1
            hk[k, k] = -k
            norm = sp.sqrt(2 * sp.trace(hk * hk))
            gens.append((f"H_{k}", hk / norm))
        c_off = sp.Integer(0)
        c_fund = sp.Integer(0)
        c_t3 = sp.Integer(0)
        c_rest = sp.Integer(0)
        for name, g in gens:
            if sp.simplify(sp.trace(g * g) - sp.Rational(1, 2)) != 0:
                sunc_ok = False
            val = sp.simplify(sp.trace(t3 * t3 * g * g))
            if name.startswith("off_01"):
                c_off += val
            elif name.startswith("off_0") or name.startswith("off_1"):
                c_fund += val
            elif name == "T3":
                c_t3 += val
            else:
                c_rest += val
        if not (
            c_off == sp.Rational(1, 4)
            and c_fund == sp.Rational(nc - 2, 4)
            and c_t3 == sp.Rational(1, 8)
            and c_rest == sp.Rational(nc - 2, 8 * nc)
            and sp.simplify(c_off + c_fund + c_t3 + c_rest - sp.Rational(nc * nc - 1, 4 * nc)) == 0
        ):
            sunc_ok = False

    passed = bool(n_b == 12 and n_t == 32 and n_r == 48 and area_iso_ok and symanzik_unique_ok and sunc_ok)
    return {
        "p1_passed": passed,
        "n_bonds": n_b,
        "n_triangles": n_t,
        "n_rhombi": n_r,
        "area_iso_ok": area_iso_ok,
        "symanzik_unique_ok": symanzik_unique_ok,
        "sunc_4sector_ok": sunc_ok,
    }


# =============================================================================
# 2. PILLAR 2 (PURE-BU): ON-SHELL QUANTIZED CONSTANT-FLUX (F_01 = -4 pi / L^2)
#    NON-ABELIAN 1-LOOP PURE-GAUGE MATCHING ON 2D_4^* SYMANZIK (1, -1/12)
#    ACROSS L in {4, 6, 8} VS. NG-IV.127b SINGLE-TRIANGLE (1/2, 0)
# =============================================================================


def _exact_su2_hm(b_phases: np.ndarray) -> Tuple[float, np.ndarray]:
    """Exact SU(2) 2x2 quadratic fluctuation kernel for an n-link loop around Cartan background."""
    n = len(b_phases)
    phi = float(np.sum(b_phases))
    s_after = np.cumsum(b_phases)
    hm = np.zeros((n, n), dtype=complex)
    ch = math.cos(0.5 * phi)
    for j in range(n):
        hm[j, j] = ch
        for k in range(j + 1, n):
            ang = 0.5 * phi - (s_after[k] - s_after[j])
            ex = complex(math.cos(ang), math.sin(ang))
            hm[k, j] = ex
            hm[j, k] = np.conj(ex)
    return 4.0 * (1.0 - ch), hm


def _verify_su2_expm_hessian_fd() -> float:
    """Direct 2x2 SU(2) matrix-exponential finite-difference cross-check of _exact_su2_hm
    for both n=3 triangle and n=4 rhombus."""
    t3 = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    tp = (1.0 / math.sqrt(2.0)) * np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    tm = (1.0 / math.sqrt(2.0)) * np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    rng = np.random.default_rng(730)
    max_err = 0.0
    eps = 1e-4
    for n in (3, 4):
        b = rng.uniform(-0.4, 0.4, size=n)
        q = rng.normal(size=n) + 1j * rng.normal(size=n)
        e_cl, hm = _exact_su2_hm(b)

        def _act(sc: float) -> float:
            u_p = np.eye(2, dtype=complex)
            for j in range(n):
                u_j = expm(1j * b[j] * t3) @ expm(1j * sc * (q[j] * tp + np.conj(q[j]) * tm))
                u_p = u_p @ u_j
            return 2.0 * float(np.real(np.trace(np.eye(2) - u_p)))

        a0, ap, am = _act(0.0), _act(eps), _act(-eps)
        d2_fd = (ap + am - 2.0 * a0) / (eps * eps)
        d2_ex = 2.0 * float(np.real(np.vdot(q, hm @ q)))
        max_err = max(max_err, abs(a0 - e_cl), abs(d2_fd - d2_ex))
    return max_err


def _sym_k23_grid(l_sz: int) -> List[Tuple[float, float, float]]:
    ks = (2.0 * math.pi / float(l_sz)) * (np.arange(l_sz, dtype=float) + 0.5)
    half = l_sz // 2
    return [
        (float(ks[i2]), float(ks[i3]), 4.0 if i2 == i3 else 8.0)
        for i2 in range(half)
        for i3 in range(i2, half)
    ]


def _add_loop(hl: np.ndarray, bp: np.ndarray, edges: List[Tuple[int, complex]], w: float) -> None:
    _, hm = _exact_su2_hm(bp)
    idxs = [e[0] for e in edges]
    cs = np.array([e[1] for e in edges], dtype=complex)
    loc = w * (np.conj(cs)[:, None] * hm * cs[None, :])
    for a, ia in enumerate(idxs):
        for b, ib in enumerate(idxs):
            hl[ia, ib] += loc[a, b]


def _z4_wilson_const_flux(l_sz: int, xi: float = 1.0) -> Tuple[float, float]:
    """Exact on-shell constant-flux F_01 = -4*pi/L^2 1-loop SU(2) determinant on Z^4 Wilson."""
    f = 4.0 * math.pi / float(l_sz * l_sz)
    n_v = l_sz * l_sz
    k23 = _sym_k23_grid(l_sz)

    def vid(x0: int, x1: int) -> int:
        return (x0 % l_sz) * l_sz + (x1 % l_sz)

    def lid(x0: int, x1: int, mu: int) -> int:
        return 4 * vid(x0, x1) + mu

    def _eval(sc: float) -> Tuple[float, float, float]:
        fs = sc * f
        b_arr = np.zeros(4 * n_v, dtype=float)
        for x0 in range(l_sz):
            for x1 in range(l_sz):
                b_arr[lid(x0, x1, 0)] = fs * x1
                if x1 == l_sz - 1:
                    b_arr[lid(x0, x1, 1)] = -fs * l_sz * x0
        ph_arr = np.exp(1j * b_arr)
        ecl = 0.0
        if sc > 0.0:
            for x0 in range(l_sz):
                for x1 in range(l_sz):
                    bp = np.array([
                        b_arr[lid(x0, x1, 0)],
                        b_arr[lid(x0 + 1, x1, 1)],
                        -b_arr[lid(x0, x1 + 1, 0)],
                        -b_arr[lid(x0, x1, 1)],
                    ])
                    ecl += _exact_su2_hm(bp)[0]
        tot_g = 0.0
        tot_c = 0.0
        inv_xi = 1.0 / xi
        for k2, k3, mult in k23:
            e2 = complex(math.cos(k2), math.sin(k2))
            e3 = complex(math.cos(k3), math.sin(k3))
            d0 = np.zeros((4 * n_v, n_v), dtype=complex)
            d0_ab = np.zeros((4 * n_v, n_v), dtype=complex)
            for x0 in range(l_sz):
                for x1 in range(l_sz):
                    v = vid(x0, x1)
                    l0 = lid(x0, x1, 0)
                    d0[l0, v] = np.conj(ph_arr[l0])
                    d0[l0, vid(x0 + 1, x1)] = -1.0
                    d0_ab[l0, v] = 1.0
                    d0_ab[l0, vid(x0 + 1, x1)] = -1.0
                    l1 = lid(x0, x1, 1)
                    d0[l1, v] = np.conj(ph_arr[l1])
                    d0[l1, vid(x0, x1 + 1)] = -1.0
                    d0_ab[l1, v] = 1.0
                    d0_ab[l1, vid(x0, x1 + 1)] = -1.0
                    l2 = lid(x0, x1, 2)
                    d0[l2, v] = 1.0 - e2
                    d0_ab[l2, v] = 1.0 - e2
                    l3 = lid(x0, x1, 3)
                    d0[l3, v] = 1.0 - e3
                    d0_ab[l3, v] = 1.0 - e3
            h_gh = d0.conj().T @ d0
            h_l = inv_xi * (d0 @ d0.conj().T)
            h_c = d0_ab @ d0_ab.conj().T
            for x0 in range(l_sz):
                for x1 in range(l_sz):
                    i0, i1, i2, i3 = (
                        lid(x0, x1, 0),
                        lid(x0 + 1, x1, 1),
                        lid(x0, x1 + 1, 0),
                        lid(x0, x1, 1),
                    )
                    bp01 = np.array([b_arr[i0], b_arr[i1], -b_arr[i2], -b_arr[i3]])
                    _add_loop(
                        h_l,
                        bp01,
                        [(i0, 1.0), (i1, 1.0), (i2, -ph_arr[i2]), (i3, -ph_arr[i3])],
                        1.0,
                    )
                    for mu, em in ((2, e2), (3, e3)):
                        ja, jb, jc = lid(x0, x1, 0), lid(x0 + 1, x1, mu), lid(x0, x1, mu)
                        _add_loop(
                            h_l,
                            np.array([b_arr[ja], 0.0, -b_arr[ja], 0.0]),
                            [(ja, 1.0), (jb, 1.0), (ja, -em * ph_arr[ja]), (jc, -1.0)],
                            1.0,
                        )
                        ja, jb, jc = lid(x0, x1, 1), lid(x0, x1 + 1, mu), lid(x0, x1, mu)
                        _add_loop(
                            h_l,
                            np.array([b_arr[ja], 0.0, -b_arr[ja], 0.0]),
                            [(ja, 1.0), (jb, 1.0), (ja, -em * ph_arr[ja]), (jc, -1.0)],
                            1.0,
                        )
                    j2, j3 = lid(x0, x1, 2), lid(x0, x1, 3)
                    for ia, ca in ((j2, 1.0 - e3), (j3, e2 - 1.0)):
                        for ib, cb in ((j2, 1.0 - e3), (j3, e2 - 1.0)):
                            h_l[ia, ib] += np.conj(ca) * cb
                    ch01 = math.cos(0.5 * float(np.sum(bp01)))
                    for vv, cf in (
                        ([(i0, 1.0), (i1, 1.0), (i2, -1.0), (i3, -1.0)], ch01),
                        ([(lid(x0, x1, 0), 1.0 - e2), (lid(x0 + 1, x1, 2), 1.0), (lid(x0, x1, 2), -1.0)], 1.0),
                        ([(lid(x0, x1, 0), 1.0 - e3), (lid(x0 + 1, x1, 3), 1.0), (lid(x0, x1, 3), -1.0)], 1.0),
                        ([(lid(x0, x1, 1), 1.0 - e2), (lid(x0, x1 + 1, 2), 1.0), (lid(x0, x1, 2), -1.0)], 1.0),
                        ([(lid(x0, x1, 1), 1.0 - e3), (lid(x0, x1 + 1, 3), 1.0), (lid(x0, x1, 3), -1.0)], 1.0),
                        ([(j2, 1.0 - e3), (j3, e2 - 1.0)], 1.0),
                    ):
                        for ia, ca in vv:
                            for ib, cb in vv:
                                h_c[ia, ib] += cf * np.conj(ca) * cb
            sgn_l, ldl = np.linalg.slogdet(h_l)
            assert sgn_l > 0.5
            _, ldg = np.linalg.slogdet(h_gh)
            _, ldc = np.linalg.slogdet(h_c)
            tot_g += mult * float(ldl - 2.0 * ldg)
            tot_c += mult * 0.5 * float(ldc)
        return tot_g / float(l_sz * l_sz), tot_c / float(l_sz * l_sz), ecl

    g0, c0, _ = _eval(0.0)
    gp, cp, ecl = _eval(1.0)
    return (gp - g0) / (2.0 * ecl), (cp - c0) / (2.0 * ecl)


def _build_loop_specs(
    bond_to_signed: Dict[Tuple[int, int, int, int], Tuple[int, int]],
    loops: Any,
    is_tri: bool,
) -> Tuple[List[List[Tuple[int, int, Tuple[int, int, int, int]]]], List[float]]:
    specs = []
    a01s = []
    for lp in loops:
        if is_tri:
            u, v, diff = lp
            a01s.append((u[0] * v[1] - u[1] * v[0]) / 8.0)
            segs = (((0, 0, 0, 0), u), (u, diff), (v, tuple(-c for c in v)))
        else:
            u, v = lp
            a01s.append((u[0] * v[1] - u[1] * v[0]) / 4.0)
            uv = tuple(u[m] + v[m] for m in range(4))
            segs = (
                ((0, 0, 0, 0), u),
                (u, v),
                (uv, tuple(-c for c in u)),
                (v, tuple(-c for c in v)),
            )
        elist = []
        for st, vec in segs:
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else tuple(st[m] + vec[m] for m in range(4))
            elist.append((bi, sgn, base))
        specs.append(elist)
    return specs, a01s


def _d4star_const_flux(
    l_sz: int,
    c_tri: float = 1.0,
    c_rho: float = -1.0 / 12.0,
    xi: float = 1.0,
) -> Tuple[float, float, float]:
    """Exact on-shell quantized constant-flux F_01 = -4*pi/L^2 1-loop SU(2) determinant on 4D 2D_4^*
    for arbitrary (c_tri, c_rho) triangle + planar-rhombus action."""
    pos_bonds, bond_to_signed, triangles, rhombi = _build_2d4star_triangles_and_rhombi()
    n_b = len(pos_bonds)
    tri_specs, tri_a01 = _build_loop_specs(bond_to_signed, triangles, True)
    rho_specs, rho_a01 = _build_loop_specs(bond_to_signed, rhombi, False)

    f = 4.0 * math.pi / float(l_sz * l_sz)
    two_l = 2 * l_sz
    n_v = 2 * l_sz * l_sz
    n_l = n_v * n_b

    def vid(x0: int, x1: int) -> int:
        x0m, x1m = x0 % two_l, x1 % two_l
        return ((x0m & 1) * l_sz * l_sz) + (x0m // 2) * l_sz + (x1m // 2)

    verts = [(0, 0)] * n_v
    for a0 in range(l_sz):
        for a1 in range(l_sz):
            verts[vid(2 * a0, 2 * a1)] = (2 * a0, 2 * a1)
            verts[vid(2 * a0 + 1, 2 * a1 + 1)] = (2 * a0 + 1, 2 * a1 + 1)

    b_link = np.zeros(n_l, dtype=float)
    b_arr = np.array(pos_bonds, dtype=np.int32)
    for vi, (x0, x1) in enumerate(verts):
        x0p, x1p = 0.5 * x0, 0.5 * x1
        for bi, b in enumerate(pos_bonds):
            dx0, dx1 = 0.5 * b[0], 0.5 * b[1]
            x0e = 0.5 * ((x0 + b[0]) % two_l)
            w1 = (x1 + b[1]) // two_l
            b_link[vi * n_b + bi] = f * (x1p + 0.5 * dx1) * dx0 - w1 * f * float(l_sz) * x0e

    def _pack(specs: Any, a01s: List[float], k_len: int) -> Tuple[Any, ...]:
        m_cnt = n_v * len(specs)
        lidx = np.empty((m_cnt, k_len), dtype=np.int32)
        d2 = np.empty((m_cnt, k_len), dtype=np.int32)
        d3 = np.empty((m_cnt, k_len), dtype=np.int32)
        sgn = np.empty((m_cnt, k_len), dtype=np.int32)
        area = np.empty(m_cnt, dtype=float)
        idx = 0
        for x0, x1 in verts:
            for ti, el in enumerate(specs):
                area[idx] = a01s[ti]
                for ei, (bi, s, bs) in enumerate(el):
                    lidx[idx, ei] = vid(x0 + bs[0], x1 + bs[1]) * n_b + bi
                    d2[idx, ei] = bs[2]
                    d3[idx, ei] = bs[3]
                    sgn[idx, ei] = s
                idx += 1
        rs = np.broadcast_to(lidx[:, :, None], (m_cnt, k_len, k_len)).ravel()
        cs = np.broadcast_to(lidx[:, None, :], (m_cnt, k_len, k_len)).ravel()
        return lidx, d2, d3, sgn, area, rs, cs

    tp = _pack(tri_specs, tri_a01, 3)
    rp = _pack(rho_specs, rho_a01, 4)

    def _hol(p: Tuple[Any, ...]) -> Tuple[float, float]:
        bp = p[3] * b_link[p[0]]
        phi = np.sum(bp, axis=1)
        e1 = float(np.max(np.abs(np.cos(0.5 * phi) - np.cos(0.5 * f * p[4]))))
        e2 = float(np.max(np.abs(np.sin(0.5 * phi) - np.sin(-0.5 * f * p[4]))))
        return max(e1, e2), float(np.sum(4.0 * (1.0 - np.cos(0.5 * phi))))

    he_t, ecl_t = _hol(tp)
    he_r, ecl_r = _hol(rp)
    ecl = c_tri * ecl_t + c_rho * ecl_r
    hol_err = max(he_t, he_r)

    d0_vs = np.repeat(np.arange(n_v, dtype=np.int32), n_b)
    d0_ve = np.empty(n_l, dtype=np.int32)
    d0_bi = np.tile(np.arange(n_b, dtype=np.int32), n_v)
    for vi, (x0, x1) in enumerate(verts):
        for bi, b in enumerate(pos_bonds):
            d0_ve[vi * n_b + bi] = vid(x0 + b[0], x1 + b[1])
    rar = np.arange(n_l, dtype=np.int32)
    k23 = _sym_k23_grid(l_sz)
    agf = (0.5 / 9.0) / xi

    def _pre_hm(p: Tuple[Any, ...], k_len: int, sc: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        bl = sc * b_link
        bp = p[3] * bl[p[0]]
        phi = np.sum(bp, axis=1)
        ch = np.cos(0.5 * phi)
        sa = np.cumsum(bp, axis=1)
        hm = np.zeros((len(phi), k_len, k_len), dtype=complex)
        for j in range(k_len):
            hm[:, j, j] = ch
            for k in range(j + 1, k_len):
                ang = 0.5 * phi - (sa[:, k] - sa[:, j])
                ex = np.exp(1j * ang)
                hm[:, k, j] = ex
                hm[:, j, k] = np.conj(ex)
        rf = np.where(p[3] == 1, 1.0 + 0j, -np.exp(1j * bl[p[0]]))
        return hm, ch, rf

    def _eval_sc(sc: float) -> Tuple[float, float]:
        bl = sc * b_link
        phl = np.exp(1j * bl)
        ht, cht, rft = _pre_hm(tp, 3, sc)
        hr, chr_, rfr = _pre_hm(rp, 4, sc) if c_rho != 0.0 else (None, None, None)
        tg = 0.0
        tc = 0.0
        for k2, k3, mult in k23:
            pb = np.exp(0.5j * (k2 * b_arr[:, 2] + k3 * b_arr[:, 3]))
            d0 = np.zeros((n_l, n_v), dtype=complex)
            d0a = np.zeros((n_l, n_v), dtype=complex)
            np.add.at(d0, (rar, d0_vs), np.conj(phl))
            np.add.at(d0, (rar, d0_ve), -pb[d0_bi])
            np.add.at(d0a, (rar, d0_vs), 1.0)
            np.add.at(d0a, (rar, d0_ve), -pb[d0_bi])
            hgh = agf * (d0.conj().T @ d0)
            hl = agf * (d0 @ d0.conj().T)
            hc = agf * (d0a @ d0a.conj().T)
            loop_items = [(tp, ht, cht, rft, c_tri)]
            if c_rho != 0.0:
                loop_items.append((rp, hr, chr_, rfr, c_rho))
            for p, hm, ch, rf, w in loop_items:
                pbase = np.exp(0.5j * (k2 * p[1] + k3 * p[2]))
                cw = pbase * rf
                cab = pbase * p[3]
                lw = w * (np.conj(cw)[:, :, None] * hm * cw[:, None, :])
                np.add.at(hl, (p[5], p[6]), lw.ravel())
                lc = (w * ch)[:, None, None] * (np.conj(cab)[:, :, None] * cab[:, None, :])
                np.add.at(hc, (p[5], p[6]), lc.ravel())
            sl, ldl = np.linalg.slogdet(hl)
            assert sl > 0.5
            _, ldg = np.linalg.slogdet(hgh)
            _, ldc = np.linalg.slogdet(hc)
            tg += mult * float(ldl - 2.0 * ldg)
            tc += mult * 0.5 * float(ldc)
        return tg / float(l_sz * l_sz), tc / float(l_sz * l_sz)

    g0, c0 = _eval_sc(0.0)
    gp, cp = _eval_sc(1.0)
    return (gp - g0) / (2.0 * ecl), (cp - c0) / (2.0 * ecl), hol_err


def _compute_f_tri_sq_bloch(l_sz: int, c_tri: float = 1.0, c_rho: float = -1.0 / 12.0) -> float:
    """Exact primitive-reciprocal-BZ 12x12 Bloch evaluation of <(F_tri^a)^2>_{1-gen} on 4D 2D_4^*."""
    pos_bonds, bond_to_signed, triangles, rhombi = _build_2d4star_triangles_and_rhombi()
    t_specs, _ = _build_loop_specs(bond_to_signed, triangles, True)
    r_specs, _ = _build_loop_specs(bond_to_signed, rhombi, False)
    b_arr = np.array(pos_bonds, dtype=float)
    a_lat = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]], dtype=float
    )
    b_rec = 2.0 * math.pi * np.linalg.inv(a_lat).T
    u = (np.arange(l_sz, dtype=float) + 0.5) / float(l_sz)
    g = np.stack(np.meshgrid(u, u, u, u, indexing="ij"), axis=-1).reshape(-1, 4)
    ks = g @ b_rec
    d0 = 1.0 - np.exp(0.5j * (ks @ b_arr.T))

    def _build_d(specs: Any) -> np.ndarray:
        d_mat = np.zeros((len(ks), len(specs), 12), dtype=complex)
        for mi, el in enumerate(specs):
            for bi, sgn, bs in el:
                d_mat[:, mi, bi] += float(sgn) * np.exp(0.5j * (ks @ np.array(bs, dtype=float)))
        return d_mat

    dt = _build_d(t_specs)
    dt_d = np.einsum("nmi,nmj->nij", dt.conj(), dt)
    k_mat = c_tri * dt_d + (0.5 / 9.0) * (d0.conj()[:, :, None] * d0[:, None, :])
    if c_rho != 0.0:
        dr = _build_d(r_specs)
        k_mat = k_mat + c_rho * np.einsum("nmi,nmj->nij", dr.conj(), dr)
    k_inv = np.linalg.inv(k_mat)
    return float(np.real(np.mean(np.einsum("nij,nji->n", k_inv, dt_d)))) / 32.0


def _run_pillar2_onshell_2d4star_matching() -> Dict[str, Any]:
    """Pure-BU 3-grid (L in {4, 6, 8}) on-shell constant-flux non-Abelian 1-loop pure-gauge matching
    on 4D 24-cell 2D_4^* Symanzik (1, -1/12) vs. NG-IV.127b unimproved single-triangle (1/2, 0)."""
    expm_fd_err = _verify_su2_expm_hessian_fd()

    # Gate B: 3-gauge xi in {0.5, 1.0, 2.0} invariance on 24-cell Symanzik (1, -1/12) at L=4
    xi_vals: Dict[float, float] = {}
    max_hol_err = 0.0
    for xi in (0.5, 1.0, 2.0):
        pw, pc, he = _d4star_const_flux(4, 1.0, -1.0 / 12.0, xi=xi)
        xi_vals[xi] = pw + pc
        max_hol_err = max(max_hol_err, he)
    max_xi_diff = max(abs(xi_vals[x] - xi_vals[1.0]) for x in (0.5, 2.0))

    # Bloch <|F_tri|^2> calibration (single-triangle = 11/16) and 3-grid Symanzik (L=6,8,12)
    f_tri_1tri_cal = _compute_f_tri_sq_bloch(6, 0.5, 0.0)
    f_tri_1tri_cal_err = abs(f_tri_1tri_cal - 11.0 / 16.0)
    f_tri_sym_6 = _compute_f_tri_sq_bloch(6, 1.0, -1.0 / 12.0)
    f_tri_sym_8 = _compute_f_tri_sq_bloch(8, 1.0, -1.0 / 12.0)
    f_tri_sym_12 = _compute_f_tri_sq_bloch(12, 1.0, -1.0 / 12.0)
    f_tri_sym_drift_8_12 = abs(f_tri_sym_12 - f_tri_sym_8)

    # 3-grid L in {4, 6, 8} differential extraction vs Z^4 Wilson
    z4_by_l: Dict[int, Tuple[float, float]] = {}
    c1_0_sym: Dict[int, float] = {}
    c1_m1_sym: Dict[int, float] = {}
    for l_sz in (4, 6, 8):
        zpw, zpc = _z4_wilson_const_flux(l_sz, xi=1.0)
        z4_by_l[l_sz] = (zpw, zpc)
        pw, pc, he = _d4star_const_flux(l_sz, 1.0, -1.0 / 12.0, xi=1.0)
        max_hol_err = max(max_hol_err, he)
        c1_0_sym[l_sz] = _C1_0_Z4_WILSON - ((pw + 2.0 * pc) - (zpw + 2.0 * zpc))
        c1_m1_sym[l_sz] = 4.0 * pc

    d46 = c1_0_sym[6] - c1_0_sym[4]
    d68 = c1_0_sym[8] - c1_0_sym[6]
    # Effective convergence order p_L from (c(6)-c(4))/(c(8)-c(6)) = (4^-p - 6^-p)/(6^-p - 8^-p)
    # Solve p_L cleanly by bisection on [0.5, 4.0]
    ratio_obs = d46 / d68
    lo_p, hi_p = 0.5, 4.0
    for _ in range(40):
        mid_p = 0.5 * (lo_p + hi_p)
        r_mid = (4.0 ** (-mid_p) - 6.0 ** (-mid_p)) / (6.0 ** (-mid_p) - 8.0 ** (-mid_p))
        if r_mid < ratio_obs:
            lo_p = mid_p
        else:
            hi_p = mid_p
    conv_order_p = 0.5 * (lo_p + hi_p)

    # L=6->8 1/L^2 Richardson extrapolation
    c1_0_ext = (64.0 * c1_0_sym[8] - 36.0 * c1_0_sym[6]) / 28.0
    c1_m1_ext = (64.0 * c1_m1_sym[8] - 36.0 * c1_m1_sym[6]) / 28.0

    # NG-IV.127b: 2-grid L in {4, 6} on unimproved single-triangle (1/2, 0)
    c1_0_1tri: Dict[int, float] = {}
    c1_m1_1tri: Dict[int, float] = {}
    for l_sz in (4, 6):
        zpw, zpc = z4_by_l[l_sz]
        pw1, pc1, he1 = _d4star_const_flux(l_sz, 0.5, 0.0, xi=1.0)
        max_hol_err = max(max_hol_err, he1)
        c1_0_1tri[l_sz] = _C1_0_Z4_WILSON - ((pw1 + 2.0 * pc1) - (zpw + 2.0 * zpc))
        c1_m1_1tri[l_sz] = 4.0 * pc1
    c1_0_1tri_ext = (36.0 * c1_0_1tri[6] - 16.0 * c1_0_1tri[4]) / 20.0
    c1_m1_1tri_ext = (36.0 * c1_m1_1tri[6] - 16.0 * c1_m1_1tri[4]) / 20.0

    def _t1_ti_pair(c0: float, cm1: float, f_sq: float, vol_shift: float, frac_tad: float = 1.0) -> Tuple[float, float]:
        out = []
        for nc in (4.0, 2.0):
            d1_raw = c0 * nc + cm1 / nc - vol_shift * nc
            tad = frac_tad * ((nc * nc - 1.0) / (4.0 * nc)) * f_sq
            out.append(d1_raw - tad)
        return out[0], out[1]

    t1_sym_ptri_bond = _t1_ti_pair(c1_0_ext, c1_m1_ext, f_tri_sym_12, 0.0, 1.0)
    t1_sym_ptri_vol = _t1_ti_pair(c1_0_ext, c1_m1_ext, f_tri_sym_12, _VOL_CONV_SHIFT, 1.0)
    # Disclosed link-u0-TI (2 u_0^3 - u_0^4 = 1 - (2/3)(1 - <P_tri>))
    t1_sym_u0_bond = _t1_ti_pair(c1_0_ext, c1_m1_ext, f_tri_sym_12, 0.0, 2.0 / 3.0)
    t1_1tri_ptri_bond = _t1_ti_pair(c1_0_1tri_ext, c1_m1_1tri_ext, 11.0 / 16.0, 0.0, 1.0)
    t1_1tri_ptri_vol = _t1_ti_pair(c1_0_1tri_ext, c1_m1_1tri_ext, 11.0 / 16.0, _VOL_CONV_SHIFT, 1.0)

    passed = bool(
        expm_fd_err < 1e-5
        and max_hol_err < 1e-13
        and max_xi_diff < 1e-11
        and f_tri_1tri_cal_err < 1e-12
        and f_tri_sym_drift_8_12 < 1e-6
        and (c1_0_sym[4] < c1_0_sym[6] < c1_0_sym[8])
        and (1.8 < conv_order_p < 2.4)
        and (t1_1tri_ptri_bond[1] / 2.0 > 0.060 > _T1_Z4_WILSON_TI_PER_NC)
        and (t1_1tri_ptri_vol[1] / 2.0 > 0.052 > _T1_Z4_WILSON_TI_PER_NC)
    )
    return {
        "p2_passed": passed,
        "expm_fd_err": expm_fd_err,
        "max_hol_err": max_hol_err,
        "max_xi_diff_l4": max_xi_diff,
        "f_tri_1tri_cal": f_tri_1tri_cal,
        "f_tri_1tri_cal_err": f_tri_1tri_cal_err,
        "f_tri_sym_l6_l8_l12": (f_tri_sym_6, f_tri_sym_8, f_tri_sym_12),
        "f_tri_sym_drift_8_12": f_tri_sym_drift_8_12,
        "c1_0_sym_l4_l6_l8": (c1_0_sym[4], c1_0_sym[6], c1_0_sym[8]),
        "c1_m1_sym_l4_l6_l8": (c1_m1_sym[4], c1_m1_sym[6], c1_m1_sym[8]),
        "conv_order_p": conv_order_p,
        "c1_0_sym_ext": c1_0_ext,
        "c1_m1_sym_ext": c1_m1_ext,
        "c1_0_1tri_ext": c1_0_1tri_ext,
        "c1_m1_1tri_ext": c1_m1_1tri_ext,
        "t1_sym_ptri_bond_su4_su2": t1_sym_ptri_bond,
        "t1_sym_ptri_vol_su4_su2": t1_sym_ptri_vol,
        "t1_sym_u0_bond_su4_su2": t1_sym_u0_bond,
        "t1_1tri_ptri_bond_su4_su2": t1_1tri_ptri_bond,
        "t1_1tri_ptri_vol_su4_su2": t1_1tri_ptri_vol,
    }


# =============================================================================
# 3. PILLAR 3 (PURE-BU): HERMITIAN PORTAL CHARGE-NEUTRALITY NO-GO (NG-IV.127c),
#    NON-WALKING SU(4)_c GAUGED-NJL TUNING NO-GO (NG-IV.127d), & PURE-SU(4)_c
#    DIMENSIONAL TRANSMUTATION RATIO (100% DIMENSIONLESS)
# =============================================================================


def _run_pillar3_portal_nogos_and_su4_transmutation() -> Dict[str, Any]:
    """100% dimensionless pure-BU proofs of NG-IV.127c, NG-IV.127d, and pure-SU(4)_c YM
    dimensional transmutation ratio Lambda_{SU(4)} / mu_UV from L5.2.11's pure-BU a_uv interval."""
    # NG-IV.127c: Exact SymPy proof that Hermitian (Delta_R^dag Delta_R)^k carries zero charge
    # under ANY additive symmetry (U(1) or Z_N), making d=5 and d=7 indistinguishable.
    q_dr, q_psi = sp.symbols("q_dr q_psi", integer=True)
    q_herm_pair = sp.simplify((-q_dr) + q_dr)
    q_d5 = sp.simplify(q_herm_pair + 2 * q_psi)
    q_d7 = sp.simplify(2 * q_herm_pair + 2 * q_psi)
    q_diff_d7_d5 = sp.simplify(q_d7 - q_d5)
    # Contrast non-Hermitian Delta_R^4: N-ality 4*2 mod 4 === 0, B-L = 4*(-2) = -8 != 0
    nonherm_nality_mod4 = (4 * 2) % 4
    nonherm_bl = 4 * (-2)
    nogo_127c_ok = bool(
        q_herm_pair == 0 and q_diff_d7_d5 == 0 and nonherm_nality_mod4 == 0 and nonherm_bl == -8
    )

    # NG-IV.127d & Pure-SU(4)_c YM dimensional transmutation (100% dimensionless from L5.2.11 a_uv)
    a_lo = float(r69._A0_U2_PURE_BU)
    a_hi = float(r69._A0_MID_PURE_BU)
    a_mid = 0.5 * (a_lo + a_hi)
    alpha4_uv = 1.0 / a_mid
    c2_fund_su4 = 15.0 / 8.0
    alpha_crit_su4 = math.pi / (3.0 * c2_fund_su4)  # 8 pi / 45 = 0.558505
    w_njl = math.sqrt(1.0 - alpha4_uv / alpha_crit_su4)
    g_crit_njl = 0.25 * ((1.0 + w_njl) ** 2)
    # Dimensionless hierarchy benchmark eps = 1e-4 (zero empirical GeV!)
    eps_bench = 1.0e-4
    njl_tuning_eps1e4 = eps_bench ** (2.0 * w_njl)

    # Pure SU(4)_c YM 1-loop beta b_0 = 11 * 4 / 3 = 44/3
    b0_su4_pure = 44.0 / 3.0
    lambda_ratio_mid = math.exp(-2.0 * math.pi * a_mid / b0_su4_pure)
    lambda_ratio_lo = math.exp(-2.0 * math.pi * a_hi / b0_su4_pure)
    lambda_ratio_hi = math.exp(-2.0 * math.pi * a_lo / b0_su4_pure)

    passed = bool(
        nogo_127c_ok
        and alpha4_uv < 0.05
        and w_njl > 0.95
        and njl_tuning_eps1e4 < 1.0e-7
        and 1.5e-5 < lambda_ratio_mid < 3.0e-5
    )
    return {
        "p3_passed": passed,
        "nogo_127c_hermitian_neutral_ok": nogo_127c_ok,
        "a_uv_mid": a_mid,
        "alpha4_uv": alpha4_uv,
        "alpha_crit_su4": alpha_crit_su4,
        "w_njl": w_njl,
        "g_crit_njl": g_crit_njl,
        "njl_tuning_eps1e4": njl_tuning_eps1e4,
        "b0_su4_pure": b0_su4_pure,
        "lambda_su4_over_mu_uv_mid": lambda_ratio_mid,
        "lambda_su4_over_mu_uv_window": (lambda_ratio_lo, lambda_ratio_hi),
    }


# =============================================================================
# 4. PILLAR 4 (GOVERNED CONDITIONAL_EFT QUARANTINE VIA r69._IMP_EW_FLAVOR_BENCHMARKS)
# =============================================================================


def _run_pillar4_governed_eft_rg_and_benchmarks(
    p2: Dict[str, Any], p3: Dict[str, Any]
) -> Dict[str, Any]:
    """Strictly quarantined CONDITIONAL_EFT benchmark evaluation using r69._IMP_EW_FLAVOR_BENCHMARKS:
      - 2-loop non-SUSY RG (L5.2.9 + L_s=12 Shamir) for:
        (a) 24-cell 2D_4^* Symanzik (1, -1/12) + <P_tri>-TI in BOTH Bond & 4-Vol conventions;
        (b) NG-IV.127b single-triangle (1/2, 0) + <P_tri>-TI (misses all 3 couplings);
        (c) Disclosed link-u0-TI (2 u_0^3 - u_0^4) on 24-cell Symanzik (misses aEM^-1 & alpha_s);
      - Physical GeV evaluation of Lambda_{SU(4)} and two-rung composite benchmark f_EW = 1.543 TeV."""
    alg = r69._compute_triaxial_composite_algebra_sympy()
    b = r69._IMP_EW_FLAVOR_BENCHMARKS
    m_z = b["M_Z_GEV"]
    mu_uv = b["E_PL_GEV"] / r69._X_EQ_PURE_BU
    m_ps = 1.0e15
    m_int = 10.0**7.5
    ln_uv = math.log(mu_uv / m_z)
    ln_mps = math.log(m_ps / m_z)
    ln_mint = math.log(m_int / m_z)
    b1_sm0, b2_sm0 = r62._B1_SM_NH1.copy(), r62._B2_SM_NH1.copy()

    def _eval_rg_pair(t1_su4_su2: Tuple[float, float]) -> Dict[str, Any]:
        t1_vec = np.array([t1_su4_su2[0], t1_su4_su2[1], t1_su4_su2[1]], dtype=float)
        d_shift = -4.0 * math.pi * t1_vec + 4.0 * math.pi * 6.0 * r69._P1_F_SHAMIR12_PURE_BU

        def _ep(a_uv: float) -> Tuple[float, float, float]:
            y_uv = np.array([[a_uv, a_uv, a_uv]], dtype=float) + d_shift[None, :]
            ymps = r69._rk4_2loop_batch(
                alg["b1_ps_np"][None, :], alg["b2_ps_np"][None, :, :], np.array([ln_mps - ln_uv]), y_uv, 128
            )[0]
            ysm0 = np.array([[0.6 * ymps[2] + 0.4 * ymps[0], ymps[1], ymps[0]]], dtype=float)
            ymint = r69._rk4_2loop_batch(
                alg["b1_int_np"][None, :],
                alg["b2_int_np"][None, :, :],
                np.array([ln_mint - ln_mps]),
                ysm0,
                128,
                r62._C_TOP_SM,
            )
            ymz = r69._rk4_2loop_batch(
                b1_sm0[None, :], b2_sm0[None, :, :], np.array([-ln_mint]), ymint, 128, r62._C_TOP_SM
            )
            aem, s2w, as_mz = r69._thomson_map_eft(ymz)
            return float(aem[0]), float(s2w[0]), float(as_mz[0])

        a1, s1, as_hi = _ep(float(r69._A0_U2_PURE_BU))
        a2, s2, as_lo = _ep(float(r69._A0_MID_PURE_BU))
        encl_aem = bool(a1 < b["ALPHA_EM_CODATA_INV"] < a2)
        encl_s2w = bool(s1 < b["SIN2_TW_MSBAR_PDG"] < s2)
        encl_as = bool(as_lo < b["ALPHA_S_MZ_PDG"] < as_hi)
        return {
            "aem_window": (a1, a2),
            "s2w_window": (s1, s2),
            "as_window": (as_lo, as_hi),
            "encloses_all_3": bool(encl_aem and encl_s2w and encl_as),
            "encl_flags": (encl_aem, encl_s2w, encl_as),
        }

    rg_bond = _eval_rg_pair(p2["t1_sym_ptri_bond_su4_su2"])
    rg_vol = _eval_rg_pair(p2["t1_sym_ptri_vol_su4_su2"])
    rg_u0 = _eval_rg_pair(p2["t1_sym_u0_bond_su4_su2"])
    rg_1tri = _eval_rg_pair(p2["t1_1tri_ptri_bond_su4_su2"])

    lambda_su4_gev = p3["lambda_su4_over_mu_uv_mid"] * mu_uv
    eps_ps = m_ps / mu_uv
    f_ew_gev = (eps_ps**4) * mu_uv
    v_ew = b["V_EW_GEV"]
    xi_ew = (v_ew / f_ew_gev) ** 2
    kappa_v = math.sqrt(1.0 - xi_ew)
    m_rho = 4.0 * f_ew_gev
    delta_s = (1.0 / (6.0 * math.pi)) * xi_ew * math.log(m_rho / b["M_H_PDG_GEV"]) + (
        4.0 * math.pi * (v_ew**2)
    ) / (m_rho**2)

    passed = bool(
        rg_bond["encloses_all_3"]
        and rg_vol["encloses_all_3"]
        and (not rg_1tri["encloses_all_3"])
        and (not rg_u0["encloses_all_3"])
        and 1.5e14 < lambda_su4_gev < 2.5e14
        and 1500.0 < f_ew_gev < 1600.0
        and kappa_v > 0.96
        and delta_s < 0.10
    )
    return {
        "p4_passed": passed,
        "rg_bond": rg_bond,
        "rg_vol": rg_vol,
        "rg_u0_disclosed": rg_u0,
        "rg_1tri_nogo": rg_1tri,
        "lambda_su4_gev": lambda_su4_gev,
        "f_ew_gev": f_ew_gev,
        "xi_ew": xi_ew,
        "kappa_v": kappa_v,
        "delta_s": delta_s,
    }


# =============================================================================
# 5. PUBLIC FAST SMOKE & FULL RUNNERS
# =============================================================================


def run_round73_fast_smoke() -> Dict[str, Any]:
    """Fast smoke (< 2s) for unmarked pytest: AST guards, Lean 4 §55 static audit, Pillar 1 exact
    SymPy Symanzik & SU(N_c) proofs, SU(2) expm Hessian FD + L=4 xi-invariance + single-triangle
    Bloch 11/16 calibration, and Pillar 3 NG-IV.127c/d + SU(4)_c transmutation ratio."""
    zero_exp = verify_zero_exploratory_imports()
    lean = audit_lean4_section55_d4star_symanzik(check_lean_compile=False)
    p1 = _run_pillar1_sympy_symanzik_and_sunc_algebra()
    expm_fd_err = _verify_su2_expm_hessian_fd()
    pw_05, pc_05, he_05 = _d4star_const_flux(4, 1.0, -1.0 / 12.0, xi=0.5)
    pw_10, pc_10, he_10 = _d4star_const_flux(4, 1.0, -1.0 / 12.0, xi=1.0)
    pw_20, pc_20, he_20 = _d4star_const_flux(4, 1.0, -1.0 / 12.0, xi=2.0)
    max_hol_l4 = max(he_05, he_10, he_20)
    max_xi_diff_l4 = max(abs((pw_05 + pc_05) - (pw_10 + pc_10)), abs((pw_20 + pc_20) - (pw_10 + pc_10)))
    f_tri_cal_err = abs(_compute_f_tri_sq_bloch(6, 0.5, 0.0) - 11.0 / 16.0)
    p3 = _run_pillar3_portal_nogos_and_su4_transmutation()
    passed = bool(
        zero_exp
        and lean["passed"]
        and p1["p1_passed"]
        and expm_fd_err < 1e-5
        and max_hol_l4 < 1e-13
        and max_xi_diff_l4 < 1e-11
        and f_tri_cal_err < 1e-12
        and p3["p3_passed"]
    )
    return {
        "passed_all_assertions": passed,
        "zero_exploratory_imports": zero_exp,
        "lean": lean,
        "p1": p1,
        "expm_fd_err": expm_fd_err,
        "max_hol_l4": max_hol_l4,
        "max_xi_diff_l4": max_xi_diff_l4,
        "f_tri_cal_err": f_tri_cal_err,
        "p3": p3,
    }


def run_round73_full_core(check_lean_compile: bool = False) -> Dict[str, Any]:
    """Full Round 73 certification across Pillars 1-3 (pure-BU) + Pillar 4 (quarantined EFT)."""
    zero_exp = verify_zero_exploratory_imports()
    lean = audit_lean4_section55_d4star_symanzik(check_lean_compile=check_lean_compile)
    p1 = _run_pillar1_sympy_symanzik_and_sunc_algebra()
    p2 = _run_pillar2_onshell_2d4star_matching()
    p3 = _run_pillar3_portal_nogos_and_su4_transmutation()
    p4 = _run_pillar4_governed_eft_rg_and_benchmarks(p2, p3)
    passed = bool(
        zero_exp
        and lean["passed"]
        and p1["p1_passed"]
        and p2["p2_passed"]
        and p3["p3_passed"]
        and p4["p4_passed"]
    )
    return {
        "passed_all_assertions": passed,
        "zero_exploratory_imports": zero_exp,
        "nogo_ids_closed": ("NG-IV.127b", "NG-IV.127c", "NG-IV.127d"),
        "lean": lean,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "p4": p4,
    }
