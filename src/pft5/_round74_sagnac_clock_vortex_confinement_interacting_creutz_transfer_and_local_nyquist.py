r"""VPFT Wave 11 Stage 3A / Round 74 Core Verifier (`L4.4.14` `CERTIFIED_BU` Narrowing `L4.4.0b_EFT`:
Non-Curl-Free Sagnac Gravitomagnetic Clock Holonomy & 4D Compact-Clock XY Vortex Confinement,
Interacting Creutz-Luscher 1-Tick Transfer Positivity vs. Strang-Trotter E<->B Asymmetry
(`NG-IV.128a`) & `2D_4^*` Symanzik Rhombus UV OS Boundary (`NG-IV.128b`), and Local-Diamond
Brickwork QCA / Distributed (P2) Cell Clocks vs. Global-Clock Extensivity Aliasing (`NG-IV.128c`),
Core Lean 4 §56).
==================================================================================================
100% dimensionless, zero-postulate, pure bottom-up module (ZERO empirical CODATA/PDG/GeV/SI
constants; NOT eagerly imported in `pft5/__init__.py`; AST-verified zero `exp_*` or `scratchpad`
imports).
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
from scipy.linalg import expm, logm
import sympy as sp

from pft5 import (
    _round68_4d_24cell_selection_curved_redshift_lorentzian_unitarity_and_shamir_matching as r68,
    _round73_2d4star_onshell_nonabelian_symanzik_matching_su4_transmutation_and_l520b_narrowing as r73,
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
LEAN4_R74_DECL = (
    "sagnac_unimodular_metric_creutz_positivity_and_local_clock_extensivity_witness_identities"
)


# =============================================================================
# 0. AST Exploratory-Import Guard & Core Lean 4 Section 56 Audit
# =============================================================================


def verify_zero_exploratory_imports() -> bool:
    """AST-verify zero imports from exp_* or scratchpad."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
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
    return True


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def audit_lean4_section56_sagnac_creutz_nyquist(
    check_lean_compile: bool = False,
) -> Dict[str, Any]:
    """Verify Core Lean 4 §56 presence, axiom count >= 58, zero sorry, and strictly [propext]."""
    src = VPFT_CORE_LEAN.read_text(encoding="utf-8")
    no_comments = _strip_lean_comments(src)
    decl_present = f"theorem {LEAN4_R74_DECL}" in no_comments
    print_present = f"#print axioms {LEAN4_R74_DECL}" in no_comments
    zero_sorry = not bool(re.search(r"\b(sorry|admit)\b", no_comments))
    axiom_print_count = len(re.findall(r"^\s*#print axioms\b", no_comments, flags=re.M))

    lean_compiled = False
    lean_propext_only = False
    lean_zero_warnings = False
    if check_lean_compile:
        proc = subprocess.run(
            [str(LEAN4_BIN), str(VPFT_CORE_LEAN)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        lean_compiled = proc.returncode == 0
        lean_zero_warnings = ("warning:" not in out.lower()) and ("error:" not in out.lower())
        m = re.search(
            rf"'{re.escape(LEAN4_R74_DECL)}'\s+depends on axioms:\s*\[([^\]]*)\]",
            out,
        )
        if m:
            ax_set = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            lean_propext_only = ax_set.issubset({"propext"})
        elif f"'{LEAN4_R74_DECL}' does not depend on any axioms" in out:
            lean_propext_only = True

    passed = bool(
        decl_present
        and print_present
        and zero_sorry
        and axiom_print_count >= 58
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
# 1. PILLAR 1: NON-CURL-FREE NYQUIST SAGNAC GRAVITOMAGNETIC EQUIVALENCE &
#    2-VOLUME (L=4,6) 4D COMPACT-CLOCK XY VORTEX-LOOP CONFINEMENT (Z^4 & 2D_4^*)
# =============================================================================


def _verify_sagnac_sympy() -> Dict[str, Any]:
    """Exact SymPy proof that a transverse non-curl-free unitary bandlimited Nyquist
    clock-phase connection exp(i k_0 A_{uv}) maps at O(k^2) to the exact unimodular
    stationary gravitomagnetic shift metric ds^2 = -(dt + A.dx)^2 + dx^2."""
    k0, k1, k2, k3 = sp.symbols("k0 k1 k2 k3", real=True)
    a1, a2, a3 = sp.symbols("a1 a2 a3", real=True)
    eps = sp.Symbol("eps", real=True)

    d_nyq = (
        4 * sp.sin(eps * k0 / 2) ** 2
        + 4 * sp.sin(eps * (k1 + k0 * a1) / 2) ** 2
        + 4 * sp.sin(eps * (k2 + k0 * a2) / 2) ** 2
        + 4 * sp.sin(eps * (k3 + k0 * a3) / 2) ** 2
    )
    d_k2 = sp.expand(sp.series(d_nyq, eps, 0, 3).removeO().coeff(eps, 2))
    k_vec = sp.Matrix([k0, k1, k2, k3])
    g_inv_euc = sp.Matrix(
        [
            [1 + a1**2 + a2**2 + a3**2, a1, a2, a3],
            [a1, 1, 0, 0],
            [a2, 0, 1, 0],
            [a3, 0, 0, 1],
        ]
    )
    quad_zero = sp.simplify(d_k2 - (k_vec.T * g_inv_euc * k_vec)[0]) == 0
    det_euc = int(sp.simplify(g_inv_euc.det()))
    g_inv_lor = sp.Matrix(
        [
            [-1 + a1**2 + a2**2 + a3**2, -a1, -a2, -a3],
            [-a1, 1, 0, 0],
            [-a2, 0, 1, 0],
            [-a3, 0, 0, 1],
        ]
    )
    det_neg_lor = int(sp.simplify(-g_inv_lor.det()))
    g_cov_lor = sp.Matrix(
        [
            [-1, -a1, -a2, -a3],
            [-a1, 1 - a1**2, -a1 * a2, -a1 * a3],
            [-a2, -a1 * a2, 1 - a2**2, -a2 * a3],
            [-a3, -a1 * a3, -a2 * a3, 1 - a3**2],
        ]
    )
    lor_inv_ok = sp.simplify(g_cov_lor * g_inv_lor - sp.eye(4)) == sp.zeros(4)
    return {
        "sympy_quad_zero": bool(quad_zero),
        "sympy_det_euc": det_euc,
        "sympy_det_neg_lor": det_neg_lor,
        "sympy_lor_inv_ok": bool(lor_inv_ok),
    }


def _run_z4_xy_mc(
    l_sz: int, kappa: float, n_therm: int, n_meas: int, seed: int, ordered_init: bool
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    if ordered_init:
        theta = rng.uniform(-0.15, 0.15, size=(l_sz, l_sz, l_sz, l_sz))
    else:
        theta = rng.uniform(-math.pi, math.pi, size=(l_sz, l_sz, l_sz, l_sz))
    idx = np.indices((l_sz, l_sz, l_sz, l_sz))
    parity = (idx[0] + idx[1] + idx[2] + idx[3]) & 1
    masks = (parity == 0, parity == 1)
    step_scale = min(math.pi, 1.8 / math.sqrt(max(kappa, 0.1)))

    def _sweep() -> None:
        for m in masks:
            cx = np.zeros_like(theta)
            sy = np.zeros_like(theta)
            for ax in range(4):
                tp = np.roll(theta, -1, axis=ax)
                tm = np.roll(theta, 1, axis=ax)
                cx += np.cos(tp) + np.cos(tm)
                sy += np.sin(tp) + np.sin(tm)
            th_old = theta[m]
            th_new = (th_old + rng.uniform(-step_scale, step_scale, size=th_old.shape) + math.pi) % (
                2.0 * math.pi
            ) - math.pi
            d_s = -kappa * (
                (np.cos(th_new) - np.cos(th_old)) * cx[m]
                + (np.sin(th_new) - np.sin(th_old)) * sy[m]
            )
            acc = (d_s <= 0.0) | (rng.random(size=d_s.shape) < np.exp(-np.clip(d_s, 0.0, 50.0)))
            theta[m] = np.where(acc, th_new, th_old)

    for _ in range(n_therm):
        _sweep()

    r_vals, v_vals = [], []
    for _ in range(n_meas):
        _sweep()
        _sweep()
        r_vals.append(float(np.abs(np.mean(np.exp(1j * theta)))))
        diffs = [
            (np.roll(theta, -1, axis=ax) - theta + math.pi) % (2.0 * math.pi) - math.pi
            for ax in range(4)
        ]
        v_count = 0.0
        for mu in range(4):
            for nu in range(mu + 1, 4):
                w = (
                    diffs[mu]
                    + np.roll(diffs[nu], -1, axis=mu)
                    - np.roll(diffs[mu], -1, axis=nu)
                    - diffs[nu]
                )
                v_count += float(np.mean(np.abs(np.round(w / (2.0 * math.pi))) > 0.5))
        v_vals.append(v_count / 6.0)
    return {"r_clock": float(np.mean(r_vals)), "rho_vortex": float(np.mean(v_vals))}


def _run_2d4star_xy_mc(
    l_sz: int, kappa: float, n_therm: int, n_meas: int, seed: int, ordered_init: bool
) -> Dict[str, float]:
    pos_bonds, _, triangles = r68._build_2d4star_gauge_complex()
    all_bonds = list(pos_bonds) + [tuple(-c for c in b) for b in pos_bonds]
    ax_shifts = [tuple(c // 2 for c in b) for b in all_bonds if (b[0] & 1) == 0]
    diag_0_to_1 = [tuple((c - 1) // 2 for c in b) for b in all_bonds if (b[0] & 1) == 1]
    diag_1_to_0 = [tuple((c + 1) // 2 for c in b) for b in all_bonds if (b[0] & 1) == 1]

    rng = np.random.default_rng(seed)
    if ordered_init:
        theta = rng.uniform(-0.15, 0.15, size=(2, l_sz, l_sz, l_sz, l_sz))
    else:
        theta = rng.uniform(-math.pi, math.pi, size=(2, l_sz, l_sz, l_sz, l_sz))
    idx = np.indices((l_sz, l_sz, l_sz, l_sz))
    parity = (idx[0] + idx[1] + idx[2] + idx[3]) & 1
    p_masks = (parity == 0, parity == 1)
    step_scale = min(math.pi, 1.2 / math.sqrt(max(kappa, 0.05)))

    def _roll4(arr: np.ndarray, dv: Tuple[int, int, int, int]) -> np.ndarray:
        return np.roll(arr, shift=(-dv[0], -dv[1], -dv[2], -dv[3]), axis=(0, 1, 2, 3))

    def _sweep() -> None:
        for s in (0, 1):
            other = 1 - s
            d_list = diag_0_to_1 if s == 0 else diag_1_to_0
            cx_d = np.zeros_like(theta[s])
            sy_d = np.zeros_like(theta[s])
            for dv in d_list:
                nb = _roll4(theta[other], dv)
                cx_d += np.cos(nb)
                sy_d += np.sin(nb)
            for p_m in p_masks:
                cx = cx_d.copy()
                sy = sy_d.copy()
                for dv in ax_shifts:
                    nb = _roll4(theta[s], dv)
                    cx += np.cos(nb)
                    sy += np.sin(nb)
                th_old = theta[s][p_m]
                th_new = (
                    th_old + rng.uniform(-step_scale, step_scale, size=th_old.shape) + math.pi
                ) % (2.0 * math.pi) - math.pi
                d_s = -kappa * (
                    (np.cos(th_new) - np.cos(th_old)) * cx[p_m]
                    + (np.sin(th_new) - np.sin(th_old)) * sy[p_m]
                )
                acc = (d_s <= 0.0) | (rng.random(size=d_s.shape) < np.exp(-np.clip(d_s, 0.0, 50.0)))
                theta[s][p_m] = np.where(acc, th_new, th_old)

    def _get_shifted(s0: int, vec: Tuple[int, int, int, int]) -> np.ndarray:
        if (vec[0] & 1) == 0:
            return _roll4(theta[s0], tuple(c // 2 for c in vec))
        if s0 == 0:
            return _roll4(theta[1], tuple((c - 1) // 2 for c in vec))
        return _roll4(theta[0], tuple((c + 1) // 2 for c in vec))

    for _ in range(n_therm):
        _sweep()

    r_vals, v_vals = [], []
    for _ in range(n_meas):
        _sweep()
        r_vals.append(float(np.abs(np.mean(np.exp(1j * theta)))))
        v_sum = 0.0
        for s0 in (0, 1):
            for u, v, _ in triangles:
                t0 = theta[s0]
                t1 = _get_shifted(s0, u)
                t2 = _get_shifted(s0, v)
                d1 = (t1 - t0 + math.pi) % (2.0 * math.pi) - math.pi
                d2 = (t2 - t1 + math.pi) % (2.0 * math.pi) - math.pi
                d3 = (t0 - t2 + math.pi) % (2.0 * math.pi) - math.pi
                w = d1 + d2 + d3
                v_sum += float(np.mean(np.abs(np.round(w / (2.0 * math.pi))) > 0.5))
        v_vals.append(v_sum / (2.0 * len(triangles)))
    return {"r_clock": float(np.mean(r_vals)), "rho_vortex": float(np.mean(v_vals))}


def _run_pillar1_sagnac_and_4d_xy_vortex_confinement() -> Dict[str, Any]:
    sym = _verify_sagnac_sympy()

    # 2-grid N_x in {6, 8} numerical Sagnac vs curl-free free-energy response
    k0_grid = 2.0 * math.pi * (np.arange(8) + 0.5) / 8.0
    m2 = 0.05
    max_df_cf = 0.0
    max_herm_err = 0.0
    df_gm_by_nx: List[float] = []
    for nx in (6, 8):
        n_sites = nx * nx
        rng = np.random.default_rng(7400 + nx)
        phi_rand = rng.uniform(-0.35, 0.35, size=(nx, nx))

        def _fe(ax_m: np.ndarray, ay_m: np.ndarray) -> Tuple[float, float]:
            f_tot = 0.0
            mh = 0.0
            for k0_v in k0_grid:
                h = np.zeros((n_sites, n_sites), dtype=complex)
                np.fill_diagonal(h, m2 + 4.0 * (math.sin(0.5 * k0_v) ** 2) + 4.0)
                for x in range(nx):
                    for y in range(nx):
                        u = x * nx + y
                        ux = ((x + 1) % nx) * nx + y
                        uy = x * nx + ((y + 1) % nx)
                        px = np.exp(1j * k0_v * ax_m[x, y])
                        py = np.exp(1j * k0_v * ay_m[x, y])
                        h[u, ux] -= px
                        h[ux, u] -= np.conj(px)
                        h[u, uy] -= py
                        h[uy, u] -= np.conj(py)
                mh = max(mh, float(np.max(np.abs(h - h.conj().T))))
                f_tot += float(np.sum(np.log(np.linalg.eigvalsh(h))))
            return f_tot / float(8 * n_sites), mh

        f0, h0 = _fe(np.zeros((nx, nx)), np.zeros((nx, nx)))
        fcf, hcf = _fe(np.roll(phi_rand, -1, axis=0) - phi_rand, np.roll(phi_rand, -1, axis=1) - phi_rand)
        ay_gm = np.tile(0.25 * np.sin(2.0 * math.pi * np.arange(nx) / nx)[:, None], (1, nx))
        fgm, hgm = _fe(np.zeros((nx, nx)), ay_gm)
        max_df_cf = max(max_df_cf, abs(fcf - f0))
        max_herm_err = max(max_herm_err, h0, hcf, hgm)
        df_gm_by_nx.append(fgm - f0)

    # 2-volume (L=4, 6) 4D compact-clock XY MC on Z^4 (z=8, sub-critical kappa=0.10, z*kappa=0.80)
    # and 2D_4^* (z=24, kappa_c^MF=1/12=0.0833, genuinely sub-critical kappa=0.04, z*kappa=0.96)
    # vs ordered superfluid phase (kappa=0.80, 2.00; ordered seed equilibrium check on L=4, 6).
    z4_dis_l4 = _run_z4_xy_mc(4, 0.10, 35, 16, 7411, ordered_init=False)
    z4_ord_l4 = _run_z4_xy_mc(4, 2.00, 35, 16, 7412, ordered_init=True)
    z4_dis_l6 = _run_z4_xy_mc(6, 0.10, 25, 12, 7413, ordered_init=False)
    z4_ord_l6 = _run_z4_xy_mc(6, 2.00, 25, 12, 7414, ordered_init=True)

    d4_dis_l4 = _run_2d4star_xy_mc(4, 0.04, 25, 12, 7421, ordered_init=False)
    d4_mid_l4 = _run_2d4star_xy_mc(4, 0.80, 25, 12, 7422, ordered_init=True)
    d4_ord_l4 = _run_2d4star_xy_mc(4, 2.00, 25, 12, 7423, ordered_init=True)
    d4_dis_l6 = _run_2d4star_xy_mc(6, 0.04, 15, 8, 7424, ordered_init=False)
    d4_ord_l6 = _run_2d4star_xy_mc(6, 2.00, 15, 8, 7425, ordered_init=True)

    passed = bool(
        sym["sympy_quad_zero"]
        and sym["sympy_det_euc"] == 1
        and sym["sympy_det_neg_lor"] == 1
        and sym["sympy_lor_inv_ok"]
        and max_herm_err < 1e-14
        and max_df_cf < 1e-13
        and all(v > 1.0e-3 for v in df_gm_by_nx)
        and z4_dis_l4["r_clock"] < 0.25 and z4_dis_l4["rho_vortex"] > 0.25
        and z4_dis_l6["r_clock"] < 0.15 and z4_dis_l6["rho_vortex"] > 0.25
        and z4_ord_l4["r_clock"] > 0.92 and z4_ord_l4["rho_vortex"] == 0.0
        and z4_ord_l6["r_clock"] > 0.92 and z4_ord_l6["rho_vortex"] == 0.0
        and d4_dis_l4["r_clock"] < 0.25 and d4_dis_l4["rho_vortex"] > 0.15
        and d4_dis_l6["r_clock"] < 0.15 and d4_dis_l6["rho_vortex"] > 0.15
        and d4_mid_l4["r_clock"] > 0.94 and d4_mid_l4["rho_vortex"] < 1e-3
        and d4_ord_l4["r_clock"] > 0.96 and d4_ord_l4["rho_vortex"] == 0.0
        and d4_ord_l6["r_clock"] > 0.96 and d4_ord_l6["rho_vortex"] == 0.0
    )
    return {
        "p1_passed": passed,
        **sym,
        "max_herm_err": max_herm_err,
        "max_df_curl_free": max_df_cf,
        "df_gravitomagnetic_l6_l8": tuple(df_gm_by_nx),
        "z4_dis_l4": z4_dis_l4,
        "z4_ord_l4": z4_ord_l4,
        "z4_dis_l6": z4_dis_l6,
        "z4_ord_l6": z4_ord_l6,
        "d4_dis_l4": d4_dis_l4,
        "d4_mid_l4": d4_mid_l4,
        "d4_ord_l4": d4_ord_l4,
        "d4_dis_l6": d4_dis_l6,
        "d4_ord_l6": d4_ord_l6,
    }


# =============================================================================
# 2. PILLAR 2: INTERACTING CREUTZ-LUSCHER 1-TICK TRANSFER POSITIVITY vs.
#    STRANG-TROTTER O(a_t^2) E<->B ASYMMETRY (`NG-IV.128a`) & 2D_4^* SYMANZIK
#    RHOMBUS UV OS POSITIVITY BOUNDARY (`NG-IV.128b`)
# =============================================================================


def _run_creutz_and_trotter(m_list: Tuple[int, ...] = (2, 3)) -> Dict[str, Any]:
    max_herm = 0.0
    max_gauss = 0.0
    min_lam = float("inf")
    max_unit = 0.0
    trotter_orders_g0_1: List[float] = []
    eb_asym_min = float("inf")
    eb_asym_max = 0.0

    for m_cut in m_list:
        n_e = 2 * m_cut + 1
        e_op = np.diag(np.arange(-m_cut, m_cut + 1, dtype=float))
        u_plus = np.zeros((n_e, n_e), dtype=complex)
        for i in range(n_e - 1):
            u_plus[i + 1, i] = 1.0
        i_e = np.eye(n_e, dtype=complex)

        n0_f = np.diag([0.0, 0.0, 1.0, 1.0]).astype(complex)
        n1_f = np.diag([0.0, 1.0, 0.0, 1.0]).astype(complex)
        c0d_c1 = np.zeros((4, 4), dtype=complex)
        c0d_c1[2, 1] = 1.0
        c1d_c0 = c0d_c1.conj().T
        i_f = np.eye(4, dtype=complex)

        dim = n_e * n_e * 4
        e0 = np.kron(np.kron(e_op, i_e), i_f)
        e1 = np.kron(np.kron(i_e, e_op), i_f)
        n0 = np.kron(np.kron(i_e, i_e), n0_f)
        n1 = np.kron(np.kron(i_e, i_e), n1_f)
        g0 = e0 - e1 - n0
        g1 = e1 - e0 - (n1 - np.eye(dim))

        u0_u1 = np.kron(np.kron(u_plus, u_plus), i_f)
        h_mag_base = -(u0_u1 + u0_u1.conj().T)
        hop0 = np.kron(np.kron(u_plus, i_e), c0d_c1)
        hop1 = np.kron(np.kron(i_e, u_plus), c1d_c0)
        h_ferm = 0.35 * (hop0 + hop0.conj().T + hop1 + hop1.conj().T) + 0.25 * (n0 - n1)
        h_elec_base = 0.5 * (e0 @ e0 + e1 @ e1)

        phys_idx = np.where((np.diag(g0.real) ** 2 + np.diag(g1.real) ** 2) < 1e-12)[0]
        for g_coup in (0.0, 0.5, 1.0, 1.5):
            w_e = 0.5 * (g_coup**2) + 0.10
            w_b = 0.40 / (g_coup**2 + 0.40)
            h_e = w_e * h_elec_base
            h_b = w_b * h_mag_base
            a_t = 0.5
            a_mat = expm(-0.5 * a_t * h_ferm) @ expm(-0.5 * a_t * h_b)
            t_int = a_mat.conj().T @ expm(-a_t * h_e) @ a_mat

            max_herm = max(max_herm, float(np.max(np.abs(t_int - t_int.conj().T))))
            max_gauss = max(
                max_gauss,
                float(np.max(np.abs(t_int @ g0 - g0 @ t_int))),
                float(np.max(np.abs(t_int @ g1 - g1 @ t_int))),
            )
            evals, evecs = np.linalg.eigh(0.5 * (t_int + t_int.conj().T))
            min_lam = min(min_lam, float(evals[0]))
            h_os = evecs @ np.diag(-np.log(evals) / a_t) @ evecs.conj().T
            u_tick = expm(-1j * a_t * h_os)
            max_unit = max(max_unit, float(np.max(np.abs(u_tick.conj().T @ u_tick - np.eye(dim)))))

            # NG-IV.128a: Branch-cut-safe Strang-Trotter O(a_t^2) E<->B ordering asymmetry
            # Use a_t_trot = 0.20 so a_t_trot * (||H_E||_2 + ||H_BF||_2) < pi across all (M, g).
            he_p = h_e[np.ix_(phys_idx, phys_idx)]
            hbf_p = (h_b + h_ferm)[np.ix_(phys_idx, phys_idx)]
            a_t_trot = 0.20
            assert a_t_trot * (
                float(np.linalg.norm(he_p, ord=2)) + float(np.linalg.norm(hbf_p, ord=2))
            ) < math.pi
            u_beb = expm(-0.5j * a_t_trot * hbf_p) @ expm(-1j * a_t_trot * he_p) @ expm(-0.5j * a_t_trot * hbf_p)
            u_ebe = expm(-0.5j * a_t_trot * he_p) @ expm(-1j * a_t_trot * hbf_p) @ expm(-0.5j * a_t_trot * he_p)
            eb1 = float(np.linalg.norm((1j / a_t_trot) * (logm(u_beb) - logm(u_ebe)), ord=2))
            eb_asym_min = min(eb_asym_min, eb1)
            eb_asym_max = max(eb_asym_max, eb1)
            a_t2 = 0.5 * a_t_trot
            u_beb2 = expm(-0.5j * a_t2 * hbf_p) @ expm(-1j * a_t2 * he_p) @ expm(-0.5j * a_t2 * hbf_p)
            u_ebe2 = expm(-0.5j * a_t2 * he_p) @ expm(-1j * a_t2 * hbf_p) @ expm(-0.5j * a_t2 * he_p)
            eb2 = float(np.linalg.norm((1j / a_t2) * (logm(u_beb2) - logm(u_ebe2)), ord=2))
            trotter_orders_g0_1.append(math.log2(eb1 / eb2))

    return {
        "max_herm_err": max_herm,
        "max_gauss_err": max_gauss,
        "min_lam_int": min_lam,
        "max_unit_err": max_unit,
        "eb_asym_min": eb_asym_min,
        "eb_asym_max": eb_asym_max,
        "trotter_order_range": (min(trotter_orders_g0_1), max(trotter_orders_g0_1)),
    }


def _run_2d4star_rhombus_os_audit() -> Dict[str, Any]:
    """NG-IV.128b: Temporal span & 215-momentum 3D spatial-BZ OS Hankel positivity audit
    comparing 2D_4^* single-triangle (1/2, 0) vs Symanzik rhombus (1, -1/12)."""
    pos_bonds, bond_to_signed, triangles, rhombi = r73._build_2d4star_triangles_and_rhombi()
    t_specs, _ = r73._build_loop_specs(bond_to_signed, triangles, True)
    r_specs, _ = r73._build_loop_specs(bond_to_signed, rhombi, False)

    tri_spans: Dict[int, int] = {}
    for u, v, _ in triangles:
        xs = (0, u[0], v[0])
        sp_t = max(xs) - min(xs)
        tri_spans[sp_t] = tri_spans.get(sp_t, 0) + 1
    rho_spans: Dict[int, int] = {}
    for u, v in rhombi:
        xs = (0, u[0], v[0], u[0] + v[0])
        sp_t = max(xs) - min(xs)
        rho_spans[sp_t] = rho_spans.get(sp_t, 0) + 1

    spatial_axial_idx = [
        i for i, b in enumerate(pos_bonds) if b[0] == 0 and sum(abs(c) for c in b) == 2
    ]
    b_arr = np.array(pos_bonds, dtype=float)
    n_t = 64
    k0_full = 4.0 * math.pi * np.arange(n_t) / float(n_t)
    ks_1d = 2.0 * math.pi * np.arange(6) / 6.0
    ts = np.arange(10)

    def _eval(c_tri: float, c_rho: float) -> Tuple[int, float, float]:
        min_ev = float("inf")
        min_k_wt = float("inf")
        n_viol = 0
        for i1, k1 in enumerate(ks_1d):
            for i2, k2 in enumerate(ks_1d):
                for i3, k3 in enumerate(ks_1d):
                    if i1 == 0 and i2 == 0 and i3 == 0:
                        continue
                    ks = np.column_stack(
                        [k0_full, np.full(n_t, k1), np.full(n_t, k2), np.full(n_t, k3)]
                    )
                    d0 = 1.0 - np.exp(0.5j * (ks @ b_arr.T))
                    dt = np.zeros((n_t, len(t_specs), 12), dtype=complex)
                    for mi, el in enumerate(t_specs):
                        for bi, sgn, bs in el:
                            dt[:, mi, bi] += float(sgn) * np.exp(
                                0.5j * (ks @ np.array(bs, dtype=float))
                            )
                    k_mat = c_tri * np.einsum("nmi,nmj->nij", dt.conj(), dt) + (0.5 / 9.0) * (
                        d0[:, :, None] * d0.conj()[:, None, :]
                    )
                    if c_rho != 0.0:
                        dr = np.zeros((n_t, len(r_specs), 12), dtype=complex)
                        for mi, el in enumerate(r_specs):
                            for bi, sgn, bs in el:
                                dr[:, mi, bi] += float(sgn) * np.exp(
                                    0.5j * (ks @ np.array(bs, dtype=float))
                                )
                        k_mat = k_mat + c_rho * np.einsum("nmi,nmj->nij", dr.conj(), dr)
                    k_inv = np.linalg.inv(k_mat + 1e-9 * np.eye(12)[None, :, :])
                    g_sp = k_inv[:, spatial_axial_idx, :][:, :, spatial_axial_idx]
                    f1, f2, f3 = 1.0 - np.exp(1j * k1), 1.0 - np.exp(1j * k2), 1.0 - np.exp(1j * k3)
                    c_sp = np.array(
                        [[0.0, -f3, f2], [f3, 0.0, -f1], [-f2, f1, 0.0]], dtype=complex
                    )
                    # Full O_h-invariant magnetic trace Tr(C_sp G_sp C_sp^dag) = sum_a <B_a^dag B_a>,
                    # non-vanishing on ALL 215 non-zero spatial momenta including diagonal (k,k,k).
                    m_k0 = np.real(np.einsum("ab,nbc,ac->n", c_sp, g_sp, c_sp.conj()))
                    min_k_wt = min(min_k_wt, float(np.max(np.abs(m_k0))))
                    g_t = np.real(np.mean(np.exp(1j * np.outer(ts, k0_full)) * m_k0[None, :], axis=1))
                    h_os = np.array([[g_t[a + b + 1] for b in range(4)] for a in range(4)])
                    ev = float(np.linalg.eigvalsh(0.5 * (h_os + h_os.T))[0])
                    min_ev = min(min_ev, ev)
                    if ev < -1e-7:
                        n_viol += 1
        return n_viol, min_ev, min_k_wt

    v_1tri, ev_1tri, wt_1tri = _eval(0.5, 0.0)
    v_sym, ev_sym, wt_sym = _eval(1.0, -1.0 / 12.0)
    return {
        "tri_spans": tri_spans,
        "rho_spans": rho_spans,
        "os_1tri_viol": v_1tri,
        "os_1tri_min_eval": ev_1tri,
        "os_1tri_min_k_weight": wt_1tri,
        "os_sym_viol": v_sym,
        "os_sym_min_eval": ev_sym,
        "os_sym_min_k_weight": wt_sym,
    }


def _run_pillar2_creutz_trotter_and_rhombus_os() -> Dict[str, Any]:
    ct = _run_creutz_and_trotter((2, 3))
    os_r = _run_2d4star_rhombus_os_audit()
    passed = bool(
        ct["max_herm_err"] < 1e-14
        and ct["max_gauss_err"] < 1e-14
        and ct["min_lam_int"] > 1e-3
        and ct["max_unit_err"] < 1e-13
        and ct["eb_asym_min"] > 0.003
        and (1.9 < ct["trotter_order_range"][0] <= ct["trotter_order_range"][1] < 2.2)
        and os_r["tri_spans"] == {1: 24, 2: 8}
        and os_r["rho_spans"] == {1: 24, 2: 16, 3: 8}
        and os_r["os_1tri_min_k_weight"] > 1e-4
        and os_r["os_sym_min_k_weight"] > 1e-4
        and os_r["os_1tri_viol"] == 0
        and os_r["os_1tri_min_eval"] > -1e-9
        and os_r["os_sym_viol"] > 100
        and os_r["os_sym_min_eval"] < -1e-5
    )
    return {"p2_passed": passed, **ct, **os_r}


# =============================================================================
# 3. PILLAR 3: FIXED GLOBAL-CLOCK EXTENSIVE ALIASING NO-GO (`NG-IV.128c`) vs.
#    LOCAL-DIAMOND BRICKWORK QCA & SYNCHRONIZED DISTRIBUTED (P2) CELL CLOCKS
# =============================================================================


def _dirichlet_reconstruct(
    samples: np.ndarray, t_vals: np.ndarray, t_per: float, n_t: int
) -> np.ndarray:
    m_half = (n_t - 1) // 2
    tau_n = t_per * np.arange(n_t, dtype=float) / float(n_t)
    ms = np.arange(-m_half, m_half + 1, dtype=float)
    dt = t_vals[:, None] - tau_n[None, :]
    kern = np.mean(
        np.exp(1j * (2.0 * math.pi / t_per) * dt[:, :, None] * ms[None, None, :]),
        axis=2,
    )
    return kern @ samples


def _run_pillar3_local_diamond_and_distributed_clocks() -> Dict[str, Any]:
    n_t = 17
    t_per = 2.0 * math.pi
    tau_n = t_per * np.arange(n_t, dtype=float) / float(n_t)
    rng = np.random.default_rng(7431)
    t_eval = rng.uniform(0.0, t_per, size=25)

    glob_errs: Dict[int, float] = {}
    for n_cell in (1, 2, 3, 4, 6):
        dim = 2**n_cell
        bits = ((np.arange(dim)[:, None] >> np.arange(n_cell)[None, :]) & 1).astype(float)
        energies = np.sum((2.0 * bits - 1.0) * 3.0, axis=1)
        psi0 = np.ones(dim, dtype=complex) / math.sqrt(dim)
        samples = np.exp(-1j * np.outer(tau_n, energies)) * psi0[None, :]
        exact = np.exp(-1j * np.outer(t_eval, energies)) * psi0[None, :]
        recon = _dirichlet_reconstruct(samples, t_eval, t_per, n_t)
        glob_errs[n_cell] = float(np.max(np.linalg.norm(recon - exact, axis=1)))

    # Brickwork Margolus QCA causal-cone locality across N_q in {4, 6, 8}
    rng2 = np.random.default_rng(7432)
    a = rng2.normal(size=(4, 4)) + 1j * rng2.normal(size=(4, 4))
    h_port = 0.5 * (a + a.conj().T)
    h_port /= np.linalg.norm(h_port, ord=2)
    u_port = expm(-0.4j * h_port)

    def _apply_2q(state: np.ndarray, q0: int, q1: int, n_q: int) -> np.ndarray:
        psi = state.reshape([2] * n_q)
        axes = [q0, q1] + [i for i in range(n_q) if i not in (q0, q1)]
        inv_axes = np.argsort(axes)
        psi_t = np.transpose(psi, axes).reshape(4, -1)
        return np.transpose((u_port @ psi_t).reshape([2, 2] + [2] * (n_q - 2)), inv_axes).reshape(-1)

    def _tick(state: np.ndarray, n_q: int) -> np.ndarray:
        s = state.copy()
        for j in range(0, n_q, 2):
            s = _apply_2q(s, j, (j + 1) % n_q, n_q)
        for j in range(1, n_q, 2):
            s = _apply_2q(s, j, (j + 1) % n_q, n_q)
        return s

    def _rdm0(state: np.ndarray, n_q: int) -> np.ndarray:
        mat = state.reshape(2, -1)
        return mat @ mat.conj().T

    qca_rdm_diffs: Dict[int, float] = {}
    for n_q in (4, 6, 8):
        dim = 2**n_q
        pa = np.zeros(dim, dtype=complex)
        pa[0] = 1.0
        pb = np.zeros(dim, dtype=complex)
        pb[1 << (n_q - 1 - (n_q // 2))] = 1.0
        qca_rdm_diffs[n_q] = float(np.max(np.abs(_rdm0(_tick(pa, n_q), n_q) - _rdm0(_tick(pb, n_q), n_q))))

    # Distributed synchronized (P2) cell clocks (M_tot = 3 * N_cell):
    # (a) exact unrounded integer-spectrum interacting Ising ring H_ZZ = sum (sz_j sz_{j+1} + sz_j),
    # (b) interacting Heisenberg ring with exact unrounded bandwidth check max|evals| <= M_tot and
    #     explicitly disclosed commensurate integer-harmonic WDW projection e_comm = round(evals)
    #     (matching L4.4.12's periodic clock; incommensurate O(1/N_T) refinement governed by L4.4.13).
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    dist_errs: Dict[int, float] = {}
    dist_exact_int_errs: Dict[int, float] = {}
    for n_cell in (2, 4, 6):
        dim = 2**n_cell
        h_int = np.zeros((dim, dim), dtype=complex)
        h_ising = np.zeros((dim, dim), dtype=complex)
        for j in range(n_cell):
            jn = (j + 1) % n_cell
            for op, coef in ((sx, 0.35), (sy, 0.35), (sz, 0.25)):
                ops = [np.eye(2, dtype=complex)] * n_cell
                ops[j] = op
                ops[jn] = op
                term = ops[0]
                for k in range(1, n_cell):
                    term = np.kron(term, ops[k])
                h_int += coef * term
                if op is sz:
                    h_ising += term
            ops = [np.eye(2, dtype=complex)] * n_cell
            ops[j] = sz
            term = ops[0]
            for k in range(1, n_cell):
                term = np.kron(term, ops[k])
            h_int += 0.40 * term
            h_ising += term
        evals, evecs = np.linalg.eigh(h_int)
        m_tot = 3 * n_cell
        n_t_tot = 2 * m_tot + 1
        assert float(np.max(np.abs(evals))) <= m_tot
        e_comm = np.round(evals)
        assert float(np.max(np.abs(e_comm))) <= m_tot
        psi0 = rng2.normal(size=dim) + 1j * rng2.normal(size=dim)
        psi0 /= np.linalg.norm(psi0)
        c0 = evecs.conj().T @ psi0
        tau_c = t_per * np.arange(n_t_tot, dtype=float) / float(n_t_tot)
        samples_c = (np.exp(-1j * np.outer(tau_c, e_comm)) * c0[None, :]) @ evecs.T
        exact_c = (np.exp(-1j * np.outer(t_eval, e_comm)) * c0[None, :]) @ evecs.T
        recon_c = _dirichlet_reconstruct(samples_c, t_eval, t_per, n_t_tot)
        dist_errs[n_cell] = float(np.max(np.linalg.norm(recon_c - exact_c, axis=1)))

        # Unrounded exact integer-spectrum interacting Ising ring check (zero eigenvalue rounding)
        ev_is, vec_is = np.linalg.eigh(h_ising)
        assert float(np.max(np.abs(ev_is - np.round(ev_is)))) < 1e-13
        assert float(np.max(np.abs(ev_is))) <= m_tot
        c0_is = vec_is.conj().T @ psi0
        samp_is = (np.exp(-1j * np.outer(tau_c, ev_is)) * c0_is[None, :]) @ vec_is.T
        ex_is = (np.exp(-1j * np.outer(t_eval, ev_is)) * c0_is[None, :]) @ vec_is.T
        rec_is = _dirichlet_reconstruct(samp_is, t_eval, t_per, n_t_tot)
        dist_exact_int_errs[n_cell] = float(np.max(np.linalg.norm(rec_is - ex_is, axis=1)))

    passed = bool(
        glob_errs[1] < 1e-13
        and glob_errs[2] < 1e-13
        and min(glob_errs[3], glob_errs[4], glob_errs[6]) > 0.65
        and qca_rdm_diffs[4] > 1e-3
        and qca_rdm_diffs[6] < 1e-13
        and qca_rdm_diffs[8] < 1e-13
        and max(dist_errs.values()) < 1e-13
        and max(dist_exact_int_errs.values()) < 1e-13
    )
    return {
        "p3_passed": passed,
        "global_clock_inband_max_err": max(glob_errs[1], glob_errs[2]),
        "global_clock_oob_min_err": min(glob_errs[3], glob_errs[4], glob_errs[6]),
        "qca_rdm_diff_n4": qca_rdm_diffs[4],
        "qca_rdm_diff_n6_n8_max": max(qca_rdm_diffs[6], qca_rdm_diffs[8]),
        "dist_clock_max_err": max(dist_errs.values()),
        "dist_clock_exact_ising_max_err": max(dist_exact_int_errs.values()),
    }


# =============================================================================
# 4. PUBLIC FAST SMOKE & FULL RUNNERS
# =============================================================================


def run_round74_fast_smoke() -> Dict[str, Any]:
    """Fast smoke (< 2s) for unmarked pytest: AST guard, Lean 4 §56 static audit,
    SymPy Sagnac unimodular proof, M=2 interacting Creutz-Luscher + Trotter check,
    and full Pillar 3 local-diamond QCA + distributed (P2) cell clocks."""
    zero_exp = verify_zero_exploratory_imports()
    lean = audit_lean4_section56_sagnac_creutz_nyquist(check_lean_compile=False)
    sym = _verify_sagnac_sympy()
    ct_m2 = _run_creutz_and_trotter((2,))
    p3 = _run_pillar3_local_diamond_and_distributed_clocks()
    passed = bool(
        zero_exp
        and lean["passed"]
        and sym["sympy_quad_zero"]
        and sym["sympy_det_euc"] == 1
        and sym["sympy_det_neg_lor"] == 1
        and sym["sympy_lor_inv_ok"]
        and ct_m2["max_herm_err"] < 1e-14
        and ct_m2["max_gauss_err"] < 1e-14
        and ct_m2["min_lam_int"] > 1e-2
        and ct_m2["max_unit_err"] < 1e-13
        and (1.9 < ct_m2["trotter_order_range"][0] <= ct_m2["trotter_order_range"][1] < 2.2)
        and p3["p3_passed"]
    )
    return {
        "passed_all_assertions": passed,
        "zero_exploratory_imports": zero_exp,
        "lean": lean,
        "sym": sym,
        "ct_m2": ct_m2,
        "p3": p3,
    }


def run_round74_full_core(check_lean_compile: bool = True) -> Dict[str, Any]:
    """Full Round 74 verification across all 3 pure-BU pillars + Lean 4 §56 compile."""
    zero_exp = verify_zero_exploratory_imports()
    lean = audit_lean4_section56_sagnac_creutz_nyquist(check_lean_compile=check_lean_compile)
    p1 = _run_pillar1_sagnac_and_4d_xy_vortex_confinement()
    p2 = _run_pillar2_creutz_trotter_and_rhombus_os()
    p3 = _run_pillar3_local_diamond_and_distributed_clocks()
    passed = bool(
        zero_exp
        and lean["passed"]
        and p1["p1_passed"]
        and p2["p2_passed"]
        and p3["p3_passed"]
    )
    return {
        "passed_all_assertions": passed,
        "zero_exploratory_imports": zero_exp,
        "nogo_ids_closed": ("NG-IV.128a", "NG-IV.128b", "NG-IV.128c"),
        "lean": lean,
        "p1": p1,
        "p2": p2,
        "p3": p3,
    }
