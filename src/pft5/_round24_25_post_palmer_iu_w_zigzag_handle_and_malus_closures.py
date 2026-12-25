#!/usr/bin/env python3
r"""Rounds 24-25 Production Solver Module
(`_round24_25_post_palmer_iu_w_zigzag_handle_and_malus_closures.py`)
===================================================================
Standalone, zero-exploratory-import production module consolidating ALL verified
symbolic (SymPy), LP/numerical, 3-grid PDE/ODE convergence, formal Core Lean 4
(`v4.28.0`) kernel, and `operator_bank` cross-check proofs from Round 24
(Probes A, B, C) and Round 25 (Probes A, B, C):

  1. `r24a_niven_cone_and_lyapunov` (`NG-IV.66`, `NOGO_THEOREM` + explicit
     `DIAGNOSTIC_COMPARISON_MODEL` quantum benchmarks):
     - Part A1: Exact SymPy Niven cyclotomic / Chebyshev minimal-polynomial audit
       across all coprime `(p, q)` with `q in 1..60` (`0` residual), proving
       `cos(p*pi/q) in Q <=> q in {1, 2, 3}` while CHSH `theta = pi/4` (`q = 4`)
       has algebraic degree 2 (`minimal_polynomial = 2*x**2 - 1`).
     - Part A2: Finite-`L` rational-grid density (`L in [10^3, 10^6, 6*10^11]`,
       coprime `6*10^11 + 1`, soliton surface `M_surf = 10^8`) inside `1e-3 rad`
       CHSH polarizer tolerance cones + 10,000 microstates + exact 16-vertex
       HiGHS LP proving 100% 4-cone admissibility and collapse to `|S| <= 2.0`,
       `N_- = 0.0` for all `L >= L_crit = 3142`.
     - Part A3: Exact big-int reversible Arnold cat map `M_cat = [[2,1],[1,1]] mod L`
       (`0` round-trip int error), backward expulsion `T_expel`, and the Lyapunov
       Double-Bind: (i) coarse low-entropy past exponential mixing (`I -> 0`,
       `|S| <= 2 + 3 M_L1 -> 2`), vs. (ii) micro-correlated `O(exp(-lam_cat*T))`
       filaments hitting Hall's `0.04627385`-bit floor and Wood-Spekkens linear
       signaling breakdown (`50/50`, `R^2 > 0.999`).

  2. `r24b_lean4_and_tkel2_multipair` (`FORMAL_KERNEL_VERIFICATION` +
     `EXACT_ALGEBRAIC_TOPOLOGY` + `DIAGNOSTIC_COMPARISON_MODEL`):
     - Offline Lean 4 (`v4.28.0`) kernel audit via
       `core_lean4_formal_proofs._run_lean4_kernel_verification()` certifying
       `VPFTCore.lean::multipair_factorized_commutation_and_simultaneous_chsh`
       with axioms `('propext', 'Quot.sound')`, zero `sorryAx`, zero
       `Classical.choice`, preserving all 10 prior certified theorems.
     - Exact 256-vertex 2-pair LHV ceiling (`|S1|<=2, |S2|<=2, |S1+S2|<=4`) and
       `Z[sqrt(2)]` scale-64 factorized singlet table cross-check.
     - Exact `F_2` BKSF algebra on periodic `T_Kel(2)` (`V=96, E=192, F=112, C=16`,
       `n_logical = 95`): 4 vertex- & star-disjoint physical dimers in the
       `W_f = +1` sector (`0` CAR viol, `16/16` Bianchi `+I`, `0/1380` gauge
       viol, `0/54` inter-dimer commutator viol, `rank = 97 + 8 = 105`).
     - Simultaneous 4-qubit (16D) Deutsch-Hayden CHSH benchmark
       (`DIAGNOSTIC_COMPARISON_MODEL`): `|S1| = |S2| = 2*sqrt(2)`, `0` crosstalk.

  3. `r24c_emission_kl_and_iu_conditioning` (`NG-IV.66`, `NATIVE_PDE_AND_LIOUVILLE_VERIFICATION`
     + `NOGO_THEOREM` + `DIAGNOSTIC_COMPARISON_MODEL`):
     - Part C1: 3-grid `S^2` Fokker-Planck KL relaxation (`(24,48)`, `(36,72)`,
       `(48,96)`, `p >= 2.0`, `0` KL violations, rate `4*D_mod`) + lossless
       `SO(3)_A x SO(3)_B` / `SU(2)_A x SU(2)_B` unitary free flight (`< 1e-15`).
     - Part C2: Exact `0`-res SymPy proofs for `W=1`, `W=|u|`, small-angle wedge
       `1+E ~ C_alpha dth^(2*alpha+1)` forcing `alpha = 1/2`, Funk-Hecke constant-`Z`
       no-go, 64-pt GL audit of `W = sqrt(|u|)`, and multi-start SLSQP global
       optimization proving the 4-way no-go (non-analytic `sqrt(|u|)` cusp,
       Garg-Mermin `eta_1 < 0.8284`, Funk-Hecke `>10%` `Z(dth)` modulation,
       Hall/NG-IV.59 `I > 0.08017` bits).
     - Part C3: Finite-`T_emit` disequilibrium signaling test on actual C1 PDE
       snapshots (global `I_U`, `W=|u|`, SLSQP `W*`) vs. two-sheeted quantum
       operator trace (`DIAGNOSTIC_COMPARISON_MODEL`, `<= 1e-15` at all `T >= 0`).

  4. `r25a_tvor_handles_and_er_epr` (`NG-IV.68`, `NOGO_THEOREM` + `DIAGNOSTIC_COMPARISON_MODEL`):
     - Part D1: `T_Vor(1)` and `T_Vor(2)` graph 1-handles (`chi = -N_h`, `b_1 = 3+N_h`)
       and cellular 2-complex cylindrical handle tubes (`chi = +2*N_h`, `b_1 = 3+N_h`)
       across `N_h in [1,2,4,8]`, `w_h in [1e-4, 1, 1e4]`, exact McKean-Singer
       Witten supertrace `STr(exp(-t Delta_Hodge)) === chi` (`< 1e-13`).
     - Part D2a: Equilibrium classical handle SymPy + 64-pt quadrature + 16/64-vertex
       HiGHS LPs (`|S| <= 2`, `|M_3| <= 2`, `N_- = 0`).
     - Part D2b: Dynamically setting-coupled classical handle ODE 3-grid RK4
       (`n_steps in {40, 80, 160}`, `p >= 3.9`) + macroscopic FTL signaling (`> 0.10`).
     - Part D2c: Quantum ER=EPR 2-qubit singlet & 3-qubit GHZ comparison
       (`DIAGNOSTIC_COMPARISON_MODEL`, `N_- > 0`, `Delta P_sig <= 1e-15`).

  5. `r25b_retrocausal_ghz_w_zigzag_and_kl_arrow` (`NG-IV.67`, `NOGO_THEOREM` +
     `DIAGNOSTIC_COMPARISON_MODEL`):
     - Part B1 (Test A1-GHZ): SymPy GHZ product identity (`0` res), `0/64` disjoint
       support, exact HiGHS LPs & Blahut-Arimoto MI floors (`0.8113` / `0.4150`
       bits), `50/50` Wood-Spekkens linear signaling (`R^2 > 0.9999`) vs. 3-qubit
       quantum GHZ (`DIAGNOSTIC_COMPARISON_MODEL`, `<= 1e-15`).
     - Part B2 (Test A2 W-zigzag swapping): Case 1 unselective outer detectors
       SymPy + global HiGHS LP (`|S| <= 2`, Renou `T <= 6`); Case 2 selective
       delayed-choice `T_1 > T_2` W-zigzag (`50/50` linear retrocausal signaling
       across BSM efficiency, joint source, and independent Source-1 sweeps) vs.
       4-qubit quantum SK CTP (`DIAGNOSTIC_COMPARISON_MODEL`, `<= 1e-15`).
     - Part B3 (Test A3 KL arrow): SymPy Pythagorean KL identity (`0` res),
       forward detailed-balance H-theorem (`0` violations), Doob `h`-transform
       2BV teleological KL reversal (`> +0.04` bits) + Wood-Spekkens sheet check.

  6. `r25c_3form_valentini_envariance_and_muchowski_m1` (`NG-IV.69` + Bounds +
     `DIAGNOSTIC_COMPARISON_MODEL`):
     - Part C1 (Test C1-3Form, `NOGO_THEOREM`): 4D 3-form `C_{nu rho sigma}` exact
       SymPy proof (`0` propagating polarizations vs. Maxwell's `2`, rank-1 `M_4F`,
       `R^3` confining shell energy, completing 100% classical 3D bosonic Master
       Action exhaustion).
     - Part C2 (Test C2, `COSMOLOGICAL_RELAXATION_BOUND`): Valentini Tweak B
       reheating sub-horizon washout (`exp(-Int) === 0.0`) + de Sitter super-Hubble
       exact SymPy & 3-grid RK4 (`p ~ 4.0`) freeze-out profile.
     - Part C3 (Test B2, `DIAGNOSTIC_COMPARISON_MODEL`): Zurek (2005) 3-step
       swap-envariance Born-weight uniqueness (SymPy `0` res + 25 random states).
     - Part C4 (Test M1, `SEQUENTIAL_POLARIZER_RESET_BOUND`): Muchowski MA4
       `0 -> 45 -> 90` deg polarizer cascade exact SymPy reflecting-FP Fourier
       proof + 3-grid Crank-Nicolson FV (`N_xi in {64, 128, 256}`, `p = 2.00 +- 0.05`)
       + VPFT reset scale bounds (`L_reset_Z`, `L_reset_soliton`, mesoscopic `300 nm`).

  7. `operator_bank_crosscheck` (`EXACT_ALGEBRAIC_TOPOLOGY`):
     - Cross-checks `operator_bank.tvor_wormhole_handle_curl_15` and registry
       entry `QM.TVOR_HANDLE_DEFECT_CURL_15`: exact 4D harmonic kernel
       (`nullity == 4`, `ev[4] > 0.05`) across positive handle weights.

Not eagerly imported in `pft5/__init__.py` to preserve fast package startup.
Does NOT modify `pft5/core_lean4_formal_proofs.py`.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import sys
import time
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mpmath as mp
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cho_factor, cho_solve, cho_solve_banded, cholesky_banded
from scipy.optimize import linprog, minimize
from scipy.sparse import lil_matrix
import sympy as sp

if __package__ in (None, ""):
    _PFT5_DIR = Path(__file__).resolve().parent
    if "pft5" not in sys.modules:
        _pkg = types.ModuleType("pft5")
        _pkg.__path__ = [str(_PFT5_DIR)]  # type: ignore[attr-defined]
        sys.modules["pft5"] = _pkg
    from pft5 import core_lean4_formal_proofs, operator_bank
else:
    from . import core_lean4_formal_proofs, operator_bank

# CODATA 2022 / PDG physical constants (zero exploratory-module imports)
HBAR_C_GEV_M = 1.973269804e-16
M0_REDUCED_PL_GEV = 2.43536e18


MASTER_SEED = 20261203


# =============================================================================
# SECTION 1: R24A — NIVEN CYCLOTOMIC, FINITE-L TOLERANCE CONE & LYAPUNOV I_U
#                   (NG-IV.66)
# =============================================================================


def _minimal_poly_2cos_cyclotomic(n: int, z: sp.Symbol, t: sp.Symbol) -> Tuple[sp.Expr, int]:
    """Return exact monic integer minimal polynomial Psi_n(z) of 2*cos(2*pi*k/n)
    derived from the n-th cyclotomic polynomial Phi_n(t), plus symbolic residual.
    """
    if n == 1:
        return z - 2, 0
    if n == 2:
        return z + 2, 0

    phi_poly = sp.Poly(sp.cyclotomic_poly(n, t), t, domain=sp.ZZ)
    deg = phi_poly.degree()
    assert deg % 2 == 0, f"Cyclotomic degree must be even for n={n}, got {deg}"
    d = deg // 2
    coeffs = phi_poly.all_coeffs()

    for j in range(d):
        assert coeffs[j] == coeffs[2 * d - j], f"Phi_{n} not palindromic"

    V_polys: List[sp.Poly] = [
        sp.Poly(2, z, domain=sp.ZZ),
        sp.Poly(z, z, domain=sp.ZZ),
    ]
    z_poly = sp.Poly(z, z, domain=sp.ZZ)
    for k in range(2, d + 1):
        V_polys.append(z_poly * V_polys[k - 1] - V_polys[k - 2])

    psi_poly = sp.Poly(coeffs[d], z, domain=sp.ZZ)
    for k in range(1, d + 1):
        c_k = coeffs[d - k]
        if c_k != 0:
            psi_poly = psi_poly + sp.Poly(c_k, z, domain=sp.ZZ) * V_polys[k]

    psi_expr = psi_poly.as_expr()

    psi_coeffs = psi_poly.all_coeffs()
    reconstructed = sp.Poly(0, t, domain=sp.ZZ)
    t2_plus_1 = sp.Poly(t**2 + 1, t, domain=sp.ZZ)
    t_p = sp.Poly(t, t, domain=sp.ZZ)
    t2_pows = [sp.Poly(1, t, domain=sp.ZZ)]
    t_pows = [sp.Poly(1, t, domain=sp.ZZ)]
    for _ in range(1, d + 1):
        t2_pows.append(t2_pows[-1] * t2_plus_1)
        t_pows.append(t_pows[-1] * t_p)
    for idx, a_val in enumerate(psi_coeffs):
        j = d - idx
        if a_val != 0:
            reconstructed = reconstructed + sp.Poly(a_val, t, domain=sp.ZZ) * t2_pows[j] * t_pows[d - j]

    diff_poly = reconstructed - phi_poly
    residual = 0 if diff_poly.is_zero else 1
    assert residual == 0, f"Cyclotomic identity failed for n={n}"
    assert psi_poly.is_monic, f"Psi_{n} is not monic"
    assert sp.Poly(psi_expr, z, domain=sp.QQ).is_irreducible, f"Psi_{n} reducible over Q"
    return psi_expr, residual


def _run_r24a_part_a1_niven_audit(q_max: int = 60) -> Dict[str, Any]:
    """Exact SymPy Niven cyclotomic / Chebyshev audit across q in 1..q_max."""
    t0 = time.perf_counter()
    x = sp.Symbol("x")
    z = sp.Symbol("z")
    t = sp.Symbol("t")

    psi_cache: Dict[int, Tuple[sp.Expr, sp.Poly, int]] = {}
    cheb_div_checked: set[Tuple[int, int]] = set()

    cheb_T: List[sp.Poly] = [
        sp.Poly(1, x, domain=sp.ZZ),
        sp.Poly(x, x, domain=sp.ZZ),
    ]
    two_x = sp.Poly(2 * x, x, domain=sp.ZZ)
    for q in range(2, q_max + 1):
        cheb_T.append(two_x * cheb_T[q - 1] - cheb_T[q - 2])

    rational_entries: List[Dict[str, Any]] = []
    irrational_count = 0
    total_coprime_pairs = 0
    max_cyclotomic_res = 0
    max_cheb_rem_nonzero = 0
    max_numeric_poly_err = 0.0
    degree_by_q: Dict[int, List[int]] = {}

    mp.mp.dps = 50

    for q in range(1, q_max + 1):
        degs_q = set()
        for p in range(0, q + 1):
            if math.gcd(p, q) != 1:
                continue
            total_coprime_pairs += 1
            n = 2 * q if (p % 2 == 1) else q
            if n not in psi_cache:
                psi_expr, res = _minimal_poly_2cos_cyclotomic(n, z, t)
                max_cyclotomic_res = max(max_cyclotomic_res, res)
                p_cos_raw = sp.Poly(psi_expr.subs(z, 2 * x), x, domain=sp.ZZ)
                _, p_cos_prim = p_cos_raw.primitive()
                if p_cos_prim.LC() < 0:
                    p_cos_prim = -p_cos_prim
                psi_cache[n] = (psi_expr, p_cos_prim, p_cos_prim.degree())

            psi_expr, p_cos_prim, alg_deg = psi_cache[n]
            degs_q.add(alg_deg)

            cheb_key = (q, n)
            if cheb_key not in cheb_div_checked:
                target_cheb = cheb_T[q] - sp.Poly((-1) ** (p % 2), x, domain=sp.ZZ)
                _, rem_poly = sp.div(target_cheb, p_cos_prim, domain=sp.QQ)
                if not rem_poly.is_zero:
                    max_cheb_rem_nonzero += 1
                cheb_div_checked.add(cheb_key)

            x_mp = mp.cos(mp.mpf(p) * mp.pi / mp.mpf(q))
            val_mp = mp.mpf(0)
            p_coeffs = p_cos_prim.all_coeffs()
            for coeff in p_coeffs:
                val_mp = val_mp * x_mp + mp.mpf(int(coeff))
            norm_c = sum(abs(int(c)) for c in p_coeffs)
            rel_err = float(abs(val_mp) / mp.mpf(norm_c))
            if rel_err > max_numeric_poly_err:
                max_numeric_poly_err = rel_err

            if alg_deg == 1:
                a_c, b_c = p_coeffs
                rat_val = sp.Rational(-int(b_c), int(a_c))
                assert sp.simplify(sp.cos(p * sp.pi / q) - rat_val) == 0
                rational_entries.append(
                    {
                        "p": p,
                        "q": q,
                        "n_primitive": n,
                        "cos_exact": str(rat_val),
                        "minpoly_2cos": str(psi_expr),
                        "minpoly_cos": str(p_cos_prim.as_expr()),
                        "algebraic_degree": int(alg_deg),
                    }
                )
            else:
                irrational_count += 1

        degree_by_q[q] = sorted(degs_q)

    direct_checks: Dict[str, Any] = {}
    for q_chk in range(1, 7):
        for p_chk in range(0, q_chk + 1):
            if math.gcd(p_chk, q_chk) != 1:
                continue
            mp_direct = sp.minimal_polynomial(sp.cos(p_chk * sp.pi / q_chk), x)
            n_chk = 2 * q_chk if (p_chk % 2 == 1) else q_chk
            _, p_cos_prim, _ = psi_cache[n_chk]
            assert sp.Poly(mp_direct, x, domain=sp.ZZ) == p_cos_prim
            if q_chk == 4 and p_chk == 1:
                res_pi4 = sp.simplify(mp_direct.subs(x, sp.cos(sp.pi / 4)))
                assert res_pi4 == 0
                assert sp.Poly(mp_direct, x, domain=sp.ZZ) == sp.Poly(2 * x**2 - 1, x, domain=sp.ZZ)
                direct_checks["chsh_pi_over_4"] = {
                    "p": 1,
                    "q": 4,
                    "n_primitive": 8,
                    "cos_exact": "1/sqrt(2)",
                    "algebraic_degree": int(sp.Poly(mp_direct, x).degree()),
                    "minimal_polynomial_cos": str(mp_direct),
                    "minimal_polynomial_2cos": str(psi_cache[8][0]),
                    "sympy_substitution_residual": int(res_pi4),
                    "is_rational": False,
                }

    rational_q_set = sorted({e["q"] for e in rational_entries})
    rational_cos_set = sorted({sp.Rational(e["cos_exact"]) for e in rational_entries})
    assert rational_q_set == [1, 2, 3]
    assert rational_cos_set == [
        sp.Rational(-1),
        sp.Rational(-1, 2),
        sp.Rational(0),
        sp.Rational(1, 2),
        sp.Rational(1),
    ]
    assert max_cyclotomic_res == 0
    assert max_cheb_rem_nonzero == 0
    assert max_numeric_poly_err < 1e-40
    assert all(min(degree_by_q[q]) >= 2 for q in range(4, q_max + 1))

    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.66",
        "q_range": [1, q_max],
        "total_coprime_pairs_audited": total_coprime_pairs,
        "distinct_cyclotomic_orders_verified": len(psi_cache),
        "rational_pair_count": len(rational_entries),
        "irrational_pair_count": irrational_count,
        "rational_q_values": rational_q_set,
        "rational_cos_values": [str(v) for v in rational_cos_set],
        "rational_entries": rational_entries,
        "all_q_ge_4_strictly_irrational": True,
        "min_algebraic_degree_for_q_ge_4": int(min(min(degree_by_q[q]) for q in range(4, q_max + 1))),
        "max_algebraic_degree_for_q_le_60": int(max(max(degree_by_q[q]) for q in range(1, q_max + 1))),
        "chsh_pi_over_4_audit": direct_checks["chsh_pi_over_4"],
        "cyclotomic_identity_max_residual": int(max_cyclotomic_res),
        "chebyshev_divisibility_nonzero_remainders": int(max_cheb_rem_nonzero),
        "high_precision_poly_root_max_rel_err": float(max_numeric_poly_err),
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def _chsh_16vertex_fine_lp(target_correlators: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Exact 16-vertex Fine-polytope HiGHS LP for CHSH."""
    verts = np.array(
        [
            [a0, a1, b0, b1]
            for a0 in (-1.0, 1.0)
            for a1 in (-1.0, 1.0)
            for b0 in (-1.0, 1.0)
            for b1 in (-1.0, 1.0)
        ],
        dtype=float,
    )
    M_corr = np.vstack(
        [
            verts[:, 0] * verts[:, 2],
            verts[:, 0] * verts[:, 3],
            verts[:, 1] * verts[:, 2],
            verts[:, 1] * verts[:, 3],
        ]
    )
    s_vec = M_corr[0] + M_corr[1] + M_corr[2] - M_corr[3]

    res_pos = linprog(
        c=-s_vec,
        A_eq=np.ones((1, 16)),
        b_eq=np.array([1.0]),
        bounds=[(0.0, 1.0)] * 16,
        method="highs",
    )
    res_neg = linprog(
        c=+s_vec,
        A_eq=np.ones((1, 16)),
        b_eq=np.array([1.0]),
        bounds=[(0.0, 1.0)] * 16,
        method="highs",
    )
    assert res_pos.success and res_neg.success
    max_abs_s = float(max(-res_pos.fun, -res_neg.fun))

    out: Dict[str, Any] = {
        "lp_max_pos_S": float(-res_pos.fun),
        "lp_max_neg_S": float(-res_neg.fun),
        "lp_max_abs_S": max_abs_s,
    }

    if target_correlators is not None:
        c_neg = np.concatenate([np.zeros(16), np.ones(16)])
        A_eq = np.vstack(
            [
                np.concatenate([np.ones((1, 16)), -np.ones((1, 16))], axis=1),
                np.concatenate([M_corr, -M_corr], axis=1),
            ]
        )
        b_eq = np.concatenate([[1.0], np.asarray(target_correlators, dtype=float)])
        res_nminus = linprog(
            c=c_neg,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=[(0.0, None)] * 32,
            method="highs",
        )
        assert res_nminus.success
        out["N_minus_min"] = float(max(0.0, res_nminus.fun))
    return out


def _cone_grid_stats_high_precision(
    L: int, theta_frac_of_2pi: sp.Rational, delta_theta: float
) -> Dict[str, Any]:
    """50-digit mpmath admissible grid-angle counts and cosine error inside tolerance cone."""
    mp.mp.dps = 50
    two_pi = 2 * mp.pi
    dt = mp.mpf(str(delta_theta))
    L_mp = mp.mpf(L)
    frac = mp.mpf(int(theta_frac_of_2pi.p)) / mp.mpf(int(theta_frac_of_2pi.q))
    theta0 = two_pi * frac

    dt_frac = dt / two_pi
    k_lo = int(mp.ceil(L_mp * (frac - dt_frac)))
    k_hi = int(mp.floor(L_mp * (frac + dt_frac)))
    count_phi0_zero = max(0, k_hi - k_lo + 1)

    expected_count = float(L_mp * (2 * dt_frac))
    count_min_over_phi0 = int(mp.floor(L_mp * (2 * dt_frac)))
    count_max_over_phi0 = int(mp.ceil(L_mp * (2 * dt_frac)))

    k_nearest = int(mp.nint(L_mp * frac))
    if k_lo <= k_nearest <= k_hi:
        theta_nearest = two_pi * mp.mpf(k_nearest) / L_mp
        min_ang_err_phi0_zero: Optional[float] = float(abs(theta_nearest - theta0))
        min_cos_err_phi0_zero: Optional[float] = float(abs(mp.cos(theta_nearest) - mp.cos(theta0)))
    else:
        min_ang_err_phi0_zero = None
        min_cos_err_phi0_zero = None

    half_step = mp.pi / L_mp
    if half_step <= dt:
        cos_err_plus = abs(mp.cos(theta0 + half_step) - mp.cos(theta0))
        cos_err_minus = abs(mp.cos(theta0 - half_step) - mp.cos(theta0))
        worst_case_cos_err: Optional[float] = float(max(cos_err_plus, cos_err_minus))
        worst_case_ang_err: Optional[float] = float(half_step)
    else:
        worst_case_cos_err = None
        worst_case_ang_err = None

    return {
        "count_at_phi0_zero": count_phi0_zero,
        "expected_count_over_phi0": expected_count,
        "count_min_over_phi0": count_min_over_phi0,
        "count_max_over_phi0": count_max_over_phi0,
        "min_ang_err_at_phi0_zero": min_ang_err_phi0_zero,
        "min_cos_err_at_phi0_zero": min_cos_err_phi0_zero,
        "worst_case_ang_err_over_phi0": worst_case_ang_err,
        "worst_case_cos_err_over_phi0": worst_case_cos_err,
    }


def _run_r24a_part_a2_finite_l_tolerance_cone() -> Dict[str, Any]:
    """Audit Finite-L Rational-Grid Density & Local Tolerance-Cone Collapse."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(MASTER_SEED + 200)

    delta_theta = 1e-3
    L_crit = math.ceil(math.pi / delta_theta)
    assert L_crit == 3142

    chsh_angles: Dict[str, Tuple[sp.Rational, float]] = {
        "alpha0_0": (sp.Rational(0, 1), 0.0),
        "alpha1_pi_2": (sp.Rational(1, 4), 0.5 * math.pi),
        "beta0_pi_4": (sp.Rational(1, 8), 0.25 * math.pi),
        "beta1_neg_pi_4": (sp.Rational(-1, 8), -0.25 * math.pi),
    }

    L_list = [10**3, 10**6, 6 * 10**11]
    grid_density_report: Dict[str, Any] = {}

    for L in L_list:
        per_angle = {
            name: _cone_grid_stats_high_precision(L, frac, delta_theta)
            for name, (frac, _) in chsh_angles.items()
        }
        grid_density_report[str(L)] = {
            "L": L,
            "delta_theta_L_rad": 2.0 * math.pi / L,
            "exceeds_L_crit_3142": bool(L >= L_crit),
            "angles": per_angle,
        }

    L_coprime = 6 * 10**11 + 1
    coprime_pi4 = _cone_grid_stats_high_precision(L_coprime, sp.Rational(1, 8), delta_theta)

    M_surf = 10**8
    cap_frac_2d = 0.5 * (1.0 - math.cos(delta_theta))
    expected_normals_2d_cone = M_surf * cap_frac_2d
    mean_ang_spacing_2d_rad = math.sqrt(4.0 * math.pi / M_surf)

    z_lo = math.cos(0.25 * math.pi + delta_theta)
    z_hi = math.cos(0.25 * math.pi - delta_theta)
    k_fib_start = max(0, int(math.floor(0.5 * M_surf * (1.0 - z_hi))) - 2)
    k_fib_end = min(M_surf - 1, int(math.ceil(0.5 * M_surf * (1.0 - z_lo))) + 2)
    ks_band = np.arange(k_fib_start, k_fib_end + 1, dtype=np.int64)
    z_band = 1.0 - 2.0 * (ks_band + 0.5) / M_surf
    r_band = np.sqrt(np.maximum(0.0, 1.0 - z_band * z_band))
    golden_angle = 2.0 * math.pi * (1.0 - 1.0 / ((1.0 + math.sqrt(5.0)) / 2.0))
    phi_band = (ks_band * golden_angle) % (2.0 * math.pi)
    s45 = math.sin(0.25 * math.pi)
    c45 = math.cos(0.25 * math.pi)
    dots = r_band * np.cos(phi_band) * s45 + z_band * c45
    in_cap_mask = dots >= math.cos(delta_theta)
    fib_count_in_2d_cone = int(np.sum(in_cap_mask))
    fib_min_ang_err_rad = float(math.acos(min(1.0, float(np.max(dots)))))
    fib_min_cos_err = float(np.min(np.abs(z_band[in_cap_mask] - c45)))
    m_surf_1d_stats = _cone_grid_stats_high_precision(M_surf, sp.Rational(1, 8), delta_theta)

    soliton_surface_report = {
        "M_surf": M_surf,
        "2d_spherical_cap_expected_normals": expected_normals_2d_cone,
        "2d_fibonacci_lattice_exact_count_in_pi4_cone": fib_count_in_2d_cone,
        "2d_fibonacci_min_ang_err_rad": fib_min_ang_err_rad,
        "2d_fibonacci_min_cos_z_err": fib_min_cos_err,
        "2d_mean_angular_spacing_rad": mean_ang_spacing_2d_rad,
        "1d_equator_pi4_stats": m_surf_1d_stats,
    }

    n_micro = 10_000
    u_phi_samples = rng.random(n_micro)
    lam_angles = rng.uniform(0.0, 2.0 * math.pi, size=n_micro)
    fracs = np.array([0.0, 0.25, 0.125, -0.125], dtype=np.float64)
    theta0_arr = 2.0 * math.pi * fracs
    m_num = np.array([0, 2, 1, -1], dtype=np.int64)

    microstate_sweep: Dict[str, Any] = {}
    for L_test in [10**3, 1001, L_crit, 10**6, 6 * 10**11]:
        target_mod1 = np.array([((L_test * int(m)) % 8) / 8.0 for m in m_num], dtype=np.float64)
        delta_ticks = ((u_phi_samples[:, None] - target_mod1[None, :] + 0.5) % 1.0) - 0.5
        step_rad = 2.0 * math.pi / float(L_test)
        delta_ang = delta_ticks * step_rad
        admissible = np.abs(delta_ang) <= delta_theta
        all4_admissible = np.all(admissible, axis=1)
        frac_all4 = float(np.mean(all4_admissible))

        d_pi4 = delta_ang[:, 2]
        cos_err_pi4 = np.abs((np.cos(d_pi4) - np.sin(d_pi4) - 1.0) / math.sqrt(2.0))
        admissible_pi4 = admissible[:, 2]
        mean_cos_err_pi4 = float(np.mean(cos_err_pi4[admissible_pi4])) if np.any(admissible_pi4) else None
        max_cos_err_pi4 = float(np.max(cos_err_pi4[admissible_pi4])) if np.any(admissible_pi4) else None

        tilde_theta = theta0_arr[None, :] + delta_ang
        resp = np.where(np.cos(lam_angles[:, None] - tilde_theta) >= 0.0, 1.0, -1.0)
        A0, A1, B0, B1 = resp[:, 0], resp[:, 1], resp[:, 2], resp[:, 3]
        s_per_micro = A0 * B0 + A0 * B1 + A1 * B0 - A1 * B1
        assert np.all(np.isin(s_per_micro, [-2.0, 2.0]))

        e_emp = np.array(
            [
                float(np.mean(A0 * B0)),
                float(np.mean(A0 * B1)),
                float(np.mean(A1 * B0)),
                float(np.mean(A1 * B1)),
            ]
        )
        s_emp = float(e_emp[0] + e_emp[1] + e_emp[2] - e_emp[3])
        lp_emp = _chsh_16vertex_fine_lp(target_correlators=e_emp)

        microstate_sweep[str(L_test)] = {
            "L": L_test,
            "n_microstates": n_micro,
            "simultaneous_4cone_admissible_count": int(np.sum(all4_admissible)),
            "simultaneous_4cone_admissible_fraction": frac_all4,
            "mc_pi4_mean_cos_err": mean_cos_err_pi4,
            "mc_pi4_max_cos_err": max_cos_err_pi4,
            "empirical_correlators": [float(v) for v in e_emp],
            "empirical_S_CHSH": s_emp,
            "abs_empirical_S_le_2": bool(abs(s_emp) <= 2.0 + 1e-12),
            "lp_max_abs_S": lp_emp["lp_max_abs_S"],
            "lp_N_minus_empirical": lp_emp["N_minus_min"],
        }

    c_tsir = 1.0 / math.sqrt(2.0)
    lp_tsir = _chsh_16vertex_fine_lp(
        target_correlators=np.array([c_tsir, c_tsir, c_tsir, -c_tsir])
    )
    n_minus_tsir_analytic = 0.5 * (math.sqrt(2.0) - 1.0)
    assert abs(lp_tsir["N_minus_min"] - n_minus_tsir_analytic) < 1e-12

    assert grid_density_report["1000"]["delta_theta_L_rad"] > 2.0 * delta_theta
    assert grid_density_report["1000"]["angles"]["beta0_pi_4"]["count_min_over_phi0"] == 0
    assert grid_density_report["1000"]["angles"]["beta0_pi_4"]["count_max_over_phi0"] == 1
    assert 318 <= grid_density_report["1000000"]["angles"]["beta0_pi_4"]["count_at_phi0_zero"] <= 319
    cnt_6e11 = grid_density_report[str(6 * 10**11)]["angles"]["beta0_pi_4"]["count_at_phi0_zero"]
    assert 1.909e8 < cnt_6e11 < 1.911e8
    assert grid_density_report[str(6 * 10**11)]["angles"]["beta0_pi_4"]["min_cos_err_at_phi0_zero"] <= 3.7e-12
    assert coprime_pi4["min_cos_err_at_phi0_zero"] <= 3.7e-12
    assert microstate_sweep[str(6 * 10**11)]["mc_pi4_mean_cos_err"] <= 3.7e-12
    assert grid_density_report[str(6 * 10**11)]["angles"]["beta0_pi_4"]["worst_case_cos_err_over_phi0"] < 3.71e-12
    assert fib_count_in_2d_cone >= 20

    assert microstate_sweep["1000"]["simultaneous_4cone_admissible_fraction"] < 0.5
    assert microstate_sweep["1001"]["simultaneous_4cone_admissible_fraction"] == 0.0
    for L_ok in [L_crit, 10**6, 6 * 10**11]:
        rec = microstate_sweep[str(L_ok)]
        assert rec["simultaneous_4cone_admissible_fraction"] == 1.0
        assert abs(rec["lp_max_abs_S"] - 2.0) < 1e-13
        assert rec["lp_N_minus_empirical"] < 1e-13
        assert abs(rec["empirical_S_CHSH"]) <= 2.0 + 1e-12

    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.66",
        "delta_theta_det_rad": delta_theta,
        "L_crit_exact": L_crit,
        "grid_density_by_L": grid_density_report,
        "coprime_L_6e11_plus_1_pi4_audit": {
            "L": L_coprime,
            **coprime_pi4,
        },
        "soliton_surface_M_surf_1e8": soliton_surface_report,
        "microstate_counterfactual_collapse": microstate_sweep,
        "diagnostic_tsirelson_comparison": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "S_target": 2.0 * math.sqrt(2.0),
            "lp_max_abs_S_classical": lp_tsir["lp_max_abs_S"],
            "N_minus_required_lp": lp_tsir["N_minus_min"],
            "N_minus_required_analytic": n_minus_tsir_analytic,
            "analytic_vs_lp_err": abs(lp_tsir["N_minus_min"] - n_minus_tsir_analytic),
        },
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def _arnold_cat_step_bigint(x: int, y: int, L: int) -> Tuple[int, int]:
    return (2 * x + y) % L, (x + y) % L


def _arnold_cat_inv_step_bigint(x: int, y: int, L: int) -> Tuple[int, int]:
    return (x - y) % L, (-x + 2 * y) % L


def _mat2_mul_mod(
    A: Tuple[Tuple[int, int], Tuple[int, int]],
    B: Tuple[Tuple[int, int], Tuple[int, int]],
    mod: Optional[int],
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    c00 = A[0][0] * B[0][0] + A[0][1] * B[1][0]
    c01 = A[0][0] * B[0][1] + A[0][1] * B[1][1]
    c10 = A[1][0] * B[0][0] + A[1][1] * B[1][0]
    c11 = A[1][0] * B[0][1] + A[1][1] * B[1][1]
    if mod is not None:
        return ((c00 % mod, c01 % mod), (c10 % mod, c11 % mod))
    return ((c00, c01), (c10, c11))


def _mat2_pow(
    M: Tuple[Tuple[int, int], Tuple[int, int]], exp: int, mod: Optional[int] = None
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    res = ((1, 0), (0, 1))
    base = M
    e = exp
    while e > 0:
        if e & 1:
            res = _mat2_mul_mod(res, base, mod)
        base = _mat2_mul_mod(base, base, mod)
        e >>= 1
    return res


def _mutual_info_and_hall_m(
    p_cond: np.ndarray, p_u: Optional[np.ndarray] = None
) -> Tuple[float, float, float]:
    """Compute Hall-Brans I(Lambda : X, Y) in bits, Hall M_L1, and D_TV."""
    if p_u is None:
        p_u_arr = np.full(4, 0.25, dtype=float)
    else:
        p_u_arr = np.asarray(p_u, dtype=float)
        p_u_arr = p_u_arr / np.sum(p_u_arr)

    p_bar = np.sum(p_u_arr[:, None] * p_cond, axis=0)
    mask = p_cond > 1e-30
    p_bar_b = np.broadcast_to(p_bar, p_cond.shape)
    p_u_b = np.broadcast_to(p_u_arr[:, None], p_cond.shape)
    i_bits = float(np.sum(p_u_b[mask] * p_cond[mask] * np.log2(p_cond[mask] / p_bar_b[mask])))
    i_bits = max(0.0, i_bits)
    m_l1 = max(
        float(np.sum(np.abs(p_cond[u] - p_cond[v])))
        for u in range(4)
        for v in range(u + 1, 4)
    )
    return i_bits, m_l1, 0.5 * m_l1


def _hall_8strategy_table() -> Tuple[np.ndarray, np.ndarray]:
    """Return the 8 optimal CHSH deterministic strategies and Hall's min-MI table."""
    base_4 = np.array(
        [
            [+1.0, -1.0, -1.0, +1.0],
            [+1.0, +1.0, +1.0, -1.0],
            [+1.0, -1.0, +1.0, +1.0],
            [+1.0, +1.0, +1.0, +1.0],
        ],
        dtype=float,
    )
    strat8 = np.zeros((8, 4), dtype=float)
    for k in range(4):
        strat8[2 * k] = +base_4[k]
        strat8[2 * k + 1] = -base_4[k]

    S_tsir = 2.0 * math.sqrt(2.0)
    q = (4.0 - S_tsir) / 8.0
    r = (1.0 - q) / 3.0
    p_cond = np.zeros((4, 8), dtype=float)
    for u in range(4):
        for k in range(4):
            w = q if k == u else r
            p_cond[u, 2 * k] = 0.5 * w
            p_cond[u, 2 * k + 1] = 0.5 * w
    return strat8, p_cond


def _eval_chsh_and_signaling(strat8: np.ndarray, p_cond: np.ndarray) -> Tuple[float, float]:
    """Compute S_CHSH and max marginal signaling Delta P_sig for a 4x8 strategy table."""
    A0, A1, B0, B1 = strat8[:, 0], strat8[:, 1], strat8[:, 2], strat8[:, 3]
    E00 = float(p_cond[0] @ (A0 * B0))
    E01 = float(p_cond[1] @ (A0 * B1))
    E10 = float(p_cond[2] @ (A1 * B0))
    E11 = float(p_cond[3] @ (A1 * B1))
    S_val = E00 + E01 + E10 - E11

    m_A0_y0 = float(p_cond[0] @ A0)
    m_A0_y1 = float(p_cond[1] @ A0)
    m_A1_y0 = float(p_cond[2] @ A1)
    m_A1_y1 = float(p_cond[3] @ A1)
    m_B0_x0 = float(p_cond[0] @ B0)
    m_B0_x1 = float(p_cond[2] @ B0)
    m_B1_x0 = float(p_cond[1] @ B1)
    m_B1_x1 = float(p_cond[3] @ B1)

    dP_sig = 0.5 * max(
        abs(m_A0_y0 - m_A0_y1),
        abs(m_A1_y0 - m_A1_y1),
        abs(m_B0_x0 - m_B0_x1),
        abs(m_B1_x0 - m_B1_x1),
    )
    return S_val, dP_sig


def _run_r24a_part_a3_lyapunov_double_bind() -> Dict[str, Any]:
    """Arnold cat reversibility, backward expulsion T_expel, and Lyapunov Double-Bind."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(MASTER_SEED + 300)

    M_sp = sp.Matrix([[2, 1], [1, 1]])
    M_inv_sp = sp.Matrix([[1, -1], [-1, 2]])
    det_res = int(M_sp.det() - 1)
    prod_res = int(max(abs(v) for v in (M_sp * M_inv_sp - sp.eye(2))))
    assert det_res == 0 and prod_res == 0

    mu_plus_sp = (3 + sp.sqrt(5)) / 2
    mu_minus_sp = (3 - sp.sqrt(5)) / 2
    assert sp.simplify(M_sp.charpoly().as_expr().subs(M_sp.charpoly().gen, mu_plus_sp)) == 0
    assert sp.simplify(mu_plus_sp * mu_minus_sp - 1) == 0
    lam_cat = float(sp.log(mu_plus_sp).evalf(30))

    M_cat_int = ((2, 1), (1, 1))
    M_inv_int = ((1, -1), (-1, 2))
    w_past = 1e-2
    L_list = [10**3, 10**6, 6 * 10**11]

    reversibility_and_expulsion: Dict[str, Any] = {}
    for L in L_list:
        delta_pert = 1.0 / float(L)
        T_expel = math.ceil(math.log(w_past / delta_pert) / lam_cat)

        max_rt_err = 0
        test_Ts = sorted({1, 5, 10, T_expel, T_expel + 1, 30})
        pts = [
            (
                int((i * 123456789101113 + 17) % L),
                int((i * 987654321098761 + 53) % L),
            )
            for i in range(100)
        ]
        for T_chk in test_Ts:
            Mf_T = _mat2_pow(M_cat_int, T_chk, mod=L)
            Mi_T = _mat2_pow(M_inv_int, T_chk, mod=L)
            for x0, y0 in pts:
                xT = (Mf_T[0][0] * x0 + Mf_T[0][1] * y0) % L
                yT = (Mf_T[1][0] * x0 + Mf_T[1][1] * y0) % L
                xb = (Mi_T[0][0] * xT + Mi_T[0][1] * yT) % L
                yb = (Mi_T[1][0] * xT + Mi_T[1][1] * yT) % L
                err = abs(xb - x0) + abs(yb - y0)
                if err > max_rt_err:
                    max_rt_err = err

        x_s, y_s = pts[7]
        x_cur, y_cur = x_s, y_s
        for _ in range(T_expel):
            x_cur, y_cur = _arnold_cat_step_bigint(x_cur, y_cur, L)
        for _ in range(T_expel):
            x_cur, y_cur = _arnold_cat_inv_step_bigint(x_cur, y_cur, L)
        assert (x_cur, y_cur) == (x_s, y_s)
        assert max_rt_err == 0

        def _first_expel_step(dx0: int, dy0: int) -> Tuple[int, float, float]:
            for T_try in range(1, 50):
                Mi_exact = _mat2_pow(M_inv_int, T_try, mod=None)
                ux = Mi_exact[0][0] * dx0 + Mi_exact[0][1] * dy0
                uy = Mi_exact[1][0] * dx0 + Mi_exact[1][1] * dy0
                tx = ((ux + L // 2) % L) - L // 2
                ty = ((uy + L // 2) % L) - L // 2
                dist_torus = math.hypot(tx / float(L), ty / float(L))
                dist_unwrapped = math.hypot(ux / float(L), uy / float(L))
                if dist_torus > w_past:
                    return T_try, dist_torus, dist_unwrapped
            raise RuntimeError("Did not expel within 50 steps")

        t_exp_01, d_tor_01, d_unw_01 = _first_expel_step(0, 1)
        t_exp_10, d_tor_10, _ = _first_expel_step(1, 0)

        w_int = max(1, int(round(w_past * L)))
        Mf_Te = _mat2_pow(M_cat_int, T_expel, mod=L)
        Mi_Te = _mat2_pow(M_inv_int, T_expel, mod=L)
        n_expel_test = 1000
        expelled_count = 0
        for idx in range(n_expel_test):
            x0 = int((idx * 104729 + 13) % w_int)
            y0 = int((idx * 1299709 + 29) % w_int)
            xT = (Mf_Te[0][0] * x0 + Mf_Te[0][1] * y0) % L
            yT = (Mf_Te[1][0] * x0 + Mf_Te[1][1] * y0) % L
            yT_p = (yT + 1) % L
            x0_p = (Mi_Te[0][0] * xT + Mi_Te[0][1] * yT_p) % L
            y0_p = (Mi_Te[1][0] * xT + Mi_Te[1][1] * yT_p) % L
            if not (0 <= x0_p < w_int and 0 <= y0_p < w_int):
                expelled_count += 1

        expelled_frac = expelled_count / float(n_expel_test)
        assert t_exp_01 <= T_expel
        assert t_exp_10 <= T_expel + 1
        assert expelled_frac == 1.0

        reversibility_and_expulsion[str(L)] = {
            "L": L,
            "delta_pert": delta_pert,
            "w_past": w_past,
            "T_expel_formula": T_expel,
            "roundtrip_max_int_error": max_rt_err,
            "tick_01_first_expel_step": t_exp_01,
            "tick_01_toroidal_dist_at_expel": d_tor_01,
            "tick_01_unwrapped_dist_at_expel": d_unw_01,
            "tick_10_first_expel_step": t_exp_10,
            "tick_10_toroidal_dist_at_expel": d_tor_10,
            "ensemble_1tick_expulsion_fraction_at_T_expel": expelled_frac,
        }

    T_grid = [0, 1, 2, 4, 8, 12, 16, 20]
    mixing_report: Dict[str, Any] = {}
    w_blob = 0.10

    for L_mix in [10**3, 10**6]:
        b_int = int(round(w_blob * L_mix))
        qtr_L = L_mix // 4
        half_L = L_mix // 2
        blob_origins = [
            (0, 0),
            ((3 * L_mix) // 8, 0),
            (half_L, half_L),
            ((7 * L_mix) // 8, half_L),
        ]
        if L_mix == 10**3:
            xs_parts = [np.repeat(np.arange(ox, ox + b_int, dtype=np.int64), b_int) for ox, _ in blob_origins]
            ys_parts = [np.tile(np.arange(oy, oy + b_int, dtype=np.int64), b_int) for _, oy in blob_origins]
            x0_arr = np.concatenate(xs_parts)
            y0_arr = np.concatenate(ys_parts)
            sampling_mode = "EXHAUSTIVE_ALL_LATTICE_POINTS"
        else:
            n_per_blob = 50_000
            xs_parts = [rng.integers(ox, ox + b_int, size=n_per_blob, dtype=np.int64) for ox, _ in blob_origins]
            ys_parts = [rng.integers(oy, oy + b_int, size=n_per_blob, dtype=np.int64) for _, oy in blob_origins]
            x0_arr = np.concatenate(xs_parts)
            y0_arr = np.concatenate(ys_parts)
            sampling_mode = "UNIFORM_EXACT_LATTICE_SAMPLE"

        n_pts = int(x0_arr.size)
        t_series: List[Dict[str, Any]] = []
        x_cur_arr = x0_arr.copy()
        y_cur_arr = y0_arr.copy()
        prev_T = 0
        for T_step in T_grid:
            for _ in range(T_step - prev_T):
                x_new = (2 * x_cur_arr + y_cur_arr) % L_mix
                y_new = (x_cur_arr + y_cur_arr) % L_mix
                x_cur_arr, y_cur_arr = x_new, y_new
            prev_T = T_step

            u_idx = x_cur_arr // qtr_L
            lam_idx = y_cur_arr // half_L
            counts = np.bincount(u_idx * 2 + lam_idx, minlength=8).reshape(4, 2).astype(float)
            row_sums = np.sum(counts, axis=1)
            assert np.all(row_sums > 0)
            p_u = row_sums / float(n_pts)
            p_cond = counts / row_sums[:, None]

            i_bits, m_l1, d_tv = _mutual_info_and_hall_m(p_cond, p_u=p_u)
            hall_s_bound = min(4.0, 2.0 + 3.0 * m_l1)
            t_series.append(
                {
                    "T": T_step,
                    "I_lambda_XY_bits": i_bits,
                    "M_L1": m_l1,
                    "D_TV": d_tv,
                    "hall_S_CHSH_ceiling": hall_s_bound,
                }
            )

        assert abs(t_series[0]["I_lambda_XY_bits"] - 1.0) < 1e-12
        assert abs(t_series[0]["M_L1"] - 2.0) < 1e-12
        final_entry = t_series[-1]
        assert final_entry["I_lambda_XY_bits"] < 1e-3
        assert final_entry["M_L1"] < 0.05
        assert final_entry["hall_S_CHSH_ceiling"] < 2.15

        mixing_report[str(L_mix)] = {
            "L": L_mix,
            "n_points": n_pts,
            "sampling_mode": sampling_mode,
            "w_blob": w_blob,
            "area_fraction": 4.0 * w_blob * w_blob,
            "T_expel": reversibility_and_expulsion[str(L_mix)]["T_expel_formula"],
            "time_series": t_series,
            "I_bits_T0": t_series[0]["I_lambda_XY_bits"],
            "I_bits_T20": final_entry["I_lambda_XY_bits"],
            "M_L1_T20": final_entry["M_L1"],
            "hall_S_ceiling_T20": final_entry["hall_S_CHSH_ceiling"],
        }

    sigma_smooth = 0.05
    continuum_smooth_decay = []
    for T_step in T_grid:
        Mi_T = _mat2_pow(M_inv_int, T_step, mod=None)
        kx = Mi_T[0][0] * 1 + Mi_T[1][0] * (-1)
        ky = Mi_T[0][1] * 1 + Mi_T[1][1] * (-1)
        k_norm = math.hypot(kx, ky)
        amp = math.exp(-0.5 * (2.0 * math.pi * sigma_smooth * k_norm) ** 2)
        continuum_smooth_decay.append({"T": T_step, "k_norm": k_norm, "smooth_mode_amp": amp})
    assert continuum_smooth_decay[-1]["smooth_mode_amp"] < 1e-100

    strat8, p_hall = _hall_8strategy_table()
    S_hall, dP_hall = _eval_chsh_and_signaling(strat8, p_hall)
    I_hall_bits, M_hall_L1, D_hall_TV = _mutual_info_and_hall_m(p_hall)

    S_tsir = 2.0 * math.sqrt(2.0)
    M_hall_analytic = (S_tsir - 2.0) / 3.0
    q_tsir = (4.0 - S_tsir) / 8.0
    I_hall_analytic = q_tsir * math.log2(4.0 * q_tsir) + (1.0 - q_tsir) * math.log2(
        4.0 * (1.0 - q_tsir) / 3.0
    )
    assert abs(S_hall - S_tsir) < 1e-14
    assert dP_hall < 1e-15
    assert abs(I_hall_bits - I_hall_analytic) < 1e-14
    assert abs(I_hall_bits - 0.046273846853407) < 1e-12
    assert abs(M_hall_L1 - M_hall_analytic) < 1e-14

    mp.mp.dps = 50
    filament_widths = []
    for T_step in T_grid:
        Mi_T = _mat2_pow(M_inv_int, T_step, mod=None)
        frob2 = (
            mp.mpf(Mi_T[0][0]) ** 2
            + mp.mpf(Mi_T[0][1]) ** 2
            + mp.mpf(Mi_T[1][0]) ** 2
            + mp.mpf(Mi_T[1][1]) ** 2
        )
        sig_max_mp = mp.sqrt(0.5 * (frob2 + mp.sqrt(max(mp.mpf(0), frob2 * frob2 - 4))))
        sig_min = float(mp.mpf(1) / sig_max_mp)
        exp_bound = math.exp(-lam_cat * T_step)
        assert abs(sig_min / exp_bound - 1.0) < 1e-12
        filament_widths.append(
            {
                "T": T_step,
                "sigma_min_exact": sig_min,
                "exp_neg_lam_T": exp_bound,
                "ratio_to_exp": sig_min / exp_bound,
            }
        )
    assert filament_widths[-1]["sigma_min_exact"] < 1e-8

    S_sym, eps_sym = sp.symbols("S eps", real=True)
    xi = sp.symbols("xi0p xi0m xi1p xi1m xi2p xi2m xi3p xi3m", real=True)
    q_s = (4 - S_sym) / 8
    r_s = (1 - q_s) / 3

    def _cond_marg_A0(u_idx: int) -> sp.Expr:
        num = sp.Integer(0)
        den = sp.Integer(0)
        for k in range(4):
            w_k = q_s if k == u_idx else r_s
            wp = sp.Rational(1, 2) * w_k * (1 + eps_sym * xi[2 * k])
            wm = sp.Rational(1, 2) * w_k * (1 + eps_sym * xi[2 * k + 1])
            num += wp - wm
            den += wp + wm
        return num / den

    d_A0_sym = sp.simplify(sp.diff(_cond_marg_A0(0) - _cond_marg_A0(1), eps_sym).subs(eps_sym, 0))
    expected_d_A0 = -((S_sym - 2) / 12) * ((xi[0] - xi[1]) - (xi[2] - xi[3]))
    ws_sympy_res = sp.simplify(d_A0_sym - expected_d_A0)
    assert ws_sympy_res == 0

    eps_list = [0.01, 0.05, 0.20]
    n_draws = 50
    xi_draws = rng.uniform(-1.0, 1.0, size=(n_draws, 8))
    ws_pert_report: Dict[str, Any] = {}
    mean_dPs: List[float] = []

    for eps in eps_list:
        dPs_draw: List[float] = []
        Ss_draw: List[float] = []
        for draw_idx in range(n_draws):
            prior_mult = 1.0 + eps * xi_draws[draw_idx]
            p_pert = p_hall * prior_mult[None, :]
            p_pert = p_pert / np.sum(p_pert, axis=1, keepdims=True)
            s_val, dP_val = _eval_chsh_and_signaling(strat8, p_pert)
            dPs_draw.append(dP_val)
            Ss_draw.append(s_val)

        dP_arr = np.array(dPs_draw, dtype=float)
        nonzero_frac = float(np.mean(dP_arr > 1e-12))
        mean_dP = float(np.mean(dP_arr))
        mean_dPs.append(mean_dP)

        assert nonzero_frac == 1.0
        assert mean_dP > 0.0
        ws_pert_report[str(eps)] = {
            "eps_prior": eps,
            "n_draws": n_draws,
            "nonzero_signaling_fraction": nonzero_frac,
            "mean_Delta_P_sig": mean_dP,
            "min_Delta_P_sig": float(np.min(dP_arr)),
            "max_Delta_P_sig": float(np.max(dP_arr)),
            "mean_Delta_P_over_eps": mean_dP / eps,
            "mean_S_CHSH": float(np.mean(Ss_draw)),
        }

    ratio_005_001 = mean_dPs[1] / mean_dPs[0]
    ratio_020_001 = mean_dPs[2] / mean_dPs[0]
    eps_arr = np.array(eps_list, dtype=float)
    dP_means_arr = np.array(mean_dPs, dtype=float)
    slope = float(np.dot(eps_arr, dP_means_arr) / np.dot(eps_arr, eps_arr))
    ss_res = float(np.sum((dP_means_arr - slope * eps_arr) ** 2))
    ss_tot = float(np.sum((dP_means_arr - np.mean(dP_means_arr)) ** 2))
    r2_linear = 1.0 - ss_res / ss_tot

    assert abs(ratio_005_001 - 5.0) < 0.05
    assert abs(ratio_020_001 - 20.0) < 0.35
    assert r2_linear > 0.999

    y_centers = (np.arange(8) + 0.5) / 8.0
    smooth_dPs: List[float] = []
    for _ in range(n_draws):
        a1, b1, a2, b2 = rng.normal(0.0, 0.5, size=4)
        g_y = (
            a1 * np.cos(2 * math.pi * y_centers)
            + b1 * np.sin(2 * math.pi * y_centers)
            + a2 * np.cos(4 * math.pi * y_centers)
            + b2 * np.sin(4 * math.pi * y_centers)
        )
        g_y = g_y / max(1.0, float(np.max(np.abs(g_y))))
        p_pert = p_hall * (1.0 + 0.05 * g_y)[None, :]
        p_pert = p_pert / np.sum(p_pert, axis=1, keepdims=True)
        _, dP_sm = _eval_chsh_and_signaling(strat8, p_pert)
        smooth_dPs.append(dP_sm)
    smooth_nonzero_frac = float(np.mean(np.array(smooth_dPs) > 1e-12))
    assert smooth_nonzero_frac == 1.0

    # Diagnostic Comparison Model: Quantum singlet structural no-signaling
    psi_singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    rho_singlet = np.outer(psi_singlet, psi_singlet.conj())
    sig_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    sig_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)

    def _pauli_dir(th: float) -> np.ndarray:
        return math.cos(th) * sig_z + math.sin(th) * sig_x

    A0_q, A1_q = _pauli_dir(0.0), _pauli_dir(0.5 * math.pi)
    B0_q, B1_q = _pauli_dir(0.25 * math.pi), _pauli_dir(-0.25 * math.pi)
    S_qm = float(
        np.real(
            np.trace(
                rho_singlet
                @ (
                    -np.kron(A0_q, B0_q)
                    - np.kron(A0_q, B1_q)
                    - np.kron(A1_q, B0_q)
                    + np.kron(A1_q, B1_q)
                )
            )
        )
    )
    qm_max_sig = 0.0
    for _ in range(n_draws):
        th_b0 = float(rng.uniform(0.0, 2.0 * math.pi))
        th_b1 = float(rng.uniform(0.0, 2.0 * math.pi))
        P_b0_p = 0.5 * (np.eye(2) + _pauli_dir(th_b0))
        P_b0_m = 0.5 * (np.eye(2) - _pauli_dir(th_b0))
        P_b1_p = 0.5 * (np.eye(2) + _pauli_dir(th_b1))
        P_b1_m = 0.5 * (np.eye(2) - _pauli_dir(th_b1))
        m0 = float(np.real(np.trace(rho_singlet @ np.kron(A0_q, P_b0_p + P_b0_m))))
        m1 = float(np.real(np.trace(rho_singlet @ np.kron(A0_q, P_b1_p + P_b1_m))))
        qm_max_sig = max(qm_max_sig, 0.5 * abs(m0 - m1))
    assert abs(S_qm - S_tsir) < 1e-14
    assert qm_max_sig < 1e-15

    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.66",
        "arnold_cat_sympy_audit": {
            "det_M_cat_minus_1": det_res,
            "M_cat_times_M_inv_minus_I_max_res": prod_res,
            "eigenvalues_exact": [str(mu_plus_sp), str(mu_minus_sp)],
            "lyapunov_exponent_lam_cat": lam_cat,
        },
        "reversibility_and_backward_expulsion": reversibility_and_expulsion,
        "double_bind_i_coarse_past_mixing": {
            "w_past": w_past,
            "T_grid": T_grid,
            "discrete_torus_mixing": mixing_report,
            "continuum_smooth_fourier_decay": continuum_smooth_decay,
        },
        "double_bind_ii_conspiratorial_past_wood_spekkens": {
            "hall_optimal_baseline": {
                "S_CHSH": S_hall,
                "I_lambda_XY_bits": I_hall_bits,
                "I_min_analytic_bits": I_hall_analytic,
                "M_L1": M_hall_L1,
                "M_L1_analytic": M_hall_analytic,
                "D_TV": D_hall_TV,
                "Delta_P_sig_exact_finetuned": dP_hall,
            },
            "exponential_filament_contraction": filament_widths,
            "sympy_wood_spekkens_first_order_residual": int(ws_sympy_res),
            "sympy_wood_spekkens_formula": str(expected_d_A0),
            "random_prior_perturbation_50draws": ws_pert_report,
            "linear_scaling_audit": {
                "ratio_0p05_to_0p01": ratio_005_001,
                "ratio_0p20_to_0p01": ratio_020_001,
                "linear_slope_dP_per_eps": slope,
                "linear_R2": r2_linear,
            },
            "smooth_fourier_prior_perturbation_eps0p05": {
                "n_draws": n_draws,
                "nonzero_signaling_fraction": smooth_nonzero_frac,
                "mean_Delta_P_sig": float(np.mean(smooth_dPs)),
                "min_Delta_P_sig": float(np.min(smooth_dPs)),
            },
        },
        "diagnostic_quantum_nosignaling_comparison": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "S_CHSH_singlet": S_qm,
            "max_Delta_P_sig_50_random_local_pert": qm_max_sig,
        },
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def run_r24a_niven_cone_and_lyapunov() -> Dict[str, Any]:
    """Run consolidated Round 24 Probe A (NG-IV.66)."""
    t0 = time.perf_counter()
    a1 = _run_r24a_part_a1_niven_audit(q_max=60)
    a2 = _run_r24a_part_a2_finite_l_tolerance_cone()
    a3 = _run_r24a_part_a3_lyapunov_double_bind()
    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.66",
        "part_A1_niven_cyclotomic_audit": a1,
        "part_A2_finite_L_tolerance_cone_collapse": a2,
        "part_A3_backward_lyapunov_double_bind": a3,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# SECTION 2: R24B — LEAN 4 SECTION 9 & T_KEL(2) 2-PAIR BKSF / 4-QUBIT DH
# =============================================================================


Pauli = Tuple[int, int, int]
PAULI_ID: Pauli = (0, 0, 0)


def _run_r24b_lean4_section9_audit(verify_lean_kernel: bool = True) -> Dict[str, Any]:
    """Audit VPFTCore.lean Section 9 (`multipair_factorized_commutation_and_simultaneous_chsh`).

    Invokes `core_lean4_formal_proofs._run_lean4_kernel_verification()` (cached)
    when `verify_lean_kernel=True`, preserving all 10 prior certified theorems
    without modifying `core_lean4_formal_proofs.py`.
    """
    lean_file = core_lean4_formal_proofs._LEAN_FILE
    assert lean_file.exists(), f"Missing Lean file: {lean_file}"
    raw_src = lean_file.read_text(encoding="utf-8")
    clean_src = core_lean4_formal_proofs.strip_lean_comments(raw_src)

    zero_sorry_src = core_lean4_formal_proofs._source_has_zero_sorry(clean_src)
    assert zero_sorry_src, "Found forbidden sorry/admit/axiom in VPFTCore.lean"

    target_thm = "multipair_factorized_commutation_and_simultaneous_chsh"
    decl_exists = core_lean4_formal_proofs._source_decl_exists(clean_src, target_thm)
    assert decl_exists, f"Missing declaration {target_thm}"

    if not verify_lean_kernel:
        return {
            "model_role": "FORMAL_KERNEL_VERIFICATION",
            "kernel_verified": False,
            "source_file": str(lean_file),
            "source_zero_sorry": True,
            "section9_theorem": target_thm,
            "section9_decl_present": True,
            "compile_seconds": 0.0,
            "wall_seconds": 0.0,
        }

    t_lean0 = time.perf_counter()
    kres = core_lean4_formal_proofs._run_lean4_kernel_verification()
    lean_wall_s = time.perf_counter() - t_lean0
    rc = int(kres["returncode"])
    elapsed = float(kres["elapsed"])
    lean_version = str(kres["lean_version"])
    combined = str(kres["combined_output"])
    axiom_map: Dict[str, Tuple[str, ...]] = dict(kres["axiom_map"])  # type: ignore[arg-type]

    assert rc == 0, f"Lean 4 failed (rc={rc}):\n{combined}"
    assert "4.28.0" in lean_version, f"Unexpected Lean version: {lean_version}"
    assert elapsed < 180.0, f"Lean 4 compile exceeded 180s: {elapsed:.2f}s"

    prior_10 = (
        "tvor_boundary_squared_zero",
        "d3q15_and_ym_dual_isotropy",
        "monomial_cycle_and_unsigned_swap",
        "coprime_and_ghz_automaton_suite",
        "fine_chsh_lhv_bound",
        "port_graph_a4_s4_and_koide_fierz",
        "alexander_mctague_bcc_and_bevel_lock",
        "native_6field_str_and_sakharov_partition",
        "d4_site_os_and_multi_q_hill_jets",
        "vpft_all_formal_gates_certified",
    )
    allowed_axioms = {"propext", "Quot.sound"}
    for thm in prior_10 + (target_thm,):
        assert thm in axiom_map, f"Missing `#print axioms {thm}` in Lean output"
        axs = set(axiom_map[thm])
        assert "sorryAx" not in axs, f"sorryAx found in {thm}: {axs}"
        assert "Classical.choice" not in axs, f"Classical.choice found in {thm}: {axs}"
        assert axs.issubset(allowed_axioms), f"Disallowed axioms in {thm}: {axs}"

    sec9_axioms = tuple(axiom_map[target_thm])
    assert set(sec9_axioms) == allowed_axioms, f"Unexpected Section 9 axioms: {sec9_axioms}"

    return {
        "model_role": "FORMAL_KERNEL_VERIFICATION",
        "kernel_verified": True,
        "lean_bin": str(kres["lean_bin"]),
        "lean_version": lean_version,
        "returncode": rc,
        "compile_seconds": round(elapsed, 4),
        "wall_seconds": round(lean_wall_s, 4),
        "total_printed_theorems": len(axiom_map),
        "prior_10_preserved": True,
        "section9_theorem": target_thm,
        "section9_axioms": list(sec9_axioms),
        "zero_sorry_ax": True,
        "zero_classical_choice": True,
    }


def _z2_add(u: Tuple[int, int], v: Tuple[int, int]) -> Tuple[int, int]:
    return (u[0] + v[0], u[1] + v[1])


def _z2_sub(u: Tuple[int, int], v: Tuple[int, int]) -> Tuple[int, int]:
    return (u[0] - v[0], u[1] - v[1])


def _z2_mul(u: Tuple[int, int], v: Tuple[int, int]) -> Tuple[int, int]:
    return (u[0] * v[0] + 2 * u[1] * v[1], u[0] * v[1] + u[1] * v[0])


def _z2_scale(k: int, u: Tuple[int, int]) -> Tuple[int, int]:
    return (k * u[0], k * u[1])


def _run_r24b_zsqrt2_and_256_lhv() -> Dict[str, Any]:
    """Cross-check 256-vertex 2-pair LHV ceiling and exact Z[sqrt(2)] scale-64 table."""
    max_s1 = 0
    max_s2 = 0
    max_sum = 0
    n_vertices = 0
    for a10, a11, b10, b11, a20, a21, b20, b21 in itertools.product((-1, 1), repeat=8):
        s1 = a10 * b10 + a10 * b11 + a11 * b10 - a11 * b11
        s2 = a20 * b20 + a20 * b21 + a21 * b20 - a21 * b21
        max_s1 = max(max_s1, abs(s1))
        max_s2 = max(max_s2, abs(s2))
        max_sum = max(max_sum, abs(s1 + s2))
        n_vertices += 1
    assert n_vertices == 256
    assert max_s1 == 2 and max_s2 == 2 and max_sum == 4

    def w1(x: int, y: int, a: int, b: int) -> Tuple[int, int]:
        return (2, a * b * (-1 if (x and y) else 1))

    def w2(x1: int, y1: int, x2: int, y2: int, a1: int, b1: int, a2: int, b2: int) -> Tuple[int, int]:
        return _z2_mul(w1(x1, y1, a1, b1), w1(x2, y2, a2, b2))

    def exp1(x: int, y: int) -> Tuple[int, int]:
        acc = (0, 0)
        for a, b in itertools.product((1, -1), repeat=2):
            acc = _z2_add(acc, _z2_scale(a * b, w1(x, y, a, b)))
        return acc

    for x1, y1, x2, y2 in itertools.product((0, 1), repeat=4):
        norm = (0, 0)
        exp12 = (0, 0)
        for a1, b1, a2, b2 in itertools.product((1, -1), repeat=4):
            val = w2(x1, y1, x2, y2, a1, b1, a2, b2)
            assert val[0] > 0 and 2 * val[1] * val[1] < val[0] * val[0]
            norm = _z2_add(norm, val)
            exp12 = _z2_add(exp12, _z2_scale(a1 * b1 * a2 * b2, val))
        assert norm == (64, 0)
        assert exp12 == _z2_mul(exp1(x1, y1), exp1(x2, y2))

        for a1, b1 in itertools.product((1, -1), repeat=2):
            m1 = (0, 0)
            for a2, b2 in itertools.product((1, -1), repeat=2):
                m1 = _z2_add(m1, w2(x1, y1, x2, y2, a1, b1, a2, b2))
            assert m1 == _z2_scale(8, w1(x1, y1, a1, b1))

        for a2, b2 in itertools.product((1, -1), repeat=2):
            m2 = (0, 0)
            for a1, b1 in itertools.product((1, -1), repeat=2):
                m2 = _z2_add(m2, w2(x1, y1, x2, y2, a1, b1, a2, b2))
            assert m2 == _z2_scale(8, w1(x2, y2, a2, b2))

        for o in (1, -1):
            ma1 = mb1 = ma2 = mb2 = (0, 0)
            for u, v, w in itertools.product((1, -1), repeat=3):
                ma1 = _z2_add(ma1, w2(x1, y1, x2, y2, o, u, v, w))
                mb1 = _z2_add(mb1, w2(x1, y1, x2, y2, u, o, v, w))
                ma2 = _z2_add(ma2, w2(x1, y1, x2, y2, u, v, o, w))
                mb2 = _z2_add(mb2, w2(x1, y1, x2, y2, u, v, w, o))
            assert ma1 == (32, 0) and mb1 == (32, 0) and ma2 == (32, 0) and mb2 == (32, 0)

    def exp_pair1(x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int]:
        acc = (0, 0)
        for a1, b1, a2, b2 in itertools.product((1, -1), repeat=4):
            acc = _z2_add(acc, _z2_scale(a1 * b1, w2(x1, y1, x2, y2, a1, b1, a2, b2)))
        return acc

    def exp_pair2(x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int]:
        acc = (0, 0)
        for a1, b1, a2, b2 in itertools.product((1, -1), repeat=4):
            acc = _z2_add(acc, _z2_scale(a2 * b2, w2(x1, y1, x2, y2, a1, b1, a2, b2)))
        return acc

    for x2, y2 in itertools.product((0, 1), repeat=2):
        s1_64 = _z2_sub(
            _z2_add(_z2_add(exp_pair1(0, 0, x2, y2), exp_pair1(0, 1, x2, y2)), exp_pair1(1, 0, x2, y2)),
            exp_pair1(1, 1, x2, y2),
        )
        assert s1_64 == (0, 128)
    for x1, y1 in itertools.product((0, 1), repeat=2):
        s2_64 = _z2_sub(
            _z2_add(_z2_add(exp_pair2(x1, y1, 0, 0), exp_pair2(x1, y1, 0, 1)), exp_pair2(x1, y1, 1, 0)),
            exp_pair2(x1, y1, 1, 1),
        )
        assert s2_64 == (0, 128)

    return {
        "model_role": "EXACT_ALGEBRAIC_TOPOLOGY",
        "lhv_vertices": n_vertices,
        "lhv_max_abs_S1": max_s1,
        "lhv_max_abs_S2": max_s2,
        "lhv_max_abs_S1_plus_S2": max_sum,
        "zsqrt2_singlet_template": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "zsqrt2_scale": 64,
            "zsqrt2_chsh1_64": [0, 128],
            "zsqrt2_chsh2_64": [0, 128],
            "zsqrt2_sum_64": [0, 256],
            "zsqrt2_lhv_ceiling_64": [256, 0],
        },
    }


def _pauli_mul(p1: Pauli, p2: Pauli) -> Pauli:
    x1, z1, q1 = p1
    x2, z2, q2 = p2
    ph1 = q1 + (x1 & z1).bit_count()
    ph2 = q2 + (x2 & z2).bit_count()
    x = x1 ^ x2
    z = z1 ^ z2
    ph = ph1 + ph2 + 2 * (z1 & x2).bit_count()
    q = (ph - (x & z).bit_count()) & 3
    return (x, z, q)


def _pauli_scale(p: Pauli, add_i_pow: int) -> Pauli:
    return (p[0], p[1], (p[2] + add_i_pow) & 3)


def _pauli_weight(p: Pauli) -> int:
    return (p[0] | p[1]).bit_count()


def _pauli_commutes(p1: Pauli, p2: Pauli) -> bool:
    return (((p1[0] & p2[1]).bit_count() + (p1[1] & p2[0]).bit_count()) & 1) == 0


def _pauli_is_hermitian_involutory(p: Pauli) -> bool:
    return (p[2] in (0, 2)) and (_pauli_mul(p, p) == PAULI_ID)


def _pauli_to_symp_int(p: Pauli, n_qubits: int) -> int:
    return p[0] | (p[1] << n_qubits)


def _gf2_rank_bitmasks(rows: Sequence[int]) -> Tuple[int, List[int]]:
    pivots: Dict[int, int] = {}
    indep_idx: List[int] = []
    for idx, r in enumerate(rows):
        v = r
        while v:
            msb = v.bit_length() - 1
            if msb in pivots:
                v ^= pivots[msb]
            else:
                pivots[msb] = v
                indep_idx.append(idx)
                break
    return len(pivots), indep_idx


def _pauli_list_to_u8_xz(ops: Sequence[Pauli], n_qubits: int) -> Tuple[np.ndarray, np.ndarray]:
    m = len(ops)
    n_bytes = (n_qubits + 7) // 8
    x_arr = np.zeros((m, n_qubits), dtype=np.uint8)
    z_arr = np.zeros((m, n_qubits), dtype=np.uint8)
    for i, (xb, zb, _) in enumerate(ops):
        if xb:
            raw_x = np.frombuffer(xb.to_bytes(n_bytes, "little"), dtype=np.uint8)
            x_arr[i] = np.unpackbits(raw_x, bitorder="little")[:n_qubits]
        if zb:
            raw_z = np.frombuffer(zb.to_bytes(n_bytes, "little"), dtype=np.uint8)
            z_arr[i] = np.unpackbits(raw_z, bitorder="little")[:n_qubits]
    return x_arr, z_arr


def _verify_syzygies_all_plus_i(W_ops: Sequence[Pauli], n_qubits: int) -> Tuple[int, List[int], int]:
    symp_vecs = [_pauli_to_symp_int(w, n_qubits) for w in W_ops]
    piv_map: Dict[int, Tuple[int, int]] = {}
    indep_idx: List[int] = []
    for fi, sv in enumerate(symp_vecs):
        v = sv
        cm = 1 << len(indep_idx)
        while v:
            msb = v.bit_length() - 1
            if msb in piv_map:
                pv, pcm = piv_map[msb]
                v ^= pv
                cm ^= pcm
            else:
                piv_map[msb] = (v, cm)
                indep_idx.append(fi)
                break

    indep_set = set(indep_idx)
    syz_plus_i = 0
    for fi, sv in enumerate(symp_vecs):
        if fi in indep_set:
            continue
        v = sv
        cm = 0
        while v:
            msb = v.bit_length() - 1
            pv, pcm = piv_map[msb]
            v ^= pv
            cm ^= pcm
        assert v == 0
        prod = W_ops[fi]
        for k, fj in enumerate(indep_idx):
            if (cm >> k) & 1:
                prod = _pauli_mul(prod, W_ops[fj])
        assert prod == PAULI_ID
        syz_plus_i += 1
    assert syz_plus_i == len(W_ops) - len(indep_idx)
    return len(indep_idx), indep_idx, syz_plus_i


def _build_tkel_l_complex(L: int = 2) -> Dict[str, Any]:
    """Construct exact periodic [0, 4*L)^3 dual-Kelvin complex T_Kel(L)."""
    N = 4 * L
    cell_centers = [
        (4 * ix + o, 4 * iy + o, 4 * iz + o)
        for ix in range(L)
        for iy in range(L)
        for iz in range(L)
        for o in (0, 2)
    ]
    assert len(cell_centers) == 2 * (L**3)

    to_offsets = sorted(
        {
            (sx * p[0], sy * p[1], sz * p[2])
            for p in itertools.permutations((2, 1, 0))
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        }
    )
    assert len(to_offsets) == 24

    verts = sorted(
        {
            ((cx + dx) % N, (cy + dy) % N, (cz + dz) % N)
            for cx, cy, cz in cell_centers
            for dx, dy, dz in to_offsets
        }
    )
    v_idx = {v: i for i, v in enumerate(verts)}
    assert len(verts) == 12 * (L**3)

    nbr_deltas = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if dx * dx + dy * dy + dz * dz == 2
    ]
    edges_set = set()
    for i, (x, y, z) in enumerate(verts):
        for dx, dy, dz in nbr_deltas:
            j = v_idx.get(((x + dx) % N, (y + dy) % N, (z + dz) % N))
            if j is not None and i < j:
                edges_set.add((i, j))
    edges = sorted(edges_set)
    e_idx = {e: i for i, e in enumerate(edges)}
    assert len(edges) == 24 * (L**3)

    std_faces: List[Tuple[str, Tuple[int, int, int], List[Tuple[int, int, int]]]] = []
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3
        for sgn in (1, -1):
            center_off = [0, 0, 0]
            center_off[ax] = 2 * sgn
            loop_2d = (
                [(1, 0), (0, 1), (-1, 0), (0, -1)]
                if sgn == 1
                else [(1, 0), (0, -1), (-1, 0), (0, 1)]
            )
            f_verts = []
            for db, dc in loop_2d:
                pt = [0, 0, 0]
                pt[ax], pt[b], pt[c] = 2 * sgn, db, dc
                f_verts.append(tuple(pt))
            std_faces.append(("sq", tuple(center_off), f_verts))

    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                f_verts = [
                    (2 * sx, sy, 0),
                    (sx, 2 * sy, 0),
                    (0, 2 * sy, sz),
                    (0, sy, 2 * sz),
                    (sx, 0, 2 * sz),
                    (2 * sx, 0, sz),
                ]
                if sx * sy * sz < 0:
                    f_verts.reverse()
                std_faces.append(("hex", (sx, sy, sz), f_verts))
    assert len(std_faces) == 14

    def _canon_cyc(cyc: List[int]) -> Tuple[int, ...]:
        m = len(cyc)
        mp_i = min(range(m), key=lambda k: cyc[k])
        rot = cyc[mp_i:] + cyc[:mp_i]
        if rot[1] < rot[-1]:
            return tuple(rot)
        return tuple([rot[0]] + list(reversed(rot[1:])))

    face_map: Dict[Tuple[int, int, int], int] = {}
    face_cycles: List[Tuple[int, ...]] = []
    cell_face_lists: List[List[int]] = []

    for cx, cy, cz in cell_centers:
        c_list: List[int] = []
        for _ftype, (ox, oy, oz), f_offs in std_faces:
            fc = ((cx + ox) % N, (cy + oy) % N, (cz + oz) % N)
            cyc = [v_idx[((cx + dx) % N, (cy + dy) % N, (cz + dz) % N)] for dx, dy, dz in f_offs]
            ccyc = _canon_cyc(cyc)
            if fc not in face_map:
                face_map[fc] = len(face_cycles)
                face_cycles.append(ccyc)
            else:
                assert face_cycles[face_map[fc]] == ccyc
            c_list.append(face_map[fc])
        cell_face_lists.append(c_list)
    assert len(face_cycles) == 14 * (L**3)

    base_pts = [(0, 2, 1), (1, 2, 0), (2, 1, 0), (3, 2, 0)]
    torus_loops: List[Tuple[int, ...]] = []
    for axis in range(3):
        cyc_t: List[int] = []
        for step in range(L):
            for x, y, z in base_pts:
                tx = x + 4 * step
                p = (tx, y, z) if axis == 0 else ((z, tx, y) if axis == 1 else (y, z, tx))
                cyc_t.append(v_idx[p])
        for k in range(len(cyc_t)):
            u, v = cyc_t[k], cyc_t[(k + 1) % len(cyc_t)]
            assert (min(u, v), max(u, v)) in e_idx
        torus_loops.append(tuple(cyc_t))

    return {
        "L": L,
        "N": N,
        "V": len(verts),
        "E": len(edges),
        "F": len(face_cycles),
        "C": len(cell_centers),
        "verts": verts,
        "edges": edges,
        "e_idx": e_idx,
        "face_cycles": face_cycles,
        "cell_face_lists": cell_face_lists,
        "torus_loops": torus_loops,
    }


def _run_r24b_tkel2_multipair_bksf() -> Dict[str, Any]:
    """Exact BKSF algebra on T_Kel(2) verifying 2 spatially separated pairs (4 dimers)."""
    tk = _build_tkel_l_complex(L=2)
    V, E, F, C, N = tk["V"], tk["E"], tk["F"], tk["C"], tk["N"]
    assert (V, E, F, C) == (96, 192, 112, 16)
    assert V - E + F - C == 0

    verts = tk["verts"]
    edges = tk["edges"]
    e_idx = tk["e_idx"]
    face_cycles = tk["face_cycles"]
    cell_face_lists = tk["cell_face_lists"]
    torus_loops = tk["torus_loops"]

    inc: List[List[int]] = [[] for _ in range(V)]
    for ei, (u, v) in enumerate(edges):
        inc[u].append(ei)
        inc[v].append(ei)
    assert all(len(lst) == 4 for lst in inc)
    local_ord = [sorted(inc[v]) for v in range(V)]

    B_ops: List[Pauli] = []
    for v in range(V):
        zb = 0
        for ei in local_ord[v]:
            zb |= 1 << ei
        B_ops.append((0, zb, 0))

    A_ops: List[Pauli] = []
    for ei, (u, v) in enumerate(edges):
        xb = 1 << ei
        zb = 0
        for ep in local_ord[u]:
            if ep < ei:
                zb ^= 1 << ep
        for ep in local_ord[v]:
            if ep < ei:
                zb ^= 1 << ep
        assert (xb & zb) == 0
        A_ops.append((xb, zb, 0))

    assert all(_pauli_is_hermitian_involutory(op) for op in B_ops)
    assert all(_pauli_is_hermitian_involutory(op) for op in A_ops)

    xB, zB = _pauli_list_to_u8_xz(B_ops, E)
    xA, zA = _pauli_list_to_u8_xz(A_ops, E)
    assert np.all(xB == 0)

    symp_AB = (xA.astype(np.int32) @ zB.astype(np.int32).T) & 1
    expected_AB = np.zeros((E, V), dtype=np.int32)
    for ei, (u, v) in enumerate(edges):
        expected_AB[ei, u] = 1
        expected_AB[ei, v] = 1
    car_AB_viol = int(np.count_nonzero(symp_AB != expected_AB))

    symp_AA = (
        xA.astype(np.int32) @ zA.astype(np.int32).T
        + zA.astype(np.int32) @ xA.astype(np.int32).T
    ) & 1
    expected_AA = np.zeros((E, E), dtype=np.int32)
    for v in range(V):
        iv = local_ord[v]
        for i1 in range(4):
            for i2 in range(i1 + 1, 4):
                expected_AA[iv[i1], iv[i2]] = 1
                expected_AA[iv[i2], iv[i1]] = 1
    car_AA_viol = int(np.count_nonzero(symp_AA != expected_AA))
    assert car_AB_viol == 0 and car_AA_viol == 0

    def _directed_A(u: int, v: int) -> Pauli:
        if u < v:
            return A_ops[e_idx[(u, v)]]
        return _pauli_scale(A_ops[e_idx[(v, u)]], 2)

    def _cycle_stabilizer(cyc: Sequence[int]) -> Pauli:
        m = len(cyc)
        acc: Pauli = (0, 0, m & 3)
        for k in range(m):
            acc = _pauli_mul(acc, _directed_A(cyc[k], cyc[(k + 1) % m]))
        assert _pauli_is_hermitian_involutory(acc)
        return acc

    W_faces = [_cycle_stabilizer(cyc) for cyc in face_cycles]
    W_torus = [_cycle_stabilizer(cyc) for cyc in torus_loops]

    xWf, zWf = _pauli_list_to_u8_xz(W_faces, E)
    xWt, zWt = _pauli_list_to_u8_xz(W_torus, E)
    xWall = np.vstack([xWf, xWt])
    zWall = np.vstack([zWf, zWt])

    viol_BW = int(np.count_nonzero((zB.astype(np.int32) @ xWall.astype(np.int32).T) & 1))
    viol_AW = int(
        np.count_nonzero(
            (xA.astype(np.int32) @ zWall.astype(np.int32).T + zA.astype(np.int32) @ xWall.astype(np.int32).T) & 1
        )
    )
    viol_WW = int(
        np.count_nonzero(
            (xWall.astype(np.int32) @ zWall.astype(np.int32).T + zWall.astype(np.int32) @ xWall.astype(np.int32).T) & 1
        )
    )
    assert viol_BW == 0 and viol_AW == 0 and viol_WW == 0

    bianchi_ok = 0
    for flist in cell_face_lists:
        prod_cell = PAULI_ID
        for fi in flist:
            prod_cell = _pauli_mul(prod_cell, W_faces[fi])
        assert prod_cell == PAULI_ID
        bianchi_ok += 1
    assert bianchi_ok == 16

    rank_plaq, _, syz_plaq_plus_i = _verify_syzygies_all_plus_i(W_faces, E)
    all_stabs = W_faces + W_torus
    rank_full, indep_full_idx, syz_full_plus_i = _verify_syzygies_all_plus_i(all_stabs, E)
    n_logical = E - rank_full
    assert rank_plaq == 94 and syz_plaq_plus_i == 18
    assert rank_full == 97 and syz_full_plus_i == 18
    assert n_logical == 95

    torus_edge_set = set()
    for cyc in torus_loops:
        for k in range(len(cyc)):
            u, v = cyc[k], cyc[(k + 1) % len(cyc)]
            torus_edge_set.add(e_idx[(min(u, v), max(u, v))])

    def _pdist2(p: Tuple[int, int, int], q: Tuple[int, int, int]) -> int:
        return sum(min(abs(p[k] - q[k]), N - abs(p[k] - q[k])) ** 2 for k in range(3))

    target_centers = [(1, 1, 1), (5, 5, 1), (5, 1, 5), (1, 5, 5)]
    chosen_edges: List[int] = []
    chosen_anchors: List[int] = []
    used_verts: set[int] = set()
    used_star_edges: set[int] = set()

    for tc in target_centers:
        best = None
        for ei, (u, v) in enumerate(edges):
            if ei in torus_edge_set or u in used_verts or v in used_verts:
                continue
            star_u = set(local_ord[u])
            if not star_u.isdisjoint(used_star_edges):
                continue
            bare_Xe: Pauli = (1 << ei, 0, 0)
            bare_viol = sum(0 if _pauli_commutes(bare_Xe, wf) else 1 for wf in W_faces)
            if bare_viol < 3:
                continue
            d2 = _pdist2(verts[u], tc) + _pdist2(verts[v], tc)
            if best is None or d2 < best[0]:
                best = (d2, ei, u, v, star_u, bare_viol)
        assert best is not None
        _, ei, u, v, star_u, _ = best
        chosen_edges.append(ei)
        chosen_anchors.append(u)
        used_verts.add(u)
        used_verts.add(v)
        used_star_edges |= star_u

    assert len(used_verts) == 8
    min_pair_pdist2 = min(
        _pdist2(verts[x], verts[y])
        for i in range(4)
        for j in range(i + 1, 4)
        for x in edges[chosen_edges[i]]
        for y in edges[chosen_edges[j]]
    )
    assert min_pair_pdist2 >= 4

    dimer_sigs: List[Tuple[Pauli, Pauli, Pauli]] = []
    su2_viol = 0
    for ei, u in zip(chosen_edges, chosen_anchors):
        Z_op = B_ops[u]
        X_op = A_ops[ei]
        Y_op = _pauli_scale(_pauli_mul(Z_op, X_op), 3)
        sig = (X_op, Y_op, Z_op)
        for op in sig:
            if not _pauli_is_hermitian_involutory(op):
                su2_viol += 1
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            if _pauli_mul(sig[a], sig[b]) != _pauli_scale(sig[c], 1):
                su2_viol += 1
            if _pauli_mul(sig[b], sig[a]) != _pauli_scale(sig[c], 3):
                su2_viol += 1
        dimer_sigs.append(sig)
    assert su2_viol == 0

    all_12_gens = [op for sig in dimer_sigs for op in sig]
    plaq_checks = len(all_12_gens) * len(W_faces)
    torus_checks = len(all_12_gens) * len(W_torus)
    assert plaq_checks == 1344 and torus_checks == 36 and (plaq_checks + torus_checks) == 1380

    plaq_viol = sum(0 if _pauli_commutes(op, wf) else 1 for op in all_12_gens for wf in W_faces)
    torus_viol = sum(0 if _pauli_commutes(op, wt) else 1 for op in all_12_gens for wt in W_torus)
    assert plaq_viol == 0 and torus_viol == 0

    inter_dimer_checks = 0
    inter_dimer_viol = 0
    cross_pair_viol = 0
    for i in range(4):
        for j in range(i + 1, 4):
            for oa in dimer_sigs[i]:
                for ob in dimer_sigs[j]:
                    inter_dimer_checks += 1
                    if not _pauli_commutes(oa, ob):
                        inter_dimer_viol += 1
                        if i in (0, 1) and j in (2, 3):
                            cross_pair_viol += 1
    assert inter_dimer_checks == 54
    assert inter_dimer_viol == 0 and cross_pair_viol == 0

    indep_stabs = [all_stabs[i] for i in indep_full_idx]
    stab_vecs = [_pauli_to_symp_int(s, E) for s in indep_stabs]
    dimer_8_vecs = [_pauli_to_symp_int(op, E) for sig in dimer_sigs for op in (sig[0], sig[2])]
    rk_combined, _ = _gf2_rank_bitmasks(stab_vecs + dimer_8_vecs)
    assert rk_combined == len(indep_stabs) + 8 == 105

    return {
        "model_role": "EXACT_ALGEBRAIC_TOPOLOGY",
        "V": V,
        "E": E,
        "F": F,
        "C": C,
        "car_AB_viol": car_AB_viol,
        "car_AA_viol": car_AA_viol,
        "viol_BW": viol_BW,
        "viol_AW": viol_AW,
        "viol_WW": viol_WW,
        "bianchi_verified": bianchi_ok,
        "rank_plaq": rank_plaq,
        "rank_full": rank_full,
        "n_logical_qubits": n_logical,
        "chosen_edges": chosen_edges,
        "chosen_anchors": chosen_anchors,
        "chosen_edge_verts": [list(edges[ei]) for ei in chosen_edges],
        "min_pair_pdist2": int(min_pair_pdist2),
        "torus_loop_shared_edges": sum(1 for ei in chosen_edges if ei in torus_edge_set),
        "dimer_weights": [[_pauli_weight(op) for op in sig] for sig in dimer_sigs],
        "su2_viol": su2_viol,
        "gauge_checks_total": plaq_checks + torus_checks,
        "plaq_viol": plaq_viol,
        "torus_viol": torus_viol,
        "inter_dimer_checks": inter_dimer_checks,
        "inter_dimer_viol": inter_dimer_viol,
        "cross_pair_viol": cross_pair_viol,
        "rank_stabs": len(indep_stabs),
        "rank_stabs_plus_8_dimers": rk_combined,
    }


def _kron4(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.kron(np.kron(a, b), np.kron(c, d))


def _run_r24b_4qubit_dh_chsh() -> Dict[str, Any]:
    """Exact 16D 4-qubit (2-pair) Deutsch-Hayden Heisenberg descriptor benchmark."""
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    I16 = np.eye(16, dtype=complex)

    def _lift(op2: np.ndarray, slot: int) -> np.ndarray:
        mats = [op2 if k == slot else I2 for k in range(4)]
        return _kron4(mats[0], mats[1], mats[2], mats[3])

    sigs = [(_lift(X2, k), _lift(Y2, k), _lift(Z2, k)) for k in range(4)]
    comm_err_16 = max(
        float(np.linalg.norm(sigs[i][a] @ sigs[j][b] - sigs[j][b] @ sigs[i][a]))
        for i in range(4)
        for j in range(i + 1, 4)
        for a in range(3)
        for b in range(3)
    )
    assert comm_err_16 == 0.0

    def _u_singlet_pair(sA: Tuple[np.ndarray, ...], sB: Tuple[np.ndarray, ...]) -> np.ndarray:
        H_A = (sA[0] + sA[2]) / math.sqrt(2.0)
        CNOT_AB = 0.5 * (I16 + sA[2]) + 0.5 * (I16 - sA[2]) @ sB[0]
        return sB[2] @ sB[0] @ CNOT_AB @ H_A

    U_prep1 = _u_singlet_pair(sigs[0], sigs[1])
    U_prep2 = _u_singlet_pair(sigs[2], sigs[3])
    assert float(np.linalg.norm(U_prep1 @ U_prep2 - U_prep2 @ U_prep1)) < 1e-15
    U_prep = U_prep1 @ U_prep2
    U_prep_dag = U_prep.conj().T
    assert float(np.linalg.norm(U_prep_dag @ U_prep - I16)) < 1e-14

    psi_ref = np.zeros(16, dtype=complex)
    psi_ref[0] = 1.0
    psi_2sing = U_prep @ psi_ref

    S1_sq = 1.5 * I16 + 0.5 * sum(sigs[0][k] @ sigs[1][k] for k in range(3))
    S2_sq = 1.5 * I16 + 0.5 * sum(sigs[2][k] @ sigs[3][k] for k in range(3))
    sing1_err = float(np.linalg.norm(S1_sq @ psi_2sing))
    sing2_err = float(np.linalg.norm(S2_sq @ psi_2sing))
    assert sing1_err < 1e-14 and sing2_err < 1e-14

    q0 = [tuple(U_prep_dag @ s @ U_prep for s in sigs[k]) for k in range(4)]

    def _u_rot(sig_y: np.ndarray, angle: float) -> np.ndarray:
        return math.cos(0.5 * angle) * I16 + 1.0j * math.sin(0.5 * angle) * sig_y

    def _evolve_global(a1: float, b1: float, a2: float, b2: float) -> List[Tuple[np.ndarray, ...]]:
        U_tot = (
            _u_rot(sigs[0][1], a1)
            @ _u_rot(sigs[1][1], b1)
            @ _u_rot(sigs[2][1], a2)
            @ _u_rot(sigs[3][1], b2)
            @ U_prep
        )
        U_dag = U_tot.conj().T
        return [tuple(U_dag @ s @ U_tot for s in sigs[k]) for k in range(4)]

    def _evolve_local(slot: int, angle: float) -> Tuple[np.ndarray, ...]:
        U_loc = _u_rot(q0[slot][1], angle)
        U_loc_dag = U_loc.conj().T
        return tuple(U_loc_dag @ qk @ U_loc for qk in q0[slot])

    alphas = (0.0, 0.5 * math.pi)
    betas = (0.25 * math.pi, -0.25 * math.pi)
    rng = np.random.default_rng(20261204)

    max_loc_err = 0.0
    max_sig_err = 0.0
    max_cross2_err = 0.0
    max_cov4_err = 0.0
    max_corr1_err = 0.0
    max_corr2_err = 0.0
    max_t_comm_err = 0.0

    e1_table: Dict[Tuple[int, int, int, int], float] = {}
    e2_table: Dict[Tuple[int, int, int, int], float] = {}
    for x1, y1, x2, y2 in itertools.product((0, 1), repeat=4):
        a1, b1, a2, b2 = alphas[x1], betas[y1], alphas[x2], betas[y2]
        q_glob = _evolve_global(a1, b1, a2, b2)
        angles = (a1, b1, a2, b2)
        for slot in range(4):
            q_loc = _evolve_local(slot, angles[slot])
            for k in range(3):
                max_loc_err = max(max_loc_err, float(np.linalg.norm(q_glob[slot][k] - q_loc[k])))
                exp_1 = abs(float(np.real(np.vdot(psi_ref, q_glob[slot][k] @ psi_ref))))
                max_sig_err = max(max_sig_err, exp_1)

        qz = [q_glob[slot][2] for slot in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                max_t_comm_err = max(max_t_comm_err, float(np.linalg.norm(qz[i] @ qz[j] - qz[j] @ qz[i])))

        for i in (0, 1):
            for j in (2, 3):
                c_ij = abs(float(np.real(np.vdot(psi_ref, (qz[i] @ qz[j]) @ psi_ref))))
                max_cross2_err = max(max_cross2_err, c_ij)

        e1 = float(np.real(np.vdot(psi_ref, (qz[0] @ qz[1]) @ psi_ref)))
        e2 = float(np.real(np.vdot(psi_ref, (qz[2] @ qz[3]) @ psi_ref)))
        e12 = float(np.real(np.vdot(psi_ref, (qz[0] @ qz[1] @ qz[2] @ qz[3]) @ psi_ref)))
        max_corr1_err = max(max_corr1_err, abs(e1 - (-math.cos(a1 - b1))))
        max_corr2_err = max(max_corr2_err, abs(e2 - (-math.cos(a2 - b2))))
        max_cov4_err = max(max_cov4_err, abs(e12 - e1 * e2))
        e1_table[(x1, y1, x2, y2)] = e1
        e2_table[(x1, y1, x2, y2)] = e2

    for a1, b1, a2, b2 in rng.uniform(-math.pi, math.pi, size=(8, 4)):
        q_glob = _evolve_global(float(a1), float(b1), float(a2), float(b2))
        for slot, ang in enumerate((float(a1), float(b1), float(a2), float(b2))):
            q_loc = _evolve_local(slot, ang)
            max_loc_err = max(max_loc_err, float(np.linalg.norm(q_glob[slot][2] - q_loc[2])))
            max_sig_err = max(max_sig_err, abs(float(np.real(np.vdot(psi_ref, q_glob[slot][2] @ psi_ref)))))
        qz = [q_glob[slot][2] for slot in range(4)]
        for i in (0, 1):
            for j in (2, 3):
                max_cross2_err = max(max_cross2_err, abs(float(np.real(np.vdot(psi_ref, (qz[i] @ qz[j]) @ psi_ref)))))
        e1 = float(np.real(np.vdot(psi_ref, (qz[0] @ qz[1]) @ psi_ref)))
        e2 = float(np.real(np.vdot(psi_ref, (qz[2] @ qz[3]) @ psi_ref)))
        e12 = float(np.real(np.vdot(psi_ref, (qz[0] @ qz[1] @ qz[2] @ qz[3]) @ psi_ref)))
        max_cov4_err = max(max_cov4_err, abs(e12 - e1 * e2))

    s1_vals = [
        abs(
            e1_table[(0, 0, x2, y2)]
            + e1_table[(0, 1, x2, y2)]
            + e1_table[(1, 0, x2, y2)]
            - e1_table[(1, 1, x2, y2)]
        )
        for x2, y2 in itertools.product((0, 1), repeat=2)
    ]
    s2_vals = [
        abs(
            e2_table[(x1, y1, 0, 0)]
            + e2_table[(x1, y1, 0, 1)]
            + e2_table[(x1, y1, 1, 0)]
            - e2_table[(x1, y1, 1, 1)]
        )
        for x1, y1 in itertools.product((0, 1), repeat=2)
    ]

    tsir = 2.0 * math.sqrt(2.0)
    max_s1_err = max(abs(v - tsir) for v in s1_vals)
    max_s2_err = max(abs(v - tsir) for v in s2_vals)
    max_sum_err = max(abs((v1 + v2) - 2.0 * tsir) for v1 in s1_vals for v2 in s2_vals)
    crosstalk_s1 = max(s1_vals) - min(s1_vals)
    crosstalk_s2 = max(s2_vals) - min(s2_vals)

    assert max_loc_err < 1e-14
    assert max_sig_err < 1e-14
    assert max_cross2_err < 1e-14
    assert max_cov4_err < 1e-14
    assert max_corr1_err < 1e-14
    assert max_corr2_err < 1e-14
    assert max_t_comm_err < 1e-14
    assert max_s1_err < 1e-14
    assert max_s2_err < 1e-14
    assert max_sum_err < 1e-14

    return {
        "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "comm_err_16d": comm_err_16,
        "singlet1_spin_err": sing1_err,
        "singlet2_spin_err": sing2_err,
        "max_descriptor_locality_err": max_loc_err,
        "max_1body_signaling_err": max_sig_err,
        "max_cross_pair_2body_err": max_cross2_err,
        "max_connected_4body_cov_err": max_cov4_err,
        "max_t_commutator_err": max_t_comm_err,
        "S1_abs": s1_vals[0],
        "S2_abs": s2_vals[0],
        "S1_plus_S2_abs": s1_vals[0] + s2_vals[0],
        "max_S1_tsirelson_err": max_s1_err,
        "max_S2_tsirelson_err": max_s2_err,
        "max_sum_tsirelson_err": max_sum_err,
        "spectator_crosstalk_S1": crosstalk_s1,
        "spectator_crosstalk_S2": crosstalk_s2,
    }


def run_r24b_lean4_and_tkel2_multipair(verify_lean_kernel: bool = True) -> Dict[str, Any]:
    """Run consolidated Round 24 Probe B (Lean 4 Section 9 + T_Kel(2) 2-pair BKSF + 4-qubit DH)."""
    t0 = time.perf_counter()
    lean_res = _run_r24b_lean4_section9_audit(verify_lean_kernel=verify_lean_kernel)
    t_py0 = time.perf_counter()
    z2_res = _run_r24b_zsqrt2_and_256_lhv()
    tk_res = _run_r24b_tkel2_multipair_bksf()
    dh_res = _run_r24b_4qubit_dh_chsh()
    t_end = time.perf_counter()
    return {
        "lean4_section9_audit": lean_res,
        "zsqrt2_256_lhv_crosscheck": z2_res,
        "tkel2_multipair_bksf": tk_res,
        "dh_4qubit_simultaneous_chsh": dh_res,
        "python_elapsed_s": round(t_end - t_py0, 4),
        "lean4_compile_s": round(float(lean_res["compile_seconds"]), 4),
        "lean4_wall_s": round(float(lean_res["wall_seconds"]), 4),
        "elapsed_s": round(t_end - t0, 4),
    }


# =============================================================================
# SECTION 3: R24C — EMISSION KL, UNITARY FLIGHT, FACTORIZED I_U & FINITE-T
#                   SIGNALING (NG-IV.66)
# =============================================================================


def _legendre_diff_matrix(u: np.ndarray) -> np.ndarray:
    diff = u[:, None] - u[None, :]
    np.fill_diagonal(diff, 1.0)
    bw = 1.0 / np.prod(diff, axis=1)
    D = (bw[None, :] / bw[:, None]) / diff
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(D, -np.sum(D, axis=1))
    return D


def _exact_emission_density(u: np.ndarray, ph: np.ndarray, t: float, d_mod: float) -> np.ndarray:
    U, PH = np.meshgrid(u, ph, indexing="ij")
    S = np.sqrt(1.0 - U**2)
    e1 = math.exp(-2.0 * d_mod * t)
    e2 = math.exp(-6.0 * d_mod * t)
    return (1.0 / (4.0 * np.pi)) * (
        1.0 + e1 * (0.55 * U + 0.40 * S * np.cos(PH)) + e2 * 0.35 * (1.5 * U**2 - 0.5)
    )


def _solve_s2_fokker_planck(
    n_theta: int,
    n_phi: int,
    dt: float,
    t_end: float,
    d_mod: float,
    snapshot_times: List[float],
) -> Dict[str, Any]:
    u, w = leggauss(n_theta)
    dph = 2.0 * np.pi / n_phi
    ph = dph * np.arange(n_phi)
    W2D = w[:, None] * dph * np.ones((1, n_phi))

    D = _legendre_diff_matrix(u)
    S_even = -D.T @ np.diag(w * (1.0 - u**2)) @ D
    S_even = 0.5 * (S_even + S_even.T)
    S_even -= np.diag(np.sum(S_even, axis=1))

    s = np.sqrt(1.0 - u**2)
    S_odd_g = -D.T @ np.diag(w * (1.0 - u**2) ** 2) @ D - np.diag(2.0 * w * (1.0 - u**2))
    S_odd_g = 0.5 * (S_odd_g + S_odd_g.T)
    S_odd = np.diag(1.0 / s) @ S_odd_g @ np.diag(1.0 / s)
    S_odd = 0.5 * (S_odd + S_odd.T)

    n_steps = int(round(t_end / dt))
    dt_exact = t_end / n_steps
    n_modes = n_phi // 2 + 1
    Wmat = np.diag(w)

    step_mats = np.empty((n_modes, n_theta, n_theta), dtype=np.float64)
    for m in range(n_modes):
        km_sq = (4.0 / dph**2) * (math.sin(0.5 * m * dph) ** 2)
        if m % 2 == 0:
            Sm = S_even - np.diag(w * km_sq / (1.0 - u**2))
        else:
            Sm = S_odd - np.diag(w * (km_sq - 1.0) / (1.0 - u**2))
        A = Wmat - 0.5 * dt_exact * d_mod * Sm
        B = Wmat + 0.5 * dt_exact * d_mod * Sm
        step_mats[m] = cho_solve(cho_factor(A), B)

    rho = _exact_emission_density(u, ph, 0.0, d_mod)
    min_rho = float(np.min(rho))
    max_norm_err = abs(float(np.sum(W2D * rho)) - 1.0)

    kl_vals = np.empty(n_steps + 1, dtype=np.float64)
    t_vals = np.linspace(0.0, t_end, n_steps + 1)
    kl_vals[0] = float(np.sum(W2D * rho * np.log(4.0 * np.pi * rho)))

    snap_step_map = {int(round(ts / dt_exact)): ts for ts in snapshot_times}
    snapshots: Dict[float, np.ndarray] = {}
    if 0 in snap_step_map:
        snapshots[snap_step_map[0]] = rho.copy()

    rho_hat = np.fft.rfft(rho, axis=1)
    for step in range(1, n_steps + 1):
        rho_hat = np.einsum("mij,jm->im", step_mats, rho_hat)
        rho = np.fft.irfft(rho_hat, n=n_phi, axis=1)
        min_rho = min(min_rho, float(np.min(rho)))
        max_norm_err = max(max_norm_err, abs(float(np.sum(W2D * rho)) - 1.0))
        kl_vals[step] = float(np.sum(W2D * rho * np.log(4.0 * np.pi * rho)))
        if step in snap_step_map:
            snapshots[snap_step_map[step]] = rho.copy()

    kl_diffs = np.diff(kl_vals)
    kl_violations = int(np.sum(kl_diffs > 1e-15))
    max_kl_increase = float(np.max(kl_diffs))

    asymp_mask = (t_vals >= 5.0) & (t_vals <= 8.0)
    asymp_rate = float(-np.polyfit(t_vals[asymp_mask], np.log(kl_vals[asymp_mask]), 1)[0])

    rho_ex_end = _exact_emission_density(u, ph, t_end, d_mod)
    l2_err_end = float(np.sqrt(np.sum(W2D * (rho - rho_ex_end) ** 2)))
    kl_ex_end = float(np.sum(W2D * rho_ex_end * np.log(4.0 * np.pi * rho_ex_end)))
    kl_err_end = abs(float(kl_vals[-1]) - kl_ex_end)

    rho_2 = snapshots[2.0]
    rho_ex_2 = _exact_emission_density(u, ph, 2.0, d_mod)
    l2_err_t2 = float(np.sqrt(np.sum(W2D * (rho_2 - rho_ex_2) ** 2)))
    kl_ex_2 = float(np.sum(W2D * rho_ex_2 * np.log(4.0 * np.pi * rho_ex_2)))
    kl_t2 = float(np.sum(W2D * rho_2 * np.log(4.0 * np.pi * rho_2)))
    kl_err_t2 = abs(kl_t2 - kl_ex_2)

    return {
        "grid": [n_theta, n_phi],
        "dt": dt_exact,
        "n_steps": n_steps,
        "min_rho": min_rho,
        "max_norm_err": max_norm_err,
        "kl_initial": float(kl_vals[0]),
        "kl_final": float(kl_vals[-1]),
        "kl_monotonicity_violations": kl_violations,
        "max_kl_step_diff": max_kl_increase,
        "asymptotic_kl_decay_rate": asymp_rate,
        "asymptotic_rate_abs_err": abs(asymp_rate - 4.0 * d_mod),
        "l2_err_t2": l2_err_t2,
        "kl_err_t2": kl_err_t2,
        "l2_err_tend": l2_err_end,
        "kl_err_tend": kl_err_end,
        "_u": u,
        "_ph": ph,
        "_W2D": W2D,
        "_snapshots": snapshots,
    }


def _rodrigues_so3(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _su2_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    ksig = k[0] * sx + k[1] * sy + k[2] * sz
    return math.cos(0.5 * angle) * np.eye(2, dtype=np.complex128) - 1j * math.sin(0.5 * angle) * ksig


def _run_r24c_part_c1() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    d_mod = 0.5
    t_end = 8.0
    snapshot_times = [0.2, 0.5, 1.0, 2.0, 4.0, 8.0]
    grid_specs = [(24, 48, 0.05), (36, 72, 1.0 / 30.0), (48, 96, 0.025)]

    runs = []
    for nth, nph, dt in grid_specs:
        res = _solve_s2_fokker_planck(nth, nph, dt, t_end, d_mod, snapshot_times)
        assert res["min_rho"] > 0.0
        assert res["max_norm_err"] < 1e-13
        assert res["kl_monotonicity_violations"] == 0
        assert res["asymptotic_rate_abs_err"] < 1e-3
        runs.append(res)

    r01 = 36.0 / 24.0
    r12 = 48.0 / 36.0
    p_l2_t2_01 = math.log(runs[0]["l2_err_t2"] / runs[1]["l2_err_t2"]) / math.log(r01)
    p_l2_t2_12 = math.log(runs[1]["l2_err_t2"] / runs[2]["l2_err_t2"]) / math.log(r12)
    p_l2_end_01 = math.log(runs[0]["l2_err_tend"] / runs[1]["l2_err_tend"]) / math.log(r01)
    p_l2_end_12 = math.log(runs[1]["l2_err_tend"] / runs[2]["l2_err_tend"]) / math.log(r12)
    p_kl_t2_01 = math.log(runs[0]["kl_err_t2"] / runs[1]["kl_err_t2"]) / math.log(r01)
    p_kl_t2_12 = math.log(runs[1]["kl_err_t2"] / runs[2]["kl_err_t2"]) / math.log(r12)
    assert min(p_l2_t2_01, p_l2_t2_12, p_l2_end_01, p_l2_end_12, p_kl_t2_01, p_kl_t2_12) >= 2.0

    rng = np.random.default_rng(20260424)
    u_fine = runs[2]["_u"]
    ph_fine = runs[2]["_ph"]
    W2D_fine = runs[2]["_W2D"]
    U_grid, PH_grid = np.meshgrid(u_fine, ph_fine, indexing="ij")
    S_grid = np.sqrt(1.0 - U_grid**2)
    n_vec = np.stack([S_grid * np.cos(PH_grid), S_grid * np.sin(PH_grid), U_grid], axis=-1)
    rho_haar = np.full(U_grid.shape, 1.0 / (4.0 * np.pi), dtype=np.float64)

    max_ortho_err = 0.0
    max_det_err = 0.0
    max_unitary_err = 0.0
    max_liouville_pointwise_err = 0.0
    max_liouville_norm_err = 0.0
    max_liouville_kl_err = 0.0
    max_norm_pres_err = 0.0
    max_symplectic_area_err = 0.0

    e_th = np.stack([U_grid * np.cos(PH_grid), U_grid * np.sin(PH_grid), -S_grid], axis=-1)
    e_ph = np.stack([-np.sin(PH_grid), np.cos(PH_grid), np.zeros_like(U_grid)], axis=-1)

    for _ in range(8):
        ax_a = rng.normal(size=3)
        ax_b = rng.normal(size=3)
        ang_a = float(rng.uniform(0.2, 2.9))
        ang_b = float(rng.uniform(0.2, 2.9))
        R_A = _rodrigues_so3(ax_a, ang_a)
        R_B = _rodrigues_so3(ax_b, ang_b)
        U_A = _su2_from_axis_angle(ax_a, ang_a)
        U_B = _su2_from_axis_angle(ax_b, ang_b)
        U_AB = np.kron(U_A, U_B)

        max_ortho_err = max(
            max_ortho_err,
            float(np.max(np.abs(R_A.T @ R_A - np.eye(3)))),
            float(np.max(np.abs(R_B.T @ R_B - np.eye(3)))),
        )
        max_det_err = max(
            max_det_err,
            abs(float(np.linalg.det(R_A)) - 1.0),
            abs(float(np.linalg.det(R_B)) - 1.0),
        )
        max_unitary_err = max(max_unitary_err, float(np.max(np.abs(U_AB.conj().T @ U_AB - np.eye(4)))))

        n_a_rot = np.einsum("ab,...b->...a", R_A, n_vec)
        n_b_rot = np.einsum("ab,...b->...a", R_B, -n_vec)
        max_norm_pres_err = max(
            max_norm_pres_err,
            float(np.max(np.abs(np.linalg.norm(n_a_rot, axis=-1) - 1.0))),
            float(np.max(np.abs(np.linalg.norm(n_b_rot, axis=-1) - 1.0))),
        )

        for R_loc in (R_A, R_B):
            re_th = np.einsum("ab,...b->...a", R_loc, e_th)
            re_ph = np.einsum("ab,...b->...a", R_loc, e_ph)
            jac_area = np.linalg.norm(np.cross(re_th, re_ph), axis=-1)
            max_symplectic_area_err = max(max_symplectic_area_err, float(np.max(np.abs(jac_area - 1.0))))
            rho_pushed = rho_haar / jac_area
            max_liouville_pointwise_err = max(
                max_liouville_pointwise_err, float(np.max(np.abs(rho_pushed - rho_haar)))
            )
            max_liouville_norm_err = max(
                max_liouville_norm_err, abs(float(np.sum(W2D_fine * rho_pushed)) - 1.0)
            )
            kl_pushed = float(np.sum(W2D_fine * rho_pushed * np.log(4.0 * np.pi * rho_pushed)))
            max_liouville_kl_err = max(max_liouville_kl_err, abs(kl_pushed))

    assert max_ortho_err < 1e-15
    assert max_det_err < 1e-15
    assert max_unitary_err < 1e-15
    assert max_norm_pres_err < 1e-15
    assert max_symplectic_area_err < 1e-15
    assert max_liouville_pointwise_err < 1e-15
    assert max_liouville_norm_err < 1e-15
    assert max_liouville_kl_err < 1e-15

    grid_summaries = [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs]
    c1_summary = {
        "model_role": "NATIVE_PDE_AND_LIOUVILLE_VERIFICATION",
        "D_mod": d_mod,
        "exact_asymptotic_kl_rate": 4.0 * d_mod,
        "grids": grid_summaries,
        "convergence_orders": {
            "p_l2_t2_24_to_36": p_l2_t2_01,
            "p_l2_t2_36_to_48": p_l2_t2_12,
            "p_l2_tend_24_to_36": p_l2_end_01,
            "p_l2_tend_36_to_48": p_l2_end_12,
            "p_kl_t2_24_to_36": p_kl_t2_01,
            "p_kl_t2_36_to_48": p_kl_t2_12,
            "all_orders_ge_2": True,
            "convergence_order_verified": True,
        },
        "lossless_unitary_flight": {
            "n_random_SO3A_x_SO3B_trials": 8,
            "max_SO3_orthogonality_err": max_ortho_err,
            "max_SO3_det_err": max_det_err,
            "max_SU2_tensor_unitarity_err": max_unitary_err,
            "max_S2_unit_norm_err": max_norm_pres_err,
            "max_symplectic_area_jacobian_err": max_symplectic_area_err,
            "max_liouville_pointwise_err": max_liouville_pointwise_err,
            "max_liouville_norm_err": max_liouville_norm_err,
            "max_liouville_kl_err": max_liouville_kl_err,
        },
    }
    return c1_summary, runs[2]


def _run_r24c_sympy_proofs() -> Dict[str, Any]:
    th, psi, dth = sp.symbols("theta psi dth", real=True, positive=True)
    alpha = sp.symbols("alpha", real=True, nonnegative=True)
    s = sp.symbols("s", real=True, positive=True)

    # 1. W(u) = 1
    th_int_0 = sp.integrate(sp.sin(th), (th, 0, sp.pi))
    I_diff_0 = sp.simplify(th_int_0 / (2 * sp.pi) * sp.integrate(1, (psi, 0, dth)))
    I_same_0 = sp.simplify(th_int_0 / (2 * sp.pi) * sp.integrate(1, (psi, 0, sp.pi - dth)))
    Z_0 = sp.simplify(I_same_0 + I_diff_0)
    E_0 = sp.simplify((I_diff_0 - I_same_0) / Z_0)
    res_Z0 = sp.simplify(Z_0 - 1)
    res_E0 = sp.simplify(E_0 - (-1 + 2 * dth / sp.pi))
    S_chsh_0 = sp.simplify(sp.Abs(3 * E_0.subs(dth, sp.pi / 4) - E_0.subs(dth, 3 * sp.pi / 4)))
    res_S0 = sp.simplify(S_chsh_0 - 2)
    assert res_Z0 == 0 and res_E0 == 0 and res_S0 == 0

    # 2. W(u) = |u|
    th_int_1 = sp.integrate(sp.sin(th) ** 3, (th, 0, sp.pi))
    I_diff_1 = sp.simplify(
        th_int_1 / (2 * sp.pi) * sp.integrate(sp.sin(psi) * sp.sin(dth - psi), (psi, 0, dth))
    )
    I_same_1 = sp.simplify(
        th_int_1 / (2 * sp.pi) * sp.integrate(sp.sin(psi) * sp.sin(psi + dth), (psi, 0, sp.pi - dth))
    )
    Z_1 = sp.simplify(I_same_1 + I_diff_1)
    N_1 = sp.simplify(I_diff_1 - I_same_1)
    E_1 = sp.simplify(N_1 / Z_1)

    Z_1_target = (2 * sp.sin(dth) + (sp.pi - 2 * dth) * sp.cos(dth)) / (3 * sp.pi)
    N_1_target = -sp.cos(dth) / 3
    E_1_target = -sp.pi * sp.cos(dth) / (2 * sp.sin(dth) + (sp.pi - 2 * dth) * sp.cos(dth))

    res_Z1 = sp.simplify(Z_1 - Z_1_target)
    res_N1 = sp.simplify(N_1 - N_1_target)
    res_E1 = sp.simplify(E_1 - E_1_target)
    res_Z1_0 = sp.simplify(Z_1.subs(dth, 0) - sp.Rational(1, 3))
    E_1_pi4 = sp.simplify(E_1.subs(dth, sp.pi / 4))
    res_E1_pi4 = sp.simplify(E_1_pi4 - (-2 * sp.pi / (4 + sp.pi)))
    assert res_Z1 == 0 and res_N1 == 0 and res_E1 == 0 and res_Z1_0 == 0 and res_E1_pi4 == 0

    f_E1 = sp.lambdify(dth, E_1, "numpy")
    dth_dense = np.linspace(0.0, np.pi, 1001)
    max_dev_E1 = float(np.max(np.abs(f_E1(dth_dense) + np.cos(dth_dense))))
    x_gl, w_gl = leggauss(128)
    dth_gl = 0.5 * np.pi * (x_gl + 1.0)
    w_dth = 0.5 * np.pi * w_gl
    a1_E1 = float((2.0 / np.pi) * np.sum(w_dth * f_E1(dth_gl) * np.cos(dth_gl)))
    a3_E1 = float((2.0 / np.pi) * np.sum(w_dth * f_E1(dth_gl) * np.cos(3.0 * dth_gl)))
    S_chsh_E1 = float(abs(3.0 * f_E1(np.pi / 4.0) - f_E1(3.0 * np.pi / 4.0)))
    assert max_dev_E1 > 0.03 and abs(a3_E1) > 1e-2

    # 3. Small-angle wedge scaling theorem
    th_int_alpha = sp.sqrt(sp.pi) * sp.gamma(alpha + 1) / sp.gamma(alpha + sp.Rational(3, 2))
    beta_int_alpha = sp.simplify(sp.integrate(s**alpha * (1 - s) ** alpha, (s, 0, 1)))
    u_sym = sp.symbols("u_sym", real=True, positive=True)
    Z0_alpha = sp.simplify(sp.integrate(u_sym ** (2 * alpha), (u_sym, 0, 1)))
    res_Z0_alpha = sp.simplify(Z0_alpha - 1 / (2 * alpha + 1))
    assert res_Z0_alpha == 0

    I_diff_lead_coeff = sp.simplify(th_int_alpha / (2 * sp.pi) * beta_int_alpha)
    C_alpha = sp.simplify(2 * I_diff_lead_coeff / Z0_alpha)
    alpha_sol = sp.solve(sp.Eq(2 * alpha + 1, 2), alpha)
    assert alpha_sol == [sp.Rational(1, 2)]

    C_0 = sp.simplify(C_alpha.subs(alpha, 0))
    C_half = sp.simplify(C_alpha.subs(alpha, sp.Rational(1, 2)))
    C_1 = sp.simplify(C_alpha.subs(alpha, 1))
    res_C0 = sp.simplify(C_0 - 2 / sp.pi)
    res_Chalf = sp.simplify(C_half - sp.pi / 8)
    res_C1 = sp.simplify(C_1 - 2 / (3 * sp.pi))
    series_E1 = sp.series(1 + E_1, dth, 0, 4).removeO()
    res_series_E1 = sp.simplify(series_E1 - C_1 * dth**3)
    assert res_C0 == 0 and res_Chalf == 0 and res_C1 == 0 and res_series_E1 == 0

    # 4. Funk-Hecke constant-Z(dth) no-go
    w0, w2 = sp.symbols("w0 w2", real=True)
    u_fh, phi_sym = sp.symbols("u_fh phi_sym", real=True)
    bn_s = sp.sqrt(1 - u_fh**2) * sp.cos(phi_sym) * sp.sin(dth) + u_fh * sp.cos(dth)
    P2 = lambda x_v: sp.Rational(1, 2) * (3 * x_v**2 - 1)
    W_a = w0 + w2 * P2(u_fh)
    W_b = w0 + w2 * P2(bn_s)
    phi_avg = sp.expand(sp.integrate(sp.expand(W_a * W_b), (phi_sym, 0, 2 * sp.pi)) / (2 * sp.pi))
    Z_fh_int = sp.simplify(sp.integrate(phi_avg, (u_fh, -1, 1)) / 2)
    Z_fh_target = w0**2 + (w2**2 / 5) * P2(sp.cos(dth))
    res_fh = sp.simplify(Z_fh_int - Z_fh_target)
    var_W = sp.simplify(sp.integrate((w2 * P2(u_fh)) ** 2, (u_fh, -1, 1)) / 2)
    res_fh_var = sp.simplify((Z_fh_target.subs(dth, 0) - w0**2) - var_W)
    res_fh_swing = sp.simplify(
        (Z_fh_target.subs(dth, 0) - Z_fh_target.subs(dth, sp.pi / 2)) - sp.Rational(3, 10) * w2**2
    )
    assert res_fh == 0 and res_fh_var == 0 and res_fh_swing == 0

    return {
        "W_const_1": {
            "Z_closed_form": str(Z_0),
            "E_closed_form": str(E_0),
            "S_CHSH_exact": float(S_chsh_0),
            "sympy_residuals": [int(res_Z0), int(res_E0), int(res_S0)],
        },
        "W_abs_u": {
            "Z_closed_form": str(Z_1),
            "N_closed_form": str(N_1),
            "E_closed_form": str(E_1),
            "Z_at_0": str(sp.simplify(Z_1.subs(dth, 0))),
            "E_at_pi_over_4": str(E_1_pi4),
            "S_CHSH": S_chsh_E1,
            "max_abs_E_plus_cos": max_dev_E1,
            "fourier_a1": a1_E1,
            "fourier_a3": a3_E1,
            "sympy_residuals": [int(res_Z1), int(res_N1), int(res_E1), int(res_Z1_0), int(res_E1_pi4)],
        },
        "small_angle_wedge_scaling_theorem": {
            "scaling_law": "1 + E(dth) ~ C_alpha * dth^(2*alpha + 1)",
            "C_alpha_closed_form": str(C_alpha),
            "unique_quadratic_exponent_alpha": str(alpha_sol[0]),
            "C_0_exact": str(C_0),
            "C_half_exact": str(C_half),
            "C_half_minus_half": float(sp.N(C_half - sp.Rational(1, 2))),
            "C_1_exact": str(C_1),
            "sympy_residuals": [int(res_Z0_alpha), int(res_C0), int(res_Chalf), int(res_C1), int(res_series_E1)],
        },
        "funk_hecke_constant_Z_nogo": {
            "Z_legendre_expansion": "Z(dth) = sum_{l even} (w_l^2 / (2l+1)) P_l(cos dth)",
            "Z_0_minus_Z_avg_equals_Var_W": True,
            "Z_0_minus_Z_pi_over_2_quadrupole": "3/10 * w_2^2 > 0",
            "sympy_residuals": [int(res_fh), int(res_fh_var), int(res_fh_swing)],
        },
    }


def _build_factorized_quadrature_tables(dth_interior: np.ndarray, n_gl: int = 64) -> Dict[str, np.ndarray]:
    xg, wg = leggauss(n_gl)
    th_nodes = 0.25 * np.pi * (xg + 1.0)
    th_weights = 0.25 * np.pi * wg * np.sin(th_nodes)
    sin_th = np.sin(th_nodes)

    xi = 0.5 * (xg + 1.0)
    dxi = 0.5 * wg
    x_unit = np.sin(0.5 * np.pi * xi) ** 2
    dx_unit = 0.5 * np.pi * np.sin(np.pi * xi) * dxi

    W_base = (1.0 / np.pi) * (th_weights[:, None] * dx_unit[None, :])
    dth = dth_interior[:, None, None]
    s_th = sin_th[None, :, None]
    x_u = x_unit[None, None, :]

    psi_diff = dth * x_u
    u1_diff = s_th * np.sin(psi_diff)
    u2_diff = s_th * np.sin(dth - psi_diff)

    psi_same = (np.pi - dth) * x_u
    u1_same = s_th * np.sin(psi_same)
    u2_same = s_th * np.sin(psi_same + dth)

    return {
        "dth": dth_interior,
        "W_base": W_base,
        "u1_diff": u1_diff,
        "u2_diff": u2_diff,
        "u1_same": u1_same,
        "u2_same": u2_same,
    }


def _eval_weight_poly(u: np.ndarray, coeffs: np.ndarray, sqrt_prefactor: bool) -> np.ndarray:
    p = np.zeros_like(u, dtype=np.float64)
    up = np.ones_like(u, dtype=np.float64)
    for ck in coeffs:
        up = up * u
        p += ck * up
    if sqrt_prefactor:
        return np.sqrt(np.maximum(u, 0.0)) * np.exp(p)
    return np.exp(p)


def _eval_E_and_grad_poly_weight(
    coeffs: np.ndarray,
    tables: Dict[str, np.ndarray],
    sqrt_prefactor: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    dth = tables["dth"]
    W_base = tables["W_base"]
    u1d, u2d = tables["u1_diff"], tables["u2_diff"]
    u1s, u2s = tables["u1_same"], tables["u2_same"]
    K = len(coeffs)

    p_diff = np.zeros_like(u1d)
    p_same = np.zeros_like(u1s)
    p1d_pow = np.ones_like(u1d)
    p2d_pow = np.ones_like(u2d)
    p1s_pow = np.ones_like(u1s)
    p2s_pow = np.ones_like(u2s)
    sum_pow_diff = []
    sum_pow_same = []
    for k in range(K):
        p1d_pow = p1d_pow * u1d
        p2d_pow = p2d_pow * u2d
        p1s_pow = p1s_pow * u1s
        p2s_pow = p2s_pow * u2s
        sd = p1d_pow + p2d_pow
        ss = p1s_pow + p2s_pow
        sum_pow_diff.append(sd)
        sum_pow_same.append(ss)
        p_diff += coeffs[k] * sd
        p_same += coeffs[k] * ss

    shift = np.maximum(np.max(p_diff, axis=(1, 2)), np.max(p_same, axis=(1, 2)))
    shift_3d = shift[:, None, None]

    pref_d = np.sqrt(u1d * u2d) if sqrt_prefactor else 1.0
    pref_s = np.sqrt(u1s * u2s) if sqrt_prefactor else 1.0

    K_diff = pref_d * np.exp(p_diff - shift_3d) * W_base[None, :, :]
    K_same = pref_s * np.exp(p_same - shift_3d) * W_base[None, :, :]

    I_diff = dth * np.sum(K_diff, axis=(1, 2))
    I_same = (np.pi - dth) * np.sum(K_same, axis=(1, 2))
    Z = I_same + I_diff
    E = (I_diff - I_same) / Z

    dE = np.empty((len(dth), K), dtype=np.float64)
    inv_Z2 = 2.0 / (Z * Z)
    for k in range(K):
        dId = dth * np.sum(K_diff * sum_pow_diff[k], axis=(1, 2))
        dIs = (np.pi - dth) * np.sum(K_same * sum_pow_same[k], axis=(1, 2))
        dE[:, k] = inv_Z2 * (I_same * dId - I_diff * dIs)

    return E, dE


def _precompute_poly_weight_basis(
    tables: Dict[str, np.ndarray], degree: int, sqrt_prefactor: bool
) -> Dict[str, np.ndarray]:
    """Precompute flat (K, M, Q) power sums and base weights for exact vectorized SLSQP."""
    dth = tables["dth"]
    W_base = tables["W_base"]
    u1d, u2d = tables["u1_diff"], tables["u2_diff"]
    u1s, u2s = tables["u1_same"], tables["u2_same"]
    M, n1, n2 = u1d.shape
    Q = n1 * n2

    u1d_f = u1d.reshape(M, Q)
    u2d_f = u2d.reshape(M, Q)
    u1s_f = u1s.reshape(M, Q)
    u2s_f = u2s.reshape(M, Q)
    wb_f = W_base.reshape(1, Q)

    if sqrt_prefactor:
        base_d = np.sqrt(u1d_f * u2d_f) * wb_f
        base_s = np.sqrt(u1s_f * u2s_f) * wb_f
    else:
        base_d = np.broadcast_to(wb_f, (M, Q)).copy()
        base_s = np.broadcast_to(wb_f, (M, Q)).copy()

    pow_diff = np.empty((degree, M, Q), dtype=np.float64)
    pow_same = np.empty((degree, M, Q), dtype=np.float64)
    p1d = np.ones_like(u1d_f)
    p2d = np.ones_like(u2d_f)
    p1s = np.ones_like(u1s_f)
    p2s = np.ones_like(u2s_f)
    for k in range(degree):
        p1d = p1d * u1d_f
        p2d = p2d * u2d_f
        p1s = p1s * u1s_f
        p2s = p2s * u2s_f
        pow_diff[k] = p1d + p2d
        pow_same[k] = p1s + p2s

    return {
        "dth": dth,
        "pi_minus_dth": np.pi - dth,
        "base_d": base_d,
        "base_s": base_s,
        "pow_diff": pow_diff,
        "pow_same": pow_same,
    }


def _eval_E_and_grad_from_basis(
    coeffs: np.ndarray, basis: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact E_W(dth) and gradient dE/dc_k using precomputed power basis."""
    dth = basis["dth"]
    pi_minus_dth = basis["pi_minus_dth"]
    pow_diff = basis["pow_diff"]
    pow_same = basis["pow_same"]

    p_diff = np.tensordot(coeffs, pow_diff, axes=([0], [0]))
    p_same = np.tensordot(coeffs, pow_same, axes=([0], [0]))
    shift = np.maximum(np.max(p_diff, axis=1), np.max(p_same, axis=1))[:, None]

    K_diff = basis["base_d"] * np.exp(p_diff - shift)
    K_same = basis["base_s"] * np.exp(p_same - shift)

    I_diff = dth * np.sum(K_diff, axis=1)
    I_same = pi_minus_dth * np.sum(K_same, axis=1)
    Z = I_same + I_diff
    E = (I_diff - I_same) / Z

    dId = np.einsum("mq,kmq->mk", K_diff, pow_diff) * dth[:, None]
    dIs = np.einsum("mq,kmq->mk", K_same, pow_same) * pi_minus_dth[:, None]
    dE = (2.0 / (Z * Z))[:, None] * (I_same[:, None] * dId - I_diff[:, None] * dIs)
    return E, dE


def _optimize_minimax_factorized_weight(
    tables_opt: Dict[str, np.ndarray],
    tables_eval64: Dict[str, np.ndarray],
    sqrt_prefactor: bool,
    n_starts: int = 5,
    degree: int = 7,
) -> Dict[str, Any]:
    dth = tables_opt["dth"]
    target_neg_cos = -np.cos(dth)
    M = len(dth)
    K = degree
    basis_opt = _precompute_poly_weight_basis(tables_opt, K, sqrt_prefactor)
    basis_eval64 = _precompute_poly_weight_basis(tables_eval64, K, sqrt_prefactor)
    cache: Dict[str, Any] = {"x": None, "E": None, "dE": None}

    def _get_E_dE(c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if cache["x"] is None or not np.array_equal(cache["x"], c):
            E_val, dE_val = _eval_E_and_grad_from_basis(c, basis_opt)
            cache["x"] = c.copy()
            cache["E"] = E_val
            cache["dE"] = dE_val
        return cache["E"], cache["dE"]

    def obj(x: np.ndarray) -> float:
        return float(x[-1])

    def obj_jac(x: np.ndarray) -> np.ndarray:
        g = np.zeros_like(x)
        g[-1] = 1.0
        return g

    def ineq_fun(x: np.ndarray) -> np.ndarray:
        E_val, _ = _get_E_dE(x[:K])
        diff = E_val - target_neg_cos
        t_var = x[-1]
        return np.concatenate([t_var - diff, t_var + diff])

    def ineq_jac(x: np.ndarray) -> np.ndarray:
        _, dE_val = _get_E_dE(x[:K])
        J = np.empty((2 * M, K + 1), dtype=np.float64)
        J[:M, :K] = -dE_val
        J[:M, K] = 1.0
        J[M:, :K] = dE_val
        J[M:, K] = 1.0
        return J

    rng = np.random.default_rng(2402 if sqrt_prefactor else 2403)
    bounds = [(-12.0, 12.0)] * K + [(0.0, 2.0)]
    best_floor = float("inf")
    best_coeffs = np.zeros(K)
    start_floors: List[float] = []

    init_list = [
        np.zeros(K),
        np.array([-1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([-0.1, -0.3, 0.2, 0.1, -0.1, -0.1, 0.1]),
    ]
    while len(init_list) < n_starts:
        init_list.append(rng.normal(scale=0.8, size=K))

    for c0 in init_list:
        E0, _ = _eval_E_and_grad_from_basis(c0, basis_opt)
        t0_val = float(np.max(np.abs(E0 - target_neg_cos))) + 1e-3
        x0 = np.concatenate([c0, [t0_val]])
        res = minimize(
            obj,
            x0,
            jac=obj_jac,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "ineq", "fun": ineq_fun, "jac": ineq_jac},
            options={"maxiter": 120, "ftol": 1e-10},
        )
        E_64, _ = _eval_E_and_grad_from_basis(res.x[:K], basis_eval64)
        max_err = float(np.max(np.abs(E_64 - target_neg_cos)))
        start_floors.append(max_err)
        if max_err < best_floor:
            best_floor = max_err
            best_coeffs = res.x[:K].copy()

    return {
        "ansatz": (
            "W(u) = sqrt(u) * exp(sum_{k=1}^7 c_k u^k)"
            if sqrt_prefactor
            else "W(u) = exp(sum_{k=1}^7 c_k u^k)"
        ),
        "n_starts": n_starts,
        "best_minimax_err_49grid_64GL": best_floor,
        "all_start_errs": [float(v) for v in start_floors],
        "best_coeffs_c1_to_c7": [float(v) for v in best_coeffs],
    }


def _mutual_info_and_efficiency_factorized(coeffs: np.ndarray, sqrt_prefactor: bool) -> Dict[str, Any]:
    xg64, wg64 = leggauss(64)
    u_01 = 0.5 * (xg64 + 1.0)
    w_01 = 0.5 * wg64
    u_dense = np.linspace(0.0, 1.0, 4001)
    W_max = float(np.max(_eval_weight_poly(u_dense, coeffs, sqrt_prefactor)))

    w_u01 = _eval_weight_poly(u_01, coeffs, sqrt_prefactor) / W_max
    eta_single = float(np.sum(w_01 * w_u01))
    Z_0 = float(np.sum(w_01 * (w_u01**2)))

    th_n = 0.25 * np.pi * (xg64 + 1.0)
    w_th = 0.25 * np.pi * wg64 * np.sin(th_n)
    xg32, wg32 = leggauss(32)
    xi = 0.5 * (xg32 + 1.0)
    dxi = 0.5 * wg32
    x_u = np.sin(0.5 * np.pi * xi) ** 2
    dx_u = 0.5 * np.pi * np.sin(np.pi * xi) * dxi
    phis = np.concatenate([k * 0.25 * np.pi + 0.25 * np.pi * x_u for k in range(8)])
    w_phis = np.concatenate([0.25 * np.pi * dx_u for k in range(8)])

    S = np.sin(th_n)[:, None]
    W2 = 2.0 * w_th[:, None] * w_phis[None, :] / (4.0 * np.pi)

    pairs = [
        (0.0, 0.25 * np.pi),
        (0.0, -0.25 * np.pi),
        (0.5 * np.pi, 0.25 * np.pi),
        (0.5 * np.pi, -0.25 * np.pi),
    ]
    rhos = []
    Z_pairs = []
    for ax, by in pairs:
        wa = _eval_weight_poly(S * np.abs(np.cos(phis[None, :] - ax)), coeffs, sqrt_prefactor) / W_max
        wb = _eval_weight_poly(S * np.abs(np.cos(phis[None, :] - by)), coeffs, sqrt_prefactor) / W_max
        raw = wa * wb
        z_xy = float(np.sum(W2 * raw))
        Z_pairs.append(z_xy)
        rhos.append(raw / z_xy)

    wa0 = _eval_weight_poly(S * np.abs(np.cos(phis[None, :])), coeffs, sqrt_prefactor) / W_max
    wb90 = _eval_weight_poly(S * np.abs(np.sin(phis[None, :])), coeffs, sqrt_prefactor) / W_max
    Z_pi2 = float(np.sum(W2 * wa0 * wb90))

    rho_bar = 0.25 * sum(rhos)
    mi_bits = 0.0
    m_l1 = 0.0
    for r in rhos:
        mk = r > 0.0
        mi_bits += 0.25 * float(np.sum(W2[mk] * r[mk] * np.log2(r[mk] / rho_bar[mk])))
        m_l1 += 0.25 * float(np.sum(W2 * np.abs(r - rho_bar)))

    eta_gm = 2.0 * (math.sqrt(2.0) - 1.0)
    return {
        "I_n_ab_bits": mi_bits,
        "M_L1_avg_distance": m_l1,
        "NG_IV_59_factorized_floor_bits": 0.08017,
        "Hall_2010_universal_floor_bits": 0.04627385,
        "exceeds_NG_IV_59_factorized_floor": bool(mi_bits >= 0.08017),
        "eta_single_wing": eta_single,
        "garg_mermin_ceiling": eta_gm,
        "below_garg_mermin_ceiling": bool(eta_single < eta_gm),
        "Z_0_over_Wmax2": Z_0,
        "Z_pi_over_4_over_Wmax2": Z_pairs[0],
        "Z_pi_over_2_over_Wmax2": Z_pi2,
        "Z_relative_modulation_0_to_pi2": (Z_0 - Z_pi2) / Z_0,
    }


def _run_r24c_part_c2() -> Tuple[Dict[str, Any], np.ndarray]:
    sympy_res = _run_r24c_sympy_proofs()
    dth_full_49 = np.linspace(0.0, np.pi, 49)
    dth_interior_23 = dth_full_49[1:24]
    tables_opt = _build_factorized_quadrature_tables(dth_interior_23, n_gl=48)
    tables_64 = _build_factorized_quadrature_tables(dth_interior_23, n_gl=64)

    W_base = tables_64["W_base"]
    I_diff_lin = dth_interior_23 * np.sum(
        tables_64["u1_diff"] * tables_64["u2_diff"] * W_base[None, :, :], axis=(1, 2)
    )
    I_same_lin = (np.pi - dth_interior_23) * np.sum(
        tables_64["u1_same"] * tables_64["u2_same"] * W_base[None, :, :], axis=(1, 2)
    )
    E_lin_quad = (I_diff_lin - I_same_lin) / (I_same_lin + I_diff_lin)
    E_lin_exact = -np.pi * np.cos(dth_interior_23) / (
        2.0 * np.sin(dth_interior_23) + (np.pi - 2.0 * dth_interior_23) * np.cos(dth_interior_23)
    )
    quad_err_W_abs_u = float(np.max(np.abs(E_lin_quad - E_lin_exact)))
    assert quad_err_W_abs_u < 1e-13

    E_sqrt_23, _ = _eval_E_and_grad_poly_weight(np.zeros(1), tables_64, sqrt_prefactor=True)
    E_sqrt_49 = np.concatenate([[-1.0], E_sqrt_23, [0.0], -E_sqrt_23[::-1], [1.0]])
    max_dev_sqrt = float(np.max(np.abs(E_sqrt_49 + np.cos(dth_full_49))))

    xg_h, wg_h = leggauss(32)
    dth_h = 0.25 * np.pi * (xg_h + 1.0)
    w_h = 0.25 * np.pi * wg_h
    tab_h = _build_factorized_quadrature_tables(dth_h, n_gl=64)
    E_sqrt_h, _ = _eval_E_and_grad_poly_weight(np.zeros(1), tab_h, sqrt_prefactor=True)
    a1_sqrt = float((4.0 / np.pi) * np.sum(w_h * E_sqrt_h * np.cos(dth_h)))
    a3_sqrt = float((4.0 / np.pi) * np.sum(w_h * E_sqrt_h * np.cos(3.0 * dth_h)))
    E_sqrt_pi4 = float(E_sqrt_49[12])
    S_chsh_sqrt = float(abs(4.0 * E_sqrt_pi4))
    info_sqrt = _mutual_info_and_efficiency_factorized(np.zeros(1), sqrt_prefactor=True)

    assert max_dev_sqrt > 0.01
    assert abs(a3_sqrt) > 1e-3
    assert info_sqrt["I_n_ab_bits"] >= 0.08017

    opt_sqrt_exp = _optimize_minimax_factorized_weight(
        tables_opt, tables_64, sqrt_prefactor=True, n_starts=5, degree=7
    )
    opt_pos_exp = _optimize_minimax_factorized_weight(
        tables_opt, tables_64, sqrt_prefactor=False, n_starts=5, degree=7
    )

    c_star = np.array(opt_sqrt_exp["best_coeffs_c1_to_c7"], dtype=np.float64)
    dth_97 = np.linspace(0.0, np.pi, 97)
    tab_97 = _build_factorized_quadrature_tables(dth_97[1:48], n_gl=64)
    E_star_97, _ = _eval_E_and_grad_poly_weight(c_star, tab_97, sqrt_prefactor=True)
    max_err_star_97 = float(np.max(np.abs(E_star_97 + np.cos(dth_97[1:48]))))
    info_star = _mutual_info_and_efficiency_factorized(c_star, sqrt_prefactor=True)

    assert opt_pos_exp["best_minimax_err_49grid_64GL"] > 1e-3
    assert max_err_star_97 < 1e-4
    assert info_star["below_garg_mermin_ceiling"] is True
    assert info_star["Z_relative_modulation_0_to_pi2"] > 0.10
    assert info_star["exceeds_NG_IV_59_factorized_floor"] is True

    c2_summary = {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.66",
        "sympy_exact_proofs": sympy_res,
        "quadrature_64pt_GL_err_vs_exact_W_abs_u": quad_err_W_abs_u,
        "W_sqrt_abs_u": {
            "max_abs_E_plus_cos_49grid": max_dev_sqrt,
            "E_at_pi_over_4": E_sqrt_pi4,
            "S_CHSH": S_chsh_sqrt,
            "fourier_a1": a1_sqrt,
            "fourier_a3": a3_sqrt,
            "information_and_efficiency": info_sqrt,
        },
        "slsqp_global_optimization_audit": {
            "n_angles_grid": 49,
            "analytic_positive_exp_poly7": opt_pos_exp,
            "nonanalytic_sqrt_cusp_exp_poly7": {
                **opt_sqrt_exp,
                "independent_97angle_max_err": max_err_star_97,
                "obstructions": info_star,
            },
        },
    }
    return c2_summary, c_star


def _w_global_iu(n_vec: np.ndarray, a_vec: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    cos_dth = float(np.clip(np.dot(a_vec, b_vec), -1.0, 1.0))
    dth = math.acos(cos_dth)
    an = np.einsum("...i,i->...", n_vec, a_vec)
    bn = np.einsum("...i,i->...", n_vec, b_vec)
    anti_corr = (an * bn) > 0.0
    w_anti = 0.5 * (1.0 + cos_dth) / (1.0 - dth / np.pi)
    w_corr = 0.5 * (1.0 - cos_dth) / (dth / np.pi)
    return np.where(anti_corr, w_anti, w_corr)


def _w_rule_i1(n_vec: np.ndarray, a_vec: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    an = np.einsum("...i,i->...", n_vec, a_vec)
    bn = np.einsum("...i,i->...", n_vec, b_vec)
    return np.abs(an) * np.abs(bn)


def _w_slsqp_star(
    n_vec: np.ndarray, a_vec: np.ndarray, b_vec: np.ndarray, c_star: np.ndarray
) -> np.ndarray:
    an = np.abs(np.einsum("...i,i->...", n_vec, a_vec))
    bn = np.abs(np.einsum("...i,i->...", n_vec, b_vec))
    return _eval_weight_poly(an, c_star, True) * _eval_weight_poly(bn, c_star, True)


def _eval_alice_marginal_and_corr(
    rho: np.ndarray,
    weight: np.ndarray,
    W2D: np.ndarray,
    n_vec: np.ndarray,
    a_vec: np.ndarray,
    b_vec: np.ndarray,
) -> Tuple[float, float, float]:
    an = np.einsum("...i,i->...", n_vec, a_vec)
    bn = np.einsum("...i,i->...", n_vec, b_vec)
    A = np.where(an >= 0.0, 1.0, -1.0)
    B = np.where(bn >= 0.0, -1.0, 1.0)
    unnorm = rho * weight
    Z = float(np.sum(W2D * unnorm))
    p_a_plus = float(np.sum(W2D * unnorm * (A > 0.0))) / Z
    corr = float(np.sum(W2D * unnorm * (A * B))) / Z
    return Z, p_a_plus, corr


def _exact_haar_global_iu_checks() -> Dict[str, Any]:
    _, wg = leggauss(64)
    dth_test = np.linspace(0.15, np.pi - 0.15, 11)
    max_norm_err = 0.0
    max_corr_err = 0.0
    max_marg_err = 0.0
    th_sum = float(np.sum(wg)) / (4.0 * np.pi)
    for dth in dth_test:
        w_anti = 0.5 * (1.0 + math.cos(dth)) / (1.0 - dth / np.pi)
        w_corr = 0.5 * (1.0 - math.cos(dth)) / (dth / np.pi)
        m_anti = th_sum * (np.pi - dth)
        m_corr = th_sum * dth
        Z = 2.0 * m_anti * w_anti + 2.0 * m_corr * w_corr
        p_a_plus = (m_anti * w_anti + m_corr * w_corr) / Z
        corr = (-2.0 * m_anti * w_anti + 2.0 * m_corr * w_corr) / Z
        max_norm_err = max(max_norm_err, abs(Z - 1.0))
        max_corr_err = max(max_corr_err, abs(corr + math.cos(dth)))
        max_marg_err = max(max_marg_err, abs(p_a_plus - 0.5))

    assert max_norm_err < 1e-15
    assert max_corr_err < 1e-15
    assert max_marg_err < 1e-15
    return {
        "max_haar_norm_err": max_norm_err,
        "max_haar_E_plus_cos_err": max_corr_err,
        "max_haar_marginal_dev_from_half": max_marg_err,
    }


def _run_r24c_quantum_operator_trace_diagnostic(
    d_mod: float, t_emit_list: List[float], a_vec: np.ndarray, b1_vec: np.ndarray, b2_vec: np.ndarray
) -> Dict[str, Any]:
    """DIAGNOSTIC_COMPARISON_MODEL: Two-sheeted quantum operator trace at finite T_emit >= 0."""
    I2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def spin_op(v: np.ndarray) -> np.ndarray:
        return v[0] * sx + v[1] * sy + v[2] * sz

    psi_minus = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    ket_00 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    rho_singlet = np.outer(psi_minus, psi_minus.conj())
    rho_00 = np.outer(ket_00, ket_00.conj())

    Ea_plus = 0.5 * (I2 + spin_op(a_vec))
    Eb1_plus = 0.5 * (I2 + spin_op(b1_vec))
    Eb1_minus = 0.5 * (I2 - spin_op(b1_vec))
    Eb2_plus = 0.5 * (I2 + spin_op(b2_vec))
    Eb2_minus = 0.5 * (I2 - spin_op(b2_vec))
    b3_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    Eb3_plus = 0.5 * (I2 + spin_op(b3_vec))
    Eb3_minus = 0.5 * (I2 - spin_op(b3_vec))

    c_mix = 0.5
    all_times = [0.0] + list(t_emit_list)
    rows = []
    max_sig = 0.0
    for t_em in all_times:
        eps_dip = math.exp(-2.0 * d_mod * t_em)
        rho_hat = (1.0 - c_mix * eps_dip) * rho_singlet + (c_mix * eps_dip) * rho_00
        eigs = np.linalg.eigvalsh(rho_hat)
        assert abs(float(np.trace(rho_hat).real) - 1.0) < 1e-15
        assert float(np.min(eigs)) >= -1e-15

        p_a_b1 = float(
            (np.trace(rho_hat @ np.kron(Ea_plus, Eb1_plus)) + np.trace(rho_hat @ np.kron(Ea_plus, Eb1_minus))).real
        )
        p_a_b2 = float(
            (np.trace(rho_hat @ np.kron(Ea_plus, Eb2_plus)) + np.trace(rho_hat @ np.kron(Ea_plus, Eb2_minus))).real
        )
        p_a_b3 = float(
            (np.trace(rho_hat @ np.kron(Ea_plus, Eb3_plus)) + np.trace(rho_hat @ np.kron(Ea_plus, Eb3_minus))).real
        )
        dp_12 = abs(p_a_b1 - p_a_b2)
        dp_13 = abs(p_a_b1 - p_a_b3)
        max_sig = max(max_sig, dp_12, dp_13)
        rows.append(
            {
                "D_mod_T_emit": d_mod * t_em,
                "T_emit": t_em,
                "eps_dip": eps_dip,
                "P_A_plus_given_b1": p_a_b1,
                "P_A_plus_given_b2": p_a_b2,
                "delta_P_sig_b1_b2": dp_12,
                "delta_P_sig_b1_b3": dp_13,
            }
        )

    corr_singlet = float(np.trace(rho_singlet @ np.kron(spin_op(a_vec), spin_op(b1_vec))).real)
    corr_err = abs(corr_singlet + float(np.dot(a_vec, b1_vec)))
    assert max_sig <= 1e-15
    assert corr_err <= 1e-15

    return {
        "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "c_mix": c_mix,
        "max_delta_P_sig_all_T_ge_0": max_sig,
        "singlet_correlation_abs_err": corr_err,
        "time_series": rows,
    }


def _run_r24c_part_c3(fine_c1_run: Dict[str, Any], c_star: np.ndarray) -> Dict[str, Any]:
    d_mod = 0.5
    t_emit_list = [0.2, 0.5, 1.0, 2.0, 4.0, 8.0]
    haar_checks = _exact_haar_global_iu_checks()

    u = fine_c1_run["_u"]
    ph = fine_c1_run["_ph"]
    W2D = fine_c1_run["_W2D"]
    snapshots = fine_c1_run["_snapshots"]

    U_grid, PH_grid = np.meshgrid(u, ph, indexing="ij")
    S_grid = np.sqrt(1.0 - U_grid**2)
    n_vec = np.stack([S_grid * np.cos(PH_grid), S_grid * np.sin(PH_grid), U_grid], axis=-1)

    a_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    b1_vec = np.array([1.0 / math.sqrt(2.0), 0.0, 1.0 / math.sqrt(2.0)], dtype=np.float64)
    b2_vec = np.array([-1.0 / math.sqrt(2.0), 0.0, 1.0 / math.sqrt(2.0)], dtype=np.float64)

    rules = {
        "global_nonfactorized_I_U": (_w_global_iu(n_vec, a_vec, b1_vec), _w_global_iu(n_vec, a_vec, b2_vec)),
        "factorized_rule_I1_W_abs_u": (_w_rule_i1(n_vec, a_vec, b1_vec), _w_rule_i1(n_vec, a_vec, b2_vec)),
        "factorized_slsqp_W_star": (
            _w_slsqp_star(n_vec, a_vec, b1_vec, c_star),
            _w_slsqp_star(n_vec, a_vec, b2_vec, c_star),
        ),
    }

    rho_haar = np.full(U_grid.shape, 1.0 / (4.0 * np.pi), dtype=np.float64)
    exact_dip_rate = 2.0 * d_mod
    t_late = np.array(t_emit_list[3:], dtype=np.float64)

    rule_results: Dict[str, Any] = {}
    for name, (w1, w2) in rules.items():
        _, ph1, _ = _eval_alice_marginal_and_corr(rho_haar, w1, W2D, n_vec, a_vec, b1_vec)
        _, ph2, _ = _eval_alice_marginal_and_corr(rho_haar, w2, W2D, n_vec, a_vec, b2_vec)
        sig_inf = abs(ph1 - ph2)
        assert sig_inf < 1e-14

        rows = []
        dps = []
        for t_em in t_emit_list:
            rho_t = snapshots[t_em]
            eps_dip = math.exp(-2.0 * d_mod * t_em)
            _, p1, c1 = _eval_alice_marginal_and_corr(rho_t, w1, W2D, n_vec, a_vec, b1_vec)
            _, p2, c2 = _eval_alice_marginal_and_corr(rho_t, w2, W2D, n_vec, a_vec, b2_vec)
            dp = abs(p1 - p2)
            assert dp > 1e-5
            dps.append(dp)
            rows.append(
                {
                    "D_mod_T_emit": d_mod * t_em,
                    "T_emit": t_em,
                    "eps_dip": eps_dip,
                    "P_A_plus_b1": p1,
                    "P_A_plus_b2": p2,
                    "delta_P_sig": dp,
                    "ratio_delta_P_over_eps_dip": dp / eps_dip,
                    "E_b1": c1,
                    "E_b2": c2,
                }
            )

        assert all(dps[i] > dps[i + 1] for i in range(len(dps) - 1))
        rate = float(-np.polyfit(t_late, np.log(np.array(dps[3:])), 1)[0])
        assert abs(rate - exact_dip_rate) < 2e-3

        rule_results[name] = {
            "grid_T_inf_signaling": sig_inf,
            "fitted_late_decay_rate": rate,
            "rate_abs_err_vs_2D": abs(rate - exact_dip_rate),
            "min_finite_T_delta_P_sig": float(min(dps)),
            "max_finite_T_delta_P_sig": float(max(dps)),
            "time_series": rows,
        }

    quantum_diag = _run_r24c_quantum_operator_trace_diagnostic(d_mod, t_emit_list, a_vec, b1_vec, b2_vec)

    return {
        "classical_finite_time_signaling_nogo": {
            "model_role": "NOGO_THEOREM",
            "nogo_id": "NG-IV.66",
            "exact_haar_global_iu_checks": haar_checks,
            "exact_dipole_decay_rate_2D": exact_dip_rate,
            "rules": rule_results,
        },
        "quantum_operator_trace_comparison": quantum_diag,
    }


def run_r24c_emission_kl_and_iu_conditioning() -> Dict[str, Any]:
    """Run consolidated Round 24 Probe C (NG-IV.66)."""
    t0 = time.perf_counter()
    c1, fine_c1 = _run_r24c_part_c1()
    c2, c_star = _run_r24c_part_c2()
    c3 = _run_r24c_part_c3(fine_c1, c_star)
    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.66",
        "part_C1_emission_kl_and_unitary_flight": c1,
        "part_C2_factorized_iu_conditioning_nogo": c2,
        "part_C3_finite_T_emit_signaling_vs_quantum_trace": c3,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# SECTION 4: R25A — T_VOR GRAPH/CELLULAR HANDLES, WITTEN SUPERTRACE,
#                   EQUILIBRIUM/DYNAMIC NO-GO & QUANTUM ER=EPR (NG-IV.68)
# =============================================================================


def _exact_rank_mod_p(mat: np.ndarray, prime: int) -> int:
    a = (np.asarray(mat, dtype=np.int64) % prime).copy()
    nrows, ncols = a.shape
    rank = 0
    for col in range(ncols):
        if rank >= nrows:
            break
        piv = -1
        for r in range(rank, nrows):
            if a[r, col] != 0:
                piv = r
                break
        if piv < 0:
            continue
        if piv != rank:
            a[[rank, piv]] = a[[piv, rank]]
        inv_piv = pow(int(a[rank, col]), prime - 2, prime)
        a[rank, col:] = (a[rank, col:] * inv_piv) % prime
        for r in range(rank + 1, nrows):
            factor = int(a[r, col])
            if factor != 0:
                a[r, col:] = (a[r, col:] - factor * a[rank, col:]) % prime
        rank += 1
    return rank


def _exact_integer_rank(mat: np.ndarray) -> int:
    r_p1 = _exact_rank_mod_p(mat, 1_000_000_007)
    r_p2 = _exact_rank_mod_p(mat, 1_000_000_009)
    assert r_p1 == r_p2
    sv = np.linalg.svd(mat.astype(np.float64), compute_uv=False)
    tol = max(mat.shape) * 1e-12 * (float(sv[0]) if len(sv) else 1.0)
    r_svd = int(np.sum(sv > tol))
    assert r_p1 == r_svd
    return r_p1


def _build_periodic_tvor_l2() -> Dict[str, Any]:
    L = 2
    P = 2 * L
    verts: List[Tuple[int, int, int]] = []
    v_idx: Dict[Tuple[int, int, int], int] = {}
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for off in ((0, 0, 0), (1, 1, 1)):
                    v = (2 * x + off[0], 2 * y + off[1], 2 * z + off[2])
                    v_idx[v] = len(verts)
                    verts.append(v)

    def wrap(pt: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return (pt[0] % P, pt[1] % P, pt[2] % P)

    def add(p: Tuple[int, int, int], q: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return (p[0] + q[0], p[1] + q[1], p[2] + q[2])

    def sub(p: Tuple[int, int, int], q: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return (p[0] - q[0], p[1] - q[1], p[2] - q[2])

    def orient3(
        v0: Tuple[int, int, int],
        v1: Tuple[int, int, int],
        v2: Tuple[int, int, int],
        v3: Tuple[int, int, int],
    ) -> int:
        m = np.array([sub(v1, v0), sub(v2, v0), sub(v3, v0)], dtype=int)
        return int(round(float(np.linalg.det(m))))

    basis = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    tets: List[Tuple[Tuple[int, int, int], ...]] = []
    for x in range(L):
        for y in range(L):
            for z in range(L):
                base = (2 * x, 2 * y, 2 * z)
                for a in range(3):
                    ea = basis[a]
                    for b in range(3):
                        if b == a:
                            continue
                        eb = basis[b]
                        c = 3 - a - b
                        ec = basis[c]
                        for s in (-1, 1):
                            v0 = base
                            v1 = add(base, (2 * ea[0], 2 * ea[1], 2 * ea[2]))
                            v2 = add(
                                base,
                                (ea[0] + s * ec[0] - eb[0], ea[1] + s * ec[1] - eb[1], ea[2] + s * ec[2] - eb[2]),
                            )
                            v3 = add(
                                base,
                                (ea[0] + s * ec[0] + eb[0], ea[1] + s * ec[1] + eb[1], ea[2] + s * ec[2] + eb[2]),
                            )
                            det = orient3(v0, v1, v2, v3)
                            assert abs(det) == 4
                            if det < 0:
                                v2, v3 = v3, v2
                            tets.append((v0, v1, v2, v3))

    def canon_simplex(vs: Tuple[Tuple[int, int, int], ...]) -> Tuple[Tuple[Tuple[int, int, int], ...], int]:
        n = len(vs)
        wvs = [wrap(v) for v in vs]
        assert len(set(wvs)) == n
        order = sorted(range(n), key=lambda i: wvs[i])
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if order[i] > order[j])
        sgn = -1 if (inv % 2) else 1
        ordered = [vs[i] for i in order]
        w0 = wrap(ordered[0])
        sh = sub(w0, ordered[0])
        return tuple(add(v, sh) for v in ordered), sgn

    edges_map: Dict[Tuple[Tuple[int, int, int], ...], int] = {}
    edges_list: List[Tuple[Tuple[int, int, int], ...]] = []
    faces_map: Dict[Tuple[Tuple[int, int, int], ...], int] = {}
    faces_list: List[Tuple[Tuple[int, int, int], ...]] = []
    d3_entries: List[Tuple[int, int, int]] = []

    for c_idx, tet in enumerate(tets):
        for k in range(4):
            fkey, fsgn = canon_simplex(tuple(tet[j] for j in range(4) if j != k))
            if fkey not in faces_map:
                faces_map[fkey] = len(faces_list)
                faces_list.append(fkey)
            d3_entries.append((faces_map[fkey], c_idx, ((-1) ** k) * fsgn))

    d2_entries: List[Tuple[int, int, int]] = []
    for f_idx, face in enumerate(faces_list):
        for k in range(3):
            ekey, esgn = canon_simplex(tuple(face[j] for j in range(3) if j != k))
            if ekey not in edges_map:
                edges_map[ekey] = len(edges_list)
                edges_list.append(ekey)
            d2_entries.append((edges_map[ekey], f_idx, ((-1) ** k) * esgn))

    V, E, F, C = len(verts), len(edges_list), len(faces_list), len(tets)
    assert (V, E, F, C) == (16, 112, 192, 96)

    d1 = np.zeros((V, E), dtype=np.int64)
    for e_idx, (va, vb) in enumerate(edges_list):
        d1[v_idx[wrap(vb)], e_idx] += 1
        d1[v_idx[wrap(va)], e_idx] -= 1
    d2 = np.zeros((E, F), dtype=np.int64)
    for e_idx, f_idx, s in d2_entries:
        d2[e_idx, f_idx] += s
    d3 = np.zeros((F, C), dtype=np.int64)
    for f_idx, c_idx, s in d3_entries:
        d3[f_idx, c_idx] += s

    assert int(np.max(np.abs(d1 @ d2))) == 0
    assert int(np.max(np.abs(d2 @ d3))) == 0
    assert np.all(d3.sum(axis=1) == 0)
    assert np.all(np.abs(d3).sum(axis=1) == 2)

    adj_pairs = set()
    for e_idx in range(E):
        nz = np.where(d1[:, e_idx] != 0)[0]
        if len(nz) == 2:
            adj_pairs.add((int(min(nz)), int(max(nz))))

    distant_pairs: List[Tuple[int, int]] = []
    for u in range(V):
        for v in range(u + 1, V):
            if (u, v) in adj_pairs:
                continue
            du = [min(abs(verts[u][ax] - verts[v][ax]), P - abs(verts[u][ax] - verts[v][ax])) for ax in range(3)]
            if sum(c * c for c in du) >= 8:
                distant_pairs.append((u, v))
    assert len(distant_pairs) >= 8

    return {
        "d1": d1,
        "d2": d2,
        "d3": d3,
        "verts": verts,
        "v_idx": v_idx,
        "wrap": wrap,
        "faces": faces_list,
        "distant_pairs": distant_pairs,
    }


def _exact_complex_topology(d1: np.ndarray, d2: np.ndarray, d3: np.ndarray) -> Tuple[Tuple[int, int, int, int], int]:
    V, E = d1.shape
    F = d2.shape[1]
    C = d3.shape[1]
    assert d2.shape == (E, F) and d3.shape == (F, C)
    assert int(np.max(np.abs(d1 @ d2))) == 0
    assert int(np.max(np.abs(d2 @ d3))) == 0
    r1 = _exact_integer_rank(d1)
    r2 = _exact_integer_rank(d2)
    r3 = _exact_integer_rank(d3)
    betti = (V - r1, E - r1 - r2, F - r2 - r3, C - r3)
    chi = V - E + F - C
    assert chi == betti[0] - betti[1] + betti[2] - betti[3]
    return betti, chi


def _compute_hodge_and_supertrace(
    d1: np.ndarray,
    d2: np.ndarray,
    d3: np.ndarray,
    s1_diag: np.ndarray,
    t_vals: Tuple[float, ...] = (0.05, 0.5, 2.0),
    precomputed_topo: Optional[Tuple[Tuple[int, int, int, int], int]] = None,
) -> Dict[str, Any]:
    V, E = d1.shape
    F = d2.shape[1]
    C = d3.shape[1]
    if precomputed_topo is None:
        betti, chi = _exact_complex_topology(d1, d2, d3)
    else:
        betti, chi = precomputed_topo
    n_even = V + F
    n_odd = E + C
    assert n_even - n_odd == chi

    d1f = d1.astype(np.float64)
    d2f = d2.astype(np.float64)
    d3f = d3.astype(np.float64)
    sq_s1 = np.sqrt(s1_diag)
    inv_sq_s1 = 1.0 / sq_s1

    b0 = sq_s1[:, None] * d1f.T
    b1 = d2f.T * inv_sq_s1[None, :]
    b2 = d3f.T
    assert float(np.max(np.abs(b1 @ b0))) < 1e-13
    assert float(np.max(np.abs(b2 @ b1))) < 1e-13

    m0 = b0
    m1 = np.hstack([b0, b1.T])
    m2 = np.hstack([b1, b2.T])
    m3 = b2

    def _gram_eigs_via_svd(mat: np.ndarray, dim: int) -> np.ndarray:
        sv = np.linalg.svd(mat, compute_uv=False)
        ev = np.zeros(dim, dtype=np.float64)
        k = min(len(sv), dim)
        ev[:k] = sv[:k] ** 2
        return np.sort(ev)

    ev0 = _gram_eigs_via_svd(m0.T, V)
    ev1 = _gram_eigs_via_svd(m1, E)
    ev2 = _gram_eigs_via_svd(m2, F)
    ev3 = _gram_eigs_via_svd(m3, C)

    del1_hodge = b0 @ b0.T + b1.T @ b1
    ev1_eig = np.sort(np.linalg.eigvalsh(del1_hodge))
    lam_max_1 = max(1.0, float(ev1[-1]))
    assert float(np.max(np.abs(ev1_eig - ev1))) / lam_max_1 < 1e-14

    b1_exact = betti[1]
    max_zero_hodge = float(np.max(np.abs(ev1[:b1_exact])))
    max_zero_hodge_eig_rel = float(np.max(np.abs(ev1_eig[:b1_exact]))) / lam_max_1
    min_nonzero_hodge = float(ev1[b1_exact])
    assert max_zero_hodge < 1e-13
    assert max_zero_hodge_eig_rel < 1e-14
    assert min_nonzero_hodge > 1e-8

    m1_cong = inv_sq_s1[:, None] * np.hstack([d1f.T, d2f])
    ev1_cong = _gram_eigs_via_svd(m1_cong, E)
    del1_cong = m1_cong @ m1_cong.T
    ev1_cong_eig = np.sort(np.linalg.eigvalsh(del1_cong))
    lam_max_cong = max(1.0, float(ev1_cong[-1]))
    assert float(np.max(np.abs(ev1_cong_eig - ev1_cong))) / lam_max_cong < 1e-14
    max_zero_cong = float(np.max(np.abs(ev1_cong[:b1_exact])))
    assert max_zero_cong < 1e-13
    assert float(ev1_cong[b1_exact]) > 1e-8

    expected_curl_null = (V - betti[0]) + b1_exact
    ev_curl_w = _gram_eigs_via_svd(b1.T, E)
    ev_curl_u = _gram_eigs_via_svd(d2f, E)
    max_zero_curl_w = float(np.max(np.abs(ev_curl_w[:expected_curl_null])))
    max_zero_curl_u = float(np.max(np.abs(ev_curl_u[:expected_curl_null])))
    assert max_zero_curl_w < 1e-13
    assert max_zero_curl_u < 1e-13
    assert float(ev_curl_w[expected_curl_null]) > 1e-8
    assert float(ev_curl_u[expected_curl_null]) > 1e-8

    str_residuals: Dict[str, float] = {}
    max_str_err = 0.0
    for t in t_vals:
        str_val = float(
            np.sum(np.exp(-t * ev0))
            - np.sum(np.exp(-t * ev1))
            + np.sum(np.exp(-t * ev2))
            - np.sum(np.exp(-t * ev3))
        )
        err = abs(str_val - float(chi))
        str_residuals[f"t={t}"] = err
        max_str_err = max(max_str_err, err)
        assert err < 1e-13

    return {
        "counts": [V, E, F, C],
        "chi": chi,
        "n_even": n_even,
        "n_odd": n_odd,
        "n_even_minus_n_odd": n_even - n_odd,
        "betti": list(betti),
        "b1_zero_modes_hodge_max_abs": max_zero_hodge,
        "b1_nonzero_gap_hodge": min_nonzero_hodge,
        "b1_zero_modes_cong_max_abs": max_zero_cong,
        "curl_curl_nullity": expected_curl_null,
        "curl_curl_transverse_harmonic_modes": b1_exact,
        "curl_curl_weighted_zero_max_abs": max_zero_curl_w,
        "curl_curl_unweighted_zero_max_abs": max_zero_curl_u,
        "str_max_err_vs_chi": max_str_err,
        "str_err_by_t": str_residuals,
    }


def _add_graph_1_handles(
    d1: np.ndarray, d2: np.ndarray, d3: np.ndarray, handle_pairs: List[Tuple[int, int]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    V, _E = d1.shape
    F = d2.shape[1]
    n_h = len(handle_pairs)
    h_cols = np.zeros((V, n_h), dtype=np.int64)
    for m, (u, v) in enumerate(handle_pairs):
        assert u != v
        h_cols[u, m] = -1
        h_cols[v, m] = +1
    return np.hstack([d1, h_cols]), np.vstack([d2, np.zeros((n_h, F), dtype=np.int64)]), d3.copy()


def _add_cellular_2complex_cylindrical_tubes(
    tvor2: Dict[str, Any], n_h: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d1, d2, d3 = tvor2["d1"], tvor2["d2"], tvor2["d3"]
    faces, v_idx, wrap = tvor2["faces"], tvor2["v_idx"], tvor2["wrap"]
    C0 = d3.shape[1]

    used_cells: set[int] = set()
    pairs: List[Tuple[int, int, int, int]] = []
    for cA in range(C0):
        if cA in used_cells:
            continue
        fA = int(np.where(d3[:, cA] != 0)[0][0])
        vA = {v_idx[wrap(v)] for v in faces[fA]}
        found = None
        for cB in range(cA + 1, C0):
            if cB in used_cells:
                continue
            for fB in np.where(d3[:, cB] != 0)[0]:
                vB = {v_idx[wrap(v)] for v in faces[int(fB)]}
                if len(vA & vB) == 0:
                    found = (cA, fA, cB, int(fB))
                    break
            if found is not None:
                break
        if found is not None:
            used_cells.add(found[0])
            used_cells.add(found[2])
            pairs.append(found)
        if len(pairs) == n_h:
            break
    assert len(pairs) == n_h

    def oriented_face_cycle(fid: int) -> Tuple[List[int], List[Tuple[int, int]]]:
        e_ids = np.where(d2[:, fid] != 0)[0]
        adj: Dict[int, Tuple[int, int, int]] = {}
        for eid in e_ids:
            s = int(d2[eid, fid])
            col = s * d1[:, eid]
            tl = int(np.where(col == -1)[0][0])
            hd = int(np.where(col == +1)[0][0])
            adj[tl] = (hd, int(eid), s)
        start = next(iter(adj))
        cyc_v = [start]
        cyc_e: List[Tuple[int, int]] = []
        cur = start
        for _ in range(3):
            nxt, eid, s = adj[cur]
            cyc_e.append((eid, s))
            if len(cyc_v) < 3:
                cyc_v.append(nxt)
            cur = nxt
        assert cur == start
        return cyc_v, cyc_e

    V0, E0 = d1.shape
    F0 = d2.shape[1]
    d1_new_cols: List[np.ndarray] = []
    d2_new_cols: List[Dict[int, int]] = []
    e_cur = E0

    for _cA, fA, _cB, fB in pairs:
        va_cyc, ea_cyc = oriented_face_cycle(fA)
        vb_cyc, eb_cyc = oriented_face_cycle(fB)
        ev_ids: List[int] = []
        ed_ids: List[int] = []
        for i in range(3):
            col_v = np.zeros(V0, dtype=np.int64)
            col_v[va_cyc[i]] = -1
            col_v[vb_cyc[i]] = +1
            d1_new_cols.append(col_v)
            ev_ids.append(e_cur)
            e_cur += 1
        for i in range(3):
            col_d = np.zeros(V0, dtype=np.int64)
            col_d[va_cyc[i]] = -1
            col_d[vb_cyc[(i + 1) % 3]] = +1
            d1_new_cols.append(col_d)
            ed_ids.append(e_cur)
            e_cur += 1
        for i in range(3):
            eid_a, sa = ea_cyc[i]
            t1: Dict[int, int] = {}
            t1[eid_a] = t1.get(eid_a, 0) + sa
            t1[ev_ids[(i + 1) % 3]] = t1.get(ev_ids[(i + 1) % 3], 0) + 1
            t1[ed_ids[i]] = t1.get(ed_ids[i], 0) - 1
            d2_new_cols.append(t1)

            eid_b, sb = eb_cyc[i]
            t2: Dict[int, int] = {}
            t2[ed_ids[i]] = t2.get(ed_ids[i], 0) + 1
            t2[eid_b] = t2.get(eid_b, 0) - sb
            t2[ev_ids[i]] = t2.get(ev_ids[i], 0) - 1
            d2_new_cols.append(t2)

    keep_c = [c for c in range(C0) if c not in used_cells]
    d1_h = np.hstack([d1] + [c[:, None] for c in d1_new_cols])
    d2_h = np.zeros((e_cur, F0 + len(d2_new_cols)), dtype=np.int64)
    d2_h[:E0, :F0] = d2
    for j, tdict in enumerate(d2_new_cols):
        for eid, val in tdict.items():
            d2_h[eid, F0 + j] += val
    d3_h = np.zeros((F0 + len(d2_new_cols), len(keep_c)), dtype=np.int64)
    d3_h[:F0, :] = d3[:, keep_c]
    assert int(np.max(np.abs(d1_h @ d2_h))) == 0
    assert int(np.max(np.abs(d2_h @ d3_h))) == 0
    return d1_h, d2_h, d3_h


def _run_r25a_part_d1() -> Dict[str, Any]:
    d1_1, d2_1, d3_1 = core_lean4_formal_proofs._canonical_tvor_boundary_matrices()
    d1_1 = d1_1.astype(np.int64)
    d2_1 = d2_1.astype(np.int64)
    d3_1 = d3_1.astype(np.int64)
    assert d1_1.shape == (2, 14) and d2_1.shape == (14, 24) and d3_1.shape == (24, 12)

    sp_r1 = int(sp.Matrix(d1_1.tolist()).rank())
    sp_r2 = int(sp.Matrix(d2_1.tolist()).rank())
    sp_r3 = int(sp.Matrix(d3_1.tolist()).rank())
    assert (2 - sp_r1, 14 - sp_r1 - sp_r2, 24 - sp_r2 - sp_r3, 12 - sp_r3) == (1, 3, 3, 1)

    base_l1 = _compute_hodge_and_supertrace(d1_1, d2_1, d3_1, np.ones(14, dtype=np.float64))
    assert base_l1["chi"] == 0 and base_l1["betti"] == [1, 3, 3, 1]
    assert base_l1["n_even"] == 26 and base_l1["n_odd"] == 26

    tvor2 = _build_periodic_tvor_l2()
    d1_2, d2_2, d3_2 = tvor2["d1"], tvor2["d2"], tvor2["d3"]
    base_l2 = _compute_hodge_and_supertrace(d1_2, d2_2, d3_2, np.ones(112, dtype=np.float64))
    assert base_l2["counts"] == [16, 112, 192, 96]
    assert base_l2["chi"] == 0 and base_l2["betti"] == [1, 3, 3, 1]
    assert base_l2["n_even"] == 208 and base_l2["n_odd"] == 208

    n_h_list = [1, 2, 4, 8]
    w_h_list = [1e-4, 1.0, 1e4]
    t_vals = (0.05, 0.5, 2.0)

    l1_graph_summary: Dict[str, Any] = {}
    l2_graph_summary: Dict[str, Any] = {}
    max_zero_res_all = 0.0
    max_str_err_all = 0.0

    for n_h in n_h_list:
        d1_1h, d2_1h, d3_1h = _add_graph_1_handles(d1_1, d2_1, d3_1, [(0, 1)] * n_h)
        topo_1h = _exact_complex_topology(d1_1h, d2_1h, d3_1h)
        w_res_1: Dict[str, Any] = {}
        for w_h in w_h_list:
            s1 = np.concatenate([np.ones(14), np.full(n_h, w_h)])
            out = _compute_hodge_and_supertrace(d1_1h, d2_1h, d3_1h, s1, t_vals=t_vals, precomputed_topo=topo_1h)
            assert out["chi"] == -n_h and out["betti"] == [1, 3 + n_h, 3, 1] and out["n_even_minus_n_odd"] == -n_h
            max_zero_res_all = max(max_zero_res_all, out["b1_zero_modes_hodge_max_abs"])
            max_str_err_all = max(max_str_err_all, out["str_max_err_vs_chi"])
            w_res_1[f"w_h={w_h:g}"] = {
                "b1": out["betti"][1],
                "chi": out["chi"],
                "zero_mode_max_abs": out["b1_zero_modes_hodge_max_abs"],
                "cong_zero_mode_max_abs": out["b1_zero_modes_cong_max_abs"],
                "curl_harmonic_modes": out["curl_curl_transverse_harmonic_modes"],
                "str_max_err": out["str_max_err_vs_chi"],
            }
        l1_graph_summary[f"N_h={n_h}"] = w_res_1

        pairs_2 = tvor2["distant_pairs"][:n_h]
        d1_2h, d2_2h, d3_2h = _add_graph_1_handles(d1_2, d2_2, d3_2, pairs_2)
        topo_2h = _exact_complex_topology(d1_2h, d2_2h, d3_2h)
        w_res_2: Dict[str, Any] = {}
        for w_h in w_h_list:
            s1 = np.concatenate([np.ones(112), np.full(n_h, w_h)])
            out = _compute_hodge_and_supertrace(d1_2h, d2_2h, d3_2h, s1, t_vals=t_vals, precomputed_topo=topo_2h)
            assert out["chi"] == -n_h and out["betti"] == [1, 3 + n_h, 3, 1]
            assert out["n_even"] == 208 and out["n_odd"] == 208 + n_h
            max_zero_res_all = max(max_zero_res_all, out["b1_zero_modes_hodge_max_abs"])
            max_str_err_all = max(max_str_err_all, out["str_max_err_vs_chi"])
            w_res_2[f"w_h={w_h:g}"] = {
                "b1": out["betti"][1],
                "chi": out["chi"],
                "zero_mode_max_abs": out["b1_zero_modes_hodge_max_abs"],
                "cong_zero_mode_max_abs": out["b1_zero_modes_cong_max_abs"],
                "curl_harmonic_modes": out["curl_curl_transverse_harmonic_modes"],
                "str_max_err": out["str_max_err_vs_chi"],
            }
        l2_graph_summary[f"N_h={n_h}"] = w_res_2

    l2_tube_summary: Dict[str, Any] = {}
    for n_h in n_h_list:
        d1_t, d2_t, d3_t = _add_cellular_2complex_cylindrical_tubes(tvor2, n_h)
        topo_t = _exact_complex_topology(d1_t, d2_t, d3_t)
        w_res_t: Dict[str, Any] = {}
        for w_h in w_h_list:
            s1 = np.concatenate([np.ones(112), np.full(6 * n_h, w_h)])
            out = _compute_hodge_and_supertrace(d1_t, d2_t, d3_t, s1, t_vals=t_vals, precomputed_topo=topo_t)
            assert out["chi"] == +2 * n_h and -out["chi"] == -2 * n_h
            assert out["betti"] == [1, 3 + n_h, 2 + 3 * n_h, 0]
            assert out["n_even_minus_n_odd"] == +2 * n_h
            max_zero_res_all = max(max_zero_res_all, out["b1_zero_modes_hodge_max_abs"])
            max_str_err_all = max(max_str_err_all, out["str_max_err_vs_chi"])
            w_res_t[f"w_h={w_h:g}"] = {
                "counts": out["counts"],
                "betti": out["betti"],
                "delta_b1": out["betti"][1] - 3,
                "delta_chi_primal_3complex": out["chi"],
                "delta_chi_reversed_cochain_grading": -out["chi"],
                "abs_delta_chi": abs(out["chi"]),
                "closed_3manifold_poincare_note": (
                    "Punctured hollow 2-complex tube has b_3=0 and chi=+2*N_h; on a closed "
                    "orientable 3-manifold T^3 # (S^1 x S^2)^#N_h (b_3=1), Poincare duality "
                    "preserves chi===0 while STILL shifting b_1=b_2=3+N_h (N_h spurious zero-modes)."
                ),
                "zero_mode_max_abs": out["b1_zero_modes_hodge_max_abs"],
                "str_max_err": out["str_max_err_vs_chi"],
            }
        l2_tube_summary[f"N_h={n_h}"] = w_res_t

    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.68",
        "baseline_L1": {
            "counts": base_l1["counts"],
            "chi": base_l1["chi"],
            "betti": base_l1["betti"],
            "n_even": base_l1["n_even"],
            "n_odd": base_l1["n_odd"],
            "sympy_ranks": [sp_r1, sp_r2, sp_r3],
            "str_max_err": base_l1["str_max_err_vs_chi"],
        },
        "baseline_L2": {
            "counts": base_l2["counts"],
            "chi": base_l2["chi"],
            "betti": base_l2["betti"],
            "n_even": base_l2["n_even"],
            "n_odd": base_l2["n_odd"],
            "str_max_err": base_l2["str_max_err_vs_chi"],
        },
        "graph_1handles_L1": l1_graph_summary,
        "graph_1handles_L2": l2_graph_summary,
        "cellular_2complex_tubes_L2": l2_tube_summary,
        "global_max_hodge_zero_mode_abs": max_zero_res_all,
        "global_max_str_err_vs_chi": max_str_err_all,
    }


def _build_fine_matrix_2party() -> np.ndarray:
    verts = [(a0, a1, b0, b1) for a0 in (-1, 1) for a1 in (-1, 1) for b0 in (-1, 1) for b1 in (-1, 1)]
    rows = [(x, y, a, b) for x in (0, 1) for y in (0, 1) for a in (-1, 1) for b in (-1, 1)]
    d_mat = np.zeros((16, 16), dtype=np.float64)
    for r, (x, y, a, b) in enumerate(rows):
        for c, (a0, a1, b0, b1) in enumerate(verts):
            if a == (a0 if x == 0 else a1) and b == (b0 if y == 0 else b1):
                d_mat[r, c] = 1.0
    return d_mat


def _build_fine_matrix_3party() -> np.ndarray:
    verts = list(itertools.product((-1, 1), repeat=6))
    rows = [
        (x, y, z, a, b, c)
        for x in (0, 1)
        for y in (0, 1)
        for z in (0, 1)
        for a in (-1, 1)
        for b in (-1, 1)
        for c in (-1, 1)
    ]
    d_mat = np.zeros((64, 64), dtype=np.float64)
    for r, (x, y, z, a, b, c) in enumerate(rows):
        for col, v in enumerate(verts):
            if a == v[x] and b == v[2 + y] and c == v[4 + z]:
                d_mat[r, col] = 1.0
    return d_mat


def _highs_min_negativity(d_mat: np.ndarray, p_vec: np.ndarray) -> float:
    m = d_mat.shape[1]
    c_obj = np.concatenate([np.zeros(m), np.ones(m)])
    a_eq = np.hstack([d_mat, -d_mat])
    res = linprog(c_obj, A_eq=a_eq, b_eq=p_vec, bounds=(0.0, None), method="highs")
    assert res.success
    return max(0.0, float(res.fun))


def _run_r25a_part_d2_equilibrium_classical() -> Dict[str, Any]:
    phi_a, phi_b, th_a, th_b, beta, j_h = sp.symbols("phi_A phi_B theta_A theta_B beta J_h", real=True)
    h_handle = -j_h * sp.cos(phi_a - phi_b)
    z_part = (2 * sp.pi) ** 2 * sp.besseli(0, beta * j_h)
    p_eq = sp.exp(-beta * h_handle) / z_part
    res_d_th_a = sp.simplify(sp.diff(p_eq, th_a))
    res_d_th_b = sp.simplify(sp.diff(p_eq, th_b))
    assert res_d_th_a == 0 and res_d_th_b == 0

    a0, a1, b0, b1 = sp.symbols("a0 a1 b0 b1", real=True)
    chsh_reduced = sp.simplify(
        sp.expand(((a0 + a1) * b0 + (a0 - a1) * b1) ** 2 - 4).subs({a0**2: 1, a1**2: 1, b0**2: 1, b1**2: 1})
    )
    assert chsh_reduced == 0

    def e_inf_sym(delta: sp.Expr) -> sp.Expr:
        return -1 + 2 * sp.Abs(delta) / sp.pi

    s_inf_sym = sp.simplify(
        e_inf_sym(sp.Integer(0) - sp.pi / 4)
        + e_inf_sym(sp.Integer(0) - (-sp.pi / 4))
        + e_inf_sym(sp.pi / 2 - sp.pi / 4)
        - e_inf_sym(sp.pi / 2 - (-sp.pi / 4))
    )
    res_s_inf = sp.simplify(sp.Abs(s_inf_sym) - 2)
    assert res_s_inf == 0

    x1, x2, x3, y1, y2, y3 = sp.symbols("x1 x2 x3 y1 y2 y3", real=True)
    m3_reduced = sp.simplify(
        sp.expand((x1 * x2 * x3 - x1 * y2 * y3 - y1 * x2 * y3 - y1 * y2 * x3) ** 2 - 4).subs(
            {x1**2: 1, x2**2: 1, x3**2: 1, y1**2: 1, y2**2: 1, y3**2: 1}
        )
    )
    assert m3_reduced == 0

    n_quad = 64
    phis = (np.arange(n_quad) + 0.5) * (2.0 * np.pi / n_quad)
    pa, pb = np.meshgrid(phis, phis, indexing="ij")
    thetas_a = (0.0, 0.5 * np.pi)
    thetas_b = (0.25 * np.pi, -0.25 * np.pi)
    d16 = _build_fine_matrix_2party()
    d64 = _build_fine_matrix_3party()

    bj_grid = [0.0, 1.0, 5.0, 50.0, float("inf")]
    chsh_table: List[Dict[str, Any]] = []
    for bj in bj_grid:
        if math.isinf(bj):
            w = np.eye(n_quad, dtype=np.float64) / float(n_quad)
        else:
            logw = bj * np.cos(pa - pb)
            logw -= float(np.max(logw))
            w = np.exp(logw)
            w /= float(np.sum(w))
        assert float(np.min(w)) >= 0.0 and abs(float(np.sum(w)) - 1.0) < 1e-14

        p_vec = np.zeros(16, dtype=np.float64)
        e_mat = np.zeros((2, 2), dtype=np.float64)
        for x, ta in enumerate(thetas_a):
            a_val = np.sign(np.cos(pa - ta))
            for y, tb in enumerate(thetas_b):
                b_val = -np.sign(np.cos(pb - tb))
                e_mat[x, y] = float(np.sum(w * a_val * b_val))
                for ai, a in enumerate((-1, 1)):
                    for bi, b in enumerate((-1, 1)):
                        r_idx = ((x * 2 + y) * 2 + ai) * 2 + bi
                        p_vec[r_idx] = float(np.sum(w[(a_val == a) & (b_val == b)]))

        s_val = float(e_mat[0, 0] + e_mat[0, 1] + e_mat[1, 0] - e_mat[1, 1])
        n_neg = _highs_min_negativity(d16, p_vec)
        p_grid = p_vec.reshape(2, 2, 2, 2)
        p_a = p_grid.sum(axis=3)
        sig_a = float(np.max(np.abs(p_a[:, 0, :] - p_a[:, 1, :])))

        assert abs(s_val) <= 2.0 + 1e-12 and n_neg <= 1e-12 and sig_a <= 1e-14
        if math.isinf(bj):
            assert abs(abs(s_val) - 2.0) < 1e-14
        chsh_table.append(
            {
                "beta_J_h": "inf" if math.isinf(bj) else bj,
                "abs_S_CHSH": abs(s_val),
                "N_minus_highs_lp": n_neg,
                "mutual_info_I_lambda_settings": 0.0,
                "max_signaling_delta_P_A": sig_a,
            }
        )

    s_x = np.sign(np.cos(phis))
    s_y = np.sign(np.sin(phis))
    sum_ang = (np.arange(n_quad) + 1.5) * (2.0 * np.pi / n_quad)
    ind = {
        (0, -1): (s_x == -1).astype(np.float64),
        (0, 1): (s_x == 1).astype(np.float64),
        (1, -1): (s_y == -1).astype(np.float64),
        (1, 1): (s_y == 1).astype(np.float64),
    }
    f_ind = {k: np.fft.fft(v) for k, v in ind.items()}

    ghz3_table: List[Dict[str, Any]] = []
    for bj in bj_grid:
        p_vec3 = np.zeros(64, dtype=np.float64)
        e3: Dict[Tuple[int, int, int], float] = {}
        if math.isinf(bj):
            p_a3 = (np.arange(n_quad) + 0.25) * (2.0 * np.pi / n_quad)
            p_b3 = (np.arange(n_quad) + 0.25) * (2.0 * np.pi / n_quad)
            aa, bb = np.meshgrid(p_a3, p_b3, indexing="ij")
            cc = -(aa + bb)
            vals = (
                (np.sign(np.cos(aa)), np.sign(np.sin(aa))),
                (np.sign(np.cos(bb)), np.sign(np.sin(bb))),
                (np.sign(np.cos(cc)), np.sign(np.sin(cc))),
            )
            for x in (0, 1):
                for y in (0, 1):
                    for z in (0, 1):
                        e3[(x, y, z)] = float(np.mean(vals[0][x] * vals[1][y] * vals[2][z]))
                        for ai, a in enumerate((-1, 1)):
                            for bi, b in enumerate((-1, 1)):
                                for ci, c in enumerate((-1, 1)):
                                    r = ((((x * 2 + y) * 2 + z) * 2 + ai) * 2 + bi) * 2 + ci
                                    p_vec3[r] = float(
                                        np.mean((vals[0][x] == a) & (vals[1][y] == b) & (vals[2][z] == c))
                                    )
        else:
            logw3 = bj * np.cos(sum_ang)
            logw3 -= float(np.max(logw3))
            w_sum = np.exp(logw3)
            w_sum /= float(np.sum(w_sum)) * float(n_quad * n_quad)
            for x in (0, 1):
                for y in (0, 1):
                    for z in (0, 1):
                        e_acc = 0.0
                        for ai, a in enumerate((-1, 1)):
                            for bi, b in enumerate((-1, 1)):
                                for ci, c in enumerate((-1, 1)):
                                    conv = np.fft.ifft(f_ind[(x, a)] * f_ind[(y, b)] * f_ind[(z, c)]).real
                                    prob = max(0.0, float(np.dot(conv, w_sum)))
                                    r = ((((x * 2 + y) * 2 + z) * 2 + ai) * 2 + bi) * 2 + ci
                                    p_vec3[r] = prob
                                    e_acc += float(a * b * c) * prob
                        e3[(x, y, z)] = e_acc

        m3_val = float(e3[(0, 0, 0)] - e3[(0, 1, 1)] - e3[(1, 0, 1)] - e3[(1, 1, 0)])
        n_neg3 = _highs_min_negativity(d64, p_vec3)
        assert abs(m3_val) <= 2.0 + 1e-12 and n_neg3 <= 1e-12
        if math.isinf(bj):
            assert abs(abs(m3_val) - 2.0) < 1e-14

        ghz3_table.append(
            {
                "beta_J_h": "inf" if math.isinf(bj) else bj,
                "abs_M3_GHZ": abs(m3_val),
                "N_minus_highs_lp": n_neg3,
            }
        )

    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.68",
        "sympy_residuals": {
            "dP_eq_dtheta_A": int(res_d_th_a),
            "dP_eq_dtheta_B": int(res_d_th_b),
            "chsh_binary_identity": int(chsh_reduced),
            "abs_S_inf_minus_2": int(res_s_inf),
            "mermin3_binary_identity": int(m3_reduced),
        },
        "quadrature_points": n_quad,
        "chsh_2party_equilibrium": chsh_table,
        "ghz_3party_equilibrium": ghz3_table,
    }


def _integrate_handle_ode_rk4(
    phi_a0: np.ndarray,
    phi_b0: np.ndarray,
    theta_a: float,
    theta_b: float,
    j_h: float,
    kappa: float,
    t_final: float,
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    dt = t_final / float(n_steps)
    pa = phi_a0.copy()
    pb = phi_b0.copy()

    def rhs(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return -j_h * np.sin(a - b) - kappa * np.sin(a - theta_a), -j_h * np.sin(b - a) - kappa * np.sin(b - theta_b)

    for _ in range(n_steps):
        k1a, k1b = rhs(pa, pb)
        k2a, k2b = rhs(pa + 0.5 * dt * k1a, pb + 0.5 * dt * k1b)
        k3a, k3b = rhs(pa + 0.5 * dt * k2a, pb + 0.5 * dt * k2b)
        k4a, k4b = rhs(pa + dt * k3a, pb + dt * k3b)
        pa = pa + (dt / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)
        pb = pb + (dt / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)
    return pa, pb


def _run_r25a_part_d2_dynamic_signaling_ode() -> Dict[str, Any]:
    j_h, kappa, t_final, theta_a = 2.0, 1.5, 1.0, 0.0
    theta_b_list = (0.0, 0.5 * np.pi, np.pi)
    n_init = 48
    grid = (np.arange(n_init) + 0.5) * (2.0 * np.pi / n_init)
    pa0, pb0 = np.meshgrid(grid, grid, indexing="ij")

    step_grids = (40, 80, 160)
    sols: List[Tuple[np.ndarray, np.ndarray]] = []
    smooth_obs: List[float] = []
    for n_st in step_grids:
        pa_f, pb_f = _integrate_handle_ode_rk4(pa0, pb0, theta_a, 0.5 * np.pi, j_h, kappa, t_final, n_st)
        sols.append((pa_f, pb_f))
        smooth_obs.append(float(np.mean(np.cos(pa_f - theta_a))))

    err_12 = float(np.max(np.hypot(sols[0][0] - sols[1][0], sols[0][1] - sols[1][1])))
    err_23 = float(np.max(np.hypot(sols[1][0] - sols[2][0], sols[1][1] - sols[2][1])))
    p_traj = math.log2(err_12 / err_23)
    p_obs = math.log2(abs(smooth_obs[0] - smooth_obs[1]) / abs(smooth_obs[1] - smooth_obs[2]))
    assert p_traj >= 3.9 and p_obs >= 3.9

    p_a_plus_by_tb: Dict[str, float] = {}
    for tb in theta_b_list:
        pa_f, _ = _integrate_handle_ode_rk4(pa0, pb0, theta_a, tb, j_h, kappa, t_final, step_grids[-1])
        p_a_plus_by_tb[f"theta_B={tb:.4f}"] = float(np.mean(np.sign(np.cos(pa_f - theta_a)) > 0.0))

    vals = list(p_a_plus_by_tb.values())
    delta_p_a_max = max(vals) - min(vals)
    delta_p_a_0_vs_pi = abs(vals[0] - vals[2])
    delta_p_a_0_vs_pi2 = abs(vals[0] - vals[1])
    assert delta_p_a_max > 0.10 and delta_p_a_0_vs_pi > 0.10

    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.68",
        "linked_nogo_tag": "NG-IV.55",
        "parameters": {"J_h": j_h, "kappa": kappa, "T": t_final, "init_grid": [n_init, n_init]},
        "rk4_3grid_refinement": {
            "n_steps": list(step_grids),
            "linf_diff_coarse_mid": err_12,
            "linf_diff_mid_fine": err_23,
            "measured_order_trajectory": p_traj,
            "measured_order_smooth_observable": p_obs,
            "convergence_order_verified": bool(p_traj >= 3.9 and p_obs >= 3.9),
        },
        "P_A_plus_given_theta_B": p_a_plus_by_tb,
        "delta_P_A_0_vs_pi": delta_p_a_0_vs_pi,
        "delta_P_A_0_vs_pi_over_2": delta_p_a_0_vs_pi2,
        "max_ftl_signaling_delta_P_A": delta_p_a_max,
    }


def _run_r25a_part_d2_quantum_er_epr() -> Dict[str, Any]:
    """DIAGNOSTIC_COMPARISON_MODEL: Quantum 2-qubit singlet & 3-qubit GHZ ER=EPR comparison."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    eye2 = np.eye(2, dtype=np.complex128)

    psi_singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    rho_singlet = np.outer(psi_singlet, psi_singlet.conj())

    def proj_spin(theta: float, outcome: int) -> np.ndarray:
        return 0.5 * (eye2 + float(outcome) * (math.cos(theta) * sz + math.sin(theta) * sx))

    thetas_a = (0.0, 0.5 * np.pi)
    thetas_b = (0.25 * np.pi, -0.25 * np.pi)
    p_q2 = np.zeros(16, dtype=np.float64)
    e_q2 = np.zeros((2, 2), dtype=np.float64)
    for x, ta in enumerate(thetas_a):
        for y, tb in enumerate(thetas_b):
            e_acc = 0.0
            for ai, a in enumerate((-1, 1)):
                pa_op = proj_spin(ta, a)
                for bi, b in enumerate((-1, 1)):
                    pb_op = proj_spin(tb, b)
                    prob = float(np.real(np.trace(rho_singlet @ np.kron(pa_op, pb_op))))
                    p_q2[((x * 2 + y) * 2 + ai) * 2 + bi] = prob
                    e_acc += float(a * b) * prob
            e_q2[x, y] = e_acc

    s_q = float(e_q2[0, 0] + e_q2[0, 1] + e_q2[1, 0] - e_q2[1, 1])
    s_q_err = abs(abs(s_q) - 2.0 * math.sqrt(2.0))
    assert s_q_err < 1e-15

    p_q2_grid = p_q2.reshape(2, 2, 2, 2)
    sig_a_q2 = float(np.max(np.abs(p_q2_grid.sum(axis=3)[:, 0, :] - p_q2_grid.sum(axis=3)[:, 1, :])))
    sig_b_q2 = float(np.max(np.abs(p_q2_grid.sum(axis=2)[0, :, :] - p_q2_grid.sum(axis=2)[1, :, :])))
    delta_p_sig_2 = max(sig_a_q2, sig_b_q2)
    assert delta_p_sig_2 <= 1e-15

    d16 = _build_fine_matrix_2party()
    n_neg_q2 = _highs_min_negativity(d16, p_q2)
    n_neg_q2_exact = 0.5 * (math.sqrt(2.0) - 1.0)
    assert abs(n_neg_q2 - n_neg_q2_exact) < 1e-13

    psi_ghz = np.zeros(8, dtype=np.complex128)
    psi_ghz[0] = 1.0 / math.sqrt(2.0)
    psi_ghz[7] = 1.0 / math.sqrt(2.0)
    rho_ghz = np.outer(psi_ghz, psi_ghz.conj())

    pauli_xy = (sx, sy)
    p_q3 = np.zeros(64, dtype=np.float64)
    e_q3: Dict[Tuple[int, int, int], float] = {}
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1):
                e_acc = 0.0
                for ai, a in enumerate((-1, 1)):
                    pa_op = 0.5 * (eye2 + float(a) * pauli_xy[x])
                    for bi, b in enumerate((-1, 1)):
                        pb_op = 0.5 * (eye2 + float(b) * pauli_xy[y])
                        for ci, c in enumerate((-1, 1)):
                            pc_op = 0.5 * (eye2 + float(c) * pauli_xy[z])
                            prob = float(np.real(np.trace(rho_ghz @ np.kron(np.kron(pa_op, pb_op), pc_op))))
                            p_q3[((((x * 2 + y) * 2 + z) * 2 + ai) * 2 + bi) * 2 + ci] = prob
                            e_acc += float(a * b * c) * prob
                e_q3[(x, y, z)] = e_acc

    m3_q = float(e_q3[(0, 0, 0)] - e_q3[(0, 1, 1)] - e_q3[(1, 0, 1)] - e_q3[(1, 1, 0)])
    m3_q_err = abs(m3_q - 4.0)
    assert m3_q_err < 1e-15

    p_q3_grid = p_q3.reshape(2, 2, 2, 2, 2, 2)
    sig_ab = float(np.max(np.abs(p_q3_grid.sum(axis=5)[:, :, 0, :, :] - p_q3_grid.sum(axis=5)[:, :, 1, :, :])))
    sig_ac = float(np.max(np.abs(p_q3_grid.sum(axis=4)[:, 0, :, :, :] - p_q3_grid.sum(axis=4)[:, 1, :, :, :])))
    sig_bc = float(np.max(np.abs(p_q3_grid.sum(axis=3)[0, :, :, :, :] - p_q3_grid.sum(axis=3)[1, :, :, :, :])))
    delta_p_sig_3 = max(sig_ab, sig_ac, sig_bc)
    assert delta_p_sig_3 <= 1e-15

    d64 = _build_fine_matrix_3party()
    n_neg_q3 = _highs_min_negativity(d64, p_q3)
    assert abs(n_neg_q3 - 0.5) < 1e-13

    return {
        "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "singlet_2qubit": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "abs_S_CHSH": abs(s_q),
            "err_vs_2sqrt2": s_q_err,
            "max_signaling_delta_P_sig": delta_p_sig_2,
            "N_minus_highs_lp": n_neg_q2,
            "N_minus_exact": n_neg_q2_exact,
        },
        "ghz_3qubit": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "M3_GHZ": m3_q,
            "err_vs_4": m3_q_err,
            "max_signaling_delta_P_sig": delta_p_sig_3,
            "N_minus_highs_lp": n_neg_q3,
            "N_minus_exact": 0.5,
        },
    }


def run_r25a_tvor_handles_and_er_epr() -> Dict[str, Any]:
    """Run consolidated Round 25 Probe A (NG-IV.68)."""
    t0 = time.perf_counter()
    d1 = _run_r25a_part_d1()
    d2a = _run_r25a_part_d2_equilibrium_classical()
    d2b = _run_r25a_part_d2_dynamic_signaling_ode()
    d2c = _run_r25a_part_d2_quantum_er_epr()
    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.68",
        "part_D1_tvor_handles_and_supertrace_killer": d1,
        "part_D2a_equilibrium_classical_handle": d2a,
        "part_D2b_dynamic_setting_coupled_handle_ode": d2b,
        "part_D2c_quantum_er_epr_comparison": d2c,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# SECTION 5: R25B — RETROCAUSAL GHZ, W-ZIGZAG SWAPPING & DOOB KL ARROW
#                   (NG-IV.67)
# =============================================================================


def _linear_origin_r2(eps_grid: np.ndarray, vals: np.ndarray) -> Tuple[float, float]:
    slope = float(np.dot(eps_grid, vals) / np.dot(eps_grid, eps_grid))
    pred = slope * eps_grid
    ss_res = float(np.sum((vals - pred) ** 2))
    ss_tot = float(np.sum((vals - float(np.mean(vals))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    return slope, r2


def _kl_bits(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 1e-18
    return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))


def _mutual_info_bits(P_given_c: np.ndarray, weights_c: Optional[np.ndarray] = None) -> float:
    n_c = P_given_c.shape[0]
    w = np.full(n_c, 1.0 / n_c) if weights_c is None else np.asarray(weights_c, dtype=float)
    p_bar = w @ P_given_c
    return float(sum(float(w[c]) * _kl_bits(P_given_c[c], p_bar) for c in range(n_c)))


def _run_r25b_part_b1_ghz() -> Dict[str, Any]:
    a0, a1, b0, b1, c0, c1 = sp.symbols("a0 a1 b0 b1 c0 c1", real=True)
    id_expr = sp.expand(
        (a0 * b1 * c1) * (a1 * b0 * c1) * (a1 * b1 * c0) - a0 * b0 * c0 * (a1**2 * b1**2 * c1**2)
    )
    assert id_expr == 0

    prod_4 = sp.expand((-a0 * b0 * c0) * (a0 * b1 * c1) * (a1 * b0 * c1) * (a1 * b1 * c0)).subs(
        {a0**2: 1, a1**2: 1, b0**2: 1, b1**2: 1, c0**2: 1, c1**2: 1}
    )
    assert prod_4 == -1

    lams = list(itertools.product([-1, 1], repeat=6))
    all_ctxs = list(itertools.product([0, 1], repeat=3))
    mermin_ctxs = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    mermin_targets = [-1, 1, 1, 1]

    def eval_abc(lam: Tuple[int, ...], ctx: Tuple[int, int, int]) -> Tuple[int, int, int]:
        la0, la1, lb0, lb1, lc0, lc1 = lam
        return (la0 if ctx[0] == 0 else la1, lb0 if ctx[1] == 0 else lb1, lc0 if ctx[2] == 0 else lc1)

    valid_m = np.zeros((4, 64), dtype=bool)
    for ci, (ctx, targ) in enumerate(zip(mermin_ctxs, mermin_targets)):
        for k, lam in enumerate(lams):
            a, b, c = eval_abc(lam, ctx)
            valid_m[ci, k] = (a * b * c == targ)

    xxx_mask = valid_m[0]
    y_inter_mask = valid_m[1] & valid_m[2] & valid_m[3]
    overlap_mask = xxx_mask & y_inter_mask
    all4_mask = valid_m[0] & valid_m[1] & valid_m[2] & valid_m[3]

    n_xxx = int(np.sum(xxx_mask))
    n_y_inter = int(np.sum(y_inter_mask))
    n_overlap = int(np.sum(overlap_mask))
    n_all4 = int(np.sum(all4_mask))
    assert n_xxx == 32 and n_y_inter == 8 and n_overlap == 0 and n_all4 == 0
    assert all(lams[k][0] * lams[k][2] * lams[k][4] == 1 for k in np.where(y_inter_mask)[0])

    sat_counts = np.sum(valid_m, axis=0)
    assert int(np.sum(sat_counts == 3)) == 32 and int(np.sum(sat_counts == 1)) == 32

    # Shared-Y LP
    N = 192
    c_obj = np.zeros(N)
    c_obj[128:192] = 0.5
    A_eq, b_eq = [], []
    r1 = np.zeros(N)
    r1[0:64] = 1.0
    r2 = np.zeros(N)
    r2[64:128] = 1.0
    A_eq.extend([r1, r2])
    b_eq.extend([1.0, 1.0])
    for k in range(64):
        if not xxx_mask[k]:
            rz = np.zeros(N)
            rz[k] = 1.0
            A_eq.append(rz)
            b_eq.append(0.0)
        if not y_inter_mask[k]:
            rz = np.zeros(N)
            rz[64 + k] = 1.0
            A_eq.append(rz)
            b_eq.append(0.0)
    A_ub, b_ub = [], []
    for k in range(64):
        u1 = np.zeros(N)
        u1[k] = 1.0
        u1[64 + k] = -1.0
        u1[128 + k] = -1.0
        u2 = np.zeros(N)
        u2[k] = -1.0
        u2[64 + k] = 1.0
        u2[128 + k] = -1.0
        A_ub.extend([u1, u2])
        b_ub.extend([0.0, 0.0])
    res_pair = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    assert res_pair.success

    M_sz = 257
    c_m = np.zeros(M_sz)
    c_m[-1] = 1.0
    A_eq2 = [np.pad(row[:128], (0, M_sz - 128)) for row in A_eq]
    A_ub2, b_ub2 = [], []
    for k in range(64):
        u1 = np.zeros(M_sz); u1[k] = 0.75; u1[64 + k] = -0.75; u1[128 + k] = -1.0
        u2 = np.zeros(M_sz); u2[k] = -0.75; u2[64 + k] = 0.75; u2[128 + k] = -1.0
        u3 = np.zeros(M_sz); u3[k] = -0.25; u3[64 + k] = 0.25; u3[192 + k] = -1.0
        u4 = np.zeros(M_sz); u4[k] = 0.25; u4[64 + k] = -0.25; u4[192 + k] = -1.0
        A_ub2.extend([u1, u2, u3, u4])
        b_ub2.extend([0.0, 0.0, 0.0, 0.0])
    rt0 = np.zeros(M_sz); rt0[128:192] = 1.0; rt0[-1] = -1.0
    rt1 = np.zeros(M_sz); rt1[192:256] = 1.0; rt1[-1] = -1.0
    A_ub2.extend([rt0, rt1])
    b_ub2.extend([0.0, 0.0])
    res_bar = linprog(c_m, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq2, b_eq=b_eq, bounds=(0, None), method="highs")
    assert res_bar.success

    shared_y_pairwise_tv = float(res_pair.fun)
    shared_y_max_l1_bar = float(res_bar.fun)
    assert abs(shared_y_pairwise_tv - 1.0) < 1e-12
    assert abs(shared_y_max_l1_bar - 1.5) < 1e-12

    P_shared_4 = np.zeros((4, 64))
    P_shared_4[0, xxx_mask] = 1.0 / n_xxx
    for ci in (1, 2, 3):
        P_shared_4[ci, y_inter_mask] = 1.0 / n_y_inter
    mi_shared_4 = _mutual_info_bits(P_shared_4)
    h2_quarter = -0.25 * math.log2(0.25) - 0.75 * math.log2(0.75)
    assert abs(mi_shared_4 - h2_quarter) < 1e-12

    P_shared_8 = np.zeros((8, 64))
    p_bar_shared = P_shared_4.mean(axis=0)
    for ci, ctx in enumerate(all_ctxs):
        P_shared_8[ci] = P_shared_4[mermin_ctxs.index(ctx)] if ctx in mermin_ctxs else p_bar_shared
    mi_shared_8 = _mutual_info_bits(P_shared_8)
    assert abs(mi_shared_8 - 0.5 * h2_quarter) < 1e-12

    # Unconstrained 4-context LP
    nP = 256
    N_u = 2 * nP + 1
    c_u = np.zeros(N_u); c_u[-1] = 1.0
    A_eq_u, b_eq_u = [], []
    for ci in range(4):
        r = np.zeros(N_u); r[ci * 64 : (ci + 1) * 64] = 1.0
        A_eq_u.append(r); b_eq_u.append(1.0)
        for k in range(64):
            if not valid_m[ci, k]:
                rz = np.zeros(N_u); rz[ci * 64 + k] = 1.0
                A_eq_u.append(rz); b_eq_u.append(0.0)
    A_ub_u, b_ub_u = [], []
    for ci in range(4):
        for k in range(64):
            u1 = np.zeros(N_u)
            for j in range(4):
                u1[j * 64 + k] = -0.25
            u1[ci * 64 + k] += 1.0
            u1[nP + ci * 64 + k] = -1.0
            u2 = np.zeros(N_u)
            for j in range(4):
                u2[j * 64 + k] = 0.25
            u2[ci * 64 + k] -= 1.0
            u2[nP + ci * 64 + k] = -1.0
            A_ub_u.extend([u1, u2]); b_ub_u.extend([0.0, 0.0])
        rt = np.zeros(N_u); rt[nP + ci * 64 : nP + (ci + 1) * 64] = 1.0; rt[-1] = -1.0
        A_ub_u.append(rt); b_ub_u.append(0.0)
    res_bar_u = linprog(c_u, A_ub=A_ub_u, b_ub=b_ub_u, A_eq=A_eq_u, b_eq=b_eq_u, bounds=(0, None), method="highs")
    assert res_bar_u.success

    pairs_4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    M_tv = nP + 6 * 64 + 1
    c_tv = np.zeros(M_tv); c_tv[-1] = 1.0
    A_eq_tv = [np.pad(r[:nP], (0, M_tv - nP)) for r in A_eq_u]
    A_ub_tv, b_ub_tv = [], []
    for pi, (i, j) in enumerate(pairs_4):
        for k in range(64):
            u1 = np.zeros(M_tv); u1[i * 64 + k] = 1.0; u1[j * 64 + k] = -1.0; u1[nP + pi * 64 + k] = -1.0
            u2 = np.zeros(M_tv); u2[i * 64 + k] = -1.0; u2[j * 64 + k] = 1.0; u2[nP + pi * 64 + k] = -1.0
            A_ub_tv.extend([u1, u2]); b_ub_tv.extend([0.0, 0.0])
        rt = np.zeros(M_tv); rt[nP + pi * 64 : nP + (pi + 1) * 64] = 0.5; rt[-1] = -1.0
        A_ub_tv.append(rt); b_ub_tv.append(0.0)
    res_tv_u = linprog(c_tv, A_ub=A_ub_tv, b_ub=b_ub_tv, A_eq=A_eq_tv, b_eq=b_eq_u, bounds=(0, None), method="highs")
    assert res_tv_u.success

    uncon_max_l1_bar = float(res_bar_u.fun)
    uncon_max_pair_tv = float(res_tv_u.fun)
    assert abs(uncon_max_l1_bar - 0.5) < 1e-12
    assert abs(uncon_max_pair_tv - 1.0 / 3.0) < 1e-12

    def blahut_arimoto_min_mi(supp_mask: np.ndarray, n_restarts: int = 6, iters: int = 400) -> float:
        rng_ba = np.random.default_rng(12345)
        n_l = supp_mask.shape[1]
        best_mi = 1e9
        for _ in range(n_restarts):
            q = rng_ba.dirichlet(np.ones(n_l))
            for _ in range(iters):
                P = q[None, :] * supp_mask
                P /= P.sum(axis=1, keepdims=True)
                q = P.mean(axis=0)
            best_mi = min(best_mi, _mutual_info_bits(P))
        return float(best_mi)

    supp_4 = valid_m.astype(float)
    supp_8 = np.ones((8, 64), dtype=float)
    for ci, ctx in enumerate(all_ctxs):
        if ctx in mermin_ctxs:
            supp_8[ci] = valid_m[mermin_ctxs.index(ctx)].astype(float)

    mi_uncon_4_num = blahut_arimoto_min_mi(supp_4)
    mi_uncon_8_num = blahut_arimoto_min_mi(supp_8)
    mi_uncon_4_exact = 2.0 - math.log2(3.0)
    mi_uncon_8_exact = 1.0 - 0.5 * math.log2(3.0)
    assert abs(mi_uncon_4_num - mi_uncon_4_exact) < 1e-9
    assert abs(mi_uncon_8_num - mi_uncon_8_exact) < 1e-9

    G_idx = np.where(sat_counts == 3)[0]
    assert len(G_idx) == 32
    W_pin = np.ones((8, 32), dtype=float)
    for ci, ctx in enumerate(all_ctxs):
        if ctx in mermin_ctxs:
            W_pin[ci] = valid_m[mermin_ctxs.index(ctx), G_idx].astype(float)

    A_mat = np.array([[eval_abc(lams[k], ctx)[0] for k in G_idx] for ctx in all_ctxs], dtype=float)
    B_mat = np.array([[eval_abc(lams[k], ctx)[1] for k in G_idx] for ctx in all_ctxs], dtype=float)
    C_mat = np.array([[eval_abc(lams[k], ctx)[2] for k in G_idx] for ctx in all_ctxs], dtype=float)

    def eval_ghz_model(mu: np.ndarray) -> Dict[str, float]:
        P = W_pin * mu[None, :]
        P /= P.sum(axis=1, keepdims=True)
        e3 = {all_ctxs[ci]: float(P[ci] @ (A_mat[ci] * B_mat[ci] * C_mat[ci])) for ci in range(8)}
        m3 = e3[(0, 1, 1)] + e3[(1, 0, 1)] + e3[(1, 1, 0)] - e3[(0, 0, 0)]
        max_1body_bias = 0.0
        sig_1body = 0.0
        for party, mat in [(0, A_mat), (1, B_mat), (2, C_mat)]:
            for s_val in (0, 1):
                idxs = [ci for ci, c in enumerate(all_ctxs) if c[party] == s_val]
                vals = [float(P[ci] @ mat[ci]) for ci in idxs]
                max_1body_bias = max(max_1body_bias, max(abs(v) for v in vals))
                sig_1body = max(sig_1body, max(vals) - min(vals))
        max_2body_bias = 0.0
        sig_2body = 0.0
        for p1, p2, m1, m2 in [(0, 1, A_mat, B_mat), (0, 2, A_mat, C_mat), (1, 2, B_mat, C_mat)]:
            for s1 in (0, 1):
                for s2 in (0, 1):
                    idxs = [ci for ci, c in enumerate(all_ctxs) if c[p1] == s1 and c[p2] == s2]
                    vals = [float(P[ci] @ (m1[ci] * m2[ci])) for ci in idxs]
                    max_2body_bias = max(max_2body_bias, max(abs(v) for v in vals))
                    sig_2body = max(sig_2body, max(vals) - min(vals))
        return {
            "M3": m3,
            "max_1body_bias": max_1body_bias,
            "max_2body_bias": max_2body_bias,
            "sig_1body": sig_1body,
            "sig_2body": sig_2body,
            "sig_total": max(sig_1body, sig_2body),
        }

    mu0 = np.full(32, 1.0 / 32.0)
    base_ghz = eval_ghz_model(mu0)
    assert abs(base_ghz["M3"] - 4.0) < 1e-14 and base_ghz["sig_total"] < 1e-14

    rng = np.random.default_rng(202601)
    eps_grid = np.array([0.01, 0.05, 0.20], dtype=float)
    n_draws = 50
    sig_detected_count = 0
    r2_list: List[float] = []
    slope_list: List[float] = []
    sig_at_005: List[float] = []

    for _ in range(n_draws):
        eta = rng.normal(size=32)
        eta -= float(np.mean(eta))
        eta /= float(np.linalg.norm(eta))
        vals = np.array([eval_ghz_model(mu0 * (1.0 + e * eta))["sig_total"] for e in eps_grid])
        slope, r2 = _linear_origin_r2(eps_grid, vals)
        r2_list.append(r2)
        slope_list.append(slope)
        sig_at_005.append(float(vals[1]))
        if float(vals[1]) > 1e-6:
            sig_detected_count += 1

    assert sig_detected_count == n_draws and min(r2_list) > 0.9999

    # Quantum 3-qubit GHZ (DIAGNOSTIC_COMPARISON_MODEL) with precomputed projectors
    ket_ghz = np.zeros(8, dtype=complex)
    ket_ghz[0] = 1.0 / math.sqrt(2.0)
    ket_ghz[7] = -1.0 / math.sqrt(2.0)
    rho_ghz = np.outer(ket_ghz, ket_ghz.conj())

    pauli_X = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_I = np.eye(2, dtype=complex)
    ops_1q = [pauli_X, pauli_Y]
    proj_1q = [[0.5 * (pauli_I + s * op) for s in (1, -1)] for op in ops_1q]

    op3_pre = {ctx: np.kron(np.kron(ops_1q[ctx[0]], ops_1q[ctx[1]]), ops_1q[ctx[2]]) for ctx in all_ctxs}
    proj3_pre = {
        ctx: np.array(
            [
                [
                    [np.kron(np.kron(proj_1q[ctx[0]][ia], proj_1q[ctx[1]][ib]), proj_1q[ctx[2]][ic]) for ic in range(2)]
                    for ib in range(2)
                ]
                for ia in range(2)
            ]
        )
        for ctx in all_ctxs
    }

    def eval_quantum_ghz(rho: np.ndarray) -> Tuple[float, float]:
        rho_T = rho.T
        exp3 = {ctx: float(np.real(np.sum(rho_T * op3_pre[ctx]))) for ctx in all_ctxs}
        probs_ctx = {ctx: np.real(np.einsum("ijkab,ab->ijk", proj3_pre[ctx], rho_T)) for ctx in all_ctxs}
        m3 = exp3[(0, 1, 1)] + exp3[(1, 0, 1)] + exp3[(1, 1, 0)] - exp3[(0, 0, 0)]
        max_sig = 0.0
        for x in (0, 1):
            margs = [probs_ctx[(x, y, z)].sum(axis=(1, 2)) for y in (0, 1) for z in (0, 1)]
            max_sig = max(max_sig, max(float(np.max(np.abs(m - margs[0]))) for m in margs))
        for y in (0, 1):
            margs = [probs_ctx[(x, y, z)].sum(axis=(0, 2)) for x in (0, 1) for z in (0, 1)]
            max_sig = max(max_sig, max(float(np.max(np.abs(m - margs[0]))) for m in margs))
        for z in (0, 1):
            margs = [probs_ctx[(x, y, z)].sum(axis=(0, 1)) for x in (0, 1) for y in (0, 1)]
            max_sig = max(max_sig, max(float(np.max(np.abs(m - margs[0]))) for m in margs))
        for x in (0, 1):
            for y in (0, 1):
                max_sig = max(max_sig, float(np.max(np.abs(probs_ctx[(x, y, 0)].sum(axis=2) - probs_ctx[(x, y, 1)].sum(axis=2)))))
        for x in (0, 1):
            for z in (0, 1):
                max_sig = max(max_sig, float(np.max(np.abs(probs_ctx[(x, 0, z)].sum(axis=1) - probs_ctx[(x, 1, z)].sum(axis=1)))))
        for y in (0, 1):
            for z in (0, 1):
                max_sig = max(max_sig, float(np.max(np.abs(probs_ctx[(0, y, z)].sum(axis=0) - probs_ctx[(1, y, z)].sum(axis=0)))))
        return m3, max_sig

    q_m3_base, q_sig_base = eval_quantum_ghz(rho_ghz)
    assert abs(q_m3_base - 4.0) < 1e-14 and q_sig_base < 1e-15

    q_max_sig_pert = 0.0
    for _ in range(n_draws):
        G = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        rho_rand = G @ G.conj().T
        rho_rand /= float(np.real(np.trace(rho_rand)))
        for e in eps_grid:
            _, s_val = eval_quantum_ghz((1.0 - e) * rho_ghz + e * rho_rand)
            q_max_sig_pert = max(q_max_sig_pert, s_val)
    assert q_max_sig_pert < 1e-15

    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.67",
        "sympy_product_identity_residual": int(id_expr),
        "sympy_4ctx_sign_product": int(prod_4),
        "n_strategies_total": 64,
        "n_xxx_valid": n_xxx,
        "n_xyy_yxy_yyx_intersection": n_y_inter,
        "n_overlap_xxx_with_y_intersection": n_overlap,
        "n_satisfying_all_4_mermin": n_all4,
        "shared_y_bipartition_bounds": {
            "pairwise_tv_xxx_vs_y_inter_lp": shared_y_pairwise_tv,
            "max_l1_from_pbar_lp": shared_y_max_l1_bar,
            "I_4ctx_exact_H2_quarter_bits": mi_shared_4,
            "I_8ctx_bits": mi_shared_8,
        },
        "global_unconstrained_bounds": {
            "min_max_l1_from_pbar_4ctx_lp": uncon_max_l1_bar,
            "min_max_pairwise_tv_4ctx_lp": uncon_max_pair_tv,
            "min_I_4ctx_exact_bits": mi_uncon_4_exact,
            "min_I_4ctx_blahut_arimoto_bits": mi_uncon_4_num,
            "min_I_8ctx_exact_bits": mi_uncon_8_exact,
            "min_I_8ctx_blahut_arimoto_bits": mi_uncon_8_num,
        },
        "fine_tuned_classical_ghz_baseline": base_ghz,
        "classical_wood_spekkens_perturbation_sweep": {
            "n_draws": n_draws,
            "eps_grid": eps_grid.tolist(),
            "signaling_detected_count": sig_detected_count,
            "signaling_fraction": sig_detected_count / n_draws,
            "min_linear_r2": float(min(r2_list)),
            "median_linear_r2": float(np.median(r2_list)),
            "median_slope": float(np.median(slope_list)),
            "median_sig_at_eps_005": float(np.median(sig_at_005)),
        },
        "quantum_3qubit_ghz_benchmark": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "M3_baseline": q_m3_base,
            "signaling_baseline": q_sig_base,
            "max_signaling_over_50_draws_all_eps": q_max_sig_pert,
        },
    }


def _run_r25b_part_b2_swapping() -> Dict[str, Any]:
    theta_A, theta_C = sp.symbols("theta_A theta_C", real=True)
    mu1 = sp.symbols("mu1_0 mu1_1", positive=True)
    mu2 = sp.symbols("mu2_0 mu2_1", positive=True)
    w_bsm = [[sp.Symbol(f"W_{i}_{j}", nonnegative=True) for j in range(2)] for i in range(2)]
    pA = [sp.Function(f"pA_{i}")(theta_A) for i in range(2)]
    pC = [sp.Function(f"pC_{j}")(theta_C) for j in range(2)]

    P_m = sp.Integer(0)
    for i in range(2):
        for j in range(2):
            for a_idx in range(2):
                wa = pA[i] if a_idx == 0 else (1 - pA[i])
                for c_idx in range(2):
                    wc = pC[j] if c_idx == 0 else (1 - pC[j])
                    P_m += mu1[i] * mu2[j] * w_bsm[i][j] * wa * wc
    P_m_simp = sp.simplify(P_m)
    dPm_dA = sp.simplify(sp.diff(P_m_simp, theta_A))
    dPm_dC = sp.simplify(sp.diff(P_m_simp, theta_C))
    assert dPm_dA == 0 and dPm_dC == 0

    for i in range(2):
        for j in range(2):
            num_ij = sp.Integer(0)
            for a_idx in range(2):
                wa = pA[i] if a_idx == 0 else (1 - pA[i])
                for c_idx in range(2):
                    wc = pC[j] if c_idx == 0 else (1 - pC[j])
                    num_ij += mu1[i] * mu2[j] * w_bsm[i][j] * wa * wc
            post_ij = sp.simplify(num_ij / P_m_simp)
            assert sp.simplify(sp.diff(post_ij, theta_A)) == 0
            assert sp.simplify(sp.diff(post_ij, theta_C)) == 0

    lam_2 = list(itertools.product([-1, 1], repeat=2))
    bell_signs = [
        [1, 1, 1, -1],
        [1, 1, -1, 1],
        [-1, -1, 1, -1],
        [-1, -1, -1, 1],
    ]
    assert np.all(np.sum(bell_signs, axis=0) == 0)

    S_chsh_scores = np.zeros((4, 16), dtype=float)
    for m in range(4):
        s00, s01, s10, s11 = bell_signs[m]
        for idx, (l1, l2) in enumerate(itertools.product(lam_2, lam_2)):
            S_chsh_scores[m, idx] = s00 * l1[0] * l2[0] + s01 * l1[0] * l2[1] + s10 * l1[1] * l2[0] + s11 * l1[1] * l2[1]

    c_chsh_lp = -(1.0 / 16.0) * S_chsh_scores.reshape(-1)
    A_eq_c, b_eq_c = [], []
    for idx in range(16):
        row = np.zeros(64)
        for m in range(4):
            row[m * 16 + idx] = 1.0
        A_eq_c.append(row); b_eq_c.append(1.0)
    for m in range(4):
        row = np.zeros(64)
        row[m * 16 : (m + 1) * 16] = 1.0 / 16.0
        A_eq_c.append(row); b_eq_c.append(0.25)
    res_chsh_global = linprog(c_chsh_lp, A_eq=A_eq_c, b_eq=b_eq_c, bounds=(0, 1), method="highs")
    assert res_chsh_global.success
    global_max_chsh_avg = float(-res_chsh_global.fun)
    assert abs(global_max_chsh_avg - 2.0) < 1e-12

    renou_plane_signs = [(+1, +1, -1), (+1, -1, +1), (-1, +1, +1), (-1, -1, -1)]
    lam_A3 = np.array(list(itertools.product([-1, 1], repeat=3)), dtype=float)
    lam_C6 = np.array(list(itertools.product([-1, 1], repeat=6)), dtype=float)
    s12_mat = np.outer(lam_A3[:, 0], lam_C6[:, 0] + lam_C6[:, 1]) + np.outer(lam_A3[:, 1], lam_C6[:, 0] - lam_C6[:, 1])
    s13_mat = np.outer(lam_A3[:, 0], lam_C6[:, 2] + lam_C6[:, 3]) + np.outer(lam_A3[:, 2], lam_C6[:, 2] - lam_C6[:, 3])
    s23_mat = np.outer(lam_A3[:, 1], lam_C6[:, 4] + lam_C6[:, 5]) + np.outer(lam_A3[:, 2], lam_C6[:, 4] - lam_C6[:, 5])
    T_scores = np.zeros((4, 512), dtype=float)
    for m, (sg12, sg13, sg23) in enumerate(renou_plane_signs):
        T_scores[m] = (sg12 * s12_mat + sg13 * s13_mat + sg23 * s23_mat).reshape(-1)
    assert float(np.max(np.abs(T_scores))) == 6.0

    n_vars_r = 4 * 512
    c_renou = -(1.0 / 512.0) * T_scores.reshape(-1)
    A_eq_r = lil_matrix((512 + 4, n_vars_r), dtype=float)
    b_eq_r = np.zeros(512 + 4, dtype=float)
    for idx in range(512):
        for m in range(4):
            A_eq_r[idx, m * 512 + idx] = 1.0
        b_eq_r[idx] = 1.0
    for m in range(4):
        A_eq_r[512 + m, m * 512 : (m + 1) * 512] = 1.0 / 512.0
        b_eq_r[512 + m] = 0.25
    res_renou_uniform = linprog(c_renou, A_eq=A_eq_r.tocsc(), b_eq=b_eq_r, bounds=(0, 1), method="highs")
    assert res_renou_uniform.success
    global_max_renou_T_uniform = float(-res_renou_uniform.fun)
    assert abs(global_max_renou_T_uniform - 4.0) < 1e-12

    c_renou_arb = -T_scores.reshape(-1)
    A_eq_arb = lil_matrix((4, n_vars_r), dtype=float)
    b_eq_arb = np.full(4, 0.25, dtype=float)
    for m in range(4):
        A_eq_arb[m, m * 512 : (m + 1) * 512] = 1.0
    res_renou_arb = linprog(c_renou_arb, A_eq=A_eq_arb.tocsc(), b_eq=b_eq_arb, bounds=(0, 1), method="highs")
    assert res_renou_arb.success
    global_max_renou_T = float(-res_renou_arb.fun)
    assert abs(global_max_renou_T - 6.0) < 1e-12

    rng = np.random.default_rng(202602)
    max_S_random_bsm = 0.0
    max_T_random_bsm = 0.0
    max_neg_mass = 0.0

    W_opt_chsh = np.zeros((4, 16), dtype=float)
    branch_counts_c = [0, 0, 0, 0]
    for idx in range(16):
        s0 = S_chsh_scores[0, idx] > 0
        s1 = S_chsh_scores[1, idx] > 0
        m_pick = 0 if (s0 and s1) else (2 if s0 else (1 if s1 else 3))
        assert abs(S_chsh_scores[m_pick, idx] - 2.0) < 1e-12
        W_opt_chsh[m_pick, idx] = 1.0
        branch_counts_c[m_pick] += 1
    assert branch_counts_c == [4, 4, 4, 4]

    W_opt_renou = np.zeros((4, 512), dtype=float)
    branch_counts_r = [0, 0, 0, 0]
    for idx in range(512):
        max_sc = float(np.max(T_scores[:, idx]))
        cands = [m for m in range(4) if abs(T_scores[m, idx] - max_sc) < 1e-12]
        m_pick = min(cands, key=lambda m: branch_counts_r[m])
        W_opt_renou[m_pick, idx] = 1.0
        branch_counts_r[m_pick] += 1
    assert all(c > 0 for c in branch_counts_r)

    for W_c in [W_opt_chsh] + [rng.dirichlet(np.ones(4), size=16).T for _ in range(20)]:
        for m in range(4):
            post = W_c[m] / float(np.sum(W_c[m]))
            max_neg_mass = max(max_neg_mass, float(np.sum(np.maximum(0.0, -post))))
            max_S_random_bsm = max(max_S_random_bsm, abs(float(post @ S_chsh_scores[m])))
    for W_r in [W_opt_renou] + [rng.dirichlet(np.ones(4), size=512).T for _ in range(20)]:
        T_val = 0.0
        for m in range(4):
            pm = float(np.sum(W_r[m])) / 512.0
            post = W_r[m] / float(np.sum(W_r[m]))
            max_neg_mass = max(max_neg_mass, float(np.sum(np.maximum(0.0, -post))))
            T_val += pm * float(post @ T_scores[m])
        max_T_random_bsm = max(max_T_random_bsm, abs(T_val))
    assert max_S_random_bsm <= 2.0 + 1e-12 and max_T_random_bsm <= 6.0 + 1e-12 and max_neg_mass == 0.0

    # Case 2: Selective retrocausal W-zigzag outer pins & delayed-choice T_1 > T_2
    pairs_16 = list(itertools.product(lam_2, lam_2))
    a_tbl = np.array([[p[0][0], p[0][1]] for p in pairs_16], dtype=float)
    c_tbl = np.array([[p[1][0], p[1][1]] for p in pairs_16], dtype=float)
    a0a1 = a_tbl[:, 0] * a_tbl[:, 1]
    c0c1 = c_tbl[:, 0] * c_tbl[:, 1]
    kappa = 0.15

    def eval_w_zigzag(mu_joint_in: np.ndarray, eta_bsm: np.ndarray) -> Dict[str, Any]:
        mu_joint = np.asarray(mu_joint_in, dtype=float).reshape(-1).copy()
        mu_joint /= float(np.sum(mu_joint))
        P_AC_bsm = np.zeros((2, 2, 2, 2), dtype=float)
        P_AC_zsep = np.zeros((2, 2, 2, 2), dtype=float)
        E_bsm_branch = np.zeros((4, 2, 2), dtype=float)
        E_zsep_branch = np.zeros((4, 2, 2), dtype=float)
        min_weight = 1e9

        for thA in (0, 1):
            for thC in (0, 1):
                sg_idx = 2 * thA + thC
                ac = a_tbl[:, thA] * c_tbl[:, thC]
                parity_factor = (-1.0) ** (thA * thC)
                W_m = np.zeros((4, 16), dtype=float)
                for m in range(4):
                    t_m = bell_signs[m][sg_idx]
                    W_m[m] = eta_bsm[m] * (
                        1.0 + (1.0 / math.sqrt(2.0)) * t_m * ac + kappa * parity_factor * 0.5 * (a0a1 + c0c1)
                    )
                min_weight = min(min_weight, float(np.min(W_m)))
                joint_m = W_m * mu_joint[None, :]
                joint_m /= float(np.sum(joint_m))

                for m in range(4):
                    pm = float(np.sum(joint_m[m]))
                    E_bsm_branch[m, thA, thC] = float((joint_m[m] / pm) @ ac)

                p_lam_bsm = np.sum(joint_m, axis=0)
                for ia, av in enumerate((1, -1)):
                    for ic, cv in enumerate((1, -1)):
                        mask = (a_tbl[:, thA] == av) & (c_tbl[:, thC] == cv)
                        P_AC_bsm[thA, thC, ia, ic] = float(np.sum(p_lam_bsm[mask]))
                        P_AC_zsep[thA, thC, ia, ic] = float(np.sum(mu_joint[mask]))

                for bi, (b1v, b2v) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
                    mask_b = (a_tbl[:, 0] == b1v) & (c_tbl[:, 0] == b2v)
                    pb = float(np.sum(mu_joint[mask_b]))
                    if pb > 1e-15:
                        E_zsep_branch[bi, thA, thC] = float((mu_joint[mask_b] / pb) @ ac[mask_b])

        S_bsm = [
            float(
                bell_signs[m][0] * E_bsm_branch[m, 0, 0]
                + bell_signs[m][1] * E_bsm_branch[m, 0, 1]
                + bell_signs[m][2] * E_bsm_branch[m, 1, 0]
                + bell_signs[m][3] * E_bsm_branch[m, 1, 1]
            )
            for m in range(4)
        ]
        S_zsep = [
            abs(
                float(
                    E_zsep_branch[bi, 0, 0]
                    + E_zsep_branch[bi, 0, 1]
                    + E_zsep_branch[bi, 1, 0]
                    - E_zsep_branch[bi, 1, 1]
                )
            )
            for bi in range(4)
        ]
        return {
            "min_W_weight": min_weight,
            "S_bsm_branches": S_bsm,
            "S_zsep_branches": S_zsep,
            "delta_P_AC_mode_B": float(np.max(np.abs(P_AC_bsm - P_AC_zsep))),
        }

    mu_u4 = np.full(4, 0.25)
    mu_u16 = np.full(16, 1.0 / 16.0)
    eta_u4 = np.full(4, 0.25)
    base_wz = eval_w_zigzag(mu_u16, eta_u4)
    tsirelson = 2.0 * math.sqrt(2.0)
    assert base_wz["min_W_weight"] > 0.0
    assert all(abs(abs(s) - tsirelson) < 1e-12 for s in base_wz["S_bsm_branches"])
    assert all(s <= 2.0 + 1e-12 for s in base_wz["S_zsep_branches"])
    assert base_wz["delta_P_AC_mode_B"] < 1e-15

    eps_grid = np.array([0.01, 0.05, 0.20], dtype=float)
    n_draws = 50

    bsm_sig_count, bsm_r2s, bsm_d005 = 0, [], []
    for _ in range(n_draws):
        delta = rng.normal(size=4); delta -= float(np.mean(delta)); delta /= float(np.linalg.norm(delta))
        vals = np.array([eval_w_zigzag(mu_u16, eta_u4 * (1.0 + e * delta))["delta_P_AC_mode_B"] for e in eps_grid])
        _, r2 = _linear_origin_r2(eps_grid, vals)
        bsm_r2s.append(r2); bsm_d005.append(float(vals[1]))
        if float(vals[1]) > 1e-6:
            bsm_sig_count += 1
    assert bsm_sig_count == n_draws and min(bsm_r2s) > 0.9999

    src_sig_count, src_r2s, src_d005 = 0, [], []
    for _ in range(n_draws):
        xi = rng.normal(size=16); xi -= float(np.mean(xi)); xi /= float(np.linalg.norm(xi))
        vals = np.array([eval_w_zigzag(mu_u16 * (1.0 + e * xi), eta_u4)["delta_P_AC_mode_B"] for e in eps_grid])
        _, r2 = _linear_origin_r2(eps_grid, vals)
        src_r2s.append(r2); src_d005.append(float(vals[1]))
        if float(vals[1]) > 1e-6:
            src_sig_count += 1
    assert src_sig_count == n_draws and min(src_r2s) > 0.9999

    src1_sig_count, src1_r2s, src1_d005 = 0, [], []
    for _ in range(n_draws):
        xi1 = rng.normal(size=4); xi1 -= float(np.mean(xi1)); xi1 /= float(np.linalg.norm(xi1))
        vals = np.array(
            [eval_w_zigzag(np.outer(mu_u4 * (1.0 + e * xi1), mu_u4), eta_u4)["delta_P_AC_mode_B"] for e in eps_grid]
        )
        _, r2 = _linear_origin_r2(eps_grid, vals)
        src1_r2s.append(r2); src1_d005.append(float(vals[1]))
        if float(vals[1]) > 1e-6:
            src1_sig_count += 1
    assert src1_sig_count == n_draws and float(np.median(src1_r2s)) > 0.9999 and min(src1_r2s) > 0.9995

    # Quantum 4-qubit SK CTP Benchmark (DIAGNOSTIC_COMPARISON_MODEL) using exact tensor contractions
    ket0 = np.array([1.0, 0.0], dtype=complex)
    ket1 = np.array([0.0, 1.0], dtype=complex)
    psi_minus = (np.kron(ket0, ket1) - np.kron(ket1, ket0)) / math.sqrt(2.0)
    rho_sing = np.outer(psi_minus, psi_minus.conj())

    bell_kets = [
        (np.kron(ket0, ket0) + np.kron(ket1, ket1)) / math.sqrt(2.0),
        (np.kron(ket0, ket0) - np.kron(ket1, ket1)) / math.sqrt(2.0),
        (np.kron(ket0, ket1) + np.kron(ket1, ket0)) / math.sqrt(2.0),
        (np.kron(ket0, ket1) - np.kron(ket1, ket0)) / math.sqrt(2.0),
    ]
    P_bell_B = np.array([np.outer(k, k.conj()) for k in bell_kets])  # (4, 4, 4)
    z_kets = [np.kron(a, b) for a in (ket0, ket1) for b in (ket0, ket1)]
    P_zsep_B = np.array([np.outer(k, k.conj()) for k in z_kets])  # (4, 4, 4)

    pauli_Z = np.array([[1, 0], [0, -1]], dtype=complex)
    pauli_X = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_I = np.eye(2, dtype=complex)
    A_ops_arr = np.array([pauli_Z, pauli_X])  # (2, 2, 2)
    C_ops_arr = np.array([(pauli_Z + pauli_X) / math.sqrt(2.0), (pauli_Z - pauli_X) / math.sqrt(2.0)])
    A_proj_arr = np.array([[0.5 * (pauli_I + s * op) for s in (1, -1)] for op in A_ops_arr])  # (2, 2, 2, 2)
    C_proj_arr = np.array([[0.5 * (pauli_I + s * op) for s in (1, -1)] for op in C_ops_arr])

    def eval_quantum_sk_swap(rho1: np.ndarray, rho2: np.ndarray, bsm_povm: np.ndarray) -> Tuple[List[float], float]:
        # rho4 = rho1_{A,B1} (x) rho2_{B2,C} reshaped as (A, B, C; A', B', C') with B=(B1,B2) of dim 4
        r4 = np.kron(rho1, rho2).reshape(2, 4, 2, 2, 4, 2)
        # Contract over B for each POVM element m: rho_AC_m[m, a, c, a', c'] = sum_{b,b'} r4[a,b,c,a',b',c'] E_m[b', b]
        rho_AC_bsm_sum = np.einsum("abcxyz,myb->acxz", r4, bsm_povm)
        rho_AC_zsep_sum = np.einsum("abcxyz,myb->acxz", r4, P_zsep_B)
        P_AC_bsm = np.real(np.einsum("acxz,tixa,ujzc->tuij", rho_AC_bsm_sum, A_proj_arr, C_proj_arr))
        P_AC_zsep = np.real(np.einsum("acxz,tixa,ujzc->tuij", rho_AC_zsep_sum, A_proj_arr, C_proj_arr))
        delta_p = float(np.max(np.abs(P_AC_bsm - P_AC_zsep)))

        rho_AC_m = np.einsum("abcxyz,myb->macxz", r4, bsm_povm)
        pm_arr = np.real(np.einsum("macac->m", rho_AC_m))
        corr_m = np.real(np.einsum("macxz,txa,uzc->mtu", rho_AC_m, A_ops_arr, C_ops_arr)) / pm_arr[:, None, None]
        S_qm = [
            float(
                bell_signs[m][0] * corr_m[m, 0, 0]
                + bell_signs[m][1] * corr_m[m, 0, 1]
                + bell_signs[m][2] * corr_m[m, 1, 0]
                + bell_signs[m][3] * corr_m[m, 1, 1]
            )
            for m in range(4)
        ]
        return S_qm, delta_p

    q_S_base, q_delta_base = eval_quantum_sk_swap(rho_sing, rho_sing, P_bell_B)
    assert all(abs(abs(s) - tsirelson) < 1e-14 for s in q_S_base) and q_delta_base < 1e-15

    q_max_delta_pert = 0.0
    eye4_c = np.eye(4, dtype=complex)
    for _ in range(n_draws):
        G1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        r1 = G1 @ G1.conj().T; r1 /= float(np.real(np.trace(r1)))
        G2 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        r2 = G2 @ G2.conj().T; r2 /= float(np.real(np.trace(r2)))
        w_noise = rng.dirichlet(np.ones(4))
        for e in eps_grid:
            rho1_e = (1.0 - e) * rho_sing + e * r1
            rho2_e = (1.0 - e) * rho_sing + e * r2
            noisy_povm = np.array([(1.0 - e) * P_bell_B[m] + e * float(w_noise[m]) * eye4_c for m in range(4)])
            assert float(np.max(np.abs(np.sum(noisy_povm, axis=0) - eye4_c))) < 1e-14
            _, d_q = eval_quantum_sk_swap(rho1_e, rho2_e, noisy_povm)
            q_max_delta_pert = max(q_max_delta_pert, d_q)
    assert q_max_delta_pert < 1e-15

    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.67",
        "case1_unselective_outer_detectors": {
            "sympy_dPm_dthetaA": int(dPm_dA),
            "sympy_dPm_dthetaC": int(dPm_dC),
            "sympy_all_posterior_setting_derivs_zero": True,
            "global_highs_lp_max_CHSH_S": global_max_chsh_avg,
            "global_highs_lp_max_Renou_T_arbitrary_prior": global_max_renou_T,
            "global_highs_lp_max_Renou_T_uniform_prior": global_max_renou_T_uniform,
            "random_plus_opt_bsm_max_CHSH_S": max_S_random_bsm,
            "random_plus_opt_bsm_max_Renou_T": max_T_random_bsm,
            "posterior_negative_mass_N_minus": max_neg_mass,
        },
        "case2_retrocausal_w_zigzag_delayed_choice": {
            "baseline_eps0": base_wz,
            "bsm_efficiency_perturbation_sweep": {
                "n_draws": n_draws,
                "eps_grid": eps_grid.tolist(),
                "signaling_detected_count": bsm_sig_count,
                "signaling_fraction": bsm_sig_count / n_draws,
                "min_linear_r2": float(min(bsm_r2s)),
                "median_linear_r2": float(np.median(bsm_r2s)),
                "median_delta_P_AC_at_eps_005": float(np.median(bsm_d005)),
            },
            "source_prior_perturbation_sweep": {
                "n_draws": n_draws,
                "eps_grid": eps_grid.tolist(),
                "signaling_detected_count": src_sig_count,
                "signaling_fraction": src_sig_count / n_draws,
                "min_linear_r2": float(min(src_r2s)),
                "median_linear_r2": float(np.median(src_r2s)),
                "median_delta_P_AC_at_eps_005": float(np.median(src_d005)),
            },
            "independent_source1_prior_perturbation_sweep": {
                "n_draws": n_draws,
                "eps_grid": eps_grid.tolist(),
                "signaling_detected_count": src1_sig_count,
                "signaling_fraction": src1_sig_count / n_draws,
                "min_linear_r2": float(min(src1_r2s)),
                "median_linear_r2": float(np.median(src1_r2s)),
                "median_delta_P_AC_at_eps_005": float(np.median(src1_d005)),
            },
        },
        "quantum_4qubit_sk_ctp_benchmark": {
            "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
            "S_AC_branches_baseline": q_S_base,
            "Renou_T_complex_QM": 6.0 * math.sqrt(2.0),
            "delta_P_AC_mode_B_baseline": q_delta_base,
            "max_delta_P_AC_over_50_draws_all_eps": q_max_delta_pert,
        },
    }


def _run_r25b_part_b3_kl_arrow() -> Dict[str, Any]:
    w0, w1 = sp.symbols("w0 w1", positive=True)
    p00, p01, p10, p11 = sp.symbols("p00 p01 p10 p11", positive=True)
    q0, q1 = sp.symbols("q0 q1", positive=True)
    pb0 = w0 * p00 + w1 * p10
    pb1 = w0 * p01 + w1 * p11

    E_kl = w0 * (p00 * sp.log(p00 / q0) + p01 * sp.log(p01 / q1)) + w1 * (p10 * sp.log(p10 / q0) + p11 * sp.log(p11 / q1))
    I_mut = w0 * (p00 * sp.log(p00 / pb0) + p01 * sp.log(p01 / pb1)) + w1 * (p10 * sp.log(p10 / pb0) + p11 * sp.log(p11 / pb1))
    kl_bar = pb0 * sp.log(pb0 / q0) + pb1 * sp.log(pb1 / q1)
    sympy_kl_res = sp.simplify(sp.expand_log(E_kl - I_mut - kl_bar, force=True))
    assert sympy_kl_res == 0

    x_sym = sp.Symbol("x", positive=True)
    f_gibbs = x_sym * sp.log(x_sym) - x_sym + 1
    assert sp.simplify(f_gibbs.subs(x_sym, 1)) == 0
    assert sp.simplify(sp.diff(f_gibbs, x_sym).subs(x_sym, 1)) == 0
    f_gibbs_d2 = sp.simplify(sp.diff(f_gibbs, x_sym, 2))
    assert f_gibbs_d2 == 1 / x_sym

    hall_strategies = [
        (+1, -1, -1, +1), (-1, +1, +1, -1),
        (+1, +1, +1, -1), (-1, -1, -1, +1),
        (+1, -1, +1, +1), (-1, +1, -1, -1),
        (+1, +1, +1, +1), (-1, -1, -1, -1),
    ]
    chsh_settings = [(0, 0), (0, 1), (1, 0), (1, 1)]
    chsh_signs = [1, 1, 1, -1]
    for idx, (a0v, a1v, b0v, b1v) in enumerate(hall_strategies):
        k = idx // 2
        terms = [a0v * b0v, a0v * b1v, a1v * b0v, -a1v * b1v]
        assert sum(terms) == 2 and terms[k] == -1

    p_flip = 0.16
    K = np.zeros((8, 8), dtype=float)
    for i in range(8):
        K[i, i] = 1.0 - 3.0 * p_flip
        for bit in range(3):
            K[i, i ^ (1 << bit)] = p_flip

    P_eq = np.full(8, 1.0 / 8.0)
    db_matrix = np.diag(P_eq) @ K
    db_residual = float(np.max(np.abs(db_matrix - db_matrix.T)))
    evals_K = np.linalg.eigvalsh(K)
    assert float(np.max(np.abs(K - K.T))) == 0.0
    assert float(np.max(np.abs(K.sum(axis=1) - 1.0))) < 1e-15
    assert float(np.max(np.abs(P_eq @ K - P_eq))) < 1e-15
    assert db_residual == 0.0 and float(np.min(evals_K)) > 0.0

    T = 20
    t_mid = 10
    P0_noneq = np.array([0.50, 0.10, 0.10, 0.10, 0.05, 0.05, 0.05, 0.05], dtype=float)
    alpha_noneq = [P0_noneq.copy()]
    kl_forward = [_kl_bits(P0_noneq, P_eq)]
    for _ in range(T):
        nxt = alpha_noneq[-1] @ K
        alpha_noneq.append(nxt)
        kl_forward.append(_kl_bits(nxt, P_eq))
    h_theorem_violations = sum(1 for t in range(T) if kl_forward[t + 1] > kl_forward[t] + 1e-15)
    assert h_theorem_violations == 0 and kl_forward[T] < 1e-6

    p_bad = (2.0 - math.sqrt(2.0)) / 4.0
    q_good = (2.0 + math.sqrt(2.0)) / 12.0
    r_fac = math.sqrt(p_bad)
    w_fac = r_fac / (1.0 - r_fac)

    def build_target_dist(setting_idx: int, mode: str) -> np.ndarray:
        x_s, y_s = chsh_settings[setting_idx]
        target = np.zeros(8, dtype=float)
        if mode == "hall_optimal":
            for k in range(4):
                w = p_bad if k == setting_idx else q_good
                target[2 * k] = 0.5 * w
                target[2 * k + 1] = 0.5 * w
        else:
            weights_k = np.array(
                [(w_fac if chsh_settings[k][0] == x_s else 1.0) * (w_fac if chsh_settings[k][1] == y_s else 1.0) for k in range(4)],
                dtype=float,
            )
            weights_k /= float(np.sum(weights_k))
            for k in range(4):
                target[2 * k] = 0.5 * weights_k[k]
                target[2 * k + 1] = 0.5 * weights_k[k]
        return target

    def run_doob_bridge(init_dist: np.ndarray, mode: str) -> Dict[str, Any]:
        alpha = [init_dist.copy()]
        for _ in range(T):
            alpha.append(alpha[-1] @ K)

        kl_curves = np.zeros((4, T + 1), dtype=float)
        P_T_all = np.zeros((4, 8), dtype=float)
        max_doob_step_res = 0.0
        E_terms = []

        for s in range(4):
            targ = build_target_dist(s, mode)
            g_T = targ / alpha[T]
            h = [np.zeros(8)] * (T + 1)
            h[T] = g_T.copy()
            for t in range(T - 1, -1, -1):
                h[t] = K @ h[t + 1]

            P_bridge = []
            for t in range(T + 1):
                pt = alpha[t] * h[t]
                pt /= float(np.sum(pt))
                P_bridge.append(pt)
                kl_curves[s, t] = _kl_bits(pt, P_eq)

            for t in range(T):
                K_h = (K * h[t + 1][None, :]) / h[t][:, None]
                assert float(np.max(np.abs(K_h.sum(axis=1) - 1.0))) < 1e-14
                max_doob_step_res = max(max_doob_step_res, float(np.max(np.abs(P_bridge[t] @ K_h - P_bridge[t + 1]))))

            P_T_all[s] = P_bridge[T]
            x_s, y_s = chsh_settings[s]
            sg_s = chsh_signs[s]
            corr_vals = np.array(
                [
                    sg_s
                    * (hall_strategies[i][0] if x_s == 0 else hall_strategies[i][1])
                    * (hall_strategies[i][2] if y_s == 0 else hall_strategies[i][3])
                    for i in range(8)
                ],
                dtype=float,
            )
            E_terms.append(float(P_bridge[T] @ corr_vals))

        S_chsh = float(sum(E_terms))
        I_T = _mutual_info_bits(P_T_all)
        kl_bar_T = _kl_bits(P_T_all.mean(axis=0), P_eq)
        mean_kl_T = float(np.mean(kl_curves[:, T]))
        pythag_err = abs(mean_kl_T - (I_T + kl_bar_T))
        assert pythag_err < 1e-14 and abs(S_chsh - 2.0 * math.sqrt(2.0)) < 1e-12 and max_doob_step_res < 1e-14

        mean_curve = kl_curves.mean(axis=0)
        t_min_curve = int(np.argmin(mean_curve))
        return {
            "S_CHSH_at_T": S_chsh,
            "I_Lambda_Settings_at_T_bits": I_T,
            "H_KL_at_0_bits": float(mean_curve[0]),
            "H_KL_at_t_mid_bits": float(mean_curve[t_mid]),
            "t_min_curve": t_min_curve,
            "H_KL_at_t_min_bits": float(mean_curve[t_min_curve]),
            "H_KL_at_T_bits": float(mean_curve[T]),
            "reversal_H_T_minus_H_tmid_bits": float(mean_curve[T] - mean_curve[t_mid]),
            "reversal_H_T_minus_H_tmin_bits": float(mean_curve[T] - mean_curve[t_min_curve]),
            "post_trough_steps_with_dH_dt_gt_0": int(sum(1 for t in range(t_min_curve, T) if mean_curve[t + 1] > mean_curve[t])),
            "post_trough_steps_total": T - t_min_curve,
            "max_doob_transition_residual": max_doob_step_res,
            "pythagorean_kl_identity_residual": pythag_err,
        }

    hall_from_noneq = run_doob_bridge(P0_noneq, "hall_optimal")
    hall_from_eq = run_doob_bridge(P_eq, "hall_optimal")
    fac_from_noneq = run_doob_bridge(P0_noneq, "factorized_ng_iv_59")
    fac_from_eq = run_doob_bridge(P_eq, "factorized_ng_iv_59")

    hall_exact_bits = p_bad * math.log2(4.0 * p_bad) + 3.0 * q_good * math.log2(4.0 * q_good)
    assert abs(hall_from_noneq["I_Lambda_Settings_at_T_bits"] - hall_exact_bits) < 1e-12
    assert abs(hall_from_noneq["H_KL_at_T_bits"] - 0.0462738469) < 1e-8
    assert fac_from_noneq["H_KL_at_T_bits"] > 0.080169
    assert hall_from_noneq["reversal_H_T_minus_H_tmid_bits"] > 0.04
    assert hall_from_eq["reversal_H_T_minus_H_tmid_bits"] > 0.04
    assert fac_from_noneq["reversal_H_T_minus_H_tmid_bits"] > 0.079
    assert fac_from_eq["reversal_H_T_minus_H_tmid_bits"] > 0.08
    assert hall_from_noneq["post_trough_steps_with_dH_dt_gt_0"] == hall_from_noneq["post_trough_steps_total"]
    assert hall_from_noneq["post_trough_steps_total"] >= 5
    assert hall_from_eq["t_min_curve"] == 0 and hall_from_eq["post_trough_steps_with_dH_dt_gt_0"] == T
    assert fac_from_eq["t_min_curve"] == 0 and fac_from_eq["post_trough_steps_with_dH_dt_gt_0"] == T

    g_T_fixed = [build_target_dist(s, "hall_optimal") / P_eq for s in range(4)]
    K2 = np.linalg.matrix_power(K, 2)

    def eval_2bv_marginal_signaling(init_p: np.ndarray) -> float:
        alpha_T = init_p @ K2
        P_T = np.zeros((4, 8), dtype=float)
        for s in range(4):
            pt = alpha_T * g_T_fixed[s]
            P_T[s] = pt / float(np.sum(pt))
        sig = 0.0
        for x in (0, 1):
            a_vec = np.array([hall_strategies[i][0 if x == 0 else 1] for i in range(8)], dtype=float)
            sig = max(sig, abs(float(P_T[chsh_settings.index((x, 0))] @ a_vec) - float(P_T[chsh_settings.index((x, 1))] @ a_vec)))
        for y in (0, 1):
            b_vec = np.array([hall_strategies[i][2 if y == 0 else 3] for i in range(8)], dtype=float)
            sig = max(sig, abs(float(P_T[chsh_settings.index((0, y))] @ b_vec) - float(P_T[chsh_settings.index((1, y))] @ b_vec)))
        return sig

    ws_sig_eq = eval_2bv_marginal_signaling(P_eq)
    assert ws_sig_eq < 1e-15

    rng_b3 = np.random.default_rng(202603)
    eps_grid = np.array([0.01, 0.05, 0.20], dtype=float)
    ws_sig_count, ws_r2s = 0, []
    for _ in range(50):
        eta = rng_b3.normal(size=8); eta -= float(np.mean(eta)); eta /= float(np.linalg.norm(eta))
        vals = np.array([eval_2bv_marginal_signaling(P_eq * (1.0 + e * eta)) for e in eps_grid])
        _, r2 = _linear_origin_r2(eps_grid, vals)
        ws_r2s.append(r2)
        if float(vals[1]) > 1e-6:
            ws_sig_count += 1
    assert ws_sig_count == 50 and min(ws_r2s) > 0.9999

    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.67",
        "sympy_pythagorean_kl_residual": int(sympy_kl_res),
        "sympy_gibbs_second_derivative": str(f_gibbs_d2),
        "markov_chain_spec": {
            "n_states": 8,
            "T_steps": T,
            "t_mid": t_mid,
            "p_flip": p_flip,
            "detailed_balance_residual": db_residual,
            "min_eigenvalue": float(np.min(evals_K)),
            "second_largest_eigenvalue": float(evals_K[-2]),
        },
        "forward_markov_h_theorem": {
            "H_KL_t0_bits": kl_forward[0],
            "H_KL_tmid_bits": kl_forward[t_mid],
            "H_KL_T_bits": kl_forward[T],
            "monotonicity_violations": h_theorem_violations,
        },
        "doob_2bv_hall_optimal_from_noneq": hall_from_noneq,
        "doob_2bv_hall_optimal_from_eq": hall_from_eq,
        "doob_2bv_factorized_from_noneq": fac_from_noneq,
        "doob_2bv_factorized_from_eq": fac_from_eq,
        "wood_spekkens_sheet_concealment_ng_iv_61": {
            "marginal_signaling_on_balanced_sheet": ws_sig_eq,
            "perturbation_draws": 50,
            "signaling_detected_count": ws_sig_count,
            "min_linear_r2": float(min(ws_r2s)),
        },
    }


def run_r25b_retrocausal_ghz_w_zigzag_and_kl_arrow() -> Dict[str, Any]:
    """Run consolidated Round 25 Probe B (NG-IV.67)."""
    t0 = time.perf_counter()
    b1 = _run_r25b_part_b1_ghz()
    b2 = _run_r25b_part_b2_swapping()
    b3 = _run_r25b_part_b3_kl_arrow()
    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.67",
        "part_B1_test_A1_GHZ": b1,
        "part_B2_test_A2_swapping": b2,
        "part_B3_test_A3_kl_arrow": b3,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# SECTION 6: R25C — 4D 3-FORM C_{nu rho sig} (NG-IV.69), VALENTINI REHEATING,
#                   ZUREK ENVARIANCE & MUCHOWSKI M1 MALUS CASCADE
# =============================================================================


def _levi_civita_4d_upper(a: int, b: int, c: int, d: int) -> int:
    idx = (a, b, c, d)
    if len(set(idx)) < 4:
        return 0
    inversions = sum(1 for i in range(4) for j in range(i + 1, 4) if idx[i] > idx[j])
    return -1 if (inversions % 2 == 0) else 1


def _run_r25c_part_c1_3form_nogo() -> Dict[str, Any]:
    x0, x1, x2, x3 = sp.symbols("x0 x1 x2 x3", real=True)
    coords = (x0, x1, x2, x3)

    C012 = sp.Function("C012")(*coords)
    C013 = sp.Function("C013")(*coords)
    C023 = sp.Function("C023")(*coords)
    C123 = sp.Function("C123")(*coords)
    comp_map = {(0, 1, 2): C012, (0, 1, 3): C013, (0, 2, 3): C023, (1, 2, 3): C123}

    def C_tensor(nu: int, rho: int, sig: int) -> sp.Expr:
        idx = [nu, rho, sig]
        if len(set(idx)) < 3:
            return sp.Integer(0)
        inv = sum(1 for i in range(3) for j in range(i + 1, 3) if idx[i] > idx[j])
        return (1 if inv % 2 == 0 else -1) * comp_map[tuple(sorted(idx))]

    def F_tensor(mu: int, nu: int, rho: int, sig: int) -> sp.Expr:
        return (
            sp.diff(C_tensor(nu, rho, sig), coords[mu])
            - sp.diff(C_tensor(mu, rho, sig), coords[nu])
            + sp.diff(C_tensor(mu, nu, sig), coords[rho])
            - sp.diff(C_tensor(mu, nu, rho), coords[sig])
        )

    q_full_sum = sp.Integer(0)
    for perm in itertools.permutations(range(4)):
        q_full_sum += _levi_civita_4d_upper(*perm) * F_tensor(*perm)
    q_hodge = sp.expand(-sp.Rational(1, 24) * q_full_sum)
    q_explicit = sp.diff(C123, x0) - sp.diff(C023, x1) + sp.diff(C013, x2) - sp.diff(C012, x3)
    q_hodge_identity_res = sp.expand(q_hodge - q_explicit)
    assert q_hodge_identity_res == 0

    q_sym = sp.Symbol("q", real=True)
    eps_fn = sp.Function("eps")(q_sym)
    eps_prime = sp.diff(eps_fn, q_sym)
    L_gen = -eps_fn.subs(q_sym, q_hodge)
    L_quad = -sp.Rational(1, 2) * q_hodge**2

    fields_and_expected = [
        ("C012", C012, x3, sp.Integer(1)),
        ("C013", C013, x2, sp.Integer(-1)),
        ("C023", C023, x1, sp.Integer(1)),
        ("C123", C123, x0, sp.Integer(-1)),
    ]
    el_general_residuals: Dict[str, int] = {}
    el_quad_residuals: Dict[str, int] = {}
    for name, field_fn, x_mu, sign_expected in fields_and_expected:
        el_gen = sp.Integer(0)
        el_quad = sp.Integer(0)
        for coord in coords:
            df = sp.diff(field_fn, coord)
            el_gen += sp.diff(sp.diff(L_gen, df), coord)
            el_quad += sp.diff(sp.diff(L_quad, df), coord)
        res_gen = sp.expand(el_gen - sign_expected * sp.diff(eps_prime.subs(q_sym, q_hodge), x_mu))
        res_quad = sp.expand(el_quad - sign_expected * sp.diff(q_hodge, x_mu))
        assert res_gen == 0 and res_quad == 0
        el_general_residuals[name] = int(res_gen)
        el_quad_residuals[name] = int(res_quad)

    k0, k1, k2, k3 = sp.symbols("k0 k1 k2 k3", real=True, nonzero=True)
    c012, c013, c023, c123 = sp.symbols("c012 c013 c023 c123")
    c_vec = sp.Matrix([c012, c013, c023, c123])
    v_vec = sp.Matrix([-k3, k2, -k1, k0])

    plane_subs = {
        C012: c012 * sp.exp(sp.I * (k0 * x0 + k1 * x1 + k2 * x2 + k3 * x3)),
        C013: c013 * sp.exp(sp.I * (k0 * x0 + k1 * x1 + k2 * x2 + k3 * x3)),
        C023: c023 * sp.exp(sp.I * (k0 * x0 + k1 * x1 + k2 * x2 + k3 * x3)),
        C123: c123 * sp.exp(sp.I * (k0 * x0 + k1 * x1 + k2 * x2 + k3 * x3)),
    }
    q_pw = sp.simplify(q_hodge.subs(plane_subs).doit() * sp.exp(-sp.I * (k0 * x0 + k1 * x1 + k2 * x2 + k3 * x3)))
    assert sp.simplify(q_pw - sp.I * (v_vec.T * c_vec)[0]) == 0

    M_4F = sp.hessian(sp.Rational(1, 2) * ((v_vec.T * c_vec)[0]) ** 2, c_vec)
    assert (M_4F - v_vec * v_vec.T).applyfunc(sp.expand) == sp.zeros(4, 4)
    det_M4F = sp.expand(M_4F.det())
    assert det_M4F == 0

    minors_2x2_max_nonzero = sum(
        1
        for rows in itertools.combinations(range(4), 2)
        for cols in itertools.combinations(range(4), 2)
        if sp.expand(M_4F.extract(list(rows), list(cols)).det()) != 0
    )
    assert minors_2x2_max_nonzero == 0
    rank_M4F = M_4F.rank()
    assert rank_M4F == 1

    lam = sp.Symbol("lambda")
    charpoly_res = sp.expand(M_4F.charpoly(lam).as_expr() - lam**3 * (lam - (k0**2 + k1**2 + k2**2 + k3**2)))
    assert charpoly_res == 0

    null_basis = M_4F.nullspace()
    assert len(null_basis) == 3
    for g_vec in null_basis:
        assert (M_4F * g_vec).applyfunc(sp.expand) == sp.zeros(4, 1) and sp.expand((v_vec.T * g_vec)[0]) == 0

    L01, L02, L03, L12, L13, L23 = [sp.Function(nm)(*coords) for nm in ("L01", "L02", "L03", "L12", "L13", "L23")]
    dC012 = sp.diff(L12, x0) - sp.diff(L02, x1) + sp.diff(L01, x2)
    dC013 = sp.diff(L13, x0) - sp.diff(L03, x1) + sp.diff(L01, x3)
    dC023 = sp.diff(L23, x0) - sp.diff(L03, x2) + sp.diff(L02, x3)
    dC123 = sp.diff(L23, x1) - sp.diff(L13, x2) + sp.diff(L12, x3)
    dq_gauge = sp.expand(sp.diff(dC123, x0) - sp.diff(dC023, x1) + sp.diff(dC013, x2) - sp.diff(dC012, x3))
    assert dq_gauge == 0

    eta = sp.diag(-1, 1, 1, 1)
    k_cov = sp.Matrix([k0, k1, k2, k3])
    k_con = eta * k_cov
    M_maxwell = ((k_cov.T * k_con)[0] * eta - k_con * k_con.T).applyfunc(sp.expand)
    assert sp.expand(M_maxwell.det()) == 0 and (M_maxwell * k_cov).applyfunc(sp.expand) == sp.zeros(4, 1)
    rank_maxwell_offshell = M_maxwell.rank()
    assert rank_maxwell_offshell == 3
    om = sp.Symbol("omega", positive=True)
    M_max_onshell = M_maxwell.subs({k0: om, k1: 0, k2: 0, k3: om})
    assert M_max_onshell * sp.Matrix([0, 1, 0, 0]) == sp.zeros(4, 1)
    assert M_max_onshell * sp.Matrix([0, 0, 1, 0]) == sp.zeros(4, 1)

    r, R, q0, e3 = sp.symbols("r R q0 e3", positive=True)
    eps_func = sp.Function("eps")
    delta_eps = eps_func(q0 + e3) - eps_func(q0)
    delta_E_shell = sp.integrate(delta_eps * 4 * sp.pi * r**2, (r, 0, R))
    delta_E_res = sp.simplify(delta_E_shell - delta_eps * sp.Rational(4, 3) * sp.pi * R**3)
    F_radial = sp.diff(delta_E_shell, R)
    F_radial_res = sp.simplify(F_radial - 4 * sp.pi * delta_eps * R**2)
    assert delta_E_res == 0 and F_radial_res == 0

    delta_E_quad = sp.simplify(
        delta_E_shell.subs({eps_func(q0 + e3): sp.Rational(1, 2) * (q0 + e3) ** 2, eps_func(q0): sp.Rational(1, 2) * q0**2})
    )
    F_radial_quad = sp.simplify(sp.diff(delta_E_quad, R))
    assert sp.simplify(delta_E_quad - sp.Rational(2, 3) * sp.pi * e3 * (2 * q0 + e3) * R**3) == 0
    assert sp.simplify(F_radial_quad - 2 * sp.pi * e3 * (2 * q0 + e3) * R**2) == 0
    force_scaling_exponent = sp.simplify(R * sp.diff(F_radial, R) / F_radial)
    assert force_scaling_exponent == 2

    return {
        "model_role": "NOGO_THEOREM",
        "nogo_id": "NG-IV.69",
        "test_id": "Test C1-3Form",
        "master_action_3d_bosonic_exhaustion_pct": 100.0,
        "exhausted_classical_3d_sectors": [
            "e_A_mu (metric-coframe / NG-IV.41)",
            "A_mu (Maxwell / NG-IV.53)",
            "B_munu (Kalb-Ramond 2-form / NG-IV.54)",
            "N_S3 (Skyrme / NG-IV.41 & NG-IV.55 Kelvin bath)",
            "C_nurhosig (4D 3-form / NG-IV.69)",
        ],
        "q_hodge_identity_residual": int(q_hodge_identity_res),
        "el_general_residuals": el_general_residuals,
        "el_quadratic_residuals": el_quad_residuals,
        "gauge_invariance_dq_residual": int(dq_gauge),
        "M_4F_outer_product_residual_zero": True,
        "M_4F_det": int(det_M4F),
        "M_4F_rank": int(rank_M4F),
        "M_4F_all_2x2_minors_zero": True,
        "M_4F_charpoly_residual": int(charpoly_res),
        "M_4F_pure_gauge_zero_modes": len(null_basis),
        "M_4F_longitudinal_constraints": 1,
        "three_form_propagating_polarizations": 0,
        "maxwell_offshell_rank": int(rank_maxwell_offshell),
        "maxwell_propagating_polarizations": 2,
        "membrane_shell_delta_E_residual": int(delta_E_res),
        "membrane_shell_F_R_residual": int(F_radial_res),
        "membrane_shell_force_R_exponent": int(force_scaling_exponent),
        "membrane_shell_delta_E_quad_formula": str(delta_E_quad),
        "membrane_shell_F_R_quad_formula": str(F_radial_quad),
    }


def _rk4_integrate_log_suppression(c_rel: float, n_pre: float, n_steps: int) -> float:
    if n_pre == 0.0:
        return 0.0
    h = n_pre / n_steps
    u = -n_pre
    I_val = 0.0
    for _ in range(n_steps):
        k1 = c_rel * math.exp(-2.0 * u)
        k2 = c_rel * math.exp(-2.0 * (u + 0.5 * h))
        k4 = c_rel * math.exp(-2.0 * (u + h))
        I_val += (h / 6.0) * (k1 + 4.0 * k2 + k4)
        u += h
    return I_val


def _rk4_integrate_direct_delta(c_rel: float, n_pre: float, delta0: float = 1.0) -> float:
    if n_pre == 0.0:
        return delta0
    delta = delta0
    edges: List[float] = []
    u_cur = -n_pre
    while u_cur < -1e-12:
        edges.append(u_cur)
        u_cur = min(0.0, u_cur + 0.5)
    edges.append(0.0)

    for a, b in zip(edges[:-1], edges[1:]):
        if delta == 0.0:
            return 0.0
        rate_max = c_rel * math.exp(-2.0 * a)
        n_seg = max(100, int(math.ceil((b - a) * rate_max / 0.004)))
        if n_seg > 200000:
            if 0.5 * c_rel * (math.exp(-2.0 * a) - math.exp(-2.0 * b)) > 750.0:
                return 0.0
            n_seg = 200000
        h = (b - a) / n_seg
        u = a
        for _ in range(n_seg):
            r0 = -c_rel * math.exp(-2.0 * u)
            rm = -c_rel * math.exp(-2.0 * (u + 0.5 * h))
            r1 = -c_rel * math.exp(-2.0 * (u + h))
            k1 = r0 * delta
            k2 = rm * (delta + 0.5 * h * k1)
            k3 = rm * (delta + 0.5 * h * k2)
            k4 = r1 * (delta + h * k3)
            delta += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            u += h
            if delta == 0.0:
                return 0.0
    return delta


def _run_r25c_part_c2_valentini_reheating() -> Dict[str, Any]:
    g_star = 106.75
    c_H = math.sqrt((math.pi**2) * g_star / 90.0)
    t_bbn_gev = 1.0e-3
    alpha_em = 1.0 / 137.035999084

    # Explicit parametric reheating benchmarks (zero exploratory-module imports;
    # 4.567e9 GeV is evaluated as an external Starobinsky/Tweak-B parametric benchmark scale).
    benchmarks = {
        "parametric_1e9_GeV": 1.0e9,
        "starobinsky_tweak_b_benchmark_4p57e9_GeV": 4.567e9,
        "blueprint_1e13_GeV": 1.0e13,
    }
    subhorizon_audit: Dict[str, Dict[str, float]] = {}
    for label, T_reh in benchmarks.items():
        H_reh = c_H * (T_reh**2) / M0_REDUCED_PL_GEV
        int_gamma_T = (M0_REDUCED_PL_GEV / c_H) * (1.0 / t_bbn_gev - 1.0 / T_reh)
        int_gamma_alpha2T = (alpha_em**2) * int_gamma_T
        exp_supp_T = math.exp(-int_gamma_T)
        exp_supp_alpha2T = math.exp(-int_gamma_alpha2T)
        assert int_gamma_T > 1.0e8 and int_gamma_alpha2T > 1.0e8
        assert exp_supp_T == 0.0 and exp_supp_alpha2T == 0.0
        subhorizon_audit[label] = {
            "T_reh_GeV": float(T_reh),
            "H_reh_GeV": float(H_reh),
            "T_reh_over_H_reh": float(T_reh / H_reh),
            "Gamma_KL_matsubara_2piT_over_H_reh": float((2.0 * math.pi * T_reh) / H_reh),
            "M0_over_T_reh": float(M0_REDUCED_PL_GEV / T_reh),
            "Int_Gamma_T_dt_to_BBN": float(int_gamma_T),
            "Int_Gamma_2piT_dt_to_BBN": float(2.0 * math.pi * int_gamma_T),
            "Int_Gamma_alpha2T_dt_to_BBN": float(int_gamma_alpha2T),
            "exp_minus_Int_Gamma_T": float(exp_supp_T),
            "exp_minus_Int_Gamma_alpha2T": float(exp_supp_alpha2T),
            "H_reh_length_m": float(HBAR_C_GEV_M / H_reh),
        }

    assert subhorizon_audit["blueprint_1e13_GeV"]["Gamma_KL_matsubara_2piT_over_H_reh"] > 2.4e5
    assert subhorizon_audit["blueprint_1e13_GeV"]["M0_over_T_reh"] > 2.4e5
    assert subhorizon_audit["starobinsky_tweak_b_benchmark_4p57e9_GeV"]["Gamma_KL_matsubara_2piT_over_H_reh"] > 5.0e8
    assert subhorizon_audit["starobinsky_tweak_b_benchmark_4p57e9_GeV"]["M0_over_T_reh"] > 5.0e8
    assert subhorizon_audit["parametric_1e9_GeV"]["Gamma_KL_matsubara_2piT_over_H_reh"] > 2.0e9

    u_sym, N_pre_sym = sp.symbols("u N_pre", real=True)
    c_rel_sym, delta0_sym = sp.symbols("c_rel delta_0", positive=True)
    delta_fn = sp.Function("delta_k")(u_sym)
    ode_eq = sp.Eq(sp.diff(delta_fn, u_sym), -c_rel_sym * sp.exp(-2 * u_sym) * delta_fn)
    sol_general = sp.dsolve(ode_eq, delta_fn)
    C1 = list(sol_general.free_symbols - {u_sym, c_rel_sym})[0]
    c1_sol = sp.solve(sp.Eq(sol_general.rhs.subs(u_sym, -N_pre_sym), delta0_sym), C1)[0]
    delta_u_exact = sp.simplify(sol_general.rhs.subs(C1, c1_sol))
    sympy_ode_res = sp.simplify(
        delta_u_exact.subs(u_sym, 0) - delta0_sym * sp.exp(-sp.Rational(1, 2) * c_rel_sym * (sp.exp(2 * N_pre_sym) - 1))
    )
    ode_check_res = sp.simplify(sp.diff(delta_u_exact, u_sym) + c_rel_sym * sp.exp(-2 * u_sym) * delta_u_exact)
    assert sympy_ode_res == 0 and ode_check_res == 0

    n_pre_grid = [0.0, 1.0, 2.0, 4.0, 6.0, 10.0]
    rk4_profiles: Dict[str, List[Dict[str, float]]] = {}
    max_direct_err = 0.0
    max_log_rel_err = 0.0

    for c_label, c_rel in [("c_rel_1.0", 1.0), ("c_rel_0.05", 0.05)]:
        rows = []
        for n_pre in n_pre_grid:
            I_exact = 0.5 * c_rel * (math.exp(2.0 * n_pre) - 1.0)
            delta_exact = math.exp(-I_exact) if I_exact < 745.0 else 0.0
            n_steps_log = max(200, int(math.ceil(n_pre / 0.002)))
            I_rk4 = _rk4_integrate_log_suppression(c_rel, n_pre, n_steps_log)
            log_rel_err = 0.0 if I_exact == 0.0 else abs(I_rk4 - I_exact) / I_exact
            delta_rk4 = _rk4_integrate_direct_delta(c_rel, n_pre, 1.0)
            direct_abs_err = abs(delta_rk4 - delta_exact)
            max_log_rel_err = max(max_log_rel_err, log_rel_err)
            max_direct_err = max(max_direct_err, direct_abs_err)
            assert log_rel_err < 1.0e-10 and direct_abs_err < 1.0e-10
            rows.append(
                {
                    "N_pre": n_pre,
                    "log_suppression_exact": float(I_exact),
                    "log_suppression_rk4": float(I_rk4),
                    "log_rel_err": float(log_rel_err),
                    "delta_ratio_exact": float(delta_exact),
                    "delta_ratio_rk4": float(delta_rk4),
                    "direct_abs_err": float(direct_abs_err),
                }
            )
        rk4_profiles[c_label] = rows

    I_ref = 0.5 * 0.05 * (math.exp(4.0) - 1.0)
    e_rk4_list = [abs(_rk4_integrate_log_suppression(0.05, 2.0, n_st) - I_ref) for n_st in (50, 100, 200)]
    p_rk4_1 = math.log2(e_rk4_list[0] / e_rk4_list[1])
    p_rk4_2 = math.log2(e_rk4_list[1] / e_rk4_list[2])
    assert 3.95 < p_rk4_1 < 4.05 and 3.95 < p_rk4_2 < 4.05

    thresholds_1pct = {
        f"c_rel_{c_val}": float(0.5 * math.log(1.0 + (2.0 * math.log(100.0)) / c_val))
        for c_val in (1.0, 0.1, 0.05, 0.01, 0.003)
    }
    delta_npre_1p5_weak = math.exp(-0.5 * 0.05 * (math.exp(3.0) - 1.0))
    delta_npre_4p0_weak = math.exp(-0.5 * 0.05 * (math.exp(8.0) - 1.0))
    assert delta_npre_1p5_weak > 0.50 and delta_npre_4p0_weak < 1.0e-30

    return {
        "model_role": "COSMOLOGICAL_RELAXATION_BOUND",
        "test_id": "Test C2",
        "parametric_reheating_benchmarks_GeV": {
            "parametric_1e9_GeV": 1.0e9,
            "starobinsky_tweak_b_benchmark_4p57e9_GeV": 4.567e9,
            "blueprint_1e13_GeV": 1.0e13,
            "note": "External parametric reheating temperature benchmarks (zero EXP.* module imports).",
        },
        "subhorizon_reheating_audit": subhorizon_audit,
        "sympy_desitter_ode_residual": int(ode_check_res),
        "sympy_exit_formula_residual": int(sympy_ode_res),
        "rk4_max_direct_abs_err": float(max_direct_err),
        "rk4_max_log_rel_err": float(max_log_rel_err),
        "rk4_3grid_convergence_orders": [float(p_rk4_1), float(p_rk4_2)],
        "convergence_order_verified": True,
        "desitter_rk4_profiles": rk4_profiles,
        "cmb_1pct_threshold_N_pre_by_c_rel": thresholds_1pct,
        "falsifiable_window_N_pre_1p5_c005_delta_ratio": float(delta_npre_1p5_weak),
        "suppressed_N_pre_4p0_c005_delta_ratio": float(delta_npre_4p0_weak),
    }


def _run_r25c_part_c3_zurek_envariance() -> Dict[str, Any]:
    """DIAGNOSTIC_COMPARISON_MODEL: Zurek (2005) 3-step swap-envariance Born uniqueness."""
    M = 3
    r1, r2, r3 = sp.symbols("r1 r2 r3", positive=True)
    th1, th2, th3 = sp.symbols("theta1 theta2 theta3", real=True)
    ph1, ph2, ph3 = sp.symbols("phi1 phi2 phi3", real=True)
    c_syms = [r1 * sp.exp(sp.I * th1), r2 * sp.exp(sp.I * th2), r3 * sp.exp(sp.I * th3)]

    psi_se = sp.zeros(M * M, 1)
    for k in range(M):
        psi_se[k * M + k, 0] = c_syms[k]

    U_S_phi = sp.diag(sp.exp(sp.I * ph1), sp.exp(sp.I * ph2), sp.exp(sp.I * ph3))
    U_E_mphi = sp.diag(sp.exp(-sp.I * ph1), sp.exp(-sp.I * ph2), sp.exp(-sp.I * ph3))
    assert sp.simplify(sp.kronecker_product(U_S_phi, U_E_mphi) * psi_se - psi_se) == sp.zeros(M * M, 1)
    psi_shifted = sp.kronecker_product(U_S_phi, sp.eye(M)) * psi_se
    assert sp.simplify(sp.kronecker_product(sp.eye(M), U_E_mphi) * psi_shifted - psi_se) == sp.zeros(M * M, 1)

    c_eq = sp.Symbol("c_eq", positive=True)
    psi_eq = sp.zeros(M * M, 1)
    for k in range(M):
        psi_eq[k * M + k, 0] = c_eq

    swap_residuals: Dict[str, int] = {}
    for i, j in itertools.combinations(range(M), 2):
        S_ij = sp.eye(M)
        S_ij[i, i] = S_ij[j, j] = 0
        S_ij[i, j] = S_ij[j, i] = 1
        assert sp.simplify(sp.kronecker_product(S_ij, S_ij) * psi_eq - psi_eq) == sp.zeros(M * M, 1)
        swap_residuals[f"swap_{i}_{j}"] = 0

    p_sym = sp.Symbol("p", positive=True)
    M_sym = sp.Symbol("M", integer=True, positive=True)
    assert sp.simplify(sp.solve(sp.Eq(M_sym * p_sym, 1), p_sym)[0] - sp.Integer(1) / M_sym) == 0

    m_k, N_tot = sp.symbols("m_k N_tot", integer=True, positive=True)
    c_k_rat = sp.sqrt(m_k / N_tot)
    branch_amp_res = sp.simplify(c_k_rat * (1 / sp.sqrt(m_k)) - 1 / sp.sqrt(N_tot))
    born_uniqueness_res = sp.simplify(m_k * (sp.Integer(1) / N_tot) - c_k_rat**2)
    assert branch_amp_res == 0 and born_uniqueness_res == 0

    m_counts = (2, 3, 5)
    N_ex = sum(m_counts)
    e_vecs = []
    offset = 0
    for mk in m_counts:
        v = sp.zeros(N_ex, 1)
        for j in range(mk):
            v[offset + j, 0] = 1 / sp.sqrt(mk)
        e_vecs.append(v)
        offset += mk
    for a in range(3):
        for b in range(3):
            assert sp.simplify((e_vecs[a].H * e_vecs[b])[0]) == (1 if a == b else 0)
    psi_fine = sp.zeros(3 * N_ex, 1)
    for k, mk in enumerate(m_counts):
        s_k = sp.zeros(3, 1); s_k[k, 0] = 1
        psi_fine += sp.sqrt(sp.Rational(mk, N_ex)) * sp.kronecker_product(s_k, e_vecs[k])
    nonzero_amps = [sp.simplify(val) for val in psi_fine if val != 0]
    assert len(nonzero_amps) == N_ex and all(sp.simplify(a - 1 / sp.sqrt(N_ex)) == 0 for a in nonzero_amps)
    assert sp.simplify((psi_fine.H * psi_fine)[0] - 1) == 0

    rng = np.random.default_rng(20260425)
    N_bins = 1_000_000
    dims = [2, 3, 4]
    max_prob_err = 0.0
    max_phase_env_err = 0.0
    max_swap_env_err = 0.0

    for idx in range(25):
        d = dims[idx % len(dims)]
        raw = rng.normal(size=d) + 1j * rng.normal(size=d)
        c = raw / np.linalg.norm(raw)
        probs_born = np.abs(c) ** 2

        exact_counts = probs_born * N_bins
        m_int = np.floor(exact_counts).astype(np.int64)
        rem = N_bins - int(np.sum(m_int))
        if rem > 0:
            m_int[np.argsort(-(exact_counts - m_int))[:rem]] += 1
        assert int(np.sum(m_int)) == N_bins
        max_prob_err = max(max_prob_err, float(np.max(np.abs(m_int / float(N_bins) - probs_born))))

        psi = np.zeros(d * d, dtype=np.complex128)
        for k in range(d):
            psi[k * d + k] = c[k]
        phis = rng.uniform(0.0, 2.0 * np.pi, size=d)
        max_phase_env_err = max(
            max_phase_env_err,
            float(np.linalg.norm(np.kron(np.diag(np.exp(1j * phis)), np.diag(np.exp(-1j * phis))) @ psi - psi)),
        )

        psi_eq_num = np.zeros(d * d, dtype=np.complex128)
        for k in range(d):
            psi_eq_num[k * d + k] = 1.0 / math.sqrt(d)
        for i in range(d):
            for j in range(i + 1, d):
                S = np.eye(d, dtype=np.complex128)
                S[i, i] = S[j, j] = 0.0
                S[i, j] = S[j, i] = 1.0
                max_swap_env_err = max(max_swap_env_err, float(np.linalg.norm(np.kron(S, S) @ psi_eq_num - psi_eq_num)))

    assert max_prob_err < 1.0e-6 and max_phase_env_err < 1.0e-15 and max_swap_env_err < 1.0e-15

    return {
        "model_role": "DIAGNOSTIC_COMPARISON_MODEL",
        "test_id": "Test B2",
        "epistemic_note": (
            "Presupposes bipartite Hilbert-space tensor-product states |psi_SE> and local "
            "unitaries U_S (x) U_E; serves strictly as a diagnostic benchmark for Born-weight "
            "uniqueness once quantum entanglement is already present."
        ),
        "sympy_phase_envariance_residual_zero": True,
        "sympy_swap_envariance_residuals": swap_residuals,
        "sympy_fine_grain_branch_amp_residual": int(branch_amp_res),
        "sympy_born_uniqueness_residual": int(born_uniqueness_res),
        "sympy_concrete_N10_equal_branches_verified": True,
        "numerical_num_random_states": 25,
        "numerical_dims_tested": dims,
        "numerical_ancilla_bins_N": N_bins,
        "numerical_max_born_prob_err": float(max_prob_err),
        "numerical_max_phase_envariance_err": float(max_phase_env_err),
        "numerical_max_swap_envariance_err": float(max_swap_env_err),
    }


def _exact_fourier_density(xi: np.ndarray, tau_ratio: float, n_terms: int = 800) -> np.ndarray:
    val = np.full_like(xi, 0.5, dtype=np.float64)
    for m in range(n_terms):
        odd = 2 * m + 1
        exponent = -(odd * odd) * tau_ratio
        if exponent < -740.0:
            break
        val += (2.0 / (math.pi * odd)) * np.sin(0.5 * odd * math.pi * xi) * math.exp(exponent)
    return val


def _exact_fourier_transmission(tau_ratio: float, n_terms: int = 2000) -> float:
    s = 0.0
    for m in range(n_terms):
        odd = 2 * m + 1
        exponent = -(odd * odd) * tau_ratio
        if exponent < -740.0:
            break
        s += math.exp(exponent) / (odd * odd)
    return 0.25 + (2.0 / (math.pi**2)) * s


def _solve_cn_fv_muchowski(
    n_xi: int, tau_ratio_end: float, n_steps: int, d_pol: float = 1.0
) -> Dict[str, Any]:
    assert n_xi % 2 == 0
    tau_reset = 4.0 / ((math.pi**2) * d_pol)
    tau_end = tau_ratio_end * tau_reset
    h = 2.0 / n_xi
    xi = -1.0 + (np.arange(n_xi) + 0.5) * h
    dt = tau_end / n_steps

    f = np.zeros(n_xi, dtype=np.float64)
    f[n_xi // 2 :] = 1.0
    mass_init = float(h * np.sum(f))

    inv_h2 = d_pol / (h * h)
    diag_L = np.full(n_xi, -2.0 * inv_h2, dtype=np.float64)
    diag_L[0] = -1.0 * inv_h2
    diag_L[-1] = -1.0 * inv_h2
    off_L = np.full(n_xi - 1, inv_h2, dtype=np.float64)

    ab_upper = np.zeros((2, n_xi), dtype=np.float64)
    ab_upper[0, 1:] = -0.5 * dt * off_L
    ab_upper[1, :] = 1.0 - 0.5 * dt * diag_L
    c_fac = cholesky_banded(ab_upper, lower=False)

    def _apply_L_flux(vec: np.ndarray) -> np.ndarray:
        flux = inv_h2 * (vec[1:] - vec[:-1])
        out = np.zeros_like(vec)
        out[:-1] += flux
        out[1:] -= flux
        return out

    for _ in range(2):
        f = f + cho_solve_banded((c_fac, False), 0.5 * dt * _apply_L_flux(f))

    max_mass_err = abs(float(h * np.sum(f)) - mass_init)
    for _ in range(n_steps - 1):
        f = f + cho_solve_banded((c_fac, False), dt * _apply_L_flux(f))
        m_err = abs(float(h * np.sum(f)) - mass_init)
        if m_err > max_mass_err:
            max_mass_err = m_err

    p_cn = 0.5 * float(h * np.sum(f[n_xi // 2 :]))
    p_exact = _exact_fourier_transmission(tau_ratio_end)
    f_exact = _exact_fourier_density(xi, tau_ratio_end)
    l2_err = float(math.sqrt(h * float(np.sum((f - f_exact) ** 2))))
    return {
        "N_xi": n_xi,
        "N_steps": n_steps,
        "P_cn": p_cn,
        "P_exact": p_exact,
        "P_abs_err": abs(p_cn - p_exact),
        "density_L2_err": l2_err,
        "max_mass_conservation_err": max_mass_err,
    }


def _run_r25c_part_c4_muchowski_m1() -> Dict[str, Any]:
    xi, dth = sp.symbols("xi Delta_theta", real=True)
    p_malus = sp.simplify(sp.integrate(sp.Rational(1, 2), (xi, -sp.cos(2 * dth), 1)))
    malus_res = sp.simplify(p_malus - sp.cos(dth) ** 2)
    assert malus_res == 0

    p_0_to_45 = sp.integrate(sp.Rational(1, 2), (xi, 0, 1))
    p_90_given_45_frozen = sp.integrate(sp.Integer(1), (xi, 0, 1))
    p_frozen_total = p_0_to_45 * p_90_given_45_frozen
    p_qm_total = sp.cos(sp.pi / 4) ** 2 * sp.cos(sp.pi / 4) ** 2
    assert p_frozen_total == sp.Rational(1, 2) and p_qm_total == sp.Rational(1, 4)
    assert sp.simplify(p_frozen_total - 2 * p_qm_total) == 0

    tau, D_pol = sp.symbols("tau D_pol", positive=True)
    m = sp.Symbol("m", integer=True, nonnegative=True)
    odd = 2 * m + 1
    k_m = odd * sp.pi / 2
    tau_reset_sym = 4 / (sp.pi**2 * D_pol)

    phi_sin = sp.sin(k_m * xi)
    phi_cos_shifted = -((-1) ** m) * sp.cos(k_m * (xi + 1))
    cos_sin_equiv_res = sp.simplify(sp.trigsimp(phi_sin - phi_cos_shifted))
    bc_plus = sp.simplify(sp.diff(phi_sin, xi).subs(xi, 1))
    bc_minus = sp.simplify(sp.diff(phi_sin, xi).subs(xi, -1))
    u_m = phi_sin * sp.exp(-(odd**2) * tau / tau_reset_sym)
    pde_mode_res = sp.simplify(sp.diff(u_m, tau) - D_pol * sp.diff(u_m, xi, 2))
    norm_m = sp.simplify(sp.integrate(phi_sin**2, (xi, -1, 1)))
    n = sp.Symbol("n", integer=True, positive=True)
    even_coeff = sp.simplify(sp.integrate(sp.cos(n * sp.pi * xi), (xi, 0, 1)))
    b_m = sp.simplify(sp.integrate(phi_sin, (xi, 0, 1)))
    b_m_res = sp.simplify(b_m - 2 / (odd * sp.pi))
    trans_mode_res = sp.simplify(sp.Rational(1, 2) * b_m * sp.integrate(phi_sin, (xi, 0, 1)) - 2 / (sp.pi**2 * odd**2))
    odd_recip_sq_sum = sp.summation(1 / (2 * m + 1) ** 2, (m, 0, sp.oo))
    p_tau0_res = sp.simplify(sp.Rational(1, 4) + (2 / sp.pi**2) * odd_recip_sq_sum - sp.Rational(1, 2))
    p_tau_inf_mode = sp.limit(sp.exp(-(odd**2) * tau / tau_reset_sym), tau, sp.oo)

    assert cos_sin_equiv_res == 0 and bc_plus == 0 and bc_minus == 0 and pde_mode_res == 0
    assert norm_m == 1 and even_coeff == 0 and b_m_res == 0 and trans_mode_res == 0
    assert p_tau0_res == 0 and p_tau_inf_mode == 0

    tau_ratio_eval = 0.5
    grid_results = [_solve_cn_fv_muchowski(n_xi, tau_ratio_eval, 4 * n_xi) for n_xi in (64, 128, 256)]
    p_order_P_1 = math.log2(grid_results[0]["P_abs_err"] / grid_results[1]["P_abs_err"])
    p_order_P_2 = math.log2(grid_results[1]["P_abs_err"] / grid_results[2]["P_abs_err"])
    p_order_L2_1 = math.log2(grid_results[0]["density_L2_err"] / grid_results[1]["density_L2_err"])
    p_order_L2_2 = math.log2(grid_results[1]["density_L2_err"] / grid_results[2]["density_L2_err"])

    assert 1.95 <= p_order_P_1 <= 2.05 and 1.95 <= p_order_P_2 <= 2.05
    assert 1.95 <= p_order_L2_1 <= 2.05 and 1.95 <= p_order_L2_2 <= 2.05
    assert grid_results[2]["P_abs_err"] < 2.0e-5 and grid_results[2]["density_L2_err"] < 2.0e-5
    assert all(gr["max_mass_conservation_err"] < 1.0e-14 for gr in grid_results)

    c_light = 2.99792458e8
    hbar_J_s = 1.054571817e-34
    m_e_c2_J = 0.51099895000e6 * 1.602176634e-19

    omega_Z = 2.0 * m_e_c2_J / hbar_J_s
    tau_reset_Z = 1.0 / omega_Z
    L_reset_Z = c_light * tau_reset_Z
    d_monolayer = 3.0e-10
    monolayer_tau_ratio = d_monolayer / L_reset_Z
    monolayer_excess_P = _exact_fourier_transmission(monolayer_tau_ratio) - 0.25
    assert 1.55e21 < omega_Z < 1.56e21 and 1.92e-13 < L_reset_Z < 1.94e-13
    assert monolayer_tau_ratio > 1500.0 and monolayer_excess_P == 0.0

    delta_E_fast_GeV = 3.96e8
    L_reset_soliton = HBAR_C_GEV_M / delta_E_fast_GeV
    tau_reset_soliton = L_reset_soliton / c_light
    assert 1.0e-25 < L_reset_soliton < 1.0e-24

    L_reset_meso = 300.0e-9
    tau_reset_meso = L_reset_meso / c_light
    d_1pct_meso_m = math.log(200.0 / (math.pi**2)) * L_reset_meso
    P_meso_at_300nm = _exact_fourier_transmission(300.0e-9 / L_reset_meso)
    P_meso_at_900nm = _exact_fourier_transmission(900.0e-9 / L_reset_meso)
    assert tau_reset_meso > 1.0e-15 and P_meso_at_300nm > 0.32 and P_meso_at_900nm > 0.26

    return {
        "model_role": "SEQUENTIAL_POLARIZER_RESET_BOUND",
        "test_id": "Test M1",
        "sympy_single_polarizer_malus_residual": int(malus_res),
        "sympy_frozen_cascade_P": float(p_frozen_total),
        "sympy_quantum_malus_P": float(p_qm_total),
        "sympy_frozen_over_quantum_ratio": float(p_frozen_total / p_qm_total),
        "sympy_cos_sin_eigenbasis_equiv_residual": int(cos_sin_equiv_res),
        "sympy_neumann_bc_residuals": [int(bc_plus), int(bc_minus)],
        "sympy_pde_mode_residual": int(pde_mode_res),
        "sympy_even_mode_coeff": int(even_coeff),
        "sympy_odd_mode_coeff_residual": int(b_m_res),
        "sympy_transmission_mode_coeff_residual": int(trans_mode_res),
        "sympy_tau0_sum_residual": int(p_tau0_res),
        "sympy_tau_inf_mode_limit": int(p_tau_inf_mode),
        "cn_fv_tau_ratio_eval": tau_ratio_eval,
        "cn_fv_3grid_results": grid_results,
        "cn_fv_convergence_order_P": [float(p_order_P_1), float(p_order_P_2)],
        "cn_fv_convergence_order_L2": [float(p_order_L2_1), float(p_order_L2_2)],
        "convergence_order_verified": True,
        "vpft_reset_scales": {
            "omega_Z_s_inv": float(omega_Z),
            "tau_reset_Z_s": float(tau_reset_Z),
            "L_reset_Z_m": float(L_reset_Z),
            "monolayer_3A_tau_ratio": float(monolayer_tau_ratio),
            "monolayer_3A_excess_P": float(monolayer_excess_P),
            "delta_E_fast_GeV": float(delta_E_fast_GeV),
            "L_reset_soliton_m": float(L_reset_soliton),
            "tau_reset_soliton_s": float(tau_reset_soliton),
            "mesoscopic_L_reset_m": float(L_reset_meso),
            "mesoscopic_tau_reset_s": float(tau_reset_meso),
            "mesoscopic_1pct_excess_max_gap_m": float(d_1pct_meso_m),
            "mesoscopic_P_at_300nm_gap": float(P_meso_at_300nm),
            "mesoscopic_P_at_900nm_gap": float(P_meso_at_900nm),
        },
    }


def run_r25c_3form_valentini_envariance_and_muchowski_m1() -> Dict[str, Any]:
    """Run consolidated Round 25 Probe C (NG-IV.69 + Valentini + Zurek + Muchowski M1)."""
    t0 = time.perf_counter()
    c1 = _run_r25c_part_c1_3form_nogo()
    c2 = _run_r25c_part_c2_valentini_reheating()
    c3 = _run_r25c_part_c3_zurek_envariance()
    c4 = _run_r25c_part_c4_muchowski_m1()
    return {
        "nogo_id": "NG-IV.69",
        "part_c1_3form_nogo": c1,
        "part_c2_valentini_reheating": c2,
        "part_c3_zurek_envariance": c3,
        "part_c4_muchowski_m1": c4,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# SECTION 7: OPERATOR BANK CROSS-CHECK (`QM.TVOR_HANDLE_DEFECT_CURL_15`)
# =============================================================================


def run_operator_bank_handle_crosscheck() -> Dict[str, Any]:
    """Cross-check `operator_bank.tvor_wormhole_handle_curl_15` (`QM.TVOR_HANDLE_DEFECT_CURL_15`)
    across positive handle weights, verifying exact 4D harmonic kernel (`nullity == 4`, `ev[4] > 0.05`).
    """
    t0 = time.perf_counter()
    bank = operator_bank.get_default_bank()
    spec = bank.get("QM.TVOR_HANDLE_DEFECT_CURL_15")
    assert spec.op_id == "QM.TVOR_HANDLE_DEFECT_CURL_15"
    assert spec.hilbert_dim == 15

    # Build independent reference congruent Laplacian from canonical T_Vor(1) + 1 handle (0, 1)
    d1_1, d2_1, _ = core_lean4_formal_proofs._canonical_tvor_boundary_matrices()
    d1_h = np.hstack([d1_1.astype(float), np.array([[1.0], [-1.0]], dtype=float)])
    d2_h = np.vstack([d2_1.astype(float), np.zeros((1, 24), dtype=float)])
    assert float(np.max(np.abs(d1_h @ d2_h))) == 0.0

    weights = [1e-4, 0.01, 0.25, 1.0, 4.0, 100.0, 1e4]
    sweep: Dict[str, Any] = {}
    max_spec_diff = 0.0
    max_ref_diff = 0.0
    max_imag = 0.0
    max_herm_err = 0.0
    max_zero_ev = 0.0
    min_gap_ev4 = float("inf")

    for w_h in weights:
        mat_fn = operator_bank.tvor_wormhole_handle_curl_15(w_handle=w_h)
        mat_spec = spec.eval_fn(w_handle=w_h)
        assert mat_fn.shape == (15, 15) and mat_spec.shape == (15, 15)

        diff_spec = float(np.max(np.abs(mat_fn - mat_spec)))
        imag_err = float(np.max(np.abs(np.imag(mat_fn))))
        herm_err = float(np.max(np.abs(mat_fn - mat_fn.conj().T)))

        inv_sq = np.ones(15, dtype=float)
        inv_sq[14] = 1.0 / math.sqrt(w_h)
        ref_lap = (inv_sq[:, None]) * (d1_h.T @ d1_h + d2_h @ d2_h.T) * (inv_sq[None, :])
        diff_ref = float(np.max(np.abs(np.real(mat_fn) - ref_lap)))

        ev = np.sort(np.linalg.eigvalsh(np.real(mat_fn)))
        nullity = int(np.sum(np.abs(ev) < 1e-10))
        z_max = float(np.max(np.abs(ev[:4])))
        gap_ev4 = float(ev[4])

        assert diff_spec < 1e-15
        assert imag_err == 0.0
        assert herm_err < 1e-15
        assert diff_ref < 1e-14
        assert nullity == 4, f"Expected nullity 4 at w_handle={w_h}, got {nullity}"
        assert z_max < 1e-12, f"Harmonic kernel residual too large at w_handle={w_h}: {z_max}"
        assert gap_ev4 > 0.05, f"Spectral gap ev[4] <= 0.05 at w_handle={w_h}: {gap_ev4}"

        max_spec_diff = max(max_spec_diff, diff_spec)
        max_ref_diff = max(max_ref_diff, diff_ref)
        max_imag = max(max_imag, imag_err)
        max_herm_err = max(max_herm_err, herm_err)
        max_zero_ev = max(max_zero_ev, z_max)
        min_gap_ev4 = min(min_gap_ev4, gap_ev4)

        sweep[f"w_h={w_h:g}"] = {
            "w_handle": w_h,
            "nullity": nullity,
            "max_abs_ev0_to_3": z_max,
            "ev4_spectral_gap": gap_ev4,
            "ev14_max": float(ev[-1]),
            "ref_diff": diff_ref,
        }

    # Verify positive-weight guard raises ValueError for non-positive w_handle
    nonpos_guard_ok = True
    for bad_w in (0.0, -1.0):
        try:
            operator_bank.tvor_wormhole_handle_curl_15(w_handle=bad_w)
            nonpos_guard_ok = False
        except ValueError:
            pass
    assert nonpos_guard_ok

    return {
        "model_role": "EXACT_ALGEBRAIC_TOPOLOGY",
        "op_id": spec.op_id,
        "dag_node": spec.dag_node,
        "hilbert_dim": spec.hilbert_dim,
        "weights_tested": weights,
        "all_nullity_eq_4": True,
        "all_ev4_gt_0p05": True,
        "min_ev4_spectral_gap": min_gap_ev4,
        "max_harmonic_zero_ev": max_zero_ev,
        "max_spec_vs_fn_diff": max_spec_diff,
        "max_ref_laplacian_diff": max_ref_diff,
        "max_imag_part": max_imag,
        "max_hermiticity_err": max_herm_err,
        "nonpositive_weight_guard_verified": nonpos_guard_ok,
        "weight_sweep": sweep,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


# =============================================================================
# MASTER CONSOLIDATED SUITE ENTRYPOINT
# =============================================================================


def run_post_palmer_iu_w_zigzag_handle_and_malus_closures_suite(
    verify_lean_kernel: bool = True,
) -> Dict[str, Any]:
    """Run the complete consolidated Rounds 24-25 solver suite and return a 100%
    JSON-serializable summary dict (`passed_all_assertions: True`).
    """
    t_total0 = time.perf_counter()

    r24a = run_r24a_niven_cone_and_lyapunov()
    r24b = run_r24b_lean4_and_tkel2_multipair(verify_lean_kernel=verify_lean_kernel)
    r24c = run_r24c_emission_kl_and_iu_conditioning()
    r25a = run_r25a_tvor_handles_and_er_epr()
    r25b = run_r25b_retrocausal_ghz_w_zigzag_and_kl_arrow()
    r25c = run_r25c_3form_valentini_envariance_and_muchowski_m1()
    op_bank = run_operator_bank_handle_crosscheck()

    total_s = time.perf_counter() - t_total0
    lean_compile_s = float(r24b["lean4_compile_s"])
    lean_wall_s = float(r24b["lean4_wall_s"])
    python_compute_s = max(0.0, total_s - lean_wall_s)

    result: Dict[str, Any] = {
        "suite_name": "post_palmer_iu_w_zigzag_handle_and_malus_closures",
        "passed_all_assertions": True,
        "verify_lean_kernel": bool(verify_lean_kernel),
        "nogo_ids_closed": ["NG-IV.66", "NG-IV.67", "NG-IV.68", "NG-IV.69"],
        "timings_seconds": {
            "python_compute_s": round(python_compute_s, 4),
            "lean4_compile_s": round(lean_compile_s, 4),
            "lean4_wall_s": round(lean_wall_s, 4),
            "total_s": round(total_s, 4),
            "per_section_s": {
                "r24a_niven_cone_and_lyapunov": r24a["elapsed_s"],
                "r24b_lean4_and_tkel2_multipair": r24b["elapsed_s"],
                "r24b_python_only": r24b["python_elapsed_s"],
                "r24c_emission_kl_and_iu_conditioning": r24c["elapsed_s"],
                "r25a_tvor_handles_and_er_epr": r25a["elapsed_s"],
                "r25b_retrocausal_ghz_w_zigzag_and_kl_arrow": r25b["elapsed_s"],
                "r25c_3form_valentini_envariance_and_muchowski_m1": r25c["elapsed_s"],
                "operator_bank_crosscheck": op_bank["elapsed_s"],
            },
        },
        "r24a_niven_cone_and_lyapunov": r24a,
        "r24b_lean4_and_tkel2_multipair": r24b,
        "r24c_emission_kl_and_iu_conditioning": r24c,
        "r25a_tvor_handles_and_er_epr": r25a,
        "r25b_retrocausal_ghz_w_zigzag_and_kl_arrow": r25b,
        "r25c_3form_valentini_envariance_and_muchowski_m1": r25c,
        "operator_bank_crosscheck": op_bank,
    }
    return result


if __name__ == "__main__":
    summary = run_post_palmer_iu_w_zigzag_handle_and_malus_closures_suite(verify_lean_kernel=True)
    payload = json.dumps(summary, indent=2, allow_nan=False)
    print(payload)
    assert summary["passed_all_assertions"] is True
    raise SystemExit(0)
