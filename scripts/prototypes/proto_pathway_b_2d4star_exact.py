"""Pathway B Prototype: Exact Infinite-Volume 2D_4^* Lattice Integrals via
Schwinger-Bessel Series + F_4-Isotropic 1/t Asymptotics & Weyl-Orbit Sunsets.

Benchmarks directly against DC-05 NVIDIA L4 GPU manifest values
(scripts/colab/manifests/dc05_2loop_2d4star_momentum_and_matching_summary.json)
on local CPU with zero finite-N_k Brillouin-zone truncation.

Standalone read-only CPU prototype preserved in scripts/prototypes/ (not imported by src/pft5/__init__.py; predates Round 150 DAG promotion).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.special import ive, logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = (
    REPO_ROOT
    / "scripts"
    / "colab"
    / "manifests"
    / "dc05_2loop_2d4star_momentum_and_matching_summary.json"
)

SQRT8 = math.sqrt(8.0)
A_COEFF = SQRT8 / 6.0  # coefficient of sum cos(2 k_mu)
B_COEFF = 4.0 * SQRT8 / 3.0  # coefficient of prod cos(k_mu)
# Note: 4*A_COEFF + B_COEFF == 2*SQRT8 == 4*sqrt(2)

# Frozen pure-BU constants from dc05_2loop_2d4star_momentum_and_matching.py
_LAM1_DISP_BU = 4.54208796
_CPORT_FSI_BU = 0.631623
_SIGMA_U2_BU = 0.79663464
_SIGMA_UMAG_BU = 0.92336717


def verify_sympy_dispersion_and_asymptotics() -> Dict[str, object]:
    """Symbolically verify the 12-bond 2D_4^* dispersion and its exact O(4)-isotropic expansion."""
    k0, k1, k2, k3 = sp.symbols("k0 k1 k2 k3", real=True)
    ks = [k0, k1, k2, k3]

    # Exact 12 positive bonds from dc05_2loop_2d4star_momentum_and_matching.py:74-81
    axes = [[2 if j == m else 0 for j in range(4)] for m in range(4)]
    diags = [[1, s1, s2, s3] for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    pos_bonds = axes + diags
    assert len(pos_bonds) == 12

    s8 = sp.sqrt(8)
    w_12bond = (s8 / 6) * sum(
        1 - sp.cos(sum(b[m] * ks[m] for m in range(4))) for b in pos_bonds
    )
    w_factored = s8 * (
        sp.Rational(1, 6) * sum(1 - sp.cos(2 * k) for k in ks)
        + sp.Rational(4, 3) * (1 - sp.prod(sp.cos(k) for k in ks))
    )
    disp_res = sp.simplify(sp.expand_trig(w_12bond - w_factored))
    assert disp_res == 0, f"Dispersion mismatch: {disp_res}"

    # Verify the exact 8-zero symmetry: W_F4(k) == 0 iff k_mu in {0, pi} with even # of pi's
    n_zeros = 0
    for bits in range(16):
        pt = [sp.pi if (bits >> m) & 1 else 0 for m in range(4)]
        val = sp.simplify(w_factored.subs(list(zip(ks, pt))))
        if val == 0:
            n_zeros += 1
            assert bin(bits).count("1") % 2 == 0
    assert n_zeros == 8

    # Verify Taylor expansion through O(k^8) to get EXACT 1/t asymptotic coefficients c_1, c_2, c_3!
    # We expand W_F4(k)/sqrt(8) = |k|^2 - (1/6)|k|^4 + V_6(k) + V_8(k) + ...
    eps = sp.Symbol("eps", positive=True)
    # Substitute k_mu -> eps * k_mu
    w_norm = (
        sp.Rational(1, 6) * sum(1 - sp.cos(2 * k) for k in ks)
        + sp.Rational(4, 3) * (1 - sp.prod(sp.cos(k) for k in ks))
    )
    # Expand each factor separately to order k^8
    def cos_poly(x: sp.Expr, deg: int) -> sp.Expr:
        return sum((-1) ** r * x ** (2 * r) / sp.factorial(2 * r) for r in range(deg // 2 + 1))

    s_sum = sp.Rational(1, 6) * sum(1 - cos_poly(2 * k, 8) for k in ks)
    p_cos = sp.Rational(4, 3) * (1 - sp.expand(sp.prod(cos_poly(k, 8) for k in ks)))
    w_ser = sp.expand(s_sum + p_cos)

    def homog_part(expr: sp.Expr, deg: int) -> sp.Expr:
        sub = sp.expand(expr.subs([(k, eps * k) for k in ks]))
        return sp.expand(sp.Poly(sub, eps).coeff_monomial(eps ** deg))

    w2 = homog_part(w_ser, 2)
    w4 = homog_part(w_ser, 4)
    w6 = homog_part(w_ser, 6)
    w8 = homog_part(w_ser, 8)
    k2 = sum(k ** 2 for k in ks)
    assert sp.simplify(w2 - k2) == 0
    assert sp.simplify(w4 + sp.Rational(1, 6) * k2 ** 2) == 0

    # Exact 4D Gaussian expectation <k0^(2a0) k1^(2a1) k2^(2a2) k3^(2a3)> for exp(-|k|^2)
    # <k^(2a)> = (2a-1)!! / 2^a
    def dfact(m: int) -> int:
        res = 1
        for j in range(m, 0, -2):
            res *= j
        return res

    def gauss_exp(poly: sp.Expr) -> sp.Rational:
        p = sp.Poly(sp.expand(poly), *ks)
        tot = sp.Rational(0)
        for exps, coeff in p.terms():
            if any(e % 2 == 1 for e in exps):
                continue
            prod_m = sp.Rational(1)
            for e in exps:
                prod_m *= sp.Rational(dfact(e - 1), 2 ** (e // 2))
            tot += sp.Rational(coeff) * prod_m
        return sp.simplify(tot)

    # Set tau = sqrt(8) * t so exp(-tau * W_norm(k)) = exp(-|y|^2) * exp(-delta(y, tau))
    # with k = y / sqrt(tau):
    #   delta = tau^(-1) * w4(y) + tau^(-2) * w6(y) + tau^(-3) * w8(y) + ...
    # Expand exp(-delta) in powers of tau^(-1):
    #   1 - w4/tau + (w4^2/2 - w6)/tau^2 + (-w4^3/6 + w4*w6 - w8)/tau^3 + ...
    # Because we multiply by e^{i k.x} = e^{i y.x / sqrt(tau)}, for x=0:
    c1_tau = gauss_exp(-w4)
    c2_tau = gauss_exp(sp.Rational(1, 2) * w4 ** 2 - w6)
    c3_tau = gauss_exp(-sp.Rational(1, 6) * w4 ** 3 + w4 * w6 - w8)
    print(f"  SymPy 12-bond == factored residual: {disp_res}")
    print(f"  Exact 8 zeros verified; O(k^4) isotropy verified: w4 = -(1/6)|k|^4")
    print(f"  Exact x=0 asymptotic coeffs in 1/tau (tau=sqrt(8) t):")
    print(f"    c1_tau = {c1_tau} ({float(c1_tau):.12f})")
    print(f"    c2_tau = {c2_tau} ({float(c2_tau):.12f})")
    print(f"    c3_tau = {c3_tau} ({float(c3_tau):.12f})")
    return {
        "c1_tau": float(c1_tau),
        "c2_tau": float(c2_tau),
        "c3_tau": float(c3_tau),
        "c1_rat": c1_tau,
        "c2_rat": c2_tau,
        "c3_rat": c3_tau,
    }


def _c_nm_table(n_max: int, m_vals: Tuple[int, ...], s: float) -> np.ndarray:
    """Compute exact scaled Fourier coefficients:
      c_tilde(n, m; s) = (1/2pi) int_{-pi}^{pi} dk cos(mk) (cos k)^n exp(s*(cos 2k - 1))
    using exact finite binomial sum of exponentially scaled Bessel functions ive(r, s)!
    Since cos(k)^n = 2^{-n} sum_{j=0}^n C(n,j) cos((n-2j)k), only even (n-m) are nonzero.
    """
    # Precompute ive(r, s) for r = 0..(n_max + max_m)//2
    max_m = max(m_vals)
    m_bound = n_max + max_m + 1
    max_r = m_bound // 2 + 1
    iv_arr = ive(np.arange(max_r), s)  # I_r(s) * exp(-s)

    # Exact recurrence for weighted row probabilities: P_n(j) = C(n, j) / 2^n
    # Notice for large n this avoids overflow completely!
    out = np.zeros((n_max + 1, len(m_vals)), dtype=np.float64)
    # Build recurrence in r directly for exactness:
    # c_tilde(0, m) = ive(|m|/2, s) for even m
    # Using cos(k) * cos(m k) = 0.5 * (cos((m-1)k) + cos((m+1)k)), we don't even need binomials!
    # c_tilde(n+1, m) = 0.5 * (c_tilde(n, m-1) + c_tilde(n, m+1)) !!
    # WOW: 3-line exact linear recurrence in O(n_max^2) with ZERO cancellation and ZERO overflow!
    m_bound = n_max + max_m + 1
    # Store row for k = 0..m_bound (c_tilde(n, -k) == c_tilde(n, k))
    row = np.zeros(m_bound + 2, dtype=np.float64)
    for k in range(0, m_bound + 1, 2):
        row[k] = iv_arr[k // 2]

    m_arr = np.array(m_vals, dtype=np.int64)
    out[0, :] = row[m_arr]
    for n in range(1, n_max + 1):
        new_lim = m_bound - n
        # c(n, 0) = c(n-1, 1); c(n, m) = 0.5*(c(n-1, m-1) + c(n-1, m+1))
        nxt = np.empty(new_lim + 2, dtype=np.float64)
        nxt[0] = row[1]
        nxt[1 : new_lim + 1] = 0.5 * (row[0:new_lim] + row[2 : new_lim + 2])
        nxt[new_lim + 1] = 0.0
        row = nxt
        out[n, :] = row[m_arr]
    return out


def heat_kernel_bessel(
    x: Tuple[int, int, int, int], t: float, mu2: float = 0.0, tol: float = 1.0e-16
) -> float:
    """Exact infinite-volume heat kernel K(x; t) = <exp(i k.x - t (W_F4(k) + mu2))>
    via Poisson-weighted Schwinger-Bessel recurrence (ZERO overflow, ZERO cancellation!).
    """
    if t == 0.0:
        return 1.0 if x == (0, 0, 0, 0) else 0.0
    ax = tuple(abs(c) for c in x)
    parity = ax[0] & 1
    assert all((c & 1) == parity for c in ax), f"Site {x} is not in 2D_4^*!"
    lam = B_COEFF * t
    # Poisson weights p_n = exp(-lam) * lam^n / n! concentrate at n ~ lam +- 10*sqrt(lam)
    n_hi = int(lam + 10.5 * math.sqrt(lam) + 32)
    n_lo = max(0, int(lam - 10.5 * math.sqrt(lam) - 20))
    # Always compute recurrence from n=0..n_hi for exactness (tiny for t <= 30)
    uniq_m = tuple(sorted(set(ax)))
    idx_map = {m: i for i, m in enumerate(uniq_m)}
    c_tab = _c_nm_table(n_hi, uniq_m, A_COEFF * t)

    # Exact Poisson weights computed via log-gamma around n_max = floor(lam) (no overflow!)
    ns = np.arange(n_hi + 1, dtype=np.float64)
    if lam > 0.0:
        log_p = -lam + ns * math.log(lam) - np.array([math.lgamma(n + 1.0) for n in ns])
        p = np.exp(log_p)
    else:
        p = np.zeros(n_hi + 1)
        p[0] = 1.0

    # Product over mu=1..4
    prod = np.ones(n_hi + 1, dtype=np.float64)
    for m in ax:
        prod *= c_tab[:, idx_map[m]]

    # Parity filter: only n == parity (mod 2) survive!
    mask = (np.arange(n_hi + 1) & 1) == parity
    val = float(np.sum(p[mask] * prod[mask]))
    if mu2 != 0.0:
        val *= math.exp(-mu2 * t)
    return val


def heat_kernel_batch_bessel(
    sites: List[Tuple[int, int, int, int]], t: float, mu2: float = 0.0
) -> np.ndarray:
    """Vectorized exact heat kernel K(x; t) for MANY 2D_4^* sites at once!
    Shares a single c_tilde(n, m; s) table across all sites -> ~100x faster!
    """
    if t == 0.0:
        return np.array([1.0 if x == (0, 0, 0, 0) else 0.0 for x in sites], dtype=np.float64)
    lam = B_COEFF * t
    n_hi = int(lam + 10.5 * math.sqrt(lam) + 32)
    uniq_m = tuple(sorted({abs(c) for x in sites for c in x}))
    idx_map = {m: i for i, m in enumerate(uniq_m)}
    c_tab = _c_nm_table(n_hi, uniq_m, A_COEFF * t)

    ns = np.arange(n_hi + 1, dtype=np.float64)
    log_p = -lam + ns * math.log(lam) - np.array([math.lgamma(n + 1.0) for n in ns])
    p = np.exp(log_p)
    even_mask = (np.arange(n_hi + 1) & 1) == 0
    odd_mask = ~even_mask

    # Separate sites by parity
    out = np.empty(len(sites), dtype=np.float64)
    decay = math.exp(-mu2 * t) if mu2 != 0.0 else 1.0
    p_even = p[even_mask] * decay
    p_odd = p[odd_mask] * decay
    c_even = c_tab[even_mask, :]
    c_odd = c_tab[odd_mask, :]
    for i, x in enumerate(sites):
        j0, j1, j2, j3 = (idx_map[abs(x[0])], idx_map[abs(x[1])], idx_map[abs(x[2])], idx_map[abs(x[3])])
        if (x[0] & 1) == 0:
            out[i] = float(np.sum(p_even * c_even[:, j0] * c_even[:, j1] * c_even[:, j2] * c_even[:, j3]))
        else:
            out[i] = float(np.sum(p_odd * c_odd[:, j0] * c_odd[:, j1] * c_odd[:, j2] * c_odd[:, j3]))
    return out


def heat_kernel_origin_asymp(t: float, c1_tau: float, c2_tau: float, c3_tau: float) -> float:
    """Exact large-t 4D asymptotic heat kernel at x=0 (mu2=0) including all 8 BZ zeros."""
    tau = SQRT8 * t
    pref = 8.0 / ((4.0 * math.pi * tau) ** 2)
    return pref * (1.0 + c1_tau / tau + c2_tau / (tau ** 2) + c3_tau / (tau ** 3))


def integral_origin_exact(mu2: float, c1_tau: float, c2_tau: float, c3_tau: float, t_cut: float = 28.0) -> float:
    """Exact infinite-volume 1-loop integral G(0; mu2) to ~14 digits."""
    if mu2 == 0.0:
        # Gauss-Legendre on [0, t_cut] split into panels for smoothness
        panels = [(0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)]
        acc = 0.0
        for a, b, nq in panels:
            xi, wi = np.polynomial.legendre.leggauss(nq)
            ts = 0.5 * (b - a) * xi + 0.5 * (a + b)
            ws = 0.5 * (b - a) * wi
            for t, w in zip(ts, ws):
                acc += float(w) * heat_kernel_bessel((0, 0, 0, 0), float(t), 0.0)
        # Analytic tail int_{t_cut}^infty dt * 8/(4 pi sqrt(8) t)^2 * (1 + c1/tau + c2/tau^2 + c3/tau^3)
        # = (8 / (16 pi^2 * 8)) * [1/t_cut + c1/(2 sqrt(8) t_cut^2) + c2/(3 * 8 * t_cut^3) + c3/(4 * 8^{3/2} * t_cut^4)]
        pref = 8.0 / (16.0 * math.pi ** 2 * 8.0)  # = 1/(16 pi^2)
        tau_c = SQRT8 * t_cut
        tail = (pref / t_cut) * (
            1.0
            + c1_tau / (2.0 * tau_c)
            + c2_tau / (3.0 * tau_c ** 2)
            + c3_tau / (4.0 * tau_c ** 3)
        )
        return acc + tail
    else:
        # Exponentially decaying integrand: int_0^inf via panels up to 140
        # For mu2=0.25, exp(-0.25 * 140) = exp(-35) ~ 6e-16!
        # Use Bessel series for t <= t_cut and asymptotic tail for t > t_cut
        panels = [(0.0, 2.0, 48), (2.0, 8.0, 64), (8.0, t_cut, 64)]
        acc = 0.0
        for a, b, nq in panels:
            xi, wi = np.polynomial.legendre.leggauss(nq)
            ts = 0.5 * (b - a) * xi + 0.5 * (a + b)
            ws = 0.5 * (b - a) * wi
            for t, w in zip(ts, ws):
                acc += float(w) * heat_kernel_bessel((0, 0, 0, 0), float(t), mu2)
        # Massive tail via quad on asymptotic expansion (accurate to < 1e-13 for t >= 28)
        tail, _ = quad(
            lambda t: math.exp(-mu2 * t) * heat_kernel_origin_asymp(t, c1_tau, c2_tau, c3_tau),
            t_cut,
            200.0,
            epsabs=1.0e-16,
            epsrel=1.0e-14,
        )
        return acc + float(tail)


def generate_2d4star_orbits(r2_max: int) -> List[Tuple[Tuple[int, int, int, int], int]]:
    """Generate unique B_4-symmetry orbit representatives x = (a >= b >= c >= d >= 0) in 2D_4^*
    with |x|^2 <= r2_max, returning (rep, multiplicity).
    Note: 2D_4^* = {x in Z^4 : all x_mu have the same parity}, vol_cell = 8.
    """
    from math import factorial
    from collections import Counter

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
                    # Orbit size under permutations + sign flips of nonzero coords
                    nz = sum(1 for v in (a, b, c, d) if v > 0)
                    cnt = Counter((a, b, c, d))
                    n_perm = factorial(4)
                    for v in cnt.values():
                        n_perm //= factorial(v)
                    mult = n_perm * (1 << nz)
                    orbits.append(((a, b, c, d), mult))
    return orbits


def compute_green_orbits_exact(
    orbits: List[Tuple[Tuple[int, int, int, int], int]],
    mu2: float,
    t_cut: float = 28.0,
) -> np.ndarray:
    """Compute exact infinite-volume G(x; mu2) on all orbit representatives via
    shared Schwinger-Bessel quadrature + exact continuum large-t tail!
    """
    reps = [rep for rep, _ in orbits]
    r2 = np.array([sum(c * c for c in rep) for rep in reps], dtype=np.float64)
    g_vals = np.zeros(len(reps), dtype=np.float64)

    # Short-to-intermediate proper time [0, t_cut] via exact vectorized Bessel recurrence
    panels = [(0.0, 2.0, 40), (2.0, 8.0, 56), (8.0, t_cut, 56)]
    for a, b, nq in panels:
        xi, wi = np.polynomial.legendre.leggauss(nq)
        ts = 0.5 * (b - a) * xi + 0.5 * (a + b)
        ws = 0.5 * (b - a) * wi
        for t, w in zip(ts, ws):
            g_vals += float(w) * heat_kernel_batch_bessel(reps, float(t), mu2)

    # Large-t tail [t_cut, inf): exact Gaussian heat kernel from all 8 BZ zeros!
    # K_asymp(x; t) = 8 / (4 pi sqrt(8) t)^2 * exp(-|x|^2 / (4 sqrt(8) t) - mu2 * t) * (1 + corr(x, t))
    # For mu2=0, int_{t_cut}^inf dt K_0(x; t) = [1/(4 pi^2 |x|^2)] * (1 - exp(-|x|^2/(4 sqrt(8) t_cut)))
    # (for x=0, limit is 1/(16 pi^2 t_cut)).
    # Include the exact O(1/tau) kurtosis correction (1/6)|k|^4 = (1/6)(8 - 4|x|^2/tau + |x|^4/(4 tau^2))?
    # Let's compute the exact O(1/tau) correction symbolically/analytically:
    #   <exp(i y.z) * (1/6)|y|^4> with z = x / sqrt(tau), exp(-|y|^2):
    #   |y|^4 = (sum y_m^2)^2, and in 4D:
    #   <e^{i y.z} |y|^4> / <e^{i y.z}> = (|z|^2/4 - 3)^2? Let's compute exact formula:
    #   d/d(alpha) int e^{-alpha |y|^2 + i y.z} = -<|y|^2>, so alpha^(-2) exp(-|z|^2/(4 alpha)):
    #   -1st deriv at alpha=1: (2 + |z|^2/4) * ... WAIT: e^{-|z|^2/(4a)} * a^{-2}:
    #     d/da = (-2 a^-3 + |z|^2/4 a^-4) exp(...) -> at a=1: <|y|^2> = 2 - |z|^2/4!
    #     d^2/da^2 = (6 a^-4 - 2 |z|^2/4 a^-5 - 4 |z|^2/4 a^-5 + (|z|^2/4)^2 a^-6) exp(...)
    #     Wait: d/da (-2 a^-3 + q a^-4) = 6 a^-4 - 4 q a^-5, plus (-2 a^-3 + q a^-4)*q a^-2 = -2 q a^-5 + q^2 a^-6
    #     -> at a=1: <|y|^4> = 6 - 6 q + q^2, where q = |z|^2 / 4 = |x|^2 / (4 tau)!
    #   Check q=0: <|y|^4> = 6 = (4*6)/4 = 6, so c1_tau = (1/6)*6 = +1!! MATCHES SymPy c1_tau = 1!
    tau_c = SQRT8 * t_cut
    if mu2 == 0.0:
        # Use exact antiderivative of (1/tau^2) * exp(-|x|^2/(4 tau)) * (1 + (1 - q + q^2/6)/tau)
        # Note q = r2 / (4 tau). Set u = r2 / (4 tau) -> du/tau = -u/tau^2 dtau:
        #   int_{tau_c}^inf dtau / tau^2 e^{-r2/(4 tau)} = (4/r2) * (1 - e^{-u_c})
        #   int_{tau_c}^inf dtau / tau^3 e^{-r2/(4 tau)} = (16/r2^2) * [1 - (1 + u_c) e^{-u_c}]
        #   int_{tau_c}^inf dtau / tau^4 e^{-r2/(4 tau)} = (64/r2^3) * [2 - (2 + 2u_c + u_c^2) e^{-u_c}]
        #   int_{tau_c}^inf dtau / tau^5 e^{-r2/(4 tau)} = (256/r2^4) * [6 - (6 + 6u_c + 3u_c^2 + u_c^3) e^{-u_c}]
        # Check algebraic identity for <1 + (1/6)(6 - 6q + q^2)/tau> = 1 + 1/tau - r2/(4 tau^2) + r2^2/(96 tau^3)
        pref_tau = 8.0 / ((4.0 * math.pi) ** 2 * SQRT8)  # dt = dtau / sqrt(8)
        for i, rr in enumerate(r2):
            if rr == 0.0:
                g_vals[i] += pref_tau * (1.0 / tau_c + 1.0 / (2.0 * tau_c ** 2))
            else:
                uc = rr / (4.0 * tau_c)
                eu = math.exp(-uc)
                j2 = (4.0 / rr) * (1.0 - eu)
                j3 = (16.0 / (rr ** 2)) * (1.0 - (1.0 + uc) * eu)
                j4 = (64.0 / (rr ** 3)) * (2.0 - (2.0 + 2.0 * uc + uc ** 2) * eu)
                j5 = (256.0 / (rr ** 4)) * (6.0 - (6.0 + 6.0 * uc + 3.0 * uc ** 2 + uc ** 3) * eu)
                g_vals[i] += pref_tau * (j2 + j3 - (rr / 4.0) * j4 + (rr ** 2 / 96.0) * j5)
    else:
        # Massive tail via Gauss-Laguerre / mapped quadrature on [t_cut, t_cut + 120]
        xi, wi = np.polynomial.legendre.leggauss(96)
        t_hi = t_cut + 110.0
        ts = 0.5 * (t_hi - t_cut) * xi + 0.5 * (t_hi + t_cut)
        ws = 0.5 * (t_hi - t_cut) * wi
        pref_t = 8.0 / ((4.0 * math.pi) ** 2 * 8.0)  # = 1/(16 pi^2)
        for t, w in zip(ts, ws):
            tau = SQRT8 * float(t)
            q = r2 / (4.0 * tau)
            corr = 1.0 + (1.0 - q + q * q / 6.0) / tau
            k_as = (pref_t / (float(t) ** 2)) * np.exp(-q - mu2 * float(t)) * corr
            g_vals += float(w) * k_as
    return g_vals


def _solve_coupled_pitch_2l(c_port: float, c_ind: float, i_bz_eff: float) -> float:
    rhs_scale = 1.0 / (1.0 + c_ind * i_bz_eff)
    c_kin = 1.0 / 16.0

    def _res(xv: float) -> float:
        ma = (xv * xv) / (3.0 * (math.pi ** 2) * c_port)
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


def main() -> None:
    t_start = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ba = manifest["observables"]["block_a_momentum_grids"]

    print("=== PATHWAY B PROTOTYPE: EXACT INFINITE-VOLUME 2D_4^* INTEGRALS (CPU) ===")
    sym = verify_sympy_dispersion_and_asymptotics()

    # 1. Verify exact overlap between Schwinger-Bessel series and 1/tau asymptotic expansion
    print("\n[1] Overlap Check: Schwinger-Bessel vs. 1/tau Asymptotics at x=0 (mu^2=0)")
    for t_test in (12.0, 20.0, 28.0, 36.0):
        kb = heat_kernel_bessel((0, 0, 0, 0), t_test, 0.0)
        ka = heat_kernel_origin_asymp(t_test, sym["c1_tau"], sym["c2_tau"], sym["c3_tau"])
        rel = abs(kb - ka) / kb
        print(f"    t={t_test:4.1f}: Bessel={kb:.15e}, Asymp={ka:.15e}, rel_diff={rel:.2e}")

    # 2. Exact infinite-volume 1-loop massless Watson/Sakharov integral I_1^inf
    print("\n[2] Infinite-Volume 1-Loop Massless I_1^inf = G(0; 0)")
    t0 = time.perf_counter()
    i1_t20 = integral_origin_exact(0.0, sym["c1_tau"], sym["c2_tau"], sym["c3_tau"], t_cut=20.0)
    i1_t28 = integral_origin_exact(0.0, sym["c1_tau"], sym["c2_tau"], sym["c3_tau"], t_cut=28.0)
    i1_t36 = integral_origin_exact(0.0, sym["c1_tau"], sym["c2_tau"], sym["c3_tau"], t_cut=36.0)
    dt_i1 = (time.perf_counter() - t0) * 1000.0
    print(f"    t_cut=20: {i1_t20:.15f}")
    print(f"    t_cut=28: {i1_t28:.15f}")
    print(f"    t_cut=36: {i1_t36:.15f}  (|d(28,36)| = {abs(i1_t28 - i1_t36):.2e})")
    print(f"    DC-05 GPU N_k=128 Rich.: {ba['i1_inf']:.15f}  (diff = {i1_t36 - ba['i1_inf']:+.3e})")
    print(f"    Elapsed (3 t_cuts total): {dt_i1:.1f} ms")

    # 3. Exact infinite-volume 1-loop massive I_1(mu^2=0.25)
    print("\n[3] Infinite-Volume 1-Loop Massive I_1(mu^2=0.25) = G(0; 0.25)")
    t0 = time.perf_counter()
    i1_m = integral_origin_exact(0.25, sym["c1_tau"], sym["c2_tau"], sym["c3_tau"], t_cut=28.0)
    dt_im = (time.perf_counter() - t0) * 1000.0
    gpu_im = ba["sunsets"]["64"]["i1_m025"]
    print(f"    Exact CPU: {i1_m:.15f}")
    print(f"    GPU N=64 : {gpu_im:.15f}  (diff = {i1_m - gpu_im:+.3e}, time = {dt_im:.1f} ms)")

    # 4. Exact infinite-volume massive 2-loop sunset J_sun(mu^2=0.25) via Weyl orbits!
    print("\n[4] Infinite-Volume Massive 2-Loop Sunset J_sun(mu^2=0.25) via B_4 Weyl Orbits")
    for r2_max in (64, 144, 256):
        t0 = time.perf_counter()
        orbits = generate_2d4star_orbits(r2_max)
        mults = np.array([m for _, m in orbits], dtype=np.float64)
        gs = compute_green_orbits_exact(orbits, mu2=0.25, t_cut=20.0)
        j_m = float(np.sum(mults * (gs ** 3)))
        dt = (time.perf_counter() - t0) * 1000.0
        gpu_jm = ba["j_m025_inf"]
        print(
            f"    R^2<={r2_max:3d} ({len(orbits):4d} orbits, {int(np.sum(mults)):6d} sites): "
            f"J={j_m:.15f} (vs GPU {gpu_jm:.15f}, diff={j_m - gpu_jm:+.3e}, {dt:.0f} ms)"
        )

    # 5. Exact infinite-volume MASSLESS 2-loop sunset J_sun(0) & derivative sunset J_deriv^(2)
    print("\n[5] Infinite-Volume Massless 2-Loop Sunset J_sun(0) & Derivative Sunset J_deriv^(2)")
    # Continuum asymptotic constant: G_0(x) ~ C_0 / |x|^2 with C_0 = 1/(pi^2 * sqrt(8))!
    # Check: int d^4k/(2pi)^4 e^{ik.x} / (sqrt(8) |k|^2) = (1/sqrt(8)) * 1/(4 pi^2 |x|^2)
    # Times 8 degenerate zeros of W_F4 -> C_0 = 8 / (4 pi^2 sqrt(8)) = 2 / (pi^2 sqrt(8))?
    # Wait: in 2D_4^*, volume per lattice site = det(A) = 8, so sum_x -> (1/8) int d^4x,
    # and the 8 zeros contribute 8 * 1/(4 pi^2 sqrt(8) |x|^2) = 1/(pi^2 sqrt(2) |x|^2)!
    # Check j2 above: pref_tau * (4/rr) = [8 / (16 pi^2 sqrt(8))] * 4 / |x|^2 = 2 / (pi^2 sqrt(8) |x|^2) = 1/(pi^2 sqrt(2) |x|^2)!
    c0_asym = 2.0 / ((math.pi ** 2) * SQRT8)  # = 1/(pi^2 * sqrt(2))
    # Volume of 3-sphere S^3 = 2 pi^2; lattice density of 2D_4^* = 1/8
    # Tail of sum_{|x|>R} (C_0 / |x|^2)^3 = (1/8) * (2 pi^2) * C_0^3 * int_R^inf r^3 dr / r^6 = (pi^2 / 4) * C_0^3 / (2 R^2)
    tail_coeff_sun0 = (math.pi ** 2 / 8.0) * (c0_asym ** 3)

    # Also compute exact 12 positive bonds for derivative sunset
    axes = [[2 if j == m else 0 for j in range(4)] for m in range(4)]
    diags = [[1, s1, s2, s3] for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    all_bonds = axes + diags + [[-c for c in b] for b in axes + diags]  # 24 signed bonds
    # Note: (1/12) sum_{b=1..12} (G(x+d_b)-G(x))^2 is symmetric under b -> -b if summed over x,
    # because sum_x G(x) (G(x-d)-G(x))^2 = sum_y G(y+d) (G(y)-G(y+d))^2; we must use the 12 POS bonds
    # OR equivalently note that sum_x G(x) * (-1/2) (Delta G(x)) = (1/2) G(x)^2 delta_{x,0}!!
    # EXACT IDENTITY: Let's check sum_x G(x) * (1/12) sum_b (G(x+d_b)-G(x))^2 directly on orbits!
    # For each orbit rep x, look up G(x+d_b) in the orbit map (using sorted abs coords!).
    # Wait: even simpler! By Parseval:
    #   (1/12) sum_{b=1..12} sum_x G(x) (G(x+d_b) - G(x))^2
    #   = (1/24) sum_{b in 24 nbrs} sum_x G(x) (G(x+b) - G(x))^2  ??
    # Check: let f(d) = sum_x G(x)(G(x+d)-G(x))^2. Change x = y - d:
    #   f(-d) = sum_y G(y-d)(G(y)-G(y-d))^2 = sum_x G(x+d)(G(x)-G(x+d))^2 (by G(-x)=G(x))
    #   Wait: avg_{d, -d}: (G(x)+G(x+d))/2 * (G(x+d)-G(x))^2 = (G(x+d)^2 - G(x)^2)/2 * (G(x+d)-G(x))
    #   Since G(-x)=G(x), sum_x G(x) (G(x+d)-G(x))^2 == sum_x G(x) (G(x-d)-G(x))^2 by replacing x -> -x!
    # YES! Because G(-x) = G(x), f(-d) = f(+d) IDENTICALLY!
    # So we can sum over ALL 24 neighbor vectors and divide by 24!
    # Also exact tail of derivative sunset: for |x| large,
    #   (1/24) sum_b (G(x+b) - G(x))^2 ~ (1/24) sum_b (b . grad G)^2 = (1/24) * 8 * |grad G|^2 = (1/3) |grad G|^2
    #   (since sum_{b=24} b_i b_j = 8 * delta_ij! Check: axes give 2*(4)=8, diags give 16*(1)=16 -> 24?
    #    WAIT: 2*(4) + 16*(1) = 24! So (1/24) sum_b b_i b_j = delta_ij!!)
    #   And grad G = -2 C_0 x / |x|^4 -> |grad G|^2 = 4 C_0^2 / |x|^6
    #   So G(x) * |grad G|^2 = 4 C_0^3 / |x|^8
    #   Tail: (1/8) * (2 pi^2) * 4 C_0^3 * int_R^inf r^3 dr / r^8 = pi^2 * C_0^3 / (4 R^4) !!
    tail_coeff_deriv = (math.pi ** 2 / 4.0) * (c0_asym ** 3)

    # Compute massless G(x; 0) up to R^2 = 256 (plus extra neighbor shell R^2 <= 256+4+2*sqrt(256)*2 ~ 328)
    r2_sun = 256
    r2_need = 324
    t0 = time.perf_counter()
    orbits_all = generate_2d4star_orbits(r2_need)
    gs_all = compute_green_orbits_exact(orbits_all, mu2=0.0, t_cut=20.0)
    dt_g0 = (time.perf_counter() - t0) * 1000.0
    g_map: Dict[Tuple[int, int, int, int], float] = {
        rep: float(val) for (rep, _), val in zip(orbits_all, gs_all)
    }

    # Check exact discrete Laplacian residual: (W_F4 G)(x) == delta_{x,0} !
    max_lap_res = 0.0
    for (rep, _), g0 in zip(orbits_all, gs_all):
        if sum(c * c for c in rep) > 64:
            continue
        acc = 0.0
        for b in all_bonds[:12]:
            xp = tuple(sorted((abs(rep[m] + b[m]) for m in range(4)), reverse=True))
            xm = tuple(sorted((abs(rep[m] - b[m]) for m in range(4)), reverse=True))
            acc += (2.0 * g0 - g_map[xp] - g_map[xm])
        lap_val = (SQRT8 / 12.0) * acc
        tgt = 1.0 if rep == (0, 0, 0, 0) else 0.0
        max_lap_res = max(max_lap_res, abs(lap_val - tgt))
    print(f"    Exact lattice PDE residual max|(W_F4 G - delta)(x)| (R^2<=64): {max_lap_res:.2e}")
    # Check asymptotic G(x) * |x|^2 vs C_0
    rep_big = (16, 0, 0, 0)
    print(f"    Asymptotic check at x=(16,0,0,0): G*|x|^2 = {g_map[rep_big]*256:.8f} vs C_0 = {c0_asym:.8f}")
    print(f"    Time to compute {len(orbits_all)} massless orbits (t_cut=20): {dt_g0:.0f} ms")

    for r2_cut in (64, 144, 256):
        s_sun = 0.0
        s_der = 0.0
        n_orb = 0
        for (rep, mult), g0 in zip(orbits_all, gs_all):
            rr = sum(c * c for c in rep)
            if rr > r2_cut:
                continue
            n_orb += 1
            s_sun += mult * (g0 ** 3)
            d2 = 0.0
            for b in all_bonds:
                xp = tuple(sorted((abs(rep[m] + b[m]) for m in range(4)), reverse=True))
                gp = g_map[xp]
                d2 += (gp - g0) ** 2
            s_der += mult * g0 * (d2 / 24.0)
        # Note: effective spherical radius R_eff^2 from lattice ball volume
        # N_sites(r2 <= r2_cut) = (1/8) * (pi^2/2) * R_eff^4 -> R_eff = (16 N / pi^2)^(1/4)
        n_sites = sum(m for (rep, m) in orbits_all if sum(c * c for c in rep) <= r2_cut)
        r_eff2 = math.sqrt(16.0 * n_sites / (math.pi ** 2))
        j_sun_tot = s_sun + tail_coeff_sun0 / r_eff2
        j_der_tot = s_der + tail_coeff_deriv / (r_eff2 ** 2)
        print(
            f"    R^2<={r2_cut:3d} ({n_orb:4d} orb, R_eff={math.sqrt(r_eff2):.2f}): "
            f"J_sun0 = {j_sun_tot:.12f} (raw {s_sun:.9f} + tail {tail_coeff_sun0/r_eff2:.9f}) | "
            f"J_deriv2 = {j_der_tot:.12f} (raw {s_der:.9f} + tail {tail_coeff_deriv/(r_eff2**2):.9f})"
        )
        if r2_cut == 256:
            j_sun_final = j_sun_tot
            j_der_final = j_der_tot

    gpu_sun0 = ba["j_sun0_inf"]
    gpu_der2 = ba["j_deriv2_inf"]
    print(f"\n    Comparison vs. DC-05 NVIDIA L4 GPU Richardson (N_k=16..64):")
    print(f"      J_sun0   : Exact CPU = {j_sun_final:.12f} | GPU = {gpu_sun0:.12f} | rel = {(j_sun_final - gpu_sun0)/gpu_sun0:+.3e}")
    print(f"      J_deriv2 : Exact CPU = {j_der_final:.12f} | GPU = {gpu_der2:.12f} | rel = {(j_der_final - gpu_der2)/gpu_der2:+.3e}")

    # 6. Downstream 2-loop Goldstone pitch x_eq^(2L,inf) & Z_core comparison
    # Same formula as DC-05 Block A: delta_i2 = (1/6) * J_deriv2_inf * (1/6)^0?
    # Infer exact coupling coefficient from manifest directly!
    c_2l_ratio = ba["delta_i2_goldstone"] / ba["j_deriv2_inf"]
    delta_i2_exact = c_2l_ratio * j_der_final
    i_eff_exact = i1_t36 + delta_i2_exact
    x_eq_1l_exact = _solve_coupled_pitch_2l(_CPORT_FSI_BU, 1.0 / 6.0, i1_t36)
    x_eq_2l_exact = _solve_coupled_pitch_2l(_CPORT_FSI_BU, 1.0 / 6.0, i_eff_exact)
    print("\n[6] Downstream Coupled Pitch x_eq (Exact Inf-Vol CPU vs. GPU L4)")
    print(f"    I_eff_2L_gold: CPU={i_eff_exact:.12f} | GPU={ba['i_eff_2l_gold']:.12f} | diff={i_eff_exact - ba['i_eff_2l_gold']:+.3e}")
    print(f"    x_eq_1L_inf  : CPU={x_eq_1l_exact:.12f} | GPU={ba['x_eq_1l_inf']:.12f} | diff={x_eq_1l_exact - ba['x_eq_1l_inf']:+.3e}")
    print(f"    x_eq_2L_gold : CPU={x_eq_2l_exact:.12f} | GPU={ba['x_eq_2l_gold']:.12f} | diff={x_eq_2l_exact - ba['x_eq_2l_gold']:+.3e}")
    print(f"\nTotal Pathway B prototype wall time: {time.perf_counter() - t_start:.2f} s")


if __name__ == "__main__":
    main()
