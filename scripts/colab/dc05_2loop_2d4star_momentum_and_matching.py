"""Tier 2 Colab GPU Campaign DC-05 (Round 139 / L5.2.33 & L5.2.33a_NOGO):
Full IEEE-754 `float64` / `complex128` 4D `2D_4^*` Discrete Momentum Grids,
2-Loop Goldstone Sunsets, Symanzik `(1, -1/12)` Bloch Propagator, `L_s = 12`
Shamir DW-PV 1-Loop / 2-Loop Tadpole-Improved Matching, and `8^4 / 12^4 / 16^4`
`SU(2)_{L,R}` Symanzik Weak-Coupling Monte Carlo.

Three Self-Contained GPU Verification Blocks (12 Quantitative Gates):
  - Block A (4D Momentum Grids, `float64/complex128`):
      * A1: Antiperiodic 1-loop `2D_4^*` Sakharov/Watson integral `I_1(N_k)`
        across `N_k in {16, 24, 32, 48, 64, 96, 128}` (`--smoke`: `{8, 12, 16}`).
      * A2: Exact 4D `torch.fft.fftn` primitive-cell `2D_4^*` non-factorizable
        2-loop sunsets `J_sun^(0)(N_k)`, shift-symmetric Goldstone derivative
        sunset `J_deriv^(2)(N_k)`, and massive regulated sunset `J_sun(mu^2=0.25)`
        across `N_k in {16, 24, 32, 48, 64}` (`--smoke`: `{8, 12, 16}`), plus
        brute-force `N_k = 4` double-momentum Parseval cross-check (`< 1e-13`).
      * Propagates 2-loop Goldstone correction into coupled Hoppe-Osmotic-4Form
        equilibrium pitch `x_eq^(2L)` and Beltrami permittivity `Z_core^(2L)`.
  - Block B (12-Bond Symanzik Bloch + `L_s = 12` Shamir 1L/2L Matching):
      * B1: Exact 12x12 `2D_4^*` Symanzik `(1, -1/12)` Bloch gluon propagator
        across `L in {8, 12, 16, 24, 32}` (`--smoke`: `{4, 6, 8}`), yielding
        `F_tri^inf`, `F_rho^inf`, `T_gluon_sym`, `c_1^tri(N_c)`, `c_1^rho(N_c)`
        for `N_c in {2, 4}` with `O(L^-4)` Richardson convergence.
      * B2: Exact 12x12 chiral-block `L_s = 12` Shamir DW-PV vacuum polarization
        (cross-checked against brute-force 48x48 `< 1e-12`) across
        `L in {16, 24, 32, 48}` and `q in {0.60, 0.45, 0.30, 0.20}` (`--smoke`:
        `{8, 12, 16}` and `{0.60, 0.45, 0.30}`), extracting `p_1^(f,Shamir)`
        and exact mean-field link-dressing derivative `dp_1^(f)/dM_0|_{M_0=1}`
        giving 2-loop TI shift `p_2^(f,TI) = (dp_1/dM_0) * (4/3) c_1^tri(N_c)`.
  - Block C (`8^4, 12^4, 16^4` `SU(2)_{L,R}` `2D_4^*` Weak-Coupling MC):
      * Exact quaternion (`SU(2)`) 17-color Kennedy-Pendleton heatbath + 3x
        overrelaxation MC on `2D_4^*` Symanzik `(1, -1/12)` at
        `beta_2 in {12, 16, 24, 32}` (`g_0^2 = 4 / beta_2`), hot-vs-cold
        equilibration check on `12^4` (`beta_2 = 16`), 8-block jackknife SEs,
        and inverse-variance WLS regression for `c_2^tri(SU(2))` & `c_2^rho(SU(2))`,
        retiring `f07`'s `L = 6` `+0.011` placeholder.

Standalone script (zero `pft5` imports) runnable directly via `colab exec -s <NAME> -f`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

JOB_ID = "dc05_2loop_2d4star_momentum_and_matching"
GIT_COMMIT_REF = "round139_dc05_2loop_2d4star_momentum_and_matching"

# Frozen pure-BU lattice/homogenized inputs (zero empirical GeV/PDG units)
_LAM1_DISP_BU = 4.54208796
_CPORT_FSI_BU = 0.631623
_SIGMA_U2_BU = 0.79663464
_SIGMA_UMAG_BU = 0.92336717
_I1_L1111_REF = 0.19548870
_P1_SH12_R68_REF = -0.003639256865279461
_C1_TRI_SU4_F07_L16_REF = 0.41063666872824445
_C1_RHO_SU4_F07_L16_REF = 0.7069099931534301
_C_5_36PI2 = 5.0 / (36.0 * (math.pi ** 2))


# =============================================================================
# 1. EXACT 2D_4^* GEOMETRY & 17-COLOR SUBLATTICE COLORING
# =============================================================================
def _build_2d4star_base() -> Dict[str, Any]:
    axes = [np.array([2 if k == m else 0 for k in range(4)], dtype=int) for m in range(4)]
    diags = [
        np.array([1, s1, s2, s3], dtype=int)
        for s1 in (1, -1)
        for s2 in (1, -1)
        for s3 in (1, -1)
    ]
    pos_bonds = [tuple(int(x) for x in v) for v in (axes + diags)]
    bond_to_signed: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {
        b: (i, 1) for i, b in enumerate(pos_bonds)
    }
    bond_to_signed.update({tuple(-c for c in b): (i, -1) for i, b in enumerate(pos_bonds)})
    all_vecs = list(pos_bonds) + [tuple(-c for c in b) for b in pos_bonds]
    set_vecs = set(all_vecs)

    a_mat = np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=int).T
    a_inv = np.linalg.inv(a_mat.astype(np.float64))

    def vec_to_dp(v: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        f = a_inv @ np.array(v, dtype=np.float64)
        r = np.rint(f).astype(int)
        return (int(r[0]), int(r[1]), int(r[2]), int(r[3]))

    seen_tri = set()
    triangles: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2 and u < v:
                diff = tuple(v[m] - u[m] for m in range(4))
                if diff in set_vecs:
                    pts = [(0, 0, 0, 0), u, v]
                    m0 = min(pts)
                    canon = tuple(sorted(tuple(p[k] - m0[k] for k in range(4)) for p in pts))
                    if canon not in seen_tri:
                        seen_tri.add(canon)
                        triangles.append((u, v, diff))
    assert len(triangles) == 32

    seen_rho = set()
    rhombi: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2:
                k1 = tuple(sorted([u, v]))
                k2 = tuple(sorted([tuple(-c for c in u), tuple(-c for c in v)]))
                key = min(k1, k2)
                if key not in seen_rho:
                    seen_rho.add(key)
                    rhombi.append((key[0], key[1]))
    assert len(rhombi) == 48

    tri_spec = []
    for u, v, diff in triangles:
        segs = (((0, 0, 0, 0), u), (u, diff), (v, tuple(-c for c in v)))
        elist = []
        for st, vec in segs:
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else tuple(st[m] + vec[m] for m in range(4))
            elist.append((vec_to_dp(base), bi, sgn))
        tri_spec.append(elist)

    rho_spec = []
    for u, v in rhombi:
        uv = tuple(u[m] + v[m] for m in range(4))
        segs = (((0, 0, 0, 0), u), (u, v), (uv, tuple(-c for c in u)), (v, tuple(-c for c in v)))
        elist = []
        for st, vec in segs:
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else tuple(st[m] + vec[m] for m in range(4))
            elist.append((vec_to_dp(base), bi, sgn))
        rho_spec.append(elist)

    tri_staple_rel: List[List[Tuple[Tuple[Tuple[int, int, int, int], int, int], ...]]] = [
        [] for _ in range(12)
    ]
    for elist in tri_spec:
        for pos in range(3):
            dp0, bi0, sg0 = elist[pos]
            dp1, bi1, sg1 = elist[(pos + 1) % 3]
            dp2, bi2, sg2 = elist[(pos + 2) % 3]
            rel1 = (tuple(dp1[m] - dp0[m] for m in range(4)), bi1, sg1)
            rel2 = (tuple(dp2[m] - dp0[m] for m in range(4)), bi2, sg2)
            if sg0 == 1:
                tri_staple_rel[bi0].append((rel1, rel2))
            else:
                tri_staple_rel[bi0].append(
                    ((rel2[0], rel2[1], -rel2[2]), (rel1[0], rel1[1], -rel1[2]))
                )

    rho_staple_rel: List[List[Tuple[Tuple[Tuple[int, int, int, int], int, int], ...]]] = [
        [] for _ in range(12)
    ]
    for elist in rho_spec:
        for pos in range(4):
            dp0, bi0, sg0 = elist[pos]
            dp1, bi1, sg1 = elist[(pos + 1) % 4]
            dp2, bi2, sg2 = elist[(pos + 2) % 4]
            dp3, bi3, sg3 = elist[(pos + 3) % 4]
            rel1 = (tuple(dp1[m] - dp0[m] for m in range(4)), bi1, sg1)
            rel2 = (tuple(dp2[m] - dp0[m] for m in range(4)), bi2, sg2)
            rel3 = (tuple(dp3[m] - dp0[m] for m in range(4)), bi3, sg3)
            if sg0 == 1:
                rho_staple_rel[bi0].append((rel1, rel2, rel3))
            else:
                rho_staple_rel[bi0].append(
                    (
                        (rel3[0], rel3[1], -rel3[2]),
                        (rel2[0], rel2[1], -rel2[2]),
                        (rel1[0], rel1[1], -rel1[2]),
                    )
                )

    # Greedy periodic unit-cell coloring on L = 4 unit cell
    l4 = 4
    n4 = l4 ** 4
    adj = [set() for _ in range(n4 * 12)]
    for c0 in range(l4):
        for c1 in range(l4):
            for c2 in range(l4):
                for c3 in range(l4):
                    s0 = ((c0 * l4 + c1) * l4 + c2) * l4 + c3
                    for bi in range(12):
                        e0 = s0 * 12 + bi
                        for rels in (tri_staple_rel[bi], rho_staple_rel[bi]):
                            for st in rels:
                                for dp, bj, _ in st:
                                    s1 = (
                                        ((((c0 + dp[0]) % l4) * l4 + ((c1 + dp[1]) % l4)) * l4 + ((c2 + dp[2]) % l4))
                                        * l4
                                        + ((c3 + dp[3]) % l4)
                                    )
                                    e1 = s1 * 12 + bj
                                    adj[e0].add(e1)
                                    adj[e1].add(e0)
    unit_colors = [-1] * (n4 * 12)
    for e in range(n4 * 12):
        used = {unit_colors[nb] for nb in adj[e] if unit_colors[nb] >= 0}
        c = 0
        while c in used:
            c += 1
        unit_colors[e] = c
    n_colors = max(unit_colors) + 1
    assert n_colors <= 20

    bond_dp = [vec_to_dp(b) for b in pos_bonds]
    # Verify exact reconstruction of pos_bonds from bond_dp
    for b, dp in zip(pos_bonds, bond_dp):
        recon = tuple(int(v) for v in (a_mat @ np.array(dp, dtype=int)))
        assert recon == b

    return {
        "pos_bonds": pos_bonds,
        "bond_dp": bond_dp,
        "a_mat_int": a_mat,
        "tri_spec": tri_spec,
        "rho_spec": rho_spec,
        "tri_staple_rel": tri_staple_rel,
        "rho_staple_rel": rho_staple_rel,
        "unit_colors": np.array(unit_colors, dtype=np.int32).reshape(4, 4, 4, 4, 12),
        "n_colors": n_colors,
    }


def _fit_power_order_3grid(
    n_vals: Tuple[int, int, int], y_vals: Tuple[float, float, float], lo: float = 0.3, hi: float = 8.0
) -> float:
    n1, n2, n3 = (float(x) for x in n_vals)
    d12 = abs(y_vals[0] - y_vals[1])
    d23 = abs(y_vals[1] - y_vals[2])
    if d23 < 1.0e-30:
        return 4.0
    target = d12 / d23
    a, b = lo, hi
    for _ in range(60):
        mid = 0.5 * (a + b)
        ratio = (n1 ** (-mid) - n2 ** (-mid)) / (n2 ** (-mid) - n3 ** (-mid))
        if ratio < target:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def _richardson_2grid(n_coarse: int, y_coarse: float, n_fine: int, y_fine: float, order: float) -> float:
    w_f = float(n_fine) ** order
    w_c = float(n_coarse) ** order
    return (w_f * y_fine - w_c * y_coarse) / (w_f - w_c)


# =============================================================================
# 2. BLOCK A: GPU-SCALE 4D 2D_4^* 1-LOOP & 2-LOOP GOLDSTONE SUNSETS
# =============================================================================
def _w_f4_cartesian_1l(nk: int, device: torch.device) -> float:
    """Antiperiodic half-grid 1-loop 2D_4^* Sakharov/Watson integral I_1(N_k) = <1/W_F4(k)>."""
    m_h = nk // 2
    kh = (2.0 * math.pi / float(nk)) * (torch.arange(m_h, dtype=torch.float64, device=device) + 0.5)
    c1 = torch.cos(kh)
    h2 = 1.0 - torch.cos(2.0 * kh)
    sqrt8 = math.sqrt(8.0)

    # Chunk over i0 to keep peak VRAM tiny even at N_k = 128 (m_h = 64 -> 64^4 = 16.8M pts)
    sum_inv = 0.0
    total = float(m_h ** 4)
    h2_3 = h2[:, None, None] + h2[None, :, None] + h2[None, None, :]
    c1_3 = c1[:, None, None] * c1[None, :, None] * c1[None, None, :]
    for i0 in range(m_h):
        wf4 = sqrt8 * ((1.0 / 6.0) * (h2[i0] + h2_3) + (4.0 / 3.0) * (1.0 - c1[i0] * c1_3))
        sum_inv += float(torch.sum(1.0 / wf4).item())
    return sum_inv / total


def _w_f4_primitive_grid(
    n_sz: int, bond_dp: List[Tuple[int, int, int, int]], device: torch.device, antiperiodic: bool = False
) -> torch.Tensor:
    """Exact 12-bond W_F4(u) on the primitive 2D_4^* reciprocal torus (shape N^4)."""
    shift = 0.5 if antiperiodic else 0.0
    u1d = (2.0 * math.pi / float(n_sz)) * (torch.arange(n_sz, dtype=torch.float64, device=device) + shift)
    # Build bond phases without materializing a giant (N,N,N,N,4) array
    wf4 = torch.zeros((n_sz, n_sz, n_sz, n_sz), dtype=torch.float64, device=device)
    for d0, d1, d2, d3 in bond_dp:
        ph = (
            d0 * u1d[:, None, None, None]
            + d1 * u1d[None, :, None, None]
            + d2 * u1d[None, None, :, None]
            + d3 * u1d[None, None, None, :]
        )
        wf4.add_(1.0 - torch.cos(ph))
    wf4.mul_(math.sqrt(8.0) / 6.0)
    return wf4


def _verify_fft_sunset_vs_bruteforce(
    bond_dp: List[Tuple[int, int, int, int]], device: torch.device
) -> Dict[str, float]:
    """Cross-check exact 4D FFT sunset J_sun(mu^2=1) and derivative sunset against brute-force double sum on N=4."""
    n_sz = 4
    mu2 = 1.0
    wf4 = _w_f4_primitive_grid(n_sz, bond_dp, device, antiperiodic=False)
    gk = 1.0 / (wf4 + mu2)
    vol = float(n_sz ** 4)
    # Real-space Green's function: G(x) = (1/V) sum_k G(k) e^{i k.x} == ifftn(gk)
    gx = torch.fft.ifftn(gk).real
    # Convolution theorem: (1/V^2) sum_{k,p} G(k) G(p) G(-k-p) == sum_x G(x)^3
    # (torch.fft.ifftn already includes the 1/V factor inside G(x)).
    j_fft = float(torch.sum(gx * gx * gx).item())

    # Derivative sunset in position space:
    # sum_b (G(x + d_b) - G(x))^2 / 12  <-->  sum_b |1 - e^{-i k.d_b}|^2 / 12 * |hat_G(k)|^2
    d_sq_sum = torch.zeros_like(gx)
    for d0, d1, d2, d3 in bond_dp:
        diff = torch.roll(gx, shifts=(-d0, -d1, -d2, -d3), dims=(0, 1, 2, 3)) - gx
        d_sq_sum.add_(diff * diff)
    d_sq_sum.mul_(1.0 / 12.0)
    j_deriv_fft = float(torch.sum(gx * d_sq_sum).item())

    # Brute-force double momentum sum on N = 4 (256 x 256 = 65,536 pairs)
    gk_np = gk.cpu().numpy()
    u1d = (2.0 * math.pi / float(n_sz)) * np.arange(n_sz, dtype=np.float64)
    # Momentum factor for derivative vertex: (1/12) sum_b (e^{i p.d_b} - 1)(e^{i (-k-p).d_b} - 1)
    # sum_x G(x) (Delta_b G(x))^2 = (1/V^2) sum_{k,p} G(k) G(p) G(-k-p) * (e^{i p.d_b}-1)(e^{-i (k+p).d_b}-1)
    idx = [(i0, i1, i2, i3) for i0 in range(n_sz) for i1 in range(n_sz) for i2 in range(n_sz) for i3 in range(n_sz)]
    g_flat = np.array([gk_np[t] for t in idx], dtype=np.float64)
    dp_arr = np.array(bond_dp, dtype=np.int64)
    idx_arr = np.array(idx, dtype=np.int64)
    # Precompute phase factor (256, 12) = exp(i k.d_b) - 1
    ph_all = np.exp(1.0j * (idx_arr @ dp_arr.T) * (2.0 * math.pi / float(n_sz))) - 1.0

    j_bf = 0.0
    j_deriv_bf = 0.0
    for a, (k0, k1, k2, k3) in enumerate(idx):
        ga = g_flat[a]
        for b, (p0, p1, p2, p3) in enumerate(idx):
            q0 = (-k0 - p0) % n_sz
            q1 = (-k1 - p1) % n_sz
            q2 = (-k2 - p2) % n_sz
            q3 = (-k3 - p3) % n_sz
            c_idx = ((q0 * n_sz + q1) * n_sz + q2) * n_sz + q3
            w = ga * g_flat[b] * g_flat[c_idx]
            j_bf += w
            # Note: torch.roll(-d) puts x+d at x, so FT of G(x+d)-G(x) is (e^{+i p.d} - 1) G(p)
            j_deriv_bf += w * float(np.real(np.mean(ph_all[b] * ph_all[c_idx])))
    j_bf /= vol * vol
    j_deriv_bf /= vol * vol

    return {
        "j_sun_fft": j_fft,
        "j_sun_bf": j_bf,
        "j_sun_err": abs(j_fft - j_bf),
        "j_deriv_fft": j_deriv_fft,
        "j_deriv_bf": j_deriv_bf,
        "j_deriv_err": abs(j_deriv_fft - j_deriv_bf),
        "i1_zero_mode_err": abs(float(gx[0, 0, 0, 0].item()) - float(torch.mean(gk).item())),
    }


def _eval_2d4star_sunsets_fft(
    n_sz: int, bond_dp: List[Tuple[int, int, int, int]], device: torch.device
) -> Dict[str, float]:
    """Compute exact 4D primitive-cell 2D_4^* 1-loop & 2-loop sunsets via float64 FFT."""
    wf4 = _w_f4_primitive_grid(n_sz, bond_dp, device, antiperiodic=False)
    vol = float(n_sz ** 4)
    # Zero-mode subtracted massless propagator G_0(k)
    gk0 = torch.zeros_like(wf4)
    mask = wf4 > 1.0e-12
    gk0[mask] = 1.0 / wf4[mask]
    i1_per = float(torch.sum(gk0).item() / vol)

    # Massless zero-mode-subtracted sunsets (ifftn already includes 1/V)
    gx0 = torch.fft.ifftn(gk0).real
    i1_gx0_err = abs(float(gx0[0, 0, 0, 0].item()) - i1_per)
    j_sun_0 = float(torch.sum(gx0 * gx0 * gx0).item())
    # Exact 2-loop shift-symmetric Goldstone derivative sunset:
    # sum_x G_0(x) * (1/12) sum_b (G_0(x + d_b) - G_0(x))^2
    d_sq_sum = torch.zeros_like(gx0)
    for d0, d1, d2, d3 in bond_dp:
        diff = torch.roll(gx0, shifts=(-d0, -d1, -d2, -d3), dims=(0, 1, 2, 3)) - gx0
        d_sq_sum.add_(diff * diff)
    d_sq_sum.mul_(1.0 / 12.0)
    j_deriv_2 = float(torch.sum(gx0 * d_sq_sum).item())
    # Also compute massive regulated sunset at mu^2 = 0.25
    del gx0, d_sq_sum, gk0
    gkm = 1.0 / (wf4 + 0.25)
    gxm = torch.fft.ifftn(gkm).real
    j_sun_m025 = float(torch.sum(gxm * gxm * gxm).item())
    i1_m025 = float(gxm[0, 0, 0, 0].item())
    del wf4, gkm, gxm
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "N": n_sz,
        "i1_per": i1_per,
        "i1_gx0_err": i1_gx0_err,
        "j_sun_0": j_sun_0,
        "j_deriv_2": j_deriv_2,
        "i1_m025": i1_m025,
        "j_sun_m025": j_sun_m025,
    }


def _solve_coupled_pitch_2l(c_port: float, c_ind: float, i_bz_eff: float) -> float:
    """Solve coupled Hoppe-Osmotic-4Form equilibrium pitch x_eq via safeguarded bisection."""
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


def _horn_pitch_bu() -> float:
    eta_h_horn = 2.0 * math.pi * (3.0 - 2.0 * math.sqrt(2.0))
    eta_c_conv = math.sqrt(3.0) / _LAM1_DISP_BU
    return math.sqrt(math.pi * eta_c_conv * (4.0 / 3.0) / eta_h_horn)


def run_block_a_momentum_grids(
    base: Dict[str, Any], device: torch.device, smoke: bool = False
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    print("  [Block A] Starting 4D 2D_4^* 1-loop & 2-loop FFT sunset grids...", flush=True)

    # A1: Antiperiodic 1-loop Sakharov/Watson integral
    nk_1l = (8, 12, 16) if smoke else (16, 24, 32, 48, 64, 96, 128)
    i1_anti: Dict[str, float] = {}
    for nk in nk_1l:
        i1_anti[str(nk)] = _w_f4_cartesian_1l(nk, device)
        print(f"    A1 I_1_anti(N_k={nk:3d}) = {i1_anti[str(nk)]:.12f}", flush=True)

    tri_1l = nk_1l[-3:]
    p_1l = _fit_power_order_3grid(
        tri_1l, (i1_anti[str(tri_1l[0])], i1_anti[str(tri_1l[1])], i1_anti[str(tri_1l[2])])
    )
    i1_inf = _richardson_2grid(tri_1l[1], i1_anti[str(tri_1l[1])], tri_1l[2], i1_anti[str(tri_1l[2])], 2.0)

    # A2: Brute-force vs 4D FFT cross-check on N=4
    bf_check = _verify_fft_sunset_vs_bruteforce(base["bond_dp"], device)
    print(
        f"    A2 N=4 FFT vs BF errs: sun={bf_check['j_sun_err']:.2e}, deriv={bf_check['j_deriv_err']:.2e}, gx0={bf_check['i1_zero_mode_err']:.2e}",
        flush=True,
    )

    nk_2l = (8, 12, 16) if smoke else (16, 24, 32, 48, 64)
    sunsets: Dict[str, Dict[str, float]] = {}
    for nk in nk_2l:
        res = _eval_2d4star_sunsets_fft(nk, base["bond_dp"], device)
        sunsets[str(nk)] = res
        print(
            f"    A2 N={nk:2d}: I1_per={res['i1_per']:.10f}, J_sun0={res['j_sun_0']:.10f}, J_deriv2={res['j_deriv_2']:.10f}, J_m025={res['j_sun_m025']:.10f}",
            flush=True,
        )

    tri_2l = nk_2l[-3:]
    p_i1_per = _fit_power_order_3grid(
        tri_2l, tuple(sunsets[str(n)]["i1_per"] for n in tri_2l)  # type: ignore[arg-type]
    )
    p_sun0 = _fit_power_order_3grid(
        tri_2l, tuple(sunsets[str(n)]["j_sun_0"] for n in tri_2l)  # type: ignore[arg-type]
    )
    p_deriv2 = _fit_power_order_3grid(
        tri_2l, tuple(sunsets[str(n)]["j_deriv_2"] for n in tri_2l)  # type: ignore[arg-type]
    )
    j_sun0_inf = _richardson_2grid(
        tri_2l[1], sunsets[str(tri_2l[1])]["j_sun_0"], tri_2l[2], sunsets[str(tri_2l[2])]["j_sun_0"], 2.0
    )
    j_deriv2_inf = _richardson_2grid(
        tri_2l[1], sunsets[str(tri_2l[1])]["j_deriv_2"], tri_2l[2], sunsets[str(tri_2l[2])]["j_deriv_2"], 2.0
    )
    j_m025_inf = _richardson_2grid(
        tri_2l[1], sunsets[str(tri_2l[1])]["j_sun_m025"], tri_2l[2], sunsets[str(tri_2l[2])]["j_sun_m025"], 2.0
    )
    print(
        f"    A orders: p_1l={p_1l:.4f}, p_i1_per={p_i1_per:.4f}, p_sun0={p_sun0:.4f}, p_deriv2={p_deriv2:.4f} | "
        f"inf: I1={i1_inf:.10f}, J_sun0={j_sun0_inf:.8f}, J_deriv2={j_deriv2_inf:.8f}, J_m025={j_m025_inf:.8f}",
        flush=True,
    )

    # Propagate 1-loop (continuum) and 2-loop Goldstone derivative-sunset correction into x_eq and Z_core
    # Dimensionless 1-loop coupling parameter eps_2L = 1 / (16 pi^2) for single Goldstone mode (c_ind = 1/6)
    # 2-loop effective BZ coefficient: I_eff^(2L) = I_1^inf + [J_deriv^(2),inf / (16 pi^2)]
    delta_i1_vs_l1111 = i1_inf - _I1_L1111_REF
    delta_i2_goldstone = j_deriv2_inf / (16.0 * (math.pi ** 2))
    i_eff_2l_gold = i1_inf + delta_i2_goldstone

    x_eq_l1111_ref = _solve_coupled_pitch_2l(_CPORT_FSI_BU, 1.0 / 6.0, _I1_L1111_REF)
    x_eq_1l_inf = _solve_coupled_pitch_2l(_CPORT_FSI_BU, 1.0 / 6.0, i1_inf)
    x_eq_2l_gold = _solve_coupled_pitch_2l(_CPORT_FSI_BU, 1.0 / 6.0, i_eff_2l_gold)
    x_eq_4pol_1l_inf = _solve_coupled_pitch_2l(_CPORT_FSI_BU, 2.0 / 3.0, i1_inf)
    x_eq_4pol_2l = _solve_coupled_pitch_2l(_CPORT_FSI_BU, 2.0 / 3.0, i_eff_2l_gold)

    dk_horn = _horn_pitch_bu()
    z_gold_1l_inf = (dk_horn / x_eq_1l_inf) ** 2
    z_gold_2l = (dk_horn / x_eq_2l_gold) ** 2
    z_4pol_2l = (dk_horn / x_eq_4pol_2l) ** 2

    gap_u2_1l_inf = (z_gold_1l_inf - _SIGMA_U2_BU) / _SIGMA_U2_BU
    gap_u2_2l = (z_gold_2l - _SIGMA_U2_BU) / _SIGMA_U2_BU
    gap_umag_2l = (z_4pol_2l - _SIGMA_UMAG_BU) / _SIGMA_UMAG_BU

    arrays = {
        "a1_nk": np.array(nk_1l, dtype=np.int64),
        "a1_i1_anti": np.array([i1_anti[str(n)] for n in nk_1l], dtype=np.float64),
        "a2_nk": np.array(nk_2l, dtype=np.int64),
        "a2_i1_per": np.array([sunsets[str(n)]["i1_per"] for n in nk_2l], dtype=np.float64),
        "a2_j_sun0": np.array([sunsets[str(n)]["j_sun_0"] for n in nk_2l], dtype=np.float64),
        "a2_j_deriv2": np.array([sunsets[str(n)]["j_deriv_2"] for n in nk_2l], dtype=np.float64),
        "a2_j_m025": np.array([sunsets[str(n)]["j_sun_m025"] for n in nk_2l], dtype=np.float64),
    }

    return {
        "nk_1l": list(nk_1l),
        "i1_anti": i1_anti,
        "p_1l": float(p_1l),
        "i1_inf": float(i1_inf),
        "delta_i1_vs_l1111": float(delta_i1_vs_l1111),
        "fft_vs_bruteforce_n4": bf_check,
        "nk_2l": list(nk_2l),
        "sunsets": sunsets,
        "p_i1_per": float(p_i1_per),
        "p_sun0": float(p_sun0),
        "p_deriv2": float(p_deriv2),
        "j_sun0_inf": float(j_sun0_inf),
        "j_deriv2_inf": float(j_deriv2_inf),
        "j_m025_inf": float(j_m025_inf),
        "delta_i2_goldstone": float(delta_i2_goldstone),
        "i_eff_2l_gold": float(i_eff_2l_gold),
        "x_eq_l1111_ref": float(x_eq_l1111_ref),
        "x_eq_1l_inf": float(x_eq_1l_inf),
        "x_eq_2l_gold": float(x_eq_2l_gold),
        "x_eq_4pol_1l_inf": float(x_eq_4pol_1l_inf),
        "x_eq_4pol_2l": float(x_eq_4pol_2l),
        "z_gold_1l_inf": float(z_gold_1l_inf),
        "z_gold_2l": float(z_gold_2l),
        "z_4pol_2l": float(z_4pol_2l),
        "gap_u2_1l_inf": float(gap_u2_1l_inf),
        "gap_u2_2l": float(gap_u2_2l),
        "gap_umag_2l": float(gap_umag_2l),
        "elapsed_a_sec": round(time.perf_counter() - t0, 2),
    }, arrays


# =============================================================================
# 3. BLOCK B: 2D_4^* SYMANZIK BLOCH PROPAGATOR + L_s = 12 SHAMIR 1L/2L MATCHING
# =============================================================================
def _compute_bloch_2d4star(l_sz: int, base: Dict[str, Any], device: torch.device) -> Dict[str, float]:
    """Exact periodic L (L^4 - 1 nonzero modes) 2D_4^* Symanzik (1,-1/12) Bloch sums."""
    b_arr = np.array(base["pos_bonds"], dtype=np.float64)
    a_lat_phys = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]], dtype=np.float64)
    b_rec = 2.0 * math.pi * np.linalg.inv(a_lat_phys).T
    a_lat_int = np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=np.float64).T

    def _dp_phys(dp: Tuple[int, int, int, int]) -> np.ndarray:
        return (a_lat_int @ np.array(dp, dtype=np.float64)) * 0.5

    # Precompute loop shift coordinate tensors ONCE outside chunk loop for GPU speed
    t_idx = []
    t_sgn = []
    t_x = []
    for mi, el in enumerate(base["tri_spec"]):
        for dp, bi, sgn in el:
            t_idx.append((mi, bi))
            t_sgn.append(float(sgn))
            t_x.append(_dp_phys(dp))
    r_idx = []
    r_sgn = []
    r_x = []
    for mi, el in enumerate(base["rho_spec"]):
        for dp, bi, sgn in el:
            r_idx.append((mi, bi))
            r_sgn.append(float(sgn))
            r_x.append(_dp_phys(dp))

    t_mi = torch.tensor([p[0] for p in t_idx], dtype=torch.long, device=device)
    t_bi = torch.tensor([p[1] for p in t_idx], dtype=torch.long, device=device)
    t_s_t = torch.tensor(t_sgn, dtype=torch.complex128, device=device)
    t_x_t = torch.tensor(np.stack(t_x, axis=0), dtype=torch.float64, device=device)  # (96, 4)

    r_mi = torch.tensor([p[0] for p in r_idx], dtype=torch.long, device=device)
    r_bi = torch.tensor([p[1] for p in r_idx], dtype=torch.long, device=device)
    r_s_t = torch.tensor(r_sgn, dtype=torch.complex128, device=device)
    r_x_t = torch.tensor(np.stack(r_x, axis=0), dtype=torch.float64, device=device)  # (192, 4)

    b_t = torch.tensor(b_arr, dtype=torch.float64, device=device)  # (12, 4)
    b_rec_t = torch.tensor(b_rec, dtype=torch.float64, device=device)

    # Stream over i0 slices to avoid huge host allocation at L = 32 (1,048,576 modes)
    u1d = torch.arange(l_sz, dtype=torch.float64, device=device) / float(l_sz)
    u3 = torch.stack(torch.meshgrid(u1d, u1d, u1d, indexing="ij"), dim=-1).reshape(-1, 3)

    f_tri_sum = 0.0
    f_rho_sum = 0.0
    t_gluon_sum = 0.0
    chunk = 16384 if device.type == "cuda" else 2048

    # Vectorized scatter indices
    t_flat = t_mi * 12 + t_bi  # (96,)
    r_flat = r_mi * 12 + r_bi  # (192,)

    for i0 in range(l_sz):
        u0_col = torch.full((u3.shape[0], 1), float(i0) / float(l_sz), dtype=torch.float64, device=device)
        u_slice = torch.cat([u0_col, u3], dim=-1)
        if i0 == 0:
            # Drop exact zero mode (0,0,0,0) which is index 0
            u_slice = u_slice[1:]
        ks_slice = u_slice @ b_rec_t
        n_sl = ks_slice.shape[0]
        for st_i in range(0, n_sl, chunk):
            kc = ks_slice[st_i : st_i + chunk]
            nk = kc.shape[0]
            d0 = 1.0 - torch.exp(1.0j * (kc @ b_t.T))  # (nk, 12)

            t_vals = torch.exp(1.0j * (kc @ t_x_t.T)) * t_s_t[None, :]  # (nk, 96)
            dt = torch.zeros((nk, 32 * 12), dtype=torch.complex128, device=device)
            dt.index_add_(1, t_flat, t_vals)
            dt = dt.view(nk, 32, 12)

            r_vals = torch.exp(1.0j * (kc @ r_x_t.T)) * r_s_t[None, :]  # (nk, 192)
            dr = torch.zeros((nk, 48 * 12), dtype=torch.complex128, device=device)
            dr.index_add_(1, r_flat, r_vals)
            dr = dr.view(nk, 48, 12)

            dt_d = torch.einsum("nmi,nmj->nij", dt.conj(), dt)
            dr_d = torch.einsum("nmi,nmj->nij", dr.conj(), dr)
            k_mat = dt_d - (1.0 / 12.0) * dr_d + (0.5 / 9.0) * (d0[:, :, None] * d0.conj()[:, None, :])
            k_inv = torch.linalg.inv(k_mat)

            f_tri_sum += float(torch.real(torch.sum(torch.einsum("nij,nji->n", k_inv, dt_d))).item())
            f_rho_sum += float(torch.real(torch.sum(torch.einsum("nij,nji->n", k_inv, dr_d))).item())
            t_gluon_sum += float(torch.real(torch.sum(torch.einsum("nii->n", k_inv))).item())

    norm_v = float(l_sz ** 4)
    f_tri = f_tri_sum / (32.0 * norm_v)
    f_rho = f_rho_sum / (48.0 * norm_v)
    t_gluon = t_gluon_sum / (12.0 * norm_v)
    return {
        "L": l_sz,
        "f_tri": f_tri,
        "f_rho": f_rho,
        "t_gluon_sym": t_gluon,
        "c1_tri_su4": (15.0 / 16.0) * f_tri,
        "c1_rho_su4": (15.0 / 16.0) * f_rho,
        "c1_tri_su2": (3.0 / 8.0) * f_tri,
        "c1_rho_su2": (3.0 / 8.0) * f_rho,
    }


def _euclidean_gammas_np() -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)
    g0 = np.block([[z2, -1j * s1], [1j * s1, z2]])
    g1 = np.block([[z2, -1j * s2], [1j * s2, z2]])
    g2 = np.block([[z2, -1j * s3], [1j * s3, z2]])
    g3 = np.block([[z2, i2], [i2, z2]])
    g5 = g0 @ g1 @ g2 @ g3
    i4 = np.eye(4, dtype=complex)
    p_p = 0.5 * (i4 + g5)
    p_m = 0.5 * (i4 - g5)
    return [g0, g1, g2, g3], g5, p_p, p_m


def _shamir_chiral_trace_torch(
    s2_m: torch.Tensor,
    w_m: torch.Tensor,
    s2_p: torch.Tensor,
    w_p: torch.Tensor,
    s_dot: torch.Tensor,
    c0: torch.Tensor,
    s0: torch.Tensor,
    b_mat: torch.Tensor,
    eye_ls: torch.Tensor,
    same_momenta: bool = False,
) -> torch.Tensor:
    """Exact 4*L_s x 4*L_s Tr[V_0 S_m V_0 S_p] reduced to batched (N, L_s, L_s) float64 solves."""
    a_m = w_m[:, None, None] * eye_ls + b_mat[None, :, :]
    at_m = a_m.transpose(-1, -2)
    # Solve (s2 I + A^T A) G_l = I and (s2 I + A A^T) G_r = I using Cholesky (SPD!)
    gl_m = torch.linalg.inv(s2_m[:, None, None] * eye_ls + torch.bmm(at_m, a_m))
    gr_m = torch.linalg.inv(s2_m[:, None, None] * eye_ls + torch.bmm(a_m, at_m))
    ml_m = torch.bmm(a_m, gl_m)
    mr_m = ml_m.transpose(-1, -2)

    if same_momenta:
        gl_p, gr_p, ml_p, mr_p = gl_m, gr_m, ml_m, mr_m
    else:
        a_p = w_p[:, None, None] * eye_ls + b_mat[None, :, :]
        at_p = a_p.transpose(-1, -2)
        gl_p = torch.linalg.inv(s2_p[:, None, None] * eye_ls + torch.bmm(at_p, a_p))
        gr_p = torch.linalg.inv(s2_p[:, None, None] * eye_ls + torch.bmm(a_p, at_p))
        ml_p = torch.bmm(a_p, gl_p)
        mr_p = ml_p.transpose(-1, -2)

    tr_gr_gr = torch.sum(gr_m * gr_p.transpose(-1, -2), dim=(-2, -1)) + torch.sum(
        gl_m * gl_p.transpose(-1, -2), dim=(-2, -1)
    )
    tr_gr_gl = torch.sum(gr_m * gl_p.transpose(-1, -2), dim=(-2, -1)) + torch.sum(
        gl_m * gr_p.transpose(-1, -2), dim=(-2, -1)
    )
    tr_ml_mr = torch.sum(ml_m * mr_p.transpose(-1, -2), dim=(-2, -1)) + torch.sum(
        mr_m * ml_p.transpose(-1, -2), dim=(-2, -1)
    )
    tr_ml_ml = torch.sum(ml_m * ml_p.transpose(-1, -2), dim=(-2, -1)) + torch.sum(
        mr_m * mr_p.transpose(-1, -2), dim=(-2, -1)
    )
    tr_cross = (
        torch.sum(gr_m * mr_p.transpose(-1, -2), dim=(-2, -1))
        + torch.sum(gl_m * ml_p.transpose(-1, -2), dim=(-2, -1))
        + torch.sum(ml_m * gr_p.transpose(-1, -2), dim=(-2, -1))
        + torch.sum(mr_m * gl_p.transpose(-1, -2), dim=(-2, -1))
    )
    return (
        2.0 * (c0 ** 2) * ((s_dot - 2.0 * (s0 ** 2)) * tr_gr_gr + tr_ml_mr)
        + 2.0 * (s0 ** 2) * (s_dot * tr_gr_gl - tr_ml_ml)
        - 4.0 * c0 * (s0 ** 2) * tr_cross
    )


def _verify_shamir_12_vs_48(device: torch.device) -> float:
    gammas, _, p_p, p_m = _euclidean_gammas_np()
    ls = 12
    i4 = np.eye(4, dtype=complex)

    def _d48(k4: np.ndarray) -> np.ndarray:
        d4 = np.zeros((4, 4), dtype=complex)
        for mu in range(4):
            d4 += 1j * math.sin(float(k4[mu])) * gammas[mu] + (1.0 - math.cos(float(k4[mu]))) * i4
        dm = np.zeros((4 * ls, 4 * ls), dtype=complex)
        for s in range(ls):
            dm[4 * s : 4 * (s + 1), 4 * s : 4 * (s + 1)] = d4
            if s < ls - 1:
                dm[4 * s : 4 * (s + 1), 4 * (s + 1) : 4 * (s + 2)] = -p_m
                dm[4 * (s + 1) : 4 * (s + 2), 4 * s : 4 * (s + 1)] = -p_p
        return dm

    k0 = np.array([0.41, 0.73, 0.29, 0.57], dtype=np.float64)
    km, kp = k0.copy(), k0.copy()
    km[1] -= 0.225
    kp[1] += 0.225
    v0 = np.kron(np.eye(ls, dtype=complex), math.cos(k0[0]) * gammas[0] - 1j * math.sin(k0[0]) * i4)
    tr48 = float(np.trace(v0 @ np.linalg.inv(_d48(km)) @ v0 @ np.linalg.inv(_d48(kp))).real)

    b_f = torch.zeros((ls, ls), dtype=torch.float64, device=device)
    for s in range(1, ls):
        b_f[s, s - 1] = -1.0
    eye_ls = torch.eye(ls, dtype=torch.float64, device=device).unsqueeze(0)
    tr12 = float(
        _shamir_chiral_trace_torch(
            torch.tensor([float(np.sum(np.sin(km) ** 2))], device=device),
            torch.tensor([float(np.sum(1.0 - np.cos(km)))], device=device),
            torch.tensor([float(np.sum(np.sin(kp) ** 2))], device=device),
            torch.tensor([float(np.sum(1.0 - np.cos(kp)))], device=device),
            torch.tensor([float(np.dot(np.sin(km), np.sin(kp)))], device=device),
            torch.tensor([math.cos(k0[0])], device=device),
            torch.tensor([math.sin(k0[0])], device=device),
            b_f,
            eye_ls,
            same_momenta=False,
        )[0].item()
    )
    return abs(tr48 - tr12)


def _shamir_vp_octant_torch(
    n_l: int, q_mom: float, ls: int, m0: float, device: torch.device, mf: float = 0.0
) -> float:
    """GPU-batched 16-fold symmetry-reduced Shamir DW-PV vacuum polarization Pi_{00}(0,q,0,0)/qhat^2."""
    assert n_l % 2 == 0
    m_h = n_l // 2
    kh = (2.0 * math.pi / float(n_l)) * (torch.arange(m_h, dtype=torch.float64, device=device) + 0.5)
    s1, c1 = torch.sin(kh), torch.cos(kh)
    h1 = 1.0 - c1
    kp, km = kh + 0.5 * q_mom, kh - 0.5 * q_mom
    sp1, sm1 = torch.sin(kp), torch.sin(km)
    hp1, hm1 = 1.0 - torch.cos(kp), 1.0 - torch.cos(km)
    s2 = s1 * s1

    b_f = torch.zeros((ls, ls), dtype=torch.float64, device=device)
    for s in range(1, ls):
        b_f[s, s - 1] = -1.0
    b_f[0, ls - 1] = mf
    b_pv = b_f.clone()
    b_pv[0, ls - 1] = 1.0
    eye_ls = torch.eye(ls, dtype=torch.float64, device=device).unsqueeze(0)

    i2_idx, i3_idx = torch.triu_indices(m_h, m_h, device=device)
    w23 = torch.where(i2_idx == i3_idx, 1.0, 2.0)
    s23 = s2[i2_idx] + s2[i3_idx]
    h23 = h1[i2_idx] + h1[i3_idx]
    w_flat = w23.unsqueeze(0).expand(m_h, -1).reshape(-1)

    acc = 0.0
    for i0 in range(m_h):
        c0_a = torch.full_like(w_flat, c1[i0])
        s0_a = torch.full_like(w_flat, s1[i0])
        s0_sq = s2[i0]
        h0_v = h1[i0]

        s2_0 = (s0_sq + s2[:, None] + s23[None, :]).reshape(-1)
        w_0 = ((1.0 - m0) + h0_v + h1[:, None] + h23[None, :]).reshape(-1)
        s2_p = (s0_sq + (sp1 * sp1)[:, None] + s23[None, :]).reshape(-1)
        s2_m = (s0_sq + (sm1 * sm1)[:, None] + s23[None, :]).reshape(-1)
        w_p = ((1.0 - m0) + h0_v + hp1[:, None] + h23[None, :]).reshape(-1)
        w_m = ((1.0 - m0) + h0_v + hm1[:, None] + h23[None, :]).reshape(-1)
        sd_pm = (s0_sq + (sm1 * sp1)[:, None] + s23[None, :]).reshape(-1)

        tr_f_pm = _shamir_chiral_trace_torch(s2_m, w_m, s2_p, w_p, sd_pm, c0_a, s0_a, b_f, eye_ls, False)
        tr_f_00 = _shamir_chiral_trace_torch(s2_0, w_0, s2_0, w_0, s2_0, c0_a, s0_a, b_f, eye_ls, True)
        tr_pv_pm = _shamir_chiral_trace_torch(s2_m, w_m, s2_p, w_p, sd_pm, c0_a, s0_a, b_pv, eye_ls, False)
        tr_pv_00 = _shamir_chiral_trace_torch(s2_0, w_0, s2_0, w_0, s2_0, c0_a, s0_a, b_pv, eye_ls, True)
        acc += float(torch.dot(w_flat, -(tr_f_pm - tr_f_00) + (tr_pv_pm - tr_pv_00)).item())

    qhat2 = (2.0 * math.sin(0.5 * q_mom)) ** 2
    return acc / (float(m_h ** 4) * qhat2)


def _extract_p1_shamir(
    l_list: Tuple[int, ...], q_list: Tuple[float, ...], ls: int, m0: float, device: torch.device
) -> Dict[str, Any]:
    p1_by_q: List[float] = []
    qh2_list: List[float] = []
    vp_table: Dict[str, Dict[str, float]] = {}
    for qv in q_list:
        row: Dict[str, float] = {}
        vals: List[float] = []
        for nl in l_list:
            v = _shamir_vp_octant_torch(nl, qv, ls=ls, m0=m0, device=device)
            row[str(nl)] = v
            vals.append(v)
        vp_table[f"{qv:.2f}"] = row
        n_c, n_f = float(l_list[-2]), float(l_list[-1])
        v_inf = (n_f ** 2 * vals[-1] - n_c ** 2 * vals[-2]) / (n_f ** 2 - n_c ** 2)
        qh = 2.0 * math.sin(0.5 * qv)
        qh2_list.append(qh * qh)
        p1_by_q.append(float(0.5 * (v_inf - (1.0 / (6.0 * (math.pi ** 2))) * math.log(1.0 / qh) - _C_5_36PI2)))
    sl = (p1_by_q[-1] - p1_by_q[-2]) / (qh2_list[-1] - qh2_list[-2])
    p1_lin = float(p1_by_q[-1] - sl * qh2_list[-1])
    p1_quad = float(np.polyfit(np.asarray(qh2_list), np.asarray(p1_by_q), 2)[2])
    return {
        "m0": m0,
        "q_list": list(q_list),
        "p1_by_q": p1_by_q,
        "vp_table": vp_table,
        "p1_lin": p1_lin,
        "p1_quad": p1_quad,
        "lin_quad_diff": abs(p1_lin - p1_quad),
    }


def run_block_b_bloch_and_shamir(
    base: Dict[str, Any], device: torch.device, smoke: bool = False
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    print("  [Block B] Starting 2D_4^* Symanzik Bloch & L_s=12 Shamir 1L/2L matching...", flush=True)

    # B1: Bloch propagator
    l_bloch = (4, 6, 8) if smoke else (8, 12, 16, 24, 32)
    bloch_rows: Dict[str, Dict[str, float]] = {}
    for nl in l_bloch:
        r = _compute_bloch_2d4star(nl, base, device)
        bloch_rows[str(nl)] = r
        print(
            f"    B1 L={nl:2d}: F_tri={r['f_tri']:.10f}, F_rho={r['f_rho']:.10f}, c1_tri_su4={r['c1_tri_su4']:.10f}, c1_tri_su2={r['c1_tri_su2']:.10f}",
            flush=True,
        )

    tri_b = l_bloch[-3:]
    p_bloch_ftri = _fit_power_order_3grid(
        tri_b, tuple(bloch_rows[str(n)]["f_tri"] for n in tri_b)  # type: ignore[arg-type]
    )
    f_tri_inf = _richardson_2grid(
        tri_b[1], bloch_rows[str(tri_b[1])]["f_tri"], tri_b[2], bloch_rows[str(tri_b[2])]["f_tri"], 4.0
    )
    f_rho_inf = _richardson_2grid(
        tri_b[1], bloch_rows[str(tri_b[1])]["f_rho"], tri_b[2], bloch_rows[str(tri_b[2])]["f_rho"], 4.0
    )
    t_gluon_inf = _richardson_2grid(
        tri_b[1], bloch_rows[str(tri_b[1])]["t_gluon_sym"], tri_b[2], bloch_rows[str(tri_b[2])]["t_gluon_sym"], 4.0
    )
    c1_tri_su4_inf = (15.0 / 16.0) * f_tri_inf
    c1_rho_su4_inf = (15.0 / 16.0) * f_rho_inf
    c1_tri_su2_inf = (3.0 / 8.0) * f_tri_inf
    c1_rho_su2_inf = (3.0 / 8.0) * f_rho_inf

    # B2: L_s = 12 Shamir DW-PV 1L & 2L TI derivative
    trace_err = _verify_shamir_12_vs_48(device)
    print(f"    B2 Shamir 12x12 vs 48x48 trace err = {trace_err:.2e}", flush=True)

    l_sh = (8, 12, 16) if smoke else (16, 24, 32, 48)
    q_sh = (0.60, 0.45, 0.30) if smoke else (0.60, 0.45, 0.30, 0.20)
    sh_m1 = _extract_p1_shamir(l_sh, q_sh, ls=12, m0=1.0, device=device)
    print(
        f"    B2 Shamir12 (M0=1.0): p1_lin={sh_m1['p1_lin']:.9f}, p1_quad={sh_m1['p1_quad']:.9f}, diff={sh_m1['lin_quad_diff']:.2e}",
        flush=True,
    )

    # Mean-field link-dressing derivative dp_1^(f) / dM_0|_{M_0=1}
    # Under mean-field link dressing U_mu -> u_0 U_mu with u_0 = p_tri^(1/3) = 1 - (1/3) c_1_tri g_0^2,
    # the Wilson mass term shifts by M_0 -> M_0_eff = M_0 + 4(1 - u_0)/u_0 = M_0 + (4/3) c_1_tri g_0^2 + O(g_0^4),
    # yielding p_2^(f,TI) = (dp_1/dM_0) * (4/3) c_1_tri(N_c).
    l_dm = (12, 16) if smoke else (24, 32)
    q_dm = (0.60, 0.45, 0.30)
    dm0 = 0.05
    sh_lo = _extract_p1_shamir(l_dm, q_dm, ls=12, m0=1.0 - dm0, device=device)
    sh_hi = _extract_p1_shamir(l_dm, q_dm, ls=12, m0=1.0 + dm0, device=device)
    dp1_dm0 = (sh_hi["p1_lin"] - sh_lo["p1_lin"]) / (2.0 * dm0)
    p2_f_ti_su4 = dp1_dm0 * (4.0 / 3.0) * c1_tri_su4_inf
    p2_f_ti_su2 = dp1_dm0 * (4.0 / 3.0) * c1_tri_su2_inf
    print(
        f"    B2 Shamir12 dp1/dM0={dp1_dm0:.6f}, p2_f_TI(SU4)={p2_f_ti_su4:.6f}, p2_f_TI(SU2)={p2_f_ti_su2:.6f}",
        flush=True,
    )

    arrays = {
        "b1_L": np.array(l_bloch, dtype=np.int64),
        "b1_f_tri": np.array([bloch_rows[str(n)]["f_tri"] for n in l_bloch], dtype=np.float64),
        "b1_f_rho": np.array([bloch_rows[str(n)]["f_rho"] for n in l_bloch], dtype=np.float64),
        "b1_t_gluon": np.array([bloch_rows[str(n)]["t_gluon_sym"] for n in l_bloch], dtype=np.float64),
        "b2_q": np.array(q_sh, dtype=np.float64),
        "b2_p1_by_q": np.array(sh_m1["p1_by_q"], dtype=np.float64),
    }

    return {
        "l_bloch": list(l_bloch),
        "bloch_rows": bloch_rows,
        "p_bloch_ftri": float(p_bloch_ftri),
        "f_tri_inf": float(f_tri_inf),
        "f_rho_inf": float(f_rho_inf),
        "t_gluon_inf": float(t_gluon_inf),
        "c1_tri_su4_inf": float(c1_tri_su4_inf),
        "c1_rho_su4_inf": float(c1_rho_su4_inf),
        "c1_tri_su2_inf": float(c1_tri_su2_inf),
        "c1_rho_su2_inf": float(c1_rho_su2_inf),
        "shamir_12_vs_48_err": float(trace_err),
        "shamir_m0_1": sh_m1,
        "shamir_m0_lo": {"m0": 1.0 - dm0, "p1_lin": sh_lo["p1_lin"], "p1_quad": sh_lo["p1_quad"]},
        "shamir_m0_hi": {"m0": 1.0 + dm0, "p1_lin": sh_hi["p1_lin"], "p1_quad": sh_hi["p1_quad"]},
        "dp1_dm0": float(dp1_dm0),
        "p2_f_ti_su4": float(p2_f_ti_su4),
        "p2_f_ti_su2": float(p2_f_ti_su2),
        "elapsed_b_sec": round(time.perf_counter() - t0, 2),
    }, arrays


# =============================================================================
# 4. BLOCK C: 8^4 / 12^4 / 16^4 SU(2)_{L,R} 2D_4^* SYMANZIK QUATERNION MC
# =============================================================================
def _build_su2_lattice(base: Dict[str, Any], l_sz: int, device: torch.device) -> Dict[str, Any]:
    assert l_sz % 4 == 0
    n_v = l_sz ** 4
    n_links = n_v * 12
    coords = np.stack(
        np.meshgrid(
            np.arange(l_sz), np.arange(l_sz), np.arange(l_sz), np.arange(l_sz), indexing="ij"
        ),
        axis=-1,
    ).reshape(-1, 4)

    def shift_sites(dp: Tuple[int, int, int, int]) -> np.ndarray:
        sc = (coords + np.array(dp, dtype=int)) % l_sz
        return ((sc[:, 0] * l_sz + sc[:, 1]) * l_sz + sc[:, 2]) * l_sz + sc[:, 3]

    c_mod = coords % 4
    link_colors = base["unit_colors"][c_mod[:, 0], c_mod[:, 1], c_mod[:, 2], c_mod[:, 3], :].reshape(-1)
    color_batches = [
        torch.tensor(np.nonzero(link_colors == c)[0], dtype=torch.long, device=device)
        for c in range(base["n_colors"])
    ]

    tri_st_idx = np.empty((n_links, 8, 2), dtype=np.int32)
    tri_st_sgn = np.empty((n_links, 8, 2), dtype=np.int8)
    rho_st_idx = np.empty((n_links, 16, 3), dtype=np.int32)
    rho_st_sgn = np.empty((n_links, 16, 3), dtype=np.int8)
    for bi in range(12):
        for k, ((dp1, b1, s1), (dp2, b2, s2)) in enumerate(base["tri_staple_rel"][bi]):
            tri_st_idx[bi::12, k, 0] = shift_sites(dp1) * 12 + b1
            tri_st_idx[bi::12, k, 1] = shift_sites(dp2) * 12 + b2
            tri_st_sgn[bi::12, k, 0] = s1
            tri_st_sgn[bi::12, k, 1] = s2
        for k, ((dp1, b1, s1), (dp2, b2, s2), (dp3, b3, s3)) in enumerate(base["rho_staple_rel"][bi]):
            rho_st_idx[bi::12, k, 0] = shift_sites(dp1) * 12 + b1
            rho_st_idx[bi::12, k, 1] = shift_sites(dp2) * 12 + b2
            rho_st_idx[bi::12, k, 2] = shift_sites(dp3) * 12 + b3
            rho_st_sgn[bi::12, k, 0] = s1
            rho_st_sgn[bi::12, k, 1] = s2
            rho_st_sgn[bi::12, k, 2] = s3

    tri_idx = np.empty((32, n_v, 3), dtype=np.int32)
    tri_sgn = np.empty((32, 3), dtype=np.int8)
    for t_i, elist in enumerate(base["tri_spec"]):
        for seg_k, (dp, bi, sgn) in enumerate(elist):
            tri_idx[t_i, :, seg_k] = shift_sites(dp) * 12 + bi
            tri_sgn[t_i, seg_k] = sgn

    rho_idx = np.empty((48, n_v, 4), dtype=np.int32)
    rho_sgn = np.empty((48, 4), dtype=np.int8)
    for r_i, elist in enumerate(base["rho_spec"]):
        for seg_k, (dp, bi, sgn) in enumerate(elist):
            rho_idx[r_i, :, seg_k] = shift_sites(dp) * 12 + bi
            rho_sgn[r_i, seg_k] = sgn

    return {
        "L": l_sz,
        "n_v": n_v,
        "n_links": n_links,
        "color_batches": color_batches,
        "tri_st_idx": torch.tensor(tri_st_idx, dtype=torch.long, device=device),
        "tri_st_sgn": torch.tensor(tri_st_sgn, dtype=torch.float64, device=device),
        "rho_st_idx": torch.tensor(rho_st_idx, dtype=torch.long, device=device),
        "rho_st_sgn": torch.tensor(rho_st_sgn, dtype=torch.float64, device=device),
        "tri_idx": torch.tensor(tri_idx, dtype=torch.long, device=device),
        "tri_sgn": torch.tensor(tri_sgn, dtype=torch.float64, device=device),
        "rho_idx": torch.tensor(rho_idx, dtype=torch.long, device=device),
        "rho_sgn": torch.tensor(rho_sgn, dtype=torch.float64, device=device),
    }


def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Quaternion product (..., 4) representing SU(2): U = a0 I + i a.sigma."""
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 - a2 * b3 + a3 * b2,
            a0 * b2 + a1 * b3 + a2 * b0 - a3 * b1,
            a0 * b3 - a1 * b2 + a2 * b1 + a3 * b0,
        ],
        dim=-1,
    )


def _qconj(a: torch.Tensor) -> torch.Tensor:
    out = a.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def _qapply_sgn(a: torch.Tensor, sgn: torch.Tensor) -> torch.Tensor:
    """If sgn=+1 return a, else return conj(a)=(a0, -a1, -a2, -a3)."""
    out = a.clone()
    out[..., 1:] = out[..., 1:] * sgn.unsqueeze(-1)
    return out


def _qrenorm(a: torch.Tensor) -> torch.Tensor:
    return a / torch.clamp(torch.linalg.norm(a, dim=-1, keepdim=True), min=1.0e-15)


def _su2_staple_subset(Q: torch.Tensor, lat: Dict[str, Any], b_idx: torch.Tensor) -> torch.Tensor:
    """Sum of triangle + (-1/12) rhombus staples (n_sub, 4) for color batch b_idx."""
    ti = lat["tri_st_idx"][b_idx]  # (n_sub, 8, 2)
    ts = lat["tri_st_sgn"][b_idx]
    t0 = _qapply_sgn(Q[ti[:, :, 0]], ts[:, :, 0])
    t1 = _qapply_sgn(Q[ti[:, :, 1]], ts[:, :, 1])
    v = torch.sum(_qmul(t0, t1), dim=1)

    ri = lat["rho_st_idx"][b_idx]  # (n_sub, 16, 3)
    rs = lat["rho_st_sgn"][b_idx]
    r0 = _qapply_sgn(Q[ri[:, :, 0]], rs[:, :, 0])
    r1 = _qapply_sgn(Q[ri[:, :, 1]], rs[:, :, 1])
    r2 = _qapply_sgn(Q[ri[:, :, 2]], rs[:, :, 2])
    v_rho = torch.sum(_qmul(_qmul(r0, r1), r2), dim=1)
    return v - (1.0 / 12.0) * v_rho


def _sample_kp_su2(alpha: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Vectorized Kennedy-Pendleton exact sampler for P(a0) ~ sqrt(1-a0^2) exp(alpha a0)."""
    n = alpha.shape[0]
    dev = alpha.device
    a0 = torch.empty(n, dtype=torch.float64, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    safe_alpha = torch.clamp(alpha, min=1.0e-12)
    for _ in range(64):
        todo = ~done
        if not bool(torch.any(todo).item()):
            break
        m = int(torch.sum(todo).item())
        al = safe_alpha[todo]
        r1 = torch.clamp(torch.rand(m, generator=gen, dtype=torch.float64, device=dev), min=1.0e-15)
        r2 = torch.clamp(torch.rand(m, generator=gen, dtype=torch.float64, device=dev), min=1.0e-15)
        r3 = torch.rand(m, generator=gen, dtype=torch.float64, device=dev)
        r4 = torch.rand(m, generator=gen, dtype=torch.float64, device=dev)
        c = torch.cos(2.0 * math.pi * r3)
        lam2 = -(torch.log(r1) + c * c * torch.log(r2)) / (2.0 * al)
        acc = (lam2 <= 1.0) & ((r4 * r4) <= (1.0 - lam2))
        if bool(torch.any(acc).item()):
            todo_idx = torch.nonzero(todo, as_tuple=False).squeeze(-1)
            acc_idx = todo_idx[acc]
            a0[acc_idx] = 1.0 - 2.0 * lam2[acc]
            done[acc_idx] = True
    # Fallback for any tiny-alpha elements (uniform on S^3)
    if bool(torch.any(~done).item()):
        todo = ~done
        m = int(torch.sum(todo).item())
        g = torch.randn((m, 4), generator=gen, dtype=torch.float64, device=dev)
        g = g / torch.clamp(torch.linalg.norm(g, dim=-1, keepdim=True), min=1.0e-15)
        a0[todo] = g[:, 0]
    return torch.clamp(a0, -1.0, 1.0)


def _su2_sweep(
    Q: torch.Tensor, lat: Dict[str, Any], beta2: float, gen: torch.Generator, do_or: bool = False
) -> None:
    """In-place 17-color SU(2) quaternion heatbath or exact overrelaxation sweep."""
    for b_idx in lat["color_batches"]:
        v = _su2_staple_subset(Q, lat, b_idx)
        r = torch.linalg.norm(v, dim=-1, keepdim=True)
        w = v / torch.clamp(r, min=1.0e-15)
        w_conj = _qconj(w)
        if do_or:
            # Exact microcanonical reflection: U' = W^dag U^dag W^dag
            # In quaternion form, X = U W -> X' = conj(X) -> U' = conj(X) conj(W)
            u_old = Q[b_idx]
            x_old = _qmul(u_old, w)
            Q[b_idx] = _qmul(_qconj(x_old), w_conj)
        else:
            alpha = beta2 * r.squeeze(-1)
            a0 = _sample_kp_su2(alpha, gen)
            a_mag = torch.sqrt(torch.clamp(1.0 - a0 * a0, min=0.0))
            vec = torch.randn((b_idx.shape[0], 3), generator=gen, dtype=torch.float64, device=Q.device)
            vec = vec / torch.clamp(torch.linalg.norm(vec, dim=-1, keepdim=True), min=1.0e-15)
            x_new = torch.cat([a0.unsqueeze(-1), a_mag.unsqueeze(-1) * vec], dim=-1)
            Q[b_idx] = _qmul(x_new, w_conj)


def _su2_meas_plaq(Q: torch.Tensor, lat: Dict[str, Any]) -> Tuple[float, float]:
    """Exact mean normalized traces <1/2 Re Tr U_tri> and <1/2 Re Tr U_rho>."""
    ti = lat["tri_idx"]  # (32, n_v, 3)
    ts = lat["tri_sgn"]
    pt_sum = 0.0
    for t_i in range(32):
        u0 = _qapply_sgn(Q[ti[t_i, :, 0]], ts[t_i, 0])
        u1 = _qapply_sgn(Q[ti[t_i, :, 1]], ts[t_i, 1])
        u2 = _qapply_sgn(Q[ti[t_i, :, 2]], ts[t_i, 2])
        p = _qmul(_qmul(u0, u1), u2)
        pt_sum += float(torch.mean(p[:, 0]).item())
    pt = pt_sum / 32.0

    ri = lat["rho_idx"]  # (48, n_v, 4)
    rs = lat["rho_sgn"]
    pr_sum = 0.0
    for r_i in range(48):
        u0 = _qapply_sgn(Q[ri[r_i, :, 0]], rs[r_i, 0])
        u1 = _qapply_sgn(Q[ri[r_i, :, 1]], rs[r_i, 1])
        u2 = _qapply_sgn(Q[ri[r_i, :, 2]], rs[r_i, 2])
        u3 = _qapply_sgn(Q[ri[r_i, :, 3]], rs[r_i, 3])
        p = _qmul(_qmul(_qmul(u0, u1), u2), u3)
        pr_sum += float(torch.mean(p[:, 0]).item())
    pr = pr_sum / 48.0
    return pt, pr


def _jk_stats(vals: List[float], n_blocks: int = 8) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < n_blocks:
        return float(np.mean(arr)), float(np.std(arr, ddof=1) / max(math.sqrt(len(arr)), 1.0))
    bs = len(arr) // n_blocks
    blks = arr[: n_blocks * bs].reshape(n_blocks, bs).mean(axis=1)
    return float(np.mean(blks)), float(np.std(blks, ddof=1) / math.sqrt(n_blocks))


def run_block_c_su2_mc(
    base: Dict[str, Any],
    bloch_rows: Dict[str, Dict[str, float]],
    device: torch.device,
    smoke: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    print("  [Block C] Starting SU(2)_{L,R} 2D_4^* Symanzik (1,-1/12) weak-coupling MC...", flush=True)
    gen = torch.Generator(device=device)
    gen.manual_seed(13901)

    if smoke:
        vol_schedules = {4: (24, 32), 6: (24, 32)}
        betas_wc = (16.0, 32.0)
        hc_l = 4
    else:
        vol_schedules = {8: (64, 96), 12: (64, 96), 16: (48, 64)}
        betas_wc = (12.0, 16.0, 24.0, 32.0)
        hc_l = 12

    # Note: 6 is not divisible by 4 for unit-cell coloring! Use L=4, 8 in smoke mode.
    if smoke:
        vol_schedules = {4: (32, 48), 8: (24, 32)}
        hc_l = 4

    lats = {l_sz: _build_su2_lattice(base, l_sz, device) for l_sz in vol_schedules}

    def _run_pt(l_sz: int, beta2: float, n_th: int, n_ms: int, hot_q0: bool = False) -> Dict[str, Any]:
        lat = lats[l_sz]
        if hot_q0:
            rng_h = np.random.default_rng(13910 + l_sz * 100 + int(beta2))
            q_raw = np.zeros((lat["n_links"], 4), dtype=np.float64)
            q_raw[:, 0] = 1.0
            q_raw[:, 1:] = 0.25 * rng_h.normal(size=(lat["n_links"], 3))
            Q = _qrenorm(torch.tensor(q_raw, dtype=torch.float64, device=device))
        else:
            rng_c = np.random.default_rng(13920 + l_sz * 100 + int(beta2))
            q_raw = np.zeros((lat["n_links"], 4), dtype=np.float64)
            q_raw[:, 0] = 1.0
            q_raw[:, 1:] = 0.03 * rng_c.normal(size=(lat["n_links"], 3))
            Q = _qrenorm(torch.tensor(q_raw, dtype=torch.float64, device=device))

        pt_init, pr_init = _su2_meas_plaq(Q, lat)
        for sw in range(n_th):
            _su2_sweep(Q, lat, beta2, gen, do_or=False)
            for _ in range(3):
                _su2_sweep(Q, lat, beta2, gen, do_or=True)
            if (sw + 1) % 16 == 0:
                Q = _qrenorm(Q)

        pt_h: List[float] = []
        pr_h: List[float] = []
        for sw in range(n_ms):
            _su2_sweep(Q, lat, beta2, gen, do_or=False)
            for _ in range(3):
                _su2_sweep(Q, lat, beta2, gen, do_or=True)
            if (sw + 1) % 16 == 0:
                Q = _qrenorm(Q)
            pt, pr = _su2_meas_plaq(Q, lat)
            pt_h.append(pt)
            pr_h.append(pr)

        pt_m, pt_se = _jk_stats(pt_h)
        pr_m, pr_se = _jk_stats(pr_h)
        return {
            "L": l_sz,
            "beta2": beta2,
            "g0_sq": 4.0 / beta2,
            "pt_init": pt_init,
            "pr_init": pr_init,
            "pt_mean": pt_m,
            "pt_se": pt_se,
            "pr_mean": pr_m,
            "pr_se": pr_se,
            "pt_hist": np.array(pt_h, dtype=np.float64),
            "pr_hist": np.array(pr_h, dtype=np.float64),
        }

    hc_nth, hc_nms = vol_schedules[hc_l]
    wc_cold = _run_pt(hc_l, 16.0, hc_nth, hc_nms, hot_q0=False)
    wc_hot = _run_pt(hc_l, 16.0, hc_nth, hc_nms, hot_q0=True)
    hc_sigma = abs(wc_cold["pt_mean"] - wc_hot["pt_mean"]) / math.sqrt(
        wc_cold["pt_se"] ** 2 + wc_hot["pt_se"] ** 2
    )
    print(
        f"    C hot/cold L={hc_l}^4 beta2=16: init=({wc_cold['pt_init']:.4f}, {wc_hot['pt_init']:.4f}), final=({wc_cold['pt_mean']:.6f}, {wc_hot['pt_mean']:.6f}), sigma={hc_sigma:.3f}",
        flush=True,
    )

    vol_fits: Dict[str, Any] = {}
    plaq_arrays: Dict[str, np.ndarray] = {}
    for l_sz, (nth, nms) in vol_schedules.items():
        c1_t = bloch_rows[str(l_sz)]["c1_tri_su2"]
        c1_r = bloch_rows[str(l_sz)]["c1_rho_su2"]
        xs, yt, set_, yr, ser = [], [], [], [], []
        by_b: Dict[str, Any] = {}
        for beta2 in betas_wc:
            if l_sz == hc_l and abs(beta2 - 16.0) < 1.0e-9:
                r = wc_cold
            else:
                r = _run_pt(l_sz, beta2, nth, nms, hot_q0=False)
            g2 = r["g0_sq"]
            c2t = ((1.0 - r["pt_mean"]) - c1_t * g2) / (g2 * g2)
            c2r = ((1.0 - r["pr_mean"]) - c1_r * g2) / (g2 * g2)
            xs.append(g2)
            yt.append(c2t)
            set_.append(r["pt_se"] / (g2 * g2))
            yr.append(c2r)
            ser.append(r["pr_se"] / (g2 * g2))
            by_b[str(int(beta2))] = {
                "g0_sq": g2,
                "pt_mean": r["pt_mean"],
                "pt_se": r["pt_se"],
                "pr_mean": r["pr_mean"],
                "pr_se": r["pr_se"],
                "c1_eff_tri": (1.0 - r["pt_mean"]) / g2,
                "c2_eff_tri": float(c2t),
                "c2_eff_rho": float(c2r),
            }
            plaq_arrays[f"su2_L{l_sz}_b{int(beta2)}_pt"] = r["pt_hist"]

        def _wls(ys: List[float], ses: List[float]) -> Tuple[float, float, float, float]:
            xa = np.array(xs, dtype=np.float64)
            ya = np.array(ys, dtype=np.float64)
            sa = np.array(ses, dtype=np.float64)
            wm = np.diag(1.0 / (sa * sa))
            ad = np.column_stack([np.ones_like(xa), xa])
            cov = np.linalg.inv(ad.T @ wm @ ad)
            bw = cov @ (ad.T @ wm @ ya)
            wt = 1.0 / (sa * sa)
            return float(bw[0]), float(bw[1]), float(math.sqrt(cov[0, 0])), float(np.sum(wt * ya) / np.sum(wt))

        c2t_wls, c3t_wls, c2t_se, c2t_wm = _wls(yt, set_)
        c2r_wls, c3r_wls, c2r_se, c2r_wm = _wls(yr, ser)
        vol_fits[str(l_sz)] = {
            "c1_tri_bloch": c1_t,
            "c1_rho_bloch": c1_r,
            "c2_tri_wls": c2t_wls,
            "c2_tri_wls_se": c2t_se,
            "c3_tri_wls": c3t_wls,
            "c2_tri_wmean": c2t_wm,
            "c2_rho_wls": c2r_wls,
            "c2_rho_wls_se": c2r_se,
            "c3_rho_wls": c3r_wls,
            "c2_rho_wmean": c2r_wm,
            "c2_over_c1_tri": c2t_wls / c1_t,
            "runs_by_beta": by_b,
        }
        print(
            f"    C L={l_sz:2d}^4: c1_tri={c1_t:.6f}, c1_eff(b=32)={by_b['32']['c1_eff_tri']:.6f}, c2_tri_wls={c2t_wls:+.6f}+/-{c2t_se:.6f}, c2_rho_wls={c2r_wls:+.6f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    l_max = str(max(vol_schedules))
    return {
        "volumes": sorted(vol_schedules),
        "betas_wc": list(betas_wc),
        "hc_l": hc_l,
        "hc_sigma_b16": float(hc_sigma),
        "hc_pt_init_cold": float(wc_cold["pt_init"]),
        "hc_pt_init_hot": float(wc_hot["pt_init"]),
        "volume_fits": vol_fits,
        "l_max": int(l_max),
        "c2_tri_su2_final": float(vol_fits[l_max]["c2_tri_wls"]),
        "c2_tri_su2_se_final": float(vol_fits[l_max]["c2_tri_wls_se"]),
        "c2_rho_su2_final": float(vol_fits[l_max]["c2_rho_wls"]),
        "c2_over_c1_su2_final": float(vol_fits[l_max]["c2_over_c1_tri"]),
        "elapsed_c_sec": round(time.perf_counter() - t0, 2),
    }, plaq_arrays


# =============================================================================
# 5. MAIN ENTRYPOINT & PROVENANCE MANIFEST
# =============================================================================
def main() -> None:
    import os

    parser = argparse.ArgumentParser(description="DC-05 4D 2D_4^* GPU campaign")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke mode")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.environ.get("DC05_OUT_DIR", "/tmp/dc05_2loop_2d4star_momentum_and_matching"),
        help="Output directory for JSON summary and NPZ checkpoint",
    )
    args, _ = parser.parse_known_args()
    if os.environ.get("DC05_SMOKE", "0") == "1":
        args.smoke = True

    t_start = time.perf_counter()
    use_cuda = torch.cuda.is_available() and not args.smoke
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        gpu_model = str(torch.cuda.get_device_name(0))
        cap = torch.cuda.get_device_capability(0)
        cc_str = f"{cap[0]}.{cap[1]}"
        total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3), 3)
    else:
        gpu_model = "CPU_SMOKE" if args.smoke else "CPU"
        cc_str = "0.0"
        total_vram_gb = 0.0

    print(f"=== DC-05 starting on device={device} ({gpu_model}), smoke={args.smoke} ===", flush=True)
    base = _build_2d4star_base()
    block_a, arr_a = run_block_a_momentum_grids(base, device, smoke=args.smoke)
    block_b, arr_b = run_block_b_bloch_and_shamir(base, device, smoke=args.smoke)
    block_c, arr_c = run_block_c_su2_mc(base, block_b["bloch_rows"], device, smoke=args.smoke)

    # Save checkpoint NPZ & compute SHA-256
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_arrays: Dict[str, np.ndarray] = {}
    all_arrays.update(arr_a)
    all_arrays.update(arr_b)
    all_arrays.update(arr_c)
    all_finite = bool(all(np.all(np.isfinite(v)) for v in all_arrays.values()))
    ckpt_name = f"{JOB_ID}_checkpoints.npz"
    ckpt_path = out_dir / ckpt_name
    np.savez_compressed(ckpt_path, **all_arrays)
    ckpt_bytes = ckpt_path.stat().st_size
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # 12 Quantitative Gates
    l_max_c = str(block_c["l_max"])
    c1_eff_b32 = block_c["volume_fits"][l_max_c]["runs_by_beta"]["32"]["c1_eff_tri"]
    c1_bloch_su2 = block_c["volume_fits"][l_max_c]["c1_tri_bloch"]
    su2_1l_rel_err = abs(c1_eff_b32 - c1_bloch_su2) / c1_bloch_su2

    gates = {
        "a1_1loop_2d4star_order2_ok": bool(1.85 <= block_a["p_1l"] <= 2.20),
        "a1_1loop_agrees_l1111_ok": bool(abs(block_a["delta_i1_vs_l1111"]) < 5.0e-4),
        "a2_fft_vs_bruteforce_n4_ok": bool(
            block_a["fft_vs_bruteforce_n4"]["j_sun_err"] < 1.0e-12
            and block_a["fft_vs_bruteforce_n4"]["j_deriv_err"] < 1.0e-12
            and block_a["fft_vs_bruteforce_n4"]["i1_zero_mode_err"] < 1.0e-12
        ),
        "a2_sunsets_converged_finite_ok": bool(
            block_a["j_sun0_inf"] > 0.0
            and block_a["j_deriv2_inf"] > 0.0
            and block_a["j_m025_inf"] > 0.0
            and 1.2 <= block_a["p_deriv2"] <= 3.2
        ),
        "a2_2loop_pitch_shift_small_ok": bool(
            abs(block_a["x_eq_2l_gold"] - block_a["x_eq_1l_inf"]) < 0.01
            and abs(block_a["gap_u2_2l"]) < 0.03
        ),
        "b1_bloch_4th_order_ok": bool(3.6 <= block_b["p_bloch_ftri"] <= 4.4),
        "b1_bloch_matches_f07_l16_ok": bool(
            abs(
                block_b["bloch_rows"].get("16", block_b["bloch_rows"][str(block_b["l_bloch"][-1])])["c1_tri_su4"]
                - _C1_TRI_SU4_F07_L16_REF
            )
            < (1.0e-3 if args.smoke else 1.0e-8)
        ),
        "b2_shamir_12_vs_48_trace_ok": bool(block_b["shamir_12_vs_48_err"] < 1.0e-12),
        "b2_shamir_p1_and_dp1_dm0_ok": bool(
            ((-0.0085 if args.smoke else -0.0045) < block_b["shamir_m0_1"]["p1_lin"] < (-0.0020 if args.smoke else -0.0028))
            and block_b["shamir_m0_1"]["lin_quad_diff"] < (1.2e-3 if args.smoke else 3.0e-4)
            and math.isfinite(block_b["dp1_dm0"])
            and abs(block_b["dp1_dm0"]) > 1.0e-4
        ),
        "c_su2_hot_cold_eq_ok": bool(block_c["hc_sigma_b16"] < 3.5),
        "c_su2_1loop_perturbation_exact_ok": bool(su2_1l_rel_err < (0.08 if args.smoke else 0.03)),
        "checkpoint_and_outputs_finite_ok": bool(all_finite and ckpt_bytes > 500),
    }
    all_pass = bool(all(gates.values()))
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 4) if use_cuda else 0.0
    )

    summary: Dict[str, Any] = {
        "job_id": JOB_ID,
        "status": "PASS" if all_pass else "FAIL",
        "smoke_mode": bool(args.smoke),
        "git_commit_ref": GIT_COMMIT_REF,
        "gpu_model": gpu_model,
        "compute_capability": cc_str,
        "total_vram_gb": total_vram_gb,
        "peak_vram_allocated_gb": peak_vram_gb,
        "fp_precision": "float64/complex128",
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda),
        "python_version": platform.python_version(),
        "random_seeds": {"block_c_su2": 13901},
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "output_dir": str(out_dir),
        "sha256_checkpoint_hashes": {ckpt_name: ckpt_sha256},
        "checkpoint_bytes": ckpt_bytes,
        "su2_1loop_b32_rel_err": float(su2_1l_rel_err),
        "gates": gates,
        "observables": {
            "block_a_momentum_grids": block_a,
            "block_b_bloch_and_shamir": block_b,
            "block_c_su2_mc": block_c,
        },
    }

    json_path = out_dir / f"{JOB_ID}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== DC-05 finished: status={summary['status']} ({sum(gates.values())}/{len(gates)} gates), wall={summary['total_wall_seconds']}s, peak_vram={peak_vram_gb} GB ===", flush=True)
    for gk, gv in gates.items():
        if not gv:
            print(f"  FAILED GATE: {gk}", flush=True)
    print(f"  Summary: {json_path}", flush=True)
    print(f"  Checkpoint: {ckpt_path} ({ckpt_bytes} B, sha256={ckpt_sha256})", flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
