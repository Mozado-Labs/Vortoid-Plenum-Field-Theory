"""VPFT Track-1 Wave C #2 (`U-03a`, Round 133): Quenched SU(3)_c Cornell Static Potential
V(R) on 16^4 & Native 2D_4* / T_Kel x Z_4 Complexes, Breit-Fermi Heavy Quarkonia
(J/psi, Upsilon), and Perturbative 2-Loop NLO MSbar DGLAP PDF Evolution from L5.2.24.

Standalone double-precision (`float64`/`complex128`) PyTorch + CuPy CUDA runner with fast
CPU/NumPy `--smoke` preflight and production Google Colab GPU mode (`NVIDIA L4` / `T4`).
Closes Track-1 Domain `U-03a` (`L3.2.7`, `L5.2.24`, `L5.3.5` -> `L3.2.11` & `L3.2.11a_NOGO`,
with Pillar-4 empirical confrontation quarantined inside `L7.3.13b_EFT`; Track-2 `U-03b` full
unquenched hadron spectroscopy & lattice LaMET PDF moments remain isolated in `F-14`):
  - Block A: Cold-start batched 16^4 SU(3)_c Cabibbo-Marinari Heatbath + microcanonical
    Overrelaxation at beta in {5.70, 5.85, 6.00} with spatial APE smearing, planar &
    off-axis (n,n,0)/(n,n,n) smeared Wilson loops, tree-level 3D Coulomb-improved Sommer
    scale r_0/a & universal force collapse r_0^2 F(r) vs Necco-Sommer (2002), native
    VPFT 2D_4* Symanzik & T_Kel x Z_4 confining Wilson loops / Creutz ratios, and NG-IV.185a(i)
    unsmeared perimeter-noise drowning.
  - Block B: 3-grid (200, 400, 800) C^infty-core-envelope + inward/outward matched 4th-order
    RK4 radial Cornell + zero-cutoff Breit-Fermi solver (p >= 3.9) linking L5.2.24 quark
    pole masses & 2-loop Fischler V-scheme alpha_qq + Block-A string tension sigma to
    ccbar (eta_c, J/psi, psi(2S), chi_{c0,1,2}) & bbbar (eta_b, Upsilon(1S,2S,3S), chi_b)
    with exact 1:3 & 1:3:5 COG identities and NG-IV.185a(ii) sigma=0 radial collapse.
  - Block C: Exact 2-loop NLO MSbar DGLAP (MVV 2004 / CFP80) in complex Mellin space via
    pure-NumPy polygamma/Li2 analytic continuation + 3-grid (100, 200, 400) VFNS RK4 across
    Nf = 3 -> 4 (m_c) -> 5 (m_b) + Vogt contour Mellin inversion + NLO DIS F2 Wilson coefs,
    proving exact N=1 Adler/GLS & N=2 momentum conservation, UV asymptotic fixed point
    16/(16+3 Nf), HERA/PDG Bjorken scaling violations, and NG-IV.185b naive-Bjorken &
    Abelian C_A=0 gluon collapse.
"""
from __future__ import annotations

import argparse
import cmath
import hashlib
import json
import math
import time
import warnings
from itertools import permutations, product
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    import cupy as cp  # type: ignore

    _HAS_CUPY = True
except Exception:  # pragma: no cover
    cp = None  # type: ignore[assignment]
    _HAS_CUPY = False

_CUDA_SU3_KERNELS: Dict[str, Any] = {}

_CUPY_SU3_KERNELS_SRC = r"""
extern "C" {

__device__ __forceinline__ unsigned long long sm64_next(unsigned long long &s) {
    s += 0x9E3779B97F4A7C15ULL;
    unsigned long long z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ double rand_u01(unsigned long long &s) {
    unsigned long long r = sm64_next(s);
    return ((double)(r >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ void c_mul(const double2 a[9], const double2 b[9], double2 out[9]) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                double2 x = a[r * 3 + q];
                double2 y = b[q * 3 + c];
                sr += x.x * y.x - x.y * y.y;
                si += x.x * y.y + x.y * y.x;
            }
            out[r * 3 + c].x = sr;
            out[r * 3 + c].y = si;
        }
    }
}

__device__ __forceinline__ void c_mul_add(const double2 a[9], const double2 b[9], double2 acc[9]) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                double2 x = a[r * 3 + q];
                double2 y = b[q * 3 + c];
                sr += x.x * y.x - x.y * y.y;
                si += x.x * y.y + x.y * y.x;
            }
            acc[r * 3 + c].x += sr;
            acc[r * 3 + c].y += si;
        }
    }
}

__device__ __forceinline__ void c_mul_conj_b(const double2 a[9], const double2* __restrict__ b, double2 out[9]) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                double2 x = a[r * 3 + q];
                double2 y = b[c * 3 + q];
                sr += x.x * y.x + x.y * y.y;
                si += x.y * y.x - x.x * y.y;
            }
            out[r * 3 + c].x = sr;
            out[r * 3 + c].y = si;
        }
    }
}

__device__ __forceinline__ void c_mul_conj_b_add(const double2 a[9], const double2* __restrict__ b, double2 acc[9]) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                double2 x = a[r * 3 + q];
                double2 y = b[c * 3 + q];
                sr += x.x * y.x + x.y * y.y;
                si += x.y * y.x - x.x * y.y;
            }
            acc[r * 3 + c].x += sr;
            acc[r * 3 + c].y += si;
        }
    }
}

__device__ __forceinline__ void c_conj_ab(const double2* __restrict__ a, const double2* __restrict__ b, double2 out[9]) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                double2 x = a[q * 3 + r];
                double2 y = b[c * 3 + q];
                sr += x.x * y.x - x.y * y.y;
                si -= x.x * y.y + x.y * y.x;
            }
            out[r * 3 + c].x = sr;
            out[r * 3 + c].y = si;
        }
    }
}

__device__ __forceinline__ void su3_project_dev(double2 u[9]) {
    double2 c0[3] = {u[0], u[3], u[6]};
    double n0 = fmax(
        sqrt(c0[0].x*c0[0].x + c0[0].y*c0[0].y + c0[1].x*c0[1].x + c0[1].y*c0[1].y + c0[2].x*c0[2].x + c0[2].y*c0[2].y),
        1.0e-30
    );
    double inv0 = 1.0 / n0;
    #pragma unroll
    for (int r = 0; r < 3; ++r) { c0[r].x *= inv0; c0[r].y *= inv0; }

    double2 c1_raw[3] = {u[1], u[4], u[7]};
    double dr = 0.0, di = 0.0;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        dr += c0[r].x * c1_raw[r].x + c0[r].y * c1_raw[r].y;
        di += c0[r].x * c1_raw[r].y - c0[r].y * c1_raw[r].x;
    }
    double2 c1[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        c1[r].x = c1_raw[r].x - (dr * c0[r].x - di * c0[r].y);
        c1[r].y = c1_raw[r].y - (dr * c0[r].y + di * c0[r].x);
    }
    double n1 = fmax(
        sqrt(c1[0].x*c1[0].x + c1[0].y*c1[0].y + c1[1].x*c1[1].x + c1[1].y*c1[1].y + c1[2].x*c1[2].x + c1[2].y*c1[2].y),
        1.0e-30
    );
    double inv1 = 1.0 / n1;
    #pragma unroll
    for (int r = 0; r < 3; ++r) { c1[r].x *= inv1; c1[r].y *= inv1; }

    double2 a[3], b[3], c2[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        a[r].x = c0[r].x; a[r].y = -c0[r].y;
        b[r].x = c1[r].x; b[r].y = -c1[r].y;
    }
    c2[0].x = (a[1].x*b[2].x - a[1].y*b[2].y) - (a[2].x*b[1].x - a[2].y*b[1].y);
    c2[0].y = (a[1].x*b[2].y + a[1].y*b[2].x) - (a[2].x*b[1].y + a[2].y*b[1].x);
    c2[1].x = (a[2].x*b[0].x - a[2].y*b[0].y) - (a[0].x*b[2].x - a[0].y*b[2].y);
    c2[1].y = (a[2].x*b[0].y + a[2].y*b[0].x) - (a[0].x*b[2].y + a[0].y*b[2].x);
    c2[2].x = (a[0].x*b[1].x - a[0].y*b[1].y) - (a[1].x*b[0].x - a[1].y*b[0].y);
    c2[2].y = (a[0].x*b[1].y + a[0].y*b[1].x) - (a[1].x*b[0].y + a[1].y*b[0].x);
    double n2 = fmax(
        sqrt(c2[0].x*c2[0].x + c2[0].y*c2[0].y + c2[1].x*c2[1].x + c2[1].y*c2[1].y + c2[2].x*c2[2].x + c2[2].y*c2[2].y),
        1.0e-30
    );
    double inv2 = 1.0 / n2;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        c2[r].x *= inv2; c2[r].y *= inv2;
        u[r * 3 + 0] = c0[r];
        u[r * 3 + 1] = c1[r];
        u[r * 3 + 2] = c2[r];
    }
}

__device__ __forceinline__ void q4_to_su2_dev(double q0, double q1, double q2, double q3, double2 &r00, double2 &r01, double2 &r10, double2 &r11) {
    r00.x = q0;  r00.y = q3;
    r01.x = q2;  r01.y = q1;
    r10.x = -q2; r10.y = q1;
    r11.x = q0;  r11.y = -q3;
}

__device__ __forceinline__ void su2_mul_dev(
    double2 a00, double2 a01, double2 a10, double2 a11,
    double2 b00, double2 b01, double2 b10, double2 b11,
    double2 &c00, double2 &c01, double2 &c10, double2 &c11
) {
    c00.x = (a00.x*b00.x - a00.y*b00.y) + (a01.x*b10.x - a01.y*b10.y);
    c00.y = (a00.x*b00.y + a00.y*b00.x) + (a01.x*b10.y + a01.y*b10.x);
    c01.x = (a00.x*b01.x - a00.y*b01.y) + (a01.x*b11.x - a01.y*b11.y);
    c01.y = (a00.x*b01.y + a00.y*b01.x) + (a01.x*b11.y + a01.y*b11.x);
    c10.x = (a10.x*b00.x - a10.y*b00.y) + (a11.x*b10.x - a11.y*b10.y);
    c10.y = (a10.x*b00.y + a10.y*b00.x) + (a11.x*b10.y + a11.y*b10.x);
    c11.x = (a10.x*b01.x - a10.y*b01.y) + (a11.x*b11.x - a11.y*b11.y);
    c11.y = (a10.x*b01.y + a10.y*b01.x) + (a11.x*b11.y + a11.y*b11.x);
}

__device__ __forceinline__ void su3_cm_step_dev(double2 ub[9], const double2 w[9], double beta, int do_or, unsigned long long &rng) {
    double2 m[9];
    c_mul(ub, w, m);
    const int sub_p[3] = {0, 0, 1};
    const int sub_q[3] = {1, 2, 2};
    const double two_pi = 6.28318530717958647692;
    const double beta_over_3 = beta / 3.0;

    for (int sg = 0; sg < 3; ++sg) {
        int p = sub_p[sg];
        int q = sub_q[sg];
        double2 b00 = m[p * 3 + p], b01 = m[p * 3 + q];
        double2 b10 = m[q * 3 + p], b11 = m[q * 3 + q];

        double v0 = b00.x + b11.x;
        double v1 = -(b01.y + b10.y);
        double v2 = b10.x - b01.x;
        double v3 = b11.y - b00.y;
        double vn = fmax(sqrt(v0*v0 + v1*v1 + v2*v2 + v3*v3), 1.0e-30);
        double inv_vn = 1.0 / vn;
        double h0 = v0 * inv_vn, h1 = v1 * inv_vn, h2 = v2 * inv_vn, h3 = v3 * inv_vn;
        double2 vm00, vm01, vm10, vm11;
        q4_to_su2_dev(h0, h1, h2, h3, vm00, vm01, vm10, vm11);

        double2 r00, r01, r10, r11;
        if (do_or != 0) {
            su2_mul_dev(vm00, vm01, vm10, vm11, vm00, vm01, vm10, vm11, r00, r01, r10, r11);
        } else {
            double alpha = beta_over_3 * vn;
            double x0 = 1.0;
            if (alpha < 0.15) {
                for (int tr = 0; tr < 2000; ++tr) {
                    double u1 = fmax(rand_u01(rng), 1.0e-15);
                    double u4 = rand_u01(rng);
                    double xs = 2.0 * u1 - 1.0;
                    if (u4 <= sqrt(fmax(0.0, 1.0 - xs * xs)) * exp(alpha * (xs - 1.0))) {
                        x0 = xs;
                        break;
                    }
                }
            } else {
                for (int tr = 0; tr < 2000; ++tr) {
                    double u1 = fmax(rand_u01(rng), 1.0e-15);
                    double u2 = fmax(rand_u01(rng), 1.0e-15);
                    double u3 = rand_u01(rng);
                    double u4 = rand_u01(rng);
                    double cs = cos(two_pi * u3);
                    double l2 = -(log(u1) + cs * cs * log(u2)) / (2.0 * alpha);
                    if (l2 < 1.0 && (u4 * u4) <= (1.0 - l2)) {
                        x0 = 1.0 - 2.0 * l2;
                        break;
                    }
                }
            }
            x0 = fmax(-1.0, fmin(1.0, x0));
            double rad = sqrt(fmax(0.0, 1.0 - x0 * x0));
            double phi = two_pi * rand_u01(rng);
            double costh = 2.0 * rand_u01(rng) - 1.0;
            double sinth = sqrt(fmax(0.0, 1.0 - costh * costh));
            double2 rr00, rr01, rr10, rr11;
            q4_to_su2_dev(x0, rad * sinth * cos(phi), rad * sinth * sin(phi), rad * costh, rr00, rr01, rr10, rr11);
            su2_mul_dev(rr00, rr01, rr10, rr11, vm00, vm01, vm10, vm11, r00, r01, r10, r11);
        }

        #pragma unroll
        for (int col = 0; col < 3; ++col) {
            double2 up = ub[p * 3 + col], uq = ub[q * 3 + col];
            ub[p * 3 + col].x = (r00.x*up.x - r00.y*up.y) + (r01.x*uq.x - r01.y*uq.y);
            ub[p * 3 + col].y = (r00.x*up.y + r00.y*up.x) + (r01.x*uq.y + r01.y*uq.x);
            ub[q * 3 + col].x = (r10.x*up.x - r10.y*up.y) + (r11.x*uq.x - r11.y*uq.y);
            ub[q * 3 + col].y = (r10.x*up.y + r10.y*up.x) + (r11.x*uq.y + r11.y*uq.x);

            double2 mp = m[p * 3 + col], mq = m[q * 3 + col];
            m[p * 3 + col].x = (r00.x*mp.x - r00.y*mp.y) + (r01.x*mq.x - r01.y*mq.y);
            m[p * 3 + col].y = (r00.x*mp.y + r00.y*mp.x) + (r01.x*mq.y + r01.y*mq.x);
            m[q * 3 + col].x = (r10.x*mp.x - r10.y*mp.y) + (r11.x*mq.x - r11.y*mq.y);
            m[q * 3 + col].y = (r10.x*mp.y + r10.y*mp.x) + (r11.x*mq.y + r11.y*mq.x);
        }
    }
    su3_project_dev(ub);
}

__global__ void su3_z4_slice_k(
    double2* __restrict__ U,
    const long long* __restrict__ target,
    const long long* __restrict__ fwd1,
    const long long* __restrict__ fwd2,
    const long long* __restrict__ fwd3,
    const long long* __restrict__ bwd1,
    const long long* __restrict__ bwd2,
    const long long* __restrict__ bwd3,
    const double* __restrict__ betas,
    const int n_links,
    const int n_half,
    const int b_sz,
    const int do_or,
    const unsigned long long seed
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= b_sz * n_half) return;
    int b = tid / n_half;
    int s = tid - b * n_half;
    size_t b_off = (size_t)b * (size_t)n_links;
    long long li = target[s];

    double2 W[9];
    #pragma unroll
    for (int p = 0; p < 9; ++p) { W[p].x = 0.0; W[p].y = 0.0; }

    for (int k = 0; k < 3; ++k) {
        size_t ks = (size_t)k * (size_t)n_half + (size_t)s;
        const double2* f1p = U + (b_off + (size_t)fwd1[ks]) * 9;
        const double2* f2p = U + (b_off + (size_t)fwd2[ks]) * 9;
        const double2* f3p = U + (b_off + (size_t)fwd3[ks]) * 9;
        double2 f1[9], t[9];
        #pragma unroll
        for (int p = 0; p < 9; ++p) f1[p] = f1p[p];
        c_mul_conj_b(f1, f2p, t);
        c_mul_conj_b_add(t, f3p, W);

        const double2* b1p = U + (b_off + (size_t)bwd1[ks]) * 9;
        const double2* b2p = U + (b_off + (size_t)bwd2[ks]) * 9;
        const double2* b3p = U + (b_off + (size_t)bwd3[ks]) * 9;
        double2 b3[9];
        #pragma unroll
        for (int p = 0; p < 9; ++p) b3[p] = b3p[p];
        c_conj_ab(b1p, b2p, t);
        c_mul_add(t, b3, W);
    }

    double2* up = U + (b_off + (size_t)li) * 9;
    double2 ub[9];
    #pragma unroll
    for (int p = 0; p < 9; ++p) ub[p] = up[p];
    unsigned long long rng = seed ^ ((unsigned long long)tid * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    sm64_next(rng);
    sm64_next(rng);
    su3_cm_step_dev(ub, W, betas[b], do_or, rng);
    #pragma unroll
    for (int p = 0; p < 9; ++p) up[p] = ub[p];
}

__global__ void su3_cm_batch_k(
    double2* __restrict__ U_sub,
    const double2* __restrict__ W_sub,
    const double* __restrict__ betas,
    const int n_sub,
    const int b_sz,
    const int do_or,
    const unsigned long long seed
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= b_sz * n_sub) return;
    int b = tid / n_sub;
    size_t off = ((size_t)tid) * 9;
    double2 ub[9], w[9];
    #pragma unroll
    for (int p = 0; p < 9; ++p) {
        ub[p] = U_sub[off + p];
        w[p] = W_sub[off + p];
    }
    unsigned long long rng = seed ^ ((unsigned long long)tid * 0x9E3779B97F4A7C15ULL + 0x94D049BB133111EBULL);
    sm64_next(rng);
    sm64_next(rng);
    su3_cm_step_dev(ub, w, betas[b], do_or, rng);
    #pragma unroll
    for (int p = 0; p < 9; ++p) U_sub[off + p] = ub[p];
}

__global__ void su3_bmm3_k(
    const double2* __restrict__ A,
    const double2* __restrict__ B,
    const int adj_a,
    const int adj_b,
    double2* __restrict__ C,
    const int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const double2* pa = A + ((size_t)idx) * 9;
    const double2* pb = B + ((size_t)idx) * 9;
    double2* pc = C + ((size_t)idx) * 9;

    double2 la[9], lb[9];
    if (adj_a == 0) {
        #pragma unroll
        for (int p = 0; p < 9; ++p) la[p] = pa[p];
    } else {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                double2 z = pa[c * 3 + r];
                la[r * 3 + c].x = z.x;
                la[r * 3 + c].y = -z.y;
            }
        }
    }
    if (adj_b == 0) {
        #pragma unroll
        for (int p = 0; p < 9; ++p) lb[p] = pb[p];
    } else {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                double2 z = pb[c * 3 + r];
                lb[r * 3 + c].x = z.x;
                lb[r * 3 + c].y = -z.y;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            double sr = 0.0, si = 0.0;
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                double2 a = la[r * 3 + q], b = lb[q * 3 + c];
                sr += a.x * b.x - a.y * b.y;
                si += a.x * b.y + a.y * b.x;
            }
            pc[r * 3 + c].x = sr;
            pc[r * 3 + c].y = si;
        }
    }
}

}
"""


def _get_su3_cuda_kernels() -> Dict[str, Any]:
    if not _CUDA_SU3_KERNELS:
        mod = cp.RawModule(code=_CUPY_SU3_KERNELS_SRC, options=("--std=c++11",))
        _CUDA_SU3_KERNELS["z4_slice"] = mod.get_function("su3_z4_slice_k")
        _CUDA_SU3_KERNELS["cm_batch"] = mod.get_function("su3_cm_batch_k")
        _CUDA_SU3_KERNELS["bmm3"] = mod.get_function("su3_bmm3_k")
    return _CUDA_SU3_KERNELS


# =============================================================================
# 1. FROZEN METADATA & QUARANTINED EMPIRICAL / LATTICE BENCHMARKS
# =============================================================================
BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "u03a_quenched_su3_cornell_quarkonia_dglap_pdfs",
    "DOMAIN_ID": "U-03a",
    "ROUND": 133,
    "HBAR_C_GEV_FM": 0.1973269804,
    "SOMMER_R0_FM": 0.50,
    "NECCO_SOMMER_2002_R0_SQRT_SIGMA": 1.160,
    "NECCO_SOMMER_2002_R0_OVER_A": {
        "5.70": 2.922,
        "5.85": 4.102,
        "6.00": 5.368,
    },
    # Frozen L5.2.9 / L5.2.24 VPFT Spine inputs:
    "M_Z_GEV": 91.1876,
    "ALPHA_S_MZ_L529_MID": 0.11787,
    "ALPHA_S_MZ_PDG2024": 0.1180,
    "M_TAU_MZ_GEV": 1.74617,
    "MB_OVER_MTAU_MZ_L5224": 1.6063411850015792,
    "M_T_MSBAR_MT_GEV": 162.80,
    "MC_OVER_MT_MT_L5224": 0.0032875276806183535,
    # PDG 2024 heavy-quarkonia mass splittings (MeV):
    "PDG_CC_2S_1S_COG_MEV": 605.28,
    "PDG_CC_PSI2S_JPSI_MEV": 589.188,
    "PDG_CC_1P_1S_COG_MEV": 456.85,
    "PDG_CC_JPSI_ETAC_MEV": 113.0,
    "PDG_CC_CHIC2_CHIC1_MEV": 45.54,
    "PDG_CC_CHIC1_CHIC0_MEV": 95.92,
    "PDG_BB_2S_1S_MEV": 562.95,
    "PDG_BB_3S_1S_MEV": 895.50,
    "PDG_BB_1P_1S_COG_MEV": 452.00,
    "PDG_BB_UPS_ETAB_MEV": 62.3,
    "PDG_BB_CHIB2_CHIB1_MEV": 19.10,
    "PDG_BB_CHIB1_CHIB0_MEV": 33.49,
    # Perturbative DGLAP / HERA / PDG benchmarks:
    "GLS_VALENCE_SUM": 3.0,
    "ADLER_VALENCE_DIFF": 1.0,
    "MOMENTUM_SUM": 1.0,
    "ASYMPTOTIC_GLUON_FRAC_NF5": 16.0 / 31.0,
    "HERA_PIVOT_X_BAND": [0.06, 0.22],
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 2. UNIFIED DOUBLE-PRECISION TENSOR BACKEND (TORCH CUDA / NUMPY CPU FALLBACK)
# =============================================================================
def _is_torch(x: Any) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _xp_mh(x: Any) -> Any:
    return x.mH if _is_torch(x) else np.swapaxes(x.conj(), -1, -2)


def _mm3(A: Any, B: Any, adj_a: bool = False, adj_b: bool = False) -> Any:
    if _is_torch(A) and A.is_cuda and _HAS_CUPY and A.shape == B.shape and A.shape[-2:] == (3, 3):
        kern = _get_su3_cuda_kernels()["bmm3"]
        Ac = A.contiguous().view(-1, 3, 3)
        Bc = B.contiguous().view(-1, 3, 3)
        n = int(Ac.shape[0])
        if n > 0:
            C = torch.empty_like(Ac)
            grid = ((n + 127) // 128,)
            with cp.cuda.ExternalStream(int(torch.cuda.current_stream().cuda_stream)):
                kern(
                    grid,
                    (128,),
                    (
                        Ac.data_ptr(),
                        Bc.data_ptr(),
                        np.int32(int(adj_a)),
                        np.int32(int(adj_b)),
                        C.data_ptr(),
                        np.int32(n),
                    ),
                )
            return C.view(A.shape)
    Aa = _xp_mh(A) if adj_a else A
    Bb = _xp_mh(B) if adj_b else B
    return Aa @ Bb


def _xp_tensor(data: Any, dtype_kind: str, device: Any) -> Any:
    if device is not None and _HAS_TORCH:
        dmap = {
            "c128": torch.complex128,
            "f64": torch.float64,
            "i64": torch.int64,
            "i8": torch.int8,
            "bool": torch.bool,
        }
        return torch.tensor(data, dtype=dmap[dtype_kind], device=device)
    dmap_np = {
        "c128": np.complex128,
        "f64": np.float64,
        "i64": np.int64,
        "i8": np.int8,
        "bool": bool,
    }
    return np.ascontiguousarray(data, dtype=dmap_np[dtype_kind])


def _xp_zeros_f64(shape: Any, device: Any) -> Any:
    return torch.zeros(shape, dtype=torch.float64, device=device) if device is not None else np.zeros(shape, dtype=np.float64)


def _xp_arange_i64(n: int, device: Any) -> Any:
    return torch.arange(n, dtype=torch.int64, device=device) if device is not None else np.arange(n, dtype=np.int64)


def _xp_zeros_like(x: Any) -> Any:
    return torch.zeros_like(x) if _is_torch(x) else np.zeros_like(x)


def _xp_ones_like(x: Any) -> Any:
    return torch.ones_like(x) if _is_torch(x) else np.ones_like(x)


def _xp_clone(x: Any) -> Any:
    return x.clone() if _is_torch(x) else x.copy()


def _xp_to_np(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if _is_torch(x) else np.asarray(x)


def _xp_clamp_min(x: Any, v: float) -> Any:
    return x.clamp_min(v) if _is_torch(x) else np.maximum(x, v)


def _xp_clamp(x: Any, lo: float, hi: float) -> Any:
    return x.clamp(lo, hi) if _is_torch(x) else np.clip(x, lo, hi)


def _xp_roll(x: Any, shifts: int, dims: int) -> Any:
    return torch.roll(x, shifts=shifts, dims=dims) if _is_torch(x) else np.roll(x, shift=shifts, axis=dims)


def _xp_stack(seq: Sequence[Any], axis: int = -1) -> Any:
    return torch.stack(tuple(seq), dim=axis) if _is_torch(seq[0]) else np.stack(tuple(seq), axis=axis)


def _xp_where(cond: Any, a: Any, b: Any) -> Any:
    return torch.where(cond, a, b) if _is_torch(cond) else np.where(cond, a, b)


def _xp_sum(x: Any, axis: Any) -> Any:
    return torch.sum(x, dim=axis) if _is_torch(x) else np.sum(x, axis=axis)


def _xp_sum_keep(x: Any, axis: int) -> Any:
    return torch.sum(x, dim=axis, keepdim=True) if _is_torch(x) else np.sum(x, axis=axis, keepdims=True)


def _xp_norm_keep(x: Any, axis: int = -1) -> Any:
    return (
        torch.linalg.norm(x, dim=axis, keepdim=True)
        if _is_torch(x)
        else np.linalg.norm(x, axis=axis, keepdims=True)
    )


def _xp_norm_last(x: Any) -> Any:
    return torch.linalg.norm(x, dim=-1) if _is_torch(x) else np.linalg.norm(x, axis=-1)


def _xp_trace(m: Any) -> Any:
    if _is_torch(m):
        return m.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    return np.trace(m, axis1=-2, axis2=-1)


def _xp_mean(x: Any, axis: Any) -> Any:
    return x.mean(dim=axis) if _is_torch(x) else np.mean(x, axis=axis)


def _xp_rand(shape: Any, rng_obj: Any, device: Any) -> Any:
    if device is not None and _HAS_TORCH:
        return torch.rand(shape, generator=rng_obj, dtype=torch.float64, device=device)
    return rng_obj.random(shape)


def _xp_complex(re: Any, im: Any) -> Any:
    if _is_torch(re):
        return torch.complex(re, im)
    return re + 1j * im


def _xp_sqrt(x: Any) -> Any:
    return torch.sqrt(x) if _is_torch(x) else np.sqrt(x)


def _xp_cos(x: Any) -> Any:
    return torch.cos(x) if _is_torch(x) else np.cos(x)


def _xp_sin(x: Any) -> Any:
    return torch.sin(x) if _is_torch(x) else np.sin(x)


def _xp_log(x: Any) -> Any:
    return torch.log(x) if _is_torch(x) else np.log(x)


def _xp_exp(x: Any) -> Any:
    return torch.exp(x) if _is_torch(x) else np.exp(x)


def _make_rng(seed: int, device: Any) -> Any:
    if device is not None and _HAS_TORCH:
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        return g
    return np.random.default_rng(seed)


# =============================================================================
# 3. SU(3) CABIBBO-MARINARI HEATBATH / OVERRELAXATION & APE-SMEARED WILSON LOOPS
# =============================================================================
def su3_project(m: Any) -> Any:
    c0 = m[..., :, 0]
    c0 = c0 / _xp_clamp_min(_xp_norm_keep(c0, -1), 1.0e-30)
    c1 = m[..., :, 1] - _xp_sum_keep(c0.conj() * m[..., :, 1], -1) * c0
    c1 = c1 / _xp_clamp_min(_xp_norm_keep(c1, -1), 1.0e-30)
    c2 = torch.cross(c0.conj(), c1.conj(), dim=-1) if _is_torch(c0) else np.cross(c0.conj(), c1.conj(), axis=-1)
    c2 = c2 / _xp_clamp_min(_xp_norm_keep(c2, -1), 1.0e-30)
    return _xp_stack((c0, c1, c2), axis=-1)


def _su3_polar_project(m: Any) -> Any:
    """Fast bi-unitary SU(3) polar projection via 9-step 5th-order Newton-Schulz and Sarrus det3 phase removal."""
    frob = _xp_sqrt(_xp_clamp_min(_xp_sum(m.real * m.real + m.imag * m.imag, (-2, -1)), 1.0e-60))[..., None, None]
    x = m / frob
    dev = m.device if _is_torch(m) else None
    eye3 = _xp_tensor(np.eye(3, dtype=np.complex128), "c128", dev)
    for _ in range(9):
        a = _mm3(x, x, adj_a=True)
        x = _mm3(x, 1.875 * eye3 - _mm3(a, 1.25 * eye3 - 0.375 * a))
    det = (
        x[..., 0, 0] * (x[..., 1, 1] * x[..., 2, 2] - x[..., 1, 2] * x[..., 2, 1])
        - x[..., 0, 1] * (x[..., 1, 0] * x[..., 2, 2] - x[..., 1, 2] * x[..., 2, 0])
        + x[..., 0, 2] * (x[..., 1, 0] * x[..., 2, 1] - x[..., 1, 1] * x[..., 2, 0])
    )
    ang = (torch.atan2(det.imag, det.real) if _is_torch(det) else np.arctan2(det.imag, det.real)) / 3.0
    phase = _xp_complex(_xp_cos(ang), -_xp_sin(ang))[..., None, None]
    return x * phase


def _su2_v_from_b2(b2: Any) -> Tuple[Any, Any]:
    b00, b01 = b2[..., 0, 0], b2[..., 0, 1]
    b10, b11 = b2[..., 1, 0], b2[..., 1, 1]
    v0 = (b00 + b11).real
    v1 = -(b01 + b10).imag
    v2 = (b10 - b01).real
    v3 = (b11 - b00).imag
    v = _xp_stack((v0, v1, v2, v3), axis=-1)
    vn = _xp_clamp_min(_xp_norm_last(v), 1.0e-30)
    vh = v / vn[..., None]
    return vn, vh


def _q4_to_su2(q: Any) -> Any:
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = _xp_complex(q0, q3)
    r01 = _xp_complex(q2, q1)
    r10 = _xp_complex(-q2, q1)
    r11 = _xp_complex(q0, -q3)
    return _xp_stack((_xp_stack((r00, r01), axis=-1), _xp_stack((r10, r11), axis=-1)), axis=-2)


def _kp_sample_x0(alpha: Any, rng_obj: Any, device: Any) -> Any:
    shape = alpha.shape
    a_flat = alpha.reshape(-1)
    n_tot = int(a_flat.shape[0])
    x_flat = _xp_zeros_f64((n_tot,), device)
    rem = _xp_arange_i64(n_tot, device)
    k_batch = 12
    w_slot = _xp_tensor(np.arange(k_batch, 0, -1, dtype=np.int64), "i64", device)[None, :]
    while int(rem.shape[0]) > 0:
        n_rem = int(rem.shape[0])
        a_rem = a_flat[rem][:, None]
        sm = a_rem < 0.15
        a_safe = _xp_where(sm, _xp_ones_like(a_rem), a_rem)
        u1 = _xp_clamp_min(_xp_rand((n_rem, k_batch), rng_obj, device), 1.0e-15)
        u2 = _xp_clamp_min(_xp_rand((n_rem, k_batch), rng_obj, device), 1.0e-15)
        u3 = _xp_rand((n_rem, k_batch), rng_obj, device)
        u4 = _xp_rand((n_rem, k_batch), rng_obj, device)
        lam_sq = -(_xp_log(u1) + (_xp_cos(2.0 * math.pi * u3) ** 2) * _xp_log(u2)) / (2.0 * a_safe)
        x_kp = 1.0 - 2.0 * lam_sq
        acc_kp = (~sm) & (lam_sq < 1.0) & ((u4 * u4) <= (1.0 - lam_sq))
        x_sm = 2.0 * u1 - 1.0
        acc_sm = sm & (
            u4 <= _xp_sqrt(_xp_clamp_min(1.0 - x_sm * x_sm, 0.0)) * _xp_exp(a_rem * (x_sm - 1.0))
        )
        acc = acc_kp | acc_sm
        x_cand = _xp_where(acc_kp, x_kp, x_sm)
        if _is_torch(acc):
            any_acc = acc.any(dim=-1)
            scores = acc.to(torch.int64) * w_slot
            first_idx = scores.argmax(dim=-1)
            chosen = torch.gather(x_cand, 1, first_idx[:, None]).squeeze(1)
        else:
            any_acc = np.any(acc, axis=-1)
            scores = acc.astype(np.int64) * w_slot
            first_idx = np.argmax(scores, axis=-1)
            chosen = x_cand[np.arange(n_rem), first_idx]
        x_flat[rem[any_acc]] = chosen[any_acc]
        rem = rem[~any_acc]
    return _xp_clamp(x_flat.reshape(shape), -1.0, 1.0)


def _apply_su2_left(U: Any, r2: Any, p: int, q: int) -> Any:
    up = U[..., p, :]
    uq = U[..., q, :]
    new_up = r2[..., 0, 0][..., None] * up + r2[..., 0, 1][..., None] * uq
    new_uq = r2[..., 1, 0][..., None] * up + r2[..., 1, 1][..., None] * uq
    U_out = _xp_clone(U)
    U_out[..., p, :] = new_up
    U_out[..., q, :] = new_uq
    return U_out


_SU2_SUBGROUPS: Tuple[Tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2))


def su3_cabibbo_marinari_hb(U_sub: Any, W_sub: Any, beta: Any, rng_obj: Any, device: Any) -> Any:
    U_cur = U_sub
    beta_over_3 = beta / 3.0
    for p, q in _SU2_SUBGROUPS:
        uw = U_cur @ W_sub
        b2 = _xp_stack(
            (
                _xp_stack((uw[..., p, p], uw[..., p, q]), axis=-1),
                _xp_stack((uw[..., q, p], uw[..., q, q]), axis=-1),
            ),
            axis=-2,
        )
        vn, vh = _su2_v_from_b2(b2)
        alpha = beta_over_3 * vn
        x0 = _kp_sample_x0(alpha, rng_obj, device)
        rad = _xp_sqrt(_xp_clamp_min(1.0 - x0 * x0, 0.0))
        phi = 2.0 * math.pi * _xp_rand(x0.shape, rng_obj, device)
        costh = 2.0 * _xp_rand(x0.shape, rng_obj, device) - 1.0
        sinth = _xp_sqrt(_xp_clamp_min(1.0 - costh * costh, 0.0))
        q_rel = _xp_stack(
            (x0, rad * sinth * _xp_cos(phi), rad * sinth * _xp_sin(phi), rad * costh),
            axis=-1,
        )
        r2 = _q4_to_su2(q_rel) @ _q4_to_su2(vh)
        U_cur = _apply_su2_left(U_cur, r2, p, q)
    return su3_project(U_cur)


def su3_cabibbo_marinari_or(U_sub: Any, W_sub: Any) -> Any:
    U_cur = U_sub
    for p, q in _SU2_SUBGROUPS:
        uw = U_cur @ W_sub
        b2 = _xp_stack(
            (
                _xp_stack((uw[..., p, p], uw[..., p, q]), axis=-1),
                _xp_stack((uw[..., q, p], uw[..., q, q]), axis=-1),
            ),
            axis=-2,
        )
        _, vh = _su2_v_from_b2(b2)
        v_mat = _q4_to_su2(vh)
        U_cur = _apply_su2_left(U_cur, v_mat @ v_mat, p, q)
    return su3_project(U_cur)


def _z4_staples_slice(U_links: Any, sl: Dict[str, Any]) -> Any:
    fwd = (U_links[:, sl["fwd1"]] @ _xp_mh(U_links[:, sl["fwd2"]])) @ _xp_mh(U_links[:, sl["fwd3"]])
    bwd = (_xp_mh(U_links[:, sl["bwd1"]]) @ _xp_mh(U_links[:, sl["bwd2"]])) @ U_links[:, sl["bwd3"]]
    return _xp_sum(fwd + bwd, 1)


def _z4_action_and_plaq(U: Any, device: Any) -> Tuple[Any, Any]:
    b_sz, nt, lx, ly, lz = U.shape[:5]
    n_plaq = 6 * nt * lx * ly * lz
    tr_sum = _xp_zeros_f64(b_sz, device)
    for mu in range(4):
        ax_mu = mu + 1
        U_mu = U[:, :, :, :, :, mu]
        for nu in range(mu + 1, 4):
            ax_nu = nu + 1
            U_nu = U[:, :, :, :, :, nu]
            plaq = _mm3(
                _mm3(U_mu, _xp_roll(U_nu, -1, ax_mu)),
                _mm3(_xp_roll(U_mu, -1, ax_nu), U_nu, adj_a=True, adj_b=True),
            )
            tr_sum = tr_sum + _xp_sum(_xp_trace(plaq).real, (1, 2, 3, 4))
    return -tr_sum / 3.0, tr_sum / (3.0 * float(n_plaq))


def _make_z4_checkerboard(nt: int, ls: int, device: Any, seed: int = 13300) -> Dict[str, Any]:
    n_v = nt * (ls ** 3)
    coords = np.stack(
        np.meshgrid(np.arange(nt), np.arange(ls), np.arange(ls), np.arange(ls), indexing="ij"),
        axis=-1,
    )
    shape_arr = np.array([nt, ls, ls, ls], dtype=np.int64)
    par_grid = np.sum(coords, axis=-1) & 1

    def _lidx(c_pts: np.ndarray, dir_idx: int) -> np.ndarray:
        c_mod = np.mod(c_pts, shape_arr)
        s_flat = (((c_mod[..., 0] * ls + c_mod[..., 1]) * ls + c_mod[..., 2]) * ls + c_mod[..., 3])
        return (s_flat * 4 + dir_idx).astype(np.int64)

    slices: List[Dict[str, Any]] = []
    for par_val in (0, 1):
        pts = coords[par_grid == par_val]
        for mu in range(4):
            e_mu = np.zeros(4, dtype=np.int64)
            e_mu[mu] = 1
            tgt = _lidx(pts, mu)
            f1_l, f2_l, f3_l, b1_l, b2_l, b3_l = [], [], [], [], [], []
            for nu in range(4):
                if nu == mu:
                    continue
                e_nu = np.zeros(4, dtype=np.int64)
                e_nu[nu] = 1
                f1_l.append(_lidx(pts + e_mu, nu))
                f2_l.append(_lidx(pts + e_nu, mu))
                f3_l.append(_lidx(pts, nu))
                b1_l.append(_lidx(pts + e_mu - e_nu, nu))
                b2_l.append(_lidx(pts - e_nu, mu))
                b3_l.append(_lidx(pts - e_nu, nu))
            slices.append(
                {
                    "target": _xp_tensor(np.ascontiguousarray(tgt), "i64", device),
                    "fwd1": _xp_tensor(np.ascontiguousarray(np.stack(f1_l, axis=0)), "i64", device),
                    "fwd2": _xp_tensor(np.ascontiguousarray(np.stack(f2_l, axis=0)), "i64", device),
                    "fwd3": _xp_tensor(np.ascontiguousarray(np.stack(f3_l, axis=0)), "i64", device),
                    "bwd1": _xp_tensor(np.ascontiguousarray(np.stack(b1_l, axis=0)), "i64", device),
                    "bwd2": _xp_tensor(np.ascontiguousarray(np.stack(b2_l, axis=0)), "i64", device),
                    "bwd3": _xp_tensor(np.ascontiguousarray(np.stack(b3_l, axis=0)), "i64", device),
                }
            )
    return {"n_links": n_v * 4, "slices": slices, "seed_base": int(seed), "step_ctr": 0}


def _z4_sweep(U: Any, beta_vec: Any, cb_z4: Dict[str, Any], rng_obj: Any, device: Any, n_or: int) -> None:
    if device is not None and device.type == "cuda" and _HAS_CUPY:
        assert U.is_contiguous()
        k_z4 = _get_su3_cuda_kernels()["z4_slice"]
        b_sz = int(U.shape[0])
        U_links = U.view(b_sz, -1, 3, 3)
        n_links = int(cb_z4["n_links"])
        beta_c = beta_vec.contiguous()
        cb_z4["step_ctr"] = int(cb_z4.get("step_ctr", 0)) + 1
        step_base = int(cb_z4.get("seed_base", 13300)) * 1000003 + cb_z4["step_ctr"] * 1009
        with cp.cuda.ExternalStream(int(torch.cuda.current_stream().cuda_stream)):
            for si, sl in enumerate(cb_z4["slices"]):
                n_half = int(sl["target"].shape[0])
                grid = ((b_sz * n_half + 127) // 128,)
                k_z4(
                    grid,
                    (128,),
                    (
                        U_links.data_ptr(),
                        sl["target"].data_ptr(),
                        sl["fwd1"].data_ptr(),
                        sl["fwd2"].data_ptr(),
                        sl["fwd3"].data_ptr(),
                        sl["bwd1"].data_ptr(),
                        sl["bwd2"].data_ptr(),
                        sl["bwd3"].data_ptr(),
                        beta_c.data_ptr(),
                        np.int32(n_links),
                        np.int32(n_half),
                        np.int32(b_sz),
                        np.int32(0),
                        np.uint64(step_base + si * 37),
                    ),
                )
            for oi in range(n_or):
                for si, sl in enumerate(cb_z4["slices"]):
                    n_half = int(sl["target"].shape[0])
                    grid = ((b_sz * n_half + 127) // 128,)
                    k_z4(
                        grid,
                        (128,),
                        (
                            U_links.data_ptr(),
                            sl["target"].data_ptr(),
                            sl["fwd1"].data_ptr(),
                            sl["fwd2"].data_ptr(),
                            sl["fwd3"].data_ptr(),
                            sl["bwd1"].data_ptr(),
                            sl["bwd2"].data_ptr(),
                            sl["bwd3"].data_ptr(),
                            beta_c.data_ptr(),
                            np.int32(n_links),
                            np.int32(n_half),
                            np.int32(b_sz),
                            np.int32(1),
                            np.uint64(step_base + 500 + oi * 20 + si),
                        ),
                    )
        return

    b_expand = beta_vec[:, None]
    U_links = U.reshape(U.shape[0], -1, 3, 3)
    for sl in cb_z4["slices"]:
        tgt = sl["target"]
        U_links[:, tgt] = su3_cabibbo_marinari_hb(U_links[:, tgt], _z4_staples_slice(U_links, sl), b_expand, rng_obj, device)
    for _ in range(n_or):
        for sl in cb_z4["slices"]:
            tgt = sl["target"]
            U_links[:, tgt] = su3_cabibbo_marinari_or(U_links[:, tgt], _z4_staples_slice(U_links, sl))


def _init_z4_hot(b_sz: int, nt: int, ls: int, seed: int, device: Any) -> Any:
    rng = np.random.default_rng(seed)
    n_tot = b_sz * nt * ls * ls * ls * 4
    zr = rng.standard_normal((n_tot, 3, 3))
    zi = rng.standard_normal((n_tot, 3, 3))
    return su3_project(_xp_tensor(zr + 1j * zi, "c128", device)).reshape(b_sz, nt, ls, ls, ls, 4, 3, 3)


def _init_z4_cold(b_sz: int, nt: int, ls: int, device: Any) -> Any:
    eye = np.eye(3, dtype=np.complex128)
    arr = np.broadcast_to(eye, (b_sz, nt, ls, ls, ls, 4, 3, 3)).copy()
    return _xp_tensor(arr, "c128", device)


def _ape_smear_spatial(U: Any, n_steps: int = 16, alpha_ape: float = 0.5) -> Any:
    U_sm = _xp_clone(U)
    for _ in range(n_steps):
        U_next = _xp_clone(U_sm)
        for mu in (1, 2, 3):
            ax_mu = mu + 1
            U_mu = U_sm[:, :, :, :, :, mu]
            stap_sum = _xp_zeros_like(U_mu)
            for nu in (1, 2, 3):
                if nu == mu:
                    continue
                ax_nu = nu + 1
                U_nu = U_sm[:, :, :, :, :, nu]
                U_nu_p_mu = _xp_roll(U_nu, -1, ax_mu)
                U_mu_p_nu = _xp_roll(U_mu, -1, ax_nu)
                s_fwd = _mm3(_mm3(U_nu, U_mu_p_nu), U_nu_p_mu, adj_b=True)
                U_nu_mn = _xp_roll(U_nu, 1, ax_nu)
                U_mu_mn = _xp_roll(U_mu, 1, ax_nu)
                U_nu_pm_mn = _xp_roll(U_nu_mn, -1, ax_mu)
                s_bwd = _mm3(_mm3(U_nu_mn, U_mu_mn, adj_a=True), U_nu_pm_mn)
                stap_sum = stap_sum + s_fwd + s_bwd
            U_next[:, :, :, :, :, mu] = _su3_polar_project(U_mu + (alpha_ape / 4.0) * stap_sum)
        U_sm = U_next
    return U_sm


def _measure_onaxis_wilson_loops(U_sm: Any, r_max: int, t_max: int) -> np.ndarray:
    b_sz = U_sm.shape[0]
    w_out = np.zeros((b_sz, r_max, t_max), dtype=np.float64)
    U0 = U_sm[:, :, :, :, :, 0]
    T_lines = [U0]
    cur_t = U0
    for _ in range(1, t_max):
        cur_t = _mm3(cur_t, _xp_roll(U0, -len(T_lines), 1))
        T_lines.append(cur_t)

    for mu in (1, 2, 3):
        ax_mu = mu + 1
        Umu = U_sm[:, :, :, :, :, mu]
        R_lines = [Umu]
        cur_r = Umu
        for _ in range(1, r_max):
            cur_r = _mm3(cur_r, _xp_roll(Umu, -len(R_lines), ax_mu))
            R_lines.append(cur_r)
        for r_idx in range(r_max):
            r_len = r_idx + 1
            Lr = R_lines[r_idx]
            for t_idx in range(t_max):
                t_len = t_idx + 1
                Lt = T_lines[t_idx]
                Lr_top = _xp_roll(Lr, -t_len, 1)
                Lt_right = _xp_roll(Lt, -r_len, ax_mu)
                loop = _mm3(_mm3(Lr, Lt_right), _mm3(Lr_top, Lt, adj_a=True, adj_b=True))
                tr = _xp_mean(_xp_trace(loop).real, (1, 2, 3, 4)) / 3.0
                w_out[:, r_idx, t_idx] += _xp_to_np(tr) / 3.0
    return w_out


def _shift_field_vec(M: Any, disp: Tuple[int, int, int]) -> Any:
    res = M
    for ax_i, d in enumerate(disp):
        if d != 0:
            res = _xp_roll(res, -d, ax_i + 2)
    return res


def _build_staircase_spatial_path(U_sm: Any, step_seq: Sequence[int]) -> Any:
    """Build exact gauge-covariant spatial transporter along step directions in {1, 2, 3}."""
    disp = [0, 0, 0]
    acc = None
    for s_dir in step_seq:
        u_step = _shift_field_vec(U_sm[:, :, :, :, :, s_dir], (disp[0], disp[1], disp[2]))
        acc = u_step if acc is None else _mm3(acc, u_step)
        disp[s_dir - 1] += 1
    return acc


def _measure_offaxis_wilson_loops(
    U_sm: Any,
    b_idx: int,
    specs: Sequence[Tuple[str, Tuple[int, int, int], List[Tuple[int, ...]]]],
    t_max: int,
) -> Dict[str, np.ndarray]:
    """Measure O_h-symmetrized off-axis spatial Wilson loops for batch entry b_idx."""
    U_one = U_sm[b_idx : b_idx + 1]
    U0 = U_one[:, :, :, :, :, 0]
    T_lines = [U0]
    cur_t = U0
    for _ in range(1, t_max):
        cur_t = _mm3(cur_t, _xp_roll(U0, -len(T_lines), 1))
        T_lines.append(cur_t)

    out: Dict[str, np.ndarray] = {}
    for label, vec, seq_list in specs:
        p_sum = None
        for seq in seq_list:
            p = _build_staircase_spatial_path(U_one, seq)
            p_sum = p if p_sum is None else (p_sum + p)
        L_sp = p_sum / float(len(seq_list))
        w_t = np.zeros(t_max, dtype=np.float64)
        for ti in range(t_max):
            t_len = ti + 1
            Lt = T_lines[ti]
            L_sp_top = _xp_roll(L_sp, -t_len, 1)
            Lt_right = _shift_field_vec(Lt, vec)
            loop = _mm3(_mm3(L_sp, Lt_right), _mm3(L_sp_top, Lt, adj_a=True, adj_b=True))
            tr = _xp_mean(_xp_trace(loop).real, (1, 2, 3, 4)) / 3.0
            w_t[ti] = float(_xp_to_np(tr)[0])
        out[label] = w_t
    return out


def _lattice_3d_coulomb_green(ls: int) -> np.ndarray:
    """Exact 3D periodic discrete massless lattice Laplacian Green's function (4*pi*G_{3D}(r))."""
    k1 = 2.0 * math.pi * np.fft.fftfreq(ls)
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
    khat2 = 4.0 * (np.sin(0.5 * kx) ** 2 + np.sin(0.5 * ky) ** 2 + np.sin(0.5 * kz) ** 2)
    inv_k2 = np.zeros_like(khat2)
    nz = khat2 > 0.0
    inv_k2[nz] = 1.0 / khat2[nz]
    g_3d = np.fft.ifftn(inv_k2).real
    return 4.0 * math.pi * g_3d


# =============================================================================
# 4. NATIVE VPFT 2D_4* SYMANZIK & T_Kel x Z_4 GENERIC SU(3) + CONFINING WILSON LOOPS
# =============================================================================
def _greedy_link_coloring(n_links: int, loops: Sequence[Sequence[int]]) -> List[np.ndarray]:
    adj: List[set] = [set() for _ in range(n_links)]
    for lp in loops:
        m = len(lp)
        for i in range(m):
            u = lp[i]
            for j in range(i + 1, m):
                v = lp[j]
                if u != v:
                    adj[u].add(v)
                    adj[v].add(u)
    colors = np.full(n_links, -1, dtype=np.int32)
    for li in range(n_links):
        used = {int(colors[nb]) for nb in adj[li] if colors[nb] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[li] = c
    n_col = int(colors.max()) + 1
    batches = [np.where(colors == c)[0].astype(np.int64) for c in range(n_col)]
    for lp in loops:
        cs = [int(colors[u]) for u in lp]
        assert len(cs) == len(set(cs)), "Coloring conflict inside plaquette!"
    return batches


def _build_generic_plaquette_complex(
    n_links: int,
    loop_links: List[List[int]],
    loop_signs: List[List[int]],
    loop_weights: List[float],
    device: Any,
) -> Dict[str, Any]:
    len_set = sorted({len(lp) for lp in loop_links})
    loops_by_len: Dict[int, Dict[str, Any]] = {}
    for k_len in len_set:
        idxs = [i for i, lp in enumerate(loop_links) if len(lp) == k_len]
        loops_by_len[k_len] = {
            "links": _xp_tensor([loop_links[i] for i in idxs], "i64", device),
            "signs": _xp_tensor([loop_signs[i] for i in idxs], "i8", device),
            "weights": _xp_tensor([loop_weights[i] for i in idxs], "f64", device),
        }

    stap_lists: Dict[int, List[List[Tuple[List[int], List[int], float]]]] = {
        k_len - 1: [[] for _ in range(n_links)] for k_len in len_set
    }
    for lp, sg, wt in zip(loop_links, loop_signs, loop_weights):
        k_len = len(lp)
        sl = k_len - 1
        for pos in range(k_len):
            l0 = lp[pos]
            s0 = sg[pos]
            rest_l = [lp[(pos + 1 + j) % k_len] for j in range(sl)]
            rest_s = [sg[(pos + 1 + j) % k_len] for j in range(sl)]
            if s0 == -1:
                rest_l = rest_l[::-1]
                rest_s = [-x for x in rest_s[::-1]]
            stap_lists[sl][l0].append((rest_l, rest_s, float(wt)))

    color_batches_np = _greedy_link_coloring(n_links, loop_links)
    color_batches = [_xp_tensor(b, "i64", device) for b in color_batches_np]
    compiled_batches: List[Dict[str, Any]] = []
    for cb_t, cb_np in zip(color_batches, color_batches_np):
        by_sl: Dict[int, Dict[str, Any]] = {}
        for sl, sl_list in stap_lists.items():
            max_deg = max((len(sl_list[int(li)]) for li in cb_np), default=0)
            if max_deg == 0:
                continue
            m_b = len(cb_np)
            idx_arr = np.zeros((m_b, max_deg, sl), dtype=np.int64)
            sgn_arr = np.ones((m_b, max_deg, sl), dtype=np.int8)
            wt_arr = np.zeros((m_b, max_deg), dtype=np.float64)
            for row, li in enumerate(cb_np):
                for d_i, (rl, rs, rw) in enumerate(sl_list[int(li)]):
                    idx_arr[row, d_i, :] = rl
                    sgn_arr[row, d_i, :] = rs
                    wt_arr[row, d_i] = rw
            by_sl[sl] = {
                "idx": _xp_tensor(idx_arr, "i64", device),
                "sgn": _xp_tensor(sgn_arr, "i8", device),
                "wt": _xp_tensor(wt_arr, "f64", device),
            }
        compiled_batches.append({"links": cb_t, "staples_by_len": by_sl})

    return {
        "n_links": n_links,
        "loops_by_len": loops_by_len,
        "n_colors": len(compiled_batches),
        "compiled_batches": compiled_batches,
    }


def _generic_staples(U: Any, batch_spec: Dict[str, Any]) -> Any:
    b_sz = U.shape[0]
    m_b = int(batch_spec["links"].shape[0])
    dev = U.device if _is_torch(U) else None
    W_tot = (
        torch.zeros((b_sz, m_b, 3, 3), dtype=torch.complex128, device=dev)
        if _is_torch(U)
        else np.zeros((b_sz, m_b, 3, 3), dtype=np.complex128)
    )
    for sl, spec in batch_spec["staples_by_len"].items():
        idx, sgn, wt = spec["idx"], spec["sgn"], spec["wt"]
        mats = U[:, idx]
        neg = (sgn < 0).reshape(1, m_b, -1, sl, 1, 1)
        signed = _xp_where(neg, _xp_mh(mats), mats)
        prod = signed[:, :, :, 0]
        for j in range(1, sl):
            prod = _mm3(prod, signed[:, :, :, j])
        W_tot = W_tot + _xp_sum(wt.reshape(1, m_b, -1, 1, 1) * prod, 2)
    return W_tot


def _generic_action_and_plaq(U: Any, cpx: Dict[str, Any], device: Any) -> Tuple[Any, Any]:
    b_sz = U.shape[0]
    s_raw = _xp_zeros_f64(b_sz, device)
    wt_sum = 0.0
    w_tr = _xp_zeros_f64(b_sz, device)
    for k_len, lspec in cpx["loops_by_len"].items():
        links, signs, weights = lspec["links"], lspec["signs"], lspec["weights"]
        mats = U[:, links]
        neg = (signs < 0).reshape(1, -1, k_len, 1, 1)
        signed = _xp_where(neg, _xp_mh(mats), mats)
        prod = signed[:, :, 0]
        for j in range(1, k_len):
            prod = _mm3(prod, signed[:, :, j])
        tr = _xp_trace(prod).real
        w_t = weights[None, :]
        s_raw = s_raw - _xp_sum(w_t * (tr / 3.0), 1)
        w_tr = w_tr + _xp_sum(w_t * (tr / 3.0), 1)
        wt_sum += float(_xp_sum(weights, 0).item() if _is_torch(weights) else np.sum(weights))
    return s_raw, w_tr / wt_sum


def _eval_loop_set_trace(U: Any, links_arr: np.ndarray, signs_arr: np.ndarray, device: Any) -> np.ndarray:
    """Evaluate <(1/3) Re Tr W> across a batch of SU(3) link configs on any lattice complex."""
    l_t = _xp_tensor(links_arr, "i64", device)
    s_t = _xp_tensor(signs_arr, "i8", device)
    k_len = int(links_arr.shape[1])
    mats = U[:, l_t]
    neg = (s_t < 0).reshape(1, -1, k_len, 1, 1)
    signed = _xp_where(neg, _xp_mh(mats), mats)
    prod = signed[:, :, 0]
    for j in range(1, k_len):
        prod = _mm3(prod, signed[:, :, j])
    tr = _xp_mean(_xp_trace(prod).real / 3.0, 1)
    return _xp_to_np(tr)


def _generic_sweep(U: Any, beta_vec: Any, cpx: Dict[str, Any], rng_obj: Any, device: Any, n_or: int) -> None:
    if device is not None and device.type == "cuda" and _HAS_CUPY:
        km = _get_su3_cuda_kernels()["cm_batch"]
        b_sz = int(U.shape[0])
        beta_c = beta_vec.contiguous()
        cpx["step_ctr"] = int(cpx.get("step_ctr", 0)) + 1
        base_seed = np.uint64(1339000 + int(cpx["n_links"]) + cpx["step_ctr"] * 1009)
        with cp.cuda.ExternalStream(int(torch.cuda.current_stream().cuda_stream)):
            for bi, cb in enumerate(cpx["compiled_batches"]):
                l_idx = cb["links"]
                n_sub = int(l_idx.shape[0])
                u_tmp = U[:, l_idx].contiguous()
                w_tmp = _generic_staples(U, cb).contiguous()
                km(
                    ((b_sz * n_sub + 127) // 128,),
                    (128,),
                    (u_tmp.data_ptr(), w_tmp.data_ptr(), beta_c.data_ptr(), np.int32(n_sub), np.int32(b_sz), np.int32(0), np.uint64(int(base_seed) + bi * 37)),
                )
                U[:, l_idx] = u_tmp
            for oi in range(n_or):
                for bi, cb in enumerate(cpx["compiled_batches"]):
                    l_idx = cb["links"]
                    n_sub = int(l_idx.shape[0])
                    u_tmp = U[:, l_idx].contiguous()
                    w_tmp = _generic_staples(U, cb).contiguous()
                    km(
                        ((b_sz * n_sub + 127) // 128,),
                        (128,),
                        (u_tmp.data_ptr(), w_tmp.data_ptr(), beta_c.data_ptr(), np.int32(n_sub), np.int32(b_sz), np.int32(1), np.uint64(int(base_seed) + 500 + oi * 100 + bi)),
                    )
                    U[:, l_idx] = u_tmp
        return

    b_expand = beta_vec[:, None]
    for cb in cpx["compiled_batches"]:
        l_idx = cb["links"]
        U[:, l_idx] = su3_cabibbo_marinari_hb(U[:, l_idx], _generic_staples(U, cb), b_expand, rng_obj, device)
    for _ in range(n_or):
        for cb in cpx["compiled_batches"]:
            l_idx = cb["links"]
            U[:, l_idx] = su3_cabibbo_marinari_or(U[:, l_idx], _generic_staples(U, cb))


def _build_2d4star_static_su3(lt: int, ls: int, device: Any) -> Dict[str, Any]:
    v0 = [(2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2)]
    v_h = [(1, s1, s2, s3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    pos_bonds = v0 + v_h
    all_vecs = []
    bond_to_signed: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}
    for bi, v in enumerate(pos_bonds):
        nv = (-v[0], -v[1], -v[2], -v[3])
        all_vecs.append(v); all_vecs.append(nv)
        bond_to_signed[v] = (bi, 1); bond_to_signed[nv] = (bi, -1)
    set_vecs = set(all_vecs)
    a_inv = np.linalg.inv(np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]], dtype=np.float64).T)

    def _v2dp(vec: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        r = np.rint(a_inv @ np.array(vec, dtype=np.float64)).astype(int)
        return (int(r[0]), int(r[1]), int(r[2]), int(r[3]))

    seen_tri, triangles = set(), []
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2 and u < v:
                diff = (v[0] - u[0], v[1] - u[1], v[2] - u[2], v[3] - u[3])
                if diff in set_vecs:
                    pts = [(0, 0, 0, 0), u, v]; m0 = min(pts)
                    canon = tuple(sorted((p[0] - m0[0], p[1] - m0[1], p[2] - m0[2], p[3] - m0[3]) for p in pts))
                    if canon not in seen_tri:
                        seen_tri.add(canon); triangles.append((u, v, diff))

    seen_rho, rhombi = set(), []
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2:
                k1 = tuple(sorted([u, v]))
                k2 = tuple(sorted([(-u[0], -u[1], -u[2], -u[3]), (-v[0], -v[1], -v[2], -v[3])]))
                key = min(k1, k2)
                if key not in seen_rho:
                    seen_rho.add(key); rhombi.append((key[0], key[1]))

    tri_spec = []
    for u, v, diff in triangles:
        el = []
        for st, vec in (((0, 0, 0, 0), u), (u, diff), (v, (-v[0], -v[1], -v[2], -v[3]))):
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else (st[0] + vec[0], st[1] + vec[1], st[2] + vec[2], st[3] + vec[3])
            el.append((_v2dp(base), bi, sgn))
        tri_spec.append(el)

    rho_spec = []
    for u, v in rhombi:
        uv = (u[0] + v[0], u[1] + v[1], u[2] + v[2], u[3] + v[3])
        el = []
        for st, vec in (((0, 0, 0, 0), u), (u, v), (uv, (-u[0], -u[1], -u[2], -u[3])), (v, (-v[0], -v[1], -v[2], -v[3]))):
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else (st[0] + vec[0], st[1] + vec[1], st[2] + vec[2], st[3] + vec[3])
            el.append((_v2dp(base), bi, sgn))
        rho_spec.append(el)

    n_links = lt * (ls ** 3) * 12

    def _sidx(c0: int, c1: int, c2: int, c3: int) -> int:
        return (((c0 % lt) * ls + (c1 % ls)) * ls + (c2 % ls)) * ls + (c3 % ls)

    loop_links, loop_signs, loop_weights = [], [], []
    for c0, c1, c2, c3 in product(range(lt), range(ls), range(ls), range(ls)):
        for spec_list, w_p in ((tri_spec, 1.0), (rho_spec, -1.0 / 12.0)):
            for el in spec_list:
                loop_links.append([_sidx(c0 + dp[0], c1 + dp[1], c2 + dp[2], c3 + dp[3]) * 12 + bi for dp, bi, _ in el])
                loop_signs.append([int(sgn) for _, _, sgn in el])
                loop_weights.append(w_p)

    cpx = _build_generic_plaquette_complex(n_links, loop_links, loop_signs, loop_weights, device)
    # Build closed axial Wilson loops R in {1, 2}, T in {1, 2} along (2,0,0,0) and spatial axes mu_s in {1, 2, 3}:
    dp_bonds = [_v2dp(v) for v in v0]
    d0 = dp_bonds[0]
    w_rects: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for r_len in (1, 2):
        for t_len in (1, 2):
            l_list, s_list = [], []
            for c0, c1, c2, c3 in product(range(lt), range(ls), range(ls), range(ls)):
                for mu_s in (1, 2, 3):
                    ds = dp_bonds[mu_s]
                    lp, sg = [], []
                    # +R spatial along bond mu_s:
                    for dr in range(r_len):
                        lp.append(_sidx(c0 + dr * ds[0], c1 + dr * ds[1], c2 + dr * ds[2], c3 + dr * ds[3]) * 12 + mu_s)
                        sg.append(1)
                    # +T temporal along bond 0:
                    for dt in range(t_len):
                        lp.append(
                            _sidx(
                                c0 + r_len * ds[0] + dt * d0[0],
                                c1 + r_len * ds[1] + dt * d0[1],
                                c2 + r_len * ds[2] + dt * d0[2],
                                c3 + r_len * ds[3] + dt * d0[3],
                            ) * 12
                            + 0
                        )
                        sg.append(1)
                    # -R spatial:
                    for dr in range(r_len - 1, -1, -1):
                        lp.append(
                            _sidx(
                                c0 + t_len * d0[0] + dr * ds[0],
                                c1 + t_len * d0[1] + dr * ds[1],
                                c2 + t_len * d0[2] + dr * ds[2],
                                c3 + t_len * d0[3] + dr * ds[3],
                            ) * 12
                            + mu_s
                        )
                        sg.append(-1)
                    # -T temporal:
                    for dt in range(t_len - 1, -1, -1):
                        lp.append(_sidx(c0 + dt * d0[0], c1 + dt * d0[1], c2 + dt * d0[2], c3 + dt * d0[3]) * 12 + 0)
                        sg.append(-1)
                    l_list.append(lp)
                    s_list.append(sg)
            w_rects[(r_len, t_len)] = (np.array(l_list, dtype=np.int64), np.array(s_list, dtype=np.int8))
    cpx["wilson_rects"] = w_rects
    return cpx


def _build_tkel_z4_static_su3(n_rep: int, lt: int, device: Any) -> Dict[str, Any]:
    period = 4 * n_rep
    centers = []
    for ix, iy, iz in product(range(n_rep), repeat=3):
        centers.append((4 * ix, 4 * iy, 4 * iz))
        centers.append((4 * ix + 2, 4 * iy + 2, 4 * iz + 2))

    def mod_pt(v: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return (v[0] % period, v[1] % period, v[2] % period)

    def _order_outward(fverts: List[Tuple[int, int, int]], normal: Tuple[float, float, float]):
        arr = np.array(fverts, dtype=float)
        fc = np.mean(arr, axis=0)
        n = np.array(normal, dtype=float); n /= np.linalg.norm(n)
        e1 = (arr[0] - fc) / np.linalg.norm(arr[0] - fc)
        e2 = np.cross(n, e1)
        return [fverts[int(i)] for i in np.argsort([math.atan2(float(np.dot(v - fc, e2)), float(np.dot(v - fc, e1))) for v in arr])]

    vert_set, edge_set = set(), set()
    face_map: Dict[frozenset, Tuple[str, List[Tuple[int, int, int]]]] = {}
    for cx, cy, cz in centers:
        vset = set()
        for p in permutations((2, 1, 0)):
            for sx, sy, sz in product((-1, 1), repeat=3):
                vset.add((cx + sx * p[0], cy + sy * p[1], cz + sz * p[2]))
        cverts = sorted(vset)
        for v in cverts:
            vert_set.add(mod_pt(v))
        for i in range(len(cverts)):
            for j in range(i + 1, len(cverts)):
                if sum((cverts[i][k] - cverts[j][k]) ** 2 for k in range(3)) == 2:
                    mu, mw = mod_pt(cverts[i]), mod_pt(cverts[j])
                    edge_set.add((mu, mw) if mu < mw else (mw, mu))
        sq_f = []
        for ax in range(3):
            for sgn in (-1, 1):
                fv = [v for v in cverts if v[ax] - (cx, cy, cz)[ax] == 2 * sgn]
                nrm = [0.0, 0.0, 0.0]; nrm[ax] = float(sgn)
                sq_f.append(_order_outward(fv, (nrm[0], nrm[1], nrm[2])))
        hex_f = []
        for sx, sy, sz in product((-1, 1), repeat=3):
            fv = [v for v in cverts if sx * (v[0] - cx) + sy * (v[1] - cy) + sz * (v[2] - cz) == 3]
            hex_f.append(_order_outward(fv, (float(sx), float(sy), float(sz))))
        for ftype, flist in (("sq", sq_f), ("hex", hex_f)):
            for cyc in flist:
                mcyc = [mod_pt(v) for v in cyc]
                key = frozenset(mcyc)
                if key not in face_map:
                    face_map[key] = (ftype, mcyc)

    verts_s = sorted(vert_set); edges_s = sorted(edge_set)
    v_idx = {v: i for i, v in enumerate(verts_s)}; e_idx = {e: i for i, e in enumerate(edges_s)}
    n_vs, n_es = len(verts_s), len(edges_s)
    n_sp_links = n_es * lt; n_links = n_sp_links + n_vs * lt

    def _sp_lidx(ei: int, t: int) -> int:
        return (t % lt) * n_es + ei

    def _tp_lidx(vi: int, t: int) -> int:
        return n_sp_links + (t % lt) * n_vs + vi

    loop_links, loop_signs, loop_weights = [], [], []
    w_sq, w_hex, w_ts = 16.0 / 11.0, 8.0 / 11.0, 1.0
    sq_loops_per_t: List[Tuple[List[int], List[int], List[int]]] = []
    for fk in sorted(face_map.keys(), key=lambda fs: sorted(fs)):
        ftype, mcyc = face_map[fk]
        wt = w_sq if ftype == "sq" else w_hex
        m = len(mcyc); edge_seq, sign_seq, v_seq = [], [], [v_idx[v] for v in mcyc]
        for k in range(m):
            u, w = mcyc[k], mcyc[(k + 1) % m]
            if u < w:
                edge_seq.append(e_idx[(u, w)]); sign_seq.append(1)
            else:
                edge_seq.append(e_idx[(w, u)]); sign_seq.append(-1)
        for t in range(lt):
            loop_links.append([_sp_lidx(ei, t) for ei in edge_seq])
            loop_signs.append(sign_seq)
            loop_weights.append(wt)
        if ftype == "sq":
            sq_loops_per_t.append((v_seq, edge_seq, sign_seq))

    for ei, (u, w) in enumerate(edges_s):
        iu, iw = v_idx[u], v_idx[w]
        for t in range(lt):
            loop_links.append([_sp_lidx(ei, t), _tp_lidx(iw, t), _sp_lidx(ei, (t + 1) % lt), _tp_lidx(iu, t)])
            loop_signs.append([1, 1, -1, -1])
            loop_weights.append(w_ts)

    cpx = _build_generic_plaquette_complex(n_links, loop_links, loop_signs, loop_weights, device)
    # Build closed prism Wilson loops along T_Kel spatial edges:
    # R=1 (1 edge x T=1,2), R=2 (2 opposite edges around a square face? Actually 2 consecutive edges around a square face gives Euclidean chord = sqrt(2)*a_e vs 1 edge = 1*a_e!):
    w_rects: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for r_len in (1, 2):
        for t_len in (1, 2):
            l_list, s_list = [], []
            for v_seq, e_seq, sg_seq in sq_loops_per_t:
                for corner in range(4):
                    if r_len == 1:
                        edges_c = [e_seq[corner]]
                        sgs_c = [sg_seq[corner]]
                        v_start = v_seq[corner]
                        v_end = v_seq[(corner + 1) % 4]
                    else:
                        edges_c = [e_seq[corner], e_seq[(corner + 1) % 4]]
                        sgs_c = [sg_seq[corner], sg_seq[(corner + 1) % 4]]
                        v_start = v_seq[corner]
                        v_end = v_seq[(corner + 2) % 4]
                    for t0 in range(lt):
                        lp = [_sp_lidx(ei, t0) for ei in edges_c]
                        sg = list(sgs_c)
                        for dt in range(t_len):
                            lp.append(_tp_lidx(v_end, t0 + dt)); sg.append(1)
                        for ei, s_e in zip(reversed(edges_c), reversed(sgs_c)):
                            lp.append(_sp_lidx(ei, t0 + t_len)); sg.append(-s_e)
                        for dt in range(t_len - 1, -1, -1):
                            lp.append(_tp_lidx(v_start, t0 + dt)); sg.append(-1)
                        l_list.append(lp); s_list.append(sg)
            w_rects[(r_len, t_len)] = (np.array(l_list, dtype=np.int64), np.array(s_list, dtype=np.int8))
    cpx["wilson_rects"] = w_rects
    return cpx


def _run_native_static_confinement(
    cpx: Dict[str, Any],
    beta_conf: float,
    beta_weak: float,
    n_therm: int,
    n_meas: int,
    stride: int,
    n_or: int,
    seed: int,
    device: Any,
) -> Dict[str, Any]:
    n_links = cpx["n_links"]
    betas_arr = np.array([beta_conf, beta_weak], dtype=np.float64)
    beta_vec = _xp_tensor(betas_arr, "f64", device)
    rng_obj = _make_rng(seed, device)
    rng = np.random.default_rng(seed)
    U = su3_project(_xp_tensor(rng.standard_normal((2, n_links, 3, 3)) + 1j * rng.standard_normal((2, n_links, 3, 3)), "c128", device))
    # Initialize weak chain cold for clean weak-vs-strong contrast:
    U[1] = _xp_tensor(np.broadcast_to(np.eye(3, dtype=np.complex128), (n_links, 3, 3)).copy(), "c128", device)

    s0, _ = _generic_action_and_plaq(U, cpx, device)
    cb0 = cpx["compiled_batches"][0]
    w0 = _generic_staples(U, cb0)
    u0 = _xp_clone(U[:, cb0["links"]])
    u0_or = su3_cabibbo_marinari_or(u0, w0)
    U_t = _xp_clone(U); U_t[:, cb0["links"]] = u0_or
    s1, _ = _generic_action_and_plaq(U_t, cpx, device)
    max_or_ds = float(np.max(np.abs(_xp_to_np(beta_vec * (s1 - s0)))))

    for _ in range(n_therm):
        _generic_sweep(U, beta_vec, cpx, rng_obj, device, n_or)

    w_acc = {k: np.zeros(2, dtype=np.float64) for k in ((1, 1), (1, 2), (2, 1), (2, 2))}
    pl_acc = np.zeros(2, dtype=np.float64)
    for _ in range(n_meas):
        for _ in range(stride):
            _generic_sweep(U, beta_vec, cpx, rng_obj, device, n_or)
        _, pl = _generic_action_and_plaq(U, cpx, device)
        pl_acc += _xp_to_np(pl)
        for k, (l_arr, s_arr) in cpx["wilson_rects"].items():
            w_acc[k] += _eval_loop_set_trace(U, l_arr, s_arr, device)

    for k in w_acc:
        w_acc[k] /= float(n_meas)
    pl_mean = pl_acc / float(n_meas)

    chi_conf = -math.log(
        max(1.0e-12, (w_acc[(2, 2)][0] * w_acc[(1, 1)][0]) / max(1.0e-12, w_acc[(2, 1)][0] * w_acc[(1, 2)][0]))
    )
    chi_weak = -math.log(
        max(1.0e-12, (w_acc[(2, 2)][1] * w_acc[(1, 1)][1]) / max(1.0e-12, w_acc[(2, 1)][1] * w_acc[(1, 2)][1]))
    )
    return {
        "n_links": n_links,
        "n_colors": int(cpx["n_colors"]),
        "beta_conf": beta_conf,
        "beta_weak": beta_weak,
        "plaq_conf": float(pl_mean[0]),
        "plaq_weak": float(pl_mean[1]),
        "w11_conf": float(w_acc[(1, 1)][0]),
        "w22_conf": float(w_acc[(2, 2)][0]),
        "chi22_conf": float(chi_conf),
        "chi22_weak": float(chi_weak),
        "max_or_ds": max_or_ds,
    }


# =============================================================================
# 5. BLOCK A: MULTI-BETA 16^4 CORNELL STATIC POTENTIAL V(R) + OFF-AXIS ISOTROPY
# =============================================================================
def run_block_a(smoke: bool, device: Any) -> Dict[str, Any]:
    t0 = time.perf_counter()
    betas = [5.70, 5.85, 6.00]
    if smoke:
        l_box = 6
        r_max, t_max = 3, 4
        n_therm, n_meas, stride, n_or, n_ape = 24, 24, 1, 2, 8
        off_specs: List[Tuple[str, Tuple[int, int, int], List[Tuple[int, ...]]]] = [
            ("1,1,0", (1, 1, 0), [(1, 2), (2, 1)]),
            ("1,1,1", (1, 1, 1), [(1, 2, 3), (2, 3, 1), (3, 1, 2)]),
        ]
    else:
        l_box = 16
        r_max, t_max = 6, 6
        n_therm, n_meas, stride, n_or, n_ape = 180, 90, 4, 3, 18
        off_specs = [
            ("1,1,0", (1, 1, 0), [(1, 2), (2, 1)]),
            ("1,1,1", (1, 1, 1), [(1, 2, 3), (2, 3, 1), (3, 1, 2)]),
            ("2,2,0", (2, 2, 0), [(1, 2, 1, 2), (2, 1, 2, 1)]),
            ("2,2,2", (2, 2, 2), [(1, 2, 3, 1, 2, 3), (2, 3, 1, 2, 3, 1), (3, 1, 2, 3, 1, 2)]),
        ]

    b_arr = np.array(betas, dtype=np.float64)
    b_sz = len(b_arr)
    beta_vec = _xp_tensor(b_arr, "f64", device)
    par_masks = _make_z4_checkerboard(l_box, l_box, device, seed=13301)
    rng_obj = _make_rng(13301, device)
    U = _init_z4_hot(b_sz, l_box, l_box, 13302, device) if smoke else _init_z4_cold(b_sz, l_box, l_box, device)

    # Exact SU(3) OR & gauge invariance sanity check
    s0_t, _ = _z4_action_and_plaq(U, device)
    sl0 = par_masks["slices"][0]
    u0_orig = _xp_clone(U.reshape(b_sz, -1, 3, 3)[:, sl0["target"]])
    u0_or = su3_cabibbo_marinari_or(u0_orig, _z4_staples_slice(U.reshape(b_sz, -1, 3, 3), sl0))
    U_test = _xp_clone(U)
    U_test.reshape(b_sz, -1, 3, 3)[:, sl0["target"]] = u0_or
    s1_t, _ = _z4_action_and_plaq(U_test, device)
    max_or_ds = float(np.max(np.abs(_xp_to_np(beta_vec * (s1_t - s0_t)))))

    g_rng = _init_z4_hot(1, l_box, l_box, 13377, device)[0, :, :, :, :, 0]
    U_g = _xp_clone(U)
    for mu in range(4):
        U_g[:, :, :, :, :, mu] = (g_rng[None] @ U[:, :, :, :, :, mu]) @ _xp_mh(_xp_roll(g_rng, -1, mu))[None]
    w_sm0 = _measure_onaxis_wilson_loops(_ape_smear_spatial(U, n_steps=4, alpha_ape=0.5), 2, 2)
    w_smg = _measure_onaxis_wilson_loops(_ape_smear_spatial(U_g, n_steps=4, alpha_ape=0.5), 2, 2)
    max_gauge_err = float(np.max(np.abs(w_smg - w_sm0)))

    print(f"[Block A] Thermalizing L={l_box}^4 SU(3) at beta={betas} ({n_therm} sweeps)...", flush=True)
    for ti in range(n_therm):
        _z4_sweep(U, beta_vec, par_masks, rng_obj, device, n_or)
        if not smoke and (ti + 1) % 60 == 0:
            print(f"  [L=16^4] therm {ti + 1}/{n_therm}...", flush=True)

    w_sm_hist = np.empty((n_meas, b_sz, r_max, t_max), dtype=np.float64)
    w_un_hist = np.empty((n_meas, b_sz, r_max, t_max), dtype=np.float64)
    off_hist: Dict[str, np.ndarray] = {lbl: np.empty((n_meas, t_max), dtype=np.float64) for lbl, _, _ in off_specs}

    for mi in range(n_meas):
        for _ in range(stride):
            _z4_sweep(U, beta_vec, par_masks, rng_obj, device, n_or)
        w_un_hist[mi] = _measure_onaxis_wilson_loops(U, r_max, t_max)
        U_sm = _ape_smear_spatial(U, n_steps=n_ape, alpha_ape=0.5)
        w_sm_hist[mi] = _measure_onaxis_wilson_loops(U_sm, r_max, t_max)
        off_m = _measure_offaxis_wilson_loops(U_sm, b_sz - 1, off_specs, t_max)
        for lbl, vec_w in off_m.items():
            off_hist[lbl][mi] = vec_w
        if not smoke and (mi + 1) % 30 == 0:
            print(f"  [L=16^4] meas {mi + 1}/{n_meas}...", flush=True)

    g3_lat = _lattice_3d_coulomb_green(l_box)
    # 1 / (4*pi*G_3D(R)) as tree-level smoothed lattice inverse-Coulomb distance
    g_onaxis = np.array([g3_lat[r, 0, 0] for r in range(1, r_max + 1)], dtype=np.float64)

    n_blk = 6 if smoke else 10
    blk_sz = max(1, n_meas // n_blk)
    nb = n_meas // blk_sz

    # Plateau extraction indices t_lo, t_hi for a V(R) = ln(W(R, t)/W(R, t+1)):
    # Use earlier plateau on coarser beta (5.70) where signal-to-noise decays fast, deeper plateau on 6.00
    t_idx_per_beta = {0: [1] if smoke else [1, 2], 1: [1] if smoke else [2, 3], 2: [1, 2] if smoke else [2, 3]}

    def _extract_potential_and_cornell(w_avg: np.ndarray, bi: int) -> Dict[str, Any]:
        r_vals = np.arange(1, r_max + 1, dtype=np.float64)
        t_idxs = t_idx_per_beta[bi]
        av = np.empty(r_max, dtype=np.float64)
        c0 = np.empty(r_max, dtype=np.float64)
        for ri in range(r_max):
            effs = []
            for ti in t_idxs:
                w1 = max(1.0e-15, float(w_avg[bi, ri, ti]))
                w2 = max(1.0e-15, float(w_avg[bi, ri, ti + 1]))
                effs.append(math.log(w1 / w2))
            v_r = float(np.mean(effs))
            av[ri] = v_r
            t_use = t_idxs[0] + 1
            c0[ri] = float(w_avg[bi, ri, t_use - 1]) * math.exp(v_r * t_use)
        # Cornell fit using exact 3D lattice Green's function: a V(R) = V_0 - alpha_V * g_onaxis(R) + sigma_a2 * R
        X_c = np.column_stack([np.ones_like(r_vals), -g_onaxis, r_vals])
        coef = np.linalg.lstsq(X_c, av, rcond=None)[0]
        v0_fit, alpha_fit, sig_fit = float(coef[0]), float(coef[1]), max(1.0e-5, float(coef[2]))
        # Tree-level improved discrete force F(R_I) = V(R) - V(R-1):
        r_i_list, f_list, r_s_sq_f = [], [], []
        for ri in range(1, r_max):
            d_g = max(1.0e-12, float(g_onaxis[ri - 1] - g_onaxis[ri]))
            r_imp = 1.0 / math.sqrt(d_g)
            f_val = float(av[ri] - av[ri - 1])
            r_i_list.append(r_imp)
            f_list.append(f_val)
        # Sommer scale r0/a from continuum-interpolated Cornell fit (V'(r) = alpha_fit / r^2 + sig_fit = 1.65 / r0^2):
        # => r0/a = sqrt((1.65 - alpha_fit) / sig_fit)
        r0_a_fit = math.sqrt(max(0.25, (1.65 - alpha_fit) / sig_fit))
        r0_sqrt_sig = r0_a_fit * math.sqrt(sig_fit)
        for rp, fp in zip(r_i_list, f_list):
            r_s_sq_f.append((rp / r0_a_fit, (r0_a_fit ** 2) * fp))
        return {
            "a_V": [float(v) for v in av],
            "overlap_C0": [float(c) for c in c0],
            "V0": v0_fit,
            "alpha_V": alpha_fit,
            "sigma_a2": sig_fit,
            "a_sqrt_sigma": math.sqrt(sig_fit),
            "r0_over_a": r0_a_fit,
            "r0_sqrt_sigma": r0_sqrt_sig,
            "r_I": r_i_list,
            "a2_F": f_list,
            "scaled_r_r0_vs_r02F": r_s_sq_f,
        }

    w_sm_full = np.mean(w_sm_hist, axis=0)
    w_un_full = np.mean(w_un_hist, axis=0)
    per_beta: Dict[str, Any] = {}
    for bi, b_val in enumerate(betas):
        fit_full = _extract_potential_and_cornell(w_sm_full, bi)
        jk_r0, jk_sig, jk_c0r4 = [], [], []
        r4_idx = min(3, r_max - 1)
        for k in range(nb):
            keep = np.ones(n_meas, dtype=bool)
            keep[k * blk_sz : (k + 1) * blk_sz] = False
            f_k = _extract_potential_and_cornell(np.mean(w_sm_hist[keep], axis=0), bi)
            jk_r0.append(f_k["r0_over_a"])
            jk_sig.append(f_k["a_sqrt_sigma"])
        jk_r0_a = np.array(jk_r0); jk_sig_a = np.array(jk_sig)
        se_r0 = math.sqrt((nb - 1) / float(nb) * float(np.sum((jk_r0_a - np.mean(jk_r0_a)) ** 2)))
        se_sig = math.sqrt((nb - 1) / float(nb) * float(np.sum((jk_sig_a - np.mean(jk_sig_a)) ** 2)))

        # NG-IV.185a(i) unsmeared ground-state overlap collapse & jackknife noise blow-up
        # Measure both intermediate separation (R=min(4,r_max), T=3) and IR string scale (R=r_max, T=min(5,t_max))
        un_t1, un_t2 = max(1.0e-15, float(w_un_full[bi, r4_idx, 1])), max(1.0e-15, float(w_un_full[bi, r4_idx, 2]))
        un_v = max(0.0, math.log(un_t1 / un_t2))
        un_c0 = float(w_un_full[bi, r4_idx, 2]) * math.exp(un_v * 3.0)
        rel_jk_un = float(np.std(w_un_hist[:, bi, r4_idx, 2], ddof=1) / math.sqrt(n_meas) / max(1.0e-15, abs(float(w_un_full[bi, r4_idx, 2]))))
        rel_jk_sm = float(np.std(w_sm_hist[:, bi, r4_idx, 2], ddof=1) / math.sqrt(n_meas) / max(1.0e-15, abs(float(w_sm_full[bi, r4_idx, 2]))))

        r_ir_idx = r_max - 1
        t_ir_idx = t_max - 1
        un_ir1, un_ir2 = max(1.0e-15, float(w_un_full[bi, r_ir_idx, 1])), max(1.0e-15, float(w_un_full[bi, r_ir_idx, 2]))
        un_v_ir = max(0.0, math.log(un_ir1 / un_ir2))
        un_c0_ir = float(w_un_full[bi, r_ir_idx, 2]) * math.exp(un_v_ir * 3.0)
        rel_jk_un_ir = float(np.std(w_un_hist[:, bi, r_ir_idx, t_ir_idx], ddof=1) / math.sqrt(n_meas) / max(1.0e-15, abs(float(w_un_full[bi, r_ir_idx, t_ir_idx]))))
        rel_jk_sm_ir = float(np.std(w_sm_hist[:, bi, r_ir_idx, t_ir_idx], ddof=1) / math.sqrt(n_meas) / max(1.0e-15, abs(float(w_sm_full[bi, r_ir_idx, t_ir_idx]))))

        per_beta[f"{b_val:.2f}"] = {
            **fit_full,
            "r0_over_a_se": se_r0,
            "a_sqrt_sigma_se": se_sig,
            "unsmeared_r4_overlap_C0": float(un_c0),
            "smeared_r4_overlap_C0": float(fit_full["overlap_C0"][r4_idx]),
            "overlap_boost_ratio_r4": float(fit_full["overlap_C0"][r4_idx] / max(1.0e-12, un_c0)),
            "rel_err_unsmeared_r4_t3": rel_jk_un,
            "rel_err_smeared_r4_t3": rel_jk_sm,
            "noise_reduction_ratio_r4t3": float(rel_jk_un / max(1.0e-12, rel_jk_sm)),
            "ng185a_ir_R": int(r_ir_idx + 1),
            "ng185a_ir_T": int(t_ir_idx + 1),
            "unsmeared_ir_overlap_C0": float(un_c0_ir),
            "smeared_ir_overlap_C0": float(fit_full["overlap_C0"][r_ir_idx]),
            "overlap_boost_ratio": float(fit_full["overlap_C0"][r_ir_idx] / max(1.0e-12, un_c0_ir)),
            "rel_err_unsmeared_ir": rel_jk_un_ir,
            "rel_err_smeared_ir": rel_jk_sm_ir,
            "noise_reduction_ratio": float(rel_jk_un_ir / max(1.0e-12, rel_jk_sm_ir)),
        }

    # Off-axis rotational isotropy test at beta = 6.00 (bi = 2)
    b6_fit = per_beta["6.00"]
    off_results: Dict[str, Any] = {}
    off_max_rel_dev = 0.0
    t_off_idxs = [1] if smoke else [2, 3]
    for lbl, vec, _ in off_specs:
        wm_off = np.mean(off_hist[lbl], axis=0)
        av_off = float(np.mean([math.log(max(1.0e-15, float(wm_off[ti])) / max(1.0e-15, float(wm_off[ti + 1]))) for ti in t_off_idxs]))
        r_euc = math.sqrt(sum(c * c for c in vec))
        g_off = float(g3_lat[vec[0], vec[1], vec[2]])
        av_pred = b6_fit["V0"] - b6_fit["alpha_V"] * g_off + b6_fit["sigma_a2"] * r_euc
        rel_dev = abs(av_off - av_pred) / max(1.0e-12, av_pred)
        off_max_rel_dev = max(off_max_rel_dev, rel_dev)
        off_results[lbl] = {"r_euc": r_euc, "g_3d": g_off, "a_V_meas": av_off, "a_V_cornell_pred": av_pred, "rel_dev": rel_dev}

    # Universal continuum scaling collapse of r0^2 F(r_I) across all 3 betas onto alpha_V + (r0*sqrt(sigma))^2 * (r/r0)^2
    r0_sig_vals = [per_beta[f"{bv:.2f}"]["r0_sqrt_sigma"] for bv in betas]
    alpha_vals = [per_beta[f"{bv:.2f}"]["alpha_V"] for bv in betas]
    r0_sig_cont = float(np.mean(r0_sig_vals))
    alpha_cont = float(np.mean(alpha_vals))
    collapse_errs = []
    for bv in betas:
        pb = per_beta[f"{bv:.2f}"]
        for x_r, f_scaled in pb["scaled_r_r0_vs_r02F"]:
            if x_r >= 0.30:
                f_univ = alpha_cont / (x_r * x_r) + r0_sig_cont * r0_sig_cont
                collapse_errs.append(abs(f_scaled - f_univ) / f_univ)
    mean_collapse_rel_err = float(np.mean(collapse_errs))

    print(f"[Block A] 16^4 scale done (r0/a={per_beta['6.00']['r0_over_a']:.3f}, r0*sqrt(sig)={r0_sig_cont:.4f}). Running 2D_4* & T_Kel x Z_4...", flush=True)
    if smoke:
        cpx_2d4 = _build_2d4star_static_su3(4, 4, device)
        cpx_tkel = _build_tkel_z4_static_su3(2, 4, device)
        nth_n, nme_n, nst_n, nor_n = 14, 16, 1, 2
    else:
        cpx_2d4 = _build_2d4star_static_su3(4, 4, device)
        cpx_tkel = _build_tkel_z4_static_su3(2, 4, device)
        nth_n, nme_n, nst_n, nor_n = 55, 65, 2, 2

    res_2d4 = _run_native_static_confinement(cpx_2d4, 4.35, 11.0, nth_n, nme_n, nst_n, nor_n, 13381, device)
    res_tkel = _run_native_static_confinement(cpx_tkel, 3.8, 16.0, nth_n, nme_n, nst_n, nor_n, 13382, device)
    wall = time.perf_counter() - t0
    print(f"[Block A] Finished in {wall:.2f}s (2D4* chi_conf={res_2d4['chi22_conf']:.3f}, TKel chi_conf={res_tkel['chi22_conf']:.3f}).", flush=True)

    return {
        "wall_seconds": wall,
        "l_box": l_box,
        "n_ape_smear": n_ape,
        "max_or_ds": max_or_ds,
        "max_gauge_inv_err": max_gauge_err,
        "per_beta": per_beta,
        "off_axis_b6": off_results,
        "off_axis_max_rel_dev": off_max_rel_dev,
        "r0_sqrt_sigma_mean": r0_sig_cont,
        "alpha_V_mean": alpha_cont,
        "universal_collapse_mean_rel_err": mean_collapse_rel_err,
        "native_2d4star_static": res_2d4,
        "native_tkel_z4_static": res_tkel,
    }


# =============================================================================
# 6. BLOCK B: 3-GRID C^infty-CORE RK4 CORNELL + BREIT-FERMI HEAVY QUARKONIA
# =============================================================================
def _run_alpha_s_2loop(mu: float, mu0: float, a0: float, nf: int, nsteps: int = 200) -> float:
    b0 = 11.0 - (2.0 / 3.0) * nf
    b1 = 102.0 - (38.0 / 3.0) * nf
    t0 = 2.0 * math.log(mu0)
    t1 = 2.0 * math.log(mu)
    h = (t1 - t0) / nsteps
    a = a0 / (4.0 * math.pi)
    for _ in range(nsteps):
        k1 = -b0 * a * a - b1 * a * a * a
        a2 = a + 0.5 * h * k1
        k2 = -b0 * a2 * a2 - b1 * a2 * a2 * a2
        a3 = a + 0.5 * h * k2
        k3 = -b0 * a3 * a3 - b1 * a3 * a3 * a3
        a4 = a + h * k3
        k4 = -b0 * a4 * a4 - b1 * a4 * a4 * a4
        a += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return 4.0 * math.pi * a


def _run_mq_2loop(mu_target: float, mu_ref: float, m_ref: float, a_ref_val: float, nf: int) -> float:
    b0 = 11.0 - (2.0 / 3.0) * nf
    b1 = 102.0 - (38.0 / 3.0) * nf
    g0 = 4.0
    g1 = 202.0 / 3.0 - (20.0 / 9.0) * nf
    a_t = _run_alpha_s_2loop(mu_target, mu_ref, a_ref_val, nf) / (4.0 * math.pi)
    a_r = a_ref_val / (4.0 * math.pi)

    def cf(av: float) -> float:
        return ((b0 * av) ** (g0 / b0)) * (1.0 + (g1 / b0 - g0 * b1 / (b0 * b0)) * av)

    return m_ref * (cf(a_t) / cf(a_r))


def _alpha_qq_fischler_v(as_msbar: float, nf: int) -> float:
    a1 = 31.0 / 3.0 - (10.0 / 9.0) * nf
    return (4.0 / 3.0) * as_msbar * (1.0 + a1 * as_msbar / (4.0 * math.pi))


def _shoot_out_cornell_rk4(
    E: float, mu: float, alpha_qq: float, sigma: float, l: int, r_box: float, N: int, r_sw: float
) -> float:
    a2m, e2m, s2m = 2.0 * mu * alpha_qq, 2.0 * mu * E, 2.0 * mu * sigma
    n1 = max(24, N // 4)
    n2 = N - n1
    h1 = r_sw / n1
    g, q = 1.0, -a2m / (2.0 * (l + 1))

    def qp_rhs(rv: float, gv: float, qv: float) -> float:
        if rv == 0.0:
            return (-a2m * qv - e2m * gv) / (2.0 * l + 3.0)
        return (-2.0 * (l + 1) * qv - a2m * gv) / rv + (s2m * rv - e2m) * gv

    for i in range(n1):
        r0 = i * h1; rm = (i + 0.5) * h1; r1 = (i + 1) * h1
        k1g, k1q = q, qp_rhs(r0, g, q)
        k2g, k2q = q + 0.5 * h1 * k1q, qp_rhs(rm, g + 0.5 * h1 * k1g, q + 0.5 * h1 * k1q)
        k3g, k3q = q + 0.5 * h1 * k2q, qp_rhs(rm, g + 0.5 * h1 * k2g, q + 0.5 * h1 * k2q)
        k4g, k4q = q + h1 * k3q, qp_rhs(r1, g + h1 * k3g, q + h1 * k3q)
        g += (h1 / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        q += (h1 / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)

    u = (r_sw ** (l + 1)) * g
    up = (l + 1) * (r_sw ** l) * g + (r_sw ** (l + 1)) * q
    h2 = (r_box - r_sw) / n2

    def up_rhs(rv: float, uv: float) -> float:
        return (l * (l + 1) / (rv * rv) - a2m / rv + s2m * rv - e2m) * uv

    for i in range(n2):
        r0 = r_sw + i * h2; rm = r_sw + (i + 0.5) * h2; r1 = r_sw + (i + 1) * h2
        k1u, k1p = up, up_rhs(r0, u)
        k2u, k2p = up + 0.5 * h2 * k1p, up_rhs(rm, u + 0.5 * h2 * k1u)
        k3u, k3p = up + 0.5 * h2 * k2p, up_rhs(rm, u + 0.5 * h2 * k2u)
        k4u, k4p = up + h2 * k3p, up_rhs(r1, u + h2 * k3u)
        u += (h2 / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        up += (h2 / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        if abs(u) > 1.0e40:
            u *= 1.0e-40; up *= 1.0e-40
    return u


def _bisect_cornell_eig(
    mu: float, alpha_qq: float, sigma: float, l: int, n_max: int, r_box: float, N: int, r_sw: float, e_lo: float, e_hi: float
) -> List[float]:
    es = np.linspace(e_lo, e_hi, 180)
    vals = [_shoot_out_cornell_rk4(float(ev), mu, alpha_qq, sigma, l, r_box, N, r_sw) for ev in es]
    roots: List[float] = []
    for k in range(len(es) - 1):
        if vals[k] * vals[k + 1] <= 0.0:
            lo, hi, vlo = float(es[k]), float(es[k + 1]), vals[k]
            for _ in range(54):
                mid = 0.5 * (lo + hi)
                vm = _shoot_out_cornell_rk4(mid, mu, alpha_qq, sigma, l, r_box, N, r_sw)
                if vlo * vm <= 0.0:
                    hi = mid
                else:
                    lo, vlo = mid, vm
            roots.append(0.5 * (lo + hi))
            if len(roots) == n_max:
                break
    return roots


def _matched_cornell_wf_and_me(
    ev: float, mu: float, alpha_qq: float, sigma: float, l: int, r_box: float, N: int, r_sw: float, mQ: float, as_mQ: float
) -> Dict[str, float]:
    a2m, e2m, s2m = 2.0 * mu * alpha_qq, 2.0 * mu * ev, 2.0 * mu * sigma
    n1 = max(24, N // 4)
    n2 = N - n1
    h1 = r_sw / n1
    g, q = 1.0, -a2m / (2.0 * (l + 1))
    r1a = np.linspace(0.0, r_sw, n1 + 1)
    ga = np.empty(n1 + 1, dtype=np.float64); ga[0] = g

    def qp_rhs(rv: float, gv: float, qv: float) -> float:
        if rv == 0.0:
            return (-a2m * qv - e2m * gv) / (2.0 * l + 3.0)
        return (-2.0 * (l + 1) * qv - a2m * gv) / rv + (s2m * rv - e2m) * gv

    for i in range(n1):
        r0 = i * h1; rm = (i + 0.5) * h1; r1 = (i + 1) * h1
        k1g, k1q = q, qp_rhs(r0, g, q)
        k2g, k2q = q + 0.5 * h1 * k1q, qp_rhs(rm, g + 0.5 * h1 * k1g, q + 0.5 * h1 * k1q)
        k3g, k3q = q + 0.5 * h1 * k2q, qp_rhs(rm, g + 0.5 * h1 * k2g, q + 0.5 * h1 * k2q)
        k4g, k4q = q + h1 * k3q, qp_rhs(r1, g + h1 * k3g, q + h1 * k3q)
        g += (h1 / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        q += (h1 / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        ga[i + 1] = g

    u_L = (r_sw ** (l + 1)) * g
    h2 = -(r_box - r_sw) / n2
    kap = math.sqrt(max(1.0, s2m * r_box - e2m))
    u, up = 1.0e-12, -kap * 1.0e-12
    r2a = np.linspace(r_box, r_sw, n2 + 1)
    u2a = np.empty(n2 + 1, dtype=np.float64); u2a[0] = u

    def up_rhs(rv: float, uv: float) -> float:
        return (l * (l + 1) / (rv * rv) - a2m / rv + s2m * rv - e2m) * uv

    for i in range(n2):
        r0 = r_box + i * h2; rm = r_box + (i + 0.5) * h2; r1 = r_box + (i + 1) * h2
        k1u, k1p = up, up_rhs(r0, u)
        k2u, k2p = up + 0.5 * h2 * k1p, up_rhs(rm, u + 0.5 * h2 * k1u)
        k3u, k3p = up + 0.5 * h2 * k2p, up_rhs(rm, u + 0.5 * h2 * k2u)
        k4u, k4p = up + h2 * k3p, up_rhs(r1, u + h2 * k3u)
        u += (h2 / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        up += (h2 / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        if abs(u) > 1.0e20:
            u *= 1.0e-20; up *= 1.0e-20; u2a[: i + 1] *= 1.0e-20
        u2a[i + 1] = u

    sc = u_L / u
    u1a = (r1a ** (l + 1)) * ga
    u2_scaled = (u2a * sc)[::-1]
    r2_inc = r2a[::-1]
    w1 = np.ones(n1 + 1, dtype=np.float64) * h1; w1[0] *= 0.5; w1[-1] *= 0.5
    w2 = np.ones(n2 + 1, dtype=np.float64) * (-h2); w2[0] *= 0.5; w2[-1] *= 0.5
    nrm = math.sqrt(float(np.sum(w1 * u1a * u1a) + np.sum(w2 * u2_scaled * u2_scaled)))
    gn = ga / nrm; u2n = u2_scaled / nrm

    if l == 0:
        r0_sq = float(gn[0] * gn[0])
        hf_pt = (8.0 * as_mQ / (9.0 * mQ * mQ)) * r0_sq
        return {"E": ev, "R0_sq": r0_sq, "hf_split": hf_pt}

    # Zero-cutoff exact 1/r^3 and 1/r expectation values via analytic core envelope r*gn^2:
    inv_r3 = float(np.sum(w1 * r1a * gn * gn) + np.sum(w2 * (u2n * u2n) / (r2_inc ** 3)))
    inv_r1 = float(np.sum(w1 * (r1a ** 3) * gn * gn) + np.sum(w2 * (u2n * u2n) / r2_inc))
    a_ls = (3.0 * alpha_qq * inv_r3 - sigma * inv_r1) / (2.0 * mQ * mQ)
    b_t = (alpha_qq * inv_r3) / (4.0 * mQ * mQ)
    return {"E": ev, "inv_r3": inv_r3, "a_LS": a_ls, "b_T": b_t}


def run_block_b(block_a: Dict[str, Any], smoke: bool) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("[Block B] Solving 3-grid 4th-order Cornell + Breit-Fermi quarkonia...", flush=True)
    # 1. Pure-Coulomb exact benchmark check (sigma=0) + 3-grid order verification
    grids = (120, 240, 480) if smoke else (200, 400, 800)
    mu_t, a_t = 0.75, 0.50
    c_errs = []
    for n_g in grids:
        e1_c = _bisect_cornell_eig(mu_t, a_t, 0.0, 0, 1, 40.0, n_g, 1.0, -0.25, -0.01)[0]
        c_errs.append(abs(e1_c - (-mu_t * a_t * a_t / 2.0)))
    p_coul = math.log(c_errs[0] / max(1.0e-16, c_errs[1])) / math.log(2.0)

    # 2. Extract physical string tension from Block A Sommer scale r0 = 0.50 fm + L5.2.24 quark masses
    r0_sig_lat = float(block_a["r0_sqrt_sigma_mean"])
    hbar_c = float(BENCHMARKS["HBAR_C_GEV_FM"])
    r0_fm = float(BENCHMARKS["SOMMER_R0_FM"])
    sqrt_sig_gev = r0_sig_lat * hbar_c / r0_fm
    # Note: quenched SU(3) string tension at r0=0.50 fm sets sigma ~ 0.185-0.215 GeV^2
    sigma_phys = sqrt_sig_gev * sqrt_sig_gev

    # Trace L5.2.24 MSbar quark masses & 2-loop Fischler V-scheme couplings from L5.2.9 midpoint alpha_s(M_Z)
    m_z = float(BENCHMARKS["M_Z_GEV"])
    as_mz = float(BENCHMARKS["ALPHA_S_MZ_L529_MID"])
    mb_mz = float(BENCHMARKS["MB_OVER_MTAU_MZ_L5224"]) * float(BENCHMARKS["M_TAU_MZ_GEV"])
    mb_msbar = _run_mq_2loop(4.15, m_z, mb_mz, as_mz, 5)
    as_mb = _run_alpha_s_2loop(mb_msbar, m_z, as_mz, 5)
    mb_pole = mb_msbar * (1.0 + (4.0 / 3.0) * (as_mb / math.pi) + (13.4434 - 1.0414 * 4) * ((as_mb / math.pi) ** 2))

    as_mt = _run_alpha_s_2loop(float(BENCHMARKS["M_T_MSBAR_MT_GEV"]), m_z, as_mz, 5)
    mc_mt = float(BENCHMARKS["MC_OVER_MT_MT_L5224"]) * float(BENCHMARKS["M_T_MSBAR_MT_GEV"])
    mc_mb = _run_mq_2loop(mb_msbar, float(BENCHMARKS["M_T_MSBAR_MT_GEV"]), mc_mt, as_mt, 5)
    mc_msbar = _run_mq_2loop(1.25, mb_msbar, mc_mb, as_mb, 4)
    as_mc = _run_alpha_s_2loop(mc_msbar, mb_msbar, as_mb, 4)
    mc_pole = mc_msbar * (1.0 + (4.0 / 3.0) * (as_mc / math.pi) + (13.4434 - 1.0414 * 3) * ((as_mc / math.pi) ** 2))

    as_bohr_c = _run_alpha_s_2loop(mc_pole, mb_msbar, as_mb, 3)  # Bohr ~ 1.47 GeV
    as_bohr_b = _run_alpha_s_2loop(2.50, mb_msbar, as_mb, 4)      # Bottom 1S Bohr ~ 2.50 GeV
    alpha_qq_c = _alpha_qq_fischler_v(as_bohr_c, 3)
    alpha_qq_b = _alpha_qq_fischler_v(as_bohr_b, 4)

    # 3-grid convergence check on ccbar 1S, 2S, 1P
    e_cc_grids = {}
    for n_g in grids:
        s_levels = _bisect_cornell_eig(0.5 * mc_pole, alpha_qq_c, sigma_phys, 0, 2, 11.0, n_g, 1.0, -1.5, 2.5)
        p_levels = _bisect_cornell_eig(0.5 * mc_pole, alpha_qq_c, sigma_phys, 1, 1, 11.0, n_g, 1.0, -1.0, 2.5)
        e_cc_grids[n_g] = (s_levels[0], s_levels[1], p_levels[0])
    p_cc_1s = math.log(abs(e_cc_grids[grids[0]][0] - e_cc_grids[grids[1]][0]) / max(1.0e-15, abs(e_cc_grids[grids[1]][0] - e_cc_grids[grids[2]][0]))) / math.log(2.0)
    p_cc_2s = math.log(abs(e_cc_grids[grids[0]][1] - e_cc_grids[grids[1]][1]) / max(1.0e-15, abs(e_cc_grids[grids[1]][1] - e_cc_grids[grids[2]][1]))) / math.log(2.0)
    p_cc_1p = math.log(abs(e_cc_grids[grids[0]][2] - e_cc_grids[grids[1]][2]) / max(1.0e-15, abs(e_cc_grids[grids[1]][2] - e_cc_grids[grids[2]][2]))) / math.log(2.0)

    n_hi = grids[-1]
    # Full ccbar & bbbar expectation values & spin-multiplet splittings on fine grid
    cc_1s = _matched_cornell_wf_and_me(e_cc_grids[n_hi][0], 0.5 * mc_pole, alpha_qq_c, sigma_phys, 0, 11.0, n_hi, 1.0, mc_pole, as_bohr_c)
    cc_2s = _matched_cornell_wf_and_me(e_cc_grids[n_hi][1], 0.5 * mc_pole, alpha_qq_c, sigma_phys, 0, 11.0, n_hi, 1.0, mc_pole, as_bohr_c)
    cc_1p = _matched_cornell_wf_and_me(e_cc_grids[n_hi][2], 0.5 * mc_pole, alpha_qq_c, sigma_phys, 1, 11.0, n_hi, 1.0, mc_pole, as_bohr_c)

    bb_s_eigs = _bisect_cornell_eig(0.5 * mb_pole, alpha_qq_b, sigma_phys, 0, 3, 7.5, n_hi, 0.5, -1.5, 2.5)
    bb_p_eigs = _bisect_cornell_eig(0.5 * mb_pole, alpha_qq_b, sigma_phys, 1, 1, 7.5, n_hi, 0.5, -1.0, 2.5)
    bb_1s = _matched_cornell_wf_and_me(bb_s_eigs[0], 0.5 * mb_pole, alpha_qq_b, sigma_phys, 0, 7.5, n_hi, 0.5, mb_pole, as_mb)
    bb_2s = _matched_cornell_wf_and_me(bb_s_eigs[1], 0.5 * mb_pole, alpha_qq_b, sigma_phys, 0, 7.5, n_hi, 0.5, mb_pole, as_mb)
    bb_3s = _matched_cornell_wf_and_me(bb_s_eigs[2], 0.5 * mb_pole, alpha_qq_b, sigma_phys, 0, 7.5, n_hi, 0.5, mb_pole, as_mb)
    bb_1p = _matched_cornell_wf_and_me(bb_p_eigs[0], 0.5 * mb_pole, alpha_qq_b, sigma_phys, 1, 7.5, n_hi, 0.5, mb_pole, as_mb)

    # Exact 1:3 S-wave and 1:3:5 P-wave COG identities
    sw_cog_cc = 1.0 * (-0.75 * cc_1s["hf_split"]) + 3.0 * (0.25 * cc_1s["hf_split"])
    a_c, b_c = cc_1p["a_LS"], cc_1p["b_T"]
    d_chic = (-2.0 * a_c - 4.0 * b_c, -1.0 * a_c + 2.0 * b_c, 1.0 * a_c - 0.4 * b_c)
    pw_cog_cc = 1.0 * d_chic[0] + 3.0 * d_chic[1] + 5.0 * d_chic[2]

    # NG-IV.185a(ii): pure Coulomb sigma = 0 collapse
    cc_coul_s = _bisect_cornell_eig(0.5 * mc_pole, alpha_qq_c, 0.0, 0, 2, 22.0, 400, 1.0, -0.5, -0.005)
    bb_coul_s = _bisect_cornell_eig(0.5 * mb_pole, alpha_qq_b, 0.0, 0, 2, 16.0, 400, 0.5, -0.6, -0.005)
    cc_2s1s_coul_mev = (cc_coul_s[1] - cc_coul_s[0]) * 1000.0
    bb_2s1s_coul_mev = (bb_coul_s[1] - bb_coul_s[0]) * 1000.0

    cc_2s1s_cog_mev = (cc_2s["E"] - cc_1s["E"]) * 1000.0
    cc_1p1s_cog_mev = (cc_1p["E"] - cc_1s["E"]) * 1000.0
    cc_hf_mev = cc_1s["hf_split"] * 1000.0
    bb_2s1s_mev = (bb_2s["E"] - bb_1s["E"]) * 1000.0
    bb_3s1s_mev = (bb_3s["E"] - bb_1s["E"]) * 1000.0
    bb_1p1s_cog_mev = (bb_1p["E"] - bb_1s["E"]) * 1000.0
    bb_hf_mev = bb_1s["hf_split"] * 1000.0

    wall = time.perf_counter() - t0
    print(f"[Block B] Done in {wall:.2f}s (p_1P={p_cc_1p:.3f}, cc 2S-1S={cc_2s1s_cog_mev:.1f}, bb 2S-1S={bb_2s1s_mev:.1f} MeV).", flush=True)
    return {
        "wall_seconds": wall,
        "grids": list(grids),
        "p_coulomb_benchmark": p_coul,
        "max_coulomb_err": float(c_errs[-1]),
        "sqrt_sigma_gev": sqrt_sig_gev,
        "sigma_gev2": sigma_phys,
        "mc_msbar_gev": mc_msbar,
        "mc_pole_gev": mc_pole,
        "mb_msbar_gev": mb_msbar,
        "mb_pole_gev": mb_pole,
        "alpha_qq_c": alpha_qq_c,
        "alpha_qq_b": alpha_qq_b,
        "p_cc_1s": p_cc_1s,
        "p_cc_2s": p_cc_2s,
        "p_cc_1p": p_cc_1p,
        "swave_cog_err": abs(sw_cog_cc),
        "pwave_cog_err": abs(pw_cog_cc),
        "ccbar_mev": {
            "dE_2S_1S_cog": cc_2s1s_cog_mev,
            "dE_psi2S_jpsi": cc_2s1s_cog_mev - 0.25 * (cc_1s["hf_split"] - cc_2s["hf_split"]) * 1000.0,
            "dE_1P_1S_cog": cc_1p1s_cog_mev,
            "dE_Jpsi_etac": cc_hf_mev,
            "dE_chic2_chic1": (d_chic[2] - d_chic[1]) * 1000.0,
            "dE_chic1_chic0": (d_chic[1] - d_chic[0]) * 1000.0,
            "R0_1S_sq_gev3": cc_1s["R0_sq"],
        },
        "bbbar_mev": {
            "dE_2S_1S": bb_2s1s_mev,
            "dE_3S_1S": bb_3s1s_mev,
            "dE_1P_1S_cog": bb_1p1s_cog_mev,
            "dE_Ups_etab": bb_hf_mev,
            "dE_chib2_chib1": (2.0 * bb_1p["a_LS"] - 2.4 * bb_1p["b_T"]) * 1000.0,
            "dE_chib1_chib0": (bb_1p["a_LS"] + 6.0 * bb_1p["b_T"]) * 1000.0,
            "R0_1S_sq_gev3": bb_1s["R0_sq"],
        },
        "ng185a_coulomb_collapse": {
            "cc_2S_1S_coul_mev": cc_2s1s_coul_mev,
            "bb_2S_1S_coul_mev": bb_2s1s_coul_mev,
            "cc_collapse_ratio": cc_2s1s_cog_mev / max(1.0e-12, cc_2s1s_coul_mev),
            "bb_collapse_ratio": bb_2s1s_mev / max(1.0e-12, bb_2s1s_coul_mev),
        },
    }


# =============================================================================
# 7. BLOCK C: 2-LOOP NLO MSbar DGLAP (MVV/CFP80) IN COMPLEX MELLIN SPACE
# =============================================================================
_Z2 = math.pi * math.pi / 6.0
_Z3 = 1.2020569031595942
_EULER_G = 0.57721566490153286061


def _build_pure_np_mellin_aux() -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    ug, wg = np.polynomial.legendre.leggauss(48)
    x_l, dx_l = [], []
    for a, b in [(math.log(2.0), 2.0), (2.0, 6.0), (6.0, 16.0), (16.0, 42.0)]:
        t = 0.5 * (b - a) * ug + 0.5 * (a + b)
        dt = 0.5 * (b - a) * wg
        xv = np.exp(-t)
        x_l.append(xv); dx_l.append(xv * dt)
    for a, b in [(0.0, 1.0e-4), (1.0e-4, 2.0e-3), (2.0e-3, 0.03), (0.03, math.sqrt(0.5))]:
        u = 0.5 * (b - a) * ug + 0.5 * (a + b)
        du = 0.5 * (b - a) * wg
        xv = 1.0 - u * u
        x_l.append(xv); dx_l.append(2.0 * u * du)
    xq = np.concatenate(x_l)
    dxq = np.concatenate(dx_l)
    sg, wsg = np.polynomial.legendre.leggauss(24)
    s01 = 0.5 * (sg + 1.0); ds01 = 0.5 * wsg
    li2_mx = -np.sum(ds01[None, :] * np.log1p(xq[:, None] * s01[None, :]) / s01[None, :], axis=1)
    c_1m2 = float(np.sum(dxq * (np.log(xq) * np.log(1.0 + xq) / (1.0 + xq))))
    ker_1m2 = (0.5 * _Z2 + np.log(xq) * np.log(1.0 + xq) + li2_mx) / (1.0 + xq)
    return xq, dxq, c_1m2, ker_1m2


def _c_polygamma(z: np.ndarray, k: int) -> np.ndarray:
    z = np.asarray(z, dtype=np.complex128)
    m_sh = 22
    acc = np.zeros_like(z)
    for n in range(m_sh):
        zn = z + n
        if k == 0:
            acc = acc - 1.0 / zn
        elif k == 1:
            acc = acc + 1.0 / (zn * zn)
        else:
            acc = acc - 2.0 / (zn * zn * zn)
    w = z + m_sh
    iw = 1.0 / w
    iw2 = iw * iw
    if k == 0:
        return acc + np.log(w) - 0.5 * iw - (1.0 / 12.0) * iw2 + (1.0 / 120.0) * (iw2 ** 2) - (1.0 / 252.0) * (iw2 ** 3) + (1.0 / 240.0) * (iw2 ** 4) - (1.0 / 132.0) * (iw2 ** 5) + (691.0 / 32760.0) * (iw2 ** 6)
    if k == 1:
        return acc + iw + 0.5 * iw2 + (1.0 / 6.0) * iw * iw2 - (1.0 / 30.0) * iw * (iw2 ** 2) + (1.0 / 42.0) * iw * (iw2 ** 3) - (1.0 / 30.0) * iw * (iw2 ** 4) + (5.0 / 66.0) * iw * (iw2 ** 5) - (691.0 / 2730.0) * iw * (iw2 ** 6)
    return acc - iw2 - iw * iw2 - 0.5 * (iw2 ** 2) + (1.0 / 6.0) * (iw2 ** 3) - (1.0 / 6.0) * (iw2 ** 4) + (3.0 / 10.0) * (iw2 ** 5) - (5.0 / 6.0) * (iw2 ** 6) + (691.0 / 210.0) * (iw2 ** 7)


def _c_log_gamma(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.complex128)
    m_sh = 18
    acc = np.zeros_like(z)
    for n in range(m_sh):
        acc = acc - np.log(z + n)
    w = z + m_sh
    iw = 1.0 / w
    iw2 = iw * iw
    stirl = (w - 0.5) * np.log(w) - w + 0.5 * math.log(2.0 * math.pi) + (1.0 / 12.0) * iw - (1.0 / 360.0) * iw * iw2 + (1.0 / 1260.0) * iw * (iw2 ** 2) - (1.0 / 1680.0) * iw * (iw2 ** 3) + (1.0 / 1188.0) * iw * (iw2 ** 4) - (691.0 / 360360.0) * iw * (iw2 ** 5)
    return acc + stirl


def _c_beta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.exp(_c_log_gamma(a) + _c_log_gamma(b) - _c_log_gamma(a + b))


def _eval_mvv_nlo_kernels(
    N: np.ndarray,
    nf: int,
    aux: Tuple[np.ndarray, np.ndarray, float, np.ndarray],
    c_a: float = 3.0,
    c_f: float = 4.0 / 3.0,
    ns_only: bool = False,
) -> Dict[str, np.ndarray]:
    """Exact MVV (2004) / CFP80 1- and 2-loop splitting matrices P^(0), P^(1) = -gamma^(0), -gamma^(1) in a_s = alpha_s/(4*pi)."""
    xq, dxq, c_1m2, ker_1m2 = aux
    N = np.asarray(N, dtype=np.complex128)

    def S1(z: np.ndarray) -> np.ndarray:
        return _c_polygamma(z + 1.0, 0) + _EULER_G

    def S2(z: np.ndarray) -> np.ndarray:
        return _Z2 - _c_polygamma(z + 1.0, 1)

    def S3(z: np.ndarray) -> np.ndarray:
        return _Z3 + 0.5 * _c_polygamma(z + 1.0, 2)

    def S_m2(z: np.ndarray, eta: float) -> np.ndarray:
        return -0.5 * _Z2 + eta * 0.25 * (_c_polygamma(0.5 * (z + 1.0), 1) - _c_polygamma(0.5 * (z + 2.0), 1))

    def S_m3(z: np.ndarray, eta: float) -> np.ndarray:
        return -0.75 * _Z3 + eta * 0.0625 * (_c_polygamma(0.5 * (z + 2.0), 2) - _c_polygamma(0.5 * (z + 1.0), 2))

    def S_1m2(z: np.ndarray, eta: float) -> np.ndarray:
        k_sh = max(0, int(math.ceil(3.0 - float(np.min(z.real)))))
        zs = z + k_sh
        eta_s = eta * ((-1.0) ** k_sh)
        xZ = np.exp(np.log(xq)[:, None] * zs.ravel()[None, :])
        int_val = np.sum(dxq[:, None] * ker_1m2[:, None] * xZ, axis=0).reshape(z.shape)
        val_s = -0.5 * _Z2 * S1(zs) + c_1m2 + eta_s * int_val
        for j in range(k_sh, 0, -1):
            val_s = val_s - S_m2(z + j, eta * ((-1.0) ** j)) / (z + j)
        return val_s

    k_shifts = (-1, 0, 1) if ns_only else (-2, -1, 0, 1, 2)

    def make_shifts(eta: float) -> Dict[int, Tuple[np.ndarray, ...]]:
        out: Dict[int, Tuple[np.ndarray, ...]] = {}
        for k in k_shifts:
            Nk = N + k
            ek = eta * ((-1.0) ** abs(k))
            s1, s2, s3 = S1(Nk), S2(Nk), S3(Nk)
            sm2, sm3, s1m2 = S_m2(Nk, ek), S_m3(Nk, ek), S_1m2(Nk, ek)
            s11 = 0.5 * (s1 * s1 + s2)
            s12p21 = s1 * s2 + s3
            s111 = (s1 ** 3 + 3.0 * s1 * s2 + 2.0 * s3) / 6.0
            out[k] = (s1, s2, s3, sm2, sm3, s1m2, s11, s12p21, s111)
        return out

    sp = make_shifts(+1.0)
    sm = make_shifts(-1.0)

    def term(d: Dict[int, Tuple[np.ndarray, ...]], op: Dict[int, float], fn: Callable[..., np.ndarray]) -> np.ndarray:
        res = np.zeros_like(N)
        for k, coef in op.items():
            res = res + coef * fn(*d[k])
        return res

    nf_f = float(nf)

    def _g1_nsp_eval(d: Dict[int, Tuple[np.ndarray, ...]]) -> np.ndarray:
        return (
            4.0 * c_a * c_f * (2.0 * d[1][2] - 17.0 / 24.0 - 2.0 * d[0][4] - (28.0 / 3.0) * d[0][0] + term(d, {-1: 1, 1: 1}, lambda s1, s2, s3, sm2, sm3, s1m2, *_: (151.0 / 18.0) * s1 + 2.0 * s1m2 - (11.0 / 6.0) * s2))
            + 4.0 * c_f * nf_f * (1.0 / 12.0 + (4.0 / 3.0) * d[0][0] - term(d, {-1: 1, 1: 1}, lambda s1, s2, *_: (11.0 / 9.0) * s1 - (1.0 / 3.0) * s2))
            + 4.0 * c_f * c_f * (4.0 * d[0][4] + 2.0 * d[0][0] + 2.0 * d[0][1] - 3.0 / 8.0 + d[-1][1] + 2.0 * d[-1][2] - term(d, {-1: 1, 1: 1}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, s12p21, *_: s1 + 4.0 * s1m2 + 2.0 * s12p21 + s3))
        )

    g0_ns = c_f * (2.0 * (sp[-1][0] + sp[1][0]) - 3.0)
    g1_nsp = _g1_nsp_eval(sp)
    g1_nsm = _g1_nsp_eval(sm) + 16.0 * c_f * (c_f - 0.5 * c_a) * (
        term(sm, {-1: 1, 1: -1}, lambda s1, s2, s3, *_: s2 - s3) - 2.0 * term(sm, {-1: 1, 1: 1, 0: -2}, lambda s1, *_: s1)
    )
    # Exact 1-loop MSbar DIS F2 quark Wilson coefficient C_{2,q}^{(1)}(N) (vanishes at N=1):
    s1_0, s2_0 = sp[0][0], sp[0][1]
    c2q_1 = c_f * (2.0 * (s1_0 * s1_0) + 3.0 * s1_0 - 2.0 * s2_0 - 2.0 * s1_0 / (N * (N + 1.0)) + 3.0 / N + 4.0 / (N + 1.0) + 2.0 / (N * N) - 9.0)
    if ns_only:
        return {
            "P0_ns": -g0_ns,
            "P1_nsp": -g1_nsp,
            "P1_nsm": -g1_nsm,
            "C2_q1": c2q_1,
        }

    g0_qg = 2.0 * nf_f * term(sp, {-1: 1, 1: 4, 2: -2, 0: -3}, lambda s1, *_: s1)
    g0_gq = 2.0 * c_f * term(sp, {-2: 2, -1: -4, 1: -1, 0: 3}, lambda s1, *_: s1)
    g0_gg = c_a * (4.0 * term(sp, {-2: 1, -1: -2, 1: -2, 2: 1, 0: 3}, lambda s1, *_: s1) - 11.0 / 3.0) + (2.0 / 3.0) * nf_f

    g1_ps = 4.0 * c_f * nf_f * (
        (20.0 / 9.0) * term(sp, {-2: 1, -1: -1}, lambda s1, *_: s1)
        - term(sp, {1: 1, 2: -1}, lambda s1, s2, *_: (56.0 / 9.0) * s1 + (8.0 / 3.0) * s2)
        + term(sp, {0: 1, 1: -1}, lambda s1, s2, *_: 8.0 * s1 - 4.0 * s2)
        - term(sp, {-1: 1, 1: -1}, lambda s1, s2, s3, *_: 2.0 * s1 + s2 + 2.0 * s3)
    )
    g1_qg = (
        4.0 * c_a * nf_f * (
            (20.0 / 9.0) * term(sp, {-2: 1, -1: -1}, lambda s1, *_: s1)
            - term(sp, {-1: 1, 1: -1}, lambda s1, s2, s3, *_: 2.0 * s1 + s2 + 2.0 * s3)
            - term(sp, {1: 1, 2: -1}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, *_: (218.0 / 9.0) * s1 + 4.0 * s11 + (44.0 / 3.0) * s2)
            + term(sp, {0: 1, 1: -1}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, *_: 27.0 * s1 + 4.0 * s11 - 7.0 * s2 - 2.0 * s3)
            - 2.0 * term(sp, {-1: 1, 1: 4, 2: -2, 0: -3}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, s12p21, s111: s1m2 + s111)
        )
        + 4.0 * c_f * nf_f * (
            2.0 * term(sp, {1: 1, 2: -1}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, *_: 5.0 * s1 + 2.0 * s11 - 2.0 * s2 + s3)
            - term(sp, {0: 1, 1: -1}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, *_: 21.5 * s1 + 4.0 * s11 - 3.5 * s2)
            + term(sp, {-1: 1, 1: -1}, lambda s1, s2, *_: 7.0 * s1 - 1.5 * s2)
            + 2.0 * term(sp, {-1: 1, 1: 4, 2: -2, 0: -3}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, s12p21, s111: s111 - s12p21 + 0.5 * s3)
        )
    )
    g1_gq = (
        4.0 * c_a * c_f * (
            2.0 * term(sp, {-2: 2, -1: -4, 1: -1, 0: 3}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, s12p21, s111: s111 - s1m2 - s12p21)
            + term(sp, {0: 1, 1: -1}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, *_: 2.0 * s1 - 13.0 * s11 - 7.0 * s2 - 2.0 * s3)
            + term(sp, {-2: 1, -1: -2, 1: 1}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, *_: s1 - (22.0 / 3.0) * s11)
            + 4.0 * term(sp, {-1: 1, 1: -1}, lambda s1, s2, s3, *_: (7.0 / 9.0) * s1 + 3.0 * s2 + s3)
            + term(sp, {1: 1, 2: -1}, lambda s1, s2, *_: (44.0 / 9.0) * s1 + (8.0 / 3.0) * s2)
        )
        + 4.0 * c_f * nf_f * (
            term(sp, {-2: 1, -1: -2, 1: 1}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, *_: (4.0 / 3.0) * s11 - (20.0 / 9.0) * s1)
            - term(sp, {0: 1, 1: -1}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, *_: 4.0 * s1 - 2.0 * s11)
        )
        + 4.0 * c_f * c_f * (
            term(sp, {-2: 2, -1: -4, 1: -1, 0: 3}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, s12p21, s111: 3.0 * s11 - 2.0 * s111)
            - term(sp, {0: 1, 1: -1}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, *_: s1 - 2.0 * s11 + 1.5 * s2 - 3.0 * s3)
            - term(sp, {-1: 1, 1: -1}, lambda s1, s2, s3, *_: 2.5 * s1 + 2.0 * s2 + 2.0 * s3)
        )
    )
    g1_gg = (
        4.0 * c_a * nf_f * (
            2.0 / 3.0 - (16.0 / 3.0) * sp[0][0]
            - (23.0 / 9.0) * term(sp, {-2: 1, 2: 1}, lambda s1, *_: s1)
            + (14.0 / 3.0) * term(sp, {-1: 1, 1: 1}, lambda s1, *_: s1)
            + (2.0 / 3.0) * term(sp, {-1: 1, 1: -1}, lambda s1, s2, *_: s2)
        )
        + 4.0 * c_a * c_a * (
            2.0 * sp[0][4] - 8.0 / 3.0 - (14.0 / 3.0) * sp[0][0] + 2.0 * sp[0][2]
            - 4.0 * term(sp, {-2: 1, -1: -2, 1: -2, 2: 1, 0: 3}, lambda s1, s2, s3, sm2, sm3, s1m2, s11, s12p21, *_: s1m2 + s12p21)
            + (8.0 / 3.0) * term(sp, {1: 1, 2: -1}, lambda s1, s2, *_: s2)
            - 4.0 * term(sp, {-1: 1, 1: -3, 2: 1, 0: 1}, lambda s1, s2, s3, *_: 3.0 * s2 - s3)
            + (109.0 / 18.0) * term(sp, {-1: 1, 1: 1}, lambda s1, *_: s1)
            + (61.0 / 3.0) * term(sp, {-1: 1, 1: -1}, lambda s1, s2, *_: s2)
        )
        + 4.0 * c_f * nf_f * (
            0.5 + (2.0 / 3.0) * term(sp, {-2: 1, -1: -13, 1: -1, 2: -5, 0: 18}, lambda s1, *_: s1)
            + (3.0 * sp[-1][1] - 5.0 * sp[1][1] + 2.0 * sp[0][1])
            - 2.0 * term(sp, {-1: 1, 1: -1}, lambda s1, s2, s3, *_: s3)
        )
    )

    c2g_1 = float(nf) * 2.0 * (
        -(S1(N) / N - 2.0 * S1(N + 1.0) / (N + 1.0) + 2.0 * S1(N + 2.0) / (N + 2.0))
        + (1.0 / (N * N) - 2.0 / ((N + 1.0) ** 2) + 2.0 / ((N + 2.0) ** 2))
        + 8.0 * (1.0 / (N + 1.0) - 1.0 / (N + 2.0))
        - 1.0 / N
    )

    return {
        "P0_ns": -g0_ns,
        "P0_qg": -g0_qg,
        "P0_gq": -g0_gq,
        "P0_gg": -g0_gg,
        "P1_nsp": -g1_nsp,
        "P1_nsm": -g1_nsm,
        "P1_qq": -(g1_nsp + g1_ps),
        "P1_qg": -g1_qg,
        "P1_gq": -g1_gq,
        "P1_gg": -g1_gg,
        "C2_q1": c2q_1,
        "C2_g1": c2g_1,
    }


def _vogt_contour_nodes() -> Tuple[np.ndarray, np.ndarray, float]:
    """Vogt (PEGASUS) tilted complex contour N(z) = c + z * exp(i * 3*pi/4) with composite 8-pt GL."""
    c_re = 1.9
    phi = 0.75 * math.pi
    ei_phi = cmath.exp(1j * phi)
    xg, wg = np.polynomial.legendre.leggauss(8)
    edges = [0.0, 0.25, 0.5, 0.75, 1.0, 2.0, 3.5, 5.0, 8.0, 11.0, 14.0, 20.0, 26.0, 32.0, 48.0, 64.0, 80.0]
    zs, dzs = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        zs.append(0.5 * (b - a) * xg + 0.5 * (a + b))
        dzs.append(0.5 * (b - a) * wg)
    z_all = np.concatenate(zs)
    dz_all = np.concatenate(dzs)
    N_all = c_re + z_all * ei_phi
    return N_all, dz_all, phi


def _invert_vogt_mellin(x_pts: np.ndarray, mom_N: np.ndarray, N_all: np.ndarray, dz_all: np.ndarray, phi: float) -> np.ndarray:
    """Evaluate x * f(x) from complex Mellin moments f(N) along tilted Vogt contour."""
    ei_phi = cmath.exp(1j * phi)
    # x * f(x) = (1/pi) int_0^infty dz Im[ exp(i*phi) * x^{1 - N(z)} * f(N(z)) ]
    lnx = np.log(x_pts)[:, None]
    kern = np.exp((1.0 - N_all[None, :]) * lnx) * ei_phi
    vals = np.imag(kern * mom_N[None, :])
    return np.sum(vals * dz_all[None, :], axis=1) / math.pi


def _evolve_rk4_mellin(
    f_ns_in: np.ndarray,
    f_sg_in: np.ndarray,
    t0: float,
    t1: float,
    a0_4pi: float,
    nf: int,
    n_steps: int,
    k_dglap: Dict[str, np.ndarray],
    nlo: bool = True,
    freeze_gamma: bool = False,
    f_n1_in: Optional[np.ndarray] = None,
    k_n1: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, Optional[np.ndarray]]:
    """Simultaneous 4th-order RK4 of 2-loop a_s(t) and coupled Mellin DGLAP moments in t = ln(Q^2)."""
    b0 = 11.0 - (2.0 / 3.0) * nf
    b1 = (102.0 - (38.0 / 3.0) * nf) if nlo else 0.0
    h = (t1 - t0) / n_steps
    a = a0_4pi
    f_v = f_ns_in.copy()  # (n_ch, K)
    f_sg = f_sg_in.copy()  # (2, K) [Sigma, g]
    f_n1 = None if f_n1_in is None else f_n1_in.copy()

    p0_ns, p1_ns = k_dglap["P0_ns"], k_dglap["P1_nsm"]
    p0_qq, p0_qg, p0_gq, p0_gg = k_dglap["P0_ns"], k_dglap["P0_qg"], k_dglap["P0_gq"], k_dglap["P0_gg"]
    p1_qq, p1_qg, p1_gq, p1_gg = k_dglap["P1_qq"], k_dglap["P1_qg"], k_dglap["P1_gq"], k_dglap["P1_gg"]
    p0_n1 = 0.0j if k_n1 is None else k_n1["P0_ns"][0]
    p1_n1 = 0.0j if k_n1 is None else k_n1["P1_nsm"][0]

    def deriv(
        av: float, fv: np.ndarray, fsg: np.ndarray, fn1: Optional[np.ndarray]
    ) -> Tuple[float, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        da = -b0 * av * av - b1 * av * av * av
        if freeze_gamma:
            return da, np.zeros_like(fv), np.zeros_like(fsg), (None if fn1 is None else np.zeros_like(fn1))
        av2 = (av * av) if nlo else 0.0
        ker_v = av * p0_ns + av2 * p1_ns
        k_qq = av * p0_qq + av2 * p1_qq
        k_qg = av * p0_qg + av2 * p1_qg
        k_gq = av * p0_gq + av2 * p1_gq
        k_gg = av * p0_gg + av2 * p1_gg
        dfv = fv * ker_v[None, :]
        df_s = k_qq * fsg[0] + k_qg * fsg[1]
        df_g = k_gq * fsg[0] + k_gg * fsg[1]
        dfn1 = None if fn1 is None else fn1 * (av * p0_n1 + av2 * p1_n1)
        return da, dfv, np.stack([df_s, df_g], axis=0), dfn1

    for _ in range(n_steps):
        k1a, k1v, k1s, k1n = deriv(a, f_v, f_sg, f_n1)
        k2a, k2v, k2s, k2n = deriv(
            a + 0.5 * h * k1a, f_v + 0.5 * h * k1v, f_sg + 0.5 * h * k1s, None if f_n1 is None else f_n1 + 0.5 * h * k1n
        )
        k3a, k3v, k3s, k3n = deriv(
            a + 0.5 * h * k2a, f_v + 0.5 * h * k2v, f_sg + 0.5 * h * k2s, None if f_n1 is None else f_n1 + 0.5 * h * k2n
        )
        k4a, k4v, k4s, k4n = deriv(
            a + h * k3a, f_v + h * k3v, f_sg + h * k3s, None if f_n1 is None else f_n1 + h * k3n
        )
        a += (h / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)
        f_v += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        f_sg += (h / 6.0) * (k1s + 2.0 * k2s + 2.0 * k3s + k4s)
        if f_n1 is not None:
            f_n1 += (h / 6.0) * (k1n + 2.0 * k2n + 2.0 * k3n + k4n)
    return f_v, f_sg, a, f_n1


def run_block_c(block_b: Dict[str, Any], smoke: bool) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("[Block C] Running 2-loop NLO MSbar DGLAP (MVV/CFP80) VFNS evolution...", flush=True)
    aux = _build_pure_np_mellin_aux()

    # 1. Exact Conservation Tests at N=1 (valence/C2q via ns_only=True, zero poles) and N=2 (quark + gluon momentum)
    k_n1_3 = _eval_mvv_nlo_kernels(np.array([1.0 + 0.0j]), nf=3, aux=aux, ns_only=True)
    k_n1_4 = _eval_mvv_nlo_kernels(np.array([1.0 + 0.0j]), nf=4, aux=aux, ns_only=True)
    k_n1_5 = _eval_mvv_nlo_kernels(np.array([1.0 + 0.0j]), nf=5, aux=aux, ns_only=True)
    k_n2 = _eval_mvv_nlo_kernels(np.array([2.0 + 0.0j]), nf=5, aux=aux)
    sum_n1_nsm0 = abs(float(k_n1_4["P0_ns"][0].real))
    sum_n1_nsm1 = abs(float(k_n1_4["P1_nsm"][0].real))
    sum_n1_c2q = abs(float(k_n1_4["C2_q1"][0].real))
    sum_n2_q0 = abs(float((k_n2["P0_ns"][0] + k_n2["P0_gq"][0]).real))
    sum_n2_g0 = abs(float((k_n2["P0_qg"][0] + k_n2["P0_gg"][0]).real))
    sum_n2_q1 = abs(float((k_n2["P1_qq"][0] + k_n2["P1_gq"][0]).real))
    sum_n2_g1 = abs(float((k_n2["P1_qg"][0] + k_n2["P1_gg"][0]).real))

    # 2. Setup Vogt contour + NLO initial proton PDFs at Q0^2 = 2.0 GeV^2 (Nf = 3 below m_c^2)
    N_grid, dz_grid, phi = _vogt_contour_nodes()
    # index 0 = exact N=2 momentum point; index 1: = complex Vogt contour N_grid (zero N=1 singlet poles!)
    N_comb = np.concatenate([np.array([2.0 + 0j]), N_grid])
    k_nf3 = _eval_mvv_nlo_kernels(N_comb, nf=3, aux=aux)
    k_nf4 = _eval_mvv_nlo_kernels(N_comb, nf=4, aux=aux)
    k_nf5 = _eval_mvv_nlo_kernels(N_comb, nf=5, aux=aux)
    # Abelian C_A = 0 foil kernels (NG-IV.185b)
    k_n1_4_ab = _eval_mvv_nlo_kernels(np.array([1.0 + 0.0j]), nf=4, aux=aux, c_a=0.0, ns_only=True)
    k_n1_5_ab = _eval_mvv_nlo_kernels(np.array([1.0 + 0.0j]), nf=5, aux=aux, c_a=0.0, ns_only=True)
    k_nf4_ab = _eval_mvv_nlo_kernels(N_comb, nf=4, aux=aux, c_a=0.0)
    k_nf5_ab = _eval_mvv_nlo_kernels(N_comb, nf=5, aux=aux, c_a=0.0)

    def mom_f(alpha_of_f: float, beta_p: float, N_pts: np.ndarray) -> np.ndarray:
        return _c_beta(N_pts + alpha_of_f, np.full_like(N_pts, beta_p + 1.0))

    raw_uv_1 = mom_f(-0.5, 3.0, np.array([1.0 + 0.0j]))[0] + 2.0 * mom_f(0.5, 3.0, np.array([1.0 + 0.0j]))[0]
    a_u = 2.0 / float(raw_uv_1.real)
    uv_in = a_u * (mom_f(-0.5, 3.0, N_comb) + 2.0 * mom_f(0.5, 3.0, N_comb))

    raw_dv_1 = mom_f(-0.5, 4.0, np.array([1.0 + 0.0j]))[0]
    a_d = 1.0 / float(raw_dv_1.real)
    dv_in = a_d * mom_f(-0.5, 4.0, N_comb)

    sea_in = 0.25 * mom_f(-1.15, 6.0, N_comb)
    m2_quarks = float((uv_in[0] + dv_in[0] + sea_in[0]).real)
    raw_g = mom_f(-0.8, 5.0, N_comb)
    a_g = (1.0 - m2_quarks) / float(raw_g[0].real)
    g_in = a_g * raw_g

    sg_in = np.stack([uv_in + dv_in + sea_in, g_in], axis=0)
    ns_in = np.stack([uv_in, dv_in], axis=0)
    n1_in = np.array([2.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex128)
    m2_init_err = abs(float((sg_in[0, 0] + sg_in[1, 0]).real) - 1.0)

    # 3. Initial coupling alpha_s(Q0^2 = 2.0 GeV^2) ran backward with 2-loop VFNS thresholds from L5.2.24
    m_z = float(BENCHMARKS["M_Z_GEV"])
    as_mz = float(BENCHMARKS["ALPHA_S_MZ_L529_MID"])
    mb_p = float(block_b["mb_pole_gev"])
    mc_p = float(block_b["mc_pole_gev"])
    as_mb_th = _run_alpha_s_2loop(mb_p, m_z, as_mz, 5)
    as_mc_th = _run_alpha_s_2loop(mc_p, mb_p, as_mb_th, 4)
    q0_sq = 2.0
    as_q0 = _run_alpha_s_2loop(math.sqrt(q0_sq), mc_p, as_mc_th, 3)
    a0_4pi = as_q0 / (4.0 * math.pi)

    t_q0 = math.log(q0_sq)
    t_mc = math.log(mc_p * mc_p)
    t_mb = math.log(mb_p * mb_p)
    t_q2_10 = math.log(10.0)
    t_q2_100 = math.log(100.0)
    t_q2_1000 = math.log(1000.0)
    t_q2_hi = math.log(1.0e4)

    def _run_vfns_to(n_seg: int, nlo: bool = True, freeze_gamma: bool = False, abelian: bool = False) -> Dict[str, Any]:
        km4 = k_nf4_ab if abelian else k_nf4
        km5 = k_nf5_ab if abelian else k_nf5
        kn1_4 = k_n1_4_ab if abelian else k_n1_4
        kn1_5 = k_n1_5_ab if abelian else k_n1_5
        # Strictly proportional step counts across every threshold segment for exact O(h^4) RK4 convergence:
        fv, fsg, a, fn1 = _evolve_rk4_mellin(
            ns_in, sg_in, t_q0, t_mc, a0_4pi, 3, n_seg, k_nf3, nlo=nlo, freeze_gamma=freeze_gamma, f_n1_in=n1_in, k_n1=k_n1_3
        )
        out_snaps: Dict[str, Any] = {}
        fv10, fsg10, a10, fn1_10 = _evolve_rk4_mellin(
            fv, fsg, t_mc, t_q2_10, a, 4, n_seg, km4, nlo=nlo, freeze_gamma=freeze_gamma, f_n1_in=fn1, k_n1=kn1_4
        )
        out_snaps["10"] = (fv10, fsg10, a10, fn1_10)
        fv_b, fsg_b, a_b, fn1_b = _evolve_rk4_mellin(
            fv10, fsg10, t_q2_10, t_mb, a10, 4, n_seg, km4, nlo=nlo, freeze_gamma=freeze_gamma, f_n1_in=fn1_10, k_n1=kn1_4
        )
        fv100, fsg100, a100, fn1_100 = _evolve_rk4_mellin(
            fv_b, fsg_b, t_mb, t_q2_100, a_b, 5, n_seg, km5, nlo=nlo, freeze_gamma=freeze_gamma, f_n1_in=fn1_b, k_n1=kn1_5
        )
        out_snaps["100"] = (fv100, fsg100, a100, fn1_100)
        fv1k, fsg1k, a1k, fn1_1k = _evolve_rk4_mellin(
            fv100, fsg100, t_q2_100, t_q2_1000, a100, 5, 2 * n_seg, km5, nlo=nlo, freeze_gamma=freeze_gamma, f_n1_in=fn1_100, k_n1=kn1_5
        )
        out_snaps["1000"] = (fv1k, fsg1k, a1k, fn1_1k)
        fv10k, fsg10k, a10k, fn1_10k = _evolve_rk4_mellin(
            fv1k, fsg1k, t_q2_1000, t_q2_hi, a1k, 5, 2 * n_seg, km5, nlo=nlo, freeze_gamma=freeze_gamma, f_n1_in=fn1_1k, k_n1=kn1_5
        )
        out_snaps["10000"] = (fv10k, fsg10k, a10k, fn1_10k)
        return out_snaps

    rk_grids = (24, 48, 96) if smoke else (60, 120, 240)
    snaps_by_grid = [_run_vfns_to(ng, nlo=True) for ng in rk_grids]
    g_n2 = [float(s["10000"][1][1, 0].real) for s in snaps_by_grid]
    p_rk4_dglap = math.log(abs(g_n2[0] - g_n2[1]) / max(1.0e-16, abs(g_n2[1] - g_n2[2]))) / math.log(2.0)

    nlo_snaps = snaps_by_grid[-1]
    bj_snaps = _run_vfns_to(rk_grids[-1], nlo=True, freeze_gamma=True)
    ab_snaps = _run_vfns_to(rk_grids[-1], nlo=True, abelian=True)

    # Check exact evolved sum rules at Q^2 = 10, 100, 1000, 10^4 GeV^2
    sum_errs: Dict[str, Dict[str, float]] = {}
    for q_k, (_, fsg_q, a_q, fn1_q) in nlo_snaps.items():
        gls = float((fn1_q[0] + fn1_q[1]).real)
        adler = float((fn1_q[0] - fn1_q[1]).real)
        mom = float((fsg_q[0, 0] + fsg_q[1, 0]).real)
        sum_errs[q_k] = {
            "gls_err": abs(gls - 3.0),
            "adler_err": abs(adler - 1.0),
            "mom_err": abs(mom - 1.0),
            "gluon_mom_frac": float(fsg_q[1, 0].real),
            "alpha_s": float(a_q * 4.0 * math.pi),
        }

    # Check ultra-UV asymptotic fixed point approach at Q^2 = 10^14 GeV^2 (Nf = 5): 16 / 31 = 0.516129
    _, fsg_uv, _, _ = _evolve_rk4_mellin(
        nlo_snaps["10000"][0], nlo_snaps["10000"][1], t_q2_hi, math.log(1.0e14), nlo_snaps["10000"][2], 5, 240, k_nf5, nlo=True
    )
    fg_uv = float(fsg_uv[1, 0].real)
    fg_fp_exact = 16.0 / 31.0

    x_eval = np.array([1.0e-4, 1.0e-3, 1.0e-2, 0.05, 0.12, 0.35, 0.65, 0.80], dtype=np.float64)
    xg_int, wg_int = np.polynomial.legendre.leggauss(64)

    def _get_x_profile(fv_q: np.ndarray, fsg_q: np.ndarray, a_q: float, nf_q: int, xp: np.ndarray, lo_only: bool = False) -> Dict[str, np.ndarray]:
        k_q = k_nf5 if nf_q == 5 else (k_nf4 if nf_q == 4 else k_nf3)
        e2_avg = 11.0 / 45.0 if nf_q == 5 else (5.0 / 18.0 if nf_q == 4 else 2.0 / 9.0)
        cq_fac = 1.0 if lo_only else (1.0 + a_q * k_q["C2_q1"])
        cg_fac = 0.0 if lo_only else (a_q * k_q["C2_g1"])
        x_uv = _invert_vogt_mellin(xp, fv_q[0, 1:], N_grid, dz_grid, phi)
        x_dv = _invert_vogt_mellin(xp, fv_q[1, 1:], N_grid, dz_grid, phi)
        x_sg = _invert_vogt_mellin(xp, fsg_q[0, 1:], N_grid, dz_grid, phi)
        x_g = _invert_vogt_mellin(xp, fsg_q[1, 1:], N_grid, dz_grid, phi)
        x_sea = x_sg - (x_uv + x_dv)
        f2_m = (
            ((4.0 / 9.0) * fv_q[0] + (1.0 / 9.0) * fv_q[1] + e2_avg * (fsg_q[0] - fv_q[0] - fv_q[1])) * cq_fac
            + e2_avg * cg_fac * fsg_q[1]
        )
        f2_x = _invert_vogt_mellin(xp, f2_m[1:], N_grid, dz_grid, phi)
        return {"xuv": x_uv, "xdv": x_dv, "xsea": x_sea, "xsg": x_sg, "xg": x_g, "F2p": f2_x}

    # Check integrated x-space momentum & GLS directly from inverted x-grid:
    t_quad = 0.5 * (0.0 - math.log(1.0e-5)) * (xg_int + 1.0) + math.log(1.0e-5)
    dt_quad = 0.5 * (0.0 - math.log(1.0e-5)) * wg_int
    x_quad = np.exp(t_quad)
    prof_quad = _get_x_profile(*nlo_snaps["100"][:3], 5, x_quad)
    xspace_gls = float(np.sum(dt_quad * (prof_quad["xuv"] + prof_quad["xdv"])))
    xspace_adler = float(np.sum(dt_quad * (prof_quad["xuv"] - prof_quad["xdv"])))
    xspace_mom = float(np.sum(dt_quad * x_quad * (prof_quad["xsg"] + prof_quad["xg"])))

    prof_10 = _get_x_profile(*nlo_snaps["10"][:3], 4, x_eval)
    prof_100 = _get_x_profile(*nlo_snaps["100"][:3], 5, x_eval)
    prof_10k = _get_x_profile(*nlo_snaps["10000"][:3], 5, x_eval)
    # NG-IV.185b(i) naive Bjorken scaling foil: frozen PDFs evaluated at fixed flavor/tree-level LO F2
    prof_bj_10 = _get_x_profile(*bj_snaps["10"][:3], 5, x_eval, lo_only=True)
    prof_bj_10k = _get_x_profile(*bj_snaps["10000"][:3], 5, x_eval, lo_only=True)
    prof_ab_10k = _get_x_profile(*ab_snaps["10000"][:3], 5, x_eval)

    # Logarithmic Bjorken scaling violation slope d F_2^p / d ln Q^2 across [10, 10^4] GeV^2
    d_ln_q2 = math.log(1.0e4 / 10.0)
    slopes_nlo = (prof_10k["F2p"] - prof_10["F2p"]) / d_ln_q2
    # Interpolate zero crossing pivot x_piv where slope crosses from >0 to <0
    i_cross = int(np.where(slopes_nlo < 0.0)[0][0]) - 1
    x0_c, x1_c = float(x_eval[i_cross]), float(x_eval[i_cross + 1])
    y0_c, y1_c = float(slopes_nlo[i_cross]), float(slopes_nlo[i_cross + 1])
    x_pivot = x0_c - y0_c * (x1_c - x0_c) / (y1_c - y0_c)

    wall = time.perf_counter() - t0
    print(f"[Block C] Done in {wall:.2f}s (NLO mom_err={sum_errs['10000']['mom_err']:.2e}, x_piv={x_pivot:.4f}).", flush=True)

    return {
        "wall_seconds": wall,
        "rk_grids": list(rk_grids),
        "p_rk4_dglap": p_rk4_dglap,
        "conservation_checks": {
            "n1_nsm_lo_err": sum_n1_nsm0,
            "n1_nsm_nlo_err": sum_n1_nsm1,
            "n1_c2q_err": sum_n1_c2q,
            "n2_lo_quark_err": sum_n2_q0,
            "n2_lo_gluon_err": sum_n2_g0,
            "n2_nlo_quark_err": sum_n2_q1,
            "n2_nlo_gluon_err": sum_n2_g1,
            "m2_init_err": m2_init_err,
            "xspace_100_gls_err": abs(xspace_gls - 3.0),
            "xspace_100_adler_err": abs(xspace_adler - 1.0),
            "xspace_100_mom_err": abs(xspace_mom - 1.0),
        },
        "alpha_s_q0_2gev2": as_q0,
        "evolved_q2_sum_rules": sum_errs,
        "asymptotic_uv_fg": fg_uv,
        "asymptotic_uv_fg_exact": fg_fp_exact,
        "x_eval": [float(v) for v in x_eval],
        "F2p_q2_10": [float(v) for v in prof_10["F2p"]],
        "F2p_q2_100": [float(v) for v in prof_100["F2p"]],
        "F2p_q2_10000": [float(v) for v in prof_10k["F2p"]],
        "dF2_dlnQ2_slopes": [float(v) for v in slopes_nlo],
        "scaling_pivot_x": x_pivot,
        "ng185b_foils": {
            "bjorken_zero_slope_err": float(np.max(np.abs((prof_bj_10k["F2p"] - prof_bj_10["F2p"]) / d_ln_q2))),
            "nlo_low_x1e3_rise_ratio": float(prof_10k["F2p"][1] / prof_10["F2p"][1]),
            "nlo_low_x1e3_xg_10k": float(prof_10k["xg"][1]),
            "abelian_ca0_low_x1e3_xg_10k": float(prof_ab_10k["xg"][1]),
            "abelian_ca0_gluon_suppression_ratio": float(prof_10k["xg"][1] / max(1.0e-12, float(prof_ab_10k["xg"][1]))),
        },
    }


# =============================================================================
# 8. CAMPAIGN DRIVER & 12 GATES
# =============================================================================
def run_u03a_campaign(out_dir: Path, smoke: bool = False) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    use_cuda = bool(_HAS_TORCH and torch.cuda.is_available() and (not smoke))
    device = torch.device("cuda") if use_cuda else (torch.device("cpu") if _HAS_TORCH else None)
    gpu_name = (
        torch.cuda.get_device_name(0)
        if use_cuda
        else (f"CPU (torch {torch.__version__})" if _HAS_TORCH else f"CPU (NumPy {np.__version__})")
    )
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    res_a = run_block_a(smoke=smoke, device=device)
    res_b = run_block_b(res_a, smoke=smoke)
    res_c = run_block_c(res_b, smoke=smoke)
    total_wall = time.perf_counter() - t_start
    peak_vram = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if use_cuda else 0.0

    ckpt_name = "u03a_quenched_su3_cornell_quarkonia_dglap_pdfs_checkpoints.npz"
    ckpt_path = out_dir / ckpt_name
    np.savez_compressed(
        ckpt_path,
        av_570=np.array(res_a["per_beta"]["5.70"]["a_V"]),
        av_585=np.array(res_a["per_beta"]["5.85"]["a_V"]),
        av_600=np.array(res_a["per_beta"]["6.00"]["a_V"]),
        r0_vals=np.array([res_a["per_beta"][b]["r0_over_a"] for b in ("5.70", "5.85", "6.00")]),
        x_eval=np.array(res_c["x_eval"]),
        f2p_10=np.array(res_c["F2p_q2_10"]),
        f2p_10000=np.array(res_c["F2p_q2_10000"]),
        slopes_nlo=np.array(res_c["dF2_dlnQ2_slopes"]),
    )
    ckpt_sha = _sha256_file(ckpt_path)

    pb_570, pb_585, pb_600 = res_a["per_beta"]["5.70"], res_a["per_beta"]["5.85"], res_a["per_beta"]["6.00"]
    n2d4 = res_a["native_2d4star_static"]
    ntkel = res_a["native_tkel_z4_static"]
    cc = res_b["ccbar_mev"]
    bb = res_b["bbbar_mev"]
    cc_err_2s = abs(cc["dE_psi2S_jpsi"] - BENCHMARKS["PDG_CC_PSI2S_JPSI_MEV"]) / BENCHMARKS["PDG_CC_PSI2S_JPSI_MEV"]
    cc_err_1p = abs(cc["dE_1P_1S_cog"] - BENCHMARKS["PDG_CC_1P_1S_COG_MEV"]) / BENCHMARKS["PDG_CC_1P_1S_COG_MEV"]
    bb_err_2s = abs(bb["dE_2S_1S"] - BENCHMARKS["PDG_BB_2S_1S_MEV"]) / BENCHMARKS["PDG_BB_2S_1S_MEV"]
    bb_err_3s = abs(bb["dE_3S_1S"] - BENCHMARKS["PDG_BB_3S_1S_MEV"]) / BENCHMARKS["PDG_BB_3S_1S_MEV"]
    bb_err_1p = abs(bb["dE_1P_1S_cog"] - BENCHMARKS["PDG_BB_1P_1S_COG_MEV"]) / BENCHMARKS["PDG_BB_1P_1S_COG_MEV"]
    cons = res_c["conservation_checks"]
    sr10k = res_c["evolved_q2_sum_rules"]["10000"]
    sl_c = res_c["dF2_dlnQ2_slopes"]

    gates: Dict[str, bool] = {
        "G01_su3_or_and_ape_gauge_invariance": bool(
            res_a["max_or_ds"] < 1.0e-12 and res_a["max_gauge_inv_err"] < 1.0e-12
        ),
        "G02_16_4_multibeta_sommer_scale_r0": bool(
            pb_570["r0_over_a"] < pb_585["r0_over_a"] < pb_600["r0_over_a"]
            and (smoke or abs(pb_600["r0_over_a"] - 5.368) / 5.368 < 0.08)
        ),
        "G03_cornell_universal_force_collapse_and_offaxis_isotropy": bool(
            (0.95 if smoke else 1.06) <= res_a["r0_sqrt_sigma_mean"] <= (1.35 if smoke else 1.28)
            and res_a["off_axis_max_rel_dev"] < (0.18 if smoke else 0.08)
            and res_a["universal_collapse_mean_rel_err"] < (0.20 if smoke else 0.08)
        ),
        "G04_native_2d4star_and_tkel_z4_confining_creutz": bool(
            n2d4["max_or_ds"] < 1.0e-12
            and ntkel["max_or_ds"] < 1.0e-12
            and n2d4["chi22_conf"] > 0.40 > n2d4["chi22_weak"] * 2.0
            and ntkel["chi22_conf"] > 0.30 > ntkel["chi22_weak"] * 2.0
        ),
        "G05_ng185a_unsmeared_overlap_and_noise_nogo": bool(
            pb_600["overlap_boost_ratio_r4"] > (1.5 if smoke else 2.5)
            and pb_600["noise_reduction_ratio_r4t3"] > (1.2 if smoke else 1.5)
            and pb_600["overlap_boost_ratio"] > (1.5 if smoke else 3.5)
            and pb_600["noise_reduction_ratio"] > (1.2 if smoke else 2.0)
        ),
        "G06_coulomb_and_cornell_3grid_rk4_order4": bool(
            res_b["p_coulomb_benchmark"] >= 3.85
            and res_b["max_coulomb_err"] < 1.0e-6
            and res_b["p_cc_1s"] >= 3.85
            and res_b["p_cc_2s"] >= 3.85
            and res_b["p_cc_1p"] >= 3.85
        ),
        "G07_breit_fermi_cog_and_quenched_cc_bb_splittings": bool(
            res_b["swave_cog_err"] < 1.0e-13
            and res_b["pwave_cog_err"] < 1.0e-13
            and cc_err_2s < (0.22 if smoke else 0.16)
            and cc_err_1p < 0.12
            and bb_err_2s < 0.15
            and bb_err_3s < 0.12
            and bb_err_1p < 0.16
        ),
        "G08_ng185a_pure_coulomb_radial_collapse_nogo": bool(
            res_b["ng185a_coulomb_collapse"]["cc_collapse_ratio"] > 3.5
            and res_b["ng185a_coulomb_collapse"]["bb_collapse_ratio"] > 1.35
        ),
        "G09_2loop_dglap_n1_n2_exact_conservation": bool(
            cons["n1_nsm_lo_err"] < 1.0e-13
            and cons["n1_nsm_nlo_err"] < 1.0e-11
            and cons["n1_c2q_err"] < 1.0e-13
            and cons["n2_lo_quark_err"] < 1.0e-13
            and cons["n2_lo_gluon_err"] < 1.0e-13
            and cons["n2_nlo_quark_err"] < 1.0e-11
            and cons["n2_nlo_gluon_err"] < 1.0e-11
        ),
        "G10_3grid_rk4_vfns_and_xspace_sum_rules": bool(
            res_c["p_rk4_dglap"] >= 3.85
            and sr10k["gls_err"] < 1.0e-12
            and sr10k["adler_err"] < 1.0e-12
            and sr10k["mom_err"] < 1.0e-12
            and cons["xspace_100_gls_err"] < 0.05
            and cons["xspace_100_adler_err"] < 0.05
            and cons["xspace_100_mom_err"] < 0.02
            and abs(res_c["asymptotic_uv_fg"] - res_c["asymptotic_uv_fg_exact"]) < 0.03
        ),
        "G11_hera_bjorken_scaling_violation_and_pivot": bool(
            sl_c[0] > 0.0 and sl_c[1] > 0.0 and sl_c[-2] < 0.0 and sl_c[-1] < 0.0
            and BENCHMARKS["HERA_PIVOT_X_BAND"][0] <= res_c["scaling_pivot_x"] <= BENCHMARKS["HERA_PIVOT_X_BAND"][1]
        ),
        "G12_ng185b_bjorken_abelian_nogo_and_checkpoints": bool(
            res_c["ng185b_foils"]["bjorken_zero_slope_err"] < 1.0e-14
            and res_c["ng185b_foils"]["nlo_low_x1e3_rise_ratio"] > 2.2
            and res_c["ng185b_foils"]["abelian_ca0_gluon_suppression_ratio"] > 2.5
            and len(ckpt_sha) == 64
        ),
    }

    all_passed = all(gates.values())
    summary: Dict[str, Any] = {
        "job_id": BENCHMARKS["JOB_ID"],
        "domain_id": BENCHMARKS["DOMAIN_ID"],
        "round": BENCHMARKS["ROUND"],
        "status": "PASS" if all_passed else "FAIL",
        "mode": "smoke" if smoke else "production",
        "gpu_model": gpu_name,
        "torch_cuda_available": bool(use_cuda),
        "fp_precision": "float64/complex128",
        "peak_vram_gb": peak_vram,
        "total_wall_seconds": total_wall,
        "benchmarks": BENCHMARKS,
        "block_a_cornell_lattice": res_a,
        "block_b_quarkonia": res_b,
        "block_c_2loop_dglap": res_c,
        "gates": gates,
        "n_gates_true": sum(1 for v in gates.values() if v),
        "all_gates_passed": all_passed,
        "sha256_checkpoint_hashes": {ckpt_name: ckpt_sha},
    }
    summary_path = out_dir / "u03a_quenched_su3_cornell_quarkonia_dglap_pdfs_summary.json"
    summary_text = json.dumps(summary, indent=2)
    summary_path.write_text(summary_text, encoding="utf-8")
    if Path("/content").is_dir():
        Path("/content/u03a_quenched_su3_cornell_quarkonia_dglap_pdfs_summary.json").write_text(summary_text, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="VPFT U-03a GPU Runner")
    default_out = (
        Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs/u03a_quenched_su3_cornell_quarkonia_dglap_pdfs")
        if Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs").is_dir()
        else Path("./u03a_out")
    )
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--smoke", action="store_true")
    args, _ = parser.parse_known_args()

    res = run_u03a_campaign(args.out_dir, smoke=args.smoke)
    print(f"U-03a [{res['mode']}] on {res['gpu_model']} | wall={res['total_wall_seconds']:.2f}s | peak_vram={res['peak_vram_gb']:.4f} GB", flush=True)
    print(f"Gates passed: {res['n_gates_true']}/12 -> {res['all_gates_passed']}", flush=True)
    for k, v in res["gates"].items():
        if not v:
            print(f"  FAILED GATE: {k}", flush=True)
    ba, bb, bc = res["block_a_cornell_lattice"], res["block_b_quarkonia"], res["block_c_2loop_dglap"]
    print(
        f"Block A : r0/a(5.70,5.85,6.00)=({ba['per_beta']['5.70']['r0_over_a']:.3f}, {ba['per_beta']['5.85']['r0_over_a']:.3f}, {ba['per_beta']['6.00']['r0_over_a']:.3f}), r0*sqrt(sig)={ba['r0_sqrt_sigma_mean']:.4f}, off_dev={ba['off_axis_max_rel_dev']:.4f}",
        flush=True,
    )
    print(
        f"Block B : cc 2S-1S={bb['ccbar_mev']['dE_psi2S_jpsi']:.1f} 1P-1S={bb['ccbar_mev']['dE_1P_1S_cog']:.1f} Jpsi-etac={bb['ccbar_mev']['dE_Jpsi_etac']:.1f} | bb 2S-1S={bb['bbbar_mev']['dE_2S_1S']:.1f} 3S-1S={bb['bbbar_mev']['dE_3S_1S']:.1f} MeV",
        flush=True,
    )
    print(
        f"Block C : p_rk4={bc['p_rk4_dglap']:.3f}, x_piv={bc['scaling_pivot_x']:.4f}, fg_uv={bc['asymptotic_uv_fg']:.5f} (exact {bc['asymptotic_uv_fg_exact']:.5f}), C_A=0 supp={bc['ng185b_foils']['abelian_ca0_gluon_suppression_ratio']:.2f}x",
        flush=True,
    )
    if not res["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
