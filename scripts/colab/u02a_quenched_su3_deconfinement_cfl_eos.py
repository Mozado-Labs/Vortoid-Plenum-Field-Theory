"""VPFT Track-1 Wave C #1 (`U-02a`, Round 132): Quenched SU(3)_c Thermal Deconfinement
(T_c / sqrt(sigma)) on 16^3 x N_t (N_t in {4, 6, 8}), VPFT Native 2D_4* & T_Kel x Z_4
Twisted-Z_3 Center Transitions, and Effective CFL Quark-Hadron Continuity Neutron-Star Match.

Standalone double-precision (`float64`/`complex128`) PyTorch CUDA runner with CPU NumPy
`--smoke` preflight compatibility and production Google Colab GPU mode (`L4`/`T4`).
Closes Track-1 Domain `U-02a` (`L3.2.7`–`L3.2.8`, `L5.3.5`, `L7.3.18` -> `L7.3.22` & `L7.3.22a_NOGO`):
  - Block A: Batched SU(3)_c Kennedy-Pendleton Cabibbo-Marinari Heatbath + exact
    microcanonical Overrelaxation on 16^3 x N_t (N_t in {4, 6, 8}) + N_t=4 3-volume FSS
    (L_s in {8, 12, 16}), multi-histogram log-sum-exp Ferrenberg-Swendsen beta_c(N_t),
    and NG-IV.184a fixed-beta N_t-cooling (N_t in {4, 6, 8, 12}) UV-temperature no-go.
  - Block B: Cold-start batched 16^4 spatial-APE smeared static potential aV(R,T) -> a*sqrt(sigma)
    and Sommer scale r_0/a at beta_c(N_t), 3-point continuum extrapolation (T_c/sqrt(sigma))_cont
    vs Boyd (1996) / LTW (2004) + Necco-Sommer cross-check, plus (3+1)D native VPFT
    2D_4* Symanzik and T_Kel x Z_4 exact twisted-Z_3 1-cocycle invariance & transitions.
  - Block C: Split-GL 3-flavor NJL/BCS CFL gap equation (8_A + 1_S), exact CFL charge
    neutrality (n_e = 0 for m_s^2/(4*mu_q) < Delta_CFL), MHT 8-gluon Meissner mass,
    u-space C^2 quintic-Hermite QHC-CFL crossover atop exact L7.3.18 (F-10) Step_Core &
    Gauss_Core Chebyshev branches, exact L7.3.18 7-component (s, ln P) RK4 TOV/Hinderer/Hartle
    solver matching PSR J0740+6620, PSR J0437-4715, GW170817, & Vela, and NG-IV.184b unpaired
    soft MIT bag Seidov collapse.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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


# =============================================================================
# 1. FROZEN METADATA & QUARANTINED EMPIRICAL / LATTICE BENCHMARKS
# =============================================================================
BENCHMARKS: Dict[str, Any] = {
    "JOB_ID": "u02a_quenched_su3_deconfinement_cfl_eos",
    "DOMAIN_ID": "U-02a",
    "ROUND": 132,
    "GIT_COMMIT_REF": "round132_u02a_quenched_su3_deconfinement_cfl_eos",
    "BOYD_1996_TC_OVER_SQRT_SIGMA": [0.629, 0.003],
    "BOYD_1996_BETA_C_NT4_INF": 5.6925,
    "BOYD_1996_BETA_C_NT6_INF": 5.8941,
    "BOYD_1996_BETA_C_NT8_INF": 6.0609,
    "LTW_2004_TC_OVER_SQRT_SIGMA": [0.646, 0.007],
    "NECCO_SOMMER_2002_R0_SQRT_SIGMA": 1.193,
    "HBAR_C_MEV_FM": 197.3269804,
    "M_N_MEV": 938.918,
    "N0_SAT_FM3": 0.16,
    "G_NEWTON_SI": 6.67430e-11,
    "C_LIGHT_SI": 299792458.0,
    "M_SUN_KG": 1.98847e30,
    "MEV_TO_JOULE": 1.602176634e-13,
    "P_CC_WS_MEV_FM3": 0.4446403616841386,
    "PSR_J0740_M_LOWER_MSUN": 2.08,
    "PSR_J0740_R_LOWER_KM": 11.41,
    "PSR_J0437_R1418_KM_BAND": [10.61, 12.31],
    "GW170817_LAMBDA14_LOWER": 70.0,
    "GW170817_LAMBDA14_UPPER": 580.0,
    "VELA_GLITCH_MIN_FRAC": 0.016,
}

# Exact 32-node Chebyshev tables exported from F-10 (L7.3.18) Drive checkpoint 1Ku4AY8NZi7m0XYDjymOq178nXxNiOchI
_F10_STEP_US: Tuple[float, ...] = (
    0.4400000000000004, 0.45580248395296374, 0.5030477809423175, 0.58125109028785,
    0.68960994020969, 0.8270124222746875, 0.9920486010815894, 1.1830249821062044,
    1.3979818892468865, 1.6347135737531995, 1.8907908481929556, 2.1635860132024862,
    2.4502998212379543, 2.7479902006431414, 3.0536024452859034, 3.3640005599767653,
    3.675999440023236, 3.986397554714096, 4.292009799356859, 4.589700178762047,
    4.876413986797514, 5.149209151807044, 5.405286426246802, 5.642018110753114,
    5.856975017893795, 6.047951398918411, 6.212987577725313, 6.3503900597903105,
    6.45874890971215, 6.5369522190576825, 6.584197516047037, 6.6,
)
_F10_STEP_E_KM2: Tuple[float, ...] = (
    8.837390988259638e-05, 9.156772336909366e-05, 0.0001011226406980038, 0.00011696135729722752,
    0.00013896675328005267, 0.00016700090768539437, 0.000200912848406574, 0.0002405262458599901,
    0.00028561045213945294, 0.0003359117949265904, 0.0003912399958375126, 0.0004515056719032158,
    0.0005166337030938754, 0.000586480103654001, 0.0006610393285534018, 0.0007404792805953675,
    0.000824621916031986, 0.0009126179898707083, 0.001003226009702336, 0.001095109994593967,
    0.0011869144914099722, 0.001277267834382739, 0.0013647851825059447, 0.0014480692889828257,
    0.0015257144187772987, 0.0015963302074756614, 0.0016585907679529217, 0.0017112937216138026,
    0.001753408382991277, 0.0017841053604440724, 0.0018027744087662323, 0.0018090398339271716,
)
_F10_STEP_P_KM2: Tuple[float, ...] = (
    5.391441248910123e-07, 5.680741481575353e-07, 6.651841048503768e-07, 8.786498225159471e-07,
    1.339296243556222e-06, 2.2393788684535706e-06, 3.80252560281338e-06, 6.1330571299998085e-06,
    9.34613207892866e-06, 1.4021135003745992e-05, 2.1378231146674698e-05, 3.269596158592147e-05,
    4.8519374967673306e-05, 6.993560980916084e-05, 0.00010082980649534808, 0.0001431023795209887,
    0.00019254228481185027, 0.00024403907000180967, 0.0002960001947358064, 0.0003485705972142456,
    0.0004019153556820966, 0.0004559900394332853, 0.0005104494410705474, 0.0005643858384035169,
    0.0006162485248698655, 0.0006641836886214478, 0.0007065886292862276, 0.0007424336958237304,
    0.0007711528607937993, 0.0007923033758395773, 0.0008053513019802988, 0.0008097751603199395,
)
_F10_GAUSS_E_KM2: Tuple[float, ...] = (
    8.851025697074773e-05, 9.171171286042823e-05, 0.00010128930355335559, 0.00011716408662541216,
    0.0001392151028573924, 0.0001672979498501855, 0.00020126176372876583, 0.00024092017134980809,
    0.00028600183324263713, 0.0003361898839436252, 0.00039125110832862733, 0.0004511137870822327,
    0.000515756153447053, 0.0005850582814125694, 0.0006589944289135652, 0.0007377115868346479,
    0.0008210482765262851, 0.0009082043494086713, 0.0009979805630540386, 0.0010890415455093133,
    0.0011799980480923372, 0.0012694507812287003, 0.0013560249953899718, 0.0014383676269359982,
    0.001515120623798544, 0.0015849182158761978, 0.0016464378830012762, 0.001698481325310129,
    0.0017400377444805918, 0.001770308881725612, 0.0017887122449374868, 0.001794887652987269,
)
_F10_GAUSS_P_KM2: Tuple[float, ...] = (
    6.156430043351121e-07, 6.443777840986269e-07, 7.374241073644767e-07, 9.348216569854763e-07,
    1.3606579817814975e-06, 2.216176207046725e-06, 3.7444557571488167e-06, 5.91749903110054e-06,
    8.661473972283587e-06, 1.2498306724726623e-05, 1.8911227142612515e-05, 2.9579071889044047e-05,
    4.5065286425417065e-05, 6.605620378563846e-05, 9.61624116036459e-05, 0.00013746469363372528,
    0.00018618576298517692, 0.0002374499794869803, 0.0002893665283436805, 0.0003414279046452191,
    0.000393405417497635, 0.00044550554262442257, 0.0004980709164568346, 0.0005507241970644916,
    0.0006017953337186719, 0.0006487777930073136, 0.0006895447647824205, 0.0007231723655490907,
    0.0007497085477371248, 0.000769300538895638, 0.0007815673535361795, 0.000785780179587969,
)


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


def _xp_mh(x: Any) -> Any:
    return x.mH if _is_torch(x) else np.swapaxes(x.conj(), -1, -2)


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
# 3. VECTORIZED SU(3) CABIBBO-MARINARI HEATBATH & EXACT OVERRELAXATION
# =============================================================================
def su3_project(m: Any) -> Any:
    """Exact Gram-Schmidt + exterior cross-product projection onto SU(3) (`(..., 3, 3)`)."""
    c0 = m[..., :, 0]
    c0 = c0 / _xp_clamp_min(_xp_norm_keep(c0, -1), 1.0e-30)
    c1 = m[..., :, 1] - _xp_sum_keep(c0.conj() * m[..., :, 1], -1) * c0
    c1 = c1 / _xp_clamp_min(_xp_norm_keep(c1, -1), 1.0e-30)
    c2 = torch.cross(c0.conj(), c1.conj(), dim=-1) if _is_torch(c0) else np.cross(c0.conj(), c1.conj(), axis=-1)
    c2 = c2 / _xp_clamp_min(_xp_norm_keep(c2, -1), 1.0e-30)
    return _xp_stack((c0, c1, c2), axis=-1)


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
    row0 = _xp_stack((r00, r01), axis=-1)
    row1 = _xp_stack((r10, r11), axis=-1)
    return _xp_stack((row0, row1), axis=-2)


def _kp_sample_x0(alpha: Any, rng_obj: Any, device: Any) -> Any:
    """Device-native K=12 multi-proposal Kennedy-Pendleton + small-alpha Creutz sampler."""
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
            (
                x0,
                rad * sinth * _xp_cos(phi),
                rad * sinth * _xp_sin(phi),
                rad * costh,
            ),
            axis=-1,
        )
        r_rel = _q4_to_su2(q_rel)
        v_mat = _q4_to_su2(vh)
        r2 = r_rel @ v_mat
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
        r_or = v_mat @ v_mat
        U_cur = _apply_su2_left(U_cur, r_or, p, q)
    return su3_project(U_cur)


# =============================================================================
# 4. BATCHED Z^4 HYPERCUBIC SOLVER & FERRENBERG-SWENDSEN MULTI-HISTOGRAM
# =============================================================================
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
            U_nu_p_mu = _xp_roll(U_nu, -1, ax_mu)
            U_mu_p_nu = _xp_roll(U_mu, -1, ax_nu)
            plaq = _mm3(_mm3(U_mu, U_nu_p_mu), _mm3(U_mu_p_nu, U_nu, adj_a=True, adj_b=True))
            tr_sum = tr_sum + _xp_sum(_xp_trace(plaq).real, (1, 2, 3, 4))
    mean_plaq = tr_sum / (3.0 * float(n_plaq))
    s_raw = -tr_sum / 3.0
    return s_raw, mean_plaq


def _z4_polyakov_stats(U: Any) -> Tuple[Any, Any]:
    nt = U.shape[1]
    U0 = U[:, :, :, :, :, 0]
    p_mat = U0[:, 0]
    for t in range(1, nt):
        p_mat = _mm3(p_mat, U0[:, t])
    p_loc = _xp_trace(p_mat) / 3.0
    p_vol = _xp_mean(p_loc, (1, 2, 3))
    abs_p = abs(p_vol) if not _is_torch(p_vol) else p_vol.abs()
    re_p3 = (p_vol * p_vol * p_vol).real
    return abs_p, re_p3


def _z4_sweep(U: Any, beta_vec: Any, cb_z4: Dict[str, Any], rng_obj: Any, device: Any, n_or: int) -> None:
    if device is not None and device.type == "cuda" and _HAS_CUPY:
        assert U.is_contiguous()
        k_z4 = _get_su3_cuda_kernels()["z4_slice"]
        b_sz = int(U.shape[0])
        U_links = U.view(b_sz, -1, 3, 3)
        n_links = int(cb_z4["n_links"])
        beta_c = beta_vec.contiguous()
        cb_z4["step_ctr"] = int(cb_z4.get("step_ctr", 0)) + 1
        step_base = int(cb_z4.get("seed_base", 13200)) * 1000003 + cb_z4["step_ctr"] * 1009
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
        w_sub = _z4_staples_slice(U_links, sl)
        U_links[:, tgt] = su3_cabibbo_marinari_hb(U_links[:, tgt], w_sub, b_expand, rng_obj, device)
    for _ in range(n_or):
        for sl in cb_z4["slices"]:
            tgt = sl["target"]
            w_sub = _z4_staples_slice(U_links, sl)
            U_links[:, tgt] = su3_cabibbo_marinari_or(U_links[:, tgt], w_sub)


def _make_z4_checkerboard(nt: int, ls: int, device: Any, seed: int = 13200) -> Dict[str, Any]:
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
            f1_l, f2_l, f3_l = [], [], []
            b1_l, b2_l, b3_l = [], [], []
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


def _init_z4_hot(b_sz: int, nt: int, ls: int, seed: int, device: Any) -> Any:
    rng = np.random.default_rng(seed)
    n_tot = b_sz * nt * ls * ls * ls * 4
    zr = rng.standard_normal((n_tot, 3, 3))
    zi = rng.standard_normal((n_tot, 3, 3))
    m = _xp_tensor(zr + 1j * zi, "c128", device)
    return su3_project(m).reshape(b_sz, nt, ls, ls, ls, 4, 3, 3)


def _init_z4_cold(b_sz: int, nt: int, ls: int, device: Any) -> Any:
    eye = np.eye(3, dtype=np.complex128)
    arr = np.broadcast_to(eye, (b_sz, nt, ls, ls, ls, 4, 3, 3)).copy()
    return _xp_tensor(arr, "c128", device)


def _ape_smear_spatial(U: Any, n_steps: int = 12, alpha_ape: float = 0.5) -> Any:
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
            U_next[:, :, :, :, :, mu] = su3_project(U_mu + (alpha_ape / 4.0) * stap_sum)
        U_sm = U_next
    return U_sm


def _measure_wilson_loops(U_sm: Any, r_max: int, t_max: int) -> np.ndarray:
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


def _logsumexp_np(a: np.ndarray, axis: Optional[int] = None) -> Any:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis) if axis is not None else float(res.item())


def ferrenberg_swendsen_chi(
    betas_sim: np.ndarray,
    s_raw_hist: np.ndarray,
    abs_p_hist: np.ndarray,
    vol_s: int,
    betas_grid: np.ndarray,
) -> Dict[str, Any]:
    b_cnt, n_m = s_raw_hist.shape
    s_all = s_raw_hist.reshape(-1)
    p_all = abs_p_hist.reshape(-1)
    s_shift = s_all - np.mean(s_all)

    f_k = np.zeros(b_cnt, dtype=np.float64)
    log_nm = math.log(float(n_m))
    for _ in range(400):
        arg = f_k[:, None] + log_nm - betas_sim[:, None] * s_shift[None, :]
        log_den = _logsumexp_np(arg, axis=0)
        f_new = np.empty(b_cnt, dtype=np.float64)
        for k in range(b_cnt):
            f_new[k] = -float(_logsumexp_np(-betas_sim[k] * s_shift - log_den))
        f_new -= f_new[0]
        if float(np.max(np.abs(f_new - f_k))) < 1.0e-11:
            f_k = f_new
            break
        f_k = f_new

    log_den = _logsumexp_np(f_k[:, None] + log_nm - betas_sim[:, None] * s_shift[None, :], axis=0)
    chi_grid = np.empty(len(betas_grid), dtype=np.float64)
    p_grid = np.empty(len(betas_grid), dtype=np.float64)
    p2_all = p_all * p_all
    for gi, bg in enumerate(betas_grid):
        lw = -bg * s_shift - log_den
        lw -= float(np.max(lw))
        w = np.exp(lw)
        w /= float(np.sum(w))
        mp = float(np.sum(w * p_all))
        mp2 = float(np.sum(w * p2_all))
        p_grid[gi] = mp
        chi_grid[gi] = float(vol_s) * max(0.0, mp2 - mp * mp)

    pk_idx = int(np.argmax(chi_grid))
    return {
        "beta_c": float(betas_grid[pk_idx]),
        "chi_max": float(chi_grid[pk_idx]),
        "p_at_beta_c": float(p_grid[pk_idx]),
        "betas_grid": [float(x) for x in betas_grid],
        "chi_grid": [float(x) for x in chi_grid],
    }


def _jackknife_beta_c(
    betas_sim: np.ndarray,
    s_raw_hist: np.ndarray,
    abs_p_hist: np.ndarray,
    vol_s: int,
    betas_grid: np.ndarray,
    n_blocks: int = 8,
) -> Tuple[float, float, Dict[str, Any]]:
    full = ferrenberg_swendsen_chi(betas_sim, s_raw_hist, abs_p_hist, vol_s, betas_grid)
    n_m = s_raw_hist.shape[1]
    blk = max(1, n_m // n_blocks)
    nb = n_m // blk
    ests = []
    for bi in range(nb):
        keep = np.ones(n_m, dtype=bool)
        keep[bi * blk : (bi + 1) * blk] = False
        sub = ferrenberg_swendsen_chi(betas_sim, s_raw_hist[:, keep], abs_p_hist[:, keep], vol_s, betas_grid)
        ests.append(sub["beta_c"])
    arr = np.array(ests, dtype=np.float64)
    se = math.sqrt((len(arr) - 1) / float(len(arr)) * float(np.sum((arr - np.mean(arr)) ** 2)))
    return float(full["beta_c"]), float(se), full


def run_z4_thermal_scan(
    nt: int,
    ls: int,
    betas: Sequence[float],
    n_therm: int,
    n_meas: int,
    stride: int,
    n_or: int,
    seed: int,
    device: Any,
    mixed_start: bool = True,
) -> Dict[str, Any]:
    betas_arr = np.array(betas, dtype=np.float64)
    b_sz = len(betas_arr)
    beta_vec = _xp_tensor(betas_arr, "f64", device)
    par_masks = _make_z4_checkerboard(nt, ls, device, seed=seed)
    rng_obj = _make_rng(seed, device)
    U = _init_z4_hot(b_sz, nt, ls, seed, device)
    if mixed_start:
        # Upper chains above critical quantile 0.60 initialized cold to avoid trapping median beta
        U_cold = _init_z4_cold(b_sz, nt, ls, device)
        hi_mask = betas_arr > float(np.quantile(betas_arr, 0.60))
        for bi_m, is_c in enumerate(hi_mask):
            if is_c:
                U[bi_m] = U_cold[bi_m]

    s0_t, _ = _z4_action_and_plaq(U, device)
    sl0 = par_masks["slices"][0]
    U_links = U.reshape(U.shape[0], -1, 3, 3)
    w0_sub = _z4_staples_slice(U_links, sl0)
    u0_orig = _xp_clone(U_links[:, sl0["target"]])
    u0_or = su3_cabibbo_marinari_or(u0_orig, w0_sub)
    U_test = _xp_clone(U)
    U_test.reshape(U_test.shape[0], -1, 3, 3)[:, sl0["target"]] = u0_or
    s1_t, _ = _z4_action_and_plaq(U_test, device)
    max_or_ds = float(np.max(np.abs(_xp_to_np(beta_vec * (s1_t - s0_t)))))

    if device is not None and device.type == "cuda" and _HAS_CUPY:
        U_cu = _xp_clone(U).contiguous()
        U_cu_links = U_cu.view(b_sz, -1, 3, 3)
        k_z4 = _get_su3_cuda_kernels()["z4_slice"]
        n_links = int(par_masks["n_links"])
        n_half = int(sl0["target"].shape[0])
        beta_c = beta_vec.contiguous()
        grid = ((b_sz * n_half + 127) // 128,)
        with cp.cuda.ExternalStream(int(torch.cuda.current_stream().cuda_stream)):
            k_z4(
                grid,
                (128,),
                (
                    U_cu_links.data_ptr(),
                    sl0["target"].data_ptr(),
                    sl0["fwd1"].data_ptr(),
                    sl0["fwd2"].data_ptr(),
                    sl0["fwd3"].data_ptr(),
                    sl0["bwd1"].data_ptr(),
                    sl0["bwd2"].data_ptr(),
                    sl0["bwd3"].data_ptr(),
                    beta_c.data_ptr(),
                    np.int32(n_links),
                    np.int32(n_half),
                    np.int32(b_sz),
                    np.int32(1),
                    np.uint64(seed),
                ),
            )
        s1_cu, _ = _z4_action_and_plaq(U_cu, device)
        max_or_ds = max(max_or_ds, float(np.max(np.abs(_xp_to_np(beta_vec * (s1_cu - s0_t))))))

    dw = (u0_or - u0_orig) @ w0_sub
    ds_analytic = -(1.0 / 3.0) * _xp_sum(_xp_trace(dw).real, 1)
    max_staple_err = float(np.max(np.abs(_xp_to_np((s1_t - s0_t) - ds_analytic))))

    g_rng = _init_z4_hot(1, nt, ls, seed + 77, device)[0, :, :, :, :, 0]
    U_g = _xp_clone(U)
    for mu in range(4):
        g_next = _xp_roll(g_rng, -1, mu)
        U_g[:, :, :, :, :, mu] = (g_rng[None] @ U[:, :, :, :, :, mu]) @ _xp_mh(g_next)[None]
    s_g, _ = _z4_action_and_plaq(U_g, device)
    max_gauge_inv_err = float(np.max(np.abs(_xp_to_np(s_g - s0_t))))

    smoke_run = (n_meas < 50)
    for ti in range(n_therm):
        _z4_sweep(U, beta_vec, par_masks, rng_obj, device, n_or)
        if not smoke_run and (ti + 1) % 60 == 0:
            print(f"  [Z^4 Nt={nt} Ls={ls}] therm {ti + 1}/{n_therm}...", flush=True)

    s_raw_hist = np.empty((b_sz, n_meas), dtype=np.float64)
    abs_p_hist = np.empty((b_sz, n_meas), dtype=np.float64)
    re_p3_hist = np.empty((b_sz, n_meas), dtype=np.float64)
    plaq_hist = np.empty((b_sz, n_meas), dtype=np.float64)

    for mi in range(n_meas):
        for _ in range(stride):
            _z4_sweep(U, beta_vec, par_masks, rng_obj, device, n_or)
        s_raw, plaq = _z4_action_and_plaq(U, device)
        ap, rp3 = _z4_polyakov_stats(U)
        s_raw_hist[:, mi] = _xp_to_np(s_raw)
        plaq_hist[:, mi] = _xp_to_np(plaq)
        abs_p_hist[:, mi] = _xp_to_np(ap)
        re_p3_hist[:, mi] = _xp_to_np(rp3)
        if not smoke_run and (mi + 1) % 80 == 0:
            print(f"  [Z^4 Nt={nt} Ls={ls}] meas {mi + 1}/{n_meas}...", flush=True)

    vol_s = ls ** 3
    p_mean = np.mean(abs_p_hist, axis=1)
    p2_mean = np.mean(abs_p_hist ** 2, axis=1)
    chi_raw = float(vol_s) * np.maximum(0.0, p2_mean - p_mean ** 2)
    cos3 = np.mean(re_p3_hist, axis=1) / np.maximum(1.0e-12, np.mean(abs_p_hist ** 3, axis=1))
    plaq_mean = np.mean(plaq_hist, axis=1)

    betas_grid = np.linspace(float(betas_arr[0]), float(betas_arr[-1]), 301)
    beta_c, beta_c_se, fs = _jackknife_beta_c(
        betas_arr, s_raw_hist, abs_p_hist, vol_s, betas_grid, n_blocks=8
    )

    return {
        "nt": nt,
        "ls": ls,
        "vol_s": vol_s,
        "betas": [float(x) for x in betas_arr],
        "beta_c": beta_c,
        "beta_c_se": beta_c_se,
        "chi_max_fs": fs["chi_max"],
        "chi_raw_max": float(np.max(chi_raw)),
        "p_mean": [float(x) for x in p_mean],
        "chi_raw": [float(x) for x in chi_raw],
        "cos3_theta": [float(x) for x in cos3],
        "plaq_mean": [float(x) for x in plaq_mean],
        "max_or_ds": max_or_ds,
        "max_staple_err": max_staple_err,
        "max_gauge_inv_err": max_gauge_inv_err,
        "fs_curve": fs,
    }


def run_block_a(smoke: bool, device: Any) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if smoke:
        betas_4 = [5.48, 5.62, 5.69, 5.78, 6.02]
        betas_6 = [5.76, 5.83, 5.88, 5.91, 5.94]
        betas_8 = [5.96, 6.01, 6.05, 6.08, 6.10]
        ls_main = 4
        fss_sizes = (4, 6)
        n_therm, n_meas, stride, n_or = 24, 24, 1, 2
    else:
        betas_4 = [5.650, 5.672, 5.683, 5.689, 5.693, 5.698, 5.706, 5.718, 5.736]
        betas_6 = [5.850, 5.870, 5.882, 5.889, 5.894, 5.900, 5.909, 5.922, 5.940]
        betas_8 = [6.010, 6.032, 6.046, 6.054, 6.060, 6.067, 6.078, 6.093, 6.112]
        ls_main = 16
        fss_sizes = (8, 12, 16)
        n_therm, n_meas, stride, n_or = 140, 180, 2, 3

    print(f"[Block A] Running Nt=4 on Ls={ls_main} ({len(betas_4)} chains)...", flush=True)
    scan_nt4 = run_z4_thermal_scan(4, ls_main, betas_4, n_therm, n_meas, stride, n_or, 13201, device)
    print(f"[Block A] Nt=4 done: beta_c={scan_nt4['beta_c']:.4f}. Running Nt=6...", flush=True)
    scan_nt6 = run_z4_thermal_scan(6, ls_main, betas_6, n_therm, n_meas, stride, n_or, 13202, device)
    print(f"[Block A] Nt=6 done: beta_c={scan_nt6['beta_c']:.4f}. Running Nt=8...", flush=True)
    scan_nt8 = run_z4_thermal_scan(8, ls_main, betas_8, n_therm, n_meas, stride, n_or, 13203, device)
    print(f"[Block A] Nt=8 done: beta_c={scan_nt8['beta_c']:.4f}. Running FSS & NG-IV.184a...", flush=True)

    fss_runs: Dict[str, Dict[str, Any]] = {str(ls_main): scan_nt4}
    for ls_f in fss_sizes:
        if ls_f != ls_main:
            fss_runs[str(ls_f)] = run_z4_thermal_scan(
                4, ls_f, betas_4, n_therm, n_meas, stride, n_or, 13210 + ls_f, device
            )
            if not smoke:
                print(
                    f"  [Block A] FSS Ls={ls_f} done (chi_max={fss_runs[str(ls_f)]['chi_max_fs']:.4f})",
                    flush=True,
                )
    ls_sorted = sorted(fss_sizes)
    chi_peaks = [fss_runs[str(l)]["chi_max_fs"] for l in ls_sorted]
    p_fss = math.log(chi_peaks[-1] / max(1.0e-12, chi_peaks[0])) / math.log(
        float(ls_sorted[-1]) / float(ls_sorted[0])
    )

    ls_nogo = 4 if smoke else 12
    nt_nogo_list = (4, 6, 8, 12)
    nogo_fixed_beta = 5.894
    nogo_records: Dict[str, Dict[str, float]] = {}
    for idx_nt, nt_val in enumerate(nt_nogo_list):
        beta_t = _xp_tensor([nogo_fixed_beta], "f64", device)
        par_m = _make_z4_checkerboard(nt_val, ls_nogo, device)
        rng_obj = _make_rng(13240 + idx_nt, device)
        U_n = _init_z4_hot(1, nt_val, ls_nogo, 13240 + idx_nt, device)
        nt_th = 16 if smoke else 80
        nt_me = 20 if smoke else 100
        for _ in range(nt_th):
            _z4_sweep(U_n, beta_t, par_m, rng_obj, device, n_or)
        aps, rp3s = [], []
        for _ in range(nt_me):
            for _ in range(stride):
                _z4_sweep(U_n, beta_t, par_m, rng_obj, device, n_or)
            ap, rp3 = _z4_polyakov_stats(U_n)
            aps.append(float(_xp_to_np(ap)[0]))
            rp3s.append(float(_xp_to_np(rp3)[0]))
        ap_arr = np.array(aps)
        rp3_arr = np.array(rp3s)
        nogo_records[str(nt_val)] = {
            "abs_P_mean": float(np.mean(ap_arr)),
            "abs_P_se": float(np.std(ap_arr, ddof=1) / math.sqrt(len(ap_arr))),
            "cos3_theta": float(np.mean(rp3_arr) / max(1.0e-12, np.mean(ap_arr ** 3))),
            "chi_P": float(ls_nogo ** 3) * float(np.var(ap_arr)),
        }
        if not smoke:
            print(
                f"  [Block A] NG-IV.184a Nt={nt_val} done (|P|={nogo_records[str(nt_val)]['abs_P_mean']:.4f})",
                flush=True,
            )

    # Weyl 1-plaquette reference at beta = 2.0
    beta_w = 2.0
    t_grid = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    t1, t2 = np.meshgrid(t_grid, t_grid, indexing="ij")
    t3 = -(t1 + t2)
    vand = (
        64.0
        * (np.sin(0.5 * (t1 - t2)) ** 2)
        * (np.sin(0.5 * (t2 - t3)) ** 2)
        * (np.sin(0.5 * (t3 - t1)) ** 2)
    )
    boltz = np.exp((beta_w / 3.0) * (np.cos(t1) + np.cos(t2) + np.cos(t3)))
    chi3 = np.exp(1j * t1) + np.exp(1j * t2) + np.exp(1j * t3)
    weyl_u3_exact = float((np.sum(vand * boltz * chi3) / (3.0 * np.sum(vand * boltz))).real)

    rng_w = _make_rng(13299, device)
    Uw = _init_z4_hot(1, 4, 4, 13299, device)
    bw_t = _xp_tensor([beta_w], "f64", device)
    pm_w = _make_z4_checkerboard(4, 4, device)
    for _ in range(12):
        _z4_sweep(Uw, bw_t, pm_w, rng_w, device, 1)
    pl_vals = []
    for _ in range(18):
        _z4_sweep(Uw, bw_t, pm_w, rng_w, device, 1)
        _, pw = _z4_action_and_plaq(Uw, device)
        pl_vals.append(float(_xp_to_np(pw)[0]))
    mc_plaq_b2 = float(np.mean(pl_vals))

    wall = time.perf_counter() - t0
    print(f"[Block A] Finished in {wall:.2f}s.", flush=True)
    return {
        "wall_seconds": wall,
        "ls_main": ls_main,
        "scan_nt4": scan_nt4,
        "scan_nt6": scan_nt6,
        "scan_nt8": scan_nt8,
        "fss_nt4": {
            "ls_list": list(ls_sorted),
            "chi_max_list": [float(c) for c in chi_peaks],
            "p_fss": float(p_fss),
        },
        "ng184a_fixed_beta_5894": nogo_records,
        "weyl_1plaq_b2": weyl_u3_exact,
        "mc_4to4_b2_plaq": mc_plaq_b2,
        "max_or_ds": max(scan_nt4["max_or_ds"], scan_nt6["max_or_ds"], scan_nt8["max_or_ds"]),
        "max_staple_err": max(
            scan_nt4["max_staple_err"], scan_nt6["max_staple_err"], scan_nt8["max_staple_err"]
        ),
        "max_gauge_inv_err": max(
            scan_nt4["max_gauge_inv_err"],
            scan_nt6["max_gauge_inv_err"],
            scan_nt8["max_gauge_inv_err"],
        ),
    }


# =============================================================================
# 5. BLOCK B: 16^4 SCALE SETTING + 2D_4* & T_Kel x Z_4 COCYCLE TRANSITIONS
# =============================================================================
def _necco_sommer_a_over_r0(beta: float) -> float:
    x = beta - 6.0
    return math.exp(-1.6804 - 1.7331 * x + 0.7849 * x * x - 0.4428 * x * x * x)


def run_scale_setting_16_4(betas: Sequence[float], smoke: bool, device: Any) -> Dict[str, Any]:
    b_arr = np.array(betas, dtype=np.float64)
    b_sz = len(b_arr)
    beta_vec = _xp_tensor(b_arr, "f64", device)

    if smoke:
        l_box = 6
        r_max, t_max = 3, 3
        n_therm, n_meas, stride, n_or, n_ape = 24, 24, 1, 2, 8
    else:
        l_box = 16
        r_max, t_max = 5, 5
        n_therm, n_meas, stride, n_or, n_ape = 130, 90, 3, 3, 15

    par_masks = _make_z4_checkerboard(l_box, l_box, device, seed=13250)
    rng_obj = _make_rng(13250, device)
    U = _init_z4_hot(b_sz, l_box, l_box, 13251, device) if smoke else _init_z4_cold(b_sz, l_box, l_box, device)

    for ti in range(n_therm):
        _z4_sweep(U, beta_vec, par_masks, rng_obj, device, n_or)
        if not smoke and (ti + 1) == n_therm // 2:
            print(f"  [Scale 16^4] therm {ti + 1}/{n_therm}...", flush=True)

    w_hist = np.empty((n_meas, b_sz, r_max, t_max), dtype=np.float64)
    for mi in range(n_meas):
        for _ in range(stride):
            _z4_sweep(U, beta_vec, par_masks, rng_obj, device, n_or)
        U_sm = _ape_smear_spatial(U, n_steps=n_ape, alpha_ape=0.5)
        w_hist[mi] = _measure_wilson_loops(U_sm, r_max, t_max)
        if not smoke and (mi + 1) % 70 == 0:
            print(f"  [Scale 16^4] meas {mi + 1}/{n_meas}...", flush=True)

    n_blk = 6 if smoke else 10
    blk_sz = max(1, n_meas // n_blk)
    nb = n_meas // blk_sz

    def _fit_sigma_from_w(w_mean: np.ndarray, b_idx: int) -> Tuple[float, float, float, List[float]]:
        av_list: List[float] = []
        r_vals = np.arange(1, r_max + 1, dtype=np.float64)
        for r_i in range(r_max):
            # Plateau T in {1..t_max-2} (idx 1 = T=2->3, idx 2 = T=3->4)
            t_indices = [1] if smoke else [1, 2]
            effs = []
            for t_i in t_indices:
                w1 = max(1.0e-15, float(w_mean[b_idx, r_i, t_i]))
                w2 = max(1.0e-15, float(w_mean[b_idx, r_i, t_i + 1]))
                effs.append(math.log(w1 / w2))
            av_list.append(float(np.mean(effs)))
        av = np.array(av_list, dtype=np.float64)
        gamma = 0.285
        r_fit = r_vals
        y_fit = av + gamma / r_fit
        a_mat = np.column_stack([np.ones_like(r_fit), r_fit])
        _, sig_a2 = np.linalg.lstsq(a_mat, y_fit, rcond=None)[0]
        sig_a2 = max(1.0e-6, float(sig_a2))
        a_sqrt_sig = math.sqrt(sig_a2)
        r0_over_a = math.sqrt(max(1.0e-3, (1.65 - gamma) / sig_a2))
        return a_sqrt_sig, float(sig_a2), r0_over_a, [float(v) for v in av]

    w_full = np.mean(w_hist, axis=0)
    results_per_beta: Dict[str, Dict[str, Any]] = {}
    nt_list = [4, 6, 8]
    a_sqrt_sig_list: List[float] = []
    tc_over_sig_list: List[float] = []
    tc_over_sig_se_list: List[float] = []
    ns_tc_list: List[float] = []

    for bi, (nt_val, beta_val) in enumerate(zip(nt_list, b_arr)):
        asig, siga2, r0_a, av_vec = _fit_sigma_from_w(w_full, bi)
        jk_vals = []
        for k in range(nb):
            keep = np.ones(n_meas, dtype=bool)
            keep[k * blk_sz : (k + 1) * blk_sz] = False
            w_jk = np.mean(w_hist[keep], axis=0)
            asig_j, _, _, _ = _fit_sigma_from_w(w_jk, bi)
            jk_vals.append(asig_j)
        jk_arr = np.array(jk_vals, dtype=np.float64)
        se_asig = math.sqrt((nb - 1) / float(nb) * float(np.sum((jk_arr - np.mean(jk_arr)) ** 2)))
        tc_sig = 1.0 / (float(nt_val) * asig)
        tc_sig_se = tc_sig * (se_asig / max(1.0e-12, asig))

        a_r0_ns = _necco_sommer_a_over_r0(float(beta_val))
        asig_ns = BENCHMARKS["NECCO_SOMMER_2002_R0_SQRT_SIGMA"] * a_r0_ns
        tc_sig_ns = 1.0 / (float(nt_val) * asig_ns)

        a_sqrt_sig_list.append(asig)
        tc_over_sig_list.append(tc_sig)
        tc_over_sig_se_list.append(tc_sig_se)
        ns_tc_list.append(tc_sig_ns)

        results_per_beta[str(nt_val)] = {
            "beta_c": float(beta_val),
            "a_sqrt_sigma": asig,
            "a_sqrt_sigma_se": se_asig,
            "sigma_a2": siga2,
            "r0_over_a": r0_a,
            "ns_r0_over_a": 1.0 / a_r0_ns,
            "a_V_R": av_vec,
            "tc_over_sqrt_sigma": tc_sig,
            "tc_over_sqrt_sigma_se": tc_sig_se,
            "tc_over_sqrt_sigma_ns": tc_sig_ns,
        }

    x_inv_nt2 = np.array([1.0 / float(nt * nt) for nt in nt_list], dtype=np.float64)
    y_tc = np.array(tc_over_sig_list, dtype=np.float64)
    w_tc = 1.0 / np.maximum(1.0e-6, np.array(tc_over_sig_se_list) ** 2)
    X_mat = np.column_stack([np.ones_like(x_inv_nt2), x_inv_nt2])
    XtWX = X_mat.T @ (w_tc[:, None] * X_mat)
    XtWy = X_mat.T @ (w_tc * y_tc)
    cov = np.linalg.inv(XtWX)
    coef = cov @ XtWy
    tc_cont_lat = float(coef[0])
    tc_cont_se = float(math.sqrt(max(1.0e-12, cov[0, 0])))
    tc_cont_ns = float(np.linalg.lstsq(X_mat, np.array(ns_tc_list, dtype=np.float64), rcond=None)[0][0])

    return {
        "l_box": l_box,
        "r_max": r_max,
        "t_max": t_max,
        "per_nt": results_per_beta,
        "a_sqrt_sigma_list": a_sqrt_sig_list,
        "tc_over_sqrt_sigma_list": tc_over_sig_list,
        "tc_over_sqrt_sigma_cont_lat": tc_cont_lat,
        "tc_over_sqrt_sigma_cont_se": tc_cont_se,
        "tc_over_sqrt_sigma_cont_ns": tc_cont_ns,
    }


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
        l_t = _xp_tensor([loop_links[i] for i in idxs], "i64", device)
        s_t = _xp_tensor([loop_signs[i] for i in idxs], "i8", device)
        w_t = _xp_tensor([loop_weights[i] for i in idxs], "f64", device)
        loops_by_len[k_len] = {"links": l_t, "signs": s_t, "weights": w_t}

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


def _generic_sweep(U: Any, beta_vec: Any, cpx: Dict[str, Any], rng_obj: Any, device: Any, n_or: int) -> None:
    if device is not None and device.type == "cuda" and _HAS_CUPY:
        kerns = _get_su3_cuda_kernels()
        km = kerns["cm_batch"]
        b_sz = int(U.shape[0])
        beta_c = beta_vec.contiguous()
        cpx["step_ctr"] = int(cpx.get("step_ctr", 0)) + 1
        base_seed = np.uint64(1329000 + int(cpx["n_links"]) + cpx["step_ctr"] * 1009)
        stream_ptr = int(torch.cuda.current_stream().cuda_stream)
        with cp.cuda.ExternalStream(stream_ptr):
            for bi, cb in enumerate(cpx["compiled_batches"]):
                l_idx = cb["links"]
                n_sub = int(l_idx.shape[0])
                u_tmp = U[:, l_idx].contiguous()
                w_tmp = _generic_staples(U, cb).contiguous()
                grid = ((b_sz * n_sub + 127) // 128,)
                km(
                    grid,
                    (128,),
                    (
                        u_tmp.data_ptr(),
                        w_tmp.data_ptr(),
                        beta_c.data_ptr(),
                        np.int32(n_sub),
                        np.int32(b_sz),
                        np.int32(0),
                        np.uint64(int(base_seed) + bi * 37),
                    ),
                )
                U[:, l_idx] = u_tmp
            for oi in range(n_or):
                for bi, cb in enumerate(cpx["compiled_batches"]):
                    l_idx = cb["links"]
                    n_sub = int(l_idx.shape[0])
                    u_tmp = U[:, l_idx].contiguous()
                    w_tmp = _generic_staples(U, cb).contiguous()
                    grid = ((b_sz * n_sub + 127) // 128,)
                    km(
                        grid,
                        (128,),
                        (
                            u_tmp.data_ptr(),
                            w_tmp.data_ptr(),
                            beta_c.data_ptr(),
                            np.int32(n_sub),
                            np.int32(b_sz),
                            np.int32(1),
                            np.uint64(int(base_seed) + 500 + oi * 100 + bi),
                        ),
                    )
                    U[:, l_idx] = u_tmp
        return

    b_expand = beta_vec[:, None]
    for cb in cpx["compiled_batches"]:
        l_idx = cb["links"]
        W_sub = _generic_staples(U, cb)
        U[:, l_idx] = su3_cabibbo_marinari_hb(U[:, l_idx], W_sub, b_expand, rng_obj, device)
    for _ in range(n_or):
        for cb in cpx["compiled_batches"]:
            l_idx = cb["links"]
            W_sub = _generic_staples(U, cb)
            U[:, l_idx] = su3_cabibbo_marinari_or(U[:, l_idx], W_sub)


def _build_2d4star_thermal_su3(lt: int, ls: int, device: Any) -> Dict[str, Any]:
    v0 = [(2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2)]
    v_h = [(1, s1, s2, s3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    pos_bonds = v0 + v_h

    all_vecs: List[Tuple[int, int, int, int]] = []
    bond_to_signed: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}
    for bi, v in enumerate(pos_bonds):
        nv = (-v[0], -v[1], -v[2], -v[3])
        all_vecs.append(v)
        all_vecs.append(nv)
        bond_to_signed[v] = (bi, 1)
        bond_to_signed[nv] = (bi, -1)
    set_vecs = set(all_vecs)

    a_mat = np.array(
        [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [1, 1, 1, 1]],
        dtype=np.float64,
    ).T
    a_inv = np.linalg.inv(a_mat)

    def _v2dp(vec: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        r = np.rint(a_inv @ np.array(vec, dtype=np.float64)).astype(int)
        return (int(r[0]), int(r[1]), int(r[2]), int(r[3]))

    seen_tri = set()
    triangles = []
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2 and u < v:
                diff = (v[0] - u[0], v[1] - u[1], v[2] - u[2], v[3] - u[3])
                if diff in set_vecs:
                    pts = [(0, 0, 0, 0), u, v]
                    m0 = min(pts)
                    canon = tuple(sorted((p[0] - m0[0], p[1] - m0[1], p[2] - m0[2], p[3] - m0[3]) for p in pts))
                    if canon not in seen_tri:
                        seen_tri.add(canon)
                        triangles.append((u, v, diff))

    seen_rho = set()
    rhombi = []
    for u in all_vecs:
        for v in all_vecs:
            if sum(u[m] * v[m] for m in range(4)) == 2:
                k1 = tuple(sorted([u, v]))
                k2 = tuple(sorted([(-u[0], -u[1], -u[2], -u[3]), (-v[0], -v[1], -v[2], -v[3])]))
                key = min(k1, k2)
                if key not in seen_rho:
                    seen_rho.add(key)
                    rhombi.append((key[0], key[1]))

    tri_spec = []
    for u, v, diff in triangles:
        segs = (((0, 0, 0, 0), u), (u, diff), (v, (-v[0], -v[1], -v[2], -v[3])))
        el = []
        for st, vec in segs:
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else (st[0] + vec[0], st[1] + vec[1], st[2] + vec[2], st[3] + vec[3])
            el.append((_v2dp(base), bi, sgn))
        tri_spec.append(el)

    rho_spec = []
    for u, v in rhombi:
        uv = (u[0] + v[0], u[1] + v[1], u[2] + v[2], u[3] + v[3])
        segs = (
            ((0, 0, 0, 0), u),
            (u, v),
            (uv, (-u[0], -u[1], -u[2], -u[3])),
            (v, (-v[0], -v[1], -v[2], -v[3])),
        )
        el = []
        for st, vec in segs:
            bi, sgn = bond_to_signed[vec]
            base = st if sgn == 1 else (st[0] + vec[0], st[1] + vec[1], st[2] + vec[2], st[3] + vec[3])
            el.append((_v2dp(base), bi, sgn))
        rho_spec.append(el)

    n_v = lt * (ls ** 3)
    n_links = n_v * 12

    def _sidx(c0: int, c1: int, c2: int, c3: int) -> int:
        return (((c0 % lt) * ls + (c1 % ls)) * ls + (c2 % ls)) * ls + (c3 % ls)

    bond_dp = [_v2dp(v) for v in pos_bonds]
    twist_exp = np.zeros(n_links, dtype=np.int8)
    for c0, c1, c2, c3 in product(range(lt), range(ls), range(ls), range(ls)):
        si = _sidx(c0, c1, c2, c3)
        for bi, dp in enumerate(bond_dp):
            twist_exp[si * 12 + bi] = (c0 + dp[0]) // lt

    loop_links: List[List[int]] = []
    loop_signs: List[List[int]] = []
    loop_weights: List[float] = []
    for c0, c1, c2, c3 in product(range(lt), range(ls), range(ls), range(ls)):
        for spec_list, w_p in ((tri_spec, 1.0), (rho_spec, -1.0 / 12.0)):
            for el in spec_list:
                lp = [_sidx(c0 + dp[0], c1 + dp[1], c2 + dp[2], c3 + dp[3]) * 12 + bi for dp, bi, _ in el]
                sg = [int(sgn) for _, _, sgn in el]
                loop_links.append(lp)
                loop_signs.append(sg)
                loop_weights.append(w_p)

    cpx = _build_generic_plaquette_complex(n_links, loop_links, loop_signs, loop_weights, device)
    n_s = ls ** 3
    poly_links = np.empty((n_s, lt), dtype=np.int64)
    for s_idx, (c1, c2, c3) in enumerate(product(range(ls), range(ls), range(ls))):
        for t in range(lt):
            poly_links[s_idx, t] = _sidx(t, c1, c2, c3) * 12 + 0

    cpx["twist_exp"] = _xp_tensor(twist_exp, "i8", device)
    cpx["poly_links"] = _xp_tensor(poly_links, "i64", device)
    return cpx


def _build_tkel_z4_thermal_su3(n_rep: int, lt: int, device: Any) -> Dict[str, Any]:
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
        n = np.array(normal, dtype=float)
        n /= np.linalg.norm(n)
        e1 = (arr[0] - fc) / np.linalg.norm(arr[0] - fc)
        e2 = np.cross(n, e1)
        angles = [math.atan2(float(np.dot(v - fc, e2)), float(np.dot(v - fc, e1))) for v in arr]
        return [fverts[int(i)] for i in np.argsort(angles)]

    vert_set = set()
    edge_set = set()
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
                nrm = [0.0, 0.0, 0.0]
                nrm[ax] = float(sgn)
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

    verts_s = sorted(vert_set)
    edges_s = sorted(edge_set)
    v_idx = {v: i for i, v in enumerate(verts_s)}
    e_idx = {e: i for i, e in enumerate(edges_s)}
    n_vs, n_es = len(verts_s), len(edges_s)

    n_sp_links = n_es * lt
    n_links = n_sp_links + n_vs * lt

    def _sp_lidx(ei: int, t: int) -> int:
        return (t % lt) * n_es + ei

    def _tp_lidx(vi: int, t: int) -> int:
        return n_sp_links + (t % lt) * n_vs + vi

    loop_links: List[List[int]] = []
    loop_signs: List[List[int]] = []
    loop_weights: List[float] = []
    w_sq, w_hex, w_ts = 16.0 / 11.0, 8.0 / 11.0, 1.0

    for fk in sorted(face_map.keys(), key=lambda fs: sorted(fs)):
        ftype, mcyc = face_map[fk]
        wt = w_sq if ftype == "sq" else w_hex
        m = len(mcyc)
        edge_seq, sign_seq = [], []
        for k in range(m):
            u, w = mcyc[k], mcyc[(k + 1) % m]
            if u < w:
                edge_seq.append(e_idx[(u, w)])
                sign_seq.append(1)
            else:
                edge_seq.append(e_idx[(w, u)])
                sign_seq.append(-1)
        for t in range(lt):
            loop_links.append([_sp_lidx(ei, t) for ei in edge_seq])
            loop_signs.append(sign_seq)
            loop_weights.append(wt)

    for ei, (u, w) in enumerate(edges_s):
        iu, iw = v_idx[u], v_idx[w]
        for t in range(lt):
            lp = [_sp_lidx(ei, t), _tp_lidx(iw, t), _sp_lidx(ei, (t + 1) % lt), _tp_lidx(iu, t)]
            sg = [1, 1, -1, -1]
            loop_links.append(lp)
            loop_signs.append(sg)
            loop_weights.append(w_ts)

    cpx = _build_generic_plaquette_complex(n_links, loop_links, loop_signs, loop_weights, device)

    twist_exp = np.zeros(n_links, dtype=np.int8)
    for vi in range(n_vs):
        twist_exp[_tp_lidx(vi, lt - 1)] = 1

    poly_links = np.empty((n_vs, lt), dtype=np.int64)
    for vi in range(n_vs):
        for t in range(lt):
            poly_links[vi, t] = _tp_lidx(vi, t)

    cpx["twist_exp"] = _xp_tensor(twist_exp, "i8", device)
    cpx["poly_links"] = _xp_tensor(poly_links, "i64", device)
    cpx["n_vs"] = n_vs
    cpx["n_es"] = n_es
    return cpx


def _run_generic_z3_cocycle_and_transition(
    cpx: Dict[str, Any],
    betas: Sequence[float],
    n_therm: int,
    n_meas: int,
    stride: int,
    n_or: int,
    seed: int,
    device: Any,
) -> Dict[str, Any]:
    n_links = cpx["n_links"]
    betas_arr = np.array(betas, dtype=np.float64)
    b_sz = len(betas_arr)
    beta_vec = _xp_tensor(betas_arr, "f64", device)
    rng_obj = _make_rng(seed, device)

    rng = np.random.default_rng(seed)
    zr = rng.standard_normal((b_sz, n_links, 3, 3))
    zi = rng.standard_normal((b_sz, n_links, 3, 3))
    U = su3_project(_xp_tensor(zr + 1j * zi, "c128", device))

    z3_c = complex(-0.5, 0.5 * math.sqrt(3.0))
    tw_mod = np.mod(_xp_to_np(cpx["twist_exp"]), 3)
    phase_np = np.where(tw_mod == 1, z3_c, np.where(tw_mod == 2, np.conj(z3_c), 1.0 + 0.0j))
    z3_arr = _xp_tensor(phase_np, "c128", device)
    U_tw = U * z3_arr.reshape(1, n_links, 1, 1)
    s0, _ = _generic_action_and_plaq(U, cpx, device)
    s_tw, _ = _generic_action_and_plaq(U_tw, cpx, device)
    max_cocycle_ds = float(np.max(np.abs(_xp_to_np(s_tw - s0))))

    def _poly(U_in: Any) -> Any:
        p_l = U_in[:, cpx["poly_links"]]
        prod = p_l[:, :, 0]
        for j in range(1, p_l.shape[2]):
            prod = prod @ p_l[:, :, j]
        p_loc = _xp_trace(prod) / 3.0
        return _xp_mean(p_loc, 1)

    p0 = _poly(U)
    p_tw = _poly(U_tw)
    max_poly_twist_err = float(np.max(np.abs(_xp_to_np(p_tw) - z3_c * _xp_to_np(p0))))

    cb0 = cpx["compiled_batches"][0]
    w0 = _generic_staples(U, cb0)
    u0 = _xp_clone(U[:, cb0["links"]])
    u0_or = su3_cabibbo_marinari_or(u0, w0)
    U_test = _xp_clone(U)
    U_test[:, cb0["links"]] = u0_or
    s_test, _ = _generic_action_and_plaq(U_test, cpx, device)
    dw = (u0_or - u0) @ w0
    ds_an = -(1.0 / 3.0) * _xp_sum(_xp_trace(dw).real, 1)
    max_staple_err = float(np.max(np.abs(_xp_to_np((s_test - s0) - ds_an))))
    max_or_ds = float(np.max(np.abs(_xp_to_np(beta_vec * (s_test - s0)))))

    # Initialize upper half of beta chains in ordered I_3 sector to prevent quenched Z_3 domain trapping
    med_b = float(np.median(betas_arr))
    eye3 = _xp_tensor(np.broadcast_to(np.eye(3, dtype=np.complex128), (n_links, 3, 3)).copy(), "c128", device)
    for bi_m, bv in enumerate(betas_arr):
        if bv >= med_b:
            U[bi_m] = eye3

    for ti in range(n_therm):
        _generic_sweep(U, beta_vec, cpx, rng_obj, device, n_or)
        if n_meas >= 50 and (ti + 1) == n_therm:
            print(f"  [Native n_links={n_links}] therm {n_therm} done...", flush=True)

    ap_hist = np.empty((b_sz, n_meas), dtype=np.float64)
    rp3_hist = np.empty((b_sz, n_meas), dtype=np.float64)
    pl_hist = np.empty((b_sz, n_meas), dtype=np.float64)
    for mi in range(n_meas):
        for _ in range(stride):
            _generic_sweep(U, beta_vec, cpx, rng_obj, device, n_or)
        _, mp = _generic_action_and_plaq(U, cpx, device)
        pv = _xp_to_np(_poly(U))
        pl_hist[:, mi] = _xp_to_np(mp)
        ap_hist[:, mi] = np.abs(pv)
        rp3_hist[:, mi] = np.real(pv * pv * pv)
        if n_meas >= 50 and (mi + 1) == n_meas // 2:
            print(f"  [Native n_links={n_links}] meas {mi + 1}/{n_meas}...", flush=True)

    p_mean = np.mean(ap_hist, axis=1)
    cos3 = np.mean(rp3_hist, axis=1) / np.maximum(1.0e-12, np.mean(ap_hist ** 3, axis=1))
    plaq_mean = np.mean(pl_hist, axis=1)
    return {
        "n_links": int(n_links),
        "n_colors": int(cpx["n_colors"]),
        "betas": [float(x) for x in betas_arr],
        "p_mean": [float(x) for x in p_mean],
        "cos3_theta": [float(x) for x in cos3],
        "plaq_mean": [float(x) for x in plaq_mean],
        "p_jump": float(p_mean[-1] - p_mean[0]),
        "cos3_jump": float(cos3[-1] - cos3[0]),
        "max_cocycle_ds": max_cocycle_ds,
        "max_poly_twist_err": max_poly_twist_err,
        "max_staple_err": max_staple_err,
        "max_or_ds": max_or_ds,
    }


def run_block_b(block_a: Dict[str, Any], smoke: bool, device: Any) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bc_vals = [
        block_a["scan_nt4"]["beta_c"],
        block_a["scan_nt6"]["beta_c"],
        block_a["scan_nt8"]["beta_c"],
    ]
    print(f"[Block B] Running cold-start L^4 scale setting at beta_c={bc_vals}...", flush=True)
    scale = run_scale_setting_16_4(bc_vals, smoke, device)
    print(
        f"[Block B] Scale done: Tc/sqrt(sig)_cont={scale['tc_over_sqrt_sigma_cont_lat']:.4f}. Building 2D4* & T_Kel x Z4...",
        flush=True,
    )

    if smoke:
        cpx_2d4 = _build_2d4star_thermal_su3(2, 3, device)
        cpx_tkel = _build_tkel_z4_thermal_su3(2, 4, device)
        nt_th_2d, nt_me_2d, n_st, n_or = 20, 16, 1, 2
        nt_th_tk, nt_me_tk = 20, 16
        betas_2d = [2.0, 3.8, 6.2, 8.6]
        betas_tk = [2.2, 6.0, 12.2, 20.0]
    else:
        cpx_2d4 = _build_2d4star_thermal_su3(3, 5, device)
        cpx_tkel = _build_tkel_z4_thermal_su3(2, 4, device)
        nt_th_2d, nt_me_2d, n_st, n_or = 60, 75, 2, 2
        nt_th_tk, nt_me_tk = 65, 80
        betas_2d = [2.2, 4.0, 5.6, 6.8, 7.8, 8.8]
        betas_tk = [2.2, 5.5, 8.8, 12.2, 16.0, 20.0]

    res_2d4 = _run_generic_z3_cocycle_and_transition(
        cpx_2d4, betas_2d, nt_th_2d, nt_me_2d, n_st, n_or, 13260, device
    )
    print(
        f"[Block B] 2D4* done (jump={res_2d4['p_jump']:.3f}, cocycle={res_2d4['max_cocycle_ds']:.2e}). Running T_Kel x Z4...",
        flush=True,
    )
    res_tkel = _run_generic_z3_cocycle_and_transition(
        cpx_tkel, betas_tk, nt_th_tk, nt_me_tk, n_st, n_or, 13270, device
    )
    wall = time.perf_counter() - t0
    print(
        f"[Block B] Finished in {wall:.2f}s (TKel jump={res_tkel['p_jump']:.3f}, cocycle={res_tkel['max_cocycle_ds']:.2e}).",
        flush=True,
    )
    return {
        "wall_seconds": wall,
        "scale_16_4": scale,
        "native_2d4star": res_2d4,
        "native_tkel_z4": res_tkel,
    }


# =============================================================================
# 6. BLOCK C: SPLIT-GL CFL GAP + MHT MEISSNER + u-SPACE QHC-CFL + F-10 7-COMP TOV
# =============================================================================
def _solve_cfl_gap_njl(
    mu_q_mev: float,
    g_d_mev_inv2: float = 2.75e-6,
    lambda_cfl_mev: float = 1000.0,
) -> float:
    """Split-interval 32-pt GL solver for 3-flavor (8_A + 1_S) BCS CFL gap equation at T=0."""
    xg, wg = np.polynomial.legendre.leggauss(32)
    p1 = 0.5 * mu_q_mev * (xg + 1.0)
    dp1 = 0.5 * mu_q_mev * wg
    p2 = 0.5 * (lambda_cfl_mev - mu_q_mev) * xg + 0.5 * (lambda_cfl_mev + mu_q_mev)
    dp2 = 0.5 * (lambda_cfl_mev - mu_q_mev) * wg
    p = np.concatenate([p1, p2])
    dp = np.concatenate([dp1, dp2])
    wt = (p * p * dp) / (2.0 * math.pi * math.pi)
    ep_m = p - mu_q_mev
    ep_p = p + mu_q_mev

    def rhs(delta: float) -> float:
        d2 = delta * delta
        d2_s = 4.0 * d2
        s_oct = np.sum(wt * (8.0 / 3.0) * (1.0 / np.sqrt(ep_m * ep_m + d2) + 1.0 / np.sqrt(ep_p * ep_p + d2)))
        s_sng = np.sum(wt * (4.0 / 3.0) * (1.0 / np.sqrt(ep_m * ep_m + d2_s) + 1.0 / np.sqrt(ep_p * ep_p + d2_s)))
        return g_d_mev_inv2 * float(s_oct + s_sng) - 1.0

    if rhs(1.0e-3) <= 0.0:
        return 0.0
    lo, hi = 1.0e-3, 350.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if rhs(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _mht_gluon_meissner_mass_mev(mu_q_mev: float, g_s: float = 2.1) -> float:
    """Explicit CFL Mermin-Wagner/Meissner-Higgs mass of all 8 SU(3)_c gluons."""
    return math.sqrt(((g_s * mu_q_mev) ** 2) / (2.0 * math.pi * math.pi) * (21.0 - 8.0 * math.log(2.0)) / 54.0)


def _hinderer_k2_lambda(c_comp: float, y_out: float) -> Tuple[float, float]:
    t1 = (
        (8.0 / 5.0)
        * (c_comp ** 5)
        * ((1.0 - 2.0 * c_comp) ** 2)
        * (2.0 + 2.0 * c_comp * (y_out - 1.0) - y_out)
    )
    t2 = (
        2.0 * c_comp * (6.0 - 3.0 * y_out + 3.0 * c_comp * (5.0 * y_out - 8.0))
        + 4.0 * (c_comp ** 3) * (13.0 - 11.0 * y_out + c_comp * (3.0 * y_out - 2.0) + 2.0 * c_comp * c_comp * (1.0 + y_out))
        + 3.0 * ((1.0 - 2.0 * c_comp) ** 2) * (2.0 - y_out + 2.0 * c_comp * (y_out - 1.0)) * math.log(1.0 - 2.0 * c_comp)
    )
    k2 = t1 / t2
    return k2, (2.0 / 3.0) * k2 / (c_comp ** 5)


def _solve_tov7_f10_u(
    u_c: float,
    u_t: float,
    eos_fn: Callable[[float], Tuple[float, float, float, float]],
    n_core: int,
    n_crust: int,
    s0_frac: float = 0.01,
) -> Dict[str, float]:
    """Exact L7.3.18 7-component s-coordinate & ln(P) RK4 solver in geometric km^-2 units."""
    ec, pc, csc, _ = eos_fn(u_c)
    s_t = math.sqrt(u_c - u_t)
    s0 = s0_frac * s_t
    e0, p0, _, _ = eos_fn(u_c - s0 * s0)
    r0 = math.sqrt((pc - p0) / ((2.0 * math.pi / 3.0) * (ec + pc) * (ec + 3.0 * pc)))
    m0 = (4.0 / 3.0) * math.pi * ec * (r0 ** 3)
    y = np.array(
        [
            r0,
            m0,
            r0 * r0,
            2.0 * r0,
            1.0 + 0.8 * math.pi * (ec + pc) * (r0 ** 2),
            1.6 * math.pi * (ec + pc) * r0,
            0.0,
        ],
        dtype=np.float64,
    )

    def derivs(rv: float, mv: float, dh0v: float, h0v: float, omv: float, domv: float, ev: float, pv: float, csv: float):
        r2, r3 = rv * rv, rv * rv * rv
        rm2m = max(1.0e-12, rv - 2.0 * mv)
        elam = rv / rm2m
        ep = ev + pv
        nup = 2.0 * (mv + 4.0 * math.pi * r3 * pv) / (rv * rm2m)
        dpdr = -0.5 * ep * nup
        dmdr = 4.0 * math.pi * r2 * ev
        c1 = 2.0 / rv + elam * (2.0 * mv / r2 + 4.0 * math.pi * rv * (pv - ev))
        c0 = elam * (-6.0 / r2 + 4.0 * math.pi * (5.0 * ev + 9.0 * pv + ep / csv)) - nup * nup
        ddh0 = -c1 * dh0v - c0 * h0v
        dpsi = -4.0 * math.pi * r2 * ep / rm2m
        ddom = -(4.0 / rv + dpsi) * domv - (4.0 / rv) * dpsi * omv
        return dpdr, dmdr, ddh0, dpsi, ddom

    ss = np.linspace(s0, s_t, n_core + 1)
    ds = float(ss[1] - ss[0])

    def rhs_core(sv: float, st: np.ndarray) -> np.ndarray:
        ev, pv, csv, dpdu = eos_fn(u_c - sv * sv)
        dpdr, dmdr, ddh0, dpsi, ddom = derivs(st[0], st[1], st[3], st[2], st[4], st[5], ev, pv, csv)
        drds = (dpdu / dpdr) * (-2.0 * sv)
        return np.array([drds, dmdr * drds, st[3] * drds, ddh0 * drds, st[5] * drds, ddom * drds, dpsi * drds], dtype=np.float64)

    for i in range(n_core):
        sa = float(ss[i])
        k1 = rhs_core(sa, y)
        k2 = rhs_core(sa + 0.5 * ds, y + 0.5 * ds * k1)
        k3 = rhs_core(sa + 0.5 * ds, y + 0.5 * ds * k2)
        k4 = rhs_core(sa + ds, y + ds * k3)
        y = y + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    r_t, _, _, _, _, dom_t, psi_t = [float(v) for v in y]
    et, pt, _, _ = eos_fn(u_t)
    e_coef = et - 3.0 * pt
    lps = np.linspace(math.log(pt), math.log(1.0e-9 * pt), n_crust + 1)
    dlp = float(lps[1] - lps[0])

    def rhs_crust(lp: float, st: np.ndarray) -> np.ndarray:
        pv = math.exp(lp)
        ev = e_coef * ((pv / pt) ** 0.75) + 3.0 * pv
        csv = 1.0 / (0.75 * (e_coef / pt) * ((pv / pt) ** (-0.25)) + 3.0)
        dpdr, dmdr, ddh0, dpsi, ddom = derivs(st[0], st[1], st[3], st[2], st[4], st[5], ev, pv, csv)
        drdlp = pv / dpdr
        return np.array([drdlp, dmdr * drdlp, st[3] * drdlp, ddh0 * drdlp, st[5] * drdlp, ddom * drdlp, dpsi * drdlp], dtype=np.float64)

    for i in range(n_crust):
        la = float(lps[i])
        k1 = rhs_crust(la, y)
        k2 = rhs_crust(la + 0.5 * dlp, y + 0.5 * dlp * k1)
        k3 = rhs_crust(la + 0.5 * dlp, y + 0.5 * dlp * k2)
        k4 = rhs_crust(la + dlp, y + dlp * k3)
        y = y + (dlp / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    r_s, m_s, h0_s, dh0_s, om_s, dom_s, psi_s = [float(v) for v in y]
    c_comp = m_s / r_s
    k2_v, lam2 = _hinderer_k2_lambda(c_comp, r_s * dh0_s / h0_s)
    j_t = math.exp(psi_t - psi_s)
    om_inf = om_s + (1.0 / 3.0) * r_s * dom_s
    i_tot = ((r_s ** 4) * dom_s) / (6.0 * om_inf)
    i_core = ((r_t ** 4) * j_t * dom_t) / (6.0 * om_inf)
    m_sun_km = (BENCHMARKS["G_NEWTON_SI"] * BENCHMARKS["M_SUN_KG"]) / (BENCHMARKS["C_LIGHT_SI"] ** 2) * 1.0e-3
    return {
        "M_msun": m_s / m_sun_km,
        "R_km": r_s,
        "Lambda_2": lam2,
        "k2": k2_v,
        "dI_crust_over_I": max(0.0, 1.0 - i_core / i_tot),
        "cs2_c": csc,
    }


def _scan_u_star_family(
    eos_fn: Callable[[float], Tuple[float, float, float, float]],
    u_t: float,
    smoke: bool,
) -> Dict[str, Any]:
    uc_grid = np.linspace(1.4, 6.4, 14 if smoke else 24)
    nc0, ncr0 = (70, 90) if smoke else (120, 140)
    nc_fin, ncr_fin = (110, 130) if smoke else (240, 280)

    stars = [_solve_tov7_f10_u(float(uc), u_t, eos_fn, nc0, ncr0) for uc in uc_grid]
    ms = [s["M_msun"] for s in stars]
    imax = int(np.argmax(ms))
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    a_g, b_g = float(uc_grid[max(0, imax - 1)]), float(uc_grid[min(len(uc_grid) - 1, imax + 1)])
    c_g, d_g = b_g - gr * (b_g - a_g), a_g + gr * (b_g - a_g)
    fc = _solve_tov7_f10_u(c_g, u_t, eos_fn, nc0, ncr0)
    fd = _solve_tov7_f10_u(d_g, u_t, eos_fn, nc0, ncr0)
    for _ in range(7):
        if fc["M_msun"] < fd["M_msun"]:
            a_g, c_g, fc = c_g, d_g, fd
            d_g = a_g + gr * (b_g - a_g)
            fd = _solve_tov7_f10_u(d_g, u_t, eos_fn, nc0, ncr0)
        else:
            b_g, d_g, fd = d_g, c_g, fc
            c_g = b_g - gr * (b_g - a_g)
            fc = _solve_tov7_f10_u(c_g, u_t, eos_fn, nc0, ncr0)
    uc_max = 0.5 * (a_g + b_g)
    s_max = _solve_tov7_f10_u(uc_max, u_t, eos_fn, nc_fin, ncr_fin)

    def _at_m(m_tar: float) -> Tuple[float, Dict[str, float]]:
        lo, hi = 1.20, uc_max
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if _solve_tov7_f10_u(mid, u_t, eos_fn, nc0, ncr0)["M_msun"] < m_tar:
                lo = mid
            else:
                hi = mid
        uc_t = 0.5 * (lo + hi)
        return uc_t, _solve_tov7_f10_u(uc_t, u_t, eos_fn, nc_fin, ncr_fin)

    uc_140, s140 = _at_m(1.400)
    _, s1418 = _at_m(1.418)
    uc_200, _ = _at_m(2.000) if s_max["M_msun"] >= 2.000 else (uc_max, s_max)
    _, s2080 = _at_m(2.080) if s_max["M_msun"] >= 2.080 else (uc_max, s_max)

    # 3-grid TOV Richardson convergence both at M=1.40 and inside QHC-CFL core u_c = 3.2
    tov_grids = [(60, 80), (120, 160), (240, 320)] if smoke else [(120, 160), (240, 320), (480, 640)]
    g_stars = [_solve_tov7_f10_u(3.2, u_t, eos_fn, nc, ncr) for nc, ncr in tov_grids]
    ms_3 = [g["M_msun"] for g in g_stars]
    d12 = abs(ms_3[1] - ms_3[0])
    d23 = abs(ms_3[2] - ms_3[1])
    p_tov = math.log(max(1.0e-15, d12) / max(1.0e-15, d23)) / math.log(2.0)

    return {
        "u_c_max": float(uc_max),
        "M_max_msun": float(s_max["M_msun"]),
        "R_max_km": float(s_max["R_km"]),
        "R_1418_km": float(s1418["R_km"]),
        "Lambda_1400": float(s140["Lambda_2"]),
        "dI_crust_over_I_1400": float(s140["dI_crust_over_I"]),
        "R_2080_km": float(s2080["R_km"]),
        "u_c_1400": float(uc_140),
        "u_c_2000": float(uc_200),
        "conv_3grid_tov": {
            "tov_grids": [list(g) for g in tov_grids],
            "M_u3p2": [float(v) for v in ms_3],
            "p_tov": float(p_tov),
        },
    }


def _build_qhc_cfl_u_branch(branch: str) -> Dict[str, Any]:
    hc = BENCHMARKS["HBAR_C_MEV_FM"]
    hc3 = hc ** 3
    mn = BENCHMARKS["M_N_MEV"]
    n0_phys = ((mn / hc) ** 3) * (2.0 / (3.0 * math.pi ** 2)) * (0.28 ** 3)
    conv_km2 = (BENCHMARKS["MEV_TO_JOULE"] * 1.0e45 * BENCHMARKS["G_NEWTON_SI"] / (BENCHMARKS["C_LIGHT_SI"] ** 4)) * 1.0e6

    us = np.asarray(_F10_STEP_US, dtype=np.float64)
    ek = np.asarray(_F10_STEP_E_KM2 if branch == "Step_Core" else _F10_GAUSS_E_KM2, dtype=np.float64)
    pk = np.asarray(_F10_STEP_P_KM2 if branch == "Step_Core" else _F10_GAUSS_P_KM2, dtype=np.float64)
    ec_km = np.polynomial.chebyshev.Chebyshev.fit(us, ek, deg=13, domain=[0.44, 6.60])
    pc_km = np.polynomial.chebyshev.Chebyshev.fit(us, pk, deg=13, domain=[0.44, 6.60])
    dec_km, dpc_km = ec_km.deriv(), pc_km.deriv()
    d2pc_km = dpc_km.deriv()

    pt_km = BENCHMARKS["P_CC_WS_MEV_FM3"] * conv_km2
    ulo, uhi = 0.44, 0.78
    for _ in range(30):
        um = 0.5 * (ulo + uhi)
        if float(pc_km(um)) < pt_km:
            ulo = um
        else:
            uhi = um
    u_t = 0.5 * (ulo + uhi)

    c_qcd, m_s, gv_eff, b_eff = 0.28, 115.0, 7.8e-6, (150.0) ** 4

    def _eps_cfl_mev(u_val: float) -> Tuple[float, float, float, float]:
        nb = u_val * n0_phys
        nq_mev3 = 3.0 * nb * hc3
        a_kin = 3.0 * (1.0 - c_qcd) / (math.pi ** 2)
        mu_eff = (nq_mev3 / a_kin) ** (1.0 / 3.0)
        for _ in range(20):
            dlt = _solve_cfl_gap_njl(mu_eff)
            bq = (6.0 * dlt * dlt - 1.5 * m_s * m_s) / (math.pi ** 2)
            f = a_kin * (mu_eff ** 3) + bq * mu_eff - nq_mev3
            df = 3.0 * a_kin * (mu_eff ** 2) + bq
            mu_eff -= f / df
            if abs(f) < 1.0e-8 * nq_mev3:
                break
        dlt = _solve_cfl_gap_njl(mu_eff)
        mu_q = mu_eff + gv_eff * nq_mev3
        om_kin = (
            -(3.0 * (1.0 - c_qcd) / (4.0 * math.pi ** 2)) * (mu_eff ** 4)
            + ((0.75 * m_s * m_s - 3.0 * dlt * dlt) / (math.pi ** 2)) * (mu_eff ** 2)
            + b_eff
        )
        eps_mev = (mu_eff * nq_mev3 + om_kin + 0.5 * gv_eff * (nq_mev3 ** 2)) / hc3
        return eps_mev, mu_eff, mu_q, dlt

    u1, u2, umax_q = 2.3674084006444778, 4.80, 6.80
    u_cfl_nodes = np.linspace(u2, umax_q, 24)
    cfl_evals = [_eps_cfl_mev(float(uv)) for uv in u_cfl_nodes]
    e_cfl_nodes = np.array([r[0] for r in cfl_evals], dtype=np.float64)
    ec_cfl = np.polynomial.chebyshev.Chebyshev.fit(u_cfl_nodes, e_cfl_nodes, deg=11, domain=[u2, umax_q])
    dec_cfl = ec_cfl.deriv()
    d2ec_cfl = dec_cfl.deriv()
    d3ec_cfl = d2ec_cfl.deriv()

    p_cfl_fn = lambda uq: float(uq * dec_cfl(uq) - ec_cfl(uq))
    dp_cfl_fn = lambda uq: float(uq * d2ec_cfl(uq))
    d2p_cfl_fn = lambda uq: float(d2ec_cfl(uq) + uq * d3ec_cfl(uq))

    p1 = float(pc_km(u1)) / conv_km2
    dp1 = float(dpc_km(u1)) / conv_km2
    d2p1 = float(d2pc_km(u1)) / conv_km2
    p2, dp2, d2p2 = p_cfl_fn(u2), dp_cfl_fn(u2), d2p_cfl_fn(u2)
    du = u2 - u1
    a0, a1, a2_c = p1, dp1 * du, 0.5 * d2p1 * (du ** 2)
    a3_c, a4_c, a5_c = [
        float(v)
        for v in np.linalg.solve(
            np.array([[1.0, 1.0, 1.0], [3.0, 4.0, 5.0], [6.0, 12.0, 20.0]], dtype=np.float64),
            np.array([p2 - (a0 + a1 + a2_c), dp2 * du - (a1 + 2.0 * a2_c), d2p2 * (du ** 2) - 2.0 * a2_c]),
        )
    ]

    e1_ov_u1 = (float(ec_km(u1)) / conv_km2) / u1
    xg, wg = np.polynomial.legendre.leggauss(24)

    def _p_mid_s(s: Any) -> Any:
        return a0 + a1 * s + a2_c * (s ** 2) + a3_c * (s ** 3) + a4_c * (s ** 4) + a5_c * (s ** 5)

    def _e_ov_u(uq: float) -> float:
        s_end = min(1.0, (uq - u1) / du)
        sg = 0.5 * s_end * (xg + 1.0)
        wg_s = 0.5 * s_end * wg
        ug = u1 + du * sg
        val = e1_ov_u1 + du * float(np.sum(wg_s * _p_mid_s(sg) / (ug * ug)))
        if uq > u2:
            val += float(ec_cfl(uq)) / uq - float(ec_cfl(u2)) / u2
        return val

    def eos_fn_h(uq: float) -> Tuple[float, float, float, float]:
        ev, pv, de, dp = float(ec_km(uq)), float(pc_km(uq)), float(dec_km(uq)), float(dpc_km(uq))
        return ev, pv, dp / de, dp

    def eos_qhc_km(uq: float) -> Tuple[float, float, float, float]:
        if uq <= u1:
            return eos_fn_h(uq)
        if uq < u2:
            s = (uq - u1) / du
            pv_m = float(_p_mid_s(s))
            dp_m = (a1 + 2.0 * a2_c * s + 3.0 * a3_c * (s ** 2) + 4.0 * a4_c * (s ** 3) + 5.0 * a5_c * (s ** 4)) / du
            ev_m = uq * _e_ov_u(uq)
            de_m = (ev_m + pv_m) / uq
            return ev_m * conv_km2, pv_m * conv_km2, dp_m / de_m, dp_m * conv_km2
        pv_m = p_cfl_fn(uq)
        dp_m = dp_cfl_fn(uq)
        ev_m = uq * _e_ov_u(uq)
        de_m = (ev_m + pv_m) / uq
        return ev_m * conv_km2, pv_m * conv_km2, dp_m / de_m, dp_m * conv_km2

    # Check exact u-space thermodynamic identity & causality across core
    th_errs = []
    cs_vals = []
    for uv in np.linspace(u1 + 0.05, 6.40, 120):
        ev, pv, csv, _ = eos_qhc_km(float(uv))
        hu = 1.0e-3
        e_p2 = eos_qhc_km(float(uv + 2.0 * hu))[0]
        e_p1 = eos_qhc_km(float(uv + hu))[0]
        e_m1 = eos_qhc_km(float(uv - hu))[0]
        e_m2 = eos_qhc_km(float(uv - 2.0 * hu))[0]
        de_num = (-e_p2 + 8.0 * e_p1 - 8.0 * e_m1 + e_m2) / (12.0 * hu)
        th_errs.append(abs((ev + pv) - uv * de_num) / ev)
        cs_vals.append(csv)
    cs_full = [eos_qhc_km(float(uv))[2] for uv in np.linspace(u_t, 6.40, 180)]

    # Explicit CFL insulator + MHT Meissner check at u2 (mu_eff_u2) and u=6.4 (mu_eff_hi)
    _, mu_e_u2, mu_q_u2, dlt_u2 = _eps_cfl_mev(u2)
    _, mu_e_hi, mu_q_hi, dlt_hi = _eps_cfl_mev(6.40)
    insul_u2 = (m_s * m_s) / (4.0 * mu_e_u2) < dlt_u2
    insul_hi = (m_s * m_s) / (4.0 * mu_e_hi) < dlt_hi
    mht_u2 = _mht_gluon_meissner_mass_mev(mu_e_u2)
    mht_hi = _mht_gluon_meissner_mass_mev(mu_e_hi)

    # NG-IV.184b Unpaired Soft MIT Bag Maxwell Seidov Collapse Foil (B_MIT^(1/4) = 148 MeV, G_D=0, G_V=0)
    u_mit_grid = np.linspace(0.6, 5.0, 1000)
    mu_h_arr = np.array([(float(ec_km(u) + pc_km(u)) / conv_km2) / (u * n0_phys) for u in u_mit_grid])
    p_h_arr = np.array([float(pc_km(u)) / conv_km2 for u in u_mit_grid])
    e_h_arr = np.array([float(ec_km(u)) / conv_km2 for u in u_mit_grid])
    mq_m = mu_h_arr / 3.0
    b_mit = (148.0) ** 4
    p_mit_arr = ((3.0 * (1.0 - c_qcd) / (4.0 * math.pi ** 2)) * (mq_m ** 4) - (0.75 * m_s * m_s / (math.pi ** 2)) * (mq_m ** 2) - b_mit) / hc3
    i_cross = int(np.where(p_mit_arr > p_h_arr)[0][0])
    u_trans_mit = float(u_mit_grid[i_cross])
    dp_mit = np.gradient(p_mit_arr, mu_h_arr)
    e_mit_arr = mu_h_arr * dp_mit - p_mit_arr
    e_h_tr = float(e_h_arr[i_cross])
    p_tr = float(p_h_arr[i_cross])
    e_q_tr = float(e_mit_arr[i_cross])
    seidov_jump = (e_q_tr - e_h_tr) / e_h_tr
    seidov_lim = 0.5 + 1.5 * p_tr / e_h_tr
    m_mit_max = _solve_tov7_f10_u(max(0.75, u_trans_mit), u_t, eos_fn_h, 120, 140)["M_msun"]

    return {
        "u_t": u_t,
        "u1": u1,
        "u2": u2,
        "eos_qhc_km": eos_qhc_km,
        "eos_had_km": eos_fn_h,
        "delta_cfl_u2_mev": dlt_u2,
        "delta_cfl_hi_mev": dlt_hi,
        "mht_meissner_u2_mev": mht_u2,
        "mht_meissner_hi_mev": mht_hi,
        "mu_q_u2_mev": mu_q_u2,
        "mu_q_hi_mev": mu_q_hi,
        "cfl_insulator_ok": bool(insul_u2 and insul_hi),
        "max_thermo_err": float(max(th_errs)),
        "min_cs2": float(min(cs_full)),
        "max_cs2": float(max(cs_full)),
        "mit_nogo": {
            "u_trans": u_trans_mit,
            "mu_trans_mev": float(mu_h_arr[i_cross]),
            "p_trans_mev_fm3": p_tr,
            "seidov_jump_ratio": seidov_jump,
            "seidov_limit": seidov_lim,
            "M_max_msun": m_mit_max,
        },
    }


def run_block_c(smoke: bool) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("[Block C] Solving CFL gap + u-space C^2 QHC-CFL EOS + 7-comp TOV...", flush=True)
    branches: Dict[str, Any] = {}
    for br in ("Step_Core", "Gauss_Core"):
        qhc = _build_qhc_cfl_u_branch(br)
        fam_q = _scan_u_star_family(qhc["eos_qhc_km"], qhc["u_t"], smoke=smoke)
        fam_h = _scan_u_star_family(qhc["eos_had_km"], qhc["u_t"], smoke=smoke)
        branches[br] = {
            "u_t": qhc["u_t"],
            "u1": qhc["u1"],
            "u2": qhc["u2"],
            "delta_cfl_u2_mev": qhc["delta_cfl_u2_mev"],
            "delta_cfl_hi_mev": qhc["delta_cfl_hi_mev"],
            "mht_meissner_u2_mev": qhc["mht_meissner_u2_mev"],
            "mht_meissner_hi_mev": qhc["mht_meissner_hi_mev"],
            "cfl_insulator_ok": qhc["cfl_insulator_ok"],
            "max_thermo_err": qhc["max_thermo_err"],
            "min_cs2": qhc["min_cs2"],
            "max_cs2": qhc["max_cs2"],
            "qhc_tov": fam_q,
            "had_tov": fam_h,
            "mit_nogo": qhc["mit_nogo"],
        }
    wall = time.perf_counter() - t0
    print(f"[Block C] Finished in {wall:.2f}s.", flush=True)
    return {"wall_seconds": wall, "p_cc_ws_mev_fm3": BENCHMARKS["P_CC_WS_MEV_FM3"], "branches": branches}


# =============================================================================
# 7. FULL U-02a CAMPAIGN DRIVER, 12 GATES, CHECKPOINTS, & PROVENANCE
# =============================================================================
def run_u02a_campaign(out_dir: Path, smoke: bool = False, stage: str = "all") -> Dict[str, Any]:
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

    partial_path = out_dir / "u02a_block_a_partial.json"
    t_start = time.perf_counter()
    if stage == "block_a":
        res_a = run_block_a(smoke=smoke, device=device)
        wall_a = time.perf_counter() - t_start
        peak_vram_a = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if use_cuda else 0.0
        partial_path.write_text(
            json.dumps({"res_a": res_a, "peak_vram_a": peak_vram_a}, indent=2),
            encoding="utf-8",
        )
        return {
            "stage": "block_a",
            "mode": "smoke" if smoke else "production",
            "gpu_model": gpu_name,
            "total_wall_seconds": wall_a,
            "peak_vram_gb": peak_vram_a,
            "block_a_thermal": res_a,
        }
    elif stage == "block_bc":
        partial = json.loads(partial_path.read_text(encoding="utf-8"))
        res_a = partial["res_a"]
        res_b = run_block_b(res_a, smoke=smoke, device=device)
        res_c = run_block_c(smoke=smoke)
        total_wall = float(res_a["wall_seconds"]) + (time.perf_counter() - t_start)
        peak_vram_bc = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if use_cuda else 0.0
        peak_vram = max(float(partial.get("peak_vram_a", 0.0)), peak_vram_bc)
    else:
        res_a = run_block_a(smoke=smoke, device=device)
        res_b = run_block_b(res_a, smoke=smoke, device=device)
        res_c = run_block_c(smoke=smoke)
        total_wall = time.perf_counter() - t_start
        peak_vram = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if use_cuda else 0.0

    ckpt_name = "u02a_quenched_su3_deconfinement_cfl_eos_checkpoints.npz"
    ckpt_path = out_dir / ckpt_name
    st_c = res_c["branches"]["Step_Core"]
    ga_c = res_c["branches"]["Gauss_Core"]
    np.savez_compressed(
        ckpt_path,
        betas_nt4=np.array(res_a["scan_nt4"]["betas"]),
        p_nt4=np.array(res_a["scan_nt4"]["p_mean"]),
        chi_nt4=np.array(res_a["scan_nt4"]["chi_raw"]),
        betas_nt6=np.array(res_a["scan_nt6"]["betas"]),
        p_nt6=np.array(res_a["scan_nt6"]["p_mean"]),
        betas_nt8=np.array(res_a["scan_nt8"]["betas"]),
        p_nt8=np.array(res_a["scan_nt8"]["p_mean"]),
        tc_over_sqrt_sigma=np.array(res_b["scale_16_4"]["tc_over_sqrt_sigma_list"]),
        p_2d4star=np.array(res_b["native_2d4star"]["p_mean"]),
        p_tkel_z4=np.array(res_b["native_tkel_z4"]["p_mean"]),
        step_m_max=np.array([st_c["qhc_tov"]["M_max_msun"]]),
        gauss_m_max=np.array([ga_c["qhc_tov"]["M_max_msun"]]),
    )
    ckpt_sha = _sha256_file(ckpt_path)

    bc4 = res_a["scan_nt4"]["beta_c"]
    bc6 = res_a["scan_nt6"]["beta_c"]
    bc8 = res_a["scan_nt8"]["beta_c"]
    nogo_a = res_a["ng184a_fixed_beta_5894"]

    sc_b = res_b["scale_16_4"]
    asig_4 = sc_b["per_nt"]["4"]["a_sqrt_sigma"]
    asig_6 = sc_b["per_nt"]["6"]["a_sqrt_sigma"]
    asig_8 = sc_b["per_nt"]["8"]["a_sqrt_sigma"]
    tc_cont = sc_b["tc_over_sqrt_sigma_cont_lat"]
    n2d4 = res_b["native_2d4star"]
    ntk = res_b["native_tkel_z4"]

    gates: Dict[str, bool] = {
        "G01_su3_kp_or_and_staple_exactness": bool(
            res_a["max_or_ds"] < 1.0e-12
            and res_a["max_staple_err"] < 1.0e-12
            and res_a["max_gauge_inv_err"] < 1.0e-12
        ),
        "G02_z4_nt468_ferrenberg_swendsen_peaks": bool(
            5.55 <= bc4 < bc6 < bc8 <= 6.35
            and res_a["scan_nt4"]["p_mean"][-1]
            > res_a["scan_nt4"]["p_mean"][0] + (0.09 if smoke else 0.12)
        ),
        "G03_z4_nt4_fss_first_order_susceptibility": bool(
            res_a["fss_nt4"]["chi_max_list"][-1] > res_a["fss_nt4"]["chi_max_list"][0]
            and res_a["fss_nt4"]["p_fss"] > (1.2 if smoke else 1.8)
        ),
        "G04_ng184a_fixed_beta_nt_cooling_nogo": bool(
            nogo_a["4"]["abs_P_mean"] > 2.0 * nogo_a["12"]["abs_P_mean"]
            and nogo_a["4"]["cos3_theta"] > 0.35
            and nogo_a["12"]["cos3_theta"] < 0.30
        ),
        "G05_16_4_wilson_loop_sigma_and_r0": bool(
            asig_4 > asig_6 > asig_8 > 0.05
            and (
                smoke
                or abs(sc_b["per_nt"]["6"]["r0_over_a"] - sc_b["per_nt"]["6"]["ns_r0_over_a"])
                / sc_b["per_nt"]["6"]["ns_r0_over_a"]
                < 0.12
            )
        ),
        "G06_continuum_tc_over_sqrt_sigma_extrapolation": bool(
            (0.45 if smoke else 0.58) <= tc_cont <= (0.92 if smoke else 0.69)
            and abs(tc_cont - sc_b["tc_over_sqrt_sigma_cont_ns"]) < (0.20 if smoke else 0.05)
        ),
        "G07_2d4star_z3_cocycle_and_deconfinement": bool(
            n2d4["max_cocycle_ds"] < 1.0e-12
            and n2d4["max_poly_twist_err"] < 1.0e-12
            and n2d4["max_staple_err"] < 1.0e-12
            and n2d4["max_or_ds"] < 1.0e-12
            and n2d4["p_jump"] > 0.25
            and n2d4["cos3_theta"][-1] > 0.80
            and (smoke or n2d4["cos3_jump"] > 0.40)
        ),
        "G08_tkel_z4_z3_cocycle_and_deconfinement": bool(
            ntk["max_cocycle_ds"] < 1.0e-12
            and ntk["max_poly_twist_err"] < 1.0e-12
            and ntk["max_staple_err"] < 1.0e-12
            and ntk["max_or_ds"] < 1.0e-12
            and ntk["p_jump"] > 0.22
            and ntk["cos3_theta"][-1] > 0.75
            and (smoke or ntk["cos3_jump"] > 0.35)
        ),
        "G09_cfl_gap_neutrality_and_mht_meissner": bool(
            35.0 < st_c["delta_cfl_u2_mev"] < 140.0
            and st_c["delta_cfl_hi_mev"] > 45.0
            and st_c["mht_meissner_u2_mev"] > 100.0
            and st_c["cfl_insulator_ok"]
            and ga_c["cfl_insulator_ok"]
        ),
        "G10_qhc_cfl_thermodynamic_consistency_and_causality": bool(
            st_c["max_thermo_err"] < 1.0e-10
            and ga_c["max_thermo_err"] < 1.0e-10
            and 0.003 < st_c["min_cs2"] < st_c["max_cs2"] < 0.85
            and 0.003 < ga_c["min_cs2"] < ga_c["max_cs2"] < 0.85
        ),
        "G11_tov_3grid_and_multimessenger_ns_match": bool(
            st_c["qhc_tov"]["conv_3grid_tov"]["p_tov"] >= 3.5
            and ga_c["qhc_tov"]["conv_3grid_tov"]["p_tov"] >= 3.5
            and st_c["qhc_tov"]["M_max_msun"] >= BENCHMARKS["PSR_J0740_M_LOWER_MSUN"]
            and ga_c["qhc_tov"]["M_max_msun"] >= BENCHMARKS["PSR_J0740_M_LOWER_MSUN"]
            and 10.61 <= st_c["qhc_tov"]["R_1418_km"] <= 12.31
            and 10.61 <= ga_c["qhc_tov"]["R_1418_km"] <= 12.31
            and 70.0 <= st_c["qhc_tov"]["Lambda_1400"] <= 580.0
            and 70.0 <= ga_c["qhc_tov"]["Lambda_1400"] <= 580.0
            and st_c["qhc_tov"]["dI_crust_over_I_1400"] >= BENCHMARKS["VELA_GLITCH_MIN_FRAC"]
            and st_c["qhc_tov"]["u_c_max"] > st_c["u1"]
        ),
        "G12_ng184b_seidov_mit_collapse_and_checkpoints": bool(
            st_c["mit_nogo"]["seidov_jump_ratio"] > st_c["mit_nogo"]["seidov_limit"]
            and st_c["mit_nogo"]["M_max_msun"] < 1.95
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
        "block_a_thermal": res_a,
        "block_b_scale_and_native": res_b,
        "block_c_qhc_cfl_eos": res_c,
        "gates": gates,
        "n_gates_true": sum(1 for v in gates.values() if v),
        "all_gates_passed": all_passed,
        "sha256_checkpoint_hashes": {ckpt_name: ckpt_sha},
    }

    summary_path = out_dir / "u02a_quenched_su3_deconfinement_cfl_eos_summary.json"
    summary_text = json.dumps(summary, indent=2)
    summary_path.write_text(summary_text, encoding="utf-8")
    if Path("/content").is_dir():
        Path("/content/u02a_quenched_su3_deconfinement_cfl_eos_summary.json").write_text(
            summary_text, encoding="utf-8"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="VPFT U-02a GPU Runner")
    default_out = (
        Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs/u02a_quenched_su3_deconfinement_cfl_eos")
        if Path("/content/drive/MyDrive/VPFT_Drive_Data/colab_runs").is_dir()
        else Path("./u02a_out")
    )
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--stage",
        choices=("all", "block_a", "block_bc"),
        default=os.environ.get("VPFT_U02A_STAGE", "all"),
    )
    args, _ = parser.parse_known_args()

    res = run_u02a_campaign(args.out_dir, smoke=args.smoke, stage=args.stage)
    if res.get("stage") == "block_a":
        ba = res["block_a_thermal"]
        print(
            f"U-02a [stage=block_a, {res['mode']}] on {res['gpu_model']} | wall={res['total_wall_seconds']:.2f}s | peak_vram={res['peak_vram_gb']:.4f} GB",
            flush=True,
        )
        print(
            f"Block A : beta_c(4/6/8)=({ba['scan_nt4']['beta_c']:.4f}, {ba['scan_nt6']['beta_c']:.4f}, {ba['scan_nt8']['beta_c']:.4f}), p_fss={ba['fss_nt4']['p_fss']:.3f}",
            flush=True,
        )
        return

    print(
        f"U-02a [{res['mode']}] on {res['gpu_model']} | wall={res['total_wall_seconds']:.2f}s | peak_vram={res['peak_vram_gb']:.4f} GB",
        flush=True,
    )
    print(f"Gates passed: {res['n_gates_true']}/12 -> {res['all_gates_passed']}", flush=True)
    for k, v in res["gates"].items():
        if not v:
            print(f"  FAILED GATE: {k}", flush=True)
    ba = res["block_a_thermal"]
    bb = res["block_b_scale_and_native"]
    bc = res["block_c_qhc_cfl_eos"]
    print(
        f"Block A : beta_c(4/6/8)=({ba['scan_nt4']['beta_c']:.4f}, {ba['scan_nt6']['beta_c']:.4f}, {ba['scan_nt8']['beta_c']:.4f}), p_fss={ba['fss_nt4']['p_fss']:.3f}",
        flush=True,
    )
    print(
        f"Block B : (T_c/sqrt(sigma))_cont={bb['scale_16_4']['tc_over_sqrt_sigma_cont_lat']:.4f}+-{bb['scale_16_4']['tc_over_sqrt_sigma_cont_se']:.4f} (NS={bb['scale_16_4']['tc_over_sqrt_sigma_cont_ns']:.4f}), 2D4*_jump={bb['native_2d4star']['p_jump']:.3f}, TKel_jump={bb['native_tkel_z4']['p_jump']:.3f}",
        flush=True,
    )
    st = bc["branches"]["Step_Core"]["qhc_tov"]
    ga = bc["branches"]["Gauss_Core"]["qhc_tov"]
    print(
        f"Block C : Step M_max={st['M_max_msun']:.4f} R1.418={st['R_1418_km']:.3f} Lam={st['Lambda_1400']:.1f} dI/I={st['dI_crust_over_I_1400']*100:.2f}% | Gauss M_max={ga['M_max_msun']:.4f}",
        flush=True,
    )
    if not res["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
