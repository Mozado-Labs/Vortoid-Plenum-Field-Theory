# Deductive Narrative Planks — `Paper1`

- **Total Planks:** 21
- **Forward-Reference Check:** PASS (0 forward references)

1. **[AXIOM] `L0.0.1`** — Volume-preserving SDiff(R^3) fluid parcel kinematics (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Sec. 2.1
2. **[CORE_THEOREM] `L1.1.1`** — Periodic 12-center 4-regular orthogonal graph G_V on T_4^3 (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Prop. 3.1
3. **[CORE_THEOREM] `L1.1.2`** — Clash-free 45-degree bevel torus packing at h = R + sqrt(2) r (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 3.2
4. **[CORE_THEOREM] `L1.1.3`** — Space-filling 4-facet Voronoi disphenoid & complete complex T_Vor (chi=0) (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Prop. 3.3
5. **[ELIMINATE_NOGO] `L1.2.0_NOGO`** — SC, BCC, FCC (K_4), and parallel-axis bevel-slip obstructions (`NOGO_MILESTONE`, `ELIMINATION_NOGO`)
   - *Ref:* Paper I Thm. 3.5
6. **[CORE_THEOREM] `L1.2.1`** — Closed-form zero-slip eigenstates, H(v) = -H(w), and (2,2,2) Stokes balance (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Cor. 3.6
7. **[CORE_THEOREM] `L2.1.1`** — C^3 Horn stationarity (r_H = sqrt(10)/7), K_crit, and isoenergetic Hill rectification (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 4.1 (Repaired)
8. **[CORE_THEOREM] `L1.1.4_ALEXANDER_MCTAGUE_BCC_KELVIN_NUCLEATION_SELECTION`** — 3D Alexander-McTague / Swift-Hohenberg BCC-Kelvin 12-star resonant-triad nucleation selection (c_3^2/c_4 = 16/45) (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 3.7
9. **[CORE_THEOREM] `L2.2.1`** — Intrinsic Voronoi Hodge tensor (T_ab = delta_ab), c_macro = c_micro, gap > 0.6068, zeta_4 = 1/9 (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 4.2 & Sec. 11.1
10. **[CORE_THEOREM] `L5.2.1_TVOR_NILPOTENCY`** — Exact discrete U(1) coboundary nilpotency d_1(k) d_0(k) = 0 on T_Vor (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 9.1 (nilpotency)
11. **[ELIMINATE_NOGO] `L5.2.0_NOGO_GP_FLAT`** — Incomplete 24-port complex G_P (chi = -12) traps 12 spurious flat bands (`NOGO_MILESTONE`, `ELIMINATION_NOGO`)
   - *Ref:* Paper I Sec. 9.2 (Repaired)
12. **[CORE_THEOREM] `L5.2.3_TVOR_CHI_ZERO`** — Exact vanishing twisted cohomology b_1(k != 0) = 0 on complete T_Vor (chi = 0) (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 9.1 (chi=0)
13. **[CORE_THEOREM] `L5.1.1`** — Two-channel coexistence of 50/50 chiral V_+- / Callan-Witten Q_em = e_0(I_3 + B/2) polarity and gravity (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 8.1 (Repaired)
14. **[CORE_THEOREM] `L2.2.2_DISPHENOID_RT0_INVISCID_PORT_IMPEDANCE`** — Exact 3D continuum Raviart-Thomas RT_0 disphenoid fluid port-impedance matrix, DEC star_2 identity, & symmetric (6,12,6) spectrum (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 4.3
15. **[CORE_THEOREM] `L4.1.0`** — Inviscid 3D collar aperture scaling sigma_eff ~ R_prop r_prop / h_prop^2 (nu(Bi->0^+)=1/2) & all-orders nu-invariance (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Sec. 6.2 & Thm. 6.3
16. **[CORE_THEOREM] `L5.2.2_TVOR_HODGE_ISO`** — Isotropic positive-definite Voronoi-Delaunay Hodge stars & Horn S_port=d_K^2 on T_Vor (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 9.1 (Hodge isotropy & Eq. (9.2))
17. **[CORE_THEOREM] `L4.1.1`** — Incompressible cell strain (h_prop = const), c_op/c_* = e^{-alpha} sqrt(R/r), and clock law dtau/dt = sqrt(R/r) = e^(alpha+beta) (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 6.1
18. **[CORE_THEOREM] `IMP.DEC.MAXWELL`** — Imported DEC 1-cochain Maxwell homogenization theorem on T_Vor (`IMPORT_VALID_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 9.1 (Repaired)
   - *Import Permission Block:* By DEC homogenization theorems [Desbrun et al. 2005], any periodic 3-complex satisfying H1 (nilpotency), H2 (isotropic positive-definite Hodge stars), and H3 (b_1(k != 0) = 0) reduces in the k d_K << 1 limit to flat-band-free Maxwell electrodynamics. Because H1-H3 are all proved bottom-up on T_Vor, continuum Maxwell propagation follows directly from disphenoid geometry.
19. **[CORE_THEOREM] `L5.2.6_DUAL_TDEL_SODALITE_MAXWELL_AND_ZERO_BIREFRINGENCE`** — Poincare-dual sodalite T_Del = (12, 24, 14, 2) bevel-flux Maxwell, harmonic Schur speed law 8 r_J/(r_J+1), and exact r_J = 2 monocrystal zero-birefringence point (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 9.9
20. **[CORE_THEOREM] `L5.2.5_NATIVE_DEC_MAXWELL_VARIATIONAL_CONVERSION`** — Native 3D T_Vor DEC Maxwell O(d_K^2) variational convergence across strained (R,r), curved-tetrad stress tensor, and covariant Lorentz force (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 9.4
21. **[CORE_THEOREM] `L7.1.1`** — Zero linear LIV, T_Vor quartic tensor (5/24, 7/24, 19/72), SO(3) <Delta zeta_4> = 0 & O_h isotropy (`CERTIFIED_BU`, `NATIVE_DERIVATION`)
   - *Ref:* Paper I Thm. 11.1

