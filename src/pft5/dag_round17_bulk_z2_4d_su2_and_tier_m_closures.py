r"""VPFT Round 17 Bulk 3D Z_2 Bosonization, 4D Lattice SU(2) Spectral Flow, & Tier-M Closures
(`dag_round17_bulk_z2_4d_su2_and_tier_m_closures.py`)
===========================================================================================
Promoted standalone verifiers for all five Round 17 (Wave 1) DAG nodes vetted and ACCEPTED
by `@vpft-hostile-referee` (zero exploratory imports; not eagerly imported in `pft5/__init__.py`):

  1. `L6.3.4_TVOR_BULK_3D_NONPLANAR_Z2_BOSONIZATION_AND_2FORM_GAUGE_CLOSURE`
     (`CERTIFIED_BU`, `NATIVE_DERIVATION`):
     Bravyi-Kitaev Superfast (BKSF 2002) local edge-qubit fermionization directly on VPFT's
     strictly non-planar 3D periodic dual-Kelvin complex `T_Kel(L) = T_Vor^*(L)` across
     `L in {1, 2, 3}` (explicit Kuratowski `K_{3,3}` subdivision in `G_V = T_Kel(1)`,
     `L`-independent `wt(B)=4`, `max wt(A)=7`, 0 CAR violations, 100% Kelvin 3-cell 2-form
     Bianchi `+I` identities & 2-cycle syzygies dual to Chen-Kapustin 2019 2-form `Z_2`
     gauge redundancy, and exact `24 -> 11` stabilizer reduction matching all 2,048
     eigenvalues of `H_Maj` & `H_tb` to `~1e-13` across `T^3` spin structures).
  2. `L5.3.7_FOUR_DIM_LATTICE_SU2_INSTANTON_LOOP_AND_REALSPACE_PFAFFIAN_FLOW`
     (`CERTIFIED_BU`, `NON_CONTAMINATION_CHECK`):
     Genuine real-space 4D Euclidean `Spin(4) x SU(2)_L` hypercubic Wilson-Dirac /
     Neuberger overlap single-taste benchmark: exact real structure `Theta^2 = +I_8` on
     `4^4` (`2,048 x 2,048` real symmetric `H_W^real`), BPST `Q=1` instanton (`342x`
     isolated non-Kramers crossing at `m_c ~ 0.8637`, `Delta n_- = -1`, `Q_ov = -1.0`,
     `< 2e-13` full-spectrum gauge invariance), and `3^3 x 6` Bar-Campos `I + I_bar`
     `2*pi` isospin-twist `pi_4(SU(2)) = Z_2` loop (`det(W_hol) = -1.0`, invariant across
     `n_steps = 4 -> 8`, `eps = 0.05`, and smooth endpoint gauge `U(1) = U(0)^h`, vs.
     `+1.0` contractible control).
  3. `L0.4.7_OSTROGRADSKY_4FORM_GHOST_NOGO_ISRAEL_STEWART_DISSIPATION_AND_VISCOUS_NS_NEC`
     (`CERTIFIED_BU`, `NATIVE_DERIVATION` + `NG-IV.44`, narrows `L0.4.9_OPEN`):
     Exact 4D higher-derivative 3-form relaxation dichotomy `NG-IV.44` (gauge-invariant
     Branch A frozen `dot(mu_q)=0` with zero relaxation of `Delta e_uv` vs. broken-shift
     Branch B live Ostrogradsky linear instability, `det K_aux = -1`, opposite-sign
     Pais-Uhlenbeck residues), strictly subluminal (`max c_IS,q^2 = 0.777 <= 1`,
     `c_s,r^2 = 1/3 < 1`) 3-grid RK4 self-consistent FRW + viscoelastic 4-form + radiation
     reheating ODE (exact Lyapunov, NEC, covariant Bianchi `1.11e-16`, and comoving 2nd law),
     & 3-grid (`12^3, 16^3, 24^3`) periodic `[0,4)^3` viscous NS `<110>` Beltrami spin-down
     and `L0.4.2` NEC reconciliation.
  4. `L6.1.8_RARITA_SCHWINGER_GAUGE_INVARIANT_SPIN32_DECOUPLING_AND_MINIMAL_NOGO`
     (`CERTIFIED_BU`, `NON_CONTAMINATION_CHECK` + `NG-IV.45`):
     Exact `16x16` 4D Minkowski Rarita-Schwinger spin-projector algebra, naive contact
     off-shell gauge violation & spin-1/2 excitation no-go (`NG-IV.45`), doubly transverse
     Pascalutsa-Tjon coupling annihilating the full off-shell spin-1/2 propagator sandwich
     `M^PT_left S_RS^(1/2) M^PT === 0` (`3.80e-15`), & parametric heavy-resonance
     `Delta(1232)` polarizability decoupling bounds (`|Delta a_e| << 1e-14`, `2S` Lamb
     `1.077 Hz << 1 kHz`).
  5. `L6.4.7_DISPERSIVE_HVP_GOUNARIS_SAKURAI_AND_WZW_PION_POLE_HLBL_BENCHMARK`
     (`CONDITIONAL_EFT`, `INHERITED_CONSEQUENCE`):
     2-grid (`96 -> 144`) dispersive Brodsky-de Rafael HVP benchmark (cross-checked on
     exact leptonic `R_{e+e-}` to `2.03e-16` vs. Elend/`L6.4.6`; 4-channel Gounaris-Sakurai
     + narrow `omega/phi` + pQCD `a_mu^{HVP,LO} = 660.36e-10`), exact SymPy `N_c = 3` WZW
     `Gamma(pi^0 -> gamma gamma) = 7.749 eV`, & 2-grid (`32^2 -> 48^2`) strictly positive
     Knecht-Nyffeler (2002) VMD pion-pole HLbL integral (`+5.7123e-10`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple


# =============================================================================
# 1. L6.3.4: 3D BULK NON-PLANAR T_Kel Z_2 BOSONIZATION & 2-FORM GAUGE CLOSURE
# =============================================================================


@dataclass(frozen=True)
class BulkTkelZ2BosonizationResult:
    passed_all_assertions: bool
    bank_err: float
    bank_tr: float
    k33_n_direct_edges: int
    k33_n_subdivided_paths: int
    k33_total_edges_used: int
    wt_b_by_L: Tuple[int, int, int]
    wt_a_max_by_L: Tuple[int, int, int]
    rank_plaq_by_L: Tuple[int, int, int]
    syzygy_dim_by_L: Tuple[int, int, int]
    rank_full_by_L: Tuple[int, int, int]
    n_logical_by_L: Tuple[int, int, int]
    bianchi_l3_verified: int
    syzygy_l3_plus_i_verified: int
    spin_structs_verified: int
    spec_dim: int
    err_maj_ppp: float
    err_tb_ppp: float
    err_maj_mmm: float
    err_tb_mmm: float


@lru_cache(maxsize=1)
def verify_tvor_bulk_3d_nonplanar_z2_bosonization() -> BulkTkelZ2BosonizationResult:
    """Verify `L6.3.4_TVOR_BULK_3D_NONPLANAR_Z2_BOSONIZATION_AND_2FORM_GAUGE_CLOSURE`."""
    from . import _round17_bulk_z2_bosonization as bz2

    r = bz2.run_bulk_z2_bosonization()
    return BulkTkelZ2BosonizationResult(
        passed_all_assertions=True,
        bank_err=float(r["bank_err"]),
        bank_tr=float(r["bank_tr"]),
        k33_n_direct_edges=int(r["k33_n_direct_edges"]),
        k33_n_subdivided_paths=int(r["k33_n_subdivided_paths"]),
        k33_total_edges_used=int(r["k33_total_edges_used"]),
        wt_b_by_L=tuple(r["wt_b_by_L"]),  # type: ignore[arg-type]
        wt_a_max_by_L=tuple(r["wt_a_max_by_L"]),  # type: ignore[arg-type]
        rank_plaq_by_L=tuple(r["rank_plaq_by_L"]),  # type: ignore[arg-type]
        syzygy_dim_by_L=tuple(r["syzygy_dim_by_L"]),  # type: ignore[arg-type]
        rank_full_by_L=tuple(r["rank_full_by_L"]),  # type: ignore[arg-type]
        n_logical_by_L=tuple(r["n_logical_by_L"]),  # type: ignore[arg-type]
        bianchi_l3_verified=int(r["bianchi_l3_verified"]),
        syzygy_l3_plus_i_verified=int(r["syzygy_l3_plus_i_verified"]),
        spin_structs_verified=int(r["spin_structs_verified"]),
        spec_dim=int(r["spec_dim"]),
        err_maj_ppp=float(r["err_maj_ppp"]),
        err_tb_ppp=float(r["err_tb_ppp"]),
        err_maj_mmm=float(r["err_maj_mmm"]),
        err_tb_mmm=float(r["err_tb_mmm"]),
    )


# =============================================================================
# 2. L5.3.7: 4D REAL-SPACE LATTICE SU(2) INSTANTON & PFAFFIAN SPECTRAL FLOW
# =============================================================================


@dataclass(frozen=True)
class FourDimLatticeSu2InstantonFlowResult:
    passed_all_assertions: bool
    bank_err: float
    theta2_err: float
    max_imag_hw: float
    max_asym_hw: float
    gauge_cov_err: float
    bpst_s_w: float
    m_c_crossing: float
    closest_086: float
    second_086: float
    q_ov_m0: float
    q_ov_m1: float
    delta_n_minus: int
    q_ov_vac: float
    spec_gauge_err: float
    det_hol_pert_n8: float
    det_hol_pert_n4: float
    min_sv_pert_n8: float
    min_sv_pert_n4: float
    sgn_m_ratio_pert: float
    det_hol_clean_n4: float
    det_hol_contr: float
    sgn_m_ratio_contr: float
    witten_parity_nd4: int


@lru_cache(maxsize=1)
def verify_four_dim_lattice_su2_instanton_and_pfaffian_flow() -> FourDimLatticeSu2InstantonFlowResult:
    """Verify `L5.3.7_FOUR_DIM_LATTICE_SU2_INSTANTON_LOOP_AND_REALSPACE_PFAFFIAN_FLOW`."""
    from . import _round17_4d_su2_instanton_flow as su2f

    s1 = su2f.run_section_1()
    s2 = su2f.run_section_2()
    s3 = su2f.run_section_3()
    return FourDimLatticeSu2InstantonFlowResult(
        passed_all_assertions=True,
        bank_err=float(s1["err_bank"]),
        theta2_err=float(s1["err_theta2"]),
        max_imag_hw=float(s1["max_imag"]),
        max_asym_hw=float(s1["max_asym"]),
        gauge_cov_err=float(s1["gauge_cov_err"]),
        bpst_s_w=float(s2["s_w"]),
        m_c_crossing=float(s2["m_c"]),
        closest_086=float(s2["closest_086"]),
        second_086=float(s2["second_086"]),
        q_ov_m0=float(s2["q_ov_m0"]),
        q_ov_m1=float(s2["q_ov_m1"]),
        delta_n_minus=int(s2["delta_n_minus"]),
        q_ov_vac=float(s2["q_ov_vac"]),
        spec_gauge_err=float(s2["spec_gauge_err"]),
        det_hol_pert_n8=float(s3["det_hol_pert_n8"]),
        det_hol_pert_n4=float(s3["det_hol_pert_n4"]),
        min_sv_pert_n8=float(s3["min_sv_pert_n8"]),
        min_sv_pert_n4=float(s3["min_sv_pert_n4"]),
        sgn_m_ratio_pert=float(s3["sgn_m_ratio_pert"]),
        det_hol_clean_n4=float(s3["det_hol_clean_n4"]),
        det_hol_contr=float(s3["det_hol_contr"]),
        sgn_m_ratio_contr=float(s3["sgn_m_ratio_contr"]),
        witten_parity_nd4=int(s3["witten_parity_nd4"]),
    )


# =============================================================================
# 3. L0.4.7: 4D HIGHER-DERIVATIVE 3-FORM DICHOTOMY, ISRAEL-STEWART ODE, & NEC
# =============================================================================


@dataclass(frozen=True)
class Hd3FormDichotomyIsraelStewartBeltramiResult:
    passed_all_assertions: bool
    bank_err: float
    c_is_bank_sq: float
    max_re_eig_bank: float
    p_rk4_tr: float
    p_rk4_fin: float
    max_bianchi: float
    max_c_is_q_sq: float
    min_nec_relax: float
    min_q_ratio: float
    lam_final: float
    pi_final: float
    s_ent_final: float
    p_rk2_ns: float
    ns_max_e_cons_err: float
    ns_max_lamb_proj: float
    ns_spatial_drift_12_24: float
    ns_strain_ens_err_24: float


@lru_cache(maxsize=1)
def verify_hd_3form_dichotomy_israel_stewart_and_beltrami_nec() -> Hd3FormDichotomyIsraelStewartBeltramiResult:
    """Verify `L0.4.7_OSTROGRADSKY_4FORM_GHOST_NOGO_ISRAEL_STEWART_DISSIPATION_AND_VISCOUS_NS_NEC` & `NG-IV.44`."""
    from . import _round17_viscous_4form_and_hvp_spin32 as t17c

    r = t17c.section1_ostrogradsky_nogo_and_israel_stewart_viscous_nec()
    return Hd3FormDichotomyIsraelStewartBeltramiResult(
        passed_all_assertions=True,
        bank_err=float(r["bank_err"]),
        c_is_bank_sq=float(r["c_is_bank_sq"]),
        max_re_eig_bank=float(r["max_re_eig_bank"]),
        p_rk4_tr=float(r["p_rk4_tr"]),
        p_rk4_fin=float(r["p_rk4_fin"]),
        max_bianchi=float(r["max_bianchi"]),
        max_c_is_q_sq=float(r["max_c_is_q_sq"]),
        min_nec_relax=float(r["min_nec_relax"]),
        min_q_ratio=float(r["min_q_ratio"]),
        lam_final=float(r["lam_final"]),
        pi_final=float(r["Pi_final"]),
        s_ent_final=float(r["S_ent_final"]),
        p_rk2_ns=float(r["p_rk2_ns"]),
        ns_max_e_cons_err=float(r["ns_max_e_cons_err"]),
        ns_max_lamb_proj=float(r["ns_max_lamb_proj"]),
        ns_spatial_drift_12_24=float(r["ns_spatial_drift_12_24"]),
        ns_strain_ens_err_24=float(r["ns_strain_ens_err_24"]),
    )


# =============================================================================
# 4. L6.1.8: RARITA-SCHWINGER PROJECTORS, NG-IV.45, & PASCALUTSA-TJON DECOUPLING
# =============================================================================


@dataclass(frozen=True)
class RaritaSchwingerPascalutsaTjonDecouplingResult:
    passed_all_assertions: bool
    max_bank_err: float
    max_proj_alg_err: float
    max_p_constr_err: float
    max_g_constr_err: float
    min_naive_p_norm: float
    min_naive_p12_norm: float
    max_pt_em_ward: float
    max_pt_rs_ward: float
    max_pt_p22_err: float
    max_pt_p12_err: float
    max_pt_prop_spin12_leak: float
    da_e_vp_dipole: float
    da_e_hlbl_pol_sq: float
    da_e_dim8_pol: float
    dnu_lamb_2s_delta_hz: float
    dnu_lamb_2s_delta_khz: float


@lru_cache(maxsize=1)
def verify_rarita_schwinger_nogo_and_pascalutsa_tjon_decoupling() -> RaritaSchwingerPascalutsaTjonDecouplingResult:
    """Verify `L6.1.8_RARITA_SCHWINGER_GAUGE_INVARIANT_SPIN32_DECOUPLING_AND_MINIMAL_NOGO` & `NG-IV.45`."""
    from . import _round17_viscous_4form_and_hvp_spin32 as t17c

    r = t17c.section2_rarita_schwinger_decoupling_and_nogo()
    return RaritaSchwingerPascalutsaTjonDecouplingResult(
        passed_all_assertions=True,
        max_bank_err=float(r["max_bank_err"]),
        max_proj_alg_err=float(r["max_proj_alg_err"]),
        max_p_constr_err=float(r["max_p_constr_err"]),
        max_g_constr_err=float(r["max_g_constr_err"]),
        min_naive_p_norm=float(r["min_naive_p_norm"]),
        min_naive_p12_norm=float(r["min_naive_p12_norm"]),
        max_pt_em_ward=float(r["max_pt_em_ward"]),
        max_pt_rs_ward=float(r["max_pt_rs_ward"]),
        max_pt_p22_err=float(r["max_pt_p22_err"]),
        max_pt_p12_err=float(r["max_pt_p12_err"]),
        max_pt_prop_spin12_leak=float(r["max_pt_prop_spin12_leak"]),
        da_e_vp_dipole=float(r["da_e_vp_dipole"]),
        da_e_hlbl_pol_sq=float(r["da_e_hlbl_pol_sq"]),
        da_e_dim8_pol=float(r["da_e_dim8_pol"]),
        dnu_lamb_2s_delta_hz=float(r["dnu_Lamb_2S_Delta_Hz"]),
        dnu_lamb_2s_delta_khz=float(r["dnu_Lamb_2S_Delta_kHz"]),
    )


# =============================================================================
# 5. L6.4.7: DISPERSIVE HVP, SYMPY N_c=3 WZW ANOMALY, & PION-POLE HLbL BENCHMARK
# =============================================================================


@dataclass(frozen=True)
class DispersiveHvpWzwPionHlblResult:
    passed_all_assertions: bool
    c2_vp_144: float
    c2_vp_drift_96_144: float
    c2_vp_err_vs_elend: float
    a_mu_hvp_144: float
    hvp_drift: float
    gamma_pi0_nc3_ev: float
    a_mu_hlbl_48: float
    hlbl_drift: float


@lru_cache(maxsize=1)
def verify_dispersive_hvp_wzw_anomaly_and_pion_pole_hlbl() -> DispersiveHvpWzwPionHlblResult:
    """Verify `L6.4.7_DISPERSIVE_HVP_GOUNARIS_SAKURAI_AND_WZW_PION_POLE_HLBL_BENCHMARK`."""
    from . import _round17_viscous_4form_and_hvp_spin32 as t17c

    r = t17c.section3_dispersive_hvp_and_wzw_pion_hlbl()
    return DispersiveHvpWzwPionHlblResult(
        passed_all_assertions=True,
        c2_vp_144=float(r["c2_vp_144"]),
        c2_vp_drift_96_144=float(r["c2_vp_drift_96_144"]),
        c2_vp_err_vs_elend=float(r["c2_vp_err_vs_elend"]),
        a_mu_hvp_144=float(r["a_mu_hvp_144"]),
        hvp_drift=float(r["hvp_drift"]),
        gamma_pi0_nc3_ev=float(r["gamma_pi0_nc3_eV"]),
        a_mu_hlbl_48=float(r["a_mu_hlbl_48"]),
        hlbl_drift=float(r["hlbl_drift"]),
    )
