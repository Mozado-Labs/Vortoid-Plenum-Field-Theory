r"""Round 51 Campaign Z8 DAG Wrapper — `L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER` (`CERTIFIED_BU`).

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from ._round51_chiral_16weyl_smg_thermodynamic_limit_closures import (
    run_round51_fast_smoke_core,
    verify_round51_chiral_16weyl_smg_thermodynamic_limit_closures,
)


@dataclass(frozen=True)
class Round51ChiralSMGClosureResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axioms_print_count: int
    spin10_cov_err: float
    sm_equiv_err: float
    oh2_equiv_err: float
    delta_neut_g0: float
    delta_neut_g4: float
    delta_sp_g4: float
    kappa_c_large_n: float
    pms_m_l5: float
    fm_m_l5: float
    m_res_ls14: float
    delta_mir_ls14: float
    sigma_min_l4: float
    bdg_sv_gauge_err: float
    phys_left_chiral_asym: float
    pms_gauge_mass_trace: float
    nogo106c_fm_gen_trace: float
    raw: Dict[str, Any]


def run_round51_fast_smoke() -> Dict[str, Any]:
    """Fast unmarked algebraic & offline Lean 4 §33 smoke check (< 0.3s)."""
    return run_round51_fast_smoke_core()


def verify_l531_chiral_16weyl_smg_thermodynamic_limit_closures() -> Round51ChiralSMGClosureResult:
    """Run full 4-pillar pure-BU verification for `L5.3.1_OPEN_CHIRAL_SMG_INTERNAL_FIBER`."""
    raw = verify_round51_chiral_16weyl_smg_thermodynamic_limit_closures()
    lean = raw["lean"]
    p1 = raw["pillar1_spin10_and_nogo106a"]
    p2 = raw["pillar2_kato_4site_and_o10_mc"]
    p3 = raw["pillar3_double_scaling_and_nogo106b"]
    p4 = raw["pillar4_local_gsm_bdg_and_nogo106c"]
    return Round51ChiralSMGClosureResult(
        passed_all_assertions=bool(raw["passed_all_assertions"]),
        lean_decl_present=bool(lean["lean_decl_present"]),
        lean_zero_sorry=bool(lean["lean_zero_sorry"]),
        lean_axioms_print_count=int(lean["lean_axioms_print_count"]),
        spin10_cov_err=float(p1["cov_err"]),
        sm_equiv_err=float(p1["sm_equiv_err"]),
        oh2_equiv_err=float(p1["oh2_equiv_err"]),
        delta_neut_g0=float(p2["delta_neut_g0"]),
        delta_neut_g4=float(p2["ed_scan"]["G=4"]["delta_neut"]),
        delta_sp_g4=float(p2["ed_scan"]["G=4"]["delta_sp"]),
        kappa_c_large_n=float(p2["kappa_c_large_n"]),
        pms_m_l5=float(p2["pms_mc"][5]["mean_m"]),
        fm_m_l5=float(p2["fm_mc"][5]["mean_m"]),
        m_res_ls14=float(p3["ls_scan"][14]["m_res_phys"]),
        delta_mir_ls14=float(p3["ls_scan"][14]["delta_mir"]),
        sigma_min_l4=float(p3["vol_scan"][4]["sigma_min_mir"]),
        bdg_sv_gauge_err=float(p4["sv_invariance_err"]),
        phys_left_chiral_asym=float(p4["phys_left_chiral_asym"]),
        pms_gauge_mass_trace=float(p4["pms_gauge_mass_trace"]),
        nogo106c_fm_gen_trace=float(p4["nogo106c_fm_gen_trace"]),
        raw=raw,
    )
