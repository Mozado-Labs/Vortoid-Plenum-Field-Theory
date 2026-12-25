r"""Round 52 Campaign Z6 DAG Wrapper — `L4.4.9_OPEN_BOOST_CPS` (`CERTIFIED_BU`).

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from ._round52_dynamical_stroboscopic_b4_and_nonperturbative_boost_closures import (
    run_round52_fast_smoke_core,
    verify_round52_dynamical_stroboscopic_b4_and_nonperturbative_boost_closures,
)


@dataclass(frozen=True)
class Round52DynamicalBoostCPSResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axioms_print_count: int
    r_stag_l8: float
    p_rk4_pde: float
    nogo107a_r_l8: float
    d2f_tot_l4: float
    d2f_tot_l6: float
    d2f_tot_l8: float
    d2f_naive_l4: float
    p_rk4_mod: float
    shamir_dw_conj_err: float
    orbit_eb_cancel_err: float
    mc_l6_p_diff: float
    mc_l6_p_diff_err: float
    nogo107b_aniso_p_diff: float
    max_aether_c: float
    dim6_shift_me: float
    dim6_shift_1pev: float
    nogo107c_ir_ng58: float
    raw: Dict[str, Any]


def run_round52_fast_smoke() -> Dict[str, Any]:
    """Fast unmarked algebraic & offline Lean 4 §34 smoke check (< 0.3s)."""
    return run_round52_fast_smoke_core()


def verify_l449_dynamical_stroboscopic_b4_and_nonperturbative_boost_closures() -> Round52DynamicalBoostCPSResult:
    """Run full 4-pillar pure-BU verification for `L4.4.9_OPEN_BOOST_CPS`."""
    raw = verify_round52_dynamical_stroboscopic_b4_and_nonperturbative_boost_closures()
    lean = raw["lean"]
    p1 = raw["pillar1_stroboscopic_sync_and_nogo107a"]
    p2 = raw["pillar2_full_spectrum_ctau1_min"]
    p3 = raw["pillar3_nonperturbative_b4_and_mc"]
    p4 = raw["pillar4_aether_and_boost_rg"]
    return Round52DynamicalBoostCPSResult(
        passed_all_assertions=bool(raw["passed_all_assertions"]),
        lean_decl_present=bool(lean["lean_decl_present"]),
        lean_zero_sorry=bool(lean["lean_zero_sorry"]),
        lean_axioms_print_count=int(lean["lean_axioms_print_count"]),
        r_stag_l8=float(p1["sync_vols"][8]["r_stag_final"]),
        p_rk4_pde=float(p1["p_rk4_pde"]),
        nogo107a_r_l8=float(p1["nogo107a_vols"][8]["r_stag_final"]),
        d2f_tot_l4=float(p2["d2f_tot_l4"]),
        d2f_tot_l6=float(p2["d2f_tot_l6"]),
        d2f_tot_l8=float(p2["d2f_tot_l8"]),
        d2f_naive_l4=float(p2["d2f_naive_l4"]),
        p_rk4_mod=float(p2["p_rk4_mod"]),
        shamir_dw_conj_err=float(p3["shamir_dw_conj_err"]),
        orbit_eb_cancel_err=float(p3["orbit_eb_cancel_err"]),
        mc_l6_p_diff=float(p3["mc_l6_iso"]["p_diff"]),
        mc_l6_p_diff_err=float(p3["mc_l6_iso"]["p_diff_err"]),
        nogo107b_aniso_p_diff=float(p3["nogo107b_mc_l4_aniso"]["p_diff"]),
        max_aether_c=float(p4["max_aether_c"]),
        dim6_shift_me=float(p4["dim6_shift_me"]),
        dim6_shift_1pev=float(p4["dim6_shift_1pev"]),
        nogo107c_ir_ng58=float(p4["nogo107c_ir_ng58"]),
        raw=raw,
    )
