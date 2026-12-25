r"""Round 53 Campaign Z5 DAG Wrapper — `L4.3.9_OPEN_4D_CONVERGENCE` (`CERTIFIED_BU`).

Not eagerly imported in `pft5/__init__.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from ._round53_nonperturbative_4d_simplicial_cartan_regge_evolution_closures import (
    run_round53_fast_smoke_core,
    verify_round53_nonperturbative_4d_simplicial_cartan_regge_evolution_closures,
)


@dataclass(frozen=True)
class Round53Simplicial4DConvergenceResult:
    passed_all_assertions: bool
    lean_decl_present: bool
    lean_zero_sorry: bool
    lean_axioms_print_count: int
    p_gowdy_p: float
    p_gowdy_lam: float
    p_ecr_8_16: float
    p_3d_l2: float
    p_3d_linf: float
    nogo108a_lin_lam_err: float
    r_min_fin: float
    r_max_fin: float
    p_coframe: float
    p_det: float
    p_kret: float
    p_rk4_bounce: float
    bounce_v_min: float
    nogo108a_stat_lor: int
    mc_min_v_nx4: float
    mc_hol_ratio_48_12: float
    nogo108b_min_v: float
    nogo108b_var_blowup: float
    bianchi_max_err: float
    p_ev_em: float
    p_ev_grav: float
    nogo108c_fv_blowup: float
    raw: Dict[str, Any]


def run_round53_fast_smoke() -> Dict[str, Any]:
    """Fast unmarked algebraic & offline Lean 4 §35 smoke check (< 0.4s)."""
    return run_round53_fast_smoke_core()


def verify_l439_nonperturbative_4d_simplicial_cartan_regge_evolution_closures() -> Round53Simplicial4DConvergenceResult:
    """Run full 4-pillar pure-BU verification for `L4.3.9_OPEN_4D_CONVERGENCE`."""
    raw = verify_round53_nonperturbative_4d_simplicial_cartan_regge_evolution_closures()
    lean = raw["lean"]
    p1 = raw["pillar1_gowdy_ecr_and_3d_tt_gw"]
    p2 = raw["pillar2_lemaitre_schwarzschild_and_bounce"]
    p3 = raw["pillar3_nonperturbative_anticrumpling_mc"]
    p4 = raw["pillar4_bianchi_electrovacuum_and_fv_blowup"]
    return Round53Simplicial4DConvergenceResult(
        passed_all_assertions=bool(raw["passed_all_assertions"]),
        lean_decl_present=bool(lean["lean_decl_present"]),
        lean_zero_sorry=bool(lean["lean_zero_sorry"]),
        lean_axioms_print_count=int(lean["lean_axioms_print_count"]),
        p_gowdy_p=float(p1["p_gowdy_p"]),
        p_gowdy_lam=float(p1["p_gowdy_lam"]),
        p_ecr_8_16=float(p1["p_ecr_8_16"]),
        p_3d_l2=float(p1["p_3d_l2"]),
        p_3d_linf=float(p1["p_3d_linf"]),
        nogo108a_lin_lam_err=float(p1["nogo108a_lin_lam_err"]),
        r_min_fin=float(p2["r_min_fin"]),
        r_max_fin=float(p2["r_max_fin"]),
        p_coframe=float(p2["p_coframe"]),
        p_det=float(p2["p_det"]),
        p_kret=float(p2["p_kret"]),
        p_rk4_bounce=float(p2["p_rk4_bounce"]),
        bounce_v_min=float(p2["bounce_v_min"]),
        nogo108a_stat_lor=int(p2["nogo108a_stat_lor"]),
        mc_min_v_nx4=float(p3["vpft_vols"][4]["min_v"]),
        mc_hol_ratio_48_12=float(p3["hol_ratio_48_12"]),
        nogo108b_min_v=float(p3["nogo108b_ctrl"]["min_v"]),
        nogo108b_var_blowup=float(p3["var_blowup_ratio"]),
        bianchi_max_err=float(p4["bianchi_max_err"]),
        p_ev_em=float(p4["p_ev_em"]),
        p_ev_grav=float(p4["p_ev_grav"]),
        nogo108c_fv_blowup=float(p4["fv_blowup_norm"]),
        raw=raw,
    )
