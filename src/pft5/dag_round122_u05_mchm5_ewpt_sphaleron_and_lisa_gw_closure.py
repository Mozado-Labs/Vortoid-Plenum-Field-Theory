"""DAG wrapper for Round 122 (U-05 -> L5.2.29 & L5.2.29a_NOGO, Core Lean 4 sec 104)."""
from __future__ import annotations

from typing import Any, Dict

from ._round122_u05_mchm5_ewpt_sphaleron_and_lisa_gw_closure import (
    run_round122_fast_smoke,
    run_round122_full_verification,
)


def verify_l5229_fast_smoke() -> Dict[str, Any]:
    """Run Guard 0 AST quarantine, Lean 4 §104 presence, & pure-BU SymPy Pillar 1."""
    return run_round122_fast_smoke()


def verify_l5229_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run full 4-pillar U-05 MCHM5 EW crossover, sphaleron cogenesis, & LISA/DECIGO GW closure."""
    return run_round122_full_verification(quick=quick)
