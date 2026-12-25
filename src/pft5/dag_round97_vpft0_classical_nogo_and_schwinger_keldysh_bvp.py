"""DAG verification wrapper for L0.0.5 & L0.0.5a_NOGO (Round 97, C-04, Core Lean 4 §79)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round97_vpft0_classical_nogo_and_schwinger_keldysh_bvp import (
    run_round97_fast_smoke,
    run_round97_full_verification,
)


def verify_l005_fast_smoke() -> Dict[str, Any]:
    return run_round97_fast_smoke()


def verify_l005_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round97_full_verification(quick=quick)
