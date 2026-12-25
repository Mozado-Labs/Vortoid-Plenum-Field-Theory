"""DAG wrapper for Round 128 (`U-11` -> `L7.3.21` & `L7.3.21a_NOGO`, Lean 4 §110)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round128_u11_medium_heavy_nuclear_rhb_magic_shells_beta_decay_and_rprocess_closure import (
    run_round128_fast_smoke,
    run_round128_full_verification,
)


def verify_l7321_fast_smoke() -> Dict[str, Any]:
    """Run fast Guard 0 + Lean 4 §110 + Pillar 1 symbolic + quick numerical smoke."""
    return run_round128_fast_smoke()


def verify_l7321_full_closure(quick: bool = False) -> Dict[str, Any]:
    """Run complete Round 128 U-11 medium/heavy nuclear RHB, magic shells & pn-QRPA audit."""
    return run_round128_full_verification(quick=quick)


__all__ = ["verify_l7321_fast_smoke", "verify_l7321_full_closure"]
