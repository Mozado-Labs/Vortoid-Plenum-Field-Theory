"""DAG verification wrapper for L4.4.17 & L7.3.14 (Round 99, M-02b, Core Lean 4 §81)."""
from __future__ import annotations

from typing import Any, Dict

from pft5._round99_os_regulator_universality_and_redheffer_echo_cavity import (
    run_round99_fast_smoke,
    run_round99_full_verification,
)


def verify_l4417_l7314_fast_smoke() -> Dict[str, Any]:
    return run_round99_fast_smoke()


def verify_l4417_l7314_full_closure(quick: bool = False) -> Dict[str, Any]:
    return run_round99_full_verification(quick=quick)
