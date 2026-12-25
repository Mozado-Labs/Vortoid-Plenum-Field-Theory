"""Thin DAG bridge for VPFT Round 148 (`FP-05` / `L6.2.28` & `L6.2.28a_NOGO`).

Never imported eagerly from `src/pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def verify_fp05_fast_smoke() -> Dict[str, Any]:
    from pft5._round148_fp05_quantum_thermodynamics_jarzynski_crooks_landauer_and_eth_closure import run_round148_fast_smoke
    return run_round148_fast_smoke()


def verify_fp05_full() -> Dict[str, Any]:
    from pft5._round148_fp05_quantum_thermodynamics_jarzynski_crooks_landauer_and_eth_closure import run_round148_fp05_full_closure
    return run_round148_fp05_full_closure()
