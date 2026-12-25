"""Thin standalone Proof DAG bridge for Round 146 (`FP-08` / `L7.3.24` & `L7.3.24a_NOGO`).

Never imported eagerly from `src/pft5/__init__.py`."""
from __future__ import annotations

from typing import Any, Dict


def verify_fp08_fast_smoke() -> Dict[str, Any]:
    from pft5._round146_fp08_nonspherical_raychaudhuri_singularity_evasion_and_kerr_no_hair_closure import run_round146_fp08_fast_smoke
    return run_round146_fp08_fast_smoke()


def verify_fp08_full() -> Dict[str, Any]:
    from pft5._round146_fp08_nonspherical_raychaudhuri_singularity_evasion_and_kerr_no_hair_closure import run_round146_fp08_full_closure
    return run_round146_fp08_full_closure()
