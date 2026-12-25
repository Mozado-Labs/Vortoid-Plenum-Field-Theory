"""Tests for Pillar 18: End-to-end mathematical consistency, dimensional scaling & LaTeX self-containment audit."""

from __future__ import annotations

import math
from pathlib import Path
import re

import pytest
import sympy as sp

from pft5.manuscript_math_audit import (
    audit_asymptotic_3pn_robin_expansion,
    audit_latex_self_containment_and_references,
    audit_soliton_scale_and_3d_bogomolnyi_bound,
    audit_universal_kappa_g_and_weitzenbock_signs,
)

pytestmark = pytest.mark.slow


def test_soliton_scale_and_3d_bogomolnyi_bound() -> None:
    res = audit_soliton_scale_and_3d_bogomolnyi_bound()
    assert res.radial_pitch_residual_general_ell == 0
    assert res.angular_pitch_residual_general_ell == 0
    assert res.bogomolnyi_identity_residual == 0
    assert sp.simplify(res.symbolic_energy_over_ell_d - sp.Rational(7, 8) / sp.pi**2) == 0

    # Non-radial 3D De Rham / Hopf degree invariance holds even on strongly sheared, off-center 3D maps
    assert res.nonradial_3d_cross_term_rel_error < 1e-3
    assert abs(res.nonradial_3d_topological_cross_term - 7.0 / (8.0 * math.pi**2)) < 1e-4

    # Fixed-microscopic-pitch scale penalty comparison
    assert abs(res.fixed_pitch_min_lambda - 1.0) < 1e-12
    assert abs(res.fixed_pitch_second_deriv_at_1 - 25.4719153) < 1e-5
    assert abs(res.fixed_pitch_energy_at_2p2 - 39.5598012) < 1e-5

    # Finite-box [-5, 5]^3 24^3 grid charge matches analytical BPS reference on the same stencil (no unwinding)
    assert abs(res.grid_24_relaxed_charge_2nd_order - res.grid_24_bps_charge_2nd_order) < 0.04
    assert abs(res.grid_24_relaxed_charge_4th_order - res.grid_24_bps_charge_4th_order) < 0.03
    assert 0.90 < res.grid_24_bps_charge_4th_order < 0.98


def test_universal_kappa_g_and_weitzenbock_signs() -> None:
    res = audit_universal_kappa_g_and_weitzenbock_signs()
    assert res.weitzenbock_ricci_boundary_residual == 0
    assert res.static_isotropic_ratio == 1
    assert res.gravito_magnetic_lagrangian_coeff == sp.Rational(1, 4)
    assert res.lense_thirring_poisson_coeff == 16
    assert res.frw_friedmann_residual == 0
    assert res.has_mixed_irreducible_signs is True


def test_asymptotic_3pn_robin_expansion() -> None:
    res = audit_asymptotic_3pn_robin_expansion()
    m = sp.Symbol("m", positive=True)
    cp = sp.Symbol("c_p", positive=True)
    assert sp.simplify(res.c2_coeff - 5 * m) == 0
    assert sp.simplify(res.c3_coeff - (sp.Rational(2, 3) - 15 * m**2)) == 0
    assert sp.simplify(res.c_N3_coeff - (16 * sp.pi * cp**2) / (3 * (sp.Rational(7, 8) / sp.pi**2))) == 0
    assert res.robin_f_residual_order >= 4
    assert res.robin_N_residual_order >= 4


def test_latex_self_containment_and_references() -> None:
    theory_dir = Path(__file__).resolve().parents[1] / "theory"
    main_tex_path = theory_dir / "main.tex"
    supp_tex_path = theory_dir / "computational_verification_supplement.tex"

    res = audit_latex_self_containment_and_references(main_tex_path)
    assert res.defined_labels_count >= 30
    assert res.missing_refs == ()
    assert res.missing_figures == ()
    assert res.defined_bibitems_count >= 15
    assert res.missing_citations == ()
    assert res.unused_bibitems == ()
    assert res.forbidden_external_mentions == ()
    assert res.has_inconsistent_16pi_kappaG is False
    assert res.has_explicit_ell_d_in_rho_def is True
    assert res.has_psi_d_in_master_action is True

    # Paper I is strictly standalone pure-proof with zero appendices or code/test references
    main_tex_text = main_tex_path.read_text(encoding="utf-8")
    assert r"\appendix" not in main_tex_text
    assert ".py" not in main_tex_text
    assert "pytest" not in main_tex_text.lower()

    # Pre-submission R1 / R2 / M6 regression guards on Paper I (main.tex)
    assert r"\bar{\theta}_{\mathrm{strong}}" not in main_tex_text
    assert r"\overline{\theta}_{\mathrm{strong}}" not in main_tex_text
    assert "virialized standing-vortex" not in main_tex_text
    assert "virialized standing-cell" not in main_tex_text
    assert r"2\arctan(1/r)" not in main_tex_text
    for blk in re.findall(r"\\begin\{(?:theorem|proposition)\}.*?\\end\{(?:theorem|proposition)\}", main_tex_text, flags=re.DOTALL):
        for sent in re.split(r"(?<=[.!?])\s+", blk):
            if re.search(r"\|q_p\|\s*=\s*\|q_e\|", sent):
                assert "lies in the electroweak companion scope" in sent
    m_p7 = re.search(r"\\begin\{equation\}.*?\\label\{eq:p7-coframe-tuple\}.*?\\end\{equation\}", main_tex_text, flags=re.DOTALL)
    assert m_p7 is not None
    assert "(-1, -2, -2, -4, 0, +8, +4)" in m_p7.group(0)
    for req_lbl in (
        r"\label{thm:alexander-mctague-bcc-nucleation}",
        r"\label{thm:disphenoid-rt0-port-impedance}",
        r"\label{thm:hydro-skyrme-equivalence}",
    ):
        assert req_lbl in main_tex_text

    # Computational verification supplement must also pass full self-containment closure
    supp_res = audit_latex_self_containment_and_references(supp_tex_path)
    assert supp_res.missing_refs == ()
    assert supp_res.missing_figures == ()
    assert supp_res.missing_citations == ()
    assert supp_res.unused_bibitems == ()
    assert supp_res.forbidden_external_mentions == ()
    assert supp_res.has_inconsistent_16pi_kappaG is False
