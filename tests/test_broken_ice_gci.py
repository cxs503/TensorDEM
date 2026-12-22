"""Tests for the broken-ice GCI study (campaign node p9033w3-n07).

Covers the Roache/ASME V&V 20-2009 math on exact ``f = f0 + C h**p``
solutions (where the true order and error are known analytically), the
non-monotone honest-fail path, the study spec construction (three levels per
axis, constant ratio, middle level == base case) and the verdict logic.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensordem.broken_ice_resistance.gci import (AxisLevel, axis_gci,  # noqa: E402
                                                 gci_bracket,
                                                 observed_order,
                                                 refinement_factor_needed,
                                                 study_verdict)
from tensordem.broken_ice_resistance.ledger import CaseSpec  # noqa: E402


def _exact(p: float, c: float, f0: float, h: float) -> float:
    return f0 + c * h ** p


class TestObservedOrder:
    def test_recovers_exact_order(self):
        f0, c, p, r = 100.0, 7.0, 1.8, 2.0
        h1, h2, h3 = 1.0, r, r ** 2
        f1, f2, f3 = (_exact(p, c, f0, h) for h in (h1, h2, h3))
        assert observed_order(f1, f2, f3, r) == pytest.approx(p, rel=1e-10)

    def test_non_monotone_returns_none(self):
        # sign flip: (f3 - f2) / (f2 - f1) < 0
        assert observed_order(10.0, 12.0, 11.0, 2.0) is None

    def test_zero_denominator_returns_none(self):
        assert observed_order(10.0, 10.0, 12.0, 2.0) is None

    def test_ratio_must_exceed_one(self):
        with pytest.raises(ValueError):
            observed_order(1.0, 2.0, 4.0, 1.0)


class TestGciBracket:
    def test_brackets_true_error(self):
        # GCI must be an *upper* bracket of the true fine-level error
        # (that is the point of the safety factor C_s = 1.25).
        f0, c, p, r = 100.0, 7.0, 1.8, 2.0
        h1, h2, h3 = 1.0, r, r ** 2
        f1, f2, f3 = (_exact(p, c, f0, h) for h in (h1, h2, h3))
        out = gci_bracket(f1, f2, f3, r)
        true_error = abs(f1 - f0)
        assert out["order"] == pytest.approx(p, rel=1e-10)
        assert out["regime"] == "asymptotic"
        assert out["gci_fine"] * abs(f1) >= true_error * (1.0 - 1e-9)

    def test_non_monotone_is_honest(self):
        out = gci_bracket(10.0, 12.0, 11.0, 2.0)
        assert out["order"] is None
        assert out["gci_fine"] is None
        assert out["regime"] == "non_monotone"

    def test_negative_order_is_honest_none(self):
        # monotone but increments shrink the wrong way (p < 0): no GCI
        out = gci_bracket(28.84, 23.64, 20.42, 1.5)
        assert out["order"] is not None and out["order"] < 0.0
        assert out["gci_fine"] is None
        assert out["gci_asymptotic"] is None
        assert out["regime"] == "non_asymptotic"

    def test_pre_asymptotic_uses_larger_safety_factor(self):
        # p < 1 -> C_s = 3.0
        f0, c, p, r = 100.0, 7.0, 0.5, 2.0
        h1, h2, h3 = 1.0, r, r ** 2
        f1, f2, f3 = (_exact(p, c, f0, h) for h in (h1, h2, h3))
        out = gci_bracket(f1, f2, f3, r)
        assert out["order"] == pytest.approx(p, rel=1e-10)
        assert out["regime"] == "pre_asymptotic"
        assert out["safety_factor"] == 3.0


class TestRefinementFactor:
    def test_factor_reaches_tolerance(self):
        f0, c, p, r = 100.0, 7.0, 1.8, 2.0
        h1, h2, h3 = 1.0, r, r ** 2
        f1, f2, f3 = (_exact(p, c, f0, h) for h in (h1, h2, h3))
        tol = 0.01
        factor = refinement_factor_needed(f1, f2, f3, r, tol)
        assert factor is not None and factor > 1.0
        # the factor is defined so that the absolute error at the new level
        # equals tol * |f1| (fine value as proxy for the exact value)
        h_new = h1 / factor
        assert abs(_exact(p, c, f0, h_new) - f0) == pytest.approx(
            tol * abs(f1), rel=1e-9)

    def test_already_converged_returns_one(self):
        f0, c, p, r = 100.0, 0.05, 1.8, 2.0
        h1, h2, h3 = 1.0, r, r ** 2
        f1, f2, f3 = (_exact(p, c, f0, h) for h in (h1, h2, h3))
        assert refinement_factor_needed(f1, f2, f3, r, 0.03) == 1.0

    def test_non_monotone_not_estimable(self):
        assert refinement_factor_needed(10.0, 12.0, 11.0, 2.0, 0.03) is None

    def test_unphysical_error_not_estimable(self):
        # e1 >= 100 % of the value: asymptotic model invalid -> None
        assert refinement_factor_needed(16.49, 23.64, 33.46, 1.6, 0.03) is None


class TestAxisAndVerdict:
    def _levels(self, f1, f2, f3):
        return [AxisLevel(label=lab, value=v, resistance_kN=f, sem_kN=0.0,
                          steps=1, wall_time_s=1.0)
                for lab, v, f in (("fine", 1.0, f1),
                                  ("medium", 2.0, f2),
                                  ("coarse", 4.0, f3))]

    def test_converged_axis(self):
        f0, c, p, r = 100.0, 0.2, 1.8, 2.0
        f1, f2, f3 = (_exact(p, c, f0, h) for h in (1.0, r, r ** 2))
        out = axis_gci(self._levels(f1, f2, f3), r)
        assert out["converged"] is True
        assert out["gci_fine"] <= 0.03
        assert out["refinement_factor_needed"] == 1.0

    def test_not_converged_axis_reports_factor(self):
        f0, c, p, r = 100.0, 7.0, 1.8, 2.0
        f1, f2, f3 = (_exact(p, c, f0, h) for h in (1.0, r, r ** 2))
        out = axis_gci(self._levels(f1, f2, f3), r)
        assert out["converged"] is False
        assert out["refinement_factor_needed"] is not None
        assert out["refinement_factor_needed"] > 1.0

    def test_non_monotone_axis_is_not_converged(self):
        out = axis_gci(self._levels(10.0, 12.0, 11.0), 2.0)
        assert out["converged"] is False
        assert out["refinement_factor_needed"] is None

    def test_uncertainty_quadrature(self):
        lv = self._levels(100.0, 101.0, 103.0)
        lv[0] = AxisLevel(label="fine", value=1.0, resistance_kN=100.0,
                          sem_kN=0.5, steps=1, wall_time_s=1.0)
        out = axis_gci(lv, 2.0)
        gci = out["gci_fine"]
        assert out["uncertainty_fine"] == pytest.approx(
            math.hypot(gci, 2.0 * 0.5 / 100.0), rel=1e-12)

    def test_study_verdict(self):
        ok = axis_gci(self._levels(*(_exact(1.8, 0.2, 100.0, h)
                                     for h in (1.0, 2.0, 4.0))), 2.0)
        bad = axis_gci(self._levels(*(_exact(1.8, 7.0, 100.0, h)
                                      for h in (1.0, 2.0, 4.0))), 2.0)
        assert study_verdict({"a": ok})["verdict"] == "CONVERGED"
        v = study_verdict({"a": ok, "b": bad})
        assert v["verdict"] == "NOT_CONVERGED"
        assert v["max_refinement_factor"] == bad["refinement_factor_needed"]


class TestStudySpecs:
    @staticmethod
    def _study_module():
        import importlib.util
        path = ROOT / "benchmarks" / "broken_ice_gci_study.py"
        spec = importlib.util.spec_from_file_location("broken_ice_gci_study", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_nine_specs_middle_is_base(self):
        mod = self._study_module()
        specs = mod.build_specs()
        assert len(specs) == 9
        for axis, (ratio, levels) in mod.AXES.items():
            a = specs[f"{axis}_medium"].as_dict()
            b = mod.BASE.as_dict()
            a.pop("name"); b.pop("name")
            assert a == b
            # constant refinement ratio across the three levels
            key = next(iter(levels["fine"]))
            vals = [levels[lab][key] for lab in ("fine", "medium", "coarse")]
            assert vals[1] / vals[0] == pytest.approx(ratio, rel=1e-12)
            assert vals[2] / vals[1] == pytest.approx(ratio, rel=1e-12)

    def test_base_case_is_campaign_case(self):
        mod = self._study_module()
        assert mod.BASE.speed_m_s == 3.0
        assert mod.BASE.thickness_m == 0.3
        assert mod.BASE.concentration == 0.6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
