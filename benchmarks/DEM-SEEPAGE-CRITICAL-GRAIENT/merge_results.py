#!/usr/bin/env python3
"""Consolidate the main + sensitivity legs into one results bundle (m32122).

Reads the per-leg JSON files written by ``run.py`` and merges them into the
single ``results.json`` that the verdict and report read from (zero hand-typed
numbers: every figure in the report is injected from this file).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts" / "DEM-SEEPAGE-CRITICAL-GRAIENT"


def main() -> int:
    main = json.loads((ART / "results.json").read_text())
    legs = {}
    for tag in ("n300", "n1200", "iter800"):
        p = ART / f"sensitivity_{tag}.json"
        if p.exists():
            legs[tag] = json.loads(p.read_text())["main"]
    main["sensitivity"] = legs
    main["sensitivity_summary"] = {
        tag: {
            "n_particles": leg["config"]["n_particles"],
            "max_iter": leg["config"]["max_iter"],
            "i_c_measured": leg["comparison"]["i_c_measured"],
            "measured_porosity": leg["comparison"]["measured_porosity"],
            "rel_error_vs_spec_ref": leg["comparison"]["rel_error_vs_spec_ref"],
            "rel_error_vs_measured_porosity":
                leg["comparison"]["rel_error_vs_measured_porosity"],
            "pass": leg["comparison"]["pass_vs_spec_ref"],
        }
        for tag, leg in legs.items()
    }
    (ART / "results.json").write_text(
        json.dumps(main, indent=2, default=float) + "\n")
    print("merged sensitivity into", ART / "results.json")
    for tag, s in main["sensitivity_summary"].items():
        print(f"  {tag:8s} n={s['n_particles']:5d} i_c={s['i_c_measured']:.4f} "
              f"n_meas={s['measured_porosity']:.4f} "
              f"rel_ref={s['rel_error_vs_spec_ref']*100:.2f}% "
              f"rel_meas={s['rel_error_vs_measured_porosity']*100:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
