#!/usr/bin/env python3
"""Post-hoc scale sensitivity of roll detection; never changes the verdict."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib

import numpy as np
from scipy import ndimage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=pathlib.Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "v2_diagnostics", pathlib.Path(__file__).with_name("diagnostics.py")
    )
    assert spec is not None and spec.loader is not None
    diag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    report: dict[str, object] = {"purpose": "post-hoc scale sensitivity; verdict unchanged", "depths": []}
    for path in sorted(args.artifacts.glob("h*/convection_fields.npz")):
        data = np.load(path)
        base = {"x": data["x"], "y": data["y"], "u": data["u"], "v": data["v"]}
        rows = []
        for sigma in (1, 2, 3, 4, 5):
            field = {
                key: ndimage.gaussian_filter(value, sigma=sigma, mode="nearest")
                if key in {"u", "v"}
                else value
                for key, value in base.items()
            }
            psi, _omega = diag.streamfunction(field)
            rolls = diag.detect_rolls(field, psi)
            rows.append(
                {
                    "gaussian_sigma_grid_cells": sigma,
                    "roll_count": len(rolls),
                    "directions": [roll["direction"] for roll in rolls],
                    "circulations_m2_per_s": [roll["circulation_m2_per_s"] for roll in rolls],
                }
            )
        report["depths"].append({"artifact": str(path), "rows": rows})  # type: ignore[union-attr]
    output = args.artifacts / "scale_diagnostic.json"
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
