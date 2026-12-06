#!/usr/bin/env python
"""DEM-DIRECT-SHEAR-CALIB -- thin wrapper around the live benchmark.

The live benchmark is ``benchmarks/DEM-DIRECT-SHEAR-MU-CALIB`` (code
``DEM-DIRECT-SHEAR-MU-CALIB``, the anchor of the BENCH-DEM-DIRECT-SHEAR-MU-CALIB
mission).  This directory keeps the original code name of the design ticket
(m28917) and runs *the same* case, so that the verdict of both directories is
machine-generated from one implementation instead of two hand-written ones.

    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB/run.py
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB/run.py --mu 0.5 --sigma 4000
"""
import json
import os
import sys

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "dem_direct_shear_mu_calib",
    os.path.join(REPO, "benchmarks", "DEM-DIRECT-SHEAR-MU-CALIB", "run.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# the wrapper writes its verdict + artifacts into *this* directory
_mod.BENCHMARK_DIR = HERE
_mod.ARTIFACTS_DIR = os.path.join(HERE, "artifacts")
_mod.VERDICT_PATH = os.path.join(HERE, "verdict.json")


def main():
    argv = sys.argv[1:]
    # the live benchmark reads the case spec from its own directory; the case
    # file is identical (the wrapper keeps the design-ticket name only)
    if "--case" not in argv:
        argv = ["--case", os.path.join(REPO, "benchmarks",
                                       "DEM-DIRECT-SHEAR-MU-CALIB", "case.json")] + argv
    sys.argv = ["run.py"] + argv
    rc = _mod.main()
    with open(_mod.VERDICT_PATH) as fh:
        verdict = json.load(fh)
    print("[wrapper] %s -> %s (mu_macro = %.4f, rel_error = %.2f%%)"
          % (_mod.VERDICT_PATH, verdict["verdict"],
             verdict["got"]["mu_macro"], 100.0 * verdict["rel_error"]))
    return rc


if __name__ == "__main__":
    sys.exit(main())