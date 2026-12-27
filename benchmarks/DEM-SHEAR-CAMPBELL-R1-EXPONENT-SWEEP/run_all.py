#!/usr/bin/env python3
"""Full-sweep entry point for DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP.

Thin wrapper around :mod:`run` (same directory) kept so the round-1
reproduction command
``PYTHONPATH=src python benchmarks/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/run_all.py``
runs the corrected homogeneous-shear sweep end to end.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run as bench  # noqa: E402


if __name__ == "__main__":
    sys.exit(bench.main())
