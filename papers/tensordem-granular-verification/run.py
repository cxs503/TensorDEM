#!/usr/bin/env python3
"""Bit-reproducible runner for the m30531 Bagnold n(phi) sweep.

Executes ``bagnold_phi_sweep.py`` (the same file whose sha256 is recorded in
``data/bagnold_phi_sweep.json``) and regenerates the sweep output.  The
simulation is deterministic (fixed seed 20261112), so re-running this script
reproduces every number in the output bit-for-bit.

Usage
-----
    python papers/tensordem-granular-verification/run.py [--force]
"""
import sys
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # this directory (module)
sys.path.insert(0, str(HERE.parents[1] / "src"))    # repo src

import bagnold_phi_sweep  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(bagnold_phi_sweep.main())
