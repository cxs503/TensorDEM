#!/usr/bin/env python3
"""Reproducible run for m30390 unified granular verification."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from pathlib import Path
HERE = Path(__file__).resolve().parent
exec(open(HERE / "unified_verification.py").read())
if __name__ == "__main__":
    main()
