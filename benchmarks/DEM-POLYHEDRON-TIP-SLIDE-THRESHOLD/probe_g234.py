#!/usr/bin/env python3
"""Quick local probe: G2/G3/G4 gates for all shapes x all mu x seed=0
(m30527).  Gives early signal on the full-benchmark pass while the cluster
jobs are queued.  (~7 min, within the local <10 min limit.)
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN_PY = HERE / "run.py"

sys.path.insert(0, str(HERE.parent.parent / "src"))

spec = importlib.util.spec_from_file_location("bench_run", RUN_PY)
bench = importlib.util.module_from_spec(spec)
sys.modules["bench_run"] = bench
spec.loader.exec_module(bench)

case = json.loads((HERE / "case.json").read_text())
p = bench._params(case, quick=False)
p["seeds"] = [0]

out = {}
for shape in p["shapes"]:
    for mu in p["mu_wall"]:
        out.setdefault("G2", []).append(bench.gate_g2(shape, mu, 0, p))
        out.setdefault("G3", []).append(bench.gate_g3(shape, mu, 0, p))
    out.setdefault("G4", []).append(bench.gate_g4(shape, 0, p))

print(json.dumps(out, indent=2, default=float))
