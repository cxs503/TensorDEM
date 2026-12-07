#!/usr/bin/env python3
"""Quick local probe: G2/G3 for block_2x1 x mu=0.6 x seed=0 (m30527).
Gives early signal on the full-benchmark pass while the cluster jobs are
queued.  (~3 min, within the local <10 min limit.)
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

shape = [s for s in p["shapes"] if s["name"] == "block_2x1"][0]
out = {
    "G2": bench.gate_g2(shape, 0.6, 0, p),
    "G3": bench.gate_g3(shape, 0.6, 0, p),
}
print(json.dumps(out, indent=2, default=float))
