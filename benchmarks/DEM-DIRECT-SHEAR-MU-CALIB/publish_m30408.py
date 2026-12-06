#!/usr/bin/env python
"""m30408 -- publish the declared benchmark run into the benchmark directory.

Copies the machine-generated verdict + artifacts of the declared run
(``run_A_nospin``) into ``benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/`` and refreshes
the figures and the analysis document.  Nothing is hand-edited: the verdict and
the artifacts are exactly what ``run.py`` wrote on the cluster.

    PYTHONPATH=src python3 benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/publish_m30408.py
"""
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_RUN = os.path.join(HERE, "run_A_nospin")

if not os.path.isdir(SRC_RUN):
    sys.exit("missing %s" % SRC_RUN)

# 1. the verdict
shutil.copyfile(os.path.join(SRC_RUN, "verdict.json"), os.path.join(HERE, "verdict.json"))

# 2. the artifacts
dst = os.path.join(HERE, "artifacts")
os.makedirs(dst, exist_ok=True)
for path in glob.glob(os.path.join(dst, "*.json")):
    os.remove(path)
for path in glob.glob(os.path.join(SRC_RUN, "artifacts", "*.json")):
    shutil.copyfile(path, os.path.join(dst, os.path.basename(path)))

# 3. the figures + the analysis document
for cmd in (
    [sys.executable, os.path.join(HERE, "make_figures_m30408.py")],
    [sys.executable, os.path.join(REPO, "docs", "m30408", "build_analysis.py")],
):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(REPO, "src")
    res = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    print("$", " ".join(cmd))
    print((res.stdout or res.stderr)[-1500:])
    if res.returncode != 0:
        sys.exit(res.returncode)

with open(os.path.join(HERE, "verdict.json")) as fh:
    verdict = json.load(fh)
print(json.dumps({"verdict": verdict["verdict"],
                  "mu_macro": verdict["got"]["mu_macro"],
                  "rel_error": verdict["rel_error"],
                  "drift_rel": verdict["got"]["drift_rel"],
                  "shear_strain_reached": verdict["got"].get("shear_strain_reached"),
                  "ladder_summary": verdict.get("ladder_summary")}, indent=1))