#!/bin/bash
# Wrapper script for DEM-CHUTE-FLOW-BAGNOLD benchmark
# Maps shard index {i} to inclination angles

set -e

cd /root/tp-agent/work/m35212

ANGLES=(60 65 70 75 80)
IDX=${i:-0}
THETA=${ANGLES[$IDX]}

echo "Running theta=$THETA (shard $IDX/5)"
PYTHONPATH=src python benchmarks/DEM-CHUTE-FLOW-BAGNOLD/run.py --theta $THETA --out benchmarks/DEM-CHUTE-FLOW-BAGNOLD/runs/theta${THETA}.json
