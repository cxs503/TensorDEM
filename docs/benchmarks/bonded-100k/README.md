# Counting bonds and contacts in the 100k throughput workload

The CPU fixture uses a free, initially stationary 47 × 47 × 47 cubic lattice, sphere radius 0.025 m, density 917 kg/m³, linear bond stiffness 100 N/m and contact stiffness 5000 N/m. The indenter starts 0.01 m clear and travels at 0.01 m/s. One warmup and one measurement step advance the model by 2 × 3.3717702052221915e−5 s. The census is taken after the second step, outside timing.

## Independent reference and observed errors

For an axis of length n, the number of ordered equal-or-adjacent index pairs is n + 2(n−1). Multiply across three axes, subtract the number of self-pairs and divide by two. This yields 1,290,898 permanent bonds for 103,823 particles. TensorDEM returns exactly this count. Direct all-pairs enumeration on a 5 × 4 × 5 box and its compact cylindrical cut gives 795 and 359 bonds, respectively. Pair ordering agrees throughout and the maximum rest-length error is 0 m in both fixtures.

| Quantity after step 2 | CPU count | Interpretation |
|---|---:|---|
| Live bonds | 1,290,898 | Permanent pairs still carrying the bond law |
| Cell-list candidates | 1,290,898 | Pairs sent to the narrow-phase distance test |
| Strictly overlapping pairs | 125,913 | Centre distance below the floating-point diameter |
| Unbonded overlapping pairs | 0 | Overlaps eligible for the particle contact law |

The strict overlaps can be reproduced independently from the coordinate spacings. In binary64, 20 adjacent x planes, 20 y planes and 17 z planes have a separation strictly below 0.05 m. Each contributes 47² pairs, so the count error is zero. The final maximum speed is 0 m/s. In a 3³ fixture with exactly representable 0.5 m spacing, moving one corner particle 0.01 m toward its neighbour creates one geometric overlap. The unbonded count reads 0 initially, 0 after compression and 1 after breaking that bond.

## Reproduction

Run from the repository root with NumPy and CPU PyTorch. The archived run used PyTorch 2.7.1+cpu, binary64 and one intra-op thread.

```sh
python benchmarks/gap_dem_gpu_100k/verify_bond_workload.py --output /tmp/bond-census.json
diff -u docs/benchmarks/bonded-100k/census.json /tmp/bond-census.json
python -m pytest -q tests/test_bonded_throughput_workload.py tests/test_dem3d_cell_list.py
```

The [archived census](census.json) includes little-endian SHA-256 digests of sorted pair IDs, final positions and final velocities. [Historical throughput](../../../benchmarks/gap_dem_gpu_100k/report.md) was 3.9736 s/step on CPU. Its two-second threshold remains open for GPU hardware. This case verifies workload composition at the two-step endpoint. Fracture throughput under load requires a separate moving or failing specimen.

[Loaded regression with 2,209 simultaneous contacts](LOADED-PLANE.md)

[Contact cell-membership cache and paired CPU timings](CELL-CACHE.md)
