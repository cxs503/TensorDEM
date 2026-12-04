# 颗粒在运动，何时仍可复用接触候选对？

将每个球心坐标除以直径 0.05 m 后向下取整，得到三个整数分桶坐标。按颗粒编号排列后比较整张表。若表完全相同，原来的空间分桶会给出相同顺序的候选对；任一颗粒跨越桶面就重建。法向重叠、断键、摩擦和力均在当前状态上计算。启用缓存会保留 N×3 个整型坐标及候选对编号；默认按需重建。

用已归档的 47³ 颗粒、2 mm 压入量预裂平面工况进行四轮成对测试，执行次序轮换。每次从同一初态运行两步，核对 2,209 对活动重叠、逐节点力、第一步冲量、末态位置和速度哈希。八份力学结果均与独立归档一致。CPU 为共享 AMD EPYC 9V74，PyTorch 2.7.1+cpu，单线程。

| 中位数 | 重建 | 按分桶复用 |
|---|---:|---:|
| 完整工况墙钟 (s) | 24.5873 | 15.4894 |
| 完整工况进程 CPU 时间 (s) | 10.3817 | 4.8355 |
| 第二个 DEM 步墙钟 (s) | 4.8212 | 2.2212 |

完整工况包括初始化、加载、两步求解、接触普查、诊断和参考校验；单步计时只包含第二步。共享机器的调度影响墙钟时间。分桶跨越频繁的工况及 CUDA 性能需单独验证。

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/benchmarks/bonded-100k
python benchmarks/gap_dem_gpu_100k/verify_loaded_plane.py --cache-contact-candidates > /tmp/loaded-cache.json
diff -u "$d/loaded-plane.json" /tmp/loaded-cache.json
python benchmarks/gap_dem_gpu_100k/compare_cell_cache.py "$d/loaded-plane.json" --pairs 4
python -m pytest -q tests/test_dem3d_cell_list.py tests/test_bonded_throughput_workload.py tests/test_dem3d.py
```

[八次计时](cell-cache-timings.json) · [解析力、能量与冲量](LOADED-PLANE.md)
