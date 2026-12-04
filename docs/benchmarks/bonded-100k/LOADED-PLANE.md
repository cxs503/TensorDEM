# 十万颗粒预裂界面：从球心重叠量推导反力与第一步冲量

在 47³ 晶格中，球半径 0.025 m，密度 917 kg/m³，永久黏结刚度 100 N/m，颗粒接触刚度 5000 N/m。用一个垂直于 x 轴的格面切开试样，仅预断跨越该面的黏结。两半刚体各向内平移 0.001 m，产生 0.002 m 法向重叠，两步内保持自由运动。该预裂面是人为施加的初始条件。

推导预断键数时，跨界面只能取相邻的两列；在 y 或 z 方向各有 n 个相同指标的有序配对和 2(n−1) 个相邻配对，因此有 (3n−2)²=19,321 条预断键。相邻斜向球心的距离仍大于直径，真正接触的只有 47²=2,209 对。每对的初始法向力为 kδ=10 N。

| 量 | 独立参考 | CPU 实测 |
|---|---:|---:|
| 两步后未黏结重叠数 | 2209 | 2209 |
| 右半试样初始受力 (N) | 22090 | 22090 |
| 初始接触势能 (J) | 22.09 | 22.09 |
| 右半试样第一步冲量 (N·s) | 0.7448240383 | 0.7448240383 |

最大逐颗粒力误差为 5.07e-14 N。第一步以 Δt=3.37177021e-05 s 推进，最大节点速度误差为 2.85e-17 m/s。两次独立重放的末态位置和速度哈希均一致。

AMD EPYC 9V74 共享 CPU，PyTorch 2.7.1+cpu，单线程。每次预热一步后计时第二步，两次分别为 2.332、9.178 s/步；力、势能、接触对普查均在计时区间外。这两次测量仅覆盖当前 CPU 环境，CUDA 两秒门槛仍待实机测试。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/gap_dem_gpu_100k/verify_loaded_plane.py --size 5
python benchmarks/gap_dem_gpu_100k/verify_loaded_plane.py --size 47 --timing-output /tmp/plane-time.json > /tmp/plane.json
diff -u docs/benchmarks/bonded-100k/loaded-plane.json /tmp/plane.json
python -m pytest -q tests/test_bonded_throughput_workload.py tests/test_dem3d_contact_invariants.py
```

[力学结果](loaded-plane.json) · [两次 CPU 计时](loaded-plane-cpu-timings.json) · [静止晶格对照](README.md)
