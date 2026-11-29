# W55 — TensorDEM Hertz impact: dt/t_c scan and restitution coefficient

**Mission**: `paper-exp` (research_plan 未销项，本单首派) — 在 TensorDEM 仓真跑
dt/t_c 扫描与恢复系数实验，产出可复现工件。

**Status**: 判据达标（PASS），报告已发布（report id **25566**）。

## 交付物

| 路径 | 内容 |
|---|---|
| `benchmarks/hertz/dt_scan.py` | 真实求解器基准脚本（非 mock、非随机种子噪声） |
| `benchmarks/hertz/dt_scan.json` | 目标工件：9 点 dt/t_c 扫描 + 判据 + 复现性元数据 |
| `scripts/gen_w55_dt_scan_fig.py` | 三面板收敛图生成脚本 |
| `docs/figures/w55_dt_scan.png` | 结果图（t_c / 恢复系数 / 能量误差 vs Johnson 基线） |
| `post_report_m28482.py` | 论文级报告生成与发布脚本 |

## 判据逐项（数字从 `benchmarks/hertz/dt_scan.json` 直读）

1. **t_c 偏差 ≤5% 的 dt 上界**：全稳定域 `|t_c err| ≤ 0.59%`（N=169 最粗步，
   量化偏差 -0.59% → N=1000 -0.10%）；上界 = 求解器稳定性闸 `dt = t_c/169`
   （`dt_upper_bound_s = 2.7866e-06`，`dt_upper_bound_over_tc = 0.005917`）。
2. **恢复系数偏差 ≤2%**：`max_deviation = 4.755e-08`（e=1 至 1e-9 量级）。
3. **能量误差单调随 dt 下降**：`energy_error_max` 序列
   `1.0243e-2 → 8.6498e-3 → 6.9153e-3 → 5.7600e-3 → 4.3176e-3 → 3.4529e-3 →
   2.8768e-3 → 2.1570e-3 → 1.7253e-3`（一阶 O(dt)，单调）；`energy_error_final`
   同样单调（`9.51e-8 → 1.88e-10`）。

**Verdict: PASS**（三判据全过）。

## 外部锚

Johnson (*Contact Mechanics*, 1985, Sec. 4.2) 闭式
`t_c = C (5m/4k_h)^(2/5) v0^(-1/5)`，`C = 2I = 2.9427`（`tensordem.hertz_impact_time`
从 Beta 函数形式重推导，非手抄）；主文本 WITHHELD（环境无副本），算子层由
`tensordem.hertz_anchor_register` 机器校验（量纲闭包/代数恒等/极限）。

## 验证

- `tests/test_dem3d_hertz_impact_time.py`：14 passed（求解器路径完好）。
- 确定性复跑：`dt_scan.json` 逐字节一致（无随机种子）。
- 报告 readback：markdown/figures/mission_id 三字段 digest 全对，ledger_ok。
