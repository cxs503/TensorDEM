# m29732 — Test Mission Smoke Verification (TensorDEM)

## 目的

本单为 **Test mission**（锚点 `NEW:Test mission`），用于验证 TensorDEM 仓在
`agent/m29732` 分支上的工作树可正常检出、可运行、可产出工件，并走通
「运行 → 落盘 → 提交 → 报告 → finish」的完整回路。

## 做法

在 `/root/tp-agent/work/m29732` 工作树内（`src/tensordem` 为本仓源码），
执行一次最小规模二维黏结颗粒 DEM 冒烟运行：

```bash
python -m tensordem dem-2d --nx 21 --ny 5 --steps 300 --save-every 50 --output runs/m29732_smoke
```

- 求解器：`tensordem` 二维中心力黏结 DEM（半隐式 Euler，双精度，PyTorch 张量）。
- 几何：21 × 5 颗粒正方格点，默认密度 917 kg/m³，圆形破冰头向下压入。
- 步数：300 步（`dt = 6.8788e-05 s`，总模拟时长 `t = 0.020636 s`）。

## 结果

| 项 | 值 |
|---|---|
| 颗粒数 | 21 × 5 = 105 |
| 初始黏结数 | 344 |
| 断键数 | 0（压入初期，未达断裂阈值） |
| 时间步长 dt | 6.8788e-05 s |
| 总时长 | 0.020636 s |
| 产物 | `history.csv`（22 列含反力/冲量/能量账）、`trajectory.pt`、`accounting.json` |

`history.csv` 首帧能量账全零、随后 `tool_work_J` 与 `damping_dissipation_J`
按压入进程单调增长，能量账本字段（`tool_impulse_*`、`support_impulse_*`、
`fracture_release_J` 等）齐全，说明冒烟运行正常落盘。

## 误差判定

本单为**测试任务**，无物理基准可比对（不涉及工程预测），故不设 <3% 误差门；
判定标准为「命令成功退出 + 产物齐全 + 能量账字段非空」，已满足。

## 局限

- 仅 300 步、未达断裂阈值，属冒烟验证，不构成任何工程物理结论。
- 未跑全量测试套件（本仓 6506 个 `test_*` 函数），全量回归不在本测试单范围。
