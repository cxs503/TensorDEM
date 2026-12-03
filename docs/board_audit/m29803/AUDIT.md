# 交差审计 m29803 → m29778 · CASE-DEM-SILO-BEVERLOO（TensorDEM）

owner 2026-11-11 任务榜令：结榜交差核验单（非重做）。基准裁判 = tensor_benchmark_cases
（anchor_slug='CASE-DEM-SILO-BEVERLOO'），报告好看不算数。

## ① 案例介绍

- 物理：平底圆筒料仓（flat-bottom silo）中心圆孔重力卸料，稳态质量流率 W。
- 几何（d5 规范算例）：料仓半径 0.13 m，孔口直径 D=0.10 m，球形颗粒半径 0.01 m
  （d=0.02 m），床高 0.40 m → D/d=5.0、silo_D/D=2.6、bed/D=4.0，全部在 Beverloo
  适用域内（D/d≥4、silo_D/D≥2.5、bed/D≥1.5，in_regime=True）。
- 材料/参数：ρ=2500 kg/m³，μ=0.30，μ_rolling=0.02，e=0.30，kn=1e6 N/m，kt/kn=0.5，
  g=9.81，wall_mu=0，settled 堆积（plug_during_settle，loose_gap=0.3），seed=20055。
- 基准：Beverloo, Leniger & van de Velde (1961), Chem Eng Sci 15(3-4):260-269,
  Eq.(4) p.265：W = C·ρ_b·√g·(D−k·d)^(5/2)，球形 C=0.58、k=1.4；ρ_b 取**实测原位床层
  密度**（consistent basis，m15418 审计缺陷的修复口径）。
- 容差：tensor_benchmark_cases id=237，tolerance=<10%，status=passed
  （passed_at=2026-12-02T23:08:01Z）。

## ② 怎么做的（审计方法）

1. 取证：读 m29778 mission result（tensor_dev_missions id=29778, status=succeeded）、
   报告 tensor_reports id=27050、工作树 /root/tp-agent/work/m29778（分支 agent/m29778，
   head f1dff190）。
2. 三件套逐项核：run_artifacts 文件存在性/非空/内部一致性；benchmark ref vs got 数值
   （本单独立手算复算 W_ref）；repro_cmd 可执行性（本单在 origin/main 工作树实跑）。
3. 基准裁判：psql 查 tensor_benchmark_cases（id=237）逐项核 got 是否在容差内。
4. 代码对账：m29778 工作树 vs origin/main（289544b3）diff 三个关键文件（逐字节一致）；
   代码经 Merge #1816 (m29520) 已在 main，m29778 提交仅补 runs/ 工件。
5. 集群对账：run_compute status cj7142 → succeeded, rc=0, node=n315（与工件
   host=node315、wall=1177 s 一致）。
6. 测试复跑：pytest tests/test_beverloo_density_basis_m29520.py（origin/main）。
7. 判级：按 maturity_gate JUDGE_SCHEME（L1-L5）逐条机器判据自评，evidence 指针全部
   落在本审计工作树（m29803，=origin/main），规避 ECO 主检出陈旧（a1b1d59d）导致的
   路径解析失败（前轮 verdict id=1113 被 gate 降 L1 的根因）。

## ③ 计算结果（程序化读取，零手抄）

| 量 | 值 | 来源 |
|---|---|---|
| W_ref | 3.301264 kg/s | 本单独立复算 0.58×1306.43×√9.81×(0.1−1.4×0.02)^2.5；与工件 W_ref_kg_s 逐位一致 |
| W_got | 3.612801 kg/s | runs/m29520_beverloo/d5_seed20055.json（cj7142, n315） |
| rel_err | 9.4369 % | 工件 rel_err_pct；本单复算一致 |
| 容差 | <10 % | tensor_benchmark_cases id=237 |
| 判定 | PASS（9.4369% < 10%） | 工件 verdict=PASS；本单复核一致 |
| C_recovered | 0.6347（文献 0.58） | 工件；DEM 略偏高 |
| 旧口径对照 | −32.97 %（legacy φ=0.64） | 工件 rel_err_legacy_phi064_pct |
| 稳态质量 | steady_rate_cv=0.0608，n0=1525，n_discharged=967，steps=158363，wall=1177 s | 工件 |
| 测试 | 8/8 passed（3.93 s，origin/main 289544b3，本单复跑） | pytest |
| repro 冒烟 | smoke_seed29803：2.6 s，OUT_OF_REGIME（设计如此，非判据算例） | 本单实跑 |

## ④ 结果图

- runs/m29520_beverloo/d5_seed20055/discharge_curve.png（36054 B）：累计卸料质量-时间
  曲线 + 稳态窗口。
- runs/m29520_beverloo/d5_seed20055/ref_vs_got.png（35956 B）：W_ref（consistent
  basis）/ W_got / W_ref（legacy φ0.64）三柱对照 + C_recovered 标注。
- 两图随 m29778 提交 f1dff190 交付，本单已镜像至本工作树同路径；报告 27050 以文件名
  引用（payload 未内嵌 base64，见 ⑤ F1）。

## ⑤ 注意点（坑/局限）

- F1 报告偏薄：27050 markdown 仅 1072 字符，六段齐全但图未 base64 内嵌（PNG 在盘）。
- F2 runner 缺陷：run_beverloo_silo_benchmark.py 的 --out 指向仓外时
  Path.relative_to(ROOT) 抛 ValueError（图生成阶段崩溃，JSON 未写出）；默认 --out
  不受影响。非阻塞，建议后续修。
- F3 精度：9.44% 在锚点容差 10% 内，但**不满足 owner 通用 <3% 精度标准**；
  C_recovered=0.6347 vs 文献 0.58，DEM 系统性偏高 ~9%。报告已如实声明。
- F4 分支未并：m29778 提交 f1dff190（runs/ 工件）在 agent/m29778，尚未并入
  origin/main；代码本体已在 main（Merge #1816）。
- F5 陈旧检出陷阱：/root/tensor-ecosystem/TensorDEM 停在 a1b1d59d（落后 origin/main
  77 个 merge）——前轮审计 verdict id=1113 的 evidence 相对路径在 gate 复核时全部
  解析失败被降 L1。本单 evidence 指针全部落在审计工作树 m29803（=origin/main）规避。
- 基准系数 C/k 为文献引用值（ref 文件 provenance 已如实声明 cited, NOT re-digitized）。

## ⑥ 误差判定

- 关键量 W：|got−ref|/ref = 9.4369% vs 锚点容差 <10% → **在容差内（PASS）**。
- 是否 <3%？**否**（9.44% > 3%）。锚点容差为 10%（总账 CASE-DEM-SILO-BEVERLOO
  验收判据），<3% 非本锚点判据；按 owner 通用精度标准该误差偏大，如实记录，不粉饰。
- 基准判据唯一裁判：tensor_benchmark_cases id=237（tolerance=<10%）→ got 在容差内。

## 判级结论

**L4（基准验证）**：真代码（468 行模块，输入 BeverlooCase → 3D DEM 计算 → 稳态 W
输出）+ 能力登记（capabilities.py:1967 dem.beverloo_discharge, wired=True,
tested=True）+ 真调用方（scripts/m6457_beverloo_measurement_sweep.py:34、
scripts/run_coarse_graining_campaign.py:156）+ 完整 in-regime 算例 + 误差分析
（9.44% vs 10%，C_recovered、legacy 口径对照）+ 可复现（repro_cmd 本单实跑冒烟；
全量 d5 = 集群 cj7142）。**不判 L5**：单算例基准通过，无新科学发现；原单自报上限
即 L4。

verdict 落表：tensor_maturity_verdicts (repo='TensorDEM', scope='m29778
CASE-DEM-SILO-BEVERLOO', mission_id=29803, level=4, verdict_by='board-audit')，
gate_state=pending 待 maturity_gate 机器复核（confirmed=消账 / reopened=返修）。
