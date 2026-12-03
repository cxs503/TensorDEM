# m29730 交差审计：m15279 CASE-BIAXIAL-SHEAR-BAND（TensorDEM）

**判级：L3（系统集成）** · verdict 落表 id=279（mission_id=29730, level=3, gate_state=pending 待 maturity_gate 自动裁定）
**报告：tensor_reports id=26979**（六段齐全 + 图 1）

## 结论

m15279（PR 1286 merged, status=succeeded）交付真实 920 行双轴剪切带模块
（src/tensordem/biaxial_shear_band.py：输入→计算→输出），能力登记
（capabilities.py:1984）+ 平台入口/工件回读/L2-L3-L4 门（integration_callers.py:525/:584/:639），
15 测试通过，repro_cmd 可执行 → **L3 系统集成**。

**不判 L4**：m15279 自身基准 honest FAIL——24×48 试样 100/200 kPa 实测
44.25°±0.8 / 44.67°±0.5，相对 60° 文献锚点（Desrues & Viggiani 2004, I/JNUMAG 28:279-321；
MC 45+φ/2, φ=30°）误差 26.25%/25.56% > 15% 容差。tensor_benchmark_cases id=179 的
passed（2026-11-17）归属后轮 R7 集合（mission 23141 / report 20780：55.00°±2.07, n=8,
8/8 resolved, 8.33%<15%），case_name 明示 "R7 ensemble, n=8"，非 m15279 之功。

## 独立复跑（本审计，HEAD f03b9517，不信任前科自述）

| 判据 | 结果 |
|---|---|
| pytest tests/test_biaxial_shear_band.py | 15 passed（5.72s / 6.57s 两次） |
| repro_cmd --quick | EXIT=0，runs/audit_m29730_quick/results.json 4126 B |
| 基准裁判（case 179） | ref 60°，容差 <15%，status=passed（归属 R7/m23141） |
| m15279 自有 got | 44.25°/44.67° → 26.25%/25.56% > 15% → honest FAIL |
| 报告六段（report 14385） | ①-⑥ + 显式误差判定齐全（3347 字符） |
| 集成调用方 | capabilities.py:1984；integration_callers.py:525/:584/:639（grep 复核） |

## 落表说明

唯一约束 (repo, scope, verdict_by) 使同 scope 仅一行 board-audit verdict：
本审计按既有 9 连审惯例（m29297→…→m29711）**UPDATE 行 id=279**
（mission_id 29711→29730, evidence 刷新, gate_state→pending），INSERT 被约束拒绝。
gate 机器复核（judge() 逐级核 impl_files/entry/run_artifacts/integration_callers 真实存在性）
将在本单终态后自动裁定：confirmed=消账 / reopened=返修。

## 工件

- artifacts/audit_m29730/verdict_evidence.json（落表 evidence 原件）
- artifacts/audit_m29730/fig_theta_audit.png（图 1：got vs 基准接受带 vs R7）
- artifacts/audit_m29730/build_report.py（报告生成器，数字程序化注入零手抄）
- runs/audit_m29730_quick/results.json（repro_cmd 重跑工件）
