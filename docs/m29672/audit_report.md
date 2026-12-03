# m29672 交差审计 — CASE-DEM-PLANE-SHEAR-MUIDI（对象 m29646）

**审计单**：m29672（board-audit，任务榜交差核验，非重做）
**对象**：m29646（TensorDEM，2-D 圆盘平面剪切 mu(I) 流变律标定，status=succeeded）
**判级**：**L4（基准验证）**，verdict id=1128 已落表（gate_state=pending，待 maturity_gate 机器复核）
**报告**：tensor_reports id=26873（本单补发，m29646 原报告未入正表）

## 1. 三件套核验（基准判据=唯一裁判）

| 件 | 判据 | 核验方式 | 结果 |
|---|---|---|---|
| run_artifacts | 文件真实存在、非占位 | 8 件工件在库（4 点 JSON + summary + tables + png），提交 9a694f1f/5b9efccc；**严格交叉核对** summary 与 4 个 point 工件逐字段全等（I_bulk/mu_bulk/phi_gap/p_wall_over_P/mu_ref/phi_ref/err_*/in_band），config_digest 逐点匹配 | PASS（零手抄成立） |
| benchmark ref vs got | got 在 tensor_benchmark_cases 容差内 | 正表登记 case_name=plane_shear_mu_i_quick，metric='mu_bulk, phi_gap vs law'，**tolerance=0.10**；ref=da Cruz 2005 Eqs.13-14（mu=0.22+1.0I，phi=0.81-0.30I）；got：mu 1/4、phi 2/4 在 10% 带内 | **PARTIAL**（honest，非粉饰） |
| repro_cmd 可执行 | 独立重跑可复现 | `python3 benchmarks/plane_shear_mu_i/run_case_m29454.py --I 0.03 0.10 --seeds 0 1` 由本审计独立递交集群（**cj7095**，n330，4 核，stage_dir=m29646 工作树），rc=0；新工件与在库工件**逐点 bit-identical**（dmu=dphi=0.00000，带内计数同为 mu 1/4、phi 2/4） | PASS（确定性复现） |

## 2. 级别证据（L2/L3/L4 逐层）

- **L2 独立功能**：5 个实现文件在库且非占位——src/tensordem/mu_i_rheology.py（2128 行）、
  src/tensordem/servo_shear_cell.py（350 行）、benchmarks/plane_shear_mu_i/plane_shear_2d.py（860 行）、
  reference_2d.py（183 行）、run_case_m29454.py（197 行）；入口 CLI 可执行。
- **L3 系统集成**：grep 实证调用者 src/tensordem/brash_ice_rheology/mu_i.py:113
  （`from tensordem.mu_i_rheology import ServoShearCase, simulate_servo_shear`）；
  能力注册 src/tensordem/capabilities.py:4942（id='dem.mu_i_rheology'，wired=True，tested=True）。
- **L4 基准验证**：完整算例（I∈{0.03,0.10}×seed∈{0,1}，4 点）+ 逐点误差分析 + 可复现（cj7095）。
- **测试**：`pytest tests/test_mu_i_rheology.py -q` → **59 passed**（83 s，本审计本机复跑）。

## 3. 基准误差（零手抄，自 m29454_summary.json）

| I_target | seed | I_meas | mu | mu_ref | err_mu % | mu<10% | phi | phi_ref | err_phi % | phi<10% | p_wall/P |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.03 | 0 | 0.0508 | 0.2595 | 0.2708 | -4.2 | Y | 0.8650 | 0.7948 | +8.8 | Y | 0.574 |
| 0.03 | 1 | 0.0828 | 0.2266 | 0.3028 | -25.1 | N | 0.8813 | 0.7852 | +12.2 | N | 0.392 |
| 0.1 | 0 | 0.1495 | 0.2744 | 0.3695 | -25.7 | N | 0.8340 | 0.7651 | +9.0 | Y | 0.541 |
| 0.1 | 1 | 0.1694 | 0.2577 | 0.3894 | -33.8 | N | 0.8415 | 0.7592 | +10.8 | N | 0.461 |

**是否 <3%**：否。无一点 mu 或 phi 误差 <3%；按 ledger 容差 10% 带判：mu 1/4、phi 2/4 → **honest PARTIAL**。
系统性偏差（mu 偏低 -4%~-34%、phi 偏高 +9%~+12%、I_meas>I_target 全点、p_wall/P=0.39-0.57）
指向装置态受限（伺服未恒住 P），与 R34 估计量配对/装置态审计一致，非参考律或估计量错误。

## 4. 发现（findings）

1. **报告欠账**：m29646 mission result 声称「Posted paper-quality report (id report_818b43da0c11, status 200)」，
   但 tensor_reports 无 mission_id=29646 记录，且该 id 非本系统整数 id 格式；其 post 脚本打到非标准端点
   /reports（非 /tensor/reports）。本单已补发论文级报告（id=26873）。
2. **基准未达标**：honest PARTIAL（mu 1/4、phi 2/4）。级别=功能实质，PARTIAL 不降级，
   但**不得计为达标**；gate 机器复核裁定 confirmed/reopened。
3. **前序审计链**：m18939 判 L2（verdict 956）→ m29454 返修轮3 → m29551 审计判 L4（verdict 1086）
   → 本单 m29672 复核确认 L4（verdict 1128）。

## 5. 工件索引

- verdict：`docs/m29672/verdict_m29646.json` / `verdict_m29646.sql`（已落表 id=1128）
- 复现工件（cj7095 取回）：`docs/m29672/repro_cj7095_summary.json` / `repro_cj7095_tables.md`
- 报告：tensor_reports id=26873（scenario_key=CASE-DEM-PLANE-SHEAR-MUIDI，mission_id=29672）
- 对象证据（m29646 工作树）：benchmarks/plane_shear_mu_i/outputs/m29646/（EVIDENCE_INDEX.md 等 8 件）
