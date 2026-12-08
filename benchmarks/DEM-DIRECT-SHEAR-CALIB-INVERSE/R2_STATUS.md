# DEM-DIRECT-SHEAR-CALIB-INVERSE — R2 (m30559) 运行状态

## 参考值核对（step 0，已完成）
- ref[0] `target_mu_macro = 0.50`：M15159_BOARD_AUDIT section 2 确认（注册判据 GAP-DEM-FRICTION，tensor_benchmark_cases#2）。✓
- ref[1] `mu_macro_window_spread = 0.0349`：M15159_BOARD_ADUIT section 3 六窗口 0.3577/0.3713/0.3812/0.3661/0.3482/0.3463，max-min=0.0349。✓
- ref[2] `mu_macro_substituted_anchor = 0.38`：GDR MiDi 2004 / Jop 2006 文献带，**非**注册判据（board audit 已裁决）。✓
- 容差 `rel_tol=0.10`（target_mu_macro）。✓

## 关键发现（R1 → R2 代码差异）
- R1（m30450）运行基于 **m30408 合并后、m30521 修复前** 的代码：`prepare_bed` 为混沌早停（seed 6107=9100 步，seed 6108=14000 步）。
- R2（m30559）运行基于 **m30521 确定性床制备修复后** 的代码：`prepare_bed` 为固定步数塌落+强阻尼沉降（settle_max_time=0.8s → 31963 步）。
- 因此 R2 的 mu_macro 结果**预期与 R1 不同**（m30521 R3 报告：确定性床态 headline mu_macro≈0.42，10.3% 偏离 0.38 文献锚）。

## 计算递交
- 首次递交 cj8418（无 stage_dir）→ 集群用 GitHub main，无 INVERSE 文件 → **rc=2 失败**（`No such file or directory`）。
- 二次递交 cj8429（stage_dir=/root/tp-agent/work/m30559）→ 排队中（queue_position=3，n315 满 4 并发、n330 负载超 0.85 线）。
- 等待调度器派发；预计运行 ~11 min（16 worker，30 点）。

## 待办
1. 取回 cj8429 结果 → 写 `verdict.json`（mission_id=m30559, round=2）
2. 生成报告（build_report.py + make_figures.py）
3. 发布论文级报告（POST /tensor/reports）
4. finish（capability_delta 声明）
