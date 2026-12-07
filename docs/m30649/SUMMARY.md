# m30649 — DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD 独立复核（R2 复核官）

**verdict: PASS**（复核 m30527 R2 验证单的 PASS 结论）

## 结论

对 m30527（R2 验证单，报告 PASS）做独立复核，不信任上轮报告：

1. **全量重跑**：按 verdict.json 的 repro_cmd 语义在集群递交两个 per-seed 作业
   （cj8581 seed0、cj8582 seed1，n330，rc=0，各约 76–93 min），配置零改动。
   重跑 40 行原始 gate 数据（G1×16, G2×8, G3×8, G4×4, G5×8）与 m30527 合并结果
   **逐行零差异**（确定性仿真，bit 级复现）。
2. **独立重算**（audit_recompute.py，只读原始 gate 行）：
   - critical_slide_angle_ratio got = 0.9981044237283725（ref 1.0，rel_error 0.19% < 5% 容差）
   - critical_tip_angle_ratio got = 0.9818993576751129（ref 1.0，rel_error 1.81%）
   - tangential_force_cone_ratio：run.py 断言 1.0；本单独立实测
     max |F_t|/(μ|F_n|) = 1.0000000000000004 ≤ 1+1e-9（2000 步包裹测量）
   - single_point_creep_control_m got = 3.915649819122083e-06 m（对照量，非门；
     ref 0.00019 m 为 μ=0.3 文档值，本测 μ=0.4/0.6，蠕变小是物理预期）
   - 与 run.py 聚合值完全一致（无硬编码、无聚合错误）。
3. **参考值独立验证**（audit_refcheck.py）：
   - A 臂：独立静力推导 tan(θ_c)=μ、tan(θ_tip)=a/h（标准刚体力学，与仓内 A1 对照一致）；
   - C 臂：求解器 Coulomb 锥独立实测（见上）；
   - B 臂（从零 2D 刚体仿真）有动态瞬态过度俯仰缺陷，未用于结论（已记录）；
   - A5 0.19 mm @ 4 deg μ=0.3 已在仓内 friction_polyhedron_real_verification.py 确认。
4. **造假检查**（git diff origin/main...HEAD）：
   - ref 值、容差、测试、求解器（src/、tests/）零改动；
   - 唯一配置变更 dt_tipping 5e-5→2e-5 s 经独立探针（audit_dtprobe.py）复现：
     block_2x1 在 dt=5e-5 s 下 48/62 deg 虚假倾覆（低于解析 63.43 deg），
     dt=2e-5 s 下 48–63 deg 稳定、64 deg 倾覆——合法数值稳定性修复，非凑过；
   - G4 首翻转 bracket 修复被 sweep 行数据支持（倾覆后 tilt 中途跌破阈值）。
5. **已知非阻塞问题**（如实记录）：
   - m30527 的 G4 数据来自修复后重跑（cj8510）：原始 seed1 G4 cube 测得
     64.0625 deg（FAIL，虚假二次过渡），重跑替换为 43.3125 deg（PASS）；
   - m16086 测试 test_creep_below_friction_limit_is_suppressed 过期
     （断言 single 蠕变 > 5e-6 m，m30488 修复后实测 3.05e-8 m）——生态摩擦项；
   - G5 为弱门（0.25 deg 二分分辨率粗于 dt 敏感度，8 行 shift 全 0.0 deg）；
   - tangential_force_cone_ratio 在 run.py 中是断言非测量（本单已独立实测）。

## 工件

- benchmarks∕DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD∕audit.json（审计结论，任务规定路径）
- benchmarks∕DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD∕audit_refcheck.py / audit_recompute.py /
  audit_dtprobe.py / audit_figures.py / audit_assemble.py / build_report_m30649.py
- artifacts∕DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD∕seed0∕results.json、seed1∕results.json（重跑）
- artifacts∕DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD∕audit_m30649∕（独立验证 JSON + 4 图 + 报告 JSON）
- 报告 id 29001（六要素 + 4 图内嵌）

## 复现

    PYTHONPATH=src python benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/run.py \
        --seeds 0 --out artifacts/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/seed0
    PYTHONPATH=src python benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/run.py \
        --seeds 1 --out artifacts/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/seed1
    python3 benchmarks/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/audit_recompute.py \
        artifacts/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/seed0/results.json \
        artifacts/DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD/seed1/results.json
