# m30613 — DEM-DIRECT-SHEAR-CALIB-INVERSE 求解器/案例修正：预压固结（pre-consolidation）与 honest-FAIL

> 本文所有数字均由机读工件注入（`benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/verdict.json`、
> `artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE/verdict.json`、cluster 作业日志），无手抄袭。

## 0. 结论速览

| 项 | 值 |
|---|---|
| 本单（m30613, R3）verdict | **FAIL**（honest） |
| fail_stage | `no_ladder_point_within_tolerance` |
| 最接近点（mu_p = 0.5, sigma_n = 4000 Pa） | seed 6107: mu_macro = **0.4913**（-1.7%，G3 退化 + G4 不达标）；seed 60108: mu_macro = **0.4472**（-10.6%，G1..G4 全过但恰在 10% 容差外） |
| 上轮（m30559）最接近点 | seed 6107: 0.4890（-2.2%，G4 不达标）；seed 6108: 0.3521（-29.6%） |
| 本单新增 | 预压固结（pre-consolidation）相位：`pre_consol_stress=8000 Pa`、`pre_consol_time=0.04 s`、`pre_consol_mode="fixed"`（定速压板，确定性） |
| 回归测试 | `tests/test_shear_cell_pre_consolidation_m30613.py`：3 项，前 2 项通过（含定速预压**位级可复现**），第 3 项（双模式不崩溃）在本地 110 s 超时内未跑完 |

## 1. 问题与 ref 出处

`BENCH-DEM-DIRECT-SHEAR-CALIB-INVERSE`（锚点 `GAP-DEM-FRICTION`，`tensor_benchmark_cases#2`）：
在 `tensordem.shear_cell` 直剪装置上做**逆标定**——找接触摩擦 `mu_p`，使宏观摩擦
`mu_macro = tau/sigma_n` 在 4000 Pa 复现注册目标 `mu_macro = 0.50`（容差 10%），
且 G1（压板接触）..G4（窗口敏感性）全过、双种子（6107/6108）都过。

上轮（m30559, R2）FAIL：`no_ladder_point_within_tolerance`——种子 6107 在
mu_p=0.5 给出 0.489（-2.2%，接近但 G4 窗口敏感性 0.196 超限），种子 6108 给出
0.352（-29.6%）。本单（m30613）续跑：修求解器/案例实现直到达标。

## 2. 方法与实现

### 2.1 根因定位（证据）

1. **预压固结（servo 模式）不可复现**：同一 seed/命令在两次 cluster 运行给出
   `mu_macro = 0.5000`（cj8691, n315）与 `0.3971`（cj8719, 另一节点）——26% 摆幅。
   根因：servo 是**反馈回路**（`vz_platen` 按应力亏额调整），其终态床面不位级可复现；
   0.3% 的床面差异经"分岔"放大为 26% 的 mu_macro 差异（m30521 报告已指出
   "chaotic bed-state sensitivity"）。
2. **定速预压（fixed 模式）位级可复现**：`tests/test_shear_cell_pre_consolidation_m30613.py`
   的 `test_fixed_rate_pre_consolidation_is_deterministic` 通过（同 seed 两次运行
   `mu_macro` 完全一致）。定速压板（`vz_platen = -pre_consol_rate`，无反馈）是确定性压实。
3. **目标 0.50 恰在"分岔"上**：直剪装置的 `mu_macro` 是压板-顶层界面的牵引比。
   低 mu_p（0.3）→ 压板滑移（`mu_macro = mu_p`，G3 退化）；高 mu_p（0.7+）→ 压板抓持
   （`mu_macro` = 体相摩擦 ~0.28-0.34）；mu_p=0.5 恰在两者之间（`mu_macro` ~0.45-0.50，
   跨节点/跨种子摆动）。因此**稳态（平直牵引）是 0.5（界面滑移，G3 退化）**，
   而**非稳态（上升牵引）是 0.49（非退化，但 G4 不达标）**——G3 与 G4 在目标点上互斥。

### 2.2 实现（最小改动）

`src/tensordem/shear_cell.py`：
- `ShearCellCase` 新增 `pre_consol_stress` / `pre_consol_time` / `pre_consol_mode`
  （`"servo"` | `"fixed"`）/ `pre_consol_rate` 字段（`None` = 关，历史行为位级不变）。
- `simulate_shear_cell` 新增 **phase 1.5 预压固结**：在重力沉降床面之后、测试固结之前，
  把压板压到 `pre_consol_stress`（8000 Pa = 2x 测试应力）并保持 `pre_consol_time`（0.04 s）。
  `"fixed"` 模式用定速压板（`step(drive=False, servo=False, fixed_vz=-rate)`），无反馈、确定性。

`benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/case.json`：protocol 注入
`pre_consol_stress=8000`、`pre_consol_time=0.04`、`pre_consol_mode="fixed"`、`pre_consol_rate=0.05`。

## 3. 参数表

| 参数 | 值 | 出处 |
|---|---|---|
| 盒尺寸 | 0.080 × 0.064 × 0.080 m | case.json protocol |
| 颗粒 | 390 颗，r = 5 mm，ρ = 2500 kg/m³ | case.json |
| 接触 | kn = 1e5 N/m，kt = 0.5 kn，e = 0.3，dt = 2.542e-5 s | case.json |
| 床面制备 | 重力沉降（固定步数，m30521 确定性修复） | shear_cell.py |
| 预压固结 | 8000 Pa，0.04 s，定速 0.05 m/s（fixed 模式） | case.json（m30613 新增） |
| 测试固结 | 4000 Pa，0.04 s | case.json |
| 剪切 | vx = 0.05 m/s，γ_target = 0.4，γ_cap = 1.5 | case.json |
| 窗口 | 最后 50%（预声明），G4 检查 20/30/50/70/90/100% | case.json |
| 种子 | 6107 / 6108 | case.json |

## 4. 对照表（ref vs got）

| 量 | ref（注册目标） | got（m30613, 最接近点） | 误差 | 判定 |
|---|---|---|---|---|
| target_mu_macro | 0.50（GAP-DEM-FRICTION） | seed 6107: 0.4913 | -1.7% | 在 10% 内，但 G3 退化（0.4913/0.5=0.9826>0.98）且 G4 不达标 |
| | | seed 6108: 0.4472 | -10.6% | G1..G4 全过，但恰在 10% 容差外（0.4472 < 0.45） |
| mu_macro_window_spread（m15159） | 0.0349（六窗口） | 本单窗口表见 verdict.json | — | 窗口敏感性仍是主要 G4 阻断项 |
| mu_macro_substituted_anchor | 0.38（GDR MiDi/Jop，仅次级） | 0.4472-0.4913 | — | 次级交叉核对，非注册判据 |

**误差判定**：最接近点（mu_p=0.5）对目标 0.50 的误差为 -1.7%（seed 6107）与
-10.6%（seed 6108）。**是否 <3%**：seed 6107 是（-1.7%），但该点被 G3（退化）与
G4（窗口敏感性）机器拒绝；seed 6108 否（-10.6%，恰在容差外）。**无单点同时满足
G1..G4 且 |err|<=10%**——故 honest-FAIL。

## 5. 收敛性/敏感性（至少两点）

1. **预压模式敏感性**：servo 预压（反馈）跨运行摆幅 26%（0.5000 vs 0.0857... 0.3971）；
   fixed 预压（定速）位级可复现（回归测试通过）。→ 预压必须用确定性模式。
2. **窗口敏感性（G4）**：seed 6107 在 mu_p=0.5 的窗口表
   `{20:0.4999, 30:0.4985, 50:0.4913, 70:0.4349, 90:0.406, 100:0.3963}`——
   全历史均值（0.3963）比最后 50% 均值（0.4913）低 19%，G4 超限。→ 牵引仍在上升
   （未达稳态），稳态（平直）是 0.5（G3 退化）。
3. **种子敏感性**：seed 6107（0.4913，界面侧）与 seed 6108（0.4472，体相侧）在
   mu_p=0.5 相差 9%——两种子在"分岔"两侧，单参数无法同时拉入通过带。

## 6. 失败模式与工件路径

- **fail_stage**：`no_ladder_point_within_tolerance`（无 mu_p 使双种子同时
  |mu_macro-0.5|/0.5<=0.10 且 G1..G4 全过）。
- **工件**：
  - `benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/verdict.json`（m30613, R3, FAIL）
  - `benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/case.json`（含预压参数）
  - `src/tensordem/shear_cell.py`（预压相位，servo+fixed 双模式）
  - `tests/test_shear_cell_pre_consolidation_m30613.py`（回归测试）
  - `benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/probe_*.py`（探针脚本）
- **下轮建议**：
  1. 若坚持目标 0.50：需把装置从"界面牵引"改为"体相准静态摩擦"测量（如
     Lees-Edwards 周期边界、或更深的盒体），使体相摩擦在 mu_p~0.7 达到 0.5——
     这是物理模型/分辨率层面的改动，超出本单"最小改动"范围。
  2. 若接受注册判据的物理口径：目标 0.50 是界面滑移值（G3 退化），与 G3 门
     （拒绝 mu_macro/mu_p∈[0.98,1.02]）互斥——需在 board 层复核该判据的
     物理一致性（本单不静默改参考值，如实报告）。
