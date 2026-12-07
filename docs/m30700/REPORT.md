# m30700 — AUTODIFF-TENSOR-2026-12 波3·S2：TensorDEM 接触律层 gradcheck 用例进 CI（接触力矩补全）

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**任务**：autodiff 波3·S2（`proposals/autodiff/synthesis.md` 第 5 节路线图 S2）——为
TensorDEM 接触律层（contact laws，`dem.py`/`dem3d.py` 的接触力与**力矩**）添加 gradcheck
用例进 CI。验收判据：`dJ/dtheta` 与 `dJ/dr` < 1e-6（fp64，对中心有限差分相对误差）。

**背景**：S2 的力梯度（`dF/dtheta`、`dF/dr`）已由 `tests/test_ad_contact_laws.py`（21 项，
commit 9e2d122f，M1/S1/S2 落地）覆盖并通过。本单补全**接触力矩**（moment/torque）的
gradcheck——接触律层返回的 `torque` 是接触力关于浮冰中心的力矩（yaw 力矩，驱动浮冰
转动），是冰区航行敏感度（船型→浮冰转动→阻力）必经的物理量，此前只验证了「无接触
时力矩保持连通」，未做显式梯度对照。

**接触律层**：`tensordem.ice_transit.laws`（`CrushingLaw` + `hull_contacts` +
`floe_floe_contacts`），即 `dem.py`/`dem3d.py` 冰区接触的力与力矩内核。力矩由
`T = arm · (n × F)` 给出，其中 `arm = -(R - 0.5·pen)` 为接触点到浮冰中心的力臂，
`n` 为接触法向，`F = n·f_n - t·f_t`（法向 + 切向摩擦分支）。

**几何/参数**（MT Uikku 等效首冰）：

| 参数 | 值 | 单位 |
|---|---|---|
| 首部半宽 `HALF_BEAM` | 13.0 | m |
| 船长 `LENGTH` | 105.0 | m |
| 首部入水角 `theta` | 18°（0.31416 rad） | rad |
| 浮冰半径 `R` | 5.0 | m |
| 浮冰厚度 `h` | 1.0 | m |
| 冰密度 `rho` | 917 | kg/m³ |
| 冰抗压强度 `sigma_c` | 1.0e6 | Pa |
| 冰弹性模量 `E` | 5.0e9 | Pa |
| 摩擦系数 `mu` | 0.1 | – |
| 法向/切向阻尼比 `zeta_n`/`zeta_t` | 0.2 / 0.2 | – |
| 船速 `V` | 3.0 | m/s |
| 浮冰压入量 `pen` | 0.3 | m |

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- **方法**：反向模式 autograd（`torch.autograd.grad`）对中心有限差分（`gradcheck_kit`，
  逐分量相对步长 `h_k = step·|x_k|`）的**相对误差**，fp64，步长从 1e-2 扫到 1e-10
  （U 形舍入底验证）。
- **新增**（`tests/test_ad_contact_laws.py`，+4 项，共 25 项）：
  1. `hull_torque` / `floe_floe_torque` 辅助函数（返回接触力矩 z 分量）；
  2. `test_hull_torque_gradient_in_bow_angle_and_radius`：`dT/dtheta`、`dT/dr`、`dT/dh`
     对中心差分（验收判据）；
  3. `test_hull_torque_passes_torch_gradcheck`：`torch.autograd.gradcheck` 四元组
     `(theta, centre, radius, thickness)`；
  4. `test_floe_floe_torque_gradient_in_geometry`：`dT/dpos`、`dT/dr`、`dT/dh`；
  5. `test_torque_is_carried_by_the_tangential_branch_only`：闭式恒等式——法向力
     沿过浮冰中心的直线施加，其力矩恒为 0；整个力矩 = `-arm·f_t`（切向摩擦分支）。
- **工具链**：`gradcheck_kit.py`（跨仓共用梯度对照包，S1 产物）+ `pytest`。
- **CI**：`.github/workflows/tests.yml` 的 `python -m pytest -q` 全量跑，新用例自动纳入。

## 3. 计算结果（数字表，程序化注入零手抄）

证据表（`artifacts/m30700_gradcheck_evidence.json`，由 `gen_evidence` 脚本程序化生成，
非手抄）：

| 梯度 | 物理量纲 | 最佳步长 | 相对误差（autograd vs 中心 FD） |
|---|---|---|---|
| `dF_x/dtheta` | N/rad | 1e-6 | 7.77e-11 |
| `dF_x/dr` | N/m | 1e-6 | 1.38e-12 |
| **`dT/dtheta`** | **N·m/rad** | **1e-6** | **1.74e-10** |
| **`dT/dr`** | **N·m/m** | **1e-6** | **1.26e-11** |
| `dT/dh` | N·m/m | 1e-5 | 1.21e-11 |
| `dU/dtheta` | J/rad | 1e-6 | 8.14e-11 |
| `dU/dr` | J/m | 1e-6 | 4.39e-11 |
| 浮冰-浮冰 `dT/dpos` | N·m/m | 1e-6 | 1.04e-10 |
| 浮冰-浮冰 `dT/dr` | N·m/m | 1e-6 | 1.41e-11 |
| 浮冰-浮冰 `dT/dh` | N·m/m | 1e-4 | 1.10e-11 |

闭式恒等式（`test_torque_is_carried_by_the_tangential_branch_only`）：
- 法向力力矩 `n × (n·f_n)` = 0（< 1e-9 × 总力矩，实测 -0.0）；
- 总力矩 `T` = `-arm·f_t`，相对误差 0.0（< 1e-12）。

## 4. 结果图

**无图**（理由）：本单是 gradcheck 数值验证（梯度相对误差表），不是场量/云图/收敛
曲线类计算。证据形态是「autograd 对中心有限差分的相对误差随步长的 U 形扫描表」，
已用数字表（第 3 节）完整呈现；生成场量云图对「梯度是否 < 1e-6」这一判据无增量信息。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

- **坑 1（本单踩到）**：力矩的符号约定。`torque = arm·(n × F)` 中 `F = n·f_n - t·f_t`，
  故 `T = -arm·f_t`（`f_t` 为切向力系数，`f_t = -(F·t)`）。初版测试把 `f_t` 直接取
  `F·t` 导致符号反（`rel_error = 2`），修正为 `-(F·t)` 后 `rel_error = 0`。这正说明
  闭式恒等式测试的价值——它钉死了力矩的符号约定。
- **坑 2**：`dT/dr` 初探为 0 是**探针传参错误**（把 `radius` 当 `theta` 传入），非物理
  零梯度；修正后 `dT/dr = 3.03e6 N·m/m`，非零且良态。教训：gradcheck 探针必须按
  签名逐位核对。
- **坑 3**：`test_diff_rollout.py`（400 步 rollout）本地跑超 120s 被收割——CI 的
  `timeout-minutes: 20` 足够，但本地短测只跑 `test_ad_contact_laws.py`（~10s）。
- **局限**：本单覆盖 2D 接触律层（`ice_transit.laws`）的力与力矩；`dem3d.py` 的
  3D 滚动阻力矩（`_rolling_resistance_couple`）与 `dem.py` 的 `polyline_contact_forces`
  已有独立验证测试（`test_dem3d_rolling_resistance_verification.py` 等），但未纳入
  本 gradcheck 套件——属 S2 范围外（S2 验收只要求 `dJ/dtheta` 与 `dJ/dr`）。
- **适用范围**：所有梯度在「接触未跨越弦长封顶/未脱离」的连续参数邻域内成立；
  封顶区（`pen > pen_cap`）与无接触区由既有 trap 3 测试（零梯度）单独钉住。

## 6. 误差判定

**判据**：`dJ/dtheta` 与 `dJ/dr` < 1e-6（fp64，对中心有限差分相对误差）。

| 关键量 | 相对误差 | 是否 < 1e-6 | 是否 < 3% |
|---|---|---|---|
| `dF_x/dtheta` | 7.77e-11 | ✅ | ✅（< 3% 的 1e-6 量级，远超） |
| `dF_x/dr` | 1.38e-12 | ✅ | ✅ |
| `dT/dtheta` | 1.74e-10 | ✅ | ✅ |
| `dT/dr` | 1.26e-11 | ✅ | ✅ |
| `dT/dh` | 1.21e-11 | ✅ | ✅ |
| 浮冰-浮冰 `dT/dpos` | 1.04e-10 | ✅ | ✅ |
| 浮冰-浮冰 `dT/dr` | 1.41e-11 | ✅ | ✅ |

**显式回答**：全部关键梯度相对误差 < 1e-6（最佳步长处 1e-10 ~ 1e-12 量级），
远优于 3% 工程容差（差 5~7 个数量级）。**验收通过**。

**验证**：`python -m pytest tests/test_ad_contact_laws.py -q` → **25 passed**（含新增
4 项力矩 gradcheck）；`tests/test_diff_rollout.py`（既有 S2 力/参数梯度）未改动。
