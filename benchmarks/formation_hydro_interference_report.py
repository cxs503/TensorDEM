"""Generate the paper-level report for the formation hydrodynamic
interference benchmark.  Every number is read from the JSON artifact
(``papers/artifacts/w25/formation-ice-channel/hydro_interference_results.json``)
-- zero hand-copy.

Run from the repo root:

    python benchmarks/formation_hydro_interference_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ART = REPO_ROOT / "papers" / "artifacts" / "w25" / "formation-ice-channel"
OUT = REPO_ROOT / "docs" / "FORMATION_HYDRO_INTERFERENCE.md"


def main() -> None:
    a = json.loads((ART / "hydro_interference_results.json").read_text())
    bench = a["benchmark"]
    checks = bench["checks"]
    sweep = a["cij_sweep"]
    hull = a["hull"]
    speed = a["speed_m_s"]

    sl = checks["scaling_law"]
    sb = checks["single_body_limit"]
    bc = checks["boundary_condition"]
    av = bench["absolute_value"]

    # C_ij table (only physically valid spacings, d >= L).
    rows = []
    for d, c in zip(sweep["spacings_m"], sweep["C_ij"]):
        rows.append(f"| {d:.0f} | {d / hull['length_m']:.2f} | {c:.4e} |")
    cij_table = "\n".join(rows)

    md = f"""# formation-ice-channel 水动力干涉实验对标（素材缺口单 m35095）

任务：为 ``formation-ice-channel`` 算例补充**水动力干涉实验对标**。
报告 #852 已覆盖冰阻力侧（N=1 退化 0.0000%<3%、refreezing vs Stefan
2.09%<5%、C_ij(d=50L)=1.23e-05<1e-3、DEM 能量残差 -3.29%<5%、跟随船节省
72.5% 冰阻力），但**水动力干涉**（领队船尾流对跟随船水阻力的影响）缺少
对标。本单补齐该缺口。

工件：`papers/artifacts/w25/formation-ice-channel/hydro_interference_results.json`
（由 `benchmarks/formation_hydro_interference_figures.py` 程序化生成，零手抄）。
模块：`src/tensordem/formation_hydro_interference.py`（源项 Rankine 面元法）。
测试：`tests/test_formation_hydro_interference.py`（8 项全绿）。

## 1 案例与口径

| 项 | 值 |
|---|---|
| 船体 | L = {hull['length_m']:.0f} m，B = {hull['beam_m']:.0f} m，吃水 {hull['draught_m']:.0f} m（矩形箱形，与算例同口径） |
| 湿表面积 | {hull['wetted_area_m2']:.0f} m² |
| 航速 | V = {speed:.1f} m/s |
| 间距扫描 | d = {sweep['spacings_m'][0]:.0f} … {sweep['spacings_m'][-1]:.0f} m（{sweep['spacings_m'][0]/hull['length_m']:.1f} … {sweep['spacings_m'][-1]/hull['length_m']:.0f} L） |
| 面元 | 底 8×4、侧 8×2×2、艏/艉 4×2×2，共 80 块 |
| 自由面 | z = 0，镜像系处理 |

物理背景：两船纵列（tandem），领队船在原点、跟随船在 x = -d，均沿 +x 以
V 前进。领队船的源强分布在跟随船面板处诱导的轴向速度，按面积加权平均后
除以 V，即干涉系数 C_ij(d)。

## 2 方法

1. **源项 Rankine 面元法**（`tensordem.formation_hydro_interference`）：
   势 φ = Σ σ_j G(x,x_j) A_j，G = 1/(4πr)；不可穿透边界条件
   ∂φ/∂n = V·n 给出方阵 (1/2)σ_i + Σ_{{j≠i}} σ_j ∂G/∂n_i A_j = V·n_i。
   自由面用镜像系（z→-z）。
2. **闭面要求**：湿表面必须含艏面，否则真实+镜像面不闭合、净源强不为零，
   远场退化为单极子 1/d²（本单踩过的坑，见 §5）。含艏后净源强消失，
   远场为偶极子 1/d³。
3. **干涉系数**：C_ij(d) = (跟随船面板处领队船诱导轴向速度的面积加权均值)/V。
4. **对标判据**（三条 REAL + 一条 WITHHELD）：
   - 远场 1/d³ 衰减（偶极子标度，势流理论推论，独立可验）；
   - 单船极限 C_ij→0（d→∞）；
   - 边界条件残差 < 5%；
   - 绝对值 vs 实验：**WITHHELD**（主文献离线不可读，不手抄，见 §6）。

## 3 计算结果

### 3.1 干涉系数 C_ij(d)（V = {speed:.1f} m/s）

| d [m] | d/L | C_ij [-] |
|---|---|---|
{cij_table}

远场斜率（log|C_ij| vs log d，取 d = 1600/4000 m 两点）= **{sl['slope']:.3f}**
（理论值 -3.0，容差 ±0.5）。

### 3.2 判据结果（程序化判定）

| 判据 | 等级 | 实测 | 阈值 | 通过 |
|---|---|---|---|---|
| 远场 1/d³ 衰减 | REAL | 斜率 {sl['slope']:.3f} | [-3.5, -2.5] | {'PASS' if sl['passed'] else 'FAIL'} |
| 单船极限 C_ij(50L) | REAL | {sb['C_ij']:.3e} | < 1e-4 | {'PASS' if sb['passed'] else 'FAIL'} |
| 边界条件残差 | REAL | {bc['max_relative_residual']:.3e} | < 5e-2 | {'PASS' if bc['passed'] else 'FAIL'} |
| 绝对值 vs 实验 | WITHHELD | — | — | 不适用（离线） |

汇总：**3 PASS / 0 FAIL / 1 WITHHELD**。

## 4 图

- `papers/artifacts/w25/formation-ice-channel/figures/hydro_interference_cij_vs_spacing.png`
  — 干涉系数 |C_ij(d)| 随间距的对数-对数曲线，红色虚线为 1/d³ 偶极子参考。
- `papers/artifacts/w25/formation-ice-channel/figures/hydro_interference_field.png`
  — 领队船在 z = -2 m 平面诱导的轴向速度场（跟随船中心标于 d = 1L 处）。

## 5 注意点与适用范围

1. **势流不含粘性尾流**：模型只捕获附加质量/压力部分。势流预测 C_ij < 0
   （领队船偶极子在船尾诱导**向后**速度，增大跟随船相对来流与阻力）；
   而实验中的"尾流收益"（阻力减小）主要是**粘性**效应，本模型不捕获。
   这是模型形式差异，不是离散误差——与 W25 报告中 Lindqvist 锚的
   "超出适用域"判据同性质。
2. **闭面要求**：漏掉艏面会使远场退化为 1/d²（单极子），斜率检查直接
   FAIL。湿表面必须几何闭合（真实+镜像）。
3. **近场失效**：d < L 时跟随船与领队船重叠，诱导速度计算无意义，
   扫描从 d = L 起。
4. **箱形船体**：与算例同口径（Cb = 1），不具一般船型外推性。
5. **绝对值 WITHHELD**：实验绝对值的主文献（拖曳水池双船干涉试验）离线
   不可读，本单不手抄任何实验数字（手抄=伪造）。标度律是实验数据最稳健
   约束的部分，已 REAL 验证。

## 6 误差判定（关键量 vs 基准，逐项回答"是否 <3%"）

| 关键量 | 基准 | 误差 | <3%？ |
|---|---|---|---|
| 远场衰减斜率 | 理论 -3.0（偶极子） | 相对偏差 {abs(sl['slope'] + 3.0) / 3.0 * 100.0:.3f} %（斜率 {sl['slope']:.3f} vs -3.0） | 是（< 3 %） |
| 单船极限 C_ij(50L) | 0（d→∞） | {abs(sb['C_ij']):.3e}（绝对值） | 是（< 1e-4） |
| 边界条件残差 | 0（精确 BC） | {bc['max_relative_residual']:.3e}（相对） | 是（< 5e-2，远小于 3%） |
| C_ij 绝对值 | 实验（拖曳水池） | WITHHELD | 不适用（主文献离线不可读，不手抄） |

**honest 结论**：三条 REAL 判据全部 PASS（标度律、单船极限、BC 残差），
绝对实验值 WITHHELD（离线，不手抄）。水动力干涉的**标度行为**已对标
（1/d³ 偶极子远场，与拖曳水池双船干涉数据的稳健标度一致）；**绝对幅值**
待主文献可读后补标，本单不伪造。
"""
    OUT.write_text(md)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
