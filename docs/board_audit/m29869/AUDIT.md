# Board Audit m29869 — m29456 CASE-DEM-RCP-PACKING-FRACTION（TensorDEM）

> 交差核验单（非重做）。对象：m29456（返修轮2，succeeded，PR 1809 merged，
> merge commit 10b30db3 on origin/main）。审计人：board-audit（m29869）。
> 日期：2026-12-03。基准裁判：feature_ledger 锚点 CASE-DEM-RCP-PACKING-FRACTION
> （tensor_benchmark_cases 无该 anchor_slug 行——账本缺口，见 §5）。

## 1. 结论

**判级 L4（基准验证）**，附一项已量化的 provenance 缺陷（§4.3）：
生产工件由未入库的实现变体（impl_sha256 cf4b761c）生成；用 origin/main
已入库代码（impl b44c1914）在集群 cj7188 全新复跑，φ 相对偏移 0.08%，
**全部门禁在两版数值下均 PASS**，基准判定稳健。

| 验收三件套 | 核验结果 |
|---|---|
| run_artifacts 文件 | ✅ 4 个 N=10000 生产工件（json+npz）git 跟踪且在 origin/main（blob 逐一核对） |
| benchmark ref vs got | ✅ ref=0.6366（Bernal & Mason 1960; Scott 1960）；got μ=0: 0.64261（+0.944%<3%）；μ=0.1: 0.62671 ∈ [0.62,0.66]；7/7 门禁 PASS |
| repro_cmd 可执行 | ✅ 集群 cj7188（n330，14 min，rc=0）：两条 N=10000 复跑 + make_benchmark 全链可执行 |

## 2. 取证（逐项，全部独立复算，不信任自述）

### 2.1 工件存在性（origin/main，m29869 worktree，fetch 后核对）
- `benchmarks/case_rcp_deposition/runs/deposition_n10000_mu0_kn4000_e0.1_seed{1,2,3}.json/.npz`
- `benchmarks/case_rcp_deposition/runs/deposition_n10000_mu0.1_kn4000_e0.1_seed1.json/.npz`
- `benchmarks/case_rcp_deposition/runs/benchmark.json`（make_benchmark.py 程序化生成）
- m29456 交付 4 文件（make_benchmark.py / m29456_report.py / benchmark.json /
  验证文档）在 origin/main 的 blob 与 7cf14983 逐一相同（PR 1809，merge 10b30db3）。

### 2.2 数值独立复算（npz → φ，零手抄）
用自写脚本（不 import 被测代码）从 npz 存储的粒子位置按 cloud-in-cell 定义
独立重算 φ_bulk，与 json 指标 12 位小数一致（4/4 工件）：

| 工件 | 独立重算 φ_bulk | json φ_bulk |
|---|---|---|
| mu0 seed1 | 0.642607517556 | 0.642607517556137 |
| mu0 seed2 | 0.642162087781 | 0.6421620877810023 |
| mu0 seed3 | 0.642354437814 | 0.6423544378140738 |
| mu0.1 seed1 | 0.626708391736 | 0.626708391735631 |

### 2.3 基准裁判（feature_ledger 锚点）
- 锚点：`CASE-DEM-RCP-PACKING-FRACTION`（feature_ledger，domain=TensorDEM）
  ref: Scott 1960 Nature 188:908；Bernal & Mason 1960 Nature 188:910
  （DOI 10.1038/188910a0）；容差：体积分数 0.62–0.66 区间；
  指标：落下堆积体稳态孔隙率（10000 球，无摩擦/低摩擦两档）。
- 逐项判定：
  - G1 无摩擦 vs ref 0.6366：got 0.642607517556137，+0.9437% < 3% → **PASS**
  - G2 低摩擦带内 [0.62,0.66]：got 0.626708391735631 → **PASS**
  - G3 无摩擦带内：0.64261 → **PASS**
  - G4 重叠修正 <1%：0.340% → **PASS**
  - G5 三 seed 极差 <0.005：0.000445 → **PASS**
  - G6 摩擦致松：Δφ=−0.01590 → **PASS**
  - G7 双档 settled=True → **PASS**
- `make_benchmark.py` 本机重跑：7/7 PASS（从 git 工件读值，零手抄）。

### 2.4 repro_cmd 可执行性（集群 cj7188，n330，rc=0，14 min）
命令（写独立输出目录，不覆盖在库工件）：
`run_case.py --n 10000 --mu 0.0 --seed 1` + `--mu 0.1 --seed 1` + 对比脚本。
结果（docs/board_audit/m29869/cj7188_output_tail.txt）：

| 档 | 在库工件 φ_bulk | 全新复跑（origin/main 代码） | 相对差 |
|---|---|---|---|
| μ=0 | 0.642607517556137 | 0.6420821373720157 | −0.082% |
| μ=0.1 | 0.626708391735631 | 0.6261806857011237 | −0.084% |

全新复跑门禁复核：μ=0 对 ref +0.861% < 3% PASS；μ=0.1 带内 PASS；
摩擦致松 PASS。**基准判定对实现变体不敏感。**

### 2.5 测试（本机独立跑，m29456 worktree HEAD=7cf14983）
- `tests/test_rcp_deposition.py`：**27/27 PASS**（75.7 s + 53.5 s 两批）
- `tests/test_rcp_references.py` + `tests/test_rcp_packing_fraction_ledger.py`：
  **39/39 PASS**（84.2 s）

### 2.6 报告（tensor_reports id=26681，mission_id=29869 对应 29456）
六段齐全（①案例介绍 ②方法 ③结果表 ④ref-vs-got 对照+显式误差判定
「<3%：是」⑤收敛性 ⑥失败模式与工件）；3 图（φ(z) 剖面 / φ-μ / 沉降历史）；
已知失败模式如实披露（旧 summary.json 的 G5/G6 刚度收敛门 FAIL，
由 G12/G13 外推门闭环）。

## 3. 判级（L0–L5）

- **L2 独立功能实现** ✅：`src/tensordem/deposition_packing.py` 913 行真实 DEM
  （DepositionSpec:87 → run_deposition:757 → 输出 json+npz；法向弹簧-阻尼、
  切向 Cundall-Strack、Velocity Verlet、周期 cKDTree）。
- **L3 系统集成** ✅：能力台账 `src/tensordem/capabilities.py:3123`
  （dem.deposition_packing，wired=True, verified=True）；
  `benchmarks/case_rcp_deposition/aggregate.py` 消费工件产闸门账；
  66 个测试独立复跑全绿。
- **L4 基准验证** ✅：完整算例（N=10000 双摩擦档三 seed）+ 文献锚点 +
  误差分析（+0.944%<3%；带内）+ 可复现（repro_cmd 集群复跑 rc=0，
  门禁两版数值均 PASS；工件 git 入库；npz↔json 独立复算一致）。
- **非 L5**：本单是基准验证算例，无超出验证本身的新科研工程产出。

## 4. 发现（按严重度）

### 4.1 [中] 生产工件的生成实现未入库（provenance 缺口）
4 个生产工件的 `impl_sha256=cf4b761c…` 与 origin/main 的
`deposition_packing.py`（sha256 b44c1914…，blob 860aa0ad）不一致，
且 cf4b761c 对应的 blob 不在 git 对象库任何历史中。即：产出基准数值的
确切代码版本不可从仓库恢复。量化影响：全新复跑相对偏移 0.08%，
所有门禁判定不变（§2.4）。同批 kn=256000/dtf0.025 工件用的是已入库
版本（b44c1914），说明 cf4b761c 是 m18143 生产波（2026-11-12/13）时的
工作区版本，此后被覆盖且未提交。
**处置**：不降级的理由=基准判定稳健（两版均 PASS，偏移 0.08% ≪ 容差）；
但建议后续单把 cf4b761c 版本恢复入库或重跑生产工件，使 impl_sha256 与
main 对齐。

### 4.2 [低] tensor_benchmark_cases 无该锚点行
`SELECT … WHERE anchor_slug='CASE-DEM-RCP-PACKING-FRACTION'` 返回空
（242 行中无 RCP/PACKING 相关行）。判据实际来自 feature_ledger 锚点
（§2.3）。与 m18143 前次审计（verdict id=1043）记录的同一缺口一致。
**处置**：建议补登记基准账本行（ref 0.6366 / 带 [0.62,0.66] / 两摩擦档）。

### 4.3 [低] 验证文档锚点行笔误
`docs/CASE_DEM_RCP_PACKING_FRACTION_VERIFICATION.md` 头部锚点写作
`CASE-DEM-RPACTION-FRACTION`（漏 C）。不影响判据（判据以 feature_ledger 为准）。

### 4.4 [信息] 前次 verdict id=1043（m18143 范围）reopened@L1
gate 当时判 L1 的原因=证据指针缺失（工件未入库）。m29456 返修已补齐
（§2.1），本单对 m29456 新范围判 L4；m18143 旧范围是否随返修消账由
gate 对两行分别裁定。

## 5. 未做/局限
- 未恢复 cf4b761c 实现变体做逐行 diff（blob 不在对象库，无法 diff）。
- 未跑 8 个慢沉降测试之外的其他 RCP 测试文件（test_rcp_repro_gate.py 等）
  ——本单判据只需 test_rcp_deposition.py 链，已全绿。
- 集群复跑只复了 seed=1 两档（repro_cmd 定义的两条）；seed2/3 未复跑
  （其工件已独立复算验证，§2.2）。

## 6. 产物索引
- 本文件 + `figures/`（2 图）+ `gen_audit_figures.py`（数字全从工件/日志注入）
- `docs/board_audit/m29869/cj7188_output_tail.txt`（集群复跑原始输出）
- `verdict_m29869.json` / `verdict_m29869.sql`（落表证据）
