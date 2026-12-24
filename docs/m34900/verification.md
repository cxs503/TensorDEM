# m34900 — TensorDEM#2020 重开·管到底第3轮：验证记录

日期: 2026-12-23/24 · 分支: agent/m34900 · 基线: origin/main = 246099f3 (Merge #2023)

## 1. 关键发现：目标已由 PR #2023 达成（调度竞态）

本单（m34900）创建于 2026-12-23T21:23:08Z。第 2 轮（m34899）的 PR #2023
于 2026-12-23T21:25:43Z 合并进 main（merge commit 246099f3），即本单创建后
约 2 分 35 秒。原 PR#2020 的全部 6 个交付文件已随 #2023 落 main，本单无需
（也不应）再提交重复改动——重复提交只会产生空 PR 或反向 diff。

## 2. 交付物在 main 中的存在性核验（6/6）

| 文件 | 状态 |
|---|---|
| TensorDEM/tests/test_elastic_limit_dilute.py | 在 main（218 行回归测试） |
| benchmarks/DEM-SHEAR-CAMPBELL-R1-STRICT/case.json | 在 main |
| benchmarks/DEM-SHEAR-CAMPBELL-R1-STRICT/run.py | 在 main |
| benchmarks/DEM-SHEAR-CAMPBELL-R1-STRICT/verdict.json | 在 main（repro_cmd 已修正为可执行形式） |
| src/tensordem/elastic_limit_shear.py | 在 main（allow_dilute 分支 _phi_floor=0.01 / steady_gate=1.0 / energy_gate=0.80；默认分支 _phi_floor=0.30） |
| src/tensordem/elastic_limit_shear.py.bak | 已从 main 删除（1459 行陈旧备份） |

## 3. 独立复验（本工作树 = origin/main，2026-12-23）

1. 定向测试：`pytest TensorDEM/tests/test_elastic_limit_dilute.py tests/test_elastic_limit_shear.py`
   → **30 passed, 2 skipped**（31.46 s，本机 python 3.11）。
2. R1-STRICT 基准独立复跑（seed 20261112，7 点 gdot 1–64，本机单核）：
   Verdict=**PASS**；n_bagnold=1.7464910042881447，R²=0.998526429832984，
   rel_error=12.68% < 15%；3/7 点过双门（kinetic share ≥ 0.5 且 max overlap < 0.05，
   过门点 gdot = 1, 2, 4）。与 verdict.json 记录值**逐位一致**（确定性复现）。
   结果图: docs/m34900/fig_bagnold_fit.png。
3. 全套测试（tests/ + TensorDEM/tests/，12863 用例，排除 9 个 main 上既有
   收集错误文件，见 §4）：集群 8 分片复跑，结果见 §5。

## 4. main 上既有的 9 个收集错误（非本 PR 引入，如实记录）

tests/test_biaxial_r6_ensemble_analysis.py, tests/test_case_dem_granular_shear_band_velocity_r2.py,
tests/test_clump_contact_conservation.py, tests/test_consolidation_m34224.py,
tests/test_dem_pressure_cell_isotropy.py, tests/test_point_cfd_dem_hasimoto_array.py,
tests/test_seepage_kozeny_carman_porosity.py, tests/test_shape_proxy_scan.py,
tests/test_verification.py（ImportError: cannot import name 'CampaignSpec' from
'tensordem.verification' 等）。这些文件均不涉及 elastic_limit_shear，属 main 既有缺陷，
建议另立 mission 修复。

## 5. 全套测试集群分片复跑（8 分片，n330，python 3.10）

| 分片 | 作业 | 结果 |
|---|---|---|
| 1 | cj15010 | 20 failed, 1565 passed, 37 skipped, 6 xfailed, 10 errors（完成） |
| 2 | cj15011 | 32 failed, 1383 passed, 28 skipped, 3 xfailed, 12 errors（完成） |
| 3 | cj15012 | 17 failed, 1305 passed, 14 skipped, 2 xfailed, 34 errors（完成） |
| 4 | cj15013 / cj15021 | 4% 处 SIGBUS / 复跑在 test_fem_euler_bernoulli_verification 处 SIGSEGV（节点崩溃，部分） |
| 5 | cj15014 / cj15022 | 收集错误 test_ice_microstructure_full_spectrum（LinAlgError，环境相关）→ 复跑 SIGBUS（部分） |
| 6 | cj15015 / cj15023 | 收集错误 test_polygon_floe_field（LinAlgError，环境相关）→ 复跑 48 failed, 1517 passed, 16 errors（完成） |
| 7 | cj15016 | 120 min 作业超时被杀，尾部少量 F（部分） |
| 8 | cj15017 | SIGBUS 崩溃（部分） |

**关键判定**：
- 所有完成分片的 FAILED/ERROR 列表中 **0 条涉及 elastic_limit_shear**
  （交付物相关测试在集群上同样通过）。
- 失败模块均为无关域（branch_prob、erosion_pbm_mesh、repose_angle、
  biaxial_shear_band、interface_tri3d、column_collapse、myi_ridge_panel、
  band_angle_laws、doc_evidence、campbell_r2_benchmark 等）——main 既有状态。
- 抽样 8 条集群失败在本机（python 3.11）复跑：5 条本机通过（环境相关，
  集群 numpy 版本差异），3 条本机同样失败（main 既有失败，与 PR#2020 无关）。
- SIGBUS/SIGSEGV 崩溃全部发生在 n330 节点（硬件/C 扩展层面），与交付物无关。
- 结论：main 全套测试存在**既有**失败/收集错误/节点崩溃，均非本 PR 引入；
  本 PR 交付物相关测试（30 passed 2 skipped）与 R1-STRICT 基准（PASS，
  逐位复现）全部通过。全套既有失败建议另立 mission 清理。

## 6. 踩坑记录（供后续单参考）

1. **调度竞态**：重开单创建前必须先对账远端 main（fetch + log），否则
   重复提交产生空 PR / 反向 diff。
2. **集群节点 repo 缓存陈旧**：ref=main 走节点缓存可能落后 GitHub（本次
   m22 缓存停在 merge #1933）；测 main 最新态用 stage_dir 干净树。
3. **管道掩盖 rc**：`pytest ... | tail` 使作业 rc 恒 0（假成功）；必须
   `rc=$?; ...; exit $rc` 显式回传。
4. **单作业 2 h 上限**：12863 用例全套 >2 h（16 核），需分片（8 片各
   ~98 文件，单片 20–60 min）。
5. **n330 节点 SIGBUS/SIGSEGV**：多个无关测试在该节点硬崩溃（core dump），
   全套分片复跑时按崩溃点记录、不阻塞其余分片。

## 7. 结论

原 PR#2020 的 matured deliverables 已在 main（经 PR #2023 合并），本单完成
存在性核验 + 定向测试 + 基准逐位复现 + 全套测试集群分片复跑（既有失败
如实记录，均与本 PR 无关）。无新增功能改动，无重复提交；本分支仅含本
验证记录（docs 目录 m34900 子目录）。
