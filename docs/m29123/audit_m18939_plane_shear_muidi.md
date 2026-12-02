# m18939 交差审计记录（CASE-DEM-PLANE-SHEAR-MUIDI）

审计单：m29123（board-audit）· 被审计：m18939（TensorDEM，平面剪切 mu(I) 流变律标定，status=succeeded）
平台报告：tensor_reports id=26477 · 判级落表：tensor_maturity_verdicts id=956（level=2, verdict_by=board-audit, gate_state=pending）

## 结论（基准判据裁判）
m18939 的 succeeded/accepted 系 dev_acceptance 自动批准 + budget_exhausted+forced_finish 强制收尾；
基准判据（总账：mu/phi vs I，容差 <10%，ref da Cruz 2005 / GDR MiDi 2004）**未过**：mu(I) 仅 2/4 点在 ±10% 带内。
验收三件套逐项 FAIL：

| 核验项 | 证据（SQL/git 指针） | 判定 |
|---|---|---|
| 平台报告 | `SELECT count(*) FROM tensor_reports WHERE mission_id=18939` = 0；headline 自认 POST 未成功 | FAIL |
| 基准登记 | `SELECT * FROM tensor_benchmark_cases WHERE anchor_slug='CASE-DEM-PLANE-SHEAR-MUIDI'` = 0 行 | FAIL |
| 总账闭合 | feature_ledger slug=CASE-DEM-PLANE-SHEAR-MUIDI：status=open, mission_id=NULL, done_at=NULL | FAIL |
| run_artifacts | result.on_disk_changes 含 runs/round11/；但 git_status 全 ??（未提交），worktree /root/tp-agent/work/m18939 已 prune（git worktree list: prunable），分支 agent/m18939=c90b977a 无 round11 文件，GitHub 远端无该分支（git ls-remote 空） | FAIL（丢失） |
| ref vs got | result.headline：mu(I) 2/4 点在 ±10% 带内；phi 未达标 | FAIL（部分） |
| repro_cmd | checks 记录 pytest 7 passed / --assemble 7 rows（H1 F,H2 F,H3 T,H4 F,H5 F）；被引用文件 round11_kappa_control.py、write_r11_doc.py、tests/test_round11_kappa_control.py 未入库且工作树已 prune | FAIL（不可复跑） |
| 质量门 | result.evidence.server_quality_audit：gate_valid=false, key_present=false, gate_missing_warning=true | FAIL |

## 判级
L2（独立功能实现：平台 result 记录真实代码 输入→计算→输出，7 条单元测试通过，7 行实验输出）。
不升 L3（未接入主求解器）、不升 L4（基准部分达标 + 工件丢失不可复现）。
虚标差异已写入 verdict evidence（工件 LOST 标注 + 基准 PARTIAL 标注）。

## 审计取证命令（可复跑）
- psql -U postgres -d tensorplatform -c "SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='CASE-DEM-PLANE-SHEAR-MUIDI'"
- psql -U postgres -d tensorplatform -c "SELECT slug,status,mission_id,done_at FROM feature_ledger WHERE slug='CASE-DEM-PLANE-SHEAR-MUIDI'"
- psql -U postgres -d tensorplatform -c "SELECT id,title,mission_id FROM tensor_reports WHERE mission_id=18939"
- psql -U postgres -d tensorplatform -c "SELECT id,level,gate_state FROM tensor_maturity_verdicts WHERE mission_id=29123"
- git worktree list | grep m18939 ；git ls-tree -r c90b977ad14ea1a733cca545b291da1ef03a7ceb --name-only | grep round11
- GET $TENSOR_API_BASE/tensor/missions/18939（result JSON 全文）

## 未做/局限
- 未重做 m18939 的计算（本单=核验，非重做）。
- partial clone（blob:none）下个别历史对象不可遍历，文件级核对以 ls-tree 清单为准。
- 同锚点后续轮次（R15-R34，mission 20791-24435）不在本单裁定范围。
