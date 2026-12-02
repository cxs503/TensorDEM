import json, os, urllib.request, urllib.error

tok = open("/tmp/tok.txt").read().strip()

md = """# m18939 交差审计：CASE-DEM-PLANE-SHEAR-MUIDI（平面剪切 mu(I) 流变律标定）

## ① 案例介绍（物理背景/几何/参数）
- 锚点：CASE-DEM-PLANE-SHEAR-MUIDI（feature_ledger，domain=TensorDEM，status=**open**，mission_id=NULL，done_at=NULL）。
- 物理：颗粒材料平面剪切装置，标定有效摩擦系数 mu(I) 与体积分数 phi(I) 对惯性数 I 的曲线，I 范围 1e-3..0.3。
- 基准出处（总账 acceptance 原文）：da Cruz et al. 2005, Phys. Rev. E 72:021309；GDR MiDi 2004, Eur. Phys. J. E 14:341（DOI:10.1103/physreve.72.021309）。
- 容差：**<10%**（总账判据）。
- 被审计对象：mission m18939（第 2 轮·调研结合），status=succeeded，accepted=true，decided_by=eco_admin，decision_note=「[auto-approve] TP_AUTO_APPROVE_DEV_ACCEPTANCE（仅 dev_acceptance）」，fail_stage=**budget_exhausted+forced_finish**。

## ② 怎么做的（审计方法/流程/工具链）
1. 平台 API 取证：GET /tensor/missions/18939 取完整 result JSON（model=deepseek-v4-flash，tool_calls=80）。
2. 数据库逐项核对（psql，tensorplatform）：tensor_reports / tensor_benchmark_cases / feature_ledger / tensor_maturity_verdicts。
3. Git 取证：git worktree list、git ls-remote、git ls-tree 对分支 agent/m18939 与相关提交做文件级核对。
4. 判级按 L0-L5 功能实质标准，落表 tensor_maturity_verdicts（verdict_by=board-audit），交 maturity_gate 机器复核。
本单为交差核验单，非重做；未新增任何计算。

## ③ 计算结果（审计发现数字表，全部 SQL/API 溯源，零手抄）
| # | 核验项 | 判据 | 实测 | 判定 |
|---|--------|------|------|------|
| 1 | 平台报告 tensor_reports (mission_id=18939) | 六段齐全 | **0 行**（headline 自认「平台报告 POST 未成功」） | FAIL |
| 2 | 基准登记 tensor_benchmark_cases (anchor_slug=CASE-DEM-PLANE-SHEAR-MUIDI) | 有 ref/tolerance 行 | **0 行** | FAIL |
| 3 | 总账 feature_ledger 状态 | 闭合（done_at 非空） | status=open, mission_id=NULL, done_at=NULL | FAIL |
| 4 | run_artifacts（runs/round11/） | 文件存在且可取回 | result 时点在盘（on_disk_changes），但**全部未提交（git_status 全 ??）**，工作树 /root/tp-agent/work/m18939 已被 prune（git worktree list 标 prunable），分支 agent/m18939=c90b977a 上无 round11 文件 | FAIL（工件丢失） |
| 5 | benchmark ref vs got | mu/phi vs I 全点在 <10% 带内 | headline：mu(I) **2/4 点**在 ±10% 带内；phi 未达标 | FAIL（部分达标） |
| 6 | repro_cmd 可执行 | 命令可复跑 | checks 记录了命令（pytest 7 passed；round11_kappa_control.py --assemble => 7 rows, verdicts H1 F/H2 F/H3 T/H4 F/H5 F），但被引用文件 round11_kappa_control.py / write_r11_doc.py / tests/test_round11_kappa_control.py 均未入库且工作树已 prune | FAIL（不可复跑） |
| 7 | 质量门 server_quality_audit | gate_valid=true | gate_valid=**false**, key_present=false, gate_missing_warning=true | FAIL |
| 8 | 验收方式 | 基准裁判 | auto-approve（仅 dev_acceptance），非基准裁判 | 警示 |

## ④ 结果图
无图。理由：本单为纯审计/文档任务，未做任何新计算，无场量云图或曲线可绘；全部证据为数据库行与 git 对象指针（见 ③ 表）。

## ⑤ 注意点（坑/局限/适用范围）
- 工作树 prune 前文件未 commit（git_status 全 ??）→ 交付物物理丢失，本审计只能依据平台 result JSON 与 DB 行取证；这是流程缺陷（未 commit 即被 prune），非算法缺陷。
- 分支 agent/m18939 指向 main 状态提交 c90b977a，不含任何 round11 文件；GitHub 远端无 agent/m18939 分支（git ls-remote 空）。
- 同锚点后续轮次（R15-R34，mission 20791-24435）有报告在库，说明该锚点战役仍在推进、总账未闭合；本单只裁 m18939 一单。
- 局限：partial clone（blob:none）下个别历史对象不可遍历，文件级核对以 ls-tree 清单为准。

## ⑥ 误差判定（逐项 vs 基准，显式回答）
- 基准判据（总账）：mu 与 phi vs I 曲线，容差 **<10%**（非 3%；本锚点判据即 <10%，无 3% 判据）。
- mu(I)：2/4 点在 ±10% 带内 → **不满足**「全点 <10%」判据（显式回答：否，未达标；更谈不上 <3%）。
- phi(I)：headline 未报达标 → 不满足。
- 结论：m18939 的「succeeded/accepted」系 dev_acceptance 自动批准 + 预算耗尽强制收尾，**基准判据未过**；三件套（run_artifacts / ref-vs-got / repro_cmd）三项均 FAIL，报告缺失。
- 判级：**L2**（独立功能实现——平台 result 记录真实代码 输入→计算→输出：kappa 受控实验 7 行输出 + 7 条单元测试通过；但工件丢失不可复跑、基准部分达标，故不升 L4；未接入主求解器，不升 L3）。
- 落表：tensor_maturity_verdicts id=956（repo=TensorDEM, scope='m18939 CASE-DEM-PLANE-SHEAR-MUIDI', mission_id=29123, level=2, verdict_by=board-audit, gate_state=pending），待 maturity_gate 机器复核（confirmed=消账 / reopened=返修）。
"""

body = {
    "title": "m18939 交差审计：CASE-DEM-PLANE-SHEAR-MUIDI 三件套全 FAIL，判 L2 落表（verdict id=956）",
    "summary": "交差核验 m18939（平面剪切 mu(I) 标定）：报告 0 行、基准表 0 行、总账 open、工件未提交且工作树已 prune、mu(I) 仅 2/4 点在 ±10% 带内、质量门 gate_valid=false；判级 L2 落 tensor_maturity_verdicts（id=956, board-audit），待 maturity_gate 复核。",
    "scenario_key": "CASE-DEM-PLANE-SHEAR-MUIDI",
    "mission_id": 29123,
    "tags": ["audit", "TensorDEM", "plane-shear", "mu-I", "board-audit", "honest-fail"],
    "markdown": md,
    "figures": []
}

data = json.dumps(body, ensure_ascii=False).encode()
r = urllib.request.Request(os.environ["TENSOR_API_BASE"] + "/tensor/reports", data=data, method="POST")
r.add_header("Content-Type", "application/json")
r.add_header("Authorization", "Bearer " + tok)
try:
    with urllib.request.urlopen(r) as resp:
        out = json.loads(resp.read().decode())
        print("POST", resp.status, str(out)[:300])
except urllib.error.HTTPError as e:
    print("POST FAIL", e.code, e.read().decode()[:500])
