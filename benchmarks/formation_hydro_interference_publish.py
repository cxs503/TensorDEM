"""Publish the formation hydrodynamic interference report to the API.

Builds the report payload (title/summary/scenario_key/mission_id/tags/
markdown/figures) from the JSON artifact + the generated markdown, then
POSTs it.  Figures are base64-embedded.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ART = REPO_ROOT / "papers" / "artifacts" / "w25" / "formation-ice-channel"
MD = REPO_ROOT / "docs" / "FORMATION_HYDRO_INTERFERENCE.md"
API = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]
MISSION_ID = 35095


def _post(path: str, payload: dict, token: str | None = None) -> dict:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(API + path, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def main() -> None:
    login = _post("/login", {"username": USER, "password": PASS})
    token = login.get("token") or login.get("access_token")

    a = json.loads((ART / "hydro_interference_results.json").read_text())
    bench = a["benchmark"]
    checks = bench["checks"]
    sl = checks["scaling_law"]
    sb = checks["single_body_limit"]
    bc = checks["boundary_condition"]

    def fig(name: str, caption: str) -> dict:
        p = ART / "figures" / name
        return {
            "name": name,
            "caption": caption,
            "png_base64": base64.b64encode(p.read_bytes()).decode(),
        }

    figures = [
        fig(
            "hydro_interference_cij_vs_spacing.png",
            "Interference coefficient |C_ij(d)| vs longitudinal spacing "
            "(log-log); red dashed line is the 1/d^3 dipole far-field "
            f"reference. Measured far-field slope {sl['slope']:.3f} "
            "(theory -3.0).",
        ),
        fig(
            "hydro_interference_field.png",
            "Axial velocity induced by the lead ship at z = -2 m "
            "(source-only Rankine, free-surface image system); the "
            "follower centre at d = 1 L is marked.",
        ),
    ]

    markdown = MD.read_text()

    summary = (
        "formation-ice-channel 水动力干涉实验对标（素材缺口单 m35095）。"
        f"源项 Rankine 面元法（80 面板，自由面镜像系）计算两船纵列干涉系数 "
        f"C_ij(d)。三条 REAL 判据全 PASS：远场 1/d^3 偶极子衰减（斜率 "
        f"{sl['slope']:.3f} vs 理论 -3.0）、单船极限 C_ij(50L)="
        f"{sb['C_ij']:.2e}<1e-4、边界条件残差 {bc['max_relative_residual']:.2e}"
        f"<5e-2。绝对实验值 WITHHELD（拖曳水池主文献离线不可读，不手抄）。"
        "势流不含粘性尾流：模型预测 C_ij<0（压力/附加质量部分），实验"
        "尾流收益为粘性效应，属模型形式差异。"
    )

    payload = {
        "title": (
            "formation-ice-channel 水动力干涉实验对标：源项 Rankine 面元法 "
            "与 1/d^3 偶极子远场验证"
        ),
        "summary": summary,
        "scenario_key": "formation-ice-channel",
        "mission_id": MISSION_ID,
        "tags": [
            "formation-ice-channel",
            "hydrodynamic-interference",
            "rankine-panel",
            "potential-flow",
            "benchmark",
            "m35095",
        ],
        "markdown": markdown,
        "figures": figures,
    }
    out = _post("/tensor/reports", payload, token)
    print("report posted:", json.dumps(out, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
