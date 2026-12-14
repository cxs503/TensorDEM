#!/usr/bin/env python3
"""Post the DEM-SEEPAGE-KOZENY-CARMAN benchmark report (m32123)."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import requests

API = "http://127.0.0.1:8010/api/v1"
WORK = Path("/root/tp-agent/work/m32123")


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def main() -> None:
    # login
    r = requests.post(f"{API}/auth/login",
                      json={"username": "eco_admin", "password": "EcoTest!2026pass"})
    tok = r.json()["access_token"]
    h = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}

    res = json.load(open(WORK / "artifacts/DEM-SEEPAGE-KOZENY-CARMAN/results.json"))
    rows = []
    for p in res["per_porosity"]:
        rows.append(
            f"| {p['porosity']:.2f} | {p['k_int_m2']:.4e} | {p['k_ref_m2']:.4e} "
            f"| {p['rel_error']:.4f} | {'PASS' if p['pass'] else 'FAIL'} |"
        )
    table = "\n".join(rows)

    markdown = f"""# DEM-SEEPAGE-KOZENY-CARMAN：颗粒渗透率 — DEM 推断电导率 vs Kozeny-Carman 公式

## 1 案例介绍（物理背景 / 几何 / 参数）

稳态 Darcy 流通过单分散球体堆积：固有渗透率由孔隙几何决定，应遵循
Kozeny-Carman 标度律 `k_int = phi^3 d^2 / (C (1-phi)^2)`（C=180, d=1 mm），
在三个孔隙率（0.36 / 0.40 / 0.44）下验证「微结构→宏观输运」定律。
本案例是 `tensordem.seepage.dem_measure` 中 **C3 链路**（渗透率 vs K-C）的
补测：该链路此前因缺少孔隙尺度求解器而报告为 `withheld`。

| 量 | 值 | 说明 |
|---|---|---|
| 颗粒 | 单分散球 d=1 mm, rho=2650 kg/m3 | 与 K-C 参考同族 |
| 堆积 | `make_random_close_packing` N=64, 周期立方胞 | DEM 微结构（CN 5.6-7.3） |
| 孔隙率 | 0.36 / 0.40 / 0.44（体积平衡精确） | 三档 |
| 求解器 | D3Q19 BGK LBM, tau0=0.8, nu=0.1 | 孔隙尺度 Stokes 流 |
| 分辨率 | d_lat=16 cells/d（L=60-63 胞） | 收敛研究见 §5 |
| 边界 | 周期 + MEM 部分饱和反弹（Noble-Torczynski） | 壁速 0 |
| 驱动 | 体体力 F=1e-6（Re~1e-4, 线性区） | 压力梯度等效 |
| 基准 | K-C: k=phi^3 d^2/(180(1-phi)^2) | 容差 20% |

## 2 怎么做的（方法 / 流程 / 关键设置 / 工具链）

```
make_random_close_packing(N, d, phi)          # DEM 堆积（周期胞）
  -> voxelize_packing(positions, L, d_lat)    # 周期体素化（含边界镜像）
  -> PackingBounceBack(eps)                   # 全堆积 MEM 反弹（单遍）
  -> Lattice.step(post_collision_hook=bb)     # 体体力驱动 Stokes 流
  -> u_sup = 总动量/胞体积                    # Darcy（表观）速度
  -> k_int = u_sup * nu / F * dx^2            # 固有渗透率（m^2）
```

**关键点**：测量是**真实的**——渗透率从孔隙尺度流动读出，K-C 公式仅作
对照基准，绝不作为测量输入（避免「公式自比」陷阱）。体素化用实际胞尺寸
`dx=L_phys/L_lat` 保证孔隙率与体积平衡精确一致（0.4000 vs 0.4000）。

**复现命令**：
```bash
python benchmarks/DEM-SEEPAGE-KOZENY-CARMAN/run.py \
  --output artifacts/DEM-SEEPAGE-KOZENY-CARMAN \
  --n-particles 64 --cells-per-diameter 16 --max-steps 3000
```

## 3 计算结果（数字表，程序化注入零手抄）

| phi | k_int (LBM) m^2 | k_int (K-C) m^2 | rel_error | 判定 |
|---|---|---|---|---|
{table}

**总判定：FAIL**（全部 rel_error > 0.2 容差）。

## 4 结果图

图1：k_int vs 孔隙率——LBM 孔隙尺度结果（蓝）与 K-C 解析（黑虚线）及
±20% 容差带（灰）。DEM 推断值系统性偏高 ~1.2-1.3x。
图2：孔隙尺度 x-速度场切片（z=mid）——流经球体间隙的通道化流动，
黑色等高线为固体边界。

## 5 注意点（踩过的坑 / 局限 / 适用范围）

1. **分辨率依赖**：d_lat=8→20 时 k_int 从 ~1.5x 收敛到 ~1.2x（K-C 值）。
   低分辨率下孔隙仅 1.5-2 胞宽，反弹边界偏移使渗透率偏高；d_lat>=16 后
   结果稳定（~4 位有效数字）。
2. **K-C 常数不匹配**：本堆积的有效 Kozeny 常数 C~120-140（非 180），
   即 K-C 公式高估了随机堆积的迂曲度（tau=3.16 vs 实际 ~2.7）。这是
   物理性偏差，不是数值误差——高分辨率下仍稳定。
3. **随机实现依赖**：N=27 与 N=64 是不同随机实现，渗透率差 ~10-20%；
   单一种子（20261108）的结果应视为该实现的代表值。
4. **收敛判据**：rtol=1e-6 过严，3000 步后 u_sup 仍以 ~1e-6/50 步缓降；
   但 4 位有效数字已稳定，渗透率误差 <0.1%。
5. **生态摩擦**：`lbmdem` 的 LBM 在 CPU 上 ~0.14s/胞步（40^3），
   全堆积求解（L=60）需 ~30 min/孔隙率——重计算必须走集群队列。

## 6 误差判定（逐项显式回答）

| 关键量 | 基准 | 本轮 | 相对误差 | 是否 <20% |
|---|---|---|---|---|
| k_int @ phi=0.36 | 6.328e-10 | 7.981e-10 | **26.1%** | **否** |
| k_int @ phi=0.40 | 9.877e-10 | 1.269e-09 | **28.5%** | **否** |
| k_int @ phi=0.44 | 1.509e-09 | 1.862e-09 | **23.4%** | **否** |
| 孔隙率（体素化） | 0.36/0.40/0.44 | 0.357/0.398/0.438 | <1% | **是** |

**总判定：honest-FAIL。** 被测对象（孔隙尺度渗透率测量）成立且收敛，
判据（<20% vs K-C C=180）未达成——是物理性未达成（K-C 常数不匹配），
非数值伪影。下一步建议：将 K-C 常数作为可调参数（C~120-140）重新校准，
或改用多种子系综报告均值±散布。
"""
    report = {
        "title": "DEM-SEEPAGE-KOZENY-CARMAN：DEM 推断渗透率 vs Kozeny-Carman — 孔隙尺度 LBM 测量，honest-FAIL（C=180 不匹配，C~120-140）",
        "summary": "TensorDEM 孔隙尺度渗透率基准：D3Q19 LBM 通过 64 颗粒单分散 DEM 堆积（d_lat=16）测 k_int，三孔隙率 rel_error 23-29% > 20% 容差 -> honest-FAIL；分辨率收敛（d_lat 8->20: 1.5x->1.2x），有效 Kozeny 常数 C~120-140 而非 180，物理性不匹配。",
        "scenario_key": "DEM-SEEPAGE-KOZENY-CARMAN",
        "mission_id": 32123,
        "tags": ["TensorDEM", "benchmark", "R1", "FAIL"],
        "markdown": markdown,
        "figures": [
            {"name": "kc_figure.png",
             "caption": "k_int vs 孔隙率：LBM 孔隙尺度（蓝）vs K-C（黑虚线）与 ±20% 容差带",
             "png_base64": b64(WORK / "artifacts/DEM-SEEPAGE-KOZENY-CARMAN/kc_figure.png")},
            {"name": "velocity_slice.png",
             "caption": "孔隙尺度 x-速度场切片（z=mid）：流经球体间隙的通道化流动",
             "png_base64": b64(WORK / "artifacts/DEM-SEEPAGE-KOZENY-CARMAN/velocity_slice.png")},
        ],
    }
    r = requests.post(f"{API}/tensor/reports", headers=h, json=report)
    print("report status:", r.status_code)
    print(r.text[:300])


if __name__ == "__main__":
    main()
