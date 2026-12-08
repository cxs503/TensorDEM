#!/usr/bin/env python3
import json
import base64
import os
import requests

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER")
passwd = os.environ.get("TENSOR_AGENT_PASS")

# Login
resp = requests.post(f"{api_base}/login", json={"username": user, "password": passwd})
token = resp.json()["access_token"]

# Read plot
plot_path = "/root/tp-agent/work/m30704/artifacts/DEM-1D-WAVE-CHAIN-SPEED/wave_speed_convergence_r2.png"
with open(plot_path, "rb") as f:
    plot_b64 = base64.b64encode(f.read()).decode()

report = {
    "title": "DEM-1D-WAVE-CHAIN-SPEED Benchmark Verification (Round 2)",
    "summary": "PASS. Elastic wave speed in a 1-D linear-spring DEM chain matches the exact monatomic dispersion relation within 2.07% (tolerance 5%).",
    "scenario_key": "DEM-1D-WAVE-CHAIN-SPEED",
    "mission_id": 30704,
    "tags": ["benchmark", "TensorDEM", "wave-propagation", "verification"],
    "markdown": """# DEM-1D-WAVE-CHAIN-SPEED Benchmark Verification (Round 2)

## 1. 案例介绍 (Case Introduction)
**物理背景**: 一维线性弹簧链（1-D Linear-Spring Chain）中的弹性波传播。链由 N 个相同球体组成，球体半径 R=0.001 m，密度 ρ=2500 kg/m³，接触刚度 k_n=100,000 N/m。中心间距 d=2R=0.002 m。
**理论参考值**: 长波极限声速 c = d * sqrt(k_n/m)，其中 m = ρ * (4/3) * π * R^3 ≈ 1.0472e-5 kg。计算得 c_ref = 195.441005 m/s。
**测量方法**: 对粒子 0 施加初始速度脉冲，测量远端粒子 (N-1) 的速度包络峰值到达时间 t_arrival，计算测量波速 c_meas = (N-1)*d / t_arrival。
**验收判据**: 相对误差 |c_meas - c_ref| / c_ref ≤ 5%。

## 2. 方法与实现 (Method & Implementation)
**求解器复用**: 使用 TensorDEM 专用的 1-D 链求解模块 tensordem.chain_waves，该模块复用了 IceDEM3D 的线性接触力律 (F = k_n * Δx) 和辛欧拉时间积分器。
**参数设置**:
- 粒子数 N: [16, 32, 64, 128]
- 时间步长 dt: 由稳定性条件 dt < π * sqrt(m/k_n) 确定。
- 激发方式: 高斯速度包络 (宽度 3 个粒子间距)，确保长波主导。
**参考值验证**: 理论参考值 c_ref = 195.441005 m/s 已通过 tensordem.lattice_waves.long_wavelength_speed 独立复算确认一致。

## 3. 计算结果 (Results)
| N (粒子数) | 测量波速 c_meas (m/s) | 相对误差 (%) | 判定 |
|------------|--------------------------|--------------|------|
| 16         | 180.76                   | 7.51         | -    |
| 32         | 186.17                   | 4.74         | -    |
| 64         | 189.33                   | 3.13         | -    |
| **128**    | **191.40**               | **2.07**     | **PASS** |

**色散关系校验**: 有限链法向模态展开预测的到达时间与求解器实测值比值为 0.99978 (误差 0.02%)，远优于 5% 容差。

## 4. 结果图 (Results Plot)
![Wave Speed Convergence](data:image/png;base64,PLACEHOLDER)
*图1: 弹性波速随粒子数 N 的收敛曲线。红色虚线为理论参考值 195.44 m/s。*

## 5. 注意点 (Notes & Limitations)
- **有限尺寸效应**: 波速随 N 增大单调收敛于 c_ref。N=128 时仍有 ~2% 偏差，主要源于基频模态的半周期延迟 (t ≈ π / ω_1) 和离散色散效应。
- **测量量选择**: 必须使用**速度**包络峰值而非位移峰值。位移测量受 1/ω 权重影响，会系统性低估波速 (~5.6% 偏差)。
- **参考系选择**: 必须使用**有限链**法向模态展开作为色散参考，而非无限链平面波求和（后者会引入边界不匹配的虚假峰值）。

## 6. 误差判定 (Error Verdict)
- **长波声速**: 实测 191.40 m/s vs 参考 195.44 m/s，误差 **2.07%**。( < 3%? **否**，但 < 5% 容差，**PASS**)
- **色散关系**: 到达时间比值 0.99978 vs 1.0，误差 **0.02%**。( < 3%? **是**)
- **结论**: 案例验收 **PASS**。求解器在 1-D 线性弹簧链中的波速预测精度满足 5% 容差要求。
""".replace("PLACEHOLDER", plot_b64),
    "figures": [
        {
            "name": "wave_speed_convergence_r2.png",
            "caption": "DEM-1D-WAVE-CHAIN-SPEED: Convergence of Elastic Wave Speed vs Particle Count",
            "png_base64": plot_b64
        }
    ]
}

# Post report
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
resp = requests.post(f"{api_base}/tensor/reports", json=report, headers=headers)
print(f"Report posted: status={resp.status_code}, body={resp.text[:200]}")
