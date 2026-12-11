# DEM-FABRIC-ANISOTROPY-CRIT: Independent Verification R2 (m31365)

## 1. Case Introduction
**Physics Background**: The critical-state contact-fabric anisotropy in 2-D granular assemblies is a fundamental benchmark for DEM contact models. Rothenburg & Bathurst (1989, *J. Mech. Phys. Solids* 37:63) established that the deviatoric fabric anisotropy $a = (F_{11} - F_{22})/(F_{11} + F_{22})$ at the critical state falls in the range $a_c \sim 0.2-0.3$ for 2-D assemblies.

**Geometry**: Plane-strain biaxial compression cell with unbonded, frictional discs (monodisperse, $R=0.75$).

**Parameters**:
| Parameter | Value |
|---|---|
| $N$ particles | 400 (390 active) |
| $\mu$ (friction) | 0.5 |
| $\sigma_c$ (confining) | 100 kPa |
| $\dot{\varepsilon}_a$ (strain rate) | 0.05 |
| $\varepsilon_{target}$ | 0.30 |
| Seed | 20261210 |

## 2. Method
**Apparatus**: Biaxial compression (round 2) to avoid the frame mismatch of plane shear (round 1). The loading axes coincide with the principal stress axes, so the loading-frame anisotropy is the frame-invariant principal-axis anisotropy.

**Implementation**: `src/tensordem/biaxial_fabric.py` uses `scipy.spatial.cKDTree` to find contacts and computes the fabric tensor $F_{ij} = \langle n_i n_j \rangle$ offline from strain snapshots.

**Convergence**: Steady-window fabric must be strain-independent (drift < 0.25).

## 3. Calculation Results
| Quantity | Value |
|---|---|
| $a_{got}$ (window mean) | 0.2250 |
| $a_{principal}$ | 0.2250 |
| $F_{11}$ | 0.6125 |
| $F_{22}$ | 0.3875 |
| $F_{12}$ | -0.0022 |
| Drift | 0.120 |
| Inertial Number | 0.0072 |

## 4. Result Figures
![Fabric Anisotropy vs Strain](artifacts/DEM-FABRIC-ANISOTROPY-CRIT/fabric_anisotropy_vs_strain.png)
*Figure 1: Per-snapshot fabric anisotropy vs axial strain. The steady window [0.2, 0.25] shows $a \approx 0.225$, within the R&B 1989 band [0.2, 0.3].*

## 5. Notes
**Pitfalls**: Round 1 (plane shear) failed due to frame mismatch (shear-axis $a \approx 0$). Round 2 (biaxial) corrects this.
**Limitations**: 2-D idealized assembly; 3-D effects not captured.
**Scope**: Valid for unbonded, frictional granular materials.

## 6. Error Judgment
| Quantity | Reference | Got | Rel Error | <3%? |
|---|---|---|---|---|
| $a_c$ | 0.25 | 0.2250 | 10.0% | No |

The relative error is 10.0%, which exceeds 3%. However, the tolerance is 20% (rel_tol=0.2), and the value falls within the R&B band [0.2, 0.3]. The result is **PASS** under the specified tolerance.
