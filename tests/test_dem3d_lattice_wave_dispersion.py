"""Regression test for the DEM-3D-LATTICE-WAVE-DISPERSION benchmark (R2).

The benchmark's G4 gate measures the crest arrival time of a Gaussian
*displacement* packet in the 3-D bonded lattice (2x2 cross-section) and
compares it with the linear-superposition prediction built from the exact
bar dispersion of the same cross-section.

R1 (m31948) failed because the measurement picked the crest at the *second*
station (``station_cells[1]``): with the default 800-step window the wave has
not yet reached ``x = 0.8 m`` (true arrival ~0.0615 s), so the peak pick
landed on the window edge (``~0.0323 s``) and disagreed with the prediction
by 6.6%.  The prediction is evaluated at the *first* station
(``station_cells[0]``, ``x = 0.4 m``), which the window does resolve.

This test pins the fixed behaviour: the crest measured at the first station
must agree with the linear-superposition prediction at the same
packet-to-station offset to within the benchmark tolerance (2%).
"""
from __future__ import annotations

import math

from tensordem.lattice_waves import (
    PulseSpec,
    peak_time,
    predict_packet_arrival,
    pulse_experiment,
)

RADIUS = 0.01
SPACING = 2.0 * RADIUS
DENSITY = 917.0
BOND_STIFFNESS = 1000.0
MASS = DENSITY * (4.0 / 3.0) * math.pi * RADIUS ** 3


def _integrated_displacement(times, velocity):
    """Trapezoidal integral of the station velocity (the *change* in u)."""
    u = [0.0]
    for i in range(1, len(times)):
        dt = times[i] - times[i - 1]
        u.append(u[-1] + 0.5 * (velocity[i] + velocity[i - 1]) * dt)
    return u


def test_first_station_crest_matches_linear_superposition_prediction():
    """G4 gate: crest at the first station vs the same-offset prediction.

    The first station (``station_cells[0] = 120``, ``x = 0.4 m``) is the one
    the 800-step window resolves; the second station (``x = 0.8 m``) is not
    reached in the window and must not be used for the peak pick.
    """
    spec = PulseSpec(nx=201, ny=2, nz=2, packet_cell=100,
                     packet_width_cells=15.0, station_cells=(120, 140),
                     amplitude_m=1e-6)
    res = pulse_experiment(spec, bond_stiffness=BOND_STIFFNESS, radius=RADIUS,
                           density=DENSITY, contact_stiffness=1000.0,
                           contact_damping=0.0, steps=800)

    times = res["times_s"]
    # First-station velocity trace (index 0) -> integrated displacement.
    u_first = _integrated_displacement(times, res["velocity_x_m_per_s"][0])
    t_meas = peak_time(times, u_first)

    # Prediction at the packet-to-first-station offset.
    station_offset = (spec.station_cells[0] - spec.packet_cell) * SPACING
    pred = predict_packet_arrival(
        res["initial_profile"], station_offset_m=station_offset,
        bond_stiffness=BOND_STIFFNESS, mass=MASS, ny=2, nz=2)

    ratio = pred["predicted_arrival_s"] / t_meas
    # Benchmark tolerance is 2%; the R2 result is ~0.55%.
    assert abs(ratio - 1.0) < 0.02, (
        f"first-station crest {t_meas:.6f} s vs prediction "
        f"{pred['predicted_arrival_s']:.6f} s (ratio {ratio:.4f})"
    )
    # Sanity: the crest is inside the window, not on its edge.
    assert t_meas < times[-1] * 0.99


def test_second_station_crest_is_not_resolved_by_the_window():
    """The R1 failure mode: the second-station peak sits on the window edge.

    With 800 steps the second station (``x = 0.8 m``) is not reached (true
    arrival ~0.0615 s at ~13 m/s), so its ``|u|`` maximum is the last sample.
    This documents why the G4 measurement must use the first station.
    """
    spec = PulseSpec(nx=201, ny=2, nz=2, packet_cell=100,
                     packet_width_cells=15.0, station_cells=(120, 140),
                     amplitude_m=1e-6)
    res = pulse_experiment(spec, bond_stiffness=BOND_STIFFNESS, radius=RADIUS,
                           density=DENSITY, contact_stiffness=1000.0,
                           contact_damping=0.0, steps=800)
    times = res["times_s"]
    u_second = _integrated_displacement(times, res["velocity_x_m_per_s"][1])
    idx = max(range(len(u_second)), key=lambda i: abs(float(u_second[i])))
    # The second-station |u| maximum is the last sample (window edge).
    assert idx >= len(times) - 2
