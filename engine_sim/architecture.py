"""
Lab 3: alternative piston architectures and mechanical efficiency.

Three mechanisms convert piston force into crank torque:

  slider   Conventional slider-crank. The connecting rod swings through
           beta = asin(a sin(theta) / l), which pushes the piston sideways
           against the liner: F_side = F_axial tan(beta).
  yoke     Scotch yoke. Pure harmonic motion x = a (1 - cos theta), no rod
           angularity and no side thrust, but the crank-pin slider block rubs in
           the yoke slot under the full axial load.
  opposed  Opposed piston. Two pistons share one cylinder and no cylinder
           head; two geared crankshafts. Twice the swept volume per cylinder, so
           to compare at equal displacement it runs with half the cylinders.

Friction is built up from the simulated forces (rather than one correlation),
so the mechanisms can be compared fairly. Per cylinder, per cycle:

  W_skirt  = sum mu_s |F_side| |dx|                piston skirt on liner
  W_ring   = sum mu_r (F_tension + p_gas pi B w_ring) |dx|   rings (gas loads the top ring)
  W_yoke   = sum mu_y |F_axial| |a cos(theta) dtheta|        yoke slider (yoke only)
  W_bear   = FMEP_bearing Vd                          main + rod bearings (hydrodynamic)
  W_valve  = FMEP_valvetrain Vd                       cams and valves (not on a ported opposed-piston engine)
  W_gear   = FMEP_gear Vd                             gear train coupling two crankshafts (opposed only)
  W_acc    = FMEP_acc Vd                              oil pump, water pump, alternator

  FMEP = sum W / Vd,   BMEP = IMEP - FMEP,   eta_m = BMEP / IMEP

Real opposed-piston engines are usually two-strokes with ports in the liner;
here every mechanism runs the same four-stroke Otto cycle so that only the
mechanism changes.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .analysis import performance
from .cycle import EngineInputs, simulate
from .geometry import EngineGeometry, OpposedPistonGeometry, make_geometry

P_ATM = 101325.0
MU_SKIRT = 0.03  # mixed / hydrodynamic skirt friction coefficient
MU_RING = 0.06  # ring pack (boundary lubrication near TDC)
MU_YOKE = 0.04  # slider block in the yoke slot
RING_WIDTH = 1.2e-3  # m, top ring face width loaded by gas pressure
RING_TENSION_N_PER_MM = 0.25  # ring tension per mm of bore (all rings)

MECHANISMS = {
    "slider": "Slider-crank (conventional)",
    "yoke": "Scotch yoke",
    "opposed": "Opposed piston (two cranks)",
}


def bearing_fmep(rpm: float) -> float:
    """Hydrodynamic bearing friction [Pa] (grows linearly with speed)."""
    return (0.25 + 0.08 * rpm / 1000.0) * 1e5


def valvetrain_fmep(rpm: float) -> float:
    return (0.20 + 0.03 * rpm / 1000.0) * 1e5


def accessory_fmep(rpm: float) -> float:
    """Oil pump, water pump and alternator (same for every mechanism)."""
    return (0.35 + 0.05 * rpm / 1000.0) * 1e5


def gear_fmep(rpm: float) -> float:
    return (0.10 + 0.02 * rpm / 1000.0) * 1e5


def friction_components(res, kind: str) -> dict:
    """Friction work per cylinder per cycle [J] from the simulated forces."""
    g: EngineGeometry = res.geom
    inp = res.inputs
    th = res.theta
    p = res.p
    dth = np.radians(np.gradient(th))
    F_axial = (p - P_ATM) * g.piston_area
    n_pistons = 2 if kind == "opposed" else 1
    if kind == "opposed":
        d = g.lead_deg / 2.0
        base = EngineGeometry(g.bore, g.stroke, g.rod, g.cr)
        dx1 = np.abs(base.dx_dtheta(th + d)) * dth
        dx2 = np.abs(base.dx_dtheta(th - d)) * dth
        b1 = np.radians(np.abs(np.degrees(np.arcsin(base.crank_radius * np.sin(np.radians(th + d)) / base.rod))))
        b2 = np.radians(np.abs(np.degrees(np.arcsin(base.crank_radius * np.sin(np.radians(th - d)) / base.rod))))
        W_skirt = float(np.sum(MU_SKIRT * np.abs(F_axial) * (np.tan(b1) * dx1 + np.tan(b2) * dx2)))
        dx_total = dx1 + dx2
    else:
        dx_total = np.abs(g.dx_dtheta(th)) * dth
        if kind == "yoke":
            W_skirt = 0.0
        else:
            beta = np.arcsin(g.crank_radius * np.sin(np.radians(th)) / g.rod)
            W_skirt = float(np.sum(MU_SKIRT * np.abs(F_axial) * np.abs(np.tan(beta)) * dx_total))
    F_ring = n_pistons * RING_TENSION_N_PER_MM * g.bore * 1000.0 + np.maximum(p - P_ATM, 0) * math.pi * g.bore * RING_WIDTH
    # with two pistons the gas load acts on both top rings; tension already doubled
    if kind == "opposed":
        W_ring = float(np.sum(MU_RING * (RING_TENSION_N_PER_MM * g.bore * 1000.0
                                         + np.maximum(p - P_ATM, 0) * math.pi * g.bore * RING_WIDTH) * dx_total))
    else:
        W_ring = float(np.sum(MU_RING * F_ring * dx_total))
    W_yoke = 0.0
    if kind == "yoke":
        W_yoke = float(np.sum(MU_YOKE * np.abs(F_axial) * np.abs(g.crank_radius * np.cos(np.radians(th))) * dth))
    rpm = inp.rpm
    W_bear = bearing_fmep(rpm) * g.Vd * (1.25 if kind == "opposed" else 1.0)  # two crankshafts, more bearings
    W_valve = 0.0 if kind == "opposed" else valvetrain_fmep(rpm) * g.Vd
    W_gear = gear_fmep(rpm) * g.Vd if kind == "opposed" else 0.0
    W_acc = accessory_fmep(rpm) * g.Vd
    parts = dict(skirt=W_skirt, rings=W_ring, yoke=W_yoke, bearings=W_bear, valvetrain=W_valve, gears=W_gear,
                 accessories=W_acc)
    parts["total"] = sum(parts.values())
    return parts


def compare(inp: EngineInputs, total_disp_L: float | None = None) -> list[dict]:
    """Run every mechanism at the same total displacement, bore, stroke and r."""
    out = []
    base_geom = inp.geometry()
    # at least two conventional cylinders, so the opposed-piston engine (two pistons per
    # cylinder) can match the displacement exactly
    total = total_disp_L or base_geom.Vd * max(2, 2 * math.ceil(base_geom.n_cyl / 2)) * 1e3
    for kind, name in MECHANISMS.items():
        case = replace(inp, dtheta=0.5)
        geom = make_geometry(kind, case)
        n_cyl = max(1, round(total / (geom.Vd * 1e3)))
        geom = replace(geom, n_cyl=n_cyl)
        res = simulate(case, geom)
        perf = performance(res)  # uses Heywood FMEP; replaced below by the component model
        fr = friction_components(res, kind)
        imep = (res.W_closed + res.W_pump) / geom.Vd
        fmep = fr["total"] / geom.Vd
        bmep = imep - fmep
        P_ind = imep * geom.Vd * n_cyl * inp.rpm / 120.0
        P_b = bmep * geom.Vd * n_cyl * inp.rpm / 120.0
        fuel = res.m_fuel * n_cyl * inp.rpm / 120.0
        A_tdc = float(geom.wall_area(0.0))
        if isinstance(geom, OpposedPistonGeometry):
            n_pist = 2
        else:
            n_pist = 1
        side = (np.abs(np.tan(np.arcsin(geom.crank_radius * np.sin(np.radians(res.theta)) / geom.rod)))
                * np.abs((res.p - P_ATM) * geom.piston_area)) if kind != "yoke" else np.zeros_like(res.p)
        out.append(dict(
            kind=kind, name=name, n_cyl=n_cyl, n_pistons=n_cyl * n_pist, Vd_cyl_cc=geom.Vd * 1e6,
            total_L=geom.Vd * n_cyl * 1e3, imep_bar=imep / 1e5, fmep_bar=fmep / 1e5, bmep_bar=bmep / 1e5,
            eta_m=bmep / imep if imep > 0 else 0.0, eta_i=(res.W_closed + res.W_pump) / res.Q_in,
            eta_b=P_b / (fuel * 44e6) if fuel > 0 else 0.0, P_ind_kW=P_ind / 1e3, P_b_kW=P_b / 1e3,
            heat_loss_pct=100 * perf["Q_wall_J"] / perf["Q_in_J"], A_over_V_tdc=A_tdc / geom.Vc,
            p_max_bar=perf["p_max_bar"], side_max_N=float(np.max(side)),
            friction={k: v / geom.Vd / 1e5 for k, v in fr.items()}, res=res,
        ))
    return out


def side_thrust(inp: EngineInputs, rod_ratios) -> list[dict]:
    """Peak side thrust and skirt friction vs rod length (slider-crank)."""
    out = []
    for lr in rod_ratios:
        case = replace(inp, rod_to_stroke=float(lr), dtheta=1.0)
        res = simulate(case)
        fr = friction_components(res, "slider")
        g = res.geom
        beta = np.arcsin(g.crank_radius * np.sin(np.radians(res.theta)) / g.rod)
        side = np.abs(np.tan(beta) * (res.p - P_ATM) * g.piston_area)
        out.append(dict(rod_ratio=float(lr), l_over_a=g.rod_ratio, side_max=float(side.max()),
                        skirt_fmep=fr["skirt"] / g.Vd / 1e5))
    return out
