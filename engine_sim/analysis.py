"""
Engine performance, operating-limit warnings, and validation checks.

Mean effective pressures (per cylinder, J / m^3 = Pa):
    IMEP_gross = W_closed / Vd          (compression + expansion only)
    IMEP_net   = (W_closed + W_pump) / Vd
    FMEP       = friction_mult * f_layout * (0.97 + 0.15 N' + 0.05 N'^2) bar,  N' = rpm/1000
                 (Heywood, 1988, Eq. 13.13 fit for spark-ignition engines; f_layout
                 removes part of the main-bearing share for V and flat engines,
                 which have fewer main bearings, see layouts.py)
    BMEP       = IMEP_net - FMEP
Power for a four-stroke engine (one power stroke every two revolutions):
    P = MEP * Vd_total * N / 120          [W, with N in rpm]
    torque = P / omega
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace

import numpy as np

from . import health
from .cycle import CycleResult, EngineInputs, simulate
from .properties import GasModel


def fmep_pa(rpm: float, friction_mult: float) -> float:
    n = rpm / 1000.0
    return friction_mult * (0.97 + 0.15 * n + 0.05 * n**2) * 1e5


def otto_efficiency(cr: float, gamma: float) -> float:
    """Ideal air-standard Otto efficiency 1 - 1/r^(gamma-1)."""
    return 1.0 - cr ** (1.0 - gamma)


def performance(res: CycleResult) -> dict:
    """Scalar results that the dashboard, missions and comparisons use."""
    inp, g = res.inputs, res.geom
    rpm = inp.rpm
    omega = 2.0 * math.pi * rpm / 60.0
    W_net = res.W_closed + res.W_pump
    imep_g = res.W_closed / g.Vd
    imep_n = W_net / g.Vd
    fmep = fmep_pa(rpm, inp.friction_mult) * inp.lay.friction_factor
    bmep = imep_n - fmep
    P_ind = imep_n * g.Vd_total * rpm / 120.0
    P_fric = fmep * g.Vd_total * rpm / 120.0
    P_brake = bmep * g.Vd_total * rpm / 120.0
    torque_b = P_brake / omega
    torque_i = P_ind / omega
    Q_in_total = res.Q_in * g.n_cyl
    fuel_rate = res.m_fuel * g.n_cyl * rpm / 120.0  # kg/s
    eta_i = W_net / res.Q_in if res.Q_in > 0 else 0.0
    eta_b = P_brake / (fuel_rate * 44.0e6) if fuel_rate > 0 else 0.0
    gas = GasModel(inp.variable_cp, inp.gamma)
    gamma_ref = gas.gamma(res.T_ivc) if inp.variable_cp else inp.gamma
    eta_otto = otto_efficiency(inp.cr, gamma_ref)
    i_pmax = int(np.argmax(res.p))
    accel = (2 * math.pi * rpm / 60) ** 2 * g.d2x_dtheta2(np.array([0.0]))[0]
    bsfc = fuel_rate * 3.6e9 / P_brake if P_brake > 0 else float("nan")  # g/kWh

    perf = dict(
        rpm=rpm,
        n_cyl=g.n_cyl,
        bore_mm=inp.bore_mm,
        stroke_mm=inp.stroke_mm,
        cr=inp.cr,
        displacement_cc=g.Vd * 1e6,
        displacement_total_L=g.Vd_total * 1e3,
        V_max_cc=g.Vmax * 1e6,
        V_min_cc=g.Vc * 1e6,
        mean_piston_speed=g.mean_piston_speed(rpm),
        peak_piston_accel=accel,
        p_max_bar=float(res.p[i_pmax] / 1e5),
        theta_pmax=float(res.theta[i_pmax]),
        T_max_K=float(np.max(res.T)),
        T_exhaust_K=res.T_exhaust,
        m_trapped_mg=res.m_trapped * 1e6,
        m_fuel_mg=res.m_fuel * 1e6,
        Q_in_J=res.Q_in,
        Q_wall_J=float(res.Q_wall[-1]),
        Q_out_J=res.Q_out_blowdown,
        W_closed_J=res.W_closed,
        W_pump_J=res.W_pump,
        W_net_J=W_net,
        imep_gross_bar=imep_g / 1e5,
        imep_bar=imep_n / 1e5,
        fmep_bar=fmep / 1e5,
        bmep_bar=bmep / 1e5,
        indicated_power_kW=P_ind / 1e3,
        friction_power_kW=P_fric / 1e3,
        brake_power_kW=P_brake / 1e3,
        brake_power_hp=P_brake / 745.7,
        brake_torque_Nm=torque_b,
        indicated_torque_Nm=torque_i,
        heat_input_kW=Q_in_total * rpm / 120.0 / 1e3,
        eta_indicated=eta_i,
        eta_brake=eta_b,
        eta_otto=eta_otto,
        bsfc_g_kWh=bsfc,
        knock=res.knock_onset_deg is not None,
        knock_value=res.knock_value,
        knock_onset_deg=res.knock_onset_deg,
        energy_residual_J=res.energy_residual,
        energy_residual_pct=100.0 * abs(res.energy_residual) / max(res.Q_in, 1e-9),
        p_intake_kpa=inp.p_intake_kpa,
        phi=inp.phi,
        octane=inp.octane,
        afr=14.7 / inp.phi,
        rod_ratio=g.rod_ratio,
        piston_mass_g=inp.piston_mass_g,
    )
    perf.update(health.metrics(res, perf))
    diag = health.diagnose(perf, inp)
    perf["engine_state"] = diag["state"]
    perf["engine_running"] = diag["state"] == "running"
    perf["n_faults_danger"] = sum(1 for f in diag["faults"] if f["level"] == "danger")
    perf["n_faults"] = len(diag["faults"])
    # "realistic" = none of the model's idealisation knobs pushed past what real
    # hardware can do (used by the challenges so they can't be won with an
    # adiabatic, frictionless, featherweight engine)
    perf["min_piston_g"] = min_piston_mass_g(inp.bore_mm)
    perf["realistic"] = bool(
        not inp.ideal_combustion and inp.variable_cp and inp.heat_transfer_mult >= 0.8
        and inp.friction_mult >= 0.8 and inp.eta_comb <= 0.95 and inp.burn_deg >= 35.0
        and inp.T_wall_C <= 250.0 and inp.piston_mass_g >= perf["min_piston_g"] - 1e-6
    )
    return perf


def min_piston_mass_g(bore_mm: float) -> float:
    """Lightest realistic reciprocating mass (forged piston, pin, rings, small end)
    for a given bore. Mass scales with bore cubed: a stock 86 mm piston assembly is
    about 450 g, a light forged one about 300 g."""
    return round(4.7e-4 * bore_mm**3, -1)


def warnings_for(perf: dict, inp: EngineInputs) -> list[tuple[str, str]]:
    """Engineering notes that are not faults (faults and warning lights come from
    health.diagnose). Returns (level, message) with level in {'warning', 'info'}."""
    w: list[tuple[str, str]] = []
    if not perf["knock"] and perf["knock_value"] > 0.7:
        w.append(("warning", f"Close to the knock limit (knock integral {perf['knock_value']:.2f}, knocks at 1.0)."))
    if 90 < perf["p_max_bar"] <= 120:
        w.append(("warning", f"High peak pressure ({perf['p_max_bar']:.0f} bar). Head gaskets and pistons are "
                             "usually designed for about 120 bar."))
    if not inp.ideal_combustion and perf["engine_state"] == "running":
        if perf["theta_pmax"] < 4:
            w.append(("info", f"Peak pressure at {perf['theta_pmax']:+.0f}° (before ~5° ATDC): spark is over-advanced, the gas is fighting the piston on the way up."))
        elif perf["theta_pmax"] > 25:
            w.append(("info", f"Peak pressure at {perf['theta_pmax']:+.0f}° ATDC: spark is retarded, energy is wasted in hot exhaust. Best torque is usually ~10–16° ATDC."))
    if perf["rod_ratio"] < 2.8:
        w.append(("info", f"Short connecting rod (l/a = {perf['rod_ratio']:.1f}): high side loads on the piston."))
    if perf["energy_residual_pct"] > 0.5:
        w.append(("warning", f"Energy balance error {perf['energy_residual_pct']:.2f}% of heat input: use a smaller solver step."))
    return w


def rpm_sweep(inp: EngineInputs, rpm_values) -> list[dict]:
    """Torque / power curve: one simulation per engine speed (coarser step)."""
    out = []
    for n in rpm_values:
        r = simulate(replace(inp, rpm=float(n), dtheta=1.0))
        out.append(performance(r))
    return out


def ideal_otto_check(cr: float, gamma: float = 1.4, dtheta: float = 0.5) -> dict:
    """Numerical cycle with every loss removed vs the analytic Otto efficiency."""
    inp = EngineInputs(
        cr=cr, ideal_combustion=True, heat_transfer_mult=0.0, variable_cp=False,
        gamma=gamma, p_intake_kpa=101.325, p_exhaust_kpa=101.325, dtheta=dtheta,
    )
    res = simulate(inp)
    eta_num = res.W_closed / res.Q_in
    eta_exact = otto_efficiency(cr, gamma)
    # analytic state temperatures and pressures
    T1, p1 = res.T_ivc, res.p_ivc
    T2 = T1 * cr ** (gamma - 1)
    p2 = p1 * cr**gamma
    cv = 287.0 / (gamma - 1)
    T3 = T2 + res.Q_in / (res.m_trapped * cv)
    p3 = p2 * T3 / T2
    return dict(
        cr=cr, eta_numeric=eta_num, eta_analytic=eta_exact,
        error_pct=100 * (eta_num - eta_exact) / eta_exact,
        p_max_numeric_bar=float(np.max(res.p)) / 1e5, p_max_analytic_bar=p3 / 1e5,
        T_max_numeric=float(np.max(res.T)), T_max_analytic=T3,
        residual_J=res.energy_residual, Q_in=res.Q_in,
    )


def inputs_dict(inp: EngineInputs) -> dict:
    return asdict(inp)
