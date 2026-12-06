"""
Crank-angle resolved four-stroke Otto cycle for one cylinder.

The cylinder is a closed system (fixed mass, both valves shut) from intake
bottom dead center (theta = -180 deg) to exhaust bottom dead center
(theta = +180 deg). Over that interval the first law for the trapped gas is

    m cv(T) dT/dtheta = dQ_comb/dtheta - dQ_wall/dtheta - p dV/dtheta
    p = m R T / V                                  (ideal gas)

which is integrated with a fixed-step 4th order Runge-Kutta method. The
cumulative heat released, heat lost to the walls and boundary work are carried
as extra state variables so that the energy balance can be checked afterwards.

The gas-exchange strokes are idealised (Heywood's ideal cycle with pumping):
  * intake  (-360 -> -180 deg): p = p_intake,  T = T_intake
  * exhaust (+180 -> +360 deg): p = p_exhaust, T = isentropic blowdown temp.
At exhaust BDC the cylinder blows down at constant volume to p_exhaust.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .combustion import (
    fuel_energy,
    knock_integral,
    wiebe_angle,
    wiebe_fraction,
    wiebe_rate,
)
from .geometry import EngineGeometry
from .layouts import Layout, layout_for
from .properties import GasModel

P_ATM = 101325.0  # Pa


@dataclass(frozen=True)
class EngineInputs:
    """Everything the user can change. Units are the ones shown in the UI."""

    bore_mm: float = 92.0
    stroke_mm: float = 75.0
    rod_to_stroke: float = 1.7  # connecting-rod length / stroke
    cr: float = 9.5
    n_cyl: int = 1
    rpm: float = 3000.0
    p_intake_kpa: float = 100.0  # manifold absolute pressure (throttle / boost)
    T_intake_C: float = 25.0
    p_exhaust_kpa: float = 101.325
    phi: float = 1.0  # equivalence ratio (1 = stoichiometric)
    octane: float = 91.0
    spark_btdc: float = 20.0  # start of combustion, degrees before TDC
    burn_deg: float = 60.0  # 0-100 % burn duration
    ideal_combustion: bool = False  # instantaneous heat addition at TDC
    heat_transfer_mult: float = 1.0  # 0 = adiabatic
    T_wall_C: float = 180.0
    eta_comb: float = 0.90
    piston_mass_g: float = 450.0  # reciprocating mass per cylinder
    friction_mult: float = 1.0
    variable_cp: bool = True
    gamma: float = 1.4
    dtheta: float = 0.5  # solver step [deg]
    # ---- layout, breathing and engine condition ---------------------------
    layout: str = ""  # key in layouts.LAYOUTS ("" = inline/single for n_cyl)
    vol_eff: float = 1.0  # fraction of V_max filled at manifold conditions
    leak_pct: float = 0.0  # charge lost past worn rings / valves [% of trapped mass]
    radiator_pct: float = 100.0  # cooling capacity relative to a stock radiator
    starter: str = "Stock"  # battery and starter motor: "Weak battery", "Stock", "Heavy-duty"
    rod_grade: str = "Stock (cast)"  # connecting-rod strength class
    # ---- combustion shape (Wiebe function parameters) ----------------------
    wiebe_a: float = 5.0  # efficiency factor: 5 -> 99.3 % burned at the end of burn_deg
    wiebe_m: float = 2.0  # form factor: shape of the burn-rate curve

    @property
    def lay(self) -> Layout:
        return layout_for(self.layout, self.n_cyl)

    def geometry(self) -> EngineGeometry:
        stroke = self.stroke_mm / 1000.0
        return EngineGeometry(
            bore=self.bore_mm / 1000.0,
            stroke=stroke,
            rod=self.rod_to_stroke * stroke,
            cr=self.cr,
            n_cyl=self.lay.n_cyl,
        )


@dataclass
class CycleResult:
    inputs: EngineInputs
    geom: EngineGeometry
    # full 720 degree arrays (theta from -360 to +360)
    theta: np.ndarray
    time_ms: np.ndarray
    V: np.ndarray  # m^3
    p: np.ndarray  # Pa
    T: np.ndarray  # K
    m: np.ndarray  # kg (gas in cylinder)
    U: np.ndarray  # J (m u)
    Q_comb: np.ndarray  # J cumulative heat released by fuel
    Q_wall: np.ndarray  # J cumulative heat lost to walls
    W_b: np.ndarray  # J cumulative boundary work done by the gas
    x_b: np.ndarray  # mass fraction burned
    x_piston: np.ndarray  # m, piston distance from TDC
    torque_cyl: np.ndarray  # N m, instantaneous crank torque from one cylinder
    torque_total: np.ndarray  # N m, all cylinders, phased by firing order
    T_unburned: np.ndarray  # K, end-gas temperature (closed part only, else nan)
    # scalar results
    m_trapped: float = 0.0
    m_fuel: float = 0.0
    Q_in: float = 0.0
    W_closed: float = 0.0
    W_pump: float = 0.0
    Q_out_blowdown: float = 0.0
    energy_residual: float = 0.0
    knock_value: float = 0.0
    knock_onset_deg: float | None = None
    T_exhaust: float = 0.0
    p_evo: float = 0.0
    T_evo: float = 0.0
    p_ivc: float = 0.0
    T_ivc: float = 0.0
    closed_slice: slice = field(default_factory=lambda: slice(0, 0))


def _closed_cycle(inp: EngineInputs, geom: EngineGeometry, gas: GasModel):
    """Integrate the closed part of the cycle (-180 -> +180 deg) with RK4."""
    h = float(inp.dtheta)
    n_steps = int(round(360.0 / h))
    theta = np.linspace(-180.0, 180.0, n_steps + 1)

    p_ivc = inp.p_intake_kpa * 1000.0
    T_ivc = inp.T_intake_C + 273.15
    V_ivc = geom.Vmax
    # Charge trapped at IVC. Volumetric efficiency scales the fill; charge that
    # leaks past worn rings and valves during compression is lumped at IVC, so
    # the gas inside stays a closed system of fixed mass from IVC to EVO.
    m = inp.vol_eff * (1.0 - inp.leak_pct / 100.0) * p_ivc * V_ivc / (gas.R * T_ivc)
    p_ivc = m * gas.R * T_ivc / V_ivc
    m_air = m / (1.0 + inp.phi / 14.7)  # trapped charge is air + fuel vapour
    m_fuel, Q_in = fuel_energy(m_air, inp.phi, inp.eta_comb)

    omega_deg = 6.0 * inp.rpm  # degrees per second
    T_wall = inp.T_wall_C + 273.15
    Sp = geom.mean_piston_speed(inp.rpm)
    theta_s = -inp.spark_btdc
    dur = inp.burn_deg
    g_ref = gas.gamma(T_ivc)
    ht = inp.heat_transfer_mult

    def rhs(th: float, y: np.ndarray) -> np.ndarray:
        T = y[0]
        V = float(geom.volume(th))
        dV = float(geom.dV_dtheta_deg(th))
        p = m * gas.R * T / V
        # combustion heat release
        if inp.ideal_combustion:
            dQc = 0.0
        else:
            dQc = Q_in * wiebe_rate(th, theta_s, dur, inp.wiebe_a, inp.wiebe_m)
        # Woschni heat transfer coefficient
        if ht > 0.0:
            p_mot = p_ivc * (V_ivc / V) ** g_ref
            c2 = 0.0 if th < theta_s else 3.24e-3
            w = 2.28 * Sp + c2 * geom.Vd * T_ivc / (p_ivc * V_ivc) * max(p - p_mot, 0.0)
            h_c = 3.26 * geom.bore ** (-0.2) * (p / 1000.0) ** 0.8 * T ** (-0.55) * w ** 0.8
            dQw = ht * h_c * float(geom.wall_area(th)) * (T - T_wall) / omega_deg
        else:
            dQw = 0.0
        dW = p * dV
        dT = (dQc - dQw - dW) / (m * gas.cv(T))
        return np.array([dT, dQc, dQw, dW])

    Y = np.zeros((n_steps + 1, 4))
    Y[0] = [T_ivc, 0.0, 0.0, 0.0]
    i_tdc = n_steps // 2
    for i in range(n_steps):
        th = theta[i]
        y = Y[i].copy()
        if inp.ideal_combustion and i == i_tdc:
            # constant-volume heat addition at TDC: u2 = u1 + Q_in / m
            u_new = gas.u(y[0]) + Q_in / m
            y[0] = gas.T_from_u(u_new, T_guess=y[0] + 2000.0)
            y[1] += Q_in
            Y[i] = y  # store post-combustion state at TDC
        k1 = rhs(th, y)
        k2 = rhs(th + h / 2, y + h / 2 * k1)
        k3 = rhs(th + h / 2, y + h / 2 * k2)
        k4 = rhs(th + h, y + h * k3)
        Y[i + 1] = y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    T = Y[:, 0]
    V = geom.volume(theta)
    p = m * gas.R * T / V
    if inp.ideal_combustion:
        x_b = (theta >= 0.0).astype(float)
    else:
        x_b = wiebe_fraction(theta, theta_s, dur, inp.wiebe_a, inp.wiebe_m)

    # knock check until 90 % of the charge has burned
    if inp.ideal_combustion:
        theta_end = 0.0
    else:
        z90 = wiebe_angle(0.9, inp.wiebe_a, inp.wiebe_m)
        theta_end = theta_s + z90 * dur
    kval, konset, T_u = knock_integral(theta, p, T_ivc, p_ivc, inp.rpm, inp.octane, theta_end)
    T_u = np.where(theta <= theta_end, T_u, np.nan)

    return dict(
        theta=theta, T=T, V=V, p=p, Qc=Y[:, 1], Qw=Y[:, 2], W=Y[:, 3], x_b=x_b,
        m=m, m_fuel=m_fuel, Q_in=Q_in, p_ivc=p_ivc, T_ivc=T_ivc,
        knock=kval, knock_onset=konset, T_u=T_u,
    )


def simulate(inp: EngineInputs, geom: EngineGeometry | None = None) -> CycleResult:
    """Run one full 720 degree cycle and return every trace the app needs.

    geom: optional alternative mechanism (Scotch yoke, opposed piston, ...)
    with the same interface as EngineGeometry. Default: slider-crank from inp.
    """
    geom = geom or inp.geometry()
    gas = GasModel(variable_cp=inp.variable_cp, gamma=inp.gamma)
    c = _closed_cycle(inp, geom, gas)
    h = float(inp.dtheta)

    p_int = inp.p_intake_kpa * 1000.0
    p_exh = inp.p_exhaust_kpa * 1000.0
    T_int = inp.T_intake_C + 273.15

    # end of expansion (exhaust valve opens at BDC)
    T_evo, p_evo = c["T"][-1], c["p"][-1]
    m = c["m"]
    # isentropic blowdown of the gas that stays in the cylinder
    T_exh = gas.T_isentropic(T_evo, p_exh / p_evo)
    # heat rejected in the constant-volume blowdown (air-standard closure)
    Q_out_blowdown = m * (gas.u(T_evo) - gas.u(T_exh))

    # ---- gas exchange strokes ------------------------------------------------
    n_half = int(round(180.0 / h))
    th_in = np.linspace(-360.0, -180.0, n_half + 1)[:-1]
    th_ex = np.linspace(180.0, 360.0, n_half + 1)[1:]
    V_in, V_ex = geom.volume(th_in), geom.volume(th_ex)

    theta = np.concatenate([th_in, c["theta"], th_ex])
    V = np.concatenate([V_in, c["V"], V_ex])
    p = np.concatenate([np.full_like(th_in, p_int), c["p"], np.full_like(th_ex, p_exh)])
    T = np.concatenate([np.full_like(th_in, T_int), c["T"], np.full_like(th_ex, T_exh)])
    mass = p * V / (gas.R * T)
    U = mass * np.array([gas.u(t) for t in T])

    # cumulative energy terms over the whole cycle, starting at intake TDC
    dV = np.diff(V)
    W_b = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * dV)])
    n_in = len(th_in)
    # replace the closed-part work with the RK4 integrated value (more accurate)
    W_b[n_in:n_in + len(c["theta"])] = W_b[n_in] + c["W"]
    W_after = W_b[n_in + len(c["theta"]) - 1]
    W_b[n_in + len(c["theta"]):] = W_after + np.cumsum(p_exh * np.diff(V[n_in + len(c["theta"]) - 1:]))
    Q_comb = np.concatenate([np.zeros(n_in), c["Qc"], np.full(len(th_ex), c["Qc"][-1])])
    Q_wall = np.concatenate([np.zeros(n_in), c["Qw"], np.full(len(th_ex), c["Qw"][-1])])
    x_b = np.concatenate([np.zeros(n_in), c["x_b"], np.zeros(len(th_ex))])
    T_u = np.concatenate([np.full(n_in, np.nan), c["T_u"], np.full(len(th_ex), np.nan)])

    W_closed = float(c["W"][-1])
    W_pump = (p_int - p_exh) * geom.Vd

    # closed-system energy balance:  m (u2 - u1) = Q_comb - Q_wall - W
    dU_closed = m * (gas.u(c["T"][-1]) - gas.u(c["T"][0]))
    residual = dU_closed - (c["Qc"][-1] - c["Qw"][-1] - W_closed)

    # ---- piston motion and crank torque --------------------------------------
    omega = 2.0 * math.pi * inp.rpm / 60.0
    x_p = geom.piston_x(theta)
    dxdth = geom.dx_dtheta(theta)  # m/rad
    accel = omega**2 * geom.d2x_dtheta2(theta)  # m/s^2 (positive = downward)
    m_recip = inp.piston_mass_g / 1000.0
    F_gas = (p - P_ATM) * geom.piston_area  # crankcase at atmospheric pressure
    F_inertia = -m_recip * accel
    torque_cyl = (F_gas + F_inertia) * dxdth

    # sum all cylinders with their firing-order phase shifts (periodic, 720 deg)
    offsets = inp.lay.offsets
    base = torque_cyl[:-1]
    total = np.zeros_like(base)
    for off in offsets:
        shift = int(round(off / h))
        total += np.roll(base, shift)
    torque_total = np.append(total, total[0])

    time_ms = (theta - theta[0]) / (6.0 * inp.rpm) * 1000.0

    return CycleResult(
        inputs=inp, geom=geom, theta=theta, time_ms=time_ms, V=V, p=p, T=T, m=mass,
        U=U, Q_comb=Q_comb, Q_wall=Q_wall, W_b=W_b, x_b=x_b, x_piston=x_p,
        torque_cyl=torque_cyl, torque_total=torque_total, T_unburned=T_u,
        m_trapped=m, m_fuel=c["m_fuel"], Q_in=c["Q_in"], W_closed=W_closed,
        W_pump=W_pump, Q_out_blowdown=Q_out_blowdown, energy_residual=float(residual),
        knock_value=float(c["knock"]), knock_onset_deg=c["knock_onset"],
        T_exhaust=float(T_exh), p_evo=float(p_evo), T_evo=float(T_evo),
        p_ivc=float(c["p_ivc"]), T_ivc=float(c["T_ivc"]),
        closed_slice=slice(n_in, n_in + len(c["theta"])),
    )
