"""
Advanced sub-models layered on the cycle solution.

1. Variable specific heats       cp(T), gamma(T) of air (properties.py)
2. Wiebe finite-rate combustion  x_b = 1 - exp(-a z^(m+1)), z = (theta - theta_s)/dtheta_b
3. Woschni heat transfer         h = 3.26 B^-0.2 p^0.8 T^-0.55 w^0.8   [W/m^2 K, p in kPa]
4. Friction / brake power        FMEP = 0.97 + 0.15 N' + 0.05 N'^2 bar (Heywood), split by term
5. Volumetric efficiency         eta_v = eta_res * eta_heat * eta_flow(Z) * eta_tune
6. Equivalence ratio sweep       phi from lean to rich
7. Emissions trends              NOx (Zeldovich), CO (rich-side equilibrium fit), HC (crevices)
8. Uncertainty / sensitivity     one-at-a-time tornado and Monte Carlo propagation

All numbers here are *trend* models for teaching: they are built on textbook
correlations (Heywood 1988, chapters 5, 11, 12 and 13) and give the right
direction and order of magnitude, not certified emissions values.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .analysis import fmep_pa, performance
from .combustion import AFR_STOICH
from .cycle import CycleResult, EngineInputs, simulate
from .properties import GasModel, R_AIR

R_U = 8.314  # J/mol K


# --------------------------------------------------------------------------- 1. cp(T)
def cp_table(T_values) -> dict:
    var, const = GasModel(True), GasModel(False, 1.4)
    return dict(
        T=np.asarray(T_values, float),
        cp_var=np.array([var.cp(t) for t in T_values]) / 1000.0,
        cp_const=np.array([const.cp(t) for t in T_values]) / 1000.0,
        gamma_var=np.array([var.gamma(t) for t in T_values]),
    )


def cp_effect_vs_cr(inp: EngineInputs, cr_values) -> list[dict]:
    """Indicated efficiency vs r with constant and variable cp (otherwise ideal)."""
    out = []
    for r in cr_values:
        base = replace(inp, cr=float(r), ideal_combustion=True, heat_transfer_mult=0.0,
                       p_exhaust_kpa=inp.p_intake_kpa, dtheta=1.0)
        a = performance(simulate(replace(base, variable_cp=False, gamma=1.4)))
        b = performance(simulate(replace(base, variable_cp=True)))
        out.append(dict(cr=float(r), eta_const=a["eta_indicated"], eta_var=b["eta_indicated"],
                        T_const=a["T_max_K"], T_var=b["T_max_K"],
                        eta_otto=1 - r ** (-0.4)))
    return out


# --------------------------------------------------------------------------- 2. Wiebe
def wiebe_study(inp: EngineInputs, shapes) -> list[dict]:
    """Run the engine with several Wiebe (a, m) pairs."""
    out = []
    for a, m in shapes:
        res = simulate(replace(inp, wiebe_a=float(a), wiebe_m=float(m), ideal_combustion=False, dtheta=1.0))
        p = performance(res)
        out.append(dict(a=a, m=m, res=res, perf=p))
    return out


def burn_angles(res: CycleResult) -> dict:
    """CA10, CA50, CA90 and the 10-90 % burn duration from the x_b trace."""
    th, xb = res.theta[res.closed_slice], res.x_b[res.closed_slice]
    out = {}
    for f in (0.1, 0.5, 0.9):
        idx = np.argmax(xb >= f)
        out[f"CA{int(f * 100)}"] = float(th[idx]) if xb[idx] >= f else float("nan")
    out["burn_10_90"] = out["CA90"] - out["CA10"]
    return out


# --------------------------------------------------------------------------- 3. Woschni
def woschni_trace(res: CycleResult) -> dict:
    """Heat-transfer coefficient, wall area and heat flux over the closed cycle
    (same correlation the solver uses)."""
    inp, g = res.inputs, res.geom
    sl = res.closed_slice
    th, p, T, V = res.theta[sl], res.p[sl], res.T[sl], res.V[sl]
    gas = GasModel(inp.variable_cp, inp.gamma)
    g_ref = gas.gamma(res.T_ivc)
    V_ivc = g.Vmax
    Sp = g.mean_piston_speed(inp.rpm)
    p_mot = res.p_ivc * (V_ivc / V) ** g_ref
    c2 = np.where(th < -inp.spark_btdc, 0.0, 3.24e-3)
    w = 2.28 * Sp + c2 * g.Vd * res.T_ivc / (res.p_ivc * V_ivc) * np.maximum(p - p_mot, 0.0)
    h = 3.26 * g.bore ** (-0.2) * (p / 1000.0) ** 0.8 * T ** (-0.55) * w**0.8 * inp.heat_transfer_mult
    A = g.wall_area(th)
    q_flux = h * (T - (inp.T_wall_C + 273.15))  # W/m^2
    return dict(theta=th, h=h, A_cm2=A * 1e4, q_MW_m2=q_flux / 1e6, Q_rate_kW=h * A * (T - inp.T_wall_C - 273.15) / 1e3,
                w=w)


# --------------------------------------------------------------------------- 4. friction
def friction_breakdown(rpm: float, mult: float = 1.0) -> dict:
    """Split Heywood's FMEP fit into its three terms [bar]:
    constant (boundary friction: rings, valvetrain at low speed, accessories),
    linear in N (hydrodynamic bearings and piston skirt shear),
    quadratic in N (windage, oil churning, pumping of the crankcase, inertia-driven loads)."""
    n = rpm / 1000.0
    return dict(boundary=0.97 * mult, hydrodynamic=0.15 * n * mult, windage=0.05 * n * n * mult,
                total=fmep_pa(rpm, mult) / 1e5)


def mech_eff_map(inp: EngineInputs, rpms, maps) -> dict:
    """Mechanical efficiency bmep/imep over engine speed and load (manifold pressure)."""
    eta = np.zeros((len(maps), len(rpms)))
    for i, mp in enumerate(maps):
        for j, n in enumerate(rpms):
            p = performance(simulate(replace(inp, rpm=float(n), p_intake_kpa=float(mp), dtheta=1.0)))
            eta[i, j] = p["bmep_bar"] / p["imep_bar"] if p["imep_bar"] > 0 else 0.0
    return dict(rpm=np.asarray(rpms, float), map=np.asarray(maps, float), eta_m=eta)


# --------------------------------------------------------------------------- 5. volumetric efficiency
def volumetric_efficiency(inp: EngineInputs, rpm: float, valve_dia_ratio: float = 0.5,
                          tuned_rpm: float = 4500.0) -> dict:
    """Quasi-steady volumetric efficiency estimate.

    eta_res  : ideal-cycle residual-gas effect (Heywood eq. 5.47 form)
               1 - (p_e/p_i - 1) / (gamma (r - 1))
    eta_heat : charge heating by hot ports and walls, dT falls with speed
               T_i / (T_i + dT),   dT = 25 K * (1500 / N)^0.3
    eta_flow : Taylor's inlet Mach index  Z = (B / D_v)^2 Sp / (C_i a_i)
               with D_v the equivalent intake-valve diameter; eta falls fast for Z > 0.6
    eta_tune : intake/valve-timing ram tuning, a broad bump around tuned_rpm
    """
    g = inp.geometry()
    gamma = 1.4
    p_ratio = inp.p_exhaust_kpa / inp.p_intake_kpa
    eta_res = 1.0 - (p_ratio - 1.0) / (gamma * (inp.cr - 1.0))
    T_i = inp.T_intake_C + 273.15
    dT = 25.0 * (1500.0 / max(rpm, 300.0)) ** 0.3
    eta_heat = T_i / (T_i + dT)
    D_v = valve_dia_ratio * g.bore  # equivalent single intake-valve diameter
    a_i = math.sqrt(1.4 * R_AIR * T_i)
    Sp = g.mean_piston_speed(rpm)
    Z = (g.bore / D_v) ** 2 * Sp / (0.35 * a_i)
    eta_flow = 1.0 if Z < 0.6 else max(0.2, 1.0 - 0.9 * (Z - 0.6) ** 1.5)
    eta_tune = 0.93 + 0.09 * math.exp(-(((rpm - tuned_rpm) / (0.45 * tuned_rpm)) ** 2))
    eta = max(0.2, eta_res * eta_heat * eta_flow * eta_tune)
    return dict(rpm=rpm, eta_v=eta, eta_res=eta_res, eta_heat=eta_heat, eta_flow=eta_flow, eta_tune=eta_tune,
                Z=Z)


def ve_sweep(inp: EngineInputs, rpms, **kw) -> list[dict]:
    """VE curve and its effect on brake torque and power (simulated with vol_eff)."""
    out = []
    for n in rpms:
        ve = volumetric_efficiency(inp, float(n), **kw)
        p100 = performance(simulate(replace(inp, rpm=float(n), vol_eff=1.0, dtheta=1.0)))
        pve = performance(simulate(replace(inp, rpm=float(n), vol_eff=ve["eta_v"], dtheta=1.0)))
        out.append(dict(**ve, torque_100=p100["brake_torque_Nm"], torque_ve=pve["brake_torque_Nm"],
                        power_100=p100["brake_power_kW"], power_ve=pve["brake_power_kW"]))
    return out


# --------------------------------------------------------------------------- 6 + 7. phi and emissions
NOX_CAL = 0.43  # single calibration constant: default engine at phi = 1 -> ~3000 ppm


def burned_gas_temperature(res: CycleResult) -> np.ndarray:
    """Burned-gas temperature over the closed cycle (simple two-zone estimate).

    The single-zone mean temperature T already includes the burned gas. The
    burned zone is hotter than the mean while unburned charge remains:
        T_b = T + (1 - x_b) (T - T_u) * 0.5
    which tends to T as x_b -> 1. The unburned zone is compressed isentropically
    (gamma = 1.30). Capped at 3000 K (dissociation limits real flame temperatures).
    """
    sl = res.closed_slice
    p, T, xb = res.p[sl], res.T[sl], res.x_b[sl]
    T_u = np.minimum(res.T_ivc * (p / res.p_ivc) ** (0.3 / 1.3), T)
    Tb = np.minimum(T + 0.5 * (1 - xb) * (T - T_u), 3000.0)
    return np.where(xb > 0.02, Tb, np.nan)


def emissions(res: CycleResult, perf: dict) -> dict:
    """Engine-out NOx, CO and HC trend estimates for one operating point.

    NOx: extended-Zeldovich initial rate (Heywood eq. 11.8)
        d[NO]/dt = 6e16 / sqrt(T) exp(-69090 / T) [O2]^0.5 [N2]   mol/cm^3 s
         integrated in the burned gas, weighted by the burned fraction x_b, and
         capped by the equilibrium NO level (one calibration constant NOX_CAL).
    CO : rich-side oxygen deficit (equilibrium fit to Heywood fig. 11-20)
    HC : crevice model: charge pushed into piston-ring crevices at peak pressure
         escapes the flame; about 2/3 of it is oxidised later.
    """
    inp = res.inputs
    phi = inp.phi
    sl = res.closed_slice
    th, p, xb = res.theta[sl], res.p[sl], res.x_b[sl]
    Tb = burned_gas_temperature(res)
    dt = np.gradient(th) / (6.0 * inp.rpm)  # s per step
    # equilibrium O2 and N2 mole fractions in the burned gas
    x_n2 = 0.71
    x_o2_lean = 0.21 * max(1.0 - phi, 0.0) / (1.0 + 0.21 * phi)
    x_no = 0.0
    ok = ~np.isnan(Tb)
    for i in np.nonzero(ok)[0]:
        T = Tb[i]
        c_tot = p[i] / (R_U * T) / 1e6  # mol/cm^3
        x_o2_diss = 0.002 * math.exp(8.0 * (T / 2600.0 - 1.0)) * (math.exp(-6.0 * (phi - 1.0)) if phi > 1 else 1.0)
        x_o2 = min(x_o2_lean + x_o2_diss, 0.2)
        rate = NOX_CAL * 6e16 / math.sqrt(T) * math.exp(-69090.0 / T) * math.sqrt(x_o2 * c_tot) * (x_n2 * c_tot)
        # rate in mol/cm^3 s -> mole fraction per s; limited by equilibrium NO
        x_eq = math.sqrt(21.9 * math.exp(-21650.0 / T) * x_n2 * x_o2)
        x_no_local = x_no / max(xb[i], 0.02)
        if x_no_local < x_eq:
            x_no += xb[i] * rate / c_tot * dt[i] * (1.0 - x_no_local / x_eq)
    nox_ppm = 1e6 * x_no
    co_pct = 0.25 + 22.0 * max(phi - 1.0, 0.0) + 0.6 * max(0.75 - phi, 0.0)
    # crevice HC
    g = res.geom
    V_crev = 0.015 * g.Vc
    T_wall = inp.T_wall_C + 273.15
    f_crev = min(perf["p_max_bar"] * 1e5 * V_crev / (R_AIR * T_wall) / res.m_trapped, 0.2)
    x_fuel = phi / AFR_STOICH * 28.9 / 114.0 / (1.0 + phi / AFR_STOICH * 28.9 / 114.0)  # mole fraction iso-octane
    hc_ppm = 1e6 * x_fuel * 8.0 * f_crev * (1.0 / 3.0)
    hc_ppm *= 1.0 + 2.5 * max(phi - 1.0, 0.0) + 6.0 * max(0.8 - phi, 0.0) ** 1.5
    # specific emissions [g/kWh]: species mass per cycle / brake work per cycle
    n_exh = res.m_trapped / 0.0288  # mol exhaust per cylinder per cycle (approx.)
    W_b = perf["bmep_bar"] * 1e5 * g.Vd  # J per cylinder per cycle
    def g_kwh(x, M):
        return x * n_exh * M / (W_b / 3.6e6) if W_b > 0 else float("nan")
    return dict(nox_ppm=nox_ppm, co_pct=co_pct, hc_ppm=hc_ppm,
                nox_g_kWh=g_kwh(nox_ppm * 1e-6, 46.0), co_g_kWh=g_kwh(co_pct / 100, 28.0),
                hc_g_kWh=g_kwh(hc_ppm * 1e-6, 13.9),
                T_b_max=float(np.nanmax(Tb)) if ok.any() else float("nan"),
                theta=th, T_b=Tb)


def phi_sweep(inp: EngineInputs, phis) -> list[dict]:
    out = []
    for f in phis:
        res = simulate(replace(inp, phi=float(f), dtheta=1.0))
        p = performance(res)
        e = emissions(res, p)
        out.append(dict(phi=float(f), P=p["brake_power_kW"], eta_b=p["eta_brake"], T_max=p["T_max_K"],
                        bsfc=p["bsfc_g_kWh"], nox=e["nox_ppm"], co=e["co_pct"], hc=e["hc_ppm"],
                        T_b=e["T_b_max"], knock=p["knock_value"]))
    return out


def emissions_vs_spark(inp: EngineInputs, sparks) -> list[dict]:
    out = []
    for s in sparks:
        res = simulate(replace(inp, spark_btdc=float(s), dtheta=1.0))
        p = performance(res)
        e = emissions(res, p)
        out.append(dict(spark=float(s), nox=e["nox_ppm"], hc=e["hc_ppm"], P=p["brake_power_kW"],
                        eta_b=p["eta_brake"]))
    return out


# --------------------------------------------------------------------------- 8. uncertainty
# (label, EngineInputs field, 1-sigma uncertainty, relative?)
UNCERTAIN = [
    ("Compression ratio", "cr", 0.02, True),
    ("Engine speed", "rpm", 0.01, True),
    ("Manifold pressure", "p_intake_kpa", 0.02, True),
    ("Intake temperature", "T_intake_C", 3.0, False),
    ("Equivalence ratio", "phi", 0.02, True),
    ("Spark advance", "spark_btdc", 1.0, False),
    ("Burn duration", "burn_deg", 0.10, True),
    ("Heat-transfer multiplier", "heat_transfer_mult", 0.15, True),
    ("Friction multiplier", "friction_mult", 0.10, True),
    ("Combustion efficiency", "eta_comb", 0.02, True),
]
OUTPUTS = [("brake_power_kW", "Brake power [kW]"), ("eta_brake", "Brake efficiency [-]"),
           ("p_max_bar", "Peak pressure [bar]"), ("T_max_K", "Peak temperature [K]")]


def _perturb(inp: EngineInputs, field: str, sigma: float, rel: bool, k: float) -> EngineInputs:
    v = getattr(inp, field)
    nv = v * (1.0 + k * sigma) if rel else v + k * sigma
    if field == "eta_comb":
        nv = min(nv, 1.0)
    if field in ("burn_deg", "rpm", "p_intake_kpa", "cr"):
        nv = max(nv, 1.01 if field == "cr" else 1.0)
    return replace(inp, **{field: float(nv)})


def tornado(inp: EngineInputs, k: float = 1.0) -> dict:
    """One-at-a-time +/- k sigma on each input. Also returns the normalised
    sensitivity coefficient S = (dY/Y) / (dX/X) for relative inputs."""
    base_inp = replace(inp, dtheta=1.0)
    base = performance(simulate(base_inp))
    rows = []
    for label, field, sig, rel in UNCERTAIN:
        lo = performance(simulate(_perturb(base_inp, field, sig, rel, -k)))
        hi = performance(simulate(_perturb(base_inp, field, sig, rel, +k)))
        row = dict(label=label, field=field, sigma=sig, rel=rel)
        for key, _ in OUTPUTS:
            row[key + "_lo"] = lo[key]
            row[key + "_hi"] = hi[key]
            x = getattr(base_inp, field)
            dx_rel = (2 * k * sig) if rel else (2 * k * sig / x if x else float("nan"))
            row[key + "_S"] = ((hi[key] - lo[key]) / base[key]) / dx_rel if base[key] else float("nan")
        rows.append(row)
    return dict(base=base, rows=rows)


def monte_carlo(inp: EngineInputs, n: int = 150, seed: int = 1) -> dict:
    """Propagate all input uncertainties at once (independent normal inputs)."""
    rng = np.random.default_rng(seed)
    base_inp = replace(inp, dtheta=1.0)
    samples = {key: [] for key, _ in OUTPUTS}
    for _ in range(n):
        case = base_inp
        for _, field, sig, rel in UNCERTAIN:
            case = _perturb(case, field, sig, rel, float(rng.standard_normal()))
        p = performance(simulate(case))
        for key, _ in OUTPUTS:
            samples[key].append(p[key])
    out = {}
    for key, _ in OUTPUTS:
        a = np.array(samples[key])
        out[key] = dict(samples=a, mean=float(a.mean()), std=float(a.std(ddof=1)),
                        lo95=float(np.percentile(a, 2.5)), hi95=float(np.percentile(a, 97.5)))
    return out
