"""
Lab 4: hybrid Otto engine with an electric powertrain.

1. Engine operating map. The Otto-cycle model is run over a grid of engine
   speed and load (manifold pressure). Each point gives brake torque, brake
   power and brake-specific fuel consumption,
       BSFC = m_dot_fuel / P_brake          [g/kWh]
   The *optimal operating line* (OOL) is, for each power, the speed/torque
   point with the lowest BSFC.

2. Vehicle. Road-load power at the wheels from Newton's second law
       P_wheel = v (m a + m g C_rr + 0.5 rho C_d A v^2)
   on a drive cycle (speed vs time, 1 s steps).

3. Powertrains
   Conventional: engine through a 6-speed gearbox; the shift logic keeps the
   engine near 2000 rpm. Braking energy is lost in the friction brakes; the
   engine idles at stops.
   Hybrid (parallel, with an e-CVT so engine speed is free): rule-based energy
   management
     * P_wheel < 0     regenerative braking: the motor recovers up to its limit
                       (eta_motor x eta_battery round trip), the rest goes to the brakes
     * low demand      electric drive (engine off) while SOC > SOC_min
     * otherwise       engine runs on the optimal operating line, supplying
                       the demand plus a charging power that steers SOC back to its target
     * high demand     motor assist tops up what the engine cannot supply
   Fuel is compared at equal final state of charge (the SOC difference is
   converted to fuel at the average engine efficiency).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .analysis import performance
from .cycle import EngineInputs, simulate

RHO_FUEL = 0.745  # kg/L gasoline
LHV = 44.0e6

VEHICLE = dict(mass=1450.0, crr=0.010, cd_a=0.62, r_wheel=0.31, eta_drive=0.92, P_aux_kW=0.6)
HYBRID = dict(P_motor_kW=60.0, P_regen_kW=45.0, E_batt_kWh=1.4, eta_motor=0.90, eta_batt=0.95,
              soc0=0.6, soc_min=0.40, soc_max=0.80, P_ev_kW=9.0, v_ev_max=18.0)
GEARS = [3.5, 2.1, 1.4, 1.05, 0.85, 0.70]
FINAL_DRIVE = 3.9


# --------------------------------------------------------------------------- engine map
def engine_map(inp: EngineInputs, rpms, maps) -> dict:
    """Brake torque, power and BSFC over speed x manifold pressure."""
    nr, nm = len(rpms), len(maps)
    tq = np.zeros((nm, nr))
    pw = np.zeros((nm, nr))
    bsfc = np.full((nm, nr), np.nan)
    eta = np.zeros((nm, nr))
    for i, mp in enumerate(maps):
        for j, n in enumerate(rpms):
            p = performance(simulate(replace(inp, rpm=float(n), p_intake_kpa=float(mp), dtheta=1.0)))
            tq[i, j] = p["brake_torque_Nm"]
            pw[i, j] = p["brake_power_kW"]
            eta[i, j] = max(p["eta_brake"], 0.0)
            if p["brake_power_kW"] > 0.3:
                bsfc[i, j] = p["bsfc_g_kWh"]
    # idle fuel: fuel flow at the lowest speed and load (engine just overcoming friction)
    p_idle = performance(simulate(replace(inp, rpm=float(min(rpms)), p_intake_kpa=float(min(maps)), dtheta=1.0)))
    idle_g_s = p_idle["m_fuel_mg"] * 1e-3 * p_idle["n_cyl"] * p_idle["rpm"] / 120.0 * 0.6
    m = dict(rpm=np.asarray(rpms, float), map=np.asarray(maps, float), torque=tq, power=pw, bsfc=bsfc, eta=eta,
             idle_g_s=idle_g_s, P_max=float(np.nanmax(pw)))
    m["ool"] = optimal_line(m)
    return m


def optimal_line(m: dict, n_pts: int = 25) -> dict:
    """Lowest-BSFC operating point for each power level."""
    P = m["power"]
    targets = np.linspace(4.0, 0.97 * float(np.nanmax(P)), n_pts)
    rpm_g = m["rpm"]
    out = dict(P=[], rpm=[], torque=[], bsfc=[], eta=[])
    for Pt in targets:
        best = None
        for j, n in enumerate(rpm_g):
            col_P, col_b, col_t, col_e = P[:, j], m["bsfc"][:, j], m["torque"][:, j], m["eta"][:, j]
            if Pt > np.nanmax(col_P) or Pt < np.nanmin(col_P):
                continue
            order = np.argsort(col_P)
            b = np.interp(Pt, col_P[order], np.nan_to_num(col_b[order], nan=2000.0))
            if best is None or b < best[1]:
                best = (n, b, np.interp(Pt, col_P[order], col_t[order]), np.interp(Pt, col_P[order], col_e[order]))
        if best:
            out["P"].append(float(Pt))
            out["rpm"].append(float(best[0]))
            out["bsfc"].append(float(best[1]))
            out["torque"].append(float(best[2]))
            out["eta"].append(float(best[3]))
    res = {k: np.array(v) for k, v in out.items()}
    if len(res["rpm"]):
        # engine speed should rise steadily with power along the line (smooth the coarse grid)
        res["rpm"] = np.maximum.accumulate(res["rpm"])
        res["torque"] = res["P"] * 1000.0 / (2 * np.pi * res["rpm"] / 60.0)
    return res


def bsfc_at(m: dict, rpm: float, P_kW: float) -> tuple[float, bool]:
    """BSFC [g/kWh] at a speed and power, interpolated on the map. Returns
    (bsfc, feasible)."""
    j = np.searchsorted(m["rpm"], rpm)
    j = int(np.clip(j, 1, len(m["rpm"]) - 1))
    w = float(np.clip((rpm - m["rpm"][j - 1]) / (m["rpm"][j] - m["rpm"][j - 1]), 0, 1))
    col_P = (1 - w) * m["power"][:, j - 1] + w * m["power"][:, j]
    col_b = (1 - w) * np.nan_to_num(m["bsfc"][:, j - 1], nan=1500.0) + w * np.nan_to_num(m["bsfc"][:, j], nan=1500.0)
    order = np.argsort(col_P)
    feasible = P_kW <= col_P.max() + 1e-6
    P_c = min(P_kW, col_P.max())
    if P_c < col_P.min():  # below the lowest-load point: fuel ~ friction-dominated
        b0 = np.interp(col_P.min(), col_P[order], col_b[order])
        return float(b0 * col_P.min() / max(P_c, 0.3)), feasible
    return float(np.interp(P_c, col_P[order], col_b[order])), feasible


# --------------------------------------------------------------------------- drive cycle
def drive_cycle(kind: str = "Mixed city + highway") -> tuple[np.ndarray, np.ndarray]:
    """Synthetic drive cycle (speed in m/s, 1 s steps). Built from simple
    accelerate / cruise / brake / stop segments."""
    def seg(v0, v1, t):
        return list(np.linspace(v0, v1, int(t), endpoint=False))
    v: list[float] = []
    city = [(0, 12, 10), (12, 12, 20), (12, 0, 8), (0, 0, 15), (0, 15, 12), (15, 15, 25), (15, 8, 6),
            (8, 8, 10), (8, 0, 6), (0, 0, 20), (0, 13, 10), (13, 13, 15), (13, 0, 9), (0, 0, 12)]
    highway = [(0, 20, 18), (20, 27, 15), (27, 31, 15), (31, 31, 120), (31, 25, 10), (25, 25, 40),
               (25, 31, 12), (31, 31, 60), (31, 0, 25), (0, 0, 10)]
    plan = {"City (stop and go)": city * 4, "Highway": highway, "Mixed city + highway": city * 2 + highway + city}[kind]
    for v0, v1, t in plan:
        v += seg(v0 / 1.0, v1 / 1.0, t)
    v = np.array(v + [0.0])
    t = np.arange(len(v), dtype=float)
    return t, v


CYCLES = ["Mixed city + highway", "City (stop and go)", "Highway"]


def wheel_power(v: np.ndarray, veh: dict = VEHICLE) -> np.ndarray:
    a = np.gradient(v)
    F = veh["mass"] * a + veh["mass"] * 9.81 * veh["crr"] * (v > 0.1) + 0.5 * 1.2 * veh["cd_a"] * v**2
    return F * v / 1000.0  # kW


# --------------------------------------------------------------------------- powertrains
def run_conventional(m: dict, t, v, veh: dict = VEHICLE) -> dict:
    Pw = wheel_power(v, veh)
    fuel = 0.0
    rpm_l, P_l, bsfc_l, fuel_rate = [], [], [], []
    for k in range(len(t)):
        w_wheel = v[k] / veh["r_wheel"]  # rad/s
        if v[k] < 0.5:
            rpm = 800.0
        else:
            rpm = None
            for gr in GEARS:  # highest gear that keeps the engine above 1500 rpm
                n = w_wheel * gr * FINAL_DRIVE * 60 / (2 * math.pi)
                if n >= 1500:
                    rpm = n
            if rpm is None:
                rpm = max(w_wheel * GEARS[0] * FINAL_DRIVE * 60 / (2 * math.pi), 1000.0)
        P_eng = max(Pw[k], 0.0) / veh["eta_drive"] + veh["P_aux_kW"]
        if v[k] < 0.5 or Pw[k] <= 0:
            fr = m["idle_g_s"] if Pw[k] <= 0 and v[k] >= 0.5 else m["idle_g_s"]
            if Pw[k] <= 0 and v[k] >= 0.5:
                fr = 0.3 * m["idle_g_s"]  # deceleration fuel cut-off (almost)
            b = float("nan")
        else:
            b, _ = bsfc_at(m, rpm, P_eng)
            fr = b * P_eng / 3600.0
        fuel += fr
        rpm_l.append(rpm)
        P_l.append(P_eng if Pw[k] > 0 else 0.0)
        bsfc_l.append(b)
        fuel_rate.append(fr)
    dist_km = float(np.sum(v)) / 1000.0
    E_brake = float(-np.sum(np.minimum(Pw, 0))) / 3600.0  # kWh dissipated in brakes
    return dict(fuel_g=fuel, dist_km=dist_km, L_100km=fuel / 1000 / RHO_FUEL / dist_km * 100,
                rpm=np.array(rpm_l), P_eng=np.array(P_l), bsfc=np.array(bsfc_l), fuel_rate=np.array(fuel_rate),
                E_brake_kWh=E_brake, E_regen_kWh=0.0, P_wheel=Pw)


def run_hybrid(m: dict, t, v, veh: dict = VEHICLE, hy: dict = HYBRID, strategy: str = "Rule-based") -> dict:
    Pw = wheel_power(v, veh)
    ool = m["ool"]
    E_max = hy["E_batt_kWh"] * 3600.0  # kJ
    soc = hy["soc0"]
    soc_target = 0.5 * (hy["soc_min"] + hy["soc_max"])
    fuel = 0.0
    out = {k: [] for k in ("soc", "P_eng", "P_mot", "P_brake", "mode", "rpm", "fuel_rate")}
    E_regen = 0.0
    E_fric_brake = 0.0
    eng_on_prev = False
    for k in range(len(t)):
        P_req = Pw[k] / veh["eta_drive"] if Pw[k] > 0 else Pw[k] * veh["eta_drive"]
        P_req_total = P_req + (hy["P_aux_kW"] if "P_aux_kW" in hy else veh["P_aux_kW"])
        P_eng = P_mot = P_fb = 0.0
        mode = "stop"
        if Pw[k] < 0:  # braking
            P_rec = max(Pw[k] * veh["eta_drive"], -hy["P_regen_kW"])
            room = (hy["soc_max"] + 0.05 - soc) * E_max
            P_rec = max(P_rec, -room / (hy["eta_motor"] * hy["eta_batt"]))
            P_mot = P_rec  # negative: generating
            P_fb = Pw[k] - P_rec / veh["eta_drive"]
            E_regen += -P_rec * hy["eta_motor"] * hy["eta_batt"] / 3600.0
            E_fric_brake += -P_fb / 3600.0
            soc += -P_rec * hy["eta_motor"] * hy["eta_batt"] / E_max
            mode = "regen"
            P_req_total = veh["P_aux_kW"]  # accessories from the battery
            soc -= P_req_total / (hy["eta_batt"] * E_max)
        elif v[k] < 0.5:
            soc -= veh["P_aux_kW"] / (hy["eta_batt"] * E_max)
            mode = "stop"
        else:
            ev_ok = soc > hy["soc_min"] + 0.02 and P_req_total < hy["P_ev_kW"] and v[k] < hy["v_ev_max"]
            if strategy == "Engine only (no EMS)":
                ev_ok = False
            if ev_ok:
                P_mot = P_req_total
                soc -= P_mot / (hy["eta_motor"] * hy["eta_batt"] * E_max)
                mode = "EV"
            else:
                # charging power to steer SOC back to target
                P_chg = float(np.clip(40.0 * (soc_target - soc), -10.0, 12.0)) if strategy != "Engine only (no EMS)" else 0.0
                P_eng = max(P_req_total + P_chg, 3.0)
                P_eng = min(P_eng, float(ool["P"].max()))
                P_mot = P_req_total - P_eng  # >0 assist, <0 charging
                if P_mot > 0:
                    P_mot = min(P_mot, hy["P_motor_kW"])
                    soc -= P_mot / (hy["eta_motor"] * hy["eta_batt"] * E_max)
                    mode = "assist"
                else:
                    soc += -P_mot * hy["eta_motor"] * hy["eta_batt"] / E_max
                    mode = "engine+charge" if P_mot < -0.5 else "engine"
        rpm = 0.0
        fr = 0.0
        if P_eng > 0:
            rpm = float(np.interp(P_eng, ool["P"], ool["rpm"]))
            b = float(np.interp(P_eng, ool["P"], ool["bsfc"]))
            fr = b * P_eng / 3600.0
            if not eng_on_prev:
                fr += 0.4  # restart fuel penalty [g]
        eng_on_prev = P_eng > 0
        soc = float(np.clip(soc, 0.05, 0.95))
        fuel += fr
        for key, val in (("soc", soc), ("P_eng", P_eng), ("P_mot", P_mot), ("P_brake", P_fb), ("mode", mode),
                         ("rpm", rpm), ("fuel_rate", fr)):
            out[key].append(val)
    dist_km = float(np.sum(v)) / 1000.0
    # charge-sustaining correction: battery energy difference -> fuel at average engine efficiency
    dE_kWh = (soc - hy["soc0"]) * hy["E_batt_kWh"]
    eta_avg = float(np.mean(ool["eta"])) if len(ool["eta"]) else 0.3
    fuel_corr = fuel - dE_kWh * 3.6e6 / (eta_avg * LHV) * 1000.0 / (hy["eta_motor"] * hy["eta_batt"])
    res = {k: np.array(v_) for k, v_ in out.items()}
    res.update(fuel_g=fuel_corr, fuel_raw_g=fuel, dist_km=dist_km,
               L_100km=fuel_corr / 1000 / RHO_FUEL / dist_km * 100, E_regen_kWh=E_regen,
               E_brake_kWh=E_fric_brake, P_wheel=Pw, soc_end=soc)
    return res
