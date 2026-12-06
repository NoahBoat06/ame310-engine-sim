"""
Lab 1: variable compression ratio (VCR) Otto engine.

A fixed-CR spark-ignition engine must choose its compression ratio for the
worst case, full load, where the end gas is closest to auto-ignition (knock).
At part load the cylinder pressure is lower, so the same engine could run a much
higher compression ratio, and higher r means higher efficiency
(eta_Otto = 1 - r^(1-gamma)). A VCR engine moves the piston's top-dead-centre
position (for example with a multi-link crank and an eccentric control shaft)
to change the clearance volume Vc while running:

    r = (Vd + Vc) / Vc   ->   Vc = Vd / (r - 1)

Knock-limit model
    The end-gas (unburned charge ahead of the flame) is compressed
    isentropically, T_u = T_ivc (p / p_ivc)^((g-1)/g). Its auto-ignition delay
    follows Douaud & Eyzat (1978):
        tau = 17.68 ms (ON/100)^3.402 p[atm]^-1.7 exp(3800 / T_u)
    and knock occurs if the Livengood-Wu integral  int dt / tau  reaches 1
    before 90 % of the charge has burned.

Spark strategy at every (load, r) point
    1. MBT-like timing: 50 % of the mass burned at 8 deg ATDC.
    2. If that knocks, retard the spark (bisection) until the knock integral
       falls below the knock margin: knock-limited spark advance (KLSA).
    3. If the spark would have to be retarded past TDC the point is
       knock-limited: that r is not allowed at that load.

Adaptive compression: for each load the controller picks the r that gives the
highest brake efficiency without knock. The fixed-CR reference engine uses the
highest r that is knock-free at full load.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .analysis import performance
from .combustion import wiebe_angle
from .cycle import EngineInputs, simulate

CA50_TARGET = 8.0  # deg ATDC, typical best-torque combustion phasing


def mbt_spark(inp: EngineInputs) -> float:
    """Spark advance (deg BTDC) that puts 50 % burned at CA50_TARGET."""
    z50 = wiebe_angle(0.5, inp.wiebe_a, inp.wiebe_m)
    return max(0.0, z50 * inp.burn_deg - CA50_TARGET)


def knock_limited_point(inp: EngineInputs, margin: float = 0.9) -> dict:
    """Best knock-free spark timing for this engine. Returns perf of that point."""
    s_mbt = mbt_spark(inp)
    p = performance(simulate(replace(inp, spark_btdc=s_mbt, dtheta=1.0)))
    if p["knock_value"] < margin:
        return dict(spark=s_mbt, perf=p, limited=False, feasible=True)
    lo, hi = -10.0, s_mbt  # spark can go a little after TDC
    p_lo = performance(simulate(replace(inp, spark_btdc=lo, dtheta=1.0)))
    if p_lo["knock_value"] >= margin:
        return dict(spark=lo, perf=p_lo, limited=True, feasible=False)
    best = (lo, p_lo)
    for _ in range(5):
        mid = 0.5 * (lo + hi)
        pm = performance(simulate(replace(inp, spark_btdc=mid, dtheta=1.0)))
        if pm["knock_value"] < margin:
            lo, best = mid, (mid, pm)
        else:
            hi = mid
    return dict(spark=best[0], perf=best[1], limited=True, feasible=best[0] >= 0.0)


def vcr_map(inp: EngineInputs, loads_kpa, cr_values, margin: float = 0.9) -> dict:
    """Brake efficiency over (load, r) with knock-limited spark at every point."""
    nl, nr = len(loads_kpa), len(cr_values)
    eta = np.full((nl, nr), np.nan)
    spark = np.full((nl, nr), np.nan)
    knock = np.full((nl, nr), np.nan)
    power = np.full((nl, nr), np.nan)
    feasible = np.zeros((nl, nr), dtype=bool)
    for i, mp in enumerate(loads_kpa):
        for j, r in enumerate(cr_values):
            k = knock_limited_point(replace(inp, p_intake_kpa=float(mp), cr=float(r)), margin)
            pf = k["perf"]
            eta[i, j] = pf["eta_brake"]
            spark[i, j] = k["spark"]
            knock[i, j] = pf["knock_value"]
            power[i, j] = pf["brake_power_kW"]
            feasible[i, j] = k["feasible"]
    # adaptive schedule: best feasible r at every load
    best_cr, best_eta = [], []
    for i in range(nl):
        e = np.where(feasible[i], eta[i], -np.inf)
        j = int(np.argmax(e))
        best_cr.append(float(cr_values[j]) if np.isfinite(e[j]) else float("nan"))
        best_eta.append(float(eta[i, j]) if np.isfinite(e[j]) else float("nan"))
    # fixed-r reference: highest r that is feasible at the highest load
    top = int(np.argmax(loads_kpa))
    ok = np.nonzero(feasible[top])[0]
    j_fix = int(ok.max()) if len(ok) else 0
    fixed_eta = [float(eta[i, j_fix]) if feasible[i, j_fix] else float("nan") for i in range(nl)]
    return dict(loads=np.asarray(loads_kpa, float), cr=np.asarray(cr_values, float), eta=eta, spark=spark,
                knock=knock, power=power, feasible=feasible, best_cr=best_cr, best_eta=best_eta,
                fixed_cr=float(cr_values[j_fix]), fixed_eta=fixed_eta)


def knock_vs_cr(inp: EngineInputs, cr_values) -> list[dict]:
    """Knock integral and end-gas temperature vs r at fixed spark (the knock limit)."""
    out = []
    for r in cr_values:
        res = simulate(replace(inp, cr=float(r), dtheta=1.0))
        p = performance(res)
        out.append(dict(cr=float(r), knock=p["knock_value"], eta_b=p["eta_brake"], p_max=p["p_max_bar"],
                        T_u_max=float(np.nanmax(res.T_unburned)), onset=p["knock_onset_deg"]))
    return out


def efficiency_vs_cr(inp: EngineInputs, cr_values) -> list[dict]:
    """Ideal Otto, indicated and brake efficiency vs r at the current operating point
    (spark at MBT, knock ignored) to show the efficiency optimum."""
    out = []
    for r in cr_values:
        case = replace(inp, cr=float(r), dtheta=1.0)
        case = replace(case, spark_btdc=mbt_spark(case))
        p = performance(simulate(case))
        out.append(dict(cr=float(r), eta_otto=p["eta_otto"], eta_i=p["eta_indicated"], eta_b=p["eta_brake"],
                        Q_wall_frac=p["Q_wall_J"] / p["Q_in_J"], knock=p["knock_value"]))
    return out
