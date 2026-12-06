"""
Ideal versus real engine: how each real-world loss changes the engine output.

The same engine (same geometry, same fuel energy per cycle) is solved several
times, switching the losses on one after another:

    0  Ideal air-standard Otto  constant cp (gamma = 1.4), instantaneous heat
                                addition at TDC, adiabatic walls, no pumping,
                                no friction
    1  + variable specific heats cp(T)  (real gas properties)
    2  + finite-duration combustion     (Wiebe burn from the spark)
    3  + wall heat transfer             (Woschni)
    4  + pumping work                   (intake / exhaust pressure difference)
    5  + mechanical friction            (Heywood FMEP) -> brake output

Steps 0-4 are *indicated* quantities (work done by the gas on the piston);
step 5 is the *brake* output at the crankshaft.

    eta_i = W_net / Q_in              eta_b = W_brake / Q_in
    eta_m = bmep / imep = P_b / P_i   (mechanical efficiency)
"""

from __future__ import annotations

from dataclasses import replace

from .analysis import fmep_pa, performance
from .cycle import EngineInputs, simulate

LOSSES = [
    ("cp", "Variable specific heats cp(T)"),
    ("burn", "Finite-duration combustion"),
    ("heat", "Wall heat transfer"),
    ("pump", "Pumping (gas exchange)"),
    ("friction", "Mechanical friction"),
]


def loss_case(inp: EngineInputs, on: dict) -> EngineInputs:
    """EngineInputs with only the losses in `on` switched on."""
    kw = dict(dtheta=min(inp.dtheta, 0.5))
    if not on.get("cp"):
        kw.update(variable_cp=False, gamma=1.4)
    else:
        kw.update(variable_cp=True)
    if not on.get("burn"):
        kw.update(ideal_combustion=True)
    else:
        kw.update(ideal_combustion=False)
    if not on.get("heat"):
        kw.update(heat_transfer_mult=0.0)
    elif inp.heat_transfer_mult == 0.0:
        kw.update(heat_transfer_mult=1.0)
    if not on.get("pump"):
        kw.update(p_exhaust_kpa=inp.p_intake_kpa)
    if not on.get("friction"):
        kw.update(friction_mult=0.0)
    elif inp.friction_mult == 0.0:
        kw.update(friction_mult=1.0)
    return replace(inp, **kw)


def run_case(inp: EngineInputs, on: dict) -> tuple:
    case = loss_case(inp, on)
    res = simulate(case)
    return res, performance(res)


def _summary(name: str, perf: dict) -> dict:
    return dict(
        step=name,
        W_net_J=perf["W_net_J"],
        imep_bar=perf["imep_bar"],
        bmep_bar=perf["bmep_bar"],
        P_ind_kW=perf["indicated_power_kW"],
        P_brake_kW=perf["brake_power_kW"],
        eta_i=perf["eta_indicated"],
        # brake efficiency on the same basis as eta_i (heat actually released),
        # so the cascade only shows the losses listed; incomplete combustion
        # (eta_comb) is the same in every step
        eta_m=(eta_m := perf["brake_power_kW"] / perf["indicated_power_kW"] if perf["indicated_power_kW"] > 0 else 0.0),
        eta_b=eta_m * perf["eta_indicated"],
        eta_b_fuel=perf["eta_brake"],
        p_max_bar=perf["p_max_bar"],
        T_max_K=perf["T_max_K"],
        Q_wall_J=perf["Q_wall_J"],
        Q_in_J=perf["Q_in_J"],
    )


def cascade(inp: EngineInputs) -> list[dict]:
    """Switch the losses on one by one; returns one summary row per step,
    plus the cycle result for P-V overlays (key 'res')."""
    on: dict = {}
    rows = []
    res, perf = run_case(inp, on)
    row = _summary("Ideal air-standard Otto", perf)
    row["res"] = res
    rows.append(row)
    for key, label in LOSSES:
        on = {**on, key: True}
        res, perf = run_case(inp, on)
        row = _summary("+ " + label, perf)
        row["res"] = res
        rows.append(row)
    return rows


def efficiency_budget(rows: list[dict]) -> list[tuple[str, float]]:
    """Where the ideal efficiency goes: (loss, efficiency points lost).
    Steps 1-4 change the indicated efficiency; friction turns the last
    indicated efficiency into the brake efficiency."""
    labels = [label for _, label in LOSSES]
    out = [(labels[i - 1], 100.0 * (rows[i - 1]["eta_i"] - rows[i]["eta_i"])) for i in range(1, len(rows) - 1)]
    out.append((labels[-1], 100.0 * (rows[-1]["eta_i"] - rows[-1]["eta_b"])))
    return out


def indicated_vs_brake_sweep(inp: EngineInputs, rpms) -> list[dict]:
    """Indicated, friction and brake power vs engine speed for the real engine."""
    out = []
    for n in rpms:
        r = simulate(replace(inp, rpm=float(n), dtheta=1.0))
        p = performance(r)
        out.append(dict(rpm=float(n), P_ind=p["indicated_power_kW"], P_fric=p["friction_power_kW"],
                        P_brake=p["brake_power_kW"], eta_i=p["eta_indicated"], eta_b=p["eta_brake"],
                        eta_m=p["brake_power_kW"] / p["indicated_power_kW"] if p["indicated_power_kW"] > 0 else 0,
                        fmep=fmep_pa(n, inp.friction_mult) / 1e5))
    return out
