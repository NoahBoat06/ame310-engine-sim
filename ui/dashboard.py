"""
Builds the animated dashboard (gauges, piston animation, live traces).

The thermodynamic results are computed in Python (engine_sim package). This
module only resamples them to a 1-degree grid and hands them to a small
HTML/JavaScript page that plays the cycle back. Start, pause, reset, single
step and playback speed run in the browser, so the animation stays smooth
without re-running the simulation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import streamlit as st

from engine_sim.cycle import CycleResult
from engine_sim.health import diagnose

_HERE = Path(__file__).parent
ENGINE_ART_JS = (_HERE / "engine_art.js").read_text(encoding="utf-8")
_TEMPLATE = (_HERE / "dashboard.html").read_text(encoding="utf-8").replace("/*__ENGINE_ART__*/", ENGINE_ART_JS)


def _nice_ceil(x: float) -> float:
    """Round up to a 'nice' gauge limit (1, 2, 2.5, 5 x 10^n)."""
    if x <= 0:
        return 1.0
    exp = 10 ** math.floor(math.log10(x))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * exp >= x:
            return m * exp
    return 10 * exp


def build_payload(res: CycleResult, perf: dict, warnings: list, autostart: bool = False,
                  diag: dict | None = None) -> dict:
    inp, g = res.inputs, res.geom
    lay = inp.lay
    diag = diag or diagnose(perf, inp)
    grid = np.arange(-360.0, 360.0 + 0.5, 1.0)

    def rs(arr, scale=1.0, nan_to=0.0):
        a = np.interp(grid, res.theta, np.nan_to_num(arr, nan=nan_to)) * scale
        return [round(float(v), 4) for v in a]

    offsets = lay.offsets
    redline = max(6000.0, inp.rpm)
    rpm_max = _nice_ceil(max(inp.rpm * 1.15, 7000))
    label = (
        f"{lay.name.upper()} · {g.Vd_total * 1e3:.2f} L · {g.Vd_total * 1e6 / 16.387:.0f} CI · "
        f"{inp.bore_mm:.0f}×{inp.stroke_mm:.0f} MM · CR {inp.cr:.1f}:1"
    )
    tq_abs = _nice_ceil(float(np.max(np.abs(res.torque_total))) * 1.05)

    return dict(
        meta=dict(
            label=label,
            n_cyl=g.n_cyl,
            rpm=inp.rpm,
            redline=min(redline, rpm_max),
            cycle_ms=120000.0 / inp.rpm,
            bore_mm=inp.bore_mm,
            stroke_mm=inp.stroke_mm,
            rod_mm=g.rod * 1000.0,
            clearance_mm=g.clearance_height * 1000.0,
            offsets=offsets,
            firing=lay.firing_order,
            layout_name=lay.name,
            banks=list(lay.bank),
            groups=[int(z + 1e-6) for z in lay.z],
            state=diag["state"],
            lamps=diag["lamps"],
            faults=[dict(code=f["code"], level=f["level"], title=f["title"]) for f in diag["faults"]],
            coolant=perf["coolant_C"],
            T_amb=inp.T_intake_C,
            rod_load=perf["rod_load_pct"],
            spark_deg=-inp.spark_btdc,
            ideal=bool(inp.ideal_combustion),
            knock=bool(perf["knock"]),
            knock_onset=float(perf["knock_onset_deg"] or 0.0),
            n_danger=sum(1 for lvl, _ in warnings if lvl == "danger"),
            n_warn=sum(1 for lvl, _ in warnings if lvl == "warning"),
            autostart=autostart,
        ),
        ranges=dict(
            p_max=_nice_ceil(perf["p_max_bar"] * 1.1),
            T_max=_nice_ceil(perf["T_max_K"] * 1.05),
            V_max=_nice_ceil(perf["V_max_cc"] * 1.05),
            V_min=perf["V_min_cc"],
            rpm_max=rpm_max,
            power=_nice_ceil(max(perf["brake_power_kW"], 1.0) * 1.3),
            torque=_nice_ceil(max(perf["brake_torque_Nm"], 1.0) * 1.3),
            map=max(120.0, _nice_ceil(inp.p_intake_kpa * 1.2)),
            imep=_nice_ceil(max(perf["imep_bar"], 1.0) * 1.3),
            tq_abs=tq_abs,
        ),
        avg=dict(
            power_kW=perf["brake_power_kW"],
            torque=perf["brake_torque_Nm"],
            map_kpa=inp.p_intake_kpa,
            eta_b=max(perf["eta_brake"], 0.0),
            eta_otto=perf["eta_otto"],
            imep=perf["imep_bar"],
            W_net=perf["W_net_J"],
            m_fuel_mg=perf["m_fuel_mg"],
            residual=res.energy_residual,
        ),
        arrays=dict(
            theta=[float(t) for t in grid],
            t=rs(res.time_ms),
            p=rs(res.p, 1e-5),
            T=rs(res.T),
            V=rs(res.V, 1e6),
            m=rs(res.m, 1e6),
            U=rs(res.U),
            Qc=rs(res.Q_comb),
            Qw=rs(res.Q_wall),
            W=rs(res.W_b),
            xb=rs(res.x_b),
            x_mm=rs(res.x_piston, 1000.0),
            tq=rs(res.torque_total),
        ),
    )


def render_dashboard(res: CycleResult, perf: dict, warnings: list, autostart: bool = False,
                     height: int = 1150, diag: dict | None = None) -> None:
    payload = build_payload(res, perf, warnings, autostart, diag)
    html = _TEMPLATE.replace("__DATA__", json.dumps(payload))
    if hasattr(st, "iframe"):  # Streamlit >= 1.52
        st.iframe(html, height=height)
    else:  # older Streamlit
        import streamlit.components.v1 as components

        components.html(html, height=height, scrolling=True)
