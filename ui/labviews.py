"""
Animated lab views (engine anatomy, VCR comparison, piston mechanisms,
flame propagation, hybrid power flow). Python prepares the numbers; the
drawing and animation run in the browser (ui/labview.html + ui/engine_art.js).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st

from engine_sim.cycle import CycleResult

_HERE = Path(__file__).parent
_ART = (_HERE / "engine_art.js").read_text(encoding="utf-8")
_TEMPLATE = (_HERE / "labview.html").read_text(encoding="utf-8").replace("/*__ENGINE_ART__*/", _ART)


def _grid(res: CycleResult, arr, scale: float = 1.0, nan_to: float = 0.0) -> list[float]:
    grid = np.arange(-360.0, 360.0, 1.0)
    a = np.interp(grid, res.theta, np.nan_to_num(arr, nan=nan_to)) * scale
    return [round(float(v), 3) for v in a]


def engine_payload(res: CycleResult, **extra) -> dict:
    """Dimensions and 1-degree traces of a simulated cylinder for the drawings."""
    g, inp = res.geom, res.inputs
    d = dict(B=inp.bore_mm, S=inp.stroke_mm, L=g.rod * 1000.0, hc=g.clearance_height * 1000.0,
             Vc_cc=g.Vc * 1e6, cr=inp.cr, spark=-inp.spark_btdc,
             x=_grid(res, res.x_piston, 1000.0), T=_grid(res, res.T), xb=_grid(res, res.x_b))
    d.update(extra)
    return d


def _render(data: dict, height: int) -> None:
    data = {**data, "height": height}
    html = _TEMPLATE.replace("__DATA__", json.dumps(data))
    if hasattr(st, "iframe"):
        st.iframe(html, height=height + 50)
    else:  # older Streamlit
        import streamlit.components.v1 as components

        components.html(html, height=height + 50)


def anatomy(res: CycleResult, height: int = 640) -> None:
    _render(dict(mode="anatomy", engine=engine_payload(res), deg_per_s=90), height)


def vcr(res_low: CycleResult, res_high: CycleResult, height: int = 560) -> None:
    lo = engine_payload(res_low, title=f"LOW r = {res_low.inputs.cr:.1f} : 1",
                        sub="full load · knock-limited", ecc=200)
    hi = engine_payload(res_high, title=f"HIGH r = {res_high.inputs.cr:.1f} : 1",
                        sub="part load · efficiency-optimised", ecc=20)
    _render(dict(mode="vcr", engines=[lo, hi], deg_per_s=120), height)


def mechanisms(res: CycleResult, hc_op_mm: float, lead_deg: float, height: int = 480) -> None:
    _render(dict(mode="mech", engine=engine_payload(res, hc_op=hc_op_mm), lead=lead_deg, deg_per_s=120), height)


def flame(modes: list[dict], bore_mm: float, height: int = 520) -> None:
    _render(dict(mode="flame", modes=modes, B=bore_mm, deg_per_s=40), height)


def hybrid(sim: dict, t, v, cycle_name: str, height: int = 520) -> None:
    n = len(t)
    step = max(1, n // 900)
    idx = slice(0, n, step)
    H = dict(t=[float(x) for x in t[idx]], v=[round(float(x), 2) for x in v[idx]],
             P_eng=[round(float(x), 2) for x in sim["P_eng"][idx]], P_mot=[round(float(x), 2) for x in sim["P_mot"][idx]],
             P_wheel=[round(float(x), 2) for x in sim["P_wheel"][idx]], soc=[round(float(x), 3) for x in sim["soc"][idx]],
             mode=[str(x) for x in sim["mode"][idx]], rpm=[round(float(x)) for x in sim["rpm"][idx]], cycle=cycle_name)
    # playback: whole cycle in ~60 s of wall time (720 "degrees" span the cycle)
    _render(dict(mode="hybrid", hybrid=H, deg_per_s=720.0 / 60.0), height)
