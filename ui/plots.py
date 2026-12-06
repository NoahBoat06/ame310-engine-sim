"""Plotly figures for the detailed result tabs (static, zoomable)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from engine_sim.cycle import CycleResult

BG = "#0d0e10"
GRID = "#262a31"
COLORS = {"P": "#f39bbd", "T": "#ff9f1c", "V": "#5cc8e8", "A": "#ff9f1c", "B": "#5cc8e8",
          "U": "#6be08b", "Q": "#ff4545", "W": "#ffd23f", "loss": "#9aa1ab"}
STROKE_COLORS = [("Intake", -360, -180, "#5cc8e8"), ("Compression", -180, 0, "#f39bbd"),
                 ("Power", 0, 180, "#ff9f1c"), ("Exhaust", 180, 360, "#b9b9b9")]


def _style(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=height,
        margin=dict(l=60, r=20, t=40, b=50), font=dict(family="monospace", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def pv_diagram(res: CycleResult, log: bool = False) -> go.Figure:
    fig = go.Figure()
    V, p, th = res.V * 1e6, res.p / 1e5, res.theta
    for name, a, b, col in STROKE_COLORS:
        m = (th >= a) & (th <= b)
        fig.add_trace(go.Scatter(x=V[m], y=p[m], name=name, line=dict(color=col, width=2.5)))
    fig.update_xaxes(title="Cylinder volume V [cm³]", type="log" if log else "linear")
    fig.update_yaxes(title="Pressure P [bar]", type="log" if log else "linear")
    fig.update_layout(title="Pressure–volume diagram (one cylinder)")
    return _style(fig)


def ptv_vs_time(res: CycleResult) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04)
    t = res.time_ms
    fig.add_trace(go.Scatter(x=t, y=res.p / 1e5, name="Pressure", line=dict(color=COLORS["P"])), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=res.T, name="Temperature", line=dict(color=COLORS["T"])), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=res.V * 1e6, name="Volume", line=dict(color=COLORS["V"])), 3, 1)
    fig.update_yaxes(title_text="P [bar]", row=1, col=1)
    fig.update_yaxes(title_text="T [K]", row=2, col=1)
    fig.update_yaxes(title_text="V [cm³]", row=3, col=1)
    fig.update_xaxes(title_text="Time from intake TDC [ms]", row=3, col=1)
    # stroke boundaries
    for _, a, _, _ in STROKE_COLORS[1:]:
        tb = (a + 360) / (6 * res.inputs.rpm) * 1000
        fig.add_vline(x=tb, line=dict(color="#444", dash="dot"))
    fig.update_layout(title="Pressure, temperature and volume vs time", showlegend=False)
    return _style(fig, 620)


def energy_plot(res: CycleResult) -> go.Figure:
    s = res.closed_slice
    th = res.theta[s]
    U0 = res.U[s][0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=th, y=res.Q_comb[s], name="Q_comb (fuel heat in)", line=dict(color=COLORS["Q"])))
    fig.add_trace(go.Scatter(x=th, y=res.Q_wall[s], name="Q_wall (heat lost)", line=dict(color=COLORS["loss"])))
    fig.add_trace(go.Scatter(x=th, y=res.W_b[s] - res.W_b[s][0], name="W_b (boundary work)", line=dict(color=COLORS["W"])))
    fig.add_trace(go.Scatter(x=th, y=res.U[s] - U0, name="ΔU (internal energy change)", line=dict(color=COLORS["U"], width=3)))
    check = res.Q_comb[s] - res.Q_wall[s] - (res.W_b[s] - res.W_b[s][0])
    fig.add_trace(go.Scatter(x=th, y=check, name="Q − W  (should equal ΔU)",
                             line=dict(color="#ffffff", dash="dot", width=1.5)))
    fig.update_xaxes(title="Crank angle θ [deg after firing TDC]")
    fig.update_yaxes(title="Energy [J]")
    fig.update_layout(title="First-law energy balance, closed part of the cycle (valves shut)")
    return _style(fig)


def torque_plot(res: CycleResult, perf: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res.theta, y=res.torque_total, name=f"Total crank torque ({res.geom.n_cyl} cyl)",
                             line=dict(color=COLORS["A"], width=2)))
    if res.geom.n_cyl > 1:
        fig.add_trace(go.Scatter(x=res.theta, y=res.torque_cyl, name="Cylinder 1 only",
                                 line=dict(color=COLORS["B"], width=1)))
    fig.add_hline(y=perf["indicated_torque_Nm"], line=dict(color="#6be08b", dash="dash"),
                  annotation_text=f"mean indicated {perf['indicated_torque_Nm']:.1f} N·m")
    fig.add_hline(y=perf["brake_torque_Nm"], line=dict(color="#ff4545", dash="dot"),
                  annotation_text=f"brake (after friction) {perf['brake_torque_Nm']:.1f} N·m",
                  annotation_position="bottom right")
    fig.update_xaxes(title="Crank angle θ [deg]")
    fig.update_yaxes(title="Torque [N·m]")
    fig.update_layout(title="Instantaneous crank torque (gas force + piston inertia)")
    return _style(fig)


def burn_plot(res: CycleResult) -> go.Figure:
    s = res.closed_slice
    th = res.theta[s]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=th, y=res.x_b[s], name="Mass fraction burned", line=dict(color=COLORS["Q"])), secondary_y=False)
    tu = res.T_unburned[s]
    fig.add_trace(go.Scatter(x=th, y=tu, name="Unburned end-gas T [K]", line=dict(color=COLORS["V"], dash="dot")), secondary_y=True)
    if res.knock_onset_deg is not None:
        fig.add_vline(x=res.knock_onset_deg, line=dict(color="#ff4545"), annotation_text="knock onset")
    fig.update_xaxes(title="Crank angle θ [deg]", range=[-90, 120])
    fig.update_yaxes(title_text="x_b [-]", secondary_y=False, range=[0, 1.05])
    fig.update_yaxes(title_text="T_unburned [K]", secondary_y=True)
    fig.update_layout(title="Combustion (Wiebe burn) and end-gas temperature")
    return _style(fig)


def sweep_plot(sweep: list[dict], current_rpm: float) -> go.Figure:
    rpm = [d["rpm"] for d in sweep]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=rpm, y=[d["brake_torque_Nm"] for d in sweep], name="Brake torque [N·m]",
                             mode="lines+markers", line=dict(color=COLORS["A"], width=3)), secondary_y=False)
    fig.add_trace(go.Scatter(x=rpm, y=[d["brake_power_kW"] for d in sweep], name="Brake power [kW]",
                             mode="lines+markers", line=dict(color=COLORS["B"], width=3)), secondary_y=True)
    knock = [d for d in sweep if d["knock"]]
    if knock:
        fig.add_trace(go.Scatter(x=[d["rpm"] for d in knock], y=[d["brake_torque_Nm"] for d in knock],
                                 mode="markers", name="Knock predicted", marker=dict(color="#ff4545", size=12, symbol="x")),
                      secondary_y=False)
    fig.add_vline(x=current_rpm, line=dict(color="#ffd23f", dash="dot"), annotation_text="current")
    fig.update_xaxes(title="Engine speed [rpm]")
    fig.update_yaxes(title_text="Torque [N·m]", secondary_y=False)
    fig.update_yaxes(title_text="Power [kW]", secondary_y=True)
    fig.update_layout(title="Full-throttle performance curve at the current settings")
    return _style(fig)


def compare_overlay(results: dict) -> go.Figure:
    """results: {label: CycleResult}"""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("P–V diagram", "Pressure vs crank angle"))
    cols = ["#ff9f1c", "#5cc8e8", "#6be08b", "#f39bbd"]
    for k, (name, r) in enumerate(results.items()):
        c = cols[k % len(cols)]
        fig.add_trace(go.Scatter(x=r.V * 1e6, y=r.p / 1e5, name=f"{name}", line=dict(color=c, width=2.5)), 1, 1)
        fig.add_trace(go.Scatter(x=r.theta, y=r.p / 1e5, name=f"{name}", line=dict(color=c, width=2.5),
                                 showlegend=False), 1, 2)
    fig.update_xaxes(title_text="V [cm³]", row=1, col=1)
    fig.update_xaxes(title_text="θ [deg]", range=[-180, 180], row=1, col=2)
    fig.update_yaxes(title_text="P [bar]", row=1, col=1)
    return _style(fig, 430)


def compare_time(results: dict, key: str, ylabel: str, scale: float = 1.0) -> go.Figure:
    fig = go.Figure()
    cols = ["#ff9f1c", "#5cc8e8", "#6be08b", "#f39bbd"]
    for k, (name, r) in enumerate(results.items()):
        fig.add_trace(go.Scatter(x=r.time_ms, y=np.asarray(getattr(r, key)) * scale, name=name,
                                 line=dict(color=cols[k % len(cols)], width=2)))
    fig.update_xaxes(title="Time [ms]")
    fig.update_yaxes(title=ylabel)
    return _style(fig, 320)
