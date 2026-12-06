"""
Pages added in the second revision round:

  Engine geometry       bore, stroke, clearance volume, slider-crank, V(theta)
  Ideal vs real         losses switched on one by one, indicated vs brake
  Operating point       constraint-based design-point finder
  Advanced models       variable cp, Wiebe, Woschni, friction, VE, phi, emissions, uncertainty
  Lab 1-4               variable CR, advanced combustion, piston architectures, hybrid
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from engine_sim import advanced, architecture, flame, hybrid, losses, optimizer, vcr
from engine_sim.analysis import performance
from engine_sim.cycle import EngineInputs, simulate
from engine_sim.geometry import rod_angle_deg
from engine_sim.presets import PRESETS, to_inputs_kwargs
from ui import labviews
from ui.plots import _style as _base_style


def _style(fig: go.Figure, height: int = 420) -> go.Figure:
    """Dark style with room for both a title and a horizontal legend."""
    fig = _base_style(fig, height)
    has_title = bool(fig.layout.title.text) or any(a.text for a in fig.layout.annotations or [])
    fig.update_layout(margin=dict(l=60, r=20, t=95 if has_title else 50, b=50),
                      title=dict(y=0.985, yanchor="top"), legend=dict(y=1.0, yanchor="bottom",
                                                                      x=0, xanchor="left"))
    if has_title:
        fig.update_layout(legend=dict(y=1.09))
    return fig

ORANGE, BLUE, GREEN, PINK, RED, YELLOW, GREY = "#ff9f1c", "#5cc8e8", "#6be08b", "#f39bbd", "#ff4545", "#ffd23f", "#9aa1ab"
PALETTE = [ORANGE, BLUE, GREEN, PINK, YELLOW, GREY]


def _sim(inp: EngineInputs):
    res = simulate(inp)
    return res, performance(res)


# =========================================================================== cached runs
@st.cache_data(show_spinner=False, max_entries=32)
def _cascade(inp):
    rows = losses.cascade(inp)
    return rows


@st.cache_data(show_spinner=False, max_entries=16)
def _ivb_sweep(inp):
    return losses.indicated_vs_brake_sweep(inp, np.linspace(1000, 7000, 13))


@st.cache_data(show_spinner=False, max_entries=16)
def _feasible(inp, crs, qs, T_lim, p_lim, P_tgt, knock):
    return optimizer.feasible_map(inp, list(crs), list(qs), T_lim, p_lim, P_tgt, knock)


@st.cache_data(show_spinner=False, max_entries=8)
def _cp_vs_cr(inp):
    return advanced.cp_effect_vs_cr(inp, np.arange(4, 16.5, 1.0))


@st.cache_data(show_spinner=False, max_entries=8)
def _wiebe(inp, shapes):
    out = advanced.wiebe_study(inp, shapes)
    return [dict(a=o["a"], m=o["m"], res=o["res"], perf=o["perf"], ang=advanced.burn_angles(o["res"])) for o in out]


@st.cache_data(show_spinner=False, max_entries=8)
def _mech_map(inp):
    return advanced.mech_eff_map(inp, np.arange(1000, 7001, 1000), [30, 45, 60, 80, 100])


@st.cache_data(show_spinner=False, max_entries=8)
def _ve(inp, dv, tuned):
    return advanced.ve_sweep(inp, np.arange(1000, 9001, 500), valve_dia_ratio=dv, tuned_rpm=tuned)


@st.cache_data(show_spinner=False, max_entries=8)
def _phi(inp):
    return advanced.phi_sweep(inp, np.round(np.arange(0.65, 1.41, 0.05), 2))


@st.cache_data(show_spinner=False, max_entries=8)
def _spark_em(inp):
    return advanced.emissions_vs_spark(inp, np.arange(0, 41, 4))


@st.cache_data(show_spinner=False, max_entries=8)
def _tornado(inp, k):
    return advanced.tornado(inp, k)


@st.cache_data(show_spinner=False, max_entries=8)
def _mc(inp, n):
    return advanced.monte_carlo(inp, n)


@st.cache_data(show_spinner=False, max_entries=8)
def _vcr_map(inp, margin):
    return vcr.vcr_map(inp, [35, 50, 65, 80, 100, 125, 150, 180], np.arange(8.0, 16.1, 1.0), margin)


@st.cache_data(show_spinner=False, max_entries=8)
def _knock_cr(inp):
    return vcr.knock_vs_cr(inp, np.arange(7.0, 16.1, 0.5))


@st.cache_data(show_spinner=False, max_entries=8)
def _eta_cr(inp):
    return vcr.efficiency_vs_cr(inp, np.arange(6.0, 20.1, 1.0))


@st.cache_data(show_spinner=False, max_entries=8)
def _flame_modes(inp):
    return {m: flame.run_mode(inp, m) for m in flame.IGNITION}


@st.cache_data(show_spinner=False, max_entries=8)
def _cycvar(inp, mode, n):
    return flame.cycle_variation(inp, mode, n)


@st.cache_data(show_spinner=False, max_entries=4)
def _lean_limit(inp):
    return flame.lean_limit_sweep(inp, [1.0, 0.9, 0.8, 0.75, 0.7, 0.65, 0.6], n_cycles=12)


@st.cache_data(show_spinner=False, max_entries=8)
def _arch(inp):
    return architecture.compare(inp)


@st.cache_data(show_spinner=False, max_entries=8)
def _side(inp):
    return architecture.side_thrust(inp, np.arange(1.4, 2.45, 0.1))


@st.cache_data(show_spinner=False, max_entries=4)
def _engine_map(inp):
    return hybrid.engine_map(inp, np.arange(1000, 6501, 500), [30, 40, 50, 60, 70, 80, 90, 100])


# =========================================================================== geometry
def page_geometry(inp: EngineInputs):
    st.markdown("## Engine geometry · slider-crank")
    res, perf = _sim(inp)
    g = res.geom
    st.caption("A detailed cutaway of the engine in the sidebar, drawn to its real dimensions. Press PAUSE and drag "
               "the crank-angle slider to step through the cycle; the dimension lines and V(θ) update live.")
    labviews.anatomy(res)

    st.markdown("### Dimensions and volumes")
    a = g.crank_radius
    rows = [
        ("Bore B", f"{inp.bore_mm:.1f} mm", "cylinder diameter"),
        ("Stroke S", f"{inp.stroke_mm:.1f} mm", "TDC to BDC piston travel, S = 2a"),
        ("Crank radius a", f"{a * 1000:.1f} mm", "a = S / 2"),
        ("Con-rod length l", f"{g.rod * 1000:.1f} mm", f"l/a = {g.rod_ratio:.2f}"),
        ("Piston area A_p", f"{g.piston_area * 1e4:.2f} cm²", "A_p = π B² / 4"),
        ("Displacement V_d (per cyl.)", f"{g.Vd * 1e6:.1f} cm³", "V_d = A_p S = π B² S / 4"),
        ("Total displacement", f"{g.Vd_total * 1e3:.3f} L", f"{g.n_cyl} × V_d"),
        ("Clearance volume V_c", f"{g.Vc * 1e6:.1f} cm³", "V_c = V_d / (r − 1)"),
        ("Total cylinder volume V_max", f"{g.Vmax * 1e6:.1f} cm³", "V_max = V_d + V_c"),
        ("Compression ratio r", f"{inp.cr:.2f}", "r = (V_d + V_c) / V_c"),
        ("Equivalent clearance height", f"{g.clearance_height * 1000:.2f} mm", "h_c = V_c / A_p"),
        ("Bore / stroke", f"{inp.bore_mm / inp.stroke_mm:.2f}", ">1 over-square, <1 under-square"),
        ("Mean piston speed", f"{g.mean_piston_speed(inp.rpm):.2f} m/s", "S̄_p = 2 S N"),
        ("Wall area at TDC / BDC", f"{g.wall_area(0) * 1e4:.1f} / {g.wall_area(180) * 1e4:.1f} cm²",
         "A_w = 2 A_p + π B (x + h_c)"),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Quantity", "Value", "Formula"]), hide_index=True, width="stretch")

    st.markdown("### Slider-crank kinematics")
    st.latex(r"s(\theta) = a\cos\theta + \sqrt{l^2 - a^2\sin^2\theta},\qquad x(\theta) = l + a - s(\theta)")
    st.latex(r"V(\theta) = V_c + \frac{\pi B^2}{4}\,x(\theta),\qquad \frac{V(\theta)}{V_c} = 1 + \frac{r-1}{2}\left[R + 1 - \cos\theta - \sqrt{R^2 - \sin^2\theta}\right],\ R = \frac{l}{a}")
    st.latex(r"\dot x = \omega\, a\sin\theta\left[1 + \frac{\cos\theta}{\sqrt{R^2-\sin^2\theta}}\right],\qquad \beta = \arcsin\!\left(\frac{\sin\theta}{R}\right),\qquad F_{side} = F_{gas}\tan\beta")
    th = np.arange(-180, 180.5, 1.0)
    omega = 2 * math.pi * inp.rpm / 60
    x = g.piston_x(th) * 1000
    v = omega * g.dx_dtheta(th)
    acc = omega**2 * g.d2x_dtheta2(th)
    x_harm = a * (1 - np.cos(np.radians(th))) * 1000
    V = g.volume(th) * 1e6
    beta = rod_angle_deg(g, th)
    fig = make_subplots(rows=2, cols=2, subplot_titles=("Cylinder volume V(θ) [cm³]", "Piston position x [mm]",
                                                        "Piston velocity [m/s]", "Piston acceleration [m/s²]"),
                        vertical_spacing=0.14)
    fig.add_trace(go.Scatter(x=th, y=V, name="V(θ)", line=dict(color=BLUE, width=3)), 1, 1)
    fig.add_hline(y=g.Vc * 1e6, line=dict(color=PINK, dash="dot"), annotation_text="V_c", row=1, col=1)
    fig.add_hline(y=g.Vmax * 1e6, line=dict(color=PINK, dash="dot"), annotation_text="V_d + V_c", row=1, col=1)
    fig.add_trace(go.Scatter(x=th, y=x, name="slider-crank", line=dict(color=ORANGE, width=3)), 1, 2)
    fig.add_trace(go.Scatter(x=th, y=x_harm, name="pure harmonic a(1−cosθ)", line=dict(color=GREY, dash="dash")), 1, 2)
    fig.add_trace(go.Scatter(x=th, y=v, name="velocity", line=dict(color=GREEN, width=3), showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=th, y=acc, name="acceleration", line=dict(color=RED, width=3), showlegend=False), 2, 2)
    fig.update_xaxes(title_text="θ [deg from TDC]")
    st.plotly_chart(_style(fig, 620), width="stretch")
    i_v = int(np.argmax(v))
    c = st.columns(4)
    c[0].metric("Max piston speed", f"{v.max():.1f} m/s", f"at θ = {th[i_v]:.0f}° (not 90°)", delta_color="off")
    c[1].metric("Acceleration at TDC", f"{acc[180]:.0f} m/s²", f"{acc[180] / 9.81:.0f} g", delta_color="off")
    c[2].metric("Acceleration at BDC", f"{acc[0]:.0f} m/s²", f"{acc[0] / 9.81:.0f} g", delta_color="off")
    c[3].metric("Max rod angle β", f"{np.max(np.abs(beta)):.1f}°", f"l/a = {g.rod_ratio:.2f}", delta_color="off")
    st.caption("Because the rod is finite, the piston moves faster in the top half of the stroke: TDC acceleration "
               "≈ a ω²(1 + a/l), BDC ≈ a ω²(1 − a/l). The difference is the second-order shaking force.")

    st.markdown("### How the geometry sets the compression ratio")
    crs = np.linspace(6, 16, 41)
    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(go.Scatter(x=crs, y=g.Vd / (crs - 1) * 1e6, name="V_c [cm³]", line=dict(color=PINK, width=3)), secondary_y=False)
    fig2.add_trace(go.Scatter(x=crs, y=1 - crs ** (-0.4), name="η_Otto (γ = 1.4)", line=dict(color=ORANGE, width=3)), secondary_y=True)
    fig2.add_vline(x=inp.cr, line=dict(color=YELLOW, dash="dot"), annotation_text="current")
    fig2.update_xaxes(title="Compression ratio r")
    fig2.update_yaxes(title_text="Clearance volume [cm³]", secondary_y=False)
    fig2.update_yaxes(title_text="Ideal efficiency", secondary_y=True)
    st.plotly_chart(_style(fig2, 380), width="stretch")


# =========================================================================== ideal vs real
def page_ideal_real(inp: EngineInputs):
    st.markdown("## Ideal vs real engine")
    st.caption("The same engine and the same fuel energy per cycle, solved with the real-world losses switched on one "
               "at a time. Steps 1–4 change the work the gas does on the piston (indicated); friction turns "
               "indicated into brake output at the crankshaft.")
    with st.spinner("Running the loss cascade…"):
        rows = _cascade(inp)
    st.markdown("### Choose which losses to include")
    cols = st.columns(len(losses.LOSSES))
    on = {}
    for c, (key, label) in zip(cols, losses.LOSSES):
        on[key] = c.toggle(label, value=True, key=f"loss_{key}")
    res_sel, perf_sel = losses.run_case(inp, on)
    ideal = rows[0]
    m = st.columns(5)
    eta_m = perf_sel["brake_power_kW"] / perf_sel["indicated_power_kW"] if perf_sel["indicated_power_kW"] > 0 else 0
    m[0].metric("Indicated power", f"{perf_sel['indicated_power_kW']:.2f} kW",
                f"{perf_sel['indicated_power_kW'] - ideal['P_ind_kW']:+.2f} vs ideal")
    m[1].metric("Brake power", f"{perf_sel['brake_power_kW']:.2f} kW",
                f"{perf_sel['brake_power_kW'] - ideal['P_brake_kW']:+.2f} vs ideal")
    m[2].metric("Indicated efficiency", f"{100 * perf_sel['eta_indicated']:.1f} %",
                f"{100 * (perf_sel['eta_indicated'] - ideal['eta_i']):+.1f} pts")
    m[3].metric("Brake efficiency", f"{100 * eta_m * perf_sel['eta_indicated']:.1f} %",
                f"{100 * (eta_m * perf_sel['eta_indicated'] - ideal['eta_b']):+.1f} pts")
    m[4].metric("Mechanical efficiency", f"{100 * eta_m:.1f} %", "BMEP / IMEP", delta_color="off")

    c1, c2 = st.columns([1.15, 1])
    with c1:
        fig = go.Figure()
        r0 = rows[0]["res"]
        fig.add_trace(go.Scatter(x=r0.V * 1e6, y=r0.p / 1e5, name="Ideal air-standard Otto", line=dict(color=GREY, dash="dash")))
        fig.add_trace(go.Scatter(x=res_sel.V * 1e6, y=res_sel.p / 1e5, name="With selected losses", line=dict(color=ORANGE, width=3)))
        fig.update_xaxes(title="V [cm³]")
        fig.update_yaxes(title="P [bar]")
        fig.update_layout(title="P–V diagram: ideal vs selected")
        st.plotly_chart(_style(fig, 420), width="stretch")
    with c2:
        budget = losses.efficiency_budget(rows)
        labels = ["Ideal Otto"] + [b[0] for b in budget] + ["Real (brake)"]
        vals = [100 * rows[0]["eta_i"]] + [-b[1] for b in budget] + [0]
        fig = go.Figure(go.Waterfall(x=labels, y=vals, measure=["absolute"] + ["relative"] * len(budget) + ["total"],
                                     increasing=dict(marker=dict(color=GREEN)), decreasing=dict(marker=dict(color=RED)),
                                     totals=dict(marker=dict(color=BLUE)), connector=dict(line=dict(color="#444")),
                                     text=[f"{v:+.1f}" if i else f"{v:.1f}" for i, v in enumerate(vals[:-1])] + [f"{100 * rows[-1]['eta_b']:.1f}"]))
        fig.update_yaxes(title="Thermal efficiency [%]")
        fig.update_layout(title="Where the ideal efficiency goes", showlegend=False)
        st.plotly_chart(_style(fig, 420), width="stretch")

    st.markdown("### Loss cascade (all losses added in order)")
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "res"} for r in rows])
    df = df[["step", "W_net_J", "imep_bar", "bmep_bar", "P_ind_kW", "P_brake_kW", "eta_i", "eta_b", "eta_m",
             "p_max_bar", "T_max_K", "Q_wall_J"]]
    df.columns = ["Model", "W_net [J]", "IMEP [bar]", "BMEP [bar]", "Indicated P [kW]", "Brake P [kW]", "η_i",
                  "η_b", "η_m", "P_max [bar]", "T_max [K]", "Q_wall [J]"]
    st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if c.startswith("η")} |
                                 {c: "{:.2f}" for c in df.columns[1:] if not c.startswith("η")}),
                 hide_index=True, width="stretch")
    st.caption("η_i = W_net / Q_in,  η_m = BMEP / IMEP,  η_b = η_m η_i (all on the fuel energy actually released). "
               "Variable cp lowers γ at high temperature, so expansion extracts less work; finite burn time adds "
               "heat while the volume is changing; wall heat transfer removes heat at the hottest part of the "
               "cycle; pumping costs work at part throttle; friction is paid at the crankshaft.")
    figp = go.Figure()
    for i, r in enumerate(rows):
        figp.add_trace(go.Scatter(x=r["res"].theta, y=r["res"].p / 1e5, name=r["step"],
                                  line=dict(color=PALETTE[i % len(PALETTE)], width=2)))
    figp.update_xaxes(title="Crank angle θ [deg]", range=[-90, 150])
    figp.update_yaxes(title="P [bar]")
    figp.update_layout(title="Cylinder pressure as each loss is added")
    st.plotly_chart(_style(figp, 420), width="stretch")

    st.markdown("### Indicated vs brake power over engine speed")
    sw = _ivb_sweep(inp)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    rpm = [d["rpm"] for d in sw]
    fig.add_trace(go.Scatter(x=rpm, y=[d["P_ind"] for d in sw], name="Indicated power", line=dict(color=ORANGE, width=3)))
    fig.add_trace(go.Scatter(x=rpm, y=[d["P_brake"] for d in sw], name="Brake power", line=dict(color=BLUE, width=3)))
    fig.add_trace(go.Scatter(x=rpm, y=[d["P_fric"] for d in sw], name="Friction power", line=dict(color=RED, dash="dot")))
    fig.add_trace(go.Scatter(x=rpm, y=[d["eta_m"] for d in sw], name="Mechanical efficiency η_m", line=dict(color=GREEN, dash="dash")),
                  secondary_y=True)
    fig.update_xaxes(title="Engine speed [rpm]")
    fig.update_yaxes(title_text="Power [kW]", secondary_y=False)
    fig.update_yaxes(title_text="η_m", secondary_y=True, range=[0, 1])
    st.plotly_chart(_style(fig, 420), width="stretch")
    st.caption("Friction power grows faster than linearly with speed (FMEP rises with rpm), so the gap between "
               "indicated and brake power widens and mechanical efficiency falls at high rpm.")


# =========================================================================== operating point finder
def page_optimizer(inp: EngineInputs):
    st.markdown("## Operating point finder")
    st.caption("Set the engineering limits, then the finder simulates every combination of compression ratio and "
               "heat input and shows which ones are feasible. Heat input is set by the fuelling (equivalence ratio ≤ 1) "
               "at the manifold pressure and speed in the sidebar.")
    c = st.columns(4)
    T_lim = c[0].number_input("Max cylinder temperature [K]", 1500, 3500, 2600, 50)
    p_lim = c[1].number_input("Max peak pressure [bar]", 20, 200, 70, 5)
    res0, perf0 = _sim(inp)
    P_tgt = c[2].number_input("Required brake power [kW]", 0.0, 1000.0, float(round(perf0["brake_power_kW"] * 0.75, 1)), 0.5)
    knock = c[3].toggle("Also require no knock", value=True)
    r_lo, r_hi = st.slider("Compression-ratio range", 5.0, 18.0, (6.0, 15.0), 0.5)
    q_lo, q_hi = st.slider("Heat-input range q_in [kJ/kg of charge]", 1000, 2600, (1200, 2500), 50)
    crs = tuple(np.round(np.linspace(r_lo, r_hi, 13), 2))
    qs = tuple(np.round(np.linspace(q_lo, q_hi, 12), 0))
    with st.spinner(f"Simulating {len(crs) * len(qs)} operating points…"):
        fm = _feasible(inp, crs, qs, float(T_lim), float(p_lim), float(P_tgt), knock)
    best = fm["best"]
    if best:
        b = st.columns(6)
        b[0].metric("Recommended r", f"{best['cr']:.1f}")
        b[1].metric("q_in [kJ/kg]", f"{best['q_in']:.0f}", f"φ = {best['phi']:.2f}", delta_color="off")
        b[2].metric("Brake power", f"{best['P']:.1f} kW", f"target {P_tgt:.1f}", delta_color="off")
        b[3].metric("Brake efficiency", f"{100 * best['eta_b']:.1f} %", f"BSFC {best['bsfc']:.0f} g/kWh", delta_color="off")
        b[4].metric("Peak T", f"{best['T_max']:.0f} K", f"limit {T_lim}", delta_color="off")
        b[5].metric("Peak p", f"{best['p_max']:.1f} bar", f"limit {p_lim}", delta_color="off")
        st.success(f"Feasible region: {int(fm['feasible'].sum())} of {fm['feasible'].size} points. The recommended "
                   "point has the highest brake efficiency (least fuel for the power) inside the limits.")
    else:
        st.error("No combination meets every limit. Relax a limit (higher T or p, lower power) or widen the ranges.")

    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=fm["cr"], y=fm["q"], z=np.where(fm["feasible"], fm["eta_brake"] * 100, np.nan),
                             colorscale="Viridis", colorbar=dict(title="η_b %"), name="feasible η_b",
                             hovertemplate="r %{x}<br>q %{y} kJ/kg<br>η_b %{z:.1f} %<extra></extra>"))
    fig.add_trace(go.Heatmap(x=fm["cr"], y=fm["q"], z=np.where(fm["feasible"], np.nan, 1.0),
                             colorscale=[[0, "#2b1a1a"], [1, "#2b1a1a"]], showscale=False, hoverinfo="skip"))
    for key, lim, col, name in (("T_max_K", T_lim, RED, "T_max limit"), ("p_max_bar", p_lim, PINK, "p_max limit"),
                                ("brake_power_kW", P_tgt, BLUE, "power target")):
        fig.add_trace(go.Contour(x=fm["cr"], y=fm["q"], z=fm[key], contours=dict(start=lim, end=lim, size=1,
                                 coloring="none", showlabels=True), line=dict(color=col, width=3), name=name,
                                 showscale=False, showlegend=True))
    if knock:
        fig.add_trace(go.Contour(x=fm["cr"], y=fm["q"], z=fm["knock_value"], contours=dict(start=1, end=1, size=1,
                                 coloring="none"), line=dict(color=YELLOW, width=3, dash="dash"), name="knock limit",
                                 showscale=False, showlegend=True))
    if best:
        fig.add_trace(go.Scatter(x=[best["cr"]], y=[best["q_in"]], mode="markers", name="recommended",
                                 marker=dict(symbol="star", size=20, color="#ffffff", line=dict(color="#000", width=1))))
    fig.update_xaxes(title="Compression ratio r")
    fig.update_yaxes(title="Heat input q_in [kJ/kg]")
    fig.update_layout(title="Feasible operating region (coloured) and constraint boundaries")
    st.plotly_chart(_style(fig, 560), width="stretch")
    st.caption(f"Each cell is a full simulation at {inp.rpm:.0f} rpm and {inp.p_intake_kpa:.0f} kPa. Dark cells "
               "violate at least one limit. Power rises with both r and q_in, while peak temperature rises mostly "
               "with q_in and peak pressure with both, so the feasible region is a band.")

    with st.expander("Closed-form air-standard check (same limits, analytic Otto cycle)"):
        T1 = inp.T_intake_C + 273.15
        ana = optimizer.air_standard_limits(fm["cr"], fm["q"], T1, inp.p_intake_kpa)
        st.latex(r"T_2 = T_1 r^{k-1},\quad T_3 = T_2 + \frac{q_{in}}{c_v},\quad p_3 = p_1 r^k \frac{T_3}{T_2},\quad \eta = 1 - r^{1-k}")
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Analytic T₃ [K]", "Analytic p₃ [bar]"))
        fig.add_trace(go.Contour(x=fm["cr"], y=fm["q"], z=ana["T3"], colorscale="Inferno", showscale=False,
                                 contours=dict(showlabels=True)), 1, 1)
        fig.add_trace(go.Contour(x=fm["cr"], y=fm["q"], z=ana["p3"], colorscale="Blues", showscale=False,
                                 contours=dict(showlabels=True)), 1, 2)
        st.plotly_chart(_style(fig, 380), width="stretch")
        st.caption("The air-standard model over-predicts both peaks (no heat loss, instant burn, constant cv), so "
                   "its feasible region is much smaller than the realistic one. This is why real design work uses "
                   "a finite-burn, heat-transfer model like the simulator's.")
    with st.expander("Table of every grid point"):
        recs = []
        for i, q in enumerate(fm["q"]):
            for j, r in enumerate(fm["cr"]):
                recs.append(dict(r=r, q_in=q, phi=fm["phi"][i, j], P_kW=fm["brake_power_kW"][i, j],
                                 eta_b=fm["eta_brake"][i, j], T_max=fm["T_max_K"][i, j], p_max=fm["p_max_bar"][i, j],
                                 knock=fm["knock_value"][i, j], status=fm["why"][i, j]))
        st.dataframe(pd.DataFrame(recs).round(3), hide_index=True, width="stretch", height=360)


# =========================================================================== advanced models
def page_advanced(inp: EngineInputs):
    st.markdown("## Advanced models")
    tabs = st.tabs(["Variable cp", "Wiebe combustion", "Heat transfer", "Friction", "Volumetric efficiency",
                    "Equivalence ratio", "Emissions", "Uncertainty"])
    res, perf = _sim(inp)
    with tabs[0]:
        st.markdown("Air's specific heats rise with temperature (molecules store energy in vibration). The model "
                    "uses the Çengel Table A-2c cubic fit for c_p(T); γ = c_p/c_v therefore falls from 1.40 to about 1.30.")
        st.latex(r"\bar c_p(T) = a + bT + cT^2 + dT^3,\quad u(T) = \int c_v\,dT,\quad m\,c_v(T)\,\frac{dT}{d\theta} = \dot Q - p\,\frac{dV}{d\theta}")
        tab = advanced.cp_table(np.arange(300, 3001, 50))
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=tab["T"], y=tab["cp_var"], name="c_p(T) variable", line=dict(color=ORANGE, width=3)))
        fig.add_trace(go.Scatter(x=tab["T"], y=tab["cp_const"], name="c_p constant (γ = 1.4)", line=dict(color=GREY, dash="dash")))
        fig.add_trace(go.Scatter(x=tab["T"], y=tab["gamma_var"], name="γ(T)", line=dict(color=BLUE, width=2)), secondary_y=True)
        fig.update_xaxes(title="Temperature [K]")
        fig.update_yaxes(title_text="c_p [kJ/kg K]", secondary_y=False)
        fig.update_yaxes(title_text="γ", secondary_y=True)
        st.plotly_chart(_style(fig, 380), width="stretch")
        sw = _cp_vs_cr(inp)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[d["cr"] for d in sw], y=[d["eta_otto"] for d in sw], name="Analytic 1 − r^(1−γ)", line=dict(color=GREY, dash="dot")))
        fig.add_trace(go.Scatter(x=[d["cr"] for d in sw], y=[d["eta_const"] for d in sw], name="Simulated, constant cp", line=dict(color=BLUE, width=3)))
        fig.add_trace(go.Scatter(x=[d["cr"] for d in sw], y=[d["eta_var"] for d in sw], name="Simulated, variable cp(T)", line=dict(color=ORANGE, width=3)))
        fig.update_xaxes(title="Compression ratio r")
        fig.update_yaxes(title="Indicated efficiency (no other losses)")
        st.plotly_chart(_style(fig, 380), width="stretch")
        st.caption("With variable cp the same heat raises the temperature less (peak T drops by several hundred K) "
                   "and the expansion extracts less work: a fuel–air-cycle-like efficiency 6–9 points below air-standard.")

    with tabs[1]:
        st.latex(r"x_b(\theta) = 1 - \exp\!\left[-a\left(\frac{\theta-\theta_s}{\Delta\theta_b}\right)^{m+1}\right],\qquad \frac{dQ}{d\theta} = Q_{in}\frac{dx_b}{d\theta}")
        c = st.columns(3)
        a = c[0].slider("Wiebe efficiency factor a", 2.0, 8.0, 5.0, 0.5)
        mm = c[1].slider("Wiebe form factor m", 0.5, 4.0, 2.0, 0.25)
        c[2].caption("a = 5 means 99.3 % has burned at the end of the burn duration; m sets how slowly the burn starts.")
        shapes = ((5.0, 2.0), (a, mm), (5.0, 0.5), (5.0, 4.0))
        out = _wiebe(replace(inp, dtheta=1.0), shapes)
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Mass fraction burned x_b", "Cylinder pressure [bar]"))
        for i, o in enumerate(out):
            r = o["res"]
            sl = r.closed_slice
            name = f"a={o['a']:.1f}, m={o['m']:.2f}" + (" (yours)" if i == 1 else "")
            fig.add_trace(go.Scatter(x=r.theta[sl], y=r.x_b[sl], name=name, line=dict(color=PALETTE[i], width=3 if i == 1 else 2)), 1, 1)
            fig.add_trace(go.Scatter(x=r.theta[sl], y=r.p[sl] / 1e5, name=name, showlegend=False, line=dict(color=PALETTE[i], width=3 if i == 1 else 2)), 1, 2)
        fig.update_xaxes(range=[-60, 100], title_text="θ [deg]")
        st.plotly_chart(_style(fig, 400), width="stretch")
        st.dataframe(pd.DataFrame([dict(a=o["a"], m=o["m"], CA10=o["ang"]["CA10"], CA50=o["ang"]["CA50"], CA90=o["ang"]["CA90"],
                                        **{"10–90 % burn [deg]": o["ang"]["burn_10_90"], "IMEP [bar]": o["perf"]["imep_bar"],
                                           "η_i": o["perf"]["eta_indicated"], "P_max [bar]": o["perf"]["p_max_bar"]})
                                   for o in out]).round(3), hide_index=True, width="stretch")
        st.caption("CA50 (the angle where half the charge has burned) near 8–10° ATDC gives the best efficiency. "
                   "A slow start (large m) delays CA50 and lowers η; a fast start raises peak pressure.")

    with tabs[2]:
        st.latex(r"h = 3.26\,B^{-0.2}\,p^{0.8}\,T^{-0.55}\,w^{0.8},\qquad w = 2.28\,\bar S_p + 3.24\times10^{-3}\frac{V_d T_r}{p_r V_r}(p - p_{mot})")
        ws = advanced.woschni_trace(res)
        fig = make_subplots(rows=1, cols=3, subplot_titles=("h [W/m²K]", "Heat flux [MW/m²]", "Wall area [cm²]"))
        fig.add_trace(go.Scatter(x=ws["theta"], y=ws["h"], line=dict(color=ORANGE, width=3), showlegend=False), 1, 1)
        fig.add_trace(go.Scatter(x=ws["theta"], y=ws["q_MW_m2"], line=dict(color=RED, width=3), showlegend=False), 1, 2)
        fig.add_trace(go.Scatter(x=ws["theta"], y=ws["A_cm2"], line=dict(color=BLUE, width=3), showlegend=False), 1, 3)
        fig.update_xaxes(title_text="θ [deg]")
        st.plotly_chart(_style(fig, 360), width="stretch")
        c = st.columns(4)
        c[0].metric("Peak h", f"{ws['h'].max():.0f} W/m²K")
        c[1].metric("Peak heat flux", f"{ws['q_MW_m2'].max():.2f} MW/m²")
        c[2].metric("Heat lost per cycle", f"{perf['Q_wall_J']:.0f} J", f"{100 * perf['Q_wall_J'] / perf['Q_in_J']:.1f} % of Q_in", delta_color="off")
        c[3].metric("Heat to coolant", f"{perf['q_coolant_kW']:.1f} kW")
        st.caption("Heat transfer peaks just after TDC, where gas is hottest and densest and combustion-driven "
                   "turbulence is strongest, while the wall area is smallest. Use the sidebar wall-heat multiplier "
                   "and wall temperature to study ceramic-coated or cold walls.")

    with tabs[3]:
        st.latex(r"\text{FMEP} = 0.97 + 0.15\,N' + 0.05\,N'^2\ \text{bar},\quad N' = N/1000,\qquad P_b = P_i - \text{FMEP}\,\frac{V_{d,tot}N}{120},\qquad \eta_m = \frac{\text{BMEP}}{\text{IMEP}}")
        rpms = np.arange(1000, 9001, 500)
        br = [advanced.friction_breakdown(n, inp.friction_mult) for n in rpms]
        fig = go.Figure()
        for key, col, nm in (("boundary", GREY, "Boundary (rings, cams, accessories)"), ("hydrodynamic", BLUE, "Hydrodynamic (bearings, skirt)"),
                             ("windage", ORANGE, "Windage / oil churning")):
            fig.add_trace(go.Bar(x=rpms, y=[b[key] for b in br], name=nm, marker_color=col))
        fig.update_layout(barmode="stack", title="FMEP breakdown vs speed")
        fig.update_xaxes(title="Engine speed [rpm]")
        fig.update_yaxes(title="FMEP [bar]")
        st.plotly_chart(_style(fig, 360), width="stretch")
        mmap = _mech_map(inp)
        fig = go.Figure(go.Contour(x=mmap["rpm"], y=mmap["map"], z=mmap["eta_m"] * 100, colorscale="Viridis",
                                   contours=dict(showlabels=True), colorbar=dict(title="η_m %")))
        fig.update_xaxes(title="Engine speed [rpm]")
        fig.update_yaxes(title="Manifold pressure (load) [kPa]")
        fig.update_layout(title="Mechanical efficiency map: friction hurts most at light load")
        st.plotly_chart(_style(fig, 400), width="stretch")
        st.caption("Friction barely depends on load, so at part throttle (small IMEP) it eats a much larger share of the "
                   "work. See Lab 3 for a friction model built from piston side-thrust and ring forces.")

    with tabs[4]:
        st.latex(r"\eta_v = \frac{m_{trapped}}{\rho_i V_d},\quad \eta_v \approx \underbrace{\left[1 - \frac{p_e/p_i - 1}{\gamma(r-1)}\right]}_{\text{residual gas}}\underbrace{\frac{T_i}{T_i + \Delta T}}_{\text{charge heating}}\underbrace{f(Z)}_{\text{valve choking}}\,f_{tune},\quad Z = \left(\frac{B}{D_v}\right)^2\frac{\bar S_p}{C_i\,a_i}")
        c = st.columns(2)
        dv = c[0].slider("Intake valve diameter / bore (equivalent single valve)", 0.35, 0.6, 0.5, 0.01)
        tuned = c[1].slider("Intake tuning speed [rpm]", 2500, 8000, 4500, 250)
        ve = _ve(inp, dv, tuned)
        rp = [d["rpm"] for d in ve]
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Volumetric efficiency and its factors", "Brake torque [N·m]"))
        fig.add_trace(go.Scatter(x=rp, y=[d["eta_v"] for d in ve], name="η_v", line=dict(color=ORANGE, width=4)), 1, 1)
        for key, col, nm in (("eta_heat", RED, "charge heating"), ("eta_flow", BLUE, "valve flow f(Z)"),
                             ("eta_tune", GREEN, "tuning"), ("eta_res", GREY, "residual gas")):
            fig.add_trace(go.Scatter(x=rp, y=[d[key] for d in ve], name=nm, line=dict(color=col, dash="dot")), 1, 1)
        fig.add_trace(go.Scatter(x=rp, y=[d["torque_100"] for d in ve], name="η_v = 100 %", line=dict(color=GREY, dash="dash")), 1, 2)
        fig.add_trace(go.Scatter(x=rp, y=[d["torque_ve"] for d in ve], name="with η_v model", line=dict(color=ORANGE, width=3)), 1, 2)
        fig.update_xaxes(title_text="Engine speed [rpm]")
        st.plotly_chart(_style(fig, 420), width="stretch")
        zmax = max(d["Z"] for d in ve)
        st.caption(f"Inlet Mach index reaches Z = {zmax:.2f} at 9000 rpm; above Z ≈ 0.6 the intake valves choke and "
                   "η_v drops quickly (Taylor). Bigger valves move that limit to higher speed.")

    with tabs[5]:
        ph = _phi(inp)
        x = [d["phi"] for d in ph]
        fig = make_subplots(rows=1, cols=3, subplot_titles=("Brake power [kW]", "Brake efficiency [%]", "Peak gas temperature [K]"))
        fig.add_trace(go.Scatter(x=x, y=[d["P"] for d in ph], line=dict(color=BLUE, width=3), showlegend=False), 1, 1)
        fig.add_trace(go.Scatter(x=x, y=[100 * d["eta_b"] for d in ph], line=dict(color=ORANGE, width=3), showlegend=False), 1, 2)
        fig.add_trace(go.Scatter(x=x, y=[d["T_max"] for d in ph], line=dict(color=RED, width=3), showlegend=False), 1, 3)
        for i in (1, 2, 3):
            fig.add_vline(x=1.0, line=dict(color=GREY, dash="dot"), row=1, col=i)
        fig.update_xaxes(title_text="Equivalence ratio φ")
        st.plotly_chart(_style(fig, 380), width="stretch")
        st.caption("φ = (F/A)/(F/A)_stoich. Lean (φ < 1) burns all the fuel with spare oxygen: best efficiency. "
                   "Rich (φ > 1) has fuel left over that can't burn, so the energy released stays at the φ = 1 "
                   "value while fuel use keeps rising: efficiency falls. In real engines peak power sits slightly rich "
                   "(φ ≈ 1.1) because of charge cooling and dissociation, which this single-zone model leaves out.")

    with tabs[6]:
        em = advanced.emissions(res, perf)
        c = st.columns(3)
        c[0].metric("NOx", f"{em['nox_ppm']:.0f} ppm", f"{em['nox_g_kWh']:.1f} g/kWh", delta_color="off")
        c[1].metric("CO", f"{em['co_pct']:.2f} %", f"{em['co_g_kWh']:.1f} g/kWh", delta_color="off")
        c[2].metric("Unburned HC", f"{em['hc_ppm']:.0f} ppm C1", f"{em['hc_g_kWh']:.1f} g/kWh", delta_color="off")
        st.latex(r"\frac{d[\mathrm{NO}]}{dt} = \frac{6\times10^{16}}{\sqrt{T_b}}\exp\!\left(\frac{-69090}{T_b}\right)[\mathrm{O_2}]_e^{1/2}[\mathrm{N_2}]_e\quad\text{(thermal / Zeldovich)}")
        ph = _phi(inp)
        x = [d["phi"] for d in ph]
        fig = make_subplots(rows=1, cols=3, subplot_titles=("NOx [ppm]", "CO [%]", "HC [ppm C1]"))
        fig.add_trace(go.Scatter(x=x, y=[d["nox"] for d in ph], line=dict(color=ORANGE, width=3), showlegend=False), 1, 1)
        fig.add_trace(go.Scatter(x=x, y=[d["co"] for d in ph], line=dict(color=GREY, width=3), showlegend=False), 1, 2)
        fig.add_trace(go.Scatter(x=x, y=[d["hc"] for d in ph], line=dict(color=GREEN, width=3), showlegend=False), 1, 3)
        fig.update_xaxes(title_text="Equivalence ratio φ")
        st.plotly_chart(_style(fig, 360), width="stretch")
        se = _spark_em(inp)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=[d["spark"] for d in se], y=[d["nox"] for d in se], name="NOx [ppm]", line=dict(color=ORANGE, width=3)))
        fig.add_trace(go.Scatter(x=[d["spark"] for d in se], y=[100 * d["eta_b"] for d in se], name="η_b [%]", line=dict(color=BLUE, width=3)), secondary_y=True)
        fig.update_xaxes(title="Spark advance [° BTDC]")
        fig.update_yaxes(title_text="NOx [ppm]", secondary_y=False)
        fig.update_yaxes(title_text="η_b [%]", secondary_y=True)
        fig.update_layout(title="Spark retard: a NOx-vs-efficiency trade-off")
        st.plotly_chart(_style(fig, 360), width="stretch")
        st.caption("Trend models: NOx from the Zeldovich rate in the burned gas (peaks slightly lean, where the gas is "
                   "still hot and oxygen is available; one calibration constant puts the default engine at typical "
                   "engine-out levels); CO from the oxygen deficit on the rich side; HC from fuel trapped in the "
                   "piston-ring crevices at peak pressure (about a third escapes oxidation). A three-way catalyst "
                   "needs φ ≈ 1 to clean up all three at once.")

    with tabs[7]:
        st.markdown("Every input to a real test has measurement or manufacturing uncertainty. Two methods:")
        st.latex(r"S_{Y,X} = \frac{\Delta Y / Y}{\Delta X / X}\ \ \text{(one at a time)},\qquad \sigma_Y \approx \sqrt{\textstyle\sum_i \left(\frac{\partial Y}{\partial X_i}\sigma_{X_i}\right)^2}\ \ \text{(Monte Carlo)}")
        out_key = st.selectbox("Output", [k for k, _ in advanced.OUTPUTS], format_func=lambda k: dict(advanced.OUTPUTS)[k])
        tor = _tornado(inp, 1.0)
        base = tor["base"][out_key]
        rows = sorted(tor["rows"], key=lambda r: abs(r[out_key + "_hi"] - r[out_key + "_lo"]))
        fig = go.Figure()
        fig.add_trace(go.Bar(y=[r["label"] for r in rows], x=[r[out_key + "_lo"] - base for r in rows], orientation="h", name="−1σ", marker_color=BLUE))
        fig.add_trace(go.Bar(y=[r["label"] for r in rows], x=[r[out_key + "_hi"] - base for r in rows], orientation="h", name="+1σ", marker_color=ORANGE))
        fig.update_layout(barmode="overlay", title=f"Tornado chart: change in {dict(advanced.OUTPUTS)[out_key]} for ±1σ inputs (base {base:.3g})")
        st.plotly_chart(_style(fig, 440), width="stretch")
        st.dataframe(pd.DataFrame([dict(Input=r["label"], **{"1σ": f"{r['sigma'] * (100 if r['rel'] else 1):.3g}{' %' if r['rel'] else ''}",
                                                            "Sensitivity S": r[out_key + "_S"]}) for r in reversed(rows)]).round(3),
                     hide_index=True, width="stretch")
        n = st.select_slider("Monte Carlo samples", [50, 100, 200, 400], 100)
        with st.spinner(f"Running {n} random engines…"):
            mc = _mc(inp, n)
        d = mc[out_key]
        fig = go.Figure(go.Histogram(x=d["samples"], nbinsx=30, marker_color=ORANGE))
        fig.add_vline(x=d["mean"], line=dict(color="#fff"), annotation_text="mean")
        fig.add_vline(x=d["lo95"], line=dict(color=RED, dash="dot"), annotation_text="2.5 %")
        fig.add_vline(x=d["hi95"], line=dict(color=RED, dash="dot"), annotation_text="97.5 %")
        fig.update_layout(title=f"Monte Carlo: {dict(advanced.OUTPUTS)[out_key]} = {d['mean']:.4g} ± {2 * d['std']:.3g} (95 %)")
        st.plotly_chart(_style(fig, 380), width="stretch")
        st.caption("Inputs are sampled independently from normal distributions with the 1σ values in the table. "
                   "Combustion efficiency, manifold pressure and speed dominate power; heat transfer, friction and φ "
                   "dominate efficiency.")


# =========================================================================== Lab 1: VCR
def page_lab_vcr(inp: EngineInputs):
    st.markdown("## Lab 1 · Variable compression ratio engine")
    st.caption("An adjustable compression ratio that changes with operating conditions: high r at part load for "
               "efficiency, low r at full load to stay out of knock.")
    st.latex(r"r = \frac{V_d + V_c}{V_c}\ \Rightarrow\ V_c = \frac{V_d}{r-1},\qquad \eta_{Otto} = 1 - r^{1-\gamma},\qquad \text{knock if }\int\frac{dt}{\tau(p,T_u,ON)} \ge 1")
    c = st.columns(3)
    r_lo = c[0].slider("Low CR (full load)", 7.0, 12.0, 9.0, 0.5)
    r_hi = c[1].slider("High CR (part load)", 10.0, 18.0, 14.0, 0.5)
    margin = c[2].slider("Knock margin (integral limit)", 0.5, 1.0, 0.9, 0.05,
                         help="Controller keeps the Livengood–Wu knock integral below this value.")
    lo_res = simulate(replace(inp, cr=r_lo, dtheta=1.0))
    hi_res = simulate(replace(inp, cr=r_hi, dtheta=1.0, p_intake_kpa=min(inp.p_intake_kpa, 60.0)))
    labviews.vcr(lo_res, hi_res)
    st.caption("Original cutaway drawn from the simulated engine: the head, bore and stroke are identical; the "
               "mechanism raises the piston's top-dead-centre position, shrinking the clearance volume V_c. The yellow "
               "control shaft represents the eccentric actuator of a multi-link VCR crank train.")

    st.markdown("### 1 · Knock-limit modelling")
    kc = _knock_cr(replace(inp, dtheta=1.0))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=[d["cr"] for d in kc], y=[d["knock"] for d in kc], name="Knock integral ∫dt/τ", line=dict(color=RED, width=3)))
    fig.add_trace(go.Scatter(x=[d["cr"] for d in kc], y=[d["T_u_max"] for d in kc], name="Peak end-gas T [K]", line=dict(color=BLUE, dash="dot")), secondary_y=True)
    fig.add_hline(y=1.0, line=dict(color=YELLOW, dash="dash"), annotation_text="knock")
    fig.update_xaxes(title="Compression ratio r")
    fig.update_yaxes(title_text="Knock integral", secondary_y=False)
    fig.update_yaxes(title_text="T_u [K]", secondary_y=True)
    fig.update_layout(title=f"Knock vs r at the current load ({inp.p_intake_kpa:.0f} kPa, {inp.octane:.0f} octane, spark {inp.spark_btdc:.0f}° BTDC)")
    st.plotly_chart(_style(fig, 380), width="stretch")
    lim = next((d["cr"] for d in kc if d["knock"] >= 1.0), None)
    st.caption(f"Knock-limited compression ratio at this load: {'r ≈ %.1f' % lim if lim else 'above 16'}. "
               "The end gas is compressed by the rising pressure and auto-ignites if its ignition delay τ runs out "
               "before the flame reaches it.")

    st.markdown("### 2 · Efficiency optimisation vs compression ratio")
    ec = _eta_cr(replace(inp, dtheta=1.0))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[d["cr"] for d in ec], y=[100 * d["eta_otto"] for d in ec], name="Ideal Otto (variable γ ref.)", line=dict(color=GREY, dash="dash")))
    fig.add_trace(go.Scatter(x=[d["cr"] for d in ec], y=[100 * d["eta_i"] for d in ec], name="Indicated η (MBT spark)", line=dict(color=ORANGE, width=3)))
    fig.add_trace(go.Scatter(x=[d["cr"] for d in ec], y=[100 * d["eta_b"] for d in ec], name="Brake η", line=dict(color=BLUE, width=3)))
    kn = [d for d in ec if d["knock"] >= 1.0]
    if kn:
        fig.add_trace(go.Scatter(x=[d["cr"] for d in kn], y=[100 * d["eta_b"] for d in kn], mode="markers", name="would knock",
                                 marker=dict(color=RED, symbol="x", size=11)))
    fig.update_xaxes(title="Compression ratio r")
    fig.update_yaxes(title="Efficiency [%]")
    st.plotly_chart(_style(fig, 380), width="stretch")
    st.caption("Ideal efficiency keeps rising with r, but the real gains flatten: the chamber gets flatter (more wall "
               "area per volume, more heat loss) and friction grows with peak pressure. Knock cuts the curve off long "
               "before the efficiency optimum.")

    st.markdown("### 3 · Adaptive compression schedule")
    with st.spinner("Finding the knock-limited spark and best r at every load (≈ 200 simulations)…"):
        vm = _vcr_map(replace(inp, dtheta=1.0), margin)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Brake efficiency [%] (best spark, knock-free)", "Adaptive r schedule and efficiency gain"),
                        specs=[[{}, {"secondary_y": True}]])
    z = np.where(vm["feasible"], vm["eta"] * 100, np.nan)
    fig.add_trace(go.Heatmap(x=vm["cr"], y=vm["loads"], z=z, colorscale="Viridis", colorbar=dict(title="η_b %", x=0.45)), 1, 1)
    fig.add_trace(go.Scatter(x=vm["best_cr"], y=vm["loads"], mode="lines+markers", name="VCR choice", line=dict(color="#fff", width=3)), 1, 1)
    fig.add_trace(go.Scatter(x=vm["loads"], y=vm["best_cr"], mode="lines+markers", name="VCR r", line=dict(color=GREEN, width=3)), 1, 2)
    gain = [100 * (b / f - 1) if (f and not math.isnan(f) and not math.isnan(b)) else None for b, f in zip(vm["best_eta"], vm["fixed_eta"])]
    fig.add_trace(go.Bar(x=vm["loads"], y=gain, name="fuel saving vs fixed r [%]", marker_color=ORANGE, opacity=0.6), 1, 2, secondary_y=True)
    fig.update_xaxes(title_text="Compression ratio r", row=1, col=1)
    fig.update_yaxes(title_text="Manifold pressure (load) [kPa]", row=1, col=1)
    fig.update_xaxes(title_text="Manifold pressure (load) [kPa]", row=1, col=2)
    fig.update_yaxes(title_text="r", row=1, col=2)
    fig.update_yaxes(title_text="gain [%]", row=1, col=2, secondary_y=True)
    st.plotly_chart(_style(fig, 460), width="stretch")
    df = pd.DataFrame(dict(load_kPa=vm["loads"], VCR_r=vm["best_cr"], eta_VCR=np.round(vm["best_eta"], 4),
                           eta_fixed=np.round(vm["fixed_eta"], 4), gain_pct=np.round(gain, 1).astype(float)))
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption(f"Fixed-CR reference engine: r = {vm['fixed_cr']:.0f}, the highest ratio that is knock-free at full load. "
               "Blank cells in the map are knock-limited even with the spark retarded to TDC. At light load the VCR "
               "engine runs a much higher r and saves fuel; at full load both engines are the same.")


# =========================================================================== Lab 2: combustion
def page_lab_combustion(inp: EngineInputs):
    st.markdown("## Lab 2 · Advanced combustion: pre-chamber ignition, flame propagation, stability")
    st.latex(r"S_L = S_{L0}\left(\frac{T_u}{298}\right)^{\alpha}\left(\frac{p}{p_0}\right)^{\beta},\quad S_T = S_L\left[1 + C\left(\frac{u'}{S_L}\right)^{0.7}\right],\quad u_{front} = S_T\,\frac{\rho_u}{\rho_b},\quad \Delta\theta_b = 6N\,\frac{d_{flame}}{u_{front}}")
    phi = st.slider("Equivalence ratio for this lab", 0.6, 1.2, float(min(max(inp.phi, 0.6), 1.2)), 0.01, key="lab2_phi")
    case = replace(inp, phi=phi, dtheta=1.0)
    with st.spinner("Simulating each ignition system…"):
        modes = _flame_modes(case)
    cols = [ORANGE, BLUE, GREEN]
    views = []
    for (name, r), col in zip(modes.items(), cols):
        fs = r["flame"]
        views.append(dict(name=name, color=col, jets=fs["jets"], spark=-r["inputs"].spark_btdc, burn=fs["burn_deg"],
                          u_front=fs["u_front"], expansion=fs["expansion"],
                          xb=labviews._grid(r["res"], r["res"].x_b),
                          radius_table=flame.flame_radius_tables(fs["jets"])))
    labviews.flame(views, inp.bore_mm)
    rows = []
    for name, r in modes.items():
        fs, p = r["flame"], r["perf"]
        ang = advanced.burn_angles(r["res"])
        rows.append({"Ignition": name, "S_L [m/s]": fs["S_L"], "S_T [m/s]": fs["S_T"], "front speed [m/s]": fs["u_front"],
                     "flame travel [mm]": fs["d_flame_mm"], "development [deg]": fs["theta_d"], "rapid burn [deg]": fs["theta_b"],
                     "0–100 % burn [deg]": fs["burn_deg"], "MBT spark [° BTDC]": r["inputs"].spark_btdc, "CA50": ang["CA50"],
                     "η_b": p["eta_brake"], "P_max [bar]": p["p_max_bar"], "knock integral": p["knock_value"]})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    st.caption("A pre-chamber is a small cavity around the spark plug connected to the main chamber by several "
               "nozzles. The charge ignites inside, and hot turbulent jets light the main charge at many points: the "
               "flame has less distance to travel, development is faster, and the burn is shorter, which lets the "
               "engine run leaner and more advanced phasing without knock.")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Mass fraction burned", "Cylinder pressure [bar]"))
    for (name, r), col in zip(modes.items(), cols):
        sl = r["res"].closed_slice
        fig.add_trace(go.Scatter(x=r["res"].theta[sl], y=r["res"].x_b[sl], name=name, line=dict(color=col, width=3)), 1, 1)
        fig.add_trace(go.Scatter(x=r["res"].theta[sl], y=r["res"].p[sl] / 1e5, name=name, showlegend=False, line=dict(color=col, width=3)), 1, 2)
    fig.update_xaxes(range=[-60, 120], title_text="θ [deg]")
    st.plotly_chart(_style(fig, 380), width="stretch")

    st.markdown("### Combustion stability (cycle-to-cycle variation)")
    st.latex(r"\mathrm{COV}_{IMEP} = \frac{\sigma_{IMEP}}{\overline{IMEP}}\times 100\,\%,\qquad \frac{\sigma_{\theta_d}}{\theta_d} = c_0\,\frac{S_{L,ref}}{S_L}")
    mode = st.radio("Ignition system", list(flame.IGNITION), horizontal=True)
    cv = _cycvar(case, mode, 40)
    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"40 consecutive cycles · COV_IMEP = {cv['cov']:.2f} %", "IMEP of each cycle [bar]"))
    for i, (th, p) in enumerate(cv["traces"]):
        fig.add_trace(go.Scatter(x=th, y=p, line=dict(color=ORANGE, width=1), opacity=0.35, showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=np.arange(1, len(cv["imep"]) + 1), y=cv["imep"], mode="lines+markers", line=dict(color=BLUE), showlegend=False), 1, 2)
    fig.update_xaxes(range=[-60, 120], row=1, col=1, title_text="θ [deg]")
    fig.update_xaxes(title_text="cycle", row=1, col=2)
    st.plotly_chart(_style(fig, 380), width="stretch")
    with st.spinner("Lean-limit sweep for every ignition system…"):
        ll = _lean_limit(replace(inp, dtheta=1.0))
    fig = go.Figure()
    for (name, col) in zip(flame.IGNITION, cols):
        pts = [d for d in ll if d["mode"] == name]
        fig.add_trace(go.Scatter(x=[d["phi"] for d in pts], y=[min(d["cov"], 40) for d in pts], name=name, mode="lines+markers", line=dict(color=col, width=3)))
    fig.add_hline(y=5, line=dict(color=YELLOW, dash="dash"), annotation_text="driveability limit 5 %")
    fig.add_hline(y=10, line=dict(color=RED, dash="dot"), annotation_text="lean limit 10 %")
    fig.update_xaxes(title="Equivalence ratio φ (leaner →)", autorange="reversed")
    fig.update_yaxes(title="COV of IMEP [%] (capped at 40)")
    fig.update_layout(title="Combustion stability and the lean limit")
    st.plotly_chart(_style(fig, 400), width="stretch")
    st.caption("Lean mixtures burn slowly (lower S_L), so the early flame is fragile and each cycle differs. "
               "Pre-chamber jets make ignition robust and extend the stable lean limit, which is how modern "
               "lean-burn and racing engines gain efficiency and cut NOx.")


# =========================================================================== Lab 3: architecture
def page_lab_architecture(inp: EngineInputs):
    st.markdown("## Lab 3 · Alternative piston architectures")
    st.caption("The conventional slider-crank compared with a Scotch yoke and an opposed-piston engine, all running "
               "the same Otto cycle at the same total displacement, bore, stroke and compression ratio.")
    case = replace(inp, dtheta=0.5)
    with st.spinner("Simulating each mechanism…"):
        out = _arch(case)
    op = next(o for o in out if o["kind"] == "opposed")
    labviews.mechanisms(simulate(replace(inp, dtheta=1.0)), op["res"].geom.clearance_height * 1000.0,
                        op["res"].geom.lead_deg)
    st.markdown("### Mechanical efficiency comparison")
    c = st.columns(3)
    for col, o in zip(c, out):
        col.metric(o["name"], f"η_m {100 * o['eta_m']:.1f} %", f"η_b {100 * o['eta_b']:.1f} %", delta_color="off")
    df = pd.DataFrame([{"Mechanism": o["name"], "cylinders": o["n_cyl"], "pistons": o["n_pistons"], "V_d/cyl [cm³]": o["Vd_cyl_cc"],
                        "IMEP [bar]": o["imep_bar"], "FMEP [bar]": o["fmep_bar"], "BMEP [bar]": o["bmep_bar"],
                        "η_i": o["eta_i"], "η_m": o["eta_m"], "η_b": o["eta_b"], "brake P [kW]": o["P_b_kW"],
                        "heat loss [% Q_in]": o["heat_loss_pct"], "A/V at TDC [1/m]": o["A_over_V_tdc"],
                        "peak side thrust [N]": o["side_max_N"]} for o in out]).round(3)
    st.dataframe(df, hide_index=True, width="stretch")
    fig = go.Figure()
    keys = [("skirt", "Piston skirt (side thrust)", ORANGE), ("rings", "Piston rings", PINK), ("yoke", "Yoke slider", RED),
            ("bearings", "Bearings", BLUE), ("valvetrain", "Valvetrain", GREEN), ("gears", "Crank gear train", YELLOW),
            ("accessories", "Pumps + alternator", GREY)]
    for k, nm, col in keys:
        fig.add_trace(go.Bar(x=[o["name"] for o in out], y=[o["friction"][k] for o in out], name=nm, marker_color=col))
    fig.update_layout(barmode="stack", title="Friction mean effective pressure, built from the simulated forces")
    fig.update_yaxes(title="FMEP [bar]")
    st.plotly_chart(_style(fig, 420), width="stretch")
    st.latex(r"W_{skirt} = \oint \mu_s\,|F_{gas}\tan\beta|\,|dx|,\quad W_{ring} = \oint \mu_r\,(F_t + p\,\pi B\,w)\,|dx|,\quad W_{yoke} = \oint \mu_y\,|F_{gas}|\,|a\cos\theta\,d\theta|")
    st.caption("Opposed piston: no cylinder head, so the surface-to-volume ratio at TDC is much smaller and less heat "
               "is lost; no valvetrain (ports in the liner), but two crankshafts must be geared together. Scotch "
               "yoke: no rod angularity (no skirt side load, no second-order shaking), but the slider block carries "
               "the full gas load while sliding, so friction is high. Real opposed-piston engines are usually "
               "two-strokes; here every mechanism runs the same four-stroke Otto cycle so only the mechanism changes.")
    fig = go.Figure()
    for o, col in zip(out, (ORANGE, BLUE, GREEN)):
        r = o["res"]
        fig.add_trace(go.Scatter(x=r.theta, y=r.V / r.geom.Vmax, name=o["name"], line=dict(color=col, width=3)))
    fig.update_xaxes(title="θ [deg]", range=[-180, 180])
    fig.update_yaxes(title="V / V_max")
    fig.update_layout(title="Volume–crank-angle curves of each mechanism")
    st.plotly_chart(_style(fig, 360), width="stretch")
    st.markdown("### Crank-slider alternative: connecting-rod length")
    sd = _side(case)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=[d["l_over_a"] for d in sd], y=[d["side_max"] for d in sd], name="peak side thrust [N]", line=dict(color=ORANGE, width=3)))
    fig.add_trace(go.Scatter(x=[d["l_over_a"] for d in sd], y=[d["skirt_fmep"] for d in sd], name="skirt FMEP [bar]", line=dict(color=BLUE, width=3)), secondary_y=True)
    fig.update_xaxes(title="Rod ratio l / a")
    fig.update_yaxes(title_text="Side thrust [N]", secondary_y=False)
    fig.update_yaxes(title_text="FMEP [bar]", secondary_y=True)
    st.plotly_chart(_style(fig, 360), width="stretch")
    st.caption("A longer rod reduces the rod angle β and the side thrust, lowering skirt friction, at the cost of a "
               "taller, heavier engine. The Scotch yoke is the limit l → ∞.")


# =========================================================================== Lab 4: hybrid
def page_lab_hybrid(inp: EngineInputs):
    st.markdown("## Lab 4 · Hybrid Otto engine")
    st.caption("An Otto engine paired with an electric motor/generator and a battery. The engine map comes from the "
               "cycle simulator; the vehicle drives a cycle; an energy-management strategy decides who supplies the power.")
    c = st.columns(3)
    preset = c[0].selectbox("Engine", ["Sedan I4 · 2.0 L", "Compact car I3 · 1.0 L", "Inline-6 · 3.0 L", "Turbo I4 · 2.0 L"])
    cyc = c[1].selectbox("Drive cycle", hybrid.CYCLES)
    strat = c[2].selectbox("Energy management", ["Rule-based", "Engine only (no EMS)"],
                           help="Rule-based: EV mode at low power, engine on its best-efficiency line, motor assist, "
                                "regen. 'Engine only' still regenerates but never uses EV mode or SOC steering.")
    with st.expander("Vehicle and battery"):
        v = st.columns(4)
        veh = dict(hybrid.VEHICLE)
        hy = dict(hybrid.HYBRID)
        veh["mass"] = v[0].number_input("Vehicle mass [kg]", 800, 3000, int(veh["mass"]), 50)
        hy["P_motor_kW"] = v[1].number_input("Motor power [kW]", 10, 200, int(hy["P_motor_kW"]), 5)
        hy["E_batt_kWh"] = v[2].number_input("Battery [kWh]", 0.5, 20.0, float(hy["E_batt_kWh"]), 0.1)
        hy["P_ev_kW"] = v[3].number_input("EV-mode power limit [kW]", 0.0, 40.0, float(hy["P_ev_kW"]), 1.0)
    einp = replace(EngineInputs(**to_inputs_kwargs(PRESETS[preset])), dtheta=1.0)
    with st.spinner("Building the engine operating map (≈ 100 simulations)…"):
        m = _engine_map(einp)
    t, vel = hybrid.drive_cycle(cyc)
    conv = hybrid.run_conventional(m, t, vel, veh)
    hyb = hybrid.run_hybrid(m, t, vel, veh, hy, strat)
    k = st.columns(5)
    k[0].metric("Conventional [L/100 km]", f"{conv['L_100km']:.2f}", f"{235.2 / conv['L_100km']:.0f} mpg", delta_color="off")
    k[1].metric("Hybrid [L/100 km]", f"{hyb['L_100km']:.2f}", f"{235.2 / hyb['L_100km']:.0f} mpg", delta_color="off")
    k[2].metric("Fuel saved", f"{100 * (1 - hyb['L_100km'] / conv['L_100km']):.0f} %")
    k[3].metric("Regen recovered", f"{hyb['E_regen_kWh'] * 1000:.0f} Wh", f"conv. brakes waste {conv['E_brake_kWh'] * 1000:.0f} Wh", delta_color="off")
    k[4].metric("Distance", f"{conv['dist_km']:.1f} km", f"final SOC {100 * hyb['soc_end']:.0f} %", delta_color="off")
    labviews.hybrid(hyb, t, vel, cyc)

    st.markdown("### Engine operating map")
    fig = go.Figure()
    fig.add_trace(go.Contour(x=m["rpm"], y=m["map"], z=np.clip(m["bsfc"], 200, 600), colorscale="Turbo",
                             contours=dict(showlabels=True, start=220, end=600, size=20), colorbar=dict(title="BSFC g/kWh"),
                             name="BSFC"))
    fig.update_xaxes(title="Engine speed [rpm]")
    fig.update_yaxes(title="Manifold pressure (load) [kPa]")
    fig.update_layout(title=f"{preset}: brake-specific fuel consumption map")
    c1, c2 = st.columns(2)
    c1.plotly_chart(_style(fig, 420), width="stretch")
    fig = go.Figure()
    for i, mp in enumerate(m["map"]):
        fig.add_trace(go.Scatter(x=m["rpm"], y=m["torque"][i], name=f"{mp:.0f} kPa", line=dict(width=1), showlegend=False,
                                 marker=dict(color=m["bsfc"][i], colorscale="Turbo", cmin=220, cmax=600), mode="lines+markers"))
    ool = m["ool"]
    fig.add_trace(go.Scatter(x=ool["rpm"], y=ool["torque"], name="optimal operating line", line=dict(color="#fff", width=4)))
    on = hyb["P_eng"] > 0
    tq_h = hyb["P_eng"][on] * 1000 / (2 * np.pi * np.maximum(hyb["rpm"][on], 1) / 60)
    fig.add_trace(go.Scatter(x=hyb["rpm"][on], y=tq_h, mode="markers", name="hybrid operating points", marker=dict(color=GREEN, size=5, opacity=0.5)))
    con = (conv["P_eng"] > 0) & ~np.isnan(conv["bsfc"])
    tq_c = conv["P_eng"][con] * 1000 / (2 * np.pi * conv["rpm"][con] / 60)
    fig.add_trace(go.Scatter(x=conv["rpm"][con], y=tq_c, mode="markers", name="conventional operating points", marker=dict(color=RED, size=5, opacity=0.4)))
    fig.update_xaxes(title="Engine speed [rpm]")
    fig.update_yaxes(title="Brake torque [N·m]")
    fig.update_layout(title="Where each powertrain runs the engine")
    c2.plotly_chart(_style(fig, 420), width="stretch")
    st.caption("The conventional car runs the engine wherever the gearbox puts it, mostly at light load where BSFC is "
               "high. The hybrid switches the engine off at low power and otherwise runs it on the optimal operating "
               "line, storing or adding the difference with the motor.")

    st.markdown("### Power split over the drive cycle")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("Vehicle speed [km/h]", "Power [kW]", "Battery state of charge [%]"))
    fig.add_trace(go.Scatter(x=t, y=vel * 3.6, line=dict(color=GREEN), showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=hyb["P_wheel"], name="wheel demand", line=dict(color=GREY)), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=hyb["P_eng"], name="engine", line=dict(color=ORANGE)), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=hyb["P_mot"], name="motor (+ assist / − regen & charge)", line=dict(color=BLUE)), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=hyb["soc"] * 100, line=dict(color=PINK), showlegend=False), 3, 1)
    fig.update_xaxes(title_text="time [s]", row=3, col=1)
    st.plotly_chart(_style(fig, 640), width="stretch")
    modes = pd.Series(hyb["mode"]).value_counts()
    fig = go.Figure(go.Pie(labels=modes.index, values=modes.values, hole=0.5,
                           marker=dict(colors=[ORANGE, BLUE, GREEN, PINK, YELLOW, GREY][:len(modes)])))
    fig.update_layout(title="Time in each operating mode")
    st.plotly_chart(_style(fig, 340), width="stretch")
    st.latex(r"P_{wheel} = v\left(m\,a + m g C_{rr} + \tfrac12 \rho C_d A v^2\right),\qquad \dot m_f = \frac{\mathrm{BSFC}(N, T)\,P_{eng}}{3600},\qquad \Delta SOC = \frac{\int P_{batt}\,dt}{E_{batt}}")
    st.caption("Fuel is compared at equal battery charge: any difference between the final and initial state of "
               "charge is converted to fuel at the engine's average efficiency (charge-sustaining correction).")
