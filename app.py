"""
OTTO BENCH: a virtual engine lab for AME 310.

Closed-system piston-cylinder (category 1) running a four-stroke Otto cycle.
Run with:   streamlit run app.py

Layout of the code
  engine_sim/properties.py  ideal-gas property model (constant or variable cp)
  engine_sim/geometry.py    slider-crank kinematics, volume, wall area
  engine_sim/layouts.py     cylinder arrangements: firing order, balance, bearings
  engine_sim/combustion.py  Wiebe heat release, fuel energy, knock model
  engine_sim/cycle.py       first-law ODE integrated with RK4 (the solver)
  engine_sim/analysis.py    performance, engineering notes, validation helpers
  engine_sim/health.py      cooling, compression, starting, rod loads, fault codes
  engine_sim/missions.py    challenge definitions and grading (game mechanics)
  engine_sim/parts.py       Engine Builder parts catalog, fit rules and levels
  engine_sim/presets.py     default controls, preset engines, slider ranges
  ui/dashboard.py + .html   animated gauge dashboard with warning lights
  ui/plots.py               detailed Plotly figures
  ui/help_text.py           plain-language help for every control
  ui/tutorial.py            guided tutorial steps
  app.py                    Streamlit user interface (this file)
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import streamlit as st

from engine_sim.analysis import (
    ideal_otto_check,
    min_piston_mass_g,
    otto_efficiency,
    performance,
    rpm_sweep,
    warnings_for,
)
from engine_sim.cycle import EngineInputs, simulate
from engine_sim.health import ROD_GRADES, STARTER_FACTORS, diagnose
from engine_sim.layouts import LAYOUTS, layout_for
from engine_sim.missions import MISSIONS, grade, stars
from engine_sim.parts import (
    BLOCKS,
    CRANKS,
    HEADS,
    INDUCTION,
    LEVELS,
    PISTONS,
    RODS,
    Build,
    build_inputs,
    check_fit,
    ecu_tune,
    volumetric_efficiency,
)
from engine_sim.presets import DEFAULTS, PRESETS, RANGES
from engine_sim.properties import R_AIR
from ui import plots
from ui.dashboard import render_dashboard
from ui.help_text import HELP, RESULTS_HELP
from ui.tutorial import STEPS
from ui import pages_extra

st.set_page_config(page_title="Otto Bench · Virtual Engine Lab", page_icon="⚙️", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;700&family=Share+Tech+Mono&display=swap');
    h1, h2, h3 { font-family: 'Chakra Petch', sans-serif !important; letter-spacing: .12em; text-transform: uppercase; }
    [data-testid="stMetricValue"] { font-family: 'Share Tech Mono', monospace; }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-size: 0.95rem; letter-spacing: .2em; }
    .block-container { padding-top: 1.6rem; }
    .badge { display: inline-block; font-family: 'Chakra Petch', sans-serif; font-weight: 700; font-size: .72rem;
             letter-spacing: .15em; padding: 2px 8px; border: 1px solid #ff9f1c; color: #ff9f1c; margin-left: 6px; }
    .badge.adv { border-color: #ff4545; color: #ff4545; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- controls
# Every control is stored in st.session_state under these keys so presets,
# challenges, the tutorial and the builder can load a setup by writing to them.
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("cases", {})
st.session_state.setdefault("mission_log", {})
st.session_state.setdefault("build_log", {})
st.session_state.setdefault("tut_step", 0)


def load_setup(setup: dict) -> None:
    """Callback: write a set of control values (runs before widgets are drawn)."""
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state["size_mode"] = "Bore & stroke"
    for k, v in setup.items():
        st.session_state[k] = v
    lay = layout_for(setup.get("layout"), setup.get("n_cyl", 1))
    st.session_state["layout"] = lay.key
    st.session_state["n_cyl"] = lay.n_cyl


def _slider(container, label, key, **kw):
    lo, hi, step = RANGES[key]
    return container.slider(label, lo, hi, key=key, step=step, help=HELP.get(key), **kw)


def sidebar_controls() -> EngineInputs:
    sb = st.sidebar
    sb.markdown("### Engine presets")
    preset = sb.selectbox("Preset", list(PRESETS), label_visibility="collapsed")
    sb.button("Load preset", on_click=load_setup, args=(PRESETS[preset],), width="stretch")

    sb.markdown("### Geometry")
    sb.selectbox("Layout", list(LAYOUTS), key="layout", format_func=lambda k: LAYOUTS[k].name,
                 help=HELP["layout"])
    lay = LAYOUTS[st.session_state.layout]
    st.session_state.n_cyl = lay.n_cyl
    sb.caption(f"{lay.blurb}  \nFiring order {lay.firing_order} · "
               f"{'even' if lay.even_fire else 'uneven'} firing every "
               f"{'/'.join(f'{x:.0f}' for x in sorted(set(lay.firing_intervals)))}° · "
               f"{lay.mains} main bearings")
    sb.radio("Size the cylinder by", ["Bore & stroke", "Displacement"], key="size_mode", horizontal=True,
             help=HELP["size_mode"])
    if st.session_state.size_mode == "Bore & stroke":
        _slider(sb, "Bore [mm]", "bore_mm")
        _slider(sb, "Stroke [mm]", "stroke_mm")
        bore, stroke = st.session_state.bore_mm, st.session_state.stroke_mm
    else:
        sb.slider("Displacement per cylinder [cm³]", 50.0, 1000.0, key="disp_cc", step=5.0, help=HELP["disp_cc"])
        sb.slider("Bore / stroke ratio", 0.6, 1.6, key="bs_ratio", step=0.05, help=HELP["bs_ratio"])
        vd = st.session_state.disp_cc * 1e3  # mm^3
        bore = (4 * vd * st.session_state.bs_ratio / math.pi) ** (1 / 3)
        stroke = bore / st.session_state.bs_ratio
    vd_cc = math.pi / 4 * bore**2 * stroke / 1000
    sb.caption(f"Bore {bore:.1f} mm · stroke {stroke:.1f} mm · {vd_cc:.0f} cm³/cyl · "
               f"**{vd_cc * lay.n_cyl / 1000:.2f} L total**")
    _slider(sb, "Compression ratio  r = V_max / V_min", "cr")
    _slider(sb, "Con-rod length / stroke", "rod_to_stroke")

    sb.markdown("### Operating point")
    _slider(sb, "Engine speed [rpm]", "rpm")
    _slider(sb, "Manifold pressure [kPa]  (throttle / boost)", "p_intake_kpa")
    _slider(sb, "Intake / outside air temperature [°C]", "T_intake_C")
    _slider(sb, "Equivalence ratio φ  (fuel / air ÷ stoich.)", "phi")
    sb.caption(f"Air–fuel ratio {14.7 / st.session_state.phi:.1f} : 1")
    sb.select_slider("Fuel octane", options=[87, 91, 93, 100], key="octane", help=HELP["octane"])
    _slider(sb, "Spark advance [° before TDC]", "spark_btdc")
    _slider(sb, "Burn duration [° crank]", "burn_deg")
    sb.toggle("Ideal Otto (instant constant-volume combustion)", key="ideal_combustion",
              help=HELP["ideal_combustion"])

    with sb.expander("Engine condition & cooling"):
        _slider(st, "Radiator capacity [% of stock]", "radiator_pct")
        _slider(st, "Ring / valve leakage [% of charge]", "leak_pct")
        st.selectbox("Battery & starter", list(STARTER_FACTORS), key="starter", help=HELP["starter"])
        st.selectbox("Connecting rods", list(ROD_GRADES), key="rod_grade", help=HELP["rod_grade"])
    with sb.expander("Heat transfer, friction & piston"):
        _slider(st, "Wall heat transfer (× Woschni)", "heat_transfer_mult")
        _slider(st, "Cylinder wall temperature [°C]", "T_wall_C")
        _slider(st, "Friction (× Heywood FMEP)", "friction_mult")
        _slider(st, "Reciprocating mass per cyl. [g]", "piston_mass_g")
        st.caption(f"Lightest realistic piston for a {bore:.0f} mm bore ≈ {min_piston_mass_g(bore):.0f} g")
        _slider(st, "Combustion efficiency", "eta_comb")
    with sb.expander("Gas model & solver"):
        st.toggle("Variable specific heats cp(T)", key="variable_cp", help=HELP["variable_cp"])
        st.slider("γ = cp/cv (constant-cp model)", 1.25, 1.40, key="gamma", step=0.005, help=HELP["gamma"],
                  disabled=st.session_state.variable_cp)
        st.select_slider("RK4 step Δθ [deg]", options=[0.1, 0.25, 0.5, 1.0, 2.0], key="dtheta", help=HELP["dtheta"])

    s = st.session_state
    return EngineInputs(
        bore_mm=float(bore), stroke_mm=float(stroke), rod_to_stroke=float(s.rod_to_stroke), cr=float(s.cr),
        n_cyl=lay.n_cyl, layout=lay.key, rpm=float(s.rpm), p_intake_kpa=float(s.p_intake_kpa),
        T_intake_C=float(s.T_intake_C), phi=float(s.phi), octane=float(s.octane), spark_btdc=float(s.spark_btdc),
        burn_deg=float(s.burn_deg), ideal_combustion=bool(s.ideal_combustion),
        heat_transfer_mult=float(s.heat_transfer_mult), T_wall_C=float(s.T_wall_C), eta_comb=float(s.eta_comb),
        piston_mass_g=float(s.piston_mass_g), friction_mult=float(s.friction_mult),
        variable_cp=bool(s.variable_cp), gamma=float(s.gamma), dtheta=float(s.dtheta),
        radiator_pct=float(s.radiator_pct), leak_pct=float(s.leak_pct), starter=str(s.starter),
        rod_grade=str(s.rod_grade),
    )


@st.cache_data(show_spinner=False, max_entries=128)
def run_sim(inp: EngineInputs):
    res = simulate(inp)
    perf = performance(res)
    return res, perf, warnings_for(perf, inp), diagnose(perf, inp)


@st.cache_data(show_spinner=False, max_entries=16)
def run_sweep(inp: EngineInputs):
    top = max(7000.0, inp.rpm * 1.2)
    return rpm_sweep(inp, np.linspace(1000.0, top, 14))


@st.cache_data(show_spinner=False)
def run_validation(cr: float):
    otto = [ideal_otto_check(r) for r in (6, 8, 10, 12, 14)]
    conv = []
    for h in (2.0, 1.0, 0.5, 0.25, 0.1):
        r = simulate(EngineInputs(dtheta=h))
        p = performance(r)
        conv.append(dict(step=h, W_net=p["W_net_J"], p_max=p["p_max_bar"], eta_i=p["eta_indicated"],
                         residual=abs(r.energy_residual)))
    return otto, conv


def inputs_from(setup: dict, dtheta: float = 0.5) -> EngineInputs:
    from engine_sim.presets import to_inputs_kwargs

    kw = to_inputs_kwargs(setup)
    kw["dtheta"] = dtheta
    return EngineInputs(**kw)


# --------------------------------------------------------------------------- shared views
def show_warnings(warns, diag):
    if not diag["faults"] and not warns:
        st.success("All systems normal: no fault codes and every operating limit is OK.")
    for f in diag["faults"]:
        box = st.error if f["level"] == "danger" else st.warning
        box(f"**{f['code']} · {f['title']}.** {f['plain']}  \n*Fix:* {f['fix']}")
    for lvl, msg in warns:
        {"danger": st.error, "warning": st.warning, "info": st.info}[lvl](msg)


def metric_row(perf):
    c = st.columns(6)
    c[0].metric("Brake power", f"{perf['brake_power_kW']:.1f} kW", f"{perf['brake_power_hp']:.0f} hp",
                delta_color="off", help=RESULTS_HELP["power"])
    c[1].metric("Brake torque", f"{perf['brake_torque_Nm']:.1f} N·m", help=RESULTS_HELP["torque"])
    c[2].metric("Brake thermal eff.", f"{100 * perf['eta_brake']:.1f} %",
                f"ideal Otto {100 * perf['eta_otto']:.1f} %", delta_color="off", help=RESULTS_HELP["eff"])
    c[3].metric("Peak pressure", f"{perf['p_max_bar']:.1f} bar", f"at {perf['theta_pmax']:+.0f}°",
                delta_color="off", help=RESULTS_HELP["pmax"])
    c[4].metric("Peak temperature", f"{perf['T_max_K']:.0f} K", help=RESULTS_HELP["tmax"])
    c[5].metric("BMEP", f"{perf['bmep_bar']:.2f} bar", f"IMEP {perf['imep_bar']:.2f}", delta_color="off",
                help=RESULTS_HELP["bmep"])
    h = st.columns(6)
    h[0].metric("Coolant", f"{perf['coolant_C']:.0f} °C", f"{perf['q_coolant_kW']:.0f} kW to radiator",
                delta_color="off", help=RESULTS_HELP["coolant"])
    h[1].metric("Compression test", f"{perf['cranking_psi']:.0f} psi", help=HELP["leak_pct"])
    h[2].metric("Rod load", f"{perf['rod_load_pct']:.0f} %", help=RESULTS_HELP["rodload"])
    h[3].metric("Vibration", f"{perf['vibration_index']:.2f}", f"{perf['shake_force_N'] / 1000:.1f} kN shake",
                delta_color="off", help=RESULTS_HELP["vibration"])
    h[4].metric("Starter margin", f"{perf['starter_margin']:.2f} ×", help=HELP["starter"])
    h[5].metric("Fuel use (BSFC)", "—" if math.isnan(perf["bsfc_g_kWh"]) else f"{perf['bsfc_g_kWh']:.0f} g/kWh",
                help=RESULTS_HELP["bsfc"])


def energy_table(perf):
    rows = [
        ("Fuel chemical energy released, Q_in", perf["Q_in_J"]),
        ("Heat lost to cylinder walls, Q_wall", -perf["Q_wall_J"]),
        ("Gross boundary work (compression + expansion)", perf["W_closed_J"]),
        ("Pumping work (intake + exhaust strokes)", perf["W_pump_J"]),
        ("Net indicated work, W_net", perf["W_net_J"]),
        ("Heat rejected in exhaust blowdown", -perf["Q_out_J"]),
    ]
    df = pd.DataFrame(rows, columns=["Per cylinder, per cycle", "Energy [J]"])
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"Energy [J]": st.column_config.NumberColumn(format="%.1f")})


def save_case_buttons(inp, where: str):
    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button("💾 Save as Case A", key=f"saveA_{where}", width="stretch"):
        st.session_state.cases["Case A"] = inp
        st.toast("Saved current setup as Case A")
    if c2.button("💾 Save as Case B", key=f"saveB_{where}", width="stretch"):
        st.session_state.cases["Case B"] = inp
        st.toast("Saved current setup as Case B")
    c3.caption("Save two setups, then open **Compare** in the main menu to see them side by side.")


def detail_tabs(res, perf, inp):
    t1, t2, t3, t4, t5, t6 = st.tabs(["P–V diagram", "P, T, V vs time", "Energy balance", "Crank torque",
                                      "Combustion & knock", "Torque / power curve"])
    with t1:
        log = st.toggle("Log–log axes (compression and expansion become straight lines, slope −γ)", key="pvlog")
        st.plotly_chart(plots.pv_diagram(res, log), width="stretch")
    with t2:
        st.plotly_chart(plots.ptv_vs_time(res), width="stretch")
    with t3:
        st.plotly_chart(plots.energy_plot(res), width="stretch")
        energy_table(perf)
        st.caption(f"First-law residual ΔU − (Q − W) for the closed part: {res.energy_residual:.2e} J "
                   f"({perf['energy_residual_pct']:.1e} % of Q_in). Trapped mass {perf['m_trapped_mg']:.1f} mg "
                   "stays constant while the valves are shut.")
    with t4:
        st.plotly_chart(plots.torque_plot(res, perf), width="stretch")
        tq = res.torque_total[:-1]
        st.caption(f"Gas torque = (P − P_crankcase)·A_p·dx/dθ. Inertia torque = −m_recip·a_piston·dx/dθ, "
                   "which averages to zero over a cycle but dominates at high rpm. The mean of the curve "
                   f"equals W_net / 4π. {perf['layout_name']}: total crank torque swings between "
                   f"{tq.min():.0f} and {tq.max():.0f} N·m (firing order {perf['firing_order']}).")
    with t5:
        st.plotly_chart(plots.burn_plot(res), width="stretch")
        st.caption(f"Knock integral ∫dt/τ = {perf['knock_value']:.2f} (knock if it reaches 1 before 90 % of the "
                   "charge has burned). τ from the Douaud–Eyzat correlation.")
    with t6:
        with st.spinner("Sweeping engine speed…"):
            sw = run_sweep(inp)
        st.plotly_chart(plots.sweep_plot(sw, inp.rpm), width="stretch")
        best = max(sw, key=lambda d: d["brake_power_kW"])
        st.caption(f"Peak power ≈ {best['brake_power_kW']:.1f} kW at {best['rpm']:.0f} rpm. "
                   "Power falls at high rpm because friction (FMEP) grows with speed.")


# --------------------------------------------------------------------------- pages
def page_tutorial():
    steps = STEPS
    i = min(st.session_state.tut_step, len(steps) - 1)
    step = steps[i]
    st.markdown("## Tutorial · how an engine works")
    st.progress((i + 1) / len(steps), text=f"Step {i + 1} of {len(steps)} · {step['title']}")
    nav = st.columns([1, 1, 4])
    if nav[0].button("◀ Back", disabled=i == 0, width="stretch"):
        st.session_state.tut_step = i - 1
        st.rerun()
    if nav[1].button("Next ▶", disabled=i == len(steps) - 1, type="primary", width="stretch"):
        st.session_state.tut_step = i + 1
        st.rerun()
    st.markdown(f"### {step['title']}")
    if step.get("param"):
        st.caption(f"Control in the sidebar: **{step['param']}**")
    st.markdown(step["body"])

    if "dashboard" in step:
        res, perf, warns, diag = run_sim(inputs_from(step["dashboard"]))
        render_dashboard(res, perf, warns, diag=diag)
        return
    if "before" not in step:
        return

    a = run_sim(inputs_from(step["before"]))
    b = run_sim(inputs_from(step["after"]))
    cols = st.columns(len(step["metrics"]))
    for col, (label, key, fmt, mult) in zip(cols, step["metrics"]):
        va, vb = a[1][key] * mult, b[1][key] * mult
        delta = vb - va
        col.metric(label, fmt.format(vb), f"{delta:+.3g} (was {fmt.format(va)})", delta_color="off")
    st.info(f"**What to notice:** {step['notice']}")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(plots.compare_overlay({"Before": a[0], "After": b[0]}), width="stretch")
    with c2:
        st.markdown("**Warning lights after the change**")
        if b[3]["faults"]:
            for f in b[3]["faults"]:
                (st.error if f["level"] == "danger" else st.warning)(f"**{f['code']} · {f['title']}**")
        else:
            st.success("None: engine healthy.")
        st.button("Load the 'after' engine into the sidebar", on_click=load_setup, args=(step["after"],),
                  width="stretch", key=f"tut_load_{i}")
        st.caption("Then open 🏁 Free play to see it on the full dashboard and keep experimenting.")


def page_free_play(inp):
    res, perf, warns, diag = run_sim(inp)
    st.markdown("## Free play · engine test cell")
    st.caption("Change any control in the sidebar (hover the ? next to each one for what it does) and press "
               "▶ START on the dashboard. Everything is recalculated from the first law each time.")
    render_dashboard(res, perf, warns, diag=diag)
    metric_row(perf)
    show_warnings(warns, diag)
    save_case_buttons(inp, "free")
    detail_tabs(res, perf, inp)


def page_missions(inp):
    st.markdown("## Challenges")
    log = st.session_state.mission_log
    done = sum(1 for m in MISSIONS if log.get(m.key, {}).get("passed"))
    st.caption(f"{done} of {len(MISSIONS)} completed. Core challenges teach one idea each; Advanced ones need "
               "several changes at once. None can be beaten by loading a preset and moving one slider.")
    names = [f"{'✅' if log.get(m.key, {}).get('passed') else '⬜'}  {m.name}" for m in MISSIONS]
    idx = st.radio("Choose a challenge", range(len(MISSIONS)), format_func=lambda i: names[i], horizontal=True)
    m = MISSIONS[idx]
    c1, c2 = st.columns([3, 2])
    with c1:
        badge = '<span class="badge adv">ADVANCED</span>' if m.tier == "Advanced" else '<span class="badge">CORE</span>'
        st.markdown(f"### {m.name} {badge}", unsafe_allow_html=True)
        st.markdown(m.brief)
        st.markdown("**Requirements**")
        for c in m.criteria:
            st.markdown(f"- {c.describe()}")
    with c2:
        st.button("🔄 Load challenge starting engine", on_click=load_setup, args=(m.start,), width="stretch")
        with st.expander("Engineering hint"):
            st.write(m.hint)
        if m.key in log:
            r = log[m.key]
            st.markdown(f"Best submitted: **{'PASSED' if r['passed'] else 'not passed'}** · "
                        f"score {r['score']:.0f}/100 {stars(r['score'])}")

    res, perf, warns, diag = run_sim(inp)
    g = grade(m, perf)
    render_dashboard(res, perf, warns, diag=diag)
    st.markdown("### Live challenge check")
    df = pd.DataFrame([dict(Requirement=r["criterion"], Current=r["value"], Status="✅" if r["passed"] else "❌")
                       for r in g["rows"]])
    st.dataframe(df, hide_index=True, width="stretch")
    if st.button("🏁 SUBMIT RUN", type="primary"):
        prev = log.get(m.key)
        if prev is None or g["score"] >= prev["score"]:
            log[m.key] = dict(passed=g["passed"], score=g["score"], inputs=asdict(inp))
        if g["passed"]:
            st.balloons()
            st.success(f"Challenge complete! Engineering score **{g['score']:.0f}/100** {stars(g['score'])}")
        else:
            st.error("Not yet: some requirements are not met. Check the red rows above.")
        st.markdown("#### Performance feedback")
        fb = st.columns(4)
        fb[0].metric("Brake efficiency / ideal Otto", f"{100 * g['eff_ratio']:.0f} %",
                     help="Fraction of the theoretical Otto efficiency at this compression ratio that reaches the crankshaft.")
        fb[1].metric("Knock margin", f"{100 * g['knock_margin']:.0f} %", help="1 − knock integral.")
        fb[2].metric("Pressure margin to 120 bar", f"{120 - perf['p_max_bar']:.0f} bar")
        fb[3].metric("Fuel use (BSFC)", "—" if math.isnan(perf["bsfc_g_kWh"]) else f"{perf['bsfc_g_kWh']:.0f} g/kWh")
        st.caption("Score (only for passed runs) = 60 % efficiency vs ideal Otto + 20 % knock margin + 20 % "
                   "peak-pressure margin. All engineering quantities, no arbitrary points.")
    metric_row(perf)
    show_warnings(warns, diag)
    save_case_buttons(inp, "mission")


# ---- engine builder ----------------------------------------------------------
PART_TABLES = {
    "block": (BLOCKS, "Block", lambda p: dict(Bore_mm=p.bore, Deck_height_mm=p.deck, Max_stroke_mm=p.max_stroke,
                                              Family=p.family, Layout=LAYOUTS[p.layout].name)),
    "crank": (CRANKS, "Crankshaft", lambda p: dict(Stroke_mm=p.stroke, Family=p.family,
                                                   Gives_layout=LAYOUTS[p.layout].name)),
    "rod": (RODS, "Connecting rods", lambda p: dict(Length_mm=p.length, Strength=p.grade)),
    "piston": (PISTONS, "Pistons", lambda p: dict(Diameter_mm=p.bore, Compression_height_mm=p.ch,
                                                  Dome_cc=p.dome, Mass_g=p.mass)),
    "head": (HEADS, "Cylinder heads", lambda p: dict(Chamber_cc=p.chamber, Family=p.family,
                                                     Best_flow_rpm=p.peak_rpm)),
    "induction": (INDUCTION, "Induction", lambda p: dict(Manifold_kPa=p.map_kpa)),
}


@st.cache_data(show_spinner=False, max_entries=64)
def tuned_build(b: tuple):
    build = Build(*b)
    spark = ecu_tune(build)
    inp = build_inputs(build, spark, dtheta=0.5)
    return spark, inp


def page_builder():
    st.markdown("## Engine Builder · parts puzzle")
    st.caption("Pick real parts from the warehouse. They have to physically fit together, exactly like in an "
               "engine shop: the piston must match the bore, the crank must fit the block, and the stroke, rod "
               "and piston must stack up to the block's deck height. Then the engine has to meet the order.")
    log = st.session_state.build_log
    names = [f"{'✅' if log.get(lv.key) else '⬜'}  {lv.name}" for lv in LEVELS]
    idx = st.radio("Choose a build order", range(len(LEVELS)), format_func=lambda i: names[i], horizontal=True)
    lv = LEVELS[idx]
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"### {lv.name}")
        st.markdown(lv.brief)
        st.markdown("**Requirements**")
        for c in lv.criteria:
            st.markdown(f"- {c.describe()}")
    with c2:
        st.markdown(f"**Teaches:** {lv.teaches}")
        with st.expander("Hint"):
            st.write(lv.hint)
        with st.expander("How parts fit (the rules)"):
            st.markdown("""
1. **Piston diameter = bore.**
2. **Crank family = block family**, and **stroke ≤ the block's max stroke**.
3. **Deck stack-up:** stroke/2 + rod length + piston compression height must end **0 to 1.5 mm below**
   the deck height (the top of the block). Above it, the piston hits the head.
4. **Head family = block family.**

Compression ratio = (V_d + V_c) / V_c, where V_c = head chamber + gasket + deck gap − piston dome.
""")

    st.markdown("#### Parts bin")
    tabs = st.tabs([PART_TABLES[k][1] for k in PART_TABLES])
    for tab, (cat, (catalog, _, row)) in zip(tabs, PART_TABLES.items()):
        with tab:
            df = pd.DataFrame([dict(Part=catalog[k].name, **row(catalog[k])) for k in lv.parts[cat]])
            df.columns = [c.replace("_", " ") for c in df.columns]
            st.dataframe(df, hide_index=True, width="stretch")

    st.markdown("#### Your build")
    cols = st.columns(3)
    pick = {}
    for i, (cat, (catalog, label, _)) in enumerate(PART_TABLES.items()):
        opts = [None] + lv.parts[cat]
        pick[cat] = cols[i % 3].selectbox(label, opts, key=f"bld_{lv.key}_{cat}",
                                          format_func=lambda k, c=catalog: "— choose —" if k is None else c[k].name)
    if any(v is None for v in pick.values()):
        st.info("Choose one part from every category to check the fit.")
        return
    build = Build(pick["block"], pick["crank"], pick["rod"], pick["piston"], pick["head"], pick["induction"])
    checks, geo = check_fit(build)
    st.dataframe(pd.DataFrame([dict(Check=c["check"], Status="✅" if c["passed"] else "❌", Detail=c["detail"])
                               for c in checks]), hide_index=True, width="stretch")
    if not all(c["passed"] for c in checks):
        st.error("These parts don't go together. Fix the red rows: compare the numbers in the parts bin.")
        return
    g = st.columns(4)
    g[0].metric("Displacement", f"{geo['disp_L']:.2f} L", f"{geo['vd_cc']:.0f} cm³ per cylinder", delta_color="off")
    g[1].metric("Compression ratio", f"{geo['cr']:.2f} : 1", f"V_c = {geo['vc_cc']:.1f} cm³", delta_color="off")
    g[2].metric("Layout", LAYOUTS[geo["layout"]].name)
    g[3].metric("Deck clearance", f"{geo['clearance_mm']:.1f} mm")

    st.markdown("#### Dyno run")
    o1, o2, o3 = st.columns(3)
    rpm = o1.slider("Engine speed [rpm]", float(lv.rpm_range[0]), float(lv.rpm_range[1]), step=100.0,
                    value=float(min(max(4000, lv.rpm_range[0]), lv.rpm_range[1])), key=f"bld_{lv.key}_rpm",
                    help=HELP["rpm"])
    octane = o2.select_slider("Fuel octane", options=list(lv.octanes), key=f"bld_{lv.key}_oct", help=HELP["octane"])
    build.rpm, build.octane = rpm, octane
    with st.spinner("ECU is tuning the spark timing…"):
        spark, inp = tuned_build(tuple(asdict(build).values()))
    o3.metric("ECU spark advance", f"{spark:.0f}° BTDC",
              f"volumetric eff. {100 * volumetric_efficiency(HEADS[build.head], rpm):.0f} %", delta_color="off",
              help="The engine computer picks the spark timing with the most torque that stays clear of knock. "
                   "The heads' ports set how well the cylinders fill at this rpm.")
    res, perf, warns, diag = run_sim(inp)
    render_dashboard(res, perf, warns, diag=diag)

    class _Req:
        criteria = lv.criteria
    gr = grade(_Req, perf)
    st.dataframe(pd.DataFrame([dict(Requirement=r["criterion"], Current=r["value"],
                                    Status="✅" if r["passed"] else "❌") for r in gr["rows"]]),
                 hide_index=True, width="stretch")
    b1, b2 = st.columns(2)
    if b1.button("🏁 SUBMIT BUILD", type="primary", width="stretch"):
        if gr["passed"]:
            log[lv.key] = True
            st.balloons()
            st.success("Order complete! The customer drives away happy.")
        else:
            st.error("The engine runs, but it doesn't meet the order yet. Check the red rows.")
    setup = dict(layout=geo["layout"], bore_mm=geo["bore"], stroke_mm=geo["stroke"],
                 rod_to_stroke=geo["rod"] / geo["stroke"], cr=round(geo["cr"], 1), rpm=rpm,
                 p_intake_kpa=INDUCTION[build.induction].map_kpa, octane=octane, spark_btdc=spark,
                 piston_mass_g=PISTONS[build.piston].mass, rod_grade=RODS[build.rod].grade)
    b2.button("Open this build in Free play's sidebar", on_click=load_setup, args=(setup,), width="stretch")
    metric_row(perf)
    show_warnings(warns, diag)


COMPARE_KEYS = [
    ("Total displacement [L]", "displacement_total_L", "{:.3f}"),
    ("Compression ratio", "cr", "{:.1f}"),
    ("Engine speed [rpm]", "rpm", "{:.0f}"),
    ("Manifold pressure [kPa]", "p_intake_kpa", "{:.0f}"),
    ("Trapped mass per cyl. [mg]", "m_trapped_mg", "{:.1f}"),
    ("Max. cylinder volume [cm³]", "V_max_cc", "{:.1f}"),
    ("Peak pressure [bar]", "p_max_bar", "{:.1f}"),
    ("Peak temperature [K]", "T_max_K", "{:.0f}"),
    ("Exhaust temperature [K]", "T_exhaust_K", "{:.0f}"),
    ("Heat input per cyl. [J]", "Q_in_J", "{:.0f}"),
    ("Wall heat loss per cyl. [J]", "Q_wall_J", "{:.0f}"),
    ("Net work per cyl. [J]", "W_net_J", "{:.0f}"),
    ("Pumping work per cyl. [J]", "W_pump_J", "{:.1f}"),
    ("IMEP [bar]", "imep_bar", "{:.2f}"),
    ("BMEP [bar]", "bmep_bar", "{:.2f}"),
    ("Brake power [kW]", "brake_power_kW", "{:.2f}"),
    ("Brake torque [N·m]", "brake_torque_Nm", "{:.1f}"),
    ("Indicated efficiency", "eta_indicated", "{:.3f}"),
    ("Brake thermal efficiency", "eta_brake", "{:.3f}"),
    ("Ideal Otto efficiency", "eta_otto", "{:.3f}"),
    ("Knock integral", "knock_value", "{:.2f}"),
]


def page_compare(inp):
    st.markdown("## Comparison mode")
    cases = dict(st.session_state.cases)
    st.caption("Save setups from Free Play or Missions, or save the current sidebar setup here.")
    save_case_buttons(inp, "compare")
    if len(cases) < 2:
        st.info("Save at least two cases (A and B) to compare them. Example: save the default engine as A, "
                "raise the compression ratio to 12, and save it as B.")
        cases = {"Current": inp, **cases} if cases else {"Current": inp}
        if len(cases) < 2:
            return
    results = {name: run_sim(ci) for name, ci in cases.items()}
    names = list(results)
    table = {"Quantity": [k[0] for k in COMPARE_KEYS]}
    for n in names:
        p = results[n][1]
        table[n] = [fmt.format(p[key]) for _, key, fmt in COMPARE_KEYS]
    if len(names) == 2:
        a, b = (results[n][1] for n in names)
        diffs = []
        for _, key, fmt in COMPARE_KEYS:
            da, db = a[key], b[key]
            pct = f" ({100 * (db - da) / da:+.1f} %)" if abs(da) > 1e-9 else ""
            diffs.append(fmt.format(db - da) + pct)
        table[f"{names[1]} − {names[0]}"] = diffs
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch", height=780)
    res_only = {n: results[n][0] for n in names}
    st.plotly_chart(plots.compare_overlay(res_only), width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(plots.compare_time(res_only, "T", "Temperature [K]"), width="stretch")
    c2.plotly_chart(plots.compare_time(res_only, "W_b", "Cumulative boundary work [J]"), width="stretch")
    if st.button("Clear saved cases"):
        st.session_state.cases = {}
        st.rerun()


def page_validation(inp):
    st.markdown("## Validation")
    st.caption("Checks that the numerical model obeys the governing equations. These numbers are recomputed live.")
    res, perf, _, _ = run_sim(inp)
    otto, conv = run_validation(inp.cr)

    st.markdown("### 1 · Ideal Otto cycle: numerical solver vs closed-form solution")
    st.markdown("Instant constant-volume heat addition, no wall heat transfer, constant γ = 1.4, no pumping. "
                "The analytic efficiency is η = 1 − r^(1−γ).")
    st.dataframe(pd.DataFrame([dict(
        r=o["cr"], **{"η numeric": f"{o['eta_numeric']:.6f}", "η analytic": f"{o['eta_analytic']:.6f}",
                      "error [%]": f"{o['error_pct']:.1e}",
                      "P_max numeric [bar]": f"{o['p_max_numeric_bar']:.2f}",
                      "P_max analytic [bar]": f"{o['p_max_analytic_bar']:.2f}",
                      "T_max numeric [K]": f"{o['T_max_numeric']:.1f}", "T_max analytic [K]": f"{o['T_max_analytic']:.1f}"})
        for o in otto]), hide_index=True, width="stretch")

    st.markdown("### 2 · Energy and mass conservation (current settings)")
    s = res.closed_slice
    m_from_state = res.p[s] * res.V[s] / (R_AIR * res.T[s])  # m = PV/RT at every step
    c = st.columns(4)
    c[0].metric("Q_comb − Q_wall − W_b", f"{perf['Q_in_J'] - perf['Q_wall_J'] - perf['W_closed_J']:.3f} J")
    c[1].metric("ΔU = m(u₂ − u₁)", f"{perf['Q_in_J'] - perf['Q_wall_J'] - perf['W_closed_J'] + res.energy_residual:.3f} J")
    c[2].metric("Energy residual", f"{abs(res.energy_residual):.2e} J", f"{perf['energy_residual_pct']:.1e} % of Q_in", delta_color="off")
    c[3].metric("Mass drift (valves shut)", f"{(m_from_state.max() - m_from_state.min()) * 1e6:.2e} mg",
                f"of {perf['m_trapped_mg']:.1f} mg", delta_color="off")
    tq_mean = float(np.mean(res.torque_cyl[:-1]))
    st.markdown(f"**Piston force ↔ work check:** mean instantaneous crank torque × 4π = "
                f"{tq_mean * 4 * math.pi:.2f} J vs net cycle work {perf['W_net_J']:.2f} J "
                f"(difference {abs(tq_mean * 4 * math.pi - perf['W_net_J']):.3f} J). "
                "The torque comes from the slider-crank force balance, the work from ∮P dV, so agreement means "
                "piston motion is consistent with the applied forces.")

    st.markdown("### 3 · Solver step-size convergence (default engine)")
    df = pd.DataFrame(conv)
    ref = df.iloc[-1]
    df["W_net change vs finest [%]"] = 100 * (df["W_net"] - ref["W_net"]) / ref["W_net"]
    df = df.rename(columns={"step": "Δθ [deg]", "W_net": "W_net [J]", "p_max": "P_max [bar]",
                            "eta_i": "η indicated", "residual": "|energy residual| [J]"})
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("Results stop changing as Δθ shrinks, so the default 0.5° step is converged.")

    st.markdown("### 4 · Efficiency vs compression ratio")
    rs = np.arange(4, 16.5, 0.5)
    sweep = [performance(simulate(replace(inp, cr=float(r), dtheta=1.0))) for r in rs]
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rs, y=[otto_efficiency(r, 1.4) for r in rs], name="Ideal Otto, γ = 1.4",
                             line=dict(color="#9aa1ab", dash="dash")))
    fig.add_trace(go.Scatter(x=rs, y=[d["eta_indicated"] for d in sweep], name="Simulated indicated η",
                             line=dict(color="#ff9f1c", width=3)))
    fig.add_trace(go.Scatter(x=rs, y=[d["eta_brake"] for d in sweep], name="Simulated brake η",
                             line=dict(color="#5cc8e8", width=3)))
    kn = [(r, d["eta_brake"]) for r, d in zip(rs, sweep) if d["knock"]]
    if kn:
        fig.add_trace(go.Scatter(x=[k[0] for k in kn], y=[k[1] for k in kn], mode="markers", name="Knock",
                                 marker=dict(color="#ff4545", symbol="x", size=11)))
    fig.update_xaxes(title="Compression ratio r")
    fig.update_yaxes(title="Thermal efficiency")
    st.plotly_chart(plots._style(fig), width="stretch")
    st.caption("The gap between the dashed line and the orange curve is the cost of real effects in the model: "
               "finite burn time, wall heat loss, variable specific heats and pumping. Brake efficiency also "
               "subtracts friction.")


def page_theory():
    st.markdown("## Theory & modeling assumptions")
    st.markdown("""
**System.** The gas inside one cylinder is a *closed system* from intake bottom dead center (θ = −180°)
to exhaust bottom dead center (θ = +180°): both valves are shut and the mass is fixed. The piston, driven by a
slider-crank mechanism, does boundary work on it, fuel releases heat, and heat leaks to the walls.
""")
    st.markdown("**Governing equations**")
    st.latex(r"V(\theta) = V_c + \frac{\pi B^2}{4}\left(l + a - a\cos\theta - \sqrt{l^2 - a^2\sin^2\theta}\right),\qquad V_c = \frac{V_d}{r-1}")
    st.latex(r"m\,c_v(T)\,\frac{dT}{d\theta} = \frac{dQ_{comb}}{d\theta} - \frac{dQ_{wall}}{d\theta} - P\,\frac{dV}{d\theta},\qquad P = \frac{mRT}{V}")
    st.latex(r"x_b(\theta) = 1 - \exp\!\left[-5\left(\frac{\theta-\theta_s}{\Delta\theta_b}\right)^{3}\right],\qquad Q_{in} = \frac{m_{air}}{AFR_s}\,\min(\phi,1)\,LHV\,\eta_c")
    st.latex(r"\frac{dQ_{wall}}{dt} = h A_w (T - T_w),\quad h = 3.26\,B^{-0.2}P^{0.8}T^{-0.55}w^{0.8}\ \text{(Woschni)}")
    st.latex(r"W_{net} = \oint P\,dV,\quad \text{IMEP} = \frac{W_{net}}{V_d},\quad P_b = (\text{IMEP}-\text{FMEP})\,\frac{V_{d,tot}N}{120}")
    st.latex(r"\eta_{Otto} = 1 - r^{1-\gamma},\qquad \text{knock if } \int_{IVC}^{t} \frac{dt}{\tau},\ \ \tau = 17.68\left(\tfrac{ON}{100}\right)^{3.402} p^{-1.7} e^{3800/T_u}\ \text{ms} \ \ge 1")
    st.markdown("""
**Numerical method.** The first-law ODE (plus three integrals for Q_comb, Q_wall and W_b) is integrated in
crank angle with a fixed-step 4th-order Runge–Kutta method (default Δθ = 0.5°). In ideal-Otto mode the heat
is added instantly at TDC by solving u(T₂) = u(T₁) + Q/m with Newton's method.

**Assumptions**
1. Ideal-gas working fluid with the properties of air (air-standard); constant or temperature-dependent cp.
2. Uniform pressure and temperature in the cylinder (single zone); quasi-static gas state at each crank angle.
3. No leakage or blow-by: mass is conserved while the valves are shut.
4. Valves open and close exactly at TDC/BDC. Intake at manifold pressure and temperature, exhaust at
   atmospheric pressure. Exhaust blows down at constant volume. Residual gas is neglected and the cylinder
   fills completely (volumetric efficiency 100 % at manifold conditions).
5. Fuel is gasoline (LHV 44 MJ/kg, stoichiometric AFR 14.7). Combustion follows a Wiebe function from the
   spark; rich mixtures release no extra energy.
6. Heat loss by the Woschni correlation to walls at a uniform temperature.
7. Friction from Heywood's FMEP correlation for SI engines, scaled by the friction slider.
8. Kinetic and potential energy of the gas are negligible. Piston inertia uses the reciprocating mass.
9. Knock from the Livengood–Wu integral with the Douaud–Eyzat ignition delay, end-gas compressed
   isentropically with γ = 1.30.
10. All cylinders are identical; their phasing comes from the layout geometry (below). Manifold dynamics are
    neglected.
11. Leakage past worn rings and valves is lumped at intake valve closing, so the trapped gas is still a closed
    system of fixed mass from IVC to EVO.

**Engine layouts.** Each layout is defined by its geometry: the angle β_k of each cylinder axis, the crank-pin
angle ψ_k of each throw and the cylinder's position z_k along the crankshaft. Cylinder k reaches top dead
center when the crank pin lines up with its axis, t_k = (β_k − ψ_k) − (β_1 − ψ_1); the camshaft lets it fire
at t_k or t_k + 360°, and we pick the choice that spaces the power strokes most evenly. The total crank torque
is the sum of every cylinder's torque shifted by its firing angle. Shaking comes from the reciprocating mass:
""")
    st.latex(r"F_k = m\,a\,\omega^2\left[\cos\alpha_k + \lambda\cos 2\alpha_k\right]\ \text{along cylinder axis } k,\qquad \lambda = a/l")
    st.markdown("""
Writing each force as a vector, the first-order part splits into a component that turns with the crank (which
counterweights cancel) and one that turns backwards (which they can't). The leftover first- and second-order
forces and rocking couples, relative to a counterweighted single cylinder, give the **vibration index**. This
reproduces the textbook results: inline-6, flat-6, V12 and cross-plane V8 are fully balanced; an inline-4 has a
second-order force of 4× one cylinder; a flat-plane V8 inherits it. V and boxer engines have fewer main
bearings, so their FMEP drops by up to a quarter of the bearing share.

**Engine health.** Coolant temperature from a steady radiator balance,
""")
    st.latex(r"T_{coolant} = T_{amb} + \frac{\dot Q_{wall} + 0.5\,P_{fric}}{UA},\qquad UA = (0.35\,V_{d,L} + 0.05)\,\frac{\text{radiator}\,\%}{100}\ \text{kW/K}")
    st.markdown("""
held at 90 °C by the thermostat. The compression test reads p_atm (1 − leak) r^1.1. The starter must beat cold
friction plus a share of the compression force. Connecting-rod force over the cycle is
F_rod = (p − p_atm) A_p − m_recip a_piston; peak tension (exhaust TDC, inertia only) throws a rod, peak compression
bends it. Allowable loads scale with piston area and rod grade.

**Engine Builder.** Parts fit when the piston matches the bore, the crank family matches the block, and the
stack-up S/2 + L_rod + CH leaves 0–1.5 mm of deck clearance. V_c = chamber + gasket + deck gap − dome and
r = (V_d + V_c)/V_c. The heads set the volumetric efficiency, VE = VE_peak [1 − 0.35 (N/N_peak − 1)²].

**Second-round models (see the pages in the menu).**
* *Ideal vs real*: the same engine solved with variable cp, finite burn, Woschni heat transfer, pumping and
  friction switched on one at a time; η_m = BMEP/IMEP, η_b = η_m η_i.
* *Operating point finder*: full simulations over compression ratio × heat input q_in = η_c φ LHV/(AFR_s + φ),
  feasible where T_max, p_max, power and knock limits are all met; best = highest brake efficiency.
* *Emissions*: thermal NO from the Zeldovich rate in the burned gas, CO from the rich-side oxygen deficit,
  HC from charge stored in piston-ring crevices at peak pressure.
* *Volumetric efficiency*: residual-gas, charge-heating, Taylor inlet Mach index Z and tuning factors.
* *Uncertainty*: one-at-a-time ±1σ tornado with normalised sensitivities, and Monte Carlo propagation.
* *Lab 1 (VCR)*: knock-limited spark (bisection on the Livengood–Wu integral) at every load and r; the
  controller picks the r with the best brake efficiency.
* *Lab 2 (combustion)*: Metghalchi–Keck laminar flame speed, turbulent flame speed and burned-gas expansion
  give the burn duration; pre-chamber jets shorten flame travel and development; random cycle-to-cycle
  development angles give COV of IMEP and the lean limit.
* *Lab 3 (architectures)*: Scotch yoke x = a(1 − cos θ) and opposed-piston V(θ) run through the same
  solver; friction built from skirt side-thrust, ring, yoke, bearing, valvetrain, gear and accessory terms.
* *Lab 4 (hybrid)*: BSFC map from the cycle model, road-load vehicle model, rule-based energy management
  (EV mode, optimal operating line, motor assist, regenerative braking), charge-sustaining fuel correction.

**References.** Heywood, *Internal Combustion Engine Fundamentals* (1988); Çengel & Boles, *Thermodynamics:
An Engineering Approach*; Woschni (1967), SAE 670931; Douaud & Eyzat (1978), SAE 780080; Metghalchi & Keck
(1982), *Combustion and Flame* 48; Livengood & Wu (1955); Taylor, *The Internal-Combustion Engine in Theory
and Practice* (1985); Guzzella & Sciarretta, *Vehicle Propulsion Systems* (2013).
""")



# --------------------------------------------------------------------------- main
st.sidebar.markdown("## ⚙️ OTTO BENCH")
PAGES = ["🎓 Tutorial", "🏁 Free play", "📐 Engine geometry", "🔀 Ideal vs real", "🎚️ Operating point finder",
         "🔬 Advanced models", "🧪 Lab 1 · Variable CR", "🧪 Lab 2 · Advanced combustion",
         "🧪 Lab 3 · Piston architectures", "🧪 Lab 4 · Hybrid", "🎯 Challenges", "🧩 Engine Builder",
         "⚖️ Compare", "✅ Validation", "📘 Theory"]
page = st.sidebar.radio("MAIN MENU", PAGES)
inputs = sidebar_controls()

EXTRA = {
    "Engine geometry": pages_extra.page_geometry,
    "Ideal vs real": pages_extra.page_ideal_real,
    "Operating point finder": pages_extra.page_optimizer,
    "Advanced models": pages_extra.page_advanced,
    "Lab 1 · Variable CR": pages_extra.page_lab_vcr,
    "Lab 2 · Advanced combustion": pages_extra.page_lab_combustion,
    "Lab 3 · Piston architectures": pages_extra.page_lab_architecture,
    "Lab 4 · Hybrid": pages_extra.page_lab_hybrid,
}
extra = next((fn for name, fn in EXTRA.items() if page.endswith(name)), None)

if extra is not None:
    extra(inputs)
elif page.endswith("Tutorial"):
    page_tutorial()
elif page.endswith("Free play"):
    page_free_play(inputs)
elif page.endswith("Challenges"):
    page_missions(inputs)
elif page.endswith("Builder"):
    page_builder()
elif page.endswith("Compare"):
    page_compare(inputs)
elif page.endswith("Validation"):
    page_validation(inputs)
else:
    page_theory()
