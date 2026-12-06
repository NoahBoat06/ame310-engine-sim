"""
Engine health: cooling, compression, starting, connecting-rod loads, and the
fault codes / warning lights they trigger.

These are simple engineering estimates layered on top of the cycle solution,
meant to show *why* real engines fail. Every number below is computed from the
simulated cycle or from a stated rule of thumb.

Cooling (steady state, lumped radiator)
    Q_coolant = Q_wall,rate + 0.5 * P_friction
        (heat the gas loses to the walls, plus about half the friction heat,
         which the oil carries to the block)
    T_coolant = T_ambient + Q_coolant / UA
    UA_stock  = 0.35 kW/K per litre of displacement + 0.05 kW/K
    The thermostat holds the coolant at 90 C until the radiator needs more
    than that. Above ~118 C the engine is overheating; above ~128 C the
    pressurised coolant boils and the head gasket fails.

Compression test (what a mechanic's gauge reads while cranking)
    p_crank = p_atm (1 - leak) r^1.1      (polytropic, slow cranking, n = 1.1)
    Healthy engines read ~150-200 psi. Below ~100 psi the cylinder misfires,
    below ~65 psi it will not fire at all.

Starting
    Torque needed to crank = cold friction (2x FMEP at 200 rpm) over the whole
    displacement + about 8 % of the peak compression force on one crank throw
    (the flywheel carries the rest). Starter torque at the crank =
    40 N m per litre + 30 N m for a stock
    starter, scaled by the battery/starter choice.

Connecting rod
    Rod force along the cylinder axis over the whole 720 deg cycle:
        F_rod = (p - p_crankcase) A_p - m_recip a_piston   (+ = compression)
    The biggest *tension* comes at exhaust TDC, where nothing but inertia acts
    (this is what throws a rod when an engine over-revs). The biggest
    *compression* comes just after firing TDC.
    Allowable loads scale with piston area (rods are sized to the piston):
        tension     3.0 N/mm^2 * B^2 * grade
        compression 3.2 x the tension limit (buckling)
"""

from __future__ import annotations

import math

import numpy as np

P_ATM_PSI = 14.696
THERMOSTAT_C = 90.0
COOLANT_WARN_C = 108.0
COOLANT_HOT_C = 118.0
COOLANT_BOIL_C = 128.0

STARTER_FACTORS = {"Weak battery": 0.30, "Stock": 1.0, "Heavy-duty": 1.6}
ROD_GRADES = {"Stock (cast)": 1.0, "Forged steel": 1.45, "Billet (race)": 1.9}


def metrics(res, perf: dict) -> dict:
    """Numbers that describe the engine's health (added to performance())."""
    inp, g = res.inputs, res.geom
    rpm = inp.rpm
    n = g.n_cyl
    disp_L = g.Vd_total * 1e3
    T_amb = inp.T_intake_C

    # ---- cooling --------------------------------------------------------------
    q_wall_kW = perf["Q_wall_J"] * n * rpm / 120.0 / 1e3
    q_cool_kW = max(q_wall_kW, 0.0) + 0.5 * max(perf["friction_power_kW"], 0.0)
    ua = (0.35 * disp_L + 0.05) * inp.radiator_pct / 100.0
    t_free = T_amb + q_cool_kW / max(ua, 1e-6)
    coolant = max(THERMOSTAT_C, t_free)

    # ---- compression test -----------------------------------------------------
    crank_psi = P_ATM_PSI * (1.0 - inp.leak_pct / 100.0) * inp.cr ** 1.1

    # ---- starting -------------------------------------------------------------
    fmep_cold = 2.0 * inp.friction_mult * (0.97 + 0.15 * 0.2 + 0.05 * 0.04) * 1e5  # Pa
    t_fric = fmep_cold * g.Vd_total / (4.0 * math.pi)
    p_crank_pa = crank_psi / P_ATM_PSI * 101325.0
    t_comp = 0.08 * (p_crank_pa - 101325.0) * g.piston_area * g.crank_radius
    t_need = t_fric + max(t_comp, 0.0)
    t_starter = (40.0 * disp_L + 30.0) * STARTER_FACTORS.get(inp.starter, 1.0)

    # ---- connecting rod -------------------------------------------------------
    omega = 2.0 * math.pi * rpm / 60.0
    accel = omega**2 * g.d2x_dtheta2(res.theta)
    m_recip = inp.piston_mass_g / 1000.0
    f_rod = (res.p - 101325.0) * g.piston_area - m_recip * accel
    f_comp = float(np.max(f_rod))
    f_tens = float(max(-np.min(f_rod), 1e-9))
    grade = ROD_GRADES.get(inp.rod_grade, 1.0)
    lim_t = 3.0 * inp.bore_mm**2 * grade
    lim_c = 3.2 * lim_t
    sf_t = lim_t / f_tens
    sf_c = lim_c / max(f_comp, 1e-9)

    # ---- vibration (layout) -----------------------------------------------------
    lay = inp.lay
    lam = g.crank_radius / g.rod
    bal = lay.balance(lam)
    amp = m_recip * g.crank_radius * omega**2
    shake = amp * (bal["primary_force"] + lam * bal["secondary_force"])

    return dict(
        layout=lay.key,
        layout_name=lay.name,
        bank_angle=lay.bank_angle,
        firing_order=lay.firing_order,
        even_fire=lay.even_fire,
        vibration_index=bal["vibration_index"],
        shake_force_N=shake,
        q_coolant_kW=q_cool_kW,
        coolant_C=coolant,
        radiator_pct=inp.radiator_pct,
        T_intake_C=inp.T_intake_C,
        cranking_psi=crank_psi,
        leak_pct=inp.leak_pct,
        vol_eff=inp.vol_eff,
        starter_torque_Nm=t_starter,
        crank_torque_needed_Nm=t_need,
        starter_margin=t_starter / max(t_need, 1e-9),
        rod_tension_kN=f_tens / 1e3,
        rod_compression_kN=f_comp / 1e3,
        rod_limit_tension_kN=lim_t / 1e3,
        rod_limit_compression_kN=lim_c / 1e3,
        rod_sf=min(sf_t, sf_c),
        rod_sf_tension=sf_t,
        rod_sf_compression=sf_c,
        rod_load_pct=100.0 / min(sf_t, sf_c),
    )


# ------------------------------------------------------------------------- faults
# Each fault: code, lamp, level ("danger" | "warning"), title, what it means in
# plain words, and what to change.
def diagnose(perf: dict, inp) -> dict:
    faults: list[dict] = []

    def add(code, lamp, level, title, plain, fix):
        faults.append(dict(code=code, lamp=lamp, level=level, title=title, plain=plain, fix=fix))

    state = "running"

    # starting problems first: nothing else matters if it will not start
    if perf["starter_margin"] < 1.0:
        state = "no_crank"
        add("NO CRANK", "batt", "danger", "Engine won't turn over",
            f"The starter can give {perf['starter_torque_Nm']:.0f} N·m but this engine needs about "
            f"{perf['crank_torque_needed_Nm']:.0f} N·m to spin it against friction and compression. "
            "You'd hear a click and nothing else.",
            "Use a healthy battery or a heavy-duty starter, or lower the compression ratio.")
    elif perf["cranking_psi"] < 65.0:
        state = "no_start"
        add("P0300", "check", "danger", "Cranks but won't start (no compression)",
            f"A compression test reads only {perf['cranking_psi']:.0f} psi. The air never gets hot "
            "and dense enough for the spark to light it.",
            "Fix the leaks (rings and valves) or raise the compression ratio.")
    elif inp.phi < 0.65:
        state = "no_start"
        add("P0171", "check", "danger", "Cranks but won't start (far too lean)",
            "There is so little fuel in the air that the spark can't start a flame.",
            "Move the air-fuel mixture back toward φ = 1.")

    if state == "running" and perf["rod_sf_tension"] < 1.0:
        state = "blown"
        add("ROD", "oil", "danger", "Thrown connecting rod",
            f"At top dead center on the exhaust stroke the piston has to be stopped and pulled back down. "
            f"That takes {perf['rod_tension_kN']:.1f} kN, but the rod is only good for "
            f"{perf['rod_limit_tension_kN']:.1f} kN. It snaps and punches through the block.",
            "Lower the rpm, use lighter pistons, a longer stroke-to-rod ratio, or stronger rods.")
    elif state == "running" and perf["rod_sf_compression"] < 1.0:
        state = "blown"
        add("ROD", "oil", "danger", "Bent connecting rod",
            f"The combustion pressure pushes on the rod with {perf['rod_compression_kN']:.1f} kN, more than "
            f"the {perf['rod_limit_compression_kN']:.1f} kN it can carry before it buckles.",
            "Reduce peak pressure (less boost or compression, later spark) or fit stronger rods.")
    elif perf["rod_sf"] < 1.25:
        add("ROD LOAD", "oil", "warning", "Connecting rods near their limit",
            f"The rods are working at {perf['rod_load_pct']:.0f} % of their strength. Real engines keep a "
            "margin so the rods survive millions of cycles.",
            "Back off the rpm or the peak pressure, or use lighter pistons or stronger rods.")

    if state == "running" and perf["brake_power_kW"] <= 0:
        state = "stall"
        add("STALL", "check", "danger", "Engine stalls",
            "Friction and pumping eat all the work the gas does, so the engine can't keep itself turning.",
            "Open the throttle, lower the rpm, or fix whatever is robbing power.")

    c = perf["coolant_C"]
    if state in ("running", "stall"):
        if c >= COOLANT_BOIL_C:
            state = "overheat"
            add("P0217", "temp", "danger", "Overheated: head gasket failure",
                f"The coolant would reach {c:.0f} °C. It boils, the head warps and the gasket blows.",
                "Bigger radiator, less power or rpm, cooler air, or less friction.")
        elif c >= COOLANT_HOT_C:
            add("P0217", "temp", "danger", "Engine overheating",
                f"The coolant settles at {c:.0f} °C, well above the normal 90 °C. Power is limited and "
                "damage is close.",
                "Bigger radiator, less power or rpm, or cooler intake air.")
        elif c >= COOLANT_WARN_C:
            add("TEMP", "temp", "warning", "Running hot",
                f"Coolant {c:.0f} °C. The radiator is struggling to get rid of {perf['q_coolant_kW']:.0f} kW.",
                "A bigger radiator or a little less load will bring it down.")

    if state not in ("no_crank", "no_start"):
        if perf["cranking_psi"] < 100.0:
            add("P0300", "comp", "warning", "Low compression: misfiring",
                f"Compression test reads {perf['cranking_psi']:.0f} psi (healthy is 150-200). Some cycles "
                "don't fire and power is down.",
                "Replace worn rings / reseat the valves, or raise the compression ratio.")
        if perf["knock"]:
            add("KNOCK", "knock", "danger", "Detonation (knock)",
                "The last bit of fuel explodes on its own before the flame gets there. It sounds like "
                "marbles in a can and can crack pistons.",
                "Lower compression or boost, retard the spark, use higher-octane fuel or cooler air.")
        if perf["p_max_bar"] > 120:
            add("P1PRES", "check", "danger", "Cylinder pressure too high",
                f"Peak pressure {perf['p_max_bar']:.0f} bar is above what a head gasket and piston can take (~120 bar).",
                "Less boost or compression, or a later spark.")
        if perf["mean_piston_speed"] > 25:
            add("P0219", "rev", "danger", "Over-rev",
                f"The pistons average {perf['mean_piston_speed']:.1f} m/s. Even race engines stop around 25 m/s.",
                "Lower the rpm or use a shorter stroke.")
        elif perf["mean_piston_speed"] > 20:
            add("P0219", "rev", "warning", "Very high rpm for this stroke",
                f"Mean piston speed {perf['mean_piston_speed']:.1f} m/s (road engines stay under ~20 m/s).",
                "Lower the rpm or use a shorter stroke.")
        if 0.65 <= inp.phi < 0.7:
            add("P0171", "check", "warning", "System too lean",
                "So little fuel that some cycles misfire.", "Richen the mixture toward φ = 1.")
        if inp.phi > 1.3:
            add("P0172", "check", "warning", "System too rich",
                "Extra fuel has no oxygen to burn with, so it goes out the exhaust as smoke.",
                "Lean the mixture toward φ = 1.")
        if perf["T_exhaust_K"] > 1250:
            add("P0544", "check", "warning", "Exhaust too hot",
                f"Exhaust gas {perf['T_exhaust_K']:.0f} K can burn exhaust valves and turbochargers.",
                "Advance the spark a little or reduce boost.")
        if perf["vibration_index"] * (perf["rpm"] / 6000.0) ** 2 > 2.2:
            add("VIB", "check", "warning", "Heavy vibration",
                f"This layout leaves shaking forces unbalanced (vibration index {perf['vibration_index']:.2f}) "
                "and they grow with rpm squared.",
                "Use a better-balanced layout (inline-6, flat-6, cross-plane V8, V12) or lower the rpm.")

    lamps = {k: "off" for k in ("check", "temp", "oil", "batt", "knock", "rev", "comp")}
    rank = {"off": 0, "warning": 1, "danger": 2}
    for f in faults:
        if rank[f["level"]] > rank[lamps[f["lamp"]]]:
            lamps[f["lamp"]] = f["level"]
    # the check-engine light comes on for any stored fault code
    if any(f["code"].startswith("P") or f["code"] in ("ROD", "STALL", "VIB", "KNOCK") for f in faults):
        worst = max((rank[f["level"]] for f in faults), default=0)
        lamps["check"] = "danger" if worst == 2 else max(lamps["check"], "warning", key=rank.get)
    return dict(state=state, faults=faults, lamps=lamps)


STATE_TEXT = {
    "running": "RUNNING",
    "no_crank": "NO CRANK",
    "no_start": "CRANKS · NO START",
    "blown": "ENGINE DESTROYED",
    "stall": "STALLED",
    "overheat": "OVERHEATED",
}
