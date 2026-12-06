"""
Mission (challenge) definitions and grading.

Every mission is a list of engineering criteria on the simulated results.
Grading uses physical quantities only:
  * each criterion is pass / fail with the margin shown,
  * the score rewards brake thermal efficiency relative to the ideal Otto
    limit at the same compression ratio (how much of the theoretical maximum
    the design actually delivers), plus safety margins to knock and to the
    peak-pressure limit.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .layouts import LAYOUTS

LAYOUT_NAMES = {k: L.name for k, L in LAYOUTS.items()}

OPS = {
    "<=": lambda v, t: v <= t,
    ">=": lambda v, t: v >= t,
    "==": lambda v, t: v == t,
    "between": lambda v, t: t[0] <= v <= t[1],
    "is": lambda v, t: bool(v) == bool(t),
}


@dataclass(frozen=True)
class Criterion:
    label: str
    key: str  # key in analysis.performance()
    op: str
    target: object
    unit: str = ""
    fmt: str = "{:.1f}"

    def check(self, perf: dict) -> tuple[bool, str]:
        v = perf[self.key]
        ok = OPS[self.op](v, self.target)
        if isinstance(v, bool):
            shown = "yes" if v else "no"
        elif isinstance(v, str):
            shown = LAYOUT_NAMES.get(v, v)
        else:
            shown = self.fmt.format(v) + (f" {self.unit}" if self.unit else "")
        return ok, shown

    def describe(self) -> str:
        if isinstance(self.target, str):
            return f"{self.label}: {LAYOUT_NAMES.get(self.target, self.target)}"
        if self.op == "between":
            return f"{self.label}: {self.target[0]}–{self.target[1]} {self.unit}".strip()
        if self.op == "is":
            return f"{self.label}: {'required' if self.target else 'not allowed'}"
        return f"{self.label} {self.op} {self.target} {self.unit}".strip()


@dataclass(frozen=True)
class Mission:
    key: str
    name: str
    brief: str
    criteria: tuple
    start: dict = field(default_factory=dict)  # control values loaded at start
    hint: str = ""
    tier: str = "Core"  # "Core" or "Advanced" (shown as a badge)


NO_KNOCK = Criterion("Knock", "knock", "is", False)
RUNS = Criterion("Engine starts and survives", "engine_running", "is", True)
NO_LIGHTS = Criterion("Warning lights / fault codes", "n_faults", "==", 0, fmt="{:.0f}")
NO_RED = Criterion("Red (danger) warning lights", "n_faults_danger", "==", 0, fmt="{:.0f}")
REALISTIC = Criterion("Realistic hardware (no ideal-engine shortcuts)", "realistic", "is", True)

MISSIONS = [
    Mission(
        key="first_fire",
        name="01 · First Fire",
        brief="You dragged a little single-cylinder engine out of a barn. It cranks but won't start, and even "
              "when it runs it is too weak. Rebuild it so a compression test reads at least 150 psi, keep it "
              "at 250 cm³ or less (it has to fit the frame), and make at least 6 kW at 3600 rpm or below on "
              "cheap 87-octane fuel with no warning lights at all.",
        criteria=(
            Criterion("Cylinders", "n_cyl", "==", 1, fmt="{:.0f}"),
            Criterion("Displacement", "displacement_cc", "<=", 250.0, "cm³", "{:.0f}"),
            Criterion("Compression test", "cranking_psi", ">=", 150.0, "psi", "{:.0f}"),
            Criterion("Brake power", "brake_power_kW", ">=", 6.0, "kW"),
            Criterion("Engine speed", "rpm", "<=", 3600, "rpm", "{:.0f}"),
            Criterion("Fuel octane", "octane", "<=", 87, "", "{:.0f}"),
            NO_KNOCK, RUNS, NO_LIGHTS,
        ),
        start=dict(layout="single", bore_mm=65.0, stroke_mm=50.0, cr=7.0, rpm=2000.0, p_intake_kpa=60.0,
                   spark_btdc=5.0, phi=1.0, octane=87, leak_pct=55.0),
        hint="Start with the compression test: a leaky engine can't fire. Then remember power = how much air "
             "you trap per cycle × how many cycles per second. A bigger cylinder and an open throttle trap more air.",
    ),
    Mission(
        key="pressure_target",
        name="02 · Pressure Target",
        brief="Piston challenge: reach a peak cylinder pressure of 60 ± 2 bar in a cylinder of 300-400 cm³ "
              "(swept + clearance volume) running on 87 octane, AND time the spark so the peak lands where it "
              "does the most work (8-16° after top dead center), with at least 30 % brake efficiency.",
        criteria=(
            Criterion("Peak pressure", "p_max_bar", "between", (58.0, 62.0), "bar"),
            Criterion("Max. cylinder volume", "V_max_cc", "between", (300.0, 400.0), "cm³", "{:.0f}"),
            Criterion("Fuel octane", "octane", "<=", 87, "", "{:.0f}"),
            Criterion("Angle of peak pressure", "theta_pmax", "between", (8.0, 16.0), "° ATDC", "{:.0f}"),
            Criterion("Brake thermal efficiency", "eta_brake", ">=", 0.30, "", "{:.3f}"),
            NO_KNOCK, NO_RED,
        ),
        start=dict(layout="single", bore_mm=92.0, stroke_mm=75.0, cr=8.0, p_intake_kpa=80.0, spark_btdc=10.0,
                   octane=87),
        hint="Peak pressure rises with compression ratio, throttle and spark advance, but spark advance also "
             "moves WHERE the peak happens. Fix the cylinder size first, then use compression ratio for the "
             "pressure and spark timing for the angle.",
    ),
    Mission(
        key="knock_limit",
        name="03 · Knock Limit",
        brief="Heat wave: the air coming in is at least 35 °C and you only have 87-octane pump fuel. Push the "
              "brake thermal efficiency to 37 % or more at wide-open throttle (≥ 95 kPa) without knocking.",
        criteria=(
            Criterion("Fuel octane", "octane", "<=", 87, "", "{:.0f}"),
            Criterion("Intake air temperature", "T_intake_C", ">=", 35.0, "°C", "{:.0f}"),
            Criterion("Manifold pressure", "p_intake_kpa", ">=", 95.0, "kPa", "{:.0f}"),
            Criterion("Brake thermal efficiency", "eta_brake", ">=", 0.37, "", "{:.3f}"),
            NO_KNOCK, NO_RED,
        ),
        start=dict(octane=87, p_intake_kpa=100.0, T_intake_C=35.0, cr=8.0, spark_btdc=10.0, rpm=3000.0),
        hint="Efficiency rises with compression ratio, but so does the end-gas temperature. A faster burn "
             "leaves the end gas less time to explode, a leaner mix burns cooler, and higher rpm also shortens "
             "the time. Combine several of these to sit just under the knock line.",
    ),
    Mission(
        key="torque_target",
        name="04 · Tow Rating",
        brief="Build a truck engine: at least 250 N·m of brake torque at 2500 rpm or below from no more than "
              "2.0 L on 91-octane fuel. Keep peak pressure under 100 bar and the coolant at or under 105 °C.",
        criteria=(
            Criterion("Brake torque", "brake_torque_Nm", ">=", 250.0, "N·m"),
            Criterion("Engine speed", "rpm", "<=", 2500, "rpm", "{:.0f}"),
            Criterion("Total displacement", "displacement_total_L", "<=", 2.0, "L", "{:.2f}"),
            Criterion("Fuel octane", "octane", "<=", 91, "", "{:.0f}"),
            Criterion("Peak pressure", "p_max_bar", "<=", 100.0, "bar"),
            Criterion("Coolant temperature", "coolant_C", "<=", 105.0, "°C", "{:.0f}"),
            NO_KNOCK, NO_RED,
        ),
        start=dict(layout="i4", bore_mm=80.0, stroke_mm=80.0, cr=9.5, rpm=2500.0, p_intake_kpa=100.0, octane=91),
        hint="Torque only depends on how hard the average push on the piston is (BMEP) times displacement. "
             "Without more displacement the only way up is more air: boost. Boost raises knock and peak "
             "pressure, so give back some compression ratio and spark advance.",
    ),
    Mission(
        key="redline",
        name="05 · Redline Run",
        brief="Make 135 kW (181 hp) from 2.0 L or less with no turbo or supercharger (≤ 101 kPa), keeping the "
              "mean piston speed at or below 20 m/s, on 91-octane fuel, with no warning lights.",
        criteria=(
            Criterion("Brake power", "brake_power_kW", ">=", 135.0, "kW"),
            Criterion("Total displacement", "displacement_total_L", "<=", 2.0, "L", "{:.2f}"),
            Criterion("Manifold pressure (naturally aspirated)", "p_intake_kpa", "<=", 101.0, "kPa", "{:.0f}"),
            Criterion("Mean piston speed", "mean_piston_speed", "<=", 20.0, "m/s"),
            Criterion("Fuel octane", "octane", "<=", 91, "", "{:.0f}"),
            NO_KNOCK, RUNS, NO_LIGHTS,
        ),
        start=dict(layout="i4", bore_mm=86.0, stroke_mm=86.0, cr=10.0, rpm=4000.0, p_intake_kpa=100.0, octane=91),
        hint="Mean piston speed = 2 × stroke × rpm. A short stroke lets the engine rev higher for the same "
             "piston speed, but the rods still have to survive it, and friction and coolant heat climb fast.",
    ),
    Mission(
        key="eco_cruise",
        name="06 · Eco Cruise",
        brief="Highway cruise in a family car: deliver 15 ± 1 kW at 2500 rpm or below with at least 31 % "
              "brake efficiency on 87-octane fuel. It's a family car, so the engine must be at least 1.4 L.",
        criteria=(
            Criterion("Brake power", "brake_power_kW", "between", (14.0, 16.0), "kW"),
            Criterion("Engine speed", "rpm", "<=", 2500, "rpm", "{:.0f}"),
            Criterion("Total displacement", "displacement_total_L", ">=", 1.4, "L", "{:.2f}"),
            Criterion("Fuel octane", "octane", "<=", 87, "", "{:.0f}"),
            Criterion("Brake thermal efficiency", "eta_brake", ">=", 0.31, "", "{:.3f}"),
            NO_KNOCK, NO_RED,
        ),
        start=dict(layout="i4", bore_mm=86.0, stroke_mm=86.0, cr=10.0, rpm=2500.0, p_intake_kpa=45.0, octane=87),
        hint="A big engine at part throttle wastes work sucking air past a nearly closed throttle (pumping "
             "loss). Lower rpm cuts friction, a lean mixture lets you open the throttle for the same power, and "
             "compression ratio and spark timing set the efficiency of every cycle.",
    ),
    Mission(
        key="hot_lap",
        name="07 · Hot Lap",
        tier="Advanced",
        brief="Track day in 40 °C heat. Hold this small-block V8 at 6800 rpm or more making at least 345 kW, "
              "with the stock radiator (100 % or less), and keep the coolant at or under 103 °C. No knock, no "
              "red lights, 91-octane fuel. Right now it's boiling over.",
        criteria=(
            Criterion("Layout", "layout", "==", "v8x"),
            Criterion("Engine speed", "rpm", ">=", 6800, "rpm", "{:.0f}"),
            Criterion("Brake power", "brake_power_kW", ">=", 345.0, "kW"),
            Criterion("Intake / outside air temperature", "T_intake_C", ">=", 40.0, "°C", "{:.0f}"),
            Criterion("Radiator capacity", "radiator_pct", "<=", 100.0, "%", "{:.0f}"),
            Criterion("Coolant temperature", "coolant_C", "<=", 103.0, "°C", "{:.0f}"),
            Criterion("Fuel octane", "octane", "<=", 91, "", "{:.0f}"),
            NO_KNOCK, RUNS, NO_RED,
        ),
        start=dict(layout="v8x", bore_mm=101.6, stroke_mm=88.4, cr=9.7, rpm=6800.0, p_intake_kpa=100.0,
                   T_intake_C=40.0, octane=91, spark_btdc=18.0, piston_mass_g=620.0),
        hint="The radiator has to remove the heat the gas loses to the cylinder walls plus about half the "
             "friction heat. Friction grows with rpm², and wall heat grows with how hot and how long the gas "
             "sits against the metal. Bore, stroke, burn speed and spark timing all change that.",
    ),
    Mission(
        key="max_attack",
        name="08 · Max Attack",
        tier="Advanced",
        brief="Make at least 370 kW (496 hp) from 3.0 L or less without blowing anything up: no knock, peak "
              "pressure ≤ 115 bar, the rods at or below 75 % of their strength, coolant ≤ 112 °C, mean piston "
              "speed ≤ 22 m/s, on fuel no better than 93 octane.",
        criteria=(
            Criterion("Brake power", "brake_power_kW", ">=", 370.0, "kW"),
            Criterion("Total displacement", "displacement_total_L", "<=", 3.0, "L", "{:.2f}"),
            Criterion("Fuel octane", "octane", "<=", 93, "", "{:.0f}"),
            Criterion("Peak pressure", "p_max_bar", "<=", 115.0, "bar"),
            Criterion("Rod load", "rod_load_pct", "<=", 75.0, "%", "{:.0f}"),
            Criterion("Coolant temperature", "coolant_C", "<=", 112.0, "°C", "{:.0f}"),
            Criterion("Mean piston speed", "mean_piston_speed", "<=", 22.0, "m/s"),
            NO_KNOCK, RUNS, NO_RED,
        ),
        start=dict(layout="i4", bore_mm=86.0, stroke_mm=86.0, cr=9.0, rpm=5000.0, p_intake_kpa=170.0,
                   octane=93, spark_btdc=10.0, piston_mass_g=480.0),
        hint="Power needs air (boost), speed (rpm) and displacement, and each one stresses something different: "
             "boost raises knock and pressure, rpm loads the rods and the radiator, displacement is capped. "
             "More, smaller cylinders rev more safely. Spend your margins carefully.",
    ),
    Mission(
        key="natural_selection",
        name="09 · Natural Selection",
        tier="Advanced",
        brief="Design the best naturally aspirated engine you can: at least 190 kW from 3.0 L or less with no "
              "boost, a vibration index of 0.3 or less (smooth enough for a luxury car), at least 33 % brake "
              "efficiency, piston speed ≤ 20 m/s, on 93 octane or less, and no warning lights.",
        criteria=(
            Criterion("Brake power", "brake_power_kW", ">=", 190.0, "kW"),
            Criterion("Total displacement", "displacement_total_L", "<=", 3.0, "L", "{:.2f}"),
            Criterion("Manifold pressure (naturally aspirated)", "p_intake_kpa", "<=", 101.0, "kPa", "{:.0f}"),
            Criterion("Vibration index", "vibration_index", "<=", 0.3, "", "{:.2f}"),
            Criterion("Brake thermal efficiency", "eta_brake", ">=", 0.33, "", "{:.3f}"),
            Criterion("Mean piston speed", "mean_piston_speed", "<=", 20.0, "m/s"),
            Criterion("Fuel octane", "octane", "<=", 93, "", "{:.0f}"),
            NO_KNOCK, RUNS, NO_LIGHTS,
        ),
        start=dict(layout="i4", bore_mm=86.0, stroke_mm=86.0, cr=10.0, rpm=5000.0, p_intake_kpa=100.0, octane=91),
        hint="Look at the Layout help: some layouts cancel their own shaking completely. Then think about which "
             "bore and stroke let that layout rev high without exceeding the piston-speed limit.",
    ),
    Mission(
        key="hypermiler",
        name="10 · Hypermiler",
        tier="Advanced",
        brief="Beat Eco Cruise: deliver 20 ± 1 kW at 2200 rpm or below using no more than 250 g of fuel per kWh "
              "(about 33 % brake efficiency, vs 31 % in Eco Cruise), from at least 1.4 L, on 87 octane, with no warning lights.",
        criteria=(
            Criterion("Brake power", "brake_power_kW", "between", (19.0, 21.0), "kW"),
            Criterion("Engine speed", "rpm", "<=", 2200, "rpm", "{:.0f}"),
            Criterion("Total displacement", "displacement_total_L", ">=", 1.4, "L", "{:.2f}"),
            Criterion("Fuel use (BSFC)", "bsfc_g_kWh", "<=", 250.0, "g/kWh", "{:.0f}"),
            Criterion("Fuel octane", "octane", "<=", 87, "", "{:.0f}"),
            NO_KNOCK, RUNS, NO_LIGHTS,
        ),
        start=dict(layout="i4", bore_mm=86.0, stroke_mm=86.0, cr=10.0, rpm=2200.0, p_intake_kpa=50.0, octane=87),
        hint="Every loss counts here: pumping (throttle), friction (rpm, cylinder count), heat to the walls "
             "(a compact cylinder has less surface), and the cycle itself (compression ratio, spark, burn speed, "
             "mixture). The best answer changes several of these at once.",
    ),
    Mission(
        key="diagnose",
        name="11 · Shop Diagnosis",
        tier="Advanced",
        brief="A customer's 3.5 L V6 came in on a tow truck with a dashboard full of lights. Fix it: same layout "
              "and size (3.4-3.6 L), clear every warning light, and get at least 175 kW out of it at 4800 rpm or "
              "below (the customer never revs it higher). The customer only ever buys 87-octane regular.",
        criteria=(
            Criterion("Layout", "layout", "==", "v6"),
            Criterion("Total displacement", "displacement_total_L", "between", (3.4, 3.6), "L", "{:.2f}"),
            Criterion("Brake power", "brake_power_kW", ">=", 175.0, "kW"),
            Criterion("Engine speed", "rpm", "<=", 4800, "rpm", "{:.0f}"),
            Criterion("Fuel octane", "octane", "<=", 87, "", "{:.0f}"),
            NO_KNOCK, RUNS, NO_LIGHTS,
        ),
        start=dict(layout="v6", bore_mm=94.0, stroke_mm=83.0, cr=10.3, rpm=5000.0, p_intake_kpa=100.0,
                   octane=87, spark_btdc=18.0, piston_mass_g=500.0, starter="Weak battery", leak_pct=45.0,
                   phi=0.66, radiator_pct=50.0),
        hint="Work through it like a mechanic: will it crank (battery)? Does it have compression (leak-down)? "
             "Is the mixture right? Then check whether it overheats once it runs. Read each fault code: the "
             "diagnostics panel says what it means.",
    ),
]

# every challenge also requires realistic hardware settings
MISSIONS = [replace(m, criteria=m.criteria + (REALISTIC,)) for m in MISSIONS]

MISSIONS_BY_KEY = {m.key: m for m in MISSIONS}


def grade(mission: Mission, perf: dict) -> dict:
    """Evaluate a run. Returns per-criterion results and an engineering score."""
    rows = []
    for c in mission.criteria:
        ok, shown = c.check(perf)
        rows.append(dict(criterion=c.describe(), value=shown, passed=ok))
    passed = all(r["passed"] for r in rows)
    # engineering score (0-100) only for successful runs
    eff_ratio = max(perf["eta_brake"], 0.0) / max(perf["eta_otto"], 1e-6)
    knock_margin = max(0.0, 1.0 - perf["knock_value"])  # 0 at knock line, 1 far away
    p_margin = max(0.0, min(1.0, (120.0 - perf["p_max_bar"]) / 60.0))
    score = 0.0
    if passed:
        score = 100.0 * (0.6 * min(eff_ratio / 0.7, 1.0) + 0.2 * min(knock_margin / 0.3, 1.0)
                         + 0.2 * p_margin)
    return dict(rows=rows, passed=passed, score=score, eff_ratio=eff_ratio,
                knock_margin=knock_margin, p_margin=p_margin)


def stars(score: float) -> str:
    n = 3 if score >= 80 else 2 if score >= 60 else 1 if score > 0 else 0
    return "★" * n + "☆" * (3 - n)
