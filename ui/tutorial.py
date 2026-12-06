"""
Guided tutorial content. Each step changes ONE thing on a reference engine and
shows, side by side, what the simulator predicts before and after.

Every number on the tutorial page is computed live by the same solver as the
rest of the app, so the explanations describe real model output.
"""

from __future__ import annotations

# metric spec: (label, perf key, format, multiplier)
M_POWER = ("Brake power", "brake_power_kW", "{:.1f} kW", 1.0)
M_TORQUE = ("Brake torque", "brake_torque_Nm", "{:.0f} N·m", 1.0)
M_EFF = ("Efficiency (fuel → crank)", "eta_brake", "{:.1f} %", 100.0)
M_PMAX = ("Peak pressure", "p_max_bar", "{:.0f} bar", 1.0)
M_TMAX = ("Peak gas temperature", "T_max_K", "{:.0f} K", 1.0)
M_DISP = ("Engine size", "displacement_total_L", "{:.2f} L", 1.0)
M_KNOCK = ("Knock meter (knocks at 100 %)", "knock_value", "{:.0f} %", 100.0)
M_PUMP = ("Pumping work per cycle", "W_pump_J", "{:.1f} J", 1.0)
M_FRIC = ("Power lost to friction", "friction_power_kW", "{:.1f} kW", 1.0)
M_PSPEED = ("Average piston speed", "mean_piston_speed", "{:.1f} m/s", 1.0)
M_COOL = ("Coolant temperature", "coolant_C", "{:.0f} °C", 1.0)
M_BSFC = ("Fuel per kWh (lower is better)", "bsfc_g_kWh", "{:.0f} g/kWh", 1.0)
M_EGT = ("Exhaust temperature", "T_exhaust_K", "{:.0f} K", 1.0)
M_VIB = ("Vibration (single cyl. = 1)", "vibration_index", "{:.2f}", 1.0)
M_ROD = ("Rod load (of its strength)", "rod_load_pct", "{:.0f} %", 1.0)
M_PSI = ("Compression test", "cranking_psi", "{:.0f} psi", 1.0)
M_TPEAK = ("Peak pressure angle", "theta_pmax", "{:+.0f}° after TDC", 1.0)

BASE = dict(layout="single", bore_mm=92.0, stroke_mm=75.0, cr=9.5, rpm=3000.0, p_intake_kpa=100.0, octane=91,
            spark_btdc=20.0, piston_mass_g=450.0)
I4 = dict(layout="i4", bore_mm=86.0, stroke_mm=86.0, cr=10.0, rpm=4000.0, p_intake_kpa=100.0, octane=91,
          spark_btdc=15.0, piston_mass_g=450.0)

STEPS = [
    dict(
        title="How an engine works",
        body="""
An engine turns **fuel** into **motion**. Everything happens inside a **cylinder** (a tube closed at the top)
with a **piston** that slides up and down. The piston is linked to a **crankshaft** by a **connecting rod**, which
turns the up-and-down motion into rotation, just like your legs on bicycle pedals.

Each cylinder repeats four **strokes** (two turns of the crank):

1. **Intake**: the piston moves down and sucks in air mixed with a little fuel (blue valve open).
2. **Compression**: both valves shut and the piston squeezes the mixture into a small space.
3. **Power**: the spark plug lights the mixture. It burns, gets very hot, the pressure shoots up and shoves the
   piston down. This is the only stroke that makes work.
4. **Exhaust**: the piston pushes the burned gas out (orange valve open).

From the closing of the intake valve to the opening of the exhaust valve the gas is a **closed system**: no mass
goes in or out, so the first law of thermodynamics (energy in = work out + energy stored) tells us exactly how it
behaves. That is what this simulator solves, 720 times per cycle.

Press **▶ START** below and pick **SLOW-MO** to watch it. The coloured gas shows temperature (blue cold → yellow
hot), the strip charts show pressure, temperature and volume, and the loop on the right is the **P–V diagram**:
the area inside it is the work each cycle delivers.
""",
        dashboard=BASE,
    ),
    dict(
        title="Engine size: bore and stroke",
        param="Bore and stroke",
        body="""
**Bore** is how wide the cylinder is; **stroke** is how far the piston travels. Together they set the
**displacement**: the volume of air the piston sweeps each time it goes down. Car badges like "2.0 L" add up
all the cylinders.

More displacement means more air per cycle, and more air means more fuel can burn, so you get more push on the
piston. We make the cylinder about a third bigger:
""",
        before=BASE, after={**BASE, "bore_mm": 100.0, "stroke_mm": 85.0},
        metrics=[M_DISP, M_POWER, M_TORQUE, M_EFF],
        notice="Power and torque grow almost in step with size, but efficiency barely moves: a bigger engine "
               "burns more fuel to do it. Size buys power, not economy.",
    ),
    dict(
        title="Compression ratio",
        param="Compression ratio",
        body="""
The **compression ratio** is how much the piston squeezes the mixture: the biggest cylinder volume divided by
the smallest. Squeezing harder before the spark means the hot gas can expand further afterwards, pushing the
piston for longer. That is the single biggest lever on **efficiency**: the ideal Otto cycle gives
η = 1 − 1/r^(γ−1).
""",
        before={**BASE, "cr": 8.0, "spark_btdc": 15.0}, after={**BASE, "cr": 11.0, "spark_btdc": 15.0},
        metrics=[M_EFF, M_POWER, M_PMAX, M_KNOCK],
        notice="Efficiency and power go up with the same fuel. The price is higher pressure and a higher knock "
               "meter: squeezing also heats the unburned mixture, and at some point it explodes on its own.",
    ),
    dict(
        title="Throttle and boost (manifold pressure)",
        param="Manifold pressure",
        body="""
The **gas pedal** opens a valve (the throttle) in front of the engine. Manifold pressure is the air pressure
just before the cylinder: about 100 kPa with the pedal on the floor, lower when the throttle is partly closed. A
**turbocharger** or **supercharger** pushes it above atmospheric (boost).

Here we go from cruising at half throttle to full throttle:
""",
        before={**BASE, "p_intake_kpa": 50.0}, after=BASE,
        metrics=[M_POWER, M_EFF, M_PUMP],
        notice="Half throttle more than halves the power, and efficiency drops too, because the piston has to "
               "suck against the closed throttle (negative pumping work). That is why small engines working hard "
               "are more economical than big ones loafing.",
    ),
    dict(
        title="Engine speed (rpm)",
        param="Engine speed",
        body="""
**rpm** is how many times the crankshaft turns each minute. Each cylinder fires once every two turns, so more rpm
means more power strokes per second. But friction grows quickly with speed, the piston moves faster, and the
radiator has more heat to remove.
""",
        before=BASE, after={**BASE, "rpm": 6500.0},
        metrics=[M_POWER, M_TORQUE, M_FRIC, M_PSPEED, M_COOL],
        notice="Power roughly doubles, but torque (the push per turn) does not: friction eats into it. Piston speed "
               "and coolant temperature climb, which is why every engine has a redline.",
    ),
    dict(
        title="Air-fuel mixture (φ)",
        param="Equivalence ratio",
        body="""
For every 14.7 kg of air, exactly 1 kg of gasoline burns completely. That is **φ = 1**. Less fuel is **lean**
(φ < 1), more is **rich** (φ > 1). Here we lean the mixture out by 15 % at full throttle:
""",
        before=BASE, after={**BASE, "phi": 0.85},
        metrics=[M_POWER, M_EFF, M_TMAX, M_EGT],
        notice="Less fuel per cycle means less power and a much cooler flame, while the efficiency of each cycle "
               "barely changes in this model. The real payoff of lean burning is at part throttle: to make the "
               "same power you open the throttle wider, which cuts the pumping loss (try it in Eco Cruise). Go "
               "below φ ≈ 0.7 and the engine misfires (CHECK ENGINE light).",
    ),
    dict(
        title="Spark timing",
        param="Spark advance",
        body="""
The flame takes time to spread through the cylinder, so the spark fires **before** the piston reaches the top
(measured in degrees of crank rotation, "before TDC"). Fire too late and the gas burns while the piston is already
moving away. Fire too early and the burning gas fights the piston on its way up. The best timing puts the
pressure peak about 10-16° after the top.
""",
        before={**BASE, "spark_btdc": 5.0}, after={**BASE, "spark_btdc": 20.0},
        metrics=[M_TPEAK, M_POWER, M_EFF, M_EGT],
        notice="With late spark the pressure peaks too late, power and efficiency drop, and the wasted energy leaves "
               "as a hotter exhaust. Moving the spark earlier recovers it, until knock gets close.",
    ),
    dict(
        title="Knock and octane",
        param="Fuel octane",
        body="""
**Knock** (detonation) is the last bit of unburned mixture exploding on its own before the flame reaches it. It
makes a metallic pinging sound and can crack pistons. **Octane** is a fuel's resistance to knock: it is not more
energy. A high-compression engine on cheap fuel:
""",
        before={**BASE, "cr": 11.5, "octane": 87, "spark_btdc": 20.0},
        after={**BASE, "cr": 11.5, "octane": 100, "spark_btdc": 20.0},
        metrics=[M_KNOCK, M_EFF, M_POWER],
        notice="Same engine, same settings: the 87-octane fuel knocks (the KNOCK light flashes), the 100-octane fuel "
               "does not. With cheap fuel you must lower compression, retard the spark, or cool the intake air.",
    ),
    dict(
        title="Engine layouts",
        param="Layout",
        body="""
Cylinders can be arranged in one row (**inline**), in two rows at an angle (**V**), or lying flat facing each
other (**boxer**). The pistons are the same, but the way their motion adds up is not. Pistons that are stopped and
started twice per turn create shaking forces; in some layouts they cancel, in others they add.

Same 2.0 L cylinders, two arrangements:
""",
        before=I4, after={**I4, "layout": "flat4"},
        metrics=[M_VIB, M_POWER, M_FRIC],
        notice="The inline-4's second-order forces (from all four pistons at once) add up; in the boxer the opposed "
               "pistons cancel them almost completely. The boxer also has fewer main bearings, so slightly less "
               "friction. Try the inline-6, V12 or cross-plane V8: they cancel everything.",
    ),
    dict(
        title="Engine health and warning lights",
        param="Cooling and condition",
        body="""
Real engines fail in predictable ways, and the dashboard shows it with **warning lights** and **fault codes**:

| Light | Means | Usually caused by |
|---|---|---|
| CHECK ENGINE | a fault code is stored | misfire, lean/rich mixture, high pressure, knock |
| COOLANT | coolant above ~108 °C | too much load or rpm, small radiator, hot day |
| OIL / ROD | connecting rods overloaded or broken | over-revving, heavy pistons |
| BATTERY | the starter can't turn the engine | weak battery, very high compression |
| LOW COMP | compression test below ~100 psi | worn rings, leaky valves |
| OVER-REV | pistons moving too fast | rpm too high for the stroke |

Here is the same engine revved hard with a radiator that's too small:
""",
        before={**I4, "rpm": 6500.0}, after={**I4, "rpm": 6500.0, "radiator_pct": 72.0},
        metrics=[M_COOL, M_ROD, M_PSI],
        notice="The coolant climbs past 118 °C and the COOLANT light turns red (above ~128 °C it boils and the head "
               "gasket fails). Try a weak battery, 50 % leakage, or "
               "9000 rpm in Free Play and press START to watch the engine refuse to crank, misfire, or throw a rod.",
    ),
    dict(
        title="Reading the results",
        body="""
| Result | What it tells you |
|---|---|
| **Brake power** (kW, hp) | how fast the engine does work at the crankshaft: top speed and acceleration |
| **Brake torque** (N·m) | the twisting force: pulling away and towing |
| **Brake thermal efficiency** | the share of the fuel's energy that becomes useful work (the rest is heat) |
| **Ideal Otto efficiency** | the theoretical limit at this compression ratio; the gap shows real-world losses |
| **Peak pressure / temperature** | how hard the parts are being worked |
| **IMEP / BMEP** | average push on the piston before / after friction: compares engines of any size |
| **BSFC** | grams of fuel per kWh: fuel economy |
| **P–V diagram** | the area of the loop is the work per cycle; a fatter loop is more work |
| **Energy balance** | where the fuel energy goes: work, wall heat, exhaust |

You've seen every major control. Next:
* **🎯 Challenges** set engineering targets (some are hard!).
* **🧩 Engine Builder** has you assemble real parts that must physically fit.
* **🏁 Free play** lets you change anything, with a "?" next to every control.
""",
    ),
]
