"""
Plain-language help for every control (the "?" markers in the sidebar).

Written for someone who has never opened a hood: what the part is, what
happens when you move the slider, and what to watch on the dashboard.
"""

HELP = {
    "layout": (
        "How the cylinders are arranged. **Inline** engines put them in one row, **V** engines split them "
        "into two rows that share one crankshaft (shorter engine), and **flat / boxer** engines lay them "
        "down facing each other. The layout changes how smoothly the engine runs, how much it shakes, and "
        "a little of its friction. Watch the *Vibration* number and the crank-torque gauge."
    ),
    "size_mode": "Choose whether you size each cylinder by its bore and stroke, or by its volume and shape.",
    "bore_mm": (
        "The **bore** is how wide each cylinder is, like the diameter of a can. A wider bore means a bigger "
        "piston, more air per cycle and more power, but also more surface for heat to escape through."
    ),
    "stroke_mm": (
        "The **stroke** is how far the piston travels up and down. A longer stroke holds more air (more "
        "torque) but makes the piston move faster at the same rpm, which limits how fast the engine can spin."
    ),
    "disp_cc": (
        "How much air one cylinder sweeps each time the piston goes down. Add up all the cylinders and you "
        "get the engine size you see on a car badge (e.g. 2.0 L). Bigger = more power, more fuel."
    ),
    "bs_ratio": (
        "The shape of the cylinder. Wide-and-short (above 1) likes to rev high, like a sports bike. "
        "Narrow-and-tall (below 1) makes torque low down, like a truck."
    ),
    "cr": (
        "How much the piston squeezes the air before the spark. Squeezing harder gets more work out of the "
        "same fuel (better efficiency), but the air gets hot and can explode on its own: that's **knock**. "
        "Most car engines sit between 9 and 12."
    ),
    "rod_to_stroke": (
        "How long the connecting rod is compared with the stroke. Longer rods push the piston more "
        "smoothly and lean on the cylinder wall less, but make the engine taller."
    ),
    "rpm": (
        "How fast the crankshaft spins, in revolutions per minute. More rpm means more power strokes every "
        "second, so more power, until friction and the parts' strength catch up with you. The red zone on "
        "the tachometer is where trouble starts."
    ),
    "p_intake_kpa": (
        "This is your **gas pedal**. Around 100 kPa is the pedal on the floor with no turbo. Lower values "
        "mean the throttle is partly closed (cruising). Above 101 kPa a turbo or supercharger is forcing "
        "extra air in, which makes big power but raises knock risk and pressure."
    ),
    "T_intake_C": (
        "The temperature of the air going in, which is also the outside air the radiator uses. Cold air is "
        "denser (more power) and less likely to knock. Hot days make engines run hotter."
    ),
    "phi": (
        "How much fuel is mixed with the air. 1.0 is the chemically perfect amount. Below 1 is **lean** "
        "(saves fuel, less power, can misfire). Above 1 is **rich** (wastes fuel, black smoke)."
    ),
    "octane": (
        "The fuel's resistance to exploding on its own. Higher octane lets you use more compression, boost "
        "or spark advance without knocking. It does **not** contain more energy."
    ),
    "spark_btdc": (
        "When the spark plug fires, in degrees of crank turn before the piston reaches the top. Fire too "
        "late and the push comes after the piston is already going down (wasted). Fire too early and the "
        "burning gas pushes against the piston on its way up, and knock gets likely. There is a sweet spot."
    ),
    "burn_deg": (
        "How long the flame takes to burn through the cylinder, measured in crank degrees. Faster burning "
        "is closer to the ideal engine. Swirly, compact combustion chambers burn faster."
    ),
    "ideal_combustion": (
        "Switch to the textbook ideal Otto cycle: all the fuel burns instantly at the top. Real engines "
        "can't do this, so compare the two to see what finite burn time costs."
    ),
    "heat_transfer_mult": (
        "How much heat leaks from the hot gas into the cylinder walls. 0 is a perfectly insulated cylinder "
        "(impossible). Higher values cool the gas, waste energy, and load the radiator more."
    ),
    "T_wall_C": "Temperature of the metal walls the gas touches. Hotter walls take less heat from the gas.",
    "friction_mult": (
        "Rubbing in the piston rings, bearings and valve train. 1 is a typical engine. Friction grows fast "
        "with rpm and turns into heat the radiator has to remove."
    ),
    "piston_mass_g": (
        "How heavy each piston and the top of its rod are. Heavy parts have to be stopped and started twice "
        "every turn, which pulls hard on the connecting rods at high rpm and makes the engine shake."
    ),
    "eta_comb": "The share of the fuel that actually burns. 0.9 means 10 % leaves unburned.",
    "variable_cp": (
        "Lets the gas properties change with temperature like real air does. Turn it off to use the "
        "simple constant values from the textbook."
    ),
    "gamma": "The heat-capacity ratio used when the gas properties are held constant (1.4 for cold air).",
    "dtheta": (
        "How finely the computer steps through each cycle. Smaller steps are more accurate but slower. "
        "0.5° is already converged (see Validation)."
    ),
    "radiator_pct": (
        "How much heat the radiator and fan can get rid of, compared with the stock radiator for an engine "
        "this size. Watch the **coolant temperature** gauge: normal is 90 °C, the TEMP light comes on when "
        "it climbs past ~108 °C."
    ),
    "leak_pct": (
        "Worn piston rings and leaky valves let some of the squeezed air escape before the spark. A healthy "
        "engine loses only a few percent. Lots of leakage means **low compression**: weak, misfiring, and "
        "eventually it won't start."
    ),
    "starter": (
        "The battery and starter motor that spin the engine to start it. A weak battery can't turn over a "
        "big or high-compression engine: you only hear a click."
    ),
    "rod_grade": (
        "How strong the connecting rods are. The rods get pulled hardest at high rpm, when the piston has to "
        "be stopped at the top. Over-rev a stock rod and it can snap (a **thrown rod**). Forged and billet "
        "rods cost more but take much more."
    ),
}

# Short glossary for results, used by the tutorial and tooltips on metrics.
RESULTS_HELP = {
    "power": "How fast the engine does work: what decides top speed and acceleration. 1 kW ≈ 1.34 hp.",
    "torque": "The twisting force on the crankshaft: what you feel pulling away from a stop or towing.",
    "eff": (
        "Brake thermal efficiency: the share of the fuel's energy that reaches the crankshaft. The rest "
        "leaves as hot exhaust and through the radiator."
    ),
    "pmax": "The highest pressure inside the cylinder. The head gasket, piston and rods all have to survive it.",
    "tmax": "The hottest the burning gas gets. Hot gas makes power but also heats the metal around it.",
    "bmep": (
        "Brake mean effective pressure: the average push on the piston after friction. It lets you compare "
        "engines of different sizes fairly."
    ),
    "bsfc": "Fuel used per unit of work (grams per kWh). Lower is better: this is the engine's fuel economy.",
    "coolant": "Coolant temperature. 90 °C is normal; above ~118 °C the engine is overheating.",
    "vibration": (
        "How much the engine shakes compared with a single cylinder (1.0). 0 means the layout cancels its "
        "own shaking forces completely."
    ),
    "rodload": "How hard the connecting rods are working, as a share of what they can carry.",
}
