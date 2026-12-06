"""
Default control values, preset engines and the slider ranges.

Kept free of Streamlit so the mission checker (tools/check_missions.py) can
use exactly the same presets and ranges as the app.
"""

from __future__ import annotations

DEFAULTS = dict(
    layout="single", n_cyl=1, size_mode="Bore & stroke", bore_mm=92.0, stroke_mm=75.0, disp_cc=500.0,
    bs_ratio=1.2, rod_to_stroke=1.7, cr=9.5, rpm=3000.0, p_intake_kpa=100.0, T_intake_C=25.0, phi=1.0,
    octane=91, spark_btdc=20.0, burn_deg=60.0, ideal_combustion=False, heat_transfer_mult=1.0,
    T_wall_C=180.0, piston_mass_g=450.0, friction_mult=1.0, eta_comb=0.90, variable_cp=True, gamma=1.4,
    dtheta=0.5, radiator_pct=100.0, leak_pct=0.0, starter="Stock", rod_grade="Stock (cast)",
)

PRESETS = {
    "Big single · 500 cc (default)": dict(layout="single", bore_mm=92.0, stroke_mm=75.0, cr=9.5, rpm=3000.0,
                                         p_intake_kpa=100.0, octane=91, spark_btdc=20.0, piston_mass_g=450.0),
    "Lawn mower · 160 cc": dict(layout="single", bore_mm=64.0, stroke_mm=50.0, cr=8.0, rpm=3000.0,
                                p_intake_kpa=100.0, octane=87, spark_btdc=15.0, piston_mass_g=200.0),
    "Dirt bike · 250 cc": dict(layout="single", bore_mm=78.0, stroke_mm=52.2, cr=11.5, rpm=8000.0,
                               p_intake_kpa=100.0, octane=93, spark_btdc=25.0, piston_mass_g=250.0,
                               rod_grade="Forged steel"),
    "Parallel twin · 700 cc": dict(layout="i2", bore_mm=80.0, stroke_mm=69.6, cr=11.0, rpm=6000.0,
                                   p_intake_kpa=100.0, octane=91, spark_btdc=20.0, piston_mass_g=350.0),
    "V-twin cruiser · 1.2 L": dict(layout="v2", bore_mm=101.0, stroke_mm=75.0, cr=10.0, rpm=4500.0,
                                   p_intake_kpa=100.0, octane=91, spark_btdc=16.0, piston_mass_g=520.0),
    "Compact car I3 · 1.0 L": dict(layout="i3", bore_mm=71.0, stroke_mm=84.2, cr=10.0, rpm=4000.0,
                                   p_intake_kpa=100.0, octane=87, spark_btdc=15.0, piston_mass_g=380.0),
    "Sedan I4 · 2.0 L": dict(layout="i4", bore_mm=86.0, stroke_mm=86.0, cr=10.0, rpm=4000.0,
                             p_intake_kpa=100.0, octane=87, spark_btdc=15.0, piston_mass_g=450.0),
    "Turbo I4 · 2.0 L": dict(layout="i4", bore_mm=86.0, stroke_mm=86.0, cr=9.0, rpm=5000.0,
                             p_intake_kpa=170.0, octane=93, spark_btdc=10.0, piston_mass_g=480.0),
    "Boxer flat-4 turbo · 2.5 L": dict(layout="flat4", bore_mm=99.5, stroke_mm=79.0, cr=8.2, rpm=5600.0,
                                       p_intake_kpa=160.0, octane=93, spark_btdc=10.0, piston_mass_g=520.0),
    "Inline-6 · 3.0 L": dict(layout="i6", bore_mm=84.0, stroke_mm=90.0, cr=10.5, rpm=4500.0,
                             p_intake_kpa=100.0, octane=91, spark_btdc=18.0, piston_mass_g=470.0),
    "V6 · 3.5 L": dict(layout="v6", bore_mm=94.0, stroke_mm=83.0, cr=10.3, rpm=5000.0, p_intake_kpa=100.0,
                       octane=91, spark_btdc=18.0, piston_mass_g=500.0),
    "Small-block V8 · 5.7 L": dict(layout="v8x", bore_mm=101.6, stroke_mm=88.4, cr=9.7, rpm=4500.0,
                                   p_intake_kpa=100.0, octane=91, spark_btdc=18.0, piston_mass_g=620.0),
    "Flat-plane V8 · 4.5 L": dict(layout="v8f", bore_mm=94.0, stroke_mm=81.0, cr=12.0, rpm=8000.0,
                                  p_intake_kpa=100.0, octane=100, spark_btdc=22.0, piston_mass_g=400.0,
                                  rod_grade="Forged steel", radiator_pct=130.0),
    "V12 · 6.0 L": dict(layout="v12", bore_mm=89.0, stroke_mm=80.0, cr=11.0, rpm=6500.0, p_intake_kpa=100.0,
                        octane=93, spark_btdc=20.0, piston_mass_g=430.0, rod_grade="Forged steel"),
}

# (min, max, step) of each numeric slider, used by the app and the mission checker
RANGES = dict(
    bore_mm=(40.0, 120.0, 0.5), stroke_mm=(30.0, 120.0, 0.5), cr=(4.0, 16.0, 0.1),
    rod_to_stroke=(1.4, 2.4, 0.05), rpm=(800.0, 9000.0, 100.0), p_intake_kpa=(25.0, 250.0, 1.0),
    T_intake_C=(-20.0, 80.0, 1.0), phi=(0.6, 1.5, 0.01), spark_btdc=(0.0, 50.0, 1.0),
    burn_deg=(20.0, 100.0, 1.0), heat_transfer_mult=(0.0, 3.0, 0.05), T_wall_C=(80.0, 350.0, 5.0),
    friction_mult=(0.0, 2.0, 0.05), piston_mass_g=(100.0, 1500.0, 10.0), eta_comb=(0.70, 1.00, 0.01),
    radiator_pct=(50.0, 200.0, 5.0), leak_pct=(0.0, 70.0, 1.0),
)
CHOICES = dict(
    octane=[87, 91, 93, 100],
    starter=["Weak battery", "Stock", "Heavy-duty"],
    rod_grade=["Stock (cast)", "Forged steel", "Billet (race)"],
)


def to_inputs_kwargs(setup: dict) -> dict:
    """Merge a setup over DEFAULTS and drop the UI-only keys, giving the keyword
    arguments for EngineInputs (bore & stroke sizing)."""
    from .layouts import LAYOUTS, layout_for

    s = {**DEFAULTS, **setup}
    lay = layout_for(s.get("layout"), s.get("n_cyl", 1))
    keys = ("bore_mm", "stroke_mm", "rod_to_stroke", "cr", "rpm", "p_intake_kpa", "T_intake_C", "phi",
            "octane", "spark_btdc", "burn_deg", "ideal_combustion", "heat_transfer_mult", "T_wall_C",
            "eta_comb", "piston_mass_g", "friction_mult", "variable_cp", "gamma", "dtheta", "radiator_pct",
            "leak_pct", "starter", "rod_grade")
    out = {k: s[k] for k in keys}
    out["layout"] = lay.key if lay.key in LAYOUTS else "single"
    out["n_cyl"] = lay.n_cyl
    return out
