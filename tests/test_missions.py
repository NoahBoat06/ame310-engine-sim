"""Every challenge must be solvable, and none may be passed by a preset engine
(or the challenge's own starting engine) plus a single control change.

Run with:  python -m pytest tests
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine_sim.analysis import performance  # noqa: E402
from engine_sim.cycle import EngineInputs, simulate  # noqa: E402
from engine_sim.missions import MISSIONS, MISSIONS_BY_KEY, grade  # noqa: E402
from engine_sim.presets import to_inputs_kwargs  # noqa: E402

# One known solution per challenge (found with tools/check_missions.py solve).
SOLUTIONS = {
    "first_fire": dict(layout="single", bore_mm=66.0, stroke_mm=70.5, cr=10.0, rod_to_stroke=1.65, rpm=3300.0,
                       p_intake_kpa=78.0, phi=1.0, spark_btdc=20.0, burn_deg=43.0, octane=87, piston_mass_g=150.0),
    "pressure_target": dict(layout="single", bore_mm=69.5, stroke_mm=72.8, cr=9.25, rod_to_stroke=1.65,
                            rpm=2900.0, p_intake_kpa=80.0, phi=0.99, spark_btdc=13.5, burn_deg=39.0, octane=87,
                            piston_mass_g=170.0),
    "knock_limit": dict(layout="v12", bore_mm=111.5, stroke_mm=99.5, cr=14.0, rod_to_stroke=2.1, rpm=3350.0,
                        p_intake_kpa=116.0, phi=0.86, spark_btdc=3.0, burn_deg=53.0, octane=87, T_intake_C=35.0,
                        piston_mass_g=660.0),
    "torque_target": dict(layout="i6", bore_mm=71.5, stroke_mm=72.5, cr=10.0, rod_to_stroke=2.05, rpm=1950.0,
                          p_intake_kpa=145.0, phi=1.18, spark_btdc=4.0, burn_deg=55.0, octane=91, piston_mass_g=180.0),
    "redline": dict(layout="v8x", bore_mm=67.5, stroke_mm=69.5, cr=14.0, rod_to_stroke=1.5, rpm=6700.0,
                    p_intake_kpa=100.5, phi=1.0, spark_btdc=6.0, burn_deg=35.0, octane=91, piston_mass_g=150.0,
                    rod_grade="Billet (race)"),
    "eco_cruise": dict(layout="i6", bore_mm=69.5, stroke_mm=67.5, cr=12.0, rod_to_stroke=1.6, rpm=1900.0,
                       p_intake_kpa=65.6, phi=0.88, spark_btdc=19.0, burn_deg=55.6, octane=87, piston_mass_g=170.0),
    "hot_lap": dict(layout="v8x", bore_mm=115.0, stroke_mm=90.5, cr=10.6, rod_to_stroke=1.65, rpm=6850.0,
                    p_intake_kpa=101.0, phi=1.3, spark_btdc=0.0, burn_deg=65.0, octane=87, T_intake_C=40.0,
                    piston_mass_g=720.0, rod_grade="Forged steel", radiator_pct=97.0),
    "max_attack": dict(layout="i3", bore_mm=115.0, stroke_mm=94.5, cr=12.0, rod_to_stroke=1.5, rpm=6580.0,
                       p_intake_kpa=231.0, phi=0.8, spark_btdc=12.5, burn_deg=67.5, octane=93, piston_mass_g=720.0,
                       rod_grade="Forged steel"),
    "natural_selection": dict(layout="v8x", bore_mm=83.5, stroke_mm=68.0, cr=13.8, rod_to_stroke=1.5, rpm=6340.0,
                              p_intake_kpa=100.8, phi=0.97, spark_btdc=13.0, burn_deg=41.0, octane=93,
                              piston_mass_g=280.0, rod_grade="Billet (race)"),
    "hypermiler": dict(layout="flat6", bore_mm=75.0, stroke_mm=65.7, cr=14.0, rod_to_stroke=1.5, rpm=2000.0,
                       p_intake_kpa=65.6, phi=0.89, spark_btdc=10.0, burn_deg=47.4, octane=87, piston_mass_g=210.0,
                       rod_grade="Forged steel"),
    "diagnose": dict(layout="v6", bore_mm=94.5, stroke_mm=82.0, cr=9.75, rod_to_stroke=1.7, rpm=4630.0,
                     p_intake_kpa=110.0, phi=1.13, spark_btdc=17.0, burn_deg=75.0, octane=87, piston_mass_g=400.0,
                     radiator_pct=55.0),
}


def _perf(setup):
    return performance(simulate(EngineInputs(**to_inputs_kwargs(setup))))


@pytest.mark.parametrize("key", list(MISSIONS_BY_KEY))
def test_solution_passes(key):
    g = grade(MISSIONS_BY_KEY[key], _perf(SOLUTIONS[key]))
    assert g["passed"], [r for r in g["rows"] if not r["passed"]]


@pytest.mark.parametrize("key", list(MISSIONS_BY_KEY))
def test_start_does_not_pass(key):
    m = MISSIONS_BY_KEY[key]
    assert not grade(m, _perf(m.start))["passed"]


def test_every_mission_has_solution():
    assert set(SOLUTIONS) == {m.key for m in MISSIONS}
