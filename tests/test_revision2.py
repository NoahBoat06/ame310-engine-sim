"""Tests for the second revision round: losses, constraint finder, advanced
models, the four labs and the alternative mechanisms."""

import math
from dataclasses import replace

import numpy as np

from engine_sim import advanced, architecture, flame, hybrid, losses, optimizer, vcr
from engine_sim.analysis import otto_efficiency, performance
from engine_sim.cycle import EngineInputs, simulate
from engine_sim.geometry import OpposedPistonGeometry, ScotchYokeGeometry, make_geometry
from engine_sim.presets import PRESETS, to_inputs_kwargs

BASE = EngineInputs(dtheta=1.0)


def test_loss_cascade_starts_at_otto_and_only_loses():
    rows = losses.cascade(BASE)
    assert math.isclose(rows[0]["eta_i"], otto_efficiency(BASE.cr, 1.4), rel_tol=2e-3)
    etas = [r["eta_i"] for r in rows[:-1]] + [rows[-1]["eta_b"]]
    assert all(b <= a + 1e-6 for a, b in zip(etas, etas[1:]))
    assert rows[-1]["P_brake_kW"] < rows[-1]["P_ind_kW"]
    assert 0.8 < rows[-1]["eta_m"] < 0.95


def test_default_wiebe_unchanged():
    p = performance(simulate(EngineInputs()))
    assert abs(p["brake_power_kW"] - 16.007) < 0.01


def test_wiebe_shape_changes_burn():
    a = advanced.burn_angles(simulate(replace(BASE, wiebe_m=0.5)))
    b = advanced.burn_angles(simulate(replace(BASE, wiebe_m=4.0)))
    assert a["CA10"] < b["CA10"]


def test_feasible_map_respects_limits():
    fm = optimizer.feasible_map(BASE, [7, 9, 11, 13], [1500, 2000, 2400], 2600, 70, 10.0, True)
    assert fm["best"] is not None
    b = fm["best"]
    assert b["T_max"] <= 2600 and b["p_max"] <= 70 and b["P"] >= 10.0
    assert math.isclose(optimizer.q_in_from_phi(optimizer.phi_from_q_in(2000, 0.9), 0.9), 2000, rel_tol=1e-9)


def test_emissions_trends():
    lean = advanced.phi_sweep(BASE, [0.8, 0.95, 1.2])
    nox = [d["nox"] for d in lean]
    co = [d["co"] for d in lean]
    assert nox[1] > nox[0] and nox[1] > nox[2]  # NOx peaks near stoichiometric
    assert co[2] > 5 * co[1]  # CO rises steeply rich
    assert all(d["hc"] > 0 for d in lean)


def test_volumetric_efficiency_drops_when_valves_choke():
    lo = advanced.volumetric_efficiency(BASE, 4500, valve_dia_ratio=0.3)
    hi = advanced.volumetric_efficiency(BASE, 4500, valve_dia_ratio=0.55)
    assert lo["Z"] > 0.6 and lo["eta_v"] < hi["eta_v"]


def test_uncertainty_tools_run():
    t = advanced.tornado(BASE)
    s = {r["field"]: r["brake_power_kW_S"] for r in t["rows"]}
    assert s["eta_comb"] > 0.8 and s["p_intake_kpa"] > 0.8
    mc = advanced.monte_carlo(BASE, n=20)
    assert mc["brake_power_kW"]["std"] > 0


def test_alternative_geometries():
    g = make_geometry("opposed", BASE)
    assert isinstance(g, OpposedPistonGeometry)
    assert 1.95 * BASE.geometry().Vd < g.Vd < 2.0 * BASE.geometry().Vd
    assert abs(g.volume(0.0) - g.Vc) < 1e-12 and abs(g.Vmax / g.Vc - BASE.cr) < 1e-9
    y = make_geometry("yoke", BASE)
    assert isinstance(y, ScotchYokeGeometry)
    for geom in (g, y):
        r = simulate(BASE, geom)
        assert abs(r.energy_residual) / r.Q_in < 1e-3


def test_architecture_comparison():
    out = {o["kind"]: o for o in architecture.compare(BASE)}
    assert abs(out["opposed"]["total_L"] - out["slider"]["total_L"]) / out["slider"]["total_L"] < 0.02
    assert out["opposed"]["heat_loss_pct"] < out["slider"]["heat_loss_pct"]
    assert out["yoke"]["eta_m"] < out["slider"]["eta_m"]


def test_vcr_saves_fuel_at_part_load():
    m = vcr.vcr_map(replace(BASE, rpm=2000), [40, 100, 160], np.arange(8.0, 16.1, 2.0))
    assert m["best_cr"][0] > m["best_cr"][-1]
    assert m["best_eta"][0] > m["fixed_eta"][0]


def test_prechamber_burns_faster_and_is_more_stable():
    s = flame.flame_state(BASE, "Spark plug (central)")
    p = flame.flame_state(BASE, "Passive pre-chamber (6 jets)")
    assert abs(s["burn_deg"] - 60.0) < 1e-6  # calibrated to the default burn duration
    assert p["burn_deg"] < s["burn_deg"]
    lean = replace(BASE, phi=0.75)
    assert flame.cycle_variation(lean, "Passive pre-chamber (6 jets)", 12)["cov"] < \
        flame.cycle_variation(lean, "Spark plug (central)", 12)["cov"]


def test_hybrid_beats_conventional():
    inp = replace(EngineInputs(**to_inputs_kwargs(PRESETS["Sedan I4 · 2.0 L"])), dtheta=1.0)
    m = hybrid.engine_map(inp, np.arange(1000, 6501, 1000), [30, 50, 70, 100])
    t, v = hybrid.drive_cycle("City (stop and go)")
    conv = hybrid.run_conventional(m, t, v)
    hyb = hybrid.run_hybrid(m, t, v)
    assert hyb["L_100km"] < conv["L_100km"]
    assert hyb["E_regen_kWh"] > 0
