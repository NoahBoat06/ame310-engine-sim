"""Engine Builder levels: the fit rules give one answer where the level says so,
and every level has a winning build."""

import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine_sim.analysis import performance  # noqa: E402
from engine_sim.cycle import simulate  # noqa: E402
from engine_sim.missions import grade  # noqa: E402
from engine_sim.parts import LEVELS_BY_KEY, Build, build_inputs, check_fit, ecu_tune  # noqa: E402

# (block, crank, rod, piston, head, induction, rpm, octane), found with tools/check_builder.py
WINNERS = {
    "b1_single": ("s86", "s86", "r139", "p86s", "hs", "na", 3000, 87),
    "b2_four": ("i4", "i4_86", "r143", "p86d", "hi4_42", "na", 3000, 87),
    "b3_smallblock": ("sb", "sb_884x", "r1448", "p1016f", "hsb_64", "na", 5000, 91),
    "b4_stroker": ("sb", "sb_953", "r1448", "p1016s", "hsb_58", "na", 5500, 93),
    "b5_boxer": ("f4", "f4_79", "r130", "p995d", "hf4", "roots", 5000, 93),
    "b6_tow": ("bb", "bb_1016", "r1558", "p108f", "hbb", "na", 3000, 87),
}


def fitting_sets(level):
    p = level.parts
    for combo in itertools.product(p["block"], p["crank"], p["rod"], p["piston"], p["head"]):
        checks, geo = check_fit(Build(*combo))
        if all(c["passed"] for c in checks):
            yield combo, geo


@pytest.mark.parametrize("key", list(WINNERS))
def test_winner_passes(key):
    lv = LEVELS_BY_KEY[key]
    b = Build(*WINNERS[key])
    assert all(c["passed"] for c in check_fit(b)[0])
    perf = performance(simulate(build_inputs(b, ecu_tune(b))))

    class _M:
        criteria = lv.criteria
    g = grade(_M, perf)
    assert g["passed"], [r for r in g["rows"] if not r["passed"]]


def test_single_has_one_answer():
    lv = LEVELS_BY_KEY["b1_single"]
    ok = [c for c, g in fitting_sets(lv) if 495 <= g["vd_cc"] <= 505]
    assert ok == [("s86", "s86", "r139", "p86s", "hs")]


def test_compression_level_has_one_answer():
    lv = LEVELS_BY_KEY["b2_four"]
    ok = [c for c, g in fitting_sets(lv) if 9.6 <= g["cr"] <= 10.2 and 1.95 <= g["disp_L"] <= 2.05]
    assert ok == [("i4", "i4_86", "r143", "p86d", "hi4_42")]
