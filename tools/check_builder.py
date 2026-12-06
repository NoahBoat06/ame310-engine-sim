"""Enumerate every part combination for each Engine Builder level: list the
ones that fit, and which of those can meet the level's requirements."""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine_sim.analysis import performance  # noqa: E402
from engine_sim.cycle import simulate  # noqa: E402
from engine_sim.missions import grade  # noqa: E402
from engine_sim.parts import LEVELS, Build, build_inputs, check_fit, ecu_tune  # noqa: E402


def level_grade(level, perf):
    class _M:  # grade() only needs .criteria
        criteria = level.criteria
    return grade(_M, perf)


def fitting(level):
    p = level.parts
    for combo in itertools.product(p["block"], p["crank"], p["rod"], p["piston"], p["head"]):
        b = Build(*combo)
        checks, geo = check_fit(b)
        if all(c["passed"] for c in checks):
            yield b, geo


def _try(args):
    lv, b, geo = args
    max_oct = max(lv.octanes)
    for c in lv.criteria:
        if c.key == "octane":
            max_oct = min(max_oct, c.target)
    for ind in lv.parts["induction"]:
        for rpm in range(lv.rpm_range[0], lv.rpm_range[1] + 1, 500):
            bb = Build(b.block, b.crank, b.rod, b.piston, b.head, ind, rpm, max_oct)
            spark = ecu_tune(bb)
            perf = performance(simulate(build_inputs(bb, spark)))
            if level_grade(lv, perf)["passed"]:
                return (bb, round(geo["cr"], 2), spark, round(perf["brake_power_kW"]))
    return None


def main():
    from multiprocessing import Pool
    for lv in LEVELS:
        fits = list(fitting(lv))
        print(f"\n{lv.name}: {len(fits)} part sets fit")
        with Pool() as pool:
            winners = [w for w in pool.map(_try, [(lv, b, g) for b, g in fits]) if w]
        sets = {(w[0].block, w[0].crank, w[0].rod, w[0].piston, w[0].head, w[0].induction) for w in winners}
        for s in sorted(sets):
            ex = next(w for w in winners if (w[0].block, w[0].crank, w[0].rod, w[0].piston, w[0].head, w[0].induction) == s)
            print("  WINNING SET", s, "e.g. rpm", ex[0].rpm, "oct", ex[0].octane, "CR", ex[1], "spark", ex[2], "kW", ex[3])
        if not sets:
            print("  !! no winning set")
            for b, geo in fits[:10]:
                print("   fits:", b.block, b.crank, b.rod, b.piston, b.head, "CR", round(geo["cr"], 2), "L", round(geo["disp_L"], 2))


if __name__ == "__main__":
    main()
