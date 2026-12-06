"""
Audit the challenges.

    python tools/check_missions.py audit     # no preset / start setup + ONE control change may pass
    python tools/check_missions.py solve KEY  # search for a setup that passes mission KEY

The audit takes every preset engine and every mission's starting engine, then
changes one control at a time across its whole range (and tries every layout
and every choice), and reports any combination that passes a mission.
"""

from __future__ import annotations

import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine_sim.analysis import performance  # noqa: E402
from engine_sim.cycle import EngineInputs, simulate  # noqa: E402
from engine_sim.layouts import LAYOUTS  # noqa: E402
from engine_sim.missions import MISSIONS, MISSIONS_BY_KEY, grade  # noqa: E402
from engine_sim.presets import CHOICES, PRESETS, RANGES, to_inputs_kwargs  # noqa: E402

DT = 1.0


def run(setup: dict) -> dict:
    kw = to_inputs_kwargs(setup)
    kw["dtheta"] = DT
    return performance(simulate(EngineInputs(**kw)))


def variations(base: dict):
    """Base setup plus every single-control change."""
    yield "(unchanged)", dict(base)
    for k, (lo, hi, _) in RANGES.items():
        for v in np.linspace(lo, hi, 17):
            yield f"{k}={v:.3g}", {**base, k: float(v)}
    for key in LAYOUTS:
        yield f"layout={key}", {**base, "layout": key}
    for k, opts in CHOICES.items():
        for v in opts:
            yield f"{k}={v}", {**base, k: v}


def _audit_one(args):
    base_name, base = args
    hits = []
    for desc, setup in variations(base):
        try:
            perf = run(setup)
        except Exception as e:  # pragma: no cover
            hits.append((base_name, desc, f"ERROR {e}"))
            continue
        for m in MISSIONS:
            if grade(m, perf)["passed"]:
                hits.append((base_name, desc, m.key))
    return hits


def audit() -> int:
    bases = [(f"preset: {n}", p) for n, p in PRESETS.items()]
    bases += [(f"start: {m.key}", m.start) for m in MISSIONS]
    with Pool() as pool:
        results = pool.map(_audit_one, bases)
    hits = [h for r in results for h in r]
    for h in hits:
        print("PASS WITH ONE CHANGE:", h)
    print(f"{len(hits)} one-change solutions found over {len(bases)} starting setups")
    return len(hits)


def shortfall(m, perf) -> float:
    tot = 0.0
    for c in m.criteria:
        v = perf[c.key]
        t = c.target
        if c.op == ">=":
            tot += max(0.0, (t - v) / max(abs(t), 1e-9))
        elif c.op == "<=":
            tot += max(0.0, (v - t) / max(abs(t), 1e-9))
        elif c.op == "between":
            mid = 0.5 * (t[0] + t[1])
            tot += max(0.0, (t[0] - v) / abs(mid), (v - t[1]) / abs(mid))
        else:
            tot += 0.0 if c.check(perf)[0] else 1.0
    return tot


SPACE = dict(
    bore_mm=(50, 115), stroke_mm=(40, 110), cr=(6, 14), rod_to_stroke=(1.5, 2.2), rpm=(1000, 9000),
    p_intake_kpa=(30, 250), phi=(0.7, 1.3), spark_btdc=(0, 45), burn_deg=(35, 80), radiator_pct=(50, 100),
)


def solve(key: str, iters: int = 4000, seed: int = 1, fixed: dict | None = None, layouts=None):
    m = MISSIONS_BY_KEY[key]
    rnd = random.Random(seed)
    fixed = dict(fixed or {})
    fixed.setdefault("T_intake_C", m.start.get("T_intake_C", 25.0))
    for c in m.criteria:
        if c.key == "layout":
            fixed["layout"] = c.target
    layouts = layouts or list(LAYOUTS)

    def sample():
        s = {k: rnd.uniform(*r) for k, r in SPACE.items()}
        s.update(layout=rnd.choice(layouts), octane=rnd.choice(CHOICES["octane"]),
                 rod_grade=rnd.choice(CHOICES["rod_grade"]))
        s.update(fixed)
        s["piston_mass_g"] = 4.7e-4 * s["bore_mm"] ** 3 + 5
        return s

    def score(s):
        try:
            return shortfall(m, run(s))
        except Exception:
            return 99.0

    best = sample(); bs = score(best)
    for i in range(iters):
        if bs == 0:
            break
        if i % 3 == 0:
            cand = sample()
        else:
            cand = dict(best)
            k = rnd.choice(list(SPACE) + ["layout", "octane", "rod_grade"])
            if k in SPACE:
                lo, hi = SPACE[k]
                cand[k] = min(hi, max(lo, cand[k] + rnd.gauss(0, 0.08 * (hi - lo))))
            elif k == "layout":
                cand[k] = rnd.choice(layouts)
            else:
                cand[k] = rnd.choice(CHOICES[k])
            cand.update(fixed)
            cand["piston_mass_g"] = 4.7e-4 * cand["bore_mm"] ** 3 + 5
        sc = score(cand)
        if sc <= bs:
            best, bs = cand, sc
    return bs, best


if __name__ == "__main__":
    if sys.argv[1] == "audit":
        sys.exit(1 if audit() else 0)
    elif sys.argv[1] == "solve":
        keys = sys.argv[2].split(",")
        iters = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
        with Pool() as pool:
            out = pool.starmap(solve, [(k, iters, seed) for k in keys for seed in (1, 2)])
        for (k, seed), (bs, best) in zip([(k, s) for k in keys for s in (1, 2)], out):
            print(k, seed, round(bs, 4), {a: (round(v, 2) if isinstance(v, float) else v) for a, v in best.items()})
