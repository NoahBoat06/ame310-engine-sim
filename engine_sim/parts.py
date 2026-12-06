"""
Engine Builder: a parts catalog, the rules that decide whether parts fit
together, and the puzzle levels.

Real engine builders check the same things:

1. Bore match.     The piston diameter must equal the block's bore.
2. Crank match.    The crankshaft must be made for that block (same family:
                   number of throws, main-bearing layout) and its stroke must
                   fit inside the crankcase (stroke <= block max stroke).
3. Deck stack-up.  Half the stroke + rod length + piston compression height
                   (pin centre to crown) must put the piston crown just below
                   the top of the block at TDC:
                       deck clearance = deck height - (S/2 + L_rod + CH)
                   must be 0.0 to 1.5 mm. Negative = the piston hits the head;
                   too large = poor squish and lost compression.
4. Head match.     The cylinder head must be made for that block family.

From the parts we compute the engine:
    Vd per cylinder = pi/4 B^2 S
    Vc = chamber volume + gasket volume (pi/4 (B+1 mm)^2 x 1.0 mm)
         + deck clearance volume (pi/4 B^2 x clearance) - piston dome volume
    r  = (Vd + Vc) / Vc
and the head's port flow sets the volumetric efficiency at each rpm:
    VE = VE_peak [1 - 0.35 (rpm / rpm_peak - 1)^2]   (clipped to 0.55-0.95)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

GASKET_MM = 1.0


@dataclass(frozen=True)
class Block:
    key: str
    name: str
    family: str
    layout: str
    bore: float  # mm
    deck: float  # mm, crank centre line to block deck
    max_stroke: float  # mm


@dataclass(frozen=True)
class Crank:
    key: str
    name: str
    family: str
    layout: str  # layout this crank gives (e.g. cross- vs flat-plane V8)
    stroke: float  # mm


@dataclass(frozen=True)
class Rod:
    key: str
    name: str
    length: float  # mm, centre to centre
    grade: str  # rod strength class (health.ROD_GRADES)


@dataclass(frozen=True)
class Piston:
    key: str
    name: str
    bore: float  # mm
    ch: float  # compression height, mm (pin centre to crown)
    dome: float  # cc, + dome (raises compression), - dish
    mass: float  # g, reciprocating mass incl. pin, rings and small end


@dataclass(frozen=True)
class Head:
    key: str
    name: str
    family: str
    chamber: float  # cc
    peak_rpm: float  # rpm where the ports flow best
    ve_peak: float = 0.92


@dataclass(frozen=True)
class Induction:
    key: str
    name: str
    map_kpa: float


B = Block
BLOCKS = {b.key: b for b in [
    B("s80", "Thumper single · 80 mm bore", "S", "single", 80.0, 213.0, 92.0),
    B("s86", "Thumper single · 86 mm bore", "S", "single", 86.0, 213.0, 92.0),
    B("s92", "Thumper single · 92 mm bore", "S", "single", 92.0, 213.0, 92.0),
    B("i3", "Triple · I3 71 mm", "I3", "i3", 71.0, 200.0, 86.0),
    B("i4", "Four-pot · I4 86 mm", "I4", "i4", 86.0, 219.5, 92.0),
    B("f4", "Boxer · flat-4 99.5 mm", "F4", "flat4", 99.5, 201.0, 82.0),
    B("i6", "Straight-six · I6 84 mm", "I6", "i6", 84.0, 230.0, 92.0),
    B("v6", "V6 · 60° 94 mm", "V6", "v6", 94.0, 222.0, 88.0),
    B("sb", "Small-block V8 · 101.6 mm (4.00 in)", "SB", "v8x", 101.6, 229.2, 95.5),
    B("bb", "Big-block V8 · 107.95 mm (4.25 in)", "BB", "v8x", 107.95, 249.0, 108.0),
]}

C = Crank
CRANKS = {c.key: c for c in [
    C("s75", "Single crank · 75 mm stroke", "S", "single", 75.0),
    C("s86", "Single crank · 86 mm stroke", "S", "single", 86.0),
    C("i3_84", "I3 crank · 84.2 mm", "I3", "i3", 84.2),
    C("i4_86", "I4 crank · 86 mm", "I4", "i4", 86.0),
    C("i4_94", "I4 long-stroke crank · 94 mm", "I4", "i4", 94.0),
    C("f4_79", "Boxer crank · 79 mm", "F4", "flat4", 79.0),
    C("i6_90", "I6 crank · 90 mm", "I6", "i6", 90.0),
    C("v6_83", "V6 split-pin crank · 83 mm", "V6", "v6", 83.0),
    C("sb_884x", "Small-block cross-plane · 88.4 mm (3.48 in)", "SB", "v8x", 88.4),
    C("sb_884f", "Small-block flat-plane · 88.4 mm", "SB", "v8f", 88.4),
    C("sb_953", "Small-block stroker · 95.25 mm (3.75 in)", "SB", "v8x", 95.25),
    C("bb_1016", "Big-block cross-plane · 101.6 mm (4.00 in)", "BB", "v8x", 101.6),
]}

R = Rod
RODS = {r.key: r for r in [
    R("r124", "124.0 mm rod · cast", 124.0, "Stock (cast)"),
    R("r130", "130.0 mm rod · cast", 130.0, "Stock (cast)"),
    R("r134", "134.0 mm rod · cast", 134.0, "Stock (cast)"),
    R("r139", "139.0 mm rod · cast", 139.0, "Stock (cast)"),
    R("r143", "143.0 mm rod · cast", 143.0, "Stock (cast)"),
    R("r143f", "143.0 mm rod · forged", 143.0, "Forged steel"),
    R("r1448", "144.8 mm (5.7 in) rod · cast", 144.8, "Stock (cast)"),
    R("r1448f", "144.8 mm (5.7 in) rod · forged", 144.8, "Forged steel"),
    R("r1524", "152.4 mm (6.0 in) rod · forged", 152.4, "Forged steel"),
    R("r1558", "155.8 mm rod · forged", 155.8, "Forged steel"),
]}

P = Piston
PISTONS = {p.key: p for p in [
    P("p80", "80 mm flat-top · CH 30.5", 80.0, 30.5, 0.0, 300.0),
    P("p86s", "86 mm flat-top · CH 30.5", 86.0, 30.5, 0.0, 360.0),
    P("p86s_low", "86 mm flat-top · CH 28.0", 86.0, 28.0, 0.0, 340.0),
    P("p92", "92 mm flat-top · CH 30.5", 92.0, 30.5, 0.0, 420.0),
    P("p71", "71 mm flat-top · CH 33.4", 71.0, 33.4, 0.0, 200.0),
    P("p86d", "86 mm dish −6 cc · CH 33.0", 86.0, 33.0, -6.0, 380.0),
    P("p86p", "86 mm dome +4 cc · CH 33.0", 86.0, 33.0, 4.0, 390.0),
    P("p995", "99.5 mm flat-top · CH 31.0", 99.5, 31.0, 0.0, 480.0),
    P("p995d", "99.5 mm dish −10 cc · CH 31.0", 99.5, 31.0, -10.0, 470.0),
    P("p84", "84 mm flat-top · CH 32.1", 84.0, 32.1, 0.0, 330.0),
    P("p94", "94 mm flat-top · CH 37.0", 94.0, 37.0, 0.0, 430.0),
    P("p1016f", "101.6 mm flat-top (valve reliefs −5 cc) · CH 39.6", 101.6, 39.6, -5.0, 560.0),
    P("p1016p", "101.6 mm dome +8 cc · CH 39.6", 101.6, 39.6, 8.0, 580.0),
    P("p1016d", "101.6 mm dish −12 cc · CH 39.6", 101.6, 39.6, -12.0, 550.0),
    P("p1016s", "101.6 mm stroker dish −5 cc · CH 36.2", 101.6, 36.2, -5.0, 540.0),
    P("p108p", "107.95 mm dome +12 cc · CH 41.8", 107.95, 41.8, 12.0, 700.0),
    P("p108f", "107.95 mm flat-top (−8 cc) · CH 41.8", 107.95, 41.8, -8.0, 680.0),
]}

H = Head
HEADS = {h.key: h for h in [
    H("hs", "Single-cyl head · 52 cc", "S", 52.0, 4500),
    H("hi3", "I3 head · 40 cc", "I3", 40.0, 5500),
    H("hi4_48", "I4 street head · 48 cc", "I4", 48.0, 5200),
    H("hi4_42", "I4 sport head · 42 cc", "I4", 42.0, 6500),
    H("hf4", "Boxer heads · 50 cc", "F4", 50.0, 5800),
    H("hi6", "I6 head · 52 cc", "I6", 52.0, 5600),
    H("hv6", "V6 heads · 58 cc", "V6", 58.0, 5600),
    H("hsb_76", "Small-block heads, emissions · 76 cc", "SB", 76.0, 4400),
    H("hsb_64", "Small-block heads, iron street · 64 cc", "SB", 64.0, 5000),
    H("hsb_58", "Small-block heads, aluminum race · 58 cc", "SB", 58.0, 6300),
    H("hbb", "Big-block heads · 110 cc", "BB", 110.0, 5000),
]}

INDUCTION = {i.key: i for i in [
    Induction("na", "Naturally aspirated (100 kPa)", 100.0),
    Induction("roots", "Roots supercharger (+50 kPa)", 150.0),
    Induction("turbo", "Turbocharger (+80 kPa)", 180.0),
]}


@dataclass
class Build:
    block: str
    crank: str
    rod: str
    piston: str
    head: str
    induction: str = "na"
    rpm: float = 4000.0
    octane: int = 91


def check_fit(b: Build) -> tuple[list[dict], dict]:
    """Return the compatibility checks (each with pass/fail and a plain
    explanation) and the derived geometry."""
    blk, crk, rod, pis, hd = BLOCKS[b.block], CRANKS[b.crank], RODS[b.rod], PISTONS[b.piston], HEADS[b.head]
    checks = []

    def add(name, ok, detail):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))

    add("Piston fits the bore", abs(pis.bore - blk.bore) < 0.05,
        f"piston {pis.bore:g} mm vs bore {blk.bore:g} mm"
        + ("" if abs(pis.bore - blk.bore) < 0.05 else
           (" · piston too big, it won't go in" if pis.bore > blk.bore else " · piston too small, it would rattle and leak")))
    add("Crankshaft is made for this block", crk.family == blk.family,
        f"crank family {crk.family} vs block family {blk.family}")
    add("Stroke fits the crankcase", crk.stroke <= blk.max_stroke,
        f"stroke {crk.stroke:g} mm vs max {blk.max_stroke:g} mm"
        + ("" if crk.stroke <= blk.max_stroke else " · the crank throws would hit the block"))
    stack = crk.stroke / 2 + rod.length + pis.ch
    clear = blk.deck - stack
    if clear < 0:
        msg = f"piston sticks {-clear:.1f} mm above the deck · it would smash into the head"
    elif clear > 1.5:
        msg = f"piston stops {clear:.1f} mm below the deck · compression lost, try a longer rod or taller piston"
    else:
        msg = f"piston stops {clear:.1f} mm below the deck · good"
    add("Deck height stack-up (S/2 + rod + piston CH)", 0.0 <= clear <= 1.5,
        f"{crk.stroke / 2:.1f} + {rod.length:.1f} + {pis.ch:.1f} = {stack:.1f} mm vs deck {blk.deck:.1f} mm · {msg}")
    add("Cylinder head is made for this block", hd.family == blk.family,
        f"head family {hd.family} vs block family {blk.family}")

    area = math.pi / 4 * (blk.bore / 10) ** 2  # cm^2
    vd = area * crk.stroke / 10  # cc
    gasket = math.pi / 4 * ((blk.bore + 1.0) / 10) ** 2 * GASKET_MM / 10
    vc = hd.chamber + gasket + area * max(clear, 0.0) / 10 - pis.dome
    cr = (vd + vc) / vc if vc > 0 else float("nan")
    from .layouts import LAYOUTS

    n = LAYOUTS[crk.layout].n_cyl
    geo = dict(vd_cc=vd, vc_cc=vc, cr=cr, clearance_mm=clear, n_cyl=n, disp_L=vd * n / 1000,
               layout=crk.layout, bore=blk.bore, stroke=crk.stroke, rod=rod.length)
    return checks, geo


def volumetric_efficiency(head: Head, rpm: float) -> float:
    ve = head.ve_peak * (1.0 - 0.35 * (rpm / head.peak_rpm - 1.0) ** 2)
    return min(0.95, max(0.55, ve))


def build_inputs(b: Build, spark: float = 20.0, dtheta: float = 1.0):
    """EngineInputs for a build that fits (assumes check_fit passed)."""
    from .cycle import EngineInputs

    _, geo = check_fit(b)
    pis, hd, rod = PISTONS[b.piston], HEADS[b.head], RODS[b.rod]
    return EngineInputs(
        layout=geo["layout"], n_cyl=geo["n_cyl"], bore_mm=geo["bore"], stroke_mm=geo["stroke"],
        rod_to_stroke=rod.length / geo["stroke"], cr=geo["cr"], rpm=float(b.rpm),
        p_intake_kpa=INDUCTION[b.induction].map_kpa, octane=float(b.octane), spark_btdc=spark,
        piston_mass_g=pis.mass, rod_grade=rod.grade, vol_eff=volumetric_efficiency(hd, b.rpm), dtheta=dtheta,
    )


def ecu_tune(b: Build, dtheta: float = 1.0):
    """What an engine computer does: try spark timings and keep the one with the
    most torque that stays clear of knock (knock integral <= 0.9)."""
    from .analysis import performance
    from .cycle import simulate

    best = None
    for spark in range(0, 46, 3):
        inp = build_inputs(b, float(spark), dtheta)
        perf = performance(simulate(inp))
        ok = perf["knock_value"] <= 0.9
        key = (ok, perf["brake_torque_Nm"] if ok else -perf["knock_value"])
        if best is None or key > best[0]:
            best = (key, float(spark))
    return best[1]


# --------------------------------------------------------------------------- levels
@dataclass(frozen=True)
class Level:
    key: str
    name: str
    brief: str
    parts: dict  # category -> allowed part keys
    criteria: tuple  # missions.Criterion objects (on performance + build keys)
    rpm_range: tuple = (1500, 7000)
    octanes: tuple = (87, 91, 93)
    hint: str = ""
    teaches: str = ""


def _levels():
    from .missions import Criterion

    every = dict(block=list(BLOCKS), crank=list(CRANKS), rod=list(RODS), piston=list(PISTONS),
                 head=list(HEADS), induction=list(INDUCTION))
    return [
        Level(
            key="b1_single",
            name="B1 · The 500 cc Single",
            brief="Your customer wants a single-cylinder engine with 500 cm³ (± 5) in its one cylinder. You have "
                  "an 86 mm-stroke crank and three blocks with different bores. Only one block gives 500 cm³, and "
                  "only one piston and one rod fit that block. Find them.",
            parts=dict(block=["s80", "s86", "s92"], crank=["s86"], rod=["r130", "r134", "r139", "r143"],
                       piston=["p80", "p86s", "p86s_low", "p92"], head=["hs"], induction=["na"]),
            criteria=(Criterion("Displacement per cylinder", "displacement_cc", "between", (495.0, 505.0), "cm³",
                                "{:.0f}"),),
            rpm_range=(2000, 5000),
            hint="Displacement per cylinder = π/4 × bore² × stroke. With an 86 mm stroke, what bore gives "
                 "500 cm³? Then the piston must match that bore, and the rod must make the stack-up equal the "
                 "deck height.",
            teaches="Bore, stroke and displacement; why parts must match.",
        ),
        Level(
            key="b2_four",
            name="B2 · Compression by Parts",
            brief="Assemble a 2.0 L inline-4 (1.95-2.05 L) with a compression ratio between 9.6 and 10.2 for "
                  "regular fuel. There are two cranks, three pistons and two heads. Compression ratio now comes "
                  "from the parts you pick: the head's chamber volume and the piston's dish or dome.",
            parts=dict(block=["i4"], crank=["i4_86", "i4_94"], rod=["r130", "r134", "r139", "r143"],
                       piston=["p86s", "p86d", "p86p"], head=["hi4_48", "hi4_42"], induction=["na"]),
            criteria=(
                Criterion("Total displacement", "displacement_total_L", "between", (1.95, 2.05), "L", "{:.2f}"),
                Criterion("Compression ratio", "cr", "between", (9.6, 10.2), "", "{:.2f}"),
            ),
            hint="Clearance volume = head chamber + gasket + deck gap − piston dome. A smaller chamber or a domed "
                 "piston means less clearance volume and higher compression.",
            teaches="Clearance volume and compression ratio.",
        ),
        Level(
            key="b3_smallblock",
            name="B3 · Small-Block V8",
            brief="Hot-rod shop order: a naturally aspirated V8 that makes at least 260 kW (350 hp) at 5800 rpm or "
                  "below on 91 octane, no bigger than 6.0 L, smooth (vibration index ≤ 0.3), with no red warning "
                  "lights. Every part in the warehouse is available. Find the right block, crank, rods, pistons "
                  "and heads.",
            parts=every,
            criteria=(
                Criterion("Brake power", "brake_power_kW", ">=", 260.0, "kW"),
                Criterion("Engine speed", "rpm", "<=", 5800, "rpm", "{:.0f}"),
                Criterion("Cylinders", "n_cyl", "==", 8, fmt="{:.0f}"),
                Criterion("Total displacement", "displacement_total_L", "<=", 6.0, "L", "{:.2f}"),
                Criterion("Manifold pressure (naturally aspirated)", "p_intake_kpa", "<=", 101.0, "kPa", "{:.0f}"),
                Criterion("Vibration index", "vibration_index", "<=", 0.3, "", "{:.2f}"),
                Criterion("Fuel octane", "octane", "<=", 91, "", "{:.0f}"),
                Criterion("Knock", "knock", "is", False),
                Criterion("Red (danger) warning lights", "n_faults_danger", "==", 0, fmt="{:.0f}"),
            ),
            hint="Two V8 blocks: which one stays under 6.0 L? Two crank designs fit that block: one is smooth, one "
                 "buzzes. Then match pistons and rods to the deck height, and pick heads that breathe at the rpm "
                 "you choose.",
            teaches="Engine families, cross- vs flat-plane cranks, and breathing.",
        ),
        Level(
            key="b4_stroker",
            name="B4 · Stroker",
            brief="Same small-block, more cubes: at least 300 kW naturally aspirated at 6000 rpm or below, more than "
                  "6.0 L but no more than 6.5 L, on 93 octane, no knock, no red lights. The standard crank won't "
                  "get you there.",
            parts=every,
            criteria=(
                Criterion("Brake power", "brake_power_kW", ">=", 300.0, "kW"),
                Criterion("Engine speed", "rpm", "<=", 6000, "rpm", "{:.0f}"),
                Criterion("Total displacement", "displacement_total_L", "between", (6.0, 6.5), "L", "{:.2f}"),
                Criterion("Manifold pressure (naturally aspirated)", "p_intake_kpa", "<=", 101.0, "kPa", "{:.0f}"),
                Criterion("Knock", "knock", "is", False),
                Criterion("Red (danger) warning lights", "n_faults_danger", "==", 0, fmt="{:.0f}"),
            ),
            octanes=(87, 91, 93),
            hint="A longer-stroke crank moves the piston higher at TDC, so the standard pistons stick out of the "
                 "deck. Stroker kits use pistons with a shorter compression height.",
            teaches="How stroke, rod length and compression height trade against each other.",
        ),
        Level(
            key="b5_boxer",
            name="B5 · Rally Boxer",
            brief="Rally team: a flat-4 that makes at least 190 kW from 2.5 L or less on 93 octane with no knock and "
                  "the coolant at or below 108 °C. You'll need forced induction. Watch the compression ratio: "
                  "with boost, the engine computer has to pull spark timing to stop knock, and that costs power.",
            parts=every,
            criteria=(
                Criterion("Brake power", "brake_power_kW", ">=", 190.0, "kW"),
                Criterion("Layout", "layout", "==", "flat4"),
                Criterion("Total displacement", "displacement_total_L", "<=", 2.5, "L", "{:.2f}"),
                Criterion("Coolant temperature", "coolant_C", "<=", 108.0, "°C", "{:.0f}"),
                Criterion("Knock", "knock", "is", False),
                Criterion("Red (danger) warning lights", "n_faults_danger", "==", 0, fmt="{:.0f}"),
            ),
            rpm_range=(2000, 7000),
            hint="Boost packs more air into each cycle, which raises the end-gas temperature. A dished piston "
                 "lowers the compression ratio so the engine can take the boost without knocking.",
            teaches="Boost versus compression ratio and knock.",
        ),
        Level(
            key="b6_tow",
            name="B6 · Tow Monster",
            brief="Heavy-duty pickup: at least 650 N·m of torque at 3500 rpm or below, naturally aspirated, on 87 "
                  "octane, with the rods at or below 60 % of their strength.",
            parts=every,
            criteria=(
                Criterion("Brake torque", "brake_torque_Nm", ">=", 650.0, "N·m"),
                Criterion("Engine speed", "rpm", "<=", 3500, "rpm", "{:.0f}"),
                Criterion("Manifold pressure (naturally aspirated)", "p_intake_kpa", "<=", 101.0, "kPa", "{:.0f}"),
                Criterion("Fuel octane", "octane", "<=", 87, "", "{:.0f}"),
                Criterion("Rod load", "rod_load_pct", "<=", 60.0, "%", "{:.0f}"),
                Criterion("Knock", "knock", "is", False),
                Criterion("Red (danger) warning lights", "n_faults_danger", "==", 0, fmt="{:.0f}"),
            ),
            rpm_range=(1500, 5000),
            hint="Torque comes from displacement. Which block is biggest, and which piston keeps the compression "
                 "low enough for 87 octane?",
            teaches="Displacement and torque; matching compression to fuel.",
        ),
    ]


LEVELS = _levels()
LEVELS_BY_KEY = {lv.key: lv for lv in LEVELS}
