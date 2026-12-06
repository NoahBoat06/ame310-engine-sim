"""
Engine layouts (cylinder arrangements): inline, V and flat (boxer).

A layout is defined only by its geometry, the way a real engine is drawn up:
  * bank angle  beta_k  of each cylinder axis, measured from vertical [deg]
  * crank-pin angle psi_k of the throw each connecting rod sits on   [deg]
  * position z_k of the cylinder along the crankshaft (in bore spacings)
  * number of main bearings (sets part of the friction)

Everything else is derived from that geometry:

Firing offsets. With the crank turning by theta, the crank arm of cylinder k
points at theta + psi_k, so the piston reaches top dead center when that
angle equals the cylinder axis angle beta_k:
        t_k = (beta_k - psi_k) - (beta_1 - psi_1)      (mod 360 deg)
A four-stroke cylinder fires on every second TDC, and the camshaft decides
which revolution, so each cylinder fires at t_k or t_k + 360. We pick the
choice that spaces the power strokes most evenly over 720 deg. That reproduces
the textbook results: a 90 deg V-twin fires 270/450, a cross-plane V8 every
90 deg, and a 60 deg V6 with split pins every 120 deg.

Shaking forces. The reciprocating mass m of each piston is accelerated along
its own cylinder axis (second-order slider-crank expansion, lambda = a / l):
        F_k = m a omega^2 [cos(alpha_k) + lambda cos(2 alpha_k)]
where alpha_k is the crank angle measured from that cylinder's TDC. The
vector sum over all cylinders is the force the engine mounts feel, and the
sum of z_k x F_k is the rocking couple. Crank counterweights cancel the part
that rotates with the crank (see _balance), and we report what is left
relative to a counterweighted single cylinder, so a perfectly balanced engine
scores 0 and a single cylinder scores 1.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Layout:
    key: str
    name: str
    family: str  # "single", "inline", "V", "flat"
    bank: tuple  # cylinder axis angle per cylinder [deg from vertical]
    pin: tuple  # crank-pin angle per cylinder [deg]
    z: tuple  # position along the crankshaft [bore spacings]
    mains: int  # number of main bearings
    blurb: str = ""

    @property
    def n_cyl(self) -> int:
        return len(self.bank)

    @property
    def bank_angle(self) -> float:
        """Angle between the two banks (0 for inline / single)."""
        return float(max(self.bank) - min(self.bank))

    # ---- derived quantities -------------------------------------------------
    @property
    def tdc_rel(self) -> list[float]:
        b0, p0 = self.bank[0], self.pin[0]
        return [((b - p) - (b0 - p0)) % 360.0 for b, p in zip(self.bank, self.pin)]

    @property
    def offsets(self) -> list[float]:
        return list(_firing_offsets(tuple(self.tdc_rel)))

    @property
    def firing_order(self) -> str:
        order = sorted(range(self.n_cyl), key=lambda k: self.offsets[k])
        return "-".join(str(k + 1) for k in order)

    @property
    def firing_intervals(self) -> list[float]:
        o = sorted(self.offsets)
        return [((o[(i + 1) % len(o)] - o[i]) % 720.0) or 720.0 for i in range(len(o))]

    @property
    def even_fire(self) -> bool:
        iv = self.firing_intervals
        return max(iv) - min(iv) < 1.0

    @property
    def friction_factor(self) -> float:
        """Main-bearing friction is about a quarter of total FMEP in a production
        engine. Heywood's correlation is fitted to inline engines with n + 1
        main bearings, so a layout with fewer mains (V and flat engines share a
        shorter crankshaft) loses that share in proportion."""
        inline_mains = self.n_cyl + 1
        return 1.0 - 0.25 * (1.0 - self.mains / inline_mains)

    @property
    def length_spacings(self) -> float:
        """Crankshaft length in bore spacings (for package size)."""
        return max(self.z) - min(self.z) + 1.0

    def balance(self, lam: float = 0.29) -> dict:
        return dict(_balance(self.key, round(lam, 3)))


@lru_cache(maxsize=None)
def _firing_offsets(tdc: tuple) -> tuple:
    """Choose t_k or t_k + 360 for every cylinder (cylinder 1 fixed at 0) so the
    power strokes are as evenly spaced as possible over 720 degrees."""
    n = len(tdc)
    if n == 1:
        return (0.0,)
    ideal = 720.0 / n
    best, best_cost = None, float("inf")
    for choice in itertools.product((0.0, 360.0), repeat=n - 1):
        offs = [0.0] + [t + c for t, c in zip(tdc[1:], choice)]
        s = sorted(o % 720.0 for o in offs)
        gaps = [s[i + 1] - s[i] for i in range(n - 1)] + [720.0 - s[-1] + s[0]]
        cost = sum((g - ideal) ** 2 for g in gaps)
        if cost < best_cost - 1e-9:
            best, best_cost = offs, cost
    return tuple(o % 720.0 for o in best)


@lru_cache(maxsize=None)
def _balance(key: str, lam: float) -> tuple:
    """Shaking left over after the crank counterweights do their job.

    Write the force of cylinder k as a vector in the plane of the crank (complex
    number, angles clockwise from vertical): F_k = cos(theta - t_k) e^(i beta_k).
    Since cos x = (e^(ix) + e^(-ix)) / 2 this splits into a part that turns
    with the crank, (1/2) e^(i(beta_k - t_k)) e^(i theta), and a part that turns
    backwards, (1/2) e^(i(beta_k + t_k)) e^(-i theta). Counterweights on the
    crank turn with it, so they can cancel the forward part (force and couple)
    but never the backward part, and nothing on the crank can touch the
    second-order forces, which run at twice crank speed.
    """
    L = LAYOUTS[key]
    t = np.radians(np.array(L.tdc_rel))
    b = np.radians(np.array(L.bank))
    z = np.array(L.z, dtype=float)
    z = z - z.mean()
    back = 0.5 * np.exp(1j * (b + t))
    res = dict(primary_force=float(abs(back.sum())), primary_moment=float(abs((z * back).sum())))
    th = np.radians(np.arange(0.0, 180.0, 0.5))[:, None]
    f2 = np.cos(2.0 * (th - t[None, :])) * np.exp(1j * b)[None, :]
    res["secondary_force"] = float(np.max(np.abs(f2.sum(axis=1))))
    res["secondary_moment"] = float(np.max(np.abs((f2 * z[None, :]).sum(axis=1))))
    # one number relative to a counterweighted single cylinder (0.5 + lambda);
    # couples act over one bore spacing and count half
    single = 0.5 + lam
    peak = (res["primary_force"] + lam * res["secondary_force"]
            + 0.5 * (res["primary_moment"] + lam * res["secondary_moment"]))
    res["vibration_index"] = peak / single
    return tuple(sorted(res.items()))


def _v(n_pairs, half_angle, pins, spacing=1.0, stagger=0.35):
    """V engine with pairs of cylinders sharing a crank pin (one per bank)."""
    bank, pin, z = [], [], []
    for i, p in enumerate(pins):
        bank += [half_angle, -half_angle]
        pin += [p, p]
        z += [i * spacing, i * spacing + stagger]
    return tuple(bank), tuple(pin), tuple(z)


def _inline(pins):
    n = len(pins)
    return (0.0,) * n, tuple(float(p) for p in pins), tuple(float(i) for i in range(n))


def _flat(pins):
    """Boxer: opposed cylinders on their own throws, 180 deg apart."""
    bank, z = [], []
    for i in range(len(pins)):
        bank.append(-90.0 if i % 2 == 0 else 90.0)
        z.append(i // 2 * 1.0 + (i % 2) * 0.5)
    return tuple(bank), tuple(float(p) for p in pins), tuple(z)


_DEFS = [
    ("single", "Single cylinder", "single", _inline([0]), 2,
     "One big cylinder. Simple and cheap, but it shakes and its torque comes in one pulse every two turns."),
    ("i2", "Parallel twin (360°)", "inline", _inline([0, 0]), 3,
     "Two cylinders side by side moving together. Even firing, but it shakes like a big single."),
    ("v2", "V-twin (90°)", "V", ((45.0, -45.0), (0.0, 0.0), (0.0, 0.35)), 2,
     "Two cylinders in a 90° V on one shared crank pin. Uneven 270/450° firing gives the classic lumpy sound."),
    ("flat2", "Flat twin (boxer)", "flat", _flat([0, 180]), 3,
     "Two opposed cylinders that move apart and together, so their shaking cancels."),
    ("i3", "Inline-3", "inline", _inline([0, 240, 120]), 4,
     "Three in a row with throws 120° apart. Smooth forces, but it rocks end to end."),
    ("i4", "Inline-4", "inline", _inline([0, 180, 180, 0]), 5,
     "The most common car engine. Compact, but the second-order forces of all four pistons add up (buzz at high rpm)."),
    ("flat4", "Flat-4 (boxer)", "flat", _flat([0, 180, 180, 0]), 3,
     "Two opposed pairs. Low centre of gravity and very smooth; the engine is wide instead of long."),
    ("i5", "Inline-5", "inline", _inline([0, 144, 288, 72, 216]), 6,
     "Five in a row, firing every 144°. Overlapping power strokes, with a small rocking couple."),
    ("i6", "Inline-6", "inline", _inline([0, 240, 120, 120, 240, 0]), 7,
     "Two mirror-image inline-3s. Perfectly balanced in forces and couples, but long."),
    ("v6", "V6 (60°, split pins)", "V", ((-30.0, 30.0, -30.0, 30.0, -30.0, 30.0),
                                         (-30.0, -90.0, 90.0, 30.0, -150.0, 150.0),
                                         (0.0, 0.35, 1.0, 1.35, 2.0, 2.35)), 4,
     "Six cylinders in a short block, two banks of three. Even firing every 120°."),
    ("flat6", "Flat-6 (boxer)", "flat", _flat([0, 180, 120, 300, 240, 60]), 4,
     "Three opposed pairs. Fully balanced, low and wide."),
    ("v8x", "V8 cross-plane (90°)", "V", _v(4, 45.0, [0, 90, 270, 180]), 5,
     "The classic American V8: four throws at 90°, firing every 90°. Smooth with a counterweighted crank and the signature burble."),
    ("v8f", "V8 flat-plane (90°)", "V", _v(4, 45.0, [0, 180, 180, 0]), 5,
     "Racing V8: two inline-4s on one crank. Lighter crank and revs quickly, but it inherits the inline-4 second-order shake."),
    ("v10", "V10 (72°)", "V", _v(5, 36.0, [0, 144, 288, 72, 216]), 6,
     "Two inline-5s in a 72° V, firing every 72°."),
    ("v12", "V12 (60°)", "V", _v(6, 30.0, [0, 240, 120, 120, 240, 0]), 7,
     "Two inline-6s. Perfect balance and a power stroke every 60°."),
]

LAYOUTS: dict[str, Layout] = {}
for key, name, fam, (bank, pin, z), mains, blurb in _DEFS:
    LAYOUTS[key] = Layout(key, name, fam, tuple(float(b) for b in bank), tuple(float(p) for p in pin),
                          tuple(float(v) for v in z), mains, blurb)

# default layout for a given cylinder count (for older setups that only set n_cyl)
DEFAULT_FOR_N = {1: "single", 2: "i2", 3: "i3", 4: "i4", 5: "i5", 6: "i6", 8: "v8x", 10: "v10", 12: "v12"}


def layout_for(key: str | None, n_cyl: int = 1) -> Layout:
    if key in LAYOUTS:
        return LAYOUTS[key]
    return LAYOUTS[DEFAULT_FOR_N.get(int(n_cyl), "single")]


def shaking(layout: Layout, piston_mass_kg: float, crank_radius_m: float, rod_m: float,
            rpm: float, bore_spacing_m: float) -> dict:
    """Dimensional shaking force [N] and couple [N m] at the given speed."""
    lam = crank_radius_m / rod_m
    bal = layout.balance(lam)
    amp = piston_mass_kg * crank_radius_m * (2 * math.pi * rpm / 60.0) ** 2
    return dict(
        shake_force_N=amp * (bal["primary_force"] + lam * bal["secondary_force"]),
        shake_moment_Nm=amp * bore_spacing_m * (bal["primary_moment"] + lam * bal["secondary_moment"]),
        **bal,
    )
