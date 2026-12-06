"""
Slider-crank geometry and piston kinematics.

Crank angle theta is in degrees, with theta = 0 at top dead center (TDC) of the
firing stroke. Piston displacement x is measured downward from TDC.

    s(theta) = a cos(theta) + sqrt(l^2 - a^2 sin^2(theta))   (pin to crank axis)
    x(theta) = l + a - s(theta)
    V(theta) = Vc + A_p x(theta)

where a = stroke/2 is the crank radius and l is the connecting-rod length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EngineGeometry:
    bore: float  # m
    stroke: float  # m
    rod: float  # m (connecting rod, center to center)
    cr: float  # compression ratio Vmax / Vmin
    n_cyl: int = 1

    # ---- derived sizes -----------------------------------------------------
    @property
    def crank_radius(self) -> float:
        return self.stroke / 2.0

    @property
    def piston_area(self) -> float:
        return math.pi * self.bore**2 / 4.0

    @property
    def Vd(self) -> float:
        """Swept (displacement) volume of one cylinder [m^3]."""
        return self.piston_area * self.stroke

    @property
    def Vd_total(self) -> float:
        return self.Vd * self.n_cyl

    @property
    def Vc(self) -> float:
        """Clearance volume [m^3] from r = (Vd + Vc) / Vc."""
        return self.Vd / (self.cr - 1.0)

    @property
    def Vmax(self) -> float:
        return self.Vd + self.Vc

    @property
    def clearance_height(self) -> float:
        return self.Vc / self.piston_area

    @property
    def rod_ratio(self) -> float:
        """l / a. Must be > 1 for the mechanism to work; real engines 3-4."""
        return self.rod / self.crank_radius

    def mean_piston_speed(self, rpm: float) -> float:
        """Average piston speed 2 S N [m/s]."""
        return 2.0 * self.stroke * rpm / 60.0

    # ---- kinematics (accept scalars or numpy arrays, theta in degrees) -------
    def piston_x(self, theta_deg):
        th = np.radians(theta_deg)
        a, l = self.crank_radius, self.rod
        s = a * np.cos(th) + np.sqrt(l**2 - (a * np.sin(th)) ** 2)
        return l + a - s

    def dx_dtheta(self, theta_deg):
        """dx/dtheta per radian [m/rad]."""
        th = np.radians(theta_deg)
        a, l = self.crank_radius, self.rod
        root = np.sqrt(l**2 - (a * np.sin(th)) ** 2)
        return a * np.sin(th) + a**2 * np.sin(th) * np.cos(th) / root

    def d2x_dtheta2(self, theta_deg):
        """d^2x/dtheta^2 per radian^2 [m/rad^2]."""
        th = np.radians(theta_deg)
        a, l = self.crank_radius, self.rod
        sin, cos = np.sin(th), np.cos(th)
        root = np.sqrt(l**2 - (a * sin) ** 2)
        return (
            a * cos
            + a**2 * (cos**2 - sin**2) / root
            + a**4 * sin**2 * cos**2 / root**3
        )

    def volume(self, theta_deg):
        return self.Vc + self.piston_area * self.piston_x(theta_deg)

    def dV_dtheta_deg(self, theta_deg):
        """dV/dtheta per degree [m^3/deg]."""
        return self.piston_area * self.dx_dtheta(theta_deg) * math.pi / 180.0

    def wall_area(self, theta_deg):
        """Heat-transfer area: flat head + flat piston crown + exposed liner."""
        x = self.piston_x(theta_deg)
        return 2.0 * self.piston_area + math.pi * self.bore * (x + self.clearance_height)


# Firing-order phase offsets now come from the engine layout (layouts.py).


# ---------------------------------------------------------------------------
# Alternative piston mechanisms (Lab 3). Same interface as EngineGeometry, so
# the cycle solver can run any of them unchanged: simulate(inp, geom=...).
# ---------------------------------------------------------------------------
def rod_angle_deg(geom: EngineGeometry, theta_deg):
    """Connecting-rod angle from the cylinder axis, beta = asin(a sin(theta) / l)."""
    return np.degrees(np.arcsin(geom.crank_radius * np.sin(np.radians(theta_deg)) / geom.rod))


@dataclass(frozen=True)
class ScotchYokeGeometry(EngineGeometry):
    """Scotch yoke: the crank pin slides in a slot in the piston's yoke, so the
    piston moves in pure simple harmonic motion and there is no rod angularity:

        x(theta) = a (1 - cos theta)

    No side thrust on the piston and no second-order shaking force, but the
    crank-pin slider rubs in the yoke slot under the full gas load."""

    @property
    def rod_ratio(self) -> float:
        return float("inf")

    def piston_x(self, theta_deg):
        return self.crank_radius * (1.0 - np.cos(np.radians(theta_deg)))

    def dx_dtheta(self, theta_deg):
        return self.crank_radius * np.sin(np.radians(theta_deg))

    def d2x_dtheta2(self, theta_deg):
        return self.crank_radius * np.cos(np.radians(theta_deg))


@dataclass(frozen=True)
class OpposedPistonGeometry(EngineGeometry):
    """Two pistons share one cylinder and meet in the middle; there is no
    cylinder head. Each piston has its own slider-crank (stroke = `stroke`) and
    the two crankshafts are geared together. The exhaust-side crank leads the
    intake-side crank by `lead_deg` (for port timing); the angles are split
    symmetrically so minimum volume stays at theta = 0:

        x_tot(theta) = x(theta + delta) + x(theta - delta) - 2 x(delta),  delta = lead / 2
        V(theta)     = Vc + A_p x_tot(theta)
        Vd           = A_p x_tot(180 deg)   (almost 2 A_p S)

    Wall area = two piston crowns + exposed liner (no head)."""

    lead_deg: float = 12.0

    def _x1(self, theta_deg):
        return EngineGeometry.piston_x(self, theta_deg)

    def _dx1(self, theta_deg):
        return EngineGeometry.dx_dtheta(self, theta_deg)

    def _d2x1(self, theta_deg):
        return EngineGeometry.d2x_dtheta2(self, theta_deg)

    @property
    def _delta(self) -> float:
        return self.lead_deg / 2.0

    def piston_x(self, theta_deg):
        d = self._delta
        return self._x1(np.asarray(theta_deg) + d) + self._x1(np.asarray(theta_deg) - d) - 2.0 * self._x1(d)

    def dx_dtheta(self, theta_deg):
        d = self._delta
        return self._dx1(np.asarray(theta_deg) + d) + self._dx1(np.asarray(theta_deg) - d)

    def d2x_dtheta2(self, theta_deg):
        d = self._delta
        return self._d2x1(np.asarray(theta_deg) + d) + self._d2x1(np.asarray(theta_deg) - d)

    @property
    def Vd(self) -> float:
        return self.piston_area * float(self.piston_x(180.0))

    @property
    def clearance_height(self) -> float:
        return self.Vc / self.piston_area


def make_geometry(kind: str, inp) -> EngineGeometry:
    """Build the mechanism `kind` ('slider', 'yoke', 'opposed') from EngineInputs."""
    base = inp.geometry()
    if kind == "yoke":
        return ScotchYokeGeometry(base.bore, base.stroke, base.rod, base.cr, base.n_cyl)
    if kind == "opposed":
        return OpposedPistonGeometry(base.bore, base.stroke, base.rod, base.cr, base.n_cyl)
    return base
