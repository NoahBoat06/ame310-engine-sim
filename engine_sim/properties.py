"""
Ideal-gas property model for the cylinder charge.

The working fluid is treated as air (air-standard assumption). Two options:

* Constant specific heats: cv = R / (gamma - 1), u = cv * T.
* Variable specific heats: cp(T) from the cubic curve fit for air in
  Cengel & Boles, Table A-2c (valid 273-1800 K). Above 1800 K the fit is held
  at its 1800 K value so it does not turn over (the cubic decreases past
  ~2000 K, which is unphysical).

All quantities are SI: J, kg, K.
"""

from __future__ import annotations

import math

R_UNIVERSAL = 8314.462  # J/(kmol K)
M_AIR = 28.97  # kg/kmol
R_AIR = R_UNIVERSAL / M_AIR  # 287.0 J/(kg K)

# cp = a + bT + cT^2 + dT^3   [kJ/(kmol K)], Cengel Table A-2c (air)
_A, _B, _C, _D = 28.11, 0.1967e-2, 0.4802e-5, -1.966e-9
_T_CLAMP = 1800.0  # K, upper limit of the curve fit


def _cp_molar_poly(T: float) -> float:
    return _A + _B * T + _C * T**2 + _D * T**3


def _h_molar_poly(T: float) -> float:
    """Integral of the cp polynomial from 0 to T [kJ/kmol]."""
    return _A * T + _B * T**2 / 2 + _C * T**3 / 3 + _D * T**4 / 4


_CP_AT_CLAMP = _cp_molar_poly(_T_CLAMP)
_H_AT_CLAMP = _h_molar_poly(_T_CLAMP)


class GasModel:
    """Ideal gas with constant or temperature-dependent specific heats."""

    def __init__(self, variable_cp: bool = True, gamma: float = 1.4, R: float = R_AIR):
        self.variable_cp = variable_cp
        self.gamma_const = gamma
        self.R = R
        self._cv_const = R / (gamma - 1.0)

    # ---- specific heats -------------------------------------------------
    def cp(self, T: float) -> float:
        """Constant-pressure specific heat [J/(kg K)]."""
        if not self.variable_cp:
            return self._cv_const + self.R
        Tc = min(T, _T_CLAMP)
        return _cp_molar_poly(Tc) * 1000.0 / M_AIR

    def cv(self, T: float) -> float:
        """Constant-volume specific heat [J/(kg K)]."""
        return self.cp(T) - self.R

    def gamma(self, T: float) -> float:
        return self.cp(T) / self.cv(T)

    # ---- internal energy -------------------------------------------------
    def h(self, T: float) -> float:
        """Specific enthalpy [J/kg], zero at 0 K."""
        if not self.variable_cp:
            return (self._cv_const + self.R) * T
        if T <= _T_CLAMP:
            hm = _h_molar_poly(T)
        else:
            hm = _H_AT_CLAMP + _CP_AT_CLAMP * (T - _T_CLAMP)
        return hm * 1000.0 / M_AIR

    def u(self, T: float) -> float:
        """Specific internal energy [J/kg], zero at 0 K (u = h - RT)."""
        return self.h(T) - self.R * T

    def T_from_u(self, u_target: float, T_guess: float = 1000.0) -> float:
        """Invert u(T) with Newton's method (du/dT = cv > 0, so it converges)."""
        if not self.variable_cp:
            return u_target / self._cv_const
        T = T_guess
        for _ in range(50):
            f = self.u(T) - u_target
            T_new = T - f / self.cv(T)
            if abs(T_new - T) < 1e-9:
                return T_new
            T = max(T_new, 1.0)
        return T

    def T_isentropic(self, T1: float, p_ratio: float) -> float:
        """Temperature after an isentropic pressure change p2/p1 = p_ratio.

        For variable cp this integrates ds = cp dT/T - R dp/p = 0 numerically.
        """
        if not self.variable_cp:
            g = self.gamma_const
            return T1 * p_ratio ** ((g - 1.0) / g)
        target = self.R * math.log(p_ratio)  # integral of cp/T dT must equal this
        n = 200
        lo, hi = 50.0, 6000.0
        for _ in range(60):  # bisection on T2
            mid = 0.5 * (lo + hi)
            s = self._int_cp_over_T(T1, mid, n)
            if s > target:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def _int_cp_over_T(self, Ta: float, Tb: float, n: int) -> float:
        # trapezoid rule in ln T
        la, lb = math.log(Ta), math.log(Tb)
        dl = (lb - la) / n
        total = 0.0
        for i in range(n + 1):
            T = math.exp(la + i * dl)
            w = 0.5 if i in (0, n) else 1.0
            total += w * self.cp(T)
        return total * dl
