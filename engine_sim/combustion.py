"""
Fuel energy release and knock prediction.

* Heat release follows a Wiebe function (Heywood, 1988):
      x_b(theta) = 1 - exp(-a ((theta - theta_s) / dtheta_b)^(m + 1))
  with a = 5, m = 2. It is normalised so the full fuel energy is released.
* The fuel chemical energy per cycle is
      Q_in = m_air / AFR_s * min(phi, 1) * LHV * eta_comb
  so a rich mixture (phi > 1) releases no extra energy: there is not enough
  oxygen to burn the extra fuel.
* Knock uses the Livengood-Wu integral with the Douaud-Eyzat ignition delay
  correlation for the unburned end gas:
      tau [ms] = 17.68 (ON/100)^3.402 p[atm]^-1.7 exp(3800 / T_u)
  Knock is predicted if  integral(dt / tau) >= 1  before the flame has
  consumed the charge.
"""

from __future__ import annotations

import math

import numpy as np

# Gasoline (iso-octane like) fuel data
LHV_GASOLINE = 44.0e6  # J/kg
AFR_STOICH = 14.7  # kg air / kg fuel

WIEBE_A = 5.0
WIEBE_M = 2.0
_WIEBE_NORM = 1.0 - math.exp(-WIEBE_A)

# Ratio of specific heats used to estimate the unburned end-gas temperature
GAMMA_UNBURNED = 1.30


def fuel_energy(m_air: float, phi: float, eta_comb: float) -> tuple[float, float]:
    """Return (fuel mass [kg], chemical energy released [J]) for one cycle."""
    m_fuel = m_air * phi / AFR_STOICH
    burnable = m_air / AFR_STOICH * min(phi, 1.0)
    return m_fuel, burnable * LHV_GASOLINE * eta_comb


def wiebe_fraction(theta, theta_start: float, duration: float, a: float = WIEBE_A, m: float = WIEBE_M):
    """Mass fraction burned x_b at crank angle theta (deg). Works on arrays.

    a sets how complete the burn is at the end of the duration (a = 5 -> 99.3 %),
    m sets the shape (small m = fast early burn, large m = slow start).
    """
    z = np.clip((np.asarray(theta, dtype=float) - theta_start) / duration, 0.0, 1.0)
    return (1.0 - np.exp(-a * z ** (m + 1.0))) / (1.0 - math.exp(-a))


def wiebe_rate(theta: float, theta_start: float, duration: float, a: float = WIEBE_A,
               m: float = WIEBE_M) -> float:
    """dx_b/dtheta [1/deg] at a single crank angle."""
    z = (theta - theta_start) / duration
    if z <= 0.0 or z >= 1.0:
        return 0.0
    return a * (m + 1.0) / duration * z**m * math.exp(-a * z ** (m + 1.0)) / (1.0 - math.exp(-a))


def wiebe_angle(fraction: float, a: float = WIEBE_A, m: float = WIEBE_M) -> float:
    """Normalised angle z = (theta - theta_s) / duration where x_b = fraction."""
    norm = 1.0 - math.exp(-a)
    return (-math.log(1.0 - fraction * norm) / a) ** (1.0 / (m + 1.0))


def ignition_delay_ms(p_pa: float, T_u: float, octane: float) -> float:
    """Douaud-Eyzat auto-ignition delay of the end gas [ms]."""
    p_atm = max(p_pa / 101325.0, 1e-3)
    return 17.68 * (octane / 100.0) ** 3.402 * p_atm ** (-1.7) * math.exp(3800.0 / T_u)


def knock_integral(theta, p, T_ivc, p_ivc, rpm, octane, theta_end):
    """Livengood-Wu knock integral along the pressure trace.

    theta: crank angles [deg] (closed part of the cycle, ascending)
    p: cylinder pressure [Pa] at those angles
    Returns (integral value at end of combustion, crank angle where it reached
    1 or None, unburned temperature array).
    """
    theta = np.asarray(theta)
    p = np.asarray(p)
    T_u = T_ivc * (p / p_ivc) ** ((GAMMA_UNBURNED - 1.0) / GAMMA_UNBURNED)
    dt_ms_per_deg = 1000.0 / (6.0 * rpm)
    total = 0.0
    onset = None
    for i in range(1, len(theta)):
        if theta[i] > theta_end:
            break
        tau_a = ignition_delay_ms(p[i - 1], T_u[i - 1], octane)
        tau_b = ignition_delay_ms(p[i], T_u[i], octane)
        dtheta = theta[i] - theta[i - 1]
        total += 0.5 * (1.0 / tau_a + 1.0 / tau_b) * dtheta * dt_ms_per_deg
        if onset is None and total >= 1.0:
            onset = float(theta[i])
    return total, onset, T_u
