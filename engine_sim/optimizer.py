"""
Operating-point finder under engineering constraints.

The engine designer fixes the limits

    T_max <= T_limit          (peak cylinder gas temperature)
    p_max <= p_limit          (peak cylinder pressure, structural limit)
    P_brake >= P_target       (required power output)
    no knock (optional)

and varies two design variables:

    r      compression ratio
    q_in   heat input per unit mass of charge [kJ/kg], set by the fuelling
           (equivalence ratio phi <= 1 at the chosen manifold pressure):
               q_in = eta_comb * phi * LHV / (AFR_s + phi)

Every (r, q_in) grid point is a full first-law cycle simulation. A point is
*feasible* when it meets all limits. Among the feasible points the finder
recommends the one with the highest brake thermal efficiency (least fuel for
the power), which in practice sits on the edge of the feasible region.

For comparison, the closed-form air-standard Otto cycle gives the same limits
analytically (constant cv, instantaneous heat addition):

    T2 = T1 r^(k-1)         T3 = T2 + q_in / cv
    p3 = p1 r^k T3 / T2     eta = 1 - r^(1-k)
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .analysis import performance
from .combustion import AFR_STOICH, LHV_GASOLINE
from .cycle import EngineInputs, simulate


def q_in_from_phi(phi: float, eta_comb: float) -> float:
    """Heat released per kg of trapped charge (air + fuel) [kJ/kg]."""
    return eta_comb * min(phi, 1.0) * LHV_GASOLINE / (AFR_STOICH + phi) / 1000.0


def phi_from_q_in(q_kj: float, eta_comb: float) -> float:
    """Inverse of q_in_from_phi for phi <= 1."""
    # q (AFR + phi) = eta LHV phi  ->  phi = q AFR / (eta LHV - q)
    q = q_kj * 1000.0
    return q * AFR_STOICH / (eta_comb * LHV_GASOLINE - q)


def feasible_map(inp: EngineInputs, cr_values, q_values, T_limit: float, p_limit_bar: float,
                 P_target_kW: float, check_knock: bool = True) -> dict:
    """Simulate the (r, q_in) grid and test each point against the limits."""
    nr, nq = len(cr_values), len(q_values)
    keys = ("T_max_K", "p_max_bar", "brake_power_kW", "eta_brake", "knock_value", "bsfc_g_kWh", "phi")
    data = {k: np.full((nq, nr), np.nan) for k in keys}
    feas = np.zeros((nq, nr), dtype=bool)
    why = np.empty((nq, nr), dtype=object)
    for i, q in enumerate(q_values):
        phi = phi_from_q_in(q, inp.eta_comb)
        for j, r in enumerate(cr_values):
            perf = performance(simulate(replace(inp, cr=float(r), phi=float(phi), dtheta=1.0)))
            for k in keys:
                data[k][i, j] = perf[k]
            reasons = []
            if perf["T_max_K"] > T_limit:
                reasons.append("T")
            if perf["p_max_bar"] > p_limit_bar:
                reasons.append("p")
            if perf["brake_power_kW"] < P_target_kW:
                reasons.append("P")
            if check_knock and perf["knock"]:
                reasons.append("knock")
            feas[i, j] = not reasons
            why[i, j] = ",".join(reasons) if reasons else "ok"
    best = None
    if feas.any():
        eta = np.where(feas, data["eta_brake"], -np.inf)
        i, j = np.unravel_index(int(np.argmax(eta)), eta.shape)
        best = dict(cr=float(cr_values[j]), q_in=float(q_values[i]), phi=float(data["phi"][i, j]),
                    T_max=float(data["T_max_K"][i, j]), p_max=float(data["p_max_bar"][i, j]),
                    P=float(data["brake_power_kW"][i, j]), eta_b=float(data["eta_brake"][i, j]),
                    bsfc=float(data["bsfc_g_kWh"][i, j]), knock=float(data["knock_value"][i, j]))
    return dict(cr=np.asarray(cr_values, float), q=np.asarray(q_values, float), feasible=feas, why=why,
                best=best, **data)


def air_standard_limits(cr_values, q_values, T1: float, p1_kpa: float, k: float = 1.4) -> dict:
    """Closed-form air-standard T3, p3 and efficiency on the same grid."""
    cv = 0.287 / (k - 1.0)  # kJ/kg K
    R, Q = np.meshgrid(np.asarray(cr_values, float), np.asarray(q_values, float))
    T2 = T1 * R ** (k - 1.0)
    T3 = T2 + Q / cv
    p3 = p1_kpa * R**k * T3 / T2 / 100.0  # bar
    eta = 1.0 - R ** (1.0 - k)
    return dict(T3=T3, p3=p3, eta=eta)
