"""
Lab 2: advanced combustion: flame propagation, pre-chamber ignition and
combustion stability.

Laminar flame speed (Metghalchi & Keck 1982, iso-octane / gasoline):
    S_L = S_L0 (T_u / 298)^alpha (p / 1 atm)^beta (1 - 2.1 Y_res)
    S_L0 = B_m + B_phi (phi - phi_m)^2,   B_m = 26.32 cm/s, B_phi = -84.72 cm/s, phi_m = 1.13
    alpha = 2.18 - 0.8 (phi - 1),        beta = -0.16 + 0.22 (phi - 1)

Turbulent flame speed (in-cylinder turbulence scales with mean piston speed):
    u' = c_t Sp,   S_T = S_L [1 + C (u'/S_L)^0.7]

The flame front moves faster than S_T because the hot burned gas behind it
expands and pushes the front outward:
    u_front = S_T (rho_u / rho_b) = S_T (T_b / T_u)

Burn duration
    flame development (0-10 %):   theta_d = 6 N r_k / (S_L (T_b/T_u)) + delay
    rapid burn (10-90 %):         theta_b = 6 N d_flame / u_front
    Wiebe total duration          dtheta = (theta_d + theta_b) / z_90
where d_flame is the distance the flame must travel: from a single central
spark plug, about the bore radius (plus a wall offset); from a pre-chamber,
several hot turbulent jets start the flame at many points at once, so each
front only travels a fraction of that, the jets add turbulence, and the
development phase is much shorter.

Combustion stability (cycle-to-cycle variation)
    The early flame kernel is at the mercy of local turbulence and mixture, so the
    development angle varies from cycle to cycle. Its coefficient of variation
    grows as the laminar flame speed falls (lean mixtures):
        sigma_d / theta_d = cv0 (S_L,ref / S_L)
    Many cycles are simulated with random development and burn angles; the
    coefficient of variation of IMEP, COV_IMEP = sigma / mean, measures
    stability. Drivers notice roughness above about 5 %, and ~10 % is a common
    lean-limit definition.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .analysis import performance
from .combustion import wiebe_angle
from .cycle import EngineInputs, simulate

KERNEL_MM = 6.0  # flame kernel radius that has to form before rapid burn
C_TURB = 2.0  # turbulent flame speed constant
CT_SPARK = 0.5  # u' / Sp for an ordinary chamber
CV0 = 0.25  # cycle-to-cycle CoV of the development angle at stoichiometric
CAL = 1.0  # set in calibrate() so the default engine gives the app's default burn duration

IGNITION = {
    "Spark plug (central)": dict(dist=0.55, turb=1.0, dev=1.0, cv=1.0, jets=0),
    "Passive pre-chamber (6 jets)": dict(dist=0.26, turb=1.35, dev=0.45, cv=0.55, jets=6),
    "Active pre-chamber (fuelled, 8 jets)": dict(dist=0.22, turb=1.5, dev=0.35, cv=0.35, jets=8),
}


def laminar_flame_speed(phi: float, T_u: float, p_pa: float, y_res: float = 0.05) -> float:
    """Metghalchi-Keck laminar burning velocity [m/s]."""
    sl0 = max(26.32 - 84.72 * (phi - 1.13) ** 2, 2.0)  # cm/s
    alpha = 2.18 - 0.8 * (phi - 1.0)
    beta = -0.16 + 0.22 * (phi - 1.0)
    return sl0 / 100.0 * (T_u / 298.0) ** alpha * (p_pa / 101325.0) ** beta * (1.0 - 2.1 * y_res)


def flame_state(inp: EngineInputs, mode: str) -> dict:
    """Flame speeds at the spark and the predicted burn angles for an ignition mode."""
    ig = IGNITION[mode]
    g = inp.geometry()
    # unburned state near TDC (polytropic compression from IVC)
    T1 = inp.T_intake_C + 273.15
    p1 = inp.p_intake_kpa * 1000.0 * inp.vol_eff
    n = 1.32
    T_u = T1 * inp.cr ** (n - 1.0)
    p_u = p1 * inp.cr**n
    S_L = laminar_flame_speed(inp.phi, T_u, p_u)
    Sp = g.mean_piston_speed(inp.rpm)
    u_t = CT_SPARK * ig["turb"] * Sp
    S_T = S_L * (1.0 + C_TURB * (u_t / S_L) ** 0.7)
    T_b = T_u + 2000.0 * min(inp.phi, 1.0) * (0.9 if inp.phi <= 1 else 1.0 - 0.6 * (inp.phi - 1.0))
    expansion = T_b / T_u
    u_front = S_T * expansion
    deg_per_s = 6.0 * inp.rpm
    theta_d = CAL * ig["dev"] * (deg_per_s * KERNEL_MM / 1000.0 / (S_L * expansion) + 4.0)
    d_flame = ig["dist"] * g.bore
    theta_b = CAL * deg_per_s * d_flame / u_front
    z90 = wiebe_angle(0.9, inp.wiebe_a, inp.wiebe_m)
    duration = (theta_d + theta_b) / z90
    return dict(mode=mode, S_L=S_L, S_T=S_T, u_prime=u_t, u_front=u_front, T_u=T_u, p_u_bar=p_u / 1e5,
                expansion=expansion, theta_d=theta_d, theta_b=theta_b, burn_deg=float(np.clip(duration, 15.0, 160.0)),
                d_flame_mm=d_flame * 1000.0, jets=ig["jets"], cv=ig["cv"])


def calibrate(ref: EngineInputs | None = None, target_deg: float = 60.0) -> float:
    """Set CAL so the default engine with a spark plug burns in `target_deg`."""
    global CAL
    CAL = 1.0
    s = flame_state(ref or EngineInputs(), "Spark plug (central)")
    raw = s["theta_d"] + s["theta_b"]
    z90 = wiebe_angle(0.9)
    CAL = target_deg * z90 / raw
    return CAL


calibrate()


def mbt_spark_for(inp: EngineInputs, burn_deg: float) -> float:
    z50 = wiebe_angle(0.5, inp.wiebe_a, inp.wiebe_m)
    return max(0.0, z50 * burn_deg - 8.0)


def run_mode(inp: EngineInputs, mode: str, mbt: bool = True) -> dict:
    fs = flame_state(inp, mode)
    case = replace(inp, burn_deg=fs["burn_deg"], ideal_combustion=False, dtheta=1.0)
    if mbt:
        case = replace(case, spark_btdc=mbt_spark_for(case, fs["burn_deg"]))
    res = simulate(case)
    return dict(flame=fs, res=res, perf=performance(res), inputs=case)


def cycle_variation(inp: EngineInputs, mode: str, n_cycles: int = 30, seed: int = 3) -> dict:
    """Simulate n_cycles with random flame development and burn speed."""
    rng = np.random.default_rng(seed)
    fs = flame_state(inp, mode)
    s_ref = laminar_flame_speed(1.0, fs["T_u"], fs["p_u_bar"] * 1e5)
    cv_d = CV0 * fs["cv"] * s_ref / max(fs["S_L"], 1e-3)
    spark = mbt_spark_for(inp, fs["burn_deg"])
    z90 = wiebe_angle(0.9, inp.wiebe_a, inp.wiebe_m)
    imeps, traces, pmax = [], [], []
    for _ in range(n_cycles):
        d = fs["theta_d"] * max(0.2, 1.0 + cv_d * rng.standard_normal())
        b = fs["theta_b"] * max(0.3, 1.0 + 0.5 * cv_d * rng.standard_normal())
        # the flame-development time delays the start of the Wiebe burn relative to the
        # mean cycle; only the extra delay shifts the start, the rest stays in the duration
        shift = d - fs["theta_d"]
        dur = float(np.clip((fs["theta_d"] + b) / z90, 10.0, 200.0))
        case = replace(inp, burn_deg=dur, spark_btdc=spark - shift, ideal_combustion=False, dtheta=1.0)
        res = simulate(case)
        p = performance(res)
        imeps.append(p["imep_bar"])
        pmax.append(p["p_max_bar"])
        sl = res.closed_slice
        traces.append((res.theta[sl], res.p[sl] / 1e5))
    a = np.array(imeps)
    cov = float(a.std(ddof=1) / a.mean() * 100.0) if a.mean() > 0 else float("nan")
    return dict(imep=a, pmax=np.array(pmax), cov=cov, traces=traces, cv_d=cv_d, flame=fs)


def lean_limit_sweep(inp: EngineInputs, phis, n_cycles: int = 14) -> list[dict]:
    """COV of IMEP and efficiency vs equivalence ratio for every ignition mode."""
    out = []
    for mode in IGNITION:
        for f in phis:
            case = replace(inp, phi=float(f))
            cv = cycle_variation(case, mode, n_cycles=n_cycles)
            out.append(dict(mode=mode, phi=float(f), cov=cv["cov"], imep=float(cv["imep"].mean()),
                            burn=cv["flame"]["burn_deg"], S_L=cv["flame"]["S_L"]))
    return out


def flame_radius_tables(n_jets: int, n: int = 41) -> list[float]:
    """Flame-front radius (fraction of bore radius) for burned *area* fraction
    0..1 in steps of 1/(n-1), for a central spark (n_jets = 0) or n_jets
    jet tips on a ring at 0.45 R. Computed by sampling the bore disc."""
    g = np.linspace(-1, 1, 161)
    X, Y = np.meshgrid(g, g)
    inside = X**2 + Y**2 <= 1.0
    pts = np.stack([X[inside], Y[inside]], axis=1)
    if n_jets == 0:
        centers = np.array([[0.0, 0.0]])
    else:
        ang = np.linspace(0, 2 * np.pi, n_jets, endpoint=False)
        centers = np.stack([0.45 * np.cos(ang), 0.45 * np.sin(ang)], axis=1)
        centers = np.vstack([centers, [[0.0, 0.0]]])
    d = np.min(np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=2), axis=1)
    d_sorted = np.sort(d)
    out = []
    for k in range(n):
        f = k / (n - 1)
        idx = min(int(f * (len(d_sorted) - 1)), len(d_sorted) - 1)
        out.append(round(float(d_sorted[idx]), 4))
    return out
