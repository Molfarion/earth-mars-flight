"""Patched-conic transfers over a grid of dates (porkchop plot), MODEL-V3 §5-6.

Works with any ephemeris (Standish for V3, circles to check against V1,
DE440 in stage 6). Grids have the layout of V1AnalyticModel.grid: rows = time
of flight, columns = departure time, so that results.cached and
plotting.plot_porkchop take them as they are.

The 3-D ridge. Near a 180 deg transfer the plane through the Sun, r1 and r2 is
ill-defined, and with Mars up to 1.85 deg off the ecliptic the Lambert arc
tilts steeply: a ridge of huge dv separates type I (< 180 deg) and type II
(> 180 deg) transfers. Local searches are therefore done within one type.

Units: km, s, km/s, rad; times are seconds past J2000 (TDB).
"""

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from marsflight.conics import arrival_dv, departure_dv
from marsflight.constants import DAY, MU_EARTH, MU_MARS, MU_SUN, R_ORBIT_MARS, R_PARK_EARTH
from marsflight.kepler import wrap_pi
from marsflight.lambert import lambert, transfer_angle
from marsflight.results import TransferSolution

FIELDS = ("v_inf_dep", "v_inf_arr", "c3", "dv_dep", "dv_arr", "dv_total", "dtheta")
TYPES = {"I": (0.0, np.pi), "II": (np.pi, 2 * np.pi)}  # transfer angle ranges


def transfer(
    eph,
    t0: float,
    dt: float,
    r_park: float = R_PARK_EARTH,
    r_target: float = R_ORBIT_MARS,
    e_target: float = 0.0,
    model: str = "V3",
) -> TransferSolution:
    """Lambert arc Earth -> Mars + patched conics (eqs. 5.1-5.7).

    Raises ValueError if Lambert is degenerate (transfer angle 0 or 180 deg).
    """
    r1, v_earth = eph.state("earth", t0)
    r2, v_mars = eph.state("mars", t0 + dt)
    v1, v2 = lambert(r1, r2, dt, MU_SUN)
    v_inf_dep, v_inf_arr = v1 - v_earth, v2 - v_mars
    return TransferSolution(
        model=model,
        t0=float(t0),
        dt=float(dt),
        r1=r1,
        v1=v1,
        r2=r2,
        v2=v2,
        v_inf_dep=v_inf_dep,
        v_inf_arr=v_inf_arr,
        dv_dep=float(departure_dv(np.linalg.norm(v_inf_dep), r_park, MU_EARTH)),
        dv_arr=float(arrival_dv(np.linalg.norm(v_inf_arr), r_target, MU_MARS, e_target)),
    )


def _row(sol: TransferSolution) -> dict[str, float]:
    vd, va = float(np.linalg.norm(sol.v_inf_dep)), float(np.linalg.norm(sol.v_inf_arr))
    return {
        "v_inf_dep": vd,
        "v_inf_arr": va,
        "c3": vd**2,
        "dv_dep": sol.dv_dep,
        "dv_arr": sol.dv_arr,
        "dv_total": sol.dv_total,
        "dtheta": transfer_angle(sol.r1, sol.r2),
    }


def phase_angle(eph, t):
    """phi0 = lambda_Mars - lambda_Earth from true ecliptic longitudes (eq. 6.3), [-pi, pi)."""
    r_e, _ = eph.state("earth", t)
    r_m, _ = eph.state("mars", t)
    lam = np.arctan2(r_m[..., 1], r_m[..., 0]) - np.arctan2(r_e[..., 1], r_e[..., 0])
    return wrap_pi(lam)


# ---------------------------------------------------------------------------
# Grid (6.2)
# ---------------------------------------------------------------------------


def porkchop_grid(eph, t0, dt, **params) -> dict[str, np.ndarray]:
    """Fields over (dt, t0), shape (len(dt), len(t0)); NaN where Lambert is degenerate.

    Keys: FIELDS, t_arr, and the 1-D inputs t0, dt. params go to ``transfer``.
    """
    t0 = np.atleast_1d(np.asarray(t0, dtype=float))
    dt = np.atleast_1d(np.asarray(dt, dtype=float))
    shape = (dt.size, t0.size)
    out = {k: np.full(shape, np.nan) for k in FIELDS}
    for i, j in np.ndindex(shape):
        try:
            row = _row(transfer(eph, t0[j], dt[i], **params))
        except ValueError:
            continue
        for k, value in row.items():
            out[k][i, j] = value
    out["t_arr"] = t0[None, :] + dt[:, None]
    out["t0"], out["dt"] = t0, dt
    return out


def _type_mask(grid, transfer_type: str | None) -> np.ndarray:
    if transfer_type is None:
        return np.ones_like(grid["dtheta"], dtype=bool)
    lo, hi = TYPES[transfer_type]
    return (grid["dtheta"] > lo) & (grid["dtheta"] < hi)


def _cost(eph, key: str, transfer_type: str | None, params) -> Callable[[float, float], float]:
    """Cost of (t0, dt) in s; inf if degenerate or of the other type."""

    def cost(t0, dt):
        if dt <= 0:
            return np.inf
        try:
            row = _row(transfer(eph, t0, dt, **params))
        except ValueError:
            return np.inf
        if transfer_type is not None:
            lo, hi = TYPES[transfer_type]
            if not lo < row["dtheta"] < hi:
                return np.inf
        return row[key]

    return cost


# ---------------------------------------------------------------------------
# Optimum (6.3)
# ---------------------------------------------------------------------------


def optimum(
    grid, eph, key: str = "dv_total", transfer_type: str | None = None, **params
) -> TransferSolution:
    """Minimum of ``key`` over (t0, dt): best grid node, then Nelder-Mead.

    transfer_type "I" / "II" keeps the search on one side of the 180 deg ridge;
    None tries both and returns the better one. The search runs in days around
    the node (t ~ 1e9 s would swamp the simplex' relative tolerances).
    """
    if transfer_type is None:
        candidates = []
        for kind in TYPES:
            if np.any(_type_mask(grid, kind) & np.isfinite(grid[key])):
                candidates.append(optimum(grid, eph, key, kind, **params))
        if not candidates:
            raise ValueError("no valid transfer on the grid")
        return min(candidates, key=lambda s: _row(s)[key])

    field = np.where(_type_mask(grid, transfer_type), grid[key], np.nan)
    if not np.any(np.isfinite(field)):
        raise ValueError(f"no type {transfer_type} transfer on the grid")
    i, j = np.unravel_index(np.nanargmin(field), field.shape)
    t_ref, dt_ref = grid["t0"][j], grid["dt"][i]
    cost = _cost(eph, key, transfer_type, params)
    res = minimize(
        lambda x: cost(t_ref + x[0] * DAY, dt_ref + x[1] * DAY),
        x0=[0.0, 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-10, "initial_simplex": [[0, 0], [1, 0], [0, 1]]},
    )
    x = res.x if res.fun <= field[i, j] else (0.0, 0.0)
    return transfer(eph, t_ref + x[0] * DAY, dt_ref + x[1] * DAY, **params)


# ---------------------------------------------------------------------------
# Pareto front (6.5) and possible departures (6.4)
# ---------------------------------------------------------------------------


def pareto_front(grid, eph, key: str = "dv_total", **params) -> dict[str, np.ndarray]:
    """dv*(dt) = min over t0 (eq. 6.5): row minimum, refined by Brent within +-1 grid step.

    Returns arrays over grid["dt"]: t0, key, and the FIELDS of the best transfer
    (NaN for rows without a valid transfer).
    """
    t0s, dts = grid["t0"], grid["dt"]
    step = t0s[1] - t0s[0] if t0s.size > 1 else DAY
    rows = []
    for i, dt in enumerate(dts):
        if not np.any(np.isfinite(grid[key][i])):
            rows.append(None)
            continue
        j = int(np.nanargmin(grid[key][i]))
        kind = "I" if grid["dtheta"][i, j] < np.pi else "II"
        cost = _cost(eph, key, kind, params)
        res = minimize_scalar(
            lambda x, dt=dt, j=j, cost=cost: cost(t0s[j] + x * DAY, dt),
            bounds=(-step / DAY, step / DAY),
            method="bounded",
            options={"xatol": 1e-5},
        )
        t_best = t0s[j] + res.x * DAY if res.fun <= grid[key][i, j] else t0s[j]
        rows.append({"t0": t_best, **_row(transfer(eph, t_best, dt, **params))})
    keys = ("t0", *FIELDS)
    return {
        "dt": dts,
        **{k: np.array([np.nan if r is None else r[k] for r in rows]) for k in keys},
    }


def best_for_departure(
    eph,
    t0: float,
    dt_range: tuple[float, float],
    step: float = 5 * DAY,
    key: str = "dv_total",
    **params,
) -> TransferSolution:
    """Best transfer for a fixed departure date: min over dt of ``key`` (eq. 6.4).

    Scan of dt with the given step, then bounded Brent within +-1 step of the
    best node, on the same side of the 180 deg ridge as that node. The best
    type may switch from date to date, so the optimal dt can jump.
    """
    nodes = np.arange(dt_range[0], dt_range[1] + 0.5 * step, step)
    nodes = nodes[nodes <= dt_range[1]]
    rows = []
    for dt in nodes:
        try:
            rows.append(_row(transfer(eph, t0, dt, **params)))
        except ValueError:
            rows.append(None)
    costs = np.array([np.nan if r is None else r[key] for r in rows])
    if not np.any(np.isfinite(costs)):
        raise ValueError("no valid transfer for this departure date")
    k = int(np.nanargmin(costs))
    kind = "I" if rows[k]["dtheta"] < np.pi else "II"
    cost = _cost(eph, key, kind, params)
    res = minimize_scalar(
        lambda dt: cost(t0, dt),
        bounds=(max(nodes[k] - step, dt_range[0]), min(nodes[k] + step, dt_range[1])),
        method="bounded",
        options={"xatol": 1.0},  # s
    )
    dt = float(res.x) if res.fun <= costs[k] else float(nodes[k])
    return transfer(eph, t0, dt, **params)


def best_per_departure(grid, key: str = "dv_total") -> dict[str, np.ndarray]:
    """Phi(t0) = min over dt (eq. 6.4) on the grid, with the dt that gives it."""
    field = grid[key]
    valid = np.any(np.isfinite(field), axis=0)
    best = np.full(field.shape[1], np.nan)
    dt_best = np.full(field.shape[1], np.nan)
    idx = np.nanargmin(np.where(np.isfinite(field), field, np.inf), axis=0)
    best[valid] = field[idx, np.arange(field.shape[1])][valid]
    dt_best[valid] = grid["dt"][idx][valid]
    return {"t0": grid["t0"], key: best, "dt": dt_best}


def interval_below(x, y, level: float) -> tuple[float, float] | None:
    """Interval of x around argmin y where y <= level.

    Edges are interpolated linearly between nodes; None if even min y exceeds
    the level. An interval touching the end of x is cut there; NaN nodes count
    as outside. Used for launch windows (eq. 6.4) and phase-angle windows (V1 6.1).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not np.any(np.isfinite(y)) or np.nanmin(y) > level:
        return None
    k = int(np.nanargmin(y))
    ok = np.isfinite(y) & (y <= level)

    lo = k
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = k
    while hi < x.size - 1 and ok[hi + 1]:
        hi += 1

    def edge(inside, outside):
        if not np.isfinite(y[outside]):
            return x[inside]
        w = (level - y[inside]) / (y[outside] - y[inside])
        return x[inside] + w * (x[outside] - x[inside])

    start = edge(lo, lo - 1) if lo > 0 else x[0]
    end = edge(hi, hi + 1) if hi < x.size - 1 else x[-1]
    return float(start), float(end)


def launch_window(grid, dv_max: float, key: str = "dv_total") -> tuple[float, float] | None:
    """Departure interval around the best date where Phi(t0) <= dv_max (eq. 6.4).

    Edges are interpolated linearly between grid nodes; None if even the best
    date exceeds the budget. A window touching the grid edge is cut there.
    """
    return interval_below(grid["t0"], best_per_departure(grid, key)[key], dv_max)
