"""Numerical propagation of the spacecraft with events (models V2 and V4).

``propagate`` wraps scipy.integrate.solve_ivp around ``dynamics.rhs``:

- inside, the state is scaled to L* = 1 AU, T* = sqrt(L*^3 / mu_sun) (~58.13 d),
  V* = L*/T* (~29.78 km/s), and time counts from t0 (MODEL-V2 §3), so that the
  same rtol/atol mean the same for positions and velocities;
- outside, everything is in package units: km, km/s, s past J2000;
- events (sphere crossings, periapsis) are found by solve_ivp's root finding;
- the result keeps the dense output, so the trajectory can be evaluated at any
  time without integrating again.

``integrate_rk4`` is a fixed-step Runge-Kutta 4 for the convergence study.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from marsflight.constants import AU, MU_SUN
from marsflight.dynamics import rhs

L_STAR = AU  # km
T_STAR = float(np.sqrt(AU**3 / MU_SUN))  # s, ~58.13 days
V_STAR = L_STAR / T_STAR  # km/s, ~29.78
_SCALE = np.array([L_STAR] * 3 + [V_STAR] * 3)


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventFunction:
    """Event g(t, y) = 0 in package units (t: s past J2000, y: km, km/s).

    direction: +1 counts only crossings where g increases, -1 where it
    decreases, 0 both. terminal: stop the integration at the first crossing.
    """

    name: str
    func: Callable[[float, np.ndarray], float]
    terminal: bool = False
    direction: float = 0.0


@dataclass(frozen=True)
class Event:
    """Occurrences of an event: times (s past J2000) and states (n, 6)."""

    t: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.t)


def _body_state(eph, body: str, t):
    """State of a body relative to the Sun; "sun" itself is the origin."""
    if body == "sun":
        return np.zeros(3), np.zeros(3)
    return eph.state(body, t)


def sphere_event(eph, body, radius, direction, terminal=False, name=None) -> EventFunction:
    """|r - r_body(t)| = radius: direction -1 = entering the sphere, +1 = leaving it."""

    def g(t, y):
        r_j, _ = _body_state(eph, body, t)
        return np.linalg.norm(y[:3] - r_j) - radius

    return EventFunction(name or f"{body}:{radius:g}", g, terminal, direction)


def periapsis_event(eph, body, within, terminal=True, name=None) -> EventFunction:
    """Periapsis relative to ``body``: (r - r_j).(v - v_j) goes from - to +.

    Only inside the sphere of radius ``within``: outside, the function is the
    constant +1, so a local minimum of the distance far from the planet is
    not taken for a periapsis (entering the sphere is a + -> - jump, which a
    direction = +1 event ignores).
    """

    def g(t, y):
        r_j, v_j = _body_state(eph, body, t)
        rel = y[:3] - r_j
        if np.linalg.norm(rel) > within:
            return 1.0
        return float(rel @ (y[3:] - v_j))

    return EventFunction(name or f"periapsis_{body}", g, terminal, +1.0)


# ---------------------------------------------------------------------------
# Trajectory
# ---------------------------------------------------------------------------


@dataclass
class Trajectory:
    """Result of ``propagate``: dense solution in package units plus events."""

    t0: float
    t_end: float  # actual end: earlier than t1 if a terminal event stopped it
    events: dict[str, Event]
    terminated_by: str | None
    n_steps: int
    _dense: object = field(repr=False)  # scipy OdeSolution in scaled variables

    def __call__(self, t) -> np.ndarray:
        """State (6,) for scalar t, (N, 6) for an array of times."""
        t = np.asarray(t, dtype=float)
        lo, hi = sorted((self.t0, self.t_end))
        slack = 1e-9 * max(1.0, hi - lo)
        if np.any(t < lo - slack) or np.any(t > hi + slack):
            raise ValueError(f"t outside the integrated interval [{lo}, {hi}]")
        y = self._dense((t - self.t0) / T_STAR)  # (6,) or (6, N)
        return (y.T if y.ndim == 2 else y) * _SCALE

    def r(self, t) -> np.ndarray:
        return self(t)[..., :3]

    def v(self, t) -> np.ndarray:
        return self(t)[..., 3:]

    @property
    def y_end(self) -> np.ndarray:
        return self(self.t_end)


# ---------------------------------------------------------------------------
# Propagation
# ---------------------------------------------------------------------------


def propagate(
    t0: float,
    y0,
    t1: float,
    eph=None,
    bodies: Sequence[str] = (),
    events: Sequence[EventFunction] = (),
    method: str = "DOP853",
    rtol: float = 1e-12,
    atol: float = 1e-12,
    max_step: float | None = None,
) -> Trajectory:
    """Integrate the spacecraft state y0 = (r, v) from t0 to t1 (t1 < t0: backwards).

    Args:
        eph, bodies: perturbing planets (dynamics.rhs); none = two-body problem.
        events: EventFunction list; names must be unique.
        rtol, atol: tolerances in scaled variables (AU, AU/T*).
        max_step: largest step, s (keeps short events from being stepped over).
    Raises RuntimeError if the integrator fails.
    """
    names = [ev.name for ev in events]
    if len(set(names)) != len(names):
        raise ValueError(f"event names must be unique: {names}")
    y0 = np.asarray(y0, dtype=float)

    def f(tau, yn):
        return rhs(t0 + tau * T_STAR, yn * _SCALE, eph, bodies) * T_STAR / _SCALE

    def wrap(ev: EventFunction):
        def g(tau, yn):
            return ev.func(t0 + tau * T_STAR, yn * _SCALE)

        g.terminal = ev.terminal
        g.direction = ev.direction
        return g

    sol = solve_ivp(
        f,
        (0.0, (t1 - t0) / T_STAR),
        y0 / _SCALE,
        method=method,
        rtol=rtol,
        atol=atol,
        dense_output=True,
        events=[wrap(ev) for ev in events] or None,
        max_step=np.inf if max_step is None else max_step / T_STAR,
    )
    if sol.status == -1:
        raise RuntimeError(f"integration failed: {sol.message}")

    found = {}
    for k, ev in enumerate(events):
        te = np.asarray(sol.t_events[k]) * T_STAR + t0
        ye = np.asarray(sol.y_events[k]).reshape(-1, 6) * _SCALE
        found[ev.name] = Event(te, ye)

    terminated_by = None
    if sol.status == 1:  # a terminal event fired at the last time
        for k, ev in enumerate(events):
            if ev.terminal and len(sol.t_events[k]) and sol.t_events[k][-1] == sol.t[-1]:
                terminated_by = ev.name
                break

    return Trajectory(
        t0=float(t0),
        t_end=float(t0 + sol.t[-1] * T_STAR),
        events=found,
        terminated_by=terminated_by,
        n_steps=len(sol.t) - 1,
        _dense=sol.sol,
    )


def min_distance(traj: Trajectory, eph, body: str, t_lo=None, t_hi=None, n: int = 400):
    """Closest approach to ``body`` on [t_lo, t_hi] (default: whole trajectory), eq. 6.1.

    Coarse scan of the dense output, then bounded Brent around the best node.
    Returns (t_min, d_min) in s and km.
    """
    lo, hi = sorted((traj.t0, traj.t_end))
    t_lo = lo if t_lo is None else max(t_lo, lo)
    t_hi = hi if t_hi is None else min(t_hi, hi)

    def dist(t):
        r_j, _ = _body_state(eph, body, t)
        return np.linalg.norm(traj.r(t) - r_j, axis=-1)

    ts = np.linspace(t_lo, t_hi, n)
    d = dist(ts)
    k = int(np.argmin(d))
    a, b = ts[max(k - 1, 0)], ts[min(k + 1, n - 1)]
    # optimise over the offset s = t - a: bounded Brent has a relative tolerance
    # sqrt(eps)*|x|, which for t ~ 1e9 s past J2000 would be ~15 s
    res = minimize_scalar(
        lambda s: dist(a + s), bounds=(0.0, b - a), method="bounded", options={"xatol": 1e-3}
    )
    # bounded Brent never evaluates the bounds: a minimum at an end of [t_lo, t_hi]
    # (distance monotonic there) must be taken from the grid node itself
    if d[k] < res.fun:
        return float(ts[k]), float(d[k])
    return float(a + res.x), float(res.fun)


# ---------------------------------------------------------------------------
# Fixed-step Runge-Kutta 4 (convergence study, V2 §6.1)
# ---------------------------------------------------------------------------


def integrate_rk4(t0: float, y0, t1: float, n_steps: int, eph=None, bodies=()) -> np.ndarray:
    """Classical RK4 with n_steps equal steps from t0 to t1; returns y(t1)."""
    y = np.asarray(y0, dtype=float).copy()
    h = (t1 - t0) / n_steps
    t = t0
    for _ in range(n_steps):
        k1 = rhs(t, y, eph, bodies)
        k2 = rhs(t + h / 2, y + h / 2 * k1, eph, bodies)
        k3 = rhs(t + h / 2, y + h / 2 * k2, eph, bodies)
        k4 = rhs(t + h, y + h * k3, eph, bodies)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return y
