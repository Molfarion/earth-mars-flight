"""Model V1: analytic Earth -> Mars transfer on circular coplanar orbits.

MODEL-V1-ANALYTIC.md. The planets move on circles (CircularEphemeris), the
heliocentric arc is a Hohmann ellipse, a member of the tangent-launch family
or a planar Lambert arc, and the planetocentric legs are patched conics.

The geometry depends only on the phase angle phi = lambda_Mars - lambda_Earth
at departure, not on the absolute date: ``grid`` and ``pareto`` work in
(phi0, dt), and dates come from ``time_of_phase``.

Units: km, s, km/s, rad; times are seconds past J2000 (TDB).
"""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy.optimize import minimize_scalar

from marsflight.conics import arrival_dv, departure_dv, hohmann, hohmann_phase
from marsflight.constants import DAY, MU_EARTH, MU_MARS, MU_SUN, R_ORBIT_MARS, R_PARK_EARTH
from marsflight.ephemeris.circular import CircularEphemeris
from marsflight.kepler import eccentric_from_true, propagate_kepler, wrap_2pi, wrap_pi
from marsflight.lambert import lambert
from marsflight.porkchop import interval_below
from marsflight.results import TransferSolution
from marsflight.sensitivity import HohmannSensitivity, analytic_sensitivity_v1
from marsflight.timeutil import t_from_datetime

# Baseline launch window searched from this date (PLAN.md: window 2026)
T_WINDOW_SEARCH = t_from_datetime(datetime(2026, 1, 1))
# Times of flight searched for Phi(phi0) (V1 §6.1-6.2), s
DT_SEARCH = (80 * DAY, 450 * DAY)


@dataclass(frozen=True)
class TangentTransfer:
    """Member of the tangent-launch family (V1 §4.2): departure at perihelion."""

    e: float  # eccentricity of the transfer orbit
    dt: float  # time of flight, s
    dtheta: float  # transfer angle = true anomaly at Mars, rad
    phi0: float  # required phase angle at departure, rad
    gamma2: float  # flight-path angle at arrival, rad
    v_inf_dep: float  # km/s
    v_inf_arr: float  # km/s
    dv_dep: float  # km/s
    dv_arr: float  # km/s

    @property
    def dv_total(self) -> float:
        return self.dv_dep + self.dv_arr


class V1AnalyticModel:
    """Circular coplanar orbits + patched conics.

    Args:
        eph: circular ephemeris (default: Standish mean longitudes at J2000).
        r_park: radius of the circular parking orbit at Earth, km.
        r_target: periapsis radius of the target orbit at Mars, km.
        e_target: eccentricity of the target orbit (0 = circular).
    """

    name = "V1"

    def __init__(
        self,
        eph: CircularEphemeris | None = None,
        r_park: float = R_PARK_EARTH,
        r_target: float = R_ORBIT_MARS,
        e_target: float = 0.0,
    ):
        self.eph = eph if eph is not None else CircularEphemeris()
        self.r_park = r_park
        self.r_target = r_target
        self.e_target = e_target

        self.mu = MU_SUN
        self.r_e = self.eph.orbit_radius("earth")
        self.r_m = self.eph.orbit_radius("mars")
        self.n_e = self.eph.mean_motion("earth")
        self.n_m = self.eph.mean_motion("mars")
        self.v_e = np.sqrt(self.mu / self.r_e)  # circular speeds
        self.v_m = np.sqrt(self.mu / self.r_m)
        self.hohmann = hohmann(self.r_e, self.r_m, self.mu)

    # ------------------------------------------------------------------
    # Phase angle and calendar (V1 §2)
    # ------------------------------------------------------------------

    @property
    def phase_rate(self) -> float:
        """d(phi)/dt = n_M - n_E < 0, rad/s (eq. 2.3)."""
        return self.n_m - self.n_e

    def synodic_period(self) -> float:
        """Synodic period, s (eq. 2.4)."""
        return 2 * np.pi / abs(self.phase_rate)

    def phase(self, t):
        """Phase angle lambda_Mars - lambda_Earth at time t, rad in [-pi, pi)."""
        return wrap_pi(self.eph.mean_longitude("mars", t) - self.eph.mean_longitude("earth", t))

    def hohmann_phase(self) -> float:
        """Phase angle at departure for a Hohmann transfer, rad (eq. 3.5)."""
        return hohmann_phase(self.r_e, self.r_m, self.mu)

    def time_of_phase(self, phi, t_from: float = 0.0) -> float:
        """Earliest time >= t_from at which the phase angle equals phi, s past J2000."""
        rate = self.phase_rate
        return t_from + wrap_2pi((phi - self.phase(t_from)) * np.sign(rate)) / abs(rate)

    def hohmann_windows(self, t_from: float = T_WINDOW_SEARCH, n: int = 1) -> np.ndarray:
        """Departure times of the next n Hohmann windows after t_from, s past J2000."""
        t1 = self.time_of_phase(self.hohmann_phase(), t_from)
        return t1 + self.synodic_period() * np.arange(n)

    # ------------------------------------------------------------------
    # Patched conics (V1 §5)
    # ------------------------------------------------------------------

    def _impulses(self, v_inf_dep, v_inf_arr):
        dv_dep = departure_dv(v_inf_dep, self.r_park, MU_EARTH)
        dv_arr = arrival_dv(v_inf_arr, self.r_target, MU_MARS, self.e_target)
        return dv_dep, dv_arr

    def _solution(self, t0, dt, r1, v1, r2, v2, v_earth, v_mars) -> TransferSolution:
        v_inf_dep = v1 - v_earth
        v_inf_arr = v2 - v_mars
        dv_dep, dv_arr = self._impulses(np.linalg.norm(v_inf_dep), np.linalg.norm(v_inf_arr))
        return TransferSolution(
            model=self.name,
            t0=float(t0),
            dt=float(dt),
            r1=r1,
            v1=v1,
            r2=r2,
            v2=v2,
            v_inf_dep=v_inf_dep,
            v_inf_arr=v_inf_arr,
            dv_dep=float(dv_dep),
            dv_arr=float(dv_arr),
        )

    # ------------------------------------------------------------------
    # Transfers
    # ------------------------------------------------------------------

    def baseline(self, t_from: float = T_WINDOW_SEARCH) -> TransferSolution:
        """Hohmann transfer in the first window after t_from (default: the 2026 window).

        Built from the closed-form Hohmann solution: Lambert is degenerate at 180 deg.
        """
        h = self.hohmann
        t0 = self.hohmann_windows(t_from)[0]
        r1, v_earth = self.eph.state("earth", t0)
        r2, v_mars = self.eph.state("mars", t0 + h.tof)
        v1 = v_earth / np.linalg.norm(v_earth) * h.v1
        v2 = v_mars / np.linalg.norm(v_mars) * h.v2
        return self._solution(t0, h.tof, r1, v1, r2, v2, v_earth, v_mars)

    def solve(self, t0: float, dt: float) -> TransferSolution:
        """Lambert transfer departing at t0 with time of flight dt (V1 §4.3).

        Raises ValueError if the transfer angle is exactly 0 or 180 deg.
        """
        r1, v_earth = self.eph.state("earth", t0)
        r2, v_mars = self.eph.state("mars", t0 + dt)
        v1, v2 = lambert(r1, r2, dt, self.mu)
        return self._solution(t0, dt, r1, v1, r2, v2, v_earth, v_mars)

    def solve_phase(self, phi0: float, dt: float, t_from: float = 0.0) -> TransferSolution:
        """Lambert transfer at the first date >= t_from with phase angle phi0."""
        return self.solve(self.time_of_phase(phi0, t_from), dt)

    def transfer_angle(self, phi0, dt):
        """Transfer angle for departure phase phi0 and flight time dt, rad in [0, 2pi) (eq. 4.6)."""
        return wrap_2pi(phi0 + self.n_m * dt)

    def tangent_transfer(self, e: float) -> TangentTransfer:
        """Tangent-launch transfer with eccentricity e >= e_Hohmann (V1 §4.2, eqs. 4.1-4.5)."""
        e_h = self.hohmann.e
        if e < e_h * (1 - 1e-12):
            raise ValueError(f"e = {e} < e_Hohmann = {e_h:.6f}: the orbit does not reach Mars")
        mu, r_e, r_m = self.mu, self.r_e, self.r_m
        p = r_e * (1 + e)
        nu2 = np.arccos(np.clip((p / r_m - 1) / e, -1.0, 1.0))

        if abs(e - 1) < 1e-9:  # parabola: Barker's equation
            d = np.tan(nu2 / 2)
            dt = 0.5 * np.sqrt(p**3 / mu) * (d + d**3 / 3)
        elif e < 1:
            a = p / (1 - e**2)
            E = eccentric_from_true(nu2, e)
            dt = np.sqrt(a**3 / mu) * (E - e * np.sin(E))
        else:
            a = p / (e**2 - 1)  # |a|
            F = 2 * np.arctanh(np.sqrt((e - 1) / (e + 1)) * np.tan(nu2 / 2))
            dt = np.sqrt(a**3 / mu) * (e * np.sinh(F) - F)

        k = np.sqrt(mu / p)
        v_r, v_t = k * e * np.sin(nu2), k * (1 + e * np.cos(nu2))
        v_inf_dep = k * (1 + e) - self.v_e
        v_inf_arr = np.hypot(v_r, v_t - self.v_m)
        dv_dep, dv_arr = self._impulses(v_inf_dep, v_inf_arr)
        return TangentTransfer(
            e=e,
            dt=float(dt),
            dtheta=float(nu2),
            phi0=float(wrap_pi(nu2 - self.n_m * dt)),
            gamma2=float(np.arctan2(v_r, v_t)),
            v_inf_dep=float(v_inf_dep),
            v_inf_arr=float(v_inf_arr),
            dv_dep=float(dv_dep),
            dv_arr=float(dv_arr),
        )

    # ------------------------------------------------------------------
    # Parameter space (V1 §6): invariant frame, Earth on +x at departure
    # ------------------------------------------------------------------

    def _lambert_invariant(self, dtheta: float, dt: float):
        """(v_inf_dep, v_inf_arr, dv_dep, dv_arr) for transfer angle dtheta; NaN if degenerate."""
        c, s = np.cos(dtheta), np.sin(dtheta)
        r1 = np.array([self.r_e, 0.0, 0.0])
        r2 = self.r_m * np.array([c, s, 0.0])
        try:
            v1, v2 = lambert(r1, r2, dt, self.mu)
        except ValueError:
            return np.nan, np.nan, np.nan, np.nan
        v_inf_dep = np.linalg.norm(v1 - np.array([0.0, self.v_e, 0.0]))
        v_inf_arr = np.linalg.norm(v2 - self.v_m * np.array([-s, c, 0.0]))
        dv_dep, dv_arr = self._impulses(v_inf_dep, v_inf_arr)
        return v_inf_dep, v_inf_arr, dv_dep, dv_arr

    def grid(self, phi0, dt) -> dict[str, np.ndarray]:
        """Fields over (dt, phi0) for porkchop-type plots (V1 §6.1).

        Returns arrays of shape (len(dt), len(phi0)): dtheta, v_inf_dep, v_inf_arr,
        c3, dv_dep, dv_arr, dv_total (NaN where Lambert is degenerate), plus the
        1-D inputs phi0 and dt.
        """
        phi0 = np.atleast_1d(np.asarray(phi0, dtype=float))
        dt = np.atleast_1d(np.asarray(dt, dtype=float))
        shape = (dt.size, phi0.size)
        out = {k: np.full(shape, np.nan) for k in ("v_inf_dep", "v_inf_arr", "dv_dep", "dv_arr")}
        dtheta = self.transfer_angle(phi0[None, :], dt[:, None])
        for i, j in np.ndindex(shape):
            vd, va, dd, da = self._lambert_invariant(dtheta[i, j], dt[i])
            out["v_inf_dep"][i, j], out["v_inf_arr"][i, j] = vd, va
            out["dv_dep"][i, j], out["dv_arr"][i, j] = dd, da
        out["c3"] = out["v_inf_dep"] ** 2
        out["dv_total"] = out["dv_dep"] + out["dv_arr"]
        out["dtheta"] = dtheta
        out["phi0"], out["dt"] = phi0, dt
        return out

    def optimal_for_dt(self, dt: float, step=2 * np.pi / 180) -> dict[str, float]:
        """Minimum total dv over the phase angle for a fixed flight time (eq. 6.5).

        Coarse scan over the transfer angle, then bounded Brent around the best node.
        """

        def cost(dtheta):
            _, _, dv_dep, dv_arr = self._lambert_invariant(dtheta, dt)
            return dv_dep + dv_arr

        nodes = np.arange(step / 2, 2 * np.pi, step)  # avoids exactly 0 and 180 deg
        costs = np.array([cost(x) for x in nodes])
        k = int(np.nanargmin(costs))
        res = minimize_scalar(
            cost,
            bounds=(max(nodes[k] - step, 1e-6), min(nodes[k] + step, 2 * np.pi - 1e-6)),
            method="bounded",
            options={"xatol": 1e-8},
        )
        dtheta = float(res.x)
        vd, va, dd, da = self._lambert_invariant(dtheta, dt)
        return {
            "dt": dt,
            "dtheta": dtheta,
            "phi0": float(wrap_pi(dtheta - self.n_m * dt)),
            "v_inf_dep": vd,
            "v_inf_arr": va,
            "dv_dep": dd,
            "dv_arr": da,
            "dv_total": dd + da,
        }

    def pareto(self, dt) -> dict[str, np.ndarray]:
        """Curve dv*(dt) = min over phi0 of the total dv (V1 §6.4); arrays over dt."""
        rows = [self.optimal_for_dt(float(x)) for x in np.atleast_1d(dt)]
        return {k: np.array([r[k] for r in rows]) for k in rows[0]}

    def optimal_for_phase(
        self, phi0: float, dt_range: tuple[float, float] = DT_SEARCH, step: float = 5 * DAY
    ) -> dict[str, float]:
        """Phi(phi0) = min over dt of the total dv for a fixed phase angle (eq. 6.1).

        Scan over dt with the given step, then bounded Brent within +-1 step of
        the best node. Returns the same keys as ``optimal_for_dt``.
        """

        def cost(dt):
            _, _, dv_dep, dv_arr = self._lambert_invariant(self.transfer_angle(phi0, dt), dt)
            return dv_dep + dv_arr

        nodes = np.arange(dt_range[0], dt_range[1] + 0.5 * step, step)
        nodes = nodes[nodes <= dt_range[1]]
        costs = np.array([cost(x) for x in nodes])
        if not np.any(np.isfinite(costs)):
            raise ValueError("no valid transfer for this phase angle")
        k = int(np.nanargmin(costs))
        res = minimize_scalar(
            lambda x: np.inf if np.isnan(c := cost(x)) else c,
            bounds=(max(nodes[k] - step, dt_range[0]), min(nodes[k] + step, dt_range[1])),
            method="bounded",
            options={"xatol": 1.0},  # s
        )
        dt = float(res.x) if res.fun <= costs[k] else float(nodes[k])
        dtheta = float(self.transfer_angle(phi0, dt))
        vd, va, dd, da = self._lambert_invariant(dtheta, dt)
        return {
            "phi0": float(phi0),
            "dt": dt,
            "dtheta": dtheta,
            "v_inf_dep": vd,
            "v_inf_arr": va,
            "dv_dep": dd,
            "dv_arr": da,
            "dv_total": dd + da,
        }

    def phase_profile(self, phi0, dt_range: tuple[float, float] = DT_SEARCH) -> dict:
        """Phi(phi0) and the best transfer for each phase angle; arrays over phi0."""
        rows = [self.optimal_for_phase(float(x), dt_range) for x in np.atleast_1d(phi0)]
        return {k: np.array([r[k] for r in rows]) for k in rows[0]}

    @staticmethod
    def phase_window(profile, dv_max: float) -> tuple[float, float] | None:
        """Phase angles around the optimum with Phi(phi0) <= dv_max, rad (eq. 6.1)."""
        return interval_below(profile["phi0"], profile["dv_total"], dv_max)

    def window_duration(self, phi_window: tuple[float, float]) -> float:
        """Length of the launch window for a phase-angle interval, s (eq. 6.2)."""
        return (phi_window[1] - phi_window[0]) / abs(self.phase_rate)

    def sensitivity(self) -> HohmannSensitivity:
        """First-order sensitivities of the Hohmann transfer (V1 §7)."""
        return analytic_sensitivity_v1(self.r_e, self.r_m, self.mu, self.r_park, MU_EARTH, MU_MARS)

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def trajectory(self, sol: TransferSolution, n_points: int = 200) -> np.ndarray:
        """Heliocentric positions along the transfer arc, shape (n_points, 3)."""
        taus = np.linspace(0.0, sol.dt, n_points)
        return np.array([propagate_kepler(sol.r1, sol.v1, tau, self.mu)[0] for tau in taus])
