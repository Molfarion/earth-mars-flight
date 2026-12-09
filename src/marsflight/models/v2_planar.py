"""Model V2: planar numerical Earth -> Mars transfer (MODEL-V2-PLANAR-NUMERIC.md).

Same geometry as V1 (circular coplanar orbits), but the spacecraft is integrated
numerically instead of being patched from conics:

- level A (§2.1): Sun only, from Earth's centre with V1's departure velocity.
  The integrator must reproduce V1's Lambert arc: a check of the numerics.
- level B (§2.2): Sun + Earth + Mars from the parking orbit. The V1 guess
  misses Mars (open loop), targeting (marsflight.targeting) fixes the impulse,
  and the difference from V1 is the error of the patched conics (eq. 7.3).

Units: km, s, km/s, rad; times are seconds past J2000 (TDB).
"""

from dataclasses import dataclass

import numpy as np

from marsflight.constants import DAY, MU_MARS, R_MARS, R_ORBIT_MARS, R_PARK_EARTH
from marsflight.ephemeris.circular import CircularEphemeris
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.propagate import (
    Trajectory,
    min_distance,
    periapsis_event,
    propagate,
    sphere_event,
)
from marsflight.results import TransferSolution
from marsflight.targeting import (
    SOI_MARS,
    Targeter,
    TargetingResult,
    departure_state,
    guess_from_v_inf,
    impact_parameter_2d,
    initial_guess,
)

BODIES = ("earth", "mars")


@dataclass(frozen=True)
class LevelACheck:
    """Level A against V1: where the integrated arc ends relative to V1's r2, v2."""

    trajectory: Trajectory
    miss_r: float  # km
    miss_v: float  # km/s


@dataclass(frozen=True)
class OpenLoop:
    """Level B flight from the parking orbit with a given impulse, no targeting."""

    trajectory: Trajectory
    t0: float
    x: np.ndarray  # (dv1, u0)
    t_min: float  # closest approach to Mars, s past J2000
    d_min: float  # km


class V2PlanarModel:
    """Planar restricted four-body problem (Sun, Earth, Mars, spacecraft).

    Args:
        eph: circular ephemeris shared with V1 (default: Standish longitudes at J2000).
        r_park, r_target, e_target: as in V1.
        rtol: integrator tolerance (scaled variables).
    """

    name = "V2"

    def __init__(
        self,
        eph: CircularEphemeris | None = None,
        r_park: float = R_PARK_EARTH,
        r_target: float = R_ORBIT_MARS,
        e_target: float = 0.0,
        rtol: float = 1e-12,
    ):
        self.v1 = V1AnalyticModel(eph, r_park, r_target, e_target)
        self.eph = self.v1.eph
        self.r_park, self.r_target, self.e_target = r_park, r_target, e_target
        self.rtol = rtol

    # ------------------------------------------------------------------
    # Level A: two-body check against V1
    # ------------------------------------------------------------------

    def level_a(self, sol_v1: TransferSolution) -> LevelACheck:
        """Integrate V1's heliocentric arc with the Sun only and compare the end state."""
        traj = propagate(
            sol_v1.t0,
            np.r_[sol_v1.r1, sol_v1.v1],
            sol_v1.t_arr,
            rtol=self.rtol,
            atol=self.rtol,
        )
        end = traj.y_end
        return LevelACheck(
            traj,
            float(np.linalg.norm(end[:3] - sol_v1.r2)),
            float(np.linalg.norm(end[3:] - sol_v1.v2)),
        )

    # ------------------------------------------------------------------
    # Level B: flights from the parking orbit
    # ------------------------------------------------------------------

    def fly(self, t0, x, t_end, dalpha=0.0, events=()) -> Trajectory:
        """Open-loop flight with impulse x = (dv1, u0) (+ direction error dalpha)."""
        y0 = departure_state(t0, x[0], x[1], self.eph, self.r_park, dalpha)
        return propagate(
            t0, y0, t_end, self.eph, BODIES, events=events, rtol=self.rtol, atol=self.rtol
        )

    def open_loop(self, t0, x, t_end) -> OpenLoop:
        """Flight with impulse x and its closest approach to Mars (eq. 6.1)."""
        traj = self.fly(t0, x, t_end)
        t_min, d_min = min_distance(traj, self.eph, "mars")
        return OpenLoop(traj, float(t0), np.asarray(x, dtype=float), t_min, d_min)

    def open_loop_v1(self, sol_v1: TransferSolution, margin: float = 60 * 86400.0) -> OpenLoop:
        """V1's impulse flown in the full model: how far the planets move the arc."""
        return self.open_loop(sol_v1.t0, initial_guess(sol_v1, self.r_park), sol_v1.t_arr + margin)

    def tangent_launch(self, phi0: float, t_from: float = 0.0) -> OpenLoop:
        """Hohmann impulse along Earth's velocity at the first date with phase phi0
        (task 1: does a fixed launch reach Mars for this mutual position?)."""
        h = self.v1.hohmann
        t0 = self.v1.time_of_phase(phi0, t_from)
        _, v_e = self.eph.state("earth", t0)
        v_inf = (h.v1 - np.linalg.norm(v_e)) * v_e / np.linalg.norm(v_e)
        return self.open_loop(t0, guess_from_v_inf(v_inf, self.r_park), t0 + 1.5 * h.tof)

    # ------------------------------------------------------------------
    # Level B: targeted transfers
    # ------------------------------------------------------------------

    def targeter(self, sol_v1: TransferSolution, prograde: bool = True) -> Targeter:
        return Targeter(
            self.eph,
            sol_v1.t0,
            sol_v1.t_arr,
            r_p=self.r_target,
            prograde=prograde,
            r_park=self.r_park,
            v_inf_arr=sol_v1.v_inf_arr,
            rtol=self.rtol,
        )

    def solve_from(self, sol_v1: TransferSolution, prograde: bool = True) -> TargetingResult:
        """V2 transfer with V1's departure and periapsis times (§5.2)."""
        tg = self.targeter(sol_v1, prograde)
        return tg.solve(initial_guess(sol_v1, self.r_park), e_target=self.e_target)

    def solve(self, t0: float, dt: float, prograde: bool = True) -> TargetingResult:
        """Targeted transfer departing at t0 with periapsis at t0 + dt (guess: V1 Lambert)."""
        return self.solve_from(self.v1.solve(t0, dt), prograde)

    def baseline(self, prograde: bool = True) -> TargetingResult:
        """The V1 Hohmann baseline, targeted in the full model."""
        return self.solve_from(self.v1.baseline(), prograde)

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    @staticmethod
    def patched_conics_error(sol_v1: TransferSolution, sol_v2: TransferSolution) -> dict:
        """V2 - V1 (eq. 7.3): impulses in km/s, flight time in s, C3 in km^2/s^2."""
        return {
            "dv_dep": sol_v2.dv_dep - sol_v1.dv_dep,
            "dv_arr": sol_v2.dv_arr - sol_v1.dv_arr,
            "dv_total": sol_v2.dv_total - sol_v1.dv_total,
            "dt": sol_v2.dt - sol_v1.dt,
            "c3": sol_v2.c3 - sol_v1.c3,
        }

    @staticmethod
    def trajectory(traj: Trajectory, n_points: int = 400, t_from=None) -> np.ndarray:
        """Heliocentric positions along a trajectory, shape (n_points, 3).

        t_from: start of the sampled part (default t0); e.g. the Earth SOI exit,
        to keep the dense geocentric spiral out of a heliocentric plot.
        """
        t_from = traj.t0 if t_from is None else t_from
        return traj.r(np.linspace(t_from, traj.t_end, n_points))


# ---------------------------------------------------------------------------
# Launch errors (task 4, MODEL-V2 §8)
# ---------------------------------------------------------------------------

OUTCOME_FIELDS = ("entered", "impact", "b", "r_p", "d_min")


class V2Dispersion:
    """Open-loop flight of a targeted transfer with errors of the departure impulse.

    Called with errors (dv, dalpha[, dbeta]) in km/s and rad (dbeta is ignored:
    the model is planar, §8.4), it returns an array in the order of
    OUTCOME_FIELDS: entered Mars' SOI (0/1), hit the surface (0/1), the signed
    impact parameter at the SOI entry b (km, NaN if not entered), the periapsis
    radius r_p (km, NaN if none or impact) and the closest approach d_min (km).

    Picklable, so it can run in worker processes (sensitivity.monte_carlo).
    """

    def __init__(self, model: V2PlanarModel, nominal: TargetingResult, margin=60 * DAY):
        self.model = model
        self.t0 = nominal.solution.t0
        self.t_p = nominal.solution.t_arr
        self.x = np.array(nominal.stages[-1].x, dtype=float)
        self.b0, self.r_p0 = float(nominal.b), float(nominal.r_p)
        self.t_end = self.t_p + margin

    def flight(self, dv=0.0, dalpha=0.0) -> Trajectory:
        eph = self.model.eph
        events = [
            sphere_event(eph, "mars", SOI_MARS, -1, name="soi_mars"),
            periapsis_event(eph, "mars", SOI_MARS, terminal=True, name="periapsis"),
            sphere_event(eph, "mars", R_MARS, -1, terminal=True, name="impact"),
        ]
        x = self.x + np.array([dv, 0.0])
        return self.model.fly(self.t0, x, self.t_end, dalpha=dalpha, events=events)

    def __call__(self, errors) -> np.ndarray:
        dv, dalpha = float(errors[0]), float(errors[1])
        traj = self.flight(dv, dalpha)
        eph = self.model.eph
        entered = len(traj.events["soi_mars"]) > 0
        b = np.nan
        if entered:
            y = traj.events["soi_mars"].y[0]
            r_m, v_m = eph.state("mars", traj.events["soi_mars"].t[0])
            b = impact_parameter_2d(y[:3] - r_m, y[3:] - v_m, MU_MARS)
        impact = traj.terminated_by == "impact"
        r_p = np.nan
        if traj.terminated_by == "periapsis":
            r_m, _ = eph.state("mars", traj.t_end)
            r_p = d_min = float(np.linalg.norm(traj.y_end[:3] - r_m))
        elif impact:
            d_min = R_MARS
        else:
            _, d_min = min_distance(traj, eph, "mars")
        return np.array([entered, impact, b, r_p, d_min], dtype=float)
