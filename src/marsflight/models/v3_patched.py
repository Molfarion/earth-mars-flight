"""Model V3: patched conics with real planetary orbits (MODEL-V3-EPHEMERIDES.md).

Same patched-conic method as V1, but Earth (EMB) and Mars move on Standish's
eccentric, inclined orbits and the transfer is a 3-D Lambert arc between real
dates. The interface follows V1AnalyticModel (solve, baseline, grid, pareto,
trajectory), with departure dates instead of phase angles.

Units: km, s, km/s, rad; times are seconds past J2000 (TDB).
"""

from datetime import datetime

import numpy as np

from marsflight import porkchop
from marsflight.constants import DAY, MU_SUN, R_ORBIT_MARS, R_PARK_EARTH
from marsflight.ephemeris.standish import StandishEphemeris
from marsflight.kepler import propagate_kepler
from marsflight.results import TransferSolution
from marsflight.timeutil import t_from_datetime

# Search ranges of the 2026 window (PLAN.md: departure late 2026)
WINDOW_2026 = (t_from_datetime(datetime(2026, 8, 1)), t_from_datetime(datetime(2027, 2, 1)))
DT_RANGE = (120 * DAY, 450 * DAY)


class V3PatchedModel:
    """Standish ephemeris + 3-D Lambert + patched conics.

    Args:
        eph: ephemeris (default: Standish); any Ephemeris works, e.g. DE440 in stage 6.
        r_park, r_target, e_target: as in V1.
        window, dt_range: departure dates and times of flight searched by default.
    """

    name = "V3"

    def __init__(
        self,
        eph=None,
        r_park: float = R_PARK_EARTH,
        r_target: float = R_ORBIT_MARS,
        e_target: float = 0.0,
        window: tuple[float, float] = WINDOW_2026,
        dt_range: tuple[float, float] = DT_RANGE,
    ):
        self.eph = eph if eph is not None else StandishEphemeris()
        self.r_park, self.r_target, self.e_target = r_park, r_target, e_target
        self.window, self.dt_range = window, dt_range
        self._baseline: TransferSolution | None = None

    @property
    def _params(self) -> dict:
        return {
            "r_park": self.r_park,
            "r_target": self.r_target,
            "e_target": self.e_target,
            "model": self.name,
        }

    # ------------------------------------------------------------------
    # Transfers
    # ------------------------------------------------------------------

    def solve(self, t0: float, dt: float) -> TransferSolution:
        """Lambert transfer departing at t0 with time of flight dt.

        Raises ValueError if the transfer angle is exactly 0 or 180 deg.
        """
        return porkchop.transfer(self.eph, t0, dt, **self._params)

    def default_axes(self, n_t0: int = 61, n_dt: int = 61) -> tuple[np.ndarray, np.ndarray]:
        """Departure times and times of flight spanning window x dt_range."""
        return np.linspace(*self.window, n_t0), np.linspace(*self.dt_range, n_dt)

    def grid(self, t0=None, dt=None) -> dict[str, np.ndarray]:
        """Porkchop fields over (dt, t0), shape (len(dt), len(t0)) (V3 §6.2)."""
        if t0 is None or dt is None:
            t0_def, dt_def = self.default_axes()
            t0 = t0_def if t0 is None else t0
            dt = dt_def if dt is None else dt
        return porkchop.porkchop_grid(self.eph, t0, dt, **self._params)

    def optimum(self, grid=None, key: str = "dv_total", transfer_type=None) -> TransferSolution:
        """Minimum of ``key`` (V3 §6.3); default grid: a coarse 25 x 25 scan of the window."""
        grid = self.grid(*self.default_axes(25, 25)) if grid is None else grid
        return porkchop.optimum(grid, self.eph, key, transfer_type, **self._params)

    def baseline(self) -> TransferSolution:
        """Minimum-dv transfer in the default window (computed once per model)."""
        if self._baseline is None:
            self._baseline = self.optimum()
        return self._baseline

    def best_for_departure(self, t0: float, key: str = "dv_total") -> TransferSolution:
        """Best transfer for a fixed departure date over dt_range (task 3)."""
        return porkchop.best_for_departure(self.eph, t0, self.dt_range, key=key, **self._params)

    def best_for_flight_time(self, dt: float, n_t0: int = 121) -> TransferSolution:
        """Best departure date in the window for a fixed time of flight (eq. 6.5)."""
        grid = self.grid(np.linspace(*self.window, n_t0), [dt])
        front = porkchop.pareto_front(grid, self.eph, **self._params)
        return self.solve(float(front["t0"][0]), dt)

    def pareto(self, grid=None, key: str = "dv_total") -> dict[str, np.ndarray]:
        """dv*(dt) = min over the departure date (V3 §6.5)."""
        grid = self.grid() if grid is None else grid
        return porkchop.pareto_front(grid, self.eph, key, **self._params)

    def window_for_budget(self, dv_max: float, grid=None) -> tuple[float, float] | None:
        """Departure dates with min over dt of dv <= dv_max (V3 §6.4)."""
        grid = self.grid() if grid is None else grid
        return porkchop.launch_window(grid, dv_max)

    def phase(self, t):
        """Phase angle lambda_Mars - lambda_Earth from true longitudes, rad (eq. 6.3)."""
        return porkchop.phase_angle(self.eph, t)

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    @staticmethod
    def trajectory(sol: TransferSolution, n_points: int = 200) -> np.ndarray:
        """Heliocentric positions along the transfer arc, shape (n_points, 3)."""
        taus = np.linspace(0.0, sol.dt, n_points)
        return np.array([propagate_kepler(sol.r1, sol.v1, tau, MU_SUN)[0] for tau in taus])

    def planet_track(self, body: str, t_from: float, t_to: float, n_points: int = 200):
        """Positions of a planet between two dates, shape (n_points, 3) (for plots, 3-D)."""
        r, _ = self.eph.state(body, np.linspace(t_from, t_to, n_points))
        return r
