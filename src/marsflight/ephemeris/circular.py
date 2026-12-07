"""Circular coplanar orbits of Earth and Mars (models V1 and V2).

Each planet moves uniformly on a circle of radius A_EARTH / A_MARS in the
plane z = 0 (MODEL-V1-ANALYTIC.md, eqs. 2.1-2.2):

    lambda_j(t) = lambda_j0 + n_j (t - t_ref),    n_j = sqrt(mu_sun / r_j^3)
    r_j = r_j (cos lambda_j, sin lambda_j, 0)
    v_j = V_j (-sin lambda_j, cos lambda_j, 0),   V_j = sqrt(mu_sun / r_j)
"""

import numpy as np

from marsflight.constants import A_EARTH, A_MARS, DEG, MU_SUN
from marsflight.ephemeris.base import check_body

_ORBIT_RADIUS = {"earth": A_EARTH, "mars": A_MARS}

_LAMBDA0_J2000 = {"earth": 100.464_571_66 * DEG, "mars": -4.553_432_05 * DEG}


class CircularEphemeris:
    """Earth and Mars on circular coplanar orbits.

    Args:
        lambda0: initial mean longitudes (rad) at ``t_ref``, per body; bodies
            not given keep the Standish J2000 values. Use it to set an
            arbitrary phase angle.
        t_ref: epoch of ``lambda0``, seconds past J2000.
    """

    bodies: tuple[str, ...] = ("earth", "mars")

    def __init__(self, lambda0: dict[str, float] | None = None, t_ref: float = 0.0):
        self.t_ref = float(t_ref)
        self.lambda0 = dict(_LAMBDA0_J2000)
        for body, value in (lambda0 or {}).items():
            self.lambda0[check_body(body, self.bodies)] = float(value)

    def orbit_radius(self, body: str) -> float:
        """Radius of the circular orbit, km."""
        return _ORBIT_RADIUS[check_body(body, self.bodies)]

    def mean_motion(self, body: str) -> float:
        """Mean motion n = sqrt(mu_sun / r^3), rad/s."""
        r = self.orbit_radius(body)
        return np.sqrt(MU_SUN / r**3)

    def mean_longitude(self, body: str, t):
        """Mean longitude lambda(t), rad (not wrapped), scalar or array."""
        body = check_body(body, self.bodies)
        dt = np.asarray(t, dtype=float) - self.t_ref
        return self.lambda0[body] + self.mean_motion(body) * dt

    def state(self, body: str, t) -> tuple[np.ndarray, np.ndarray]:
        """Position (km) and velocity (km/s): shape (3,) for scalar t, (N, 3) for array t."""
        body = check_body(body, self.bodies)
        r_orbit = _ORBIT_RADIUS[body]
        v_orbit = np.sqrt(MU_SUN / r_orbit)

        lam = self.mean_longitude(body, t)
        cos_l, sin_l = np.cos(lam), np.sin(lam)
        zero = np.zeros_like(lam)

        r = r_orbit * np.stack([cos_l, sin_l, zero], axis=-1)
        v = v_orbit * np.stack([-sin_l, cos_l, zero], axis=-1)
        return r, v
