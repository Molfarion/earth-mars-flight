"""Lambert's problem: the two-body arc joining two positions in a given time.

Universal-variable method (Curtis, Algorithm 5.2; MODEL-V1-ANALYTIC.md §4.3).
Only single-revolution transfers are supported.

Units: km, s, km/s, km^3/s^2, rad.
"""

import numpy as np
from scipy.optimize import brentq

from marsflight.kepler import stumpff_c, stumpff_s

# z < 4 pi^2 for a single revolution. Closer to 4 pi^2 than ~1e-6 (relative)
# the Stumpff function C(z) underflows to 0 because of 1 - cos(sqrt z) cancellation.
_Z_MAX = 4 * np.pi**2 * (1 - 1e-6)
_SIN_TOL = 1e-10  # |sin(dtheta)| below this: 0 or 180 deg transfer, plane undefined
_MAX_EXPAND = 100  # doublings of the lower bound for very short (hyperbolic) transfers


def transfer_angle(r1, r2, prograde=True) -> float:
    """Transfer angle from r1 to r2 in [0, 2 pi), rad.

    Prograde means counterclockwise seen from +z (the ecliptic north pole),
    i.e. the direction in which the planets move.
    """
    r1, r2 = np.asarray(r1, dtype=float), np.asarray(r2, dtype=float)
    cross = np.cross(r1, r2)
    # atan2 keeps full precision near 0 and 180 deg, where arccos(cos) loses
    # about half of the significant digits
    theta = np.arctan2(np.linalg.norm(cross), np.dot(r1, r2))
    if (prograde and cross[2] < 0) or (not prograde and cross[2] >= 0):
        theta = 2 * np.pi - theta
    return float(theta)


def lambert(r1, r2, dt, mu, prograde=True) -> tuple[np.ndarray, np.ndarray]:
    """Velocities v1, v2 at the ends of the single-revolution arc r1 -> r2 of duration dt.

    Raises ValueError for dt <= 0, a zero position vector, or a transfer angle
    of 0 or 180 deg (the transfer plane is undefined; use 180 deg +- 1e-6 or
    the Hohmann formulas instead).
    """
    r1, r2 = np.asarray(r1, dtype=float), np.asarray(r2, dtype=float)
    r1n, r2n = np.linalg.norm(r1), np.linalg.norm(r2)
    if dt <= 0:
        raise ValueError(f"time of flight must be positive, got {dt}")
    if r1n == 0 or r2n == 0:
        raise ValueError("position vectors must be non-zero")

    dtheta = transfer_angle(r1, r2, prograde)
    if abs(np.sin(dtheta)) < _SIN_TOL:
        raise ValueError("transfer angle is 0 or 180 deg: the transfer plane is undefined")

    A = np.sin(dtheta) * np.sqrt(r1n * r2n / (1 - np.cos(dtheta)))

    def y(z):
        return r1n + r2n + A * (z * stumpff_s(z) - 1) / np.sqrt(stumpff_c(z))

    def F(z):
        yz, cz = y(z), stumpff_c(z)
        return (yz / cz) ** 1.5 * stumpff_s(z) + A * np.sqrt(yz) - np.sqrt(mu) * dt

    # Bracket [z_lo, z_hi] with y > 0 and F(z_lo) < 0 < F(z_hi); F is monotonic there.
    z_hi = _Z_MAX
    if F(z_hi) <= 0:
        raise ValueError("no single-revolution solution for this time of flight")

    z_lo = -4 * np.pi**2
    if y(z_lo) < 0:
        # Only for A > 0 (dtheta < 180 deg). y is increasing and y(0) >= 0, so the
        # root z0 of y lies in [z_lo, 0]; just to the right of it F ~ -sqrt(mu) dt < 0.
        z0 = brentq(y, z_lo, 0.0, xtol=1e-14)
        z_lo = z0 + 1e-9 * max(1.0, abs(z0))
    for _ in range(_MAX_EXPAND):
        if F(z_lo) < 0:
            break
        z_lo *= 2  # very short transfer: strongly hyperbolic, z far below zero
    else:
        raise ValueError("could not bracket the Lambert solution")

    z = brentq(F, z_lo, z_hi, xtol=1e-14, rtol=4 * np.finfo(float).eps, maxiter=200)

    yz = y(z)
    f = 1 - yz / r1n
    g = A * np.sqrt(yz / mu)
    gdot = 1 - yz / r2n
    v1 = (r2 - f * r1) / g
    v2 = (gdot * r2 - r1) / g
    return v1, v2
