r"""Equations of motion of the spacecraft (models V2 and V4).

Heliocentric form of the restricted N-body problem (MODEL-V2 eq. 2.3):

    r'' = -mu_sun r / r^3  -  sum_j mu_j [ (r - r_j)/|r - r_j|^3 + r_j / r_j^3 ]
          \_ Kepler ____/       \_ direct pull _/   \_ indirect _/

r, r_j are positions relative to the Sun's centre. The indirect term is the
acceleration of the Sun itself caused by planet j, taken with the opposite
sign: the heliocentric frame is not inertial.

Level A of V2: no bodies (pure two-body problem). Level B: earth + mars on
circular orbits. V4: the same code with Standish/DE440 and more bodies.

Units: km, s, km/s, km/s^2. The state is y = (x, y, z, vx, vy, vz).
"""

from collections.abc import Mapping, Sequence

import numpy as np

from marsflight.constants import MU, MU_SUN


def accel_two_body(r, mu):
    """Kepler acceleration -mu r / |r|^3 (eq. 2.1)."""
    r = np.asarray(r, dtype=float)
    return -mu * r / np.linalg.norm(r) ** 3


def perturbations(t, r, eph, bodies: Sequence[str], mu: Mapping[str, float] = MU):
    """Direct + indirect acceleration from the planets in ``bodies`` (the sum in eq. 2.3).

    Equals (pull of the planet on the spacecraft) - (pull of the planet on the Sun),
    so it vanishes for r = 0 and grows near a planet.
    """
    r = np.asarray(r, dtype=float)
    acc = np.zeros(3)
    for body in bodies:
        r_j, _ = eph.state(body, t)  # planet at the same time t
        d = r - r_j  # from the planet to the spacecraft
        direct = d / np.linalg.norm(d) ** 3
        indirect = r_j / np.linalg.norm(r_j) ** 3
        acc -= mu[body.lower()] * (direct + indirect)
    return acc


def accel_nbody(t, r, eph, bodies: Sequence[str], mu_sun: float = MU_SUN):
    """Full heliocentric acceleration of the spacecraft (eq. 2.3)."""
    return accel_two_body(r, mu_sun) + perturbations(t, r, eph, bodies)


def rhs(t, y, eph=None, bodies: Sequence[str] = (), mu_sun: float = MU_SUN):
    """Right-hand side y' = (v, a) for scipy.integrate.solve_ivp (eq. 2.4).

    With no ``bodies`` (level A) the ephemeris is not used and may be None.
    """
    r, v = y[:3], y[3:]
    acc = accel_nbody(t, r, eph, bodies, mu_sun) if bodies else accel_two_body(r, mu_sun)
    return np.concatenate([v, acc])
