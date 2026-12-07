"""Closed-form patched-conic formulas.

Hohmann transfer between circular coplanar orbits, the planetocentric
departure and capture impulses, and related quantities
(MODEL-V1-ANALYTIC.md, sections 1.1, 3 and 5).

Units: km, s, km/s, km^3/s^2, rad. Functions taking ``v_inf`` accept
scalars or NumPy arrays (porkchop grids).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HohmannResult:
    """Hohmann transfer between circular coplanar orbits of radii r1 and r2."""

    a: float  # semi-major axis of the transfer ellipse, km
    e: float  # eccentricity of the transfer ellipse
    tof: float  # time of flight (half a period), s
    v1: float  # speed on the transfer ellipse at r1, km/s
    v2: float  # speed on the transfer ellipse at r2, km/s
    dv1: float  # |v1 - v_circ(r1)|, km/s (= v_inf at departure in V1)
    dv2: float  # |v_circ(r2) - v2|, km/s (= v_inf at arrival in V1)


def hohmann(r1, r2, mu) -> HohmannResult:
    """Hohmann transfer from a circular orbit r1 to r2 (works inwards too), eqs. 3.1-3.4."""
    if r1 <= 0 or r2 <= 0:
        raise ValueError("orbit radii must be positive")
    a = (r1 + r2) / 2
    e = abs(r2 - r1) / (r1 + r2)
    tof = np.pi * np.sqrt(a**3 / mu)
    v1 = np.sqrt(mu * (2 / r1 - 1 / a))
    v2 = np.sqrt(mu * (2 / r2 - 1 / a))
    dv1 = abs(v1 - np.sqrt(mu / r1))
    dv2 = abs(np.sqrt(mu / r2) - v2)
    return HohmannResult(a=a, e=e, tof=tof, v1=v1, v2=v2, dv1=dv1, dv2=dv2)


def hohmann_phase(r1, r2, mu) -> float:
    """Phase angle target - departure planet at launch for a Hohmann transfer, rad (eq. 3.5)."""
    return np.pi - np.sqrt(mu / r2**3) * hohmann(r1, r2, mu).tof


def departure_dv(v_inf, r_park, mu_planet):
    """Impulse from a circular parking orbit onto a hyperbola with excess speed v_inf (eq. 5.1)."""
    return np.sqrt(v_inf**2 + 2 * mu_planet / r_park) - np.sqrt(mu_planet / r_park)


def arrival_dv(v_inf, r_p, mu_planet, e_target=0.0):
    """Capture impulse at periapsis r_p onto an orbit with eccentricity e_target (eq. 5.3)."""
    return np.sqrt(v_inf**2 + 2 * mu_planet / r_p) - np.sqrt(mu_planet * (1 + e_target) / r_p)


def eccentricity_from_radii(r_p, r_a):
    """Eccentricity of an ellipse with periapsis radius r_p and apoapsis radius r_a."""
    return (r_a - r_p) / (r_a + r_p)


def impact_parameter(v_inf, r_p, mu_planet):
    """Aiming distance (B-plane magnitude) giving periapsis radius r_p (eq. 5.4), km."""
    return r_p * np.sqrt(1 + 2 * mu_planet / (r_p * v_inf**2))


def departure_hyperbola(v_inf, r_park, mu_planet):
    """Eccentricity and true anomaly of the asymptote of the departure hyperbola (eq. 5.2).

    The periapsis (burn point) lies ``nu_inf`` behind the direction of v_inf,
    counted along the motion on the parking orbit.
    """
    e = 1 + r_park * v_inf**2 / mu_planet
    nu_inf = np.arccos(-1 / e)
    return e, nu_inf


def soi_radius(a_planet, mu_planet, mu_sun):
    """Laplace sphere of influence radius a (mu_p / mu_sun)^(2/5), km (section 1.1)."""
    if a_planet <= 0:
        raise ValueError("semi-major axis must be positive")
    return a_planet * (mu_planet / mu_sun) ** 0.4
