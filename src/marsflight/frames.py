"""Rotation matrices between reference frames.

Convention: all rotations are ACTIVE (they rotate a vector
counter-clockwise about the axis), and a matrix M maps a column vector
r_from -> r_to = M @ r_from. For an array of vectors with shape (N, 3)
use r_to = r_from @ M.T.

All angles are in radians.
"""

import numpy as np

from marsflight.constants import OBLIQUITY_J2000


def rot1(angle: float) -> np.ndarray:
    """Active rotation by ``angle`` about the x axis."""
    cos, sin = np.cos(angle), np.sin(angle)
    R_x = np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]])
    return R_x


def rot3(angle: float) -> np.ndarray:
    """Active rotation by ``angle`` about the z axis."""
    cos, sin = np.cos(angle), np.sin(angle)
    R_z = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    return R_z


def perifocal_to_inertial(Omega: float, i: float, omega: float) -> np.ndarray:
    """Perifocal (x to periapsis, z along h) -> inertial frame of the elements.

    Q = R3(Omega) @ R1(i) @ R3(omega).
    """
    Q = rot3(Omega) @ rot1(i) @ rot3(omega)
    return Q


def equatorial_to_ecliptic() -> np.ndarray:
    """Mean equator of J2000 (ICRF) -> mean ecliptic of J2000."""
    return rot1(-OBLIQUITY_J2000)


def ecliptic_to_equatorial() -> np.ndarray:
    """Mean ecliptic of J2000 -> mean equator of J2000 (ICRF)."""
    return rot1(OBLIQUITY_J2000)
