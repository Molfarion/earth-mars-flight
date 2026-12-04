import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.constants import DEG, OBLIQUITY_J2000
from marsflight.frames import (
    ecliptic_to_equatorial,
    equatorial_to_ecliptic,
    perifocal_to_inertial,
    rot1,
    rot3,
)

ATOL = 1e-14

ANGLES = [0.0, 0.3, -1.2, np.pi / 2, np.pi, 2.5, 2 * np.pi]

# (Omega, i, omega) triples, including degenerate and retrograde cases
ELEMENT_ANGLES = [
    (0.0, 0.0, 0.0),
    (0.7, 1.1, -2.3),
    (255.3 * DEG, 153.2 * DEG, 20.07 * DEG),  # Curtis, Example 4.3 (retrograde)
    (49.6 * DEG, 1.85 * DEG, 286.5 * DEG),  # roughly Mars' heliocentric orbit
    (np.pi, np.pi / 2, np.pi / 2),  # polar
    (0.0, np.pi, 0.0),  # equatorial retrograde
]


def random_angles(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return zip(
        rng.uniform(0, 2 * np.pi, n),
        rng.uniform(0, np.pi, n),
        rng.uniform(0, 2 * np.pi, n),
        strict=True,
    )


def assert_rotation_matrix(M):
    assert M.shape == (3, 3)
    assert_allclose(M.T @ M, np.eye(3), atol=ATOL)
    assert np.linalg.det(M) == pytest.approx(1.0, abs=ATOL)


# ---------------------------------------------------------------------------
# Elementary rotations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rot", [rot1, rot3])
@pytest.mark.parametrize("angle", ANGLES)
def test_elementary_rotation_is_orthonormal(rot, angle):
    assert_rotation_matrix(rot(angle))


@pytest.mark.parametrize("rot", [rot1, rot3])
@pytest.mark.parametrize("angle", ANGLES)
def test_elementary_rotation_inverse(rot, angle):
    assert_allclose(rot(angle) @ rot(-angle), np.eye(3), atol=ATOL)
    assert_allclose(rot(-angle), rot(angle).T, atol=ATOL)


@pytest.mark.parametrize("rot", [rot1, rot3])
def test_elementary_rotation_zero_is_identity(rot):
    assert_allclose(rot(0.0), np.eye(3), atol=ATOL)


def test_rot3_is_counter_clockwise():
    assert_allclose(rot3(np.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=ATOL)
    assert_allclose(rot3(np.pi / 2) @ [0, 1, 0], [-1, 0, 0], atol=ATOL)


def test_rot1_is_counter_clockwise():
    assert_allclose(rot1(np.pi / 2) @ [0, 1, 0], [0, 0, 1], atol=ATOL)
    assert_allclose(rot1(np.pi / 2) @ [0, 0, 1], [0, -1, 0], atol=ATOL)


def test_rotation_axis_is_invariant():
    assert_allclose(rot1(0.8) @ [1, 0, 0], [1, 0, 0], atol=ATOL)
    assert_allclose(rot3(0.8) @ [0, 0, 1], [0, 0, 1], atol=ATOL)


def test_rotations_compose_additively():
    assert_allclose(rot3(0.4) @ rot3(0.9), rot3(1.3), atol=ATOL)
    assert_allclose(rot1(-0.2) @ rot1(1.1), rot1(0.9), atol=ATOL)


# ---------------------------------------------------------------------------
# Perifocal -> inertial
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("Omega", "i", "omega"), ELEMENT_ANGLES)
def test_perifocal_is_orthonormal(Omega, i, omega):
    assert_rotation_matrix(perifocal_to_inertial(Omega, i, omega))


def test_perifocal_random_angles_are_orthonormal():
    for Omega, i, omega in random_angles():
        assert_rotation_matrix(perifocal_to_inertial(Omega, i, omega))


def test_perifocal_planar_orbit_is_rotation_about_z():
    # i = 0: only the longitude of periapsis Omega + omega matters
    assert_allclose(perifocal_to_inertial(0.0, 0.0, 0.8), rot3(0.8), atol=ATOL)
    assert_allclose(perifocal_to_inertial(0.5, 0.0, 0.3), rot3(0.8), atol=ATOL)


@pytest.mark.parametrize(("Omega", "i", "omega"), [*ELEMENT_ANGLES, *random_angles(50, seed=1)])
def test_perifocal_columns_match_closed_form(Omega, i, omega):
    """Independent check of the multiplication order R3(Omega) R1(i) R3(omega)."""
    Q = perifocal_to_inertial(Omega, i, omega)
    sO, cO = np.sin(Omega), np.cos(Omega)
    si, ci = np.sin(i), np.cos(i)
    sw, cw = np.sin(omega), np.cos(omega)

    # first column: unit vector towards periapsis
    p_hat = [cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si]
    # third column: unit vector along angular momentum h
    h_hat = [sO * si, -cO * si, ci]

    assert_allclose(Q[:, 0], p_hat, atol=ATOL)
    assert_allclose(Q[:, 2], h_hat, atol=ATOL)


def test_perifocal_node_line():
    # with omega = 0 the periapsis lies on the ascending node: (cos Omega, sin Omega, 0)
    Omega = 1.3
    Q = perifocal_to_inertial(Omega, 0.6, 0.0)
    assert_allclose(Q[:, 0], [np.cos(Omega), np.sin(Omega), 0.0], atol=ATOL)


def test_perifocal_prograde_and_retrograde_h():
    assert perifocal_to_inertial(0.3, 0.2, 0.1)[2, 2] > 0  # h_z > 0 for i < 90 deg
    assert perifocal_to_inertial(0.3, 2.9, 0.1)[2, 2] < 0  # h_z < 0 for i > 90 deg


# ---------------------------------------------------------------------------
# Equatorial <-> ecliptic
# ---------------------------------------------------------------------------


def test_obliquity_value():
    assert OBLIQUITY_J2000 / DEG == pytest.approx(23.439_291_111, abs=1e-9)


def test_equatorial_ecliptic_are_rotations():
    assert_rotation_matrix(equatorial_to_ecliptic())
    assert_rotation_matrix(ecliptic_to_equatorial())


def test_celestial_pole_in_ecliptic_frame():
    """North celestial pole has ecliptic longitude 90 deg and latitude 90 - eps."""
    eps = OBLIQUITY_J2000
    pole = equatorial_to_ecliptic() @ [0, 0, 1]
    assert_allclose(pole, [0.0, np.sin(eps), np.cos(eps)], atol=ATOL)
    assert_allclose(pole, [0.0, 0.397_777_16, 0.917_482_06], atol=1e-8)


def test_ecliptic_pole_in_equatorial_frame():
    """North ecliptic pole has right ascension 18h (-y) and declination 90 - eps."""
    eps = OBLIQUITY_J2000
    pole = ecliptic_to_equatorial() @ [0, 0, 1]
    assert_allclose(pole, [0.0, -np.sin(eps), np.cos(eps)], atol=ATOL)


def test_vernal_equinox_is_invariant():
    assert_allclose(equatorial_to_ecliptic() @ [1, 0, 0], [1, 0, 0], atol=ATOL)
    assert_allclose(ecliptic_to_equatorial() @ [1, 0, 0], [1, 0, 0], atol=ATOL)


def test_equatorial_ecliptic_are_inverse():
    E = equatorial_to_ecliptic()
    assert_allclose(ecliptic_to_equatorial() @ E, np.eye(3), atol=ATOL)
    assert_allclose(E @ ecliptic_to_equatorial(), np.eye(3), atol=ATOL)
    assert_allclose(ecliptic_to_equatorial(), E.T, atol=ATOL)


def test_rotation_preserves_length():
    r = np.array([1.2e8, -7.5e7, 3.1e7])  # km, heliocentric-like vector
    r_ecl = equatorial_to_ecliptic() @ r
    assert np.linalg.norm(r_ecl) == pytest.approx(np.linalg.norm(r), rel=1e-15)


def test_array_of_vectors_convention():
    """For shape (N, 3) arrays the module docstring prescribes r @ M.T."""
    rng = np.random.default_rng(2)
    r = rng.normal(size=(10, 3))
    E = equatorial_to_ecliptic()
    expected = np.array([E @ row for row in r])
    assert_allclose(r @ E.T, expected, atol=ATOL)


def test_returned_matrices_are_independent():
    """Mutating a returned matrix must not affect later calls."""
    E = equatorial_to_ecliptic()
    E[0, 0] = 42.0
    assert equatorial_to_ecliptic()[0, 0] == pytest.approx(1.0)
