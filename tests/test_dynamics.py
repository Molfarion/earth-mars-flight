import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.constants import A_EARTH, AU, MU, MU_EARTH, MU_MARS, MU_SUN, R_PARK_EARTH
from marsflight.dynamics import accel_nbody, accel_two_body, perturbations, rhs
from marsflight.ephemeris.circular import CircularEphemeris

T = 8.48e8  # around the 2026 window, s past J2000
BOTH = ("earth", "mars")


@pytest.fixture(scope="module")
def eph():
    return CircularEphemeris()


def disturbing_function(t, r, eph, bodies):
    """R = sum_j mu_j (1/|r - r_j| - r . r_j / r_j^3); the perturbation is grad R."""
    total = 0.0
    for body in bodies:
        r_j, _ = eph.state(body, t)
        total += MU[body] * (1 / np.linalg.norm(r - r_j) - r @ r_j / np.linalg.norm(r_j) ** 3)
    return total


# ---------------------------------------------------------------------------
# Two-body acceleration
# ---------------------------------------------------------------------------


def test_two_body_magnitude_and_direction():
    r = np.array([AU, 0.0, 0.0])
    a = accel_two_body(r, MU_SUN)
    assert_allclose(a, [-MU_SUN / AU**2, 0.0, 0.0])
    assert np.linalg.norm(a) == pytest.approx(5.93e-6, rel=1e-3)


def test_two_body_points_to_centre():
    r = np.array([1.0e8, -2.0e8, 3.0e7])
    a = accel_two_body(r, MU_SUN)
    assert_allclose(np.cross(a, r), 0.0, atol=1e-20 * np.linalg.norm(r))
    assert a @ r < 0


def test_two_body_accepts_list():
    assert_allclose(accel_two_body([7000.0, 0.0, 0.0], MU_EARTH), [-MU_EARTH / 7000.0**2, 0, 0])


# ---------------------------------------------------------------------------
# Perturbations (direct + indirect terms)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bodies", [("earth",), ("mars",), BOTH])
def test_perturbation_is_gradient_of_disturbing_function(eph, bodies):
    """Independent check of all signs, including the indirect term."""
    r = np.array([0.7 * AU, 1.1 * AU, 0.05 * AU])
    h = 1.0e3  # km
    grad = np.array(
        [
            (
                disturbing_function(T, r + h * e, eph, bodies)
                - disturbing_function(T, r - h * e, eph, bodies)
            )
            / (2 * h)
            for e in np.eye(3)
        ]
    )
    assert_allclose(perturbations(T, r, eph, bodies), grad, rtol=1e-6)


def test_perturbation_vanishes_at_sun(eph):
    """At r = 0 the planet pulls the spacecraft and the Sun equally: no relative acceleration."""
    a = perturbations(T, np.zeros(3), eph, BOTH)
    assert_allclose(a, 0.0, atol=1e-25)


def test_indirect_term_magnitude(eph):
    """Far from Earth only the indirect term mu_E / r_E^2 ~ 1.8e-11 km/s^2 is left... and it
    points away from Earth (the Sun is pulled towards Earth)."""
    r_e, _ = eph.state("earth", T)
    r = -1.0e3 * r_e  # very far on the opposite side: the direct term is negligible
    a = perturbations(T, r, eph, ("earth",))
    assert np.linalg.norm(a) == pytest.approx(MU_EARTH / A_EARTH**2, rel=1e-2)
    assert a @ r_e < 0


def test_near_earth_direct_pull_dominates(eph):
    """On the parking orbit Earth's pull ~9.2e-3 km/s^2 points to Earth."""
    r_e, _ = eph.state("earth", T)
    offset = R_PARK_EARTH * np.array([0.0, 1.0, 0.0])
    a = perturbations(T, r_e + offset, eph, ("earth",))
    assert np.linalg.norm(a) == pytest.approx(MU_EARTH / R_PARK_EARTH**2, rel=1e-6)
    assert a @ offset < 0


def test_near_mars_direct_pull(eph):
    """Direct pull towards Mars plus the small indirect term (~8e-13 km/s^2)."""
    r_m, _ = eph.state("mars", T)
    offset = np.array([5000.0, 0.0, 0.0])
    a = perturbations(T, r_m + offset, eph, ("mars",))
    expected = -MU_MARS * (offset / 5000.0**3 + r_m / np.linalg.norm(r_m) ** 3)
    assert_allclose(a, expected, rtol=1e-12)
    assert a[0] == pytest.approx(-MU_MARS / 5000.0**2, rel=1e-9)


def test_superposition(eph):
    r = np.array([1.2 * AU, -0.3 * AU, 0.0])
    both = perturbations(T, r, eph, BOTH)
    each = perturbations(T, r, eph, ("earth",)) + perturbations(T, r, eph, ("mars",))
    assert_allclose(both, each, rtol=1e-14)


def test_no_bodies_no_perturbation(eph):
    assert_allclose(perturbations(T, np.array([AU, 0, 0]), eph, ()), 0.0)


def test_planet_taken_at_time_t(eph):
    """The perturbation changes with t through the planet's position."""
    r = np.array([1.2 * AU, 0.4 * AU, 0.0])
    a1 = perturbations(T, r, eph, ("mars",))
    a2 = perturbations(T + 30 * 86400, r, eph, ("mars",))
    # the values are ~1e-13 km/s^2: compare relatively (np.allclose has atol = 1e-8)
    assert np.linalg.norm(a2 - a1) > 0.1 * np.linalg.norm(a1)


def test_body_name_case(eph):
    r = np.array([1.2 * AU, 0.4 * AU, 0.0])
    assert_allclose(perturbations(T, r, eph, ("Mars",)), perturbations(T, r, eph, ("mars",)))


def test_unknown_body(eph):
    with pytest.raises(ValueError):
        perturbations(T, np.array([AU, 0, 0]), eph, ("pluto",))


def test_planar_stays_planar(eph):
    r = np.array([1.1 * AU, 0.6 * AU, 0.0])
    assert accel_nbody(T, r, eph, BOTH)[2] == 0.0


# ---------------------------------------------------------------------------
# Full acceleration and right-hand side
# ---------------------------------------------------------------------------


def test_accel_nbody_is_kepler_plus_perturbations(eph):
    r = np.array([1.1 * AU, 0.6 * AU, 0.0])
    assert_allclose(
        accel_nbody(T, r, eph, BOTH),
        accel_two_body(r, MU_SUN) + perturbations(T, r, eph, BOTH),
    )
    assert_allclose(accel_nbody(T, r, eph, ()), accel_two_body(r, MU_SUN))


def test_perturbation_small_in_cruise(eph):
    """Mid-transfer the planets change the acceleration by < 1e-4 relative (V2 §2.2)."""
    r = np.array([-0.5 * AU, 1.1 * AU, 0.0])
    ratio = np.linalg.norm(perturbations(T, r, eph, BOTH)) / np.linalg.norm(
        accel_two_body(r, MU_SUN)
    )
    assert ratio < 1e-4


def test_rhs_level_a_without_ephemeris():
    y = np.array([AU, 0.0, 0.0, 0.0, 29.78, 0.0])
    dy = rhs(0.0, y)
    assert dy.shape == (6,)
    assert_allclose(dy[:3], y[3:])
    assert_allclose(dy[3:], accel_two_body(y[:3], MU_SUN))


def test_rhs_level_b(eph):
    y = np.array([1.1 * AU, 0.6 * AU, 0.0, -15.0, 20.0, 0.0])
    dy = rhs(T, y, eph, BOTH)
    assert_allclose(dy[:3], y[3:])
    assert_allclose(dy[3:], accel_nbody(T, y[:3], eph, BOTH))


def test_rhs_with_solve_ivp():
    """Smoke test: rhs plugs into solve_ivp (one circular orbit, level A)."""
    from scipy.integrate import solve_ivp

    v = np.sqrt(MU_SUN / AU)
    period = 2 * np.pi * AU / v
    sol = solve_ivp(rhs, (0, period), [AU, 0, 0, 0, v, 0], method="DOP853", rtol=1e-11, atol=1e-3)
    assert_allclose(sol.y[:3, -1], [AU, 0, 0], atol=10.0)
