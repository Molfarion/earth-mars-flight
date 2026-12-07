import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.conics import hohmann
from marsflight.constants import A_EARTH, A_MARS, DAY, DEG, MU_EARTH, MU_SUN
from marsflight.kepler import propagate_kepler
from marsflight.lambert import lambert, transfer_angle

# Curtis, Example 5.2: geocentric, 1 hour
CURTIS_R1 = np.array([5000.0, 10000.0, 2100.0])
CURTIS_R2 = np.array([-14600.0, 2500.0, 7000.0])
CURTIS_DT = 3600.0
CURTIS_V1 = np.array([-5.9925, 1.9254, 3.2456])
CURTIS_V2 = np.array([-3.3125, -4.1966, -0.38529])


def planar_pair(angle_deg):
    """Earth-orbit radius on +x, Mars-orbit radius at the given angle (z = 0)."""
    th = angle_deg * DEG
    return np.array([A_EARTH, 0.0, 0.0]), A_MARS * np.array([np.cos(th), np.sin(th), 0.0])


# (angle, days): short and long arcs, type I and II, near 0/180/360 deg
HELIO_CASES = [
    (30.0, 60.0),
    (90.0, 100.0),
    (135.0, 180.0),
    (200.0, 300.0),
    (270.0, 500.0),
    (350.0, 600.0),
    (5.0, 40.0),
]

# Mixed cases: (r1, r2, dt, mu, prograde)
ALL_CASES = [(*planar_pair(a), d * DAY, MU_SUN, True) for a, d in HELIO_CASES] + [
    (CURTIS_R1, CURTIS_R2, CURTIS_DT, MU_EARTH, True),
    (CURTIS_R1, CURTIS_R2, CURTIS_DT, MU_EARTH, False),
    (*planar_pair(90.0), 5 * DAY, MU_SUN, True),  # strongly hyperbolic
    (*planar_pair(120.0), 250 * DAY, MU_SUN, False),  # retrograde heliocentric
    # dtheta > 180 deg and very short: F(-4 pi^2) > 0, the lower bound must expand
    (*planar_pair(270.0), 10 * DAY, MU_SUN, True),
]
ALL_IDS = [f"helio-{a:g}deg-{d:g}d" for a, d in HELIO_CASES] + [
    "curtis-5.2",
    "curtis-5.2-retro",
    "hyperbolic-5d",
    "helio-retro",
    "expand-lower-bound",
]


# ---------------------------------------------------------------------------
# transfer_angle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [10.0, 90.0, 179.0, 181.0, 270.0, 359.0])
def test_transfer_angle_prograde(angle):
    r1, r2 = planar_pair(angle)
    assert transfer_angle(r1, r2) == pytest.approx(angle * DEG, abs=1e-12)


@pytest.mark.parametrize("angle", [10.0, 90.0, 270.0])
def test_transfer_angle_retrograde_is_complement(angle):
    r1, r2 = planar_pair(angle)
    assert transfer_angle(r1, r2, prograde=False) == pytest.approx((360.0 - angle) * DEG)


def test_transfer_angle_returns_float_in_range():
    th = transfer_angle(CURTIS_R1, CURTIS_R2)
    assert isinstance(th, float)
    assert th == pytest.approx(100.2925 * DEG, abs=1e-6)
    assert transfer_angle(CURTIS_R1, CURTIS_R2, prograde=False) == pytest.approx(
        259.7075 * DEG, abs=1e-6
    )


def test_transfer_angle_accepts_lists():
    assert transfer_angle([1.0, 0.0, 0.0], [0.0, 2.0, 0.0]) == pytest.approx(np.pi / 2)


# ---------------------------------------------------------------------------
# lambert: reference solutions
# ---------------------------------------------------------------------------


def test_curtis_example_5_2():
    v1, v2 = lambert(CURTIS_R1, CURTIS_R2, CURTIS_DT, MU_EARTH)
    assert v1.shape == v2.shape == (3,)
    assert_allclose(v1, CURTIS_V1, atol=1e-4)
    assert_allclose(v2, CURTIS_V2, atol=1e-4)


def test_accepts_lists():
    v1, _ = lambert(list(CURTIS_R1), list(CURTIS_R2), CURTIS_DT, MU_EARTH)
    assert_allclose(v1, CURTIS_V1, atol=1e-4)


@pytest.mark.parametrize("angle", [179.9, 180.1])
def test_hohmann_limit(angle):
    """Near 180 deg with the Hohmann time Lambert reproduces Hohmann's v_inf (V1 §10)."""
    h = hohmann(A_EARTH, A_MARS, MU_SUN)
    r1, r2 = planar_pair(angle)
    v1, v2 = lambert(r1, r2, h.tof, MU_SUN)

    th = angle * DEG
    v_earth = np.sqrt(MU_SUN / A_EARTH) * np.array([0.0, 1.0, 0.0])
    v_mars = np.sqrt(MU_SUN / A_MARS) * np.array([-np.sin(th), np.cos(th), 0.0])
    v_inf_dep = np.linalg.norm(v1 - v_earth)
    v_inf_arr = np.linalg.norm(v2 - v_mars)

    assert v_inf_dep == pytest.approx(2.94485, abs=1e-4)
    assert v_inf_arr == pytest.approx(2.64900, abs=1e-4)
    assert v_inf_dep == pytest.approx(h.dv1, abs=1e-3)
    assert v_inf_arr == pytest.approx(h.dv2, abs=1e-3)


@pytest.mark.parametrize("offset", [1e-7, -1e-7, 1e-6])
def test_very_close_to_180_deg(offset):
    """180 deg + 1e-7 rad in a rotated frame: needs the atan2 transfer angle.

    With arccos the angle lost ~0.5 % of its offset from 180 deg, and the total
    dv of the near-Hohmann transfer was off by ~8 m/s.
    """
    h = hohmann(A_EARTH, A_MARS, MU_SUN)
    rot = 2.1  # arbitrary rotation, so the vectors are not on the axes
    th = np.pi + offset
    r1 = A_EARTH * np.array([np.cos(rot), np.sin(rot), 0.0])
    r2 = A_MARS * np.array([np.cos(rot + th), np.sin(rot + th), 0.0])
    assert transfer_angle(r1, r2) - np.pi == pytest.approx(offset, rel=1e-6)

    v1, _ = lambert(r1, r2, h.tof, MU_SUN)
    assert np.linalg.norm(v1) == pytest.approx(h.v1, abs=1e-5)
    # Near 180 deg Lambert is ill-conditioned (v1 is divided by g ~ sin(offset)),
    # so rounding errors grow ~1/offset: closure to ~1e-7 relative (~10 km) is the best
    # one can expect here, and is irrelevant at interplanetary distances.
    r, _ = propagate_kepler(r1, v1, h.tof, MU_SUN)
    assert_allclose(r, r2, rtol=0, atol=1e-7 * A_MARS)


def test_hohmann_limit_velocity_is_tangential():
    """At 179.9 deg the departure velocity is almost along the Earth's motion (+y)."""
    r1, r2 = planar_pair(179.9)
    v1, _ = lambert(r1, r2, hohmann(A_EARTH, A_MARS, MU_SUN).tof, MU_SUN)
    assert abs(v1[0]) / np.linalg.norm(v1) < 1e-2


def test_hyperbolic_short_transfer():
    """90 deg Earth -> Mars orbit in 5 days needs ~631 km/s: hyperbolic, energy > 0."""
    r1, r2 = planar_pair(90.0)
    v1, _ = lambert(r1, r2, 5 * DAY, MU_SUN)
    assert np.linalg.norm(v1) == pytest.approx(631.13, abs=0.01)
    assert np.dot(v1, v1) / 2 - MU_SUN / A_EARTH > 0


def test_planar_input_gives_planar_output():
    r1, r2 = planar_pair(135.0)
    v1, v2 = lambert(r1, r2, 180 * DAY, MU_SUN)
    assert v1[2] == 0.0 and v2[2] == 0.0


# ---------------------------------------------------------------------------
# lambert: properties on many cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("r1, r2, dt, mu, prograde", ALL_CASES, ids=ALL_IDS)
def test_propagation_reaches_target(r1, r2, dt, mu, prograde):
    """Kepler propagation of (r1, v1) for dt lands on (r2, v2)."""
    v1, v2 = lambert(r1, r2, dt, mu, prograde)
    r, v = propagate_kepler(r1, v1, dt, mu)
    assert_allclose(r, r2, rtol=0, atol=1e-9 * np.linalg.norm(r2))
    assert_allclose(v, v2, rtol=0, atol=1e-9 * np.linalg.norm(v2))


@pytest.mark.parametrize("r1, r2, dt, mu, prograde", ALL_CASES, ids=ALL_IDS)
def test_energy_and_angular_momentum_conserved(r1, r2, dt, mu, prograde):
    v1, v2 = lambert(r1, r2, dt, mu, prograde)
    eps1 = v1 @ v1 / 2 - mu / np.linalg.norm(r1)
    eps2 = v2 @ v2 / 2 - mu / np.linalg.norm(r2)
    assert eps1 == pytest.approx(eps2, rel=1e-10, abs=1e-10 * mu / np.linalg.norm(r1))
    h1, h2 = np.cross(r1, v1), np.cross(r2, v2)
    assert_allclose(h1, h2, rtol=0, atol=1e-10 * np.linalg.norm(h1))


@pytest.mark.parametrize("r1, r2, dt, mu, prograde", ALL_CASES, ids=ALL_IDS)
def test_direction_of_motion(r1, r2, dt, mu, prograde):
    v1, _ = lambert(r1, r2, dt, mu, prograde)
    hz = np.cross(r1, v1)[2]
    assert hz > 0 if prograde else hz < 0


@pytest.mark.parametrize("r1, r2, dt, mu, prograde", ALL_CASES, ids=ALL_IDS)
def test_time_reversal(r1, r2, dt, mu, prograde):
    """Flying the same arc backwards: lambert(r2, r1, retro) = (-v2, -v1)."""
    v1, v2 = lambert(r1, r2, dt, mu, prograde)
    w1, w2 = lambert(r2, r1, dt, mu, not prograde)
    assert_allclose(w1, -v2, rtol=1e-9)
    assert_allclose(w2, -v1, rtol=1e-9)


def test_longer_time_means_slower_departure_energy_on_short_arcs():
    """For a fixed 90 deg arc, energy decreases as the allowed time grows (fast -> slow)."""
    r1, r2 = planar_pair(90.0)
    energies = []
    for days in [10, 30, 60, 100, 150]:
        v1, _ = lambert(r1, r2, days * DAY, MU_SUN)
        energies.append(v1 @ v1 / 2 - MU_SUN / A_EARTH)
    assert np.all(np.diff(energies) < 0)


# ---------------------------------------------------------------------------
# lambert: invalid input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dt", [0.0, -100.0])
def test_rejects_nonpositive_time(dt):
    with pytest.raises(ValueError, match="time of flight"):
        lambert(CURTIS_R1, CURTIS_R2, dt, MU_EARTH)


def test_rejects_zero_vector():
    with pytest.raises(ValueError, match="non-zero"):
        lambert(np.zeros(3), CURTIS_R2, CURTIS_DT, MU_EARTH)


@pytest.mark.parametrize("angle", [0.0, 180.0])
def test_rejects_collinear(angle):
    r1, r2 = planar_pair(angle)
    with pytest.raises(ValueError, match="0 or 180"):
        lambert(r1, r2, 200 * DAY, MU_SUN)


def test_rejects_exactly_opposite_vectors():
    """Exactly antiparallel, without rounding from cos/sin of pi."""
    with pytest.raises(ValueError, match="0 or 180"):
        lambert([A_EARTH, 0.0, 0.0], [-A_MARS, 0.0, 0.0], 200 * DAY, MU_SUN)
