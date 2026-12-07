from datetime import datetime

import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.constants import A_EARTH, A_MARS, DAY, DEG, MU_SUN
from marsflight.ephemeris.base import Ephemeris, check_body
from marsflight.ephemeris.circular import CircularEphemeris
from marsflight.kepler import wrap_pi
from marsflight.timeutil import t_from_datetime

# ---------------------------------------------------------------------------
# Contract shared by all ephemerides.
# Add StandishEphemeris / DE440Ephemeris factories here in stages 5 and 6.
# ---------------------------------------------------------------------------

EPHEMERIDES = {
    "circular": CircularEphemeris,
}

# Times from 2000 to ~2031 and some before J2000, seconds past J2000
TIMES = np.array([-3.0e8, -1.0, 0.0, 1.0, 1.0e7, 8.5e8, 9.8e8])


@pytest.fixture(params=list(EPHEMERIDES), ids=list(EPHEMERIDES))
def eph(request):
    return EPHEMERIDES[request.param]()


def test_check_body_normalises_case():
    assert check_body("Mars", ("earth", "mars")) == "mars"


def test_check_body_unknown_lists_available():
    with pytest.raises(ValueError, match="available"):
        check_body("pluto", ("earth", "mars"))


def test_satisfies_protocol(eph):
    assert isinstance(eph, Ephemeris)
    assert {"earth", "mars"} <= set(eph.bodies)


def test_scalar_time_shape(eph):
    for body in eph.bodies:
        r, v = eph.state(body, 0.0)
        assert r.shape == (3,)
        assert v.shape == (3,)


@pytest.mark.parametrize("t", [TIMES, list(TIMES)], ids=["ndarray", "list"])
def test_array_time_shape(eph, t):
    r, v = eph.state("mars", t)
    assert r.shape == (len(TIMES), 3)
    assert v.shape == (len(TIMES), 3)


def test_array_matches_scalar_calls(eph):
    for body in eph.bodies:
        r_arr, v_arr = eph.state(body, TIMES)
        for k, t in enumerate(TIMES):
            r, v = eph.state(body, t)
            assert_allclose(r_arr[k], r, rtol=0, atol=1e-6)
            assert_allclose(v_arr[k], v, rtol=0, atol=1e-12)


def test_finite_and_plausible(eph):
    for body in eph.bodies:
        r, v = eph.state(body, TIMES)
        assert np.all(np.isfinite(r)) and np.all(np.isfinite(v))
        dist = np.linalg.norm(r, axis=-1)
        assert np.all(dist > 0.3 * A_EARTH) and np.all(dist < 40 * A_EARTH)


def test_body_name_case_insensitive(eph):
    r1, v1 = eph.state("mars", 1.0e7)
    r2, v2 = eph.state("MARS", 1.0e7)
    assert_allclose(r1, r2)
    assert_allclose(v1, v2)


@pytest.mark.parametrize("body", ["pluto", "", "marz"])
def test_unknown_body_raises(eph, body):
    with pytest.raises(ValueError):
        eph.state(body, 0.0)


def test_velocity_is_derivative_of_position(eph):
    """v(t) agrees with a central finite difference of r(t)."""
    h = 60.0  # s
    for body in eph.bodies:
        for t in TIMES:
            r_plus, _ = eph.state(body, t + h)
            r_minus, _ = eph.state(body, t - h)
            _, v = eph.state(body, t)
            assert_allclose((r_plus - r_minus) / (2 * h), v, rtol=1e-7)


def test_prograde_motion(eph):
    """Planets move counterclockwise seen from the ecliptic north pole."""
    for body in eph.bodies:
        r, v = eph.state(body, TIMES)
        assert np.all(np.cross(r, v)[:, 2] > 0)


# ---------------------------------------------------------------------------
# CircularEphemeris
# ---------------------------------------------------------------------------

RADII = {"earth": A_EARTH, "mars": A_MARS}


@pytest.mark.parametrize("body", ["earth", "mars"])
def test_circular_geometry(body):
    """|r| = a, |v| = sqrt(mu/a), z = 0, r perpendicular to v."""
    r, v = CircularEphemeris().state(body, TIMES)
    a = RADII[body]
    assert_allclose(np.linalg.norm(r, axis=1), a, rtol=1e-14)
    assert_allclose(np.linalg.norm(v, axis=1), np.sqrt(MU_SUN / a), rtol=1e-14)
    assert np.all(r[:, 2] == 0.0) and np.all(v[:, 2] == 0.0)
    assert_allclose(np.einsum("ij,ij->i", r, v) / (a * np.sqrt(MU_SUN / a)), 0.0, atol=1e-14)


def test_circular_reference_values():
    """Speeds, periods and phase rate from MODEL-V1-ANALYTIC.md §2."""
    eph = CircularEphemeris()
    _, v_e = eph.state("earth", 0.0)
    _, v_m = eph.state("mars", 0.0)
    assert np.linalg.norm(v_e) == pytest.approx(29.78, abs=0.005)
    assert np.linalg.norm(v_m) == pytest.approx(24.13, abs=0.005)

    n_e, n_m = eph.mean_motion("earth"), eph.mean_motion("mars")
    assert 2 * np.pi / n_e / DAY == pytest.approx(365.26, abs=0.005)
    assert 2 * np.pi / n_m / DAY == pytest.approx(686.99, abs=0.005)
    assert (n_m - n_e) * DAY / DEG == pytest.approx(-0.4616, abs=1e-4)
    assert 2 * np.pi / (n_e - n_m) / DAY == pytest.approx(779.9, abs=0.05)


@pytest.mark.parametrize("body", ["earth", "mars"])
def test_circular_full_period_returns(body):
    eph = CircularEphemeris()
    period = 2 * np.pi / eph.mean_motion(body)
    for t in TIMES:
        r0, v0 = eph.state(body, t)
        r1, v1 = eph.state(body, t + period)
        assert_allclose(r1, r0, rtol=0, atol=1e-6 * RADII[body])
        assert_allclose(v1, v0, rtol=0, atol=1e-9)


@pytest.mark.parametrize("body", ["earth", "mars"])
def test_circular_half_period_opposite(body):
    eph = CircularEphemeris()
    half = np.pi / eph.mean_motion(body)
    r0, v0 = eph.state(body, 1.0e7)
    r1, v1 = eph.state(body, 1.0e7 + half)
    assert_allclose(r1, -r0, rtol=0, atol=1e-6 * RADII[body])
    assert_allclose(v1, -v0, rtol=0, atol=1e-9)


def test_circular_default_longitudes_at_j2000():
    """At J2000 the planets sit at the Standish mean longitudes L0."""
    eph = CircularEphemeris()
    for body, L0 in [("earth", 100.46457166), ("mars", -4.55343205)]:
        r, _ = eph.state(body, 0.0)
        assert np.arctan2(r[1], r[0]) == pytest.approx(L0 * DEG, abs=1e-12)
        assert eph.mean_longitude(body, 0.0) == pytest.approx(L0 * DEG, abs=1e-15)


def test_circular_mean_longitude_linear():
    eph = CircularEphemeris()
    t = np.array([0.0, 1.0e6, 5.0e8])
    lam = eph.mean_longitude("mars", t)
    assert lam.shape == t.shape
    assert_allclose(np.diff(lam) / np.diff(t), eph.mean_motion("mars"), rtol=1e-12)


def test_circular_custom_phase():
    """lambda0 sets the initial longitude at t_ref; other bodies keep defaults."""
    t_ref = 8.0e8
    eph = CircularEphemeris(lambda0={"Mars": 0.5}, t_ref=t_ref)
    r, _ = eph.state("mars", t_ref)
    assert_allclose(r, A_MARS * np.array([np.cos(0.5), np.sin(0.5), 0.0]), atol=1e-4)
    assert eph.mean_longitude("earth", t_ref) == pytest.approx(100.46457166 * DEG)


def test_circular_custom_phase_unknown_body():
    with pytest.raises(ValueError):
        CircularEphemeris(lambda0={"venus": 0.0})


def test_circular_hohmann_window_2026():
    """The phase angle equals phi_H ~ 44.3 deg around 16.11.2026 (V1 §2.2, §3)."""
    eph = CircularEphemeris()
    t = t_from_datetime(datetime(2026, 11, 16))
    phase = wrap_pi(eph.mean_longitude("mars", t) - eph.mean_longitude("earth", t))
    phi_h = np.pi * (1 - ((A_EARTH + A_MARS) / (2 * A_MARS)) ** 1.5)
    assert phi_h / DEG == pytest.approx(44.3, abs=0.05)
    # 1 day of phase drift = 0.46 deg
    assert phase / DEG == pytest.approx(phi_h / DEG, abs=0.46)
