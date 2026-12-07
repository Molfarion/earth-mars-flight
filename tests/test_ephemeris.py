from datetime import datetime

import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.constants import A_EARTH, A_MARS, AU, DAY, DEG, JULIAN_CENTURY, MU_SUN
from marsflight.ephemeris.base import Ephemeris, check_body
from marsflight.ephemeris.circular import CircularEphemeris
from marsflight.ephemeris.de440 import DEFAULT_KERNEL, DE440Ephemeris
from marsflight.ephemeris.standish import T_MAX, T_MIN, StandishEphemeris
from marsflight.kepler import (
    OrbitalElements,
    elements_to_state,
    solve_kepler,
    true_from_eccentric,
    wrap_pi,
)
from marsflight.timeutil import t_from_datetime

# ---------------------------------------------------------------------------
# Contract shared by all ephemerides.
# DE440 tests need data/kernels/de440s.bsp (not in the repository, nor in CI).
# ---------------------------------------------------------------------------

needs_kernel = pytest.mark.skipif(
    not DEFAULT_KERNEL.exists(), reason="data/kernels/de440s.bsp not downloaded"
)

EPHEMERIDES = {
    "circular": CircularEphemeris,
    "standish": StandishEphemeris,
    "de440": DE440Ephemeris,
}

# Times from 2000 to ~2031 and some before J2000, seconds past J2000
TIMES = np.array([-3.0e8, -1.0, 0.0, 1.0, 1.0e7, 8.5e8, 9.8e8])


@pytest.fixture(
    params=[
        pytest.param(name, marks=needs_kernel) if name == "de440" else name for name in EPHEMERIDES
    ],
    ids=list(EPHEMERIDES),
)
def eph(request):
    instance = EPHEMERIDES[request.param]()
    yield instance
    if hasattr(instance, "close"):
        instance.close()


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
            # relative to |v|, not per component: a near-zero component (Earth's z)
            # only carries the round-off of r ~ 1e8 km
            fd = (r_plus - r_minus) / (2 * h)
            assert np.linalg.norm(fd - v) < 1e-7 * np.linalg.norm(v)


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


# ---------------------------------------------------------------------------
# StandishEphemeris
# ---------------------------------------------------------------------------

STANDISH_TABLE = {  # Table 1 of Standish, J2000 values: a [AU], e, I, L, varpi, Omega [deg]
    "earth": (1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0),
    "mars": (1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891),
}
DECADE = np.linspace(
    t_from_datetime(datetime(2020, 1, 1)), t_from_datetime(datetime(2030, 1, 1)), 2001
)


@pytest.mark.parametrize("body", ["earth", "mars"])
def test_standish_elements_at_j2000(body):
    el = StandishEphemeris().elements(body, 0.0)
    a, e, inc, L, varpi, Omega = STANDISH_TABLE[body]
    assert el["a"] == pytest.approx(a * AU, rel=1e-15)
    assert el["e"] == e
    assert el["I"] == pytest.approx(inc * DEG)
    assert el["L"] == pytest.approx(L * DEG)
    assert el["omega"] == pytest.approx((varpi - Omega) * DEG)
    assert el["M"] == pytest.approx(wrap_pi((L - varpi) * DEG))


def test_standish_elements_linear_in_time():
    eph = StandishEphemeris()
    century = JULIAN_CENTURY * DAY
    e0 = eph.elements("mars", 0.0)
    e1 = eph.elements("mars", 0.25 * century)
    assert (e1["L"] - e0["L"]) / DEG == pytest.approx(0.25 * 19140.30268499)
    assert (e1["Omega"] - e0["Omega"]) / DEG == pytest.approx(0.25 * -0.29257343)


@pytest.mark.parametrize("body", ["earth", "mars"])
def test_standish_position_matches_kepler_module(body):
    """Independent path: kepler.elements_to_state from the same mean elements."""
    eph = StandishEphemeris()
    for t in (0.0, 8.48e8, -2.0e9):
        el = eph.elements(body, t)
        nu = true_from_eccentric(solve_kepler(el["M"], el["e"]), el["e"])
        oe = OrbitalElements(el["a"], el["e"], el["I"], el["Omega"], el["omega"], nu)
        r_ref, _ = elements_to_state(oe, MU_SUN)
        r, _ = eph.state(body, t)
        assert_allclose(r, r_ref, rtol=1e-12)


@pytest.mark.parametrize("body", ["earth", "mars"])
def test_standish_distance_between_apsides(body):
    eph = StandishEphemeris()
    el = eph.elements(body, DECADE)  # a and e drift since J2000: take them at the date
    dist = np.linalg.norm(eph.state(body, DECADE)[0], axis=1)
    q, big_q = el["a"] * (1 - el["e"]), el["a"] * (1 + el["e"])
    assert np.all(dist >= q * (1 - 1e-12)) and np.all(dist <= big_q * (1 + 1e-12))
    # over a decade both apsides are reached (grid step ~1.8 days)
    assert dist.min() == pytest.approx(q.min(), rel=1e-5)
    assert dist.max() == pytest.approx(big_q.max(), rel=1e-5)


def test_standish_earth_perihelion_early_january():
    """The EMB passes perihelion on 2-5 January every year."""
    eph = StandishEphemeris()
    ts = np.linspace(
        t_from_datetime(datetime(2026, 6, 1)), t_from_datetime(datetime(2027, 6, 1)), 8761
    )
    t_min = ts[np.argmin(np.linalg.norm(eph.state("earth", ts)[0], axis=1))]
    assert abs(t_min - t_from_datetime(datetime(2027, 1, 3, 12))) < 2.5 * DAY


def test_standish_mars_inclination():
    """Mars rises up to a sin(I) ~ 0.05 AU above the ecliptic. The EMB leaves the J2000
    ecliptic only by I(T) = -0.013 deg/century: < 1e-4 AU in the 2020s."""
    eph = StandishEphemeris()
    z_m = eph.state("mars", DECADE)[0][:, 2] / AU
    z_e = eph.state("earth", DECADE)[0][:, 2] / AU
    assert np.abs(z_m).max() == pytest.approx(1.6 * np.sin(1.849 * DEG), rel=0.1)
    assert np.abs(z_e).max() < 1e-4


@pytest.mark.parametrize("body", ["earth", "mars"])
def test_standish_mean_longitude_matches_circular_model(body):
    """At J2000 the circle of V1 starts at Standish's mean longitude; the true
    longitude differs by the equation of the centre (up to 2e for Mars, ~10.7 deg)."""
    r, _ = StandishEphemeris().state(body, 0.0)
    lam_true = np.arctan2(r[1], r[0])
    lam_mean = CircularEphemeris().mean_longitude(body, 0.0)
    e = STANDISH_TABLE[body][1]
    assert abs(wrap_pi(lam_true - lam_mean)) < 2.1 * e


def test_standish_mean_motion_close_to_kepler():
    """The table's mean motion vs sqrt(mu_sun/a^3): ~3e-6 apart for the EMB (its mass)."""
    eph = StandishEphemeris()
    for body, tol in (("earth", 5e-6), ("mars", 2e-6)):
        a = STANDISH_TABLE[body][0] * AU
        assert eph.mean_motion(body) == pytest.approx(np.sqrt(MU_SUN / a**3), rel=tol)


def test_standish_velocity_includes_orbit_rotation():
    """Tight derivative check: 1e-8 needs the precession and e/a drift terms."""
    eph = StandishEphemeris()
    h = 600.0
    for body in eph.bodies:
        for t in (8.48e8, -3.0e9):
            r_p, _ = eph.state(body, t + h)
            r_m, _ = eph.state(body, t - h)
            _, v = eph.state(body, t)
            assert_allclose((r_p - r_m) / (2 * h), v, rtol=1e-8)


@pytest.mark.parametrize("t", [T_MIN - DAY, T_MAX + DAY, np.array([0.0, T_MAX + DAY])])
def test_standish_outside_validity(t):
    with pytest.raises(ValueError, match="1800-2050"):
        StandishEphemeris().state("mars", t)


def test_standish_validity_limits():
    assert t_from_datetime(datetime(1800, 1, 1)) == T_MIN
    StandishEphemeris().state("earth", np.array([T_MIN, T_MAX]))


# ---------------------------------------------------------------------------
# DE440Ephemeris
# ---------------------------------------------------------------------------

ARCSEC = DEG / 3600
# Nominal errors of Standish Table 1 (1800-2050), https://ssd.jpl.nasa.gov/planets/approx_pos.html:
# heliocentric longitude, latitude [arcsec], distance [km]
STANDISH_NOMINAL_ERROR = {"earth": (20.0, 8.0, 6000.0), "mars": (40.0, 2.0, 25000.0)}


@pytest.fixture(scope="module")
def de440():
    if not DEFAULT_KERNEL.exists():
        pytest.skip("data/kernels/de440s.bsp not downloaded")
    with DE440Ephemeris() as eph:
        yield eph


def _lon_lat_dist(r):
    dist = np.linalg.norm(r, axis=-1)
    return np.arctan2(r[..., 1], r[..., 0]), np.arcsin(r[..., 2] / dist), dist


@pytest.mark.parametrize("body", ["earth", "mars"])
def test_de440_standish_within_nominal_errors(de440, body):
    """RMS of Standish - DE440 over 2020-2031 below JPL's nominal errors, maxima below 2x.

    Measured: EMB 9.4" / 0.8" / 3 200 km RMS, Mars 28" / 0.7" / 14 500 km.
    A wrong ICRF -> ecliptic rotation would give ~0.4 AU, a missing Sun offset ~1e6 km.
    """
    ts = np.linspace(
        t_from_datetime(datetime(2020, 1, 1)), t_from_datetime(datetime(2031, 1, 1)), 4001
    )
    lon_d, lat_d, rho_d = _lon_lat_dist(de440.state(body, ts)[0])
    lon_s, lat_s, rho_s = _lon_lat_dist(StandishEphemeris().state(body, ts)[0])
    errors = (wrap_pi(lon_s - lon_d) / ARCSEC, (lat_s - lat_d) / ARCSEC, rho_s - rho_d)
    for err, nominal in zip(errors, STANDISH_NOMINAL_ERROR[body], strict=True):
        assert np.sqrt(np.mean(err**2)) < nominal
        assert np.abs(err).max() < 2 * nominal


def test_de440_frame_is_ecliptic(de440):
    """In the ecliptic frame the EMB stays within 1e-4 AU of z = 0 (in ICRF: up to 0.4 AU)."""
    ts = np.linspace(
        t_from_datetime(datetime(2020, 1, 1)), t_from_datetime(datetime(2031, 1, 1)), 2001
    )
    r, _ = de440.state("earth", ts)
    assert np.abs(r[:, 2]).max() < 1e-4 * AU
    assert np.linalg.norm(r, axis=1).min() == pytest.approx(0.983 * AU, rel=2e-3)  # perihelion


def test_de440_heliocentric_not_barycentric(de440):
    """The Sun is the origin: the EMB-Sun distance obeys the orbit, not the SSB offset."""
    r, v = de440.state("earth", 0.0)
    energy = v @ v / 2 - (MU_SUN + 4.03e5) / np.linalg.norm(r)  # Sun + Earth-Moon
    a = -(MU_SUN + 4.03e5) / (2 * energy)
    assert a == pytest.approx(STANDISH_TABLE["earth"][0] * AU, rel=1e-4)


def test_de440_velocity_precise_time(de440):
    """Two-part dates keep sub-millisecond time: a 1 s step matches the velocity to 1e-6."""
    t = 8.48e8
    r0, v0 = de440.state("mars", t)
    r1, _ = de440.state("mars", t + 1.0)
    assert_allclose(r1 - r0, v0 * 1.0, rtol=1e-6)


def test_de440_other_planets(de440):
    r, _ = de440.state("jupiter", 8.48e8)
    assert 4.9 * AU < np.linalg.norm(r) < 5.5 * AU
    assert set(de440.bodies) >= {"venus", "jupiter", "saturn"}


@pytest.mark.parametrize("year", [1800, 2200])
def test_de440_outside_kernel(de440, year):
    with pytest.raises(ValueError, match="does not cover"):
        de440.state("mars", t_from_datetime(datetime(year, 1, 1)))


def test_de440_missing_kernel(tmp_path):
    with pytest.raises(FileNotFoundError, match="naif.jpl.nasa.gov"):
        DE440Ephemeris(tmp_path / "missing.bsp")


@needs_kernel
def test_de440_close_releases_file(tmp_path):
    """After close() the kernel file can be deleted (Windows keeps open files locked)."""
    copy = tmp_path / "copy.bsp"
    copy.write_bytes(DEFAULT_KERNEL.read_bytes())
    with DE440Ephemeris(copy) as eph:
        eph.state("earth", 0.0)
    copy.unlink()
    assert not copy.exists()
