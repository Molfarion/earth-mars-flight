import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.constants import DEG
from marsflight.kepler import (
    OrbitalElements,
    eccentric_from_true,
    elements_to_state,
    mean_motion,
    period,
    propagate_kepler,
    solve_kepler,
    state_to_elements,
    stumpff_c,
    stumpff_s,
    true_from_eccentric,
    wrap_2pi,
    wrap_pi,
)

MU_EARTH_BOOK = 398_600.0  # value used in Curtis' examples
MU = 398_600.4418

ECCENTRICITIES = [0.0, 0.1, 0.5, 0.9, 0.99, 0.999]

# (a, e, i, Omega, omega, nu): non-degenerate ellipses and hyperbolas
ORBITS = [
    OrbitalElements(7_000.0, 0.01, 0.9, 0.3, 1.2, 0.4),  # near-circular LEO
    OrbitalElements(26_600.0, 0.74, 63.4 * DEG, 4.0, 270 * DEG, 2.0),  # Molniya-like
    OrbitalElements(12_000.0, 0.4, 150 * DEG, 5.5, 0.2, 3.5),  # retrograde
    OrbitalElements(42_164.0, 0.2, 90 * DEG, 1.0, 2.0, 5.9),  # polar
    OrbitalElements(-20_000.0, 1.3, 0.5, 2.0, 3.0, 0.8),  # hyperbola
    OrbitalElements(-8_000.0, 3.0, 2.0, 0.1, 4.0, -1.0 % (2 * np.pi)),  # hyperbola
]

# degenerate orbits: undefined angles follow the documented conventions
DEGENERATE_ORBITS = [
    OrbitalElements(7_000.0, 0.0, 0.0, 0.0, 0.0, 1.0),  # circular equatorial
    OrbitalElements(7_000.0, 0.0, np.pi, 0.0, 0.0, 1.0),  # circular equatorial retrograde
    OrbitalElements(7_000.0, 0.0, 0.5, 1.0, 0.0, 2.0),  # circular inclined
    OrbitalElements(7_000.0, 0.3, 0.0, 0.0, 1.2, 2.0),  # elliptic equatorial
    OrbitalElements(7_000.0, 0.3, np.pi, 0.0, 1.2, 2.0),  # elliptic equatorial retrograde
    OrbitalElements(-8_000.0, 1.8, 0.0, 0.0, 0.4, 0.5),  # hyperbolic equatorial
]


def angle_diff(a, b):
    """Smallest difference between two angles."""
    return abs(wrap_pi(a - b))


def assert_elements_close(actual, expected, rtol=1e-10, atol=1e-10):
    assert actual.a == pytest.approx(expected.a, rel=rtol)
    assert actual.e == pytest.approx(expected.e, abs=atol)
    assert actual.i == pytest.approx(expected.i, abs=atol)
    for name in ("Omega", "omega", "nu"):
        assert angle_diff(getattr(actual, name), getattr(expected, name)) < atol, name


def energy(r, v, mu):
    return np.dot(v, v) / 2 - mu / np.linalg.norm(r)


def random_orbits(n, seed):
    """Random ellipses and hyperbolas (true anomaly kept away from the asymptotes)."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        if rng.random() < 0.5:
            e = rng.uniform(0.0, 0.95)
            a = rng.uniform(6_600, 60_000)
            nu_max = np.pi
        else:
            e = rng.uniform(1.05, 4.0)
            a = -rng.uniform(6_600, 60_000)
            nu_max = np.arccos(-1 / e) - 0.3
        yield OrbitalElements(
            a,
            e,
            rng.uniform(0, np.pi),
            rng.uniform(0, 2 * np.pi),
            rng.uniform(0, 2 * np.pi),
            wrap_2pi(rng.uniform(-nu_max, nu_max)),
        )


# ---------------------------------------------------------------------------
# Angles
# ---------------------------------------------------------------------------


def test_wrap_2pi():
    assert wrap_2pi(0.5) == pytest.approx(0.5)
    assert wrap_2pi(-0.5) == pytest.approx(2 * np.pi - 0.5)
    assert wrap_2pi(7.0) == pytest.approx(7.0 - 2 * np.pi)
    assert wrap_2pi(2 * np.pi) == pytest.approx(0.0)


def test_wrap_pi():
    assert wrap_pi(0.5) == pytest.approx(0.5)
    assert wrap_pi(4.0) == pytest.approx(4.0 - 2 * np.pi)
    assert wrap_pi(-4.0) == pytest.approx(-4.0 + 2 * np.pi)
    assert wrap_pi(np.pi) == pytest.approx(-np.pi)


def test_wrap_accepts_arrays():
    x = np.array([-7.0, 0.0, 7.0])
    assert np.all((wrap_2pi(x) >= 0) & (wrap_2pi(x) < 2 * np.pi))
    assert np.all((wrap_pi(x) >= -np.pi) & (wrap_pi(x) < np.pi))


# ---------------------------------------------------------------------------
# Kepler's equation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("e", ECCENTRICITIES)
def test_solve_kepler_residual_on_grid(e):
    M = np.linspace(-np.pi, np.pi, 2001)
    E = solve_kepler(M, e)
    residual = wrap_pi(E - e * np.sin(E) - M)
    assert np.max(np.abs(residual)) < 1e-12


def test_solve_kepler_reference_value():
    # E - 0.1 sin E = 1  ->  E = 1.08859775239789...
    assert solve_kepler(1.0, 0.1) == pytest.approx(1.088_597_752_397_9, abs=1e-12)


def test_solve_kepler_circular_orbit_is_identity():
    M = np.linspace(-3, 3, 13)
    assert_allclose(solve_kepler(M, 0.0), M, atol=1e-15)


def test_solve_kepler_reduces_mean_anomaly():
    assert solve_kepler(7.0, 0.0) == pytest.approx(7.0 - 2 * np.pi, abs=1e-15)
    assert solve_kepler(0.0, 0.9) == 0.0


def test_solve_kepler_scalar_returns_float():
    assert isinstance(solve_kepler(1.0, 0.3), float)


def test_solve_kepler_broadcasting():
    M = np.linspace(-3, 3, 5)[:, None]
    e = np.array([0.1, 0.5, 0.9])[None, :]
    E = solve_kepler(M, e)
    assert E.shape == (5, 3)
    assert np.max(np.abs(E - e * np.sin(E) - M)) < 1e-12


def test_solve_kepler_random_large_mean_anomalies():
    rng = np.random.default_rng(0)
    M = rng.uniform(-50, 50, 10_000)
    e = rng.uniform(0, 0.99, 10_000)
    E = solve_kepler(M, e)
    assert np.max(np.abs(wrap_pi(E - e * np.sin(E) - M))) < 1e-12


@pytest.mark.parametrize("e", [-0.1, 1.0, 1.5])
def test_solve_kepler_rejects_non_elliptic(e):
    with pytest.raises(ValueError):
        solve_kepler(1.0, e)


def test_solve_kepler_reports_non_convergence():
    with pytest.raises(RuntimeError):
        solve_kepler(2.0, 0.99, num_iterations=1)


@pytest.mark.parametrize("e", [0.0, 0.3, 0.9, 0.99])
def test_anomaly_conversions_are_inverse(e):
    angles = np.linspace(-np.pi + 1e-6, np.pi - 1e-6, 101)
    assert_allclose(eccentric_from_true(true_from_eccentric(angles, e), e), angles, atol=1e-12)
    assert_allclose(true_from_eccentric(eccentric_from_true(angles, e), e), angles, atol=1e-12)


def test_anomalies_coincide_at_apsides_and_for_circle():
    assert true_from_eccentric(0.0, 0.7) == 0.0
    assert true_from_eccentric(np.pi, 0.7) == pytest.approx(np.pi)
    assert true_from_eccentric(1.3, 0.0) == pytest.approx(1.3)


def test_true_anomaly_leads_eccentric_anomaly():
    # 0 < E < pi  =>  nu > E for e > 0 (the satellite is ahead of the auxiliary circle)
    assert true_from_eccentric(1.0, 0.5) > 1.0


def test_period_and_mean_motion():
    a = 42_164.0  # geostationary radius, km
    assert period(a, MU) == pytest.approx(86_164.1, rel=1e-5)  # one sidereal day
    assert mean_motion(a, MU) * period(a, MU) == pytest.approx(2 * np.pi)


# ---------------------------------------------------------------------------
# Elements <-> state
# ---------------------------------------------------------------------------


def test_state_to_elements_curtis_example_4_3():
    r = [-6_045.0, -3_490.0, 2_500.0]
    v = [-3.457, 6.618, 2.533]
    el = state_to_elements(r, v, MU_EARTH_BOOK)
    h = np.linalg.norm(np.cross(r, v))

    assert h == pytest.approx(58_310, abs=5)
    assert el.e == pytest.approx(0.1712, abs=1e-4)
    assert el.i / DEG == pytest.approx(153.2, abs=0.1)
    assert el.Omega / DEG == pytest.approx(255.3, abs=0.1)
    assert el.omega / DEG == pytest.approx(20.07, abs=0.01)
    assert el.nu / DEG == pytest.approx(28.45, abs=0.01)


def test_elements_to_state_curtis_example_4_3_inverse():
    el = state_to_elements([-6_045.0, -3_490.0, 2_500.0], [-3.457, 6.618, 2.533], MU_EARTH_BOOK)
    r, v = elements_to_state(el, MU_EARTH_BOOK)
    assert_allclose(r, [-6_045.0, -3_490.0, 2_500.0], rtol=1e-12)
    assert_allclose(v, [-3.457, 6.618, 2.533], rtol=1e-12)


@pytest.mark.parametrize("el", ORBITS)
def test_elements_round_trip(el):
    r, v = elements_to_state(el, MU)
    assert_elements_close(state_to_elements(r, v, MU), el)


def test_elements_round_trip_random():
    for el in random_orbits(500, seed=1):
        r, v = elements_to_state(el, MU)
        assert_elements_close(state_to_elements(r, v, MU), el, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("el", DEGENERATE_ORBITS)
def test_degenerate_orbits_state_round_trip(el):
    r, v = elements_to_state(el, MU)
    el2 = state_to_elements(r, v, MU)
    assert not any(np.isnan(x) for x in vars(el2).values())
    r2, v2 = elements_to_state(el2, MU)
    assert_allclose(r2, r, rtol=1e-12, atol=1e-9)
    assert_allclose(v2, v, rtol=1e-12, atol=1e-12)


def test_circular_equatorial_conventions():
    # circular equatorial orbit: Omega = omega = 0 and nu is the true longitude
    r = [0.0, 7_000.0, 0.0]
    v = [-np.sqrt(MU / 7_000.0), 0.0, 0.0]
    el = state_to_elements(r, v, MU)
    assert el.e < 1e-12
    assert el.i == pytest.approx(0.0)
    assert el.Omega == 0.0
    assert el.omega == 0.0
    assert el.nu == pytest.approx(np.pi / 2)


def test_circular_inclined_conventions():
    # circular inclined orbit: omega = 0, nu is the argument of latitude
    el = OrbitalElements(7_000.0, 0.0, 0.5, 1.0, 0.0, 2.0)
    el2 = state_to_elements(*elements_to_state(el, MU), MU)
    assert el2.omega == 0.0
    assert el2.Omega == pytest.approx(1.0)
    assert el2.nu == pytest.approx(2.0)


def test_circular_orbit_speed_and_geometry():
    el = OrbitalElements(7_000.0, 0.0, 0.7, 0.2, 0.0, 1.1)
    r, v = elements_to_state(el, MU)
    assert np.linalg.norm(r) == pytest.approx(7_000.0)
    assert np.linalg.norm(v) == pytest.approx(np.sqrt(MU / 7_000.0))
    assert np.dot(r, v) == pytest.approx(0.0, abs=1e-9)


def test_periapsis_geometry():
    el = OrbitalElements(10_000.0, 0.3, 0.4, 0.5, 0.6, 0.0)
    r, v = elements_to_state(el, MU)
    assert np.linalg.norm(r) == pytest.approx(el.a * (1 - el.e))
    assert np.dot(r, v) == pytest.approx(0.0, abs=1e-9)  # r perpendicular to v at periapsis
    assert np.linalg.norm(v) == pytest.approx(np.sqrt(MU * (1 + el.e) / (el.a * (1 - el.e))))


def test_hyperbola_has_negative_semimajor_axis():
    r = [7_000.0, 0.0, 0.0]
    v = [0.0, 12.0, 0.0]  # above escape speed (~10.7 km/s)
    el = state_to_elements(r, v, MU)
    assert el.a < 0
    assert el.e > 1


def test_elements_to_state_rejects_invalid_elements():
    with pytest.raises(ValueError, match="semi-latus rectum"):
        elements_to_state(OrbitalElements(7_000.0, 1.5, 0, 0, 0, 0), MU)  # hyperbola with a > 0
    with pytest.raises(ValueError, match="asymptotes"):
        elements_to_state(OrbitalElements(-7_000.0, 1.5, 0, 0, 0, 2.5), MU)


def test_state_to_elements_rejects_rectilinear_and_parabolic():
    with pytest.raises(ValueError, match="rectilinear"):
        state_to_elements([7_000.0, 0, 0], [1.0, 0, 0], MU)
    v_escape = np.sqrt(2 * MU / 7_000.0)
    with pytest.raises(ValueError, match="parabolic"):
        state_to_elements([7_000.0, 0, 0], [0, v_escape, 0], MU)


def test_state_to_elements_accepts_lists_and_returns_floats():
    el = state_to_elements([7_000.0, 0, 0], [0, 7.5, 1.0], MU)
    assert all(type(x) is float for x in vars(el).values())


# ---------------------------------------------------------------------------
# Stumpff functions
# ---------------------------------------------------------------------------


def test_stumpff_at_zero():
    assert stumpff_c(0.0) == 0.5
    assert stumpff_s(0.0) == pytest.approx(1 / 6, abs=1e-17)


@pytest.mark.parametrize("z", [4.0, 25.0, 0.5, 100.0])
def test_stumpff_elliptic_closed_form(z):
    x = np.sqrt(z)
    assert stumpff_c(z) == pytest.approx((1 - np.cos(x)) / z, rel=1e-14)
    assert stumpff_s(z) == pytest.approx((x - np.sin(x)) / x**3, rel=1e-14)


@pytest.mark.parametrize("z", [-4.0, -25.0, -0.5, -100.0])
def test_stumpff_hyperbolic_closed_form(z):
    x = np.sqrt(-z)
    assert stumpff_c(z) == pytest.approx((np.cosh(x) - 1) / -z, rel=1e-14)
    assert stumpff_s(z) == pytest.approx((np.sinh(x) - x) / x**3, rel=1e-14)


@pytest.mark.parametrize("z", [1e-3, -1e-3, 1e-9, -1e-9])
def test_stumpff_near_zero_uses_accurate_series(z):
    assert stumpff_c(z) == pytest.approx(1 / 2 - z / 24 + z**2 / 720, rel=1e-15)
    assert stumpff_s(z) == pytest.approx(1 / 6 - z / 120 + z**2 / 5040, rel=1e-15)


@pytest.mark.parametrize("z0", [0.1, -0.1])
def test_stumpff_continuous_at_series_boundary(z0):
    below, above = z0 * (1 - 1e-12), z0 * (1 + 1e-12)
    assert stumpff_c(below) == pytest.approx(stumpff_c(above), rel=1e-13)
    assert stumpff_s(below) == pytest.approx(stumpff_s(above), rel=1e-13)


def test_stumpff_accepts_arrays():
    z = np.array([-4.0, 0.0, 1e-5, 4.0])
    assert_allclose(stumpff_c(z), [stumpff_c(x) for x in z], rtol=1e-15)
    assert_allclose(stumpff_s(z), [stumpff_s(x) for x in z], rtol=1e-15)
    assert isinstance(stumpff_c(1.0), float)


# ---------------------------------------------------------------------------
# Kepler propagation
# ---------------------------------------------------------------------------


def test_propagate_vallado_example_2_4():
    r0 = [1_131.340, -2_282.343, 6_672.423]
    v0 = [-5.64305, 4.30333, 2.42879]
    r, v = propagate_kepler(r0, v0, 40 * 60, MU)
    assert_allclose(r, [-4_219.7527, 4_363.0292, -3_958.7666], atol=1e-3)
    assert_allclose(v, [3.689866, -1.916735, -6.112511], atol=1e-6)


def test_propagate_zero_time_returns_copy():
    r0, v0 = np.array([7_000.0, 0, 0]), np.array([0, 7.5, 0])
    r, v = propagate_kepler(r0, v0, 0.0, MU)
    assert_allclose(r, r0)
    assert_allclose(v, v0)
    r[0] = 0.0
    assert r0[0] == 7_000.0


@pytest.mark.parametrize("el", [o for o in ORBITS if o.e < 1])
def test_propagate_full_period_returns_to_start(el):
    r0, v0 = elements_to_state(el, MU)
    r, v = propagate_kepler(r0, v0, period(el.a, MU), MU)
    assert_allclose(r, r0, rtol=1e-9, atol=1e-6)
    assert_allclose(v, v0, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("el", ORBITS)
@pytest.mark.parametrize("dt", [600.0, 7_200.0, -3_000.0])
def test_propagate_forward_and_back(el, dt):
    r0, v0 = elements_to_state(el, MU)
    r, v = propagate_kepler(r0, v0, dt, MU)
    r_back, v_back = propagate_kepler(r, v, -dt, MU)
    assert_allclose(r_back, r0, rtol=1e-9, atol=1e-6)
    assert_allclose(v_back, v0, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("el", ORBITS)
def test_propagate_steps_compose(el):
    r0, v0 = elements_to_state(el, MU)
    r_once, v_once = propagate_kepler(r0, v0, 5_000.0, MU)
    r_mid, v_mid = propagate_kepler(r0, v0, 2_000.0, MU)
    r_twice, v_twice = propagate_kepler(r_mid, v_mid, 3_000.0, MU)
    assert_allclose(r_twice, r_once, rtol=1e-9, atol=1e-6)
    assert_allclose(v_twice, v_once, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("el", ORBITS)
def test_propagate_conserves_energy_and_angular_momentum(el):
    r0, v0 = elements_to_state(el, MU)
    r, v = propagate_kepler(r0, v0, 9_000.0, MU)
    assert energy(r, v, MU) == pytest.approx(energy(r0, v0, MU), rel=1e-10)
    h0 = np.cross(r0, v0)
    # absolute tolerance relative to |h|: components can be ~0 (e.g. h_z of a polar orbit)
    assert_allclose(np.cross(r, v), h0, atol=1e-10 * np.linalg.norm(h0))


@pytest.mark.parametrize("el", [o for o in ORBITS if o.e < 1])
def test_propagate_matches_kepler_equation(el):
    """Two independent paths: universal variables vs mean anomaly + Kepler's equation."""
    dt = 5_000.0
    r0, v0 = elements_to_state(el, MU)

    E0 = eccentric_from_true(el.nu, el.e)
    M = E0 - el.e * np.sin(E0) + mean_motion(el.a, MU) * dt
    nu = true_from_eccentric(solve_kepler(M, el.e), el.e)
    el_t = OrbitalElements(el.a, el.e, el.i, el.Omega, el.omega, nu)
    r_expected, v_expected = elements_to_state(el_t, MU)

    r, v = propagate_kepler(r0, v0, dt, MU)
    assert_allclose(r, r_expected, rtol=1e-10, atol=1e-6)
    assert_allclose(v, v_expected, rtol=1e-10, atol=1e-9)


def test_propagate_many_periods():
    el = OrbitalElements(12_000.0, 0.4, 0.6, 1.0, 2.0, 0.3)
    r0, v0 = elements_to_state(el, MU)
    T = period(el.a, MU)
    r_short, _ = propagate_kepler(r0, v0, 5_000.0, MU)
    r_long, _ = propagate_kepler(r0, v0, 1_000 * T + 5_000.0, MU)
    assert_allclose(r_long, r_short, atol=1e-6)


def test_propagate_long_hyperbolic_arc_forward_and_back():
    # 30 days on an escape hyperbola: F(chi) has huge cancelling terms
    r0, v0 = np.array([7_000.0, 0.0, 0.0]), np.array([0.0, 12.0, 1.0])
    dt = 30 * 86_400.0
    r, v = propagate_kepler(r0, v0, dt, MU)
    assert np.linalg.norm(r) > 1e7
    r_back, v_back = propagate_kepler(r, v, -dt, MU)
    assert_allclose(r_back, r0, atol=1e-4)  # 0.1 m after 15 million km
    assert_allclose(v_back, v0, atol=1e-8)


def test_propagate_lagrange_identity():
    """f gdot - fdot g = 1 implies conservation of h; check via the state map Jacobian."""
    el = OrbitalElements(15_000.0, 0.5, 0.3, 0.2, 0.1, 1.0)
    r0, v0 = elements_to_state(el, MU)
    r, v = propagate_kepler(r0, v0, 4_000.0, MU)
    # solve r = f r0 + g v0, v = fdot r0 + gdot v0 for (f, g, fdot, gdot) by least squares
    A = np.column_stack([r0, v0])
    (f, g), *_ = np.linalg.lstsq(A, r, rcond=None)
    (fdot, gdot), *_ = np.linalg.lstsq(A, v, rcond=None)
    assert f * gdot - fdot * g == pytest.approx(1.0, abs=1e-10)


def test_propagate_random_orbits_forward_and_back():
    rng = np.random.default_rng(3)
    for el in random_orbits(300, seed=2):
        r0, v0 = elements_to_state(el, MU)
        dt = rng.uniform(-2e5, 2e5)
        r, v = propagate_kepler(r0, v0, dt, MU)
        r_back, _ = propagate_kepler(r, v, -dt, MU)
        assert_allclose(r_back, r0, rtol=1e-8, atol=1e-5)


def test_propagate_reports_non_convergence():
    with pytest.raises(RuntimeError):
        propagate_kepler([7_000.0, 0, 0], [0, 7.5, 1.0], 50_000.0, MU, num_iterations=1)
