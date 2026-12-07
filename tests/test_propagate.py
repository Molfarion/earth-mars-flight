import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.conics import soi_radius
from marsflight.constants import (
    A_MARS,
    AU,
    DAY,
    DEG,
    MU_EARTH,
    MU_MARS,
    MU_SUN,
    R_MARS,
    R_ORBIT_MARS,
)
from marsflight.ephemeris.circular import CircularEphemeris
from marsflight.kepler import propagate_kepler
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.propagate import (
    T_STAR,
    V_STAR,
    Trajectory,
    integrate_rk4,
    min_distance,
    periapsis_event,
    propagate,
    sphere_event,
)

SOI_MARS = soi_radius(A_MARS, MU_MARS, MU_SUN)


@pytest.fixture(scope="module")
def v1():
    return V1AnalyticModel()


@pytest.fixture(scope="module")
def hohmann(v1):
    """V1 baseline: (t0, t1, y0) of the Hohmann arc."""
    b = v1.baseline()
    return b.t0, b.t_arr, np.r_[b.r1, b.v1]


@pytest.fixture(scope="module")
def level_a(hohmann):
    t0, t1, y0 = hohmann
    return propagate(t0, y0, t1)


def kepler_state(y0, dt):
    r, v = propagate_kepler(y0[:3], y0[3:], dt, MU_SUN)
    return np.r_[r, v]


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------


def test_scales():
    assert T_STAR / DAY == pytest.approx(58.13, abs=0.01)
    assert V_STAR == pytest.approx(29.78, abs=0.01)


# ---------------------------------------------------------------------------
# Level A: two-body problem against the exact solution (V2 §11, checks 1, 4, 5)
# ---------------------------------------------------------------------------


def test_level_a_matches_kepler(hohmann, level_a):
    """DOP853, rtol = 1e-12: the Hohmann arc lands within ~2 m of the Kepler solution."""
    t0, t1, y0 = hohmann
    assert isinstance(level_a, Trajectory)
    assert level_a.t_end == pytest.approx(t1)
    exact = kepler_state(y0, t1 - t0)
    assert np.linalg.norm(level_a.r(t1) - exact[:3]) < 1e-2  # km
    assert np.linalg.norm(level_a.v(t1) - exact[3:]) < 1e-8  # km/s


def test_level_a_dense_output_matches_kepler(hohmann, level_a):
    t0, t1, y0 = hohmann
    for frac in (0.1, 0.37, 0.8):
        t = t0 + frac * (t1 - t0)
        assert np.linalg.norm(level_a.r(t) - kepler_state(y0, t - t0)[:3]) < 1e-2


def test_level_a_integrals_conserved(hohmann, level_a):
    t0, t1, _ = hohmann
    y = level_a(np.linspace(t0, t1, 300))
    energy = np.einsum("ij,ij->i", y[:, 3:], y[:, 3:]) / 2 - MU_SUN / np.linalg.norm(
        y[:, :3], axis=1
    )
    h = np.cross(y[:, :3], y[:, 3:])
    assert np.ptp(energy) / abs(energy[0]) < 1e-9
    assert np.ptp(h[:, 2]) / abs(h[0, 2]) < 1e-9


def test_error_decreases_with_tolerance(hohmann):
    t0, t1, y0 = hohmann
    exact = kepler_state(y0, t1 - t0)[:3]
    errors = [
        np.linalg.norm(propagate(t0, y0, t1, rtol=tol, atol=tol).r(t1) - exact)
        for tol in (1e-8, 1e-10, 1e-12)
    ]
    assert errors[0] > errors[1] > errors[2]


def test_reversibility(hohmann, level_a):
    """Forward to t1, then backward to t0 returns y0 (V2 §11, check 4)."""
    t0, t1, y0 = hohmann
    back = propagate(t1, level_a.y_end, t0)
    assert back.t_end == pytest.approx(t0)
    assert np.linalg.norm(back.y_end[:3] - y0[:3]) < 1e-2
    assert np.linalg.norm(back.y_end[3:] - y0[3:]) < 1e-9


def test_dense_output_matches_separate_run(hohmann, level_a):
    t0, t1, y0 = hohmann
    t_mid = t0 + 0.42 * (t1 - t0)
    direct = propagate(t0, y0, t_mid)
    assert np.linalg.norm(level_a.r(t_mid) - direct.r(t_mid)) < 1e-2


def test_trajectory_call_shapes(hohmann, level_a):
    t0, t1, _ = hohmann
    assert level_a(t0).shape == (6,)
    assert level_a(np.linspace(t0, t1, 7)).shape == (7, 6)
    assert level_a.r(np.linspace(t0, t1, 7)).shape == (7, 3)
    assert_allclose(level_a(t0), hohmann[2], rtol=1e-14)


def test_trajectory_rejects_time_outside(hohmann, level_a):
    t0, t1, _ = hohmann
    with pytest.raises(ValueError, match="outside"):
        level_a(t1 + DAY)
    with pytest.raises(ValueError, match="outside"):
        level_a(t0 - DAY)


def test_max_step_respected(hohmann):
    t0, t1, y0 = hohmann
    loose = propagate(t0, y0, t1)
    tight = propagate(t0, y0, t1, max_step=DAY)
    assert tight.n_steps >= (t1 - t0) / DAY - 1 > loose.n_steps


def test_rk4_fourth_order(hohmann):
    """Halving the step divides the RK4 error by ~16 (V2 §6.1)."""
    t0, t1, y0 = hohmann
    exact = kepler_state(y0, t1 - t0)[:3]
    e1, e2, e3 = (np.linalg.norm(integrate_rk4(t0, y0, t1, n)[:3] - exact) for n in (100, 200, 400))
    assert e1 / e2 == pytest.approx(16, rel=0.1)
    assert e2 / e3 == pytest.approx(16, rel=0.1)


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def test_sphere_event_against_kepler_equation(v1, hohmann):
    """Crossing r = 1.25 AU on the Hohmann ellipse at the time from Kepler's equation."""
    t0, t1, y0 = hohmann
    h = v1.hohmann
    rx = 1.25 * AU
    E = np.arccos((1 - rx / h.a) / h.e)
    t_cross = t0 + np.sqrt(h.a**3 / MU_SUN) * (E - h.e * np.sin(E))

    traj = propagate(t0, y0, t1, events=[sphere_event(None, "sun", rx, +1, name="r125")])
    ev = traj.events["r125"]
    assert len(ev) == 1
    assert ev.t[0] == pytest.approx(t_cross, abs=1e-3)
    assert np.linalg.norm(ev.y[0, :3]) == pytest.approx(rx, rel=1e-12)
    assert traj.terminated_by is None and traj.t_end == pytest.approx(t1)


def test_sphere_event_direction(hohmann):
    """Outbound arc: 1.25 AU is crossed going out (+1) and never coming in (-1)."""
    t0, t1, y0 = hohmann
    events = [
        sphere_event(None, "sun", 1.25 * AU, +1, name="out"),
        sphere_event(None, "sun", 1.25 * AU, -1, name="in"),
    ]
    traj = propagate(t0, y0, t1, events=events)
    assert len(traj.events["out"]) == 1 and len(traj.events["in"]) == 0


def test_event_names_must_be_unique(hohmann):
    t0, t1, y0 = hohmann
    ev = sphere_event(None, "sun", AU, +1, name="x")
    with pytest.raises(ValueError, match="unique"):
        propagate(t0, y0, t1, events=[ev, ev])


@pytest.fixture(scope="module")
def mars_flyby():
    """Hyperbola past Mars: periapsis 400 km at t_p, started 1.5 days earlier."""
    eph = CircularEphemeris()
    t_p = 8.7e8
    r_m, _ = eph.state("mars", t_p)
    u = r_m / np.linalg.norm(r_m)
    w = np.cross([0.0, 0.0, 1.0], u)
    v_p = np.sqrt(2.65**2 + 2 * MU_MARS / R_ORBIT_MARS)
    r_rel, v_rel = propagate_kepler(R_ORBIT_MARS * u, v_p * w, -1.5 * DAY, MU_MARS)
    t_start = t_p - 1.5 * DAY
    r_ms, v_ms = eph.state("mars", t_start)
    return eph, t_p, t_start, np.r_[r_ms + r_rel, v_ms + v_rel]


def test_periapsis_event_at_mars(mars_flyby):
    """Two-body prediction vs full model: the Sun's tide shifts r_p by ~30 km, t_p by seconds."""
    eph, t_p, t_start, y0 = mars_flyby
    traj = propagate(
        t_start,
        y0,
        t_p + DAY,
        eph,
        ("earth", "mars"),
        events=[periapsis_event(eph, "mars", SOI_MARS)],
    )
    assert traj.terminated_by == "periapsis_mars"
    ev = traj.events["periapsis_mars"]
    assert traj.t_end == pytest.approx(ev.t[0])
    r_m, v_m = eph.state("mars", ev.t[0])
    rel_r, rel_v = ev.y[0, :3] - r_m, ev.y[0, 3:] - v_m
    assert abs(ev.t[0] - t_p) < 60.0
    assert np.linalg.norm(rel_r) == pytest.approx(R_ORBIT_MARS, abs=100.0)
    assert abs(rel_r @ rel_v) < 1e-6 * np.linalg.norm(rel_r) * np.linalg.norm(rel_v)


def test_periapsis_matches_min_distance(mars_flyby):
    eph, t_p, t_start, y0 = mars_flyby
    traj = propagate(
        t_start,
        y0,
        t_p + DAY,
        eph,
        ("mars",),
        events=[periapsis_event(eph, "mars", SOI_MARS, terminal=False)],
    )
    t_min, d_min = min_distance(traj, eph, "mars")
    ev = traj.events["periapsis_mars"]
    assert t_min == pytest.approx(ev.t[0], abs=1.0)
    r_m, _ = eph.state("mars", ev.t[0])
    assert d_min == pytest.approx(np.linalg.norm(ev.y[0, :3] - r_m), abs=1e-3)


def test_impact_terminates(mars_flyby):
    eph, t_p, t_start, _ = mars_flyby
    r_m, v_m = eph.state("mars", t_start)
    y0 = np.r_[r_m + [1.0e5, 0.0, 0.0], v_m + [-3.0, 0.0, 0.0]]  # straight at Mars
    impact = sphere_event(eph, "mars", R_MARS, -1, terminal=True, name="impact_mars")
    traj = propagate(t_start, y0, t_start + 3 * DAY, eph, ("mars",), events=[impact])
    assert traj.terminated_by == "impact_mars"
    assert traj.t_end < t_start + DAY
    r_m_end, _ = eph.state("mars", traj.t_end)
    assert np.linalg.norm(traj.r(traj.t_end) - r_m_end) == pytest.approx(R_MARS, abs=1e-3)


def test_periapsis_ignored_outside_sphere(hohmann):
    """Miss by ~2e6 km: a local distance minimum outside the SOI is not a periapsis."""
    t0, t1, y0 = hohmann
    eph = CircularEphemeris()
    shifted = CircularEphemeris(lambda0={"mars": eph.lambda0["mars"] + 2 * DEG})
    events = [
        periapsis_event(shifted, "mars", SOI_MARS, terminal=False, name="inside_soi"),
        periapsis_event(shifted, "mars", np.inf, terminal=False, name="anywhere"),
    ]
    traj = propagate(t0, y0, t1 + 30 * DAY, events=events)
    assert len(traj.events["inside_soi"]) == 0
    assert len(traj.events["anywhere"]) == 1
    t_min, d_min = min_distance(traj, shifted, "mars")
    assert d_min > 3 * SOI_MARS
    assert t_min == pytest.approx(traj.events["anywhere"].t[0], abs=60.0)


def test_min_distance_at_interval_end(hohmann, level_a):
    """Distance to Earth only grows after day 100: the minimum is at t_lo itself.

    (Bounded Brent alone returned an interior point ~220 km worse.)
    """
    t0, t1, _ = hohmann
    eph = CircularEphemeris()
    t_lo = t0 + 100 * DAY
    t_min, d_min = min_distance(level_a, eph, "earth", t_lo, t1)
    ts = np.linspace(t_lo, t1, 20001)
    brute = np.linalg.norm(level_a.r(ts) - eph.state("earth", ts)[0], axis=1)
    assert np.argmin(brute) == 0
    assert t_min == pytest.approx(t_lo)
    assert d_min == pytest.approx(brute[0], rel=1e-12)


def test_min_distance_interior_against_brute_force(hohmann):
    """Miss past a shifted Mars: interior minimum, refined below the grid spacing."""
    t0, t1, y0 = hohmann
    eph = CircularEphemeris()
    shifted = CircularEphemeris(lambda0={"mars": eph.lambda0["mars"] + 2 * DEG})
    traj = propagate(t0, y0, t1 + 30 * DAY)
    t_min, d_min = min_distance(traj, shifted, "mars")
    ts = np.linspace(t_min - DAY, t_min + DAY, 20001)
    brute = np.linalg.norm(traj.r(ts) - shifted.state("mars", ts)[0], axis=1)
    assert d_min <= brute.min() + 1e-6
    assert d_min == pytest.approx(brute.min(), rel=1e-9)


# ---------------------------------------------------------------------------
# Level B: Jacobi integral (V2 §2.4, §11 check 3)
# ---------------------------------------------------------------------------


def jacobi_constant(eph, t, y):
    """C_J of the Sun-Earth circular restricted problem, rotating frame about the barycentre."""
    n = eph.mean_motion("earth")
    k = MU_EARTH / (MU_SUN + MU_EARTH)  # barycentre = k * r_E from the Sun
    r_e, v_e = eph.state("earth", t)
    rho = y[:3] - k * r_e  # barycentric position and velocity
    w = y[3:] - k * v_e
    lam = eph.mean_longitude("earth", t)
    c, s = np.cos(lam), np.sin(lam)
    rot = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])  # inertial -> rotating
    xi = rot @ rho
    v_rot = rot @ (w - np.cross([0.0, 0.0, n], rho))
    return (
        n**2 * (xi[0] ** 2 + xi[1] ** 2)
        + 2 * MU_SUN / np.linalg.norm(y[:3])
        + 2 * MU_EARTH / np.linalg.norm(y[:3] - r_e)
        - v_rot @ v_rot
    )


def test_jacobi_integral_conserved():
    """Escape from 7000 km, 150 days: C_J constant to ~1e-11.

    Without the indirect term the change is ~3e-7, four orders of magnitude larger.
    """
    eph = CircularEphemeris()
    t0 = 8.48e8
    r_e, v_e = eph.state("earth", t0)
    u = r_e / np.linalg.norm(r_e)
    w = v_e / np.linalg.norm(v_e)
    y0 = np.r_[r_e + 7000.0 * u, v_e + 11.0 * w]
    traj = propagate(t0, y0, t0 + 150 * DAY, eph, ("earth",))
    ts = np.linspace(t0, t0 + 150 * DAY, 300)
    c = np.array([jacobi_constant(eph, t, traj(t)) for t in ts])
    assert np.ptp(c) / abs(c[0]) < 1e-9
    # and the spacecraft really left Earth (the test covers both regimes)
    r_end = traj.r(ts[-1]) - eph.state("earth", ts[-1])[0]
    assert np.linalg.norm(r_end) > 0.05 * AU


def test_failure_raises():
    """Start 1 m from the Sun's centre, at rest: the step collapses, the integrator gives up."""
    with pytest.raises(RuntimeError, match="integration failed"):
        propagate(0.0, [1e-3, 0.0, 0.0, 0.0, 0.0, 0.0], 1e6)
