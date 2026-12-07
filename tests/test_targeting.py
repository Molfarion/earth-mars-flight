import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.conics import departure_hyperbola, impact_parameter
from marsflight.constants import DAY, MU_EARTH, MU_MARS, R_ORBIT_MARS, R_PARK_EARTH
from marsflight.kepler import propagate_kepler
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.propagate import propagate, sphere_event
from marsflight.targeting import (
    SOI_EARTH,
    ShootingError,
    Targeter,
    b_target,
    departure_state,
    impact_parameter_2d,
    initial_guess,
    newton_shoot,
    target_from_v1,
    time_to_periapsis,
    v_infinity,
)


@pytest.fixture(scope="module")
def v1():
    return V1AnalyticModel()


@pytest.fixture(scope="module")
def baseline(v1):
    return v1.baseline()


def hyperbola_state(r_p, v_inf, mu, dt, prograde=True):
    """Planet-relative state dt seconds after the periapsis (dt < 0: before)."""
    v_p = np.sqrt(v_inf**2 + 2 * mu / r_p)
    sign = 1.0 if prograde else -1.0
    return propagate_kepler(np.array([r_p, 0.0, 0.0]), np.array([0.0, sign * v_p, 0.0]), dt, mu)


# ---------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("u0", [0.0, 1.0, -2.5])
def test_departure_state_geometry(v1, u0):
    t0, dv1 = 8.48e8, 3.6
    y = departure_state(t0, dv1, u0, v1.eph)
    r_e, v_e = v1.eph.state("earth", t0)
    rel_r, rel_v = y[:3] - r_e, y[3:] - v_e
    assert np.linalg.norm(rel_r) == pytest.approx(R_PARK_EARTH)
    assert np.arctan2(rel_r[1], rel_r[0]) == pytest.approx(u0)
    assert np.linalg.norm(rel_v) == pytest.approx(np.sqrt(MU_EARTH / R_PARK_EARTH) + dv1)
    # ~1e-12 relative: round-off of the heliocentric coordinates
    assert abs(rel_r @ rel_v) < 1e-10 * np.linalg.norm(rel_r) * np.linalg.norm(rel_v)
    assert np.cross(rel_r, rel_v)[2] > 0  # counterclockwise parking orbit


def test_departure_state_direction_error(v1):
    """dalpha turns only the impulse, not the circular velocity."""
    t0, dv1, u0, da = 8.48e8, 3.6, 0.3, 0.01
    y = departure_state(t0, dv1, u0, v1.eph, dalpha=da)
    _, v_e = v1.eph.state("earth", t0)
    v_c = np.sqrt(MU_EARTH / R_PARK_EARTH) * np.array([-np.sin(u0), np.cos(u0), 0])
    dv = y[3:] - v_e - v_c
    assert np.linalg.norm(dv) == pytest.approx(dv1)
    assert np.arctan2(dv[1], dv[0]) == pytest.approx(u0 + np.pi / 2 + da)


def test_initial_guess_formula(baseline):
    dv1, u0 = initial_guess(baseline)
    v_inf = np.linalg.norm(baseline.v_inf_dep)
    assert dv1 == pytest.approx(baseline.dv_dep, rel=1e-12)  # same as V1's departure_dv
    _, nu = departure_hyperbola(v_inf, R_PARK_EARTH, MU_EARTH)
    psi = np.arctan2(baseline.v_inf_dep[1], baseline.v_inf_dep[0])
    assert u0 == pytest.approx(psi - nu)


def test_initial_guess_leaves_along_v_inf(v1, baseline):
    """V2 §11 check 2: from the eq. 4.3 guess, Sun + Earth, the spacecraft leaves
    Earth's SOI along v_inf_dep of V1 (to 0.06 deg; u0 = psi + nu would be ~180 deg off)."""
    y0 = departure_state(baseline.t0, *initial_guess(baseline), v1.eph)
    exit_ = sphere_event(v1.eph, "earth", SOI_EARTH, +1, terminal=True, name="soi")
    traj = propagate(baseline.t0, y0, baseline.t0 + 20 * DAY, v1.eph, ("earth",), events=[exit_])
    assert traj.terminated_by == "soi"
    r_e, v_e = v1.eph.state("earth", traj.t_end)
    rel_r, rel_v = traj.y_end[:3] - r_e, traj.y_end[3:] - v_e
    psi = np.arctan2(baseline.v_inf_dep[1], baseline.v_inf_dep[0])
    assert abs(np.degrees(np.arctan2(rel_v[1], rel_v[0]) - psi)) < 0.2
    assert v_infinity(rel_r, rel_v, MU_EARTH) == pytest.approx(
        np.linalg.norm(baseline.v_inf_dep), rel=5e-3
    )


# ---------------------------------------------------------------------------
# Hyperbola helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dt", [-3 * DAY, -2 * 3600.0, 600.0, 2 * DAY])
def test_time_to_periapsis(dt):
    r, v = hyperbola_state(R_ORBIT_MARS, 2.65, MU_MARS, dt)
    assert time_to_periapsis(r, v, MU_MARS) == pytest.approx(-dt, abs=1e-3)


def test_v_infinity():
    r, v = hyperbola_state(R_ORBIT_MARS, 2.65, MU_MARS, -2 * DAY)
    assert v_infinity(r, v, MU_MARS) == pytest.approx(2.65, rel=1e-12)


@pytest.mark.parametrize("prograde", [True, False])
def test_impact_parameter_2d(prograde):
    r, v = hyperbola_state(R_ORBIT_MARS, 2.65, MU_MARS, -2 * DAY, prograde)
    b = impact_parameter_2d(r, v, MU_MARS)
    assert abs(b) == pytest.approx(b_target(R_ORBIT_MARS, 2.65, MU_MARS), rel=1e-12)
    assert (b > 0) == prograde


def test_b_target_matches_conics():
    assert b_target(R_ORBIT_MARS, 2.649, MU_MARS) == pytest.approx(
        impact_parameter(2.649, R_ORBIT_MARS, MU_MARS)
    )


# ---------------------------------------------------------------------------
# Damped Newton
# ---------------------------------------------------------------------------


def circle_parabola(x):
    """x^2 + y^2 = 4, y = x^2 - 1: y^2 + y - 3 = 0, y = (sqrt(13) - 1)/2, x = sqrt(y + 1)."""
    return np.array([x[0] ** 2 + x[1] ** 2 - 4, x[1] - x[0] ** 2 + 1])


ROOT = np.array([np.sqrt((np.sqrt(13) + 1) / 2), (np.sqrt(13) - 1) / 2])


def test_newton_converges_quadratically():
    res = newton_shoot(circle_parabola, [2.0, 2.0], h=[1e-6, 1e-6], tol=[1e-12, 1e-12])
    assert res.converged
    assert_allclose(res.x, ROOT, rtol=1e-11)
    h = res.history
    assert all(a > b for a, b in zip(h, h[1:], strict=False))
    # quadratic: the error roughly squares in the last steps
    assert h[-2] < 1e-3 * h[-4]
    assert res.iterations == len(h) - 1


def test_newton_reports_failure():
    res = newton_shoot(circle_parabola, [2.0, 2.0], h=[1e-6, 1e-6], tol=[1e-12, 1e-12], max_iter=2)
    assert not res.converged
    assert res.iterations == 2


def test_newton_damping_on_divergent_problem():
    """arctan(x) = 0 from x0 = 1.5: plain Newton diverges (|x| grows for |x0| > 1.39),
    the damped one accepts only steps that reduce |psi|."""

    def f(x):
        return np.array([np.arctan(x[0]), x[1] - 1.0])

    res = newton_shoot(f, [1.5, 0.0], h=[1e-6, 1e-6], tol=[1e-12, 1e-12])
    assert res.converged
    assert_allclose(res.x, [0.0, 1.0], atol=1e-12)


def test_newton_halves_into_defined_region():
    """Residual undefined for x > 2 (ShootingError): the full Newton step from
    (0.6, 2.5) lands at x = 2.42, the halved one stays out and still converges."""

    def guarded(x):
        if x[0] > 2.0:
            raise ShootingError("undefined")
        return circle_parabola(x)

    res = newton_shoot(guarded, [0.6, 2.5], h=[1e-6, 1e-6], tol=[1e-10, 1e-10])
    assert res.converged
    assert_allclose(res.x, ROOT, rtol=1e-9)


# ---------------------------------------------------------------------------
# Earth -> Mars targeting (level B)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def targeted(v1, baseline):
    return target_from_v1(baseline, v1.eph)


def test_aim_offset(baseline, v1):
    tg = Targeter(v1.eph, baseline.t0, baseline.t_arr, v_inf_arr=baseline.v_inf_arr)
    v = baseline.v_inf_arr[:2]
    assert np.linalg.norm(tg.aim_offset) == pytest.approx(
        b_target(R_ORBIT_MARS, np.linalg.norm(v), MU_MARS)
    )
    assert tg.aim_offset @ v == pytest.approx(0.0, abs=1e-9)
    assert tg.aim_offset[0] * v[1] - tg.aim_offset[1] * v[0] > 0  # prograde side
    assert_allclose(Targeter(v1.eph, baseline.t0, baseline.t_arr).aim_offset, 0.0)


def test_targeting_hits_periapsis(targeted, baseline):
    assert all(stage.converged for stage in targeted.stages)
    assert len(targeted.stages) == 3
    assert targeted.r_p == pytest.approx(R_ORBIT_MARS, abs=1.0)
    assert targeted.solution.t_arr == pytest.approx(baseline.t_arr, abs=1.0)
    assert targeted.trajectory.terminated_by == "periapsis"
    assert targeted.b > 0  # prograde flyby
    assert targeted.b == pytest.approx(b_target(R_ORBIT_MARS, 2.645, MU_MARS), rel=0.01)


def test_targeting_solution_fields(targeted, baseline, v1):
    sol = targeted.solution
    x = targeted.stages[-1].x
    assert sol.model == "V2"
    assert sol.t0 == baseline.t0
    assert sol.dv_dep == pytest.approx(x[0])
    assert_allclose(np.r_[sol.r1, sol.v1], departure_state(sol.t0, *x, v1.eph))
    r_m, v_m = v1.eph.state("mars", sol.t_arr)
    assert np.linalg.norm(sol.r2 - r_m) == pytest.approx(targeted.r_p, rel=1e-9)
    v_p = np.linalg.norm(sol.v2 - v_m)
    assert sol.dv_arr == pytest.approx(v_p - np.sqrt(MU_MARS / targeted.r_p))
    assert 2 * DAY < targeted.t_soi_earth - sol.t0 < 5 * DAY
    assert 1 * DAY < sol.t_arr - targeted.t_soi_mars < 5 * DAY


def test_patched_conics_error(targeted, baseline):
    """V2 vs V1 (eq. 7.3): metres per second, not km/s; v_inf within 1 %."""
    sol = targeted.solution
    assert abs(sol.dv_total - baseline.dv_total) < 0.02
    assert abs(sol.dv_dep - baseline.dv_dep) < 0.01
    assert abs(sol.dv_arr - baseline.dv_arr) < 0.01
    assert np.linalg.norm(sol.v_inf_dep) == pytest.approx(
        np.linalg.norm(baseline.v_inf_dep), rel=0.01
    )
    assert np.linalg.norm(sol.v_inf_arr) == pytest.approx(
        np.linalg.norm(baseline.v_inf_arr), rel=0.01
    )


def test_elliptic_capture_dv(v1, baseline, targeted):
    """e_target only changes the capture impulse (eq. 7.1)."""
    tg = Targeter(v1.eph, baseline.t0, baseline.t_arr, v_inf_arr=baseline.v_inf_arr)
    res = tg._result(targeted.stages, e_target=0.858)
    expected = targeted.solution.dv_arr + np.sqrt(MU_MARS / targeted.r_p) * (1 - np.sqrt(1.858))
    assert res.solution.dv_arr == pytest.approx(expected)


def test_retrograde_flyby(v1, baseline):
    res = target_from_v1(baseline, v1.eph, prograde=False)
    assert res.b < 0
    assert res.r_p == pytest.approx(R_ORBIT_MARS, abs=1.0)


def test_stage2_undefined_without_soi(v1, baseline):
    """200 m/s short of the Hohmann impulse the arc never reaches Mars' orbit:
    the B-plane residual is undefined there."""
    tg = Targeter(v1.eph, baseline.t0, baseline.t_arr)
    with pytest.raises(ShootingError, match="sphere of influence"):
        tg.residual_bplane(initial_guess(baseline) - [0.2, 0.0])


def test_unreachable_target_raises(v1, baseline):
    tg = Targeter(v1.eph, baseline.t0, baseline.t_arr, v_inf_arr=baseline.v_inf_arr)
    with pytest.raises(ShootingError, match="did not converge"):
        tg.solve(initial_guess(baseline), max_iter=1)
