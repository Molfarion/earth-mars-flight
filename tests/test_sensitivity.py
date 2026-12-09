import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.conics import hohmann
from marsflight.constants import (
    A_EARTH,
    A_MARS,
    DAY,
    DEG,
    MU_EARTH,
    MU_MARS,
    MU_SUN,
    R_PARK_EARTH,
)
from marsflight.kepler import eccentric_from_true, propagate_kepler, state_to_elements
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.models.v3_patched import V3PatchedModel
from marsflight.sensitivity import (
    HohmannSensitivity,
    PatchedDispersion,
    analytic_sensitivity_v1,
    bplane_basis,
    closest_approach,
    departure_geometry,
    error_ellipse,
    excess_velocity,
    first_crossing,
    linear_dispersion,
    monte_carlo,
    perigee_velocity,
    perturb_heliocentric,
    perturbed_v_inf,
    sample_errors,
)
from marsflight.targeting import departure_state, initial_guess

MS = 1e-3  # km/s in 1 m/s
ARCMIN = DEG / 60


@pytest.fixture(scope="module")
def sens():
    return analytic_sensitivity_v1(A_EARTH, A_MARS, MU_SUN, R_PARK_EARTH, MU_EARTH, MU_MARS)


@pytest.fixture(scope="module")
def nominal():
    """Hohmann departure state in a frame with Earth on +x."""
    h = hohmann(A_EARTH, A_MARS, MU_SUN)
    return h, np.array([A_EARTH, 0.0, 0.0]), np.array([0.0, h.v1, 0.0])


def test_model_method(sens):
    s = V1AnalyticModel().sensitivity()
    assert isinstance(s, HohmannSensitivity)
    assert s == sens


def test_reference_values(sens):
    """Numbers quoted in MODEL-V1-ANALYTIC.md §7."""
    assert sens.dra_dv * MS == pytest.approx(35_000, rel=0.01)
    assert sens.dtof_dv * MS / 60 == pytest.approx(52, abs=0.5)
    assert sens.along_track_dv * MS == pytest.approx(67_000, rel=0.01)
    assert sens.nu1_dgamma == pytest.approx(5.8, abs=0.05)
    assert sens.ds_dgamma * ARCMIN == pytest.approx(2.2e5, rel=0.01)
    assert sens.dvinf_dvp == pytest.approx(3.9, abs=0.05)
    assert sens.dgamma_dpsi == pytest.approx(0.09, abs=0.005)
    assert sens.dv_tol_helio / MS == pytest.approx(8.6, abs=0.05)
    assert sens.dv_tol_park / MS == pytest.approx(2.2, abs=0.05)


def test_dra_dv_finite_difference(sens, nominal):
    h, r1, v1 = nominal
    dv = 1e-4
    el = state_to_elements(r1, v1 + [0.0, dv, 0.0], MU_SUN)
    assert (el.a * (1 + el.e) - A_MARS) / dv == pytest.approx(sens.dra_dv, rel=1e-4)


def test_dtof_dv_finite_difference(sens, nominal):
    h, r1, v1 = nominal
    dv = 1e-4
    el = state_to_elements(r1, v1 + [0.0, dv, 0.0], MU_SUN)
    tof = np.pi * np.sqrt(el.a**3 / MU_SUN)
    assert (tof - h.tof) / dv == pytest.approx(sens.dtof_dv, rel=1e-4)


def test_ds_dgamma_finite_difference(sens, nominal):
    """Rotate v1 in the plane by a small angle: displacement at t2 (V1 §7.2)."""
    h, r1, v1 = nominal
    g = 1e-5
    v1g = h.v1 * np.array([np.sin(g), np.cos(g), 0.0])
    r_nom, _ = propagate_kepler(r1, v1, h.tof, MU_SUN)
    r_pert, _ = propagate_kepler(r1, v1g, h.tof, MU_SUN)
    assert np.linalg.norm(r_pert - r_nom) / g == pytest.approx(sens.ds_dgamma, rel=1e-6)


@pytest.mark.parametrize("theta", [0.5, np.pi / 2, 2.0, 3.0])
def test_dz_dbeta_finite_difference(sens, nominal, theta):
    """Tilt v1 out of the plane: z offset at transfer angle theta (V1 §7.3)."""
    h, r1, v1 = nominal
    b = 1e-6
    v1b = h.v1 * np.array([0.0, np.cos(b), np.sin(b)])
    E = eccentric_from_true(theta, h.e)
    t = np.sqrt(h.a**3 / MU_SUN) * (E - h.e * np.sin(E))
    r, _ = propagate_kepler(r1, v1b, t, MU_SUN)
    assert r[2] / b == pytest.approx(sens.dz_dbeta(theta), rel=1e-6)


def test_dz_dbeta_zero_at_hohmann_arrival(sens):
    """At 180 deg the out-of-plane error vanishes to first order."""
    assert abs(sens.dz_dbeta(np.pi)) < 1e-6 * A_MARS
    assert abs(sens.dz_dbeta(np.pi / 2)) > 1e8


def test_dvinf_dvp_finite_difference(sens):
    h = hohmann(A_EARTH, A_MARS, MU_SUN)
    v_p = np.sqrt(h.dv1**2 + 2 * MU_EARTH / R_PARK_EARTH)
    dv = 1e-6
    v_inf2 = np.sqrt((v_p + dv) ** 2 - 2 * MU_EARTH / R_PARK_EARTH)
    assert (v_inf2 - h.dv1) / dv == pytest.approx(sens.dvinf_dvp, rel=1e-5)


def test_rejects_inward_transfer():
    with pytest.raises(ValueError, match="outward"):
        analytic_sensitivity_v1(A_MARS, A_EARTH, MU_SUN, R_PARK_EARTH, MU_EARTH, MU_MARS)


# ---------------------------------------------------------------------------
# Launch errors, B-plane, Monte Carlo, TCM (task 4)
# ---------------------------------------------------------------------------

SIGMAS = np.array([1e-3, 0.1 * DEG, 0.1 * DEG])


@pytest.fixture(scope="module")
def v1_model():
    return V1AnalyticModel()


@pytest.fixture(scope="module")
def disp_v1(v1_model):
    return PatchedDispersion(v1_model.baseline(), v1_model.eph)


@pytest.fixture(scope="module")
def disp_v3():
    model = V3PatchedModel()
    return PatchedDispersion(model.baseline(), model.eph)


def test_departure_geometry_reproduces_v_inf(disp_v3):
    v_inf = disp_v3.sol.v_inf_dep
    geom = departure_geometry(v_inf)
    assert_allclose(perturbed_v_inf(geom), v_inf, atol=1e-12)
    for e in (geom.e_r, geom.e_t, geom.e_h):
        assert np.linalg.norm(e) == pytest.approx(1.0)
    assert geom.e_r @ geom.e_t == pytest.approx(0.0, abs=1e-14)
    assert geom.e_h @ v_inf == pytest.approx(0.0, abs=1e-12)  # asymptote in the plane
    assert geom.dv1 == pytest.approx(disp_v3.sol.dv_dep)


def test_departure_matches_v2_initial_state(v1_model):
    """Planar case: the perigee state is V2's departure_state, with the same dalpha sign."""
    sol = v1_model.baseline()
    geom = departure_geometry(sol.v_inf_dep)
    x = initial_guess(sol)
    r_e, v_e = v1_model.eph.state("earth", sol.t0)
    for dv, dalpha in ((0.0, 0.0), (1e-3, 0.1 * DEG), (-2e-3, -0.3 * DEG)):
        y = departure_state(sol.t0, x[0] + dv, x[1], v1_model.eph, dalpha=dalpha)
        assert_allclose(y[:3] - r_e, R_PARK_EARTH * geom.e_r, atol=1e-6)
        assert_allclose(y[3:] - v_e, perigee_velocity(geom, dv, dalpha), atol=1e-12)


def test_excess_velocity_energy_and_vectorised(v1_model):
    geom = departure_geometry(v1_model.baseline().v_inf_dep)
    errors = sample_errors(20, *SIGMAS[:2])
    v_inf = perturbed_v_inf(geom, errors[:, 0], errors[:, 1], errors[:, 2])
    assert v_inf.shape == (20, 3)
    v_p = perigee_velocity(geom, errors[:, 0], errors[:, 1], errors[:, 2])
    energy = np.sum(v_p**2, axis=1) - 2 * MU_EARTH / R_PARK_EARTH
    assert_allclose(np.sum(v_inf**2, axis=1), energy, rtol=1e-12)
    single = perturbed_v_inf(geom, *errors[3])
    assert_allclose(single, v_inf[3], atol=1e-14)


def test_excess_velocity_is_asymptotic():
    """Far along the hyperbola the velocity tends to the asymptote velocity."""
    r = np.array([R_PARK_EARTH, 0.0, 0.0])
    v = np.array([0.3, 11.4, 0.5])
    v_inf = excess_velocity(r, v, MU_EARTH)
    for days in (200.0, 2000.0):
        r_far, v_far = propagate_kepler(r, v, days * 86400.0, MU_EARTH)
        # the velocity tends to v_inf as mu / (r v_inf)
        bound = 2 * MU_EARTH / (np.linalg.norm(r_far) * np.linalg.norm(v_inf))
        assert np.linalg.norm(v_far - v_inf) < bound
    assert np.all(np.isnan(excess_velocity(r, np.array([0.0, 8.0, 0.0]), MU_EARTH)))


def test_dvinf_dvp_matches_closed_form(v1_model, sens):
    """d|v_inf|/d(dv) of the hyperbola mapping is v_p / v_inf (7.6)."""
    geom = departure_geometry(v1_model.baseline().v_inf_dep)
    h = 1e-6
    d = (np.linalg.norm(perturbed_v_inf(geom, h)) - np.linalg.norm(perturbed_v_inf(geom, -h))) / (
        2 * h
    )
    assert d == pytest.approx(sens.dvinf_dvp, rel=1e-6)


def test_perturb_heliocentric():
    r, v = np.array([1e8, 0.0, 0.0]), np.array([0.0, 30.0, 0.0])
    assert_allclose(perturb_heliocentric(r, v), v)
    assert np.linalg.norm(perturb_heliocentric(r, v, 0.1, 0.2, 0.3)) == pytest.approx(30.1)
    assert_allclose(perturb_heliocentric(r, v, 0, np.pi / 2, 0), [-30.0, 0, 0], atol=1e-12)
    assert_allclose(perturb_heliocentric(r, v, 0, 0, np.pi / 2), [0, 0, 30.0], atol=1e-12)


def test_bplane_basis():
    S, T, R = bplane_basis([-1.0, 0.2, 0.0])
    assert_allclose(np.array([S, T, R]) @ np.array([S, T, R]).T, np.eye(3), atol=1e-14)
    assert T[2] == pytest.approx(0.0)  # T in the ecliptic
    assert_allclose(R, [0, 0, -1], atol=1e-14)  # planar: R along -k


def test_closest_approach_of_nominal_is_mars(disp_v1, disp_v3):
    for d in (disp_v1, disp_v3):
        enc = d.encounter(np.zeros(3))
        assert enc.distance < 1e-3  # km: the Lambert arc ends at Mars' centre
        assert abs(enc.t - d.t2) < 1.0


def test_closest_approach_is_minimum(disp_v3):
    enc = disp_v3.encounter(np.array([1e-3, 0.05 * DEG, 0.05 * DEG]))
    assert enc.r_rel @ enc.v_rel == pytest.approx(0.0, abs=1e-3 * enc.distance)
    for dt in (-600.0, 600.0):
        r, _ = disp_v3.state(enc.t + dt, np.array([1e-3, 0.05 * DEG, 0.05 * DEG]))
        r_m, _ = disp_v3.eph.state("mars", enc.t + dt)
        assert np.linalg.norm(r - r_m) > enc.distance


def test_v1_jacobian_matches_closed_form(disp_v1, sens):
    """Hohmann: |dB/dv| = dr_a/dv * dv_inf/dv_p; direction errors are second order."""
    jac = disp_v1.jacobian()
    assert jac[0, 0] == pytest.approx(-sens.dra_dv * sens.dvinf_dvp, rel=1e-3)
    assert abs(jac[1, 0]) < 1e-6
    assert np.linalg.norm(jac[:, 1:]) * DEG < 1.0  # km per degree, vs ~1e5 for dv


def test_v1_direction_error_quadratic(disp_v1):
    b1 = np.linalg.norm(disp_v1.bplane(np.array([0, 0.1 * DEG, 0])))
    b2 = np.linalg.norm(disp_v1.bplane(np.array([0, 0.2 * DEG, 0])))
    assert b2 / b1 == pytest.approx(4.0, rel=0.02)


def test_linear_dispersion_matches_monte_carlo(disp_v3):
    """Small errors: the Monte Carlo covariance equals J Sigma J^T."""
    sig = SIGMAS / 10
    errors = sample_errors(2000, sig[0], sig[1], seed=7)
    mc = disp_v3.sample(errors)
    cov_mc = np.cov(np.vstack([mc["b_t"], mc["b_r"]]))
    cov_lin = linear_dispersion(disp_v3.jacobian(), sig)
    assert_allclose(np.sqrt(np.diag(cov_mc)), np.sqrt(np.diag(cov_lin)), rtol=0.05)
    corr = cov_mc[0, 1] / np.sqrt(cov_mc[0, 0] * cov_mc[1, 1])
    corr_lin = cov_lin[0, 1] / np.sqrt(cov_lin[0, 0] * cov_lin[1, 1])
    assert corr == pytest.approx(corr_lin, abs=0.03)


def test_error_ellipse():
    a, b, ang = error_ellipse(np.diag([9.0, 4.0]), k=2)
    assert (a, b) == pytest.approx((6.0, 4.0))
    assert abs(np.sin(ang)) < 1e-12
    a, b, ang = error_ellipse(np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert (a, b) == pytest.approx((np.sqrt(3), 1.0))
    assert abs(np.tan(ang)) == pytest.approx(1.0)


def test_sample_errors_reproducible():
    a = sample_errors(1000, 1e-3, 0.1 * DEG, seed=1)
    assert_allclose(a, sample_errors(1000, 1e-3, 0.1 * DEG, seed=1))
    assert np.std(a[:, 0]) == pytest.approx(1e-3, rel=0.1)
    assert np.std(a[:, 2]) == pytest.approx(0.1 * DEG, rel=0.1)


def test_tcm_linear_matches_newton(disp_v3):
    t_c = disp_v3.t0 + 10 * DAY
    errors = np.array([1e-3, 0.1 * DEG, -0.1 * DEG])
    jac = disp_v3.tcm_jacobian(t_c)
    lin = disp_v3.tcm_linear(jac, disp_v3.bplane(errors))
    newton = disp_v3.tcm_newton(errors, t_c)
    assert np.linalg.norm(lin - newton) < 0.1 * np.linalg.norm(newton)
    # the correction removes the miss
    r_c, v_c = disp_v3.state(t_c, errors)
    enc = closest_approach(disp_v3.eph, "mars", r_c, v_c + newton, t_c, disp_v3.t2)
    assert np.linalg.norm(disp_v3.project(enc.r_rel)) < 1.0


def test_tcm_minimum_norm(disp_v3):
    jac = disp_v3.tcm_jacobian(disp_v3.t0 + 50 * DAY)
    b = np.array([1e5, -3e4])
    dv = PatchedDispersion.tcm_linear(jac, b)
    assert_allclose(jac @ dv, -b, rtol=1e-9)
    null = np.linalg.svd(jac)[2][-1]  # direction that does not move B
    assert dv @ null == pytest.approx(0.0, abs=1e-12)


def test_late_correction_costs_more(disp_v3):
    b = disp_v3.bplane(np.array([1e-3, 0, 0]))
    cost = [
        np.linalg.norm(disp_v3.tcm_linear(disp_v3.tcm_jacobian(disp_v3.t0 + d * DAY), b))
        for d in (10.0, 150.0, 280.0)
    ]
    assert cost[0] < cost[1] < cost[2]


def test_first_crossing():
    assert first_crossing(lambda x: x**2, 4.0, 10.0) == pytest.approx(2.0)
    assert np.isnan(first_crossing(lambda x: x, 20.0, 10.0))
    # the first of several crossings
    assert first_crossing(lambda x: np.sin(x), 0.5, 10.0, n=101) == pytest.approx(np.pi / 6)
    with pytest.raises(ValueError):
        first_crossing(lambda x: x + 1, 0.5, 10.0)


def _square(x):
    return np.array([x[0] ** 2])


def test_monte_carlo_serial_and_parallel():
    errors = np.arange(12.0).reshape(6, 2)
    serial = monte_carlo(_square, errors, workers=1)
    assert_allclose(serial[:, 0], errors[:, 0] ** 2)
    assert_allclose(monte_carlo(_square, errors, workers=2), serial)
