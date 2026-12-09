import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.constants import DAY, DEG, R_ORBIT_MARS, R_PARK_EARTH
from marsflight.ephemeris.circular import CircularEphemeris
from marsflight.models.v2_planar import OUTCOME_FIELDS, V2Dispersion, V2PlanarModel
from marsflight.targeting import SOI_MARS, departure_state, initial_guess


@pytest.fixture(scope="module")
def model():
    return V2PlanarModel()


@pytest.fixture(scope="module")
def base_v1(model):
    return model.v1.baseline()


@pytest.fixture(scope="module")
def base_v2(model):
    return model.baseline()


def test_shares_ephemeris_and_parameters():
    eph = CircularEphemeris(lambda0={"mars": 0.3})
    m = V2PlanarModel(eph, r_park=7000.0, r_target=4000.0, e_target=0.5)
    assert m.eph is eph and m.v1.eph is eph
    assert (m.v1.r_park, m.v1.r_target, m.v1.e_target) == (7000.0, 4000.0, 0.5)
    assert m.name == "V2"


# ---------------------------------------------------------------------------
# Level A
# ---------------------------------------------------------------------------


def test_level_a_reproduces_v1_hohmann(model, base_v1):
    check = model.level_a(base_v1)
    assert check.miss_r < 1e-2  # km
    assert check.miss_v < 1e-8  # km/s


def test_level_a_reproduces_v1_lambert(model, base_v1):
    sol = model.v1.solve(base_v1.t0 - 14 * DAY, 230 * DAY)
    check = model.level_a(sol)
    assert check.miss_r < 1e-2
    assert check.trajectory.t_end == pytest.approx(sol.t_arr)


# ---------------------------------------------------------------------------
# Level B, open loop
# ---------------------------------------------------------------------------


def test_fly_starts_on_parking_orbit(model, base_v1):
    x = initial_guess(base_v1)
    traj = model.fly(base_v1.t0, x, base_v1.t0 + DAY)
    assert_allclose(traj(base_v1.t0), departure_state(base_v1.t0, *x, model.eph))
    r_e, _ = model.eph.state("earth", base_v1.t0)
    assert np.linalg.norm(traj.r(base_v1.t0) - r_e) == pytest.approx(R_PARK_EARTH)


def test_open_loop_v1_misses_target(model, base_v1):
    """V1's impulse in the full model: closest approach ~4e5 km, a week early,
    far from the 3796 km periapsis: the planets' pull has to be targeted out."""
    ol = model.open_loop_v1(base_v1)
    assert 1e5 < ol.d_min < SOI_MARS
    assert -15 * DAY < ol.t_min - base_v1.t_arr < 0


def test_tangent_launch_window(model):
    """Task 1: the fixed Hohmann launch comes closest at the Hohmann phase."""
    phis = np.radians([30.0, 40.0, 50.0, 60.0])
    d = [model.tangent_launch(p).d_min for p in phis]
    d_h = model.tangent_launch(model.v1.hohmann_phase()).d_min
    assert d_h < SOI_MARS < min(d)
    assert d[0] > d[1] and d[2] < d[3]  # grows away from phi_H on both sides


# ---------------------------------------------------------------------------
# Level B, targeted
# ---------------------------------------------------------------------------


def test_baseline_targeted(model, base_v1, base_v2):
    sol = base_v2.solution
    assert sol.model == "V2"
    assert sol.t0 == base_v1.t0
    assert base_v2.r_p == pytest.approx(R_ORBIT_MARS, abs=1.0)
    assert sol.t_arr == pytest.approx(base_v1.t_arr, abs=1.0)


def test_patched_conics_error(model, base_v1, base_v2):
    """eq. 7.3 for the baseline: a few m/s cheaper than V1, same time of flight."""
    err = model.patched_conics_error(base_v1, base_v2.solution)
    assert set(err) == {"dv_dep", "dv_arr", "dv_total", "dt", "c3"}
    assert err["dv_total"] == pytest.approx(err["dv_dep"] + err["dv_arr"])
    assert -0.02 < err["dv_total"] < 0.0
    assert abs(err["dt"]) < 1.0
    assert err["c3"] == pytest.approx(base_v2.solution.c3 - base_v1.c3)


def test_solve_by_dates(model, base_v1):
    res = model.solve(base_v1.t0 + 10 * DAY, 280 * DAY, prograde=False)
    assert res.b < 0
    assert res.r_p == pytest.approx(R_ORBIT_MARS, abs=1.0)
    assert res.solution.dt == pytest.approx(280 * DAY, abs=1.0)


def test_elliptic_target_orbit(base_v1):
    m = V2PlanarModel(e_target=0.858)
    res = m.solve_from(base_v1)
    assert res.solution.dv_arr < 1.0  # ~0.85 km/s into the 300 x 45000-like ellipse


def test_trajectory_sampling(base_v2):
    traj = base_v2.trajectory
    pts = V2PlanarModel.trajectory(traj, 50)
    assert pts.shape == (50, 3)
    assert_allclose(pts[0], traj.r(traj.t0))
    part = V2PlanarModel.trajectory(traj, 50, t_from=base_v2.t_soi_earth)
    assert_allclose(part[0], traj.r(base_v2.t_soi_earth))
    assert_allclose(part[-1], traj.r(traj.t_end))
    assert np.all(np.abs(pts[:, 2]) < 1e-6)  # planar


def test_rad_and_deg_consistency(model):
    """tangent_launch takes radians (like V1.time_of_phase)."""
    t_rad = model.tangent_launch(44.0 * DEG).t0
    assert t_rad == pytest.approx(model.v1.time_of_phase(44.0 * DEG))


# ---------------------------------------------------------------------------
# Launch errors (task 4)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dispersion(model, base_v2):
    return V2Dispersion(model, base_v2)


def test_dispersion_nominal_reproduces_targeting(dispersion, base_v2):
    out = dict(zip(OUTCOME_FIELDS, dispersion(np.zeros(2)), strict=True))
    assert out["entered"] == 1 and out["impact"] == 0
    assert out["b"] == pytest.approx(base_v2.b, abs=1e-3)
    assert out["r_p"] == pytest.approx(base_v2.r_p, abs=1e-3)
    assert out["d_min"] == out["r_p"]


def test_dispersion_speed_error_coefficient(dispersion):
    """db/dv ~ -1.38e5 km per m/s, near V1's closed form dr_a/dv * dv_inf/dv_p = 1.36e5."""
    h = 1e-5  # Delta b ~ 1400 km >> the ~0.5 km round-off noise
    db = (dispersion(np.array([h, 0.0]))[2] - dispersion(np.array([-h, 0.0]))[2]) / (2 * h)
    assert db * 1e-3 == pytest.approx(-1.38e5, rel=0.02)


def test_dispersion_ignores_out_of_plane(dispersion):
    a = dispersion(np.array([1e-4, 1e-3]))
    assert_allclose(dispersion(np.array([1e-4, 1e-3, 0.5])), a)


def test_dispersion_outcomes(dispersion):
    impact = dict(zip(OUTCOME_FIELDS, dispersion(np.array([0.0, -0.1 * DEG])), strict=True))
    assert impact["impact"] == 1 and np.isnan(impact["r_p"])  # b ~ 5800 km: hits Mars
    miss = dict(zip(OUTCOME_FIELDS, dispersion(np.array([6e-3, 0.0])), strict=True))
    assert miss["entered"] == 0 and np.isnan(miss["b"]) and miss["d_min"] > SOI_MARS
