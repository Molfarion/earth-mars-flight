from datetime import datetime

import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.constants import AU, DAY, R_ORBIT_MARS, R_PARK_EARTH
from marsflight.ephemeris.circular import CircularEphemeris
from marsflight.ephemeris.de440 import DEFAULT_KERNEL, DE440Ephemeris
from marsflight.ephemeris.standish import StandishEphemeris
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.models.v3_patched import DT_RANGE, WINDOW_2026, V3PatchedModel
from marsflight.porkchop import transfer
from marsflight.timeutil import t_from_datetime


@pytest.fixture(scope="module")
def model():
    return V3PatchedModel()


@pytest.fixture(scope="module")
def base(model):
    return model.baseline()


@pytest.fixture(scope="module")
def small_grid(model):
    return model.grid(np.linspace(*WINDOW_2026, 19), np.linspace(*DT_RANGE, 19))


def test_defaults(model):
    assert model.name == "V3"
    assert isinstance(model.eph, StandishEphemeris)
    assert (model.r_park, model.r_target, model.e_target) == (R_PARK_EARTH, R_ORBIT_MARS, 0.0)


def test_solve_is_porkchop_transfer(model):
    t0 = t_from_datetime(datetime(2026, 11, 1))
    sol = model.solve(t0, 300 * DAY)
    ref = transfer(model.eph, t0, 300 * DAY)
    assert sol.model == "V3"
    assert sol.dv_total == pytest.approx(ref.dv_total)
    assert_allclose(sol.v1, ref.v1)


def test_parameters_reach_transfer():
    t0 = t_from_datetime(datetime(2026, 11, 1))
    ell = V3PatchedModel(e_target=0.858).solve(t0, 300 * DAY)
    low = V3PatchedModel(r_park=R_PARK_EARTH + 300).solve(t0, 300 * DAY)
    base = V3PatchedModel().solve(t0, 300 * DAY)
    assert ell.dv_arr < base.dv_arr - 1.0
    assert low.dv_dep < base.dv_dep  # higher parking orbit: smaller dv (closer to escape)


def test_baseline_2026(base):
    """V3 baseline: type II, 31.10.2026, ~311 days, dv 5.678 km/s."""
    assert (
        t_from_datetime(datetime(2026, 10, 30)) < base.t0 < t_from_datetime(datetime(2026, 11, 1))
    )
    assert base.dt / DAY == pytest.approx(311.1, abs=0.5)
    assert base.dv_total == pytest.approx(5.678, abs=0.002)
    assert base.c3 == pytest.approx(9.23, abs=0.01)
    angle = np.arctan2(np.cross(base.r1, base.r2)[2], base.r1 @ base.r2) % (2 * np.pi)
    assert angle > np.pi  # type II


def test_baseline_cached(model, base):
    assert model.baseline() is base


def test_baseline_matches_finer_grid(model, base, small_grid):
    """The coarse default scan finds the same optimum as another grid."""
    other = model.optimum(small_grid)
    assert other.dv_total == pytest.approx(base.dv_total, abs=1e-6)
    assert other.t0 == pytest.approx(base.t0, abs=0.01 * DAY)


def test_grid_default_axes(model):
    t0, dt = model.default_axes(7, 5)
    assert t0[0] == WINDOW_2026[0] and t0[-1] == WINDOW_2026[1] and t0.size == 7
    assert dt[0] == DT_RANGE[0] and dt[-1] == DT_RANGE[1] and dt.size == 5
    g = model.grid(t0, dt)
    assert g["dv_total"].shape == (5, 7)


def test_pareto_and_window(model, small_grid, base):
    p = model.pareto(small_grid)
    assert np.nanmin(p["dv_total"]) >= base.dv_total - 1e-6
    w = model.window_for_budget(base.dv_total + 0.3, small_grid)
    assert w[0] < base.t0 < w[1]
    assert model.window_for_budget(base.dv_total - 0.1, small_grid) is None


def test_best_for_departure(model, base):
    """At the optimal date the best dt is the optimum's; ten days later dv is higher."""
    sol = model.best_for_departure(base.t0)
    assert sol.dv_total == pytest.approx(base.dv_total, abs=1e-6)
    assert sol.dt == pytest.approx(base.dt, abs=0.05 * DAY)
    later = model.best_for_departure(base.t0 + 10 * DAY)
    assert base.dv_total + 0.03 < later.dv_total < base.dv_total + 0.1


def test_best_for_flight_time(model, base):
    """For the optimum's dt the best date is the optimum's; 180 days cost much more."""
    same = model.best_for_flight_time(base.dt)
    assert same.dv_total == pytest.approx(base.dv_total, abs=1e-5)
    assert same.t0 == pytest.approx(base.t0, abs=0.05 * DAY)
    fast = model.best_for_flight_time(180 * DAY)
    assert fast.dt == 180 * DAY
    assert fast.dv_total == pytest.approx(8.365, abs=0.005)  # task 5


def test_phase(model, base):
    """V3 departs at ~62.6 deg, far from V1's Hohmann 44.3 deg (eccentric Mars, type II)."""
    assert np.degrees(model.phase(base.t0)) == pytest.approx(62.6, abs=0.5)


def test_trajectory_ends_at_mars(model, base):
    pts = model.trajectory(base, 60)
    assert pts.shape == (60, 3)
    assert_allclose(pts[0], base.r1)
    assert np.linalg.norm(pts[-1] - base.r2) < 1e-3  # km
    r_m, _ = model.eph.state("mars", base.t_arr)
    assert_allclose(base.r2, r_m)
    assert 0.005 * AU < np.abs(pts[:, 2]).max() < 0.05 * AU  # out of the ecliptic


def test_planet_track(model, base):
    track = model.planet_track("mars", base.t0, base.t_arr, 11)
    assert track.shape == (11, 3)
    assert_allclose(track[-1], model.eph.state("mars", base.t_arr)[0])


def test_circular_ephemeris_reduces_to_v1():
    """With V1's circles the V3 machinery gives the Hohmann transfer of V1."""
    v1 = V1AnalyticModel()
    b = v1.baseline()
    m = V3PatchedModel(
        eph=CircularEphemeris(),
        window=(b.t0 - 30 * DAY, b.t0 + 30 * DAY),
        dt_range=(200 * DAY, 320 * DAY),
    )
    sol = m.baseline()
    assert sol.dv_total == pytest.approx(b.dv_total, abs=1e-5)
    assert sol.t0 == pytest.approx(b.t0, abs=0.05 * DAY)


# ---------------------------------------------------------------------------
# Published reference: Burke, Falck, McGuire, "Interplanetary Mission Design
# Handbook: Earth-to-Mars Mission Opportunities 2026 to 2045", NASA/TM-2010-216764,
# Table 2 (MIDAS, patched conics, 2-day grid, values rounded to 0.01).
# ---------------------------------------------------------------------------


def test_nasa_2026_min_c3_type_ii(model):
    """NASA: 31.10.2026 -> 19.08.2027, C3 = 9.144 km^2/s^2, v_inf,a = 2.729 km/s."""
    sol = model.optimum(key="c3", transfer_type="II")
    assert abs(sol.t0 - t_from_datetime(datetime(2026, 10, 31))) < 1.5 * DAY
    # C3 is flat along the arrival date and the reference grid step is 2 days
    assert abs(sol.t_arr - t_from_datetime(datetime(2027, 8, 19))) < 3 * DAY
    assert sol.c3 == pytest.approx(9.144, abs=0.02)
    assert np.linalg.norm(sol.v_inf_arr) == pytest.approx(2.729, abs=0.04)


def test_nasa_2026_min_arrival_v_inf_type_ii(model):
    """NASA: 06.11.2026 -> 08.09.2027, C3 = 9.646, v_inf,a = 2.565 km/s."""
    sol = model.optimum(key="v_inf_arr", transfer_type="II")
    assert abs(sol.t0 - t_from_datetime(datetime(2026, 11, 6))) < 1.5 * DAY
    assert abs(sol.t_arr - t_from_datetime(datetime(2027, 9, 8))) < 1.5 * DAY
    assert np.linalg.norm(sol.v_inf_arr) == pytest.approx(2.565, abs=0.01)
    assert sol.c3 == pytest.approx(9.646, abs=0.1)


# ---------------------------------------------------------------------------
# Standish vs DE440 (stage 6)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not DEFAULT_KERNEL.exists(), reason="data/kernels/de440s.bsp not downloaded")
def test_standish_vs_de440_optimum(base):
    """The approximate ephemeris costs < 2 m/s and < 1 hour at the 2026 optimum
    (measured: 0.6 m/s, 8 min; C3 9.228 vs 9.233)."""
    with DE440Ephemeris() as eph:
        exact = V3PatchedModel(eph=eph).optimum()
    assert abs(exact.dv_total - base.dv_total) < 2e-3
    assert abs(exact.t0 - base.t0) < 3600.0
    assert abs(exact.dt - base.dt) < 0.2 * DAY
    assert exact.c3 == pytest.approx(base.c3, abs=0.02)
