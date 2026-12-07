from datetime import datetime

import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.constants import (
    A_EARTH,
    A_MARS,
    DAY,
    DEG,
    MU_SUN,
    R_MARS,
    R_ORBIT_MARS,
)
from marsflight.ephemeris.circular import CircularEphemeris
from marsflight.kepler import propagate_kepler
from marsflight.models.v1_analytic import TangentTransfer, V1AnalyticModel
from marsflight.results import TransferSolution
from marsflight.timeutil import datetime_from_t, t_from_datetime


@pytest.fixture(scope="module")
def model():
    return V1AnalyticModel()


@pytest.fixture(scope="module")
def model300():
    """Target periapsis 300 km, as in the reference tables of MODEL-V1-ANALYTIC.md."""
    return V1AnalyticModel(r_target=R_MARS + 300.0)


@pytest.fixture(scope="module")
def baseline(model):
    return model.baseline()


# ---------------------------------------------------------------------------
# TransferSolution
# ---------------------------------------------------------------------------


def test_transfer_solution_properties(baseline):
    assert isinstance(baseline, TransferSolution)
    assert baseline.model == "V1"
    assert baseline.t_arr == pytest.approx(baseline.t0 + baseline.dt)
    assert baseline.c3 == pytest.approx(np.linalg.norm(baseline.v_inf_dep) ** 2)
    assert baseline.dv_total == pytest.approx(baseline.dv_dep + baseline.dv_arr)


# ---------------------------------------------------------------------------
# Phase angle and windows (V1 §2)
# ---------------------------------------------------------------------------


def test_phase_rate_and_synodic_period(model):
    assert model.phase_rate * DAY / DEG == pytest.approx(-0.4616, abs=1e-4)
    assert model.synodic_period() / DAY == pytest.approx(779.93, abs=0.01)


def test_phase_range(model):
    t = np.linspace(0, 3e9, 1000)
    phi = model.phase(t)
    assert np.all(phi >= -np.pi) and np.all(phi < np.pi)


def test_hohmann_phase(model):
    assert model.hohmann_phase() / DEG == pytest.approx(44.346, abs=1e-3)


@pytest.mark.parametrize("phi_deg", [-170.0, -30.0, 0.0, 44.3, 120.0, 179.0])
def test_time_of_phase(model, phi_deg):
    t_from = t_from_datetime(datetime(2026, 1, 1))
    t = model.time_of_phase(phi_deg * DEG, t_from)
    assert t_from <= t < t_from + model.synodic_period()
    assert model.phase(t) == pytest.approx(phi_deg * DEG, abs=1e-9)


def test_time_of_phase_at_start_returns_start(model):
    t_from = 5.0e8
    assert model.time_of_phase(model.phase(t_from), t_from) == pytest.approx(t_from, abs=1e-3)


def test_hohmann_windows_dates(model):
    """Window dates of V1 §2.2 (the table rounds 15.11.2026 23:32 up to 16.11)."""
    dates = [datetime_from_t(t) for t in model.hohmann_windows(n=3)]
    expected = [datetime(2026, 11, 16), datetime(2029, 1, 4), datetime(2031, 2, 22)]
    for got, exp in zip(dates, expected, strict=True):
        assert abs((got - exp).total_seconds()) < 1.5 * DAY


def test_hohmann_windows_spacing(model):
    t = model.hohmann_windows(n=4)
    assert_allclose(np.diff(t), model.synodic_period())


def test_custom_ephemeris_phase(model):
    """With lambda0 the phase at t_ref is exactly what was set."""
    eph = CircularEphemeris(lambda0={"earth": 0.0, "mars": 0.7}, t_ref=1.0e8)
    m = V1AnalyticModel(eph=eph)
    assert m.phase(1.0e8) == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# Baseline Hohmann transfer (V1 §3, §5)
# ---------------------------------------------------------------------------


def test_baseline_reference(baseline):
    assert datetime_from_t(baseline.t0).date() == datetime(2026, 11, 15).date()
    assert baseline.dt / DAY == pytest.approx(258.871, abs=1e-3)
    assert np.linalg.norm(baseline.v_inf_dep) == pytest.approx(2.94480, abs=1e-5)
    assert np.linalg.norm(baseline.v_inf_arr) == pytest.approx(2.64898, abs=1e-5)
    assert baseline.c3 == pytest.approx(8.672, abs=1e-3)
    assert baseline.dv_dep == pytest.approx(3.6114, abs=1e-4)
    assert baseline.dv_arr == pytest.approx(2.0800, abs=1e-4)
    assert baseline.dv_total == pytest.approx(5.6914, abs=1e-4)


def test_baseline_geometry(model, baseline):
    """Departure from Earth, arrival at Mars on the opposite side, tangential velocities."""
    r_e, _ = model.eph.state("earth", baseline.t0)
    r_m, _ = model.eph.state("mars", baseline.t_arr)
    assert_allclose(baseline.r1, r_e)
    assert_allclose(baseline.r2, r_m)
    assert_allclose(baseline.r2 / A_MARS, -baseline.r1 / A_EARTH, atol=1e-12)
    assert baseline.r1 @ baseline.v1 == pytest.approx(0.0, abs=1e-6 * A_EARTH)
    assert model.phase(baseline.t0) == pytest.approx(model.hohmann_phase(), abs=1e-9)


def test_baseline_propagates_to_mars(model, baseline):
    r, v = propagate_kepler(baseline.r1, baseline.v1, baseline.dt, MU_SUN)
    assert_allclose(r, baseline.r2, rtol=0, atol=1e-6)
    assert_allclose(v, baseline.v2, rtol=0, atol=1e-9)


def test_baseline_from_other_date(model):
    b = model.baseline(t_from=t_from_datetime(datetime(2028, 1, 1)))
    assert datetime_from_t(b.t0).year == 2029
    assert b.dv_total == pytest.approx(model.baseline().dv_total)


# ---------------------------------------------------------------------------
# Lambert transfers
# ---------------------------------------------------------------------------


def test_solve_matches_baseline_near_hohmann(model, baseline):
    """Lambert one second off the Hohmann time is practically the Hohmann transfer."""
    sol = model.solve(baseline.t0, baseline.dt + 1.0)
    assert sol.dv_total == pytest.approx(baseline.dv_total, abs=1e-4)


def test_solve_closes_on_mars(model, baseline):
    sol = model.solve(baseline.t0, 200 * DAY)
    r_m, _ = model.eph.state("mars", sol.t_arr)
    assert_allclose(sol.r2, r_m)
    r, _ = propagate_kepler(sol.r1, sol.v1, sol.dt, MU_SUN)
    assert_allclose(r, r_m, rtol=0, atol=1e-3)


def test_solve_phase_same_as_solve(model, baseline):
    t_from = baseline.t0 - 10 * DAY
    sol = model.solve_phase(model.phase(baseline.t0), 200 * DAY, t_from=t_from)
    assert sol.t0 == pytest.approx(baseline.t0, abs=1e-3)
    assert sol.dv_total == pytest.approx(model.solve(baseline.t0, 200 * DAY).dv_total)


def test_transfer_angle(model):
    phi0 = model.hohmann_phase()
    assert model.transfer_angle(phi0, model.hohmann.tof) == pytest.approx(np.pi, abs=1e-12)


# ---------------------------------------------------------------------------
# Tangent-launch family (V1 §4.2, table)
# ---------------------------------------------------------------------------

TANGENT_TABLE = [
    # e, dt days, dtheta deg, phi0 deg, dv_dep, dv_arr, dv_total (target 300 km)
    (0.22, 209.8, 155.0, 45.0, 3.66, 2.59, 6.25),
    (0.25, 176.6, 135.9, 43.4, 3.77, 3.65, 7.43),
    (0.30, 149.1, 119.3, 41.2, 3.99, 5.16, 9.15),
    (0.40, 120.6, 101.7, 38.5, 4.50, 7.61, 12.12),
]


@pytest.mark.parametrize("row", TANGENT_TABLE, ids=[f"e={r[0]}" for r in TANGENT_TABLE])
def test_tangent_transfer_table(model300, row):
    e, dt, dtheta, phi0, dv_dep, dv_arr, dv_tot = row
    t = model300.tangent_transfer(e)
    assert isinstance(t, TangentTransfer)
    assert t.dt / DAY == pytest.approx(dt, abs=0.05)
    assert t.dtheta / DEG == pytest.approx(dtheta, abs=0.05)
    assert t.phi0 / DEG == pytest.approx(phi0, abs=0.05)
    assert t.dv_dep == pytest.approx(dv_dep, abs=0.005)
    assert t.dv_arr == pytest.approx(dv_arr, abs=0.005)
    assert t.dv_total == pytest.approx(dv_tot, abs=0.01)


def test_tangent_transfer_hohmann_limit(model):
    t = model.tangent_transfer(model.hohmann.e)
    assert t.dt == pytest.approx(model.hohmann.tof, rel=1e-9)
    assert t.dtheta == pytest.approx(np.pi, abs=1e-6)
    assert t.phi0 == pytest.approx(model.hohmann_phase(), abs=1e-6)
    assert t.gamma2 == pytest.approx(0.0, abs=1e-6)
    assert t.v_inf_dep == pytest.approx(model.hohmann.dv1, rel=1e-9)
    assert t.v_inf_arr == pytest.approx(model.hohmann.dv2, rel=1e-6)


def test_tangent_transfer_continuous_through_parabola(model):
    """Ellipse, parabola and hyperbola branches agree at e = 1."""
    dts = [model.tangent_transfer(e).dt for e in (1 - 1e-6, 1.0, 1 + 1e-6)]
    assert_allclose(dts, dts[1], rtol=1e-5)


def test_tangent_transfer_agrees_with_lambert(model):
    """The tangent transfer is one particular Lambert solution with the same (phi0, dt)."""
    t = model.tangent_transfer(0.3)
    sol = model.solve_phase(t.phi0, t.dt)
    assert sol.dv_dep == pytest.approx(t.dv_dep, abs=1e-6)
    assert sol.dv_arr == pytest.approx(t.dv_arr, abs=1e-6)


def test_tangent_transfer_faster_with_higher_e(model):
    dts = [model.tangent_transfer(e).dt for e in (0.21, 0.25, 0.4, 0.8, 1.2, 2.0)]
    assert np.all(np.diff(dts) < 0)


def test_tangent_transfer_rejects_low_e(model):
    with pytest.raises(ValueError, match="does not reach Mars"):
        model.tangent_transfer(0.15)


# ---------------------------------------------------------------------------
# Parameter space (V1 §6)
# ---------------------------------------------------------------------------


def test_grid_shapes_and_keys(model):
    phi0 = np.linspace(-30, 90, 7) * DEG
    dt = np.linspace(100, 400, 5) * DAY
    g = model.grid(phi0, dt)
    for key in ("dtheta", "v_inf_dep", "v_inf_arr", "c3", "dv_dep", "dv_arr", "dv_total"):
        assert g[key].shape == (5, 7), key
    assert_allclose(g["phi0"], phi0)
    assert_allclose(g["dt"], dt)
    assert_allclose(g["c3"], g["v_inf_dep"] ** 2)


def test_grid_point_matches_solve(model):
    phi0, dt = 30 * DEG, 180 * DAY
    g = model.grid([phi0], [dt])
    sol = model.solve_phase(phi0, dt)
    assert g["dv_total"][0, 0] == pytest.approx(sol.dv_total, rel=1e-9)
    assert g["c3"][0, 0] == pytest.approx(sol.c3, rel=1e-9)


def test_grid_degenerate_point_is_nan(model):
    g = model.grid([model.hohmann_phase()], [model.hohmann.tof])
    assert np.isnan(g["dv_total"][0, 0])


def test_grid_minimum_is_hohmann(model, baseline):
    """V1 §10, check 4: the global minimum of the grid is at the Hohmann transfer."""
    phi0 = np.linspace(30, 60, 31) * DEG
    dt = np.linspace(230, 290, 31) * DAY
    g = model.grid(phi0, dt)
    i, j = np.unravel_index(np.nanargmin(g["dv_total"]), g["dv_total"].shape)
    assert g["dt"][i] / DAY == pytest.approx(258.9, abs=2.5)
    assert g["phi0"][j] / DEG == pytest.approx(44.3, abs=1.5)
    assert np.nanmin(g["dv_total"]) == pytest.approx(baseline.dv_total, abs=0.01)
    assert np.nanmin(g["dv_total"]) >= baseline.dv_total - 1e-6


PARETO_TABLE = [
    # dt days, dtheta* deg, phi0* deg, dv* (target 300 km), V1 §6.4 (0.5 deg grid)
    (120, 85, 22, 9.99),
    (180, 127, 32, 6.72),
    (230, 161, 41, 5.82),
    (300, 204, 46, 5.92),
    (400, 236, 26, 7.61),
]


@pytest.mark.parametrize("row", PARETO_TABLE, ids=[f"{r[0]}d" for r in PARETO_TABLE])
def test_optimal_for_dt_table(model300, row):
    dt, dtheta, phi0, dv = row
    opt = model300.optimal_for_dt(dt * DAY)
    assert opt["dtheta"] / DEG == pytest.approx(dtheta, abs=1.0)
    assert opt["phi0"] / DEG == pytest.approx(phi0, abs=1.0)
    assert opt["dv_total"] == pytest.approx(dv, abs=0.02)


def test_optimal_for_dt_is_minimum(model):
    """Neighbouring phase angles are not cheaper."""
    dt = 180 * DAY
    opt = model.optimal_for_dt(dt)
    g = model.grid(opt["phi0"] + np.array([-2, -0.5, 0.5, 2]) * DEG, [dt])
    assert np.all(g["dv_total"] >= opt["dv_total"] - 1e-9)


def test_pareto_shape_of_curve(model):
    """Shorter than Hohmann: cost rises as dt falls; longer: also rises (V1 §6.4)."""
    dts = np.array([150, 200, 259, 320]) * DAY
    p = model.pareto(dts)
    assert p["dv_total"].shape == (4,)
    assert p["dv_total"][0] > p["dv_total"][1] > p["dv_total"][2]
    assert p["dv_total"][3] > p["dv_total"][2]
    assert p["dv_total"][2] == pytest.approx(model.baseline().dv_total, abs=0.01)


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def test_trajectory(model, baseline):
    pts = model.trajectory(baseline, n_points=50)
    assert pts.shape == (50, 3)
    assert_allclose(pts[0], baseline.r1)
    assert_allclose(pts[-1], baseline.r2, rtol=0, atol=1e-3)
    radii = np.linalg.norm(pts, axis=1)
    assert np.all(np.diff(radii) > 0)  # perihelion -> aphelion
    assert radii[0] == pytest.approx(A_EARTH) and radii[-1] == pytest.approx(A_MARS)


def test_target_orbit_affects_only_arrival():
    circ = V1AnalyticModel().baseline()
    ell = V1AnalyticModel(r_target=R_ORBIT_MARS, e_target=0.8).baseline()
    assert ell.dv_dep == pytest.approx(circ.dv_dep)
    assert ell.dv_arr < circ.dv_arr


# ---------------------------------------------------------------------------
# Phi(phi0): best transfer for a given phase angle (eqs. 6.1-6.2)
# ---------------------------------------------------------------------------


def test_optimal_for_phase_at_hohmann(model):
    """At the Hohmann phase the best transfer is the Hohmann transfer itself."""
    best = model.optimal_for_phase(model.hohmann_phase())
    b = model.baseline()
    assert best["dv_total"] == pytest.approx(b.dv_total, abs=1e-6)
    assert best["dt"] == pytest.approx(b.dt, abs=0.05 * DAY)
    assert best["dtheta"] == pytest.approx(np.pi, abs=1e-3)


def test_optimal_for_phase_is_min_over_dt(model):
    phi0 = 30 * DEG
    best = model.optimal_for_phase(phi0)
    dts = np.linspace(80, 450, 371) * DAY
    g = model.grid([phi0], dts)
    assert best["dv_total"] <= np.nanmin(g["dv_total"]) + 1e-9
    assert best["dtheta"] == pytest.approx(model.transfer_angle(phi0, best["dt"]))
    assert best["dv_total"] == pytest.approx(best["dv_dep"] + best["dv_arr"])


def test_optimal_for_phase_respects_dt_range(model):
    best = model.optimal_for_phase(model.hohmann_phase(), dt_range=(100 * DAY, 200 * DAY))
    assert 100 * DAY <= best["dt"] <= 200 * DAY
    assert best["dv_total"] > model.baseline().dv_total + 0.1


def test_phase_profile_and_window(model):
    phi = np.radians(np.arange(0, 91, 2.0))
    profile = model.phase_profile(phi)
    assert_allclose(profile["phi0"], phi)
    k = int(np.argmin(profile["dv_total"]))
    assert abs(profile["phi0"][k] - model.hohmann_phase()) < 2.1 * DEG

    w = model.phase_window(profile, 6.0)
    assert w[0] < model.hohmann_phase() < w[1]
    assert np.interp(w[0], phi, profile["dv_total"]) == pytest.approx(6.0, abs=1e-12)
    assert model.window_duration(w) == pytest.approx((w[1] - w[0]) / abs(model.phase_rate))
    # wider budget, wider window; window of 6 km/s ~ 28 deg ~ 61 days (task 1)
    w2 = model.phase_window(profile, 6.5)
    assert w2[0] < w[0] and w[1] < w2[1]
    assert model.window_duration(w) / DAY == pytest.approx(60.6, abs=1.5)
    assert model.phase_window(profile, 5.0) is None
