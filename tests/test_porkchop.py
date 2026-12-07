from datetime import datetime

import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.conics import arrival_dv, departure_dv
from marsflight.constants import DAY, MU_EARTH, MU_MARS, MU_SUN, R_ORBIT_MARS, R_PARK_EARTH
from marsflight.ephemeris.circular import CircularEphemeris
from marsflight.ephemeris.standish import StandishEphemeris
from marsflight.lambert import lambert
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.porkchop import (
    best_for_departure,
    best_per_departure,
    interval_below,
    launch_window,
    optimum,
    pareto_front,
    phase_angle,
    porkchop_grid,
    transfer,
)
from marsflight.timeutil import t_from_datetime

STANDISH = StandishEphemeris()
T0_2026 = np.linspace(
    t_from_datetime(datetime(2026, 9, 1)), t_from_datetime(datetime(2026, 12, 31)), 25
)
DT_2026 = np.linspace(150, 420, 25) * DAY


@pytest.fixture(scope="module")
def v1():
    return V1AnalyticModel()


@pytest.fixture(scope="module")
def grid_2026():
    return porkchop_grid(STANDISH, T0_2026, DT_2026)


@pytest.fixture(scope="module")
def grid_circular(v1):
    t0 = v1.baseline().t0 + np.linspace(-60, 60, 13) * DAY
    return porkchop_grid(v1.eph, t0, np.linspace(150, 400, 11) * DAY)


# ---------------------------------------------------------------------------
# Single transfer
# ---------------------------------------------------------------------------


def test_transfer_matches_lambert_and_conics():
    t0, dt = T0_2026[10], 300 * DAY
    sol = transfer(STANDISH, t0, dt)
    r1, v_e = STANDISH.state("earth", t0)
    r2, v_m = STANDISH.state("mars", t0 + dt)
    v1, v2 = lambert(r1, r2, dt, MU_SUN)
    assert sol.model == "V3"
    assert sol.t_arr == pytest.approx(t0 + dt)
    assert_allclose(sol.v_inf_dep, v1 - v_e)
    assert_allclose(sol.v_inf_arr, v2 - v_m)
    assert sol.dv_dep == pytest.approx(
        departure_dv(np.linalg.norm(v1 - v_e), R_PARK_EARTH, MU_EARTH)
    )
    assert sol.dv_arr == pytest.approx(arrival_dv(np.linalg.norm(v2 - v_m), R_ORBIT_MARS, MU_MARS))


def test_transfer_parameters():
    t0, dt = T0_2026[10], 300 * DAY
    base = transfer(STANDISH, t0, dt)
    ell = transfer(STANDISH, t0, dt, e_target=0.858, model="X")
    assert ell.model == "X"
    assert ell.dv_dep == base.dv_dep
    assert ell.dv_arr < base.dv_arr - 1.0


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


def test_grid_on_circles_equals_v1(v1, grid_circular):
    """Same code path as V3, circular ephemeris: must reproduce V1.grid."""
    g = grid_circular
    gv = v1.grid(v1.phase(g["t0"]), g["dt"])
    for key in ("v_inf_dep", "v_inf_arr", "c3", "dv_dep", "dv_arr", "dv_total"):
        assert_allclose(g[key], gv[key], rtol=1e-10, equal_nan=True)


def test_grid_layout(grid_2026):
    g = grid_2026
    assert g["dv_total"].shape == (DT_2026.size, T0_2026.size)
    assert_allclose(g["t_arr"], T0_2026[None, :] + DT_2026[:, None])
    assert_allclose(g["c3"], g["v_inf_dep"] ** 2)
    assert_allclose(g["dv_total"], g["dv_dep"] + g["dv_arr"])
    assert np.all(np.isfinite(g["dv_total"]))  # no exact 180 deg on this grid
    assert np.any(g["dtheta"] < np.pi) and np.any(g["dtheta"] > np.pi)  # both types


def test_grid_degenerate_cells_are_nan(v1):
    """Exactly the Hohmann geometry on circles: 180 deg, Lambert undefined."""
    b = v1.baseline()
    g = porkchop_grid(v1.eph, [b.t0], [b.dt])
    assert np.isnan(g["dv_total"][0, 0])


def test_phase_angle(v1):
    t = v1.baseline().t0 + np.array([0.0, 100.0, 400.0]) * DAY
    assert_allclose(phase_angle(v1.eph, t), v1.phase(t), atol=1e-12)
    assert phase_angle(v1.eph, t[0]) == pytest.approx(v1.hohmann_phase())


# ---------------------------------------------------------------------------
# Optimum
# ---------------------------------------------------------------------------


def test_optimum_on_circles_is_hohmann(v1, grid_circular):
    b = v1.baseline()
    sol = optimum(grid_circular, v1.eph)
    assert sol.dv_total == pytest.approx(b.dv_total, abs=1e-5)
    assert sol.dt == pytest.approx(b.dt, abs=0.05 * DAY)
    assert sol.t0 == pytest.approx(b.t0, abs=0.05 * DAY)


def test_optimum_2026(grid_2026, v1):
    """V3 window 2026: type II, end of October, a little cheaper than V1's Hohmann."""
    sol = optimum(grid_2026, STANDISH)
    assert sol.dv_total <= np.nanmin(grid_2026["dv_total"])
    assert (
        t_from_datetime(datetime(2026, 10, 15)) < sol.t0 < t_from_datetime(datetime(2026, 11, 15))
    )
    assert 280 * DAY < sol.dt < 340 * DAY
    assert abs(sol.dv_total - v1.baseline().dv_total) < 0.3


@pytest.mark.parametrize("kind", ["I", "II"])
def test_optimum_by_type(grid_2026, kind):
    sol = optimum(grid_2026, STANDISH, transfer_type=kind)
    angle = np.arctan2(np.linalg.norm(np.cross(sol.r1, sol.r2)), sol.r1 @ sol.r2)
    if kind == "II":
        angle = 2 * np.pi - angle
    assert (angle <= np.pi + 1e-9) if kind == "I" else (angle >= np.pi - 1e-9)
    mask = (grid_2026["dtheta"] < np.pi) if kind == "I" else (grid_2026["dtheta"] > np.pi)
    assert sol.dv_total <= np.nanmin(np.where(mask, grid_2026["dv_total"], np.nan)) + 1e-12


def test_optimum_best_of_both_types(grid_2026):
    both = optimum(grid_2026, STANDISH)
    each = [optimum(grid_2026, STANDISH, transfer_type=k).dv_total for k in ("I", "II")]
    assert both.dv_total == pytest.approx(min(each))


def test_optimum_by_c3(grid_2026):
    by_dv = optimum(grid_2026, STANDISH)
    by_c3 = optimum(grid_2026, STANDISH, key="c3")
    assert by_c3.c3 <= by_dv.c3
    assert by_c3.dv_total >= by_dv.dv_total


def test_optimum_missing_type():
    g = porkchop_grid(STANDISH, T0_2026[:5], np.array([150.0, 170.0]) * DAY)  # short: type I only
    with pytest.raises(ValueError, match="type II"):
        optimum(g, STANDISH, transfer_type="II")


# ---------------------------------------------------------------------------
# Pareto front, possible departures, launch window
# ---------------------------------------------------------------------------


def test_pareto_front(grid_2026):
    p = pareto_front(grid_2026, STANDISH)
    step = T0_2026[1] - T0_2026[0]
    row_min = np.nanmin(grid_2026["dv_total"], axis=1)
    assert np.all(p["dv_total"] <= row_min + 1e-12)
    assert np.all(np.abs(p["t0"] - T0_2026[np.nanargmin(grid_2026["dv_total"], axis=1)]) <= step)
    assert_allclose(p["dt"], DT_2026)
    k = int(np.argmin(p["dv_total"]))
    assert np.all(np.diff(p["dv_total"][: k + 1]) < 0)  # shorter flights cost more


def test_pareto_front_nan_rows(grid_2026):
    g = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in grid_2026.items()}
    g["dv_total"][3] = np.nan
    p = pareto_front(g, STANDISH)
    assert np.isnan(p["dv_total"][3]) and np.isnan(p["t0"][3])
    assert np.isfinite(p["dv_total"][4])


def test_best_per_departure(grid_2026):
    phi = best_per_departure(grid_2026)
    assert_allclose(phi["dv_total"], np.nanmin(grid_2026["dv_total"], axis=0))
    j = 7
    i = int(np.nanargmin(grid_2026["dv_total"][:, j]))
    assert phi["dt"][j] == DT_2026[i]


def test_launch_window(grid_2026):
    best = np.nanmin(grid_2026["dv_total"])
    assert launch_window(grid_2026, best - 0.01) is None
    narrow = launch_window(grid_2026, best + 0.2)
    wide = launch_window(grid_2026, best + 0.6)
    t_best = T0_2026[np.nanargmin(best_per_departure(grid_2026)["dv_total"])]
    assert narrow[0] < t_best < narrow[1]
    assert wide[0] < narrow[0] and narrow[1] < wide[1]
    # edges interpolated to the budget
    phi = best_per_departure(grid_2026)
    assert np.interp(narrow[0], T0_2026, phi["dv_total"]) == pytest.approx(best + 0.2)


def test_launch_window_cut_at_grid_edge(grid_2026):
    assert launch_window(grid_2026, 100.0) == (T0_2026[0], T0_2026[-1])


def test_window_2026_dates(grid_2026):
    """dv budget of +0.3 km/s over the optimum: a window of about a month around late October."""
    w = launch_window(grid_2026, np.nanmin(grid_2026["dv_total"]) + 0.3)
    assert t_from_datetime(datetime(2026, 9, 25)) < w[0] < t_from_datetime(datetime(2026, 10, 25))
    assert t_from_datetime(datetime(2026, 11, 5)) < w[1] < t_from_datetime(datetime(2026, 12, 5))


def test_circular_ephemeris_is_ephemeris_agnostic():
    """porkchop accepts any Ephemeris: a shifted circle moves the optimum by the phase."""
    eph = CircularEphemeris(lambda0={"mars": 0.0})
    t0 = np.linspace(0, 800, 41) * DAY
    g = porkchop_grid(eph, t0, np.linspace(200, 320, 7) * DAY)
    sol = optimum(g, eph)
    assert sol.dv_total == pytest.approx(V1AnalyticModel(eph).baseline().dv_total, abs=1e-4)


def test_interval_below():
    x = np.arange(10.0)
    y = (x - 4.0) ** 2  # min at 4
    lo, hi = interval_below(x, y, 4.0)
    assert (lo, hi) == pytest.approx((2.0, 6.0))
    lo, hi = interval_below(x, y, 2.5)  # between nodes: linear interpolation
    assert lo == pytest.approx(3 - 1.5 / 3) and hi == pytest.approx(5 + 1.5 / 3)
    assert interval_below(x, y, -1.0) is None
    assert interval_below(x, y, 100.0) == (0.0, 9.0)  # cut at the ends


def test_interval_below_stops_at_gaps():
    """Only the part connected to the minimum counts; NaN nodes are outside."""
    x = np.arange(8.0)
    y = np.array([5.0, 5, 1, 0, 1, np.nan, 0.2, 5])
    lo, hi = interval_below(x, y, 2.0)
    assert lo == pytest.approx(1.75)  # interpolated between 1 (y=5) and 2 (y=1)
    assert hi == 4.0  # NaN neighbour: the edge stays at the last valid node


def test_best_for_departure_is_min_over_dt():
    t0 = T0_2026[12]
    sol = best_for_departure(STANDISH, t0, (150 * DAY, 420 * DAY))
    assert sol.t0 == t0
    column = porkchop_grid(STANDISH, [t0], np.linspace(150, 420, 271) * DAY)["dv_total"][:, 0]
    assert sol.dv_total <= np.nanmin(column) + 1e-9
    assert 150 * DAY <= sol.dt <= 420 * DAY


def test_best_for_departure_on_circles_is_v1_phase_optimum(v1):
    """Same answer as V1.optimal_for_phase for the phase angle of that date."""
    t0 = v1.baseline().t0 - 20 * DAY
    sol = best_for_departure(v1.eph, t0, (80 * DAY, 450 * DAY))
    ref = v1.optimal_for_phase(v1.phase(t0))
    assert sol.dv_total == pytest.approx(ref["dv_total"], abs=1e-6)
    assert sol.dt == pytest.approx(ref["dt"], abs=0.05 * DAY)


def test_best_for_departure_no_transfer():
    eph = CircularEphemeris()
    with pytest.raises(ValueError, match="no valid transfer"):
        best_for_departure(eph, 0.0, (-10 * DAY, -1 * DAY))
