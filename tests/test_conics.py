import numpy as np
import pytest
from numpy.testing import assert_allclose

from marsflight.conics import (
    HohmannResult,
    arrival_dv,
    departure_dv,
    departure_hyperbola,
    eccentricity_from_radii,
    hohmann,
    hohmann_phase,
    impact_parameter,
    soi_radius,
)
from marsflight.constants import (
    A_EARTH,
    A_MARS,
    DAY,
    DEG,
    H_APO_MARS_ELLIPTIC,
    H_PERI_MARS_ELLIPTIC,
    MU_EARTH,
    MU_MARS,
    MU_SUN,
    R_EARTH,
    R_MARS,
    R_ORBIT_MARS,
    R_PARK_EARTH,
)

# Reference values (MODEL-V1-ANALYTIC.md §3, §5; recomputed with our constants:
# parking orbit 200 km at Earth, target orbit 400 km at Mars)
V_INF_DEP = 2.944_80  # km/s
V_INF_ARR = 2.648_98  # km/s

R_P_ELLIPTIC = R_MARS + H_PERI_MARS_ELLIPTIC
R_A_ELLIPTIC = R_MARS + H_APO_MARS_ELLIPTIC


@pytest.fixture(scope="module")
def earth_mars():
    return hohmann(A_EARTH, A_MARS, MU_SUN)


# ---------------------------------------------------------------------------
# Hohmann transfer
# ---------------------------------------------------------------------------


def test_hohmann_returns_dataclass(earth_mars):
    assert isinstance(earth_mars, HohmannResult)


def test_hohmann_earth_mars_reference(earth_mars):
    h = earth_mars
    assert h.a == pytest.approx((A_EARTH + A_MARS) / 2)
    assert h.e == pytest.approx(0.207_515, abs=1e-6)
    assert h.tof / DAY == pytest.approx(258.871, abs=1e-3)
    assert h.v1 == pytest.approx(32.7295, abs=1e-4)
    assert h.v2 == pytest.approx(21.4802, abs=1e-4)
    assert h.dv1 == pytest.approx(V_INF_DEP, abs=1e-5)
    assert h.dv2 == pytest.approx(V_INF_ARR, abs=1e-5)


def test_hohmann_ellipse_touches_both_orbits(earth_mars):
    """Perihelion at r1 and aphelion at r2."""
    h = earth_mars
    assert h.a * (1 - h.e) == pytest.approx(A_EARTH, rel=1e-14)
    assert h.a * (1 + h.e) == pytest.approx(A_MARS, rel=1e-14)


def test_hohmann_angular_momentum_conserved(earth_mars):
    """At the apsides the velocity is perpendicular to r, so r1 v1 = r2 v2."""
    assert A_EARTH * earth_mars.v1 == pytest.approx(A_MARS * earth_mars.v2, rel=1e-13)


def test_hohmann_inward_is_mirror(earth_mars):
    back = hohmann(A_MARS, A_EARTH, MU_SUN)
    assert back.a == pytest.approx(earth_mars.a)
    assert back.e == pytest.approx(earth_mars.e)
    assert back.tof == pytest.approx(earth_mars.tof)
    assert back.dv1 == pytest.approx(earth_mars.dv2)
    assert back.dv2 == pytest.approx(earth_mars.dv1)
    assert back.dv1 > 0 and back.dv2 > 0


def test_hohmann_same_orbit_is_free():
    h = hohmann(A_EARTH, A_EARTH, MU_SUN)
    assert h.e == 0.0
    assert h.dv1 == pytest.approx(0.0, abs=1e-12)
    assert h.dv2 == pytest.approx(0.0, abs=1e-12)
    # half of the circular period
    assert h.tof == pytest.approx(np.pi * np.sqrt(A_EARTH**3 / MU_SUN))


def test_hohmann_leo_to_geo():
    """Classic LEO 300 km -> GEO transfer: total ~3.89 km/s, ~5.28 h."""
    h = hohmann(R_EARTH + 300.0, 42_164.0, MU_EARTH)
    assert h.dv1 + h.dv2 == pytest.approx(3.89, abs=0.01)
    assert h.tof / 3600 == pytest.approx(5.275, abs=0.001)


@pytest.mark.parametrize("r1, r2", [(0.0, A_MARS), (A_EARTH, -1.0)])
def test_hohmann_rejects_nonpositive_radius(r1, r2):
    with pytest.raises(ValueError):
        hohmann(r1, r2, MU_SUN)


def test_hohmann_phase_reference():
    assert hohmann_phase(A_EARTH, A_MARS, MU_SUN) / DEG == pytest.approx(44.346, abs=1e-3)


def test_hohmann_phase_closed_form():
    """phi_H = pi [1 - ((r1 + r2) / (2 r2))^(3/2)] (eq. 3.5)."""
    expected = np.pi * (1 - ((A_EARTH + A_MARS) / (2 * A_MARS)) ** 1.5)
    assert hohmann_phase(A_EARTH, A_MARS, MU_SUN) == pytest.approx(expected, rel=1e-14)


def test_hohmann_phase_inward_negative():
    """Going inward the target (Earth) must be behind: phi_H < 0."""
    assert hohmann_phase(A_MARS, A_EARTH, MU_SUN) < 0


# ---------------------------------------------------------------------------
# Departure and capture impulses
# ---------------------------------------------------------------------------


def test_departure_dv_reference():
    assert departure_dv(V_INF_DEP, R_PARK_EARTH, MU_EARTH) == pytest.approx(3.6114, abs=1e-4)


def test_departure_dv_zero_v_inf_is_escape():
    v_c = np.sqrt(MU_EARTH / R_PARK_EARTH)
    v_esc = np.sqrt(2) * v_c
    assert departure_dv(0.0, R_PARK_EARTH, MU_EARTH) == pytest.approx(v_esc - v_c)


def test_departure_dv_oberth_effect():
    """One burn deep in the well beats 'escape first, then accelerate'."""
    v_c = np.sqrt(MU_EARTH / R_PARK_EARTH)
    two_step = (np.sqrt(2) - 1) * v_c + V_INF_DEP
    assert departure_dv(V_INF_DEP, R_PARK_EARTH, MU_EARTH) < two_step
    assert two_step == pytest.approx(6.2, abs=0.05)


def test_departure_dv_energy_balance():
    """Periapsis speed after the burn satisfies v_p^2 = v_inf^2 + 2 mu / r_p."""
    v_c = np.sqrt(MU_EARTH / R_PARK_EARTH)
    v_p = v_c + departure_dv(V_INF_DEP, R_PARK_EARTH, MU_EARTH)
    assert v_p**2 - 2 * MU_EARTH / R_PARK_EARTH == pytest.approx(V_INF_DEP**2, rel=1e-12)


def test_arrival_dv_circular_reference():
    assert arrival_dv(V_INF_ARR, R_ORBIT_MARS, MU_MARS) == pytest.approx(2.0800, abs=1e-4)


def test_arrival_dv_elliptic_reference():
    """Task 5 orbit 300 x 45 000 km: catches (1 + e) placed outside the square root."""
    e = eccentricity_from_radii(R_P_ELLIPTIC, R_A_ELLIPTIC)
    dv = arrival_dv(V_INF_ARR, R_P_ELLIPTIC, MU_MARS, e_target=e)
    assert dv == pytest.approx(0.8546, abs=1e-4)
    assert dv > 0


def test_arrival_dv_matches_target_periapsis_speed():
    """After the burn the speed equals the periapsis speed of the target ellipse (vis-viva)."""
    e = eccentricity_from_radii(R_P_ELLIPTIC, R_A_ELLIPTIC)
    a = (R_P_ELLIPTIC + R_A_ELLIPTIC) / 2
    v_hyp = np.sqrt(V_INF_ARR**2 + 2 * MU_MARS / R_P_ELLIPTIC)
    v_target = np.sqrt(MU_MARS * (2 / R_P_ELLIPTIC - 1 / a))
    dv = arrival_dv(V_INF_ARR, R_P_ELLIPTIC, MU_MARS, e_target=e)
    assert v_hyp - dv == pytest.approx(v_target, rel=1e-12)


def test_arrival_dv_decreases_with_eccentricity():
    es = np.linspace(0.0, 0.99, 12)
    dvs = [arrival_dv(V_INF_ARR, R_ORBIT_MARS, MU_MARS, e) for e in es]
    assert np.all(np.diff(dvs) < 0)


def test_arrival_dv_parabolic_capture():
    """e_target = 1: dv = sqrt(v^2 + 2mu/r) - sqrt(2mu/r), zero for v_inf = 0."""
    assert arrival_dv(0.0, R_ORBIT_MARS, MU_MARS, e_target=1.0) == pytest.approx(0.0, abs=1e-14)
    two_mu_r = 2 * MU_MARS / R_ORBIT_MARS
    expected = np.sqrt(V_INF_ARR**2 + two_mu_r) - np.sqrt(two_mu_r)
    assert arrival_dv(V_INF_ARR, R_ORBIT_MARS, MU_MARS, e_target=1.0) == pytest.approx(expected)


def test_departure_and_arrival_same_formula_for_circular():
    """Leaving and entering a circular orbit cost the same."""
    assert departure_dv(V_INF_ARR, R_ORBIT_MARS, MU_MARS) == pytest.approx(
        arrival_dv(V_INF_ARR, R_ORBIT_MARS, MU_MARS)
    )


@pytest.mark.parametrize(
    "func, r, mu",
    [
        (departure_dv, R_PARK_EARTH, MU_EARTH),
        (arrival_dv, R_ORBIT_MARS, MU_MARS),
        (impact_parameter, R_ORBIT_MARS, MU_MARS),
    ],
    ids=["departure_dv", "arrival_dv", "impact_parameter"],
)
def test_vectorised_over_v_inf(func, r, mu):
    v = np.array([[0.5, 1.0, 2.0], [3.0, 4.0, 6.0]])
    out = func(v, r, mu)
    assert out.shape == v.shape
    assert_allclose(out, [[func(x, r, mu) for x in row] for row in v], rtol=1e-15)


def test_departure_hyperbola_vectorised():
    v = np.array([1.0, V_INF_DEP, 5.0])
    e, nu = departure_hyperbola(v, R_PARK_EARTH, MU_EARTH)
    assert e.shape == nu.shape == v.shape


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def test_eccentricity_from_radii():
    assert eccentricity_from_radii(R_P_ELLIPTIC, R_A_ELLIPTIC) == pytest.approx(0.858_09, abs=1e-5)
    assert eccentricity_from_radii(7000.0, 7000.0) == 0.0


def test_impact_parameter_reference():
    assert impact_parameter(V_INF_ARR, R_ORBIT_MARS, MU_MARS) == pytest.approx(7794.3, abs=0.1)


def test_impact_parameter_limits():
    """B > r_p (gravitational focusing); B -> r_p for very fast flybys."""
    assert impact_parameter(V_INF_ARR, R_ORBIT_MARS, MU_MARS) > R_ORBIT_MARS
    assert impact_parameter(1.0e4, R_ORBIT_MARS, MU_MARS) == pytest.approx(R_ORBIT_MARS, rel=1e-6)


def test_impact_parameter_angular_momentum():
    """h = B v_inf = r_p v_p."""
    B = impact_parameter(V_INF_ARR, R_ORBIT_MARS, MU_MARS)
    v_p = np.sqrt(V_INF_ARR**2 + 2 * MU_MARS / R_ORBIT_MARS)
    assert B * V_INF_ARR == pytest.approx(R_ORBIT_MARS * v_p, rel=1e-13)


def test_departure_hyperbola_reference():
    e, nu = departure_hyperbola(V_INF_DEP, R_PARK_EARTH, MU_EARTH)
    assert e == pytest.approx(1.143_11, abs=1e-5)
    assert nu / DEG == pytest.approx(151.02, abs=0.01)


def test_departure_hyperbola_limits():
    """Slow escape -> near-parabolic, asymptote at ~180 deg; fast -> ~90 deg."""
    e, nu = departure_hyperbola(1e-3, R_PARK_EARTH, MU_EARTH)
    assert e == pytest.approx(1.0, abs=1e-6)
    assert nu / DEG == pytest.approx(180.0, abs=0.5)
    e, nu = departure_hyperbola(1e3, R_PARK_EARTH, MU_EARTH)
    assert nu / DEG == pytest.approx(90.0, abs=0.01)


def test_soi_radius_reference():
    assert soi_radius(A_EARTH, MU_EARTH, MU_SUN) == pytest.approx(924_649, abs=1)
    assert soi_radius(A_MARS, MU_MARS, MU_SUN) == pytest.approx(577_239, abs=1)


def test_soi_radius_rejects_nonpositive():
    with pytest.raises(ValueError):
        soi_radius(0.0, MU_MARS, MU_SUN)
