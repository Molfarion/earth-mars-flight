import numpy as np
import pytest

from marsflight.conics import hohmann
from marsflight.constants import (
    A_EARTH,
    A_MARS,
    DEG,
    MU_EARTH,
    MU_MARS,
    MU_SUN,
    R_PARK_EARTH,
)
from marsflight.kepler import eccentric_from_true, propagate_kepler, state_to_elements
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.sensitivity import HohmannSensitivity, analytic_sensitivity_v1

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
