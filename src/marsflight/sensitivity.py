"""Sensitivity of the transfer to errors in the departure impulse.

Stage 2: closed-form first-order coefficients for the Hohmann transfer of
model V1 (MODEL-V1-ANALYTIC.md §7). Linear dispersion, Monte Carlo and TCM
cost for V2-V4 come in later stages.

Units: km, s, km/s, rad. Coefficients are per km/s or per rad; convert to
per m/s or per arcminute only for output.
"""

from dataclasses import dataclass

import numpy as np

from marsflight.conics import hohmann, soi_radius


@dataclass(frozen=True)
class HohmannSensitivity:
    """First-order sensitivities of a Hohmann transfer (V1 §7)."""

    da_dv: float  # d(a)/d(v1), km per km/s (7.1)
    dra_dv: float  # d(aphelion radius)/d(v1), km per km/s (7.2)
    dtof_dv: float  # d(time of flight)/d(v1), s per km/s (7.2)
    along_track_dv: float  # lag along the orbit at fixed t2, km per km/s
    nu1_dgamma: float  # true anomaly of the launch point per in-plane direction error (7.3)
    ds_dgamma: float  # shift at Mars per in-plane direction error, km per rad (7.4)
    dvinf_dvp: float  # d(v_inf)/d(impulse at the parking orbit) (7.6)
    dgamma_dpsi: float  # heliocentric direction error per v_inf direction error (§7.4)
    r_soi: float  # sphere of influence of the target, km
    dv_tol_helio: float  # |dv| in the heliocentric speed keeping the miss < r_soi, km/s (§7.5)
    dv_tol_park: float  # the same, as an error of the impulse at the parking orbit, km/s

    # data needed for dz(theta)
    p: float  # semi-latus rectum of the transfer ellipse, km
    e: float  # eccentricity of the transfer ellipse

    def dz_dbeta(self, theta):
        """Out-of-plane offset at transfer angle theta per out-of-plane error, km per rad (7.5)."""
        r = self.p / (1 + self.e * np.cos(theta))
        return r * np.sin(theta)


def analytic_sensitivity_v1(
    r1: float,
    r2: float,
    mu: float,
    r_park: float,
    mu_departure: float,
    mu_target: float,
) -> HohmannSensitivity:
    """Closed-form sensitivities of the Hohmann transfer r1 -> r2 (outward, r2 > r1).

    Args:
        r1, r2: radii of the departure and target planet orbits, km.
        mu: gravitational parameter of the Sun, km^3/s^2.
        r_park: radius of the parking orbit at the departure planet, km.
        mu_departure, mu_target: gravitational parameters of the planets.
    """
    if r2 <= r1:
        raise ValueError("only outward transfers (r2 > r1) are supported")
    h = hohmann(r1, r2, mu)
    a, e, tof, v1, v2 = h.a, h.e, h.tof, h.v1, h.v2

    da_dv = 2 * a**2 * v1 / mu
    dra_dv = 2 * da_dv  # r_a = 2a - r1
    dtof_dv = 3 * a * v1 / mu * tof  # tof ~ a^(3/2)
    along_track_dv = v2 * dtof_dv

    nu1_dgamma = (1 + e) / e
    ds_dgamma = r2 * nu1_dgamma * (1 - (r1 / r2) ** 2)

    v_inf = h.dv1
    v_p = np.sqrt(v_inf**2 + 2 * mu_departure / r_park)
    dvinf_dvp = v_p / v_inf
    dgamma_dpsi = v_inf / v1

    r_soi = soi_radius(r2, mu_target, mu)
    dv_tol_helio = r_soi / along_track_dv
    dv_tol_park = dv_tol_helio / dvinf_dvp

    return HohmannSensitivity(
        da_dv=da_dv,
        dra_dv=dra_dv,
        dtof_dv=dtof_dv,
        along_track_dv=along_track_dv,
        nu1_dgamma=nu1_dgamma,
        ds_dgamma=ds_dgamma,
        dvinf_dvp=dvinf_dvp,
        dgamma_dpsi=dgamma_dpsi,
        r_soi=r_soi,
        dv_tol_helio=dv_tol_helio,
        dv_tol_park=dv_tol_park,
        p=a * (1 - e**2),
        e=e,
    )
