"""Sensitivity of the transfer to errors in the departure impulse (task 4).

Contents:
- closed-form first-order coefficients of the Hohmann transfer, model V1
  (MODEL-V1-ANALYTIC.md §7);
- errors of the impulse on the parking orbit mapped to the departure
  hyperbola and to the heliocentric velocity (patched conics, V1 and V3);
- the miss at Mars in the B-plane, its linear dispersion and Monte Carlo;
- the cost of a trajectory correction manoeuvre (TCM) against its time.

Launch errors. The impulse dv1 is applied at the perigee of the departure
hyperbola, along the local horizontal e_t. Errors: dv in its magnitude, dalpha
a rotation in the orbit plane (towards -e_r for dalpha > 0, the convention of
targeting.departure_state), dbeta out of the plane (towards e_h):

    v = v_c e_t + (dv1 + dv) [cos(dbeta) (cos(dalpha) e_t - sin(dalpha) e_r) + sin(dbeta) e_h].

B-plane. Basis S along the nominal arrival excess velocity, T = S x k / |S x k|
(k = ecliptic pole), R = S x T. Without Mars' gravity (patched conics) the
miss vector is the position relative to Mars at the closest approach of the
heliocentric arc; it is perpendicular to the relative velocity, so its T and R
components are the B-plane coordinates. For a planar transfer B_T equals the
signed impact parameter b of V2 (targeting.impact_parameter_2d).

Units: km, s, km/s, rad. Coefficients are per km/s or per rad; convert to
per m/s or per arcminute only for output.
"""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from marsflight.conics import hohmann, soi_radius
from marsflight.constants import MU_EARTH, MU_SUN, R_PARK_EARTH
from marsflight.kepler import propagate_kepler
from marsflight.results import TransferSolution

K_HAT = np.array([0.0, 0.0, 1.0])  # ecliptic pole

# ---------------------------------------------------------------------------
# Closed-form sensitivities of the Hohmann transfer (V1 §7)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Launch errors: parking orbit -> departure hyperbola -> heliocentric velocity
# ---------------------------------------------------------------------------


def _unit(x):
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@dataclass(frozen=True)
class DepartureGeometry:
    """Perigee of the nominal departure hyperbola: local frame and impulse."""

    r_park: float  # km
    mu: float  # of the departure planet
    e_r: np.ndarray  # towards the perigee
    e_t: np.ndarray  # local horizontal, along the motion
    e_h: np.ndarray  # orbit normal
    v_c: float  # circular speed of the parking orbit, km/s
    dv1: float  # nominal impulse, km/s


def departure_geometry(v_inf_dep, r_park=R_PARK_EARTH, mu=MU_EARTH) -> DepartureGeometry:
    """Hyperbola from the parking orbit with the excess velocity v_inf_dep.

    Of all hyperbolas with this asymptote, the one whose plane contains the
    ecliptic pole direction (projected): for a planar transfer it lies in the
    ecliptic and matches targeting.departure_state.
    """
    v_inf_dep = np.asarray(v_inf_dep, dtype=float)
    v_inf = float(np.linalg.norm(v_inf_dep))
    u = v_inf_dep / v_inf
    e_h = K_HAT - (K_HAT @ u) * u
    if np.linalg.norm(e_h) < 1e-9:  # asymptote along the pole: any plane will do
        e_h = np.array([1.0, 0.0, 0.0]) - u[0] * u
    e_h = _unit(e_h)
    e = 1 + r_park * v_inf**2 / mu
    nu_inf = np.arccos(-1 / e)
    # u = cos(nu_inf) e_r + sin(nu_inf) e_t with e_t = e_h x e_r
    e_r = np.cos(nu_inf) * u - np.sin(nu_inf) * np.cross(e_h, u)
    e_t = np.cross(e_h, e_r)
    v_c = np.sqrt(mu / r_park)
    v_p = np.sqrt(v_inf**2 + 2 * mu / r_park)
    return DepartureGeometry(r_park, mu, e_r, e_t, e_h, float(v_c), float(v_p - v_c))


def perigee_velocity(geom: DepartureGeometry, dv=0.0, dalpha=0.0, dbeta=0.0) -> np.ndarray:
    """Velocity after the burn with errors (module docstring); shape (..., 3)."""
    dv, dalpha, dbeta = (np.asarray(x, dtype=float)[..., None] for x in (dv, dalpha, dbeta))
    direction = (
        np.cos(dbeta) * (np.cos(dalpha) * geom.e_t - np.sin(dalpha) * geom.e_r)
        + np.sin(dbeta) * geom.e_h
    )
    return geom.v_c * geom.e_t + (geom.dv1 + dv) * direction


def excess_velocity(r, v, mu) -> np.ndarray:
    """Outgoing asymptote velocity of the hyperbola through (r, v); shape (..., 3).

    The direction is that of the position at the asymptotic true anomaly
    nu_inf = arccos(-1/e). NaN for elliptic states.
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    rn = np.linalg.norm(r, axis=-1, keepdims=True)
    v2 = np.sum(v * v, axis=-1, keepdims=True)
    rv = np.sum(r * v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore"):
        v_inf = np.sqrt(v2 - 2 * mu / rn)
        e_vec = ((v2 - mu / rn) * r - rv * v) / mu
        e = np.linalg.norm(e_vec, axis=-1, keepdims=True)
        p_hat = e_vec / e
        q_hat = _unit(np.cross(np.cross(r, v), p_hat))
        nu_inf = np.arccos(-1 / e)
    return v_inf * (np.cos(nu_inf) * p_hat + np.sin(nu_inf) * q_hat)


def perturbed_v_inf(geom: DepartureGeometry, dv=0.0, dalpha=0.0, dbeta=0.0) -> np.ndarray:
    """Excess velocity after a burn with errors; shape (..., 3)."""
    return excess_velocity(
        geom.r_park * geom.e_r, perigee_velocity(geom, dv, dalpha, dbeta), geom.mu
    )


def perturb_heliocentric(r, v, dv=0.0, dgamma=0.0, dbeta=0.0) -> np.ndarray:
    """Errors set directly on the heliocentric velocity (MODEL-V3 eq. 7.2).

    v' = (v + dv) [cos(dbeta) (cos(dgamma) e_v + sin(dgamma) e_n) + sin(dbeta) e_h],
    e_v along v, e_h along r x v, e_n = e_h x e_v (in-plane, away from the Sun at
    the perihelion of an outward transfer).
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    e_v = _unit(v)
    e_h = _unit(np.cross(r, v))
    e_n = np.cross(e_h, e_v)
    dv, dgamma, dbeta = (np.asarray(x, dtype=float)[..., None] for x in (dv, dgamma, dbeta))
    speed = np.linalg.norm(v)
    return (speed + dv) * (
        np.cos(dbeta) * (np.cos(dgamma) * e_v + np.sin(dgamma) * e_n) + np.sin(dbeta) * e_h
    )


def sample_errors(n: int, sigma_v: float, sigma_dir: float, seed: int = 2026) -> np.ndarray:
    """n launch errors (dv, dalpha, dbeta), normal with zero mean; shape (n, 3)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 3)) * np.array([sigma_v, sigma_dir, sigma_dir])


# ---------------------------------------------------------------------------
# Encounter with the target planet (two-body arc, patched conics)
# ---------------------------------------------------------------------------


def bplane_basis(s) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(S, T, R) for the arrival excess velocity s (module docstring)."""
    S = _unit(s)
    T = _unit(np.cross(S, K_HAT))
    return S, T, np.cross(S, T)


@dataclass(frozen=True)
class Encounter:
    """Closest approach of a heliocentric Kepler arc to a planet."""

    t: float  # s past J2000
    r_rel: np.ndarray  # position relative to the planet, km
    v_rel: np.ndarray  # velocity relative to the planet, km/s

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.r_rel))


def closest_approach(
    eph, body: str, r0, v0, t0: float, t_guess: float, mu: float = MU_SUN, tol: float = 1e-3
) -> Encounter:
    """Closest approach to ``body`` of the Kepler arc (r0, v0, t0), searched from t_guess.

    Newton on g(t) = dr . dv = 0 with the rectilinear derivative |dv|^2: near
    the planet the relative motion is almost a straight line, so a few
    iterations reach ``tol`` seconds.
    """
    t = float(t_guess)
    for _ in range(50):
        r, v = propagate_kepler(r0, v0, t - t0, mu)
        r_b, v_b = eph.state(body, t)
        dr, dv = r - r_b, v - v_b
        step = -(dr @ dv) / (dv @ dv)
        t += step
        if abs(step) < tol:
            break
    else:
        raise RuntimeError("closest approach did not converge")
    r, v = propagate_kepler(r0, v0, t - t0, mu)
    r_b, v_b = eph.state(body, t)
    return Encounter(t, r - r_b, v - v_b)


class PatchedDispersion:
    """Launch errors of a patched-conic transfer (V1 or V3) and their effect at Mars.

    Args:
        sol: nominal transfer (its arc ends at Mars' centre).
        eph: the ephemeris of the model (circular for V1, Standish for V3).
        r_park: parking orbit radius at Earth, km.
    """

    def __init__(self, sol: TransferSolution, eph, r_park: float = R_PARK_EARTH):
        self.sol, self.eph = sol, eph
        self.t0, self.t2 = sol.t0, sol.t_arr
        self.r1 = np.asarray(sol.r1, dtype=float)
        self.v_earth = np.asarray(sol.v1 - sol.v_inf_dep, dtype=float)
        self.geom = departure_geometry(sol.v_inf_dep, r_park, MU_EARTH)
        self.S, self.T, self.R = bplane_basis(sol.v_inf_arr)
        self._b0 = np.zeros(2)
        self._b0 = self.bplane(np.zeros(3))  # remove the Lambert round-off of the nominal

    # -- launch errors ---------------------------------------------------

    def v1(self, errors) -> np.ndarray:
        """Heliocentric velocity at departure for errors (dv, dalpha, dbeta), shape (..., 3)."""
        e = np.asarray(errors, dtype=float)
        return self.v_earth + perturbed_v_inf(self.geom, e[..., 0], e[..., 1], e[..., 2])

    def encounter(self, errors) -> Encounter:
        return closest_approach(self.eph, "mars", self.r1, self.v1(errors), self.t0, self.t2)

    def project(self, r_rel) -> np.ndarray:
        """B-plane coordinates (B_T, B_R) of a relative position, km."""
        return np.array([r_rel @ self.T, r_rel @ self.R]) - self._b0

    def bplane(self, errors) -> np.ndarray:
        """(B_T, B_R) of the miss for one set of errors, km."""
        return self.project(self.encounter(errors).r_rel)

    def sample(self, errors) -> dict[str, np.ndarray]:
        """Miss for each row of errors (N, 3): B_T, B_R, d_min (km), t_min (s past J2000)."""
        out = {k: np.empty(len(errors)) for k in ("b_t", "b_r", "d_min", "t_min")}
        for k, err in enumerate(np.asarray(errors, dtype=float)):
            enc = self.encounter(err)
            out["b_t"][k], out["b_r"][k] = self.project(enc.r_rel)
            out["d_min"][k], out["t_min"][k] = enc.distance, enc.t
        return out

    def jacobian(self, h=(1e-5, 1e-5, 1e-5)) -> np.ndarray:
        """d(B_T, B_R)/d(dv, dalpha, dbeta) by central differences, shape (2, 3)."""
        return _central_jacobian(self.bplane, np.zeros(3), np.asarray(h, dtype=float))

    # -- trajectory correction (TCM) -------------------------------------

    def state(self, t, errors=None) -> tuple[np.ndarray, np.ndarray]:
        """Heliocentric state at time t on the nominal (or perturbed) arc."""
        v1 = self.sol.v1 if errors is None else self.v1(errors)
        return propagate_kepler(self.r1, v1, t - self.t0, MU_SUN)

    def _bplane_after(self, r_c, v_c, t_c, dv) -> np.ndarray:
        enc = closest_approach(self.eph, "mars", r_c, v_c + dv, t_c, self.t2)
        return self.project(enc.r_rel)

    def tcm_jacobian(self, t_c: float, h: float = 1e-5) -> np.ndarray:
        """d(B_T, B_R)/d(dv at t_c) on the nominal arc, shape (2, 3)."""
        r_c, v_c = self.state(t_c)
        return _central_jacobian(
            lambda dv: self._bplane_after(r_c, v_c, t_c, dv), np.zeros(3), np.full(3, h)
        )

    @staticmethod
    def tcm_linear(jac: np.ndarray, b) -> np.ndarray:
        """Minimum-norm correction that cancels the miss b (..., 2) to first order, (..., 3).

        Two conditions (B_T, B_R), three unknowns: the arrival time is left free.
        """
        return -np.asarray(b, dtype=float) @ np.linalg.pinv(jac).T

    def tcm_newton(self, errors, t_c: float, max_iter: int = 10, tol: float = 1.0) -> np.ndarray:
        """Nonlinear check of tcm_linear: Newton with minimum-norm steps until |B| < tol km."""
        r_c, v_c = self.state(t_c, errors)
        dv = np.zeros(3)
        for _ in range(max_iter):
            b = self._bplane_after(r_c, v_c, t_c, dv)
            if np.linalg.norm(b) < tol:
                return dv
            jac = _central_jacobian(
                lambda x: self._bplane_after(r_c, v_c, t_c, x), dv, np.full(3, 1e-5)
            )
            dv = dv + self.tcm_linear(jac, b)
        raise RuntimeError("TCM Newton did not converge")


def _central_jacobian(f: Callable, x0, h) -> np.ndarray:
    columns = []
    for k in range(len(x0)):
        step = np.zeros(len(x0))
        step[k] = h[k]
        columns.append((f(x0 + step) - f(x0 - step)) / (2 * h[k]))
    return np.column_stack(columns)


# ---------------------------------------------------------------------------
# Linear dispersion, Monte Carlo, tolerances
# ---------------------------------------------------------------------------


def linear_dispersion(jac, sigmas) -> np.ndarray:
    """Covariance of J @ errors for independent errors with the given sigmas."""
    jac = np.asarray(jac, dtype=float)
    return jac @ np.diag(np.asarray(sigmas, dtype=float) ** 2) @ jac.T


def error_ellipse(cov, k: float = 1.0) -> tuple[float, float, float]:
    """Semi-axes (major, minor) and the angle of the major axis (rad) of the k-sigma ellipse."""
    w, vec = np.linalg.eigh(np.asarray(cov, dtype=float))
    w = np.clip(w, 0.0, None)
    major = vec[:, 1]
    return float(k * np.sqrt(w[1])), float(k * np.sqrt(w[0])), float(np.arctan2(major[1], major[0]))


def monte_carlo(fn: Callable, errors, workers: int | None = None, chunksize: int = 8) -> np.ndarray:
    """fn(row) for each row of errors; in parallel processes unless workers == 1.

    fn must be picklable (a module-level function or an object with __call__).
    Results are in the order of the rows, so a fixed seed gives fixed results.
    """
    errors = np.asarray(errors, dtype=float)
    if workers == 1:
        return np.array([fn(e) for e in errors])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return np.array(list(pool.map(fn, errors, chunksize=chunksize)))


def first_crossing(f: Callable[[float], float], level: float, x_max: float, n: int = 25):
    """Smallest x in (0, x_max] with f(x) = level, for f(0) < level; NaN if none.

    Scan on n points, then Brent in the first bracket.
    """
    xs = np.linspace(0.0, x_max, n)
    prev_x, prev_f = xs[0], f(xs[0]) - level
    if prev_f >= 0:
        raise ValueError("f(0) must be below the level")
    for x in xs[1:]:
        fx = f(x) - level
        if fx >= 0:
            return float(brentq(lambda s: f(s) - level, prev_x, x, xtol=1e-12 * x_max))
        prev_x = x
    return float("nan")
