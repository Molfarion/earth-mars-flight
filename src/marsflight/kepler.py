"""Two-body problem: Kepler's equation, orbital elements, Kepler propagation.

The module knows nothing about planets or dates: inputs are the
gravitational parameter ``mu``, vectors and angles; outputs are numbers.

Units: km, s, km/s, km^3/s^2, rad. Supported conics: ellipse (0 <= e < 1)
and hyperbola (e > 1); the exactly parabolic case is not supported.

References:
    H. D. Curtis, Orbital Mechanics for Engineering Students, 3rd ed.,
        ch. 3 (Kepler's equation, universal variables, Algorithms 3.1-3.4)
        and ch. 4 (Algorithms 4.2, 4.5).
    D. A. Vallado, Fundamentals of Astrodynamics and Applications, 4th ed.,
        sec. 2.2-2.3 (KepEqtnE, RV2COE, COE2RV, KEPLER).
"""

from dataclasses import dataclass
from math import factorial

import numpy as np

from marsflight.frames import perifocal_to_inertial

# |z| below this value: Stumpff functions are evaluated from their Taylor series
# (the closed forms lose precision through cancellation near z = 0)
_Z_SERIES = 0.1
_N_SERIES = 8  # truncation error < |z|^8 / 18! ~ 2e-24 for |z| < 0.1
_C_COEFFS = np.array([(-1) ** k / factorial(2 * k + 2) for k in range(_N_SERIES)])
_S_COEFFS = np.array([(-1) ** k / factorial(2 * k + 3) for k in range(_N_SERIES)])

# propagate_kepler: F(chi) is treated as zero once it is within this many
# machine epsilons of the magnitude of its terms
_ROUNDING_FACTOR = 16


@dataclass(frozen=True)
class OrbitalElements:
    """Classical (Keplerian) orbital elements.

    Attributes:
        a: semi-major axis, km (a < 0 for a hyperbola).
        e: eccentricity.
        i: inclination, rad, in [0, pi].
        Omega: right ascension (longitude) of the ascending node, rad, in [0, 2pi).
        omega: argument of periapsis, rad, in [0, 2pi).
        nu: true anomaly, rad, in [0, 2pi).
    """

    a: float
    e: float
    i: float
    Omega: float
    omega: float
    nu: float


# ---------------------------------------------------------------------------
# Angles
# ---------------------------------------------------------------------------


def wrap_2pi(angle):
    """Reduce an angle (scalar or array) to [0, 2pi)."""
    return angle % (2 * np.pi)


def wrap_pi(angle):
    """Reduce an angle (scalar or array) to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# Kepler's equation (ellipse)
# ---------------------------------------------------------------------------


def solve_kepler(M, e, tol=1e-12, num_iterations=100):
    """Solve Kepler's equation M = E - e sin E for the eccentric anomaly E (ellipse).

    Newton's method. ``M`` and ``e`` may be scalars or numpy arrays
    (broadcast against each other). M is first reduced to [-pi, pi), so the
    returned E lies in [-pi, pi] as well.

    Raises ValueError for e outside [0, 1) and RuntimeError if Newton's
    method does not converge in ``num_iterations`` steps.
    """
    M = wrap_pi(np.asarray(M, dtype=float))
    e = np.asarray(e, dtype=float)
    if np.any((e < 0) | (e >= 1)):
        raise ValueError("solve_kepler requires 0 <= e < 1 (elliptic orbit)")

    # initial guess: good for small e; for large e start at +-pi (Danby's advice)
    E = np.where(e < 0.8, M + e * np.sin(M), np.pi * np.sign(M))
    E = np.broadcast_to(E, np.broadcast_shapes(M.shape, e.shape)).copy()

    for _ in range(num_iterations):
        step = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= step
        if np.max(np.abs(step)) < tol:
            break
    else:
        raise RuntimeError(
            f"solve_kepler did not converge in {num_iterations} iterations "
            f"(last step {np.max(np.abs(step)):.3e})"
        )

    return float(E) if E.ndim == 0 else E


def true_from_eccentric(E, e):
    """Eccentric anomaly -> true anomaly (ellipse); result in (-pi, pi]."""
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))


def eccentric_from_true(nu, e):
    """True anomaly -> eccentric anomaly (ellipse); result in (-pi, pi]."""
    return 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))


def mean_motion(a, mu):
    """Mean motion n = sqrt(mu / a^3), rad/s (ellipse, a > 0)."""
    return np.sqrt(mu / a**3)


def period(a, mu):
    """Orbital period T = 2 pi sqrt(a^3 / mu), s (ellipse, a > 0)."""
    return 2 * np.pi * np.sqrt(a**3 / mu)


# ---------------------------------------------------------------------------
# Orbital elements <-> state vector
# ---------------------------------------------------------------------------


def elements_to_state(elems: OrbitalElements, mu: float) -> tuple[np.ndarray, np.ndarray]:
    """Classical orbital elements -> inertial position and velocity.

    Works for ellipses (0 <= e < 1, a > 0) and hyperbolas (e > 1, a < 0).
    For a hyperbola the true anomaly must lie between the asymptotes,
    i.e. 1 + e cos(nu) > 0.

    Raises ValueError if the semi-latus rectum is not positive or nu is
    beyond the asymptotes.
    """
    a, e, nu = elems.a, elems.e, elems.nu

    p = a * (1 - e**2)  # semi-latus rectum
    if p <= 0:
        raise ValueError(f"invalid elements: semi-latus rectum p = {p} <= 0 (check sign of a)")

    denom = 1 + e * np.cos(nu)
    if denom <= 0:
        raise ValueError(f"true anomaly nu = {nu} is beyond the hyperbola asymptotes")

    r_pf = p / denom * np.array([np.cos(nu), np.sin(nu), 0.0])
    v_pf = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

    Q = perifocal_to_inertial(elems.Omega, elems.i, elems.omega)
    return Q @ r_pf, Q @ v_pf


def state_to_elements(r, v, mu: float, tol: float = 1e-10) -> OrbitalElements:
    """Inertial position and velocity -> classical orbital elements.

    Degenerate cases (angles that are undefined get a fixed convention, so
    that elements_to_state(state_to_elements(r, v)) always returns (r, v)):
        * equatorial orbit (sin i < tol): Omega = 0, the node line is the x axis;
        * circular orbit (e < tol): omega = 0, nu is measured from the node line
          (argument of latitude);
        * both: Omega = omega = 0, nu is the true longitude measured from x.

    Raises ValueError for rectilinear (h = 0) and parabolic (|e - 1| < tol) motion.
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    r_norm = np.linalg.norm(r)
    v_norm = np.linalg.norm(v)

    # angular momentum
    h = np.cross(r, v)
    h_norm = np.linalg.norm(h)
    if h_norm < tol * r_norm * v_norm:
        raise ValueError("rectilinear motion (h = 0): orbital elements are undefined")
    h_hat = h / h_norm

    # eccentricity vector
    e_vec = ((v_norm**2 - mu / r_norm) * r - np.dot(r, v) * v) / mu
    e = np.linalg.norm(e_vec)
    if abs(e - 1) < tol:
        raise ValueError("parabolic orbit (e = 1) is not supported")

    # semi-major axis from the energy (a < 0 for a hyperbola)
    energy = v_norm**2 / 2 - mu / r_norm
    a = -mu / (2 * energy)

    # inclination
    i = np.arccos(np.clip(h_hat[2], -1.0, 1.0))

    # node line and RAAN
    n = np.array([-h[1], h[0], 0.0])  # z x h
    n_norm = np.linalg.norm(n)
    if n_norm > tol * h_norm:
        n_hat = n / n_norm
        Omega = wrap_2pi(np.arctan2(n_hat[1], n_hat[0]))
    else:  # equatorial orbit
        n_hat = np.array([1.0, 0.0, 0.0])
        Omega = 0.0

    # in-plane unit vector 90 deg ahead of the node line
    m_hat = np.cross(h_hat, n_hat)

    # argument of periapsis; p_hat is the reference direction for nu
    if e > tol:
        e_hat = e_vec / e
        omega = wrap_2pi(np.arctan2(np.dot(e_hat, m_hat), np.dot(e_hat, n_hat)))
        p_hat = e_hat
    else:  # circular orbit
        omega = 0.0
        p_hat = n_hat

    # true anomaly, measured from p_hat in the direction of motion
    q_hat = np.cross(h_hat, p_hat)
    nu = wrap_2pi(np.arctan2(np.dot(r, q_hat), np.dot(r, p_hat)))

    return OrbitalElements(
        a=float(a), e=float(e), i=float(i), Omega=float(Omega), omega=float(omega), nu=float(nu)
    )


# ---------------------------------------------------------------------------
# Stumpff functions
# ---------------------------------------------------------------------------


def _horner(z, coeffs):
    """Evaluate sum_k coeffs[k] * z^k."""
    result = np.zeros_like(z)
    for c in coeffs[::-1]:
        result = result * z + c
    return result


def stumpff_c(z):
    """Stumpff function C(z) (scalar or array).

    C(z) = (1 - cos sqrt z) / z          for z > 0 (ellipse),
           (cosh sqrt(-z) - 1) / (-z)    for z < 0 (hyperbola),
           1/2                           for z = 0 (parabola).
    For |z| < 0.1 the Taylor series sum_k (-z)^k / (2k + 2)! is used.
    """
    z = np.asarray(z, dtype=float)
    x = np.sqrt(np.abs(z))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        closed = np.where(z > 0, (1 - np.cos(x)) / z, (np.cosh(x) - 1) / -z)
    out = np.where(np.abs(z) < _Z_SERIES, _horner(z, _C_COEFFS), closed)
    return float(out) if out.ndim == 0 else out


def stumpff_s(z):
    """Stumpff function S(z) (scalar or array).

    S(z) = (sqrt z - sin sqrt z) / z^(3/2)            for z > 0 (ellipse),
           (sinh sqrt(-z) - sqrt(-z)) / (-z)^(3/2)    for z < 0 (hyperbola),
           1/6                                        for z = 0 (parabola).
    For |z| < 0.1 the Taylor series sum_k (-z)^k / (2k + 3)! is used.
    """
    z = np.asarray(z, dtype=float)
    x = np.sqrt(np.abs(z))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        closed = np.where(z > 0, (x - np.sin(x)) / x**3, (np.sinh(x) - x) / x**3)
    out = np.where(np.abs(z) < _Z_SERIES, _horner(z, _S_COEFFS), closed)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------
# Kepler propagation (universal variables)
# ---------------------------------------------------------------------------


def _initial_chi(r0_norm, rv0, alpha, dt, mu):
    """Initial guess for the universal anomaly (Vallado, Algorithm 8)."""
    sqrt_mu = np.sqrt(mu)
    if alpha > 1e-12:  # ellipse
        return sqrt_mu * alpha * dt
    if alpha < -1e-12:  # hyperbola
        a = 1 / alpha
        s = np.sign(dt)
        arg = -2 * mu * alpha * dt / (rv0 + s * np.sqrt(-mu * a) * (1 - r0_norm * alpha))
        if arg > 0:
            return s * np.sqrt(-a) * np.log(arg)
    return sqrt_mu * dt / r0_norm


def propagate_kepler(
    r0, v0, dt: float, mu: float, tol: float = 1e-12, num_iterations: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a two-body state by ``dt`` seconds (universal variable formulation).

    Valid for ellipses and hyperbolas and for any sign of ``dt``. For an
    ellipse ``dt`` is first reduced modulo the period. The universal anomaly
    chi solves (Curtis, Algorithm 3.3)

        F(chi) = r0 vr0 / sqrt(mu) chi^2 C(z) + (1 - alpha r0) chi^3 S(z)
                 + r0 chi - sqrt(mu) dt = 0,      z = alpha chi^2,

    and the state follows from the Lagrange coefficients (Algorithm 3.4):
    r = f r0 + g v0, v = fdot r0 + gdot v0.

    Raises RuntimeError if Newton's method does not converge.
    """
    r0 = np.asarray(r0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if dt == 0:
        return r0.copy(), v0.copy()

    sqrt_mu = np.sqrt(mu)
    r0_norm = np.linalg.norm(r0)
    rv0 = np.dot(r0, v0)  # r0 * vr0
    alpha = 2 / r0_norm - np.dot(v0, v0) / mu  # 1 / a

    # for an ellipse the state is periodic: avoid large chi for long dt
    if alpha > 1e-12:
        dt = np.fmod(dt, period(1 / alpha, mu))

    chi = _initial_chi(r0_norm, rv0, alpha, dt, mu)
    for _ in range(num_iterations):
        z = alpha * chi**2
        C, S = stumpff_c(z), stumpff_s(z)
        terms = (
            rv0 / sqrt_mu * chi**2 * C,
            (1 - alpha * r0_norm) * chi**3 * S,
            r0_norm * chi,
            -sqrt_mu * dt,
        )
        F = sum(terms)
        # On long hyperbolic arcs the terms of F are huge and cancel, so F
        # cannot get below the rounding level: stop once it is reached.
        if abs(F) <= _ROUNDING_FACTOR * np.finfo(float).eps * sum(abs(t) for t in terms):
            break
        dF = rv0 / sqrt_mu * chi * (1 - z * S) + (1 - alpha * r0_norm) * chi**2 * C + r0_norm
        step = F / dF  # dF equals the radius r(chi) > 0
        chi -= step
        if abs(step) < tol * max(1.0, abs(chi)):
            break
    else:
        raise RuntimeError(
            f"propagate_kepler did not converge in {num_iterations} iterations "
            f"(last step {step:.3e})"
        )

    z = alpha * chi**2
    C, S = stumpff_c(z), stumpff_s(z)

    f = 1 - chi**2 / r0_norm * C
    g = dt - chi**3 / sqrt_mu * S
    r = f * r0 + g * v0
    r_norm = np.linalg.norm(r)

    fdot = sqrt_mu / (r_norm * r0_norm) * (alpha * chi**3 * S - chi)
    gdot = 1 - chi**2 / r_norm * C
    v = fdot * r0 + gdot * v0

    return r, v
