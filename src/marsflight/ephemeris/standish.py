"""Approximate planetary ephemeris from Standish's Keplerian elements (models V3, V4).

MODEL-V3-EPHEMERIDES.md §3. Each element is linear in time (eq. 3.1),

    q(T) = q0 + qdot T,    T = Julian centuries past J2000 (TDB),

for q in (a, e, I, L, varpi, Omega); then omega = varpi - Omega, M = L - varpi
(eq. 3.2), Kepler's equation (3.3), perifocal vectors (3.6) and the rotation
to the J2000 ecliptic (3.7-3.8).

Table 1 of [STD] (1800-2050), checked against the JPL page on 2026-12-07.
"earth" is the Earth-Moon barycentre.

Velocity is the time derivative of the position, so that r(t) and v(t) agree:

    v = Q (v_pf + adot dr_pf/da + edot dr_pf/de) + w x r,
    w = Omegadot z + Idot n_node + omegadot h

- Q v_pf: motion along the orbit, eq. 3.6 with mu = n^2 a^3, where n = Mdot =
  Ldot - varpidot is the table's mean motion (it differs from sqrt(mu_sun/a^3)
  by ~1e-6: the EMB's own mass, Jupiter's pull on Mars);
- w x r: rotation of the orbit itself (precession of the perihelion, node and
  inclination). Eq. 3.6 alone misses it: 9e-6 of the speed for the EMB and
  2.6e-5 for Mars (0.3 and 0.6 m/s);
- the drift of a and e (at fixed M): ~1e-7 and ~4e-7 of the speed.
"""

from datetime import datetime

import numpy as np

from marsflight.constants import AU, DEG, JULIAN_CENTURY
from marsflight.ephemeris.base import check_body
from marsflight.kepler import solve_kepler, wrap_pi
from marsflight.timeutil import julian_centuries, t_from_datetime

# (q0, qdot) for (a [AU], e, I [deg], L [deg], varpi [deg], Omega [deg]); rates per century
_ELEMENTS = {
    "earth": (
        (1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0),
        (0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0),
    ),
    "mars": (
        (1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891),
        (0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343),
    ),
}

T_MIN = t_from_datetime(datetime(1800, 1, 1))
T_MAX = t_from_datetime(datetime(2050, 12, 31))

_CENTURY_S = JULIAN_CENTURY * 86_400.0


def _perifocal_to_ecliptic(Omega, inc, omega):
    """Q = R3(Omega) R1(inc) R3(omega) (eq. 3.8) for arrays of angles, shape (..., 3, 3)."""
    cO, sO = np.cos(Omega), np.sin(Omega)
    cI, sI = np.cos(inc), np.sin(inc)
    cw, sw = np.cos(omega), np.sin(omega)
    return np.stack(
        [
            np.stack([cO * cw - sO * sw * cI, -cO * sw - sO * cw * cI, sO * sI], axis=-1),
            np.stack([sO * cw + cO * sw * cI, -sO * sw + cO * cw * cI, -cO * sI], axis=-1),
            np.stack([sw * sI, cw * sI, cI], axis=-1),
        ],
        axis=-2,
    )


class StandishEphemeris:
    """Earth (EMB) and Mars from Standish's mean elements, J2000 ecliptic, km and km/s."""

    bodies: tuple[str, ...] = tuple(_ELEMENTS)

    def elements(self, body: str, t) -> dict[str, np.ndarray]:
        """Mean elements at t: a [km], e, I, L, varpi, Omega, omega, M [rad] (eqs. 3.1-3.2).

        Raises ValueError outside the table's interval 1800-2050.
        """
        body = check_body(body, self.bodies)
        t = np.asarray(t, dtype=float)
        if np.any(t < T_MIN) or np.any(t > T_MAX):
            raise ValueError("Standish Table 1 is valid for 1800-2050 only")
        T = julian_centuries(t)
        q0, qdot = (np.array(x) for x in _ELEMENTS[body])
        a, e, inc, L, varpi, Omega = (q0[k] + qdot[k] * T for k in range(6))
        return {
            "a": a * AU,
            "e": e,
            "I": inc * DEG,
            "L": L * DEG,
            "varpi": varpi * DEG,
            "Omega": Omega * DEG,
            "omega": (varpi - Omega) * DEG,
            "M": wrap_pi((L - varpi) * DEG),
        }

    def mean_motion(self, body: str) -> float:
        """n = d(L - varpi)/dt from the table, rad/s."""
        _, qdot = _ELEMENTS[check_body(body, self.bodies)]
        return (qdot[3] - qdot[4]) * DEG / _CENTURY_S

    def state(self, body: str, t) -> tuple[np.ndarray, np.ndarray]:
        """Position (km) and velocity (km/s): shape (3,) for scalar t, (N, 3) for array t."""
        body = check_body(body, self.bodies)
        el = self.elements(body, t)
        a, e = el["a"], el["e"]
        E = solve_kepler(el["M"], e)

        # perifocal position and velocity (eq. 3.6), written through E:
        # v_pf = n a / (1 - e cos E) (-sin E, sqrt(1 - e^2) cos E), equal to
        # sqrt(mu/p) (-sin nu, e + cos nu) with mu = n^2 a^3
        cE, sE = np.cos(E), np.sin(E)
        root = np.sqrt(1 - e**2)
        zero = np.zeros_like(cE)
        r_pf = np.stack([a * (cE - e), a * root * sE, zero], axis=-1)
        speed = self.mean_motion(body) * a / (1 - e * cE)
        # drift of the shape: dr_pf/da = r_pf / a; dr_pf/de at fixed M,
        # with dE/de = sin E / (1 - e cos E) from Kepler's equation
        _, qdot = _ELEMENTS[body]
        a_dot = qdot[0] * AU / _CENTURY_S
        e_dot = qdot[1] / _CENTURY_S
        dE_de = sE / (1 - e * cE)
        dx_de = a * (-sE * dE_de - 1)
        dy_de = a * (-e / root * sE + root * cE * dE_de)
        v_pf = np.stack(
            [
                -speed * sE + a_dot * (cE - e) + e_dot * dx_de,
                speed * root * cE + a_dot * root * sE + e_dot * dy_de,
                zero,
            ],
            axis=-1,
        )

        Q = _perifocal_to_ecliptic(el["Omega"], el["I"], el["omega"])
        r = np.einsum("...ij,...j->...i", Q, r_pf)
        v = np.einsum("...ij,...j->...i", Q, v_pf) + np.cross(self._frame_rate(body, el, Q), r)
        return r, v

    def _frame_rate(self, body, el, Q) -> np.ndarray:
        """Angular velocity of the perifocal frame, rad/s: Q = R3(Omega) R1(I) R3(omega)
        turns about z (Omegadot), the node line (Idot) and the orbit normal (omegadot)."""
        _, qdot = _ELEMENTS[body]
        inc_dot, varpi_dot, Omega_dot = np.array(qdot)[[2, 4, 5]] * DEG / _CENTURY_S
        omega_dot = varpi_dot - Omega_dot
        node = np.stack([np.cos(el["Omega"]), np.sin(el["Omega"]), np.zeros_like(el["Omega"])], -1)
        z = np.array([0.0, 0.0, 1.0])
        return Omega_dot * z + inc_dot * node + omega_dot * Q[..., :, 2]
