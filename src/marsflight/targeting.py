"""Targeting (shooting) from the Earth parking orbit to a Mars periapsis (MODEL-V2 §4-5, §7).

Unknowns x = (dv1, u0): the tangential-ish impulse on the parking orbit and the
argument of latitude of the burn point. Departure time t0 is fixed.

Three stages (V2 §5.3, with an intermediate one):

1. "numerical Lambert": Sun + Earth only, aim at a point near Mars at t2,
   r(t2) - r_M(t2) - offset = 0, offset = b* across the V1 arrival asymptote.
   Defined for any x, so Newton converges from the V1 guess even when it misses
   Mars' SOI by millions of km. Mars is off: with it, aiming close to the centre
   would drop the arc into the singularity.
2. Sun + Earth + Mars up to the SOI entry only: psi = (b - b*, t_p - t_p*),
   eq. 5.2, with t_p from the Mars-centred hyperbola through the entry state.
   Needed because Mars pulls on the spacecraft for weeks before the SOI: after
   stage 1, b at the SOI is off by thousands of km (the baseline: 4107 instead of
   7794 km) and the full trajectory may hit the planet. Stopping at the SOI keeps
   the residual defined and cheap.
3. Full trajectory to the periapsis: psi = (s r_p - (+-r_p*), t_p - t_p*), s = sign
   of the angular momentum about Mars. This is the exact target: inside the SOI
   the Sun's tide moves r_p by tens of km for a given b. The signed r_p is
   continuous through b = 0 and keeps the flyby direction.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from marsflight.conics import departure_hyperbola, soi_radius
from marsflight.constants import (
    A_EARTH,
    A_MARS,
    DAY,
    MU_EARTH,
    MU_MARS,
    MU_SUN,
    R_MARS,
    R_ORBIT_MARS,
    R_PARK_EARTH,
)
from marsflight.propagate import Trajectory, periapsis_event, propagate, sphere_event
from marsflight.results import TransferSolution

SOI_EARTH = soi_radius(A_EARTH, MU_EARTH, MU_SUN)
SOI_MARS = soi_radius(A_MARS, MU_MARS, MU_SUN)

# Noise floor: the state near Earth is held in heliocentric coordinates (~1e8 km,
# ~40 km/s), so round-off leaves ~1e-13 relative velocity noise on the escape arc
# (~5 um/s). The encounter amplifies it (~100 km of r_p per mm/s): the stage 2
# residual is noisy at ~0.5 km and ~0.7 s whatever rtol is. Hence the
# finite-difference steps give changes >> noise (~100 km and ~60 km in r_p),
# and the tolerances are not below the noise. Stage 3 starts within ~100 km of the
# target periapsis, so it uses smaller steps: a 100 km step there could dive the
# trial trajectory deep into the planet.
H_FD = np.array([1e-6, 3e-5])  # dv1 [km/s], u0 [rad]
H_FD_FINE = np.array([2e-7, 1e-5])  # stage 3: ~20 km in r_p, still >> noise
TOL_STAGE1 = (1.0, 1.0)  # km, km
TOL_STAGE2 = (10.0, 10.0)  # km, s (only a start for stage 3)
TOL_STAGE3 = (1.0, 1.0)  # km, s


class ShootingError(RuntimeError):
    """The residual is undefined for this x (no SOI entry, no periapsis, integrator failure)."""


# ---------------------------------------------------------------------------
# Initial conditions (V2 §4)
# ---------------------------------------------------------------------------


def departure_state(t0, dv1, u0, eph, r_park=R_PARK_EARTH, dalpha=0.0) -> np.ndarray:
    """Heliocentric state just after the burn (eqs. 4.1-4.2), shape (6,).

    The burn point is at angle u0 from the X axis around Earth; the impulse is
    along the circular velocity, turned by dalpha (direction error, task 4).
    """
    r_e, v_e = eph.state("earth", t0)
    v_c = np.sqrt(MU_EARTH / r_park)
    r = r_e + r_park * np.array([np.cos(u0), np.sin(u0), 0.0])
    v = (
        v_e
        + v_c * np.array([-np.sin(u0), np.cos(u0), 0.0])
        + dv1 * np.array([-np.sin(u0 + dalpha), np.cos(u0 + dalpha), 0.0])
    )
    return np.concatenate([r, v])


def guess_from_v_inf(v_inf_dep, r_park=R_PARK_EARTH) -> np.ndarray:
    """(dv1, u0) that leave the parking orbit with excess velocity v_inf_dep, eq. 4.3."""
    v_inf_dep = np.asarray(v_inf_dep, dtype=float)
    v_inf = float(np.linalg.norm(v_inf_dep))
    dv1 = np.sqrt(v_inf**2 + 2 * MU_EARTH / r_park) - np.sqrt(MU_EARTH / r_park)
    psi = np.arctan2(v_inf_dep[1], v_inf_dep[0])
    _, nu_inf = departure_hyperbola(v_inf, r_park, MU_EARTH)
    return np.array([dv1, psi - nu_inf])


def initial_guess(sol_v1: TransferSolution, r_park=R_PARK_EARTH) -> np.ndarray:
    """(dv1, u0) from a V1 transfer, eq. 4.3."""
    return guess_from_v_inf(sol_v1.v_inf_dep, r_park)


# ---------------------------------------------------------------------------
# Planet-relative quantities
# ---------------------------------------------------------------------------


def v_infinity(r_rel, v_rel, mu) -> float:
    """Hyperbolic excess speed from a planet-relative state (energy integral)."""
    return float(np.sqrt(v_rel @ v_rel - 2 * mu / np.linalg.norm(r_rel)))


def time_to_periapsis(r_rel, v_rel, mu) -> float:
    """Time from a hyperbolic planet-relative state to the periapsis, s (> 0 when approaching).

    Hyperbolic Kepler equation: t - t_p = sqrt(-a^3/mu) (e sinh F - F).
    """
    r = float(np.linalg.norm(r_rel))
    a = -mu / v_infinity(r_rel, v_rel, mu) ** 2
    e_vec = ((v_rel @ v_rel - mu / r) * r_rel - (r_rel @ v_rel) * v_rel) / mu
    e = float(np.linalg.norm(e_vec))
    F = np.sign(r_rel @ v_rel) * np.arccosh((1 - r / a) / e)
    return float(-np.sqrt(-(a**3) / mu) * (e * np.sinh(F) - F))


def b_target(r_p, v_inf, mu) -> float:
    """|b| that gives periapsis r_p for excess speed v_inf (eq. 5.2)."""
    return r_p * np.sqrt(1 + 2 * mu / (r_p * v_inf**2))


def impact_parameter_2d(r_rel, v_rel, mu) -> float:
    """Signed impact parameter b = (r x v)_z / v_inf (eq. 5.1): b > 0 = prograde flyby."""
    h_z = r_rel[0] * v_rel[1] - r_rel[1] * v_rel[0]
    return h_z / v_infinity(r_rel, v_rel, mu)


# ---------------------------------------------------------------------------
# Damped Newton with finite-difference Jacobian (eq. 5.3)
# ---------------------------------------------------------------------------


@dataclass
class ShootingResult:
    x: np.ndarray
    residual: np.ndarray
    iterations: int
    converged: bool
    history: list[float] = field(default_factory=list)  # max |psi_i / tol_i| per iteration


def jacobian_fd(residual: Callable, x, h) -> np.ndarray:
    """Central differences, column k = d psi / d x_k."""
    x = np.asarray(x, dtype=float)
    cols = []
    for k in range(len(x)):
        step = np.zeros_like(x)
        step[k] = h[k]
        cols.append((residual(x + step) - residual(x - step)) / (2 * h[k]))
    return np.column_stack(cols)


def newton_shoot(
    residual: Callable[[np.ndarray], np.ndarray],
    x0,
    h,
    tol,
    max_iter: int = 20,
    max_halvings: int = 10,
) -> ShootingResult:
    """Solve residual(x) = 0 by damped Newton.

    Converged when |psi_i| < tol_i for every component. A step is accepted if it
    reduces max|psi_i / tol_i|; otherwise (or if the residual is undefined there,
    ShootingError) the step is halved. Returns converged=False instead of raising
    when the iterations or halvings run out.
    """
    tol = np.asarray(tol, dtype=float)
    x = np.asarray(x0, dtype=float).copy()
    psi = residual(x)

    def size(p):
        return float(np.max(np.abs(p) / tol))

    history = [size(psi)]
    for it in range(max_iter + 1):
        if history[-1] < 1.0:
            return ShootingResult(x, psi, it, True, history)
        if it == max_iter:
            break
        step = -np.linalg.solve(jacobian_fd(residual, x, h), psi)
        lam = 1.0
        for _ in range(max_halvings + 1):
            try:
                psi_new = residual(x + lam * step)
                if size(psi_new) < history[-1]:
                    break
            except ShootingError:
                pass
            lam /= 2
        else:
            break  # no decrease along the Newton direction
        x = x + lam * step
        psi = psi_new
        history.append(size(psi))
    return ShootingResult(x, psi, len(history) - 1, False, history)


# ---------------------------------------------------------------------------
# Earth -> Mars targeting
# ---------------------------------------------------------------------------


@dataclass
class TargetingResult:
    solution: TransferSolution  # model "V2"
    stages: list[ShootingResult]  # the three shooting stages
    trajectory: Trajectory  # from t0 to the Mars periapsis
    r_p: float  # achieved periapsis radius, km
    b: float  # impact parameter at Mars SOI entry, km
    t_soi_earth: float  # leaving Earth's SOI, s past J2000
    t_soi_mars: float  # entering Mars' SOI


class Targeter:
    """Shooting problem for a fixed departure time t0 (planar, model V2 level B)."""

    def __init__(
        self,
        eph,
        t0: float,
        t_p: float,
        r_p: float = R_ORBIT_MARS,
        prograde: bool = True,
        r_park: float = R_PARK_EARTH,
        v_inf_arr=None,
        rtol: float = 1e-12,
    ):
        """v_inf_arr: expected arrival excess velocity (e.g. from V1); sets the stage 1
        aim point. None = aim at the centre of Mars."""
        self.eph, self.t0, self.t_p, self.r_p = eph, float(t0), float(t_p), float(r_p)
        self.sign = 1.0 if prograde else -1.0
        self.r_park, self.rtol = r_park, rtol
        self.aim_offset = np.zeros(2)
        if v_inf_arr is not None:
            v = np.asarray(v_inf_arr, dtype=float)[:2]
            v_inf = float(np.linalg.norm(v))
            b_star = b_target(self.r_p, v_inf, MU_MARS)
            # r_rel = b n with n = (v_y, -v_x)/|v| gives (r_rel x v)_z = b |v| > 0: prograde
            self.aim_offset = self.sign * b_star * np.array([v[1], -v[0]]) / v_inf

    def y0(self, x) -> np.ndarray:
        return departure_state(self.t0, x[0], x[1], self.eph, self.r_park)

    # -- stage 1 -----------------------------------------------------------

    def residual_aim(self, x) -> np.ndarray:
        """Stage 1: (x, y) of r(t_p) - r_M(t_p) - aim_offset, Sun + Earth only, km."""
        traj = self._run(x, ("earth",), self.t_p)
        r_m, _ = self.eph.state("mars", self.t_p)
        return (traj.r(self.t_p) - r_m)[:2] - self.aim_offset

    # -- stage 2 -----------------------------------------------------------

    def residual_bplane(self, x) -> np.ndarray:
        """Stage 2: (b - b*, t_p - t_p*) at Mars' SOI entry, t_p from the hyperbola; km, s."""
        entry = sphere_event(self.eph, "mars", SOI_MARS, -1, terminal=True, name="soi_mars")
        traj = self._run(x, ("earth", "mars"), self.t_p + 30 * DAY, [entry])
        if traj.terminated_by != "soi_mars":
            raise ShootingError("the trajectory does not enter Mars' sphere of influence")
        r_m, v_m = self.eph.state("mars", traj.t_end)
        y = traj.y_end
        rel_r, rel_v = y[:3] - r_m, y[3:] - v_m
        b_star = self.sign * b_target(self.r_p, v_infinity(rel_r, rel_v, MU_MARS), MU_MARS)
        t_p = traj.t_end + time_to_periapsis(rel_r, rel_v, MU_MARS)
        return np.array([impact_parameter_2d(rel_r, rel_v, MU_MARS) - b_star, t_p - self.t_p])

    # -- stage 3 -----------------------------------------------------------

    def flyby(self, x) -> tuple[Trajectory, dict]:
        """Sun + Earth + Mars up to the periapsis at Mars; raises ShootingError if none."""
        events = [
            sphere_event(self.eph, "earth", SOI_EARTH, +1, name="soi_earth"),
            sphere_event(self.eph, "mars", SOI_MARS, -1, name="soi_mars"),
            periapsis_event(self.eph, "mars", SOI_MARS, terminal=True, name="periapsis"),
            # guard against the singularity only: for a point mass, a trial arc below the
            # surface is a valid intermediate iterate (the residual stays continuous)
            sphere_event(self.eph, "mars", 0.1 * R_MARS, -1, terminal=True, name="impact"),
        ]
        t_end = self.t_p + 30 * DAY  # room for a late periapsis during the iterations
        traj = self._run(x, ("earth", "mars"), t_end, events)
        if traj.terminated_by == "impact":
            raise ShootingError("the trajectory passes too close to Mars' centre")
        if traj.terminated_by != "periapsis" or not len(traj.events["soi_mars"]):
            raise ShootingError("no periapsis inside Mars' sphere of influence")
        t_peri = traj.t_end
        r_m, v_m = self.eph.state("mars", t_peri)
        y = traj.y_end
        rel_r, rel_v = y[:3] - r_m, y[3:] - v_m
        h_z = rel_r[0] * rel_v[1] - rel_r[1] * rel_v[0]
        info = {
            "t_p": t_peri,
            "r_p": float(np.linalg.norm(rel_r)),
            "signed_r_p": float(np.sign(h_z) * np.linalg.norm(rel_r)),
            "v_p": float(np.linalg.norm(rel_v)),
        }
        return traj, info

    def residual_periapsis(self, x) -> np.ndarray:
        """Stage 3: (signed r_p - target, t_p - t_p*), km and s."""
        _, info = self.flyby(x)
        return np.array([info["signed_r_p"] - self.sign * self.r_p, info["t_p"] - self.t_p])

    # -- driver ------------------------------------------------------------

    def solve(self, x0, e_target: float = 0.0, max_iter: int = 20) -> TargetingResult:
        """Stages 1-3 from x0; raises ShootingError if a stage does not converge."""
        stages = []
        x = np.asarray(x0, dtype=float)
        for k, (residual, h, tol) in enumerate(
            [
                (self.residual_aim, H_FD, TOL_STAGE1),
                (self.residual_bplane, H_FD, TOL_STAGE2),
                (self.residual_periapsis, H_FD_FINE, TOL_STAGE3),
            ],
            start=1,
        ):
            res = newton_shoot(residual, x, h, tol=tol, max_iter=max_iter)
            if not res.converged:
                raise ShootingError(f"stage {k} did not converge: {res.history}")
            stages.append(res)
            x = res.x
        return self._result(stages, e_target)

    def _run(self, x, bodies, t_end, events=()) -> Trajectory:
        try:
            return propagate(
                self.t0,
                self.y0(x),
                t_end,
                self.eph,
                bodies,
                events=events,
                rtol=self.rtol,
                atol=self.rtol,
            )
        except RuntimeError as err:  # e.g. the trajectory ran into a planet's centre
            raise ShootingError(str(err)) from err

    def _result(self, stages, e_target) -> TargetingResult:
        x = stages[-1].x
        traj, info = self.flyby(x)
        y0 = self.y0(x)

        t_se = traj.events["soi_earth"].t[0]
        r_e, v_e = self.eph.state("earth", t_se)
        y_se = traj.events["soi_earth"].y[0]
        rel_v_e = y_se[3:] - v_e
        v_inf_dep = (
            rel_v_e * v_infinity(y_se[:3] - r_e, rel_v_e, MU_EARTH) / np.linalg.norm(rel_v_e)
        )

        t_sm = traj.events["soi_mars"].t[0]
        r_m, v_m = self.eph.state("mars", t_sm)
        y_sm = traj.events["soi_mars"].y[0]
        rel_r_m, rel_v_m = y_sm[:3] - r_m, y_sm[3:] - v_m
        v_inf_m = v_infinity(rel_r_m, rel_v_m, MU_MARS)
        v_inf_arr = rel_v_m * v_inf_m / np.linalg.norm(rel_v_m)

        dv_arr = info["v_p"] - np.sqrt(MU_MARS * (1 + e_target) / info["r_p"])  # eq. 7.1
        y_p = traj.y_end
        solution = TransferSolution(
            model="V2",
            t0=self.t0,
            dt=info["t_p"] - self.t0,
            r1=y0[:3],
            v1=y0[3:],
            r2=y_p[:3],
            v2=y_p[3:],
            v_inf_dep=v_inf_dep,
            v_inf_arr=v_inf_arr,
            dv_dep=float(x[0]),
            dv_arr=float(dv_arr),
        )
        return TargetingResult(
            solution=solution,
            stages=stages,
            trajectory=traj,
            r_p=info["r_p"],
            b=impact_parameter_2d(rel_r_m, rel_v_m, MU_MARS),
            t_soi_earth=float(t_se),
            t_soi_mars=float(t_sm),
        )


def target_from_v1(sol_v1: TransferSolution, eph, **kwargs) -> TargetingResult:
    """V2 counterpart of a V1 transfer: same t0, periapsis at V1's arrival time."""
    e_target = kwargs.pop("e_target", 0.0)
    kwargs.setdefault("v_inf_arr", sol_v1.v_inf_arr)
    targeter = Targeter(eph, sol_v1.t0, sol_v1.t_arr, **kwargs)
    return targeter.solve(initial_guess(sol_v1, targeter.r_park), e_target=e_target)
