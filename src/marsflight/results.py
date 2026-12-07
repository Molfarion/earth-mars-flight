"""Result containers shared by all models (and, from stage 3, text/LaTeX output).

Units: km, s, km/s; times are seconds past J2000 (TDB).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TransferSolution:
    """Two-impulse Earth -> Mars transfer in the patched-conic approximation.

    Heliocentric states of the spacecraft at departure (r1, v1) and arrival
    (r2, v2); v_inf_* are the hyperbolic excess velocity vectors relative to
    Earth and Mars; dv_* are the planetocentric impulses.
    """

    model: str
    t0: float  # departure, s past J2000
    dt: float  # time of flight, s
    r1: np.ndarray
    v1: np.ndarray
    r2: np.ndarray
    v2: np.ndarray
    v_inf_dep: np.ndarray
    v_inf_arr: np.ndarray
    dv_dep: float  # km/s
    dv_arr: float  # km/s

    @property
    def t_arr(self) -> float:
        """Arrival time, s past J2000."""
        return self.t0 + self.dt

    @property
    def c3(self) -> float:
        """Characteristic energy C3 = |v_inf_dep|^2, km^2/s^2."""
        return float(self.v_inf_dep @ self.v_inf_dep)

    @property
    def dv_total(self) -> float:
        """Total impulse, km/s."""
        return self.dv_dep + self.dv_arr
