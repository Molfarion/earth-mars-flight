"""Task 4: sensitivity of the result to errors of the initial speed and direction.

Errors of the departure impulse on the 200 km parking orbit: dv (magnitude),
dalpha (direction in the orbit plane), dbeta (out of the plane); 1 sigma =
1 m/s and 0.1 deg. Their effect is the miss at Mars in the B-plane.
    V1  closed-form coefficients (MODEL-V1 §7) checked against exact Kepler
        arcs; launch errors through the departure hyperbola (patched conics);
    V2  the targeted planar transfer flown open loop with errors (Sun + Earth +
        Mars): impact parameter b, periapsis, impacts (MODEL-V2 §8; no dbeta);
    V3  the same as V1 on the 2026 Standish transfer (type II, 3-D).
For each model: linear coefficients, tolerances (reach Mars' SOI; periapsis
within +-50 km of the target without correction), Monte Carlo with the linear
covariance ellipse, and for V3 the cost of a correction (TCM) against its time.

Outputs (default locations, or all in --out):
    docs/images/task4_analytic_check.pdf    V1 formulas 7.2, 7.4, 7.5 against Kepler
    docs/images/task4_linearity.pdf         miss in the B-plane against each error
    docs/images/task4_monte_carlo.pdf       V3 B-plane scatter + ellipses; V2 histogram of b
    docs/images/task4_tcm.pdf               V3: dv of the correction against its time
    docs/tables/task4_sensitivity.tex       coefficients and tolerances, V1 / V2 / V3
    docs/tables/task4_monte_carlo.tex       Monte Carlo statistics
    results/task4_sensitivity.txt           the same as text + checks

Usage:
    uv run python scripts/task4_sensitivity.py [--quick] [--out DIR] [--refresh]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse

from marsflight import plotting, results
from marsflight.constants import DAY, DEG, MU_MARS, MU_SUN, R_MARS
from marsflight.kepler import propagate_kepler
from marsflight.models.v1_analytic import V1AnalyticModel
from marsflight.models.v2_planar import OUTCOME_FIELDS, V2Dispersion, V2PlanarModel
from marsflight.models.v3_patched import V3PatchedModel
from marsflight.results import fmt
from marsflight.sensitivity import (
    PatchedDispersion,
    error_ellipse,
    first_crossing,
    linear_dispersion,
    monte_carlo,
    perturb_heliocentric,
    sample_errors,
)
from marsflight.targeting import SOI_MARS, b_target

SIGMA_V = 1e-3  # km/s, 1 sigma of the impulse magnitude
SIGMA_DIR = 0.1 * DEG  # rad, 1 sigma of each direction angle
SIGMAS = np.array([SIGMA_V, SIGMA_DIR, SIGMA_DIR])
SEED = 2026
DRP_TOL = 50.0  # km: periapsis accuracy for the orbit insertion without correction
T_TCM_TABLE = 10.0  # days after departure: TCM cost in the table

N_MC = {"quick": 200, "full": 5000}  # V1, V3 (Kepler arcs, ~1 ms each)
N_MC_V2 = {"quick": 16, "full": 1000}  # V2 (integration, ~0.1 s each)
SCAN_V2 = {"quick": 5, "full": 13}  # V2 points per error axis
SCAN_KEPLER = 81  # V1, V3 points per error axis
SCAN_RANGE = np.array([3e-3, 1.0 * DEG, 1.0 * DEG])  # +- dv, dalpha, dbeta
TOL_N = {"quick": 9, "full": 25}  # scan points before Brent (tolerances)
SOI_X_MAX = np.array([0.02, 15 * DEG, 15 * DEG])  # search limits for the SOI tolerance
INSERT_X_MAX = np.array([5e-3, 1.0 * DEG, 1.0 * DEG])  # ... and for the insertion one
# V2 central-difference steps: b changes by ~1400 km, >> its ~0.5 km round-off noise
# (targeting.py), so the coefficients are good to ~0.1 % on any platform; the
# quadratic term cancels in a central difference
H_V2 = np.array([1e-5, 1e-3])  # dv [km/s], dalpha [rad]

AXES = ("dv", "dalpha", "dbeta")
UNIT = np.array([1e-3, DEG, DEG])  # output units: m/s, deg, deg


# ---------------------------------------------------------------------------
# Computations
# ---------------------------------------------------------------------------


def analytic_check(v1: V1AnalyticModel) -> dict:
    """V1 formulas (7.2), (7.4), (7.5) against exact Kepler arcs (heliocentric errors)."""
    sol, sens, h = v1.baseline(), v1.sensitivity(), v1.hohmann
    r1, r2 = v1.r_e, v1.r_m

    dvh = np.linspace(-0.3, 0.3, 61)  # km/s
    a = 1 / (2 / r1 - (h.v1 + dvh) ** 2 / MU_SUN)
    dra = 2 * a - r1 - r2
    dtof = np.pi * np.sqrt(a**3 / MU_SUN) - h.tof

    dgamma = np.linspace(-2.0, 2.0, 41) * DEG
    ds, dr = np.empty_like(dgamma), np.empty_like(dgamma)
    for k, g in enumerate(dgamma):
        r, _ = propagate_kepler(
            sol.r1, perturb_heliocentric(sol.r1, sol.v1, 0, g, 0), sol.dt, MU_SUN
        )
        ds[k] = r2 * np.arctan2(np.cross(sol.r2, r)[2], sol.r2 @ r)
        dr[k] = np.linalg.norm(r) - r2

    dbeta = SIGMA_DIR
    v_b = perturb_heliocentric(sol.r1, sol.v1, 0, 0, dbeta)
    taus = np.linspace(0.0, sol.dt, 61)
    theta, dz = np.empty_like(taus), np.empty_like(taus)
    for k, tau in enumerate(taus):
        r0, _ = propagate_kepler(sol.r1, sol.v1, tau, MU_SUN)
        r, _ = propagate_kepler(sol.r1, v_b, tau, MU_SUN)
        theta[k] = np.arccos(np.clip(r0 @ sol.r1 / np.linalg.norm(r0) / r1, -1, 1))
        dz[k] = r[2]
    return {
        "sens": sens,
        "dvh": dvh,
        "dra": dra,
        "dra_lin": sens.dra_dv * dvh,
        "dtof": dtof,
        "dtof_lin": sens.dtof_dv * dvh,
        "dgamma": dgamma,
        "ds": ds,
        "ds_lin": sens.ds_dgamma * dgamma,
        "dr_gamma": dr,
        "theta": theta,
        "dz": dz,
        "dz_lin": sens.dz_dbeta(theta) * dbeta,
        "dbeta": dbeta,
    }


def axis_errors(k: int, x) -> np.ndarray:
    """Errors with only component k set to x; shape (len(x), 3)."""
    e = np.zeros((np.size(x), 3))
    e[:, k] = x
    return e


def tolerance(f, level: float, x_max: float, n: int) -> float:
    """Smallest |x| (either sign) with f(x) = level, f(0) < level; NaN if beyond x_max."""
    xs = [first_crossing(lambda s, sg=sg: f(sg * s), level, x_max, n) for sg in (1.0, -1.0)]
    xs = [x for x in xs if np.isfinite(x)]
    return min(xs) if xs else float("nan")


def drp_db(b: float, v_inf: float) -> float:
    """d(r_p)/d(b) of the arrival hyperbola, from r_p = mu/v^2 (sqrt(1 + (b v^2/mu)^2) - 1)."""
    q = b * v_inf**2 / MU_MARS
    return q / np.sqrt(1 + q**2)


class Patched:
    """A patched-conic model (V1 or V3) with its launch-error results."""

    def __init__(self, name, sol, eph, r_target):
        self.name, self.sol = name, sol
        self.disp = PatchedDispersion(sol, eph)
        v_inf = float(np.linalg.norm(sol.v_inf_arr))
        self.b_star = b_target(r_target, v_inf, MU_MARS)
        self.db_tol = DRP_TOL / drp_db(self.b_star, v_inf)  # |B - B*| for |r_p - r_p*| < tol
        self.jac = self.disp.jacobian()

    def miss(self, errors) -> float:
        return float(np.linalg.norm(self.disp.bplane(errors)))

    def scans(self) -> dict:
        out = {}
        for k, name in enumerate(AXES):
            x = np.linspace(-SCAN_RANGE[k], SCAN_RANGE[k], SCAN_KEPLER)
            out[name] = (x, np.array([self.miss(e) for e in axis_errors(k, x)]))
        return out

    def tolerances(self, n: int) -> dict:
        out = {}
        for k, name in enumerate(AXES):
            e = np.eye(3)[k]
            out[f"soi_{name}"] = tolerance(
                lambda x, e=e: self.disp.encounter(x * e).distance, SOI_MARS, SOI_X_MAX[k], n
            )
            out[f"ins_{name}"] = tolerance(
                lambda x, e=e: self.miss(x * e), self.db_tol, INSERT_X_MAX[k], n
            )
        return out

    def monte_carlo(self, n: int, cache_dir, refresh) -> dict:
        errors = sample_errors(n, SIGMA_V, SIGMA_DIR, SEED)

        def compute():
            return {"errors": errors, **self.disp.sample(errors)}

        params = {
            "model": self.name,
            "n": n,
            "sigmas": SIGMAS.tolist(),
            "seed": SEED,
            "t0": self.sol.t0,
        }
        return results.cached(f"task4_mc_{self.name.lower()}", compute, params, cache_dir, refresh)

    def tcm(self, mc: dict, t_days) -> dict:
        """Linear minimum-norm TCM for every Monte Carlo sample at each correction time."""
        b = np.column_stack([mc["b_t"], mc["b_r"]])
        dv = np.empty((len(t_days), len(b)))
        for k, td in enumerate(t_days):
            jac = self.disp.tcm_jacobian(self.sol.t0 + td * DAY)
            dv[k] = np.linalg.norm(self.disp.tcm_linear(jac, b), axis=1)
        return {"t_days": np.asarray(t_days), "dv": dv}

    def tcm_check(self, t_days: float) -> list[tuple[str, float, float]]:
        """Linear against Newton TCM for 1-sigma errors along each axis (km/s)."""
        rows = []
        jac = self.disp.tcm_jacobian(self.sol.t0 + t_days * DAY)
        for k, name in enumerate(AXES):
            e = np.eye(3)[k] * SIGMAS[k]
            lin = np.linalg.norm(self.disp.tcm_linear(jac, self.disp.bplane(e)))
            newton = np.linalg.norm(self.disp.tcm_newton(e, self.sol.t0 + t_days * DAY))
            rows.append((name, float(lin), float(newton)))
        return rows


def v2_results(v2: V2PlanarModel, mode: str, cache_dir, refresh) -> dict:
    """V2 coefficients, scans, tolerances and Monte Carlo (cached together)."""
    nominal = v2.baseline()
    disp = V2Dispersion(v2, nominal)
    n_scan, n_tol, n_mc = SCAN_V2[mode], TOL_N[mode], N_MC_V2[mode]

    def compute():
        out = {
            "b0": disp.b0,
            "r_p0": disp.r_p0,
            "v_inf": np.linalg.norm(nominal.solution.v_inf_arr),
        }
        for k, name in enumerate(AXES[:2]):
            e = np.eye(2)[k] * H_V2[k]
            plus, minus = disp(e), disp(-e)
            out[f"db_{name}"] = (plus[2] - minus[2]) / (2 * H_V2[k])
            # r_p through the hyperbola, not differences: at -h the flight may hit Mars
            out[f"drp_{name}"] = drp_db(disp.b0, out["v_inf"]) * out[f"db_{name}"]
            x = np.linspace(-SCAN_RANGE[k], SCAN_RANGE[k], n_scan)
            scan = np.array([disp(np.eye(2)[k] * xi) for xi in x])
            out[f"scan_{name}_x"], out[f"scan_{name}_b"] = x, scan[:, 2]
            out[f"soi_{name}"] = tolerance(
                lambda s, k=k: disp(np.eye(2)[k] * s)[4], SOI_MARS, SOI_X_MAX[k], n_tol
            )

            def drp(s, k=k):
                r_p = disp(np.eye(2)[k] * s)[3]
                return abs(r_p - disp.r_p0) if np.isfinite(r_p) else np.inf

            out[f"ins_{name}"] = tolerance(drp, DRP_TOL, INSERT_X_MAX[k], n_tol)
        errors = sample_errors(n_mc, SIGMA_V, SIGMA_DIR, SEED)
        out["mc_errors"] = errors
        out["mc"] = monte_carlo(disp, errors[:, :2])
        return out

    params = {
        "model": "V2",
        "t0": nominal.solution.t0,
        "n_scan": n_scan,
        "n_tol": n_tol,
        "n_mc": n_mc,
        "sigmas": SIGMAS.tolist(),
        "seed": SEED,
        "drp_tol": DRP_TOL,
        "h": H_V2.tolist(),
    }
    res = results.cached("task4_v2", compute, params, cache_dir, refresh)
    return {k: (v.item() if np.ndim(v) == 0 else v) for k, v in res.items()}


def tcm_days(dt_days: float, quick: bool) -> np.ndarray:
    early = np.geomspace(1.0, 30.0, 6 if quick else 12)
    late = np.arange(40.0, dt_days - 9.0, 40.0 if quick else 10.0)
    return np.unique(np.r_[early, late, T_TCM_TABLE])


def mc_stats_patched(m: Patched, mc: dict) -> dict:
    cov = linear_dispersion(m.jac, SIGMAS)
    b = np.column_stack([mc["b_t"], mc["b_r"]])
    return {
        "n": len(b),
        "sig_t": float(np.std(mc["b_t"])),
        "sig_r": float(np.std(mc["b_r"])),
        "sig_t_lin": float(np.sqrt(cov[0, 0])),
        "sig_r_lin": float(np.sqrt(cov[1, 1])),
        "p_soi": float(np.mean(mc["d_min"] < SOI_MARS)),
        "p_impact": float("nan"),
        "p_insert": float(np.mean(np.linalg.norm(b, axis=1) < m.db_tol)),
    }


def mc_stats_v2(r: dict) -> dict:
    mc = r["mc"]
    f = {name: mc[:, k] for k, name in enumerate(OUTCOME_FIELDS)}
    entered = f["entered"] > 0
    sig_lin = np.hypot(r["db_dv"] * SIGMA_V, r["db_dalpha"] * SIGMA_DIR)
    return {
        "n": len(mc),
        "sig_t": float(np.std(f["b"][entered] - r["b0"])) if entered.any() else float("nan"),
        "sig_r": float("nan"),
        "sig_t_lin": float(sig_lin),
        "sig_r_lin": float("nan"),
        "p_soi": float(np.mean(entered)),
        "p_impact": float(np.mean(f["impact"] > 0)),
        "p_insert": float(np.mean(np.abs(f["r_p"] - r["r_p0"]) < DRP_TOL)),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

STYLES = {
    "V1": {"color": plotting.INK, "label": "V1 (колові орбіти)"},
    "V2": {"color": plotting.COLORS["mars"], "label": "V2 (чисельна, плоска)"},
    "V3": {"color": plotting.COLORS["earth"], "label": "V3 (Standish, 2026 р.)"},
}


def plot_analytic_check(chk: dict, out):
    fig, axes = plt.subplots(1, 3, figsize=(plotting.TEXT_WIDTH, 2.5))
    lin = {"color": plotting.COLORS["earth"], "ls": "--", "lw": 1.2, "label": "лінійна формула"}
    exact = {"color": plotting.INK, "lw": 1.6, "label": "задача Кеплера"}

    ax = axes[0]
    ax.plot(chk["dvh"] * 1e3, chk["dra"] / 1e6, **exact)
    ax.plot(chk["dvh"] * 1e3, chk["dra_lin"] / 1e6, **lin)
    ax.set_xlabel(r"$\delta v_1$, м/с")
    ax.set_ylabel(r"$\delta r_a$, млн км")
    ax.set_title("(7.2)", loc="left")

    ax = axes[1]
    ax.plot(chk["dgamma"] / DEG, chk["ds"] / 1e6, **exact)
    ax.plot(chk["dgamma"] / DEG, chk["ds_lin"] / 1e6, **lin)
    ax.set_xlabel(r"$\delta\gamma$, °")
    ax.set_ylabel(r"$\delta s$, млн км")
    ax.set_title("(7.4)", loc="left")

    ax = axes[2]
    ax.plot(chk["theta"] / DEG, chk["dz"] / 1e3, **exact)
    ax.plot(chk["theta"] / DEG, chk["dz_lin"] / 1e3, **lin)
    ax.set_xlabel(r"$\theta$, °")
    ax.set_ylabel(r"$\delta z$, тис. км")
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_title(rf"(7.5), $\delta\beta$ = {plotting.comma(chk['dbeta'] / DEG)}°", loc="left")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    return plotting.save(fig, "task4_analytic_check", out)


def plot_linearity(scans: dict, v2: dict, out):
    fig, axes = plt.subplots(1, 3, figsize=(plotting.TEXT_WIDTH, 2.6), sharey=True)
    xlabels = (r"$\delta v$, м/с", r"$\delta\alpha$, °", r"$\delta\beta$, °")
    for k, name in enumerate(AXES):
        ax = axes[k]
        for model in ("V1", "V3"):
            x, miss = scans[model][name]
            ax.plot(
                x / UNIT[k],
                miss / 1e3,
                color=STYLES[model]["color"],
                lw=1.6,
                label=STYLES[model]["label"],
            )
        if k < 2:
            x, b = v2[f"scan_{name}_x"], v2[f"scan_{name}_b"]
            ax.plot(
                x / UNIT[k],
                np.abs(b - v2["b0"]) / 1e3,
                "o",
                ms=4.5,
                color=STYLES["V2"]["color"],
                mec="white",
                mew=0.8,
                zorder=5,
                label=STYLES["V2"]["label"],
            )
        else:
            ax.text(
                0.5,
                0.9,
                "V2: лише в площині",
                transform=ax.transAxes,
                ha="center",
                fontsize=8,
                color=plotting.INK_SECONDARY,
            )
        ax.set_xlabel(xlabels[k])
    axes[0].set_ylabel(r"$|\Delta\mathbf{B}|$, тис. км")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    return plotting.save(fig, "task4_linearity", out)


def plot_monte_carlo(v3: Patched, mc3: dict, v2: dict, out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(plotting.TEXT_WIDTH, 3.0))

    ax.plot(
        mc3["b_t"] / 1e3,
        mc3["b_r"] / 1e3,
        ".",
        ms=1.5,
        color=STYLES["V3"]["color"],
        alpha=0.35,
        rasterized=True,
    )
    cov = linear_dispersion(v3.jac, SIGMAS) / 1e6
    for k_sigma, ls in ((1, "-"), (3, "--")):
        a, b, ang = error_ellipse(cov, k_sigma)
        ax.add_patch(
            Ellipse(
                (0, 0),
                2 * a,
                2 * b,
                angle=ang / DEG,
                fill=False,
                color=plotting.INK,
                lw=1.0,
                ls=ls,
                label=f"лінійна теорія, {k_sigma}σ",
            )
        )
    ax.add_patch(
        Circle(
            (0, 0),
            SOI_MARS / 1e3,
            fill=False,
            color=plotting.COLORS["mars"],
            lw=1.0,
            ls=":",
            label="сфера дії Марса",
        )
    )
    lim = 1.15 * SOI_MARS / 1e3
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$B_T$, тис. км")
    ax.set_ylabel(r"$B_R$, тис. км")
    ax.set_title(f"V3, N = {len(mc3['b_t'])}", loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=1, fontsize=7)

    mc = v2["mc"]
    b = mc[:, 2]
    b = b[np.isfinite(b)] / 1e3
    _, edges, _ = bx.hist(b, bins=40, color=STYLES["V2"]["color"], alpha=0.75)
    sig = mc_stats_v2(v2)["sig_t_lin"] / 1e3
    xs = np.linspace(b.min(), b.max(), 200)
    scale = len(b) * (edges[1] - edges[0]) / (sig * np.sqrt(2 * np.pi))
    bx.plot(
        xs,
        scale * np.exp(-0.5 * ((xs - v2["b0"] / 1e3) / sig) ** 2),
        color=plotting.INK,
        lw=1.0,
        label="лінійна теорія",
    )
    b_imp = b_target(R_MARS, v2["v_inf"], MU_MARS) / 1e3
    bx.axvspan(
        -b_imp, b_imp, color=plotting.INK_SECONDARY, alpha=0.25, lw=0, label="зіткнення з Марсом"
    )
    bx.set_xlabel(r"$b$, тис. км")
    bx.set_ylabel("кількість реалізацій")
    bx.set_title(f"V2, N = {len(mc)}", loc="left")
    bx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=1, fontsize=7)
    fig.tight_layout()
    return plotting.save(fig, "task4_monte_carlo", out)


def plot_tcm(tcm3: dict, out):
    fig, ax = plt.subplots(figsize=plotting.FULL)
    t, dv = tcm3["t_days"], tcm3["dv"] * 1e3
    q05, q50, q95 = np.percentile(dv, [5, 50, 95], axis=1)
    color = STYLES["V3"]["color"]
    ax.fill_between(t, q05, q95, color=color, alpha=0.2, lw=0, label="5–95 % реалізацій")
    ax.plot(t, q50, color=color, lw=1.8, label="медіана")
    ax.set_yscale("log")
    ax.set_xlim(0, t.max() * 1.02)
    ax.set_xlabel(r"Момент корекції $t_c - t_0$, діб")
    ax.set_ylabel(r"$\Delta v_{TCM}$, м/с")
    ax.legend(loc="upper left", frameon=False)
    return plotting.save(fig, "task4_tcm", out)


# ---------------------------------------------------------------------------
# Tables and log
# ---------------------------------------------------------------------------


def num(x, digits=3):
    return fmt(x, digits, latex=False)


def coefficient_rows(sens, models: dict, v2: dict) -> list[dict]:
    """Per error axis: |dB/dx| in thousand km per output unit, V1 analytic / V1 / V2 / V3."""
    analytic = (sens.dra_dv * sens.dvinf_dvp, 0.0, 0.0)  # Hohmann: direction errors second order
    rows = []
    for k, name in enumerate(AXES):
        row = {"axis": name, "analytic": analytic[k] * UNIT[k]}
        for model, m in models.items():
            row[model] = np.linalg.norm(m.jac[:, k]) * UNIT[k]
        row["V2"] = abs(v2[f"db_{name}"]) * UNIT[k] if k < 2 else float("nan")
        rows.append(row)
    return rows


# (kind, label, scale from km/s and rad, units, decimals)
TOLERANCE_ROWS = (
    (
        "soi",
        "потрапляння в сферу дії",
        (1e3, 1 / DEG, 1 / DEG),
        ("м/с", r"$^\circ$", r"$^\circ$"),
        2,
    ),
    (
        "ins",
        rf"$|\Delta r_\pi| \le {DRP_TOL:.0f}$ км",
        (1e6, 3600 / DEG, 3600 / DEG),
        ("мм/с", r"$''$", r"$''$"),
        2,
    ),
)

AXIS_LABELS = {
    "dv": (r"$\delta v$", "м/с"),
    "dalpha": (r"$\delta\alpha$", r"$^\circ$"),
    "dbeta": (r"$\delta\beta$", r"$^\circ$"),
}


def sensitivity_table(coef, tol, sens, out):
    def cell(x, digits):
        return fmt(x, digits)

    rows = []
    for r in coef:
        sym, unit = AXIS_LABELS[r["axis"]]
        per = "1 м/с" if unit == "м/с" else "1" + unit
        rows.append(
            [
                rf"$|\partial \mathbf{{B}}/\partial {sym[1:-1]}|$, тис. км на {per}",
                cell(r["analytic"] / 1e3, 1),
                cell(r["V1"] / 1e3, 1),
                cell(r["V2"] / 1e3, 1),
                cell(r["V3"] / 1e3, 1),
            ]
        )
    # SOI tolerance of dv from the closed-form miss r_SOI / |dB/dv|; the rest has no formula
    analytic_soi_dv = sens.r_soi / (sens.dra_dv * sens.dvinf_dvp)
    for kind, label, scale, units, digits in TOLERANCE_ROWS:
        for k, name in enumerate(AXES):
            sym, _ = AXIS_LABELS[name]
            analytic = analytic_soi_dv if (kind, k) == ("soi", 0) else np.nan
            rows.append(
                [
                    rf"допуск {sym} ({label}), {units[k]}",
                    cell(analytic * scale[k], digits),
                    *(
                        cell(tol[m][f"{kind}_{name}"] * scale[k], digits)
                        for m in ("V1", "V2", "V3")
                    ),
                ]
            )
    header = ["Величина", "V1 (формули)", "V1", "V2", "V3"]
    return results.to_latex_table(
        rows,
        header,
        caption=(
            "Чутливість промаху в картинній площині до похибок імпульсу на опорній орбіті "
            "та допуски на похибки (кожна похибка окремо)"
        ),
        label="tab:task4-sensitivity",
        name="task4_sensitivity",
        out_dir=out,
        align="lcccc",
    )


def monte_carlo_table(stats, tcm_at, out):
    def pct(p):
        return fmt(100 * p, 1)

    order = ("V1", "V2", "V3")
    rows = [
        ["кількість реалізацій", *(fmt(stats[m]["n"], 0) for m in order)],
        [r"$\sigma(B_T)$, тис. км: Монте-Карло", *(fmt(stats[m]["sig_t"] / 1e3, 1) for m in order)],
        [
            r"$\sigma(B_T)$, тис. км: лінійна теорія",
            *(fmt(stats[m]["sig_t_lin"] / 1e3, 1) for m in order),
        ],
        [r"$\sigma(B_R)$, тис. км: Монте-Карло", *(fmt(stats[m]["sig_r"] / 1e3, 1) for m in order)],
        [
            r"$\sigma(B_R)$, тис. км: лінійна теорія",
            *(fmt(stats[m]["sig_r_lin"] / 1e3, 1) for m in order),
        ],
        [r"потрапляння в сферу дії Марса, \%", *(pct(stats[m]["p_soi"]) for m in order)],
        [r"зіткнення з Марсом, \%", *(pct(stats[m]["p_impact"]) for m in order)],
        [
            rf"вихід на орбіту без корекції ($|\Delta r_\pi| \le {DRP_TOL:.0f}$ км), \%",
            *(pct(stats[m]["p_insert"]) for m in order),
        ],
        [
            rf"$\Delta v_{{TCM}}$ через {T_TCM_TABLE:.0f} діб: медіана, м/с",
            *(fmt(tcm_at[m][0] * 1e3, 2) if m in tcm_at else "---" for m in order),
        ],
        [
            rf"$\Delta v_{{TCM}}$ через {T_TCM_TABLE:.0f} діб: 95 \%, м/с",
            *(fmt(tcm_at[m][1] * 1e3, 2) if m in tcm_at else "---" for m in order),
        ],
    ]
    caption = (
        rf"Статистичне моделювання: $\sigma_v = {fmt(SIGMA_V * 1e3, 1)}$ м/с, "
        rf"$\sigma_\alpha = \sigma_\beta = {fmt(SIGMA_DIR / DEG, 1)}^\circ$"
    )
    return results.to_latex_table(
        rows,
        ["Величина", *order],
        caption=caption,
        label="tab:task4-monte-carlo",
        name="task4_monte_carlo",
        out_dir=out,
        align="lccc",
    )


def log_text(chk, coef, tol, stats, tcm_at, checks, scans, models, v2) -> str:
    s = chk["sens"]
    lines = [
        "Пункт 4. Чутливість до похибок початкової швидкості та напряму",
        "",
        f"Похибки імпульсу на опорній орбіті (1 sigma): dv = {num(SIGMA_V * 1e3, 1)} м/с, "
        f"dalpha = dbeta = {num(SIGMA_DIR / DEG, 2)} град; seed {SEED}",
        "",
        "V1, перевірка формул (геліоцентричні похибки, точний розв'язок задачі Кеплера):",
        f"  (7.2) dr_a / dv = {num(s.dra_dv * 1e-3, 0)} км на 1 м/с; "
        f"при 300 м/с точне / лінійне = {num(chk['dra'][-1] / chk['dra_lin'][-1], 4)}",
        f"  (7.2) d(dt) / dv = {num(s.dtof_dv * 1e-3 / 60, 1)} хв на 1 м/с; "
        f"при 300 м/с точне / лінійне = {num(chk['dtof'][-1] / chk['dtof_lin'][-1], 4)}",
        f"  (7.4) ds / dgamma = {num(s.ds_dgamma * DEG / 60 / 1e3, 1)} тис. км на 1'; "
        f"при 2 град точне / лінійне = {num(chk['ds'][-1] / chk['ds_lin'][-1], 5)}",
        "        радіальне зміщення при dgamma = 2 град: "
        f"{num(chk['dr_gamma'][-1] / 1e3, 1)} тис. км (другий порядок)",
        f"  (7.5) dz при dbeta = {num(chk['dbeta'] / DEG, 2)} град: макс. |точне - лінійне| = "
        f"{num(np.max(np.abs(chk['dz'] - chk['dz_lin'])), 2)} км",
        "  Висновок: для гоманівської дуги зсуви (7.2) по часу і (7.4) спрямовані вздовж",
        "  асимптоти прибуття, тобто змінюють лише момент зустрічі; промах у картинній",
        "  площині дає радіальне зміщення dr_a. Тому допуск V1 §7.5 (~2 м/с, з відставання",
        "  вздовж орбіти) занижений: за dr_a він "
        f"{num(s.r_soi / (s.dra_dv * s.dvinf_dvp) * 1e3, 2)} м/с.",
        "",
        "Коефіцієнти |dB/dx| (тис. км на 1 м/с або на 1 град):",
        "  похибка      V1 форм.      V1         V2         V3",
    ]
    for r in coef:
        lines.append(
            f"  {r['axis']:8s} {num(r['analytic'] / 1e3, 2):>10s} {num(r['V1'] / 1e3, 2):>10s} "
            f"{num(r['V2'] / 1e3, 2):>10s} {num(r['V3'] / 1e3, 2):>10s}"
        )
    lines += [
        f"  V2: db/dv = {num(v2['db_dv'] * 1e-3, 0)} км на 1 м/с, db/dalpha = "
        f"{num(v2['db_dalpha'] * DEG, 0)} км на 1 град, "
        f"dr_p/dv = {num(v2['drp_dv'] * 1e-3, 0)} км на 1 м/с",
        "Нелінійність за dv (|B| точне / лінійне на краях діапазону):",
        *(
            f"  {name}: dv = -{num(SCAN_RANGE[0] * 1e3, 0)} м/с: "
            f"{num(scans[name]['dv'][1][0] / (np.linalg.norm(m.jac[:, 0]) * SCAN_RANGE[0]), 3)}, "
            f"+{num(SCAN_RANGE[0] * 1e3, 0)} м/с: "
            f"{num(scans[name]['dv'][1][-1] / (np.linalg.norm(m.jac[:, 0]) * SCAN_RANGE[0]), 3)}"
            for name, m in models.items()
        ),
        "",
        "Допуски (кожна похибка окремо):",
        "  умова                         V1            V2            V3",
    ]
    for (kind, _, scale, _, _), label, unit in zip(
        TOLERANCE_ROWS,
        ("сфера дії", f"|dr_p| <= {DRP_TOL:.0f} км"),
        (("м/с", "град", "град"), ("мм/с", "''", "''")),
        strict=True,
    ):
        for k, name in enumerate(AXES):
            vals = [num(tol[m][f"{kind}_{name}"] * scale[k], 3) for m in ("V1", "V2", "V3")]
            lines.append(
                f"  {label + ', ' + name + ', ' + unit[k]:28s} "
                + " ".join(f"{v:>13s}" for v in vals)
            )
    lines += ["", "Монте-Карло:", "                        V1          V2          V3"]
    for key, label, scale, digits in (
        ("n", "N", 1, 0),
        ("sig_t", "sigma B_T MC, тис. км", 1e-3, 1),
        ("sig_t_lin", "sigma B_T лін., тис. км", 1e-3, 1),
        ("sig_r", "sigma B_R MC, тис. км", 1e-3, 1),
        ("sig_r_lin", "sigma B_R лін., тис. км", 1e-3, 1),
        ("p_soi", "P(сфера дії), %", 100, 1),
        ("p_impact", "P(зіткнення), %", 100, 1),
        ("p_insert", "P(орбіта без TCM), %", 100, 1),
    ):
        vals = [num(stats[m][key] * scale, digits) for m in ("V1", "V2", "V3")]
        lines.append(f"  {label:24s}" + "".join(f"{v:>12s}" for v in vals))
    lines += [
        "",
        f"Корекція (лінійна, мінімальна норма, B_T = B_R = 0) через {T_TCM_TABLE:.0f} діб:",
    ]
    for m, (q50, q95) in tcm_at.items():
        lines.append(f"  {m}: медіана {num(q50 * 1e3, 2)} м/с, 95 % {num(q95 * 1e3, 2)} м/с")
    lines.append("  Перевірка лінійної корекції методом Ньютона (1 sigma по кожній осі), м/с:")
    for m, rows in checks.items():
        for name, lin, newton in rows:
            lines.append(
                f"    {m} {name:7s}: лінійна {num(lin * 1e3, 3)}, Ньютон {num(newton * 1e3, 3)}"
            )
    lines += [
        "",
        "Номінальні траєкторії:",
        *(
            f"  {name}: старт {results.fmt_date(m.sol.t0)}, {num(m.sol.dt / DAY, 1)} діб, "
            f"v_inf прибуття {num(np.linalg.norm(m.sol.v_inf_arr), 3)} км/с, "
            f"b* = {num(m.b_star, 0)} км, "
            f"|dB| для |dr_p| <= {DRP_TOL:.0f} км: {num(m.db_tol, 1)} км"
            for name, m in models.items()
        ),
        f"  V2: b = {num(v2['b0'], 1)} км, r_p = {num(v2['r_p0'], 1)} км",
    ]
    return "\n".join(lines)


def main(quick: bool = False, out: Path | None = None, refresh: bool = False) -> dict[str, Path]:
    """Compute and write all outputs; return their paths."""
    plotting.setup_style()
    mode = "quick" if quick else "full"
    cache_dir = None if out is None else Path(out) / "cache"

    v1 = V1AnalyticModel()
    chk = analytic_check(v1)
    v3m = V3PatchedModel()
    models = {
        "V1": Patched("V1", v1.baseline(), v1.eph, v1.r_target),
        "V3": Patched("V3", v3m.baseline(), v3m.eph, v3m.r_target),
    }
    v2 = v2_results(V2PlanarModel(), mode, cache_dir, refresh)

    scans = {name: m.scans() for name, m in models.items()}
    tol = {name: m.tolerances(TOL_N[mode]) for name, m in models.items()}
    tol["V2"] = {
        f"{kind}_{name}": v2.get(f"{kind}_{name}", np.nan)
        for kind in ("soi", "ins")
        for name in AXES
    }
    mc = {name: m.monte_carlo(N_MC[mode], cache_dir, refresh) for name, m in models.items()}
    stats = {name: mc_stats_patched(m, mc[name]) for name, m in models.items()}
    stats["V2"] = mc_stats_v2(v2)

    m3 = models["V3"]
    tcm3 = m3.tcm(mc["V3"], tcm_days(m3.sol.dt / DAY, quick))
    tcm1 = models["V1"].tcm(mc["V1"], [T_TCM_TABLE])
    k10 = int(np.argmin(np.abs(tcm3["t_days"] - T_TCM_TABLE)))
    tcm_at = {
        "V1": tuple(np.percentile(tcm1["dv"][0], [50, 95])),
        "V3": tuple(np.percentile(tcm3["dv"][k10], [50, 95])),
    }
    checks = {name: m.tcm_check(T_TCM_TABLE) for name, m in models.items()}

    coef = coefficient_rows(chk["sens"], models, v2)
    text = log_text(chk, coef, tol, stats, tcm_at, checks, scans, models, v2)
    paths = {
        "analytic_check": plot_analytic_check(chk, out),
        "linearity": plot_linearity(scans, v2, out),
        "monte_carlo": plot_monte_carlo(m3, mc["V3"], v2, out),
        "tcm": plot_tcm(tcm3, out),
        "table": sensitivity_table(coef, tol, chk["sens"], out),
        "table_mc": monte_carlo_table(stats, tcm_at, out),
        "log": results.write_text("task4_sensitivity", text, out),
    }
    print(text)
    print()
    for path in paths.values():
        print(f"-> {path}")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="coarse grids for a fast check")
    parser.add_argument("--out", type=Path, help="write all outputs to this directory")
    parser.add_argument("--refresh", action="store_true", help="recompute cached results")
    args = parser.parse_args()
    main(quick=args.quick, out=args.out, refresh=args.refresh)
