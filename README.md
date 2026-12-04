# Earth → Mars transfer trajectory modelling

Coursework for the "Mathematical Modeling" course: modelling of an
Earth → Mars transfer trajectory with four models of increasing fidelity.

| Model | Description |
| --- | --- |
| V1 | analytic, circular coplanar orbits (Hohmann, planar Lambert) |
| V2 | planar numerical model (Sun + Earth + Mars ODE, shooting) |
| V3 | patched conics with real ephemerides (Standish, Lambert) |
| V4 | N-body numerical model with B-plane targeting |

Model descriptions are in [`models/`](models/), the implementation plan in
[`PLAN.md`](PLAN.md).

## Repository structure

```text
models/            mathematical model descriptions (V1–V5)
src/marsflight/    Python package: physics and numerical methods
scripts/           one script per coursework task; generate plots and tables
tests/             pytest test suite
viewer/            interactive 3D Solar System viewer (Three.js)
docs/              LaTeX report; docs/images/ holds generated plots
results/           generated text results and LaTeX tables
data/kernels/      JPL ephemeris kernels (downloaded, not in git)
```

## Setup

Requirements: Python ≥ 3.12, [uv](https://docs.astral.sh/uv/), `pdflatex` (for the report).

```bash
uv sync                                 # create .venv and install the package (editable)
git config core.hooksPath .githooks     # enable the pre-commit hook (once per clone)
```

## Usage

```bash
uv run pytest                    # all tests
uv run pytest -m "not slow"      # fast tests only (as in CI and the pre-commit hook)
uv run ruff check .              # lint
uv run ruff format .             # format
```

## Conventions

- Units inside the package: km, s, km/s, km³/s², rad.
- Time: seconds past J2000 (`t`), all dates are TDB (`marsflight.timeutil`).
- Inertial frame: heliocentric mean ecliptic of J2000.
- Rotation matrices are active: `r_to = M @ r_from` (`marsflight.frames`).
