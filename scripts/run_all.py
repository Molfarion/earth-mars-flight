"""Run the whole pipeline: every task script and the 3-D viewer export.

Each script is imported from this folder and its main() is called with the
same options. A failing script does not stop the others; the exit code is 1
if any failed. Script output goes to results/*.txt as usual; on the console
only a summary is printed (all output with --verbose).

Usage:
    uv run python scripts/run_all.py [--quick] [--out DIR] [--refresh] [--only task1,task4] [-v]
"""

import argparse
import contextlib
import importlib.util
import inspect
import io
import sys
import time
import traceback
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

# in the order of the task; export_viewer last (it reuses the cached grids)
SCRIPTS = (
    "task1_phase_window",
    "task2_baseline",
    "task3_launch_date",
    "task4_sensitivity",
    "task5_scenarios",
    "task6_time_vs_cost",
    "export_viewer",
)


def load(name: str):
    """Import scripts/<name>.py as a module (scripts are not a package)."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select(only: str | None) -> list[str]:
    """Scripts to run: all, or those whose name starts with one of the comma-separated keys."""
    if not only:
        return list(SCRIPTS)
    keys = [k.strip() for k in only.split(",") if k.strip()]
    chosen = [s for s in SCRIPTS if any(s.startswith(k) for k in keys)]
    unknown = [k for k in keys if not any(s.startswith(k) for s in SCRIPTS)]
    if unknown:
        raise SystemExit(f"unknown script(s): {', '.join(unknown)}; known: {', '.join(SCRIPTS)}")
    return chosen


def run_one(name: str, quick: bool, out: Path | None, refresh: bool, verbose: bool) -> dict:
    """Run one script's main(); return name, status, time, output paths and the error."""
    start = time.perf_counter()
    buffer = io.StringIO()
    try:
        main = load(name).main
        kwargs = {"quick": quick, "out": out, "refresh": refresh}
        accepted = inspect.signature(main).parameters
        kwargs = {k: v for k, v in kwargs.items() if k in accepted}
        with contextlib.ExitStack() as stack:
            if not verbose:
                stack.enter_context(contextlib.redirect_stdout(buffer))
            paths = main(**kwargs)
        return {"name": name, "ok": True, "time": time.perf_counter() - start, "paths": paths}
    except Exception:  # keep going with the other scripts
        return {
            "name": name,
            "ok": False,
            "time": time.perf_counter() - start,
            "paths": {},
            "error": traceback.format_exc(),
            "output": buffer.getvalue(),
        }


def summary(runs: list[dict]) -> str:
    lines = ["", "Підсумок:"]
    for r in runs:
        status = "OK" if r["ok"] else "ПОМИЛКА"
        lines.append(f"  {r['name']:22s} {status:8s} {r['time']:7.1f} с, файлів: {len(r['paths'])}")
    total = sum(r["time"] for r in runs)
    failed = [r["name"] for r in runs if not r["ok"]]
    lines.append(
        f"  разом {total:.1f} с; "
        + (f"з помилками: {', '.join(failed)}" if failed else "усе гаразд")
    )
    return "\n".join(lines)


def main(
    quick: bool = False,
    out: Path | None = None,
    refresh: bool = False,
    only: str | None = None,
    verbose: bool = False,
) -> list[dict]:
    """Run the selected scripts; return their results (see run_one)."""
    runs = []
    for name in select(only):
        print(f"== {name} ...", flush=True)
        r = run_one(name, quick, out, refresh, verbose)
        runs.append(r)
        if r["ok"]:
            for path in r["paths"].values():
                print(f"   -> {path}")
        else:
            if r.get("output"):
                print(r["output"])
            print(r["error"], file=sys.stderr)
    print(summary(runs))
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="coarse grids for a fast check")
    parser.add_argument("--out", type=Path, help="write all outputs to this directory")
    parser.add_argument("--refresh", action="store_true", help="recompute cached results")
    parser.add_argument("--only", help="comma-separated prefixes, e.g. task1,task4")
    parser.add_argument("-v", "--verbose", action="store_true", help="show each script's output")
    args = parser.parse_args()
    results = main(args.quick, args.out, args.refresh, args.only, args.verbose)
    sys.exit(0 if all(r["ok"] for r in results) else 1)
