#!/usr/bin/env python3
"""Reproduce every result of the repository with one command.

    .venv/bin/python run_all.py                 # everything, in order
    .venv/bin/python run_all.py --list          # show the stages
    .venv/bin/python run_all.py --only e03_lazy_grid e05_compactness
    .venv/bin/python run_all.py --skip tests notebooks

Stages run in the order below and the run stops at the first failure. The
console output of each stage is saved to ``results/logs/run_all_<stage>.log``.
The last stage compares the regenerated tables with the recorded checksums in
``results/MANIFEST.sha256`` (``--write-manifest`` records them instead).

Worker processes: set ``LAZYFCA_JOBS`` (default 2); results do not depend on it.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "results" / "logs"
PYTHON = sys.executable
NOTEBOOKS = ("01_eda", "02_baselines", "03_topk_lazy_fca")
REPORT_TITLE = "Top-k Lazy FCA: ranking local pattern-structure candidate classifiers"
SLIDES_TITLE = "Top-k Lazy FCA on banknote data"


def module(name: str) -> list[str]:
    return [PYTHON, "-m", name]


def notebook(name: str) -> list[str]:
    path = f"notebooks/{name}.ipynb"
    return [PYTHON, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", path]


# (stage name, what it produces, commands)
STAGES: list[tuple[str, str, list[list[str]]]] = [
    ("tests", "unit tests, reference fixture, brute-force oracle", [module("pytest")]),
    ("data", "download (first run), verify checksums, data/processed/*.csv", [module("src.data")]),
    ("e01_eda", "dataset overview tables and figures", [module("experiments.e01_eda")]),
    ("e02_baselines", "kNN, logistic regression, SVM, tree, forest, XGBoost", [module("experiments.e02_baselines")]),
    ("e03_lazy_grid", "metrics x strategies x k, validation, random top-k", [module("experiments.e03_lazy_grid")]),
    ("e04_runtime", "coverage backends and stage timings", [module("experiments.e04_runtime")]),
    ("e05_compactness", "F1 / runtime / explanation-size trade-off", [module("experiments.e05_compactness")]),
    ("e06_explanations", "worked predictions with retained candidates", [module("experiments.e06_explanations")]),
    ("e07_constraints", "description-size and support constraints", [module("experiments.e07_constraints")]),
    ("e08_stability", "stability of rankings and of retained candidates", [module("experiments.e08_stability")]),
    ("e09_abstention", "abstention thresholds and risk-coverage", [module("experiments.e09_abstention")]),
    ("e10_hypotheses", "candidates versus strict formal hypotheses", [module("experiments.e10_hypotheses")]),
    ("e11_own_metric", "ablation of the own ranking metric", [module("experiments.e11_own_metric")]),
    ("e12_extensions", "every extension against the initial version on the fixed split", [module("experiments.e12_extensions")]),
    ("notebooks", "execute the three notebooks in place", [notebook(name) for name in NOTEBOOKS]),
    (
        "report",
        "reports/report.pdf and reports/presentation.pdf",
        [
            [PYTHON, "tools/build_pdf.py", "REPORT.md", "reports/report.pdf", "--title", REPORT_TITLE],
            [PYTHON, "tools/build_slides.py", "PRESENTATION.md", "reports/presentation.pdf", "--title", SLIDES_TITLE],
        ],
    ),
]
STAGE_NAMES = [name for name, _, _ in STAGES] + ["manifest"]


def run_stage(name: str, commands: list[list[str]]) -> bool:
    """Run the commands of one stage, teeing their output into its log file."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"run_all_{name}.log"
    with log_path.open("w") as log:
        for command in commands:
            shown = " ".join(command).replace(PYTHON, "python")
            print(f"  $ {shown}", flush=True)
            log.write(f"$ {shown}\n")
            log.flush()
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
            )
            for line in process.stdout:
                log.write(line)
            if process.wait() != 0:
                print(f"  FAILED with exit code {process.returncode}; see {log_path.relative_to(ROOT)}", flush=True)
                return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="list the stages and exit")
    parser.add_argument("--only", nargs="+", choices=STAGE_NAMES, metavar="STAGE", help="run only these stages")
    parser.add_argument("--skip", nargs="+", choices=STAGE_NAMES, metavar="STAGE", default=[], help="skip these")
    parser.add_argument(
        "--write-manifest", action="store_true", help="record checksums in the last stage instead of checking them"
    )
    args = parser.parse_args()

    manifest = [PYTHON, "tools/manifest.py", "write" if args.write_manifest else "check"]
    what = "record" if args.write_manifest else "check"
    stages = STAGES + [("manifest", f"{what} checksums of the deterministic outputs", [manifest])]
    if args.list:
        for name, produces, _ in stages:
            print(f"{name:18s} {produces}")
        return 0
    selected = [stage for stage in stages if (not args.only or stage[0] in args.only) and stage[0] not in args.skip]

    started = time.perf_counter()
    for position, (name, produces, commands) in enumerate(selected, start=1):
        print(f"[{position}/{len(selected)}] {name}: {produces}", flush=True)
        stage_started = time.perf_counter()
        if not run_stage(name, commands):
            return 1
        print(f"  done in {time.perf_counter() - stage_started:.0f} s", flush=True)
    print(f"all {len(selected)} stages finished in {(time.perf_counter() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
