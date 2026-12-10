# Top-k Lazy FCA: reproduction guide

This repository implements the benchmark described in `README.md` (the task statement, left
unchanged): lazy classification with interval pattern structures, where local candidate
classifiers are ranked by interestingness measures and only the top-k are kept for the
prediction and its explanation.

- Report: `REPORT.md`, PDF in `reports/report.pdf`
- Presentation (6 minutes): slide-by-slide brief in `PRESENTATION.md`, slide deck in `reports/presentation.pdf`
- Main notebook: `notebooks/03_topk_lazy_fca.ipynb`

The repository is standalone. It depends on no other project, only on the pinned Python
packages in `requirements.txt` and on three public UCI datasets, which are stored under
`data/raw/` with their checksums.

## 1. Set up

Python 3.12 or newer is required; the results in the report were produced with Python
3.14.11 on Linux (aarch64), and the test suite also passes on Python 3.12.16. Use a virtual
environment and install the pinned versions:

```bash
# with uv
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# or with the standard library
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` is a lock file compiled from `requirements.in` (the direct dependencies)
with `uv pip compile requirements.in --universal --python-version 3.12 -o requirements.txt`.

## 2. Reproduce everything

```bash
.venv/bin/python run_all.py
```

This runs, in order: the test suite, the data check, the twelve experiments, the three
notebooks, the two PDFs, and finally compares every regenerated table with the recorded
SHA-256 checksums in `results/MANIFEST.sha256`. The run ends with
`manifest check ok: ... files are byte-identical to the record` when the results are
reproduced exactly. It takes about 17 minutes on 8 cores with the default 2 worker
processes; set `LAZYFCA_JOBS=4` to use more (results do not depend on it).

This was checked with a clean-room run: a copy of the repository without any generated file
(no `results/` tables, no `data/processed/`, no figures, no PDFs), a fresh environment built
with the two `uv` commands above (Python 3.14.10), then `run_all.py`. All 126 recorded files
were byte-identical (`results/logs/cleanroom_run_all_try2.log`,
`results/logs/cleanroom_stage_manifest.log`). In such a run one test is skipped: it builds the
real slide deck, whose figures are written by later stages; the report stage builds the deck
in every run.

Useful variants:

```bash
.venv/bin/python run_all.py --list                      # show the stages
.venv/bin/python run_all.py --only tests                # one stage
.venv/bin/python run_all.py --only e03_lazy_grid e05_compactness
.venv/bin/python run_all.py --skip notebooks report     # everything else
```

The console output of each stage is written to `results/logs/run_all_<stage>.log`.

The datasets are already in `data/raw/` and are verified against pinned SHA-256 checksums on
every load. If a file is missing it is downloaded from the UCI Machine Learning Repository
(`src/data.py` holds the URLs, DOIs and checksums); no other network access is needed.

## 3. Stages and outputs

| Stage | Module or script | Main outputs |
| --- | --- | --- |
| tests | `pytest` | reference fixture of `README.md`, brute-force oracle, unit tests |
| data | `src.data` | `data/processed/<dataset>.csv` |
| e01_eda | `experiments.e01_eda` | `results/<dataset>/eda_*.csv`, `reports/figures/eda_*.png` |
| e02_baselines | `experiments.e02_baselines` | `results/<dataset>/baselines_*.csv`, `results/runtime/baselines_timing.csv` |
| e03_lazy_grid | `experiments.e03_lazy_grid` | `results/<dataset>/lazy_*.csv` (grid, validated choices, top-k against the vote of all candidates), `predictions_fixed_split.csv`, F1-versus-k figures |
| e04_runtime | `experiments.e04_runtime` | `results/runtime/backend_timing.csv`, `stage_breakdown.csv`, `pipelines.csv`, `scaling.csv` (timings), `results/<dataset>/backend_agreement.csv` |
| e05_compactness | `experiments.e05_compactness` | `results/<dataset>/compactness.csv`, `tradeoff.csv`, `results/runtime/tradeoff_timing.csv` |
| e06_explanations | `experiments.e06_explanations` | `results/banknote/explanations.md` and `explanations.json`, `results/transfusion/explanation_examples.md`, `results/wdbc/explanation_examples.md`, `results/fixture/explanation_query8.md`, `results/<dataset>/explanation_stats.csv`, `reports/figures/candidate_box_example.png` |
| e07_constraints | `experiments.e07_constraints` | `results/<dataset>/constraints_*.csv` |
| e08_stability | `experiments.e08_stability` | `results/<dataset>/stability_*.csv` |
| e09_abstention | `experiments.e09_abstention` | `results/<dataset>/abstention_*.csv` |
| e10_hypotheses | `experiments.e10_hypotheses` | `results/<dataset>/hypothesis_*.csv`, `results/fixture/candidates_vs_hypotheses.md` |
| e11_own_metric | `experiments.e11_own_metric` | `results/<dataset>/own_metric_*.csv`, `metric_rank_correlation.csv`, `failure_modes.csv` |
| e12_extensions | `experiments.e12_extensions` | `results/<dataset>/extensions_vs_initial.csv`, `extensions_vs_initial.md` |
| notebooks | `jupyter nbconvert --to notebook --execute --inplace`, once per notebook | the three executed notebooks |
| report | `tools/build_pdf.py`, `tools/build_slides.py` | `reports/report.pdf` (from `REPORT.md`), `reports/presentation.pdf` (slides from `PRESENTATION.md`) |
| manifest | `tools/manifest.py check` | reproducibility verdict |

Run one stage with `.venv/bin/python run_all.py --only <stage>`; the run prints the exact
command of every stage. The modules of the table can also be started directly with
`.venv/bin/python -m <module>` (for example `.venv/bin/python -m experiments.e03_lazy_grid`).
The three scripts under `tools/` are started with `.venv/bin/python <script>`; the two PDF
scripts need the arguments that `run_all.py` prints.

`<dataset>` is `banknote` (the required dataset), `transfusion` or `wdbc`.

What is deterministic: every table under `results/<dataset>/` and `results/fixture/`, and
`data/processed/`. They are byte-identical between runs and are covered by the manifest.
What is not: wall-clock timings (`results/runtime/`), console logs (`results/logs/`), PNG
figures and the executed notebooks (their bytes depend on the platform and on the time of
the run). The notebook `01_eda` calls the EDA experiment, so executing it writes the EDA
tables and figures again, with the same content.

## 4. Reproducibility settings

- Seed: `SEED = 42` in `src/config.py`; every random number is derived from it with
  `src.config.rng(...)` or passed as `random_state`.
- Split: `StratifiedShuffleSplit(n_splits=10, test_size=0.30, random_state=42)`; split 0 is
  the fixed split of the required run (960 training and 412 test objects for banknote).
- Model choices: 5 stratified inner folds of the training part
  (`StratifiedKFold(shuffle=True, random_state=42)`); the test part is never used to choose
  a metric, a strategy, k, a threshold or a hyper-parameter.
- Package versions: pinned in `requirements.txt`.

## 5. Use the classifier directly

```python
from src.data import load_dataset, fixed_split
from src.lazy_classifier import LazyTopKClassifier

data = load_dataset("banknote")
train, test = fixed_split(data.y)
clf = LazyTopKClassifier(metric="qw_precision", strategy="shared", k=5)
clf.fit(data.X[train], data.y[train], ids=data.ids[train], feature_names=data.feature_names)

print(clf.predict(data.X[test][:5]))          # predicted classes
explanation = clf.explain(data.X[test][0])     # retained candidates with intervals, tp, fp,
print(explanation["predicted"])               # supporters, opposers and scores
for candidate in explanation["candidates"]:
    print(candidate["rank"], candidate["label"], candidate["description"], candidate["tp"], candidate["fp"])
```

Metrics are listed in `src.ranking_metrics.METRIC_NAMES`, strategies in
`src.topk_selection.STRATEGIES`.

## 6. Repository layout

```text
README.md              task statement (unchanged)
README_EN.md           this file
REPORT.md              report; PDF in reports/report.pdf
PRESENTATION.md        slide-by-slide brief; PDF in reports/presentation.pdf
run_all.py             one-command reproduction
requirements.in/.txt   direct dependencies / pinned lock file
src/                   method: descriptions, pattern structure, candidate generation,
                       ranking metrics, top-k selection, classifier, explanations,
                       data loading, evaluation, baselines
experiments/           e01 ... e12, one script per experiment
notebooks/             01_eda, 02_baselines, 03_topk_lazy_fca (main notebook)
tests/                 unit tests, README reference fixture, brute-force oracle
tools/                 build_pdf.py (Markdown to PDF),
                       build_slides.py (slide deck from PRESENTATION.md), manifest.py (checksums)
data/raw, data/processed   datasets with source records and checksums
results/               tables per dataset, runtime measurements, logs, MANIFEST.sha256
reports/               report.pdf, presentation.pdf, figures/
```
