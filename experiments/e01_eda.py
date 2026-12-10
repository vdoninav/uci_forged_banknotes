"""Exploratory data analysis of the three datasets (README "Basic solution").

Writes ``results/<dataset>/eda_{overview,feature_stats,correlations,split}.csv`` and the figures
``reports/figures/eda_<dataset>_hist.png`` (all datasets), ``eda_banknote_pairs.png`` and
``eda_banknote_box.png``. Run with ``python -m experiments.e01_eda``. The tables are deterministic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import dataset_dir, plt, save_figure, save_table
from src.config import POSITIVE_LABEL, SEED, TEST_SIZE
from src.data import DATASET_NAMES, RAW_DIR, SPECS, Dataset, fixed_split, load_dataset
from src.pattern_structure import IntervalPatternStructure

# Okabe-Ito blue and orange: distinguishable under the common colour-vision deficiencies.
CLASS_COLORS = {0: "#0072B2", 1: "#E69F00"}
INK = "#333333"


def class_label(ds: Dataset, label: int) -> str:
    """Legend text of one class: the integer and its number of rows."""
    return f"class {label} (n={int((ds.y == label).sum())})"


def raw_table(name: str) -> pd.DataFrame:
    """The raw file exactly as parsed by pandas, before any conversion (to read dtypes and missing values)."""
    spec = SPECS[name]
    path = RAW_DIR / name / spec.member
    return pd.read_csv(path, header=0 if spec.has_header else None, names=list(spec.raw_columns), skipinitialspace=True)


def overview(ds: Dataset) -> pd.DataFrame:
    """One row of dataset facts: size, raw dtypes, missing values, duplicates, class balance, source."""
    raw = raw_table(ds.name)
    frame = ds.frame()
    features = list(ds.feature_names)
    n = len(ds.y)
    positives = int((ds.y == ds.positive_label).sum())
    conflicting = frame.groupby(features)[ds.target_name].nunique()
    conflicting = conflicting[conflicting > 1]
    row = {
        "dataset": ds.name,
        "title": ds.title,
        "rows": n,
        "features": len(features),
        "feature_dtype_raw": ";".join(sorted({str(raw[c].dtype) for c in features})),
        "missing_values_raw": int(raw.isna().sum().sum()),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_descriptions_conflicting_labels": len(conflicting),
        "class_0_count": n - positives,
        "class_1_count": positives,
        "class_0_share": (n - positives) / n,
        "class_1_share": positives / n,
        "positive_label": ds.positive_label,
        "source_url": ds.source["url"],
        "doi": ds.source["doi"],
        "sha256": ds.source["file_sha256"],
    }
    return pd.DataFrame([row])


def feature_stats(ds: Dataset) -> pd.DataFrame:
    """Per feature and group (all rows, class 0, class 1): min, quartiles, max, mean, std, distinct values."""
    frame = ds.frame()
    groups = {"all": frame, "class 0": frame[frame[ds.target_name] == 0], "class 1": frame[frame[ds.target_name] == 1]}
    rows = []
    for feature in ds.feature_names:
        for group, part in groups.items():
            values = part[feature]
            q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
            rows.append({
                "feature": feature, "group": group, "n": len(values), "min": values.min(), "q1": q1,
                "median": median, "q3": q3, "max": values.max(), "mean": values.mean(), "std": values.std(),
                "distinct_values": values.nunique(),
            })  # fmt: skip
    return pd.DataFrame(rows)


def correlations(ds: Dataset) -> pd.DataFrame:
    """Pearson correlation of every feature pair (and of each feature with the label), overall and per class."""
    frame = ds.frame()
    features = list(ds.feature_names)
    rows = []
    for group, part in {"all": frame, "class 0": frame[frame[ds.target_name] == 0],
                        "class 1": frame[frame[ds.target_name] == 1]}.items():  # fmt: skip
        matrix = part[features].corr()
        for i, a in enumerate(features):
            for b in features[i + 1:]:
                rows.append({"group": group, "a": a, "b": b, "pearson": matrix.loc[a, b]})
    for feature in features:
        rows.append({"group": "all", "a": feature, "b": ds.target_name,
                     "pearson": frame[feature].corr(frame[ds.target_name])})  # fmt: skip
    return pd.DataFrame(rows)


def split_table(ds: Dataset) -> pd.DataFrame:
    """Size and class shares of the train and test part of the fixed split."""
    train, test = fixed_split(ds.y)
    rows = []
    for part, idx in (("train", train), ("test", test)):
        positives = int((ds.y[idx] == ds.positive_label).sum())
        rows.append({"seed": SEED, "test_size": TEST_SIZE, "part": part, "rows": len(idx),
                     "class_0_count": len(idx) - positives, "class_1_count": positives,
                     "class_0_share": 1 - positives / len(idx), "class_1_share": positives / len(idx)})  # fmt: skip
    return pd.DataFrame(rows)


def interval_example(ds: Dataset, first: int = 0, second: int = 1) -> str:
    """Text showing delta(x) of one row as singleton intervals and its meet with another row."""
    pattern_structure = IntervalPatternStructure()
    names = ds.feature_names
    d1, d2 = (pattern_structure.delta(ds.X[ds.ids == i][0]) for i in (first, second))
    meet = pattern_structure.meet(d1, d2)
    lines = [f"{ds.name}: interval representation, rows with id {first} and {second}"]
    for i, d in ((first, d1), (second, d2)):
        lines.append(f"  delta(id {i}) = {d.format(names)}   [label {int(ds.y[ds.ids == i][0])}]")
    lines.append(f"  delta(id {first}) meet delta(id {second}) = {meet.format(names)}")
    lines.append(f"  box widths = {tuple(round(w, 6) for w in meet.widths)}")
    return "\n".join(lines)


def _grid(count: int, columns: int, cell: tuple[float, float]):
    rows = -(-count // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(cell[0] * columns, cell[1] * rows), squeeze=False)
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    return fig, axes.flat


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7, colors=INK)


def histograms(ds: Dataset):
    """Per-feature histograms with shared bins, one translucent histogram per class."""
    columns = len(ds.feature_names) if len(ds.feature_names) <= 4 else 6
    fig, axes = _grid(len(ds.feature_names), columns, (2.6, 2.0) if columns <= 4 else (2.2, 1.8))
    frame = ds.frame()
    for ax, feature in zip(axes, ds.feature_names):
        bins = np.histogram_bin_edges(frame[feature], bins=30)
        for label in (0, 1):
            ax.hist(frame.loc[frame[ds.target_name] == label, feature], bins=bins, alpha=0.65,
                    color=CLASS_COLORS[label], label=class_label(ds, label))  # fmt: skip
        ax.set_xlabel(feature, fontsize=8, color=INK)
        _style(ax)
    axes_list = list(fig.axes)
    axes_list[0].set_ylabel("rows", fontsize=8, color=INK)
    handles, labels = axes_list[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{ds.title}: feature histograms by class", y=1.08, fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def pairs_figure(ds: Dataset):
    """Scatter matrix of the features coloured by class; histograms on the diagonal."""
    names = ds.feature_names
    d = len(names)
    fig, axes = plt.subplots(d, d, figsize=(2.4 * d, 2.4 * d))
    frame = ds.frame()
    for i, row_name in enumerate(names):
        for j, col_name in enumerate(names):
            ax = axes[i][j]
            for label in (0, 1):
                part = frame[frame[ds.target_name] == label]
                if i == j:
                    ax.hist(part[col_name], bins=30, alpha=0.65, color=CLASS_COLORS[label])
                else:
                    ax.scatter(part[col_name], part[row_name], s=6, alpha=0.5, color=CLASS_COLORS[label],
                               linewidths=0, label=class_label(ds, label))  # fmt: skip
            _style(ax)
            if i == d - 1:
                ax.set_xlabel(col_name, fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(row_name if i else f"{row_name} / rows", fontsize=9, color=INK)
    handles, labels = axes[0][1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10, markerscale=2.5,
               bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    fig.suptitle(f"{ds.title}: scatter matrix by class", y=1.03, fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def box_figure(ds: Dataset):
    """Box plots of each feature by class (one panel per feature, since the scales differ)."""
    fig, axes = _grid(len(ds.feature_names), 4, (2.4, 3.0))
    frame = ds.frame()
    for ax, feature in zip(axes, ds.feature_names):
        data = [frame.loc[frame[ds.target_name] == label, feature] for label in (0, 1)]
        boxes = ax.boxplot(data, tick_labels=["class 0", "class 1"], patch_artist=True, widths=0.55,
                           flierprops={"marker": "o", "markersize": 3, "alpha": 0.5, "markeredgecolor": INK},
                           medianprops={"color": INK}, whiskerprops={"color": INK}, capprops={"color": INK})  # fmt: skip
        for patch, label in zip(boxes["boxes"], (0, 1)):
            patch.set_facecolor(CLASS_COLORS[label])
            patch.set_alpha(0.75)
        ax.set_title(feature, fontsize=9, color=INK)
        _style(ax)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(f"{ds.title}: distribution of each feature by class (box = quartiles, whiskers = 1.5 IQR)",
                 y=1.03, fontsize=10, color=INK)  # fmt: skip
    fig.tight_layout()
    return fig


def run_dataset(name: str) -> Dataset:
    """Write the four tables and the histogram figure of one dataset."""
    ds = load_dataset(name)
    out = dataset_dir(name)
    save_table(overview(ds), out / "eda_overview.csv")
    save_table(feature_stats(ds), out / "eda_feature_stats.csv")
    save_table(correlations(ds), out / "eda_correlations.csv")
    save_table(split_table(ds), out / "eda_split.csv")
    save_figure(histograms(ds), f"eda_{name}_hist")
    return ds


def main() -> None:
    assert POSITIVE_LABEL == 1
    for name in DATASET_NAMES:
        ds = run_dataset(name)
        ov = overview(ds).iloc[0]
        print(f"{name}: {ov.rows} rows, {ov.features} features, missing {ov.missing_values_raw}, "
              f"duplicates {ov.exact_duplicate_rows}, conflicting {ov.duplicate_descriptions_conflicting_labels}, "
              f"class 0/1 = {ov.class_0_count}/{ov.class_1_count}")  # fmt: skip
        if name == "banknote":
            save_figure(pairs_figure(ds), "eda_banknote_pairs")
            save_figure(box_figure(ds), "eda_banknote_box")
            print(interval_example(ds))


if __name__ == "__main__":
    main()
