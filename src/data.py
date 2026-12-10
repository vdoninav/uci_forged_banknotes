"""Datasets: download with checksum verification, parsing, and reproducible splits.

Raw files live in ``data/raw/<name>/`` and are part of the repository, so the
experiments run offline. If a raw file is missing it is downloaded from the UCI
Machine Learning Repository and its SHA-256 is checked against the value pinned
here. ``data/processed/<name>.csv`` is the parsed table with a header and an
``id`` column (0-based row number in the raw file).

Run ``python -m src.data`` to fetch and parse every dataset.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .config import INNER_FOLDS, N_SPLITS, POSITIVE_LABEL, SEED, TEST_SIZE

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
LICENSE = "CC BY 4.0 (UCI Machine Learning Repository)"

_WDBC_PARTS = (
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
)  # fmt: skip


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    uci_id: int
    doi: str
    url: str
    member: str  # data file inside the archive
    archive_sha256: str
    member_sha256: str
    raw_columns: tuple[str, ...]
    has_header: bool
    features: tuple[str, ...]
    target: str
    class_names: dict  # label -> meaning
    positive_label: int = POSITIVE_LABEL
    note: str = ""


SPECS: dict[str, DatasetSpec] = {
    "banknote": DatasetSpec(
        name="banknote",
        title="Banknote Authentication",
        uci_id=267,
        doi="10.24432/C55P57",
        url="https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip",
        member="data_banknote_authentication.txt",
        archive_sha256="1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227",
        member_sha256="d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9",
        raw_columns=("variance", "skewness", "curtosis", "entropy", "class"),
        has_header=False,
        features=("variance", "skewness", "curtosis", "entropy"),
        target="class",
        class_names={0: "class 0", 1: "class 1"},
        note=(
            "UCI documents the target only as 'class (integer)'. It does not state which "
            "value denotes forged notes, so the classes are reported by their integer."
        ),
    ),
    "transfusion": DatasetSpec(
        name="transfusion",
        title="Blood Transfusion Service Center",
        uci_id=176,
        doi="10.24432/C5GS39",
        url="https://archive.ics.uci.edu/static/public/176/blood+transfusion+service+center.zip",
        member="transfusion.data",
        archive_sha256="95c39e2e05972bdc8a9c6fe521184cc8284578885d5b3e0c553d3f7dd9543221",
        member_sha256="96c8e1091b9c037bcaf25a19b24b49d07771cd88689ffd273e056e9e8845ffe7",
        raw_columns=("recency", "frequency", "monetary", "time", "donated"),
        has_header=True,
        features=("recency", "frequency", "time"),
        target="donated",
        class_names={0: "did not donate in March 2007", 1: "donated in March 2007"},
        note=(
            "'monetary' equals 250 * 'frequency' in every row (checked on load), so it is "
            "dropped: it would repeat the same interval constraint in every description."
        ),
    ),
    "wdbc": DatasetSpec(
        name="wdbc",
        title="Breast Cancer Wisconsin (Diagnostic)",
        uci_id=17,
        doi="10.24432/C5DW2B",
        url="https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip",
        member="wdbc.data",
        archive_sha256="bc154869ef13f753f9e2b5a17e248cfe1ba4b6721db7c4da9f4880e40b05d3af",
        member_sha256="d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a",
        raw_columns=("patient_id", "diagnosis")
        + tuple(f"{part}{block}" for block in (1, 2, 3) for part in _WDBC_PARTS),
        has_header=False,
        features=tuple(f"{part}{block}" for block in (1, 2, 3) for part in _WDBC_PARTS),
        target="diagnosis",
        class_names={0: "benign (B)", 1: "malignant (M)"},
        note="Feature blocks 1, 2, 3 are the mean, standard error and worst value of each measurement.",
    ),
}

DATASET_NAMES = tuple(SPECS)


@dataclass(frozen=True)
class Dataset:
    """A loaded dataset: numerical features, binary integer labels, row identifiers."""

    name: str
    title: str
    X: np.ndarray  # (n, d) float64
    y: np.ndarray  # (n,) int64 in {0, 1}
    ids: np.ndarray  # (n,) 0-based row number in the raw file
    feature_names: tuple[str, ...]
    target_name: str
    positive_label: int
    class_names: dict
    source: dict = field(default_factory=dict)

    def frame(self) -> pd.DataFrame:
        """Features and target as one table indexed by ``id``."""
        table = pd.DataFrame(self.X, columns=list(self.feature_names), index=pd.Index(self.ids, name="id"))
        table[self.target_name] = self.y
        return table


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fetch(spec: DatasetSpec) -> Path:
    """Return the raw data file, downloading and verifying it if it is not on disk."""
    path = RAW_DIR / spec.name / spec.member
    if not path.exists():
        request = urllib.request.Request(spec.url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=60) as response:
            archive = response.read()
        if _sha256(archive) != spec.archive_sha256:
            raise RuntimeError(f"{spec.name}: downloaded archive does not match the pinned SHA-256")
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            path.write_bytes(bundle.read(spec.member))
        (path.parent / "SOURCE.json").write_text(
            json.dumps(
                {
                    "dataset": spec.title,
                    "uci_id": spec.uci_id,
                    "doi": f"https://doi.org/{spec.doi}",
                    "url": spec.url,
                    "license": LICENSE,
                    "file": spec.member,
                    "archive_sha256": spec.archive_sha256,
                    "file_sha256": spec.member_sha256,
                    "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
                indent=2,
            )
            + "\n"
        )
    if _sha256(path.read_bytes()) != spec.member_sha256:
        raise RuntimeError(f"{spec.name}: {path} does not match the pinned SHA-256")
    return path


def _parse(spec: DatasetSpec, path: Path) -> pd.DataFrame:
    """Parse the raw file into a table with ``id``, the features and an integer target."""
    table = pd.read_csv(
        path,
        header=0 if spec.has_header else None,
        names=list(spec.raw_columns),
        skipinitialspace=True,
    )
    if spec.name == "transfusion":
        if not (table["monetary"] == 250 * table["frequency"]).all():
            raise RuntimeError("transfusion: 'monetary' is not 250 * 'frequency' in every row")
    if spec.name == "wdbc":
        table[spec.target] = table[spec.target].map({"B": 0, "M": 1})
    out = table[list(spec.features)].astype(np.float64)
    out[spec.target] = table[spec.target].astype(np.int64)
    out.insert(0, "id", np.arange(len(out)))
    if out.isna().any().any():
        raise RuntimeError(f"{spec.name}: missing values found; interval descriptions need complete rows")
    if set(out[spec.target].unique()) != {0, 1}:
        raise RuntimeError(f"{spec.name}: the target is not binary 0/1")
    return out


def _write_processed(table: pd.DataFrame, path: Path) -> None:
    """Store the parsed table, leaving an identical existing file untouched.

    Loading is therefore free of side effects once the file exists, and
    parallel workers never see a half-written file (the write is atomic).
    """
    content = table.to_csv(index=False, lineterminator="\n").encode()
    if path.exists() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def load_dataset(name: str = "banknote") -> Dataset:
    """Load a dataset by name (see ``DATASET_NAMES``), fetching it on first use."""
    if name not in SPECS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASET_NAMES}")
    spec = SPECS[name]
    table = _parse(spec, _fetch(spec))
    _write_processed(table, PROCESSED_DIR / f"{name}.csv")
    return Dataset(
        name=name,
        title=spec.title,
        X=table[list(spec.features)].to_numpy(dtype=np.float64),
        y=table[spec.target].to_numpy(dtype=np.int64),
        ids=table["id"].to_numpy(dtype=np.int64),
        feature_names=spec.features,
        target_name=spec.target,
        positive_label=spec.positive_label,
        class_names=dict(spec.class_names),
        source={
            "uci_id": spec.uci_id,
            "doi": f"https://doi.org/{spec.doi}",
            "url": spec.url,
            "license": LICENSE,
            "file": f"data/raw/{name}/{spec.member}",
            "file_sha256": spec.member_sha256,
            "note": spec.note,
        },
    )


def repeated_splits(
    y: np.ndarray, *, n_splits: int = N_SPLITS, test_size: float = TEST_SIZE, seed: int = SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified train/test index pairs. Indices are sorted, so row order is canonical.

    The first pair does not depend on ``n_splits``; it is the single fixed split
    of the required run (see ``fixed_split``).
    """
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    placeholder = np.zeros(len(y))
    return [(np.sort(train), np.sort(test)) for train, test in splitter.split(placeholder, y)]


def fixed_split(y: np.ndarray, *, test_size: float = TEST_SIZE, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """The single stratified split with the fixed ``random_state`` (split 0 of ``repeated_splits``)."""
    return repeated_splits(y, n_splits=1, test_size=test_size, seed=seed)[0]


def inner_folds(
    y_train: np.ndarray, *, n_folds: int = INNER_FOLDS, seed: int = SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds inside a training set, as positions into that training set.

    Used to choose metric, strategy and k without looking at the test set.
    """
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    placeholder = np.zeros(len(y_train))
    return [(np.sort(fit), np.sort(val)) for fit, val in splitter.split(placeholder, y_train)]


if __name__ == "__main__":
    for dataset_name in DATASET_NAMES:
        ds = load_dataset(dataset_name)
        positives = int((ds.y == ds.positive_label).sum())
        print(
            f"{ds.name}: {ds.X.shape[0]} rows, {ds.X.shape[1]} features, "
            f"{positives} positives ({positives / len(ds.y):.1%}) -> data/processed/{ds.name}.csv"
        )
