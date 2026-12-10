"""Run-wide constants. Every source of randomness in the project derives from SEED."""
from __future__ import annotations

import numpy as np

SEED = 42  # the fixed random_state of the required run; all other seeds derive from it
TEST_SIZE = 0.30  # stratified hold-out fraction
N_SPLITS = 10  # repeated stratified splits; split 0 is the required single split
INNER_FOLDS = 5  # folds of the validation protocol run inside each training set
K_VALUES = (1, 3, 5, 10)  # retained-candidate budgets required by the task
TWO_STAGE_M = 20  # per-class shortlist size of the two-stage strategy
POSITIVE_LABEL = 1  # label whose F1 is reported
ABSTAIN = -1  # value stored in prediction arrays when the classifier abstains


def rng(*keys: int) -> np.random.Generator:
    """Reproducible random stream identified by non-negative integer keys.

    ``rng(SEED, split, query, k)`` gives the same numbers on every run and does
    not depend on the order in which queries or configurations are evaluated.
    """
    return np.random.default_rng(np.random.SeedSequence([int(key) for key in keys]))
