# Extensions against the initial version: wdbc, fixed split

Fixed split: split 0 of `src.data.repeated_splits` (stratified, `random_state = 42`, 398 training and 171 test objects). Every number below is a test score on this split unless a row says otherwise; data-dependent settings were chosen on the 5 inner folds of its training part.

**Initial version** (fixed in advance): interval meet, lazy candidate generation, ranking metrics `precision` and `qw_precision` (precision x locality), strategy `shared`, score-weighted vote, k in (1, 3, 5, 10), naive coverage backend, no description constraint, no abstention. Reference row for every comparison: `qw_precision/shared` at the same k; rows without a budget (pointers, abstention, unranked references; k = 0 in the tables) use k = 5.

| initial reference | F1 | accuracy | precision | recall | retained | generated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qw_precision/shared/k=1 | 0.9531 | 0.9649 | 0.9531 | 0.9531 | 1 | 398 |
| qw_precision/shared/k=3 | 0.9677 | 0.9766 | 1.0000 | 0.9375 | 3 | 398 |
| qw_precision/shared/k=5 | 0.9516 | 0.9649 | 0.9833 | 0.9219 | 5 | 398 |
| qw_precision/shared/k=10 | 0.9593 | 0.9708 | 1.0000 | 0.9219 | 10 | 398 |

ΔF1 = F1 of the extended version minus F1 of the initial reference. `retained` and `generated` are mean candidates per test query (accepted candidates for the two rules). Abstained objects count as errors in F1 and accuracy. `source` says whether the value was read from an existing table (and recomputed) or computed here. Full precision: `results/wdbc/extensions_vs_initial.csv`.

## Good tier

### per-class pools

- What: top-k of every class (up to 2k candidates); budget k split evenly between classes
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/wdbc/lazy_grid_splits.csv`

|   k | extended version                  |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:----------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/per_class/k=1        |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       2.00 |      398.00 |         |
|   3 | qw_precision/per_class/k=3        |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       6.00 |      398.00 |         |
|   5 | qw_precision/per_class/k=5        |       0.9516 | 0.9593 | +0.0077 |     0.9708 |      1.0000 |   0.9219 |      10.00 |      398.00 |         |
|  10 | qw_precision/per_class/k=10       |       0.9593 | 0.9421 | -0.0172 |     0.9591 |      1.0000 |   0.8906 |      20.00 |      398.00 |         |
|   1 | qw_precision/per_class_split/k=1  |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       1.00 |      398.00 |         |
|   3 | qw_precision/per_class_split/k=3  |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       3.00 |      398.00 |         |
|   5 | qw_precision/per_class_split/k=5  |       0.9516 | 0.9516 | +0.0000 |     0.9649 |      0.9833 |   0.9219 |       5.00 |      398.00 |         |
|  10 | qw_precision/per_class_split/k=10 |       0.9593 | 0.9593 | +0.0000 |     0.9708 |      1.0000 |   0.9219 |      10.00 |      398.00 |         |

### random top-k pruning

- What: k candidates drawn at random, mean of 20 draws
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/wdbc/lazy_grid_splits.csv`

|   k | extended version         |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                    |
|----:|:-------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-------------------------|
|   1 | qw_precision/random/k=1  |       0.9531 | 0.3508 | -0.6023 |     0.5278 |      0.3608 |   0.3430 |       1.00 |      398.00 | F1 std over draws 0.0526 |
|   3 | qw_precision/random/k=3  |       0.9677 | 0.3232 | -0.6445 |     0.5380 |      0.3571 |   0.2984 |       3.00 |      398.00 | F1 std over draws 0.0616 |
|   5 | qw_precision/random/k=5  |       0.9516 | 0.3003 | -0.6514 |     0.5529 |      0.3627 |   0.2578 |       5.00 |      398.00 | F1 std over draws 0.0537 |
|  10 | qw_precision/random/k=10 |       0.9593 | 0.3271 | -0.6322 |     0.6330 |      0.5251 |   0.2398 |      10.00 |      398.00 | F1 std over draws 0.0619 |

### more than five ranking metrics

- What: ranking metric of the initial version; additional ranking metric
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/wdbc/lazy_grid_splits.csv`

|   k | extended version              |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | precision/shared/k=1          |       0.9531 | 0.3571 | -0.5960 |     0.5789 |      0.4167 |   0.3125 |       1.00 |      398.00 |         |
|   3 | precision/shared/k=3          |       0.9677 | 0.6446 | -0.3231 |     0.7485 |      0.6842 |   0.6094 |       3.00 |      398.00 |         |
|   5 | precision/shared/k=5          |       0.9516 | 0.7438 | -0.2078 |     0.8187 |      0.7895 |   0.7031 |       5.00 |      398.00 |         |
|  10 | precision/shared/k=10         |       0.9593 | 0.8640 | -0.0953 |     0.9006 |      0.8852 |   0.8438 |      10.00 |      398.00 |         |
|   1 | support/shared/k=1            |       0.9531 | 0.2353 | -0.7178 |     0.1637 |      0.1789 |   0.3438 |       1.00 |      398.00 |         |
|   3 | support/shared/k=3            |       0.9677 | 0.4038 | -0.5640 |     0.2573 |      0.2886 |   0.6719 |       3.00 |      398.00 |         |
|   5 | support/shared/k=5            |       0.9516 | 0.4455 | -0.5062 |     0.2865 |      0.3141 |   0.7656 |       5.00 |      398.00 |         |
|  10 | support/shared/k=10           |       0.9593 | 0.5066 | -0.4528 |     0.3392 |      0.3515 |   0.9062 |      10.00 |      398.00 |         |
|   1 | lift/shared/k=1               |       0.9531 | 0.5447 | -0.4084 |     0.3743 |      0.3743 |   1.0000 |       1.00 |      398.00 |         |
|   3 | lift/shared/k=3               |       0.9677 | 0.5447 | -0.4231 |     0.3743 |      0.3743 |   1.0000 |       3.00 |      398.00 |         |
|   5 | lift/shared/k=5               |       0.9516 | 0.5447 | -0.4069 |     0.3743 |      0.3743 |   1.0000 |       5.00 |      398.00 |         |
|  10 | lift/shared/k=10              |       0.9593 | 0.5447 | -0.4147 |     0.3743 |      0.3743 |   1.0000 |      10.00 |      398.00 |         |
|   1 | locality/shared/k=1           |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       1.00 |      398.00 |         |
|   3 | locality/shared/k=3           |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       3.00 |      398.00 |         |
|   5 | locality/shared/k=5           |       0.9516 | 0.9516 | +0.0000 |     0.9649 |      0.9833 |   0.9219 |       5.00 |      398.00 |         |
|  10 | locality/shared/k=10          |       0.9593 | 0.9593 | +0.0000 |     0.9708 |      1.0000 |   0.9219 |      10.00 |      398.00 |         |
|   1 | qw_precision/shared/k=1       |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       1.00 |      398.00 |         |
|   3 | qw_precision/shared/k=3       |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       3.00 |      398.00 |         |
|   5 | qw_precision/shared/k=5       |       0.9516 | 0.9516 | +0.0000 |     0.9649 |      0.9833 |   0.9219 |       5.00 |      398.00 |         |
|  10 | qw_precision/shared/k=10      |       0.9593 | 0.9593 | +0.0000 |     0.9708 |      1.0000 |   0.9219 |      10.00 |      398.00 |         |
|   1 | qwp_log_support/shared/k=1    |       0.9531 | 0.3717 | -0.5814 |     0.5848 |      0.4286 |   0.3281 |       1.00 |      398.00 |         |
|   3 | qwp_log_support/shared/k=3    |       0.9677 | 0.6341 | -0.3336 |     0.7368 |      0.6610 |   0.6094 |       3.00 |      398.00 |         |
|   5 | qwp_log_support/shared/k=5    |       0.9516 | 0.6935 | -0.2581 |     0.7778 |      0.7167 |   0.6719 |       5.00 |      398.00 |         |
|  10 | qwp_log_support/shared/k=10   |       0.9593 | 0.8548 | -0.1045 |     0.8947 |      0.8833 |   0.8281 |      10.00 |      398.00 |         |
|   1 | laplace/shared/k=1            |       0.9531 | 0.3478 | -0.6053 |     0.5614 |      0.3922 |   0.3125 |       1.00 |      398.00 |         |
|   3 | laplace/shared/k=3            |       0.9677 | 0.6341 | -0.3336 |     0.7368 |      0.6610 |   0.6094 |       3.00 |      398.00 |         |
|   5 | laplace/shared/k=5            |       0.9516 | 0.6935 | -0.2581 |     0.7778 |      0.7167 |   0.6719 |       5.00 |      398.00 |         |
|  10 | laplace/shared/k=10           |       0.9593 | 0.8480 | -0.1113 |     0.8889 |      0.8689 |   0.8281 |      10.00 |      398.00 |         |
|   1 | wilson/shared/k=1             |       0.9531 | 0.3478 | -0.6053 |     0.5614 |      0.3922 |   0.3125 |       1.00 |      398.00 |         |
|   3 | wilson/shared/k=3             |       0.9677 | 0.6016 | -0.3661 |     0.7135 |      0.6271 |   0.5781 |       3.00 |      398.00 |         |
|   5 | wilson/shared/k=5             |       0.9516 | 0.6080 | -0.3436 |     0.7135 |      0.6230 |   0.5938 |       5.00 |      398.00 |         |
|  10 | wilson/shared/k=10            |       0.9593 | 0.7717 | -0.1877 |     0.8304 |      0.7778 |   0.7656 |      10.00 |      398.00 |         |
|   1 | wracc/shared/k=1              |       0.9531 | 0.2447 | -0.7084 |     0.1696 |      0.1855 |   0.3594 |       1.00 |      398.00 |         |
|   3 | wracc/shared/k=3              |       0.9677 | 0.4038 | -0.5640 |     0.2573 |      0.2886 |   0.6719 |       3.00 |      398.00 |         |
|   5 | wracc/shared/k=5              |       0.9516 | 0.4525 | -0.4991 |     0.2924 |      0.3185 |   0.7812 |       5.00 |      398.00 |         |
|  10 | wracc/shared/k=10             |       0.9593 | 0.5130 | -0.4463 |     0.3450 |      0.3554 |   0.9219 |      10.00 |      398.00 |         |
|   1 | proximity/shared/k=1          |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       1.00 |      398.00 |         |
|   3 | proximity/shared/k=3          |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       3.00 |      398.00 |         |
|   5 | proximity/shared/k=5          |       0.9516 | 0.9516 | +0.0000 |     0.9649 |      0.9833 |   0.9219 |       5.00 |      398.00 |         |
|  10 | proximity/shared/k=10         |       0.9593 | 0.9593 | +0.0000 |     0.9708 |      1.0000 |   0.9219 |      10.00 |      398.00 |         |
|   1 | certainty/shared/k=1          |       0.9531 | 0.3478 | -0.6053 |     0.5614 |      0.3922 |   0.3125 |       1.00 |      398.00 |         |
|   3 | certainty/shared/k=3          |       0.9677 | 0.6179 | -0.3499 |     0.7251 |      0.6441 |   0.5938 |       3.00 |      398.00 |         |
|   5 | certainty/shared/k=5          |       0.9516 | 0.6129 | -0.3387 |     0.7193 |      0.6333 |   0.5938 |       5.00 |      398.00 |         |
|  10 | certainty/shared/k=10         |       0.9593 | 0.7874 | -0.1719 |     0.8421 |      0.7937 |   0.7812 |      10.00 |      398.00 |         |
|   1 | graded_hypothesis/shared/k=1  |       0.9531 | 0.3478 | -0.6053 |     0.5614 |      0.3922 |   0.3125 |       1.00 |      398.00 |         |
|   3 | graded_hypothesis/shared/k=3  |       0.9677 | 0.6341 | -0.3336 |     0.7368 |      0.6610 |   0.6094 |       3.00 |      398.00 |         |
|   5 | graded_hypothesis/shared/k=5  |       0.9516 | 0.6822 | -0.2694 |     0.7602 |      0.6769 |   0.6875 |       5.00 |      398.00 |         |
|  10 | graded_hypothesis/shared/k=10 |       0.9593 | 0.8372 | -0.1221 |     0.8772 |      0.8308 |   0.8438 |      10.00 |      398.00 |         |

### repetition over splits

- What: same configuration, mean over 10 splits
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv splits 0-9
- Evidence: `results/wdbc/lazy_grid_splits.csv`

|   k | extended version                            |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                     |
|----:|:--------------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------------------------|
|   1 | qw_precision/shared/k=1, mean of 10 splits  |       0.9531 | 0.9343 | -0.0188 |     0.9503 |      0.9290 |   0.9406 |       1.00 |      398.00 | F1 std over splits 0.0181 |
|   3 | qw_precision/shared/k=3, mean of 10 splits  |       0.9677 | 0.9579 | -0.0099 |     0.9690 |      0.9761 |   0.9406 |       3.00 |      398.00 | F1 std over splits 0.0148 |
|   5 | qw_precision/shared/k=5, mean of 10 splits  |       0.9516 | 0.9554 | +0.0038 |     0.9673 |      0.9743 |   0.9375 |       5.00 |      398.00 | F1 std over splits 0.0156 |
|  10 | qw_precision/shared/k=10, mean of 10 splits |       0.9593 | 0.9521 | -0.0072 |     0.9649 |      0.9727 |   0.9328 |      10.00 |      398.00 | F1 std over splits 0.0181 |

### F1 versus k figures

- What: test F1 against k per metric and per strategy
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `reports/figures/lazy_wdbc_f1_vs_k_metrics.png; reports/figures/lazy_wdbc_f1_vs_k_strategies.png`

### worked explanations

- What: retained candidates of selected test objects explained
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/wdbc/explanation_examples.md`

### compactness comparison

- What: explanation size against decision tree, kNN, random forest
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/wdbc/compactness.csv; results/wdbc/tradeoff.csv; reports/figures/tradeoff_wdbc.png`

## Excellent tier

### other datasets

- What: same code on banknote, transfusion
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/banknote/extensions_vs_initial.md; results/transfusion/extensions_vs_initial.md`

### faster coverage

- What: bitset coverage index; labels identical to naive and numpy
- Setting chosen: none: fixed in advance
- Source: computed: naive, numpy, bitset on split 0, labels asserted identical
- Evidence: `results/wdbc/backend_agreement.csv; results/runtime/backend_timing.csv`
- Timing: milliseconds per query of each coverage backend on wdbc are in `results/runtime/backend_timing.csv` (wall clock; they change from run to run, so they are not quoted in this file).

|   k | extended version                         |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:-----------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/shared/k=1, bitset backend  |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       1.00 |      398.00 |         |
|   3 | qw_precision/shared/k=3, bitset backend  |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       3.00 |      398.00 |         |
|   5 | qw_precision/shared/k=5, bitset backend  |       0.9516 | 0.9516 | +0.0000 |     0.9649 |      0.9833 |   0.9219 |       5.00 |      398.00 |         |
|  10 | qw_precision/shared/k=10, bitset backend |       0.9593 | 0.9593 | +0.0000 |     0.9708 |      1.0000 |   0.9219 |      10.00 |      398.00 |         |

### description-size constraint

- What: width: maximum relative box width; support: minimum number of supporters; length: number of features (top by ANOVA F on the fit part)
- Setting chosen: chosen on the 5 inner folds of the training part of split 0 (pooled F1); test part not used; ties to the least restrictive value
- Source: computed; choice and test F1 equal to constraints_validated.csv split 0
- Evidence: `results/wdbc/constraints_validated.csv`

|   k | extended version                       |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra               |
|----:|:---------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------------------|
|   1 | qw_precision/shared/k=1, width = none  |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       1.00 |      398.00 | chosen width = none |
|   3 | qw_precision/shared/k=3, width = none  |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       3.00 |      398.00 | chosen width = none |
|   5 | qw_precision/shared/k=5, width = none  |       0.9516 | 0.9516 | +0.0000 |     0.9649 |      0.9833 |   0.9219 |       5.00 |      398.00 | chosen width = none |
|  10 | qw_precision/shared/k=10, width = none |       0.9593 | 0.9593 | +0.0000 |     0.9708 |      1.0000 |   0.9219 |      10.00 |      398.00 | chosen width = none |
|   1 | qw_precision/shared/k=1, support = 1   |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       1.00 |      398.00 | chosen support = 1  |
|   3 | qw_precision/shared/k=3, support = 1   |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       3.00 |      398.00 | chosen support = 1  |
|   5 | qw_precision/shared/k=5, support = 1   |       0.9516 | 0.9516 | +0.0000 |     0.9649 |      0.9833 |   0.9219 |       5.00 |      398.00 | chosen support = 1  |
|  10 | qw_precision/shared/k=10, support = 1  |       0.9593 | 0.9593 | +0.0000 |     0.9708 |      1.0000 |   0.9219 |      10.00 |      398.00 | chosen support = 1  |
|   1 | qw_precision/shared/k=1, length = 30   |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       1.00 |      398.00 | chosen length = 30  |
|   3 | qw_precision/shared/k=3, length = 30   |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       3.00 |      398.00 | chosen length = 30  |
|   5 | qw_precision/shared/k=5, length = 20   |       0.9516 | 0.9593 | +0.0077 |     0.9708 |      1.0000 |   0.9219 |       5.00 |      398.00 | chosen length = 20  |
|  10 | qw_precision/shared/k=10, length = 20  |       0.9593 | 0.9421 | -0.0172 |     0.9591 |      1.0000 |   0.8906 |      10.00 |      398.00 | chosen length = 20  |

### own metric

- What: graded_hypothesis = certainty(m = 2) x proximity, m fixed; certainty(m) x proximity, m validated
- Setting chosen: none: fixed in advance; chosen on the 5 inner folds of the training part of split 0 (pooled F1); test part not used; ties to m = 2, then the smaller m
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9); computed; chosen m equal to own_metric_m.csv split 0; m = 2 equal to graded_hypothesis of lazy_grid_splits.csv
- Evidence: `results/wdbc/lazy_grid_splits.csv`; `results/wdbc/own_metric_m.csv`

|   k | extended version                     |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra        |
|----:|:-------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-------------|
|   1 | graded_hypothesis/shared/k=1         |       0.9531 | 0.3478 | -0.6053 |     0.5614 |      0.3922 |   0.3125 |       1.00 |      398.00 | chosen m = 2 |
|   3 | graded_hypothesis/shared/k=3         |       0.9677 | 0.6341 | -0.3336 |     0.7368 |      0.6610 |   0.6094 |       3.00 |      398.00 | chosen m = 2 |
|   5 | graded_hypothesis/shared/k=5         |       0.9516 | 0.6822 | -0.2694 |     0.7602 |      0.6769 |   0.6875 |       5.00 |      398.00 | chosen m = 2 |
|  10 | graded_hypothesis/shared/k=10        |       0.9593 | 0.8372 | -0.1221 |     0.8772 |      0.8308 |   0.8438 |      10.00 |      398.00 | chosen m = 2 |
|   1 | graded_hypothesis(m = 0)/shared/k=1  |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       1.00 |      398.00 | chosen m = 0 |
|   3 | graded_hypothesis(m = 0)/shared/k=3  |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       3.00 |      398.00 | chosen m = 0 |
|   5 | graded_hypothesis(m = 0)/shared/k=5  |       0.9516 | 0.9516 | +0.0000 |     0.9649 |      0.9833 |   0.9219 |       5.00 |      398.00 | chosen m = 0 |
|  10 | graded_hypothesis(m = 0)/shared/k=10 |       0.9593 | 0.9593 | +0.0000 |     0.9708 |      1.0000 |   0.9219 |      10.00 |      398.00 | chosen m = 0 |

### abstention

- What: abstain when the vote margin is below the threshold
- Setting chosen: chosen on the 5 inner folds of the training part of split 0 (pooled F1); test part not used; best answered F1 at inner coverage >= 0.9, ties to the smaller
- Source: computed; threshold equal to abstention_validated.csv split 0 (thresholds column)
- Evidence: `results/wdbc/abstention_validated.csv`

|   k | extended version                       |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                                                                                               |
|----:|:---------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:----------------------------------------------------------------------------------------------------|
|   5 | qw_precision/shared/k=5, margin >= 0.6 |       0.9516 | 0.9244 | -0.0272 |     0.9123 |      1.0000 |   0.8594 |       5.00 |      398.00 | abstention rate 0.0760; F1 answered 0.9821, accuracy answered 0.9873; chosen margin threshold = 0.6 |

### two-stage selection

- What: 20 most local per class, then top-k by the metric
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/wdbc/lazy_grid_splits.csv`

|   k | extended version            |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:----------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/two_stage/k=1  |       0.9531 | 0.9531 | +0.0000 |     0.9649 |      0.9531 |   0.9531 |       1.00 |      398.00 |         |
|   3 | qw_precision/two_stage/k=3  |       0.9677 | 0.9677 | +0.0000 |     0.9766 |      1.0000 |   0.9375 |       3.00 |      398.00 |         |
|   5 | qw_precision/two_stage/k=5  |       0.9516 | 0.9516 | +0.0000 |     0.9649 |      0.9833 |   0.9219 |       5.00 |      398.00 |         |
|  10 | qw_precision/two_stage/k=10 |       0.9593 | 0.9593 | +0.0000 |     0.9708 |      1.0000 |   0.9219 |      10.00 |      398.00 |         |

### class-normalised ranking

- What: scores standardised inside each class
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/wdbc/lazy_grid_splits.csv`

|   k | extended version                   |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:-----------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/class_normalized/k=1  |       0.9531 | 0.1102 | -0.8429 |     0.3392 |      0.1111 |   0.1094 |       1.00 |      398.00 |         |
|   3 | qw_precision/class_normalized/k=3  |       0.9677 | 0.0952 | -0.8725 |     0.3333 |      0.0968 |   0.0938 |       3.00 |      398.00 |         |
|   5 | qw_precision/class_normalized/k=5  |       0.9516 | 0.0976 | -0.8541 |     0.3509 |      0.1017 |   0.0938 |       5.00 |      398.00 |         |
|  10 | qw_precision/class_normalized/k=10 |       0.9593 | 0.1322 | -0.8271 |     0.3860 |      0.1404 |   0.1250 |      10.00 |      398.00 |         |

### unranked reference

- What: no pruning: every candidate votes (mean score per class); classical lazy rule: a class wins only if it alone has accepted candidates; accepted-share vote: larger share of accepted candidates wins
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/wdbc/lazy_grid_splits.csv`

|   k | extended version   |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                  |
|----:|:-------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-----------------------|
|   0 | qw_precision/all   |       0.9516 | 0.8870 | -0.0647 |     0.9240 |      1.0000 |   0.7969 |     398.00 |      398.00 | abstention rate 0.0000 |
|   0 | classical_rule     |       0.9516 | 0.0230 | -0.9286 |     0.0409 |      0.0435 |   0.0156 |       1.13 |      398.00 | abstention rate 0.5906 |
|   0 | accepted_share     |       0.9516 | 0.0217 | -0.9299 |     0.0409 |      0.0357 |   0.0156 |       1.13 |      398.00 | abstention rate 0.5556 |

### ranking stability

- What: agreement of rankings and top-k sets across splits
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/wdbc/stability_summary.csv; results/wdbc/stability_topk.csv`
