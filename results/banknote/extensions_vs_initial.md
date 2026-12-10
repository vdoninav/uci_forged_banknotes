# Extensions against the initial version: banknote, fixed split

Fixed split: split 0 of `src.data.repeated_splits` (stratified, `random_state = 42`, 960 training and 412 test objects). Every number below is a test score on this split unless a row says otherwise; data-dependent settings were chosen on the 5 inner folds of its training part.

**Initial version** (fixed in advance): interval meet, lazy candidate generation, ranking metrics `precision` and `qw_precision` (precision x locality), strategy `shared`, score-weighted vote, k in (1, 3, 5, 10), naive coverage backend, no description constraint, no abstention. Reference row for every comparison: `qw_precision/shared` at the same k; rows without a budget (pointers, abstention, unranked references; k = 0 in the tables) use k = 5.

| initial reference | F1 | accuracy | precision | recall | retained | generated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qw_precision/shared/k=1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1 | 949 |
| qw_precision/shared/k=3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 3 | 949 |
| qw_precision/shared/k=5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5 | 949 |
| qw_precision/shared/k=10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10 | 949 |

ΔF1 = F1 of the extended version minus F1 of the initial reference. `retained` and `generated` are mean candidates per test query (accepted candidates for the two rules). Abstained objects count as errors in F1 and accuracy. `source` says whether the value was read from an existing table (and recomputed) or computed here. Full precision: `results/banknote/extensions_vs_initial.csv`.

## Good tier

### per-class pools

- What: top-k of every class (up to 2k candidates); budget k split evenly between classes
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/banknote/lazy_grid_splits.csv`

|   k | extended version                  |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:----------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/per_class/k=1        |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       2.00 |      949.00 |         |
|   3 | qw_precision/per_class/k=3        |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       6.00 |      949.00 |         |
|   5 | qw_precision/per_class/k=5        |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |      10.00 |      949.00 |         |
|  10 | qw_precision/per_class/k=10       |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |      20.00 |      949.00 |         |
|   1 | qw_precision/per_class_split/k=1  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       1.00 |      949.00 |         |
|   3 | qw_precision/per_class_split/k=3  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       3.00 |      949.00 |         |
|   5 | qw_precision/per_class_split/k=5  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       5.00 |      949.00 |         |
|  10 | qw_precision/per_class_split/k=10 |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |      10.00 |      949.00 |         |

### random top-k pruning

- What: k candidates drawn at random, mean of 20 draws
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/banknote/lazy_grid_splits.csv`

|   k | extended version         |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                    |
|----:|:-------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-------------------------|
|   1 | qw_precision/random/k=1  |       1.0000 | 0.4496 | -0.5504 |     0.5033 |      0.4424 |   0.4577 |       1.00 |      949.00 | F1 std over draws 0.0331 |
|   3 | qw_precision/random/k=3  |       1.0000 | 0.5801 | -0.4199 |     0.6453 |      0.6122 |   0.5519 |       3.00 |      949.00 | F1 std over draws 0.0308 |
|   5 | qw_precision/random/k=5  |       1.0000 | 0.6254 | -0.3746 |     0.6887 |      0.6726 |   0.5858 |       5.00 |      949.00 | F1 std over draws 0.0287 |
|  10 | qw_precision/random/k=10 |       1.0000 | 0.7081 | -0.2919 |     0.7624 |      0.7789 |   0.6497 |      10.00 |      949.00 | F1 std over draws 0.0298 |

### more than five ranking metrics

- What: ranking metric of the initial version; additional ranking metric
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/banknote/lazy_grid_splits.csv`

|   k | extended version              |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | precision/shared/k=1          |       1.0000 | 0.9692 | -0.0308 |     0.9733 |      0.9943 |   0.9454 |       1.00 |      949.00 |         |
|   3 | precision/shared/k=3          |       1.0000 | 0.9861 | -0.0139 |     0.9879 |      1.0000 |   0.9727 |       3.00 |      949.00 |         |
|   5 | precision/shared/k=5          |       1.0000 | 0.9861 | -0.0139 |     0.9879 |      1.0000 |   0.9727 |       5.00 |      949.00 |         |
|  10 | precision/shared/k=10         |       1.0000 | 0.9833 | -0.0167 |     0.9854 |      1.0000 |   0.9672 |      10.00 |      949.00 |         |
|   1 | support/shared/k=1            |       1.0000 | 0.3081 | -0.6919 |     0.3786 |      0.3048 |   0.3115 |       1.00 |      949.00 |         |
|   3 | support/shared/k=3            |       1.0000 | 0.3043 | -0.6957 |     0.3786 |      0.3027 |   0.3060 |       3.00 |      949.00 |         |
|   5 | support/shared/k=5            |       1.0000 | 0.2904 | -0.7096 |     0.3714 |      0.2912 |   0.2896 |       5.00 |      949.00 |         |
|  10 | support/shared/k=10           |       1.0000 | 0.3152 | -0.6848 |     0.3883 |      0.3135 |   0.3169 |      10.00 |      949.00 |         |
|   1 | lift/shared/k=1               |       1.0000 | 0.6151 | -0.3849 |     0.4442 |      0.4442 |   1.0000 |       1.00 |      949.00 |         |
|   3 | lift/shared/k=3               |       1.0000 | 0.6151 | -0.3849 |     0.4442 |      0.4442 |   1.0000 |       3.00 |      949.00 |         |
|   5 | lift/shared/k=5               |       1.0000 | 0.6151 | -0.3849 |     0.4442 |      0.4442 |   1.0000 |       5.00 |      949.00 |         |
|  10 | lift/shared/k=10              |       1.0000 | 0.6162 | -0.3838 |     0.4466 |      0.4453 |   1.0000 |      10.00 |      949.00 |         |
|   1 | locality/shared/k=1           |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       1.00 |      949.00 |         |
|   3 | locality/shared/k=3           |       1.0000 | 0.9973 | -0.0027 |     0.9976 |      0.9946 |   1.0000 |       3.00 |      949.00 |         |
|   5 | locality/shared/k=5           |       1.0000 | 0.9973 | -0.0027 |     0.9976 |      0.9946 |   1.0000 |       5.00 |      949.00 |         |
|  10 | locality/shared/k=10          |       1.0000 | 0.9892 | -0.0108 |     0.9903 |      0.9786 |   1.0000 |      10.00 |      949.00 |         |
|   1 | qw_precision/shared/k=1       |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       1.00 |      949.00 |         |
|   3 | qw_precision/shared/k=3       |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       3.00 |      949.00 |         |
|   5 | qw_precision/shared/k=5       |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       5.00 |      949.00 |         |
|  10 | qw_precision/shared/k=10      |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |      10.00 |      949.00 |         |
|   1 | qwp_log_support/shared/k=1    |       1.0000 | 0.9890 | -0.0110 |     0.9903 |      0.9945 |   0.9836 |       1.00 |      949.00 |         |
|   3 | qwp_log_support/shared/k=3    |       1.0000 | 0.9890 | -0.0110 |     0.9903 |      0.9945 |   0.9836 |       3.00 |      949.00 |         |
|   5 | qwp_log_support/shared/k=5    |       1.0000 | 0.9918 | -0.0082 |     0.9927 |      0.9945 |   0.9891 |       5.00 |      949.00 |         |
|  10 | qwp_log_support/shared/k=10   |       1.0000 | 0.9973 | -0.0027 |     0.9976 |      0.9946 |   1.0000 |      10.00 |      949.00 |         |
|   1 | laplace/shared/k=1            |       1.0000 | 0.9692 | -0.0308 |     0.9733 |      0.9943 |   0.9454 |       1.00 |      949.00 |         |
|   3 | laplace/shared/k=3            |       1.0000 | 0.9861 | -0.0139 |     0.9879 |      1.0000 |   0.9727 |       3.00 |      949.00 |         |
|   5 | laplace/shared/k=5            |       1.0000 | 0.9861 | -0.0139 |     0.9879 |      1.0000 |   0.9727 |       5.00 |      949.00 |         |
|  10 | laplace/shared/k=10           |       1.0000 | 0.9833 | -0.0167 |     0.9854 |      1.0000 |   0.9672 |      10.00 |      949.00 |         |
|   1 | wilson/shared/k=1             |       1.0000 | 0.9692 | -0.0308 |     0.9733 |      0.9943 |   0.9454 |       1.00 |      949.00 |         |
|   3 | wilson/shared/k=3             |       1.0000 | 0.9861 | -0.0139 |     0.9879 |      1.0000 |   0.9727 |       3.00 |      949.00 |         |
|   5 | wilson/shared/k=5             |       1.0000 | 0.9861 | -0.0139 |     0.9879 |      1.0000 |   0.9727 |       5.00 |      949.00 |         |
|  10 | wilson/shared/k=10            |       1.0000 | 0.9833 | -0.0167 |     0.9854 |      1.0000 |   0.9672 |      10.00 |      949.00 |         |
|   1 | wracc/shared/k=1              |       1.0000 | 0.8688 | -0.1312 |     0.8908 |      0.9313 |   0.8142 |       1.00 |      949.00 |         |
|   3 | wracc/shared/k=3              |       1.0000 | 0.8721 | -0.1279 |     0.8932 |      0.9317 |   0.8197 |       3.00 |      949.00 |         |
|   5 | wracc/shared/k=5              |       1.0000 | 0.8728 | -0.1272 |     0.8932 |      0.9264 |   0.8251 |       5.00 |      949.00 |         |
|  10 | wracc/shared/k=10             |       1.0000 | 0.8721 | -0.1279 |     0.8932 |      0.9317 |   0.8197 |      10.00 |      949.00 |         |
|   1 | proximity/shared/k=1          |       1.0000 | 0.9805 | -0.0195 |     0.9830 |      1.0000 |   0.9617 |       1.00 |      949.00 |         |
|   3 | proximity/shared/k=3          |       1.0000 | 0.9805 | -0.0195 |     0.9830 |      1.0000 |   0.9617 |       3.00 |      949.00 |         |
|   5 | proximity/shared/k=5          |       1.0000 | 0.9805 | -0.0195 |     0.9830 |      1.0000 |   0.9617 |       5.00 |      949.00 |         |
|  10 | proximity/shared/k=10         |       1.0000 | 0.9861 | -0.0139 |     0.9879 |      1.0000 |   0.9727 |      10.00 |      949.00 |         |
|   1 | certainty/shared/k=1          |       1.0000 | 0.9692 | -0.0308 |     0.9733 |      0.9943 |   0.9454 |       1.00 |      949.00 |         |
|   3 | certainty/shared/k=3          |       1.0000 | 0.9861 | -0.0139 |     0.9879 |      1.0000 |   0.9727 |       3.00 |      949.00 |         |
|   5 | certainty/shared/k=5          |       1.0000 | 0.9861 | -0.0139 |     0.9879 |      1.0000 |   0.9727 |       5.00 |      949.00 |         |
|  10 | certainty/shared/k=10         |       1.0000 | 0.9833 | -0.0167 |     0.9854 |      1.0000 |   0.9672 |      10.00 |      949.00 |         |
|   1 | graded_hypothesis/shared/k=1  |       1.0000 | 0.9890 | -0.0110 |     0.9903 |      1.0000 |   0.9781 |       1.00 |      949.00 |         |
|   3 | graded_hypothesis/shared/k=3  |       1.0000 | 0.9890 | -0.0110 |     0.9903 |      1.0000 |   0.9781 |       3.00 |      949.00 |         |
|   5 | graded_hypothesis/shared/k=5  |       1.0000 | 0.9890 | -0.0110 |     0.9903 |      1.0000 |   0.9781 |       5.00 |      949.00 |         |
|  10 | graded_hypothesis/shared/k=10 |       1.0000 | 0.9890 | -0.0110 |     0.9903 |      1.0000 |   0.9781 |      10.00 |      949.00 |         |

### repetition over splits

- What: same configuration, mean over 10 splits
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv splits 0-9
- Evidence: `results/banknote/lazy_grid_splits.csv`

|   k | extended version                            |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                     |
|----:|:--------------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------------------------|
|   1 | qw_precision/shared/k=1, mean of 10 splits  |       1.0000 | 0.9986 | -0.0014 |     0.9988 |      0.9973 |   1.0000 |       1.00 |      946.60 | F1 std over splits 0.0023 |
|   3 | qw_precision/shared/k=3, mean of 10 splits  |       1.0000 | 0.9986 | -0.0014 |     0.9988 |      0.9973 |   1.0000 |       3.00 |      946.60 | F1 std over splits 0.0023 |
|   5 | qw_precision/shared/k=5, mean of 10 splits  |       1.0000 | 0.9986 | -0.0014 |     0.9988 |      0.9973 |   1.0000 |       5.00 |      946.60 | F1 std over splits 0.0023 |
|  10 | qw_precision/shared/k=10, mean of 10 splits |       1.0000 | 0.9976 | -0.0024 |     0.9978 |      0.9951 |   1.0000 |      10.00 |      946.60 | F1 std over splits 0.0030 |

### F1 versus k figures

- What: test F1 against k per metric and per strategy
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `reports/figures/lazy_banknote_f1_vs_k_metrics.png; reports/figures/lazy_banknote_f1_vs_k_strategies.png`

### worked explanations

- What: retained candidates of selected test objects explained
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/banknote/explanations.md`

### compactness comparison

- What: explanation size against decision tree, kNN, random forest
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/banknote/compactness.csv; results/banknote/tradeoff.csv; reports/figures/tradeoff_banknote.png`

## Excellent tier

### other datasets

- What: same code on transfusion, wdbc
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/transfusion/extensions_vs_initial.md; results/wdbc/extensions_vs_initial.md`

### faster coverage

- What: bitset coverage index; labels identical to naive and numpy
- Setting chosen: none: fixed in advance
- Source: computed: naive, numpy, bitset on split 0, labels asserted identical
- Evidence: `results/banknote/backend_agreement.csv; results/runtime/backend_timing.csv`
- Timing: milliseconds per query of each coverage backend on banknote are in `results/runtime/backend_timing.csv` (wall clock; they change from run to run, so they are not quoted in this file).

|   k | extended version                         |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:-----------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/shared/k=1, bitset backend  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       1.00 |      949.00 |         |
|   3 | qw_precision/shared/k=3, bitset backend  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       3.00 |      949.00 |         |
|   5 | qw_precision/shared/k=5, bitset backend  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       5.00 |      949.00 |         |
|  10 | qw_precision/shared/k=10, bitset backend |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |      10.00 |      949.00 |         |

### description-size constraint

- What: width: maximum relative box width; support: minimum number of supporters; length: number of features (top by ANOVA F on the fit part)
- Setting chosen: chosen on the 5 inner folds of the training part of split 0 (pooled F1); test part not used; ties to the least restrictive value
- Source: computed; choice and test F1 equal to constraints_validated.csv split 0
- Evidence: `results/banknote/constraints_validated.csv`

|   k | extended version                      |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra              |
|----:|:--------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-------------------|
|   1 | qw_precision/shared/k=1, width = 0.1  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       1.00 |       28.72 | chosen width = 0.1 |
|   3 | qw_precision/shared/k=3, width = 0.1  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       2.98 |       28.72 | chosen width = 0.1 |
|   5 | qw_precision/shared/k=5, width = 0.1  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       4.93 |       28.72 | chosen width = 0.1 |
|  10 | qw_precision/shared/k=10, width = 0.1 |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       9.50 |       28.72 | chosen width = 0.1 |
|   1 | qw_precision/shared/k=1, support = 1  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       1.00 |      949.00 | chosen support = 1 |
|   3 | qw_precision/shared/k=3, support = 1  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       3.00 |      949.00 | chosen support = 1 |
|   5 | qw_precision/shared/k=5, support = 1  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       5.00 |      949.00 | chosen support = 1 |
|  10 | qw_precision/shared/k=10, support = 1 |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |      10.00 |      949.00 | chosen support = 1 |
|   1 | qw_precision/shared/k=1, length = 3   |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       1.00 |      949.00 | chosen length = 3  |
|   3 | qw_precision/shared/k=3, length = 4   |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       3.00 |      949.00 | chosen length = 4  |
|   5 | qw_precision/shared/k=5, length = 3   |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       5.00 |      949.00 | chosen length = 3  |
|  10 | qw_precision/shared/k=10, length = 4  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |      10.00 |      949.00 | chosen length = 4  |

### own metric

- What: graded_hypothesis = certainty(m = 2) x proximity, m fixed; certainty(m) x proximity, m validated
- Setting chosen: none: fixed in advance; chosen on the 5 inner folds of the training part of split 0 (pooled F1); test part not used; ties to m = 2, then the smaller m
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9); computed; chosen m equal to own_metric_m.csv split 0; m = 2 equal to graded_hypothesis of lazy_grid_splits.csv
- Evidence: `results/banknote/lazy_grid_splits.csv`; `results/banknote/own_metric_m.csv`

|   k | extended version                     |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra        |
|----:|:-------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-------------|
|   1 | graded_hypothesis/shared/k=1         |       1.0000 | 0.9890 | -0.0110 |     0.9903 |      1.0000 |   0.9781 |       1.00 |      949.00 | chosen m = 2 |
|   3 | graded_hypothesis/shared/k=3         |       1.0000 | 0.9890 | -0.0110 |     0.9903 |      1.0000 |   0.9781 |       3.00 |      949.00 | chosen m = 2 |
|   5 | graded_hypothesis/shared/k=5         |       1.0000 | 0.9890 | -0.0110 |     0.9903 |      1.0000 |   0.9781 |       5.00 |      949.00 | chosen m = 2 |
|  10 | graded_hypothesis/shared/k=10        |       1.0000 | 0.9890 | -0.0110 |     0.9903 |      1.0000 |   0.9781 |      10.00 |      949.00 | chosen m = 2 |
|   1 | graded_hypothesis(m = 0)/shared/k=1  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       1.00 |      949.00 | chosen m = 0 |
|   3 | graded_hypothesis(m = 0)/shared/k=3  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       3.00 |      949.00 | chosen m = 0 |
|   5 | graded_hypothesis(m = 0)/shared/k=5  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       5.00 |      949.00 | chosen m = 0 |
|  10 | graded_hypothesis(m = 0)/shared/k=10 |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |      10.00 |      949.00 | chosen m = 0 |

### abstention

- What: abstain when the vote margin is below the threshold
- Setting chosen: chosen on the 5 inner folds of the training part of split 0 (pooled F1); test part not used; best answered F1 at inner coverage >= 0.9, ties to the smaller
- Source: computed; threshold equal to abstention_validated.csv split 0 (thresholds column)
- Evidence: `results/banknote/abstention_validated.csv`

|   k | extended version                        |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                                                                                                |
|----:|:----------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-----------------------------------------------------------------------------------------------------|
|   5 | qw_precision/shared/k=5, margin >= 0.65 |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       5.00 |      949.00 | abstention rate 0.0000; F1 answered 1.0000, accuracy answered 1.0000; chosen margin threshold = 0.65 |

### two-stage selection

- What: 20 most local per class, then top-k by the metric
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/banknote/lazy_grid_splits.csv`

|   k | extended version            |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:----------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/two_stage/k=1  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       1.00 |      949.00 |         |
|   3 | qw_precision/two_stage/k=3  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       3.00 |      949.00 |         |
|   5 | qw_precision/two_stage/k=5  |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |       5.00 |      949.00 |         |
|  10 | qw_precision/two_stage/k=10 |       1.0000 | 1.0000 | +0.0000 |     1.0000 |      1.0000 |   1.0000 |      10.00 |      949.00 |         |

### class-normalised ranking

- What: scores standardised inside each class
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/banknote/lazy_grid_splits.csv`

|   k | extended version                   |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:-----------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/class_normalized/k=1  |       1.0000 | 0.4103 | -0.5897 |     0.4417 |      0.3865 |   0.4372 |       1.00 |      949.00 |         |
|   3 | qw_precision/class_normalized/k=3  |       1.0000 | 0.3868 | -0.6132 |     0.4150 |      0.3619 |   0.4153 |       3.00 |      949.00 |         |
|   5 | qw_precision/class_normalized/k=5  |       1.0000 | 0.3776 | -0.6224 |     0.4078 |      0.3541 |   0.4044 |       5.00 |      949.00 |         |
|  10 | qw_precision/class_normalized/k=10 |       1.0000 | 0.3747 | -0.6253 |     0.4005 |      0.3491 |   0.4044 |      10.00 |      949.00 |         |

### unranked reference

- What: no pruning: every candidate votes (mean score per class); classical lazy rule: a class wins only if it alone has accepted candidates; accepted-share vote: larger share of accepted candidates wins
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/banknote/lazy_grid_splits.csv`

|   k | extended version   |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                  |
|----:|:-------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-----------------------|
|   0 | qw_precision/all   |       1.0000 | 0.9650 | -0.0350 |     0.9684 |      0.9521 |   0.9781 |     949.00 |      949.00 | abstention rate 0.0000 |
|   0 | classical_rule     |       1.0000 | 0.0216 | -0.9784 |     0.0413 |      1.0000 |   0.0109 |     389.30 |      949.00 | abstention rate 0.9587 |
|   0 | accepted_share     |       1.0000 | 0.9945 | -0.0055 |     0.9951 |      1.0000 |   0.9891 |     389.30 |      949.00 | abstention rate 0.0000 |

### ranking stability

- What: agreement of rankings and top-k sets across splits
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/banknote/stability_summary.csv; results/banknote/stability_topk.csv`
