# Extensions against the initial version: transfusion, fixed split

Fixed split: split 0 of `src.data.repeated_splits` (stratified, `random_state = 42`, 523 training and 225 test objects). Every number below is a test score on this split unless a row says otherwise; data-dependent settings were chosen on the 5 inner folds of its training part.

**Initial version** (fixed in advance): interval meet, lazy candidate generation, ranking metrics `precision` and `qw_precision` (precision x locality), strategy `shared`, score-weighted vote, k in (1, 3, 5, 10), naive coverage backend, no description constraint, no abstention. Reference row for every comparison: `qw_precision/shared` at the same k; rows without a budget (pointers, abstention, unranked references; k = 0 in the tables) use k = 5.

| initial reference | F1 | accuracy | precision | recall | retained | generated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qw_precision/shared/k=1 | 0.3462 | 0.6978 | 0.3600 | 0.3333 | 1 | 399 |
| qw_precision/shared/k=3 | 0.4375 | 0.7600 | 0.5000 | 0.3889 | 3 | 399 |
| qw_precision/shared/k=5 | 0.4565 | 0.7778 | 0.5526 | 0.3889 | 5 | 399 |
| qw_precision/shared/k=10 | 0.4368 | 0.7822 | 0.5758 | 0.3519 | 10 | 399 |

ΔF1 = F1 of the extended version minus F1 of the initial reference. `retained` and `generated` are mean candidates per test query (accepted candidates for the two rules). Abstained objects count as errors in F1 and accuracy. `source` says whether the value was read from an existing table (and recomputed) or computed here. Full precision: `results/transfusion/extensions_vs_initial.csv`.

## Good tier

### per-class pools

- What: top-k of every class (up to 2k candidates); budget k split evenly between classes
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/transfusion/lazy_grid_splits.csv`

|   k | extended version                  |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:----------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/per_class/k=1        |       0.3462 | 0.3462 | +0.0000 |     0.6978 |      0.3600 |   0.3333 |       2.00 |      399.00 |         |
|   3 | qw_precision/per_class/k=3        |       0.4375 | 0.4848 | +0.0473 |     0.7733 |      0.5333 |   0.4444 |       6.00 |      399.00 |         |
|   5 | qw_precision/per_class/k=5        |       0.4565 | 0.4719 | +0.0154 |     0.7911 |      0.6000 |   0.3889 |      10.00 |      399.00 |         |
|  10 | qw_precision/per_class/k=10       |       0.4368 | 0.4146 | -0.0221 |     0.7867 |      0.6071 |   0.3148 |      20.00 |      399.00 |         |
|   1 | qw_precision/per_class_split/k=1  |       0.3462 | 0.3462 | +0.0000 |     0.6978 |      0.3600 |   0.3333 |       1.00 |      399.00 |         |
|   3 | qw_precision/per_class_split/k=3  |       0.4375 | 0.4375 | +0.0000 |     0.7600 |      0.5000 |   0.3889 |       3.00 |      399.00 |         |
|   5 | qw_precision/per_class_split/k=5  |       0.4565 | 0.4565 | +0.0000 |     0.7778 |      0.5526 |   0.3889 |       5.00 |      399.00 |         |
|  10 | qw_precision/per_class_split/k=10 |       0.4368 | 0.4719 | +0.0351 |     0.7911 |      0.6000 |   0.3889 |      10.00 |      399.00 |         |

### random top-k pruning

- What: k candidates drawn at random, mean of 20 draws
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/transfusion/lazy_grid_splits.csv`

|   k | extended version         |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                    |
|----:|:-------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-------------------------|
|   1 | qw_precision/random/k=1  |       0.3462 | 0.2510 | -0.0952 |     0.6127 |      0.2338 |   0.2722 |       1.00 |      399.00 | F1 std over draws 0.0491 |
|   3 | qw_precision/random/k=3  |       0.4375 | 0.1933 | -0.2442 |     0.7304 |      0.3413 |   0.1361 |       3.00 |      399.00 | F1 std over draws 0.0667 |
|   5 | qw_precision/random/k=5  |       0.4565 | 0.1372 | -0.3193 |     0.7507 |      0.4047 |   0.0843 |       5.00 |      399.00 | F1 std over draws 0.0588 |
|  10 | qw_precision/random/k=10 |       0.4368 | 0.0769 | -0.3599 |     0.7627 |      0.5450 |   0.0417 |      10.00 |      399.00 | F1 std over draws 0.0419 |

### more than five ranking metrics

- What: ranking metric of the initial version; additional ranking metric
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/transfusion/lazy_grid_splits.csv`

|   k | extended version              |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | precision/shared/k=1          |       0.3462 | 0.3750 | +0.0288 |     0.7778 |      0.5769 |   0.2778 |       1.00 |      399.00 |         |
|   3 | precision/shared/k=3          |       0.4375 | 0.3797 | -0.0578 |     0.7822 |      0.6000 |   0.2778 |       3.00 |      399.00 |         |
|   5 | precision/shared/k=5          |       0.4565 | 0.4051 | -0.0515 |     0.7911 |      0.6400 |   0.2963 |       5.00 |      399.00 |         |
|  10 | precision/shared/k=10         |       0.4368 | 0.4304 | -0.0064 |     0.8000 |      0.6800 |   0.3148 |      10.00 |      399.00 |         |
|   1 | support/shared/k=1            |       0.3462 | 0.3317 | -0.0144 |     0.3911 |      0.2252 |   0.6296 |       1.00 |      399.00 |         |
|   3 | support/shared/k=3            |       0.4375 | 0.2886 | -0.1489 |     0.3644 |      0.1973 |   0.5370 |       3.00 |      399.00 |         |
|   5 | support/shared/k=5            |       0.4565 | 0.3220 | -0.1346 |     0.3822 |      0.2185 |   0.6111 |       5.00 |      399.00 |         |
|  10 | support/shared/k=10           |       0.4368 | 0.3350 | -0.1018 |     0.4178 |      0.2308 |   0.6111 |      10.00 |      399.00 |         |
|   1 | lift/shared/k=1               |       0.3462 | 0.4000 | +0.0538 |     0.2933 |      0.2512 |   0.9815 |       1.00 |      399.00 |         |
|   3 | lift/shared/k=3               |       0.4375 | 0.4000 | -0.0375 |     0.2933 |      0.2512 |   0.9815 |       3.00 |      399.00 |         |
|   5 | lift/shared/k=5               |       0.4565 | 0.4015 | -0.0550 |     0.2978 |      0.2524 |   0.9815 |       5.00 |      399.00 |         |
|  10 | lift/shared/k=10              |       0.4368 | 0.4061 | -0.0307 |     0.3111 |      0.2560 |   0.9815 |      10.00 |      399.00 |         |
|   1 | locality/shared/k=1           |       0.3462 | 0.3393 | -0.0069 |     0.6711 |      0.3276 |   0.3519 |       1.00 |      399.00 |         |
|   3 | locality/shared/k=3           |       0.4375 | 0.4902 | +0.0527 |     0.7689 |      0.5208 |   0.4630 |       3.00 |      399.00 |         |
|   5 | locality/shared/k=5           |       0.4565 | 0.4828 | +0.0262 |     0.7333 |      0.4516 |   0.5185 |       5.00 |      399.00 |         |
|  10 | locality/shared/k=10          |       0.4368 | 0.4603 | +0.0235 |     0.6978 |      0.4028 |   0.5370 |      10.00 |      399.00 |         |
|   1 | qw_precision/shared/k=1       |       0.3462 | 0.3462 | +0.0000 |     0.6978 |      0.3600 |   0.3333 |       1.00 |      399.00 |         |
|   3 | qw_precision/shared/k=3       |       0.4375 | 0.4375 | +0.0000 |     0.7600 |      0.5000 |   0.3889 |       3.00 |      399.00 |         |
|   5 | qw_precision/shared/k=5       |       0.4565 | 0.4565 | +0.0000 |     0.7778 |      0.5526 |   0.3889 |       5.00 |      399.00 |         |
|  10 | qw_precision/shared/k=10      |       0.4368 | 0.4368 | +0.0000 |     0.7822 |      0.5758 |   0.3519 |      10.00 |      399.00 |         |
|   1 | qwp_log_support/shared/k=1    |       0.3462 | 0.0000 | -0.3462 |     0.7600 |      0.0000 |   0.0000 |       1.00 |      399.00 |         |
|   3 | qwp_log_support/shared/k=3    |       0.4375 | 0.0000 | -0.4375 |     0.7600 |      0.0000 |   0.0000 |       3.00 |      399.00 |         |
|   5 | qwp_log_support/shared/k=5    |       0.4565 | 0.0000 | -0.4565 |     0.7600 |      0.0000 |   0.0000 |       5.00 |      399.00 |         |
|  10 | qwp_log_support/shared/k=10   |       0.4368 | 0.0000 | -0.4368 |     0.7600 |      0.0000 |   0.0000 |      10.00 |      399.00 |         |
|   1 | laplace/shared/k=1            |       0.3462 | 0.2000 | -0.1462 |     0.7867 |      1.0000 |   0.1111 |       1.00 |      399.00 |         |
|   3 | laplace/shared/k=3            |       0.4375 | 0.1356 | -0.3019 |     0.7733 |      0.8000 |   0.0741 |       3.00 |      399.00 |         |
|   5 | laplace/shared/k=5            |       0.4565 | 0.1034 | -0.3531 |     0.7689 |      0.7500 |   0.0556 |       5.00 |      399.00 |         |
|  10 | laplace/shared/k=10           |       0.4368 | 0.0714 | -0.3654 |     0.7689 |      1.0000 |   0.0370 |      10.00 |      399.00 |         |
|   1 | wilson/shared/k=1             |       0.3462 | 0.0000 | -0.3462 |     0.7600 |      0.0000 |   0.0000 |       1.00 |      399.00 |         |
|   3 | wilson/shared/k=3             |       0.4375 | 0.0000 | -0.4375 |     0.7600 |      0.0000 |   0.0000 |       3.00 |      399.00 |         |
|   5 | wilson/shared/k=5             |       0.4565 | 0.0000 | -0.4565 |     0.7600 |      0.0000 |   0.0000 |       5.00 |      399.00 |         |
|  10 | wilson/shared/k=10            |       0.4368 | 0.0000 | -0.4368 |     0.7600 |      0.0000 |   0.0000 |      10.00 |      399.00 |         |
|   1 | wracc/shared/k=1              |       0.3462 | 0.4545 | +0.1084 |     0.4667 |      0.3012 |   0.9259 |       1.00 |      399.00 |         |
|   3 | wracc/shared/k=3              |       0.4375 | 0.4425 | +0.0050 |     0.4400 |      0.2907 |   0.9259 |       3.00 |      399.00 |         |
|   5 | wracc/shared/k=5              |       0.4565 | 0.4367 | -0.0198 |     0.4267 |      0.2857 |   0.9259 |       5.00 |      399.00 |         |
|  10 | wracc/shared/k=10             |       0.4368 | 0.4348 | -0.0020 |     0.4222 |      0.2841 |   0.9259 |      10.00 |      399.00 |         |
|   1 | proximity/shared/k=1          |       0.3462 | 0.0000 | -0.3462 |     0.7378 |      0.0000 |   0.0000 |       1.00 |      399.00 |         |
|   3 | proximity/shared/k=3          |       0.4375 | 0.0323 | -0.4052 |     0.7333 |      0.1250 |   0.0185 |       3.00 |      399.00 |         |
|   5 | proximity/shared/k=5          |       0.4565 | 0.0323 | -0.4243 |     0.7333 |      0.1250 |   0.0185 |       5.00 |      399.00 |         |
|  10 | proximity/shared/k=10         |       0.4368 | 0.0328 | -0.4040 |     0.7378 |      0.1429 |   0.0185 |      10.00 |      399.00 |         |
|   1 | certainty/shared/k=1          |       0.3462 | 0.4000 | +0.0538 |     0.7733 |      0.5484 |   0.3148 |       1.00 |      399.00 |         |
|   3 | certainty/shared/k=3          |       0.4375 | 0.4286 | -0.0089 |     0.7867 |      0.6000 |   0.3333 |       3.00 |      399.00 |         |
|   5 | certainty/shared/k=5          |       0.4565 | 0.4419 | -0.0147 |     0.7867 |      0.5938 |   0.3519 |       5.00 |      399.00 |         |
|  10 | certainty/shared/k=10         |       0.4368 | 0.4471 | +0.0103 |     0.7911 |      0.6129 |   0.3519 |      10.00 |      399.00 |         |
|   1 | graded_hypothesis/shared/k=1  |       0.3462 | 0.4000 | +0.0538 |     0.7733 |      0.5484 |   0.3148 |       1.00 |      399.00 |         |
|   3 | graded_hypothesis/shared/k=3  |       0.4375 | 0.4235 | -0.0140 |     0.7822 |      0.5806 |   0.3333 |       3.00 |      399.00 |         |
|   5 | graded_hypothesis/shared/k=5  |       0.4565 | 0.4419 | -0.0147 |     0.7867 |      0.5938 |   0.3519 |       5.00 |      399.00 |         |
|  10 | graded_hypothesis/shared/k=10 |       0.4368 | 0.4471 | +0.0103 |     0.7911 |      0.6129 |   0.3519 |      10.00 |      399.00 |         |

### repetition over splits

- What: same configuration, mean over 10 splits
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv splits 0-9
- Evidence: `results/transfusion/lazy_grid_splits.csv`

|   k | extended version                            |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                     |
|----:|:--------------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------------------------|
|   1 | qw_precision/shared/k=1, mean of 10 splits  |       0.3462 | 0.3693 | +0.0231 |     0.7324 |      0.4315 |   0.3278 |       1.00 |      387.60 | F1 std over splits 0.0488 |
|   3 | qw_precision/shared/k=3, mean of 10 splits  |       0.4375 | 0.4030 | -0.0345 |     0.7653 |      0.5204 |   0.3333 |       3.00 |      387.60 | F1 std over splits 0.0477 |
|   5 | qw_precision/shared/k=5, mean of 10 splits  |       0.4565 | 0.3823 | -0.0742 |     0.7671 |      0.5348 |   0.3019 |       5.00 |      387.60 | F1 std over splits 0.0492 |
|  10 | qw_precision/shared/k=10, mean of 10 splits |       0.4368 | 0.3710 | -0.0658 |     0.7733 |      0.5712 |   0.2796 |      10.00 |      387.60 | F1 std over splits 0.0402 |

### F1 versus k figures

- What: test F1 against k per metric and per strategy
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `reports/figures/lazy_transfusion_f1_vs_k_metrics.png; reports/figures/lazy_transfusion_f1_vs_k_strategies.png`

### worked explanations

- What: retained candidates of selected test objects explained
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/transfusion/explanation_examples.md`

### compactness comparison

- What: explanation size against decision tree, kNN, random forest
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/transfusion/compactness.csv; results/transfusion/tradeoff.csv; reports/figures/tradeoff_transfusion.png`

## Excellent tier

### other datasets

- What: same code on banknote, wdbc
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/banknote/extensions_vs_initial.md; results/wdbc/extensions_vs_initial.md`

### faster coverage

- What: bitset coverage index; labels identical to naive and numpy
- Setting chosen: none: fixed in advance
- Source: computed: naive, numpy, bitset on split 0, labels asserted identical
- Evidence: `results/transfusion/backend_agreement.csv; results/runtime/backend_timing.csv`
- Timing: milliseconds per query of each coverage backend on transfusion are in `results/runtime/backend_timing.csv` (wall clock; they change from run to run, so they are not quoted in this file).

|   k | extended version                         |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:-----------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/shared/k=1, bitset backend  |       0.3462 | 0.3462 | +0.0000 |     0.6978 |      0.3600 |   0.3333 |       1.00 |      399.00 |         |
|   3 | qw_precision/shared/k=3, bitset backend  |       0.4375 | 0.4375 | +0.0000 |     0.7600 |      0.5000 |   0.3889 |       3.00 |      399.00 |         |
|   5 | qw_precision/shared/k=5, bitset backend  |       0.4565 | 0.4565 | +0.0000 |     0.7778 |      0.5526 |   0.3889 |       5.00 |      399.00 |         |
|  10 | qw_precision/shared/k=10, bitset backend |       0.4368 | 0.4368 | +0.0000 |     0.7822 |      0.5758 |   0.3519 |      10.00 |      399.00 |         |

### description-size constraint

- What: width: maximum relative box width; support: minimum number of supporters; length: number of features (top by ANOVA F on the fit part)
- Setting chosen: chosen on the 5 inner folds of the training part of split 0 (pooled F1); test part not used; ties to the least restrictive value
- Source: computed; choice and test F1 equal to constraints_validated.csv split 0
- Evidence: `results/transfusion/constraints_validated.csv`

|   k | extended version                      |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra              |
|----:|:--------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-------------------|
|   1 | qw_precision/shared/k=1, width = 0.2  |       0.3462 | 0.3462 | +0.0000 |     0.6978 |      0.3600 |   0.3333 |       1.00 |      137.81 | chosen width = 0.2 |
|   3 | qw_precision/shared/k=3, width = 0.2  |       0.4375 | 0.4375 | +0.0000 |     0.7600 |      0.5000 |   0.3889 |       3.00 |      137.81 | chosen width = 0.2 |
|   5 | qw_precision/shared/k=5, width = 0.5  |       0.4565 | 0.4565 | +0.0000 |     0.7778 |      0.5526 |   0.3889 |       5.00 |      323.78 | chosen width = 0.5 |
|  10 | qw_precision/shared/k=10, width = 0.1 |       0.4368 | 0.4545 | +0.0178 |     0.7867 |      0.5882 |   0.3704 |       9.57 |       35.38 | chosen width = 0.1 |
|   1 | qw_precision/shared/k=1, support = 2  |       0.3462 | 0.4783 | +0.1321 |     0.7867 |      0.5789 |   0.4074 |       1.00 |      399.00 | chosen support = 2 |
|   3 | qw_precision/shared/k=3, support = 2  |       0.4375 | 0.4651 | +0.0276 |     0.7956 |      0.6250 |   0.3704 |       3.00 |      399.00 | chosen support = 2 |
|   5 | qw_precision/shared/k=5, support = 2  |       0.4565 | 0.4524 | -0.0041 |     0.7956 |      0.6333 |   0.3519 |       5.00 |      399.00 | chosen support = 2 |
|  10 | qw_precision/shared/k=10, support = 1 |       0.4368 | 0.4368 | +0.0000 |     0.7822 |      0.5758 |   0.3519 |      10.00 |      399.00 | chosen support = 1 |
|   1 | qw_precision/shared/k=1, length = 3   |       0.3462 | 0.3462 | +0.0000 |     0.6978 |      0.3600 |   0.3333 |       1.00 |      399.00 | chosen length = 3  |
|   3 | qw_precision/shared/k=3, length = 3   |       0.4375 | 0.4375 | +0.0000 |     0.7600 |      0.5000 |   0.3889 |       3.00 |      399.00 | chosen length = 3  |
|   5 | qw_precision/shared/k=5, length = 3   |       0.4565 | 0.4565 | +0.0000 |     0.7778 |      0.5526 |   0.3889 |       5.00 |      399.00 | chosen length = 3  |
|  10 | qw_precision/shared/k=10, length = 3  |       0.4368 | 0.4368 | +0.0000 |     0.7822 |      0.5758 |   0.3519 |      10.00 |      399.00 | chosen length = 3  |

### own metric

- What: graded_hypothesis = certainty(m = 2) x proximity, m fixed; certainty(m) x proximity, m validated
- Setting chosen: none: fixed in advance; chosen on the 5 inner folds of the training part of split 0 (pooled F1); test part not used; ties to m = 2, then the smaller m
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9); computed; chosen m equal to own_metric_m.csv split 0; m = 2 equal to graded_hypothesis of lazy_grid_splits.csv
- Evidence: `results/transfusion/lazy_grid_splits.csv`; `results/transfusion/own_metric_m.csv`

|   k | extended version                     |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra        |
|----:|:-------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-------------|
|   1 | graded_hypothesis/shared/k=1         |       0.3462 | 0.4000 | +0.0538 |     0.7733 |      0.5484 |   0.3148 |       1.00 |      399.00 | chosen m = 2 |
|   3 | graded_hypothesis/shared/k=3         |       0.4375 | 0.4235 | -0.0140 |     0.7822 |      0.5806 |   0.3333 |       3.00 |      399.00 | chosen m = 2 |
|   5 | graded_hypothesis/shared/k=5         |       0.4565 | 0.4419 | -0.0147 |     0.7867 |      0.5938 |   0.3519 |       5.00 |      399.00 | chosen m = 2 |
|  10 | graded_hypothesis/shared/k=10        |       0.4368 | 0.4471 | +0.0103 |     0.7911 |      0.6129 |   0.3519 |      10.00 |      399.00 | chosen m = 2 |
|   1 | graded_hypothesis(m = 4)/shared/k=1  |       0.3462 | 0.3902 | +0.0441 |     0.7778 |      0.5714 |   0.2963 |       1.00 |      399.00 | chosen m = 4 |
|   3 | graded_hypothesis(m = 8)/shared/k=3  |       0.4375 | 0.4651 | +0.0276 |     0.7956 |      0.6250 |   0.3704 |       3.00 |      399.00 | chosen m = 8 |
|   5 | graded_hypothesis(m = 8)/shared/k=5  |       0.4565 | 0.4884 | +0.0319 |     0.8044 |      0.6562 |   0.3889 |       5.00 |      399.00 | chosen m = 8 |
|  10 | graded_hypothesis(m = 8)/shared/k=10 |       0.4368 | 0.4773 | +0.0405 |     0.7956 |      0.6176 |   0.3889 |      10.00 |      399.00 | chosen m = 8 |

### abstention

- What: abstain when the vote margin is below the threshold
- Setting chosen: chosen on the 5 inner folds of the training part of split 0 (pooled F1); test part not used; best answered F1 at inner coverage >= 0.9, ties to the smaller
- Source: computed; threshold equal to abstention_validated.csv split 0 (thresholds column)
- Evidence: `results/transfusion/abstention_validated.csv`

|   k | extended version                       |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                                                                                               |
|----:|:---------------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:----------------------------------------------------------------------------------------------------|
|   5 | qw_precision/shared/k=5, margin >= 0.2 |       0.4565 | 0.3614 | -0.0951 |     0.7022 |      0.5172 |   0.2778 |       5.00 |      399.00 | abstention rate 0.1067; F1 answered 0.4110, accuracy answered 0.7861; chosen margin threshold = 0.2 |

### two-stage selection

- What: 20 most local per class, then top-k by the metric
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/transfusion/lazy_grid_splits.csv`

|   k | extended version            |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:----------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/two_stage/k=1  |       0.3462 | 0.3462 | +0.0000 |     0.6978 |      0.3600 |   0.3333 |       1.00 |      399.00 |         |
|   3 | qw_precision/two_stage/k=3  |       0.4375 | 0.4375 | +0.0000 |     0.7600 |      0.5000 |   0.3889 |       3.00 |      399.00 |         |
|   5 | qw_precision/two_stage/k=5  |       0.4565 | 0.4731 | +0.0166 |     0.7822 |      0.5641 |   0.4074 |       5.00 |      399.00 |         |
|  10 | qw_precision/two_stage/k=10 |       0.4368 | 0.4494 | +0.0127 |     0.7822 |      0.5714 |   0.3704 |      10.00 |      399.00 |         |

### class-normalised ranking

- What: scores standardised inside each class
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/transfusion/lazy_grid_splits.csv`

|   k | extended version                   |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra   |
|----:|:-----------------------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:--------|
|   1 | qw_precision/class_normalized/k=1  |       0.3462 | 0.2391 | -0.1070 |     0.3778 |      0.1692 |   0.4074 |       1.00 |      399.00 |         |
|   3 | qw_precision/class_normalized/k=3  |       0.4375 | 0.2320 | -0.2055 |     0.3822 |      0.1654 |   0.3889 |       3.00 |      399.00 |         |
|   5 | qw_precision/class_normalized/k=5  |       0.4565 | 0.2486 | -0.2079 |     0.4089 |      0.1789 |   0.4074 |       5.00 |      399.00 |         |
|  10 | qw_precision/class_normalized/k=10 |       0.4368 | 0.2484 | -0.1884 |     0.4889 |      0.1919 |   0.3519 |      10.00 |      399.00 |         |

### unranked reference

- What: no pruning: every candidate votes (mean score per class); classical lazy rule: a class wins only if it alone has accepted candidates; accepted-share vote: larger share of accepted candidates wins
- Setting chosen: none: fixed in advance
- Source: read: lazy_grid_splits.csv split 0 (recomputed, equal to 1e-9)
- Evidence: `results/transfusion/lazy_grid_splits.csv`

|   k | extended version   |   initial F1 |     F1 |     ΔF1 |   accuracy |   precision |   recall |   retained |   generated | extra                  |
|----:|:-------------------|-------------:|-------:|--------:|-----------:|------------:|---------:|-----------:|------------:|:-----------------------|
|   0 | qw_precision/all   |       0.4565 | 0.2258 | -0.2307 |     0.7867 |      0.8750 |   0.1296 |     399.00 |      399.00 | abstention rate 0.0000 |
|   0 | classical_rule     |       0.4565 | 0.1538 | -0.3027 |     0.3956 |      0.4545 |   0.0926 |      23.48 |      399.00 | abstention rate 0.5333 |
|   0 | accepted_share     |       0.4565 | 0.4421 | -0.0144 |     0.6133 |      0.5122 |   0.3889 |      23.48 |      399.00 | abstention rate 0.2044 |

### ranking stability

- What: agreement of rankings and top-k sets across splits
- Setting chosen: none: fixed in advance
- Source: pointer
- Evidence: `results/transfusion/stability_summary.csv; results/transfusion/stability_topk.csv`
