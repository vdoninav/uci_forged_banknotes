# Top-k Lazy FCA: ranking local pattern-structure candidate classifiers

[Project repository on GitHub](https://github.com/vdoninav/uci_forged_banknotes)

Done by __**Aleksei Vdonin**__

The main dataset is UCI Banknote Authentication (ID 267).
We also use two further UCI datasets as extensions.
In the project working directory, `.venv/bin/python run_all.py` runs the experiments and regenerates the outputs described in section 10. The experimental tables are under `results/`.

## Summary

- For each query, the classifier builds one interval box per distinct training (description, class) pair. Each experiment ranks the boxes with one of 12 scoring metrics. The retained top-k candidates vote for the class.
- Main banknote result: with `qw_precision`, the shared pool and k = 1, 3 or 5, the mean test F1 over 10 splits is 0.9986.
- The unpruned vote gives F1 0.9717 with `qw_precision` and 0.9956 when its metric is chosen by inner validation. The two random top-k weightings shown in section 5.2 both stay below 0.89. The strongest baselines are the SVM (1.0000) and kNN (0.9984).
- Candidates are not hypotheses: 41.8% of the banknote candidates are accepted, but only 1.0% are strict hypotheses. The classical rule leaves 95.9% of the test objects unclassified.
- On the fixed banknote split at k = 5, 94.4% of boxes retained by `qw_precision` cover only the source description, including any exact copies.
- On the fixed split at k = 5, our metric retains boxes with a mean of 77.57 supporters at m = 2 and 43.78 at m = 0. Inner validation selected m = 0 on all ten banknote splits, giving mean test F1 0.9997 at k = 5.
- Compactness: a top-1 explanation has 4 conditions, a decision-tree path 4.6 and the random forest about 447 (means over 10 splits).
- Runtime: the bitset index computes coverage about 43 times faster than NumPy on banknote and transfusion, and about 4 times faster on breast cancer (30 features).
- Transfusion: the validated top-k choice has the F1 of the best baseline (0.428), but only because it predicts class 1 much more often. Its accuracy (0.605) is below every baseline and below always predicting the larger class (0.762). The validated vote of all candidates is better (0.498 F1, in 9 of 10 splits). Breast cancer: 0.955, but with trivial evidence.
- On banknote, validation selected a single ranked candidate on each split. Its mean F1 was 0.9986, compared with 0.9956 for the separately validated unpruned vote, which used about 947 candidates per prediction.
- However, the most accurate metric among those fixed in advance gives the most trivial evidence. On breast cancer the quality carries over but the evidence is trivial, and on transfusion pruning loses quality.

## 1. Task and research question

A lazy classifier builds no model in advance.
For every query object it generates local *candidate classifiers* from the training data.
It counts the evidence for and against each candidate.
It ranks the candidates with an interestingness measure, keeps the best `k` and lets them vote.

The research question of the benchmark is:

> Can a large set of local candidate classifiers be replaced by a small top-k set while
> preserving classification quality and producing inspectable local evidence?

We answer it for the banknote data, for which the question was posed.
We then check how far the answer carries over to two other datasets.
The report also covers the seven assessment criteria of `README.md`.
Section 9 maps each requirement to the code and to the result file that demonstrates it.

We ran the whole **basic** checklist, the whole **good** checklist and all six items of the **excellent** checklist.
Section 6.11 compares the extensions with the initial version, primarily on the fixed split.

## 2. Data

### 2.1 Banknote Authentication (required)

The table below lists the main properties of the required dataset.

| Property | Value |
| --- | --- |
| Source | UCI Machine Learning Repository, dataset 267 |
| DOI and licence | [10.24432/C55P57](https://doi.org/10.24432/C55P57), CC BY 4.0 |
| Folder | `data/raw/banknote/` |
| Objects | 1372 |
| Inputs | 4 continuous values |
| Target | integer column `class` |
| Class 0 | 762 objects (55.5%) |
| Class 1 | 610 objects (44.5%) |
| Missing values | none |
| Duplicates | 24 exact duplicate rows |

The data file is `data/raw/banknote/data_banknote_authentication.txt`, taken from the UCI archive.
Our loader checks its SHA-256 checksum on every load (`src/data.py`).
The four inputs are computed from wavelet-transformed images of banknotes.
They are `variance`, `skewness`, `curtosis` (the UCI spelling of kurtosis) and `entropy`.
The loader checks for missing values and refuses a file that has them.
No two equal descriptions carry different labels.

**Label used for binary F1.** The positive label is `class = 1`.
UCI documents the target only as "class (integer)".
It does not say which integer denotes forged notes.
The common reading is 0 = genuine and 1 = forged, but we cannot verify it from the source.
Therefore we speak of class 0 and class 1 throughout.

**Exploratory analysis.** The code is in `notebooks/01_eda.ipynb` and `experiments/e01_eda.py`.
The tables are `results/banknote/eda_*.csv` and the figures are `reports/figures/eda_banknote_*.png`.
All four inputs are real-valued, with different scales:

- `variance` ranges from -7.04 to 6.82;
- `skewness` ranges from -13.77 to 12.95;
- `curtosis` ranges from -5.29 to 17.93;
- `entropy` ranges from -8.55 to 2.45.

We can see that `variance` separates the classes best on its own (correlation with the label -0.72).
`entropy` hardly separates them at all.
`skewness` and `curtosis` are strongly correlated (-0.79).
No single input separates the classes, but combinations of inputs do.
The data are almost separable.
This is why every strong classifier reaches an F1 near 1 here, and why the differences between methods are small.

The figure below shows the distribution of each input by class.

![Banknote: feature distributions by class](reports/figures/eda_banknote_hist.png)

### 2.2 Additional datasets (extension)

We use two further UCI datasets to test whether our conclusions depend on the banknote data.
We chose them because they stress the method in two different ways.
The table below summarises them.

| Dataset | Objects | Inputs | Positive class | Why we chose it |
| --- | ---: | ---: | --- | --- |
| Blood Transfusion Service Center | 748 | 3 | donated in March 2007, 23.8% | imbalanced, overlapping classes, many ties |
| Breast Cancer Wisconsin Diagnostic | 569 | 30 | malignant, 37.3% | many features |

The transfusion data are UCI dataset 176 (DOI 10.24432/C5GS39).
The breast cancer data are UCI dataset 17 (DOI 10.24432/C5DW2B).
The transfusion data have 215 duplicate rows.
31 of their descriptions occur with both labels.
The breast cancer data test interval patterns in a high-dimensional space.

In the transfusion data the column `monetary` equals 250 x `frequency` in every row.
We assert this on load and drop the column.
Otherwise it would repeat the same interval constraint in every description.
Neither dataset has missing values.

### 2.3 Missing values

None of the three datasets has missing values, so we perform no imputation.
The code makes this assumption explicit instead of hiding it.
`IntervalContext` and `generate_candidates` reject NaN and infinite values with an error.
The implementation assumes finite numerical bounds for every feature.
For data with gaps, a natural extension would describe a missing value by the unbounded interval (-inf, +inf).
This interval constrains nothing.
We do not need it here, so we did not implement it.

## 3. Method

### 3.1 Descriptions and the meet operation

A pattern structure is a triple `(G, (D, meet), delta)`.
G is a set of objects.
D is a set of descriptions with a meet operation that is idempotent, commutative and associative.
`delta` is a map that assigns a description to every object.
The meet defines an order: c is more general than d exactly when `meet(c, d) = c`.
A description c *covers* an object g when c is more general than `delta(g)`.

For the banknote data, D is the set of interval vectors (`src/descriptions.py`, `src/pattern_structure.py`):

- an object with values x = (x_1, ..., x_4) is described by four singleton intervals:

        delta(x) = ([x_1, x_1], ..., [x_4, x_4])

- the meet of two descriptions is the smallest box that contains both. Per feature:

        meet([a, b], [c, d]) = [min(a, c), max(b, d)]

- c covers g exactly when the point g lies inside the box c (bounds inclusive).

We also implemented the same abstract interface for classical attribute sets.
The interface is `PatternStructure`, with `delta`, `meet`, `subsumes`, `covers` and `extent`.
For attribute sets the meet is set intersection.
We wrote the lazy scheme once against this interface (`generate_candidates_generic`).
We tested it on both description spaces.
This shows that the classifier is defined by descriptions and a meet, not by anything specific to numbers.
The experiments use a specialised, faster path for intervals.
Tests check that this path gives identical candidates.

### 3.2 Lazy generation of candidate classifiers

For a query q and a training object s of class c, the *candidate classifier* is

    z(q, s, c) = (meet(delta(q), delta(s)), c)

In words, it is the smallest box that contains the query and the source, labelled with the class of the source.
At prediction time we generate one candidate per distinct training (description, class) pair for the query (`src/candidate_generation.py`).
Nothing is precomputed except an index that speeds up counting.

For every candidate we count the training objects inside the box.
The query itself is never counted, and the source always is.
The table below defines the four counts.

| Symbol | Meaning |
| --- | --- |
| tp | **supporters**: covered training objects of class c |
| fp | **opposers** (counterexamples): covered training objects of other classes |
| fn | objects of class c outside the box |
| tn | objects of other classes outside the box |

Rows with the same values and the same class would produce identical candidates.
So we generate one candidate per distinct (description, class) pair.
The row with the smallest identifier represents the pair.
Coverage still counts every row.
On the fixed banknote split this gives 949 candidates per query from 960 training objects.

**Reference check.** `tests/test_reference_fixture.py` asserts the README fixture (robots 1 to 7, query 8).
It runs the production code on all three coverage backends and on the generic path.
The expected results are:

- source 2 gives the box [2,3] x [6,6] x [2,3] x [150,200], with supporters {2, 3} and no opposers;
- source 7 gives the box [2,3] x [6,6] x [1,2] x [100,150], with supporter {7} and opposer {1}.

`tests/test_review_theory.py` checks all seven sources against a hand calculation.

### 3.3 Candidate classifier versus strict formal hypothesis

We use the notion of hypothesis from FCA and from the JSM method of hypothesis learning (a method that learns hypotheses as closed descriptions without counterexamples).
In this sense, a *hypothesis* for class c is a description with two properties:

- (a) it is closed in the context of class c. This means that it equals the meet of the descriptions of the class-c objects it covers;
- (b) it covers no object of another class.

A candidate z(q, s, c) is in general **not** such a hypothesis.
There are two independent reasons:

1. It may have opposers (fp > 0). We call a candidate with fp = 0 *unfalsified*. With fp = 0 and tp >= 2 we call it *accepted*. This is the rule of the README example.
2. Even an accepted candidate is usually not closed. Its box is built with the unlabelled query, so it is typically larger than the meet of its supporters.

The closure of a candidate is the bounding box of its supporters.
It always contains the source, but it need not contain the query.
If it does not, the pattern that is a formal hypothesis does not cover the query at all.

The code keeps the three notions apart (`CandidateSet.unfalsified`, `.accepted()`, `.closed`, `.strict_hypothesis()`).
`closure_gaps` measures how far the query lies outside the closure.
In the README fixture the candidate of source 2 is accepted.
But the closure of its supporters {2, 3} is [2,3] x [6,6] x [3,3] x [200,200], which does not contain query 8.
So this candidate is evidence for class "+", not a formal hypothesis that classifies the query.
In this report, "candidate" always means z(q, s, c).
We use "strict hypothesis" only for candidates that are accepted *and* closed.
Section 6.2 measures how rare strict hypotheses are.

The candidate set is also not a search over all hypotheses.
A strict hypothesis can cover the query even when no candidate is accepted.
Example: class 1 at 0 and 10, class 0 at 20, query 5.
The closed pattern [0, 10] covers the query, but each candidate has a single supporter.
`results/fixture/candidates_vs_hypotheses.md` works through both examples with the code.

### 3.4 Ranking metrics

We implemented twelve interestingness measures (`src/ranking_metrics.py`).
For all of them, higher is better.
We use this notation:

- P_c is the number of training objects of the candidate's class;
- n is the number of training objects;
- prior(c) = P_c / n;
- N_c = n - P_c;
- C is the number of classes.

The first table below gives the formula of each metric.

| Ranking metric name | Formula |
| --- | --- |
| `precision` | tp / (tp + fp) |
| `support` | tp / P_c |
| `lift` | precision / prior(c) |
| `locality` | 1 - mean_j(width_j / range_j) |
| `qw_precision` | precision x locality |
| `qwp_log_support` | precision x locality x log(1 + tp) |
| `laplace` | (tp + 1) / (tp + fp + C) |
| `wilson` | lower end of the 95% Wilson interval of precision |
| `wracc` | (tp + fp) / n x (precision - prior(c)) |
| `proximity` | 1 - mean_j(closure_gap_j / range_j) |
| `certainty` | max(0, tp - fp x P_c / N_c) / (tp + fp + 2) |
| `graded_hypothesis` | certainty x proximity |

The second table shows what each metric rewards and its known weakness.

| Ranking metric name | What it rewards | Known weakness |
| --- | --- | --- |
| `precision` | class purity of the box | a box around its source alone is "pure" |
| `support` | share of the class covered | ignores opposers: the largest box wins |
| `lift` | purity relative to the prior | at equal purity, the rarer class wins |
| `locality` | narrow boxes, near sources | ignores labels (nearest neighbour) |
| `qw_precision` | purity near the query | accepts a box with one supporter |
| `qwp_log_support` | as above, plus amount of evidence | favours the larger class |
| `laplace` | purity, shrunk for little evidence | ignores class balance |
| `wilson` | purity we can be confident of | ignores class balance |
| `wracc` | coverage times gain over the prior | prefers large boxes |
| `proximity` | query near the supporters' closure | ignores opposers |
| `certainty` | purity above prior, shrunk for little evidence | prefers large boxes |
| `graded_hypothesis` | **own metric**, see below | see section 6.9 |

`qw_precision` is the hybrid score of `README.md`, and `qwp_log_support` is its custom example.

`wracc` stands for weighted relative accuracy.
`wilson` uses the Wilson score interval, a confidence interval for a proportion.
We divide interval widths by the range of the feature in the training part.
So locality does not depend on the units of the inputs.

**Own metric.** A strict hypothesis that classifies the query has two properties.
It has no opposers, and its closed pattern covers the query.
`graded_hypothesis` relaxes both conditions into grades between 0 and 1 and multiplies them.

*Certainty* replaces "no opposers".
It is the certainty factor of the m-estimate of precision:

    m-estimate of precision = (tp + m x prior) / (tp + fp + m)
    certainty factor        = max(0, (m-estimate of precision - prior) / (1 - prior))

The pseudo-count m pulls the precision of a box with little evidence towards the class prior. We call this shrinkage, and m the shrinkage parameter.
With m = 2 this simplifies to the formula in the table.
Certainty is 0 for a box that is no purer than its class prior.
It approaches 1 for a pure box with much evidence.
With m = 2 a pure box needs two supporters to reach 0.5, in line with the rule "at least two supporters".
Because certainty is measured against the class prior, it puts classes of different sizes on one scale.

*Proximity* replaces "the closed pattern covers the query".
It is 1 when the candidate is closed.
It is lower the further the query lies outside the closure of the supporters.

The product is high only for candidates that are close to a well-supported strict hypothesis that covers the query.
We fixed m = 2 in advance.

### 3.5 Top-k selection strategies

The strategies use the same candidate definition. They differ in how they shortlist, score, select or aggregate those candidates (`src/topk_selection.py`).
k is the budget of retained candidates.
The table below lists the seven strategies.

| Selection strategy name | Retained candidates | Purpose |
| --- | --- | --- |
| `shared` | top-k of all candidates | classes compete directly |
| `per_class` | top-k of every class (2k) | every class is represented |
| `per_class_split` | k in total: floor(k / 2) per class, the rest from the shared ranking | per-class pools, budget of `shared` |
| `class_normalized` | top-k of per-class z-scores, which are also the vote weights | different score scales |
| `two_stage` | top-k of a shortlist of 40 | class balance, then competition |
| `random` | k drawn at random | what does ranking add? |
| `all` | every candidate | what does pruning cost or gain? |

With two classes, `per_class` retains 2k candidates.
`random` is a baseline for the ranking, and `all` is the unpruned reference.
`per_class_split` fills the slots left after floor(k / 2) per class from the shared ranking, so it equals `shared` at k = 1.
For `class_normalized` we standardise the scores inside each class with a z-score over the candidates of the query. These z-scores, with negative values set to 0, are also the vote weights.
For `two_stage`, stage 1 keeps the 20 most local candidates of each class.
Stage 2 keeps the top-k of these 40 by the metric.
Coverage is computed for these 40 boxes only.

`random` draws k candidates uniformly at random.
The draw does not depend on the metric.
The same candidates are drawn for every metric, and the metric only weighs them in the vote.
Results for `random` are averages over 20 seeded draws per split.

<!-- pagebreak -->

### 3.6 Voting, tie-breaking and abstention

- **Ranking ties.** We sort candidates by score, rounded to 12 decimals so that floating-point noise cannot decide. Ties are broken by more supporters, then fewer opposers, then higher locality, and finally the smaller source identifier. The result never depends on the order of the training rows.
- **Vote.** Every retained candidate votes for its class. Its weight is max(score, 0) in the default `weighted` vote, or 1 in the `count` vote. The class with the largest total wins. If totals are equal, the class of the highest-ranked retained candidate among the tied classes wins.
- **Unpruned reference.** For `all`, we divide each class total by the number of its candidates. Otherwise the class with more training objects would win by headcount.
- **No candidate.** This can happen only under a constraint. Then we predict the class with the larger prior and report the case as a fallback. With an abstention rule the classifier abstains instead.
- **Abstention** (optional, `AbstentionRule`). The classifier abstains when the best retained score is below `min_score` (weak evidence). It also abstains when the margin between the two strongest classes is below `min_margin` (contradictory evidence). The margin is `(W_1 - W_2) / (W_1 + W_2)`, where W_1 and W_2 are the two largest class totals.

We never count an abstention as correct.
We report positive-class F1 over all queries and separately over the queries that receive a prediction.
We also report the fraction of queries on which the classifier abstains.

### 3.7 Decisions without ranking (points of comparison)

Two rules use only the acceptance rule of the README example (no opposers, at least two supporters).
They use no ranking at all:

- **classical lazy rule**: the query gets class c if some class-c candidate is accepted and no candidate of another class is. Otherwise the query stays unclassified (no evidence, or contradictory evidence).
- **accepted-share vote**: a relaxation that settles contradictions. Each class scores the share of its training objects whose candidate is accepted.

These rules show what the unpruned, unranked candidate set achieves, and why ranking is needed.

### 3.8 Implementation and complexity

Generating the boxes of one query costs O(n d), where d is the number of features.
Counting supporters and opposers is the expensive step: n candidate boxes against n objects in d dimensions.
We implemented three interchangeable backends.
They give identical counts.
We tested them against each other and against a brute-force oracle.

- `naive`: plain Python loops. This is the readable reference.
- `numpy`: vectorised comparison of every box with every object.
- `bitset` (default): a bitset stores a set of objects as one bit per object in machine words. For every feature we sort the objects once. We store the prefix sets "at least rank r" and "below rank r" as bitsets. The objects inside a box are the intersection of 2d such sets, found by binary search. The counts are population counts, that is, the number of set bits.

Scoring, ranking and voting are cheap compared with coverage.
So the budget k itself costs almost nothing.
The cost depends on the number of candidates whose coverage we compute.
Section 6.5 gives the measurements.

## 4. Experimental protocol

The table below summarises the protocol.
The reasons for each choice follow under the table.

| Item | Choice |
| --- | --- |
| Split | stratified, 70% train / 30% test, `StratifiedShuffleSplit(random_state=42)` |
| Fixed split | split 0: 960 training objects (533 / 427), 412 test objects (229 / 183) |
| Repetitions | the 10 splits of the same generator |
| Summary statistics | mean, standard deviation and 95% t-interval |
| Main metric | F1 of class 1 |
| Other metrics | accuracy, precision, recall |
| Budgets | k = 1, 3, 5, 10 |
| Choosing metric, strategy, k | pooled F1 over 5 stratified inner folds of the training part |
| Reference vote of all candidates | its metric (the vote weights) chosen in the same way, on the same inner folds |
| Baselines | kNN, logistic regression, RBF SVM, decision tree, random forest, XGBoost |
| Preprocessing | raw values for the lazy classifier and trees, standardisation for kNN, logistic regression, SVM |
| Seeds | every random number derives from `SEED = 42` (`src/config.py`) |

Reasons and details:

- **Split.** The task requires a stratified split. Stratification keeps the class shares.
- **Fixed split.** It is the single required run. It is identical for every model.
- **Repetitions.** The ten splits show how sensitive the reported scores are to the train/test partition.
- **Main metric.** The task requires F1, accuracy, precision and recall.
- **Budgets.** The task requires these values. They also span "one rule" to "a short list that a person can still read".
- **Choosing metric, strategy and k.** Pooled F1 means one F1 computed over the predictions of all 5 inner folds together. The inner folds use `StratifiedKFold(shuffle=True, random_state=42)`. Ties go to the smaller k, then to the strategy order of section 3.5, then to the metric order of section 3.4. The test part is never used to choose anything.
- **Reference vote of all candidates.** The strategy `all` is a reference, not a top-k choice, so it has its own validation scope (`unpruned` in `lazy_validated.csv`). For every split we choose its metric by the same pooled F1 on the same 5 inner folds, with the same tie-break by metric order. `lazy_topk_vs_unpruned.csv` puts this validated vote next to the validated top-k choice for every split.
- **Baselines.** We tuned every baseline on the same inner folds with the same F1 scorer. There is one difference: `GridSearchCV` takes the mean of the F1 values of the 5 folds, while the lazy choice uses the pooled F1. Otherwise the comparison is fair: same splits, labels and metric.
- **Preprocessing.** For kNN, logistic regression and the SVM, the standardisation is fitted on training rows inside a pipeline. Interval patterns and tree splits do not change under monotone rescaling. Distance-based models do.
- **Seeds.** Reruns give byte-identical tables (`results/MANIFEST.sha256`).

Predictive performance is reported on the outer test splits. Inner-fold scores are identified explicitly where they are used for model selection.
Some tables show a quantity for a whole range of settings, for example F1 for every k or for every constraint value.
Such a table is a sensitivity analysis.
We report the setting chosen by inner validation separately.
Only that setting is presented as a validated choice.

## 5. Results on the banknote data

The source tables are `results/banknote/lazy_grid_splits.csv` (every configuration, every split) and `lazy_grid_summary.csv` (mean, standard deviation, 95% interval, fixed-split values).
Further tables are `lazy_validated*.csv` and `baselines_summary.csv`.
The script is `experiments/e03_lazy_grid.py`.

### 5.1 The required run on the fixed split

We ran the initial version and the baselines on the fixed split.
It has 412 test objects, and we generate 949 candidates per query.
The table below shows the test scores.
"Retained" is the number of candidates that vote.

| Model | k | F1 | Accuracy | Precision | Recall | Retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lazy, `precision` / shared | 1 | 0.9692 | 0.9733 | 0.9943 | 0.9454 | 1 |
| lazy, `precision` / shared | 3 | 0.9861 | 0.9879 | 1.0000 | 0.9727 | 3 |
| lazy, `precision` / shared | 5 | 0.9861 | 0.9879 | 1.0000 | 0.9727 | 5 |
| lazy, `precision` / shared | 10 | 0.9833 | 0.9854 | 1.0000 | 0.9672 | 10 |
| lazy, `qw_precision` / shared | 1, 3, 5, 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | k |
| lazy, `graded_hypothesis` / shared | 1, 3, 5, 10 | 0.9890 | 0.9903 | 1.0000 | 0.9781 | k |
| kNN | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | |
| logistic regression | | 0.9892 | 0.9903 | 0.9786 | 1.0000 | |
| SVM (RBF) | | 1.0000 | 1.0000 | 1.0000 | 1.0000 | |
| decision tree | | 0.9864 | 0.9879 | 0.9785 | 0.9945 | |
| random forest | | 0.9946 | 0.9951 | 0.9892 | 1.0000 | |
| XGBoost | | 0.9973 | 0.9976 | 0.9946 | 1.0000 | |

`precision` and `qw_precision` with the shared strategy form the *initial version* (the basic solution).
We observe that the best lazy configuration, kNN and the SVM make no error at all on this split.
So a single split cannot rank them.
One misclassified object changes F1 by about 0.003.
We conclude that the comparisons must use the 10 splits, which we do below.

### 5.2 F1 as a function of k, over 10 splits

We ran every metric with the shared strategy on the 10 splits.
The table below shows the mean test F1.
The column "all" keeps every candidate (947 on average over 10 splits) and is the unpruned reference, with the vote weights of the same metric.
For every entry above 0.97, the standard deviation over splits is between 0.002 and 0.011.

| Ranking metric | k = 1 | k = 3 | k = 5 | k = 10 | all |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qw_precision` | 0.9986 | 0.9986 | 0.9986 | 0.9976 | 0.9717 |
| `locality` | 0.9986 | 0.9976 | 0.9970 | 0.9916 | 0.8632 |
| `graded_hypothesis` (own, m = 2) | 0.9909 | 0.9917 | 0.9920 | 0.9920 | 0.9951 |
| `qwp_log_support` | 0.9854 | 0.9881 | 0.9887 | 0.9887 | 0.9978 |
| `proximity` | 0.9819 | 0.9810 | 0.9810 | 0.9822 | 0.9906 |
| `certainty` | 0.9758 | 0.9834 | 0.9832 | 0.9817 | 0.9933 |
| `wilson` | 0.9755 | 0.9834 | 0.9843 | 0.9823 | 0.9970 |
| `laplace` | 0.9755 | 0.9832 | 0.9832 | 0.9815 | 0.9943 |
| `precision` | 0.9752 | 0.9826 | 0.9821 | 0.9809 | 0.9843 |
| `wracc` | 0.8530 | 0.8395 | 0.8428 | 0.8535 | 0.9676 |
| `lift` | 0.6151 | 0.6152 | 0.6152 | 0.6154 | 0.9224 |
| `support` | 0.3663 | 0.3468 | 0.3442 | 0.3526 | 0.4856 |
| random top-k, `qw_precision` weights | 0.4498 | 0.5776 | 0.6289 | 0.6988 | |
| random top-k, `graded_hypothesis` weights | 0.4498 | 0.7382 | 0.8105 | 0.8866 | |

We also have reference points without ranking.
The accepted-share vote reaches 0.9896.
The classical lazy rule reaches 0.0311, because it leaves 95.9% of the test objects unclassified (section 6.2).
The best baselines are the SVM (1.0000), kNN (0.9984 +/- 0.0023) and XGBoost (0.9967 +/- 0.0034).

The first figure shows F1 against k for each selection strategy.

![Banknote: F1 against k by selection strategy](reports/figures/lazy_banknote_f1_vs_k_strategies.png)

The second figure shows F1 against k for every ranking metric.

![Banknote: F1 against k for every ranking metric](reports/figures/lazy_banknote_f1_vs_k_metrics.png)

We can observe five things in the table:

1. **A handful of ranked candidates is enough.** With `qw_precision`, one to five retained candidates out of about 947 give F1 0.9986 (accuracy 0.9988, recall 1.0000). Ten candidates give 0.9976. For these metrics, count voting and score-weighted voting give the same F1 to four decimals (`lazy_vote_ablation.csv`).
2. **The two local metrics favour the top-k procedure.** For `qw_precision` and `locality`, the shared top-k vote outperforms the all-candidate vote at the same metric. For the other ten metrics, the all-candidate vote exceeds the best shared top-k score. Two things change in this comparison: the retained set and the class normalization of the vote (section 3.6).
3. **The ranking, not the pruning, explains the result.** Random top-k with the same vote weights scores 0.45 at k = 1 and at most 0.89 at k = 10.
4. **k matters little here.** For every metric above 0.97, the differences between k = 1, 3 and 5 are within the split noise. The ordering of k is the least reproducible ordering in the whole study (section 6.7).
5. **Some metrics are unsuitable in a shared pool.** `support` ignores opposers, and `lift` favours the rarer class at equal purity. Section 6.10 measures these two causes. `wracc` prefers large impure boxes, as the table in section 6.3 shows.

A small ranked set and the validated all-candidate vote both achieved high banknote F1. Section 5.6 gives their paired results.

### 5.3 Shared pool versus per-class pools and the other strategies

We compared all selection strategies with two metrics over the 10 splits.
The two tables below show the mean test F1, first for `qw_precision` and then for `graded_hypothesis`.
`per_class` retains 2k candidates, and `all` retains 947 on average.
`two_stage` computes coverage for 40 boxes only, and `random` averages 20 draws.

| Strategy, `qw_precision` | k = 1 | k = 3 | k = 5 | k = 10 |
| --- | ---: | ---: | ---: | ---: |
| `shared` | 0.9986 | 0.9986 | 0.9986 | 0.9976 |
| `per_class` | 0.9986 | 0.9986 | 0.9986 | 0.9981 |
| `per_class_split` | 0.9986 | 0.9986 | 0.9986 | 0.9986 |
| `two_stage` | 0.9986 | 0.9986 | 0.9986 | 0.9976 |
| `class_normalized` | 0.4568 | 0.4460 | 0.4343 | 0.4259 |
| `random` | 0.4498 | 0.5776 | 0.6289 | 0.6988 |
| `all` | 0.9717 | | | |

| Strategy, `graded_hypothesis` | k = 1 | k = 3 | k = 5 | k = 10 |
| --- | ---: | ---: | ---: | ---: |
| `shared` | 0.9909 | 0.9917 | 0.9920 | 0.9920 |
| `per_class` | 0.9909 | 0.9915 | 0.9917 | 0.9920 |
| `per_class_split` | 0.9909 | 0.9917 | 0.9920 | 0.9917 |
| `two_stage` | 0.6473 | 0.7328 | 0.8029 | 0.9487 |
| `class_normalized` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `random` | 0.4498 | 0.7382 | 0.8105 | 0.8866 |
| `all` | 0.9951 | | | |

The row `all` has one value, because it does not depend on k.

We make three observations:

- **Shared and per-class pools gave similar banknote F1.** With `qw_precision`, both scored 0.9986 at k = 1, 3 and 5. At k = 10 they scored 0.9976 and 0.9981, respectively. Per-class selection retains twice as many boxes. On transfusion the observed differences were at most 0.027 F1, and validation selected `per_class` in three of ten splits.
- **Two-stage selection is as good as the shared pool when the metric is local, and much cheaper** (section 6.5). With an evidence-seeking metric it fails at small k. The reason is that the locality shortlist removes exactly the large, well-supported boxes that such a metric looks for.
- **Class-normalised ranking is anti-predictive here.** This is a property of the idea, not a bug (section 6.10). Normalising scores inside each class removes the difference between the classes that the decision needs.

We conclude that no strategy is the only correct one. Three of them tie at the top, and the best choice depends on the metric and on the data.

### 5.4 Choosing metric, strategy and k without the test part

For every split we selected the configuration with the best pooled inner-fold F1 on the training part.
There are 240 combinations: 12 metrics, 5 selectable strategies and 4 budgets.
`random` and `all` are not eligible for this choice. The vote of all candidates is validated separately (section 4).
The choice was `locality` / `shared` / k = 1 in all 10 splits.
Across the ten splits, its mean test F1 was 0.9986 (SD 0.0023) and its mean accuracy was 0.9988.

This choice is a tie, and we do not present it as a winner.
Between 9 and 29 configurations (18.6 on average) reach the same best validation F1.
The fixed tie-break (smaller k, then strategy order, then metric order) picks `locality`.
Among the tied configurations is `qw_precision` / `shared` / k = 1.
It makes identical predictions on the fixed split.

What validation does establish is the family: a local metric with a small budget.
`locality` ignores labels altogether, so the validated classifier is in effect a nearest-box rule.
`qw_precision` adds purity.
It is the more defensible member of the tie: on the fixed split it retained no candidate with an opposer at any k, whereas `locality` did (section 6.3).
This is an observation on our data, not a guarantee. Precision times locality can rank a very narrow impure box above wider pure ones.

We conclude that validation reliably selects a local metric with a small k, but it cannot separate the tied members of that family.

### 5.5 Comparison with the baselines

We tuned all models on the same inner folds with the same F1 scorer (section 4) and tested them on the same 10 splits.
The table below shows the mean and standard deviation of the test F1.
The last column says what a user reads for one prediction, as a mean over the 10 splits.

| Model | F1 | +/- SD | Accuracy | What a user reads |
| --- | ---: | ---: | ---: | --- |
| SVM (RBF) | 1.0000 | 0.0000 | 1.0000 | about 67 support vectors, no rule |
| lazy, `qw_precision`, k = 1 to 5 | 0.9986 | 0.0023 | 0.9988 | 1 to 5 boxes of 4 intervals |
| lazy, validated choice | 0.9986 | 0.0023 | 0.9988 | 1 box |
| kNN | 0.9984 | 0.0023 | 0.9985 | the values of the k neighbours |
| XGBoost | 0.9967 | 0.0034 | 0.9971 | about 303 conditions, all trees |
| lazy, all candidates, validated metric | 0.9956 | 0.0050 | 0.9961 | about 947 boxes |
| lazy, `graded_hypothesis`, k = 5 | 0.9920 | 0.0040 | 0.9930 | 5 boxes |
| random forest | 0.9921 | 0.0062 | 0.9930 | about 447 conditions, all trees |
| lazy, accepted-share vote | 0.9896 | 0.0057 | 0.9908 | about 395 accepted candidates |
| logistic regression | 0.9894 | 0.0035 | 0.9905 | 5 coefficients |
| decision tree | 0.9803 | 0.0058 | 0.9825 | 4.6 conditions on one path |

The lazy top-k rows use the shared strategy. The accepted-share vote and the vote of all candidates use no ranking.

Mean F1 was 1.0000 for the SVM, 0.9986 for validated lazy top-k, 0.9984 for kNN and 0.9967 for XGBoost. The largest observed difference among these four was 0.0033. The ten test splits overlap (section 8.2), so we treat this as a descriptive comparison.

### 5.6 Answer to the research question for the banknote data

**Quality: yes.**
One to five ranked candidates out of about 947 keep the quality of the full candidate set.
We compared the validated top-k choice with the vote of all candidates whose metric was chosen on the same inner folds (`lazy_topk_vs_unpruned.csv`).
The top-k reaches 0.9986 (accuracy 0.9988) and the vote of all candidates 0.9956 (accuracy 0.9961).
The mean paired difference in F1 was +0.0030. Top-k scored higher on five splits, lower on two and tied on three. With `qw_precision` fixed, the shared top-k vote reached 0.9986 at k = 1, 3 and 5, while the class-normalized all-candidate vote reached 0.9717. The all-candidate vote divides each class total by its candidate count (section 3.6), so this gap reflects both selection and vote aggregation.
This top-k is at the level of the best baselines. The unranked accepted-share vote reaches 0.9896.
At matched budgets, both random-selection baselines in section 5.2 scored below the corresponding ranked method.

**Inspectable evidence: yes, but the kind of evidence depends on the metric.**
The most accurate metric among those fixed in advance gives the weakest evidence.
Under `qw_precision`, 94% of the retained candidates at k = 5 cover nothing but their own source object.
They have 1.09 supporters on average and no opposers.
The explanation then reads: "these five training notes are very close to the query and belong to class c".
This is a nearest-neighbour statement in the form of boxes.

Under our own metric with m = 2 fixed in advance, the five retained boxes are well-supported local rules.
Each has about 78 supporters and practically no opposers, although the query can lie outside the closure of their supporters (section 6.3).
The cost is 0.007 in F1 (0.9920).
Section 6.9 shows that this trade-off largely disappears when we choose the shrinkage parameter m (section 3.4) by inner validation instead of fixing it in advance.

<!-- pagebreak -->

## 6. Extensions

### 6.1 Two further datasets

We repeated the main experiment on the transfusion and breast cancer data (`results/transfusion/`, `results/wdbc/`).
Transfusion has 3 inputs and 23.8% positives. Breast cancer has 30 inputs.
The first table shows the mean test F1 over 10 splits for three metrics and for random top-k, all with the shared strategy.
Random top-k draws the same candidates for every metric and uses the vote weights of the metric named in the row.

| Configuration of the run | Dataset | k = 1 | k = 3 | k = 5 | k = 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| `qw_precision` | Transfusion | 0.3693 | 0.4030 | 0.3823 | 0.3710 |
| `qw_precision` | Breast cancer | 0.9343 | 0.9579 | 0.9554 | 0.9521 |
| `graded_hypothesis` | Transfusion | 0.3262 | 0.3389 | 0.3526 | 0.3627 |
| `graded_hypothesis` | Breast cancer | 0.4896 | 0.7179 | 0.7769 | 0.8583 |
| `wracc` | Transfusion | 0.4516 | 0.4511 | 0.4510 | 0.4548 |
| `wracc` | Breast cancer | 0.3327 | 0.4456 | 0.4785 | 0.5045 |
| random, `qw_precision` weights | Transfusion | 0.2570 | 0.1777 | 0.1223 | 0.0533 |
| random, `qw_precision` weights | Breast cancer | 0.3726 | 0.3396 | 0.3096 | 0.3508 |
| random, `graded_hypothesis` weights | Transfusion | 0.2570 | 0.3623 | 0.4003 | 0.4273 |
| random, `graded_hypothesis` weights | Breast cancer | 0.3726 | 0.3431 | 0.3132 | 0.3482 |
| random, `wracc` weights | Transfusion | 0.2570 | 0.3717 | 0.4113 | 0.4407 |
| random, `wracc` weights | Breast cancer | 0.3726 | 0.3431 | 0.4595 | 0.4355 |

The second table shows the validated top-k choice, the vote of all candidates with its metric validated in the same way, and the references without ranking.
We give the mean test F1 and the mean accuracy.
On transfusion the standard deviation of F1 over the 10 splits is 0.0507 for the top-k choice and 0.0429 for the vote of all candidates. On breast cancer it is 0.0143 and 0.0293.
The last row predicts the larger class for every object; its accuracy is the share of that class.

| Configuration | Transfusion F1 | Transfusion accuracy | Breast cancer F1 | Breast cancer accuracy |
| --- | ---: | ---: | ---: | ---: |
| Lazy top-k, validated choice | 0.4282 | 0.6049 | 0.9547 | 0.9667 |
| All candidates, validated metric | 0.4975 | 0.6818 | 0.9089 | 0.9374 |
| Classical rule | 0.1447 | 0.3858 | 0.0508 | 0.0503 |
| Accepted-share vote | 0.4100 | 0.6236 | 0.0850 | 0.0643 |
| Always the larger class | 0.0000 | 0.7620 | 0.0000 | 0.6274 |

On transfusion, validation chose 7 different top-k configurations over the 10 splits.
They use `wracc`, `certainty` or `locality`, mostly with k = 10.
The chosen strategies are `shared`, `per_class` and `two_stage` (`results/transfusion/lazy_validated.csv`).
For the vote of all candidates it chose `certainty` or `graded_hypothesis` (4 splits each) and `locality` (2 splits).
On breast cancer, validation chose `locality` with the shared or the per-class strategy and k = 3 or 5.
For the vote of all candidates it chose `locality` in 8 splits.

The next table shows the baselines on the same splits.
The standard deviations of F1 of the best baselines are 0.0694 (decision tree) and 0.0573 (kNN) on transfusion, and 0.0109 (logistic regression) and 0.0115 (SVM) on breast cancer.

| Baseline | Transfusion F1 | Transfusion accuracy | Breast cancer F1 | Breast cancer accuracy |
| --- | ---: | ---: | ---: | ---: |
| decision tree | 0.4284 | 0.7640 | 0.8967 | 0.9246 |
| kNN | 0.4250 | 0.7813 | 0.9511 | 0.9643 |
| SVM | 0.4115 | 0.7876 | 0.9585 | 0.9690 |
| random forest | 0.4112 | 0.7787 | 0.9450 | 0.9591 |
| XGBoost | 0.3887 | 0.7658 | 0.9540 | 0.9661 |
| logistic regression | 0.1729 | 0.7662 | 0.9665 | 0.9754 |

On transfusion the best baselines by F1 are the decision tree and kNN.
On breast cancer they are logistic regression and the SVM.

**Transfusion: pruning does not keep the quality here.**
Every model is weak on this data.
The classes overlap, and 31 descriptions occur with both labels.
The validated lazy top-k reaches the F1 of the best baselines (0.428 against 0.428 and 0.425).
But it gets there by predicting class 1 much more often: its recall is 0.646 and its precision 0.367.
Its accuracy (0.605 +/- 0.128) is below every baseline (0.764 to 0.788) and below the 0.762 of always predicting the larger class.
The validated vote of all candidates is better than the top-k in 9 of the 10 splits (0.498 against 0.428 F1, mean difference 0.069).
Its accuracy (0.682) is also below every baseline.
When the evidence is diffuse, a few candidates cannot summarise it.

The vote weights matter more than the ranking here.
`wracc` is the best top-k metric at every k (0.451 to 0.455).
At k = 10 on transfusion, mean F1 was 0.4407 for random selection with `wracc` weights and 0.4548 for ranked `wracc`.
A random top-10 with `certainty` weights (0.428) is even better than the ranked `certainty` top-10 (0.360).
So on transfusion the ranking adds little or nothing, and the vote weights do the work.
`wilson` and `qwp_log_support` have F1 0.000 at every k.
Validation is also unreliable on this data.
The chosen configuration changes from split to split.
On average it loses 0.065 F1 against the best configuration in hindsight (section 6.7).

**Breast cancer: the answer is yes for quality, and no for evidence.**
Local metrics with k = 3 reach 0.958.
This is between kNN (0.951) and logistic regression (0.967).
The validated top-k choice (0.955) is better than the validated vote of all candidates (0.909) in 9 of the 10 splits.
But in 30 dimensions, 99.4% of all candidates cover only their own source.
Purity and support therefore distinguish very few of the boxes in this 30-feature representation.
`locality`, `qw_precision` and `proximity` retain the same top-5 candidates (section 6.9).
The retained "rules" are 30 intervals around single training objects.
The classical rule and the accepted-share vote fail (F1 below 0.09).
Section 6.6 shows that restricting the description to a few features restores meaningful supporters and opposers.

We conclude that the banknote answer carries over for quality on breast cancer, but not for evidence. On transfusion it does not carry over: the vote of all candidates is better than the top-k, and both validated lazy choices are less accurate than every baseline.

### 6.2 Candidate classifiers versus strict formal hypotheses, in numbers

We counted the four kinds of candidates on all three datasets (`experiments/e10_hypotheses.py`).
The results are in `results/<dataset>/hypothesis_counts.csv` and `hypothesis_rules.csv`.
The table below shows shares of all candidates, as means over the test parts of the 10 splits.

| Share of all candidates | Banknote | Transfusion | Breast cancer |
| --- | ---: | ---: | ---: |
| unfalsified (fp = 0) | 58.4% | 10.1% | 99.65% |
| accepted (fp = 0, tp >= 2) | 41.8% | 7.9% | 0.28% |
| closed | 1.35% | 48.7% | 0% |
| strict hypothesis (accepted and closed) | 1.00% | 2.3% | 0% |
| cover only their own source | 16.8% | 2.3% | 99.37% |

**When can a candidate be closed?**
On banknote, a candidate can be closed only if training values coincide with the query in every feature where the source differs from the query.
We find the same pattern in all 10 splits.
Some test objects have at least one closed candidate or strict hypothesis.
These are exactly the test objects whose description equals a training object.
The data contain 24 duplicate rows.
These duplicate queries are 2.45% of the test objects, 10.1 per split (minimum 5, maximum 13).
Test objects that are not duplicates have no closed candidate in any split.
For duplicate queries, 54.9% of the candidates are closed.

Decisions that use strict hypotheses only answer 101 test objects over the 10 splits.
All 101 are duplicates, all are class 0, and all are answered correctly.
So the accuracy over all objects is 0.0245, and the F1 of class 1 is 0.
The classical rule on banknote answers 168 test objects over the 10 splits (101 of them duplicates), all correctly.

On transfusion, closed candidates do not need duplicates.
The reason is that the features have many tied values.
97.9% of the query feature values occur in the training part, and 37.4% of the test objects duplicate a training object.
Per split, 122.2 test objects that are not duplicates have a closed candidate, and 70.5 have a strict hypothesis.
On breast cancer there are no duplicate queries, no closed candidates and no strict hypotheses in any split.

We can observe three further points:

- **Accepted is not strict.** On banknote 41.8% of the candidates are accepted, but only 1.0% are strict hypotheses. Calling every accepted candidate a hypothesis would be wrong about 40 times out of 41. The typical accepted candidate is close to closed (median proximity 0.974), but it is not closed.
- **Unfalsified candidates of the wrong class are common.** On banknote, 27.5% of the wrong-class candidates have no opposers and 11.7% are accepted. As a result, both classes have accepted candidates for 95.9% of the test objects. The classical rule needs one-sided evidence, so it classifies only 4.1% of them (all correctly).
- **Decisions built on strict hypotheses alone are useless here.** On banknote they answer 2.45% of the queries (all correctly) and abstain on the rest.

The reason for the second point is geometric.
Take the box of q and s.
A training object lies in this box only if it is on the same side of q as s in every feature.
So a box built from a source of the wrong class can easily miss all neighbours of the query.

We conclude that the lazy candidate set is a set of local, query-shaped patterns with measured evidence, not a set of hypotheses.
It needs a ranking to resolve the contradictions that the classical rule cannot resolve.
`results/fixture/candidates_vs_hypotheses.md` shows the README fixture candidate by candidate (2 of 7 accepted, none closed).

### 6.3 Interpretability: what the retained candidates look like

The code is `experiments/e06_explanations.py`.
The worked examples are in four files:

- `results/banknote/explanations.md`: six test objects chosen by stated rules, two metrics fixed in advance (`qw_precision` and our own `graded_hypothesis`), k = 5, with a comparison of k = 1, 3, 5, 10;
- `results/fixture/explanation_query8.md`: the README example;
- `results/transfusion/explanation_examples.md` and `results/wdbc/explanation_examples.md`: examples for the two further datasets.

Statistics over the whole fixed-split test part are in `explanation_stats.csv`.

Every explanation shows the query, the predicted class and the strategy.
For each retained candidate it shows:

- its class and one interval per feature;
- tp, fp, precision, support, lift, locality, proximity and the final score;
- the identifiers of its supporters and opposers;
- its closure;
- two sentences in plain English.

**A worked prediction.** Test object 817 has true class 1.
Its values are variance = -2.588, skewness = 3.865, curtosis = -0.3336 and entropy = -1.28.

With `qw_precision` / shared / k = 5, the classifier predicts class 1 from five candidates of class 1.
The vote weights are 4.90 against 0.
The best candidate is built from training object 1366:

    variance in [-2.588, -2.41], skewness in [3.743, 3.865],
    curtosis in [-0.4022, -0.3336], entropy in [-1.295, -1.28]      class 1
    tp = 1, fp = 0, precision 1.000, support 0.0023, locality 0.9945, score 0.9945

In words: training note 1366 of class 1 differs from the query by less than 2% of the range of every feature.
No training note of class 0 lies in between.
The other four candidates say the same about notes 1122, 939, 878 and 996.
In four of the five candidates the only supporter is the source itself.
The candidate built from note 996 also contains note 1366.
None of the five candidates has an opposer.
The prediction is correct.

With `graded_hypothesis` (m = 2) / shared / k = 5, the same object is assigned class 0.
The best candidate is built from training object 701:

    variance in [-2.588, 5.591], skewness in [3.865, 10.46],
    curtosis in [-4.384, -0.3336], entropy in [-4.338, -1.28]       class 0
    tp = 76, fp = 0, precision 1.000, support 0.143,
    locality 0.676, proximity 0.981, score 0.956

In words: this is a wide box that covers 59% of the range of `variance`.
It contains 76 notes of class 0 and no note of class 1.
It is accepted, and it looks like strong evidence.
But the query sits on a corner of the box.
The bounding box of the 76 supporters starts at variance = -1.858, so it does not contain the query (variance = -2.588).
The candidate is not a hypothesis that covers the query, and the prediction is wrong.
The explanation makes the failure visible: all supporters lie on one side of the query.

**The six worked objects.** The rules pick the correct object of each class with the largest margin (358 and 804), the correct object with the smallest margin (95), the object misclassified by the most configurations (817, above), the object with the smallest margin whose retained candidates vote for both classes (1061), and the object whose retained candidates have the most opposers (1121).
Under `qw_precision` no object has a split vote, so the last two rules use `graded_hypothesis` at k = 5.
For object 1061, three retained candidates vote for class 0 and two for class 1 (margin 0.20), and the prediction is wrong.

**Supporters against opposers on banknote.** Object 1121 (true class 1) is the only worked object whose retained candidates have opposers.
Under `graded_hypothesis` at k = 5, all five retained candidates are wide boxes of class 1 with 105 to 129 supporters each.
Across the five boxes there are three distinct class-0 opposers. Each appears in every box, giving 15 box–opposer pairs.
The explanation names the feature on which the opposers differ most from the supporters: `curtosis`, with a mean of 6.62 for the opposers against -1.19 to -1.11 for the supporters of the five boxes.
So the three notes of class 0 lie in the high-curtosis part of the boxes, where the query also lies (curtosis 10.97).
The prediction is still correct, and so is the one of `qw_precision`, whose five candidates cover only their sources.

**Statistics over the whole test part.**
We computed the properties of the retained candidates for every test object of the fixed split, with the shared strategy.
The two tables below show the means.
The first table gives the evidence per retained candidate and the F1.
"Only source" is the share of retained candidates that cover no training object other than their source and exact copies of it.
A source with a duplicate row is therefore formally accepted, with two identical supporters. This is why a candidate can count as "only source" and as accepted at the same time.

| Ranking metric name | k | Supporters | Opposers | Only source | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qw_precision` | 1 | 1.02 | 0.000 | 100.0% | 1.0000 |
| `qw_precision` | 5 | 1.09 | 0.000 | 94.4% | 1.0000 |
| `qw_precision` | 10 | 1.14 | 0.000 | 90.1% | 1.0000 |
| `locality` | 5 | 1.09 | 0.007 | 94.4% | 0.9973 |
| `wilson` | 5 | 84.1 | 0.105 | 0.0% | 0.9861 |
| `graded_hypothesis` | 5 | 77.6 | 0.024 | 0.0% | 0.9890 |
| `wracc` | 5 | 129.4 | 17.9 | 0.0% | 0.8728 |

The second table gives the share of accepted candidates and strict hypotheses among the retained candidates, and their mean relative width.

| Ranking metric name | k | Accepted | Strict hypotheses | Mean relative width |
| --- | ---: | ---: | ---: | ---: |
| `qw_precision` | 1 | 1.5% | 1.2% | 0.011 |
| `qw_precision` | 5 | 6.1% | 2.8% | 0.019 |
| `qw_precision` | 10 | 10.1% | 3.0% | 0.027 |
| `locality` | 5 | 5.7% | 2.4% | 0.019 |
| `wilson` | 5 | 91.4% | 3.0% | 0.315 |
| `graded_hypothesis` | 5 | 98.1% | 3.2% | 0.299 |
| `wracc` | 5 | 31.2% | 0.0% | 0.376 |

With these results we can answer the interpretability questions of the task:

- *Is the explanation compact?* Yes in size: k boxes of four intervals. Whether it is informative depends on the metric (next point).
- *Does a metric prefer trivial local candidates?* `locality` and `qw_precision` do. At k = 1 every retained candidate covers only its source. A singleton candidate is still a useful explanation when it is very narrow and unfalsified. It then says: "a training object almost identical to the query has this class, and no object of the other class lies between them in every feature". It is not a rule and should not be presented as one.
- *How does the explanation change with k?* A larger k adds boxes to read without changing the decision. From k = 1 to k = 10 the F1 of `qw_precision` on the fixed split stays 1.0000. The share of predictions with unanimous retained candidates goes from 100% to 99.3%. The reader has ten boxes instead of one. More than ten rules would no longer be an explanation. The unpruned vote uses 949 on this split.
- *Which metric gives more useful explanations?* The evidence-seeking metrics (`wilson`, `graded_hypothesis`) retain boxes with 72 to 91 supporters and almost no opposers. `wracc` retains boxes with many opposers. The local metrics retain single objects. Section 6.9 identifies a setting that combines well-supported boxes with an F1 level with the best models.
- *Supporters versus opposers.* Each explanation lists both. It also states how the opposers differ from the supporters, that is, which feature separates them inside the box. On banknote, the retained candidates of the good metrics rarely have opposers (0.024 per candidate for `graded_hypothesis` at k = 5); object 1121 above shows such a case. On transfusion they do: `wracc` at k = 5 has 72 supporters and 66 opposers per candidate. The explanation then shows contradictory evidence rather than a clean rule. This matches the overlap of the classes in that data.

The explanations also have limits.
They are not causal.
A box is partly shaped by the query itself.
Vote weights are not probabilities.
The six worked objects illustrate the method, but they are not a sample from which we can estimate rates.

We can conclude that the explanations are always compact, but only evidence-seeking metrics turn them into rules with real support.

### 6.4 Explanation compactness and the trade-off with F1 and runtime

We measured explanation size, F1 and prediction time for the lazy classifier and the baselines (`experiments/e05_compactness.py`).
The results are in `results/<dataset>/tradeoff.csv` and `compactness.csv`.
The timings are in `results/runtime/tradeoff_timing.csv`.
We measured the sizes on the fixed split.

We count explanation size in conditions that a reader has to check:

- for the lazy classifier: retained candidates times features (one interval per feature);
- for trees: the conditions on the decision path;
- for forests and XGBoost: the conditions on the paths of all trees.

These counts use one interval condition per feature for the lazy model and one threshold comparison per tree split. An interval can have both a lower and an upper bound.
kNN (stored neighbour values), logistic regression (coefficients) and the SVM (support vectors) use other units.
We list them for completeness only.

The table below compares F1 over 10 splits, size and single-query time on banknote.
The time column gives one value for all four budgets of `qw_precision`, measured at k = 5.

| Model (banknote) | F1, 10 splits | Conditions per prediction, fixed split | Time per single prediction (ms) |
| --- | ---: | ---: | ---: |
| lazy top-k, `qw_precision`, k = 1 | 0.9986 | 4 | 0.464 |
| lazy top-k, `qw_precision`, k = 3 | 0.9986 | 12 | same |
| lazy top-k, `qw_precision`, k = 5 | 0.9986 | 20 | same |
| lazy top-k, `qw_precision`, k = 10 | 0.9976 | 40 | same |
| lazy top-k, `graded_hypothesis`, k = 5 | 0.9920 | 20 | 6.70 |
| lazy, all candidates, `qw_precision` / `graded_hypothesis` | 0.9717 / 0.9951 | 3796 | |
| lazy, accepted-share vote | 0.9896 | 1557 | |
| decision tree | 0.9803 | 4.7 | 0.050 |
| random forest (100 trees) | 0.9921 | 450 | 2.75 |
| XGBoost | 0.9967 | 310 | 0.078 |
| kNN | 0.9984 | (12 stored values) | 0.485 |

The figure below plots F1 against explanation size.

![Banknote: F1 against explanation size](reports/figures/tradeoff_banknote.png)

We observe the following:

- **Compactness.** A top-1 explanation has as many conditions as a decision-tree path (4 against 4.7 on the fixed split, 4.6 on average over 10 splits), at a clearly higher F1 (0.9986 against 0.9803). A top-5 explanation is 15 to 22 times shorter than what a forest or XGBoost uses for one prediction, at an equal or higher F1. Against the unpruned lazy vote the reduction is 190-fold (20 against 3796 conditions).
- **Runtime.** The lazy classifier does all its work at prediction time. With a local metric it needs about half a millisecond per query. This is more than a tree or XGBoost and less than a single call of the forest. Metrics that need the closure of every candidate (`proximity`, `graded_hypothesis`) cost about 7 ms per query. The budget k has no measurable effect on time.
- **The three-way trade-off.** On banknote, the lazy top-k classifier with a local metric is among the most accurate models. It is also the most compact rule-like model. Its costs are the prediction time and the trivial evidence (section 6.3).
- **Other datasets.** On breast cancer, a top-3 explanation needs 90 conditions (3 boxes of 30 intervals). A tree path needs 2.7 on the fixed split. The F1 is 0.958 against 0.897. On transfusion, the validated lazy choice and the tree have the same F1 (0.428), but the tree has the higher accuracy (0.764 against 0.605) and is far more compact (3.9 conditions on the fixed split).

We conclude that on banknote the lazy top-k classifier combines a top F1 with the most compact rule-like explanation. Its cost is a longer prediction time.

### 6.5 Faster coverage computation

We compared the three coverage backends on all three datasets (`experiments/e04_runtime.py`).
The results are in `results/runtime/*.csv` and `results/<dataset>/backend_agreement.csv`.
The three backends return identical supporter and opposer sets.
There are 0 mismatches over all compared candidates on all three datasets.

The table below shows the mean time per query on the fixed split, with the speed-up against the naive backend in brackets.
The last row gives the speed-up of the bitset backend against NumPy.
We timed the naive backend on 20 queries and the other backends on all test queries.

| Backend | Banknote | Transfusion | Breast cancer |
| --- | ---: | ---: | ---: |
| `naive` (ms per query) | 152.42 | 36.18 | 29.66 |
| `numpy` (ms per query) | 17.03 (8.5x) | 3.570 (10.3x) | 3.837 (7.4x) |
| `bitset` (ms per query) | 0.400 (371x) | 0.0827 (444x) | 0.987 (30.8x) |
| `bitset` speed-up against `numpy` | 42.6x | 43.1x | 3.9x |

We can observe four points:

- Coverage dominates the cost of the naive version, and the bitset index removes it as the bottleneck. Its advantage shrinks with the number of features, because it needs one intersection per feature.
- With `numpy`, the time grows with the number of candidate-object pairs, that is, quadratically in the training size. With `bitset` it grows roughly linearly in the measured range (120 to 960 objects), because fixed costs per candidate dominate. The log-log slopes in `scaling.csv` are about 2 and about 1. The work on machine words still grows as n^2 / 64.
- Once candidates are scored, ranking, selection and voting take about 0.06 ms per query, whatever k is. So runtime depends on the number of candidates whose coverage we compute, not on the budget.
- The second way to save time is to compute coverage for fewer candidates. Two-stage selection keeps 40 boxes. A width limit of 0.1, chosen by inner validation, keeps about 29 boxes. Both cut the prediction time by a factor of three to five. F1 on the fixed split is unchanged.

We can conclude that the bitset index makes coverage about 43 times faster than NumPy on banknote. The cost of the method depends on the number of boxes, not on k.

### 6.6 Constraints on the description

We studied three constraints on the description over the 10 splits (`experiments/e07_constraints.py`, `results/<dataset>/constraints_*.csv`):

- a width limit (`max_rel_width`): no interval may be wider than a given share of the feature range;
- a minimum support: a candidate needs at least a given number of supporters;
- a number of features l: the description uses only the l features with the largest ANOVA F statistic. We compute it on the training rows from which the candidates are built, never on validation or test rows.

For each constraint we chose the value on inner folds.
We then compare the test F1 of the chosen value with the unconstrained run.
The setting is the shared strategy with k = 1.
The two tables below show the mean test F1 over 10 splits as "validated / unconstrained", first for `qw_precision` and then for `graded_hypothesis`.

| Constraint, `qw_precision` | Banknote | Transfusion | Breast cancer |
| --- | --- | --- | --- |
| width limit | 0.9981 / 0.9986 | 0.3679 / 0.3693 | 0.9343 / 0.9343 |
| minimum support | 0.9986 / 0.9986 | 0.3635 / 0.3693 | 0.9343 / 0.9343 |
| number of features | 0.9986 / 0.9986 | 0.3693 / 0.3693 | 0.9316 / 0.9343 |

| Constraint, `graded_hypothesis` | Banknote | Transfusion | Breast cancer |
| --- | --- | --- | --- |
| width limit | 0.9975 / 0.9909 | 0.3829 / 0.3262 | 0.8662 / 0.4896 |
| minimum support | 0.9909 / 0.9909 | 0.3792 / 0.3262 | 0.4896 / 0.4896 |
| number of features | 0.9923 / 0.9909 | 0.4042 / 0.3262 | 0.9221 / 0.4896 |

The values chosen by inner validation were:

- width limit, `qw_precision`: 0.1 in 8 banknote splits and no limit in 2. On breast cancer no limit was chosen in all 10 splits.
- width limit, `graded_hypothesis`: 0.1 in all banknote splits. On breast cancer 0.3 was chosen in 8 splits and 0.5 in 2.
- minimum support: 1 in all splits on banknote and on breast cancer, for both metrics. On transfusion with `graded_hypothesis`, 10 was chosen in 8 splits.
- number of features, `qw_precision`: 4 or 3 on banknote. On transfusion always 3, which is all features.
- number of features, `graded_hypothesis`: on breast cancer 3 features in 6 splits, 2 in 3 and 5 in 1.

The minimum-support grid is 1, 2, 3, 5, 10, 20, 40.
The value 40 was never chosen.

**Sensitivity values.** The following numbers are not validated choices.
They show how the test F1 reacts to a fixed constraint value.

- Banknote, width 0.1: it leaves 28.8 candidates per query out of 946.6, and `qw_precision` keeps F1 0.9986.
- Banknote, width 0.1: the classical rule rises from 0.0311 to 0.9253. It still leaves 10.6% of the objects unclassified.
- Banknote, minimum support with `qw_precision`: F1 is 0.9940 with support 2 and 0.9776 with support 5.
- Banknote, number of features with `qw_precision`: F1 is 0.9995 with 3 features, 0.9286 with 2 and 0.7669 with 1.
- Breast cancer, width 0.1: 83.0% of the test objects have no candidate left (F1 0.039).
- Breast cancer, minimum support 2: 57.0% of the test objects have no eligible candidate (F1 0.101).

The next table shows the breast cancer data for each number of features l.
The second column is the share of candidates that cover only their source.
The other columns are mean test F1 values.

| l | Cover only their source | F1 for `qw_precision` | F1 for `graded_hypothesis` | Classical rule | Accepted-share vote |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 0.9937 | 0.9343 | 0.4896 | 0.0508 | 0.0850 |
| 20 | 0.8957 | 0.9403 | 0.1494 | 0.0285 | 0.1359 |
| 10 | 0.3383 | 0.9257 | 0.8641 | 0.5553 | 0.8928 |
| 5 | 0.1774 | 0.9031 | 0.9062 | 0.7145 | 0.9187 |
| 3 | 0.0788 | 0.8895 | 0.9231 | 0.8019 | 0.9232 |
| 2 | 0.0366 | 0.8851 | 0.9172 | 0.8443 | 0.9037 |

We can observe the following:

- **Width limits are mainly a cost saver** on banknote (section 6.5). They also repair the classical rule to some extent. With boxes limited to 10% of each range, its F1 rises from 0.0311 to 0.9253, because far, misleading candidates are no longer generated.
- **Short descriptions restore evidence in high dimensions.** On breast cancer, many candidates cover only their source. Their share falls from 99.4% with 30 features to 33.8% with 10 and 7.9% with 3. Then the rules that need supporters and opposers start to work. This is the interval analogue of limiting the length of an itemset.
- **A minimum support is not a free improvement.** It removes the trivial candidates on which the local metrics rely. On high-dimensional data it removes almost everything.

**A dip at 20 features.** On breast cancer the own metric (m = 2) has a dip at l = 20.
Its F1 is 0.4896 at l = 30, 0.1494 at l = 20 and 0.8641 at l = 10.
The source is `results/wdbc/constraints_features.csv`.
We checked how often the top-1 candidate belongs to the true class of the query.
As means over the 10 splits, this share is 63.2% at l = 30, 29.0% at l = 20 and 90.4% at l = 10.
Its mean number of supporters is 1.9, 10.9 and 61.4.
Accepted candidates are 0.28%, 4.07% and 25.85% of all candidates.
Of these accepted candidates, 15.3%, 25.7% and 85.6% belong to the true class.
So at l = 20 accepted boxes exist, but most of them are boxes of the wrong class built from far sources.
A metric that rewards support picks them.
`qw_precision` has no dip (0.9343, 0.9403, 0.9257).

Overall, constraints bring little on banknote except speed, but a short description is essential for evidence-based metrics in high dimensions.

### 6.7 Stability

We studied stability with `experiments/e08_stability.py`.
The results are in `results/<dataset>/stability_*.csv`.
We keep three different questions apart.

**Is the ranking of configurations reproducible across splits?**
Within each split we ranked the 12 metrics by test F1 (shared strategy, fixed k).
We then compared the 10 rankings with Kendall's W, a measure of agreement between rankings from 0 (none) to 1 (perfect).
The table below shows W for metrics, strategies and budgets.

| Kendall's W, ranking of | Banknote | Transfusion | Breast cancer |
| --- | ---: | ---: | ---: |
| 12 metrics, k = 1 | 0.91 | 0.87 | 0.92 |
| 12 metrics, k = 3 | 0.86 | 0.90 | 0.96 |
| 12 metrics, k = 5 | 0.89 | 0.81 | 0.98 |
| 12 metrics, k = 10 | 0.88 | 0.86 | 0.98 |
| 5 strategies | 0.91 | 0.77 | 0.89 |
| 4 budgets k | 0.49 | 0.28 | 0.64 |

For the strategies, W is the mean over metrics and k. For the budgets, it is the mean over metrics and strategies.

We can see that which metric is better is a stable property of the data (W between 0.81 and 0.98).
Which k is better is largely split noise.
W is a descriptive measure here.
Because the 10 splits overlap, they are not independent, so we do not report p-values for W.

**Does choosing on validation data work?**
On banknote and breast cancer, yes.
The Spearman correlation between inner-validation F1 and test F1 over the 240 selectable configurations is 0.98 and 0.94.
The validated choice loses 0.0005 and 0.008 F1 against the best configuration in hindsight.
On transfusion it works poorly: the correlation is 0.83, and the mean loss is 0.065.

**Are the retained candidates themselves reproducible?**
For 100 test objects of the fixed split, we subsampled the training part 20 times (80%, stratified).
We then compared the retained source objects between pairs of subsamples with the Jaccard overlap.
The results are in `results/<dataset>/stability_topk.csv`.
As a chance reference, we used random top-k on the same objects and subsamples.
Its raw Jaccard overlap is between 0.001 and 0.013, so overlap by chance is negligible.
The table below shows the overlap above chance.
Values separated by "/" are for k = 1, 3, 5 and 10.

| Overlap above chance | Banknote | Transfusion | Breast cancer |
| --- | --- | --- | --- |
| `locality` | 0.72 / 0.78 / 0.81 / 0.85 | 0.77 to 0.85 | 0.66 / 0.73 / 0.76 / 0.81 |
| `qw_precision` | almost the same as `locality` | 0.70 to 0.71 | same as `locality` |
| `graded_hypothesis` | 0.53 to 0.68 | 0.30 to 0.40 | 0.59 to 0.78 |

We find no uniform trend with k in the raw Jaccard overlap.
For example, banknote `locality` has a raw overlap of 0.67 at k = 1 and 0.59 at k = 5.

We also measured prediction stability: the share of test objects whose prediction is the same in all 20 subsamples.
It does not follow the candidate overlap:

- banknote: `qw_precision` 1.00 at every k, `graded_hypothesis` 0.96 to 0.97, `wracc` 0.78 to 0.81;
- transfusion: `graded_hypothesis` 0.72 to 0.78 against `locality` 0.61 to 0.71;
- breast cancer: `locality` 0.90 to 0.96.

A constant prediction is trivially stable.
For example, `wilson` on transfusion has stability 1.0 with F1 0.
So stability must be read together with F1.

We conclude that metric rankings are stable and budget rankings are not. Local metrics keep the most reproducible candidates, because the nearest sources of a query mostly survive subsampling.

### 6.8 Abstention

We added abstention with `experiments/e09_abstention.py`.
The results are in `results/<dataset>/abstention_*.csv`.
We chose the threshold on inner folds by a rule fixed in advance.
The rule takes the best F1 on answered objects among thresholds that keep at least 90% coverage.
We always report the abstention rate separately, and we never count abstentions as correct.

The table below shows `qw_precision` / shared / k = 5 with the margin criterion, as means over the 10 splits.

| Dataset | Abstention rate | Accuracy, answered objects | Accuracy without abstention | F1, all objects | F1 without abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| Banknote | 0.1% | 0.9988 | 0.9988 | 0.9986 | 0.9986 |
| Transfusion | 2.8% | 0.7719 | 0.7671 | 0.3695 | 0.3823 |
| Breast cancer | 6.1% | 0.9844 | 0.9673 | 0.9427 | 0.9554 |

We observe the following:

- **Banknote.** Abstention brings no gain. The classifier is already close to F1 = 1, and the retained candidates are almost always unanimous. The largest validated effect is for `graded_hypothesis` / per_class / k = 5. There, 6.3% abstentions raise the accuracy on answered objects from 0.9927 to 0.9983.
- **Breast cancer.** The margin criterion abstains on the right objects. The 6.1% of objects it refuses would have had an error rate of 30.7%, against 1.6% on the answered ones. Whether this is worth it depends on the relative cost of a refusal and an error. In positive-class F1 over all objects the classifier loses (0.9427 against 0.9554).
- **Transfusion.** There is no useful operating point. Low-margin objects are more often positives than the others. So refusing them raises accuracy and lowers F1.
- With k = 1 a single candidate votes. Its margin is 1 whenever its score is positive, so the margin criterion never abstains.
- The classical rule is itself an abstaining classifier. On banknote it abstains on 95.9% of the objects and is always right on the rest. On transfusion it abstains on 52.9%, with accuracy 0.819 on the rest. On breast cancer it abstains on 63.5% and is mostly wrong on the rest (accuracy 0.138), for the reason given in section 6.2.

We can conclude that abstention finds the uncertain objects on breast cancer, but it does not improve F1 over all objects in any useful way. The largest gain over all validated settings is 0.0008 (banknote, `qw_precision` / shared / k = 10, margin criterion).

### 6.9 The own ranking metric

We evaluated our own metric `graded_hypothesis` with `experiments/e11_own_metric.py`.
The results are in `results/<dataset>/own_metric_*.csv`.

**With m = 2 fixed in advance, the verdict is mixed to negative:**

- Banknote, top-k: F1 is 0.9909 to 0.9920. This is below `qw_precision` (0.9986) in 8 or 9 of the 10 splits at every k. The paired difference at k = 1 is -0.0077 (95% interval -0.0117 to -0.0038). But the metric is above both of its components at every k (`certainty` 0.9758 and `proximity` 0.9819 at k = 1). So the product is worth more than either factor.
- Banknote, all candidates: 0.9951. This is well above `qw_precision` (0.9717) and level with `wilson` (0.9970) and `certainty` (0.9933) within the split noise.
- Transfusion: as a vote of all candidates it gives 0.4917, level with `certainty` (0.4915), and validation picks one of these two in 8 of the 10 splits. As a top-k metric it is below `wracc` at every k.
- Breast cancer: it fails as a top-k metric (0.490 at k = 1 against 0.934 for `qw_precision`).

We measured the cause of the breast cancer failure.
At m = 2, a pure box with two supporters has certainty 1/2, compared with 1/3 for a box with one supporter. The final ranking also depends on proximity.
In 30 dimensions such two-supporter boxes are rare, wide and mostly of the wrong class.
On the fixed split the top-1 candidate is right for only 56% of the queries (63% on average over 10 splits, section 6.6).

**With m chosen by inner validation, the picture changes.**
We let m take the values 0, 1, 2, 4 and 8, and chose it per split on the training part only.
The table below compares m = 2, fixed in advance, with the validated m (shared strategy, mean test F1 over 10 splits).

| Own metric | k = 1 | k = 3 | k = 5 | k = 10 |
| --- | ---: | ---: | ---: | ---: |
| Banknote, m = 2 (fixed in advance) | 0.9909 | 0.9917 | 0.9920 | 0.9920 |
| Banknote, m validated (m = 0 in all 10 splits) | 0.9997 | 0.9995 | 0.9997 | 1.0000 |
| Breast cancer, m = 2 (fixed in advance) | 0.4896 | 0.7179 | 0.7769 | 0.8583 |
| Breast cancer, m validated (m = 0 in all 10 splits) | 0.9343 | 0.9579 | 0.9554 | 0.9521 |
| Transfusion, m = 2 (fixed in advance) | 0.3262 | 0.3389 | 0.3526 | 0.3627 |
| Transfusion, m validated (varies by split) | 0.3711 | 0.3694 | 0.3640 | 0.3996 |

Inner validation rejects the shrinkage on banknote and breast cancer in every split (m = 0 means no pseudo-count).
With m = 0 the metric is the plain certainty factor times proximity.
For a pure box, the score is then its proximity: how close the query is to the closed pattern of the supporters.
On banknote it reaches 0.9997 at k = 1.
The corresponding mean F1 values were 0.9986 for `qw_precision`, 0.9984 for kNN and 1.0000 for the SVM. Section 6.9 also reports the overlap between splits used to design and evaluate our metric.
It does not buy this accuracy with trivial evidence.

The next table shows the retained candidates on the fixed banknote split, with the shared strategy and k = 5.
The source is `results/banknote/own_metric_m_profile.csv`.
Supporters and opposers are counted per retained candidate. "Only source" is the share of candidates that cover only their source, and "Mean width" is the mean relative width.

| Ranking metric name | Supporters | Opposers | Only source | Accepted | Mean width | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| own, m = 0 | 43.78 | 0.000 | 3.2% | 96.8% | 0.243 | 1.0000 |
| own, m = 2 | 77.57 | 0.024 | 0.0% | 98.1% | 0.299 | 0.9903 |
| `qw_precision` | 1.09 | 0.000 | 94.4% | 6.1% | 0.019 | 1.0000 |

We can see that with m = 0 the retained boxes still have about 44 supporters each and no opposers.
Only 3.2% of them cover nothing but their source.

On breast cancer, the validated-m scores match those of `qw_precision` to four decimal places at all four budgets. Across all candidates, 99.37% cover only their source and 99.65% are pure (section 6.2). For a pure box at m = 0, certainty is 1, so its score equals proximity.
The gain on that data is a repair, not an improvement over `qw_precision`.

The value m = 2, fixed in advance, was therefore a poor default.
We state this openly rather than replacing the default after the fact.
The main grid of section 5 keeps m = 2.
We report the validated-m results as what they are: a hyper-parameter chosen on training data.

**Limitation.** We chose the functional form of the metric (certainty times proximity) by inner cross-validation on the training part of split 0.
That training part overlaps the test parts of splits 1 to 9.
So the 10-split means for the own metric are not fully independent of this design choice.
The test part of the fixed split was never used for it.

**Which metrics are redundant.**
We compared the candidate rankings of the metrics on 100 test queries (`metric_rank_correlation.csv`).
We used the Spearman correlation of the rankings and the overlap of the top-5 sets.

- `locality` and `qw_precision` retain almost the same top-5 on banknote (overlap 0.99).
- `certainty` and `laplace` are near-duplicates (Spearman 0.99).
- On breast cancer, `locality`, `qw_precision` and `proximity` coincide (top-5 overlap 1.0).
- On banknote, `proximity` carries different information from the other metrics (top-5 overlap with `graded_hypothesis` 0.17).

We conclude that the own metric with a validated m = 0 gives an F1 level with the best models on banknote together with well-supported evidence. The value m = 2, fixed in advance, was a poor default.

### 6.10 Why some metrics and strategies fail

For each negative result we measured a mechanism on the fixed split.
The numbers are in `results/<dataset>/failure_modes.csv`.

- **`class_normalized`.** Near a banknote query, 87% of the true class's candidates are pure, against 26% of the wrong class's. So inside the true class a pure candidate is ordinary, and inside the wrong class it is an outlier. For the own metric, the best z-score is 1.3 on average in the true class and 3.2 in the wrong class. In 98.5% of the queries the wrong class owns the best standardised score. Standardising per query inside each class removes the difference between the classes that carries the decision. Rank percentiles, the alternative named in the task, have the same defect, because the best candidate of every class gets the top percentile. We tried them first and abandoned them for that reason. The strategy stays in the code and in the tables as a negative result.
- **`lift` in a shared pool.** At equal purity the rarer class always has the higher lift. So the top-1 candidate belongs to the minority class for 100% of the banknote and breast cancer queries, and for 94% of the transfusion queries. `lift` is meaningful inside per-class pools, not across classes.
- **`support`.** It ignores opposers. Its top-1 box on banknote has opposers in 92% of the queries (83 on average), and it is right for 38% of them.
- **`two_stage` with evidence-seeking metrics.** On banknote, the locality shortlist cuts the supporters of the top-1 candidate from about 85 to about 3. F1 at k = 1 falls by 0.33 to 0.37 for `precision`, `wilson` and `graded_hypothesis`. On breast cancer and on transfusion, the same shortlist helps the own metric, because it removes the misleading wide boxes. The gain at k = 1 is 0.44 and 0.09 F1.

We conclude that each failure has a measurable cause in the geometry of the boxes or in the class priors, not in the implementation.

### 6.11 Extensions compared with the initial version

We compared the extensions with the initial version on each dataset. The main comparisons use the fixed split. The repetition row reports a ten-split mean (`experiments/e12_extensions.py`).
The results are in `results/<dataset>/extensions_vs_initial.csv`.
The full tables, with every k and all metrics, are in `results/<dataset>/extensions_vs_initial.md`.

The initial version uses the metrics `precision` and `qw_precision` with the shared strategy and the weighted vote.
It uses k = 1, 3, 5, 10 and the naive coverage backend.
For every extension, the reference row is `qw_precision` / shared at the same k.
Rows without a budget (for example the unranked references) are compared with k = 5.
Settings that depend on the data were chosen on the inner folds of the training part, never on the test part.

The table below shows each extension at k = 5.
Each cell gives the F1 of the extended version and, in brackets, its difference to the initial version.
For the extension "more than five ranking metrics" we show `locality` and `wracc`, two metrics that matter in sections 5 and 6.1.
For per-class pools we show both variants.

| Extension | Banknote | Transfusion | Breast cancer |
| --- | ---: | ---: | ---: |
| initial version: `qw_precision` / shared, k = 5 | 1.0000 | 0.4565 | 0.9516 |
| per-class pools: `per_class` | 1.0000 (+0.0000) | 0.4719 (+0.0154) | 0.9593 (+0.0077) |
| per-class pools: `per_class_split` | 1.0000 (+0.0000) | 0.4565 (+0.0000) | 0.9516 (+0.0000) |
| random top-k | 0.6254 (-0.3746) | 0.1372 (-0.3193) | 0.3003 (-0.6514) |
| more metrics: `locality` | 0.9973 (-0.0027) | 0.4828 (+0.0262) | 0.9516 (+0.0000) |
| more metrics: `wracc` | 0.8728 (-0.1272) | 0.4367 (-0.0198) | 0.4525 (-0.4991) |
| repetition: mean of 10 splits | 0.9986 (-0.0014) | 0.3823 (-0.0742) | 0.9554 (+0.0038) |
| faster coverage (bitset) | 1.0000 (+0.0000) | 0.4565 (+0.0000) | 0.9516 (+0.0000) |
| width limit | 1.0000 (+0.0000) | 0.4565 (+0.0000) | 0.9516 (+0.0000) |
| minimum support | 1.0000 (+0.0000) | 0.4524 (-0.0041) | 0.9516 (+0.0000) |
| number of features | 1.0000 (+0.0000) | 0.4565 (+0.0000) | 0.9593 (+0.0077) |
| own metric, m = 2 | 0.9890 (-0.0110) | 0.4419 (-0.0147) | 0.6822 (-0.2694) |
| own metric, m validated | 1.0000 (+0.0000) | 0.4884 (+0.0319) | 0.9516 (+0.0000) |
| abstention (margin) | 1.0000 (+0.0000) | 0.3614 (-0.0951) | 0.9244 (-0.0272) |
| two-stage selection | 1.0000 (+0.0000) | 0.4731 (+0.0166) | 0.9516 (+0.0000) |
| class-normalised ranking | 0.3776 (-0.6224) | 0.2486 (-0.2079) | 0.0976 (-0.8541) |
| unranked: all candidates, `qw_precision` weights | 0.9650 (-0.0350) | 0.2258 (-0.2307) | 0.8870 (-0.0647) |
| unranked: classical rule | 0.0216 (-0.9784) | 0.1538 (-0.3027) | 0.0230 (-0.9286) |
| unranked: accepted-share vote | 0.9945 (-0.0055) | 0.4421 (-0.0144) | 0.0217 (-0.9299) |

The next table gives the setting chosen for banknote / transfusion / breast cancer.
These values were chosen on the inner folds of the training part of split 0.

| Extension | Setting chosen |
| --- | --- |
| width limit | 0.1 / 0.5 / none |
| minimum support | 1 / 2 / 1 |
| number of features | 3 / 3 / 20 |
| own metric, m = 2 | fixed |
| own metric, m validated | 0 / 8 / 0 |
| abstention (margin) | 0.65 / 0.2 / 0.6 |

Notes on the table:

- The setting "fixed" for the own metric with m = 2 means that we set m in advance and did not choose it.
- The row "repetition" compares the mean over 10 splits with the fixed split, so it is not a comparison on the same split. It shows how typical the fixed split is.
- With abstention, abstained objects count as errors. The abstention rate on the fixed split is 0% on banknote, 10.7% on transfusion and 7.6% on breast cancer.
- The classical rule leaves 95.9%, 53.3% and 59.1% of the test objects unclassified. The accepted-share vote abstains on 20.4% of the transfusion objects and 55.6% of the breast cancer objects.
- Some extensions have no F1 value: the F1-versus-k figures, the worked explanations, the compactness comparison, the other datasets and the stability study. The full tables list them with their evidence files.

On banknote the reference row of the initial version (`qw_precision`, shared pool) already has F1 1.0000 on the fixed split at every k.
So no extension can improve F1 there.
As we can see, the extensions tie or lose in F1 on banknote.
We measure their value in other ways:
runtime (section 6.5), quality of the evidence (sections 6.3 and 6.9), abstention (section 6.8) and the 10-split results (sections 5 and 6.1).
On transfusion, per-class pools, two-stage selection, `locality` and the metric with validated m gained 0.015 to 0.032 F1 on the fixed split. On breast cancer, the per-class pool and the 20-feature constraint each gained about 0.008 F1 on that split.

The initial banknote model achieved F1 1.0000 on the fixed split. The other datasets showed both gains and losses, depending on the extension.

## 7. Questions about the method and results

**1. What is a candidate classifier in Lazy FCA?**
It is a pair `z(q, s, c) = (meet(delta(q), delta(s)), c)`.
The first part is the most specific description shared by the query q and one training object s of class c.
The second part is that class.
With interval descriptions it is the smallest box that contains q and s.
It is generated only when the query arrives, and it covers the query by construction.
We judge it by the training objects it covers: supporters of class c (tp) and opposers of other classes (fp).
Code: `src/candidate_generation.py`.

**2. How does a candidate classifier differ from a formal hypothesis?**
A strict hypothesis for class c is a pattern that is closed in the class-c context and covers no object of another class.
To classify q it must also cover q.
A candidate need not be pure and need not be closed.
In this report we keep three levels apart:

- unfalsified: fp = 0;
- accepted: fp = 0 and tp >= 2, the rule of the task's fixture;
- strict hypothesis: accepted and closed.

On banknote, 41.8% of the candidates are accepted and 1.0% are strict hypotheses (section 6.2).

**3. Which description types can be used in pattern structures?**
Any set of descriptions with a meet that is idempotent, commutative and associative.
Examples:

- sets of binary attributes, tags or tokens (meet = intersection);
- numerical vectors as interval vectors (meet = smallest enclosing box, used here);
- sequences (common subsequences or n-grams);
- graphs (common subgraphs, or projections such as paths);
- products of these, with a meet per component.

`src/pattern_structure.py` implements the interval structure and the attribute-set structure behind one interface.
Candidate generation has a generic path that works with any meet.
The experiments use intervals only.

**4. How does a shared candidate pool differ from per-class pools?**
A shared pool ranks all candidates together and keeps the best k, so one class can take every place.
Per-class pools keep the best k of each class, so every class takes part in the vote.
Per-class pools retain more candidates for the same k (2k here).
They make sure that a minority class keeps its candidates in the vote.
A shared pool is more compact.
On banknote the two give the same F1 at k = 1, 3 and 5 (0.9986 with `qw_precision`). At k = 10 the shared pool reaches 0.9976 and the per-class pools 0.9981.
On transfusion, observed mean F1 differences between the two pools were at most 0.027 (section 5.3).
Neither is the correct strategy in general (section 5.3).

**5. Why is random top-k a useful baseline?**
It keeps the same number of candidates and the same vote, but removes the ranking.
If it did as well as ranked top-k, the result would be due to the size of the retained set and not to the metric.
On banknote, random selection with `qw_precision` weights scored 0.4498 to 0.6988, compared with 0.9976 to 0.9986 for the ranked shared vote over the same budgets (section 5.2).
On transfusion at k = 10, random selection using `wracc` weights achieved F1 0.4407 versus 0.4548 with ranked selection. The weighting retained much of its predictive value even after random selection.

**6. How does interpretability change as k increases?**
The reader gets more boxes for the same decision.
On banknote, F1 does not improve from k = 1 to k = 10.
Meanwhile the explanation grows from 4 to 40 conditions, and the retained candidates stop being unanimous in 0.7% of the predictions.
With the unpruned vote it grows to 3796 conditions.
More candidates are useful only where one candidate is unreliable.
On breast cancer, k = 3 is better than k = 1 (0.958 against 0.934).
See section 6.3.

**7. Which ranking metrics are suitable for imbalanced datasets?**
Metrics that compare the purity of a candidate with the class prior, instead of using purity raw.
These are weighted relative accuracy, the certainty factor (and our own metric built on it), and lift inside per-class pools.
Our transfusion results (23.8% positives) support this only in part.
`wracc` is the only prior-aware metric that wins as a top-k metric: it is the best top-k metric at every k (0.45).
`certainty` and our own metric help only in the vote of all candidates (0.49). As top-k metrics they reach only 0.32 to 0.36.
Raw `precision` reaches 0.29 to 0.31.
`wilson` and `qwp_log_support` score F1 0.000, because their best candidates are always large boxes of the majority class.
On the fixed transfusion split, the top-ranked `lift` candidate came from the minority class for 94% of queries (section 6.10).
The evaluation metric matters as well.
On transfusion, the baselines have accuracy 0.76 to 0.79 with F1 0.17 to 0.43, and always predicting the larger class already gives accuracy 0.76.
Our validated lazy classifier has the F1 of the best baselines (0.43), but its accuracy is only 0.60.
So F1 and accuracy must be read together.

**8. What does fp = 0 mean for a candidate?**
No training object of another class lies in its box.
So the candidate is not contradicted by the training data.
It does not mean three other things:

- that the candidate is reliable: a box that covers only its own source has fp = 0 trivially. This is the case for 99.4% of the candidates on breast cancer;
- that it is a formal hypothesis: it need not be closed;
- that its class is the true one: 27.5% of the wrong-class candidates on banknote have fp = 0.

**9. When can a singleton candidate be a useful explanation?**
When its box is narrow and unfalsified.
It then says that a training object almost identical to the query has class c.
No opposite-class training point lies inside the coordinatewise box spanned by the query and its source.
On banknote these nearest-source explanations accompany the high F1 of `qw_precision` (sections 5.2 and 6.3).
It is not useful when the box is wide.
The single supporter is then far away, and the absence of opposers means little, as in 30 dimensions.
A single distinct source description provides one example of the predicted class. Any duplicate rows should be identified when reporting its support.

**10. How can you test ranking stability?**
We used three ways, all in section 6.7:

- rank the configurations within each of several train/test splits, and measure the agreement of the rankings (Kendall's W, Spearman correlation);
- compare the ranking on validation data with the ranking on test data, to see whether selection generalises;
- resample the training set for fixed queries, and compare the retained candidates and the predictions. For the candidates we use the Jaccard overlap of their source objects, against the overlap of random top-k.

## 8. Design choices and limitations

### 8.1 Summary of the design choices

The table below lists our design choices in short form.
The practical reason for each choice follows under the table.

| Choice | What we chose |
| --- | --- |
| Dataset | banknote (required); transfusion and breast cancer as extensions |
| Description language | interval vectors, meet = smallest enclosing box, exact bounds |
| Missing values | none occur; the loader and the classifier refuse them |
| Evaluation metric | F1 of class 1, with accuracy, precision and recall |
| Ranking metrics | 12, from four families, including one own metric |
| Budget k | 1, 3, 5, 10; "all" as the unpruned reference, with its metric validated |
| Top-k strategy | shared pool in the initial version; five alternatives and random |
| Vote | score-weighted; count vote as an ablation; deterministic ties |
| Baselines | kNN, logistic regression, SVM (RBF), decision tree, random forest, XGBoost |
| Interpretability | per-prediction explanations; statistics over the test part; size in conditions |

Practical reasons:

- **Dataset.** The two additions vary what banknote lacks. Transfusion adds class imbalance and overlap. Breast cancer (Wisconsin diagnostic) adds many features. All three are numerical, so the same description language applies.
- **Description language.** Intervals are prescribed for the required run. Exact bounds, without discretisation, keep the candidate a pure function of q and s and need no binning parameter.
- **Missing values.** We do not impute, because an imputed value would silently change every box that contains it. A missing feature could be modelled as the unbounded interval. We note this but did not implement it.
- **Evaluation metric.** F1 is the main metric of the task. Class 1 is the minority class in all three datasets, so F1 is sensitive where accuracy is not.
- **Ranking metrics.** The four families are purity, size, locality and combinations. They fail in different ways, and the comparison needs at least one member of each.
- **Budget k.** The task requires these values. When we report a single value, we choose it per split by inner validation. k is never chosen on the test part.
- **Top-k strategy.** The task asks for a comparison, and we assume no strategy to be correct. The alternatives are per-class, per-class split, two-stage and class-normalised selection.
- **Vote.** Weighted voting lets a strong candidate outvote two weak ones. The ablation shows that this changes nothing for the main metrics on banknote.
- **Baselines.** This is the recommended list. All baselines use the same splits, labels and F1. We tuned their hyper-parameters on the same inner folds, with the mean of the fold F1 values (`GridSearchCV`) instead of the pooled F1 of the lazy choice. Only kNN, logistic regression and the SVM are scaled, inside the pipeline.
- **Interpretability.** A few hand-picked examples can give a wrong picture. So the rates come from the whole test part, and we chose the examples by stated rules.

### 8.2 Limitations

- **Banknote is almost perfectly separable.** On the fixed split, changing one prediction near perfect classification moves F1 by about 0.003. This gives a scale for interpreting small differences. It does not establish a statistical equivalence margin.
- **The splits overlap.** The split-wise SD describes variation across repeated partitions. The t-intervals treat split scores as independent and should be read as descriptive. Exact training descriptions reappear in 2.45% of banknote test rows on average (section 6.2), so the reported scores include predictions on previously seen descriptions.
- **Validation ties.** The validated choice on banknote is one of many tied configurations. The fixed tie-break determines it (section 5.4).
- **The own metric.** We chose its form on the training part of split 0. Its shrinkage m = 2, fixed in advance, turned out to be a poor default (section 6.9).
- **Timings.** They come from one machine and one run, single-threaded. They change from run to run. The lazy classifier is Python with NumPy, while the baselines are compiled libraries. For this reason the timing files are excluded from the checksum manifest.
- **Only interval descriptions were evaluated.** The attribute-set structure is implemented and tested, but we did not use it in an experiment. Sequences, graphs and mixed descriptions are not implemented.
- **Exact interval bounds make closed candidates rare.** Take every feature in which the source differs from the query. A candidate is closed only if some training values coincide with the query in all these features. So the strict-hypothesis statistics of section 6.2 are specific to continuous data without discretisation.
- **Class-normalised ranking** is reported as a negative result. We found no variant of it that works.

## 9. Where each requirement is demonstrated

The first table maps the assessment criteria of `README.md` to code and evidence.

| Criterion | Code |
| --- | --- |
| 1. Descriptions and a meet | `src/descriptions.py`, `src/pattern_structure.py` |
| 2. Lazy generation of candidates | `src/candidate_generation.py`, `src/lazy_classifier.py` |
| 3. Candidate versus strict hypothesis | `CandidateSet` in `src/candidate_generation.py` |
| 4. Supporters and opposers | coverage backends in `src/candidate_generation.py` |
| 5. Interestingness measures | `src/ranking_metrics.py` (12 metrics) |
| 6. Comparison of top-k strategies | `src/topk_selection.py` (7 strategies) |
| 7. F1, runtime and compactness | `experiments/e04_runtime.py`, `e05_compactness.py` |

The next table gives the evidence for each criterion.

| Criterion | Evidence |
| --- | --- |
| 1 | section 3.1; `tests/test_core.py` (meet laws), `tests/test_review_theory.py` |
| 2 | section 3.2; `tests/test_reference_fixture.py`, `tests/test_review_oracle.py` |
| 3 | sections 3.3 and 6.2; `results/<dataset>/hypothesis_counts.csv`; `results/fixture/candidates_vs_hypotheses.md` |
| 4 | fixture test; `results/banknote/explanations.md`; `backend_agreement.csv` |
| 5 | sections 3.4 and 5.2; `lazy_grid_summary.csv` |
| 6 | sections 5.3 and 5.6; `lazy_grid_summary.csv`, `lazy_topk_vs_unpruned.csv`, figure `lazy_banknote_f1_vs_k_strategies.png` |
| 7 | sections 6.4 and 6.5; `tradeoff.csv`, `results/runtime/*.csv`, figure `tradeoff_banknote.png` |

Notes on the table:

- For criterion 2, `tests/test_reference_fixture.py` asserts the task's fixture (7 candidates for query 8) with the production code. `tests/test_review_oracle.py` compares the code with a brute-force implementation.
- For criterion 3, the methods are `CandidateSet.unfalsified`, `accepted`, `closed` and `strict_hypothesis`.
- For criterion 4, every explanation lists both supporters and opposers.

The next table maps the basic checklist.

| Item | Where |
| --- | --- |
| Load banknote, record the source | `src/data.py` (UCI id 267, DOI, pinned SHA-256 checksums); section 2.1; `data/raw/` |
| Inputs, interval representation, F1 label | sections 2.1 and 3.1 |
| EDA | `experiments/e01_eda.py`, `notebooks/01_eda.ipynb`, `results/banknote/eda_*.csv`, section 2.1 |
| Train/test split with fixed `random_state` | `src/data.py` (`fixed_split`, `repeated_splits`), section 4 |
| Meet operation | `src/pattern_structure.py` |
| Local candidate generation | `src/candidate_generation.py` |
| At least two ranking metrics | `precision` and `qw_precision` in the initial version; 12 in total |
| At least one top-k strategy | `shared` in the initial version; 7 in total |
| k = 1, 3, 5, 10 | sections 5.1 and 5.2 |
| Baselines | `src/baselines.py`, `experiments/e02_baselines.py`, `notebooks/02_baselines.ipynb`, section 5.5 |
| `REPORT.md`, `PRESENTATION.md` | repository root; PDF versions in `reports/` |

The next table maps the good checklist.

| Item | Where |
| --- | --- |
| Shared versus per-class pools | section 5.3 |
| Random top-k | sections 5.2 and 5.3 (20 draws per split) |
| At least five ranking metrics | 12, section 3.4 |
| Several train/test splits | 10 stratified splits, section 4 |
| F1 as a function of k | figures `reports/figures/lazy_<dataset>_f1_vs_k_*.png` |
| 3 to 5 explained test objects | section 6.3, `results/banknote/explanations.md` (6 objects) |
| Compactness against tree, kNN, forest, XGBoost | section 6.4 |

The next table maps the excellent checklist.

| Item | Where |
| --- | --- |
| Two or three datasets | section 6.1 |
| Faster coverage computation | section 6.5 |
| Constraints on description size | section 6.6 |
| Ranking stability | section 6.7 |
| Own ranking metric | sections 3.4 and 6.9 |
| Abstention | sections 3.6 and 6.8 |
| Each extension against the initial version on the same split | section 6.11, `results/<dataset>/extensions_vs_initial.md` |

The last table lists the typical mistakes named in the task and how we avoided them.

| Mistake | How we avoided it |
| --- | --- |
| Accuracy only on imbalanced data | F1 of the minority class is the main metric everywhere |
| Calling every candidate a hypothesis | three separate, measured notions (section 6.2) |
| Shared pool as the only correct strategy | five alternatives compared (section 5.3) |
| No alternative strategy | same as above |
| Choosing k on the test set | k, metric and strategy are chosen on inner folds, and so is the metric of the reference vote of all candidates |
| F1 without retained-candidate counts | `mean_retained` and `mean_generated` in `lazy_grid_summary.csv` |
| Dozens of rules called interpretable | explanation size is measured |
| No random top-k | present |
| Seeds not fixed | one seed (42) drives all randomness |

Details for some rows:

- Accuracy, precision and recall are stored next to F1 in every result table.
- `tests/test_e03.py::test_scopes_and_test_score_is_only_looked_up` checks that the test score is only looked up after the choice is made.
- The tables of this report give the retained-candidate counts.
- The unpruned vote (949 boxes on the fixed split) is not presented as an explanation.
- The seed drives the splits, inner folds, random draws, baselines and resampling. Section 10 reports byte-identical reproduction for the 126 files in the manifest. Timings and other platform-dependent outputs are excluded.

The task also lists the files that the repository must contain.
The table below shows where we put each of them.

| Deliverable | Where |
| --- | --- |
| Working code | `src/`, `experiments/`, `tests/`, `run_all.py` |
| One main notebook | `notebooks/03_topk_lazy_fca.ipynb` |
| PDF report | `reports/report.pdf`, built from `REPORT.md` |
| Short presentation | `reports/presentation.pdf`, built from `PRESENTATION.md` |
| Reproduction instructions | `README_EN.md` |
| Dependencies | `requirements.txt` with pinned versions |

The main notebook runs the required experiment on the fixed split again.
It then compares its results with the saved tables.

## 10. Reproduction

Python 3.12 or newer is required.
We produced the results with Python 3.14.11 on Linux (aarch64).
First we create a virtual environment and install the pinned package versions from `requirements.txt`:

```bash
# with uv
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# or with the standard library
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

One command then reruns everything:

```bash
.venv/bin/python run_all.py
```

It runs, in order: the test suite, the data check, the twelve experiments, the three notebooks and the two PDFs.
Finally, it checks the regenerated files listed in `results/MANIFEST.sha256` against their recorded SHA-256 checksums.

A full run takes about 17 minutes on 8 cores with the default of 2 worker processes.
Setting `LAZYFCA_JOBS=4` uses more, and the results do not depend on it.

Single stages can be run separately:

```bash
.venv/bin/python run_all.py --list                      # show the stages
.venv/bin/python run_all.py --only tests                # one stage
.venv/bin/python run_all.py --only e03_lazy_grid e05_compactness
.venv/bin/python run_all.py --skip notebooks report     # everything else
```

The console output of each stage is written to `results/logs/run_all_<stage>.log`.

The datasets are stored in `data/raw/`.
They are verified against pinned SHA-256 checksums on every load.
If a file is missing, it is downloaded from the UCI Machine Learning Repository (`src/data.py` holds the URLs, DOIs and checksums).
No other network access is needed.

All tables under `results/<dataset>/` and `results/fixture/`, and the files in `data/processed/`, are byte-identical between runs.
`results/MANIFEST.sha256` checks this.
The timing tables in `results/runtime/` are not deterministic, because they measure wall-clock time.
The console logs, the PNG figures and the executed notebooks are also not byte-identical.
Their bytes depend on the platform and on the time of the run.
We checked the reproduction with a run that started from a copy of the repository without any generated file.
It used a fresh environment built from `requirements.txt` with Python 3.14.10.
This run regenerated all 126 recorded files byte for byte (`results/logs/cleanroom_stage_manifest.log`).
The full test suite also passes with Python 3.12.16, and the banknote tables of the main experiment were byte-identical to those produced with Python 3.14.
