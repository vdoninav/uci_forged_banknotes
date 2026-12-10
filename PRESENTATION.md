# Top-k Lazy FCA on banknote data

This brief gives the timing, slide content and speaker notes for a six-minute presentation.
`tools/build_slides.py` renders the "On the slide" sections into `reports/presentation.pdf`.

## Slide format

- **Audience:** an evaluator who knows Formal Concept Analysis and machine learning and has
  not seen this project.
- **Length:** 9 slides, 6 minutes in total. The time window of every slide is in its heading.
  It is for the presenter and does not appear on the slide. The footer shows the talk title
  (the first heading of this file) and the slide number.
- **Format:** 16:9, one idea per slide, at most five bullets and one figure or one table per
  slide. Use a sans-serif font, dark text on a white background and one accent colour. No
  clip art and no animations.
- **Layout:** a slide with a figure and bullets has the figure on the left (about 60% of the
  width) and the bullets on the right. A slide with a table and bullets has the table on top
  and the bullets below it. A slide with only bullets or only a table uses the full width.
- **Parts of each slide below:** "On the slide" is the complete visible content, in the
  order in which it should appear. "Speaker notes" is what the presenter says. Do not put
  the notes on the slide. "For the builder" gives layout hints and the sources.
- **Language:** plain English, simple sentences, written in the first person plural ("we
  build", "we can observe", "as we can see"). Use plain ASCII characters only.
- **Numbers:** use only the numbers given here. They come from the result tables named in
  "Source". They are means over 10 stratified train/test splits, unless a slide or a note
  says "fixed split" (split 0). Do not round them further, do not add numbers, and do not
  rename metrics or strategies.
- **Figures:** the files exist under `reports/figures/`. Use them unchanged. If you redraw a
  figure, redraw it from the named table and not from the picture.
- **Terms that must not be mixed up:** a *candidate* is any box built from the query and one
  training object. An *accepted* candidate has no opposers and at least two supporters. A
  *strict hypothesis* is accepted and also closed. F1 is always the F1 of class 1.

## Slide 1. Can a few ranked candidates replace a thousand? (0:00 to 0:30)

### On the slide

- Top-k Lazy FCA: we rank local pattern-structure candidate classifiers
- Data: UCI Banknote Authentication, 1372 banknotes, 4 numerical features, 2 classes
- Our question: can we replace a large set of local candidate classifiers by a small top-k
  set, keep the quality, and still give evidence that a person can inspect?
- Our answer: yes for quality. A top-k of 1 to 5 out of about 947 candidates keeps the
  quality of all candidates. The evidence can be inspected, but its strength depends on
  the ranking metric

### Speaker notes

A lazy classifier builds no model in advance. For each query we build candidate classifiers
from the training objects, rank them, and the best ones vote. On banknote we get about
947 candidates per query on average. We ask whether a handful is enough, and whether a
person can read that handful. The answer is yes for quality, with one remark on the
evidence.

### For the builder

Title slide. The question is the largest text after the title.

## Slide 2. One candidate: a box, its supporters and its opposers (0:30 to 1:10)

### On the slide

- We describe an object by one interval per feature. The meet of two descriptions is the
  smallest box that contains both
- A candidate z(q, s, c) is the box of the query q and one training object s of class c
- Supporters (tp) are training objects of class c in the box. Opposers (fp) are training
  objects of the other class in the box
- We rank all candidates with an interestingness metric, keep the best k and let them vote

![A candidate box in two of the four features](reports/figures/candidate_box_example.png)

### Speaker notes

We write every object as one interval per feature. The meet of the query and a training
object is the smallest box that contains both. This box, with the class of the training
object, is one candidate. Supporters are training objects of the same class in the box, and
opposers are training objects of the other class in the box. From these two counts we
compute ranking metrics such as precision and locality. Then we keep the top k candidates
and take a weighted vote.

### For the builder

Figure on the left, text on the right. The figure shows only two features, for
illustration. Say so in the caption. Source: `reports/figures/candidate_box_example.png`.

## Slide 3. Protocol: we choose nothing on the test part (1:10 to 1:40)

### On the slide

| Element | Setting |
| --- | --- |
| Splits | 10 stratified 70/30 splits, seed 42. Split 0 is the fixed split |
| What we compare | 12 ranking metrics, 7 selection strategies, k = 1, 3, 5, 10 |
| Where we choose | 5 inner folds of the training part only |
| Reference points | all candidates, random top-k, classical lazy rule, accepted-share vote |
| Baselines | kNN, logistic regression, SVM, decision tree, random forest, XGBoost |
| What we report | F1 of class 1, accuracy, precision, recall, retained candidates |

### Speaker notes

We use ten stratified splits. We choose the metric, the strategy and k on
inner folds of the training part, never on the test part. Next to the ranked top-k we
report four reference points: the vote of all candidates, random top-k with the same vote
weights, the classical lazy rule and the accepted-share vote. We tune the baselines on the
same inner folds.

### For the builder

One table, no bullets.

## Slide 4. Result: one to five candidates keep the quality (1:40 to 2:40)

### On the slide

![Test F1 on banknote, mean of 10 splits](reports/figures/slide_f1_vs_k_banknote.png)

- Ranked top-k with `qw_precision` (precision times locality): F1 0.9986 at k = 1, 3, 5
- Validation chose `locality`, k = 1, in all 10 splits: 0.9986. All candidates, metric
  chosen by validation: 0.9956
- All candidates, `qw_precision` weights: 0.9717. Random top-k: 0.45 to 0.70
- Best baselines: SVM 1.0000, kNN 0.9984
- Shared and per-class pools: same F1 up to k = 5. `class_normalized` ranking fails
  (0.43 to 0.46)

### Speaker notes

This is our main result. With precision times locality, one ranked candidate out of about
947 gives F1 0.9986, and three or five give the same. The inner validation chose locality
with k equal to one in every split, with the same F1. Its fair reference is the vote of all
candidates whose metric is also chosen by validation: 0.9956. The difference of 0.003 is at
our noise level, so top-k keeps the quality, but it does not improve on it. With the same
metric, all candidates give only 0.9717, and random top-k falls to between 0.45 and 0.70,
so the ranking matters. The SVM makes no error. We make at most two errors in a split, and
none in seven of ten splits.

### For the builder

Figure on the left, bullets on the right. Source: `results/banknote/lazy_grid_summary.csv`,
`results/banknote/lazy_validated_summary.csv` (scopes `overall` and `unpruned`),
`results/banknote/lazy_topk_vs_unpruned.csv`, `results/banknote/baselines_summary.csv`,
`results/banknote/lazy_grid_splits.csv` (errors per split).

## Slide 5. A candidate is not a formal hypothesis (2:40 to 3:20)

### On the slide

| Share of all banknote candidates | |
| --- | ---: |
| unfalsified: no opposers | 58.4% |
| accepted: no opposers, at least 2 supporters | 41.8% |
| strict hypothesis: accepted and closed | 1.0% |

- 27.5% of the candidates of the wrong class also have no opposers
- The classical rule answers only if one class alone has accepted candidates. It abstains
  on 95.9% of the test objects, so its F1 is 0.031
- We need the ranking to resolve this contradiction

### Speaker notes

We should not call these candidates hypotheses. About 42 percent are accepted: no
opposers and at least two supporters. Only one percent are strict hypotheses, because these
must also be closed. More than a quarter of the candidates of the wrong class have no
opposers, because a box built with a far object can miss the neighbours of the query. So
for 96 percent of the test objects both classes have accepted candidates, and the classical
rule abstains. This is why we need a ranking.

### For the builder

Table on top, bullets below. Source: `results/banknote/hypothesis_counts.csv`,
`results/banknote/lazy_rule_evidence.csv`, `results/banknote/lazy_grid_summary.csv`.

## Slide 6. What the retained evidence looks like (3:20 to 4:15)

### On the slide

| Test note 358 (class 0), k = 5 | Query | Top-1 box, `qw_precision` | Top-1 box, our own metric |
| --- | ---: | ---: | ---: |
| variance | 2.69 | [2.66, 2.69] | [0.68, 2.69] |
| skewness | 10.82 | [10.75, 10.82] | [2.33, 10.82] |
| curtosis | -3.30 | [-3.40, -3.30] | [-3.30, 4.91] |
| entropy | -4.29 | [-4.29, -4.17] | [-4.29, 0.55] |
| supporters / opposers | | 1 / 0 | 86 / 0 |
| the box votes for | | class 0 | class 0 |

- All test notes of the fixed split: `qw_precision` keeps 1.09 supporters per candidate,
  and 94.4% of its candidates cover only their source
- Our own metric (certainty times proximity) keeps 77.6 supporters and 0.024 opposers per
  candidate
- F1 on the fixed split: 1.0000 for `qw_precision`, 0.9890 for our own metric

### Speaker notes

Here is one test note, the first of our saved examples. Both metrics predict its class
correctly, but with very different evidence. The top box of qw_precision is tiny and
contains one training note. It says that this note is almost identical to the query, so it
is a nearest-neighbour statement. The top box of our own metric contains 86 notes of the
same class and none of the other class. This is a real local rule. The bullets show that
this holds for the whole test part. On the fixed split our own metric, with the parameter
fixed in advance, costs 0.011 F1. With the parameter chosen by validation, it reaches 0.9997
over ten splits, level with qw_precision.

### For the builder

Table on top, the three bullets below. The example is the first object of
`results/banknote/explanations.json` (fixed split, strategy `shared`, k = 5); intervals and
query values are rounded to two decimals. Source: `results/banknote/explanations.json`,
`results/banknote/explanation_stats.csv` (k = 5), `results/banknote/own_metric_m.csv`
(0.9997: strategy `shared`, k = 5, m chosen by validation).

## Slide 7. Trade-off: F1, explanation size, runtime (4:15 to 4:55)

### On the slide

![F1 against explanation size, banknote](reports/figures/slide_tradeoff_banknote.png)

- Top-1 explanation: 4 conditions at F1 0.9986. Decision-tree path: 4.6 conditions at
  0.9803
- Random forest about 450 conditions, XGBoost about 300. All candidates: about 947 boxes
  of 4 conditions
- On banknote, our bitset index for coverage is about 43 times faster than NumPy coverage:
  about 0.4 ms per query
- The budget k does not change the runtime. The number of generated candidates does

### Speaker notes

First, size. A top-1 explanation has four interval conditions, about as many as a
decision-tree path, with a clearly higher F1. Forests and boosted trees use hundreds of
conditions per prediction. Second, time. Our bitset index makes coverage about 43 times
faster than the vectorised version, about 0.4 milliseconds per query. Third, the budget k
costs nothing. The cost comes from the boxes whose coverage we compute. On the fixed split,
two-stage selection or a width limit reduces them from 949 to between 29 and 40.

### For the builder

Figure on the left, bullets on the right. Condition counts are means over 10 splits. Source:
`results/banknote/tradeoff.csv` (columns `size_per_prediction` for the lazy rows and
`size_mean_over_splits` for the trees), `results/runtime/backend_timing.csv`,
`results/runtime/pipelines.csv` (29 and 40 boxes, fixed split). The timings are from one
machine, so keep "about".

## Slide 8. Beyond banknote (4:55 to 5:40)

### On the slide

| F1 of class 1 | Transfusion (imbalanced) | Breast cancer (30 features) |
| --- | ---: | ---: |
| Lazy top-k, validated choice | 0.428 (accuracy 0.605) | 0.955 |
| All candidates, metric chosen by validation | 0.498 (accuracy 0.682) | 0.909 |
| Best baseline | 0.428 (accuracy 0.764) | 0.966 |

- Transfusion: the top-k matches the best baseline in F1, but its accuracy is below every
  baseline and below 0.762, the accuracy of always predicting the larger class
- Transfusion: the vote of all candidates is better than the top-k in 9 of 10 splits
- Breast cancer: 99.4% of the candidates cover only their source. With the 3 best features,
  only 7.9% do
- Kendall's W over the 10 splits: the order of the metrics is stable (0.81 to 0.98), the
  order of k is not (0.28 to 0.64)

### Speaker notes

On the imbalanced transfusion data the top-k has the F1 of the best baseline, but it
predicts the rare class much more often, so its accuracy is below every baseline. The vote
of all candidates is better in nine of ten splits, and a random top-k with the same vote
weights does about as well as the ranked one. On breast cancer the top-k is accurate, but
almost every candidate covers only its source until we keep a few features. The order of
the metrics is stable across splits. The order of k is mostly noise.

### For the builder

Table on top, bullets below. Best baseline: decision tree on transfusion (its accuracy is
in brackets), logistic regression on breast cancer. The 3 best features are chosen by ANOVA
F on the training part. Kendall's W of the metric order: shared pool, one value per k and
dataset, range over the three datasets. Kendall's W of the k order: mean over all metric and
strategy pairs of one dataset, range over the three datasets. Source:
`results/<dataset>/lazy_validated_summary.csv` (scopes `overall` and `unpruned`),
`lazy_topk_vs_unpruned.csv`, `baselines_summary.csv`, `lazy_grid_summary.csv` (random
top-k with the same vote weights, notes only), `constraints_features.csv`
(`own_source_share`, length 30 and 3), `stability_config_ranks.csv` (`kendall_w`), and the
class column of `data/processed/transfusion.csv` (larger class 0.762).

## Slide 9. Conclusions (5:40 to 6:00)

### On the slide

- Quality: 1 to 5 ranked candidates keep the quality of about 947 (validated: 0.9986
  against 0.9956) and are level with the best baselines. Random pruning does not
- Evidence: we can inspect it, but its strength depends on the metric. We should report
  supporters and opposers, and not only F1
- Candidates are not hypotheses: 41.8% are accepted, 1.0% are strict hypotheses
- Limits: banknote is an easy dataset. The answer is weaker on imbalanced data and on data
  with many features
- One command reproduces everything: `.venv/bin/python run_all.py`

### Speaker notes

To conclude, a few ranked candidates keep the quality of all candidates on this data, and
the ranking is what makes this work. How convincing the evidence is depends on the metric,
so we show supporters and opposers next to F1. Thank you.

### For the builder

Closing slide, bullets only. Source: `results/banknote/lazy_validated_summary.csv`,
`results/banknote/hypothesis_counts.csv`.
