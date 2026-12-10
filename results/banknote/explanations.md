# Banknote: worked explanations of top-k lazy predictions

Fixed split (split 0, stratified, random_state 42): 960 training and 412 test objects. Configurations fixed in advance: `qw_precision`, `graded_hypothesis` with strategy `shared`, weighted vote; the worked explanations use k = 5, and every object also gets a k = 1, 3, 5, 10 comparison. The configuration chosen by inner validation on the training part of this split is `locality/shared/k=1`, a tie of 11 configurations broken by the fixed order; its retained candidates are summarised in the statistics table below. Supporter and opposer identifiers are 0-based row numbers of the raw UCI file. Acceptance rule: at least 2 supporters and no opposers.

## Selected test objects

Rules are applied in order to the decisions of `qw_precision/shared/k=5` (margin and vote weight of the winning class); remaining ties go to the smaller id, and an object is chosen at most once. Where the note says so, the margin and the winner weight are those of `graded_hypothesis`: this is the case when no object qualifies under the first metric, and always for the last rule, which looks for retained candidates with opposers. The column "misclassified by" counts the fixed configurations (2 metrics x 4 budgets) that misclassify the object.

| object id | true class | rule | margin | winner weight | misclassified by | note |
|---:|---:|---|---:|---:|---:|---|
| 358 | 0 | the correctly classified object of class 0 with the largest margin, then largest winner weight | 1.0000 | 4.9609 | 0 | - |
| 804 | 1 | the correctly classified object of class 1 with the largest margin, then largest winner weight | 1.0000 | 4.9589 | 0 | - |
| 95 | 0 | the correctly classified object with the smallest margin, then smallest winner weight | 1.0000 | 4.7392 | 0 | - |
| 817 | 1 | the object misclassified by the most of the configurations qw_precision and graded_hypothesis x k in 1, 3, 5, 10 | 1.0000 | 4.9016 | 4 | - |
| 1061 | 1 | the object with the smallest margin whose retained candidates vote for both classes | 0.2012 | 2.8326 | 4 | none under qw_precision; margin and winner weight are those of graded_hypothesis at k = 5 |
| 1121 | 1 | the object whose retained candidates have the most opposers under graded_hypothesis at k = 5 | 1.0000 | 4.6651 | 0 | 15 opposers in the retained candidates; margin and winner weight are those of graded_hypothesis at k = 5 |

### Object 1: id 358 (true class 0)

Selection rule: the correctly classified object of class 0 with the largest margin, then largest winner weight.

Decision across budgets (prediction for each k; the explanation below uses the configured k):

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| qw_precision | 1 | 0 | yes | 1.0000 | 0 | {512} |
| qw_precision | 3 | 0 | yes | 1.0000 | 0 0 0 | {512, 655, 109} |
| qw_precision | 5 | 0 | yes | 1.0000 | 0 0 0 0 0 | {512, 655, 109, 602, 493} |
| qw_precision | 10 | 0 | yes | 1.0000 | 0 0 0 0 0 0 0 0 0 0 | {512, 655, 109, 602, 493, 542, 120, 448, 692, 144} |
| graded_hypothesis | 1 | 0 | yes | 1.0000 | 0 | {213} |
| graded_hypothesis | 3 | 0 | yes | 1.0000 | 0 0 0 | {213, 17, 457} |
| graded_hypothesis | 5 | 0 | yes | 1.0000 | 0 0 0 0 0 | {213, 17, 457, 382, 745} |
| graded_hypothesis | 10 | 0 | yes | 1.0000 | 0 0 0 0 0 0 0 0 0 0 | {213, 17, 457, 382, 745, 133, 77, 326, 61, 248} |

#### qw_precision, k = 5

Query: variance = 2.692, skewness = 10.82, curtosis = -3.3, entropy = -4.289; true class 0.

Configuration: metric `qw_precision`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 0. Of 5 retained candidates (out of 949 generated) 5 for class 0, 0 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 4.9609, class 1: 0.0000; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 512 | [2.665, 2.692] × [10.75, 10.82] × [-3.399, -3.3] × [-4.289, -4.168] | 1 | 0 | 1.000 | 0.0019 | 1.801 | 0.9950 | 0.9950 | 0.9950 | yes | no | no | no |
| 2 | 0 | 655 | [2.656, 2.692] × [10.7, 10.82] × [-3.308, -3.3] × [-4.289, -4.077] | 1 | 0 | 1.000 | 0.0019 | 1.801 | 0.9933 | 0.9933 | 0.9933 | yes | no | no | no |
| 3 | 0 | 109 | [2.692, 2.916] × [10.82, 10.83] × [-3.344, -3.3] × [-4.289, -4.122] | 1 | 0 | 1.000 | 0.0019 | 1.801 | 0.9914 | 0.9914 | 0.9914 | yes | no | no | no |
| 4 | 0 | 602 | [2.692, 2.783] × [10.82, 10.98] × [-3.557, -3.3] × [-4.404, -4.289] | 1 | 0 | 1.000 | 0.0019 | 1.801 | 0.9914 | 0.9914 | 0.9914 | yes | no | no | no |
| 5 | 0 | 493 | [2.692, 2.808] × [10.82, 11.3] × [-3.339, -3.3] × [-4.419, -4.289] | 1 | 0 | 1.000 | 0.0019 | 1.801 | 0.9898 | 0.9898 | 0.9898 | yes | no | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 0, source 512): variance ∈ [2.665, 2.692], skewness ∈ [10.75, 10.82], curtosis ∈ [-3.399, -3.3], entropy ∈ [-4.289, -4.168].
  Supporters {512}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 1, class 0, built from training object 512: the box is narrowest on variance (0.2% of its training range), widest on entropy (1.1%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.995 = 0.995, i.e. purity discounted by box width.
- **Candidate 2** (class 0, source 655): variance ∈ [2.656, 2.692], skewness ∈ [10.7, 10.82], curtosis ∈ [-3.308, -3.3], entropy ∈ [-4.289, -4.077].
  Supporters {655}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 2, class 0, built from training object 655: the box is narrowest on curtosis (0.0% of its training range), widest on entropy (2.0%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.993 = 0.993, i.e. purity discounted by box width.
- **Candidate 3** (class 0, source 109): variance ∈ [2.692, 2.916], skewness ∈ [10.82, 10.83], curtosis ∈ [-3.344, -3.3], entropy ∈ [-4.289, -4.122].
  Supporters {109}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 3, class 0, built from training object 109: the box is narrowest on skewness (0.1% of its training range), widest on variance (1.6%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.991 = 0.991, i.e. purity discounted by box width.
- **Candidate 4** (class 0, source 602): variance ∈ [2.692, 2.783], skewness ∈ [10.82, 10.98], curtosis ∈ [-3.557, -3.3], entropy ∈ [-4.404, -4.289].
  Supporters {602}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 4, class 0, built from training object 602: the box is narrowest on skewness (0.6% of its training range), widest on curtosis (1.1%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.991 = 0.991, i.e. purity discounted by box width.
- **Candidate 5** (class 0, source 493): variance ∈ [2.692, 2.808], skewness ∈ [10.82, 11.3], curtosis ∈ [-3.339, -3.3], entropy ∈ [-4.419, -4.289].
  Supporters {493}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 5, class 0, built from training object 493: the box is narrowest on curtosis (0.2% of its training range), widest on skewness (1.8%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.990 = 0.990, i.e. purity discounted by box width.

#### graded_hypothesis, k = 5

Query: variance = 2.692, skewness = 10.82, curtosis = -3.3, entropy = -4.289; true class 0.

Configuration: metric `graded_hypothesis`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 0. Of 5 retained candidates (out of 949 generated) 5 for class 0, 0 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 4.8358, class 1: 0.0000; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 213 | [0.6809, 2.692] × [2.326, 10.82] × [-3.3, 4.909] × [-4.289, 0.55] | 86 | 0 | 1.000 | 0.1614 | 1.801 | 0.6824 | 0.9938 | 0.9713 | yes | yes | no | no |
| 2 | 0 | 17 | [0.8035, 2.692] × [2.847, 10.82] × [-3.3, 4.344] × [-4.289, 0.6017] | 80 | 0 | 1.000 | 0.1501 | 1.801 | 0.6944 | 0.9942 | 0.9699 | yes | yes | no | no |
| 3 | 0 | 457 | [0.6421, 2.692] × [3.129, 10.82] × [-3.3, 4.293] × [-4.289, 0.647] | 80 | 0 | 1.000 | 0.1501 | 1.801 | 0.6936 | 0.9942 | 0.9699 | yes | yes | no | no |
| 4 | 0 | 382 | [0.862, 2.692] × [2.696, 10.82] × [-3.3, 4.291] × [-4.289, 0.5474] | 75 | 0 | 1.000 | 0.1407 | 1.801 | 0.6959 | 0.9904 | 0.9646 | yes | yes | no | no |
| 5 | 0 | 745 | [0.7574, 2.692] × [3.029, 10.82] × [-3.3, 2.916] × [-4.289, -0.06812] | 58 | 0 | 1.000 | 0.1088 | 1.801 | 0.7264 | 0.9931 | 0.9600 | yes | yes | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 0, source 213): variance ∈ [0.6809, 2.692], skewness ∈ [2.326, 10.82], curtosis ∈ [-3.3, 4.909], entropy ∈ [-4.289, 0.55].
  Supporters {9, 10, 12, 23, 31, 43, 46, 49, 53, 56, 65, 67, ...} (74 more, 86 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [0.6809, 2.661], skewness ∈ [2.326, 10.55], curtosis ∈ [-3.248, 4.909], entropy ∈ [-4.181, 0.55]; it does not contain the query.
  Rank 1, class 0, built from training object 213: the box is narrowest on variance (14.5% of its training range), widest on entropy (45.3%); it contains 86 training objects of its class (supporters, 16.1% of that class) and no counterexample. graded_hypothesis scores it certainty 0.977 x proximity 0.994 = 0.971.
- **Candidate 2** (class 0, source 17): variance ∈ [0.8035, 2.692], skewness ∈ [2.847, 10.82], curtosis ∈ [-3.3, 4.344], entropy ∈ [-4.289, 0.6017].
  Supporters {9, 10, 12, 16, 17, 23, 31, 43, 46, 49, 53, 56, ...} (68 more, 80 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [0.8035, 2.68], skewness ∈ [2.847, 10.55], curtosis ∈ [-3.248, 4.344], entropy ∈ [-4.181, 0.6017]; it does not contain the query.
  Rank 2, class 0, built from training object 17: the box is narrowest on variance (13.6% of its training range), widest on entropy (45.8%); it contains 80 training objects of its class (supporters, 15.0% of that class) and no counterexample. graded_hypothesis scores it certainty 0.976 x proximity 0.994 = 0.970.
- **Candidate 3** (class 0, source 457): variance ∈ [0.6421, 2.692], skewness ∈ [3.129, 10.82], curtosis ∈ [-3.3, 4.293], entropy ∈ [-4.289, 0.647].
  Supporters {9, 10, 12, 23, 31, 43, 46, 49, 53, 56, 67, 68, ...} (68 more, 80 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [0.6421, 2.68], skewness ∈ [3.129, 10.55], curtosis ∈ [-3.248, 4.293], entropy ∈ [-4.181, 0.647]; it does not contain the query.
  Rank 3, class 0, built from training object 457: the box is narrowest on variance (14.8% of its training range), widest on entropy (46.2%); it contains 80 training objects of its class (supporters, 15.0% of that class) and no counterexample. graded_hypothesis scores it certainty 0.976 x proximity 0.994 = 0.970.
- **Candidate 4** (class 0, source 382): variance ∈ [0.862, 2.692], skewness ∈ [2.696, 10.82], curtosis ∈ [-3.3, 4.291], entropy ∈ [-4.289, 0.5474].
  Supporters {9, 10, 12, 23, 31, 43, 46, 49, 53, 56, 67, 68, ...} (63 more, 75 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [0.862, 2.661], skewness ∈ [2.696, 10.55], curtosis ∈ [-3.248, 4.291], entropy ∈ [-4.033, 0.5474]; it does not contain the query.
  Rank 4, class 0, built from training object 382: the box is narrowest on variance (13.2% of its training range), widest on entropy (45.3%); it contains 75 training objects of its class (supporters, 14.1% of that class) and no counterexample. graded_hypothesis scores it certainty 0.974 x proximity 0.990 = 0.965.
- **Candidate 5** (class 0, source 745): variance ∈ [0.7574, 2.692], skewness ∈ [3.029, 10.82], curtosis ∈ [-3.3, 2.916], entropy ∈ [-4.289, -0.06812].
  Supporters {9, 10, 12, 23, 46, 53, 67, 68, 83, 90, 114, 154, ...} (46 more, 58 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [0.7574, 2.621], skewness ∈ [3.029, 10.55], curtosis ∈ [-3.248, 2.916], entropy ∈ [-4.181, -0.06812]; it does not contain the query.
  Rank 5, class 0, built from training object 745: the box is narrowest on variance (13.9% of its training range), widest on entropy (39.5%); it contains 58 training objects of its class (supporters, 10.9% of that class) and no counterexample. graded_hypothesis scores it certainty 0.967 x proximity 0.993 = 0.960.

### Object 2: id 804 (true class 1)

Selection rule: the correctly classified object of class 1 with the largest margin, then largest winner weight.

Decision across budgets (prediction for each k; the explanation below uses the configured k):

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| qw_precision | 1 | 1 | yes | 1.0000 | 1 | {958} |
| qw_precision | 3 | 1 | yes | 1.0000 | 1 1 1 | {958, 1080, 1170} |
| qw_precision | 5 | 1 | yes | 1.0000 | 1 1 1 1 1 | {958, 1080, 1170, 926, 775} |
| qw_precision | 10 | 1 | yes | 1.0000 | 1 1 1 1 1 1 1 1 1 1 | {958, 1080, 1170, 926, 775, 897, 1353, 1109, 1141, 1048} |
| graded_hypothesis | 1 | 1 | yes | 1.0000 | 1 | {976} |
| graded_hypothesis | 3 | 1 | yes | 1.0000 | 1 1 1 | {976, 793, 1310} |
| graded_hypothesis | 5 | 1 | yes | 1.0000 | 1 1 1 1 1 | {976, 793, 1310, 1005, 1097} |
| graded_hypothesis | 10 | 1 | yes | 1.0000 | 1 1 1 1 1 1 1 1 1 1 | {976, 793, 1310, 1005, 1097, 1220, 1188, 883, 1342, 1194} |

#### qw_precision, k = 5

Query: variance = -0.2802, skewness = 3.073, curtosis = -3.386, entropy = -2.916; true class 1.

Configuration: metric `qw_precision`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 1. Of 5 retained candidates (out of 949 generated) 0 for class 0, 5 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 0.0000, class 1: 4.9589; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 958 | [-0.3637, -0.2802] × [3.044, 3.073] × [-3.482, -3.386] × [-2.916, -2.784] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9941 | 0.9941 | 0.9941 | yes | no | no | no |
| 2 | 1 | 1080 | [-0.2802, -0.2707] × [3.073, 3.267] × [-3.556, -3.386] × [-3.089, -2.916] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9921 | 0.9921 | 0.9921 | yes | no | no | no |
| 3 | 1 | 1170 | [-0.3489, -0.2802] × [3.073, 3.193] × [-3.405, -3.386] × [-3.183, -2.916] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9912 | 0.9912 | 0.9912 | yes | no | no | no |
| 4 | 1 | 926 | [-0.2802, -0.2336] × [3.073, 3.24] × [-3.386, -3.067] × [-2.916, -2.778] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9909 | 0.9909 | 0.9909 | yes | no | no | no |
| 5 | 1 | 775 | [-0.3651, -0.2802] × [2.893, 3.073] × [-3.646, -3.386] × [-3.06, -2.916] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9906 | 0.9906 | 0.9906 | yes | no | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 1, source 958): variance ∈ [-0.3637, -0.2802], skewness ∈ [3.044, 3.073], curtosis ∈ [-3.482, -3.386], entropy ∈ [-2.916, -2.784].
  Supporters {958}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 1, class 1, built from training object 958: the box is narrowest on skewness (0.1% of its training range), widest on entropy (1.2%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.994 = 0.994, i.e. purity discounted by box width.
- **Candidate 2** (class 1, source 1080): variance ∈ [-0.2802, -0.2707], skewness ∈ [3.073, 3.267], curtosis ∈ [-3.556, -3.386], entropy ∈ [-3.089, -2.916].
  Supporters {1080}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 2, class 1, built from training object 1080: the box is narrowest on variance (0.1% of its training range), widest on entropy (1.6%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.992 = 0.992, i.e. purity discounted by box width.
- **Candidate 3** (class 1, source 1170): variance ∈ [-0.3489, -0.2802], skewness ∈ [3.073, 3.193], curtosis ∈ [-3.405, -3.386], entropy ∈ [-3.183, -2.916].
  Supporters {1170}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 3, class 1, built from training object 1170: the box is narrowest on curtosis (0.1% of its training range), widest on entropy (2.5%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.991 = 0.991, i.e. purity discounted by box width.
- **Candidate 4** (class 1, source 926): variance ∈ [-0.2802, -0.2336], skewness ∈ [3.073, 3.24], curtosis ∈ [-3.386, -3.067], entropy ∈ [-2.916, -2.778].
  Supporters {926}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 4, class 1, built from training object 926: the box is narrowest on variance (0.3% of its training range), widest on curtosis (1.4%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.991 = 0.991, i.e. purity discounted by box width.
- **Candidate 5** (class 1, source 775): variance ∈ [-0.3651, -0.2802], skewness ∈ [2.893, 3.073], curtosis ∈ [-3.646, -3.386], entropy ∈ [-3.06, -2.916].
  Supporters {775}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 5, class 1, built from training object 775: the box is narrowest on variance (0.6% of its training range), widest on entropy (1.4%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.991 = 0.991, i.e. purity discounted by box width.

#### graded_hypothesis, k = 5

Query: variance = -0.2802, skewness = 3.073, curtosis = -3.386, entropy = -2.916; true class 1.

Configuration: metric `graded_hypothesis`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 1. Of 5 retained candidates (out of 949 generated) 0 for class 0, 5 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 0.0000, class 1: 4.8617; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 976 | [-2.299, -0.2802] × [-5.227, 3.073] × [-3.386, 5.63] × [-2.916, 0.9172] | 92 | 0 | 1.000 | 0.2155 | 2.248 | 0.6989 | 0.9950 | 0.9739 | yes | yes | no | no |
| 2 | 1 | 793 | [-2.286, -0.2802] × [-5.448, 3.073] × [-3.386, 5.804] × [-2.916, 0.8823] | 90 | 0 | 1.000 | 0.2108 | 2.248 | 0.6960 | 0.9950 | 0.9734 | yes | yes | no | no |
| 3 | 1 | 1310 | [-3.346, -0.2802] × [-0.5049, 3.073] × [-3.386, 2.633] × [-2.916, 0.5371] | 81 | 0 | 1.000 | 0.1897 | 2.248 | 0.7655 | 0.9956 | 0.9716 | yes | yes | no | no |
| 4 | 1 | 1005 | [-2.899, -0.2802] × [-0.6042, 3.073] × [-3.386, 2.604] × [-2.916, 1.378] | 81 | 0 | 1.000 | 0.1897 | 2.248 | 0.7532 | 0.9956 | 0.9716 | yes | yes | no | no |
| 5 | 1 | 1097 | [-2.592, -0.2802] × [-1.055, 3.073] × [-3.386, 3.895] × [-2.916, 0.7776] | 80 | 0 | 1.000 | 0.1874 | 2.248 | 0.7546 | 0.9956 | 0.9713 | yes | yes | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 1, source 976): variance ∈ [-2.299, -0.2802], skewness ∈ [-5.227, 3.073], curtosis ∈ [-3.386, 5.63], entropy ∈ [-2.916, 0.9172].
  Supporters {774, 777, 782, 785, 788, 810, 811, 813, 824, 835, 843, 846, ...} (80 more, 92 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-2.299, -0.2986], skewness ∈ [-5.227, 3.061], curtosis ∈ [-3.143, 5.63], entropy ∈ [-2.834, 0.9172]; it does not contain the query.
  Rank 1, class 1, built from training object 976: the box is narrowest on variance (14.6% of its training range), widest on curtosis (39.0%); it contains 92 training objects of its class (supporters, 21.5% of that class) and no counterexample. graded_hypothesis scores it certainty 0.979 x proximity 0.995 = 0.974.
- **Candidate 2** (class 1, source 793): variance ∈ [-2.286, -0.2802], skewness ∈ [-5.448, 3.073], curtosis ∈ [-3.386, 5.804], entropy ∈ [-2.916, 0.8823].
  Supporters {774, 777, 782, 785, 788, 793, 810, 811, 813, 824, 835, 843, ...} (78 more, 90 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-2.286, -0.2986], skewness ∈ [-5.448, 3.061], curtosis ∈ [-3.143, 5.804], entropy ∈ [-2.834, 0.8823]; it does not contain the query.
  Rank 2, class 1, built from training object 793: the box is narrowest on variance (14.5% of its training range), widest on curtosis (39.7%); it contains 90 training objects of its class (supporters, 21.1% of that class) and no counterexample. graded_hypothesis scores it certainty 0.978 x proximity 0.995 = 0.973.
- **Candidate 3** (class 1, source 1310): variance ∈ [-3.346, -0.2802], skewness ∈ [-0.5049, 3.073], curtosis ∈ [-3.386, 2.633], entropy ∈ [-2.916, 0.5371].
  Supporters {774, 777, 785, 799, 810, 811, 813, 824, 835, 843, 846, 853, ...} (69 more, 81 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-3.346, -0.2986], skewness ∈ [-0.5049, 3.061], curtosis ∈ [-3.143, 2.633], entropy ∈ [-2.857, 0.5371]; it does not contain the query.
  Rank 3, class 1, built from training object 1310: the box is narrowest on skewness (13.4% of its training range), widest on entropy (32.3%); it contains 81 training objects of its class (supporters, 19.0% of that class) and no counterexample. graded_hypothesis scores it certainty 0.976 x proximity 0.996 = 0.972.
- **Candidate 4** (class 1, source 1005): variance ∈ [-2.899, -0.2802], skewness ∈ [-0.6042, 3.073], curtosis ∈ [-3.386, 2.604], entropy ∈ [-2.916, 1.378].
  Supporters {774, 777, 782, 785, 810, 811, 813, 824, 835, 843, 846, 871, ...} (69 more, 81 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-2.899, -0.2986], skewness ∈ [-0.6042, 3.061], curtosis ∈ [-3.143, 2.604], entropy ∈ [-2.857, 1.378]; it does not contain the query.
  Rank 4, class 1, built from training object 1005: the box is narrowest on skewness (13.8% of its training range), widest on entropy (40.2%); it contains 81 training objects of its class (supporters, 19.0% of that class) and no counterexample. graded_hypothesis scores it certainty 0.976 x proximity 0.996 = 0.972.
- **Candidate 5** (class 1, source 1097): variance ∈ [-2.592, -0.2802], skewness ∈ [-1.055, 3.073], curtosis ∈ [-3.386, 3.895], entropy ∈ [-2.916, 0.7776].
  Supporters {774, 777, 782, 785, 810, 811, 813, 824, 835, 843, 846, 871, ...} (68 more, 80 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-2.592, -0.2986], skewness ∈ [-1.055, 3.061], curtosis ∈ [-3.143, 3.895], entropy ∈ [-2.857, 0.7776]; it does not contain the query.
  Rank 5, class 1, built from training object 1097: the box is narrowest on skewness (15.4% of its training range), widest on entropy (34.6%); it contains 80 training objects of its class (supporters, 18.7% of that class) and no counterexample. graded_hypothesis scores it certainty 0.976 x proximity 0.996 = 0.971.

### Object 3: id 95 (true class 0)

Selection rule: the correctly classified object with the smallest margin, then smallest winner weight.

Decision across budgets (prediction for each k; the explanation below uses the configured k):

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| qw_precision | 1 | 0 | yes | 1.0000 | 0 | {25} |
| qw_precision | 3 | 0 | yes | 1.0000 | 0 0 0 | {25, 326, 18} |
| qw_precision | 5 | 0 | yes | 1.0000 | 0 0 0 0 0 | {25, 326, 18, 307, 277} |
| qw_precision | 10 | 0 | yes | 1.0000 | 0 0 0 0 0 0 0 0 0 0 | {25, 326, 18, 307, 277, 425, 286, 535, 318, 419} |
| graded_hypothesis | 1 | 0 | yes | 1.0000 | 0 | {680} |
| graded_hypothesis | 3 | 0 | yes | 1.0000 | 0 0 0 | {680, 477, 621} |
| graded_hypothesis | 5 | 0 | yes | 1.0000 | 0 0 0 0 0 | {680, 477, 621, 94, 361} |
| graded_hypothesis | 10 | 0 | yes | 1.0000 | 0 0 0 0 0 0 0 0 0 0 | {680, 477, 621, 94, 361, 328, 118, 532, 517, 761} |

#### qw_precision, k = 5

Query: variance = -0.6447, skewness = -4.606, curtosis = 8.347, entropy = -2.71; true class 0.

Configuration: metric `qw_precision`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 0. Of 5 retained candidates (out of 949 generated) 5 for class 0, 0 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 4.7392, class 1: 0.0000; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 25 | [-0.6447, 0.7057] × [-5.498, -4.606] × [8.337, 8.347] × [-2.872, -2.71] | 1 | 0 | 1.000 | 0.0019 | 1.801 | 0.9634 | 0.9634 | 0.9634 | yes | no | no | no |
| 2 | 0 | 326 | [-0.6447, -0.1611] × [-6.462, -4.606] × [8.347, 8.357] × [-2.71, -1.522] | 1 | 0 | 1.000 | 0.0019 | 1.801 | 0.9460 | 0.9460 | 0.9460 | yes | no | no | no |
| 3 | 0 | 18 | [-0.6447, 1.448] × [-4.879, -4.606] × [8.343, 8.347] × [-2.71, -2.109] | 1 | 0 | 1.000 | 0.0019 | 1.801 | 0.9456 | 0.9456 | 0.9456 | yes | no | no | no |
| 4 | 0 | 307 | [-0.6447, 1.603] × [-4.786, -4.606] × [8.347, 8.519] × [-2.71, -2.12] | 1 | 0 | 1.000 | 0.0019 | 1.801 | 0.9421 | 0.9421 | 0.9421 | yes | no | no | no |
| 5 | 0 | 277 | [-0.6447, 1.364] × [-4.776, -4.606] × [8.347, 8.418] × [-2.71, -1.884] | 1 | 0 | 1.000 | 0.0019 | 1.801 | 0.9421 | 0.9421 | 0.9421 | yes | no | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 0, source 25): variance ∈ [-0.6447, 0.7057], skewness ∈ [-5.498, -4.606], curtosis ∈ [8.337, 8.347], entropy ∈ [-2.872, -2.71].
  Supporters {25}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 1, class 0, built from training object 25: the box is narrowest on curtosis (0.0% of its training range), widest on variance (9.7%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.963 = 0.963, i.e. purity discounted by box width.
- **Candidate 2** (class 0, source 326): variance ∈ [-0.6447, -0.1611], skewness ∈ [-6.462, -4.606], curtosis ∈ [8.347, 8.357], entropy ∈ [-2.71, -1.522].
  Supporters {326}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 2, class 0, built from training object 326: the box is narrowest on curtosis (0.0% of its training range), widest on entropy (11.1%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.946 = 0.946, i.e. purity discounted by box width.
- **Candidate 3** (class 0, source 18): variance ∈ [-0.6447, 1.448], skewness ∈ [-4.879, -4.606], curtosis ∈ [8.343, 8.347], entropy ∈ [-2.71, -2.109].
  Supporters {18}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 3, class 0, built from training object 18: the box is narrowest on curtosis (0.0% of its training range), widest on variance (15.1%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.946 = 0.946, i.e. purity discounted by box width.
- **Candidate 4** (class 0, source 307): variance ∈ [-0.6447, 1.603], skewness ∈ [-4.786, -4.606], curtosis ∈ [8.347, 8.519], entropy ∈ [-2.71, -2.12].
  Supporters {307}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 4, class 0, built from training object 307: the box is narrowest on skewness (0.7% of its training range), widest on variance (16.2%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.942 = 0.942, i.e. purity discounted by box width.
- **Candidate 5** (class 0, source 277): variance ∈ [-0.6447, 1.364], skewness ∈ [-4.776, -4.606], curtosis ∈ [8.347, 8.418], entropy ∈ [-2.71, -1.884].
  Supporters {277}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 5, class 0, built from training object 277: the box is narrowest on curtosis (0.3% of its training range), widest on variance (14.5%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.942 = 0.942, i.e. purity discounted by box width.

#### graded_hypothesis, k = 5

Query: variance = -0.6447, skewness = -4.606, curtosis = 8.347, entropy = -2.71; true class 0.

Configuration: metric `graded_hypothesis`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 0. Of 5 retained candidates (out of 949 generated) 5 for class 0, 0 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 4.6925, class 1: 0.0000; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 680 | [-0.6447, 3.446] × [-4.606, 2.951] × [1.027, 8.347] × [-2.71, 0.5461] | 67 | 0 | 1.000 | 0.1257 | 1.801 | 0.7003 | 0.9712 | 0.9430 | yes | yes | no | no |
| 2 | 0 | 477 | [-0.6447, 3.489] × [-4.606, 6.69] × [-1.204, 8.347] × [-2.71, -0.3875] | 49 | 0 | 1.000 | 0.0919 | 1.801 | 0.6623 | 0.9805 | 0.9420 | yes | yes | no | no |
| 3 | 0 | 621 | [-0.6447, 3.395] × [-4.606, 1.148] × [2.14, 8.347] × [-2.71, 2.086] | 58 | 0 | 1.000 | 0.1088 | 1.801 | 0.6941 | 0.9722 | 0.9398 | yes | yes | no | no |
| 4 | 0 | 94 | [-0.6447, 3.272] × [-4.606, 1.784] × [2.116, 8.347] × [-2.71, 0.6133] | 50 | 0 | 1.000 | 0.0938 | 1.801 | 0.7245 | 0.9722 | 0.9348 | yes | yes | no | no |
| 5 | 0 | 361 | [-0.6447, 3.385] × [-4.606, 3.267] × [0.9097, 8.347] × [-2.71, 0.2513] | 56 | 0 | 1.000 | 0.1051 | 1.801 | 0.7041 | 0.9661 | 0.9328 | yes | yes | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 0, source 680): variance ∈ [-0.6447, 3.446], skewness ∈ [-4.606, 2.951], curtosis ∈ [1.027, 8.347], entropy ∈ [-2.71, 0.5461].
  Supporters {26, 30, 60, 63, 65, 119, 141, 145, 155, 158, 174, 178, ...} (55 more, 67 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-0.3839, 3.446], skewness ∈ [-4.486, 2.951], curtosis ∈ [1.027, 8.332], entropy ∈ [-1.735, 0.5461]; it does not contain the query.
  Rank 1, class 0, built from training object 680: the box is narrowest on skewness (28.3% of its training range), widest on curtosis (31.6%); it contains 67 training objects of its class (supporters, 12.6% of that class) and no counterexample. graded_hypothesis scores it certainty 0.971 x proximity 0.971 = 0.943.
- **Candidate 2** (class 0, source 477): variance ∈ [-0.6447, 3.489], skewness ∈ [-4.606, 6.69], curtosis ∈ [-1.204, 8.347], entropy ∈ [-2.71, -0.3875].
  Supporters {26, 46, 53, 61, 77, 133, 141, 145, 158, 209, 222, 226, ...} (37 more, 49 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-0.1668, 3.489], skewness ∈ [-4.486, 6.69], curtosis ∈ [-1.204, 8.09], entropy ∈ [-2.41, -0.3875]; it does not contain the query.
  Rank 2, class 0, built from training object 477: the box is narrowest on entropy (21.7% of its training range), widest on skewness (42.3%); it contains 49 training objects of its class (supporters, 9.2% of that class) and no counterexample. graded_hypothesis scores it certainty 0.961 x proximity 0.980 = 0.942.
- **Candidate 3** (class 0, source 621): variance ∈ [-0.6447, 3.395], skewness ∈ [-4.606, 1.148], curtosis ∈ [2.14, 8.347], entropy ∈ [-2.71, 2.086].
  Supporters {26, 30, 60, 118, 119, 140, 141, 145, 155, 158, 178, 181, ...} (46 more, 58 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-0.3839, 3.395], skewness ∈ [-4.594, 1.148], curtosis ∈ [2.14, 8.332], entropy ∈ [-1.735, 2.086]; it does not contain the query.
  Rank 3, class 0, built from training object 621: the box is narrowest on skewness (21.5% of its training range), widest on entropy (44.9%); it contains 58 training objects of its class (supporters, 10.9% of that class) and no counterexample. graded_hypothesis scores it certainty 0.967 x proximity 0.972 = 0.940.
- **Candidate 4** (class 0, source 94): variance ∈ [-0.6447, 3.272], skewness ∈ [-4.606, 1.784], curtosis ∈ [2.116, 8.347], entropy ∈ [-2.71, 0.6133].
  Supporters {26, 30, 60, 94, 119, 141, 145, 155, 158, 178, 181, 190, ...} (38 more, 50 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-0.3839, 3.272], skewness ∈ [-4.594, 1.784], curtosis ∈ [2.116, 8.332], entropy ∈ [-1.735, 0.6133]; it does not contain the query.
  Rank 4, class 0, built from training object 94: the box is narrowest on skewness (23.9% of its training range), widest on entropy (31.1%); it contains 50 training objects of its class (supporters, 9.4% of that class) and no counterexample. graded_hypothesis scores it certainty 0.962 x proximity 0.972 = 0.935.
- **Candidate 5** (class 0, source 361): variance ∈ [-0.6447, 3.385], skewness ∈ [-4.606, 3.267], curtosis ∈ [0.9097, 8.347], entropy ∈ [-2.71, 0.2513].
  Supporters {26, 30, 60, 63, 65, 119, 141, 145, 155, 158, 181, 190, ...} (44 more, 56 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-0.2481, 3.385], skewness ∈ [-4.486, 3.267], curtosis ∈ [0.9097, 8.09], entropy ∈ [-1.735, 0.2513]; it does not contain the query.
  Rank 5, class 0, built from training object 361: the box is narrowest on entropy (27.7% of its training range), widest on curtosis (32.1%); it contains 56 training objects of its class (supporters, 10.5% of that class) and no counterexample. graded_hypothesis scores it certainty 0.966 x proximity 0.966 = 0.933.

### Object 4: id 817 (true class 1)

Selection rule: the object misclassified by the most of the configurations qw_precision and graded_hypothesis x k in 1, 3, 5, 10.

Decision across budgets (prediction for each k; the explanation below uses the configured k):

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| qw_precision | 1 | 1 | yes | 1.0000 | 1 | {1366} |
| qw_precision | 3 | 1 | yes | 1.0000 | 1 1 1 | {1366, 1122, 939} |
| qw_precision | 5 | 1 | yes | 1.0000 | 1 1 1 1 1 | {1366, 1122, 939, 878, 996} |
| qw_precision | 10 | 1 | yes | 1.0000 | 1 1 1 1 1 1 1 1 1 1 | {1366, 1122, 939, 878, 996, 1300, 982, 1178, 860, 799} |
| graded_hypothesis | 1 | 0 | no | 1.0000 | 0 | {701} |
| graded_hypothesis | 3 | 0 | no | 1.0000 | 0 0 0 | {701, 19, 572} |
| graded_hypothesis | 5 | 0 | no | 1.0000 | 0 0 0 0 0 | {701, 19, 572, 416, 254} |
| graded_hypothesis | 10 | 0 | no | 1.0000 | 0 0 0 0 0 0 0 0 0 0 | {701, 19, 572, 416, 254, 692, 434, 381, 153, 422} |

#### qw_precision, k = 5

Query: variance = -2.588, skewness = 3.865, curtosis = -0.3336, entropy = -1.28; true class 1.

Configuration: metric `qw_precision`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 1. Of 5 retained candidates (out of 949 generated) 0 for class 0, 5 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 0.0000, class 1: 4.9016; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1366 | [-2.588, -2.41] × [3.743, 3.865] × [-0.4022, -0.3336] × [-1.295, -1.28] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9945 | 0.9945 | 0.9945 | yes | no | no | no |
| 2 | 1 | 1122 | [-2.588, -2.029] × [3.847, 3.865] × [-0.6343, -0.3336] × [-1.28, -1.175] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9840 | 0.9840 | 0.9840 | yes | no | no | no |
| 3 | 1 | 939 | [-2.588, -2.053] × [3.838, 3.865] × [-0.7954, -0.3336] × [-1.28, -1.214] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9836 | 0.9836 | 0.9836 | yes | no | no | no |
| 4 | 1 | 878 | [-3.285, -2.588] × [3.865, 4.037] × [-0.4536, -0.3336] × [-1.823, -1.28] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9718 | 0.9718 | 0.9718 | yes | no | no | no |
| 5 | 1 | 996 | [-2.588, -2.314] × [2.084, 3.865] × [-0.4681, -0.3336] × [-1.677, -1.28] | 2 | 0 | 1.000 | 0.0047 | 2.248 | 0.9677 | 0.9945 | 0.9677 | yes | yes | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 1, source 1366): variance ∈ [-2.588, -2.41], skewness ∈ [3.743, 3.865], curtosis ∈ [-0.4022, -0.3336], entropy ∈ [-1.295, -1.28].
  Supporters {1366}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 1, class 1, built from training object 1366: the box is narrowest on entropy (0.1% of its training range), widest on variance (1.3%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.995 = 0.995, i.e. purity discounted by box width.
- **Candidate 2** (class 1, source 1122): variance ∈ [-2.588, -2.029], skewness ∈ [3.847, 3.865], curtosis ∈ [-0.6343, -0.3336], entropy ∈ [-1.28, -1.175].
  Supporters {1122}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 2, class 1, built from training object 1122: the box is narrowest on skewness (0.1% of its training range), widest on variance (4.0%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.984 = 0.984, i.e. purity discounted by box width.
- **Candidate 3** (class 1, source 939): variance ∈ [-2.588, -2.053], skewness ∈ [3.838, 3.865], curtosis ∈ [-0.7954, -0.3336], entropy ∈ [-1.28, -1.214].
  Supporters {939}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 3, class 1, built from training object 939: the box is narrowest on skewness (0.1% of its training range), widest on variance (3.9%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.984 = 0.984, i.e. purity discounted by box width.
- **Candidate 4** (class 1, source 878): variance ∈ [-3.285, -2.588], skewness ∈ [3.865, 4.037], curtosis ∈ [-0.4536, -0.3336], entropy ∈ [-1.823, -1.28].
  Supporters {878}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 4, class 1, built from training object 878: the box is narrowest on curtosis (0.5% of its training range), widest on entropy (5.1%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.972 = 0.972, i.e. purity discounted by box width.
- **Candidate 5** (class 1, source 996): variance ∈ [-2.588, -2.314], skewness ∈ [2.084, 3.865], curtosis ∈ [-0.4681, -0.3336], entropy ∈ [-1.677, -1.28].
  Supporters {996, 1366}; opposers none.
  Closure (bounding box of the supporters): variance ∈ [-2.41, -2.314], skewness ∈ [2.084, 3.743], curtosis ∈ [-0.4681, -0.4022], entropy ∈ [-1.677, -1.295]; it does not contain the query.
  Rank 5, class 1, built from training object 996: the box is narrowest on curtosis (0.6% of its training range), widest on skewness (6.7%); it contains 2 training objects of its class (supporters, 0.5% of that class) and no counterexample. qw_precision scores it precision 1.000 x locality 0.968 = 0.968, i.e. purity discounted by box width.

#### graded_hypothesis, k = 5

Query: variance = -2.588, skewness = 3.865, curtosis = -0.3336, entropy = -1.28; true class 1.

Configuration: metric `graded_hypothesis`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 0. Of 5 retained candidates (out of 949 generated) 5 for class 0, 0 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 4.7662, class 1: 0.0000; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 701 | [-2.588, 5.591] × [3.865, 10.46] × [-4.384, -0.3336] × [-4.338, -1.28] | 76 | 0 | 1.000 | 0.1426 | 1.801 | 0.6755 | 0.9811 | 0.9559 | yes | yes | no | no |
| 2 | 0 | 19 | [-2.588, 5.242] × [3.865, 11.03] × [-4.353, -0.3336] × [-4.101, -1.28] | 71 | 0 | 1.000 | 0.1332 | 1.801 | 0.6824 | 0.9811 | 0.9542 | yes | yes | no | no |
| 3 | 0 | 572 | [-2.588, 5.504] × [3.865, 10.37] × [-4.413, -0.3336] × [-4.021, -1.28] | 67 | 0 | 1.000 | 0.1257 | 1.801 | 0.6851 | 0.9811 | 0.9526 | yes | yes | no | no |
| 4 | 0 | 416 | [-2.588, 4.348] × [3.865, 11.11] × [-4.086, -0.3336] × [-4.254, -1.28] | 68 | 0 | 1.000 | 0.1276 | 1.801 | 0.6971 | 0.9806 | 0.9526 | yes | yes | no | no |
| 5 | 0 | 254 | [-2.588, 4.01] × [3.865, 10.66] × [-4.139, -0.3336] × [-5.065, -1.28] | 64 | 0 | 1.000 | 0.1201 | 1.801 | 0.6878 | 0.9806 | 0.9509 | yes | yes | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 0, source 701): variance ∈ [-2.588, 5.591], skewness ∈ [3.865, 10.46], curtosis ∈ [-4.384, -0.3336], entropy ∈ [-4.338, -1.28].
  Supporters {3, 5, 22, 23, 39, 42, 67, 69, 72, 76, 82, 92, ...} (64 more, 76 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-1.858, 5.591], skewness ∈ [4.43, 10.46], curtosis ∈ [-4.384, -0.3782], entropy ∈ [-4.338, -1.281]; it does not contain the query.
  Rank 1, class 0, built from training object 701: the box is narrowest on curtosis (17.5% of its training range), widest on variance (59.0%); it contains 76 training objects of its class (supporters, 14.3% of that class) and no counterexample. graded_hypothesis scores it certainty 0.974 x proximity 0.981 = 0.956.
- **Candidate 2** (class 0, source 19): variance ∈ [-2.588, 5.242], skewness ∈ [3.865, 11.03], curtosis ∈ [-4.353, -0.3336], entropy ∈ [-4.101, -1.28].
  Supporters {3, 5, 19, 22, 23, 39, 42, 67, 69, 72, 76, 82, ...} (59 more, 71 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-1.858, 5.242], skewness ∈ [4.43, 11.03], curtosis ∈ [-4.353, -0.3782], entropy ∈ [-4.101, -1.281]; it does not contain the query.
  Rank 2, class 0, built from training object 19: the box is narrowest on curtosis (17.4% of its training range), widest on variance (56.5%); it contains 71 training objects of its class (supporters, 13.3% of that class) and no counterexample. graded_hypothesis scores it certainty 0.973 x proximity 0.981 = 0.954.
- **Candidate 3** (class 0, source 572): variance ∈ [-2.588, 5.504], skewness ∈ [3.865, 10.37], curtosis ∈ [-4.413, -0.3336], entropy ∈ [-4.021, -1.28].
  Supporters {3, 5, 22, 23, 39, 42, 67, 69, 72, 76, 82, 92, ...} (55 more, 67 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-1.858, 5.504], skewness ∈ [4.43, 10.37], curtosis ∈ [-4.413, -0.3782], entropy ∈ [-4.021, -1.281]; it does not contain the query.
  Rank 3, class 0, built from training object 572: the box is narrowest on curtosis (17.6% of its training range), widest on variance (58.4%); it contains 67 training objects of its class (supporters, 12.6% of that class) and no counterexample. graded_hypothesis scores it certainty 0.971 x proximity 0.981 = 0.953.
- **Candidate 4** (class 0, source 416): variance ∈ [-2.588, 4.348], skewness ∈ [3.865, 11.11], curtosis ∈ [-4.086, -0.3336], entropy ∈ [-4.254, -1.28].
  Supporters {3, 22, 23, 39, 42, 67, 69, 76, 92, 107, 109, 114, ...} (56 more, 68 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-1.858, 4.348], skewness ∈ [4.43, 11.11], curtosis ∈ [-4.086, -0.3782], entropy ∈ [-4.254, -1.299]; it does not contain the query.
  Rank 4, class 0, built from training object 416: the box is narrowest on curtosis (16.2% of its training range), widest on variance (50.0%); it contains 68 training objects of its class (supporters, 12.8% of that class) and no counterexample. graded_hypothesis scores it certainty 0.971 x proximity 0.981 = 0.953.
- **Candidate 5** (class 0, source 254): variance ∈ [-2.588, 4.01], skewness ∈ [3.865, 10.66], curtosis ∈ [-4.139, -0.3336], entropy ∈ [-5.065, -1.28].
  Supporters {3, 22, 23, 39, 42, 67, 69, 76, 107, 114, 144, 163, ...} (52 more, 64 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-1.858, 4.01], skewness ∈ [4.43, 10.66], curtosis ∈ [-4.139, -0.3782], entropy ∈ [-5.065, -1.299]; it does not contain the query.
  Rank 5, class 0, built from training object 254: the box is narrowest on curtosis (16.4% of its training range), widest on variance (47.6%); it contains 64 training objects of its class (supporters, 12.0% of that class) and no counterexample. graded_hypothesis scores it certainty 0.970 x proximity 0.981 = 0.951.

### Object 5: id 1061 (true class 1)

Selection rule: the object with the smallest margin whose retained candidates vote for both classes.

Decision across budgets (prediction for each k; the explanation below uses the configured k):

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| qw_precision | 1 | 1 | yes | 1.0000 | 1 | {1366} |
| qw_precision | 3 | 1 | yes | 1.0000 | 1 1 1 | {1366, 939, 1122} |
| qw_precision | 5 | 1 | yes | 1.0000 | 1 1 1 1 1 | {1366, 939, 1122, 1300, 996} |
| qw_precision | 10 | 1 | yes | 1.0000 | 1 1 1 1 1 1 1 1 1 1 | {1366, 939, 1122, 1300, 996, 1178, 878, 1118, 1082, 995} |
| graded_hypothesis | 1 | 0 | no | 1.0000 | 0 | {692} |
| graded_hypothesis | 3 | 0 | no | 0.3350 | 0 0 1 | {692, 713, 1078} |
| graded_hypothesis | 5 | 0 | no | 0.2012 | 0 0 1 1 0 | {692, 713, 1078, 1337, 271} |
| graded_hypothesis | 10 | 0 | no | 0.5996 | 0 0 1 1 0 0 0 0 0 0 | {692, 713, 1078, 1337, 271, 72, 756, 203, 323, 144} |

#### qw_precision, k = 5

Query: variance = -2.315, skewness = 3.667, curtosis = -0.6969, entropy = -1.247; true class 1.

Configuration: metric `qw_precision`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 1. Of 5 retained candidates (out of 949 generated) 0 for class 0, 5 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 0.0000, class 1: 4.9252; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1366 | [-2.41, -2.315] × [3.667, 3.743] × [-0.6969, -0.4022] × [-1.295, -1.247] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9933 | 0.9933 | 0.9933 | yes | no | no | no |
| 2 | 1 | 939 | [-2.315, -2.053] × [3.667, 3.838] × [-0.7954, -0.6969] × [-1.247, -1.214] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9918 | 0.9918 | 0.9918 | yes | no | no | no |
| 3 | 1 | 1122 | [-2.315, -2.029] × [3.667, 3.847] × [-0.6969, -0.6343] × [-1.247, -1.175] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9908 | 0.9908 | 0.9908 | yes | no | no | no |
| 4 | 1 | 1300 | [-2.328, -2.315] × [1.438, 3.667] × [-0.8211, -0.6969] × [-1.286, -1.247] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9767 | 0.9767 | 0.9767 | yes | no | no | no |
| 5 | 1 | 996 | [-2.315, -2.314] × [2.084, 3.667] × [-0.6969, -0.4681] × [-1.677, -1.247] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9727 | 0.9727 | 0.9727 | yes | no | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 1, source 1366): variance ∈ [-2.41, -2.315], skewness ∈ [3.667, 3.743], curtosis ∈ [-0.6969, -0.4022], entropy ∈ [-1.295, -1.247].
  Supporters {1366}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 1, class 1, built from training object 1366: the box is narrowest on skewness (0.3% of its training range), widest on curtosis (1.3%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.993 = 0.993, i.e. purity discounted by box width.
- **Candidate 2** (class 1, source 939): variance ∈ [-2.315, -2.053], skewness ∈ [3.667, 3.838], curtosis ∈ [-0.7954, -0.6969], entropy ∈ [-1.247, -1.214].
  Supporters {939}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 2, class 1, built from training object 939: the box is narrowest on entropy (0.3% of its training range), widest on variance (1.9%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.992 = 0.992, i.e. purity discounted by box width.
- **Candidate 3** (class 1, source 1122): variance ∈ [-2.315, -2.029], skewness ∈ [3.667, 3.847], curtosis ∈ [-0.6969, -0.6343], entropy ∈ [-1.247, -1.175].
  Supporters {1122}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 3, class 1, built from training object 1122: the box is narrowest on curtosis (0.3% of its training range), widest on variance (2.1%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.991 = 0.991, i.e. purity discounted by box width.
- **Candidate 4** (class 1, source 1300): variance ∈ [-2.328, -2.315], skewness ∈ [1.438, 3.667], curtosis ∈ [-0.8211, -0.6969], entropy ∈ [-1.286, -1.247].
  Supporters {1300}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 4, class 1, built from training object 1300: the box is narrowest on variance (0.1% of its training range), widest on skewness (8.3%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.977 = 0.977, i.e. purity discounted by box width.
- **Candidate 5** (class 1, source 996): variance ∈ [-2.315, -2.314], skewness ∈ [2.084, 3.667], curtosis ∈ [-0.6969, -0.4681], entropy ∈ [-1.677, -1.247].
  Supporters {996}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 5, class 1, built from training object 996: the box is narrowest on variance (0.0% of its training range), widest on skewness (5.9%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.973 = 0.973, i.e. purity discounted by box width.

#### graded_hypothesis, k = 5

Query: variance = -2.315, skewness = 3.667, curtosis = -0.6969, entropy = -1.247; true class 1.

Configuration: metric `graded_hypothesis`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 0. Of 5 retained candidates (out of 949 generated) 3 for class 0, 2 for class 1; the retained candidates disagree. Vote weights (weighted): class 0: 2.8326, class 1: 1.8836; margin 0.2012 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 692 | [-2.315, 3.977] × [3.667, 11.15] × [-3.927, -0.6969] × [-4.344, -1.247] | 57 | 0 | 1.000 | 0.1069 | 1.801 | 0.7092 | 0.9825 | 0.9492 | yes | yes | no | no |
| 2 | 0 | 713 | [-2.315, 4.096] × [3.667, 10.19] × [-3.932, -0.6969] × [-4.183, -1.247] | 47 | 0 | 1.000 | 0.0882 | 1.801 | 0.7198 | 0.9825 | 0.9424 | yes | yes | no | no |
| 3 | 1 | 1078 | [-2.315, -0.3701] × [-5.554, 3.667] × [-0.6969, 4.775] × [-1.247, 1.547] | 56 | 0 | 1.000 | 0.1311 | 2.248 | 0.7542 | 0.9759 | 0.9423 | yes | yes | no | no |
| 4 | 1 | 1337 | [-2.315, 0.2346] × [-4.515, 3.667] × [-0.6969, 2.119] × [-1.247, 1.445] | 53 | 0 | 1.000 | 0.1241 | 2.248 | 0.7841 | 0.9768 | 0.9413 | yes | yes | no | no |
| 5 | 0 | 271 | [-2.315, 5.391] × [3.667, 9.995] × [-3.808, -0.6969] × [-3.364, -1.247] | 45 | 0 | 1.000 | 0.0844 | 1.801 | 0.7187 | 0.9829 | 0.9411 | yes | yes | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 0, source 692): variance ∈ [-2.315, 3.977], skewness ∈ [3.667, 11.15], curtosis ∈ [-3.927, -0.6969], entropy ∈ [-4.344, -1.247].
  Supporters {22, 23, 39, 67, 69, 76, 107, 109, 114, 120, 144, 163, ...} (45 more, 57 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-1.858, 3.977], skewness ∈ [4.43, 11.15], curtosis ∈ [-3.927, -0.7843], entropy ∈ [-4.344, -1.299]; it does not contain the query.
  Rank 1, class 0, built from training object 692: the box is narrowest on curtosis (14.0% of its training range), widest on variance (45.4%); it contains 57 training objects of its class (supporters, 10.7% of that class) and no counterexample. graded_hypothesis scores it certainty 0.966 x proximity 0.982 = 0.949.
- **Candidate 2** (class 0, source 713): variance ∈ [-2.315, 4.096], skewness ∈ [3.667, 10.19], curtosis ∈ [-3.932, -0.6969], entropy ∈ [-4.183, -1.247].
  Supporters {22, 23, 39, 67, 69, 76, 107, 114, 163, 167, 169, 179, ...} (35 more, 47 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-1.858, 4.096], skewness ∈ [4.43, 10.19], curtosis ∈ [-3.932, -0.7843], entropy ∈ [-4.183, -1.299]; it does not contain the query.
  Rank 2, class 0, built from training object 713: the box is narrowest on curtosis (14.0% of its training range), widest on variance (46.2%); it contains 47 training objects of its class (supporters, 8.8% of that class) and no counterexample. graded_hypothesis scores it certainty 0.959 x proximity 0.982 = 0.942.
- **Candidate 3** (class 1, source 1078): variance ∈ [-2.315, -0.3701], skewness ∈ [-5.554, 3.667], curtosis ∈ [-0.6969, 4.775], entropy ∈ [-1.247, 1.547].
  Supporters {774, 778, 785, 788, 824, 835, 843, 846, 849, 875, 900, 916, ...} (44 more, 56 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-2.314, -0.3701], skewness ∈ [-5.554, 1.571], curtosis ∈ [-0.5555, 4.775], entropy ∈ [-1.122, 1.547]; it does not contain the query.
  Rank 3, class 1, built from training object 1078: the box is narrowest on variance (14.0% of its training range), widest on skewness (34.5%); it contains 56 training objects of its class (supporters, 13.1% of that class) and no counterexample. graded_hypothesis scores it certainty 0.966 x proximity 0.976 = 0.942.
- **Candidate 4** (class 1, source 1337): variance ∈ [-2.315, 0.2346], skewness ∈ [-4.515, 3.667], curtosis ∈ [-0.6969, 2.119], entropy ∈ [-1.247, 1.445].
  Supporters {774, 782, 785, 788, 824, 835, 843, 846, 849, 885, 892, 896, ...} (41 more, 53 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-2.314, 0.2346], skewness ∈ [-4.515, 1.571], curtosis ∈ [-0.6412, 2.119], entropy ∈ [-1.122, 1.445]; it does not contain the query.
  Rank 4, class 1, built from training object 1337: the box is narrowest on curtosis (12.2% of its training range), widest on skewness (30.6%); it contains 53 training objects of its class (supporters, 12.4% of that class) and no counterexample. graded_hypothesis scores it certainty 0.964 x proximity 0.977 = 0.941.
- **Candidate 5** (class 0, source 271): variance ∈ [-2.315, 5.391], skewness ∈ [3.667, 9.995], curtosis ∈ [-3.808, -0.6969], entropy ∈ [-3.364, -1.247].
  Supporters {23, 67, 69, 76, 82, 92, 107, 114, 131, 163, 167, 169, ...} (33 more, 45 in total); opposers none.
  Closure (bounding box of the supporters): variance ∈ [-1.858, 5.391], skewness ∈ [4.43, 9.995], curtosis ∈ [-3.808, -0.7843], entropy ∈ [-3.364, -1.281]; it does not contain the query.
  Rank 5, class 0, built from training object 271: the box is narrowest on curtosis (13.4% of its training range), widest on variance (55.6%); it contains 45 training objects of its class (supporters, 8.4% of that class) and no counterexample. graded_hypothesis scores it certainty 0.957 x proximity 0.983 = 0.941.

### Object 6: id 1121 (true class 1)

Selection rule: the object whose retained candidates have the most opposers under graded_hypothesis at k = 5.

Decision across budgets (prediction for each k; the explanation below uses the configured k):

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| qw_precision | 1 | 1 | yes | 1.0000 | 1 | {938} |
| qw_precision | 3 | 1 | yes | 1.0000 | 1 1 1 | {938, 1365, 1182} |
| qw_precision | 5 | 1 | yes | 1.0000 | 1 1 1 1 1 | {938, 1365, 1182, 816, 1060} |
| qw_precision | 10 | 1 | yes | 1.0000 | 1 1 1 1 1 1 1 1 1 1 | {938, 1365, 1182, 816, 1060, 999, 1243, 877, 1065, 1181} |
| graded_hypothesis | 1 | 1 | yes | 1.0000 | 1 | {1224} |
| graded_hypothesis | 3 | 1 | yes | 1.0000 | 1 1 1 | {1224, 1041, 858} |
| graded_hypothesis | 5 | 1 | yes | 1.0000 | 1 1 1 1 1 | {1224, 1041, 858, 1027, 1271} |
| graded_hypothesis | 10 | 1 | yes | 1.0000 | 1 1 1 1 1 1 1 1 1 1 | {1224, 1041, 858, 1027, 1271, 1333, 1089, 1257, 1353, 1080} |

#### qw_precision, k = 5

Query: variance = -4.676, skewness = -5.664, curtosis = 10.97, entropy = -0.3345; true class 1.

Configuration: metric `qw_precision`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 1. Of 5 retained candidates (out of 949 generated) 0 for class 0, 5 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 0.0000, class 1: 4.9320; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 938 | [-4.676, -4.377] × [-5.664, -5.517] × [10.94, 10.97] × [-0.4082, -0.3345] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9912 | 0.9912 | 0.9912 | yes | no | no | no |
| 2 | 1 | 1365 | [-4.676, -4.505] × [-5.813, -5.664] × [10.89, 10.97] × [-0.5285, -0.3345] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9901 | 0.9901 | 0.9901 | yes | no | no | no |
| 3 | 1 | 1182 | [-5.048, -4.676] × [-5.802, -5.664] × [10.97, 11.24] × [-0.3901, -0.3345] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9877 | 0.9877 | 0.9877 | yes | no | no | no |
| 4 | 1 | 816 | [-4.855, -4.676] × [-5.904, -5.664] × [10.97, 10.98] × [-0.822, -0.3345] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9830 | 0.9830 | 0.9830 | yes | no | no | no |
| 5 | 1 | 1060 | [-4.843, -4.676] × [-5.664, -4.993] × [10.41, 10.97] × [-0.531, -0.3345] | 1 | 0 | 1.000 | 0.0023 | 2.248 | 0.9800 | 0.9800 | 0.9800 | yes | no | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 1, source 938): variance ∈ [-4.676, -4.377], skewness ∈ [-5.664, -5.517], curtosis ∈ [10.94, 10.97], entropy ∈ [-0.4082, -0.3345].
  Supporters {938}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 1, class 1, built from training object 938: the box is narrowest on curtosis (0.1% of its training range), widest on variance (2.2%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.991 = 0.991, i.e. purity discounted by box width.
- **Candidate 2** (class 1, source 1365): variance ∈ [-4.676, -4.505], skewness ∈ [-5.813, -5.664], curtosis ∈ [10.89, 10.97], entropy ∈ [-0.5285, -0.3345].
  Supporters {1365}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 2, class 1, built from training object 1365: the box is narrowest on curtosis (0.4% of its training range), widest on entropy (1.8%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.990 = 0.990, i.e. purity discounted by box width.
- **Candidate 3** (class 1, source 1182): variance ∈ [-5.048, -4.676], skewness ∈ [-5.802, -5.664], curtosis ∈ [10.97, 11.24], entropy ∈ [-0.3901, -0.3345].
  Supporters {1182}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 3, class 1, built from training object 1182: the box is narrowest on skewness (0.5% of its training range), widest on variance (2.7%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.988 = 0.988, i.e. purity discounted by box width.
- **Candidate 4** (class 1, source 816): variance ∈ [-4.855, -4.676], skewness ∈ [-5.904, -5.664], curtosis ∈ [10.97, 10.98], entropy ∈ [-0.822, -0.3345].
  Supporters {816}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 4, class 1, built from training object 816: the box is narrowest on curtosis (0.1% of its training range), widest on entropy (4.6%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.983 = 0.983, i.e. purity discounted by box width.
- **Candidate 5** (class 1, source 1060): variance ∈ [-4.843, -4.676], skewness ∈ [-5.664, -4.993], curtosis ∈ [10.41, 10.97], entropy ∈ [-0.531, -0.3345].
  Supporters {1060}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 5, class 1, built from training object 1060: the box is narrowest on variance (1.2% of its training range), widest on skewness (2.5%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.980 = 0.980, i.e. purity discounted by box width.

#### graded_hypothesis, k = 5

Query: variance = -4.676, skewness = -5.664, curtosis = 10.97, entropy = -0.3345; true class 1.

Configuration: metric `graded_hypothesis`, strategy `shared`, k = 5, weighted vote. Training objects: 960 (class sizes 0: 533, 1: 427).

The classifier predicts class 1. Of 5 retained candidates (out of 949 generated) 0 for class 0, 5 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 0.0000, class 1: 4.6651; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1224 | [-4.676, 0.2688] × [-5.664, 4.987] × [-5.151, 10.97] × [-6.391, -0.3345] | 129 | 3 | 0.977 | 0.3021 | 2.197 | 0.4953 | 0.9925 | 0.9376 | no | no | no | no |
| 2 | 1 | 1041 | [-4.676, 0.2733] × [-5.664, 4.877] × [-4.919, 10.97] × [-5.82, -0.3345] | 128 | 3 | 0.977 | 0.2998 | 2.197 | 0.5122 | 0.9925 | 0.9372 | no | no | no | no |
| 3 | 1 | 858 | [-4.676, 0.2594] × [-5.664, 5.01] × [-5.039, 10.97] × [-6.386, -0.3345] | 128 | 3 | 0.977 | 0.2998 | 2.197 | 0.4966 | 0.9925 | 0.9372 | no | no | no | no |
| 4 | 1 | 1027 | [-4.676, 0.1169] × [-5.664, 3.735] × [-4.438, 10.97] × [-4.374, -0.3345] | 108 | 3 | 0.973 | 0.2529 | 2.187 | 0.5647 | 0.9925 | 0.9274 | no | no | no | no |
| 5 | 1 | 1271 | [-4.676, -0.0715] × [-5.664, 3.741] × [-4.542, 10.97] × [-4.253, -0.3345] | 105 | 3 | 0.972 | 0.2459 | 2.186 | 0.5698 | 0.9925 | 0.9257 | no | no | no | no |

Box columns follow the feature order variance, skewness, curtosis, entropy.

- **Candidate 1** (class 1, source 1224): variance ∈ [-4.676, 0.2688], skewness ∈ [-5.664, 4.987], curtosis ∈ [-5.151, 10.97], entropy ∈ [-6.391, -0.3345].
  Supporters {762, 775, 777, 784, 799, 805, 810, 811, 813, 818, 829, 838, ...} (117 more, 129 in total); opposers {374, 593, 729}.
  Closure (bounding box of the supporters): variance ∈ [-4.377, 0.2688], skewness ∈ [-5.517, 4.987], curtosis ∈ [-5.151, 10.94], entropy ∈ [-6.391, -0.3539]; it does not contain the query.
  Rank 1, class 1, built from training object 1224: the box is narrowest on variance (35.7% of its training range), widest on curtosis (69.7%); it contains 129 training objects of its class (supporters, 30.2% of that class) and 3 counterexamples of another class (opposers). graded_hypothesis scores it certainty 0.945 x proximity 0.992 = 0.938; its opposers differ from its supporters most on curtosis (mean 6.621 versus -1.186).
- **Candidate 2** (class 1, source 1041): variance ∈ [-4.676, 0.2733], skewness ∈ [-5.664, 4.877], curtosis ∈ [-4.919, 10.97], entropy ∈ [-5.82, -0.3345].
  Supporters {762, 775, 777, 784, 799, 805, 810, 811, 813, 818, 829, 838, ...} (116 more, 128 in total); opposers {374, 593, 729}.
  Closure (bounding box of the supporters): variance ∈ [-4.377, 0.2733], skewness ∈ [-5.517, 4.877], curtosis ∈ [-4.919, 10.94], entropy ∈ [-5.82, -0.3539]; it does not contain the query.
  Rank 2, class 1, built from training object 1041: the box is narrowest on variance (35.7% of its training range), widest on curtosis (68.7%); it contains 128 training objects of its class (supporters, 30.0% of that class) and 3 counterexamples of another class (opposers). graded_hypothesis scores it certainty 0.944 x proximity 0.992 = 0.937; its opposers differ from its supporters most on curtosis (mean 6.621 versus -1.186).
- **Candidate 3** (class 1, source 858): variance ∈ [-4.676, 0.2594], skewness ∈ [-5.664, 5.01], curtosis ∈ [-5.039, 10.97], entropy ∈ [-6.386, -0.3345].
  Supporters {762, 775, 777, 784, 799, 805, 810, 811, 813, 818, 829, 838, ...} (116 more, 128 in total); opposers {374, 593, 729}.
  Closure (bounding box of the supporters): variance ∈ [-4.377, 0.2594], skewness ∈ [-5.517, 5.01], curtosis ∈ [-5.039, 10.94], entropy ∈ [-6.386, -0.3539]; it does not contain the query.
  Rank 3, class 1, built from training object 858: the box is narrowest on variance (35.6% of its training range), widest on curtosis (69.2%); it contains 128 training objects of its class (supporters, 30.0% of that class) and 3 counterexamples of another class (opposers). graded_hypothesis scores it certainty 0.944 x proximity 0.992 = 0.937; its opposers differ from its supporters most on curtosis (mean 6.621 versus -1.172).
- **Candidate 4** (class 1, source 1027): variance ∈ [-4.676, 0.1169], skewness ∈ [-5.664, 3.735], curtosis ∈ [-4.438, 10.97], entropy ∈ [-4.374, -0.3345].
  Supporters {762, 775, 777, 799, 805, 810, 811, 813, 829, 838, 860, 865, ...} (96 more, 108 in total); opposers {374, 593, 729}.
  Closure (bounding box of the supporters): variance ∈ [-4.377, 0.1169], skewness ∈ [-5.517, 3.735], curtosis ∈ [-4.438, 10.94], entropy ∈ [-4.374, -0.3539]; it does not contain the query.
  Rank 4, class 1, built from training object 1027: the box is narrowest on variance (34.6% of its training range), widest on curtosis (66.6%); it contains 108 training objects of its class (supporters, 25.3% of that class) and 3 counterexamples of another class (opposers). graded_hypothesis scores it certainty 0.934 x proximity 0.992 = 0.927; its opposers differ from its supporters most on curtosis (mean 6.621 versus -1.154).
- **Candidate 5** (class 1, source 1271): variance ∈ [-4.676, -0.0715], skewness ∈ [-5.664, 3.741], curtosis ∈ [-4.542, 10.97], entropy ∈ [-4.253, -0.3345].
  Supporters {762, 775, 777, 799, 805, 810, 811, 813, 829, 838, 860, 865, ...} (93 more, 105 in total); opposers {374, 593, 729}.
  Closure (bounding box of the supporters): variance ∈ [-4.377, -0.0715], skewness ∈ [-5.517, 3.741], curtosis ∈ [-4.542, 10.94], entropy ∈ [-4.253, -0.3539]; it does not contain the query.
  Rank 5, class 1, built from training object 1271: the box is narrowest on variance (33.2% of its training range), widest on curtosis (67.0%); it contains 105 training objects of its class (supporters, 24.6% of that class) and 3 counterexamples of another class (opposers). graded_hypothesis scores it certainty 0.933 x proximity 0.992 = 0.926; its opposers differ from its supporters most on curtosis (mean 6.621 versus -1.11).

## How explanations differ between metrics and budgets (whole test part)

| metric | k | mean_retained | mean_supporters | mean_opposers | share_trivial | share_unfalsified | share_accepted | share_strict | mean_rel_width | share_unanimous | f1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| locality | 1 | 1.0000 | 1.0194 | 0.0000 | 1.0000 | 1.0000 | 0.0146 | 0.0121 | 0.0111 | 1.0000 | 1.0000 |
| locality | 3 | 3.0000 | 1.0631 | 0.0032 | 0.9644 | 0.9984 | 0.0405 | 0.0235 | 0.0157 | 0.9976 | 0.9973 |
| locality | 5 | 5.0000 | 1.0854 | 0.0073 | 0.9437 | 0.9966 | 0.0573 | 0.0243 | 0.0194 | 0.9879 | 0.9973 |
| locality | 10 | 10.0000 | 1.1228 | 0.0160 | 0.9007 | 0.9920 | 0.0937 | 0.0221 | 0.0267 | 0.9733 | 0.9892 |
| qw_precision | 1 | 1.0000 | 1.0194 | 0.0000 | 1.0000 | 1.0000 | 0.0146 | 0.0121 | 0.0111 | 1.0000 | 1.0000 |
| qw_precision | 3 | 3.0000 | 1.0663 | 0.0000 | 0.9644 | 1.0000 | 0.0421 | 0.0251 | 0.0158 | 1.0000 | 1.0000 |
| qw_precision | 5 | 5.0000 | 1.0922 | 0.0000 | 0.9437 | 1.0000 | 0.0607 | 0.0277 | 0.0195 | 1.0000 | 1.0000 |
| qw_precision | 10 | 10.0000 | 1.1393 | 0.0000 | 0.9012 | 1.0000 | 0.1012 | 0.0296 | 0.0268 | 0.9927 | 1.0000 |
| wracc | 1 | 1.0000 | 137.4660 | 17.3398 | 0.0000 | 0.3083 | 0.3083 | 0.0000 | 0.3774 | 1.0000 | 0.8688 |
| wracc | 3 | 3.0000 | 132.3220 | 17.1901 | 0.0000 | 0.3091 | 0.3091 | 0.0000 | 0.3768 | 0.9199 | 0.8721 |
| wracc | 5 | 5.0000 | 129.3772 | 17.8621 | 0.0000 | 0.3117 | 0.3117 | 0.0000 | 0.3758 | 0.8422 | 0.8728 |
| wracc | 10 | 10.0000 | 122.0505 | 17.6893 | 0.0000 | 0.3214 | 0.3214 | 0.0010 | 0.3693 | 0.7573 | 0.8721 |
| wilson | 1 | 1.0000 | 91.4417 | 0.0655 | 0.0000 | 0.9442 | 0.9442 | 0.0316 | 0.3209 | 1.0000 | 0.9692 |
| wilson | 3 | 3.0000 | 86.8309 | 0.0793 | 0.0000 | 0.9320 | 0.9320 | 0.0316 | 0.3179 | 0.9782 | 0.9861 |
| wilson | 5 | 5.0000 | 84.1029 | 0.1049 | 0.0000 | 0.9141 | 0.9141 | 0.0301 | 0.3147 | 0.9757 | 0.9861 |
| wilson | 10 | 10.0000 | 78.3665 | 0.1425 | 0.0000 | 0.8973 | 0.8973 | 0.0308 | 0.3078 | 0.9587 | 0.9833 |
| graded_hypothesis | 1 | 1.0000 | 85.2718 | 0.0170 | 0.0000 | 0.9879 | 0.9879 | 0.0316 | 0.3064 | 1.0000 | 0.9890 |
| graded_hypothesis | 3 | 3.0000 | 80.7176 | 0.0210 | 0.0000 | 0.9838 | 0.9838 | 0.0316 | 0.3035 | 0.9951 | 0.9890 |
| graded_hypothesis | 5 | 5.0000 | 77.5680 | 0.0238 | 0.0000 | 0.9811 | 0.9811 | 0.0316 | 0.2989 | 0.9927 | 0.9890 |
| graded_hypothesis | 10 | 10.0000 | 72.1663 | 0.0299 | 0.0000 | 0.9740 | 0.9740 | 0.0316 | 0.2930 | 0.9879 | 0.9890 |

Findings at k = 5 (computed from the table above; tied metrics are all listed):
- Share of retained candidates that cover only their source (trivial local candidates): highest `locality`, `qw_precision` (0.9437), lowest `wracc`, `wilson`, `graded_hypothesis` (0.0000).
- Supporters per retained candidate: most `wracc` (129.38), fewest `locality` (1.09).
- Opposers per retained candidate: most `wracc` (17.86), fewest `qw_precision` (0.00).
- Strict formal hypotheses among the retained candidates: most `graded_hypothesis` (0.0316).
- `qw_precision` from k = 1 to k = 10: unanimous predictions 1.0000 -> 0.9927, trivial share 1.0000 -> 0.9012, F1 1.0000 -> 1.0000.
- `graded_hypothesis` from k = 1 to k = 10: unanimous predictions 1.0000 -> 0.9879, trivial share 0.0000 -> 0.0000, F1 0.9890 -> 0.9890.

## What these explanations do not show

- A candidate box is built from the query itself, so its narrowness is partly the query's doing; supporters show
  that similar training objects share the class, not why. Nothing here is causal.
- Relative widths are measured against the training range of each feature; a feature with a long tail makes every
  box look narrow on it.
- A trivial local candidate (it covers only its source) is a nearest-neighbour statement: one training object
  close to the query has this class. Its precision 1.0 rests on that one description.
- An accepted candidate (fp = 0, tp >= 2) is a strict formal hypothesis only if it is also closed, i.e. the bounding
  box of its supporters contains the query; compare `share_accepted` with `share_strict` in the table.
- Vote weights are sums of metric scores, not probabilities; a margin of 1 means only that no retained candidate
  voted for the other class.
- The worked objects are chosen by the stated rules from one split; they illustrate the method and are not a sample
  from which rates can be estimated. The rates are in `explanation_stats.csv`.
