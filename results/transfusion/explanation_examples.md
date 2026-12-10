# Blood Transfusion Service Center: example explanations

Fixed split (split 0): 523 training and 225 test objects, 3 features. Configuration chosen by inner validation on the training part (scope overall of `lazy_validated.csv`): `wracc/per_class/k=10` (validation F1 0.4526; configurations tied at that value: 1); its test F1 on this split is 0.4367. Positive class: 1 (donated in March 2007).

### Object 1: id 504 (true class 1)

Selection rule: the correctly classified object of class 1 with the largest margin.

Decision across budgets (prediction for each k; the explanation below uses the configured k):

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| wracc | 1 | 1 | yes | 0.7364 | 1 0 | {215, 493} |
| wracc | 3 | 1 | yes | 0.7551 | 1 1 1 0 0 0 | {215, 90, 510, 493, 494, 486} |
| wracc | 5 | 1 | yes | 0.7636 | 1 1 1 1 1 0 0 0 0 0 | {215, 90, 510, 202, 98, 493, 494, 486, 741, 492} |
| wracc | 10 | 1 | yes | 0.7883 | 1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0 | {215, 90, 510, 202, 98, 54, 145, 624, 63, 287, 493, 494, ...} (8 more, 20 in total) |

#### wracc, k = 10

Query: recency = 0, frequency = 26, time = 76; true class 1.

Configuration: metric `wracc`, strategy `per_class`, k = 10, weighted vote. Training objects: 523 (class sizes 0: 399, 1: 124).

The classifier predicts class 1. Of 20 retained candidates (out of 399 generated) 10 for class 0, 10 for class 1; the retained candidates disagree. Vote weights (weighted): class 0: 0.0670, class 1: 0.5663; margin 0.7883 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 215 | [0, 4] × [1, 26] × [4, 76] | 81 | 120 | 0.403 | 0.6532 | 1.700 | 0.5619 | 0.9625 | 0.0638 | no | no | no | no |
| 2 | 1 | 90 | [0, 4] × [2, 26] × [4, 76] | 75 | 101 | 0.426 | 0.6048 | 1.797 | 0.5687 | 0.9625 | 0.0636 | no | no | no | no |
| 3 | 1 | 510 | [0, 4] × [4, 26] × [4, 76] | 62 | 67 | 0.481 | 0.5000 | 2.027 | 0.5823 | 0.9486 | 0.0601 | no | no | no | no |
| 4 | 1 | 202 | [0, 6] × [2, 26] × [11, 76] | 70 | 99 | 0.414 | 0.5645 | 1.747 | 0.5840 | 0.9693 | 0.0572 | no | no | no | no |
| 5 | 1 | 98 | [0, 4] × [4, 26] × [14, 76] | 59 | 67 | 0.468 | 0.4758 | 1.975 | 0.6170 | 0.9486 | 0.0557 | no | no | no | no |
| 6 | 1 | 54 | [0, 4] × [5, 26] × [14, 76] | 54 | 53 | 0.505 | 0.4355 | 2.129 | 0.6238 | 0.9486 | 0.0547 | no | no | no | no |
| 7 | 1 | 145 | [0, 4] × [3, 26] × [16, 76] | 60 | 74 | 0.448 | 0.4839 | 1.889 | 0.6172 | 0.9625 | 0.0540 | no | no | no | no |
| 8 | 1 | 624 | [0, 13] × [3, 26] × [14, 76] | 78 | 134 | 0.368 | 0.6290 | 1.552 | 0.5697 | 0.9693 | 0.0530 | no | no | no | no |
| 9 | 1 | 63 | [0, 4] × [5, 26] × [16, 76] | 52 | 52 | 0.500 | 0.4194 | 2.109 | 0.6308 | 0.9486 | 0.0523 | no | no | no | no |
| 10 | 1 | 287 | [0, 9] × [2, 26] × [16, 76] | 67 | 101 | 0.399 | 0.5403 | 1.682 | 0.5879 | 0.9693 | 0.0519 | no | no | no | no |
| 11 | 0 | 493 | [0, 23] × [3, 26] × [76, 89] | 31 | 3 | 0.912 | 0.0777 | 1.195 | 0.6948 | 0.9819 | 0.0097 | no | no | no | no |
| 12 | 0 | 494 | [0, 23] × [2, 26] × [76, 87] | 27 | 2 | 0.931 | 0.0677 | 1.220 | 0.6949 | 0.9819 | 0.0093 | no | no | no | no |
| 13 | 0 | 486 | [0, 21] × [6, 26] × [76, 86] | 19 | 1 | 0.950 | 0.0476 | 1.245 | 0.7346 | 0.9819 | 0.0072 | no | no | no | no |
| 14 | 0 | 741 | [0, 23] × [7, 26] × [76, 88] | 22 | 2 | 0.917 | 0.0551 | 1.202 | 0.7255 | 0.9819 | 0.0071 | no | no | no | no |
| 15 | 0 | 492 | [0, 23] × [4, 26] × [76, 87] | 22 | 2 | 0.917 | 0.0551 | 1.202 | 0.7085 | 0.9819 | 0.0071 | no | no | no | no |
| 16 | 0 | 439 | [0, 18] × [8, 26] × [76, 95] | 20 | 2 | 0.909 | 0.0501 | 1.192 | 0.7305 | 0.9819 | 0.0061 | no | no | no | no |
| 17 | 0 | 435 | [0, 16] × [7, 26] × [76, 93] | 22 | 3 | 0.880 | 0.0551 | 1.153 | 0.7396 | 0.9819 | 0.0056 | no | no | no | no |
| 18 | 0 | 473 | [0, 14] × [3, 26] × [76, 83] | 15 | 1 | 0.938 | 0.0376 | 1.229 | 0.7562 | 0.9819 | 0.0053 | no | no | no | no |
| 19 | 0 | 485 | [0, 23] × [4, 26] × [53, 76] | 50 | 12 | 0.806 | 0.1253 | 1.057 | 0.6669 | 0.9864 | 0.0052 | no | no | no | no |
| 20 | 0 | 605 | [0, 4] × [11, 26] × [76, 95] | 10 | 0 | 1.000 | 0.0251 | 1.311 | 0.8140 | 0.9784 | 0.0045 | yes | yes | no | no |

Box columns follow the feature order recency, frequency, time.

- **Candidate 1** (class 1, source 215): recency ∈ [0, 4], frequency ∈ [1, 26], time ∈ [4, 76].
  Supporters {1, 2, 3, 8, 12, 15, 16, 17, 18, 19, 20, 22, ...} (69 more, 81 in total); opposers {7, 10, 13, 21, 26, 29, 30, 46, 50, 59, 60, 62, ...} (108 more, 120 in total).
  Closure (bounding box of the supporters): recency ∈ [0, 4], frequency ∈ [1, 21], time ∈ [4, 75]; it does not contain the query.
  Rank 1, class 1, built from training object 215: the box is narrowest on recency (5.4% of its training range), widest on time (75.0%); it contains 81 training objects of its class (supporters, 65.3% of that class) and 120 counterexamples of another class (opposers). wracc scores it coverage 0.384 x (precision 0.403 - prior 0.237) = 0.0638; its opposers differ from its supporters most on frequency (mean 4.975 versus 7.395).
- **Candidate 2** (class 1, source 90): recency ∈ [0, 4], frequency ∈ [2, 26], time ∈ [4, 76].
  Supporters {1, 2, 3, 8, 12, 15, 16, 17, 18, 19, 20, 22, ...} (63 more, 75 in total); opposers {7, 10, 13, 21, 26, 29, 30, 46, 50, 59, 60, 62, ...} (89 more, 101 in total).
  Closure (bounding box of the supporters): recency ∈ [0, 4], frequency ∈ [2, 21], time ∈ [4, 75]; it does not contain the query.
  Rank 2, class 1, built from training object 90: the box is narrowest on recency (5.4% of its training range), widest on time (75.0%); it contains 75 training objects of its class (supporters, 60.5% of that class) and 101 counterexamples of another class (opposers). wracc scores it coverage 0.337 x (precision 0.426 - prior 0.237) = 0.0636; its opposers differ from its supporters most on frequency (mean 5.723 versus 7.907).
- **Candidate 3** (class 1, source 510): recency ∈ [0, 4], frequency ∈ [4, 26], time ∈ [4, 76].
  Supporters {1, 2, 3, 8, 12, 15, 16, 17, 18, 22, 23, 27, ...} (50 more, 62 in total); opposers {7, 10, 13, 21, 26, 29, 30, 46, 50, 59, 60, 62, ...} (55 more, 67 in total).
  Closure (bounding box of the supporters): recency ∈ [0, 4], frequency ∈ [4, 21], time ∈ [4, 71]; it does not contain the query.
  Rank 3, class 1, built from training object 510: the box is narrowest on recency (5.4% of its training range), widest on time (75.0%); it contains 62 training objects of its class (supporters, 50.0% of that class) and 67 counterexamples of another class (opposers). wracc scores it coverage 0.247 x (precision 0.481 - prior 0.237) = 0.0601; its opposers differ from its supporters most on time (mean 40.78 versus 35.29).
- **Candidate 4** (class 1, source 202): recency ∈ [0, 6], frequency ∈ [2, 26], time ∈ [11, 76].
  Supporters {1, 2, 3, 8, 12, 15, 16, 17, 18, 22, 23, 27, ...} (58 more, 70 in total); opposers {7, 10, 13, 21, 26, 29, 30, 46, 50, 59, 60, 62, ...} (87 more, 99 in total).
  Closure (bounding box of the supporters): recency ∈ [0, 6], frequency ∈ [2, 22], time ∈ [11, 75]; it does not contain the query.
  Rank 4, class 1, built from training object 202: the box is narrowest on recency (8.1% of its training range), widest on time (67.7%); it contains 70 training objects of its class (supporters, 56.5% of that class) and 99 counterexamples of another class (opposers). wracc scores it coverage 0.323 x (precision 0.414 - prior 0.237) = 0.0572; its opposers differ from its supporters most on frequency (mean 5.939 versus 8.629).
- **Candidate 5** (class 1, source 98): recency ∈ [0, 4], frequency ∈ [4, 26], time ∈ [14, 76].
  Supporters {1, 2, 3, 8, 12, 16, 17, 18, 22, 23, 27, 31, ...} (47 more, 59 in total); opposers {7, 10, 13, 21, 26, 29, 30, 46, 50, 59, 60, 62, ...} (55 more, 67 in total).
  Closure (bounding box of the supporters): recency ∈ [0, 4], frequency ∈ [4, 21], time ∈ [14, 71]; it does not contain the query.
  Rank 5, class 1, built from training object 98: the box is narrowest on recency (5.4% of its training range), widest on time (64.6%); it contains 59 training objects of its class (supporters, 47.6% of that class) and 67 counterexamples of another class (opposers). wracc scores it coverage 0.241 x (precision 0.468 - prior 0.237) = 0.0557; its opposers differ from its supporters most on time (mean 40.78 versus 36.63).
- **Candidate 6** (class 1, source 54): recency ∈ [0, 4], frequency ∈ [5, 26], time ∈ [14, 76].
  Supporters {1, 2, 3, 8, 12, 16, 17, 18, 22, 23, 27, 31, ...} (42 more, 54 in total); opposers {7, 10, 13, 21, 26, 29, 30, 46, 50, 59, 60, 62, ...} (41 more, 53 in total).
  Closure (bounding box of the supporters): recency ∈ [0, 4], frequency ∈ [5, 21], time ∈ [14, 71]; it does not contain the query.
  Rank 6, class 1, built from training object 54: the box is narrowest on recency (5.4% of its training range), widest on time (64.6%); it contains 54 training objects of its class (supporters, 43.5% of that class) and 53 counterexamples of another class (opposers). wracc scores it coverage 0.205 x (precision 0.505 - prior 0.237) = 0.0547; its opposers differ from its supporters most on time (mean 44.49 versus 37.78).
- **Candidate 7** (class 1, source 145): recency ∈ [0, 4], frequency ∈ [3, 26], time ∈ [16, 76].
  Supporters {1, 2, 3, 8, 12, 16, 17, 22, 23, 27, 31, 32, ...} (48 more, 60 in total); opposers {7, 10, 13, 21, 29, 30, 46, 50, 59, 60, 62, 65, ...} (62 more, 74 in total).
  Closure (bounding box of the supporters): recency ∈ [0, 4], frequency ∈ [3, 21], time ∈ [16, 75]; it does not contain the query.
  Rank 7, class 1, built from training object 145: the box is narrowest on recency (5.4% of its training range), widest on time (62.5%); it contains 60 training objects of its class (supporters, 48.4% of that class) and 74 counterexamples of another class (opposers). wracc scores it coverage 0.256 x (precision 0.448 - prior 0.237) = 0.0540; its opposers differ from its supporters most on frequency (mean 6.959 versus 9.033).
- **Candidate 8** (class 1, source 624): recency ∈ [0, 13], frequency ∈ [3, 26], time ∈ [14, 76].
  Supporters {1, 2, 3, 8, 12, 16, 17, 18, 22, 23, 27, 31, ...} (66 more, 78 in total); opposers {7, 10, 13, 21, 24, 26, 29, 30, 46, 50, 59, 60, ...} (122 more, 134 in total).
  Closure (bounding box of the supporters): recency ∈ [0, 13], frequency ∈ [3, 22], time ∈ [14, 75]; it does not contain the query.
  Rank 8, class 1, built from training object 624: the box is narrowest on recency (17.6% of its training range), widest on time (64.6%); it contains 78 training objects of its class (supporters, 62.9% of that class) and 134 counterexamples of another class (opposers). wracc scores it coverage 0.405 x (precision 0.368 - prior 0.237) = 0.0530; its opposers differ from its supporters most on frequency (mean 6.91 versus 8.654).
- **Candidate 9** (class 1, source 63): recency ∈ [0, 4], frequency ∈ [5, 26], time ∈ [16, 76].
  Supporters {1, 2, 3, 8, 12, 16, 17, 22, 23, 27, 31, 32, ...} (40 more, 52 in total); opposers {7, 10, 13, 21, 29, 30, 46, 50, 59, 60, 62, 65, ...} (40 more, 52 in total).
  Closure (bounding box of the supporters): recency ∈ [0, 4], frequency ∈ [5, 21], time ∈ [16, 71]; it does not contain the query.
  Rank 9, class 1, built from training object 63: the box is narrowest on recency (5.4% of its training range), widest on time (62.5%); it contains 52 training objects of its class (supporters, 41.9% of that class) and 52 counterexamples of another class (opposers). wracc scores it coverage 0.199 x (precision 0.500 - prior 0.237) = 0.0523; its opposers differ from its supporters most on time (mean 45.08 versus 38.67).
- **Candidate 10** (class 1, source 287): recency ∈ [0, 9], frequency ∈ [2, 26], time ∈ [16, 76].
  Supporters {1, 2, 3, 8, 12, 16, 17, 22, 23, 27, 31, 32, ...} (55 more, 67 in total); opposers {7, 10, 13, 21, 24, 29, 30, 46, 50, 59, 60, 62, ...} (89 more, 101 in total).
  Closure (bounding box of the supporters): recency ∈ [0, 9], frequency ∈ [2, 22], time ∈ [16, 75]; it does not contain the query.
  Rank 10, class 1, built from training object 287: the box is narrowest on recency (12.2% of its training range), widest on time (62.5%); it contains 67 training objects of its class (supporters, 54.0% of that class) and 101 counterexamples of another class (opposers). wracc scores it coverage 0.321 x (precision 0.399 - prior 0.237) = 0.0519; its opposers differ from its supporters most on frequency (mean 6.327 versus 9.03).
- **Candidate 11** (class 0, source 493): recency ∈ [0, 23], frequency ∈ [3, 26], time ∈ [76, 89].
  Supporters {4, 58, 96, 114, 134, 141, 152, 183, 188, 207, 247, 268, ...} (19 more, 31 in total); opposers {243, 432, 639}.
  Closure (bounding box of the supporters): recency ∈ [1, 23], frequency ∈ [3, 24], time ∈ [76, 89]; it does not contain the query.
  Rank 11, class 0, built from training object 493: the box is narrowest on time (13.5% of its training range), widest on frequency (46.9%); it contains 31 training objects of its class (supporters, 7.8% of that class) and 3 counterexamples of another class (opposers). wracc scores it coverage 0.065 x (precision 0.912 - prior 0.763) = 0.0097; its opposers differ from its supporters most on time (mean 85 versus 82.06).
- **Candidate 12** (class 0, source 494): recency ∈ [0, 23], frequency ∈ [2, 26], time ∈ [76, 87].
  Supporters {4, 58, 96, 114, 141, 152, 188, 207, 247, 268, 278, 320, ...} (15 more, 27 in total); opposers {243, 432}.
  Closure (bounding box of the supporters): recency ∈ [1, 23], frequency ∈ [2, 24], time ∈ [76, 87]; it does not contain the query.
  Rank 12, class 0, built from training object 494: the box is narrowest on time (11.5% of its training range), widest on frequency (49.0%); it contains 27 training objects of its class (supporters, 6.8% of that class) and 2 counterexamples of another class (opposers). wracc scores it coverage 0.055 x (precision 0.931 - prior 0.763) = 0.0093; its opposers differ from its supporters most on recency (mean 13.5 versus 10.33).
- **Candidate 13** (class 0, source 486): recency ∈ [0, 21], frequency ∈ [6, 26], time ∈ [76, 86].
  Supporters {4, 58, 96, 114, 141, 152, 188, 207, 247, 268, 278, 320, ...} (7 more, 19 in total); opposers {243}.
  Closure (bounding box of the supporters): recency ∈ [1, 21], frequency ∈ [6, 24], time ∈ [76, 86]; it does not contain the query.
  Rank 13, class 0, built from training object 486: the box is narrowest on time (10.4% of its training range), widest on frequency (40.8%); it contains 19 training objects of its class (supporters, 4.8% of that class) and 1 counterexample of another class (opposers). wracc scores it coverage 0.038 x (precision 0.950 - prior 0.763) = 0.0072; its opposers differ from its supporters most on frequency (mean 17 versus 11.79).
- **Candidate 14** (class 0, source 741): recency ∈ [0, 23], frequency ∈ [7, 26], time ∈ [76, 88].
  Supporters {4, 58, 96, 114, 134, 141, 152, 183, 188, 207, 247, 268, ...} (10 more, 22 in total); opposers {243, 432}.
  Closure (bounding box of the supporters): recency ∈ [1, 23], frequency ∈ [7, 24], time ∈ [76, 88]; it does not contain the query.
  Rank 14, class 0, built from training object 741: the box is narrowest on time (12.5% of its training range), widest on frequency (38.8%); it contains 22 training objects of its class (supporters, 5.5% of that class) and 2 counterexamples of another class (opposers). wracc scores it coverage 0.046 x (precision 0.917 - prior 0.763) = 0.0071; its opposers differ from its supporters most on recency (mean 13.5 versus 8.364).
- **Candidate 15** (class 0, source 492): recency ∈ [0, 23], frequency ∈ [4, 26], time ∈ [76, 87].
  Supporters {4, 58, 96, 114, 141, 152, 188, 207, 247, 268, 278, 320, ...} (10 more, 22 in total); opposers {243, 432}.
  Closure (bounding box of the supporters): recency ∈ [1, 23], frequency ∈ [4, 24], time ∈ [76, 87]; it does not contain the query.
  Rank 15, class 0, built from training object 492: the box is narrowest on time (11.5% of its training range), widest on frequency (44.9%); it contains 22 training objects of its class (supporters, 5.5% of that class) and 2 counterexamples of another class (opposers). wracc scores it coverage 0.046 x (precision 0.917 - prior 0.763) = 0.0071; its opposers differ from its supporters most on recency (mean 13.5 versus 9.773).
- **Candidate 16** (class 0, source 439): recency ∈ [0, 18], frequency ∈ [8, 26], time ∈ [76, 95].
  Supporters {4, 58, 96, 114, 131, 134, 141, 152, 183, 188, 247, 278, ...} (8 more, 20 in total); opposers {243, 639}.
  Closure (bounding box of the supporters): recency ∈ [1, 18], frequency ∈ [8, 24], time ∈ [76, 95]; it does not contain the query.
  Rank 16, class 0, built from training object 439: the box is narrowest on time (19.8% of its training range), widest on frequency (36.7%); it contains 20 training objects of its class (supporters, 5.0% of that class) and 2 counterexamples of another class (opposers). wracc scores it coverage 0.042 x (precision 0.909 - prior 0.763) = 0.0061; its opposers differ from its supporters most on recency (mean 9 versus 7.55).
- **Candidate 17** (class 0, source 435): recency ∈ [0, 16], frequency ∈ [7, 26], time ∈ [76, 93].
  Supporters {4, 58, 96, 114, 134, 141, 152, 183, 188, 207, 247, 268, ...} (10 more, 22 in total); opposers {243, 432, 639}.
  Closure (bounding box of the supporters): recency ∈ [1, 16], frequency ∈ [7, 24], time ∈ [76, 93]; it does not contain the query.
  Rank 17, class 0, built from training object 435: the box is narrowest on time (17.7% of its training range), widest on frequency (38.8%); it contains 22 training objects of its class (supporters, 5.5% of that class) and 3 counterexamples of another class (opposers). wracc scores it coverage 0.048 x (precision 0.880 - prior 0.763) = 0.0056; its opposers differ from its supporters most on recency (mean 11.33 versus 7.5).
- **Candidate 18** (class 0, source 473): recency ∈ [0, 14], frequency ∈ [3, 26], time ∈ [76, 83].
  Supporters {4, 58, 114, 152, 188, 207, 268, 278, 443, 473, 606, 607, ...} (3 more, 15 in total); opposers {243}.
  Closure (bounding box of the supporters): recency ∈ [1, 14], frequency ∈ [3, 24], time ∈ [76, 83]; it does not contain the query.
  Rank 18, class 0, built from training object 473: the box is narrowest on time (7.3% of its training range), widest on frequency (46.9%); it contains 15 training objects of its class (supporters, 3.8% of that class) and 1 counterexample of another class (opposers). wracc scores it coverage 0.031 x (precision 0.938 - prior 0.763) = 0.0053; its opposers differ from its supporters most on frequency (mean 17 versus 9.533).
- **Candidate 19** (class 0, source 485): recency ∈ [0, 23], frequency ∈ [4, 26], time ∈ [53, 76].
  Supporters {10, 30, 65, 106, 109, 115, 140, 201, 203, 207, 235, 239, ...} (38 more, 50 in total); opposers {38, 44, 55, 72, 150, 261, 318, 333, 542, 548, 560, 695}.
  Closure (bounding box of the supporters): recency ∈ [0, 23], frequency ∈ [4, 24], time ∈ [53, 76]; it does not contain the query.
  Rank 19, class 0, built from training object 485: the box is narrowest on time (24.0% of its training range), widest on frequency (44.9%); it contains 50 training objects of its class (supporters, 12.5% of that class) and 12 counterexamples of another class (opposers). wracc scores it coverage 0.119 x (precision 0.806 - prior 0.763) = 0.0052; its opposers differ from its supporters most on frequency (mean 12.75 versus 8.7).
- **Candidate 20** (class 0, source 605): recency ∈ [0, 4], frequency ∈ [11, 26], time ∈ [76, 95].
  Supporters {4, 58, 96, 114, 131, 134, 152, 183, 544, 605}; opposers none.
  Closure (bounding box of the supporters): recency ∈ [1, 4], frequency ∈ [11, 24], time ∈ [77, 95]; it does not contain the query.
  Rank 20, class 0, built from training object 605: the box is narrowest on recency (5.4% of its training range), widest on frequency (30.6%); it contains 10 training objects of its class (supporters, 2.5% of that class) and no counterexample. wracc scores it coverage 0.019 x (precision 1.000 - prior 0.763) = 0.0045.

### Object 2: id 732 (true class 1)

Selection rule: the misclassified object with the largest margin (the most confident error).

Decision across budgets (prediction for each k; the explanation below uses the configured k):

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| wracc | 1 | 0 | no | 0.7391 | 0 1 | {241, 508} |
| wracc | 3 | 0 | no | 0.8083 | 0 0 0 1 1 1 | {241, 635, 141, 508, 17, 502} |
| wracc | 5 | 0 | no | 0.8549 | 0 0 0 0 0 1 1 1 1 1 | {241, 635, 141, 247, 188, 508, 17, 502, 16, 36} |
| wracc | 10 | 0 | no | 0.9178 | 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 | {241, 635, 141, 247, 188, 327, 115, 594, 268, 633, 508, 17, ...} (8 more, 20 in total) |

#### wracc, k = 10

Query: recency = 23, frequency = 1, time = 23; true class 1.

Configuration: metric `wracc`, strategy `per_class`, k = 10, weighted vote. Training objects: 523 (class sizes 0: 399, 1: 124).

The classifier predicts class 0. Of 20 retained candidates (out of 399 generated) 10 for class 0, 10 for class 1; the retained candidates disagree. Vote weights (weighted): class 0: 0.4007, class 1: 0.0172; margin 0.9178 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 241 | [11, 23] × [1, 22] × [23, 98] | 156 | 17 | 0.902 | 0.3910 | 1.182 | 0.5427 | 1.0000 | 0.0459 | no | no | yes | no |
| 2 | 0 | 635 | [11, 23] × [1, 16] × [23, 89] | 150 | 16 | 0.904 | 0.3759 | 1.184 | 0.6147 | 1.0000 | 0.0447 | no | no | yes | no |
| 3 | 0 | 141 | [5, 23] × [1, 14] × [23, 86] | 160 | 20 | 0.889 | 0.4010 | 1.165 | 0.6117 | 1.0000 | 0.0434 | no | no | yes | no |
| 4 | 0 | 247 | [7, 23] × [1, 12] × [23, 86] | 152 | 18 | 0.894 | 0.3810 | 1.172 | 0.6343 | 1.0000 | 0.0426 | no | no | yes | no |
| 5 | 0 | 188 | [8, 23] × [1, 15] × [23, 77] | 149 | 19 | 0.887 | 0.3734 | 1.163 | 0.6497 | 1.0000 | 0.0398 | no | no | yes | no |
| 6 | 0 | 327 | [14, 23] × [1, 16] × [23, 98] | 115 | 9 | 0.927 | 0.2882 | 1.216 | 0.5970 | 1.0000 | 0.0390 | no | no | yes | no |
| 7 | 0 | 115 | [11, 23] × [1, 24] × [23, 64] | 127 | 13 | 0.907 | 0.3183 | 1.189 | 0.6471 | 1.0000 | 0.0386 | no | no | yes | no |
| 8 | 0 | 594 | [5, 23] × [1, 11] × [23, 75] | 143 | 19 | 0.883 | 0.3584 | 1.157 | 0.6703 | 1.0000 | 0.0371 | no | no | yes | no |
| 9 | 0 | 268 | [4, 23] × [1, 7] × [23, 82] | 148 | 22 | 0.871 | 0.3709 | 1.141 | 0.6687 | 1.0000 | 0.0350 | no | no | yes | no |
| 10 | 0 | 633 | [12, 23] × [1, 15] × [23, 71] | 102 | 8 | 0.927 | 0.2556 | 1.215 | 0.6885 | 1.0000 | 0.0346 | no | no | yes | no |
| 11 | 1 | 508 | [2, 23] × [1, 21] × [23, 52] | 56 | 165 | 0.253 | 0.4516 | 1.069 | 0.6687 | 0.9842 | 0.0069 | no | no | no | no |
| 12 | 1 | 17 | [2, 23] × [1, 15] × [23, 49] | 49 | 148 | 0.249 | 0.3952 | 1.049 | 0.7199 | 0.9842 | 0.0044 | no | no | no | no |
| 13 | 1 | 502 | [2, 23] × [1, 34] × [23, 77] | 71 | 222 | 0.242 | 0.5726 | 1.022 | 0.4934 | 0.9842 | 0.0029 | no | no | no | no |
| 14 | 1 | 16 | [2, 23] × [1, 14] × [23, 48] | 47 | 147 | 0.242 | 0.3790 | 1.022 | 0.7302 | 0.9842 | 0.0019 | no | no | no | no |
| 15 | 1 | 36 | [2, 23] × [1, 12] × [23, 47] | 45 | 143 | 0.239 | 0.3629 | 1.010 | 0.7472 | 0.9842 | 0.0008 | no | no | no | no |
| 16 | 1 | 38 | [2, 23] × [1, 14] × [23, 57] | 53 | 170 | 0.238 | 0.4274 | 1.002 | 0.6989 | 0.9842 | 0.0002 | no | no | no | no |
| 17 | 1 | 3 | [2, 23] × [1, 20] × [23, 45] | 41 | 133 | 0.236 | 0.3306 | 0.994 | 0.6998 | 0.9842 | -0.0005 | no | no | no | no |
| 18 | 1 | 500 | [2, 23] × [1, 43] × [23, 86] | 73 | 237 | 0.235 | 0.5887 | 0.993 | 0.4009 | 0.9842 | -0.0010 | no | no | no | no |
| 19 | 1 | 521 | [2, 23] × [1, 11] × [23, 41] | 38 | 126 | 0.232 | 0.3065 | 0.977 | 0.7749 | 0.9842 | -0.0017 | no | no | no | no |
| 20 | 1 | 0 | [2, 23] × [1, 50] × [23, 98] | 78 | 255 | 0.234 | 0.6290 | 0.988 | 0.3117 | 0.9842 | -0.0018 | no | no | no | no |

Box columns follow the feature order recency, frequency, time.

- **Candidate 1** (class 0, source 241): recency ∈ [11, 23], frequency ∈ [1, 22], time ∈ [23, 98].
  Supporters {94, 175, 184, 185, 193, 198, 204, 205, 234, 241, 246, 254, ...} (144 more, 156 in total); opposers {243, 261, 288, 305, 318, 323, 328, 332, 333, 369, 375, 399, ...} (5 more, 17 in total).
  Closure (bounding box of the supporters): recency ∈ [11, 23], frequency ∈ [1, 22], time ∈ [23, 98]; it contains the query.
  Rank 1, class 0, built from training object 241: the box is narrowest on recency (16.2% of its training range), widest on time (78.1%); it contains 156 training objects of its class (supporters, 39.1% of that class) and 17 counterexamples of another class (opposers). wracc scores it coverage 0.331 x (precision 0.902 - prior 0.763) = 0.0459; its opposers differ from its supporters most on recency (mean 13.53 versus 16.62).
- **Candidate 2** (class 0, source 635): recency ∈ [11, 23], frequency ∈ [1, 16], time ∈ [23, 89].
  Supporters {94, 175, 184, 185, 193, 198, 204, 205, 234, 246, 254, 256, ...} (138 more, 150 in total); opposers {261, 288, 305, 318, 323, 328, 332, 333, 369, 375, 399, 432, ...} (4 more, 16 in total).
  Closure (bounding box of the supporters): recency ∈ [11, 23], frequency ∈ [1, 16], time ∈ [23, 89]; it contains the query.
  Rank 2, class 0, built from training object 635: the box is narrowest on recency (16.2% of its training range), widest on time (68.8%); it contains 150 training objects of its class (supporters, 37.6% of that class) and 16 counterexamples of another class (opposers). wracc scores it coverage 0.317 x (precision 0.904 - prior 0.763) = 0.0447; its opposers differ from its supporters most on recency (mean 13.69 versus 16.65).
- **Candidate 3** (class 0, source 141): recency ∈ [5, 23], frequency ∈ [1, 14], time ∈ [23, 86].
  Supporters {94, 141, 175, 184, 185, 193, 198, 199, 204, 205, 233, 234, ...} (148 more, 160 in total); opposers {99, 196, 240, 261, 288, 305, 318, 321, 323, 328, 332, 333, ...} (8 more, 20 in total).
  Closure (bounding box of the supporters): recency ∈ [5, 23], frequency ∈ [1, 14], time ∈ [23, 86]; it contains the query.
  Rank 3, class 0, built from training object 141: the box is narrowest on recency (24.3% of its training range), widest on time (65.6%); it contains 160 training objects of its class (supporters, 40.1% of that class) and 20 counterexamples of another class (opposers). wracc scores it coverage 0.344 x (precision 0.889 - prior 0.763) = 0.0434; its opposers differ from its supporters most on recency (mean 12.15 versus 15.47).
- **Candidate 4** (class 0, source 247): recency ∈ [7, 23], frequency ∈ [1, 12], time ∈ [23, 86].
  Supporters {94, 175, 184, 185, 193, 198, 199, 204, 205, 233, 234, 235, ...} (140 more, 152 in total); opposers {196, 240, 288, 305, 318, 321, 323, 328, 332, 333, 369, 375, ...} (6 more, 18 in total).
  Closure (bounding box of the supporters): recency ∈ [7, 23], frequency ∈ [1, 12], time ∈ [23, 86]; it contains the query.
  Rank 4, class 0, built from training object 247: the box is narrowest on recency (21.6% of its training range), widest on time (65.6%); it contains 152 training objects of its class (supporters, 38.1% of that class) and 18 counterexamples of another class (opposers). wracc scores it coverage 0.325 x (precision 0.894 - prior 0.763) = 0.0426; its opposers differ from its supporters most on recency (mean 12.61 versus 15.73).
- **Candidate 5** (class 0, source 188): recency ∈ [8, 23], frequency ∈ [1, 15], time ∈ [23, 77].
  Supporters {94, 175, 184, 185, 188, 193, 198, 199, 204, 205, 233, 234, ...} (137 more, 149 in total); opposers {196, 240, 261, 288, 305, 318, 321, 323, 328, 332, 333, 369, ...} (7 more, 19 in total).
  Closure (bounding box of the supporters): recency ∈ [8, 23], frequency ∈ [1, 15], time ∈ [23, 77]; it contains the query.
  Rank 5, class 0, built from training object 188: the box is narrowest on recency (20.3% of its training range), widest on time (56.2%); it contains 149 training objects of its class (supporters, 37.3% of that class) and 19 counterexamples of another class (opposers). wracc scores it coverage 0.321 x (precision 0.887 - prior 0.763) = 0.0398; its opposers differ from its supporters most on time (mean 45.47 versus 41.09).
- **Candidate 6** (class 0, source 327): recency ∈ [14, 23], frequency ∈ [1, 16], time ∈ [23, 98].
  Supporters {234, 256, 270, 271, 276, 291, 296, 308, 320, 327, 329, 331, ...} (103 more, 115 in total); opposers {288, 323, 328, 332, 369, 399, 432, 695, 712}.
  Closure (bounding box of the supporters): recency ∈ [14, 23], frequency ∈ [1, 16], time ∈ [23, 98]; it contains the query.
  Rank 6, class 0, built from training object 327: the box is narrowest on recency (12.2% of its training range), widest on time (78.1%); it contains 115 training objects of its class (supporters, 28.8% of that class) and 9 counterexamples of another class (opposers). wracc scores it coverage 0.237 x (precision 0.927 - prior 0.763) = 0.0390; its opposers differ from its supporters most on recency (mean 15.78 versus 18.53).
- **Candidate 7** (class 0, source 115): recency ∈ [11, 23], frequency ∈ [1, 24], time ∈ [23, 64].
  Supporters {94, 115, 175, 184, 185, 193, 198, 204, 205, 234, 246, 254, ...} (115 more, 127 in total); opposers {288, 305, 323, 328, 332, 333, 369, 375, 399, 640, 695, 708, ...} (1 more, 13 in total).
  Closure (bounding box of the supporters): recency ∈ [11, 23], frequency ∈ [1, 24], time ∈ [23, 64]; it contains the query.
  Rank 7, class 0, built from training object 115: the box is narrowest on recency (16.2% of its training range), widest on frequency (46.9%); it contains 127 training objects of its class (supporters, 31.8% of that class) and 13 counterexamples of another class (opposers). wracc scores it coverage 0.268 x (precision 0.907 - prior 0.763) = 0.0386; its opposers differ from its supporters most on recency (mean 13.92 versus 16.66).
- **Candidate 8** (class 0, source 594): recency ∈ [5, 23], frequency ∈ [1, 11], time ∈ [23, 75].
  Supporters {94, 175, 184, 185, 193, 198, 199, 204, 205, 233, 234, 235, ...} (131 more, 143 in total); opposers {99, 196, 240, 288, 305, 318, 321, 323, 328, 332, 333, 369, ...} (7 more, 19 in total).
  Closure (bounding box of the supporters): recency ∈ [5, 23], frequency ∈ [1, 11], time ∈ [23, 75]; it contains the query.
  Rank 8, class 0, built from training object 594: the box is narrowest on frequency (20.4% of its training range), widest on time (54.2%); it contains 143 training objects of its class (supporters, 35.8% of that class) and 19 counterexamples of another class (opposers). wracc scores it coverage 0.310 x (precision 0.883 - prior 0.763) = 0.0371; its opposers differ from its supporters most on recency (mean 12.21 versus 15.62).
- **Candidate 9** (class 0, source 268): recency ∈ [4, 23], frequency ∈ [1, 7], time ∈ [23, 82].
  Supporters {130, 133, 151, 186, 187, 190, 191, 197, 198, 201, 203, 205, ...} (136 more, 148 in total); opposers {99, 110, 121, 189, 242, 265, 288, 305, 321, 328, 332, 333, ...} (10 more, 22 in total).
  Closure (bounding box of the supporters): recency ∈ [4, 23], frequency ∈ [1, 7], time ∈ [23, 82]; it contains the query.
  Rank 9, class 0, built from training object 268: the box is narrowest on frequency (12.2% of its training range), widest on time (61.5%); it contains 148 training objects of its class (supporters, 37.1% of that class) and 22 counterexamples of another class (opposers). wracc scores it coverage 0.325 x (precision 0.871 - prior 0.763) = 0.0350; its opposers differ from its supporters most on recency (mean 9.364 versus 14.1).
- **Candidate 10** (class 0, source 633): recency ∈ [12, 23], frequency ∈ [1, 15], time ∈ [23, 71].
  Supporters {94, 184, 234, 254, 256, 259, 270, 271, 276, 291, 296, 308, ...} (90 more, 102 in total); opposers {288, 323, 328, 332, 369, 399, 695, 712}.
  Closure (bounding box of the supporters): recency ∈ [12, 23], frequency ∈ [1, 15], time ∈ [23, 71]; it contains the query.
  Rank 10, class 0, built from training object 633: the box is narrowest on recency (14.9% of its training range), widest on time (50.0%); it contains 102 training objects of its class (supporters, 25.6% of that class) and 8 counterexamples of another class (opposers). wracc scores it coverage 0.210 x (precision 0.927 - prior 0.763) = 0.0346; its opposers differ from its supporters most on recency (mean 15.75 versus 18.27).
- **Candidate 11** (class 1, source 508): recency ∈ [2, 23], frequency ∈ [1, 21], time ∈ [23, 52].
  Supporters {3, 12, 16, 17, 27, 31, 32, 33, 35, 36, 45, 51, ...} (44 more, 56 in total); opposers {21, 46, 50, 60, 62, 85, 94, 102, 103, 107, 111, 124, ...} (153 more, 165 in total).
  Closure (bounding box of the supporters): recency ∈ [2, 21], frequency ∈ [2, 21], time ∈ [23, 52]; it does not contain the query.
  Rank 11, class 1, built from training object 508: the box is narrowest on recency (28.4% of its training range), widest on frequency (40.8%); it contains 56 training objects of its class (supporters, 45.2% of that class) and 165 counterexamples of another class (opposers). wracc scores it coverage 0.423 x (precision 0.253 - prior 0.237) = 0.0069; its opposers differ from its supporters most on recency (mean 12.25 versus 5.589).
- **Candidate 12** (class 1, source 17): recency ∈ [2, 23], frequency ∈ [1, 15], time ∈ [23, 49].
  Supporters {12, 16, 17, 27, 31, 32, 33, 35, 36, 45, 51, 56, ...} (37 more, 49 in total); opposers {21, 46, 50, 60, 62, 85, 94, 102, 103, 107, 111, 124, ...} (136 more, 148 in total).
  Closure (bounding box of the supporters): recency ∈ [2, 21], frequency ∈ [2, 15], time ∈ [23, 49]; it does not contain the query.
  Rank 12, class 1, built from training object 17: the box is narrowest on time (27.1% of its training range), widest on frequency (28.6%); it contains 49 training objects of its class (supporters, 39.5% of that class) and 148 counterexamples of another class (opposers). wracc scores it coverage 0.377 x (precision 0.249 - prior 0.237) = 0.0044; its opposers differ from its supporters most on recency (mean 12.53 versus 5.388).
- **Candidate 13** (class 1, source 502): recency ∈ [2, 23], frequency ∈ [1, 34], time ∈ [23, 77].
  Supporters {3, 12, 16, 17, 27, 31, 32, 33, 35, 36, 38, 44, ...} (59 more, 71 in total); opposers {10, 21, 46, 50, 60, 62, 65, 85, 94, 102, 103, 107, ...} (210 more, 222 in total).
  Closure (bounding box of the supporters): recency ∈ [2, 21], frequency ∈ [2, 34], time ∈ [23, 77]; it does not contain the query.
  Rank 13, class 1, built from training object 502: the box is narrowest on recency (28.4% of its training range), widest on frequency (67.3%); it contains 71 training objects of its class (supporters, 57.3% of that class) and 222 counterexamples of another class (opposers). wracc scores it coverage 0.560 x (precision 0.242 - prior 0.237) = 0.0029; its opposers differ from its supporters most on recency (mean 11.77 versus 5.62).
- **Candidate 14** (class 1, source 16): recency ∈ [2, 23], frequency ∈ [1, 14], time ∈ [23, 48].
  Supporters {12, 16, 27, 31, 32, 33, 35, 36, 45, 51, 56, 61, ...} (35 more, 47 in total); opposers {21, 46, 50, 60, 85, 94, 102, 103, 107, 111, 124, 130, ...} (135 more, 147 in total).
  Closure (bounding box of the supporters): recency ∈ [2, 21], frequency ∈ [2, 14], time ∈ [23, 48]; it does not contain the query.
  Rank 14, class 1, built from training object 16: the box is narrowest on time (26.0% of its training range), widest on recency (28.4%); it contains 47 training objects of its class (supporters, 37.9% of that class) and 147 counterexamples of another class (opposers). wracc scores it coverage 0.371 x (precision 0.242 - prior 0.237) = 0.0019; its opposers differ from its supporters most on recency (mean 12.6 versus 5.383).
- **Candidate 15** (class 1, source 36): recency ∈ [2, 23], frequency ∈ [1, 12], time ∈ [23, 47].
  Supporters {12, 27, 31, 32, 33, 35, 36, 45, 51, 56, 61, 84, ...} (33 more, 45 in total); opposers {21, 46, 50, 60, 85, 94, 102, 103, 107, 111, 124, 130, ...} (131 more, 143 in total).
  Closure (bounding box of the supporters): recency ∈ [2, 21], frequency ∈ [2, 12], time ∈ [23, 47]; it does not contain the query.
  Rank 15, class 1, built from training object 36: the box is narrowest on frequency (22.4% of its training range), widest on recency (28.4%); it contains 45 training objects of its class (supporters, 36.3% of that class) and 143 counterexamples of another class (opposers). wracc scores it coverage 0.359 x (precision 0.239 - prior 0.237) = 0.0008; its opposers differ from its supporters most on recency (mean 12.55 versus 5.489).
- **Candidate 16** (class 1, source 38): recency ∈ [2, 23], frequency ∈ [1, 14], time ∈ [23, 57].
  Supporters {12, 16, 27, 31, 32, 33, 35, 36, 38, 45, 51, 56, ...} (41 more, 53 in total); opposers {21, 46, 50, 60, 62, 85, 94, 102, 103, 107, 111, 124, ...} (158 more, 170 in total).
  Closure (bounding box of the supporters): recency ∈ [2, 21], frequency ∈ [2, 14], time ∈ [23, 57]; it does not contain the query.
  Rank 16, class 1, built from training object 38: the box is narrowest on frequency (26.5% of its training range), widest on time (35.4%); it contains 53 training objects of its class (supporters, 42.7% of that class) and 170 counterexamples of another class (opposers). wracc scores it coverage 0.426 x (precision 0.238 - prior 0.237) = 0.0002; its opposers differ from its supporters most on recency (mean 12.34 versus 5.774).
- **Candidate 17** (class 1, source 3): recency ∈ [2, 23], frequency ∈ [1, 20], time ∈ [23, 45].
  Supporters {3, 12, 27, 31, 32, 33, 35, 45, 56, 61, 84, 89, ...} (29 more, 41 in total); opposers {21, 46, 60, 85, 94, 102, 103, 107, 124, 130, 133, 136, ...} (121 more, 133 in total).
  Closure (bounding box of the supporters): recency ∈ [2, 21], frequency ∈ [2, 20], time ∈ [23, 45]; it does not contain the query.
  Rank 17, class 1, built from training object 3: the box is narrowest on time (22.9% of its training range), widest on frequency (38.8%); it contains 41 training objects of its class (supporters, 33.1% of that class) and 133 counterexamples of another class (opposers). wracc scores it coverage 0.333 x (precision 0.236 - prior 0.237) = -0.0005; its opposers differ from its supporters most on recency (mean 12.97 versus 5.78).
- **Candidate 18** (class 1, source 500): recency ∈ [2, 23], frequency ∈ [1, 43], time ∈ [23, 86].
  Supporters {3, 12, 16, 17, 27, 31, 32, 33, 35, 36, 38, 44, ...} (61 more, 73 in total); opposers {10, 21, 46, 50, 58, 60, 62, 65, 85, 94, 96, 102, ...} (225 more, 237 in total).
  Closure (bounding box of the supporters): recency ∈ [2, 21], frequency ∈ [2, 43], time ∈ [23, 86]; it does not contain the query.
  Rank 18, class 1, built from training object 500: the box is narrowest on recency (28.4% of its training range), widest on frequency (85.7%); it contains 73 training objects of its class (supporters, 58.9% of that class) and 237 counterexamples of another class (opposers). wracc scores it coverage 0.593 x (precision 0.235 - prior 0.237) = -0.0010; its opposers differ from its supporters most on recency (mean 11.7 versus 5.644).
- **Candidate 19** (class 1, source 521): recency ∈ [2, 23], frequency ∈ [1, 11], time ∈ [23, 41].
  Supporters {12, 31, 32, 33, 35, 45, 56, 61, 84, 89, 97, 99, ...} (26 more, 38 in total); opposers {21, 46, 60, 85, 94, 102, 103, 107, 124, 130, 133, 136, ...} (114 more, 126 in total).
  Closure (bounding box of the supporters): recency ∈ [2, 21], frequency ∈ [2, 11], time ∈ [23, 41]; it does not contain the query.
  Rank 19, class 1, built from training object 521: the box is narrowest on time (18.8% of its training range), widest on recency (28.4%); it contains 38 training objects of its class (supporters, 30.6% of that class) and 126 counterexamples of another class (opposers). wracc scores it coverage 0.314 x (precision 0.232 - prior 0.237) = -0.0017; its opposers differ from its supporters most on recency (mean 13.22 versus 5.974).
- **Candidate 20** (class 1, source 0): recency ∈ [2, 23], frequency ∈ [1, 50], time ∈ [23, 98].
  Supporters {0, 3, 12, 16, 17, 27, 31, 32, 33, 35, 36, 38, ...} (66 more, 78 in total); opposers {10, 21, 46, 50, 58, 60, 62, 65, 85, 94, 96, 102, ...} (243 more, 255 in total).
  Closure (bounding box of the supporters): recency ∈ [2, 21], frequency ∈ [2, 50], time ∈ [23, 98]; it does not contain the query.
  Rank 20, class 1, built from training object 0: the box is narrowest on recency (28.4% of its training range), widest on frequency (100.0%); it contains 78 training objects of its class (supporters, 62.9% of that class) and 255 counterexamples of another class (opposers). wracc scores it coverage 0.637 x (precision 0.234 - prior 0.237) = -0.0018; its opposers differ from its supporters most on recency (mean 11.82 versus 5.705).

## Retained candidates over the whole test part (strategy shared)

| metric | k | mean_retained | mean_supporters | mean_opposers | share_trivial | share_unfalsified | share_accepted | share_strict | mean_rel_width | share_unanimous | f1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| locality | 1 | 1.0000 | 4.2711 | 0.5333 | 0.7689 | 0.7689 | 0.1867 | 0.1244 | 0.0071 | 1.0000 | 0.3393 |
| locality | 3 | 3.0000 | 4.0978 | 1.5230 | 0.5230 | 0.6533 | 0.2059 | 0.1274 | 0.0123 | 0.3378 | 0.4902 |
| locality | 5 | 5.0000 | 4.2498 | 1.9280 | 0.4338 | 0.6213 | 0.2427 | 0.1191 | 0.0160 | 0.2311 | 0.4828 |
| locality | 10 | 10.0000 | 4.8987 | 2.8693 | 0.3342 | 0.5516 | 0.2493 | 0.1004 | 0.0226 | 0.0667 | 0.4603 |
| qw_precision | 1 | 1.0000 | 7.9467 | 0.7378 | 0.7956 | 0.7956 | 0.2044 | 0.1244 | 0.0151 | 1.0000 | 0.3462 |
| qw_precision | 3 | 3.0000 | 7.3437 | 0.7763 | 0.5941 | 0.7970 | 0.2919 | 0.1733 | 0.0195 | 0.6844 | 0.4375 |
| qw_precision | 5 | 5.0000 | 8.9867 | 0.9458 | 0.5058 | 0.7822 | 0.3369 | 0.1716 | 0.0277 | 0.6267 | 0.4565 |
| qw_precision | 10 | 10.0000 | 9.8418 | 1.1978 | 0.4044 | 0.7547 | 0.3831 | 0.1636 | 0.0371 | 0.5333 | 0.4368 |
| wracc | 1 | 1.0000 | 81.0000 | 73.5644 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4561 | 1.0000 | 0.4545 |
| wracc | 3 | 3.0000 | 75.4430 | 70.4652 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3917 | 0.8978 | 0.4425 |
| wracc | 5 | 5.0000 | 72.0791 | 66.3298 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3534 | 0.7556 | 0.4367 |
| wracc | 10 | 10.0000 | 68.8627 | 62.4449 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3187 | 0.4489 | 0.4348 |
| wilson | 1 | 1.0000 | 80.5111 | 9.0267 | 0.0000 | 0.1289 | 0.1289 | 0.0622 | 0.3858 | 1.0000 | 0.0000 |
| wilson | 3 | 3.0000 | 76.2933 | 8.9481 | 0.0000 | 0.1230 | 0.1230 | 0.0770 | 0.3515 | 1.0000 | 0.0000 |
| wilson | 5 | 5.0000 | 74.1298 | 9.0560 | 0.0000 | 0.1076 | 0.1076 | 0.0622 | 0.3142 | 1.0000 | 0.0000 |
| wilson | 10 | 10.0000 | 74.1738 | 10.3031 | 0.0000 | 0.1018 | 0.1018 | 0.0604 | 0.2815 | 1.0000 | 0.0000 |
| graded_hypothesis | 1 | 1.0000 | 27.7511 | 1.6222 | 0.0000 | 0.7067 | 0.7067 | 0.3289 | 0.1902 | 1.0000 | 0.4000 |
| graded_hypothesis | 3 | 3.0000 | 27.6519 | 1.8281 | 0.0000 | 0.6652 | 0.6652 | 0.2963 | 0.1914 | 0.8800 | 0.4235 |
| graded_hypothesis | 5 | 5.0000 | 27.7173 | 1.8809 | 0.0044 | 0.6258 | 0.6258 | 0.2587 | 0.1848 | 0.8311 | 0.4419 |
| graded_hypothesis | 10 | 10.0000 | 27.9622 | 2.3991 | 0.0058 | 0.5520 | 0.5520 | 0.2244 | 0.1646 | 0.8044 | 0.4471 |

Findings at k = 5 (computed from the table above; tied metrics are all listed):
- Share of retained candidates that cover only their source (trivial local candidates): highest `qw_precision` (0.5058), lowest `wracc`, `wilson` (0.0000).
- Supporters per retained candidate: most `wilson` (74.13), fewest `locality` (4.25).
- Opposers per retained candidate: most `wracc` (66.33), fewest `qw_precision` (0.95).
- Strict formal hypotheses among the retained candidates: most `graded_hypothesis` (0.2587).
- `qw_precision` from k = 1 to k = 10: unanimous predictions 1.0000 -> 0.5333, trivial share 0.7956 -> 0.4044, F1 0.3462 -> 0.4368.
- `graded_hypothesis` from k = 1 to k = 10: unanimous predictions 1.0000 -> 0.8044, trivial share 0.0000 -> 0.0058, F1 0.4000 -> 0.4471.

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
