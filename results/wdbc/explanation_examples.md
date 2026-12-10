# Breast Cancer Wisconsin (Diagnostic): example explanations

Fixed split (split 0): 398 training and 171 test objects, 30 features. Configuration chosen by inner validation on the training part (scope overall of `lazy_validated.csv`): `locality/shared/k=3` (validation F1 0.9514; configurations tied at that value: 15); its test F1 on this split is 0.9677. Positive class: 1 (malignant (M)).

### Object 1: id 4 (true class 1)

Selection rule: the correctly classified object of class 1 with the largest margin.

Decision across budgets (prediction for each k; the explanation below uses the configured k):

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| locality | 1 | 1 | yes | 1.0000 | 1 | {498} |
| locality | 3 | 1 | yes | 1.0000 | 1 1 1 | {498, 27, 121} |
| locality | 5 | 1 | yes | 1.0000 | 1 1 1 1 1 | {498, 27, 121, 372, 161} |
| locality | 10 | 1 | yes | 1.0000 | 1 1 1 1 1 1 1 1 1 1 | {498, 27, 121, 372, 161, 432, 156, 516, 535, 29} |

#### locality, k = 3

Query: radius1 = 20.29, texture1 = 14.34, perimeter1 = 135.1, area1 = 1297, smoothness1 = 0.1003, compactness1 = 0.1328, concavity1 = 0.198, concave_points1 = 0.1043, symmetry1 = 0.1809, fractal_dimension1 = 0.05883, radius2 = 0.7572, texture2 = 0.7813, perimeter2 = 5.438, area2 = 94.44, smoothness2 = 0.01149, compactness2 = 0.02461, concavity2 = 0.05688, concave_points2 = 0.01885, symmetry2 = 0.01756, fractal_dimension2 = 0.005115, radius3 = 22.54, texture3 = 16.67, perimeter3 = 152.2, area3 = 1575, smoothness3 = 0.1374, compactness3 = 0.205, concavity3 = 0.4, concave_points3 = 0.1625, symmetry3 = 0.2364, fractal_dimension3 = 0.07678; true class 1.

Configuration: metric `locality`, strategy `shared`, k = 3, weighted vote. Training objects: 398 (class sizes 0: 250, 1: 148).

The classifier predicts class 1. Of 3 retained candidates (out of 398 generated) 0 for class 0, 3 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 0.0000, class 1: 2.8097; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 498 | 1 | 0 | 1.000 | 0.0068 | 2.689 | 0.9433 | 0.9433 | 0.9433 | yes | no | no | no |
| 2 | 1 | 27 | 1 | 0 | 1.000 | 0.0068 | 2.689 | 0.9335 | 0.9335 | 0.9335 | yes | no | no | no |
| 3 | 1 | 121 | 1 | 0 | 1.000 | 0.0068 | 2.689 | 0.9330 | 0.9330 | 0.9330 | yes | no | no | no |

- **Candidate 1** (class 1, source 498): radius1 ∈ [18.49, 20.29], texture1 ∈ [14.34, 17.52], perimeter1 ∈ [121.3, 135.1], area1 ∈ [1068, 1297], smoothness1 ∈ [0.1003, 0.1012], compactness1 ∈ [0.1317, 0.1328], concavity1 ∈ [0.1491, 0.198], concave_points1 ∈ [0.09183, 0.1043], symmetry1 ∈ [0.1809, 0.1832], fractal_dimension1 ∈ [0.05883, 0.06697], radius2 ∈ [0.7572, 0.7923], texture2 ∈ [0.7813, 1.045], perimeter2 ∈ [4.851, 5.438], area2 ∈ [94.44, 95.77], smoothness2 ∈ [0.007974, 0.01149], compactness2 ∈ [0.02461, 0.03214], concavity2 ∈ [0.04435, 0.05688], concave_points2 ∈ [0.01573, 0.01885], symmetry2 ∈ [0.01617, 0.01756], fractal_dimension2 ∈ [0.005115, 0.005255], radius3 ∈ [22.54, 22.75], texture3 ∈ [16.67, 22.88], perimeter3 ∈ [146.4, 152.2], area3 ∈ [1575, 1600], smoothness3 ∈ [0.1374, 0.1412], compactness3 ∈ [0.205, 0.3089], concavity3 ∈ [0.3533, 0.4], concave_points3 ∈ [0.1625, 0.1663], symmetry3 ∈ [0.2364, 0.251], fractal_dimension3 ∈ [0.07678, 0.09445].
  Supporters {498}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 1, class 1, built from training object 498: the box is narrowest on area2 (0.3% of its training range), widest on fractal_dimension1 (17.2%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). locality scores it locality 0.943: only the narrowness of the box counts, not the labels inside it.
- **Candidate 2** (class 1, source 27): radius1 ∈ [18.61, 20.29], texture1 ∈ [14.34, 20.25], perimeter1 ∈ [122.1, 135.1], area1 ∈ [1094, 1297], smoothness1 ∈ [0.0944, 0.1003], compactness1 ∈ [0.1066, 0.1328], concavity1 ∈ [0.149, 0.198], concave_points1 ∈ [0.07731, 0.1043], symmetry1 ∈ [0.1697, 0.1809], fractal_dimension1 ∈ [0.05699, 0.05883], radius2 ∈ [0.7572, 0.8529], texture2 ∈ [0.7813, 1.849], perimeter2 ∈ [5.438, 5.632], area2 ∈ [93.54, 94.44], smoothness2 ∈ [0.01075, 0.01149], compactness2 ∈ [0.02461, 0.02722], concavity2 ∈ [0.05081, 0.05688], concave_points2 ∈ [0.01885, 0.01911], symmetry2 ∈ [0.01756, 0.02293], fractal_dimension2 ∈ [0.004217, 0.005115], radius3 ∈ [21.31, 22.54], texture3 ∈ [16.67, 27.26], perimeter3 ∈ [139.9, 152.2], area3 ∈ [1403, 1575], smoothness3 ∈ [0.1338, 0.1374], compactness3 ∈ [0.205, 0.2117], concavity3 ∈ [0.3446, 0.4], concave_points3 ∈ [0.149, 0.1625], symmetry3 ∈ [0.2341, 0.2364], fractal_dimension3 ∈ [0.07421, 0.07678].
  Supporters {27}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 2, class 1, built from training object 27: the box is narrowest on area2 (0.2% of its training range), widest on texture3 (28.2%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). locality scores it locality 0.933: only the narrowness of the box counts, not the labels inside it.
- **Candidate 3** (class 1, source 121): radius1 ∈ [18.66, 20.29], texture1 ∈ [14.34, 17.12], perimeter1 ∈ [121.4, 135.1], area1 ∈ [1077, 1297], smoothness1 ∈ [0.1003, 0.1054], compactness1 ∈ [0.11, 0.1328], concavity1 ∈ [0.1457, 0.198], concave_points1 ∈ [0.08665, 0.1043], symmetry1 ∈ [0.1809, 0.1966], fractal_dimension1 ∈ [0.05883, 0.06213], radius2 ∈ [0.7128, 0.7572], texture2 ∈ [0.7813, 1.581], perimeter2 ∈ [4.895, 5.438], area2 ∈ [90.47, 94.44], smoothness2 ∈ [0.008102, 0.01149], compactness2 ∈ [0.02101, 0.02461], concavity2 ∈ [0.03342, 0.05688], concave_points2 ∈ [0.01601, 0.01885], symmetry2 ∈ [0.01756, 0.02045], fractal_dimension2 ∈ [0.00457, 0.005115], radius3 ∈ [22.25, 22.54], texture3 ∈ [16.67, 24.9], perimeter3 ∈ [145.4, 152.2], area3 ∈ [1549, 1575], smoothness3 ∈ [0.1374, 0.1503], compactness3 ∈ [0.205, 0.2291], concavity3 ∈ [0.3272, 0.4], concave_points3 ∈ [0.1625, 0.1674], symmetry3 ∈ [0.2364, 0.2894], fractal_dimension3 ∈ [0.07678, 0.08456].
  Supporters {121}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 3, class 1, built from training object 121: the box is narrowest on area2 (0.8% of its training range), widest on texture3 (21.9%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). locality scores it locality 0.933: only the narrowness of the box counts, not the labels inside it.

### Object 2: id 73 (true class 1)

Selection rule: the misclassified object with the largest margin (the most confident error).

Decision across budgets (prediction for each k; the explanation below uses the configured k):

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| locality | 1 | 0 | no | 1.0000 | 0 | {148} |
| locality | 3 | 0 | no | 1.0000 | 0 0 0 | {148, 496, 340} |
| locality | 5 | 0 | no | 0.6017 | 0 0 0 0 1 | {148, 496, 340, 482, 255} |
| locality | 10 | 0 | no | 0.4013 | 0 0 0 0 1 1 0 1 0 0 | {148, 496, 340, 482, 255, 435, 526, 43, 227, 423} |

#### locality, k = 3

Query: radius1 = 13.8, texture1 = 15.79, perimeter1 = 90.43, area1 = 584.1, smoothness1 = 0.1007, compactness1 = 0.128, concavity1 = 0.07789, concave_points1 = 0.05069, symmetry1 = 0.1662, fractal_dimension1 = 0.06566, radius2 = 0.2787, texture2 = 0.6205, perimeter2 = 1.957, area2 = 23.35, smoothness2 = 0.004717, compactness2 = 0.02065, concavity2 = 0.01759, concave_points2 = 0.009206, symmetry2 = 0.0122, fractal_dimension2 = 0.00313, radius3 = 16.57, texture3 = 20.86, perimeter3 = 110.3, area3 = 812.4, smoothness3 = 0.1411, compactness3 = 0.3542, concavity3 = 0.2779, concave_points3 = 0.1383, symmetry3 = 0.2589, fractal_dimension3 = 0.103; true class 1.

Configuration: metric `locality`, strategy `shared`, k = 3, weighted vote. Training objects: 398 (class sizes 0: 250, 1: 148).

The classifier predicts class 0. Of 3 retained candidates (out of 398 generated) 3 for class 0, 0 for class 1; all retained candidates agree. Vote weights (weighted): class 0: 2.8790, class 1: 0.0000; margin 1.0000 (0 = tie, 1 = unanimous).

| rank | class | source | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 148 | 1 | 0 | 1.000 | 0.0040 | 1.592 | 0.9607 | 0.9607 | 0.9607 | yes | no | no | no |
| 2 | 0 | 496 | 1 | 0 | 1.000 | 0.0040 | 1.592 | 0.9595 | 0.9595 | 0.9595 | yes | no | no | no |
| 3 | 0 | 340 | 1 | 0 | 1.000 | 0.0040 | 1.592 | 0.9588 | 0.9588 | 0.9588 | yes | no | no | no |

- **Candidate 1** (class 0, source 148): radius1 ∈ [13.8, 14.44], texture1 ∈ [15.18, 15.79], perimeter1 ∈ [90.43, 93.97], area1 ∈ [584.1, 640.1], smoothness1 ∈ [0.0997, 0.1007], compactness1 ∈ [0.1021, 0.128], concavity1 ∈ [0.07789, 0.08487], concave_points1 ∈ [0.05069, 0.05532], symmetry1 ∈ [0.1662, 0.1724], fractal_dimension1 ∈ [0.06081, 0.06566], radius2 ∈ [0.2406, 0.2787], texture2 ∈ [0.6205, 0.7394], perimeter2 ∈ [1.957, 2.12], area2 ∈ [21.2, 23.35], smoothness2 ∈ [0.004717, 0.005706], compactness2 ∈ [0.02065, 0.02297], concavity2 ∈ [0.01759, 0.03114], concave_points2 ∈ [0.009206, 0.01493], symmetry2 ∈ [0.0122, 0.01454], fractal_dimension2 ∈ [0.002528, 0.00313], radius3 ∈ [15.85, 16.57], texture3 ∈ [19.85, 20.86], perimeter3 ∈ [108.6, 110.3], area3 ∈ [766.9, 812.4], smoothness3 ∈ [0.1316, 0.1411], compactness3 ∈ [0.2735, 0.3542], concavity3 ∈ [0.2779, 0.3103], concave_points3 ∈ [0.1383, 0.1599], symmetry3 ∈ [0.2589, 0.2691], fractal_dimension3 ∈ [0.07683, 0.103].
  Supporters {148}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 1, class 0, built from training object 148: the box is narrowest on area2 (0.4% of its training range), widest on fractal_dimension3 (17.2%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). locality scores it locality 0.961: only the narrowness of the box counts, not the labels inside it.
- **Candidate 2** (class 0, source 496): radius1 ∈ [12.65, 13.8], texture1 ∈ [15.79, 18.17], perimeter1 ∈ [82.69, 90.43], area1 ∈ [485.6, 584.1], smoothness1 ∈ [0.1007, 0.1076], compactness1 ∈ [0.128, 0.1334], concavity1 ∈ [0.07789, 0.08017], concave_points1 ∈ [0.05069, 0.05074], symmetry1 ∈ [0.1641, 0.1662], fractal_dimension1 ∈ [0.06566, 0.06854], radius2 ∈ [0.2324, 0.2787], texture2 ∈ [0.6205, 0.6332], perimeter2 ∈ [1.696, 1.957], area2 ∈ [18.4, 23.35], smoothness2 ∈ [0.004717, 0.005704], compactness2 ∈ [0.02065, 0.02502], concavity2 ∈ [0.01759, 0.02636], concave_points2 ∈ [0.009206, 0.01032], symmetry2 ∈ [0.0122, 0.01759], fractal_dimension2 ∈ [0.00313, 0.003563], radius3 ∈ [14.38, 16.57], texture3 ∈ [20.86, 22.15], perimeter3 ∈ [95.29, 110.3], area3 ∈ [633.7, 812.4], smoothness3 ∈ [0.1411, 0.1533], compactness3 ∈ [0.3542, 0.3842], concavity3 ∈ [0.2779, 0.3582], concave_points3 ∈ [0.1383, 0.1407], symmetry3 ∈ [0.2589, 0.323], fractal_dimension3 ∈ [0.103, 0.1033].
  Supporters {496}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 2, class 0, built from training object 496: the box is narrowest on concave_points1 (0.0% of its training range), widest on symmetry3 (12.6%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). locality scores it locality 0.960: only the narrowness of the box counts, not the labels inside it.
- **Candidate 3** (class 0, source 340): radius1 ∈ [13.8, 14.42], texture1 ∈ [15.79, 16.54], perimeter1 ∈ [90.43, 94.15], area1 ∈ [584.1, 641.2], smoothness1 ∈ [0.09751, 0.1007], compactness1 ∈ [0.1139, 0.128], concavity1 ∈ [0.07789, 0.08007], concave_points1 ∈ [0.04223, 0.05069], symmetry1 ∈ [0.1662, 0.1912], fractal_dimension1 ∈ [0.06412, 0.06566], radius2 ∈ [0.2787, 0.3491], texture2 ∈ [0.6205, 0.7706], perimeter2 ∈ [1.957, 2.677], area2 ∈ [23.35, 32.14], smoothness2 ∈ [0.004577, 0.004717], compactness2 ∈ [0.02065, 0.03053], concavity2 ∈ [0.01759, 0.0384], concave_points2 ∈ [0.009206, 0.01243], symmetry2 ∈ [0.0122, 0.01873], fractal_dimension2 ∈ [0.00313, 0.003373], radius3 ∈ [16.57, 16.67], texture3 ∈ [20.86, 21.51], perimeter3 ∈ [110.3, 111.4], area3 ∈ [812.4, 862.1], smoothness3 ∈ [0.1294, 0.1411], compactness3 ∈ [0.3371, 0.3542], concavity3 ∈ [0.2779, 0.3755], concave_points3 ∈ [0.1383, 0.1414], symmetry3 ∈ [0.2589, 0.3053], fractal_dimension3 ∈ [0.08764, 0.103].
  Supporters {340}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 3, class 0, built from training object 340: the box is narrowest on radius3 (0.4% of its training range), widest on symmetry1 (13.5%); it contains only its source (a trivial local candidate: 1 supporter, no opposer). locality scores it locality 0.959: only the narrowness of the box counts, not the labels inside it.

## Retained candidates over the whole test part (strategy shared)

| metric | k | mean_retained | mean_supporters | mean_opposers | share_trivial | share_unfalsified | share_accepted | share_strict | mean_rel_width | share_unanimous | f1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| locality | 1 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0459 | 1.0000 | 0.9531 |
| locality | 3 | 3.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0506 | 0.9123 | 0.9677 |
| locality | 5 | 5.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0534 | 0.8713 | 0.9516 |
| locality | 10 | 10.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0581 | 0.8012 | 0.9593 |
| qw_precision | 1 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0459 | 1.0000 | 0.9531 |
| qw_precision | 3 | 3.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0506 | 0.9123 | 0.9677 |
| qw_precision | 5 | 5.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0534 | 0.8713 | 0.9516 |
| qw_precision | 10 | 10.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0581 | 0.8012 | 0.9593 |
| wracc | 1 | 1.0000 | 2.2222 | 0.1462 | 0.5439 | 0.9415 | 0.3977 | 0.0000 | 0.1747 | 1.0000 | 0.2447 |
| wracc | 3 | 3.0000 | 1.7135 | 0.0994 | 0.6998 | 0.9552 | 0.2554 | 0.0000 | 0.1461 | 0.7953 | 0.4038 |
| wracc | 5 | 5.0000 | 1.4854 | 0.0643 | 0.7731 | 0.9684 | 0.1953 | 0.0000 | 0.1318 | 0.7368 | 0.4525 |
| wracc | 10 | 10.0000 | 1.2632 | 0.0368 | 0.8673 | 0.9807 | 0.1135 | 0.0000 | 0.1162 | 0.6901 | 0.5130 |
| wilson | 1 | 1.0000 | 2.1228 | 0.0585 | 0.5439 | 0.9532 | 0.4094 | 0.0000 | 0.1599 | 1.0000 | 0.3478 |
| wilson | 3 | 3.0000 | 1.6862 | 0.0721 | 0.6979 | 0.9610 | 0.2632 | 0.0000 | 0.1271 | 0.6842 | 0.6016 |
| wilson | 5 | 5.0000 | 1.4936 | 0.0678 | 0.7684 | 0.9673 | 0.1988 | 0.0000 | 0.1116 | 0.5556 | 0.6080 |
| wilson | 10 | 10.0000 | 1.2737 | 0.0439 | 0.8608 | 0.9743 | 0.1135 | 0.0000 | 0.0919 | 0.4327 | 0.7717 |
| graded_hypothesis | 1 | 1.0000 | 2.0819 | 0.0468 | 0.5439 | 0.9649 | 0.4211 | 0.0000 | 0.1595 | 1.0000 | 0.3478 |
| graded_hypothesis | 3 | 3.0000 | 1.6257 | 0.0331 | 0.7057 | 0.9747 | 0.2690 | 0.0000 | 0.1246 | 0.6550 | 0.6341 |
| graded_hypothesis | 5 | 5.0000 | 1.4304 | 0.0234 | 0.7778 | 0.9813 | 0.2035 | 0.0000 | 0.1085 | 0.5439 | 0.6822 |
| graded_hypothesis | 10 | 10.0000 | 1.2503 | 0.0269 | 0.8749 | 0.9883 | 0.1135 | 0.0000 | 0.0883 | 0.4327 | 0.8372 |

Findings at k = 5 (computed from the table above; tied metrics are all listed):
- Share of retained candidates that cover only their source (trivial local candidates): highest `locality`, `qw_precision` (1.0000), lowest `wilson` (0.7684).
- Supporters per retained candidate: most `wilson` (1.49), fewest `locality`, `qw_precision` (1.00).
- Opposers per retained candidate: most `wilson` (0.07), fewest `locality`, `qw_precision` (0.00).
- Strict formal hypotheses among the retained candidates: most `locality`, `qw_precision`, `wracc`, `wilson`, `graded_hypothesis` (0.0000).
- `qw_precision` from k = 1 to k = 10: unanimous predictions 1.0000 -> 0.8012, trivial share 1.0000 -> 1.0000, F1 0.9531 -> 0.9593.
- `graded_hypothesis` from k = 1 to k = 10: unanimous predictions 1.0000 -> 0.4327, trivial share 0.5439 -> 0.8749, F1 0.3478 -> 0.8372.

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
