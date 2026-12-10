# README reference fixture: explanation of query 8

Training robots 1-7 (speed, runtime, payload, depth; class + or -), query 8 = (3, 6, 2, 150). Metric `qw_precision`, strategy `shared`, k = 7, so every generated candidate is retained and shown. Bounds are inclusive.

## Check against the README table

| source | expected box | computed box | expected supporters | computed | expected opposers | computed | match | accepted | closed | closure contains query |
|---:|---|---|---|---|---|---|---|---|---|---|
| 2 | [2,3] × [6,6] × [2,3] × [150,200] | [2,3] × [6,6] × [2,3] × [150,200] | {2, 3} | {2, 3} | ∅ | ∅ | yes | yes | no | no |
| 7 | [2,3] × [6,6] × [1,2] × [100,150] | [2,3] × [6,6] × [1,2] × [100,150] | {7} | {7} | {1} | {1} | yes | no | no | no |

Source 2 is accepted (2 supporters, no opposer) but not closed: the bounding box of its supporters 2 and 3 has payload [3, 3] and depth [200, 200] and does not contain the query (payload 2, depth 150), so the candidate is a premise candidate, not a strict formal hypothesis. Source 7 has one supporter (itself) and one opposer, robot 1.

## Full explanation

#### qw_precision, every candidate retained

Query: speed = 3, runtime = 6, payload = 2, depth = 150.

Configuration: metric `qw_precision`, strategy `shared`, k = 7, weighted vote. Training objects: 7 (class sizes +: 5, -: 2).

The classifier predicts class +. Of 7 retained candidates (out of 7 generated) 5 for class +, 2 for class -; the retained candidates disagree. Vote weights (weighted): class +: 3.9375, class -: 0.4375; margin 0.8000 (0 = tie, 1 = unanimous).

| rank | class | source | box | tp | fp | precision | support | lift | locality | proximity | score | unfalsified | accepted | closed | strict hyp. |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | + | 1 | [3, 3] × [6, 6] × [2, 2] × [100, 150] | 1 | 0 | 1.000 | 0.2000 | 1.400 | 0.9375 | 0.9375 | 0.9375 | yes | no | no | no |
| 2 | + | 3 | [3, 3] × [6, 6] × [2, 3] × [150, 200] | 1 | 0 | 1.000 | 0.2000 | 1.400 | 0.8125 | 0.8125 | 0.8125 | yes | no | no | no |
| 3 | + | 5 | [3, 3] × [6, 6] × [1, 2] × [150, 200] | 1 | 0 | 1.000 | 0.2000 | 1.400 | 0.8125 | 0.8125 | 0.8125 | yes | no | no | no |
| 4 | + | 2 | [2, 3] × [6, 6] × [2, 3] × [150, 200] | 2 | 0 | 1.000 | 0.4000 | 1.400 | 0.6875 | 0.8125 | 0.6875 | yes | yes | no | no |
| 5 | + | 4 | [2, 3] × [4, 6] × [2, 2] × [100, 150] | 2 | 0 | 1.000 | 0.4000 | 1.400 | 0.6875 | 0.9375 | 0.6875 | yes | yes | no | no |
| 6 | - | 7 | [2, 3] × [6, 6] × [1, 2] × [100, 150] | 1 | 1 | 0.500 | 0.5000 | 1.750 | 0.6875 | 0.6875 | 0.3438 | no | no | no | no |
| 7 | - | 6 | [1, 3] × [2, 6] × [1, 2] × [150, 300] | 1 | 1 | 0.500 | 0.5000 | 1.750 | 0.1875 | 0.1875 | 0.0938 | no | no | no | no |

Box columns follow the feature order speed, runtime, payload, depth.

- **Candidate 1** (class +, source 1): speed ∈ [3, 3], runtime ∈ [6, 6], payload ∈ [2, 2], depth ∈ [100, 150].
  Supporters {1}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 1, class +, built from training object 1: the box is narrowest on speed (0.0% of its training range), widest on depth (25.0%); 3 of 4 features have width 0 (query and source share the value); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.938 = 0.938, i.e. purity discounted by box width.
- **Candidate 2** (class +, source 3): speed ∈ [3, 3], runtime ∈ [6, 6], payload ∈ [2, 3], depth ∈ [150, 200].
  Supporters {3}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 2, class +, built from training object 3: the box is narrowest on speed (0.0% of its training range), widest on payload (50.0%); 2 of 4 features have width 0 (query and source share the value); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.812 = 0.812, i.e. purity discounted by box width.
- **Candidate 3** (class +, source 5): speed ∈ [3, 3], runtime ∈ [6, 6], payload ∈ [1, 2], depth ∈ [150, 200].
  Supporters {5}; opposers none.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 3, class +, built from training object 5: the box is narrowest on speed (0.0% of its training range), widest on payload (50.0%); 2 of 4 features have width 0 (query and source share the value); it contains only its source (a trivial local candidate: 1 supporter, no opposer). qw_precision scores it precision 1.000 x locality 0.812 = 0.812, i.e. purity discounted by box width.
- **Candidate 4** (class +, source 2): speed ∈ [2, 3], runtime ∈ [6, 6], payload ∈ [2, 3], depth ∈ [150, 200].
  Supporters {2, 3}; opposers none.
  Closure (bounding box of the supporters): speed ∈ [2, 3], runtime ∈ [6, 6], payload ∈ [3, 3], depth ∈ [200, 200]; it does not contain the query.
  Rank 4, class +, built from training object 2: the box is narrowest on runtime (0.0% of its training range), widest on payload (50.0%); it contains 2 training objects of its class (supporters, 40.0% of that class) and no counterexample. qw_precision scores it precision 1.000 x locality 0.688 = 0.688, i.e. purity discounted by box width.
- **Candidate 5** (class +, source 4): speed ∈ [2, 3], runtime ∈ [4, 6], payload ∈ [2, 2], depth ∈ [100, 150].
  Supporters {1, 4}; opposers none.
  Closure (bounding box of the supporters): speed ∈ [2, 3], runtime ∈ [4, 6], payload ∈ [2, 2], depth ∈ [100, 100]; it does not contain the query.
  Rank 5, class +, built from training object 4: the box is narrowest on payload (0.0% of its training range), widest on runtime (50.0%); it contains 2 training objects of its class (supporters, 40.0% of that class) and no counterexample. qw_precision scores it precision 1.000 x locality 0.688 = 0.688, i.e. purity discounted by box width.
- **Candidate 6** (class -, source 7): speed ∈ [2, 3], runtime ∈ [6, 6], payload ∈ [1, 2], depth ∈ [100, 150].
  Supporters {7}; opposers {1}.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 6, class -, built from training object 7: the box is narrowest on runtime (0.0% of its training range), widest on payload (50.0%); it contains 1 training object of its class (supporters, 50.0% of that class) and 1 counterexample of another class (opposers). qw_precision scores it precision 0.500 x locality 0.688 = 0.344, i.e. purity discounted by box width; its opposers differ from its supporters most on speed (mean 3 versus 2).
- **Candidate 7** (class -, source 6): speed ∈ [1, 3], runtime ∈ [2, 6], payload ∈ [1, 2], depth ∈ [150, 300].
  Supporters {6}; opposers {5}.
  Closure: the description of the single supporter; it does not contain the query.
  Rank 7, class -, built from training object 6: the box is narrowest on payload (50.0% of its training range), widest on runtime (100.0%); it contains 1 training object of its class (supporters, 50.0% of that class) and 1 counterexample of another class (opposers). qw_precision scores it precision 0.500 x locality 0.188 = 0.094, i.e. purity discounted by box width; its opposers differ from its supporters most on speed (mean 3 versus 1).

## Decision across budgets

| metric | k | predicted | correct | margin | classes of retained candidates (best first) | sources |
|---|---:|---:|---|---:|---|---|
| qw_precision | 1 | + | - | 1.0000 | + | {1} |
| qw_precision | 3 | + | - | 1.0000 | + + + | {1, 3, 5} |
| qw_precision | 5 | + | - | 1.0000 | + + + + + | {1, 3, 5, 2, 4} |
| qw_precision | 10 | + | - | 0.8000 | + + + + + - - | {1, 3, 5, 2, 4, 7, 6} |
