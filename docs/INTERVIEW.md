# The 10 hardest interview questions

The answers come from this code. The tables come straight from the results files.

## 1. Did the graph model beat Random Forest?

"No. On its own, no graph network beat it. Adding a graph network's score to the forest gave a small gain on the time-safe data, but it led in fewer than half of the periods, so I do not call it a clear win."

<!-- result:headline -->
**Time-safe track (no flagged column).** Chosen on validation: Random Forest + cross-fitted graph score. On the test period it scored F1 0.551 ± 0.020 and area under the precision-recall curve 0.573 ± 0.009. The highest test score came from Random Forest + graph embedding (0.606). That was not the model chosen on validation. We keep the validation choice. The graph network chosen on validation, on its own (GraphSAGE, 0.442), scored lower than Random Forest (0.545). Random Forest + cross-fitted graph score against Random Forest: +0.028 in area, rough 95 percent interval +0.002 to +0.051, ahead in 7 of 15 time steps. That is no clear difference.

**Paper track (all features, uses later information).** Chosen on validation: Random Forest. On the test period it scored F1 0.717 ± 0.008 and area under the precision-recall curve 0.795 ± 0.002. The highest test score came from Random Forest + cross-fitted graph score (0.801). That was not the model chosen on validation. We keep the validation choice. The graph network chosen on validation, on its own (GraphSAGE, 0.661), scored lower than Random Forest (0.795). Random Forest against GraphSAGE: +0.132 in area, rough 95 percent interval +0.076 to +0.213, ahead in 11 of 15 time steps. That is a clear lead.
<!-- end:headline -->

Then explain why Random Forest is hard to beat here. Elliptic's features already summarise each transaction's neighbours, so much of the graph is in the table before any network sees it. `pipeline.py` picks the winner on validation, so a lucky test score cannot change the choice. That mattered: another combination scored higher on the test period, and I kept the validation choice.

<!-- result:key_numbers -->
| Change | Before | After | Difference |
|---|---|---|---|
| Remove the flagged columns (Random Forest) | all features 0.795 | time-safe 0.545 | -0.250 |
| Add neighbour features (Random Forest, time-safe track) | without 0.382 | with 0.545 | +0.163 |
| Add graph links (GraphSAGE, time-safe track) | without 0.473 | with 0.442 | -0.031 |
| Add graph links (Graph convolutional network, time-safe track) | without 0.479 | with 0.269 | -0.210 |
| Best network instead of Random Forest (time-safe track) | forest 0.545 | GraphSAGE 0.442 | -0.103 |
| Give the network's score to the forest (time-safe track) | forest alone 0.545 | with score 0.573 | +0.028 |
| Add neighbour features (Random Forest, paper track) | without 0.787 | with 0.795 | +0.007 |
| Add graph links (GraphSAGE, paper track) | without 0.607 | with 0.661 | +0.054 |
| Add graph links (Graph convolutional network, paper track) | without 0.594 | with 0.677 | +0.083 |
| Best network instead of Random Forest (paper track) | forest 0.795 | GraphSAGE 0.661 | -0.134 |
| Give the network's score to the forest (paper track) | forest alone 0.795 | with score 0.801 | +0.006 |

Area under the precision-recall curve on the test period, mean over seeds. Source: `results/summary.json`.
<!-- end:key_numbers -->

## 2. How do you know that nothing from the future reached training?

Three guards. `GraphData.slice_steps` gives tuning a graph that ends at step 34, so later rows are not in memory for it. `load_graph` stops if any link crosses time steps. `test_tuning_and_selection_never_read_the_test_period` replaces all later data with nonsense and checks that every choice stays the same.

Then say what is not covered: Elliptic appears to have standardised the columns over the whole data set, and we cannot undo that.

## 3. Elliptic says its own features leak. Is your project still valid?

As a reproduction, yes. As an estimate of real use, only the time-safe track counts, and its scores are much lower. The fall is roughly the most that leakage could explain, because the dropped columns also held honest signal. It drops the 108 flagged columns and allows messages only from payer to payee. The service refuses to start with a model that breaks either rule. Two doubts remain, and both are in the README: parent columns f95 to f130 may inherit the address-history problem, and the scaling used all periods.

## 4. Why can graph convolution leak even with one-way links?

It divides each message by the number of links at both ends. If the payer's outgoing links were counted, a score would reveal how many payments that payer made later. PyTorch Geometric counts incoming links, so forward messages are safe. `tests/test_graph_nets.py` removes all later transactions and checks that the score does not change.

## 5. Performance drops sharply after step 43. Why, and what would you do?

The paper reports that a dark market closed then, so illicit behaviour changed. Few illicit cases explain part of it, but steps 43 and 44 have 24 each and the models miss nearly all of them. A forest refitted on every earlier step also fails at step 43, so the new cases do not look like the old ones. By step 49 the refitted forest works again, so the pattern can be learned once labels exist. This is strong evidence, not proof.

<!-- result:periods -->
**Time-safe track (no flagged column), F1 by time step**

| Time step | Labelled | Illicit | Random Forest + cross-fitted graph score | Random Forest | GraphSAGE | Random Forest refitted at each step |
|---|---|---|---|---|---|---|
| 35 | 1341 | 182 | 0.862 ± 0.015 | 0.857 ± 0.009 | 0.778 ± 0.011 | 0.863 |
| 36 | 1708 | 33 | 0.748 ± 0.020 | 0.743 ± 0.025 | 0.317 ± 0.015 | 0.806 |
| 37 | 498 | 40 | 0.725 ± 0.025 | 0.721 ± 0.020 | 0.501 ± 0.033 | 0.644 |
| 38 | 756 | 111 | 0.688 ± 0.005 | 0.675 ± 0.005 | 0.585 ± 0.012 | 0.779 |
| 39 | 1183 | 81 | 0.450 ± 0.023 | 0.420 ± 0.012 | 0.060 ± 0.020 | 0.700 |
| 40 | 1211 | 112 | 0.460 ± 0.031 | 0.389 ± 0.028 | 0.318 ± 0.043 | 0.606 |
| 41 | 1132 | 116 | 0.451 ± 0.072 | 0.398 ± 0.032 | 0.250 ± 0.067 | 0.841 |
| 42 | 2154 | 239 | 0.587 ± 0.054 | 0.527 ± 0.018 | 0.302 ± 0.051 | 0.823 |
| 43 | 1370 | 24 | 0.089 ± 0.063 | 0.011 ± 0.024 | 0.000 | 0.062 |
| 44 | 1591 | 24 | 0.040 ± 0.003 | 0.072 ± 0.012 | 0.031 ± 0.043 | 0.138 |
| 45 | 1221 | 5 | 0.000 | 0.000 | 0.000 | 0.000 |
| 46 | 712 | 2 | 0.377 ± 0.051 | 0.377 ± 0.051 | 0.000 | 0.667 |
| 47 | 846 | 22 | 0.018 ± 0.025 | 0.045 ± 0.001 | 0.000 | 0.000 |
| 48 | 471 | 36 | 0.000 | 0.064 ± 0.015 | 0.000 | 0.000 |
| 49 | 476 | 56 | 0.058 ± 0.026 | 0.117 ± 0.037 | 0.014 ± 0.019 | 0.494 |

Random Forest + cross-fitted graph score: F1 0.642 over steps 35 to 42, and 0.043 from step 43 on.

**Paper track (all features, uses later information), F1 by time step**

| Time step | Labelled | Illicit | Random Forest | GraphSAGE | Random Forest refitted at each step |
|---|---|---|---|---|---|
| 35 | 1341 | 182 | 0.948 ± 0.005 | 0.887 ± 0.006 | 0.954 |
| 36 | 1708 | 33 | 0.674 ± 0.043 | 0.578 ± 0.056 | 0.868 |
| 37 | 498 | 40 | 0.803 ± 0.019 | 0.630 ± 0.021 | 0.788 |
| 38 | 756 | 111 | 0.915 ± 0.004 | 0.810 ± 0.011 | 0.939 |
| 39 | 1183 | 81 | 0.809 ± 0.011 | 0.676 ± 0.087 | 0.955 |
| 40 | 1211 | 112 | 0.713 ± 0.010 | 0.555 ± 0.017 | 0.789 |
| 41 | 1132 | 116 | 0.924 ± 0.006 | 0.683 ± 0.029 | 0.956 |
| 42 | 2154 | 239 | 0.836 ± 0.004 | 0.781 ± 0.027 | 0.869 |
| 43 | 1370 | 24 | 0.000 | 0.000 | 0.000 |
| 44 | 1591 | 24 | 0.024 ± 0.009 | 0.066 ± 0.002 | 0.050 |
| 45 | 1221 | 5 | 0.000 | 0.000 | 0.000 |
| 46 | 712 | 2 | 0.082 ± 0.006 | 0.000 | 0.500 |
| 47 | 846 | 22 | 0.000 | 0.000 | 0.154 |
| 48 | 471 | 36 | 0.000 | 0.000 | 0.195 |
| 49 | 476 | 56 | 0.028 ± 0.001 | 0.029 ± 0.001 | 0.821 |

Random Forest: F1 0.852 over steps 35 to 42, and 0.018 from step 43 on.

The refitted forest uses one seed and assumes that all earlier labels arrive at once.

![F1 by time step](../results/figures/f1_by_time_step.png)

Source: `results/summary.json` and `results/rolling_retrain.json`.
<!-- end:periods -->

In production, I would watch the alert rate and score distribution every period, collect labels faster for unusual cases, and keep a second model that detects unfamiliar transactions.

## 6. How did you choose the threshold?

By cost, on validation steps only. `cheapest_threshold` tries every distinct score and picks the lowest value of 20 × misses + false alarms. The 20 is my assumption, so I show ratios from 5 to 100. In a real team I would replace it with the average loss from a missed case and the cost of a review. 

**Then admit that it failed.** The threshold came out very low, because illicit cases were far more common in the validation steps than in the test steps. On the test period it would alert on most transactions. I did not pick a new one, because that would be tuning on the test period. In production I would set it on recent data and cap it at the number of alerts the team can review.

<!-- result:threshold -->
| Cost of a miss to a false alarm | Threshold | Precision | Recall | Test cost | Cost at threshold 0.5 | Cost with no alerts | Cost if everything is an alert |
|---|---|---|---|---|---|---|---|
| 5 to 1 | 0.400 | 0.580 ± 0.037 | 0.563 ± 0.015 | 2,811 | 3,176 | 5,415 | 15,587 |
| 10 to 1 | 0.060 | 0.086 ± 0.006 | 0.992 ± 0.004 | 11,524 | 6,155 | 10,830 | 15,587 |
| 20 to 1 (assumed) | 0.050 | 0.081 ± 0.005 | 0.994 ± 0.002 | 12,346 | 12,113 | 21,660 | 15,587 |
| 50 to 1 | 0.050 | 0.081 ± 0.005 | 0.994 ± 0.002 | 12,526 | 29,987 | 54,150 | 15,587 |
| 100 to 1 | 0.050 | 0.081 ± 0.005 | 0.994 ± 0.002 | 12,826 | 59,777 | 108,300 | 15,587 |

Model: Random Forest + cross-fitted graph score, time-safe track. Costs are in units of one false alarm. Thresholds come from validation steps 30 to 34, scored by models fitted on steps 1 to 29. They are then used on models refitted on steps 1 to 34, so a chosen threshold can cost more than 0.5 on the test period. Source: `results/selection.json` and `results/summary.json`.

**At the assumed ratio, the chosen threshold raises an alert on 80% of the labelled test transactions, and 8% of those alerts are right.** It costs more than a threshold of 0.5. Illicit cases are 16.8% of labelled transactions in the validation steps, but 6.5% in the test steps.
<!-- end:threshold -->

## 7. Why not report accuracy, or the area under the usual receiver operating curve?

With few illicit cases, calling everything licit gives high accuracy. The receiver operating curve uses the false alarm rate, which stays small even when false alarms outnumber true alerts, because there are so many licit cases. The precision-recall curve shows the share of alerts that are wrong, which is what an investigation team feels.

## 8. What is wrong with feeding embeddings to a Random Forest, as the paper does?

The network has already seen the training labels, so its embeddings look more reliable on training rows than on new ones. The forest learns to trust them too much. My alternative cuts training into four blocks and scores each with a network that never saw its labels. One cost: early blocks are scored by networks trained on later ones. That stays inside the training period, but it is not strictly forward in time.

## 9. Some of your numbers do not match the paper. Is your code wrong?

"The main finding matches: Random Forest wins, and its F1 on all features is within 0.02. Most of the other rows do not match." The limit of 0.02 was fixed before the run.

<!-- result:reproduction -->
| Model | Input | Paper precision | Paper recall | Paper F1 | Our precision | Our recall | Our F1 | F1 gap | Match within 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | AF | 0.404 | 0.593 | 0.481 | 0.319 | 0.704 | 0.439 | -0.042 | **no** |
| Logistic regression | AF+NE | 0.537 | 0.528 | 0.533 | 0.648 ± 0.036 | 0.434 ± 0.035 | 0.519 ± 0.027 | -0.014 | yes |
| Logistic regression | LF | 0.348 | 0.668 | 0.457 | 0.395 | 0.714 | 0.508 | +0.051 | **no** |
| Logistic regression | LF+NE | 0.518 | 0.571 | 0.543 | 0.642 ± 0.056 | 0.414 ± 0.036 | 0.502 ± 0.033 | -0.041 | **no** |
| Random Forest | AF | 0.956 | 0.670 | 0.788 | 0.912 ± 0.017 | 0.723 ± 0.002 | 0.806 ± 0.007 | +0.018 | yes |
| Random Forest | AF+NE | 0.971 | 0.675 | 0.796 | 0.923 ± 0.020 | 0.717 ± 0.001 | 0.807 ± 0.007 | +0.011 | yes |
| Random Forest | LF | 0.803 | 0.611 | 0.694 | 0.833 ± 0.011 | 0.702 ± 0.007 | 0.762 ± 0.005 | +0.068 | **no** |
| Random Forest | LF+NE | 0.878 | 0.668 | 0.759 | 0.898 ± 0.037 | 0.709 ± 0.007 | 0.792 ± 0.011 | +0.033 | **no** |
| Multilayer perceptron | AF | 0.694 | 0.617 | 0.653 | 0.551 ± 0.011 | 0.538 ± 0.011 | 0.544 ± 0.010 | -0.109 | **no** |
| Multilayer perceptron | AF+NE | 0.780 | 0.617 | 0.689 | 0.760 ± 0.074 | 0.418 ± 0.032 | 0.537 ± 0.029 | -0.152 | **no** |
| Multilayer perceptron | LF | 0.637 | 0.662 | 0.649 | 0.901 ± 0.016 | 0.639 ± 0.001 | 0.748 ± 0.006 | +0.099 | **no** |
| Multilayer perceptron | LF+NE | 0.682 | 0.578 | 0.626 | 0.783 ± 0.047 | 0.402 ± 0.050 | 0.530 ± 0.050 | -0.096 | **no** |
| Graph convolutional network | AF, links both ways | 0.812 | 0.512 | 0.628 | 0.720 ± 0.043 | 0.441 ± 0.020 | 0.546 ± 0.009 | -0.082 | **no** |
| Graph convolutional network | AF, links forward only | 0.812 | 0.512 | 0.628 | 0.326 ± 0.061 | 0.395 ± 0.017 | 0.354 ± 0.032 | -0.274 | **no** (not counted) |
| Graph convolutional network with skip | AF, links both ways | 0.812 | 0.623 | 0.705 | 0.773 ± 0.036 | 0.484 ± 0.017 | 0.594 ± 0.007 | -0.111 | **no** |
| Graph convolutional network with skip | AF, links forward only | 0.812 | 0.623 | 0.705 | 0.461 ± 0.081 | 0.467 ± 0.019 | 0.462 ± 0.049 | -0.243 | **no** (not counted) |

3 of the paper's 14 rows match, meaning our mean F1 is within 0.02 of its F1. The paper does not state the direction of links. We chose both ways as the main reading before the run, so the forward rows are shown but not counted. LF: local features. AF: all features. NE: node embeddings. The paper gives no seeds, so its numbers have no spread. Source: `results/summary.json` and `paper/published_numbers.json`.
<!-- end:reproduction -->

Then explain what can be checked. The SQL output equals PyTorch Geometric's loader, so data and split agree. Link direction alone moves the graph network's F1 by a wide margin, and the paper does not state it. It also leaves out seeds, scaling, batch size and class weights. It also contradicts itself: the plain graph network has F1 0.628 in Table 1 and 0.705 in Table 2.

## 10. Could this run on PayPal's payments tomorrow?

No. It was trained on Bitcoin from 2016 to 2017. What carries over is the method: split by time, check each feature for later information, compare with a strong simple model, and choose thresholds by cost. In production I would add four things: features computed as they stood at payment time, a store of recent neighbours, delayed labels in the evaluation, and monitoring for drift. The service also scores one request at a time in each process, so more traffic needs more processes. For a graph model, the caller must also send up to three steps of earlier payments, so a real system needs fast access to that history.

<!-- result:response_time -->
Median 22.4 ms, 95th percentile 64.0 ms. Model: forest_plus_crossfit (safe track). Source: `results/latency.json`, which also holds the machine and request details.
<!-- end:response_time -->
