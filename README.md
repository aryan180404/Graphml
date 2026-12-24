# fraud-graph-ml

Finds illicit payments in a graph of 203,769 Bitcoin transactions, and measures honestly how much a graph model helps.

1. **Attempts to reproduce** the main results of Weber et al. 2019, [Anti-Money Laundering in Bitcoin](https://arxiv.org/abs/1908.02591).
2. **Tests** whether GraphSAGE, a graph attention network, or a graph network combined with Random Forest does better.
3. **Serves** the chosen model twice: inside the [project page](public/index.html), where it runs in the visitor's browser, and as a scoring service.

> **Status.** Run on the real Elliptic data on 24 December 2026. A script fills the result tables from files in `results/`. The explanations around them were written by hand after the run.

## The short answer

- **Random Forest beat every graph network used on its own**, with and without the flagged columns.
- **Adding a graph network's score to Random Forest gave a small gain that we cannot call clear.** It led in fewer than half of the test periods.
- **Removing the columns that Elliptic flagged cost far more** than combining the models gained.
- **Every model failed when a dark market closed at step 43**, including one refitted on all earlier labels.
- **The cost-based alert threshold did not carry over to the test period.** It would raise far too many alerts to be usable.

## The problem

Investigators can check only a few transactions, and very few are illicit: 4,545 are labelled illicit, 42,019 licit, and the rest unknown. A model that calls everything licit would look accurate and catch nothing. This project therefore reports precision, recall and F1 for the illicit class, and the area under the precision-recall curve.

## A warning about this data set

On 9 December 2026 Elliptic added a "Known issues" notice to its [data page](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set). Columns f23 to f94 and f131 to f166 were computed with information from **after** each transaction. Elliptic says that this inflates its own 2019 results, and that scores from all features should be treated as an upper bound. So there are two tracks:

| Track | Features | Messages in the graph | Use |
|---|---|---|---|
| Paper | all 165, or the 93 "local" ones | both directions, or forward only | compare with the paper |
| Time-safe | the 57 columns that are not flagged | forward only, from payer to payee | judge real use, and serve |

"Time-safe" means that we removed the leaks Elliptic flagged. The [limits](#limits) list what may remain. Our [note on the notice](docs/elliptic_notice.md) records what it said and how we mapped the columns.

## Results

<!-- result:headline -->
**Time-safe track (no flagged column).** Chosen on validation: Random Forest + cross-fitted graph score. On the test period it scored F1 0.551 ± 0.020 and area under the precision-recall curve 0.573 ± 0.009. The highest test score came from Random Forest + graph embedding (0.606). That was not the model chosen on validation. We keep the validation choice. The graph network chosen on validation, on its own (GraphSAGE, 0.442), scored lower than Random Forest (0.545). Random Forest + cross-fitted graph score against Random Forest: +0.028 in area, rough 95 percent interval +0.002 to +0.051, ahead in 7 of 15 time steps. That is no clear difference.

**Paper track (all features, uses later information).** Chosen on validation: Random Forest. On the test period it scored F1 0.717 ± 0.008 and area under the precision-recall curve 0.795 ± 0.002. The highest test score came from Random Forest + cross-fitted graph score (0.801). That was not the model chosen on validation. We keep the validation choice. The graph network chosen on validation, on its own (GraphSAGE, 0.661), scored lower than Random Forest (0.795). Random Forest against GraphSAGE: +0.132 in area, rough 95 percent interval +0.076 to +0.213, ahead in 11 of 15 time steps. That is a clear lead.
<!-- end:headline -->

<!-- result:results_table -->
**Time-safe track (no flagged column)**

| Model | Precision | Recall | F1 | Area under precision-recall curve |
|---|---|---|---|---|
| Random Forest + graph embedding | 0.925 ± 0.023 | 0.330 ± 0.037 | 0.485 ± 0.039 | 0.606 ± 0.020 |
| Random Forest + cross-fitted graph score (chosen) | 0.713 ± 0.014 | 0.450 ± 0.026 | 0.551 ± 0.020 | 0.573 ± 0.009 |
| Random Forest | 0.655 ± 0.024 | 0.420 ± 0.006 | 0.511 ± 0.010 | 0.545 ± 0.015 |
| Multilayer perceptron | 0.980 ± 0.004 | 0.213 ± 0.005 | 0.351 ± 0.007 | 0.452 ± 0.034 |
| GraphSAGE | 0.722 ± 0.031 | 0.280 ± 0.018 | 0.403 ± 0.019 | 0.442 ± 0.013 |
| Logistic regression | 0.249 | 0.691 | 0.366 | 0.343 |
| Graph attention network | 0.520 ± 0.104 | 0.256 ± 0.051 | 0.339 ± 0.052 | 0.339 ± 0.045 |
| Graph convolutional network | 0.376 ± 0.047 | 0.221 ± 0.043 | 0.273 ± 0.021 | 0.269 ± 0.015 |
| Graph convolutional network with skip | 0.249 ± 0.042 | 0.204 ± 0.055 | 0.220 ± 0.041 | 0.172 ± 0.021 |

**Paper track (all features, uses later information)**

| Model | Precision | Recall | F1 | Area under precision-recall curve |
|---|---|---|---|---|
| Random Forest + cross-fitted graph score | 0.864 ± 0.021 | 0.735 ± 0.002 | 0.794 ± 0.009 | 0.801 ± 0.001 |
| Random Forest (chosen) | 0.697 ± 0.016 | 0.738 ± 0.001 | 0.717 ± 0.008 | 0.795 ± 0.002 |
| Random Forest + graph embedding | 0.964 ± 0.005 | 0.666 ± 0.013 | 0.788 ± 0.008 | 0.779 ± 0.003 |
| Graph convolutional network with skip | 0.849 ± 0.025 | 0.500 ± 0.015 | 0.629 ± 0.011 | 0.680 ± 0.019 |
| Graph convolutional network | 0.845 ± 0.015 | 0.529 ± 0.033 | 0.650 ± 0.023 | 0.677 ± 0.011 |
| GraphSAGE | 0.839 ± 0.029 | 0.550 ± 0.019 | 0.664 ± 0.015 | 0.661 ± 0.029 |
| Multilayer perceptron | 0.829 ± 0.047 | 0.496 ± 0.012 | 0.620 ± 0.020 | 0.616 ± 0.025 |
| Graph attention network | 0.823 ± 0.046 | 0.451 ± 0.059 | 0.581 ± 0.055 | 0.595 ± 0.051 |
| Logistic regression | 0.319 | 0.704 | 0.439 | 0.327 |

Illicit class, time steps 35 to 49, 16,670 labelled transactions, threshold 0.5, mean ± standard deviation over 5 seeds. Logistic regression has no randomness. A random ranking would have an area of about 0.065. Source: `results/summary.json`.
<!-- end:results_table -->

### What made a difference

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

- **The flagged columns.** Dropping them removes future information, but it also removes honest signal from the same columns. So the fall shows roughly the most that leakage could explain. It does not measure leakage exactly.
- **Neighbour features** helped the forest a great deal on the time-safe track. So the graph does carry information, mostly through simple summaries of the paying transactions.
- **Graph links** helped the networks only on the paper track, where messages travel both ways. On the time-safe track, the plain network did much better **without** links, and GraphSAGE slightly better.

### Our numbers beside the paper's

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

The paper's main finding holds: Random Forest beats both graph networks, and the skip version beats the plain one. Most individual rows do not match. The [write-up](docs/WRITEUP.md) explains why.

### With and without neighbour features and graph links

<!-- result:ablations -->
| Track | Model | Features | Neighbour features | Graph links | F1 | Area under precision-recall curve |
|---|---|---|---|---|---|---|
| Paper track | Graph convolutional network | AF | yes | both ways | 0.650 ± 0.023 | 0.677 ± 0.011 |
| Paper track | Graph convolutional network | AF | yes | no | 0.618 ± 0.023 | 0.594 ± 0.029 |
| Paper track | Graph convolutional network | LF | no | both ways | 0.502 ± 0.005 | 0.497 ± 0.008 |
| Paper track | Graph convolutional network | LF | no | no | 0.590 ± 0.012 | 0.495 ± 0.009 |
| Paper track | Random Forest | AF | yes | no | 0.717 ± 0.008 | 0.795 ± 0.002 |
| Paper track | Random Forest | LF | no | no | 0.681 ± 0.004 | 0.787 ± 0.001 |
| Paper track | GraphSAGE | AF | yes | both ways | 0.664 ± 0.015 | 0.661 ± 0.029 |
| Paper track | GraphSAGE | AF | yes | no | 0.625 ± 0.023 | 0.607 ± 0.033 |
| Paper track | GraphSAGE | LF | no | both ways | 0.598 ± 0.017 | 0.576 ± 0.009 |
| Paper track | GraphSAGE | LF | no | no | 0.600 ± 0.006 | 0.504 ± 0.014 |
| Time-safe track | Graph convolutional network | SAFE_LOCAL | no | forward | 0.335 ± 0.007 | 0.246 ± 0.017 |
| Time-safe track | Graph convolutional network | SAFE_LOCAL | no | no | 0.540 ± 0.031 | 0.453 ± 0.051 |
| Time-safe track | Graph convolutional network | SAFE | yes | forward | 0.273 ± 0.021 | 0.269 ± 0.015 |
| Time-safe track | Graph convolutional network | SAFE | yes | no | 0.417 ± 0.036 | 0.479 ± 0.020 |
| Time-safe track | Random Forest | SAFE_LOCAL | no | no | 0.355 ± 0.009 | 0.382 ± 0.013 |
| Time-safe track | Random Forest | SAFE | yes | no | 0.511 ± 0.010 | 0.545 ± 0.015 |
| Time-safe track | GraphSAGE | SAFE_LOCAL | no | forward | 0.484 ± 0.017 | 0.493 ± 0.023 |
| Time-safe track | GraphSAGE | SAFE_LOCAL | no | no | 0.526 ± 0.100 | 0.467 ± 0.041 |
| Time-safe track | GraphSAGE | SAFE | yes | both ways | 0.448 ± 0.014 | 0.470 ± 0.010 |
| Time-safe track | GraphSAGE | SAFE | yes | forward | 0.403 ± 0.019 | 0.442 ± 0.013 |
| Time-safe track | GraphSAGE | SAFE | yes | no | 0.398 ± 0.035 | 0.473 ± 0.019 |

Versions with and without links were each tuned on validation. Settings were not tuned again for the smaller feature sets or for backward links, which may hold those rows back. Source: `results/summary.json`.
<!-- end:ablations -->

### Each time period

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

![F1 by time step](results/figures/f1_by_time_step.png)

Source: `results/summary.json` and `results/rolling_retrain.json`.
<!-- end:periods -->

Scores collapse at step 43, where the paper places the closure of a dark market. There are fewer illicit cases from then on, but that alone is not the reason: a forest refitted on every earlier step also catches almost nothing at step 43. That points to a new kind of illicit activity. By step 49 the refitted forest ranks illicit cases well again, so the new pattern can be learned once enough labels exist.

### Alert threshold

We assume that one missed illicit transaction costs as much as 20 false alarms. **This ratio is an assumption**, not a figure from Elliptic or any payment company. The table shows other ratios too.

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

**This is a failure, and we have not hidden it by choosing again on test data.** Illicit cases were far more common in the validation steps than in the test steps, so a low threshold looked cheap there. The service ships with this threshold only because the rule was fixed in advance. Anyone using it should set a threshold from recent data, or from the number of alerts that a team can review.

### Response time

<!-- result:response_time -->
Median 22.4 ms, 95th percentile 64.0 ms. Model: forest_plus_crossfit (safe track). Source: `results/latency.json`, which also holds the machine and request details.
<!-- end:response_time -->

## Method

- **Split by time, as in the paper:** train on steps 1 to 34, test on steps 35 to 49.
- **Tuning:** fit on steps 1 to 29, compare on steps 30 to 34. The tuning code receives a graph that ends at step 34. A test scrambles all later data and checks that no choice changes.
- **Choice of model:** highest mean area under the precision-recall curve on steps 30 to 34, over 5 seeds. The final step refuses to run until this choice is saved.
- **Seeds:** 5 for every neural network and every forest, reported as mean and standard deviation. The refitted forest is the exception, with 1.
- **Data preparation:** joins, label cleaning and integrity checks run in DuckDB ([prepare.sql](src/fraudgraph/sql/prepare.sql)). The output is compared with PyTorch Geometric's own loader.
- **Ablation:** networks with and without links are each tuned on validation, so neither side has an advantage from tuning.
- **Two ways to combine a graph network with Random Forest:** the paper's (embeddings as extra features), and a cross-fitted score, where each block of time steps is scored by a network that never saw that block's labels.

## Run it

**Real data (graphics card needed).** Open [notebooks/train_on_colab.ipynb](notebooks/train_on_colab.ipynb) in Google Colab, choose a T4 graphics card, and run all cells. Unpack `fraud_results.zip` in the project folder, then:

```bash
python scripts/make_report.py     # fills the result blocks in this file and in docs/
```

**Check that the code runs, on a small made-up graph:**

```bash
pip install -r requirements-lock.txt && pip install --no-deps -e .
python -m pytest
python scripts/run_all.py --made-up /tmp/fake --out /tmp/out
```

Scores from made-up graphs go to `results_synthetic/`. The report code refuses to read them.

**Project page with the live model.** The `public` folder is a finished website that needs no server code. The trained model (under 1 megabyte) runs in the browser.

- **On Vercel:** import this repository and deploy. `vercel.json` already holds the settings.
- **On Windows:** double-click `start_demo.bat`. It needs only Python.
- **Anywhere else:** `python -m http.server 8000 --directory public`

To rebuild it, run `python scripts/export_browser_model.py artifacts/bundle`, then `python scripts/build_site.py`. A test checks that the browser gives the same scores as the Python code.

**Service:**

```bash
FRAUDGRAPH_BUNDLE=artifacts/bundle uvicorn --factory fraudgraph.service.app:create_app
# open http://localhost:8000 for the project page
curl localhost:8000/model         # lists the feature names to send, in order
```

`POST /score` takes a small payment graph. If the model uses links, the caller must also send the transactions that paid into the scored ones, going back `steps_back` payments (listed by `GET /model`), because a shorter history changes the score. It returns a model score, not a calibrated probability, and an alert flag. The service refuses to start with a model trained on made-up data, or one that uses later information, unless the operator allows it.

## What failed, and what is not verified

- The alert threshold did not carry over to the test period, as explained above.
- Most rows of the paper's table did not match within 0.02.
- The model chosen on validation for the time-safe track did not have the highest test score. We kept the choice.
- The data could not be downloaded in the environment where this code was written, so training ran in Google Colab. Colab dropped the machine once, and the run continued from its saved steps.
- The first automatic check on GitHub failed. The Docker image could not start without a cache folder, and an ignore rule had left out a test file. Both are fixed.
- A sceptical review found that old results could be mixed into a new run, that the report could contradict itself, and that the service asked callers for too little of the graph. All three are fixed and tested. See [the review](docs/REVIEW.md).
- The first version of the plan used all features for the live service. Elliptic's notice made that indefensible, so the time-safe track was added before any score of our own was seen.

## Limits

1. **Leaks that may remain.** Elliptic does not say whether f95 to f130 (parent transactions) inherit the address-history problem. The published values also appear to be standardised over the whole data set, test period included.
2. **Labels arrive at once.** The split assumes that all labels up to step 34 are known at step 35. Real investigations take longer.
3. **We knew the paper's test results** before starting, including the sudden drop at step 43. No setting was tuned on test data, but the design was not blind.
4. **Unknown transactions** are left out of the scores. Real alerts would include them.
5. **One currency, 49 periods, 2016 to 2017.** This says nothing about card payments or PayPal's own data.
6. **No fairness test.** The data has no personal attributes, so none is possible or claimed.
7. **The spread over seeds** measures training randomness only. The comparison over resampled time steps rests on 15 steps, so its interval is rough and tends to be too narrow.
8. **The same five validation steps** tune, choose and set thresholds, and networks try more settings than the forest. Validation scores are therefore too high and are never presented as performance.
9. **The service is a demonstration.** The meaning and scaling of Elliptic's columns are not public, so nobody outside Elliptic can compute them for a new payment. The served model is one seed, fixed in advance, while the tables show means over five.
10. **Links that go back in time** are scored with settings tuned for forward links.

## Documents

- [Technical write-up of the reproduction](docs/WRITEUP.md)
- [Plain-language walkthrough](docs/WALKTHROUGH.md)
- [The 10 hardest interview questions](docs/INTERVIEW.md)
- [Resume lines](docs/RESUME_LINES.md)
- [What the paper says, and leaves out](docs/paper_extract.md)
- [Sceptical review and what was fixed](docs/REVIEW.md)

The data is licensed under Creative Commons Attribution-NonCommercial-NoDerivatives 4.0. It is not included here.
