# Reproducing "Anti-Money Laundering in Bitcoin" (Weber et al. 2019)

## Summary

We attempt to rebuild the paper's Table 1 with its split and stated settings, then ask whether later graph models improve on it. We also measure how much of the published performance depends on columns that Elliptic now says contain later information.

<!-- result:headline -->
**Time-safe track (no flagged column).** Chosen on validation: Random Forest + cross-fitted graph score. On the test period it scored F1 0.551 ± 0.020 and area under the precision-recall curve 0.573 ± 0.009. The highest test score came from Random Forest + graph embedding (0.606). That was not the model chosen on validation. We keep the validation choice. The graph network chosen on validation, on its own (GraphSAGE, 0.442), scored lower than Random Forest (0.545). Random Forest + cross-fitted graph score against Random Forest: +0.028 in area, rough 95 percent interval +0.002 to +0.051, ahead in 7 of 15 time steps. That is no clear difference.

**Paper track (all features, uses later information).** Chosen on validation: Random Forest. On the test period it scored F1 0.717 ± 0.008 and area under the precision-recall curve 0.795 ± 0.002. The highest test score came from Random Forest + cross-fitted graph score (0.801). That was not the model chosen on validation. We keep the validation choice. The graph network chosen on validation, on its own (GraphSAGE, 0.661), scored lower than Random Forest (0.795). Random Forest against GraphSAGE: +0.132 in area, rough 95 percent interval +0.076 to +0.213, ahead in 11 of 15 time steps. That is a clear lead.
<!-- end:headline -->

## 1. What the paper did

Each node is a transaction and each link is a flow of money. The paper trains on time steps 1 to 34 and tests on steps 35 to 49. It compares logistic regression, Random Forest, a multilayer perceptron and a graph convolutional network, on local features (LF), all features (AF), and either set with node embeddings from the network (NE). Its main finding is that Random Forest beats the graph network. Our [extract of the paper](paper_extract.md) gives a page reference for each fact.

## 2. Settings we copied

| Model | Settings |
|---|---|
| Logistic regression | scikit-learn defaults, with more iterations so that it converges |
| Random Forest | 50 trees, 50 candidate features per split |
| Multilayer perceptron | one hidden layer of 50, Adam, learning rate 0.001, 200 epochs |
| Graph convolutional network | 2 layers, embedding size 100, Adam, learning rate 0.001, 1,000 epochs, loss weights 0.3 licit and 0.7 illicit |
| Skip version | adds a linear map of the input features to the output |

## 3. What the paper leaves open, and what we chose

| Not stated | Our choice, fixed before the run |
|---|---|
| Input of the graph networks | all features |
| Direction of links | both directions as the main reading, because the paper's normalisation is the one for undirected graphs. Forward only is also reported |
| Source of the embeddings | first layer of the plain network, trained on all features. So "LF+NE" does see neighbour features |
| Time step as a feature | left out, as in PyTorch Geometric. The paper's 94 and 166 features become 93 and 165 |
| Scaling | standardised with training-period values, except for Random Forest |
| Perceptron batches | one update per epoch on all training rows |
| Decision threshold | 0.5 |
| Seeds | 5, reported as mean and standard deviation |

## 4. Our numbers beside the paper's

A row counts as a match if our mean F1 is within 0.02 of the paper's. We fixed this limit before the run.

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

### What this shows

The ranking holds: Random Forest first, then the skip version, then the plain graph network. Adding embeddings barely changes Random Forest on all features, as in the paper. Random Forest on all features also matches in F1, with and without embeddings.

Most other rows do not match:

- **Random Forest on local features scores higher here** than in the paper. We have no confirmed reason. The paper gives no seeds, versions or exact list of columns.
- **Both graph networks score lower here**, even with links both ways. With links forward only they fall much further, so the unstated direction matters a great deal. Our tuned plain network uses a higher learning rate and dropout, and it does reach the paper's F1 (see section 5). So the gap comes from training details, not from a limit of the method. The tuned settings were chosen on validation, not to match the paper.
- **The perceptron** is lower on three of its four rows and higher on local features. One update per epoch is the first suspect.
- **Logistic regression** differs in both directions, by up to about 0.05.

### Reasons listed before the run

We wrote these before we saw any result. We have not tested each one separately.

- **Logistic regression** has a default solver that changed in scikit-learn during 2019, and the paper gives no version or class weights.
- **The perceptron** gets only 200 weight updates in total, because we update once per epoch. If its row does not match, suspect this first. It would not be evidence against the paper.
- **The graph networks** depend on scaling, link direction and how many graphs go into one update. The paper states none of these.
- **A single run or a best run.** The paper gives no seeds. If it reports a best run, a mean over 5 seeds will tend to be lower.
- **The paper disagrees with itself.** Table 2 lists the plain graph network at F1 0.705, but Table 1 gives 0.628. We compare with 0.628. The micro average of 0.986 for the perceptron on LF+NE does not fit its own precision and recall.

EvolveGCN, the paper's time-aware model, is not reproduced. The paper gives no settings for it.

## 5. Later information in the features

Elliptic's notice of 9 December 2026 flags 108 of the 165 columns. In the paper's "local" set, 72 of 93 are flagged, so "local only" does not remove the leak. We therefore repeat every tuned model on the 57 columns that are not flagged, with messages passed only from payer to payee.

Direction matters inside graph convolution too. It divides each message by a function of the number of links. Counting a payer's outgoing links would reveal how many payments it made later. PyTorch Geometric counts incoming links, so forward messages are safe. A test removes all later transactions and checks that a score does not move.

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

The best network on its own stays behind Random Forest on both tracks. Tuning also moved the forest: on all features it ranks slightly better than with the paper's settings, but its F1 at a threshold of 0.5 is lower. The likely reason is its balanced class weights, which raise its scores so that more transactions pass 0.5. This is why we choose models by area and not by F1.

## 6. Ablations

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

"No links" keeps the same kind of network but lets each transaction hear only from itself. It has its own tuning on validation. 

**Neighbour features** matter most on the time-safe track. A forest that sees summaries of the paying transactions does far better than one that sees only the transaction itself. On the paper track they add little, because the local columns there already hold flagged address history.

**Links** helped both tested networks on the paper track, where messages travel both ways. On the time-safe track, with all 57 columns, links made the plain network much worse and GraphSAGE slightly worse. A likely reason is that the summary columns already describe the payers, so averaging them again adds noise. We did not test this explanation.

## 7. Time periods and the sudden drop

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

The paper places the closure of a dark market at step 43 and reports that every method does poorly afterwards. Three things can lower F1 at that point, and our outputs help to tell them apart. They give hints, not proof:

1. **Fewer illicit cases: part of it.** Steps 45 and 46 have only 5 and 2 illicit cases, so their scores mean little. But steps 43 and 44 have 24 each, and the models still miss nearly all of them.
2. **A new kind of illicit activity: the best fit.** At step 43, a forest refitted on every earlier step, up to 42, also catches almost nothing. The old illicit cases do not teach it the new ones.
3. **A threshold that no longer fits: not at first.** At step 43 the area under the curve collapses along with F1, so the ranking itself fails. Later the refitted forest's ranking recovers before its F1 does. At step 48 it ranks most illicit cases near the top, yet a threshold of 0.5 catches few of them.

The paper found that refitting did not fix the problem reliably. We agree for steps 43 to 47. Our refitted forest's ranking recovers from step 48 and its F1 at step 49, which suggests that the new pattern can be learned after a delay. It also assumes that labels arrive at once, which real investigations do not allow.

## 8. Choosing the model and comparing fairly

The winner is the model with the highest mean area under the precision-recall curve on steps 30 to 34. We keep that choice even if another model scores higher on the test period. To compare it with its main rival, we take the difference between their mean areas over seeds and resample whole test time steps, because transactions within a step are related. With 15 steps the interval is rough. In our reviewer's trials with equally good made-up models, it excluded zero more often than the expected 5 percent (about 9 and 15 percent). So we also report in how many steps each model leads.

The same five validation steps tune the settings, choose the model and set the threshold. In the paper track, a graph network chooses from up to 320 combinations of setting and epoch, and the forest from 8. This makes validation scores too high, and may tilt the choice towards networks. It does not touch the test scores.

The cross-fitted score uses networks trained on later blocks to score earlier blocks. This stays inside the training period, but it is not strictly forward in time.

## 9. The alert threshold did not transfer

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

The rule was sound, but the validation period was not like the test period. Illicit cases were far more common there, so catching them all with a very low threshold looked cheap. On the test period the same threshold floods the team with false alarms. We report it as it came out, because choosing a new threshold now would be tuning on the test period. A real system should set it on recent data, or limit alerts to what the team can review.

## 10. Limits

See the [README](../README.md#limits).
