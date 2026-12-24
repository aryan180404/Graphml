# Paper extract: Weber et al. 2019

Mark Weber and co-authors, "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics", workshop paper, August 2019, 7 pages. Source: https://arxiv.org/abs/1908.02591

How this was read: full text of the arXiv file, plus a visual check of pages 3, 4 and 5. Table 1 and Table 2 were read three ways (two text extractions and the page image) and all three agree on every digit. Everything here is paraphrased. Page numbers are the page of the file (1 to 7).

Labels used below:
- **Stated**: the paper says it.
- **Not stated**: searched for and absent.
- **Read from figure**: estimated by eye from a chart, not a printed number.
- **Our check**: arithmetic or inference by this project, not by the paper.

Feature set names, from the caption of Table 1 (page 5): **AF** is all features, **LF** is the first 94 (local) features, **NE** is node embeddings computed by the graph convolutional network.

## 1. Data

| Item | Value | Where |
|---|---|---|
| Nodes (transactions) | 203,769 | Section 2.1.1, page 2 |
| Edges (directed payment flows) | 234,355 | Section 2.1.1, page 2 |
| Illicit ("class1") | 4,545 (2 percent) | Section 2.1.1, page 2 |
| Licit ("class2") | 42,019 (21 percent) | Section 2.1.1, page 2 |
| Unlabelled | the remainder; count not printed. Our check: 157,205 | Section 2.1.1, page 2 |
| Time steps | 49, about two weeks apart | Section 2.1.3, page 3 |
| Nodes per time step | roughly 1,000 to 8,000 | Section 2.1.3, page 3 |
| Features | 166 = 94 local + 72 aggregated | Section 2.1.2, page 2 |

- **Labels.** A transaction takes the class of the entity that started it, meaning whoever controls the keys of the input addresses (Section 2.1, page 2). Labelling is informed by heuristics (Section 2.2, page 3).
- **Local features.** Time step, numbers of inputs and outputs, fee, output volume, and averages describing the input and output addresses, such as average amount received or spent and average transaction counts (Section 2.1.2, page 2).
- **Time step is a feature.** It is listed among the 94 local features (Section 2.1.2, page 2).
- **Aggregated features.** Maximum, minimum, standard deviation and correlation coefficients of the same quantities, taken over transactions one hop backward and one hop forward (Section 2.1.2, page 2). The authors call this simple aggregation a lossy choice (Section 2.2, page 3).
- **Edges across time.** None. Each time step is one connected component whose transactions appeared within three hours of each other (Section 2.1.3, page 3).
- **Feature normalisation.** Not stated. The only normalisation described is of the adjacency matrix (Section 3.2, page 4).

## 2. Split and tuning

- **Training: time steps 1 to 34. Test: time steps 35 to 49.** Described as a 70:30 split by time (Section 4, page 4).
- The paper calls the graph training inductive (Section 4, page 4). It does not describe how test-period nodes were kept out of training.
- **Validation set: not stated.**
- **Tuning.** The embedding size (100) and the loss weights (0.3 and 0.7) were chosen by hyperparameter tuning (Section 4, page 5). The paper does not say on which data, what was searched, or by which metric. Tuning on the test period can therefore be neither confirmed nor ruled out.

## 3. Model settings

| Model | Stated settings | Feature sets | Where |
|---|---|---|---|
| Logistic regression | scikit-learn defaults | AF, LF, AF+NE, LF+NE | Section 4, page 4 |
| Random Forest | scikit-learn, 50 trees, 50 maximum features | AF, LF, AF+NE, LF+NE | Section 4, page 4 |
| Multilayer perceptron | PyTorch, one hidden layer of 50 neurons, softmax output, Adam, learning rate 0.001, 200 epochs | AF, LF, AF+NE, LF+NE | Sections 3.1 and 4, page 4 |
| Graph convolutional network | 2 layers, embedding size 100, Adam, learning rate 0.001, 1,000 epochs, weighted cross entropy (licit 0.3, illicit 0.7) | input feature set not named | Section 4, pages 4 and 5 |
| Skip version | formula only; no separate settings | input feature set not named | Section 3.2, page 4 |
| EvolveGCN | idea only; no settings | not named | Section 3.3, page 4 |

**Graph convolutional network** (Section 3.2, page 4). `X` is the feature matrix and `A` the adjacency matrix.

    A_hat = D^(-1/2) (A + I) D^(-1/2)       D = diagonal of row sums of (A + I)
    H1    = ReLU(A_hat X W0)
    H2    = softmax(A_hat H1 W1)

**Skip version** (Section 3.2, page 4). It adds a direct linear path from the input features to the output:

    H2_skip = softmax(A_hat H1 W1 + X W1_skip)

With `W0` and `W1` at zero this is logistic regression, which is why the authors expect it to be at least as powerful.

**EvolveGCN** (Section 3.3, page 4). One graph convolutional network per time step, with weights carried forward by a recurrent network, for example a gated recurrent unit. Its input is the embeddings of the most influential nodes.

**Node embeddings (NE).** Embeddings from the graph convolutional network are concatenated with the original features, and the baseline model is retrained on the result (Section 4, page 5). The layer used is not stated. Our check: size 100 fits the hidden layer `H1`, since the output layer has one value per class.

## 4. Metrics

- Precision, recall and F1 for the **illicit** class, plus micro-averaged F1 as a secondary figure (Section 4, page 5). No formulas are given.
- Our check: with one label per node and both classes counted, micro-averaged F1 equals accuracy.
- Area under the precision-recall curve, confidence intervals and spread over seeds are **not reported**. We have no published figure to compare with for these.

## 5. Published numbers

### Table 1, page 5

| Model | Features | Precision | Recall | F1 | Micro-averaged F1 |
|---|---|---|---|---|---|
| Logistic regression | AF | 0.404 | 0.593 | 0.481 | 0.931 |
| Logistic regression | AF+NE | 0.537 | 0.528 | 0.533 | 0.945 |
| Logistic regression | LF | 0.348 | 0.668 | 0.457 | 0.920 |
| Logistic regression | LF+NE | 0.518 | 0.571 | 0.543 | 0.945 |
| Random Forest | AF | 0.956 | 0.670 | 0.788 | 0.977 |
| Random Forest | AF+NE | 0.971 | 0.675 | **0.796** | 0.978 |
| Random Forest | LF | 0.803 | 0.611 | 0.694 | 0.966 |
| Random Forest | LF+NE | 0.878 | 0.668 | 0.759 | 0.973 |
| Multilayer perceptron | AF | 0.694 | 0.617 | 0.653 | 0.962 |
| Multilayer perceptron | AF+NE | 0.780 | 0.617 | 0.689 | 0.967 |
| Multilayer perceptron | LF | 0.637 | 0.662 | 0.649 | 0.958 |
| Multilayer perceptron | LF+NE | 0.6819 | 0.5782 | 0.6258 | 0.986 |
| Graph convolutional network | not named | 0.812 | 0.512 | 0.628 | 0.961 |
| Skip version | not named | 0.812 | 0.623 | 0.705 | 0.966 |

### Table 2, page 5

| Row | Graph convolutional network (precision, recall, F1) | EvolveGCN (precision, recall, F1) |
|---|---|---|
| Illicit | 0.812, 0.623, 0.705 | 0.850, 0.624, 0.720 |
| Micro average | 0.966, 0.966, 0.966 | 0.968, 0.968, 0.968 |

### Figure 2, page 5: illicit F1 by time step

**Read from figure**, about plus or minus 0.02. Do not cite these as published values. A second reading of this chart disagreed with the image at step 42 (0.83 and 0.85 against about 0.79 for the two graph models), so the values below come from the enlarged image only.

| Time step | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 |
|---|---|---|---|---|---|---|---|---|
| Random Forest, AF | 0.97 | 0.95 | 0.78 | 0.94 | 0.92 | 0.77 | 0.94 | 0.87 |
| Graph convolutional network | 0.82 | 0.68 | 0.55 | 0.71 | 0.52 | 0.60 | 0.59 | 0.79 |
| Skip version | 0.91 | 0.79 | 0.57 | 0.88 | 0.79 | 0.64 | 0.73 | 0.79 |

From step 43 every curve falls close to zero, with isolated spikes:
- Step 46: Random Forest (AF and AF+NE) about 0.40; the skip version of EvolveGCN about 0.67. The illicit bar at this step is too short to see, so these rest on very few cases.
- Step 48: graph convolutional network about 0.51; retrained Random Forest about 0.43.
- Step 49: EvolveGCN about 0.73.

## 6. Dark market shutdown (Section 4, page 5)

- **When:** time step 43.
- **Cause given:** a dark market closed suddenly. The paper does not name the market, and offers no analysis linking the closure to particular features or transaction types.
- **Effect:** all methods do poorly afterwards.
- **What was tried:** a Random Forest retrained after each test step, assuming true labels arrive immediately. It still did not reliably catch new illicit transactions.
- **Conclusion:** robustness to such events is left as an open problem.

## 7. What the authors conclude

- Random Forest is best, ahead of the graph convolutional network (Sections 4 and 5, pages 5 and 6).
- Adding embeddings to Random Forest helps only marginally (Section 5, page 6). In Table 1 the gain is 0.788 to 0.796.
- EvolveGCN beats the graph convolutional network, but not by much (Section 4, page 5).

## 8. Unclear or not stated

1. Random seeds, number of runs, and whether numbers are single runs, averages or best runs.
2. Decision threshold.
3. Software versions. This matters because "default" logistic regression in scikit-learn has changed over time.
4. Feature scaling.
5. Validation data, search ranges and selection metric.
6. Early stopping, weight decay, dropout, batch size and weight initialisation.
7. Class weights for the three baselines. Weighting is described only for the graph convolutional network.
8. Which feature set fed the graph models.
9. Which layer gave the embeddings, whether they came from the plain or skip version, and whether that network saw LF or AF. If it saw AF, then "LF+NE" contains aggregated information.
10. Whether edges were made undirected. They are described as directed, yet the normalisation formula is the one normally used for undirected graphs.
11. Whether one graph per time step or one combined graph was used in training.
12. How unlabelled nodes were handled. They presumably pass messages without entering the loss, but this is not said.
13. All EvolveGCN settings, and which variant is in Table 2.
14. Precision, recall and F1 definition when a time step has almost no illicit cases (affects Figure 2).

## 9. Internal inconsistencies

1. **Table 2 repeats the skip version.** Its "GCN" column (0.812, 0.623, 0.705) is identical to the Skip-GCN row of Table 1, not the GCN row (0.812, 0.512, 0.628). The plain network's F1 is therefore 0.628 in one table and 0.705 in the other. Figure 2 plots both EvolveGCN and a skip version of it, so the EvolveGCN column may also be the skip version. Unresolved.
2. **The multilayer perceptron LF+NE row looks wrong.** It is the only row with four decimals, and has the highest micro-averaged F1 in the table (0.986) with only middling illicit scores. Our check: with the illicit share implied by the Random Forest rows (about 6.4 percent), it should be about 0.955. Do not use 0.986 as a target.
3. **Other micro-averaged values do not fit one test set.** Our check: precision, recall and accuracy together imply the illicit share of the test set. Random Forest, both graph networks and EvolveGCN imply 6.3 to 6.6 percent; logistic regression and the multilayer perceptron imply 5.0 to 5.9 percent. Rounding does not explain the gap. Cause unknown. The printed F1 values do agree with precision and recall in every row.
4. **Embeddings do not always help.** The text says they improve results for both feature sets, but the multilayer perceptron on LF drops from 0.649 to 0.626.
5. **Public or private information.** The abstract (page 1) says some features use non-public data; Section 2.1 (page 2) says all features use only public information.
6. **Baseline inputs.** Section 3.1 (page 4) says the baselines use the first 94 features; Section 4 also gives them all 166.
7. **Figure numbering.** Section 6.1 (page 6) refers to Figure 4 for the projections captioned Figure 3.

---

# Outside the paper

Nothing below comes from Weber et al.

## 10. The data owner now says the features leak future information

Elliptic's own Kaggle page carries a "Known issues" section dated 9 December 2026: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set (read directly).

| Columns | Content | Problem |
|---|---|---|
| f23 to f94 | history of the addresses involved | computed over address history up to about 2019, although the transactions run from about January 2016 to October 2017 |
| f131 to f166 | aggregates over child transactions, which spend the outputs later | describe what happened to the money afterwards |

Elliptic says models using all 166 features score higher than they would in real-time use, that this includes the 2019 paper, and that such results should be treated as an upper bound. It advises reporting which features were used and keeping the split by time.

What this means here (our inference):
- The exact reproduction is still valid **as a reproduction**, but its scores are not an estimate of live performance.
- LF is affected as well as AF, so "local features only" is not a leak-free ablation.
- Columns not flagged are f1 to f22 and f95 to f130 (58 columns, including the time step). An extra ablation on these is the honest basis for any live scoring claim. f95 to f130 summarise parent transactions; Elliptic does not say whether they inherit the address-history problem.
- Messages passed from child to parent transactions also use later information. Edges should be tested parent to child only.
- **Column positions.** PyTorch Geometric drops the time step and keeps 165 features. If f1 is the time step, as the counts imply, column f*k* is position *k* - 2 counting from zero: flagged positions are 21 to 92 and 129 to 164; unflagged are 0 to 20 and 93 to 128. Check against the raw file before relying on this.

Safar et al. 2026 reach the same conclusion and add that the features were standardised using the whole data set, test period included: https://dfrws.org/wp-content/uploads/2026/04/DFRWS_USA_2026_Camera_Ready_Paper_65.pdf (read through an automatic summary, which reported no recomputed model scores).

## 11. PyTorch Geometric loader

`EllipticBitcoinDataset` uses the paper's split: training below time step 35, test from 35, unlabelled nodes in neither mask. Illicit is 1, licit 0, unknown 2. It has 165 features, not 166. Source: https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/datasets/elliptic.py (read through an automatic summary).

## 12. Replications on time steps 35 to 49

| Source | Model | Precision | Recall | F1 | Notes |
|---|---|---|---|---|---|
| Weber et al. | Random Forest, AF | 0.956 | 0.670 | 0.788 | for reference |
| Oliveira et al. 2021, https://arxiv.org/abs/2102.05373, Table 1 | Random Forest, AF | 0.91 | 0.72 | 0.80 | same 50 trees and 50 maximum features, seed 0; micro-averaged F1 0.977 |
| "When Graph Structure Becomes a Liability" 2026, https://arxiv.org/abs/2604.19514 | Random Forest | 0.963 | not found | 0.821 | 10 seeds, spread 0.003; settings differ from Weber |
| same | Graph convolutional network | 0.567 | 0.456 | 0.503 | 10 seeds, F1 spread 0.017 |
| same | GraphSAGE | 0.709 | 0.670 | 0.688 | 10 seeds, F1 spread 0.016 |
| same | Graph attention network | 0.588 | 0.635 | 0.610 | 10 seeds, F1 spread 0.018 |

Cautions:
- The 2026 rows come from a partial reading of the paper. It also appears that early stopping used F1 on the test period, which would flatter its neural networks. Check the original before citing.
- Its graph convolutional network (0.503) is well below Weber's 0.628, so a lower score in our run would not be unusual.
- Liang et al. 2026, https://arxiv.org/abs/2611.04000, report Random Forest F1 falling from 0.846 to 0.291 once leakage is removed. That is for **addresses** in the extended Elliptic++ data, not transactions, so it is not comparable with Table 1.
