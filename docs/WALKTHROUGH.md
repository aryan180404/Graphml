# Plain-language walkthrough

## Part 1: how a graph neural network works

**The picture.** Draw a dot for each transaction. Draw an arrow when money from one transaction is spent in the next. That drawing is the graph.

**The intuition.** To judge a stranger, you look at the stranger and at the company they keep. A normal model looks only at the transaction. A graph network also looks at its neighbours.

**One layer, in three steps.** For each transaction:

1. **Collect** the numbers of its neighbours.
2. **Combine** them into one summary, such as an average.
3. **Update** its own numbers, using that summary and a set of learned weights.

After one layer, each transaction knows about its direct neighbours. After two, it knows about its neighbours' neighbours. The updated numbers are called an **embedding**: a short description of the transaction and its surroundings.

**A tiny example.** A has a risk number of 0.9 and pays C. B has 0.1 and also pays C. C itself has 0.2. An average of all three gives C the value 0.4. C now looks riskier, because of who paid it. A real layer does this for 100 numbers at once and learns the weights.

**How it learns.** The network gives each transaction a score. Where the true label is known, the error is measured and the weights move slightly to reduce it. One pass is an **epoch**. Transactions with unknown labels still pass messages, but they never count towards the error.

**The three kinds used here**

| Network | How it combines neighbours |
|---|---|
| Graph convolutional network | a weighted average, where the weights depend only on how many links there are |
| GraphSAGE | keeps the transaction's own numbers apart from the neighbours' average, so its own signal is not washed out |
| Graph attention network | learns which neighbours deserve more weight |

**Why a graph can fail to help.** Elliptic's features already include summaries of the neighbours. A Random Forest can read those directly, so a graph network may add little. Averaging can also blur a single odd transaction into its normal surroundings.

## Part 2: a tour of the code

Read the files in this order.

1. **`config.py`**: every decision fixed in advance. The split, the seeds, the assumed costs, and which columns contain later information.
2. **`sql/prepare.sql`**: DuckDB joins the three raw files, cleans the labels (in the files 1 means illicit and 2 means licit), profiles each time step and runs checks.
3. **`data.py`**: runs that SQL and stops if a check fails, for example if a link crosses time steps. `slice_steps` cuts the graph by time. Training code only ever gets a slice that ends at step 34.
4. **`metrics.py`**: precision, recall, F1, area under the precision-recall curve, and the search for the cheapest alert threshold.
5. **`models/baselines.py`**: logistic regression, Random Forest and the multilayer perceptron.
6. **`models/graph_nets.py`**: the four graph networks. `_Net` has two graph layers. `edge_direction` decides whether messages may travel back in time.
7. **`models/hybrid.py`**: a graph network feeding a Random Forest, in two ways.
8. **`experiments.py`**: the full list of what is compared, written before any test score of our own was seen.
9. **`pipeline.py`**: runs prepare, tune, select and final, in that order. A finished run is saved and skipped after a restart. If the data, settings or code have changed, it stops instead of mixing old and new results.
10. **`results.py`** and **`report.py`**: save each run with its settings, then fill the documents. Made-up data goes to a separate folder and is refused by the report.
11. **`bundle.py`** and **`service/app.py`**: package the chosen model with its threshold, and answer requests.

## Part 3: the measures

- **Precision:** of the alerts we raise, how many are truly illicit? Low precision wastes investigators' time.
- **Recall:** of the illicit transactions, how many do we catch? Low recall means missed crime.
- **F1:** one number that is high only when both are high.
- **Area under the precision-recall curve:** how good the ranking is at every threshold. A random ranking scores about the share of illicit cases.
- **Cost:** 20 for each miss plus 1 for each false alarm. The 20 is our assumption.

## Part 4: the ideas that matter most

**Leakage** is when a model learns from something it could not have known at the time. It makes test scores look good and fails in real use. This project meets five forms of it:

| Leak | Guard |
|---|---|
| Testing on the past | split by time |
| Tuning on the test period | tuning code never receives it |
| Columns computed later | time-safe track |
| Messages from later transactions | forward links only |
| A forest trusting embeddings shaped by the same labels | cross-fitted scores |

**Cross-fitting.** Imagine marking your own homework: you would trust the marks too much. So the training period is cut into four blocks, and each block is scored by a network that did not see its labels. The forest then learns how reliable those scores really are.
