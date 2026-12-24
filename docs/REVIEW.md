# Sceptical review

Written by a reviewer who did not write the code. Line numbers refer to the code as it stood during the review. "Ran" means tested with a script. "Read" means found by reading only. All experiments used made-up graphs, so they show how the code behaves and nothing about fraud detection.

## Verdict

I found no route by which test-period rows, links or labels reach tuning, model choice or thresholds. The weak points are elsewhere: old results can be mixed into a new run without any warning, the report can print sentences that contradict its own numbers, and the service asks callers for too little of the graph.

## What was done about it

Added by the author of the code after the review. The findings below are unchanged.

- **Findings 1 to 8 and 10 to 20:** fixed. The tests cover 1 to 6, 8, 11 and 13.
- **Finding 9:** fixed by tuning each network without links as well. Backward links and the smaller feature sets still use settings tuned for the full version, and the report says so.
- **Finding 22:** the author read the notice directly on the Kaggle page in a browser. See [elliptic_notice.md](elliptic_notice.md).
- **Findings 21 and 23 to 28:** the wording was changed, or the limit was added to the README and the write-up.

Since the review, the full run finished on a graphics card with the real data. Not yet checked by anyone: the Docker build and the GitHub Actions workflow.

## Findings

| # | Severity | Where | Problem and evidence | Suggested fix |
|---|---|---|---|---|
| 1 | Must fix | `pipeline.py` 91, 100, 134, 148, 174, 294, 316 | **Old results are reused after the data or settings change.** Files are matched by name only. Ran: I finished a run, then started a second one in the same folder with different data and a different budget. It ended in 0.1 seconds and changed 0 of 102 run files. `data_profile.json` was rewritten with the new data's checksum, so the old scores then carried the wrong origin. This can happen when an updated notebook meets an old Google Drive folder. | At the start, save a fingerprint of the file checksums, the budget, the settings in `config.py` and the source code. Stop if a stored one differs. |
| 2 | Must fix | `report.py` 66 to 87; `pipeline.py` 309 to 338 | **The headline can contradict itself.** The area it prints is the mean over seeds, but the comparison uses scores averaged over seeds, which is a different and usually stronger model. Ran, with chosen numbers: it printed "+0.021 ... The interval excludes zero" in favour of the hybrid, then "Random Forest won this track. No graph model ... beat it". Ran, with made-up scores: averaging over seeds raised a noisy model from 0.414 to 0.570 and a steadier one from 0.539 to 0.612, so the gap depends on the method. | In each resample, compute the area for each seed and average the differences. |
| 3 | Must fix | `report.py` 67, 78 to 87 | **"Beat" and "won" ignore uncertainty, and the best graph network is picked on the test period.** Line 67 takes the highest of four test scores. Ran: it printed "Graph attention network, 0.500) beat Random Forest (0.500)". In an exact tie between the forest and a hybrid, it named the hybrid as the highest score. | Use `best_graph_network` from validation. Say "scored higher" or "scored lower", and use "beat" only if the interval excludes zero. Report ties as ties. |
| 4 | Must fix | `report.py` 198 to 208 | **A resume line claims success whatever happens.** Ran with F1 0.11: "Reproduced 2019 Bitcoin fraud paper: Random Forest F1 0.11 vs 0.79". With an area of 0.05: "Removed leaky features; Logistic regression kept 0.05". No model name made a line too long. | Write "Reproduced" only if the row is within `CLOSE`, otherwise "Re-ran". Replace "kept" with "scored" and add the area of a random ranking. |
| 5 | Must fix | `service/app.py` 174 to 175; `README.md`, service section; `benchmark_latency.py` 95 to 105 | **Callers are told to send too little of the graph.** The text asks for the transactions that pay into the scored one. The networks have two layers, and graph convolution also needs the link counts of the senders. Ran, 100 transactions for each network: with direct payers only, scores moved by up to 0.79 and 1 to 5 alerts changed. With two steps back, GraphSAGE and attention were exact, but graph convolution was still off by up to 0.06. With three steps back, all were exact. By default the service also scores the context transactions, whose own payers are missing. | For models that use links, ask for all payers up to three steps back, report that number in `/model`, and require `score_ids`. Use the same shape in the benchmark. |
| 6 | Must fix | `results.py` 56; `pipeline.py` 154, 207 | **An interrupted write blocks every restart.** Files are written in place, and a file that exists counts as finished. Ran: a cut-off run file gave `JSONDecodeError` on restart. The user would have to find and delete that file by hand. | Write to a temporary name in the same folder, then call `os.replace`. Do the same for `.npy` files. |
| 7 | Should fix | `pipeline.py` 204; `build_notebook.py` 75, 90 | **Practice and real runs share one model folder.** Scores are kept apart, but both write `artifacts/bundle`. Ran: after I altered the bundle of a finished run, a restart left it altered. So a practice run after a real run replaces the real model for good, and `fraud_model.zip` then holds the practice model. The service does refuse it by default. | Use one folder per source, and stop the packing cell if `data_source` is not what was asked for. |
| 8 | Should fix | `pipeline.py` 177, 277 | **The ablation does not reuse the tuned graph network, although the comment says so.** Line 277 adds `use_edges`, so the key never matches. Ran: every graph row was fitted again, and only the forest was reused. On a graphics card the repeat can differ slightly, so the same model may show two scores. | Put `use_edges: True` in the graph settings built by `tuned_spec`. |
| 9 | Should fix | `pipeline.py` 266 to 289; `report.py` 142 | **Links on or off is not an even comparison.** Learning rate, dropout and number of epochs were tuned with links on. The architecture was also chosen with links on. This favours links, and "slightly under-tuned" is a guess about the size. The row with backward links has the same problem in reverse. Read. | Tune the version without links on validation with the same grid. Otherwise, say that the gain from links may be overstated. |
| 10 | Should fix | `pipeline.py` 329 to 338; `report.py` 72 | **The 95 percent interval is too narrow with 15 steps.** Ran: with two made-up models of equal average strength, it excluded zero in 17 of 200 trials when steps varied a little, and in 29 of 200 when they varied a lot (200 to 300 resamples each, the second test on smaller data). About 10 would be expected. It also ignores seeds and the fact that there are two tracks. | Call it a rough interval. Add the number of steps in which each model leads. Do not use it alone to claim a win. |
| 11 | Should fix | `results.py` 76; `report.py` 33 to 38 | **Undefined values disappear from the average.** Ran: precision defined in one seed of five printed as "1.000", with no spread, exactly like a model without randomness. A seed that raises no alert therefore improves the mean precision. | Print "1.000 (1 of 5 seeds)" whenever `n` is below the number of seeds. |
| 12 | Should fix | `report.py` 175 to 186; `pipeline.py` 193 to 197 | **The cost table leaves out the simplest rival: alert on everything.** With about 6.4 percent illicit (paper extract, section 9), alerting on all is cheaper than alerting on nothing once a miss costs more than about 15 false alarms. That includes the assumed 20. The table shows only "no alerts", which flatters the model. Worked out by hand. | Add a column with the cost of alerting on everything. |
| 13 | Should fix | `sql/prepare.sql` 7; `data.py` 131 to 132 | **DuckDB guesses column types from the first rows and can round values without an error.** Ran: a column that was 0 for 30,000 rows and decimal afterwards was read as whole numbers, so -1.278 became -1. `verify_against_pyg` caught it and would stop the real run at the start. `load_graph` alone did not. | Give the types explicitly: whole numbers for the first two columns, `DOUBLE` for the rest. |
| 14 | Should fix | `benchmark_latency.py` 51 to 61, 77 | **The response time may come from a graphics card without saying so.** In Colab the service would load a graph model onto the card, while the Docker image uses the processor. `machine()` does not record a card. Read. | Hide the card from the server with `CUDA_VISIBLE_DEVICES=""`, or record the device and print it. |
| 15 | Should fix | `Dockerfile` 10 to 13 | **The image installs newer library versions than the ones that saved the model.** Saved scikit-learn models are not guaranteed to load in another version. The bundle records no versions. Read. The image was not built. | Install from `requirements-lock.txt`, store versions in `bundle.json`, and refuse a mismatch. |
| 16 | Should fix | `report.py` 137; `pipeline.py` 280 | **The ablation table hides the direction of links in the paper track.** Ran: GraphSAGE was tuned to "both", but its row said "yes" and not "both ways". | Save the direction from `params` with every graph run. |
| 17 | Should fix | `report.py` 112 to 131 | **The match count gives graph networks two chances.** Ran: it counts 16 rows, but the paper's table has 14. | Count only the main reading, both directions. Show forward rows outside the count. |
| 18 | Should fix | `pipeline.py` 298 to 306; `report.py` 162 to 167 | **The refitted forest is not like the forest beside it.** It has 50 trees and one seed, against 100 trees and five seeds. The table does not say this, or that labels are assumed to arrive at once. Read. | Use the same number of trees and add one sentence under the table. |
| 19 | Should fix | `build_notebook.py` 25 | **Saving to Google Drive is off by default.** At real size, a forest took 17 to 57 seconds here with two processors, and the plan has over 100 forests plus hundreds of network fits. The full run will probably take hours, and a lost connection would lose everything. Time on a graphics card was not measured. | Switch it on by default, or put the warning in the first instruction. |
| 20 | Should fix | `metrics.py` 24; `pipeline.py` 106 to 121 | **One unstable setting would stop the whole run.** A score that is not a number raises an error during tuning, and a restart would meet it again. This is unlikely at these learning rates. Read. | Record such a trial as failed and carry on. |
| 21 | Disclose | `service/schemas.py` 55 | **"True if no input was computed with later information" is not proven.** Elliptic appears to have standardised the columns over the whole period, and f95 to f130 may inherit the address-history problem. A caller also cannot compute the columns for a new payment, because their meaning and scaling are not public. The README says part of this. The service does not. | Reword to "uses no column that Elliptic flagged and no message from a later transaction". State that the service is a demonstration. |
| 22 | Disclose | `config.py` 23 to 27 | **The list of flagged columns rests on one page that I could not confirm.** The page did not load for the reviewer. The step from f-numbers to positions assumes that f1 is the time step. The arithmetic is right under that assumption: positions 21 to 92 and 129 to 164. | Save a dated copy of the notice. State the assumption in the README. |
| 23 | Disclose | `experiments.py` 1; `WALKTHROUGH.md`, item 8 | **"Before any test score was seen" is too strong.** The published test results, the drop at step 43 and later replications were known. | Write "before any test score of our own". |
| 24 | Disclose | `experiments.py` 50 to 64; `pipeline.py` 117, 163 | **The same five steps tune, choose and set thresholds, and models get unequal numbers of tries.** In the paper track each graph network can pick from 320 combinations of setting and epoch, and the forest from 8. Validation scores are therefore too high, most of all for networks, and the choice may lean towards them. Test scores are not affected directly. | Say so, and never present validation scores as performance. |
| 25 | Disclose | `pipeline.py` 158 to 162, 187 to 197 | **Thresholds move to a different model.** They are set on pooled scores from networks fitted on steps 1 to 29, then used on models refitted on steps 1 to 34. Only `INTERVIEW.md` says this. | Add it to the text under the threshold table. |
| 26 | Disclose | `pipeline.py` 259 | **The served model is one seed, but the headline is a mean over five.** The seed was fixed in advance, which is right. | State the F1 of seed 0 beside the service. |
| 27 | Disclose | `report.py` 24 | **"Upper bound" is not guaranteed on this test period.** The time-safe track could score higher after the drop. | Write "optimistic, uses later information". |
| 28 | Disclose | `README.md` 5; `WRITEUP.md`, section 7 | **Two claims come before the evidence.** "Reproduces the main results" is not yet known. "Our outputs separate" the three causes of the drop is too strong: they give hints and cannot prove a cause. | Write "Attempts to reproduce" and "help to tell apart". |

## Checks that passed

**Real size (ran).** I built a made-up data set with 203,769 nodes, 234,355 links, 165 features and a 660 MB features file.

| Step | Time | Peak memory |
|---|---|---|
| `load_graph` | 4.2 seconds | 0.7 GB |
| `verify_against_pyg` | 5.4 seconds | 1.9 GB |
| Short fits of all four networks and the baselines, processor only | 0.4 to 0.6 seconds per network epoch | 2.1 GB |

This is well inside 12 GB. Graphics memory was not measured, because there is no card here.

**Future data**
- The split, the slices, the scalers and the tuning use only the steps they should. The project's own test scrambles later data and passes. All 162 tests passed (ran).
- Forward scores do not depend on later transactions, including through link counts (ran, in the project's tests).
- Cross-fitted scores never see their own labels. They do use later training blocks, which `WRITEUP.md` states.
- The paper's embedding method lets training labels shape the forest's inputs. That is a known weakness and is stated. It is not a leak from the test period.

**Numbers**
- `cheapest_threshold` agrees with a full search and handles ties (ran, in the project's tests).
- scikit-learn's new `alpha` equals 1 divided by the old `C` (ran).
- Joins, label mapping and step counts in the SQL are right (read, and ran against PyTorch Geometric).
- Network weights are saved for the processor, so they load without a graphics card (read).

## Fidelity to the paper

The stated settings match `paper_extract.md`: 50 trees and 50 features, one hidden layer of 50, 200 epochs, two graph layers, embedding size 100, 1,000 epochs, loss weights 0.3 and 0.7. `WRITEUP.md` records the main deviations: no time step column, scaling, link direction, source of the embeddings, more iterations for logistic regression, and no EvolveGCN.

One point needs more weight there. With one update per epoch, the perceptron gets only 200 updates in total. If its row does not match, this is the first thing to suspect, and the result should not be read as evidence against the paper.

## Not checked

- Training on the real data, on a graphics card, or in Colab itself.
- Building or running the Docker image, and the GitHub Actions workflow.
- The numbers in `paper_extract.md` against the paper.
