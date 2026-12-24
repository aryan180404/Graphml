"""Runs every experiment in a fixed order and saves each result.

  prepare  load, check and profile the data
  tune     compare settings on validation steps 30 to 34
  select   compare tuned models over all seeds on validation, pick one per track, set thresholds
  final    refit on steps 1 to 34 and score the test steps

Tune and select receive a graph that ends at step 34, so they cannot read the test period.
Final refuses to start until the selection is on disk. Finished runs are skipped on a restart.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from . import config as C
from . import experiments as E
from .bundle import ScoringBundle, bundle_folder
from .data import GraphData
from .metrics import alert_cost, cheapest_threshold, illicit_metrics, per_step_metrics
from .models.baselines import LogisticRegressionModel, MLPModel, RandomForestModel
from .models.graph_nets import GraphNetModel
from .models.hybrid import HybridModel
from .results import ResultStore, mean_and_spread, versions

TABULAR_CLASSES = {"logistic_regression": LogisticRegressionModel, "random_forest": RandomForestModel,
                   "mlp": MLPModel}


def fingerprint(graph: GraphData, budget: E.Budget) -> dict:
    """What a result depends on: the data files, the amount of work and the code."""
    here = Path(__file__).parent
    code = hashlib.sha256()
    for path in sorted([*here.glob("*.py"), *here.glob("models/*.py"), *here.glob("sql/*.sql")]):
        if path.name not in ("report.py", "bundle.py"):  # these cannot change a score
            code.update(path.name.encode() + path.read_bytes())
    arrays = hashlib.sha256()
    for array in (graph.x, graph.y, graph.time_step, graph.edge_index):
        arrays.update(np.ascontiguousarray(array).tobytes())
    return {"data": arrays.hexdigest(), "code": code.hexdigest(), "budget": json.loads(json.dumps(asdict(budget)))}


def _key(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:10]


class Pipeline:
    def __init__(self, graph: GraphData, project_root: str | Path, budget: E.Budget = E.FULL):
        if budget.quick and graph.source == "real":
            raise ValueError("the quick budget is only for made-up graphs")
        self.graph, self.budget = graph, budget
        self.store = ResultStore(project_root, graph.source)
        self.root = Path(project_root)
        self._refuse_mixed_results()
        self.train = graph.slice_steps(*C.TRAIN_STEPS)
        self.fit = graph.slice_steps(*C.FIT_STEPS)
        self.validation = graph.slice_steps(*C.VALIDATION_STEPS)
        self.test = graph.slice_steps(*C.TEST_STEPS)
        # Tuned models share fitted networks with the hybrids. A small cache avoids refitting.
        self._network = lru_cache(maxsize=8)(self._fit_network)

    def _refuse_mixed_results(self) -> None:
        """Finished runs are skipped on a restart. That is only right if nothing has changed."""
        now = fingerprint(self.graph, self.budget)
        if self.store.exists("fingerprint"):
            before = self.store.read("fingerprint")
            changed = [k for k in now if before.get(k) != now[k]]
            if changed:
                raise RuntimeError(f"{self.store.dir} holds results from an earlier version (changed: "
                                   f"{', '.join(changed)}). Move or delete that folder, then start again.")
        self.store.write("fingerprint", now)

    # ---------- building and fitting ----------

    def _fit_network(self, params_json: str, period: str) -> GraphNetModel:
        graph = getattr(self, period)
        return GraphNetModel(**json.loads(params_json)).fit(graph, graph.labelled())

    def fit_model(self, spec: dict, period: str):
        """spec: {"type": "tabular"|"graph"|"hybrid", ...}. period: "fit" or "train"."""
        graph = getattr(self, period)
        if spec["type"] == "tabular":
            return TABULAR_CLASSES[spec["model"]](**spec["params"]).fit(graph, graph.labelled())
        if spec["type"] == "graph":
            return self._network(json.dumps(spec["params"], sort_keys=True), period)
        model = HybridModel(spec["graph_params"], spec["head_params"], head=spec["head"], mode=spec["mode"])
        network = self._network(json.dumps(spec["graph_params"], sort_keys=True), period)
        return model.fit(graph, graph.labelled(), fitted_graph_model=network)

    def tuned_spec(self, name: str, track: str, seed: int, best_graph: str | None = None) -> dict:
        chosen = self.store.read("tuning")["chosen"][track]
        features = {"feature_set": E.TRACKS[track], "seed": seed}
        if name in E.TABULAR:
            return {"type": "tabular", "model": name, "params": {**chosen[name], **features}}
        if name in (*E.GRAPH_ARCHS, *E.NO_LINKS):
            return {"type": "graph", "params": {**chosen[name], "arch": name.removesuffix("_nolinks"), **features}}
        return {"type": "hybrid", "head": "random_forest",
                "mode": "embedding" if name == "forest_plus_embedding" else "crossfit",
                "graph_params": {**chosen[best_graph], "arch": best_graph, **features},
                "head_params": {**chosen["random_forest"], **features}}

    # ---------- phases ----------

    def prepare(self) -> None:
        self.store.write("data_profile", {**self.graph.info, "versions": versions(),
                                          "n_features": C.N_FEATURES, "feature_sets": {
                                              k: C.feature_names(k) for k in C.FEATURE_SETS}})

    def _validation_points(self, name: str, params: dict) -> list[dict]:
        """Validation scores for one setting: one point, or one for every few epochs."""
        fit, val = self.fit, self.validation
        if name in ("logistic_regression", "random_forest"):
            model = TABULAR_CLASSES[name](**params).fit(fit, fit.labelled())
            score = model.predict_scores(val)[val.labelled()]
            return [{"epoch": None, "auprc": illicit_metrics(val.y[val.labelled()], score)["auprc"]}]
        model = (MLPModel(**params) if name == "mlp"
                 else GraphNetModel(arch=name.removesuffix("_nolinks"), **params))
        return model.fit_with_curve(fit, fit.labelled(), val, val.labelled(), every=self.budget.curve_every)

    def tune(self) -> None:
        if self.store.exists("tuning"):
            return
        trials, chosen = [], {}
        for track, feature_set in E.TRACKS.items():
            chosen[track] = {}
            for name in (*E.TABULAR, *E.GRAPH_ARCHS, *E.NO_LINKS):
                part = f"partial/tune_{track}_{name}"  # lets an interrupted run carry on
                if self.store.exists(part):
                    saved = self.store.read(part)
                    trials += saved["trials"]
                    chosen[track][name] = saved["settings"]
                    continue
                best, first_trial = None, len(trials)
                for setting in E.tuning_grid(name, track, self.budget):
                    params = {**setting, "feature_set": feature_set, "seed": 0}
                    started = time.perf_counter()
                    try:
                        points = self._validation_points(name, params)
                    except ValueError as problem:  # training diverged: record it and carry on
                        trials.append({"track": track, "model": name, "settings": setting, "failed": str(problem)})
                        print(f"tune {track:5s} {name:20s} failed: {problem} {setting}", flush=True)
                        continue
                    top = max(points, key=lambda p: p["auprc"])
                    trial = {"track": track, "model": name, "settings": setting, "best_epoch": top["epoch"],
                             "validation_auprc": top["auprc"], "seconds": time.perf_counter() - started}
                    trials.append(trial)
                    print(f"tune {track:5s} {name:20s} {top['auprc']:.4f} {setting}", flush=True)
                    if best is None or top["auprc"] > best["validation_auprc"]:
                        best = trial
                if best is None:
                    raise RuntimeError(f"every setting failed for {name} on the {track} track")
                settings = dict(best["settings"])
                if best["best_epoch"] is not None:
                    settings["epochs"] = best["best_epoch"]
                chosen[track][name] = settings
                self.store.write(part, {"settings": settings, "trials": trials[first_trial:]})
        self.store.write("tuning", {"metric": "area under the precision-recall curve",
                                    "fitted_on_steps": C.FIT_STEPS, "compared_on_steps": C.VALIDATION_STEPS,
                                    "chosen": chosen, "trials": trials})

    def select(self) -> None:
        if self.store.exists("selection"):
            return
        val = self.validation
        mask = val.labelled()
        y = val.y[mask]
        outcome = {}
        for track in E.TRACKS:
            scores: dict[str, list[np.ndarray]] = {}
            best_graph = None
            for name in (*E.TABULAR, *E.GRAPH_ARCHS, *E.HYBRIDS):
                if name in E.HYBRIDS and best_graph is None:
                    best_graph = max(E.GRAPH_ARCHS, key=lambda a: np.mean(
                        [average_precision_score(y, s) for s in scores[a]]))
                part = self.store.dir / "partial" / f"select_{track}_{name}.npy"
                if part.exists():
                    scores[name] = list(np.load(part))
                    continue
                scores[name] = [self.fit_model(self.tuned_spec(name, track, seed, best_graph), "fit")
                                .predict_scores(val)[mask] for seed in self.budget.seeds]
                self.store.write_array(f"partial/select_{track}_{name}", np.stack(scores[name]))
                print(f"select {track:5s} {name}", flush=True)
            table = {}
            for name, runs in scores.items():
                pooled_y, pooled = np.tile(y, len(runs)), np.concatenate(runs)
                table[name] = {
                    "auprc": mean_and_spread([average_precision_score(y, s) for s in runs]),
                    "thresholds": {str(ratio): cheapest_threshold(pooled_y, pooled, ratio, C.COST_FALSE_ALARM)
                                   for ratio in C.COST_RATIO_SENSITIVITY}}
            winner = max(table, key=lambda n: table[n]["auprc"]["mean"])
            outcome[track] = {"candidates": table, "best_graph_network": best_graph, "winner": winner}
        self.store.write("selection", {
            "rule": "highest mean validation area under the precision-recall curve over all seeds",
            "fitted_on_steps": C.FIT_STEPS, "compared_on_steps": C.VALIDATION_STEPS,
            "seeds": self.budget.seeds, "tracks": outcome,
            "costs": {"missed_illicit": C.COST_MISSED_ILLICIT, "false_alarm": C.COST_FALSE_ALARM}})

    def _score_test(self, run_id: str, group: str, label: dict, spec: dict, seed: int,
                    thresholds: dict | None = None, export_as: str | None = None) -> None:
        name = f"runs/{group}/{run_id}_seed{seed}"
        if self.store.exists(name):
            return
        # The full version in an ablation is the tuned model itself, so its scores are reused.
        same = self._scored.get(_key(spec)) if group == "ablation" else None
        if same:
            self.store.write(name, {**self.store.read(same), **label, "group": group, "run_id": run_id,
                                    "same_model_as": same, "cost": None})
            return
        started = time.perf_counter()
        model = self.fit_model(spec, "train")
        fit_seconds = time.perf_counter() - started
        mask = self.test.labelled()
        y, steps = self.test.y[mask], self.test.time_step[mask]
        score = model.predict_scores(self.test)[mask]
        payload = {**label, "group": group, "run_id": run_id, "seed": seed, "params": model.params,
                   "edge_direction": model.params.get("edge_direction"),
                   "spec_key": _key(spec),
                   "fit_seconds": fit_seconds, "metrics": illicit_metrics(y, score),
                   "per_step": per_step_metrics(y, score, steps)}
        if thresholds:
            payload["cost"] = {ratio: {
                "threshold": t, **{k: v for k, v in illicit_metrics(y, score, t).items() if k != "threshold"},
                "cost": alert_cost(y, score, t, float(ratio), C.COST_FALSE_ALARM),
                "cost_at_0.5": alert_cost(y, score, 0.5, float(ratio), C.COST_FALSE_ALARM),
                "cost_if_no_alerts": float(ratio) * int((y == 1).sum()),
                "cost_if_all_alerts": C.COST_FALSE_ALARM * int((y == 0).sum())} for ratio, t in thresholds.items()}
        if export_as:
            ScoringBundle(model=model, threshold=thresholds[str(C.COST_MISSED_ILLICIT)],
                          data_source=self.graph.source, name=export_as,
                          details={"trained_on_steps": list(C.TRAIN_STEPS), "seed": seed,
                                   "assumed_cost_ratio": C.COST_MISSED_ILLICIT / C.COST_FALSE_ALARM,
                                   "results_file": f"{self.store.dir.name}/{name}.json"},
                          ).save(bundle_folder(self.root, self.graph.source))
        self.store.write_array(f"predictions/{group}__{run_id}_seed{seed}", score.astype(np.float32))
        self.store.write(name, payload)  # written last, so an interrupted run is repeated
        self._scored[_key(spec)] = name
        f1, auprc = payload["metrics"]["f1"], payload["metrics"]["auprc"]
        print(f"final {group:12s} {run_id:40s} seed {seed} f1 {f1:.3f} auprc {auprc:.3f} "
              f"{fit_seconds:.0f}s", flush=True)

    def final(self) -> None:
        if not self.store.exists("selection"):
            raise RuntimeError("choose the models on validation data first (phase: select)")
        self._scored = {}
        for path in (self.store.dir / "runs").rglob("*.json"):  # finished runs from before a restart
            run = json.loads(path.read_text())
            if "same_model_as" not in run:
                self._scored[run["spec_key"]] = path.relative_to(self.store.dir).with_suffix("").as_posix()
        for seed in self.budget.seeds:
            self._reproduction(seed)
            self._tuned(seed)
            self._ablations(seed)
        self._rolling_retrain()
        self._compare()
        self._summarise()

    def _reproduction(self, seed: int) -> None:
        b = self.budget
        heads = {"logistic_regression": {}, "random_forest": {"n_estimators": b.paper_forest_trees},
                 "mlp": {"epochs": b.paper_mlp_epochs}}

        def network(arch, direction):
            return {"arch": arch, "feature_set": "AF", "edge_direction": direction,
                    "epochs": b.paper_graph_epochs, "seed": seed}

        for arch in ("gcn", "skip_gcn"):
            for direction in ("forward", "both"):
                self._score_test(f"{arch}_{direction}", "reproduction",
                                 {"model": arch, "features": "AF"},
                                 {"type": "graph", "params": network(arch, direction)}, seed)
        for features in ("LF", "AF"):
            for head, extra in heads.items():
                params = {**extra, "feature_set": features, "seed": seed}
                self._score_test(f"{head}_{features}", "reproduction", {"model": head, "features": features},
                                 {"type": "tabular", "model": head, "params": params}, seed)
                self._score_test(f"{head}_{features}+NE", "reproduction",
                                 {"model": head, "features": f"{features}+NE"},
                                 {"type": "hybrid", "head": head, "mode": "embedding", "head_params": params,
                                  "graph_params": network("gcn", E.PAPER_DIRECTION)}, seed)

    def _tuned(self, seed: int) -> None:
        selection = self.store.read("selection")["tracks"]
        for track, chosen in selection.items():
            for name in (*E.TABULAR, *E.GRAPH_ARCHS, *E.HYBRIDS):
                # Seed 0 is exported. It was fixed in advance, not picked for its test score.
                export = (f"{name} ({track} track)" if track == "safe" and seed == self.budget.seeds[0]
                          and name == chosen["winner"] else None)
                self._score_test(f"{track}_{name}", "tuned",
                                 {"model": name, "track": track, "features": E.TRACKS[track]},
                                 self.tuned_spec(name, track, seed, chosen["best_graph_network"]), seed,
                                 thresholds=chosen["candidates"][name]["thresholds"], export_as=export)

    def _ablations(self, seed: int) -> None:
        """Neighbour features on or off, links on or off. Networks without links have their own tuned
        settings. All settings were tuned with the full feature set of the track."""
        selection = self.store.read("selection")["tracks"]
        for track, chosen in selection.items():
            for features in (E.TRACKS[track], E.LOCAL_ONLY[track]):
                neighbour_features = features == E.TRACKS[track]
                for name in ("random_forest", *dict.fromkeys(["gcn", chosen["best_graph_network"]])):
                    for links in ([False] if name == "random_forest" else [True, False]):
                        tuned_as = name if links or name == "random_forest" else f"{name}_nolinks"
                        base = self.tuned_spec(tuned_as, track, seed)
                        params = {**base["params"], "feature_set": features}
                        self._score_test(
                            f"{track}_{name}_{features}_{'links' if links else 'nolinks'}", "ablation",
                            {"model": name, "track": track, "features": features,
                             "neighbour_features": neighbour_features, "links": links},
                            {**base, "params": params}, seed)
        # How much do messages from later transactions add when the features are clean?
        best = selection["safe"]["best_graph_network"]
        spec = self.tuned_spec(best, "safe", seed)
        self._score_test(f"safe_{best}_SAFE_backward_links", "ablation",
                         {"model": best, "track": "safe", "features": "SAFE", "neighbour_features": True,
                          "links": True},
                         {**spec, "params": {**spec["params"], "edge_direction": "both"}}, seed)

    def _rolling_retrain(self) -> None:
        """Diagnosis of a sudden drop, not a contender. For each test step the forest is refitted on
        all earlier steps, which assumes that their true labels are known at once."""
        if self.store.exists("rolling_retrain"):
            return
        seed, rows = self.budget.seeds[0], []
        for track in E.TRACKS:
            params = self.tuned_spec("random_forest", track, seed)["params"]
            for step in range(C.TEST_STEPS[0], C.TEST_STEPS[1] + 1):
                past, now = self.graph.slice_steps(1, step - 1), self.graph.slice_steps(step, step)
                model = RandomForestModel(**params).fit(past, past.labelled())
                mask = now.labelled()
                rows.append({"track": track, "time_step": step,
                             **illicit_metrics(now.y[mask], model.predict_scores(now)[mask])})
        self.store.write("rolling_retrain", {"model": "random_forest", "seed": seed, "rows": rows})

    def _seed_scores(self, track: str, name: str) -> list[np.ndarray]:
        folder = self.store.dir / "predictions"
        return [np.load(folder / f"tuned__{track}_{name}_seed{s}.npy") for s in self.budget.seeds]

    def _compare(self) -> None:
        """Is the chosen model really better than its natural rival?

        The difference is between the two mean areas over seeds, the same numbers as in the tables.
        Whole time steps are resampled, because transactions inside a step are not independent. With
        15 steps the interval is rough and tends to be too narrow.
        """
        if self.store.exists("comparison"):
            return
        selection = self.store.read("selection")["tracks"]
        mask = self.test.labelled()
        y, steps = self.test.y[mask], self.test.time_step[mask]
        rows_of = [np.flatnonzero(steps == s) for s in np.unique(steps)]
        rng = np.random.default_rng(0)
        outcome = {}
        for track, chosen in selection.items():
            winner = chosen["winner"]
            rival = "random_forest" if winner != "random_forest" else chosen["best_graph_network"]
            a, b = self._seed_scores(track, winner), self._seed_scores(track, rival)

            def difference(rows, a=a, b=b):
                return (np.mean([average_precision_score(y[rows], s[rows]) for s in a])
                        - np.mean([average_precision_score(y[rows], s[rows]) for s in b]))

            by_step = [difference(rows) for rows in rows_of if y[rows].any()]
            samples = []
            for _ in range(self.budget.bootstrap_samples):
                rows = np.concatenate([rows_of[i] for i in rng.integers(0, len(rows_of), len(rows_of))])
                if y[rows].any():
                    samples.append(difference(rows))
            outcome[track] = {"chosen": winner, "rival": rival, "auprc_difference": difference(np.arange(len(y))),
                              "interval_95": list(np.percentile(samples, [2.5, 97.5])), "samples": len(samples),
                              "steps_compared": len(by_step), "steps_led_by_chosen": sum(d > 0 for d in by_step)}
        self.store.write("comparison", {"method": "difference of mean areas over seeds, resampling whole test "
                                        "time steps", "tracks": outcome})

    def _summarise(self) -> None:
        """One row per experiment: mean and spread over seeds."""
        groups: dict[tuple, list[dict]] = {}
        for path in sorted((self.store.dir / "runs").rglob("*.json")):
            run = json.loads(path.read_text())
            groups.setdefault((run["group"], run["run_id"]), []).append(run)
        rows = []
        for (group, run_id), runs in groups.items():
            row = {k: runs[0].get(k) for k in ("model", "track", "features", "links", "neighbour_features",
                                               "edge_direction")}
            row |= {"group": group, "run_id": run_id, "seeds": sorted(r["seed"] for r in runs)}
            row |= {m: mean_and_spread([r["metrics"][m] for r in runs])
                    for m in ("precision", "recall", "f1", "auprc", "micro_f1")}
            row["per_step"] = [{"time_step": points[0]["time_step"], "n_illicit": points[0]["n_illicit"],
                                "n": points[0]["n"],
                                **{m: mean_and_spread([p[m] for p in points])
                                   for m in ("precision", "recall", "f1", "auprc")}}
                               for points in zip(*[r["per_step"] for r in runs])]
            if runs[0].get("cost"):
                row["cost"] = {ratio: {k: mean_and_spread([r["cost"][ratio][k] for r in runs])
                                       for k in ("cost", "cost_at_0.5", "cost_if_no_alerts",
                                                 "cost_if_all_alerts", "precision",
                                                 "recall", "threshold", "fp", "fn")}
                               for ratio in runs[0]["cost"]}
            rows.append(row)
        y = self.test.y[self.test.labelled()]
        self.store.write("summary", {"tested_on_steps": C.TEST_STEPS, "seeds": self.budget.seeds,
                                     "illicit_share_of_labelled_test": float((y == 1).mean()),
                                     "n_labelled_test": len(y), "rows": rows, "versions": versions()})

    def run(self) -> None:
        self.prepare()
        self.tune()
        self.select()
        self.final()
