"""Fills the result blocks in the documents from files in results/.

No number in a result block is typed by hand. A file that did not come from the real Elliptic data
is refused. Until the real run exists, every block says that it has not been run.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import config as C
from .experiments import GRAPH_ARCHS, LOCAL_ONLY, TRACKS
from .results import read_real

NAMES = {
    "logistic_regression": "Logistic regression", "random_forest": "Random Forest",
    "mlp": "Multilayer perceptron", "gcn": "Graph convolutional network",
    "skip_gcn": "Graph convolutional network with skip", "sage": "GraphSAGE",
    "gat": "Graph attention network", "forest_plus_embedding": "Random Forest + graph embedding",
    "forest_plus_crossfit": "Random Forest + cross-fitted graph score",
}
TRACK_NAMES = {"safe": "Time-safe track (no flagged column)",
               "paper": "Paper track (all features, uses later information)"}
NOT_RUN = ("*Not run yet. The real data set is needed for this block. Run `notebooks/train_on_colab.ipynb`, "
           "then `python scripts/make_report.py`.*")
CLOSE = 0.02  # an F1 within this distance of the paper counts as a match; fixed before the run
MAIN_RATIO = str(C.COST_MISSED_ILLICIT / C.COST_FALSE_ALARM)
SHUTDOWN_STEP = 43  # the paper places the closure of a dark market here
RESUME_LIMIT = 115


def _spread(cell: dict, digits: int = 3) -> str:
    if cell["mean"] is None:
        return "undefined"
    text = f"{cell['mean']:.{digits}f}"
    if cell["n"] < cell["n_seeds"]:
        text += f" ({cell['n']} of {cell['n_seeds']} seeds)"
    # Logistic regression ignores the seed. "± 0.000" would suggest a measured spread.
    return text if cell["std"] is None or cell["min"] == cell["max"] else f"{text} ± {cell['std']:.{digits}f}"


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


class Report:
    def __init__(self, project_root: str | Path):
        self.root = Path(project_root)
        results = self.root / "results"
        needed = ("summary", "selection", "comparison", "rolling_retrain", "data_profile", "tuning")
        self.ready = all((results / f"{n}.json").exists() for n in needed)
        if self.ready:
            self.data = {n: read_real(results / f"{n}.json") for n in needed}
            self.rows = {r["run_id"]: r for r in self.data["summary"]["rows"]}
        latency = results / "latency.json"
        # A response time measured on a demo model is a real time, but not for the real model.
        self.latency = json.loads(latency.read_text()) if latency.exists() else None

    # ---------- blocks ----------

    def headline(self) -> str:
        return "\n\n".join(self._track_headline(track, title) for track, title in TRACK_NAMES.items())

    def _track_headline(self, track: str, title: str) -> str:
        chosen = self.data["selection"]["tracks"][track]
        tuned = {r["model"]: r for r in self.rows.values() if r["group"] == "tuned" and r["track"] == track}
        area = {name: round(row["auprc"]["mean"], 3) for name, row in tuned.items()}
        name, network, c = chosen["winner"], chosen["best_graph_network"], self.data["comparison"]["tracks"][track]
        low, high = c["interval_95"]
        out = [f"**{title}.** Chosen on validation: {NAMES[name]}. On the test period it scored F1 "
               f"{_spread(tuned[name]['f1'])} and area under the precision-recall curve "
               f"{_spread(tuned[name]['auprc'])}."]

        best = max(area.values())
        leaders = [n for n in area if area[n] == best]
        if leaders == ["random_forest"]:
            out.append("**Random Forest won on the test period.** No graph model, alone or combined with it, "
                       "scored higher.")
        elif len(leaders) > 1:
            out.append(f"Tied for the highest test score ({best:.3f}): {', '.join(NAMES[n] for n in leaders)}.")
        else:
            out.append(f"The highest test score came from {NAMES[leaders[0]]} ({best:.3f}).")
        if name not in leaders:
            out.append("That was not the model chosen on validation. We keep the validation choice.")

        word = {1: "scored higher than", -1: "scored lower than", 0: "scored the same as"}
        sign = (area[network] > area["random_forest"]) - (area[network] < area["random_forest"])
        out.append(f"The graph network chosen on validation, on its own ({NAMES[network]}, {area[network]:.3f}), "
                   f"{word[sign]} Random Forest ({area['random_forest']:.3f}).")

        # The interval tends to be too narrow, so it must agree with most of the time steps.
        led = c["steps_led_by_chosen"] / c["steps_compared"]
        verdict = ("a clear lead" if low > 0 and led > 0.5 else "clearly behind" if high < 0 and led < 0.5
                   else "no clear difference")
        out.append(f"{NAMES[name]} against {NAMES[c['rival']]}: {c['auprc_difference']:+.3f} in area, rough 95 percent "
                   f"interval {low:+.3f} to {high:+.3f}, ahead in {c['steps_led_by_chosen']} of {c['steps_compared']} "
                   f"time steps. That is {verdict}.")
        return " ".join(out)

    def results_table(self) -> str:
        parts = []
        for track, title in TRACK_NAMES.items():
            winner = self.data["selection"]["tracks"][track]["winner"]
            rows = [r for r in self.rows.values() if r["group"] == "tuned" and r["track"] == track]
            rows.sort(key=lambda r: -r["auprc"]["mean"])
            parts.append(f"**{title}**\n\n" + _table(
                ["Model", "Precision", "Recall", "F1", "Area under precision-recall curve"],
                [[NAMES[r["model"]] + (" (chosen)" if r["model"] == winner else ""),
                  *(_spread(r[m]) for m in ("precision", "recall", "f1", "auprc"))] for r in rows]))
        s = self.data["summary"]
        parts.append(f"Illicit class, time steps {s['tested_on_steps'][0]} to {s['tested_on_steps'][1]}, "
                     f"{s['n_labelled_test']:,} labelled transactions, threshold 0.5, mean ± standard deviation "
                     f"over {len(s['seeds'])} seeds. Logistic regression has no randomness. "
                     "A random ranking would have an area of about "
                     f"{s['illicit_share_of_labelled_test']:.3f}. Source: `results/summary.json`.")
        return "\n\n".join(parts)

    def _published(self) -> list[dict]:
        published = json.loads((self.root / "paper" / "published_numbers.json").read_text())
        return [p for p in published if p["source"].startswith("Table 1")]

    def _pairs(self):
        """Paper row, our row, label, and whether it is the main reading of the paper."""
        for p in self._published():
            if p["model"] in ("gcn", "skip_gcn"):
                yield p, self.rows[f"{p['model']}_both"], "AF, links both ways", True
                yield p, self.rows[f"{p['model']}_forward"], "AF, links forward only", False
            else:
                yield p, self.rows[f"{p['model']}_{p['features']}"], p["features"], True

    def reproduction(self) -> str:
        rows, matches, counted = [], 0, 0
        for p, ours, label, main in self._pairs():
            gap = ours["f1"]["mean"] - p["f1"]
            close = abs(gap) <= CLOSE
            matches += close and main
            counted += main
            rows.append([NAMES[p["model"]], label, *(f"{p[m]:.3f}" for m in ("precision", "recall", "f1")),
                         *(_spread(ours[m]) for m in ("precision", "recall", "f1")), f"{gap:+.3f}",
                         ("yes" if close else "**no**") + ("" if main else " (not counted)")])
        return _table(["Model", "Input", "Paper precision", "Paper recall", "Paper F1", "Our precision",
                       "Our recall", "Our F1", "F1 gap", f"Match within {CLOSE}"], rows) + (
            f"\n\n{matches} of the paper's {counted} rows match, meaning our mean F1 is within {CLOSE} of its F1. "
            "The paper does not state the direction of links. We chose both ways as the main reading before the "
            "run, so the forward rows are shown but not counted. LF: local features. AF: all features. NE: node "
            "embeddings. The paper gives no seeds, so its numbers have no spread. "
            "Source: `results/summary.json` and `paper/published_numbers.json`.")

    def ablations(self) -> str:
        rows = [[TRACK_NAMES[r["track"]].split(" (")[0], NAMES[r["model"]], r["features"],
                 "yes" if r["neighbour_features"] else "no",
                 ("both ways" if r["edge_direction"] == "both" else "forward") if r["links"] else "no",
                 _spread(r["f1"]), _spread(r["auprc"])]
                for r in self.rows.values() if r["group"] == "ablation"]
        return _table(["Track", "Model", "Features", "Neighbour features", "Graph links", "F1",
                       "Area under precision-recall curve"], rows) + (
            "\n\nVersions with and without links were each tuned on validation. Settings were not tuned again for "
            "the smaller feature sets or for backward links, which may hold those rows back. "
            "Source: `results/summary.json`.")

    def _pooled_f1(self, track: str, name: str, first: int, last: int) -> float:
        """F1 over a range of steps, averaged over seeds."""
        values = []
        for path in (self.root / "results" / "runs" / "tuned").glob(f"{track}_{name}_seed*.json"):
            steps = [p for p in read_real(path)["per_step"] if first <= p["time_step"] <= last]
            tp, fp, fn = (sum(p[k] for p in steps) for k in ("tp", "fp", "fn"))
            values.append(2 * tp / (2 * tp + fp + fn))
        return sum(values) / len(values)

    def key_numbers(self) -> str:
        """The comparisons that the written explanation relies on, all from the results files."""
        rows, tracks = self.rows, self.data["selection"]["tracks"]
        area = {name: row["auprc"]["mean"] for name, row in rows.items()}
        out = []

        def add(question, before, after, a, b):
            out.append([question, f"{before} {area[a]:.3f}", f"{after} {area[b]:.3f}", f"{area[b] - area[a]:+.3f}"])

        add("Remove the flagged columns (Random Forest)", "all features", "time-safe",
            "paper_random_forest", "safe_random_forest")
        for track in ("safe", "paper"):
            title, full, local = TRACK_NAMES[track].split(" (")[0].lower(), TRACKS[track], LOCAL_ONLY[track]
            best = tracks[track]["best_graph_network"]
            add(f"Add neighbour features (Random Forest, {title})", "without", "with",
                f"{track}_random_forest_{local}_nolinks", f"{track}_random_forest_{full}_nolinks")
            for name in dict.fromkeys([best, "gcn"]):
                add(f"Add graph links ({NAMES[name]}, {title})", "without", "with",
                    f"{track}_{name}_{full}_nolinks", f"{track}_{name}_{full}_links")
            add(f"Best network instead of Random Forest ({title})", "forest", NAMES[best],
                f"{track}_random_forest", f"{track}_{best}")
            add(f"Give the network's score to the forest ({title})", "forest alone", "with score",
                f"{track}_random_forest", f"{track}_forest_plus_crossfit")
        return _table(["Change", "Before", "After", "Difference"], out) + (
            "\n\nArea under the precision-recall curve on the test period, mean over seeds. "
            "Source: `results/summary.json`.")

    def _illicit_share(self, first: int, last: int) -> float:
        steps = [s for s in self.data["data_profile"]["step_profile"] if first <= s["time_step"] <= last]
        illicit = sum(s["illicit"] for s in steps)
        return illicit / (illicit + sum(s["licit"] for s in steps))

    def periods(self) -> str:
        rolling = {(r["track"], r["time_step"]): r["f1"] for r in self.data["rolling_retrain"]["rows"]}
        parts = []
        for track, title in TRACK_NAMES.items():
            chosen = self.data["selection"]["tracks"][track]
            names = list(dict.fromkeys([chosen["winner"], "random_forest", chosen["best_graph_network"]]))
            series = {n: self.rows[f"{track}_{n}"]["per_step"] for n in names}
            first = series[names[0]]
            parts.append(f"**{title}, F1 by time step**\n\n" + _table(
                ["Time step", "Labelled", "Illicit", *(NAMES[n] for n in names),
                 "Random Forest refitted at each step"],
                [[p["time_step"], p["n"], p["n_illicit"], *(_spread(series[n][i]["f1"]) for n in names),
                  "undefined" if rolling[(track, p["time_step"])] is None
                  else f"{rolling[(track, p['time_step'])]:.3f}"] for i, p in enumerate(first)]))
            before = self._pooled_f1(track, names[0], C.TEST_STEPS[0], SHUTDOWN_STEP - 1)
            after = self._pooled_f1(track, names[0], SHUTDOWN_STEP, C.TEST_STEPS[1])
            parts.append(f"{NAMES[names[0]]}: F1 {before:.3f} over steps {C.TEST_STEPS[0]} to "
                         f"{SHUTDOWN_STEP - 1}, and {after:.3f} from step {SHUTDOWN_STEP} on.")
        return "\n\n".join(parts) + ("\n\nThe refitted forest uses one seed and assumes that all earlier labels "
                                     "arrive at once.\n\n![F1 by time step](%FIGURE%)\n\n"
                                     "Source: `results/summary.json` and `results/rolling_retrain.json`.")

    def threshold(self) -> str:
        winner = self.data["selection"]["tracks"]["safe"]["winner"]
        cost = self.rows[f"safe_{winner}"]["cost"]
        rows = [[f"{float(ratio):.0f} to 1" + (" (assumed)" if ratio == MAIN_RATIO else ""),
                 f"{c['threshold']['mean']:.3f}", _spread(c["precision"]), _spread(c["recall"]),
                 f"{c['cost']['mean']:,.0f}", f"{c['cost_at_0.5']['mean']:,.0f}",
                 f"{c['cost_if_no_alerts']['mean']:,.0f}", f"{c['cost_if_all_alerts']['mean']:,.0f}"]
                for ratio, c in cost.items()]
        main = cost[MAIN_RATIO]
        summary = self.data["summary"]
        illicit = summary["illicit_share_of_labelled_test"] * summary["n_labelled_test"]
        alerts = (main["fp"]["mean"] + illicit - main["fn"]["mean"]) / summary["n_labelled_test"]
        effect = "more" if main["cost"]["mean"] > main["cost_at_0.5"]["mean"] else "less"
        before, after = self._illicit_share(*C.VALIDATION_STEPS), self._illicit_share(*C.TEST_STEPS)
        note = (f"\n\n**At the assumed ratio, the chosen threshold raises an alert on {alerts:.0%} of the labelled "
                f"test transactions, and {main['precision']['mean']:.0%} of those alerts are right.** It costs "
                f"{effect} than a threshold of 0.5. Illicit cases are {before:.1%} of labelled transactions in the "
                f"validation steps, but {after:.1%} in the test steps.")
        return _table(["Cost of a miss to a false alarm", "Threshold", "Precision", "Recall", "Test cost",
                       "Cost at threshold 0.5", "Cost with no alerts", "Cost if everything is an alert"], rows) + (
            f"\n\nModel: {NAMES[winner]}, time-safe track. Costs are in units of one false alarm. Thresholds come "
            "from validation steps 30 to 34, scored by models fitted on steps 1 to 29. They are then used on "
            "models refitted on steps 1 to 34, so a chosen threshold can cost more than 0.5 on the test period. "
            "Source: `results/selection.json` and `results/summary.json`.") + note

    def response_time(self) -> str:
        if self.latency is None:
            return NOT_RUN
        d = self.latency
        demo = "" if d["data_source"] == "real" else (
            " **This was a demo model trained on made-up data, so it shows only that the measurement works.**")
        return (f"Median {d['sequential']['median_ms']:.1f} ms, 95th percentile "
                f"{d['sequential']['p95_ms']:.1f} ms. Model: {d['model']['name']}.{demo} "
                "Source: `results/latency.json`, which also holds the machine and request details.")

    def resume_lines(self) -> str:
        paper = next(p for p in self._published() if p["model"] == "random_forest" and p["features"] == "AF")
        ours = self.rows["random_forest_AF"]["f1"]["mean"]
        # The line speaks only of the Random Forest, because other rows may not match.
        verb = "Matched" if abs(ours - paper["f1"]) <= CLOSE else "Re-ran"
        full, clean = (self.rows[f"{t}_random_forest"]["auprc"]["mean"] for t in ("paper", "safe"))
        flagged = len(C.FUTURE_COLUMNS)
        lines = [f"{verb} 2019 Bitcoin fraud paper's Random Forest: F1 {ours:.2f} vs {paper['f1']:.2f} "
                 "[results/summary.json]",
                 f"Removed {flagged} future-leaking inputs: honest precision-recall area {clean:.2f}, not {full:.2f} "
                 "[results/summary.json]"]
        if self.latency and self.latency["data_source"] == "real":
            t = self.latency["sequential"]
            lines.append(f"Served fraud scores by API: {t['median_ms']:.0f} ms median, "
                         f"{t['p95_ms']:.0f} ms 95th percentile [results/latency.json]")
        for line in lines:
            if len(line) >= RESUME_LIMIT:
                raise ValueError(f"resume line too long ({len(line)}): {line}")
        if len(lines) < 3:
            lines.append("*Third line: needs a response time measured on the real model.*")
        return ("\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))
                + "\n\n\"Area\" is the area under the precision-recall curve, for Random Forest.")

    # ---------- output ----------

    BLOCKS = ("headline", "key_numbers", "results_table", "reproduction", "ablations", "periods", "threshold",
              "response_time", "resume_lines")

    def figure(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ink, muted = "#191919", "#666666"
        kinds = {"forest": "#257de0", "graph": "#f47230", "other": "#00b894"}
        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, height_ratios=(3, 3, 1.6),
                                 constrained_layout=True)
        for ax, (track, title) in zip(axes, TRACK_NAMES.items()):
            chosen = self.data["selection"]["tracks"][track]
            for name in dict.fromkeys(["random_forest", chosen["best_graph_network"], chosen["winner"]]):
                points = self.rows[f"{track}_{name}"]["per_step"]
                kind = "forest" if name == "random_forest" else "graph" if name in GRAPH_ARCHS else "other"
                steps = [p["time_step"] for p in points]
                mean = [float("nan") if p["f1"]["mean"] is None else p["f1"]["mean"] for p in points]
                spread = [p["f1"]["std"] or 0 for p in points]
                ax.plot(steps, mean, color=kinds[kind], lw=2, marker="o", ms=5, label=NAMES[name])
                ax.fill_between(steps, [m - s for m, s in zip(mean, spread)],
                                [m + s for m, s in zip(mean, spread)], color=kinds[kind], alpha=0.15, lw=0)
            ax.set(ylim=(0, 1), ylabel="F1, illicit class")
            ax.set_title(title, loc="left", color=ink, fontsize=11)
            ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 0.92), labelcolor=ink)
        bars = axes[2].bar(steps, [p["n_illicit"] for p in points], color="#9c9c9c", width=0.7)
        axes[2].bar_label(bars, fontsize=8, color=muted, padding=2)
        axes[2].set(ylabel="Illicit cases", xlabel="Time step", xticks=steps)
        axes[2].margins(y=0.2)
        for ax in axes:
            ax.axvline(SHUTDOWN_STEP - 0.5, color=muted, lw=1, ls=(0, (4, 3)))
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#d0d0d0")
            ax.tick_params(colors=muted, labelsize=9)
            ax.yaxis.label.set_color(muted)
            ax.xaxis.label.set_color(muted)
        axes[0].annotate("dark market closes (paper)", (SHUTDOWN_STEP - 0.4, 0.95), fontsize=9, color=muted)
        folder = self.root / "results" / "figures"
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / "f1_by_time_step.png", dpi=150)
        plt.close(fig)

    def render(self, block: str) -> str:
        if block not in self.BLOCKS:
            raise KeyError(block)
        if block == "response_time":
            return self.response_time()
        return getattr(self, block)() if self.ready else NOT_RUN

    def fill(self, path: Path) -> None:
        text = path.read_text()

        def replace(match):
            depth = len(path.relative_to(self.root).parts) - 1
            body = self.render(match[1]).replace("%FIGURE%", "../" * depth + "results/figures/f1_by_time_step.png")
            return f"<!-- result:{match[1]} -->\n{body}\n<!-- end:{match[1]} -->"

        path.write_text(re.sub(r"<!-- result:(\w+) -->.*?<!-- end:\1 -->", replace, text, flags=re.S))

    def write(self) -> bool:
        if self.ready:
            self.figure()
        for path in (self.root / "README.md", *sorted((self.root / "docs").glob("*.md"))):
            if path.exists():
                self.fill(path)
        return self.ready
