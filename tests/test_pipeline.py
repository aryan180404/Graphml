"""Runs the whole pipeline on a made-up graph. Nothing here checks that a score is good."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from fraudgraph import config as C
from fraudgraph.bundle import ScoringBundle
from fraudgraph.experiments import FULL, QUICK, tuning_grid
from fraudgraph.models.hybrid import HybridModel
from fraudgraph.pipeline import Pipeline
from fraudgraph.report import NOT_RUN, Report
from fraudgraph.results import SyntheticResultError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def finished(graph, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    pipeline = Pipeline(graph, out, QUICK)
    pipeline.run()
    return pipeline, out


def test_tuning_and_selection_never_read_the_test_period(graph, tmp_path):
    """Scramble everything after step 34. The choices must not change."""
    damaged = graph.x.copy(), graph.y.copy()
    later = graph.time_step > C.TRAIN_STEPS[1]
    damaged[0][later] = 1e6
    damaged[1][later] = 1 - np.clip(damaged[1][later], 0, 1)
    from dataclasses import replace

    choices = []
    for name, g in (("a", graph), ("b", replace(graph, x=damaged[0], y=damaged[1]))):
        p = Pipeline(g, tmp_path / name, QUICK)
        p.tune()
        p.select()
        tuning, selection = p.store.read("tuning"), p.store.read("selection")
        choices.append((tuning["chosen"], selection["tracks"]))
    assert choices[0] == choices[1]


def test_final_needs_a_selection_first(graph, tmp_path):
    with pytest.raises(RuntimeError, match="validation"):
        Pipeline(graph, tmp_path, QUICK).final()


def test_every_real_run_uses_five_seeds():
    assert FULL.seeds == C.SEEDS and len(FULL.seeds) == 5


def test_time_safe_grid_never_sends_messages_back_in_time():
    for arch in ("gcn", "skip_gcn", "sage", "gat"):
        assert {s["edge_direction"] for s in tuning_grid(arch, "safe", FULL)} == {"forward"}


def test_exported_bundle_is_the_time_safe_winner(finished, graph):
    pipeline, out = finished
    bundle = ScoringBundle.load(out / "artifacts_synthetic" / "bundle")
    assert bundle.data_source == "synthetic"
    assert bundle.feature_set in C.TIME_SAFE_FEATURE_SETS
    winner = pipeline.store.read("selection")["tracks"]["safe"]["winner"]
    test = pipeline.test
    saved = np.load(pipeline.store.dir / "predictions" / f"tuned__safe_{winner}_seed0.npy")
    again = bundle.score(test.features(bundle.feature_set), test.edge_index)[test.labelled()]
    np.testing.assert_allclose(again, saved, atol=1e-5)


def test_crossfit_scores_come_from_networks_that_did_not_see_the_labels(graph):
    """Flip the labels in the first block of time steps. That block's own scores must not move."""
    from dataclasses import replace

    train = graph.slice_steps(*C.TRAIN_STEPS)
    settings = {"feature_set": "SAFE", "seed": 0}
    model = HybridModel({**settings, "epochs": 3}, {**settings, "n_estimators": 3}, mode="crossfit")
    first_block = train.time_step <= np.array_split(np.unique(train.time_step), 4)[0][-1]
    flipped = train.y.copy()
    known = first_block & (flipped >= 0)
    flipped[known] = 1 - flipped[known]
    mask = train.labelled()
    a = model._crossfit_scores(train, mask)
    b = model._crossfit_scores(replace(train, y=flipped), mask)
    np.testing.assert_array_equal(a[first_block], b[first_block])
    assert not np.array_equal(a[~first_block], b[~first_block])


def test_changed_data_or_settings_cannot_reuse_old_results(finished, graph, tmp_path):
    from dataclasses import replace

    _, out = finished
    Pipeline(graph, out, QUICK)  # nothing changed: allowed
    with pytest.raises(RuntimeError, match="data"):
        Pipeline(replace(graph, x=graph.x + 1), out, QUICK)
    with pytest.raises(RuntimeError, match="budget"):
        Pipeline(graph, out, replace(QUICK, seeds=(0,)))


def test_full_rows_of_the_ablation_are_the_tuned_models(finished):
    pipeline, _ = finished
    network = pipeline.store.read("selection")["tracks"]["safe"]["best_graph_network"]
    full = pipeline.store.read(f"runs/ablation/safe_{network}_SAFE_links_seed0")
    assert full["same_model_as"] == f"runs/tuned/safe_{network}_seed0"


def _as_real(out, folder):
    """Relabels made-up files as real, in a temporary folder, only to test wording and layout."""
    shutil.copytree(out / "results_synthetic", folder / "results")
    shutil.copytree(ROOT / "paper", folder / "paper")
    for path in (folder / "results").rglob("*.json"):
        path.write_text(json.dumps({**json.loads(path.read_text()), "data_source": "real"}))


def _with_areas(report, areas, winner, interval):
    selection = report.data["selection"]["tracks"]["safe"]
    selection["winner"], selection["best_graph_network"] = winner, "sage"
    for name, row in report.rows.items():
        if name.startswith("safe_") and row["group"] == "tuned":
            row["auprc"]["mean"] = areas.get(row["model"], 0.1)
    rival = "random_forest" if winner != "random_forest" else "sage"
    report.data["comparison"]["tracks"]["safe"] |= {"chosen": winner, "rival": rival, "interval_95": interval,
                                                   "steps_compared": 15,
                                                   "steps_led_by_chosen": 12 if interval[0] > 0 else 3}
    return report._track_headline("safe", "T")


def test_headline_fits_every_outcome(finished, tmp_path):
    _as_real(finished[1], tmp_path)
    report = Report(tmp_path)
    text = _with_areas(report, {"random_forest": 0.6, "sage": 0.5}, "random_forest", [0.05, 0.2])
    assert "Random Forest won on the test period" in text and "clear lead" in text
    assert "validation choice" not in text
    text = _with_areas(report, {"random_forest": 0.6, "sage": 0.5}, "sage", [-0.2, -0.05])
    assert "Random Forest won on the test period" in text and "clearly behind" in text
    assert "We keep the validation choice" in text
    text = _with_areas(report, {"random_forest": 0.5, "sage": 0.5}, "sage", [-0.1, 0.1])
    assert "Tied" in text and "scored the same as" in text and "no clear difference" in text and "won" not in text
    text = _with_areas(report, {"random_forest": 0.5, "forest_plus_crossfit": 0.6}, "forest_plus_crossfit", [-0.1, 0.2])
    assert "highest test score came from Random Forest + cross-fitted graph score" in text and "won" not in text


def test_resume_lines_stay_short_and_do_not_claim_a_failed_reproduction(finished, tmp_path):
    _as_real(finished[1], tmp_path)
    report = Report(tmp_path)
    report.latency = {"data_source": "real", "sequential": {"median_ms": 1234.5, "p95_ms": 2345.6}}
    report.resume_lines()  # raises if a line is too long
    report.rows["random_forest_AF"]["f1"]["mean"] = 0.11
    assert "1. Re-ran" in report.resume_lines()
    report.rows["random_forest_AF"]["f1"]["mean"] = 0.79
    assert "1. Matched" in report.resume_lines()


def test_report_refuses_made_up_results(finished, tmp_path):
    _, out = finished
    shutil.copytree(out / "results_synthetic", tmp_path / "results")
    with pytest.raises(SyntheticResultError):
        Report(tmp_path)


def test_report_renders_every_block(finished, tmp_path):
    _, out = finished
    _as_real(out, tmp_path)
    (tmp_path / "README.md").write_text("".join(
        f"<!-- result:{b} -->\nSTALE\n<!-- end:{b} -->\n" for b in Report.BLOCKS))
    assert Report(tmp_path).write()
    text = (tmp_path / "README.md").read_text()
    assert "STALE" not in text and "results/figures/f1_by_time_step.png" in text
    assert text.count(NOT_RUN) == 1  # only the response time, which has no file here
    Report(tmp_path).write()
    assert (tmp_path / "README.md").read_text() == text


def test_documents_match_the_results_folder(tmp_path):
    """The committed documents must be exactly what the report script would write."""
    for name in ("README.md", "docs", "paper", "results"):
        source = ROOT / name
        if source.is_dir():
            shutil.copytree(source, tmp_path / name, ignore=shutil.ignore_patterns("figures"))
        elif source.exists():
            shutil.copy(source, tmp_path / name)
    Report(tmp_path).write()
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        if path.exists():
            assert (tmp_path / path.relative_to(ROOT)).read_text() == path.read_text()
