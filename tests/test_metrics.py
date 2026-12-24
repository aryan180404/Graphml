import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from fraudgraph.metrics import alert_cost, cheapest_threshold, illicit_metrics, per_step_metrics
from fraudgraph.results import ResultStore, SyntheticResultError, mean_and_spread, read_real, write_whole


def test_metrics_agree_with_scikit_learn():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 500), rng.random(500)
    m = illicit_metrics(y, s)
    p, r, f, _ = precision_recall_fscore_support(y, s >= 0.5, average="binary")
    assert (m["precision"], m["recall"], m["f1"]) == pytest.approx((p, r, f))
    assert m["auprc"] == pytest.approx(average_precision_score(y, s))
    assert m["micro_f1"] == pytest.approx(np.mean((s >= 0.5) == y))


def test_undefined_metrics_are_none_not_zero():
    assert illicit_metrics([0, 0], [0.1, 0.2])["recall"] is None
    assert illicit_metrics([0, 1], [0.1, 0.2])["precision"] is None


def test_unknown_labels_are_refused():
    with pytest.raises(ValueError):
        illicit_metrics([0, 1, -1], [0.1, 0.2, 0.3])


def test_cheapest_threshold_matches_a_full_search():
    rng = np.random.default_rng(1)
    for _ in range(50):
        y = rng.integers(0, 2, 40)
        s = np.round(rng.random(40), 1)  # many ties
        t = cheapest_threshold(y, s, 7, 1)
        best = min(alert_cost(y, s, c, 7, 1) for c in [*np.unique(s), 2.0])
        assert alert_cost(y, s, t, 7, 1) == best


def test_per_step_counts_add_up():
    y, s, t = np.array([0, 1, 1, 0]), np.array([0.9, 0.9, 0.1, 0.1]), np.array([1, 1, 2, 2])
    assert sum(r["n"] for r in per_step_metrics(y, s, t)) == 4


def test_made_up_results_cannot_be_reported(tmp_path):
    path = ResultStore(tmp_path, "synthetic").write("x", {"f1": 0.9})
    assert "results_synthetic" in str(path)
    with pytest.raises(SyntheticResultError):
        read_real(path)
    good = ResultStore(tmp_path, "real").write("x", {"f1": np.float64("nan")})
    assert json.loads(good.read_text())["f1"] is None


def test_an_interrupted_write_leaves_no_half_file(tmp_path):
    store = ResultStore(tmp_path, "synthetic")
    store.write("x", {"value": 1})

    def broken(part):
        part.write_text("{half")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        write_whole(store.dir / "x.json", broken)
    assert store.read("x")["value"] == 1


def test_undefined_seeds_stay_visible():
    assert mean_and_spread([None, 1.0])["n"] == 1 and mean_and_spread([None, 1.0])["n_seeds"] == 2


def test_spread_uses_the_sample_standard_deviation():
    assert mean_and_spread([1.0, 3.0])["std"] == pytest.approx(2 ** 0.5)
    assert mean_and_spread([1.0])["std"] is None
