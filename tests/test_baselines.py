"""Behaviour of the baselines on a made-up graph. No test here judges a score."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from fraudgraph import config as C
from fraudgraph.bundle import load_model
from fraudgraph.models.baselines import LogisticRegressionModel, MLPModel, RandomForestModel

MODELS = {
    "logistic_regression": LogisticRegressionModel,
    "random_forest": RandomForestModel,
    "mlp": MLPModel,
}


@pytest.fixture(params=MODELS)
def model_class(request):
    return MODELS[request.param]


@pytest.fixture(scope="module")
def train(graph):
    return graph.slice_steps(*C.FIT_STEPS)


@pytest.fixture(scope="module")
def later(graph):
    return graph.slice_steps(*C.VALIDATION_STEPS)


def test_defaults_are_the_papers_settings():
    forest, network = RandomForestModel().params, MLPModel().params
    assert (forest["n_estimators"], forest["max_features"]) == (50, 50)
    assert (network["hidden"], network["lr"], network["epochs"]) == (50, 0.001, 200)
    assert LogisticRegressionModel().params["C"] == 1.0
    assert forest["class_weight"] is None and network["illicit_weight"] is None


@pytest.mark.parametrize("feature_set", C.FEATURE_SETS)
def test_scores_are_probabilities_for_an_unseen_graph(model_class, feature_set, train, later):
    scores = model_class(feature_set=feature_set).fit(train, train.labelled()).predict_scores(later)
    assert scores.shape == (later.n_nodes,)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_same_seed_gives_same_scores(model_class, train, later):
    first, second = (model_class(seed=3).fit(train, train.labelled()).predict_scores(later)
                     for _ in range(2))
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("cls", [RandomForestModel, MLPModel])
def test_seed_reaches_the_model(cls, train, later):
    first, second = (cls(seed=s).fit(train, train.labelled()).predict_scores(later) for s in (0, 1))
    assert not np.array_equal(first, second)


def test_labels_outside_the_mask_are_never_read(model_class, train, later):
    mask = train.labelled() & (train.time_step <= 20)
    corrupted = replace(train, y=np.where(mask, train.y, 999))
    clean_scores = model_class().fit(train, mask).predict_scores(later)
    np.testing.assert_array_equal(clean_scores, model_class().fit(corrupted, mask).predict_scores(later))
    hidden = replace(later, y=np.full_like(later.y, 999))
    np.testing.assert_array_equal(clean_scores, model_class().fit(train, mask).predict_scores(hidden))


def test_unlabelled_node_in_the_mask_is_refused(model_class, train):
    with pytest.raises(ValueError, match="unlabelled"):
        model_class().fit(train, np.ones(train.n_nodes, dtype=bool))


def test_each_score_depends_on_its_own_row_only(model_class, train, later):
    model = model_class().fit(train, train.labelled())
    scores = model.predict_scores(later)
    np.testing.assert_array_equal(scores, model.predict_scores(later.without_edges()))
    changed = later.x.copy()
    changed[1:] += 100.0
    # The tolerance covers rounding only.
    np.testing.assert_allclose(model.predict_scores(replace(later, x=changed))[0], scores[0], atol=1e-6)
    one_step = later.slice_steps(31, 31)
    np.testing.assert_allclose(model.predict_scores(one_step), scores[later.time_step == 31], atol=1e-6)


def test_save_and_load_give_identical_scores(model_class, train, later, tmp_path):
    model = model_class(feature_set="SAFE", seed=2).fit(train, train.labelled())
    model.save(tmp_path / "new" / "folder")
    loaded = load_model(model.kind, tmp_path / "new" / "folder")
    assert type(loaded) is model_class
    assert loaded.params == model.params
    np.testing.assert_array_equal(model.predict_scores(later), loaded.predict_scores(later))


def test_extra_columns_are_used_and_required(model_class, train, later, tmp_path):
    rng = np.random.default_rng(0)
    signal = np.where(train.y == 1, 1.0, -1.0)[:, None] + rng.normal(size=(train.n_nodes, 4))
    model = model_class().fit(train, train.labelled(), extra=signal)
    low, high = (model.predict_scores(later, extra=np.full((later.n_nodes, 4), v)) for v in (-2.0, 2.0))
    assert not np.array_equal(low, high)
    with pytest.raises(ValueError):
        model.predict_scores(later)
    with pytest.raises(ValueError, match="one row for each node"):
        model.predict_scores(later, extra=np.zeros((3, 4)))
    model.save(tmp_path)
    again = model_class.load(tmp_path).predict_scores(later, extra=np.full((later.n_nodes, 4), 2.0))
    np.testing.assert_array_equal(high, again)


@pytest.mark.parametrize("cls", [LogisticRegressionModel, MLPModel])
def test_scaler_uses_every_node_of_the_training_graph_and_nothing_else(cls, train):
    model = cls().fit(train, train.labelled())
    np.testing.assert_allclose(model.scaler.mean_, train.features("AF").astype(np.float64).mean(axis=0))


def test_scoring_before_fit_is_refused(model_class, later):
    with pytest.raises(RuntimeError):
        model_class().predict_scores(later)


def test_logistic_regression_converges(train):
    model = LogisticRegressionModel().fit(train, train.labelled())
    assert model.model.n_iter_[0] < model.params["max_iter"]


@pytest.mark.parametrize("feature_set, effective", [("AF", 50), ("SAFE_LOCAL", 21)])
def test_forest_caps_and_records_max_features(feature_set, effective, train):
    model = RandomForestModel(feature_set=feature_set).fit(train, train.labelled())
    assert model.params["max_features"] == 50
    assert model.params["max_features_effective"] == effective
    assert len(model.model.estimators_) == 50
    assert model.model.n_jobs == 1


@pytest.mark.parametrize("cls, options", [
    (LogisticRegressionModel, {"C": 0.01}),
    (LogisticRegressionModel, {"class_weight": "balanced"}),
    (RandomForestModel, {"max_depth": 2}),
    (RandomForestModel, {"min_samples_leaf": 20}),
    (RandomForestModel, {"max_features": "sqrt"}),
    (RandomForestModel, {"class_weight": "balanced"}),
    (MLPModel, {"hidden": 8}),
    (MLPModel, {"weight_decay": 0.1}),
    (MLPModel, {"dropout": 0.5}),
    (MLPModel, {"illicit_weight": 0.7}),
    (MLPModel, {"batch_size": 64}),
])
def test_each_setting_changes_the_model(cls, options, train, later):
    default = cls().fit(train, train.labelled()).predict_scores(later)
    changed = cls(**options).fit(train, train.labelled()).predict_scores(later)
    assert not np.array_equal(default, changed)


def test_perceptron_rejects_an_impossible_weight():
    with pytest.raises(ValueError):
        MLPModel(illicit_weight=1.0)


def test_curve_does_not_change_training(train, later):
    settings = {"epochs": 30, "dropout": 0.2, "batch_size": 128}
    plain = MLPModel(**settings).fit(train, train.labelled())
    watched = MLPModel(**settings)
    curve = watched.fit_with_curve(train, train.labelled(), later, later.labelled(), every=20)
    assert [set(point) for point in curve] == [{"epoch", "auprc", "f1"}] * 2
    assert [point["epoch"] for point in curve] == [20, 30]
    np.testing.assert_array_equal(plain.predict_scores(later), watched.predict_scores(later))


def test_perceptron_leaves_the_global_random_state_alone(train):
    before = torch.random.get_rng_state()
    MLPModel(epochs=2, dropout=0.5).fit(train, train.labelled())
    assert torch.equal(before, torch.random.get_rng_state())


def test_perceptron_file_holds_no_graphics_card_tensors(train, tmp_path):
    import joblib

    model = MLPModel(epochs=2).fit(train, train.labelled())
    model.save(tmp_path)
    saved = joblib.load(tmp_path / MLPModel.file_name)["model"]
    assert all(isinstance(value, np.ndarray) for value in saved.values())
    assert next(MLPModel.load(tmp_path).model.parameters()).device.type == "cpu"
