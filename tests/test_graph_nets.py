"""Behaviour of the graph networks on a made-up graph. No test looks at how good a score is."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from fraudgraph.models.graph_nets import ARCHITECTURES, GraphNetModel

every_arch = pytest.mark.parametrize("arch", ARCHITECTURES)
QUICK = dict(hidden=16, epochs=5, lr=0.01)


@pytest.fixture(scope="module")
def past(graph):
    return graph.slice_steps(1, 6)


@pytest.fixture(scope="module")
def later(graph):
    return graph.slice_steps(40, 40)


def fitted(past, **settings):
    return GraphNetModel(**{**QUICK, **settings}).fit(past, past.labelled())


def reachable(edge_index, start):
    """Every node that can be reached from start by following links."""
    found, frontier = set(), {start}
    while frontier:
        frontier = {int(b) for a, b in edge_index.T if a in frontier} - found
        found |= frontier
    return found


def keep_nodes(graph, keep):
    """The graph without the other nodes and their links."""
    keep = np.asarray(sorted(keep))
    position = np.full(graph.n_nodes, -1)
    position[keep] = np.arange(len(keep))
    links = position[graph.edge_index]
    return replace(graph, x=graph.x[keep], y=graph.y[keep], time_step=graph.time_step[keep],
                   tx_id=graph.tx_id[keep], edge_index=links[:, (links >= 0).all(axis=0)]), position


@pytest.fixture(scope="module")
def middle_node(later):
    """A transaction with a payer and a payee, whose payer also paid someone else."""
    src, dst = later.edge_index
    for node in range(later.n_nodes):
        payers = src[dst == node]
        if (src == node).any() and any((src == p).sum() > 1 for p in payers):
            return node
    raise AssertionError("the made-up graph has no suitable transaction")


def scores_when_the_future_changes(model, later, node):
    """Score of one node: as is, with later nodes changed, with later nodes removed, and alone
    with its ancestors. The last case also removes the other payees of its payers, so it catches
    a leak through the number of payments that a payer made."""
    descendants = reachable(later.edge_index, node)
    ancestors = reachable(later.edge_index[::-1], node)
    assert descendants and ancestors and not descendants & ancestors
    x = later.x.copy()
    x[sorted(descendants)] += 5.0
    without_later, a = keep_nodes(later, set(range(later.n_nodes)) - descendants)
    only_past, b = keep_nodes(later, ancestors | {node})
    return (model.predict_scores(later)[node],
            model.predict_scores(replace(later, x=x))[node],
            model.predict_scores(without_later)[a[node]],
            model.predict_scores(only_past)[b[node]])


@every_arch
def test_forward_scores_ignore_later_transactions(arch, past, later, middle_node):
    model = fitted(past, arch=arch, edge_direction="forward")
    base, *others = scores_when_the_future_changes(model, later, middle_node)
    np.testing.assert_allclose(others, base, rtol=0, atol=1e-6)


@every_arch
def test_both_directions_let_later_transactions_in(arch, past, later, middle_node):
    model = fitted(past, arch=arch, edge_direction="both")
    base, *others = scores_when_the_future_changes(model, later, middle_node)
    assert (np.abs(np.array(others) - base) > 1e-4).all()


@every_arch
def test_forward_scores_do_use_earlier_transactions(arch, past, later, middle_node):
    model = fitted(past, arch=arch)
    x = later.x.copy()
    x[later.edge_index[0][later.edge_index[1] == middle_node]] += 5.0
    changed = model.predict_scores(replace(later, x=x))[middle_node]
    assert abs(changed - model.predict_scores(later)[middle_node]) > 1e-4


@every_arch
def test_without_links_each_node_stands_alone(arch, past, later):
    model = fitted(past, arch=arch, use_edges=False)
    together = model.predict_scores(later)
    np.testing.assert_array_equal(together, model.predict_scores(later.without_edges()))
    alone, _ = keep_nodes(later, {7})
    np.testing.assert_allclose(model.predict_scores(alone)[0], together[7], rtol=0, atol=1e-6)
    with_links = fitted(past, arch=arch)
    shapes = [{k: v.shape for k, v in m.net.state_dict().items()} for m in (model, with_links)]
    assert shapes[0] == shapes[1]


@every_arch
def test_labels_outside_the_mask_are_never_read(arch, past, later):
    mask = past.labelled()
    mask[np.flatnonzero(mask)[-10:]] = False  # some labelled nodes are held out too
    corrupted = past.y.copy()
    corrupted[~mask] = 99
    a = GraphNetModel(arch=arch, **QUICK).fit(past, mask).predict_scores(later)
    b = GraphNetModel(arch=arch, **QUICK).fit(replace(past, y=corrupted), mask).predict_scores(later)
    np.testing.assert_array_equal(a, b)


def test_unlabelled_nodes_pass_messages(past):
    mask = past.labelled()
    x = past.x.copy()
    x[~mask] += 5.0
    # Scaling is off, so a changed feature can reach the weights only through a message.
    a = fitted(past, scale_inputs=False)
    b = fitted(replace(past, x=x), scale_inputs=False)
    assert not torch.equal(a.net.first.lin.weight, b.net.first.lin.weight)


@every_arch
def test_same_seed_same_scores(arch, past, later):
    settings = dict(arch=arch, dropout=0.3)
    first = fitted(past, seed=1, **settings).predict_scores(later)
    torch.rand(3)  # outside random numbers must not matter
    state = torch.get_rng_state()
    np.testing.assert_array_equal(first, fitted(past, seed=1, **settings).predict_scores(later))
    assert torch.equal(state, torch.get_rng_state())
    assert not np.array_equal(first, fitted(past, seed=2, **settings).predict_scores(later))


@every_arch
def test_recording_a_curve_does_not_change_training(arch, past, later):
    settings = dict(arch=arch, dropout=0.3)
    plain = fitted(past, **settings)
    watched = GraphNetModel(**{**QUICK, **settings})
    curve = watched.fit_with_curve(past, past.labelled(), later, later.labelled(), every=2)
    assert [point["epoch"] for point in curve] == [2, 4, 5]
    assert all(set(point) == {"epoch", "auprc", "f1"} for point in curve)
    np.testing.assert_array_equal(plain.predict_scores(later), watched.predict_scores(later))


@every_arch
def test_save_and_load_give_identical_scores(arch, past, later, tmp_path):
    model = fitted(past, arch=arch, feature_set="SAFE")
    model.save(tmp_path / "model")
    loaded = GraphNetModel.load(tmp_path / "model")
    assert loaded.params == model.params
    np.testing.assert_array_equal(loaded.predict_scores(later), model.predict_scores(later))
    np.testing.assert_array_equal(loaded.embed(later), model.embed(later))
    # Read with no device mapping: the file itself must not refer to a graphics card.
    weights = torch.load(tmp_path / "model" / "weights.pt", weights_only=True)
    assert all(value.device.type == "cpu" for value in weights.values())


@every_arch
def test_scores_and_embeddings_have_the_promised_form(arch, past, later):
    model = fitted(past, arch=arch)
    score, embedding = model.predict_scores(later), model.embed(later)
    assert score.shape == (later.n_nodes,) and ((score >= 0) & (score <= 1)).all()
    assert embedding.shape == (later.n_nodes, QUICK["hidden"])
    assert embedding.dtype == np.float32 and (embedding >= 0).all()


def test_scaler_comes_from_the_fit_graph_only(past, later):
    model = fitted(past)
    np.testing.assert_allclose(model.net.mean.cpu(), past.x.mean(axis=0), atol=1e-4)
    before = model.net.mean.clone()
    model.predict_scores(replace(later, x=later.x + 100))
    assert torch.equal(before, model.net.mean)
    assert not fitted(past, scale_inputs=False).net.mean.any()


def test_a_constant_column_does_not_break_scaling(past, later):
    x = past.x.copy()
    x[:, 3] = 2.0
    assert np.isfinite(fitted(replace(past, x=x)).predict_scores(later)).all()


def test_skip_version_adds_a_linear_map_of_the_inputs(past, later):
    model = fitted(past, arch="skip_gcn")
    x, edge_index = model._inputs(later)
    with torch.no_grad():
        plain = model.net.second(model.net.embed(x, edge_index), edge_index)
        torch.testing.assert_close(model.net(x, edge_index), plain + x @ model.net.skip.weight.T)


def test_illicit_weight_reaches_the_loss(past, later):
    low, high = (fitted(past, illicit_weight=w).predict_scores(later).mean() for w in (0.05, 0.95))
    assert high > low


def test_a_repeated_link_counts_once(past, later):
    model = fitted(past)
    doubled = replace(later, edge_index=np.concatenate([later.edge_index, later.edge_index], axis=1))
    np.testing.assert_array_equal(model.predict_scores(doubled), model.predict_scores(later))


def test_defaults_are_the_papers_settings():
    p = GraphNetModel().params
    assert (p["arch"], p["hidden"], p["epochs"], p["lr"], p["illicit_weight"]) == ("gcn", 100, 1000, 0.001, 0.7)
    assert p["dropout"] == p["weight_decay"] == 0 and p["use_edges"]


@pytest.mark.parametrize("wrong", [dict(arch="transformer"), dict(edge_direction="backward"),
                                   dict(feature_set="ALL"), dict(arch="gat", hidden=10, heads=4),
                                   dict(epochs=0)])
def test_wrong_settings_are_refused(wrong):
    with pytest.raises(ValueError):
        GraphNetModel(**wrong)


def test_scoring_before_fitting_is_refused(later):
    with pytest.raises(RuntimeError):
        GraphNetModel().predict_scores(later)
