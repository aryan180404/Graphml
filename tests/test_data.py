import numpy as np
import pandas as pd
import pytest

from fraudgraph import config as C
from fraudgraph.data import RAW_FILES, SYNTHETIC_MARKER, load_graph, verify_against_pyg
from fraudgraph.synthetic import write_synthetic


def test_sql_matches_the_raw_files(graph, raw_dir):
    raw = pd.read_csv(raw_dir / RAW_FILES[0], header=None).set_index(0).loc[graph.tx_id]
    np.testing.assert_array_equal(raw[1].to_numpy(), graph.time_step)
    np.testing.assert_allclose(raw.iloc[:, 1:].to_numpy(), graph.x, atol=1e-5)
    classes = pd.read_csv(raw_dir / RAW_FILES[1]).set_index("txId")["class"].loc[graph.tx_id]
    np.testing.assert_array_equal(classes.map({"1": 1, "2": 0, "unknown": -1}).to_numpy(), graph.y)


def test_sql_matches_pytorch_geometric(graph, raw_dir):
    assert all(verify_against_pyg(graph, raw_dir.parent).values())


def test_periods_do_not_overlap_and_follow_time():
    assert C.TRAIN_STEPS == (1, 34) and C.TEST_STEPS == (35, 49)
    assert C.FIT_STEPS[0] == C.TRAIN_STEPS[0] and C.VALIDATION_STEPS[1] == C.TRAIN_STEPS[1]
    assert C.FIT_STEPS[1] + 1 == C.VALIDATION_STEPS[0]
    assert C.TRAIN_STEPS[1] + 1 == C.TEST_STEPS[0]


def test_slice_holds_no_later_data(graph):
    past = graph.slice_steps(*C.TRAIN_STEPS)
    assert past.time_step.max() == C.TRAIN_STEPS[1]
    assert past.edge_index.max() < past.n_nodes
    ids = {(a, b) for a, b in past.tx_id[past.edge_index].T}
    in_time = graph.time_step[graph.edge_index[0]] <= C.TRAIN_STEPS[1]
    assert ids == {(a, b) for a, b in graph.tx_id[graph.edge_index[:, in_time]].T}


def test_synthetic_data_is_labelled_as_such(graph):
    assert graph.source == "synthetic"


def test_late_decimals_are_not_rounded(tmp_path):
    """A column that starts with thousands of whole numbers must still be read as decimals."""
    raw = write_synthetic(tmp_path, nodes_per_step=600)
    frame = pd.read_csv(raw / RAW_FILES[0], header=None)
    frame[10] = 0
    frame[10] = frame[10].astype(object)
    frame.loc[len(frame) - 1, 10] = -1.278
    frame.to_csv(raw / RAW_FILES[0], header=False, index=False)
    assert load_graph(raw).x[:, 8].min() == pytest.approx(-1.278)


def test_unmarked_files_of_the_wrong_size_are_refused(tmp_path):
    raw = write_synthetic(tmp_path, nodes_per_step=5)
    (raw / SYNTHETIC_MARKER).unlink()
    with pytest.raises(ValueError, match="not the published Elliptic"):
        load_graph(raw)


def test_links_across_time_are_refused(tmp_path):
    raw = write_synthetic(tmp_path, nodes_per_step=5)
    ids = pd.read_csv(raw / RAW_FILES[0], header=None)[0]
    edges = pd.read_csv(raw / RAW_FILES[2])
    edges.loc[len(edges)] = [ids.iloc[0], ids.iloc[-1]]
    edges.to_csv(raw / RAW_FILES[2], index=False)
    with pytest.raises(ValueError, match="across time"):
        load_graph(raw)
