import pytest

from fraudgraph.data import load_graph
from fraudgraph.synthetic import write_synthetic


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    return write_synthetic(tmp_path_factory.mktemp("elliptic") / "raw", nodes_per_step=40)


@pytest.fixture(scope="session")
def graph(raw_dir):
    """A made-up graph. Tests may check that code runs, never that a score is good."""
    return load_graph(raw_dir)
