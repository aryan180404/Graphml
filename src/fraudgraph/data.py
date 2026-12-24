"""Loading, preparing and splitting the Elliptic data set.

The join, label cleaning and integrity checks run in DuckDB (sql/prepare.sql).
The result is a GraphData object, which every model accepts.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from importlib.resources import files
from pathlib import Path

import duckdb
import numpy as np

from . import config as C

RAW_FILES = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")
SYNTHETIC_MARKER = "THIS_IS_SYNTHETIC_DATA"

# Published size of the real data set. Used to confirm that a run really used it.
REAL_COUNTS = {"n_nodes": 203_769, "n_edges": 234_355, "n_illicit": 4_545, "n_licit": 42_019,
               "first_step": 1, "last_step": 49}


@dataclass(frozen=True)
class GraphData:
    """A payment graph. Nodes are transactions and links are flows of money.

    x          float32 [nodes, 165], raw features without the time step
    y          int64 [nodes], 1 illicit, 0 licit, -1 unknown
    time_step  int64 [nodes], 1 to 49
    edge_index int64 [2, links], row 0 pays into row 1
    source     "real" or "synthetic"
    """

    x: np.ndarray
    y: np.ndarray
    time_step: np.ndarray
    edge_index: np.ndarray
    tx_id: np.ndarray
    source: str
    info: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.y)

    def features(self, feature_set: str) -> np.ndarray:
        if feature_set not in C.FEATURE_SETS:
            raise ValueError(f"unknown feature set {feature_set!r}")
        return self.x[:, list(C.FEATURE_SETS[feature_set])]

    def labelled(self, steps: tuple[int, int] | None = None) -> np.ndarray:
        """Boolean mask of labelled nodes, optionally limited to an inclusive range of steps."""
        mask = self.y != C.UNKNOWN
        if steps is not None:
            mask &= (self.time_step >= steps[0]) & (self.time_step <= steps[1])
        return mask

    def slice_steps(self, first: int, last: int) -> "GraphData":
        """The part of the graph between two time steps, inclusive.

        Training code only ever receives a slice that ends at the last training step, so later
        transactions cannot reach a model by any route, whether features, links or scaling.
        """
        keep = (self.time_step >= first) & (self.time_step <= last)
        position = np.full(self.n_nodes, -1, dtype=np.int64)
        position[keep] = np.arange(keep.sum())
        src, dst = self.edge_index
        edge_keep = keep[src] & keep[dst]
        return replace(self, x=self.x[keep], y=self.y[keep], time_step=self.time_step[keep],
                       tx_id=self.tx_id[keep],
                       edge_index=np.stack([position[src[edge_keep]], position[dst[edge_keep]]]))

    def without_edges(self) -> "GraphData":
        """Same transactions, no links. Used for the ablation."""
        return replace(self, edge_index=np.zeros((2, 0), dtype=np.int64))


def download_elliptic(root: str | Path) -> Path:
    """Fetch the raw files and return the folder that holds them.

    PyTorch Geometric's mirror comes first and Kaggle second. Neither needs a key in this code.
    """
    raw = Path(root) / "raw"
    if all((raw / f).exists() for f in RAW_FILES):
        return raw
    try:
        from torch_geometric.datasets import EllipticBitcoinDataset

        EllipticBitcoinDataset(str(root))
        return raw
    except Exception as first_error:  # noqa: BLE001 - report both routes if both fail
        print(f"PyTorch Geometric download failed ({first_error!r}). Trying Kaggle.")
        try:
            import shutil

            import kagglehub

            found = Path(kagglehub.dataset_download("ellipticco/elliptic-data-set"))
            raw.mkdir(parents=True, exist_ok=True)
            for name in RAW_FILES:
                shutil.copy(next(found.rglob(name)), raw / name)
            return raw
        except Exception as second_error:
            raise RuntimeError("Both download routes failed. Download the files from "
                               "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set "
                               f"and place them in {raw}.") from second_error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_graph(raw_dir: str | Path) -> GraphData:
    """Run the SQL preparation step and return the graph, or stop if a check fails."""
    raw_dir = Path(raw_dir)
    paths = {name: raw_dir / name for name in RAW_FILES}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing raw files: {missing}")
    marked_synthetic = (raw_dir / SYNTHETIC_MARKER).exists()

    con = duckdb.connect()
    with open(paths[RAW_FILES[0]]) as handle:
        n_columns = handle.readline().count(",") + 1
    if n_columns != C.N_FEATURES + 2:
        raise ValueError(f"expected {C.N_FEATURES + 2} columns, found {n_columns}")
    feature_cols = C.feature_names("AF")
    columns = {"tx_id": "BIGINT", "time_step": "INTEGER", **{c: "DOUBLE" for c in feature_cols}}

    sql = files("fraudgraph").joinpath("sql/prepare.sql").read_text()
    con.execute(sql.format(features_csv=paths[RAW_FILES[0]], classes_csv=paths[RAW_FILES[1]],
                           edges_csv=paths[RAW_FILES[2]], columns=columns))

    checks = con.execute("SELECT * FROM checks").df().iloc[0].astype(int).to_dict()
    if checks["n_nodes"] != checks["n_distinct_tx"]:
        raise ValueError("duplicate transaction ids")
    if checks["n_edges"] != checks["n_raw_edges"]:
        raise ValueError("some links refer to transactions that are not in the features file")
    if checks["n_edges_across_time"] != 0:
        raise ValueError("found links across time steps, which would let later data reach training")

    matches_real = all(checks[k] == v for k, v in REAL_COUNTS.items())
    if not marked_synthetic and not matches_real:
        raise ValueError(f"these files are not the published Elliptic data set: {checks}")
    source = "synthetic" if marked_synthetic else "real"

    nodes = con.execute("SELECT * FROM nodes ORDER BY node_idx").df()
    edges = con.execute("SELECT src, dst FROM edges ORDER BY src, dst").df()
    x = np.empty((len(nodes), C.N_FEATURES), dtype=np.float32)
    # Read features in blocks to keep memory low on a small machine.
    for start in range(0, C.N_FEATURES, 33):
        block = feature_cols[start:start + 33]
        select = ", ".join(f"CAST(f.{c} AS FLOAT) AS {c}" for c in block)
        got = con.execute(f"SELECT {select} FROM raw_features f JOIN nodes n USING (tx_id) "
                          "ORDER BY n.node_idx").fetchnumpy()
        for offset, column in enumerate(block):
            x[:, start + offset] = got[column]
    if not np.isfinite(x).all():
        raise ValueError("features contain missing or infinite values")

    info = {"checks": checks,
            "matches_published_counts": matches_real,
            "step_profile": con.execute("SELECT * FROM step_profile").df().to_dict("records"),
            "sha256": {name: _sha256(path) for name, path in paths.items()}}
    con.close()
    return GraphData(x=x, y=nodes["label"].to_numpy(np.int64),
                     time_step=nodes["time_step"].to_numpy(np.int64),
                     edge_index=edges.to_numpy(np.int64).T.copy(),
                     tx_id=nodes["tx_id"].to_numpy(np.int64), source=source, info=info)


def verify_against_pyg(graph: GraphData, root: str | Path) -> dict:
    """Check that the SQL route gives the same graph as PyTorch Geometric's own loader."""
    import pandas as pd
    from torch_geometric.datasets import EllipticBitcoinDataset

    reference = EllipticBitcoinDataset(str(root))[0]
    ref_ids = pd.read_csv(Path(root) / "raw" / RAW_FILES[0], header=None, usecols=[0])[0].to_numpy(np.int64)
    order = np.argsort(ref_ids)
    ours_in_ref = order[np.searchsorted(ref_ids[order], graph.tx_id)]
    ref_y = np.where(reference.y.numpy() == 2, C.UNKNOWN, reference.y.numpy())[ours_in_ref]
    ref_edges = {(int(a), int(b)) for a, b in ref_ids[reference.edge_index.numpy()].T}
    our_edges = {(int(a), int(b)) for a, b in graph.tx_id[graph.edge_index].T}
    labelled_train = graph.labelled(C.TRAIN_STEPS)
    labelled_test = graph.labelled(C.TEST_STEPS)
    outcome = {
        "features_equal": bool(np.allclose(reference.x.numpy()[ours_in_ref], graph.x, atol=1e-5)),
        "labels_equal": bool((ref_y == graph.y).all()),
        "links_equal": ref_edges == our_edges,
        "train_split_equal": bool((reference.train_mask.numpy()[ours_in_ref] == labelled_train).all()),
        "test_split_equal": bool((reference.test_mask.numpy()[ours_in_ref] == labelled_test).all()),
    }
    if not all(outcome.values()):
        raise AssertionError(f"SQL preparation disagrees with PyTorch Geometric: {json.dumps(outcome)}")
    return outcome
