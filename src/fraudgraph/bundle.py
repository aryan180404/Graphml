"""What the service loads: a fitted model, its alert threshold and where it came from."""
from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np

from . import config as C
from .data import GraphData
from .results import versions

# model.kind -> "module:class"
MODEL_CLASSES = {
    "logistic_regression": "fraudgraph.models.baselines:LogisticRegressionModel",
    "random_forest": "fraudgraph.models.baselines:RandomForestModel",
    "mlp": "fraudgraph.models.baselines:MLPModel",
    "graph_net": "fraudgraph.models.graph_nets:GraphNetModel",
    "hybrid": "fraudgraph.models.hybrid:HybridModel",
}


def bundle_folder(project_root: str | Path, source: str) -> Path:
    """Models trained on made-up graphs get their own folder and never replace the real one."""
    return Path(project_root) / ("artifacts" if source == "real" else "artifacts_synthetic") / "bundle"


def load_model(kind: str, folder: str | Path):
    module, name = MODEL_CLASSES[kind].split(":")
    return getattr(import_module(module), name).load(folder)


@dataclass
class ScoringBundle:
    model: object
    threshold: float
    data_source: str  # "real" or "synthetic": the data the model was trained on
    name: str
    details: dict

    @property
    def feature_set(self) -> str:
        return self.model.params["feature_set"]

    @property
    def feature_names(self) -> list[str]:
        """Columns the caller must send, in this order."""
        return C.feature_names(self.feature_set)

    def score(self, features: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
        """Score every transaction in a small graph.

        features    [n, len(feature_names)], raw values in the order of feature_names
        edge_index  [2, links], positions; row 0 pays into row 1
        """
        features = np.asarray(features, dtype=np.float32)
        n = len(features)
        x = np.zeros((n, C.N_FEATURES), dtype=np.float32)  # columns the model never reads stay zero
        x[:, list(C.FEATURE_SETS[self.feature_set])] = features
        graph = GraphData(x=x, y=np.full(n, C.UNKNOWN), time_step=np.zeros(n, dtype=np.int64),
                          edge_index=np.asarray(edge_index, dtype=np.int64).reshape(2, -1),
                          tx_id=np.arange(n), source=self.data_source)
        return self.model.predict_scores(graph)

    def save(self, folder: str | Path) -> Path:
        folder = Path(folder)
        self.model.save(folder / "model")
        (folder / "bundle.json").write_text(json.dumps(
            {"kind": self.model.kind, "threshold": self.threshold, "data_source": self.data_source,
             "name": self.name, "details": self.details, "versions": versions()}, indent=2) + "\n")
        return folder

    @classmethod
    def load(cls, folder: str | Path) -> "ScoringBundle":
        folder = Path(folder)
        meta = json.loads((folder / "bundle.json").read_text())
        saved, here = meta["versions"]["scikit-learn"], versions()["scikit-learn"]
        if saved != here:  # saved forests are not guaranteed to work in another version
            raise RuntimeError(f"this model was saved with scikit-learn {saved}, but {here} is installed. "
                               "Install the versions in requirements-lock.txt.")
        return cls(model=load_model(meta["kind"], folder / "model"), threshold=meta["threshold"],
                   data_source=meta["data_source"], name=meta["name"], details=meta["details"])
