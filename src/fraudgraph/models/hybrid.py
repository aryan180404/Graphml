"""A graph network combined with a second model, usually a Random Forest.

mode "embedding"  the paper's method. The graph network is trained first, then each
                  transaction's embedding is added to its features for the second model.
                  Weakness: the embeddings of the training transactions were shaped by those
                  same labels, so they look more reliable in training than on new data.

mode "crossfit"   our alternative. The training period is cut into blocks of time steps. Each
                  block is scored by a network that never saw that block's labels, and the
                  score becomes one extra column. The second model therefore learns how far to
                  trust the network on transactions it has not seen.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import config as C
from ..data import GraphData
from .base import check_training_mask
from .baselines import LogisticRegressionModel, MLPModel, RandomForestModel
from .graph_nets import GraphNetModel

HEADS = {"random_forest": RandomForestModel, "logistic_regression": LogisticRegressionModel,
         "mlp": MLPModel}


class HybridModel:
    kind = "hybrid"

    def __init__(self, graph_params: dict, head_params: dict, head: str = "random_forest",
                 mode: str = "embedding", blocks: int = 4):
        if mode not in ("embedding", "crossfit"):
            raise ValueError(f"unknown mode {mode!r}")
        self.graph_params, self.head_params = dict(graph_params), dict(head_params)
        self.graph_model = GraphNetModel(**graph_params)
        self.head_model = HEADS[head](**head_params)
        self.params = {
            "feature_set": head_params["feature_set"], "seed": head_params["seed"], "head": head,
            "mode": mode, "blocks": blocks, "graph": self.graph_params, "head_params": self.head_params,
            "use_edges": self.graph_model.params["use_edges"],
            "edge_direction": self.graph_model.params["edge_direction"],
        }

    def _extra(self, graph: GraphData) -> np.ndarray:
        if self.params["mode"] == "embedding":
            return self.graph_model.embed(graph)
        return self.graph_model.predict_scores(graph)[:, None]

    def _crossfit_scores(self, graph: GraphData, mask: np.ndarray) -> np.ndarray:
        scores = np.zeros(graph.n_nodes, dtype=np.float32)
        for block in np.array_split(np.unique(graph.time_step), self.params["blocks"]):
            held_out = np.isin(graph.time_step, block)
            network = GraphNetModel(**self.graph_params).fit(graph, mask & ~held_out)
            scores[held_out] = network.predict_scores(graph)[held_out]
        return scores[:, None]

    def fit(self, graph: GraphData, mask: np.ndarray, fitted_graph_model: GraphNetModel | None = None):
        """fitted_graph_model saves time when the same network was already fitted on this graph."""
        mask = check_training_mask(graph, mask)
        if fitted_graph_model is not None:
            if fitted_graph_model.params != self.graph_model.params:
                raise ValueError("the fitted network has different settings")
            self.graph_model = fitted_graph_model
        else:
            self.graph_model.fit(graph, mask)
        extra = (self._extra(graph) if self.params["mode"] == "embedding"
                 else self._crossfit_scores(graph, mask))
        self.head_model.fit(graph, mask, extra=extra)
        return self

    def predict_scores(self, graph: GraphData) -> np.ndarray:
        return self.head_model.predict_scores(graph, extra=self._extra(graph))

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        self.graph_model.save(folder / "graph")
        self.head_model.save(folder / "head")
        (folder / "hybrid.json").write_text(json.dumps(self.params, indent=2))

    @classmethod
    def load(cls, folder: str | Path) -> "HybridModel":
        folder = Path(folder)
        p = json.loads((folder / "hybrid.json").read_text())
        model = cls(p["graph"], p["head_params"], head=p["head"], mode=p["mode"], blocks=p["blocks"])
        model.graph_model = GraphNetModel.load(folder / "graph")
        model.head_model = HEADS[p["head"]].load(folder / "head")
        return model


def hybrid_is_time_safe(params: dict) -> bool:
    return (C.is_time_safe(params["feature_set"])
            and C.is_time_safe(params["graph"]["feature_set"], params["use_edges"], params["edge_direction"]))
