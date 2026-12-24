"""The interface that every model follows."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from ..data import GraphData


class FraudModel(Protocol):
    """
    fit(graph, mask)       learn from graph.y[mask] only. The mask holds labelled nodes. Other
                           nodes may pass messages, but their labels must never be read.
    predict_scores(graph)  float array in [0, 1], one per node in graph, higher is more illicit.
                           Must work on a graph the model has never seen.
    save(folder) / load(folder)  round trip with identical scores.
    params                 plain dictionary of every setting, saved with the results.
    """

    kind: str
    params: dict

    def fit(self, graph: GraphData, mask: np.ndarray) -> "FraudModel": ...
    def predict_scores(self, graph: GraphData) -> np.ndarray: ...
    def save(self, folder: str | Path) -> None: ...
    @classmethod
    def load(cls, folder: str | Path) -> "FraudModel": ...


def check_training_mask(graph: GraphData, mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != graph.y.shape:
        raise ValueError("mask and graph differ in size")
    if not np.isin(graph.y[mask], (0, 1)).all():
        raise ValueError("training mask includes unlabelled nodes")
    if len(np.unique(graph.y[mask])) != 2:
        raise ValueError("training needs both illicit and licit nodes")
    return mask
