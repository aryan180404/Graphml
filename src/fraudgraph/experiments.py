"""The full list of experiments, written down before any test score of our own was seen.

Two tracks:
  paper  all features, the paper's own setting. Contains flagged columns, so it is an upper bound.
  safe   no flagged column, and messages only from earlier to later transactions.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

TRACKS = {"paper": "AF", "safe": "SAFE"}
LOCAL_ONLY = {"paper": "LF", "safe": "SAFE_LOCAL"}
GRAPH_ARCHS = ("gcn", "skip_gcn", "sage", "gat")
TABULAR = ("logistic_regression", "random_forest", "mlp")
# Each network is also tuned without links, so that the ablation compares two tuned models.
NO_LINKS = tuple(f"{arch}_nolinks" for arch in GRAPH_ARCHS)
HYBRIDS = ("forest_plus_embedding", "forest_plus_crossfit")

# The paper does not say whether links were used in both directions. Its symmetric normalisation
# suggests that they were, so "both" was fixed as the main reading. "forward" is also reported.
PAPER_DIRECTION = "both"


@dataclass(frozen=True)
class Budget:
    """How much work to do. The quick budget only checks that the code runs."""

    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    paper_graph_epochs: int = 1000
    paper_mlp_epochs: int = 200
    tune_graph_epochs: int = 1000
    tune_mlp_epochs: int = 1000
    curve_every: int = 25
    forest_trees: int = 100
    paper_forest_trees: int = 50
    bootstrap_samples: int = 2000
    quick: bool = False


FULL = Budget()
QUICK = Budget(seeds=(0, 1), paper_graph_epochs=4, paper_mlp_epochs=4, tune_graph_epochs=4,
               tune_mlp_epochs=4, curve_every=2, forest_trees=8, paper_forest_trees=5,
               bootstrap_samples=50, quick=True)


def _grid(**axes) -> list[dict]:
    return [dict(zip(axes, values)) for values in product(*axes.values())]


def tuning_grid(model: str, track: str, budget: Budget) -> list[dict]:
    """Settings compared on validation steps 30 to 34. Each is tried with seed 0."""
    if model == "logistic_regression":
        grid = _grid(C=[0.01, 0.1, 1.0], class_weight=[None, "balanced"])
    elif model == "random_forest":
        grid = _grid(n_estimators=[budget.forest_trees], max_features=["sqrt", 0.2],
                     min_samples_leaf=[1, 5], class_weight=[None, "balanced"])
    elif model == "mlp":
        grid = _grid(hidden=[50, 100], lr=[0.001, 0.005], dropout=[0.0, 0.5],
                     epochs=[budget.tune_mlp_epochs])
    elif model in NO_LINKS:
        grid = _grid(lr=[0.001, 0.005], dropout=[0.0, 0.5], use_edges=[False], epochs=[budget.tune_graph_epochs])
    else:
        directions = ["forward"] if track == "safe" else ["forward", "both"]
        grid = _grid(lr=[0.001, 0.005], dropout=[0.0, 0.5], edge_direction=directions, use_edges=[True],
                     epochs=[budget.tune_graph_epochs])
    return grid[:2] if budget.quick else grid
