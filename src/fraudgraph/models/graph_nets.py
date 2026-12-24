"""Graph neural networks: the paper's graph convolutional network, its skip version,
GraphSAGE and a graph attention network.

Direction of messages. Row 0 of edge_index pays into row 1. PyTorch Geometric sends messages from
row 0 to row 1 by default, so "forward" uses the links as they are and a transaction hears only
from the transactions that paid into it. "both" adds the reverse links, so it also hears from
transactions that happened later.

Degrees. Graph convolution divides each message by the square root of the degrees of its sender
and its receiver. PyTorch Geometric (gcn_norm in gcn_conv.py) counts incoming links, plus the self
loop, for both of them. The number of later payments a sender made is an outgoing count, so it
never enters a "forward" score. tests/test_graph_nets.py checks this.

Batches. The whole graph passed to fit() is one batch. No link crosses time steps and no layer here
mixes nodes in any other way (there is no batch normalisation), so messages are the same as with
one graph per time step. The difference is that there is one weight update per epoch, not one per step.

Reproducibility. On the processor, a seed gives the same weights every time with the same library
versions and thread count. On a graphics card, message sums are added in a varying order, so
repeated runs can differ slightly.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import coalesce, to_undirected

from .. import config as C
from ..data import GraphData
from ..metrics import illicit_metrics
from .base import check_training_mask

ARCHITECTURES = ("gcn", "skip_gcn", "sage", "gat")


class _Net(nn.Module):
    """Two graph layers. The output has one value per class: licit, then illicit."""

    def __init__(self, arch: str, n_inputs: int, hidden: int, heads: int, dropout: float):
        super().__init__()
        if arch == "sage":
            self.first, self.second = SAGEConv(n_inputs, hidden), SAGEConv(hidden, 2)
        elif arch == "gat":
            self.first = GATConv(n_inputs, hidden // heads, heads=heads)  # heads are joined end to end
            self.second = GATConv(hidden, 2, heads=1)
        else:
            self.first, self.second = GCNConv(n_inputs, hidden), GCNConv(hidden, 2)
        self.skip = nn.Linear(n_inputs, 2, bias=False) if arch == "skip_gcn" else None
        self.dropout = dropout
        # The scaler is stored with the weights, so it is saved and loaded with them.
        self.register_buffer("mean", torch.zeros(n_inputs))
        self.register_buffer("std", torch.ones(n_inputs))

    def embed(self, x, edge_index):
        return F.relu(self.first(x, edge_index))

    def forward(self, x, edge_index):
        h = F.dropout(self.embed(x, edge_index), self.dropout, training=self.training)
        logits = self.second(h, edge_index)
        return logits if self.skip is None else logits + self.skip(x)


class GraphNetModel:
    """Follows models/base.py. Defaults are the paper's settings where it states them.

    Our choices, because the paper is silent: all features (AF), forward links, scaled inputs,
    4 attention heads.
    """

    kind = "graph_net"

    def __init__(self, arch: str = "gcn", feature_set: str = "AF", seed: int = 0, hidden: int = 100,
                 epochs: int = 1000, lr: float = 0.001, weight_decay: float = 0.0, dropout: float = 0.0,
                 heads: int = 4, illicit_weight: float = 0.7, edge_direction: str = "forward",
                 use_edges: bool = True, scale_inputs: bool = True):
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown arch {arch!r}, expected one of {ARCHITECTURES}")
        if edge_direction not in C.EDGE_DIRECTIONS:
            raise ValueError(f"unknown edge_direction {edge_direction!r}, expected one of {C.EDGE_DIRECTIONS}")
        if feature_set not in C.FEATURE_SETS:
            raise ValueError(f"unknown feature set {feature_set!r}")
        if arch == "gat" and hidden % heads:
            raise ValueError("hidden is the total size across heads, so it must be a multiple of heads")
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        self.params = dict(arch=arch, feature_set=feature_set, seed=seed, hidden=hidden, epochs=epochs,
                           lr=lr, weight_decay=weight_decay, dropout=dropout, heads=heads,
                           illicit_weight=illicit_weight, edge_direction=edge_direction,
                           use_edges=use_edges, scale_inputs=scale_inputs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net: _Net | None = None

    # Training

    def fit(self, graph: GraphData, mask: np.ndarray) -> "GraphNetModel":
        self._train(graph, mask)
        return self

    def fit_with_curve(self, fit_graph: GraphData, fit_mask: np.ndarray, val_graph: GraphData,
                       val_mask: np.ndarray, every: int = 25) -> list[dict]:
        """Same training as fit(). Also records validation scores every few epochs and at the end.

        The recording only reads the weights. There is no early stopping and no best epoch is kept.
        """
        curve = []
        val_mask = np.asarray(val_mask, dtype=bool)
        val_y = val_graph.y[val_mask]

        def record(epoch: int) -> None:
            if epoch % every == 0 or epoch == self.params["epochs"]:
                m = illicit_metrics(val_y, self.predict_scores(val_graph)[val_mask])
                curve.append({"epoch": epoch, "auprc": m["auprc"], "f1": m["f1"]})

        self._train(fit_graph, fit_mask, record)
        return curve

    def _train(self, graph: GraphData, mask: np.ndarray, after_epoch: Callable[[int], None] | None = None):
        p = self.params
        mask = check_training_mask(graph, mask)
        nodes = torch.as_tensor(np.flatnonzero(mask), device=self.device)
        y = torch.as_tensor(graph.y[mask], device=self.device)  # no other label is ever read
        class_weight = torch.tensor([1 - p["illicit_weight"], p["illicit_weight"]],
                                    dtype=torch.float32, device=self.device)

        with torch.random.fork_rng():  # leaves the caller's random state as it was
            torch.manual_seed(p["seed"])
            features = graph.features(p["feature_set"])
            self.net = _Net(p["arch"], features.shape[1], p["hidden"], p["heads"], p["dropout"])
            if p["scale_inputs"]:
                std = features.std(axis=0, dtype=np.float64)
                std[std < 1e-6] = 1.0  # a constant column stays constant
                self.net.mean = torch.as_tensor(features.mean(axis=0, dtype=np.float64), dtype=torch.float32)
                self.net.std = torch.as_tensor(std, dtype=torch.float32)
            self.net.to(self.device)
            optimizer = torch.optim.Adam(self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
            x, edge_index = self._inputs(graph)
            for epoch in range(1, p["epochs"] + 1):
                self.net.train()
                optimizer.zero_grad()
                loss = F.cross_entropy(self.net(x, edge_index)[nodes], y, weight=class_weight)
                loss.backward()
                optimizer.step()
                if after_epoch:
                    after_epoch(epoch)
        self.net.eval()

    # Scoring

    def _inputs(self, graph: GraphData) -> tuple[torch.Tensor, torch.Tensor]:
        """Scaled features and the links to use for messages."""
        if self.net is None:
            raise RuntimeError("fit or load the model first")
        x = torch.as_tensor(graph.features(self.params["feature_set"]), dtype=torch.float32, device=self.device)
        x = (x - self.net.mean) / self.net.std
        if not self.params["use_edges"]:
            # The layers stay the same, but each transaction now hears only from itself.
            return x, torch.zeros((2, 0), dtype=torch.long, device=self.device)
        edge_index = torch.as_tensor(graph.edge_index, dtype=torch.long, device=self.device)
        if self.params["edge_direction"] == "both":
            return x, to_undirected(edge_index, num_nodes=graph.n_nodes)
        return x, coalesce(edge_index, num_nodes=graph.n_nodes)  # a repeated link counts once

    @torch.no_grad()
    def predict_scores(self, graph: GraphData) -> np.ndarray:
        x, edge_index = self._inputs(graph)
        self.net.eval()
        # Double precision keeps very confident scores from all rounding to exactly 1.
        return self.net(x, edge_index).double().softmax(dim=1)[:, 1].cpu().numpy()

    @torch.no_grad()
    def embed(self, graph: GraphData) -> np.ndarray:
        """Output of the first graph layer after its activation, float32 [nodes, hidden]."""
        x, edge_index = self._inputs(graph)
        self.net.eval()
        return self.net.embed(x, edge_index).cpu().numpy()

    # Saving

    def save(self, folder: str | Path) -> None:
        if self.net is None:
            raise RuntimeError("fit or load the model first")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "params.json").write_text(json.dumps(self.params, indent=2) + "\n")
        torch.save({name: value.cpu() for name, value in self.net.state_dict().items()}, folder / "weights.pt")

    @classmethod
    def load(cls, folder: str | Path) -> "GraphNetModel":
        folder = Path(folder)
        model = cls(**json.loads((folder / "params.json").read_text()))
        p = model.params
        model.net = _Net(p["arch"], len(C.FEATURE_SETS[p["feature_set"]]), p["hidden"], p["heads"], p["dropout"])
        model.net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
        model.net.to(model.device).eval()
        return model
