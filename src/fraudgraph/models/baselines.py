"""The paper's three baselines: logistic regression, Random Forest and a multilayer perceptron.

They read each transaction's own row and never look at the links. Default arguments are the
paper's settings (docs/paper_extract.md, section 3). The paper leaves these points open, and we
chose as follows:

- Scaling: columns are standardised for logistic regression and the perceptron, using every node
  of the graph passed to fit(). That graph never contains later time steps.
- Class weights: none by default.
- Perceptron batches: full batch by default, so 200 epochs are 200 weight updates. This is how
  the graph networks are trained too. Set batch_size for mini-batches.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from ..data import GraphData
from ..metrics import illicit_metrics
from .base import check_training_mask


class _Baseline:
    """Shared steps. A subclass supplies _train(x, y) and _score(x)."""

    kind: str
    file_name = "model.joblib"

    def __init__(self, **params):
        self.params = params
        self.scaler = None
        self.model = None

    def _columns(self, graph: GraphData, extra: np.ndarray | None) -> np.ndarray:
        x = graph.features(self.params["feature_set"])
        if extra is None:
            return x
        extra = np.asarray(extra, dtype=np.float32)
        if extra.ndim != 2 or len(extra) != graph.n_nodes:
            raise ValueError("extra must have one row for each node")
        return np.concatenate([x, extra], axis=1)

    def _scaled(self, x: np.ndarray) -> np.ndarray:
        return self.scaler.transform(x.astype(np.float64))

    def fit(self, graph: GraphData, mask: np.ndarray, extra: np.ndarray | None = None):
        mask = check_training_mask(graph, mask)
        x = self._columns(graph, extra)
        self._fit_scaler(x)
        self._train(x[mask], graph.y[mask])
        return self

    def _fit_scaler(self, x: np.ndarray) -> None:
        self.scaler = StandardScaler().fit(x.astype(np.float64))

    def predict_scores(self, graph: GraphData, extra: np.ndarray | None = None) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("call fit() or load() first")
        return self._score(self._columns(graph, extra))

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump({"params": self.params, "scaler": self.scaler, "model": self._to_saved()},
                    folder / self.file_name)

    @classmethod
    def load(cls, folder: str | Path):
        """Only load folders you trust: joblib files can run code when opened."""
        saved = joblib.load(Path(folder) / cls.file_name)
        model = cls()
        model.params, model.scaler = saved["params"], saved["scaler"]
        model.model = model._from_saved(saved["model"])
        return model

    def _to_saved(self):
        return self.model

    def _from_saved(self, saved):
        return saved


class LogisticRegressionModel(_Baseline):
    """scikit-learn defaults, as in the paper, except max_iter.

    The default of 100 iterations can stop before the solver converges, so we allow 2,000. The
    solver has no random part, so every seed gives the same model.
    """

    kind = "logistic_regression"

    def __init__(self, feature_set="AF", seed=0, C=1.0, class_weight=None, max_iter=2000):
        super().__init__(feature_set=feature_set, seed=seed, C=C, class_weight=class_weight,
                         max_iter=max_iter)

    def _train(self, x, y):
        p = self.params
        # scikit-learn 1.10 renamed the setting C to alpha, where alpha = 1 / C.
        if "alpha" in LogisticRegression().get_params():
            strength = {"alpha": 1 / p["C"]}
        else:
            strength = {"C": p["C"]}
        self.model = LogisticRegression(**strength, class_weight=p["class_weight"],
                                        max_iter=p["max_iter"], random_state=p["seed"])
        self.model.fit(self._scaled(x), y)

    def _score(self, x):
        return self.model.predict_proba(self._scaled(x))[:, 1]


class RandomForestModel(_Baseline):
    """50 trees with 50 candidate features per split, as in the paper.

    A whole-number max_features is capped at the number of columns. The value really used is
    recorded in params["max_features_effective"] after fit().
    """

    kind = "random_forest"

    def __init__(self, feature_set="AF", seed=0, n_estimators=50, max_features=50, max_depth=None,
                 min_samples_leaf=1, class_weight=None):
        super().__init__(feature_set=feature_set, seed=seed, n_estimators=n_estimators,
                         max_features=max_features, max_depth=max_depth,
                         min_samples_leaf=min_samples_leaf, class_weight=class_weight)

    def _fit_scaler(self, x):
        pass  # trees only compare values within a column, so scaling would change nothing

    def _train(self, x, y):
        p = self.params
        max_features = p["max_features"]
        if isinstance(max_features, (int, np.integer)):
            max_features = min(int(max_features), x.shape[1])
        self.model = RandomForestClassifier(
            n_estimators=p["n_estimators"], max_features=max_features, max_depth=p["max_depth"],
            min_samples_leaf=p["min_samples_leaf"], class_weight=p["class_weight"],
            random_state=p["seed"], n_jobs=-1).fit(x, y)
        p["max_features_effective"] = int(self.model.estimators_[0].max_features_)
        self.model.n_jobs = 1  # starting several workers costs more than scoring one row

    def _score(self, x):
        return self.model.predict_proba(x)[:, 1]


class MLPModel(_Baseline):
    """One hidden layer of 50 units, softmax output, Adam, learning rate 0.001, 200 epochs.

    illicit_weight  None for no weights, or a number between 0 and 1. The licit weight is then
                    1 - illicit_weight, as for the graph networks.
    batch_size      None for one update per epoch on all training rows.
    Training uses a graphics card if there is one. The fitted network then moves to the processor,
    so scores are the same before saving and after loading elsewhere.
    """

    kind = "mlp"

    def __init__(self, feature_set="AF", seed=0, hidden=50, epochs=200, lr=0.001, weight_decay=0.0,
                 dropout=0.0, illicit_weight=None, batch_size=None):
        if illicit_weight is not None and not 0 < illicit_weight < 1:
            raise ValueError("illicit_weight must lie between 0 and 1")
        super().__init__(feature_set=feature_set, seed=seed, hidden=hidden, epochs=epochs, lr=lr,
                         weight_decay=weight_decay, dropout=dropout, illicit_weight=illicit_weight,
                         batch_size=batch_size)

    def _network(self, n_inputs: int) -> nn.Module:
        p = self.params
        return nn.Sequential(nn.Linear(n_inputs, p["hidden"]), nn.ReLU(), nn.Dropout(p["dropout"]),
                             nn.Linear(p["hidden"], 2))

    def _train(self, x, y, after_epoch=None):
        p = self.params
        device = "cuda" if torch.cuda.is_available() else "cpu"
        inputs = torch.tensor(self._scaled(x), dtype=torch.float32, device=device)
        labels = torch.tensor(y, dtype=torch.long, device=device)
        weight = None
        if p["illicit_weight"] is not None:
            weight = torch.tensor([1 - p["illicit_weight"], p["illicit_weight"]],
                                  dtype=torch.float32, device=device)
        # fork_rng keeps our seed from changing random numbers elsewhere in the program.
        with torch.random.fork_rng():
            torch.manual_seed(p["seed"])
            self.model = self._network(x.shape[1]).to(device)
            optimiser = torch.optim.Adam(self.model.parameters(), lr=p["lr"],
                                         weight_decay=p["weight_decay"])
            loss_function = nn.CrossEntropyLoss(weight=weight)
            for epoch in range(1, p["epochs"] + 1):
                self.model.train()
                if p["batch_size"] is None:
                    batches = [slice(None)]
                else:
                    batches = torch.randperm(len(labels), device=device).split(p["batch_size"])
                for batch in batches:
                    optimiser.zero_grad()
                    loss_function(self.model(inputs[batch]), labels[batch]).backward()
                    optimiser.step()
                if after_epoch is not None:
                    after_epoch(epoch)
        self.model.to("cpu").eval()

    def fit_with_curve(self, fit_graph: GraphData, fit_mask: np.ndarray, val_graph: GraphData,
                       val_mask: np.ndarray, every: int = 25) -> list[dict]:
        """Same training as fit(), plus validation scores every few epochs and at the last one.

        The validation graph is only scored. It never changes the weights or the scaler, and the
        model kept is the one from the last epoch, not the best one.
        """
        fit_mask = check_training_mask(fit_graph, fit_mask)
        val_mask = np.asarray(val_mask, dtype=bool)
        x = self._columns(fit_graph, None)
        val_x, val_y = self._columns(val_graph, None)[val_mask], val_graph.y[val_mask]
        self._fit_scaler(x)
        curve = []

        def record(epoch):
            if epoch % every == 0 or epoch == self.params["epochs"]:
                m = illicit_metrics(val_y, self._score(val_x))
                curve.append({"epoch": epoch, "auprc": m["auprc"], "f1": m["f1"]})

        self._train(x[fit_mask], fit_graph.y[fit_mask], after_epoch=record)
        return curve

    def _score(self, x):
        self.model.eval()
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            inputs = torch.tensor(self._scaled(x), dtype=torch.float32, device=device)
            return self.model(inputs).softmax(dim=1)[:, 1].cpu().numpy().astype(np.float64)

    def _to_saved(self):
        return {name: value.cpu().numpy() for name, value in self.model.state_dict().items()}

    def _from_saved(self, saved):
        network = self._network(self.scaler.n_features_in_)
        network.load_state_dict({name: torch.from_numpy(value) for name, value in saved.items()})
        return network.eval()
