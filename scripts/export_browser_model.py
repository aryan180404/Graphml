"""Convert the trained model to one small file that public/scorer.js can read.

  python scripts/export_browser_model.py artifacts/bundle

Also writes example payments for the page and reference scores for the tests. All inputs are made
up. No Elliptic transaction is written to any file.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

from fraudgraph.bundle import ScoringBundle

ROOT = Path(__file__).resolve().parents[1]


def forest_arrays(forest) -> dict[str, np.ndarray]:
    """Each split node holds a column, a limit and its right child. The left child always comes next."""
    feature, value, right, start = [], [], [], []
    n = 0
    for tree in (e.tree_ for e in forest.estimators_):
        leaf = tree.children_left == -1
        here = np.arange(tree.node_count)
        if not (tree.children_left[~leaf] == here[~leaf] + 1).all():
            raise ValueError("unexpected tree layout")
        # Inputs are 32-bit, so rounding each limit down to 32 bits leaves every decision unchanged.
        limit = tree.threshold.astype(np.float32)
        limit = np.where(limit > tree.threshold, np.nextafter(limit, np.float32(-np.inf)), limit)
        share = tree.value[:, 0, 1] / tree.value[:, 0].sum(axis=1)
        start.append(n)
        feature.append(np.where(leaf, -1, tree.feature).astype("i1"))
        value.append(np.where(leaf, share, limit).astype("<f4"))
        right.append(np.where(leaf, 0, tree.children_right).astype("<u2"))
        n += tree.node_count
    return {"start": np.array(start, "<u4"), "value": np.concatenate(value), "right": np.concatenate(right),
            "feature": np.concatenate(feature)}


def pack(bundle: ScoringBundle) -> bytes:
    params = bundle.model.params
    if (params["head"], params["graph"]["arch"], params["mode"]) != ("random_forest", "sage", "crossfit"):
        raise ValueError("the browser code supports GraphSAGE with a cross-fitted Random Forest only")
    weights = {k: v.cpu().numpy() for k, v in bundle.model.graph_model.net.state_dict().items()}
    arrays = {"mean": weights["mean"], "std": weights["std"]}
    for number, name in ((1, "first"), (2, "second")):
        arrays |= {f"own{number}": weights[f"{name}.lin_r.weight"], f"payers{number}": weights[f"{name}.lin_l.weight"],
                   f"bias{number}": weights[f"{name}.lin_l.bias"]}
    arrays = {k: np.ascontiguousarray(v, "<f4").ravel() for k, v in arrays.items()}
    arrays |= forest_arrays(bundle.model.head_model.model)

    def header(offset: int) -> bytes:
        places = {}
        for name, a in arrays.items():
            places[name] = [a.dtype.str[1:], offset, len(a)]
            offset += a.nbytes + -a.nbytes % 4
        meta = {"name": bundle.name, "data_source": bundle.data_source, "threshold": bundle.threshold,
                "feature_names": bundle.feature_names, "trees": len(arrays["start"]), "arrays": places}
        text = json.dumps(meta).encode()
        return text + b" " * (-len(text) % 4)

    size = 2048
    while len(header(size + 4)) > size:
        size += 1024
    head = header(size + 4).ljust(size)
    return struct.pack("<I", size) + head + b"".join(a.tobytes() + b"\0" * (-a.nbytes % 4) for a in arrays.values())


def examples(bundle: ScoringBundle) -> dict:
    """Three invented payments: an average one, one changed step by step until the model objects, and
    one picked because its payers matter to the model. For most payments they matter much less."""
    net = bundle.model.graph_model.net
    mean, std = (getattr(net, k).cpu().numpy().astype(float) for k in ("mean", "std"))
    alone = np.zeros((2, 0), int)
    rng = np.random.default_rng(0)

    def scores(rows):
        rows = np.asarray(rows, dtype=np.float32)
        return bundle.score(rows, alone)

    ordinary = np.round(mean, 4)
    suspicious = ordinary.copy()
    for _ in range(400):
        tries = np.repeat(suspicious[None], 64, axis=0)
        for row in tries:
            columns = rng.integers(0, len(mean), 2)
            row[columns] = mean[columns] + std[columns] * rng.uniform(-2, 2, 2)
        values = scores(tries)
        if values.max() > scores([suspicious])[0]:
            suspicious = np.round(tries[values.argmax()], 4)
        if scores([suspicious])[0] >= 0.85:
            break

    def with_payers(rows, payer):
        n = len(rows)
        links = np.array([[n] * n + [n + 1] * n, [*range(n)] * 2])
        return bundle.score(np.asarray([*rows, payer, payer], dtype=np.float32), links)[:n]

    borderline, effect = None, 0.0
    for _ in range(150):
        share = rng.uniform(0.3, 0.9, (200, 1))
        rows = np.where(rng.random((200, len(mean))) < share, suspicious, ordinary)
        rows = np.round(rows + std * rng.normal(size=rows.shape) * 0.1, 4)
        change = with_payers(rows, suspicious) - with_payers(rows, ordinary)
        if change.max() > effect:
            borderline, effect = rows[change.argmax()], change.max()
    return {"ordinary": ordinary.tolist(), "suspicious": suspicious.tolist(), "borderline": borderline.tolist(),
            "mean": np.round(mean, 5).tolist(), "std": np.round(std, 5).tolist()}


def reference(bundle: ScoringBundle, shown: dict, graphs: int = 40) -> list[dict]:
    """Made-up payment graphs with the scores from the Python code."""
    rng = np.random.default_rng(1)
    mean, std = np.array(shown["mean"]), np.array(shown["std"])
    cases = []
    for _ in range(graphs):
        n = int(rng.integers(1, 9))
        x = np.round(mean + std * rng.normal(size=(n, len(mean))), 4)
        x[rng.random(n) < 0.3] = shown["suspicious"]
        links = sorted({(int(b), int(a)) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.4})
        edge_index = np.array(links, int).reshape(-1, 2).T
        cases.append({"transactions": x.tolist(), "links": links,
                      "scores": bundle.score(x.astype(np.float32), edge_index).tolist()})
    return cases


if __name__ == "__main__":
    model = ScoringBundle.load(sys.argv[1])
    if model.data_source != "real":
        raise SystemExit("export the model trained on the real data, not a practice model")
    (ROOT / "public" / "model.bin").write_bytes(pack(model))
    shown = examples(model)
    (ROOT / "site" / "examples.json").write_text(json.dumps(shown) + "\n")
    folder = ROOT / "tests" / "data"
    folder.mkdir(exist_ok=True)
    (folder / "browser_model.json").write_text(json.dumps(reference(model, shown)) + "\n")
    print("model.bin:", (ROOT / "public" / "model.bin").stat().st_size, "bytes")
