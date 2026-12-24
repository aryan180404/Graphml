"""Small made-up graphs in the exact Elliptic file format.

They exist only to test that the code runs. Scores on them mean nothing, so results.py keeps
them in a separate folder and report.py refuses to print them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import RAW_FILES, SYNTHETIC_MARKER


def write_synthetic(raw_dir: str | Path, nodes_per_step: int = 60, seed: int = 0) -> Path:
    """Write three CSV files that load_graph can read, plus a marker file that says they are fake."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = nodes_per_step * C.TEST_STEPS[1]
    tx_id = rng.permutation(n) + 1_000_000
    step = np.repeat(np.arange(1, C.TEST_STEPS[1] + 1), nodes_per_step)

    kind = rng.choice(["1", "2", "unknown"], size=n, p=[0.12, 0.38, 0.50])
    for s in range(1, C.TEST_STEPS[1] + 1):  # every step has at least one node of each label
        first = (s - 1) * nodes_per_step
        kind[first:first + 3] = ["1", "2", "unknown"]

    src, dst = [], []
    for s in range(C.TEST_STEPS[1]):
        base = s * nodes_per_step
        a = rng.integers(0, nodes_per_step, nodes_per_step * 2)
        b = rng.integers(0, nodes_per_step, nodes_per_step * 2)
        keep = a < b
        src.append(base + a[keep])
        dst.append(base + b[keep])
    pairs = np.unique(np.stack([np.concatenate(src), np.concatenate(dst)], axis=1), axis=0)

    x = rng.normal(size=(n, C.N_FEATURES))
    x[kind == "1", :5] += 1.0
    frame = pd.DataFrame(x)
    frame.insert(0, "step", step)
    frame.insert(0, "tx", tx_id)
    frame.to_csv(raw_dir / RAW_FILES[0], header=False, index=False, float_format="%.6f")
    pd.DataFrame({"txId": tx_id, "class": kind}).to_csv(raw_dir / RAW_FILES[1], index=False)
    pd.DataFrame({"txId1": tx_id[pairs[:, 0]], "txId2": tx_id[pairs[:, 1]]}).to_csv(
        raw_dir / RAW_FILES[2], index=False)
    (raw_dir / SYNTHETIC_MARKER).write_text("Made-up graph for testing code. Not Elliptic data.\n")
    return raw_dir
