"""Saving results so that each number can be traced to a run.

Real runs go to results/. Runs on made-up graphs go to results_synthetic/, which git ignores.
"""
from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


class SyntheticResultError(RuntimeError):
    """Raised when code tries to report a score that came from a made-up graph."""


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def versions() -> dict:
    import duckdb
    import sklearn
    import torch
    import torch_geometric

    return {"python": platform.python_version(), "numpy": np.__version__,
            "scikit-learn": sklearn.__version__, "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__, "duckdb": duckdb.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def write_whole(path: Path, write) -> None:
    """Write to a temporary name first, so an interruption never leaves half a file behind."""
    part = path.with_name(path.name + ".part")
    write(part)
    os.replace(part, path)


class ResultStore:
    def __init__(self, project_root: str | Path, source: str):
        if source not in ("real", "synthetic"):
            raise ValueError(source)
        self.source = source
        self.dir = Path(project_root) / ("results" if source == "real" else "results_synthetic")
        self.dir.mkdir(parents=True, exist_ok=True)

    def write(self, name: str, payload: dict) -> Path:
        path = self.dir / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"data_source": self.source,
                  "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **payload}
        write_whole(path, lambda part: part.write_text(json.dumps(_clean(record), indent=2) + "\n"))
        return path

    def write_array(self, name: str, values: np.ndarray) -> Path:
        path = self.dir / f"{name}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)

        def save(part: Path) -> None:
            with open(part, "wb") as handle:
                np.save(handle, values)

        write_whole(path, save)
        return path

    def read(self, name: str) -> dict:
        return json.loads((self.dir / f"{name}.json").read_text())

    def exists(self, name: str) -> bool:
        return (self.dir / f"{name}.json").exists()


def read_real(path: str | Path) -> dict:
    """Read a results file for reporting. Anything not marked real is refused."""
    record = json.loads(Path(path).read_text())
    if record.get("data_source") != "real":
        raise SyntheticResultError(f"{path} was not produced from the Elliptic data set")
    return record


def mean_and_spread(values) -> dict:
    """Mean, sample standard deviation, minimum and maximum over seeds.

    n counts the seeds where the value is defined, and n_seeds counts all of them.
    """
    values = list(values)
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0, "n_seeds": len(values)}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None,
            "min": float(v.min()), "max": float(v.max()), "n": len(v), "n_seeds": len(values)}
