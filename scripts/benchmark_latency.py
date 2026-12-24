"""Measure response time of the scoring service over real HTTP.

    python scripts/benchmark_latency.py --bundle artifacts/bundle --output results/latency.json

The script starts the server with uvicorn, sends requests and writes the median and 95th
percentile. Each request holds one transaction to score and the transactions that pay into it.
Feature values are random numbers and the scores are thrown away: only time is measured.

--make-demo-bundle first trains a Random Forest on a made-up graph and saves it in --bundle.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

LIBRARIES = ("fastapi", "uvicorn", "pydantic", "numpy", "scikit-learn", "torch", "torch_geometric")


def make_demo_bundle(folder: Path) -> None:
    from fraudgraph import config as C
    from fraudgraph.bundle import ScoringBundle
    from fraudgraph.data import load_graph
    from fraudgraph.models.baselines import RandomForestModel
    from fraudgraph.synthetic import write_synthetic

    existing = folder / "bundle.json"
    if existing.exists() and json.loads(existing.read_text())["data_source"] != "synthetic":
        raise SystemExit(f"{folder} holds a model trained on real data; choose another folder")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as raw:
        graph = load_graph(write_synthetic(raw)).slice_steps(*C.TRAIN_STEPS)
    model = RandomForestModel(feature_set="SAFE", seed=0).fit(graph, graph.labelled())
    ScoringBundle(model=model, threshold=0.5, data_source=graph.source, name="demo random forest",
                  details={"note": "Trained on a made-up graph. The threshold was not tuned."}).save(folder)


def machine() -> dict:
    """Describe the machine, without its name."""
    processor = platform.processor()
    memory_gib = None
    if Path("/proc/cpuinfo").exists():
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        processor = next((s.split(":", 1)[1].strip() for s in lines if s.startswith("model name")), processor)
        memory_gib = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    return {"system": platform.platform(), "processor": processor, "processor_count": os.cpu_count(),
            "memory_gib": memory_gib, "python": platform.python_version()}


def get(port: int, path: str) -> dict:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", path)
        return json.loads(connection.getresponse().read())
    finally:
        connection.close()


def start_server(bundle: Path, log) -> tuple[subprocess.Popen, int]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # Any model may be timed, because the output file says which model and data it was.
    env = {**os.environ, "FRAUDGRAPH_BUNDLE": str(bundle), "FRAUDGRAPH_ALLOW_DEMO_MODEL": "1",
           "FRAUDGRAPH_ALLOW_UPPER_BOUND": "1",
           "CUDA_VISIBLE_DEVICES": ""}  # time the processor, which is what the Docker image uses
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "--factory", "fraudgraph.service.app:create_app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        env=env, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 120
    while server.poll() is None and time.monotonic() < deadline:
        try:
            get(port, "/health")
            return server, port
        except OSError:
            time.sleep(0.2)
    server.kill()
    log.seek(0)
    raise SystemExit("the server did not start:\n" + log.read()[-2000:])


def make_requests(n_features: int, parents: int, steps_back: int, count: int = 50) -> list[bytes]:
    """One scored transaction with several payers. Each payer has one payer of its own, and so on."""
    chain = max(steps_back, 1)
    n = 1 + parents * chain
    payments = [{"from_id": i, "to_id": max(i - parents, 0)} for i in range(1, n)]
    rng = np.random.default_rng(0)
    bodies = []
    for _ in range(count):
        x = rng.normal(size=(n, n_features))
        bodies.append(json.dumps({
            "transactions": [{"id": i, "features": row.tolist()} for i, row in enumerate(x)],
            "payments": payments,
            "score_ids": [0]}).encode())
    return bodies


def send(port: int, bodies: list[bytes], count: int) -> list[float]:
    """Send requests one after another on one connection. Returns milliseconds for each."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    times = []
    for i in range(count):
        started = time.perf_counter()
        connection.request("POST", "/score", bodies[i % len(bodies)], {"Content-Type": "application/json"})
        response = connection.getresponse()
        reply = response.read()
        times.append((time.perf_counter() - started) * 1000)
        if response.status != 200:
            raise SystemExit(f"request failed with status {response.status}: {reply[:300]!r}")
    connection.close()
    return times


def summary(times: list[float], seconds: float) -> dict:
    return {"requests": len(times), "median_ms": round(float(np.median(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3), "max_ms": round(max(times), 3),
            "requests_per_second": round(len(times) / seconds, 1)}


def run(bundle: Path, requests: int, warmup: int, parents: int, concurrency: int) -> dict:
    with tempfile.TemporaryFile("w+") as log:
        server, port = start_server(bundle, log)
        try:
            model = get(port, "/model")
            bodies = make_requests(len(model["feature_names"]), parents, model["steps_back"])
            send(port, bodies, warmup)
            started = time.perf_counter()
            times = send(port, bodies, requests)
            sequential = summary(times, time.perf_counter() - started)
            concurrent = None
            if concurrency > 1:
                share = max(1, requests // concurrency)
                started = time.perf_counter()
                with ThreadPoolExecutor(concurrency) as pool:
                    parts = list(pool.map(lambda _: send(port, bodies, share), range(concurrency)))
                concurrent = {"clients": concurrency, **summary(
                    [t for part in parts for t in part], time.perf_counter() - started)}
        finally:
            server.terminate()
            server.wait(timeout=30)
    return {
        "data_source": model["data_source"],
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": {k: model[k] for k in ("name", "kind", "uses_links", "time_safe", "demo", "details")},
        "request": {"transactions": len(json.loads(bodies[0])["transactions"]),
                    "payments": len(json.loads(bodies[0])["payments"]), "direct_payers": parents,
                    "features_per_transaction": len(model["feature_names"]),
                    "median_body_bytes": int(np.median([len(b) for b in bodies]))},
        "warmup_requests": warmup, "sequential": sequential, "concurrent": concurrent,
        "machine": machine(), "libraries": {name: version(name) for name in LIBRARIES},
        "method": "One uvicorn process. Client and server share one machine, so network time is not "
                  "included and they compete for the processor. Feature values are random.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True, help="bundle folder")
    parser.add_argument("--make-demo-bundle", action="store_true", help="create a made-up model there first")
    parser.add_argument("--output", type=Path, help="JSON file to write; leave out to skip the measurement")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--parents", type=int, default=5, help="transactions that pay into the scored one "
                        "(the Elliptic graph averages 1.15 payments per transaction)")
    parser.add_argument("--concurrency", type=int, default=1, help="also measure this many clients at once")
    args = parser.parse_args()
    if not args.output and not args.make_demo_bundle:
        parser.error("give --output, --make-demo-bundle or both")
    if args.requests < 1 or args.warmup < 0 or args.parents < 0 or args.concurrency < 1:
        parser.error("counts must be positive")
    if args.make_demo_bundle:
        make_demo_bundle(args.bundle)
        print(f"made-up model saved in {args.bundle}")
    if args.output:
        result = run(args.bundle, args.requests, args.warmup, args.parents, args.concurrency)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ("data_source", "request", "sequential", "concurrent")}, indent=2))


if __name__ == "__main__":
    main()
