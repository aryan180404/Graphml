"""Service tests. The model is a stub or was trained on made-up data, so no score here has meaning."""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraudgraph import bundle as bundle_module
from fraudgraph.bundle import ScoringBundle
from fraudgraph.models.graph_nets import GraphNetModel
from fraudgraph.service.app import create_app

SCRIPT = Path(__file__).parents[1] / "scripts" / "benchmark_latency.py"


class StubModel:
    """Score = first feature + 0.1 for each payment received."""

    kind = "stub"

    def __init__(self, **params):
        self.params = {"feature_set": "SAFE", "use_edges": True, "edge_direction": "forward", **params}

    def predict_scores(self, graph):
        return graph.x[:, 0] + 0.1 * np.bincount(graph.edge_index[1], minlength=graph.n_nodes)

    def save(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "stub.json").write_text(json.dumps(self.params))

    @classmethod
    def load(cls, folder):
        return cls(**json.loads((Path(folder) / "stub.json").read_text()))


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("BUNDLE", "ALLOW_DEMO_MODEL", "ALLOW_UPPER_BOUND", "MAX_TRANSACTIONS", "MAX_PAYMENTS",
                 "MAX_BODY_BYTES"):
        monkeypatch.delenv(f"FRAUDGRAPH_{name}", raising=False)


def make_bundle(data_source="real", model=None, **params):
    # "real" only switches off the demo guard here. The stub was not trained on anything.
    return ScoringBundle(model=model or StubModel(**params), threshold=0.5, data_source=data_source,
                         name="stub", details={"seed": 0})


def client(**kwargs):
    return TestClient(create_app(make_bundle(**kwargs)), raise_server_exceptions=False)


def transaction(id, first=0.0, n=None):
    n = len(make_bundle().feature_names) if n is None else n
    return {"id": id, "features": [first] + [0.0] * (n - 1)}


def test_health_and_model():
    c = client()
    assert c.get("/health").json() == {"status": "ok", "demo": False, "notice": None}
    info = c.get("/model").json()
    assert info["feature_names"] == make_bundle().feature_names
    assert (info["kind"], info["threshold"], info["uses_links"], info["time_safe"]) == ("stub", 0.5, True, True)
    assert info["data_source"] == "real" and info["details"] == {"seed": 0}


def test_scores_use_links_threshold_and_requested_order():
    body = {"transactions": [transaction("a", 0.45), transaction("b", 0.45), transaction(3, 0.5)],
            "payments": [{"from_id": "a", "to_id": "b"}] * 2, "score_ids": [3, "b"]}
    scores = client().post("/score", json=body).json()["scores"]
    assert [s["id"] for s in scores] == [3, "b"]
    assert scores[0]["score"] == 0.5 and scores[0]["alert"]  # equal to the threshold is an alert
    assert scores[1]["score"] == pytest.approx(0.55) and scores[1]["alert"]  # a repeated payment counts once
    assert (scores[0]["threshold"], scores[0]["model"], scores[0]["data_source"]) == (0.5, "stub", "real")

    del body["score_ids"]
    refused = client().post("/score", json=body)  # context transactions would get wrong scores
    assert refused.status_code == 422 and "score_ids is required" in refused.json()["detail"]
    everything = client(use_edges=False).post("/score", json=body).json()["scores"]
    assert [s["id"] for s in everything] == ["a", "b", 3]


@pytest.mark.parametrize("arch, steps", [("gcn", 3), ("skip_gcn", 3), ("sage", 2), ("gat", 2)])
def test_steps_back_is_enough_context_for_an_exact_score(graph, arch, steps):
    """Send only the payers up to steps_back away. The score must equal the one from the whole graph."""
    model = GraphNetModel(arch=arch, feature_set="SAFE", epochs=2)
    past = graph.slice_steps(1, 34)
    model.fit(past, past.labelled())
    c = client(model=model)
    assert c.get("/model").json()["steps_back"] == steps
    whole = model.predict_scores(graph)
    src, dst = graph.edge_index
    x = graph.features("SAFE")
    for target in range(0, graph.n_nodes, 97):
        known = {target}
        for _ in range(steps):
            known |= set(src[np.isin(dst, list(known))].tolist())
        links = [(int(a), int(b)) for a, b in zip(src, dst) if a in known and b in known]
        body = {"transactions": [{"id": int(i), "features": x[i].tolist()} for i in known],
                "payments": [{"from_id": a, "to_id": b} for a, b in links], "score_ids": [target]}
        assert c.post("/score", json=body).json()["scores"][0]["score"] == pytest.approx(whole[target], abs=1e-6)


@pytest.mark.parametrize("body, message", [
    ({}, "transactions: Field required"),
    ({"transactions": []}, "at least 1 item"),
    ({"transactions": [transaction(1, n=3)]}, "has 3 features, but the model needs 57"),
    ({"transactions": [transaction(1), transaction(1)]}, "duplicate transaction id 1"),
    ({"transactions": [transaction(1, "0.5")]}, "transactions[0].features[0]"),
    ({"transactions": [transaction(1, 1e300)]}, "too large"),
    ({"transactions": [transaction(1)], "payments": [{"from_id": 1, "to_id": 2}]}, "unknown transaction id 2"),
    ({"transactions": [transaction(1)], "payments": [{"from_id": 1, "to_id": 1}]}, "cannot pay itself"),
    ({"transactions": [transaction(1)], "score_ids": [9]}, "score_ids contains unknown transaction id 9"),
    ({"transactions": [transaction(1)], "score_ids": [1, 1]}, "same id twice"),
    ({"transactions": [transaction(1)], "score_ids": []}, "at least 1 item"),
    ({"transactions": [transaction(1)], "score_id": [1]}, "score_id"),
])
def test_bad_requests_get_a_clear_message(body, message):
    reply = client().post("/score", json=body)
    assert reply.status_code == 422
    assert message in reply.json()["detail"]


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999", "1" + "0" * 400])
def test_non_finite_numbers_are_refused(value):
    text = json.dumps({"transactions": [transaction(1, 7.5)]}).replace("7.5", value)
    reply = client().post("/score", content=text, headers={"Content-Type": "application/json"})
    assert reply.status_code == 422
    assert "transactions[0].features[0]" in reply.json()["detail"]


def test_invalid_json_is_refused():
    reply = client().post("/score", content="{bad", headers={"Content-Type": "application/json"})
    assert reply.status_code == 422 and "not valid JSON" in reply.json()["detail"]


def test_size_limits(monkeypatch):
    monkeypatch.setenv("FRAUDGRAPH_MAX_TRANSACTIONS", "2")
    monkeypatch.setenv("FRAUDGRAPH_MAX_PAYMENTS", "1")
    c = client()
    pair = [transaction(1), transaction(2)]
    assert "limit is 2" in c.post("/score", json={"transactions": pair + [transaction(3)]}).json()["detail"]
    links = [{"from_id": 1, "to_id": 2}, {"from_id": 2, "to_id": 1}]
    reply = c.post("/score", json={"transactions": pair, "payments": links})
    assert reply.status_code == 413 and "limit is 1" in reply.json()["detail"]

    monkeypatch.setenv("FRAUDGRAPH_MAX_BODY_BYTES", "100")
    assert client().post("/score", json={"transactions": pair}).status_code == 413
    assert client().post("/score", content=iter([b"{}"])).status_code == 411  # length not declared


def test_internal_error_hides_the_trace():
    class Broken(StubModel):
        def predict_scores(self, graph):
            raise ValueError("private detail")

    reply = client(model=Broken()).post("/score", json={"transactions": [transaction(1)], "score_ids": [1]})
    assert reply.status_code == 500
    assert reply.json()["detail"] == "internal error"
    assert "private" not in reply.text


def test_demo_model_needs_permission_and_is_flagged_everywhere(monkeypatch):
    with pytest.raises(RuntimeError, match="made-up data"):
        client(data_source="synthetic")
    monkeypatch.setenv("FRAUDGRAPH_ALLOW_DEMO_MODEL", "1")
    c = client(data_source="synthetic")
    replies = [c.get("/health"), c.get("/model"), c.get("/missing"), c.post("/score", json={}),
               c.post("/score", json={"transactions": [transaction(1)], "score_ids": [1]})]
    assert [r.status_code for r in replies] == [200, 200, 404, 422, 200]
    for reply in replies:
        assert reply.json()["demo"] is True
        assert "made-up data" in reply.json()["notice"]
    assert "DEMO MODEL" in c.get("/openapi.json").json()["info"]["title"]


@pytest.mark.parametrize("params", [
    {"feature_set": "AF"}, {"edge_direction": "both"},
    {"feature_set": "AF", "graph": {"feature_set": "SAFE"}},
])
def test_model_that_sees_the_future_needs_permission(monkeypatch, params):
    with pytest.raises(RuntimeError, match="after the transaction"):
        client(**params)
    monkeypatch.setenv("FRAUDGRAPH_ALLOW_UPPER_BOUND", "1")
    info = client(**params).get("/model").json()
    assert info["time_safe"] is False and "after the transaction" in info["notice"]


def test_other_unusable_bundles_are_refused(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="unknown data_source"):
        client(data_source="other")
    with pytest.raises(RuntimeError, match="silently be zero"):
        client(feature_set="SAFE_LOCAL", graph={"feature_set": "SAFE"})
    monkeypatch.setenv("FRAUDGRAPH_BUNDLE", str(tmp_path))
    with pytest.raises(RuntimeError, match="no model bundle"):
        create_app()


def test_bundle_is_loaded_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setitem(bundle_module.MODEL_CLASSES, "stub", f"{__name__}:StubModel")
    monkeypatch.setenv("FRAUDGRAPH_BUNDLE", str(make_bundle().save(tmp_path)))
    assert TestClient(create_app()).get("/model").json()["name"] == "stub"


def test_one_request_at_a_time_reaches_the_model():
    inside, most = 0, 0

    class Counting(StubModel):
        def predict_scores(self, graph):
            nonlocal inside, most
            inside += 1
            most = max(most, inside)
            time.sleep(0.02)
            inside -= 1
            return super().predict_scores(graph)

    c, wrong = client(model=Counting()), []

    def call(k):
        reply = c.post("/score", json={"transactions": [transaction(k, k / 10)], "score_ids": [k]}).json()
        if reply["scores"][0]["score"] != pytest.approx(k / 10):
            wrong.append(k)

    threads = [threading.Thread(target=call, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most == 1 and not wrong


def test_benchmark_runs_the_real_server(tmp_path):
    output = tmp_path / "latency.json"
    subprocess.run([sys.executable, SCRIPT, "--make-demo-bundle", "--bundle", tmp_path / "bundle", "--output",
                    output, "--requests", "10", "--warmup", "2", "--concurrency", "2"], check=True, timeout=300)
    result = json.loads(output.read_text())
    assert result["data_source"] == "synthetic" and result["model"]["demo"]
    assert 0 < result["sequential"]["median_ms"] <= result["sequential"]["p95_ms"]
    assert result["concurrent"]["requests"] == 10


def test_the_project_page_is_served():
    reply = client().get("/")
    assert reply.status_code == 200 and "Follow the money" in reply.text
    assert client().get("/model.bin").status_code == 200
    assert "feature_names" in client().get("/model").json()  # the page does not hide the service
