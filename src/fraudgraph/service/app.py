"""Scoring service.

Start it with: uvicorn --factory fraudgraph.service.app:create_app

Threads: /score is a plain `def`, so FastAPI runs it in a worker thread and the event loop stays
free. A lock then lets one request at a time into the model, because we do not rely on every
model being safe to call from several threads. To use more processor cores, start more processes.
/health is `async def` because it does no work, so it answers even when every thread is busy.
"""
from __future__ import annotations

import logging
import math
import os
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from .. import config as C
from ..bundle import ScoringBundle
from .schemas import ErrorReply, Health, ModelInfo, ScoreReply, ScoreRequest

# The project page. It needs no server, but the service also shows it at its own address.
PAGE = Path(os.environ.get("FRAUDGRAPH_PAGE", Path(__file__).resolve().parents[3] / "public"))
log = logging.getLogger("fraudgraph.service")

DEMO_NOTICE = "Demo model trained on made-up data. Its scores mean nothing."
UPPER_BOUND_NOTICE = ("This model uses information from after the transaction, so it could not work "
                      "this way on live payments.")
MODELS_WITHOUT_LINKS = ("logistic_regression", "random_forest", "mlp")


def load_bundle() -> ScoringBundle:
    folder = Path(os.environ.get("FRAUDGRAPH_BUNDLE", "artifacts/bundle"))
    if not (folder / "bundle.json").is_file():
        raise RuntimeError(f"no model bundle in {folder}; set FRAUDGRAPH_BUNDLE to a folder "
                           "written by ScoringBundle.save")
    return ScoringBundle.load(folder)


def describe_inputs(bundle: ScoringBundle) -> tuple[bool, bool]:
    """Return (uses links, time-safe). A setting that is missing counts as the unsafe one."""
    params = bundle.model.params
    uses_links = bool(params.get("use_edges", bundle.model.kind not in MODELS_WITHOUT_LINKS))
    direction = params.get("edge_direction", "both")
    # A combined model holds a graph network under "graph", with its own feature set ("AF" by default).
    inner_set = params["graph"].get("feature_set", "AF") if "graph" in params else bundle.feature_set
    if not set(C.feature_names(inner_set)) <= set(bundle.feature_names):
        raise RuntimeError(f"the inner graph model reads feature set {inner_set}, but callers only send "
                           f"{bundle.feature_set}; the missing columns would silently be zero")
    return uses_links, all(C.is_time_safe(s, uses_links, direction) for s in (bundle.feature_set, inner_set))


def steps_back_needed(bundle: ScoringBundle, uses_links: bool) -> int:
    """How far back along the payments a caller must go for an exact score.

    Two layers read payers and their payers. Graph convolution also divides by the number of payments
    into each sender, so it needs one step more. An unknown architecture gets the larger number.
    """
    if not uses_links:
        return 0
    params = bundle.model.params
    return 2 if params.get("graph", params).get("arch") in ("sage", "gat") else 3


def check_allowed(bundle: ScoringBundle, time_safe: bool) -> None:
    """Stop a model that could mislead people, unless the operator has clearly allowed it."""
    if bundle.data_source not in ("real", "synthetic"):
        raise RuntimeError(f"unknown data_source {bundle.data_source!r} in the bundle")
    if not math.isfinite(bundle.threshold):
        raise RuntimeError("the alert threshold in the bundle is not a finite number")
    if bundle.data_source == "synthetic" and os.environ.get("FRAUDGRAPH_ALLOW_DEMO_MODEL") != "1":
        raise RuntimeError("this model was trained on made-up data. "
                           "Set FRAUDGRAPH_ALLOW_DEMO_MODEL=1 to serve it as a demo.")
    if not time_safe and os.environ.get("FRAUDGRAPH_ALLOW_UPPER_BOUND") != "1":
        raise RuntimeError("this model uses information from after the transaction. "
                           "Set FRAUDGRAPH_ALLOW_UPPER_BOUND=1 to serve it anyway.")


def to_arrays(request: ScoreRequest, bundle: ScoringBundle) -> tuple[np.ndarray, np.ndarray, dict]:
    """Turn a request into features, links and a map from id to row. Raises 422 on a bad graph."""
    def reject(message: str):
        raise HTTPException(422, message)

    expected = len(bundle.feature_names)
    row: dict = {}
    for t in request.transactions:
        if t.id in row:
            reject(f"duplicate transaction id {t.id!r}")
        if len(t.features) != expected:
            reject(f"transaction {t.id!r} has {len(t.features)} features, but the model needs {expected}; "
                   "see feature_names in GET /model")
        row[t.id] = len(row)

    links = set()  # the training graph has each link once, so a repeated payment counts once
    for p in request.payments:
        for end in (p.from_id, p.to_id):
            if end not in row:
                reject(f"payment refers to unknown transaction id {end!r}")
        if p.from_id == p.to_id:
            reject(f"transaction {p.from_id!r} cannot pay itself")
        links.add((row[p.from_id], row[p.to_id]))

    wanted = request.score_ids or []
    if len(set(wanted)) != len(wanted):
        reject("score_ids contains the same id twice")
    for i in wanted:
        if i not in row:
            reject(f"score_ids contains unknown transaction id {i!r}")

    with np.errstate(over="ignore"):
        features = np.array([t.features for t in request.transactions], dtype=np.float32)
    if not np.isfinite(features).all():
        reject("a feature value is too large for a 32-bit number")
    return features, np.array(sorted(links), dtype=np.int64).reshape(-1, 2).T, row


def create_app(bundle: ScoringBundle | None = None) -> FastAPI:
    bundle = bundle or load_bundle()
    uses_links, time_safe = describe_inputs(bundle)
    steps_back = steps_back_needed(bundle, uses_links)
    check_allowed(bundle, time_safe)
    max_transactions = int(os.environ.get("FRAUDGRAPH_MAX_TRANSACTIONS", "1000"))
    max_payments = int(os.environ.get("FRAUDGRAPH_MAX_PAYMENTS", "5000"))
    max_body_bytes = int(os.environ.get("FRAUDGRAPH_MAX_BODY_BYTES", str(8 * 1024 * 1024)))

    demo = bundle.data_source == "synthetic"
    notices = [DEMO_NOTICE] * demo + [UPPER_BOUND_NOTICE] * (not time_safe)
    label = {"demo": demo, "notice": " ".join(notices) or None}  # part of every response, errors included
    model_lock = threading.Lock()

    def error(status: int, detail: str) -> JSONResponse:
        return JSONResponse({"detail": detail, **label}, status_code=status)

    app = FastAPI(title="fraud-graph-ml scoring service" + (" (DEMO MODEL)" if demo else ""),
                  description="Scores Bitcoin transactions with a model from the Elliptic data set. "
                              + " ".join(notices),
                  responses={422: {"model": ErrorReply}})

    @app.exception_handler(RequestValidationError)
    async def bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        if exc.errors()[0]["type"] == "json_invalid":
            return error(422, "the request body is not valid JSON")
        problems = []
        for e in exc.errors()[:5]:  # say where and what, without repeating the input
            place = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in e["loc"][1:]).lstrip(".")
            problems.append(f"{place or 'request'}: {e['msg']}")
        return error(422, "; ".join(problems))

    @app.exception_handler(HTTPException)
    async def refused(_: Request, exc: HTTPException) -> JSONResponse:
        return error(exc.status_code, str(exc.detail))

    @app.exception_handler(Exception)
    async def failed(_: Request, exc: Exception) -> JSONResponse:
        log.error("request failed", exc_info=exc)  # the trace goes to the server log only
        return error(500, "internal error")

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        """Refuse a huge request before it is read into memory."""
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                return error(411, "a Content-Length header is required")
            if int(length) > max_body_bytes:
                return error(413, f"request is larger than the limit of {max_body_bytes} bytes")
        return await call_next(request)

    @app.get("/health")
    async def health() -> Health:
        return Health(status="ok", **label)

    @app.get("/model")
    def model() -> ModelInfo:
        return ModelInfo(name=bundle.name, kind=bundle.model.kind, threshold=bundle.threshold,
                         feature_names=bundle.feature_names, uses_links=uses_links, steps_back=steps_back,
                         time_safe=time_safe, data_source=bundle.data_source, details=bundle.details, **label)

    @app.post("/score", responses={413: {"model": ErrorReply}})
    def score(request: ScoreRequest) -> ScoreReply:
        """Score transactions in a small payment graph.

        If the model uses links, also send every transaction that pays into the scored ones, going
        back `steps_back` steps (see GET /model), and list the ones to score in `score_ids`. With a
        shorter history the scores change. Only send what was known when the transaction was made.

        The result is a **model score, not a calibrated probability**: 0.8 does not mean an 80
        percent chance of being illicit. It ranks transactions, and `alert` compares it with the
        threshold.
        """
        if len(request.transactions) > max_transactions:
            raise HTTPException(413, f"too many transactions: the limit is {max_transactions}")
        if len(request.payments) > max_payments:
            raise HTTPException(413, f"too many payments: the limit is {max_payments}")
        features, links, row = to_arrays(request, bundle)
        if uses_links and request.score_ids is None:
            raise HTTPException(422, "score_ids is required, because this model uses links and the scores of "
                                     "transactions sent only as context would be wrong")
        with model_lock:
            values = np.asarray(bundle.score(features, links), dtype=float)
        if values.shape != (len(row),) or not np.isfinite(values).all():
            raise RuntimeError("the model returned unusable scores")
        return ScoreReply(scores=[
            {"id": i, "score": float(values[row[i]]), "alert": bool(values[row[i]] >= bundle.threshold),
             "threshold": bundle.threshold, "model": bundle.name, "data_source": bundle.data_source}
            for i in request.score_ids or row], **label)

    if PAGE.is_dir():  # last, so that it cannot hide the addresses above
        app.mount("/", StaticFiles(directory=PAGE, html=True))
    return app
