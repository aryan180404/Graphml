"""Shapes of the requests and responses. Checks that need the model are in app.py."""
from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

# Text or a whole number, returned exactly as it was sent. 1 and "1" are different ids.
TransactionId = Annotated[StrictStr, Field(min_length=1, max_length=128)] | StrictInt
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class RequestPart(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not silently ignored


class Transaction(RequestPart):
    id: TransactionId
    features: list[Number] = Field(description="Raw values in the order of feature_names from GET /model")


class Payment(RequestPart):
    from_id: TransactionId = Field(description="The earlier transaction, which pays")
    to_id: TransactionId = Field(description="The later transaction, which receives")


class ScoreRequest(RequestPart):
    transactions: list[Transaction] = Field(min_length=1)
    payments: list[Payment] = Field(default_factory=list, description="A repeated payment counts once")
    score_ids: list[TransactionId] | None = Field(
        default=None, min_length=1,
        description="Transactions to score. May be left out only if the model uses no links.")


class Labelled(BaseModel):
    demo: bool = Field(description="True if the model was trained on made-up data")
    notice: str | None = Field(description="Why the scores must not be relied on, if there is a reason")


class Health(Labelled):
    status: str


class ErrorReply(Labelled):
    detail: str


class ModelInfo(Labelled):
    model_config = ConfigDict(protected_namespaces=())

    name: str
    kind: str
    threshold: float
    feature_names: list[str]
    uses_links: bool
    steps_back: int = Field(description="How many payments back the caller must send as context")
    time_safe: bool = Field(description="True if the model uses no column that Elliptic flagged as holding later "
                                        "information, and no message from a later transaction")
    data_source: str
    details: dict[str, Any]


class Score(BaseModel):
    id: TransactionId
    score: float = Field(description="Model score from 0 to 1, not a calibrated probability")
    alert: bool = Field(description="True if score >= threshold")
    threshold: float
    model: str
    data_source: str


class ScoreReply(Labelled):
    scores: list[Score]
