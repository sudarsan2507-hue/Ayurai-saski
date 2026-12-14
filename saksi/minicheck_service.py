"""Local-only MiniCheck helper for memory-constrained Windows demos."""
from fastapi import FastAPI
from pydantic import BaseModel

from .verifier import MiniCheck

app = FastAPI(title="Sākṣī MiniCheck helper")
_model: MiniCheck | None = None


@app.on_event("startup")
def load_model() -> None:
    global _model
    _model = MiniCheck()


@app.get("/health")
def health() -> dict:
    return {"ready": _model is not None}


class CheckIn(BaseModel):
    document: str
    claim: str


@app.post("/prob")
def probability(body: CheckIn) -> dict:
    if _model is None:
        return {"prob": 0.0}
    return {"prob": _model.prob(body.document, body.claim)}
